"""Build checked demonstrations from official TRAIN structures."""

import itertools
import multiprocessing

from brickgpt.data import BrickStructure

from .legal_actions import native_valid
from .physics import Physics, checked
from .runtime_support import audit_worker, cold_check
from .study import load, save


def verified(report):
    result = report.get("check", {})
    return checked(result) and result["status"] == "stable" and not report["geometry"]["faults"]


def qualify_prefix(physics, prefix):
    # Preserve the four placements and choose the first checked ordering.
    cache = {}
    for permutation in itertools.permutations(prefix):
        for k in range(1, len(permutation) + 1):
            state = permutation[:k]
            if state not in cache:
                cache[state] = verified(cold_check(physics, state))
            if not cache[state]:
                break
        else:
            return list(permutation)
    return None


def build_demonstrations(train_objects, output):
    from .provenance import brickgpt_source

    brickgpt_source()
    objects = load(train_objects)["objects"]
    physics = Physics(max_calls=100_000)
    ctx = multiprocessing.get_context("spawn")
    connection, child = ctx.Pipe()
    process = ctx.Process(target=audit_worker, args=(child,))
    try:
        process.start()
    except BaseException:
        connection.close()
        raise
    finally:
        child.close()
    try:
        if not connection.poll(90) or not connection.recv().get("ready"):
            raise RuntimeError("Independent demonstration checker failed to start")
        trajectories = []
        for obj in objects:
            if len(obj["prefix"]) != 4:
                raise ValueError(f"{obj['id']} needs four supplied TRAIN bricks")
            prefix = qualify_prefix(physics, obj["prefix"])
            state = prefix.copy() if prefix else []
            remaining = list(obj["reference"])
            for action in state:
                remaining.remove(action)
            while state and remaining:
                structure = BrickStructure.from_txt("\n".join(state))
                for index, action in enumerate(remaining[:24]):
                    if native_valid(action, structure) and verified(
                        cold_check(physics, state + [action])
                    ):
                        state.append(remaining.pop(index))
                        break
                else:
                    break
            for k in range(1, len(state) + 1):
                connection.send({"state": state[:k]})
                if not connection.poll(120) or not verified(connection.recv()):
                    raise RuntimeError(
                        f"Independent demonstration replay failed for {obj['id']}, prefix {k}"
                    )
            trajectories.append(
                dict(
                    context=obj["id"],
                    object_id=obj["object_id"],
                    category=obj["category"],
                    caption=obj["caption"],
                    supplied_prefix=prefix,
                    state=state,
                    complete_reference=bool(prefix and not remaining),
                    unplaced=remaining,
                )
            )
        save(output, dict(scope="Checked official TRAIN demonstrations", trajectories=trajectories))
    finally:
        try:
            if process.is_alive():
                try:
                    connection.send(None)
                except (BrokenPipeError, EOFError):
                    pass
                process.join(15)
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            connection.close()
