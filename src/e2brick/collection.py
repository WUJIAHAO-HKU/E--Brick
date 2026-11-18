"""Collect matched TRAIN proposals and fit the sequence preference head."""

import itertools
import time
import traceback

import numpy as np

from .geometry_eval import occupancy
from .physics import checked
from .runtime_support import Guarded, ScoredCalls, digest
from .trajectory_policy import Preference, sequence_features
from .trajectory_runtime import array, overlap


def episode(rt, ctx, teacher, job):
    start = time.perf_counter()
    rt.ctx = ctx
    rt.deadline = start + 300
    rt.clear()
    rt.cache = {}
    rt.blocked = {}
    before = len(rt.phy.checks)
    inner = Guarded(rt.bare, 20000)
    inner.deadline = rt.deadline
    rt.model.llm = ScoredCalls(inner)
    goal = array(rt.cfg["goals"][ctx["id"]]["goal"])
    active_goal = goal.copy()
    state = ctx["prefix"].copy()
    groups = []
    row = dict(
        **job,
        group=ctx["group"],
        root=ctx["root"],
        planning_status="RUNNING",
        checks=[],
        check_uses=[],
        decisions=[],
        rollbacks=[],
        seeds=[],
        online_static_calls=0,
        cache_hits=0,
        state=state.copy(),
        executions=[],
        groups=groups,
        checkpoint_changes=[],
    )
    rt.row = row

    def check_prefix(st, role):
        return all(
            checked(o) and o["status"] == "stable"
            for o in [rt.check(st[:k], role) for k in range(1, len(st) + 1)]
        )

    try:
        if not check_prefix(state, "collection_initial"):
            row["planning_status"] = "INITIAL_NOT_VERIFIED_STABLE"
            raise StopIteration
        for point in range(4):
            rt.guard()
            if point == 2:
                checkpoint = teacher[: max(4, len(teacher) // 2)]
                if not checkpoint or not check_prefix(checkpoint, "checked_teacher_checkpoint"):
                    continue
                row["checkpoint_changes"].append(
                    dict(
                        point=point,
                        source="previously_complete_or_partial_checked_TRAIN_teacher",
                        from_state=state.copy(),
                        to_state=checkpoint.copy(),
                        model_achieved=False,
                    )
                )
                state = checkpoint.copy()
                active_goal = goal.copy()
                rt.clear()
            parent = state.copy()
            g = dict(
                id=digest([ctx["id"], point]),
                point=point,
                prefix=parent.copy(),
                origin=(
                    "teacher_checkpoint"
                    if point == 2
                    else "supplied_initial" if point == 0 else "actually_executed_successor"
                ),
                active_goal=np.argwhere(active_goal).tolist(),
                candidates=[],
            )
            groups.append(g)
            for j, p in enumerate(rt.cfg["programs"][ctx["id"]]):
                restore = rt.restoration(parent, array(p["goal"]))
                c = rt.propose(parent, active_goal, point, j, program=p, restore=restore)
                g["candidates"].append(c)
            g["candidates"].append(rt.propose(parent, active_goal, point, 10))
            usable = []
            for c in g["candidates"]:
                if len(c["state"]) <= len(c["restored_prefix"]) and not c["terminal"]:
                    continue
                f = sequence_features(parent, c["state"], goal, ctx["family"], c["failed"])
                base = (
                    4 * (overlap(c["state"], active_goal) - overlap(parent, active_goal))
                    - 0.02 * c["restored"]
                    - 0.15 * float(c["failed"])
                )
                if c["terminal"]:
                    base += 0.25 if c["local_coverage"] >= 0.94 else -0.5
                c["features"] = f
                c["behavior_rank"] = base + 0.15 * rt.preference.score(f)
                usable.append(c)
            if not usable:
                continue
            chosen = min(usable, key=lambda c: (-c["behavior_rank"], c["id"]))
            g["selected_behavior_candidate"] = chosen["id"]
            restore = chosen["restored_prefix"]
            assert parent[: len(restore)] == restore
            if restore != parent:
                rt.clear()
                rt.cache.pop(digest(restore), None)
                o = rt.check(restore, "collection_program_restoration")
                assert checked(o) and o["status"] == "stable"
                row["rollbacks"].append(
                    dict(
                        from_state=parent,
                        to_state=restore.copy(),
                        program_id=chosen["program_id"],
                        point=point,
                    )
                )
            state = restore.copy()
            for action in chosen["state"][len(state) :]:
                new = state + [action]
                rt.cache.pop(digest(new), None)
                o = rt.check(new, "collection_actual_execute")
                assert checked(o) and o["status"] == "stable"
                row["executions"].append(
                    dict(
                        point=point,
                        source=chosen["source"],
                        program_id=chosen["program_id"],
                        prefix=state.copy(),
                        action=action,
                        state=new.copy(),
                        check_index=rt.last_check_index,
                    )
                )
                state = new
            if chosen["program_id"]:
                active_goal = array(chosen["goal"])
        row["planning_status"] = "COLLECTION_COMPLETE"
    except StopIteration:
        pass
    except BaseException as e:
        row.update(
            planning_status=(
                "INTERRUPTED"
                if isinstance(e, KeyboardInterrupt)
                else "BUDGET_CENSORED" if "budget" in str(e) else "UNKNOWN"
            ),
            error=repr(e),
            traceback=traceback.format_exc(),
        )
    row.update(
        state=state,
        planning_seconds=time.perf_counter() - start,
        token_calls=rt.model.llm.calls,
        online_solver_calls=len(rt.phy.checks) - before,
        new_placements=len(state) - len(ctx["prefix"]),
        protocol_sha256=rt.cfg["protocol_sha256"],
    )
    return audit_candidates(rt, row)


def audit_candidates(self, row):
    start = time.perf_counter()
    records = []
    native = {}
    mismatch = []
    count = 0
    row.update(audit_status="RUNNING", audit_records=records)

    def audit_guard():
        if time.perf_counter() - start >= self.cfg["limits"]["audit_seconds"]:
            raise RuntimeError("independent_audit_wall_budget")
        if count >= self.cfg["limits"]["audit_requests"]:
            raise RuntimeError("independent_audit_request_budget")

    if row["planning_status"] == "INTERRUPTED":
        row.update(
            audit_status="NOT_RUN_INTERRUPTED",
            audit_seconds=0.0,
            audit_static_calls=0,
            static_calls=row["online_static_calls"],
            status="INTERRUPTED",
            seconds=row["planning_seconds"],
        )
        return row
    try:
        states = list({digest(e["state"]): e["state"] for e in row["checks"]}.values())
        for st in states:
            audit_guard()
            ans = self.ask_audit(st)
            count += 1
            key = digest(st)
            native[key] = ans
            records.append(dict(kind="native", state=st, result=ans))
        for e in row["checks"]:
            ans = native[digest(e["state"])]
            a = ans.get("check", {})
            o = e.get("check", {})
            known = e["known"]
            ok = (
                checked(a)
                and o.get("status") == a["status"]
                and len(o["scores"]) == len(a["scores"])
                and all(abs(x - y) < 1e-6 for x, y in zip(o["scores"], a["scores"]))
            )
            e["audit_verified"] = bool(ok)
            if known and not ok:
                mismatch.append(dict(kind="native_label", state=e["state"]))
        final = []
        for k in range(1, len(row["state"]) + 1):
            a = native.get(digest(row["state"][:k]), {})
            ob = a.get("check", {})
            final.append(
                bool(
                    checked(ob)
                    and ob["status"] == "stable"
                    and not a.get("geometry", {}).get("faults", True)
                )
            )
        row.update(
            final_path_independently_verified_stable=bool(final) and all(final),
            audit_disagreements=mismatch,
            audit_status="COMPLETE",
            audit_static_calls=count,
        )
        endpoint = (
            row["planning_status"] in ["NATIVE_STABLE_EOS", "STABLE_EOS"]
            and row["final_path_independently_verified_stable"]
            and not mismatch
        )
        row["status"] = (
            "ALL_PREFIX_VERIFIED_STABLE_EOS"
            if endpoint
            else "AUDIT_DISAGREEMENT" if mismatch else row["planning_status"]
        )
    except BaseException as ex:
        row.update(
            audit_status=(
                "INTERRUPTED"
                if isinstance(ex, KeyboardInterrupt)
                else "BUDGET_CENSORED" if "budget" in str(ex) else "FAILED"
            ),
            audit_error=repr(ex),
            audit_static_calls=count,
            status=(
                "INTERRUPTED"
                if isinstance(ex, KeyboardInterrupt)
                else "AUDIT_INCOMPLETE" if "budget" in str(ex) else "AUDIT_UNKNOWN"
            ),
        )
    row.update(
        audit_seconds=time.perf_counter() - start,
        seconds=row["planning_seconds"] + time.perf_counter() - start,
        static_calls=row["online_static_calls"] + count,
    )
    return row


def fit_preferences(episodes, objects, goals, historical=None):
    """Label cold-replayed TRAIN proposals and fit one shared-prefix ranker."""
    pairs = []
    for row in episodes:
        if row["audit_status"] != "COMPLETE" or row["audit_disagreements"]:
            raise ValueError(f"Collection audit did not pass for {row['context']}")
        obj = objects[row["context"]]
        target = occupancy(obj["reference"])
        goal = array(goals[row["context"]]["goal"])
        stable_prefixes = {
            digest(event["state"])
            for event in row["checks"]
            if event.get("audit_verified") and event["check"]["status"] == "stable"
        }
        for group in row["groups"]:
            prefix = group["prefix"]
            if any(digest(prefix[:k]) not in stable_prefixes for k in range(1, len(prefix) + 1)):
                raise ValueError(f"Unverified shared prefix for group {group['id']}")
            eligible = []
            for candidate in group["candidates"]:
                if candidate["unknown"] or candidate.get("status") == "PROPOSAL_CENSORED":
                    continue
                if not all(
                    row["checks"][i].get("audit_verified") for i in candidate["check_indices"]
                ):
                    continue
                state = candidate["state"]
                if any(digest(state[:k]) not in stable_prefixes for k in range(1, len(state) + 1)):
                    continue
                voxels = occupancy(state)
                eligible.append(
                    dict(
                        candidate,
                        reference_iou=int((voxels & target).sum())
                        / max(1, int((voxels | target).sum())),
                        features=sequence_features(
                            prefix, state, goal, obj["category"], candidate["failed"]
                        ),
                    )
                )
            for left, right in itertools.combinations(eligible, 2):
                if left["failed"] != right["failed"]:
                    preferred, other = (right, left) if left["failed"] else (left, right)
                    reason = "known_checked_failure"
                elif abs(left["reference_iou"] - right["reference_iou"]) > 0.005:
                    preferred, other = sorted(
                        (left, right), key=lambda item: -item["reference_iou"]
                    )
                    reason = "same_prefix_target_progress"
                else:
                    continue
                pairs.append(
                    dict(
                        group=group["id"],
                        object_id=obj["object_id"],
                        preferred_features=preferred["features"],
                        other_features=other["features"],
                        preferred_source=preferred["source"],
                        other_source=other["source"],
                        reason=reason,
                    )
                )
    if historical:
        sources = {
            group["id"]: {candidate["id"]: candidate["source"] for candidate in group["candidates"]}
            for group in historical["groups"]
        }
        for pair in historical["pairs"]:
            group_sources = sources[pair["group"]]
            if group_sources[pair["preferred"]] == group_sources[pair["other"]] == "sampled_model":
                pairs.append(
                    dict(
                        pair,
                        group="historical:" + pair["group"],
                        source="historical_model_vs_model",
                        other_source="sampled_model",
                    )
                )
    if not pairs:
        raise ValueError("No eligible TRAIN preference pairs")
    return Preference.fit(pairs).data, pairs
