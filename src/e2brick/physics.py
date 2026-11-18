"""Native BrickGPT force checks and independent integer-geometry audits."""

from dataclasses import asdict, dataclass
import re
from time import perf_counter

from brickgpt.data import BrickStructure
from brickgpt.models.brickgpt import BrickGPT

from .scip import activate

PLACEMENT = re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)")


def lines(structure):
    return tuple(structure.to_txt().splitlines())


@dataclass(frozen=True)
class Outcome:
    state: tuple
    status: str
    reason: str
    complete: bool
    scores: tuple = ()


class Physics(BrickGPT):
    """Uses upstream rollback and its static force model through the local SCIP adapter."""

    def __init__(self, max_calls=100):
        self.use_gurobi = True
        self.max_calls = max_calls
        self.checks = []
        self.rollback_events = []
        self.scip = activate
        activate.enable()

    def _stability_scores(self, bricks):
        if len(self.checks) >= self.max_calls:
            raise RuntimeError("stability_query_budget")
        start = perf_counter()
        history = self.scip.backend.RUNS
        prior = history[-1] if history else None
        status = "unknown"
        try:
            scores = super()._stability_scores(bricks)
            status = "scored"
            return scores
        finally:
            latest = history[-1] if history else None
            self.checks.append(
                {
                    "bricks": len(bricks),
                    "seconds": perf_counter() - start,
                    "status": status,
                    "cache_hit": latest.get("cache_hit", False) if latest is not prior else None,
                }
            )

    def _is_stable(self, bricks):
        if bricks.has_collisions() or bricks.has_floating_bricks():
            return False
        return bool(self._stability_scores(bricks).max() < 1)

    def verify(self, state, terminal=True):
        if not terminal:
            return Outcome(state, "unknown", "rollout_censored", False)
        structure = BrickStructure.from_txt("\n".join(state))
        if structure.has_out_of_bounds_bricks() or structure.has_collisions():
            return Outcome(state, "failed_geometry", "bounds_or_overlap", True)
        if structure.has_floating_bricks():
            return Outcome(state, "failed_geometry", "floating_brick", True)
        try:
            scores = self._stability_scores(structure)
        except (RuntimeError, ValueError) as err:
            return Outcome(state, "unknown", str(err), True)
        per_brick = tuple(float(scores[b.slice].max()) for b in structure.bricks)
        if max(per_brick, default=0.0) < 1:
            return Outcome(state, "stable", "native_static_pass", True, per_brick)
        return Outcome(state, "unstable", "native_static_reject", True, per_brick)

    def rollback(self, witness):
        if witness.status != "unstable":
            raise ValueError("Rollback requires a confirmed native static rejection")
        before = len(self.checks)
        recovered = super()._remove_all_bricks_after_first_unstable_brick(
            BrickStructure.from_txt("\n".join(witness.state))
        )
        result = lines(recovered)
        if result != witness.state[: len(result)] or len(result) >= len(witness.state):
            raise RuntimeError("invalid_native_rollback_result")
        self.rollback_events.append(
            {
                "implementation": "BrickGPT._remove_all_bricks_after_first_unstable_brick",
                "witness": witness.state,
                "recovered": result,
                "stability_requests": len(self.checks) - before,
            }
        )
        return result


def checked(c):
    return bool(
        c.get("complete")
        and c.get("status") in ("stable", "unstable")
        and (c.get("solver") or {}).get("status") == "optimal"
        and c.get("scores")
    )


def check(physics, state):
    o = physics.verify(tuple(state))
    d = asdict(o)
    d["bricks"] = len(state)
    d["solver"] = dict(physics.scip.backend.RUNS[-1]) if o.scores else None
    return d


def geometry(state):
    """Independent integer occupancy and component-to-ground check, not mesh proxies."""
    bs = []
    for line in state:
        match = PLACEMENT.fullmatch(line.strip())
        if match is None:
            return {
                "faults": [["invalid_syntax", line]],
                "components": None,
                "new_action_contacts_existing": False,
            }
        bs.append(tuple(map(int, match.groups())))
        occ = set()
        adj = [set() for _ in bs]
        fault = []
    for i, (h, w, x, y, z) in enumerate(bs):
        if min(x, y, z) < 0 or max(x + h, y + w, z + 1) > 20:
            fault.append(["bounds", i])
        cells = {(xx, yy, z) for xx in range(x, x + h) for yy in range(y, y + w)}
        if cells & occ:
            fault.append(["collision", i])
        occ |= cells
        for j, (H, W, X, Y, Z) in enumerate(bs[:i]):
            ov = max(0, min(x + h, X + H) - max(x, X)) * max(0, min(y + w, Y + W) - max(y, Y))
            if abs(z - Z) == 1 and ov:
                adj[i].add(j)
                adj[j].add(i)
    unseen = set(range(len(bs)))
    comps = []
    while unseen:
        comp = {unseen.pop()}
        q = list(comp)
        while q:
            for j in adj[q.pop()]:
                if j in unseen:
                    unseen.remove(j)
                    comp.add(j)
                    q.append(j)
        comps.append(comp)
        if not any(bs[j][4] == 0 for j in comp):
            fault.append(["ungrounded_component", sorted(comp)])
    return dict(
        faults=fault,
        components=len(comps),
        new_action_contacts_existing=bool(adj[-1]) if adj else False,
    )
