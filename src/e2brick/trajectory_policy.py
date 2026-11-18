"""Complete-success action programs and same-prefix sequence preferences.

Query features never accept an evaluator reference. Preferences describe entire
checked continuations (including a restoration), not first-action causal effects.
"""

import collections
import json
from pathlib import Path
import numpy as np
from .geometry_eval import occupancy, exact
from .goal_prior import GoalBank, align

FAMILIES = ["chair", "table", "bench", "guitar"]
BASE_FIELDS = [
    "new_volume",
    "removed_volume",
    "height_change",
    "mean_new_height",
    "new_ground_fraction",
    "new_support_fraction",
    "new_overhang_fraction",
    "x_span_change",
    "y_span_change",
    "z_span_change",
    "ground_footprint_change",
    "prior_iou_change",
    "prior_coverage_change",
    "new_prior_overlap",
    "upper_mass_change",
    "filled_layers_change",
    "new_bricks",
    "removed_bricks",
    "end_volume",
    "known_failure",
]
FIELDS = BASE_FIELDS + [c + ":" + x for c in FAMILIES for x in BASE_FIELDS]


def stats(a):
    q = np.argwhere(a)
    if not len(q):
        return np.zeros(3), 0.0, 0.0, 0.0, 0.0
    span = q.max(0) - q.min(0) + 1
    z = q[:, 2]
    return (
        span,
        float(z.max() + 1),
        float(np.mean(z >= max(1, (z.max() + 1) * 0.6))),
        float(np.count_nonzero(a.any((0, 1)))),
        float(a[:, :, 0].sum()),
    )


def sequence_features(parent, end, goal, family, known_failure=False):
    a = occupancy(parent)
    b = occupancy(end)
    new = b & ~a
    removed = a & ~b
    n = int(new.sum())
    q = np.argwhere(new)
    sa, ha, ua, la, ga = stats(a)
    sb, hb, ub, lb, gb = stats(b)
    common = 0
    while common < min(len(parent), len(end)) and parent[common] == end[common]:
        common += 1
    supported = sum(z == 0 or bool(b[x, y, z - 1]) for x, y, z in q)
    gv = max(1, int(goal.sum()))

    def iou(x):
        return int((x & goal).sum()) / max(1, int((x | goal).sum()))

    base = [
        n / 128,
        int(removed.sum()) / 128,
        (hb - ha) / 20,
        float(q[:, 2].mean() / 20) if n else 0.0,
        int(new[:, :, 0].sum()) / max(1, n),
        supported / max(1, n),
        1 - supported / max(1, n) if n else 0.0,
        (sb[0] - sa[0]) / 20,
        (sb[1] - sa[1]) / 20,
        (sb[2] - sa[2]) / 20,
        (gb - ga) / 100,
        iou(b) - iou(a),
        (int((b & goal).sum()) - int((a & goal).sum())) / gv,
        int((new & goal).sum()) / max(1, n),
        ub - ua,
        (lb - la) / 20,
        (len(end) - common) / 16,
        (len(parent) - common) / 16,
        int(b.sum()) / 800,
        float(known_failure),
    ]
    out = base + [v * float(c == family) for c in FAMILIES for v in base]
    assert len(out) == len(FIELDS) and np.isfinite(out).all()
    return list(map(float, out))


class Preference:
    def __init__(self, data):
        assert data["fields"] == FIELDS
        self.data = data
        self.scale = np.array(data["scale"])
        self.weights = np.array(data["weights"])

    def score(self, v):
        return float(np.clip(np.array(v) / self.scale, -12, 12) @ self.weights)

    @classmethod
    def fit(cls, pairs):
        # Difference-only logistic objective: shared-prefix offsets cannot win a pair.
        a = np.array([p["preferred_features"] for p in pairs])
        b = np.array([p["other_features"] for p in pairs])
        d = a - b
        scale = np.maximum(np.sqrt(np.mean(d * d, axis=0)), 0.04)
        x = np.clip(a / scale, -12, 12) - np.clip(b / scale, -12, 12)
        counts = collections.Counter(p["group"] for p in pairs)
        w = np.array([1 / counts[p["group"]] for p in pairs])
        w /= w.sum()
        coef = np.zeros(x.shape[1])
        for _ in range(600):
            prob = 1 / (1 + np.exp(np.clip(x @ coef, -30, 30)))
            grad = -(x.T @ (w * prob)) + 0.08 * coef
            coef -= 0.08 * grad
        return cls(
            dict(
                fields=FIELDS,
                scale=scale.tolist(),
                weights=coef.tolist(),
                pairs=len(pairs),
                groups=len(counts),
                training_object_ids=sorted({p["object_id"] for p in pairs}),
                objective="Equal shared-prefix group weighted pairwise logistic; TRAIN checked sequence preferences; no intercept or evaluator inputs",
                training_pair_accuracy=float(np.mean(x @ coef > 0)),
            )
        )


def compile_library(source, destination):
    data = json.loads(Path(source).read_text())
    demos = [r for r in data["trajectories"] if r["complete_reference"]]
    cats = dict(zip(FAMILIES, ["03001627", "04379243", "02828884", "03467517"]))
    rows = [
        dict(
            object_id=d["object_id"],
            structure_id=d["context"],
            category_id=cats[d["category"]],
            bricks=d["state"],
            captions=[d["caption"]],
            geometry_sha256=exact(occupancy(d["state"])),
        )
        for d in demos
    ]
    if not rows:
        raise ValueError("No complete checked TRAIN demonstrations")
    with Path(destination).open("x", encoding="utf-8") as stream:
        json.dump(
            dict(
                rows=rows,
                scope="Complete independently checked TRAIN trajectories, consumed as ordered action programs",
                complete_trajectories=len(rows),
            ),
            stream,
            indent=2,
        )
    return rows


class Programs:
    def __init__(self, path):
        self.bank = GoalBank(path)
        self.by = {r["structure_id"]: r for r in self.bank.rows}

    def query(self, ctx, prior_info=None):
        _, info = self.bank.query(ctx, excluded_objects=[ctx.get("object_id", "")])
        q = occupancy(ctx["prefix"])
        out = []
        for meta in info["retrieved"]:
            r = self.by[meta["structure_id"]]
            pre = occupancy(r["bricks"][:4])
            goal, _, _ = align(occupancy(r["bricks"]), pre, q, meta["transform"])
            order = np.full((20, 20, 20), -1, int)
            for k, brick in enumerate(r["bricks"]):
                cells, _, _ = align(occupancy([brick]), pre, q, meta["transform"])
                order[cells] = k
            goal |= q
            order[q] = 0
            assert (order[goal] >= 0).all()
            out.append(
                dict(
                    id="demo:" + r["structure_id"],
                    source_object_id=r["object_id"],
                    source="complete_success_program",
                    source_caption=r["captions"][0],
                    retrieval=meta,
                    goal=np.argwhere(goal).tolist(),
                    order=order[goal].tolist(),
                    source_steps=len(r["bricks"]),
                    query_inputs=["caption", "family", "initial_four_bricks"],
                )
            )
        if prior_info is None:
            return out
        # Transfer the successful assembly order onto the caption-retrieved geometry.
        # The teacher supplies an action program, not an immutable copy of its shape.
        exemplar = out[0]
        source_points = np.array(exemplar["goal"])
        source_order = np.array(exemplar["order"])
        sl = source_points.min(0)
        ss = np.maximum(1, source_points.max(0) - sl)
        normal_source = (source_points - sl) / ss
        adapted = []
        goals = [prior_info["goal"]] + prior_info.get("alternatives", [])
        for i, coords in enumerate(goals[:2]):
            points = np.array(coords)
            lo = points.min(0)
            span = np.maximum(1, points.max(0) - lo)
            normal = (points - lo) / span
            order = []
            for start in range(0, len(points), 256):
                d = ((normal[start : start + 256, None, :] - normal_source[None, :, :]) ** 2).sum(2)
                order.extend(source_order[np.argmin(d, axis=1)].tolist())
            order = np.array(order)
            order[q[tuple(points.T)]] = 0
            meta = prior_info["retrieved"][i]
            adapted.append(
                dict(
                    id=f"transfer:{i}:" + exemplar["id"],
                    source_object_id=exemplar["source_object_id"],
                    source="transferred_complete_success_order",
                    source_caption=exemplar["source_caption"],
                    retrieval=meta,
                    teacher_retrieval=exemplar["retrieval"],
                    goal_source_object_id=meta["object_id"],
                    goal=coords,
                    order=order.tolist(),
                    source_steps=exemplar["source_steps"],
                    adaptation="Nearest normalized spatial region transfers the complete checked TRAIN program order to a TRAIN-retrieved query-conditioned shape; every proposed placement requires new native checking",
                    query_inputs=["caption", "family", "initial_four_bricks"],
                )
            )
        # Include a genuinely different learned shape so correction is not confined
        # to the original target; each candidate retains its own complete program.
        return adapted + [out[0]]
