"""Caption and prefix retrieval over the official training split."""

from pathlib import Path
import collections
import hashlib
import json
import math
import re

import numpy as np

from .geometry_eval import occupancy, exact, lines, variants


def build_train_bank(shards, destination):
    """Build a geometric retrieval bank from supplied official TRAIN parquet shards."""
    import pyarrow.parquet as pq

    bank = []
    sources = {}
    for path in sorted(map(Path, shards)):
        with path.open("rb") as stream:
            sources[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        batches = pq.ParquetFile(path).iter_batches(
            batch_size=512,
            columns=["object_id", "structure_id", "category_id", "bricks", "captions"],
        )
        for batch in batches:
            for row in batch.to_pylist():
                state = lines(row["bricks"])
                if not 12 <= len(state) <= 128:
                    continue
                try:
                    geometry = occupancy(state)
                    occupancy(state[:4])
                except ValueError:
                    continue
                bank.append(
                    dict(
                        object_id=row["object_id"],
                        structure_id=row["structure_id"],
                        category_id=row["category_id"],
                        bricks=state,
                        captions=row["captions"],
                        geometry_sha256=exact(geometry),
                    )
                )
    if not bank:
        raise ValueError("No eligible training structures in the supplied shards")
    with Path(destination).open("x", encoding="utf-8") as stream:
        json.dump(
            dict(rows=bank, source_hashes=sources, scope="Official TRAIN geometric priors"), stream
        )


def bounds(a):
    q = np.argwhere(a)
    return q.min(0), q.max(0) + 1


def align(full, pre, query, vi):
    # Upright D4 and XY scale/translation determined exclusively by initial bricks.
    f = list(variants(full))[vi]
    p = list(variants(pre))[vi]
    pl, ph = bounds(p)
    ql, qh = bounds(query)
    scale = (qh - ql) / (ph - pl)
    scale[2] = 1.0
    grid = np.indices((20, 20, 20)).reshape(3, -1).T
    source = np.floor((grid + 0.5 - ql) / scale + pl).astype(int)
    valid = ((source >= 0) & (source < 20)).all(1)
    out = np.zeros(8000, dtype=bool)
    po = out.copy()
    out[valid] = f[tuple(source[valid].T)]
    po[valid] = p[tuple(source[valid].T)]
    return out.reshape(20, 20, 20), po.reshape(20, 20, 20), scale


class GoalBank:
    def __init__(self, path):
        self.path = Path(path)
        self.bank = json.loads(self.path.read_text())
        self.rows = self.bank["rows"]
        self.docs = [self.terms(" ".join(r["captions"])) for r in self.rows]
        df = collections.Counter(t for d in self.docs for t in d)
        self.idf = {
            t: math.log((1 + len(self.docs)) / (1 + n)) + 1 for t, n in df.items() if n >= 2
        }
        self.index = collections.defaultdict(list)
        for i, d in enumerate(self.docs):
            v = {t: (1 + math.log(n)) * self.idf[t] for t, n in d.items() if t in self.idf}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1
            for t, x in v.items():
                self.index[t].append((i, x / norm))
        self.cache = {}

    def terms(self, text):
        stop = set(
            "a an the and or of with in on at this is are it its has have to for by from that as".split()
        )
        words = [w for w in re.findall("[a-z]+", text.lower()) if w not in stop]
        return collections.Counter(words + [" ".join(p) for p in zip(words, words[1:])])

    def query(self, ctx, excluded_objects=(), excluded_exact=()):
        q = occupancy(ctx["prefix"])
        d = self.terms(ctx["caption"])
        v = {t: (1 + math.log(n)) * self.idf[t] for t, n in d.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        similarity = np.zeros(len(self.rows))
        for t, x in v.items():
            for i, y in self.index[t]:
                similarity[i] += x * y / norm
        # Family is the supplied benchmark category; declare as additional input.
        cats = {"chair": "03001627", "table": "04379243", "bench": "02828884", "guitar": "03467517"}
        cid = cats[ctx["family"]]
        eligible = [
            i
            for i, r in enumerate(self.rows)
            if r["category_id"] == cid
            and r["object_id"] not in excluded_objects
            and r["geometry_sha256"] not in excluded_exact
        ]
        ids = sorted(eligible, key=lambda i: (-similarity[i], self.rows[i]["structure_id"]))[:240]
        candidates = []
        for i in ids:
            r = self.rows[i]
            f = occupancy(r["bricks"])
            p = occupancy(r["bricks"][:4])
            best = None
            for vi in range(8):
                a, pa, scale = align(f, p, q, vi)
                inter = int((pa & q).sum())
                union = int((pa | q).sum())
                pi = inter / max(1, union)
                distortion = float(np.mean(np.abs(np.log(scale[:2]))))
                score = 0.55 * pi + 0.35 * float(similarity[i]) - 0.10 * distortion
                item = (
                    score,
                    -vi,
                    a,
                    dict(
                        object_id=r["object_id"],
                        structure_id=r["structure_id"],
                        transform=vi,
                        xy_scale=scale[:2].tolist(),
                        prefix_iou=pi,
                        text_similarity=float(similarity[i]),
                        distortion=distortion,
                        retrieval_score=score,
                        geometry_sha256=r["geometry_sha256"],
                    ),
                )
                if best is None or item[:2] > best[:2]:
                    best = item
            candidates.append(best)
        candidates.sort(key=lambda x: (-x[0], x[3]["structure_id"]))
        chosen = []
        seen = set()
        for it in candidates:
            if it[3]["object_id"] in seen:
                continue
            chosen.append(it)
            seen.add(it[3]["object_id"])
            if len(chosen) == 3:
                break
        if not chosen:
            raise ValueError(
                f"No eligible TRAIN structures for category {ctx['family']!r} in {self.path}"
            )
        # Preserve a coherent top-one target, with alternatives logged for recovery.
        target = chosen[0][2].copy()
        target |= q
        info = dict(
            query_inputs=["caption", "family", "initial_four_bricks"],
            bank_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
            excluded_objects=list(excluded_objects),
            excluded_exact=list(excluded_exact),
            retrieved=[it[3] for it in chosen],
            goal_voxels=int(target.sum()),
            target_origin="aligned official TRAIN retrieval; never query reference",
            goal=np.argwhere(target).tolist(),
            alternatives=[np.argwhere(it[2] | q).tolist() for it in chosen[1:]],
        )
        return target, info
