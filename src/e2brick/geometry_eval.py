"""Model-free geometric comparisons; never infer semantics from EOS."""

import hashlib, re
import numpy as np

PAT = re.compile(r"(\d+)x(\d+)\s+\((-?\d+),\s*(-?\d+),\s*(-?\d+)\)")
INV = {
    (1, 1),
    (1, 2),
    (2, 1),
    (1, 4),
    (4, 1),
    (1, 6),
    (6, 1),
    (1, 8),
    (8, 1),
    (2, 2),
    (2, 4),
    (4, 2),
    (2, 6),
    (6, 2),
}


def lines(x):
    return [s.strip() for s in (x.splitlines() if isinstance(x, str) else x) if s.strip()]


def occupancy(x):
    a = np.zeros((20, 20, 20), dtype=bool)
    for s in lines(x):
        m = PAT.fullmatch(s)
        if m is None:
            raise ValueError("Malformed brick")
        h, w, i, j, k = map(int, m.groups())
        if (h, w) not in INV or min(i, j, k) < 0 or i + h > 20 or j + w > 20 or k >= 20:
            raise ValueError("Invalid brick extent")
        if a[i : i + h, j : j + w, k].any():
            raise ValueError("Overlap")
        a[i : i + h, j : j + w, k] = True
    return a


def variants(a):
    for k in range(4):
        v = np.rot90(a, k, axes=(0, 1))
        yield v
        yield np.flip(v, axis=0)


def crop(a):
    if not a.any():
        return np.zeros((1, 1, 1), dtype=bool)
    q = np.where(a)
    return a[tuple(slice(x.min(), x.max() + 1) for x in q)]


def exact(a):
    return hashlib.sha256(
        min(bytes(v.shape) + np.packbits(v, bitorder="little").tobytes() for v in variants(crop(a)))
    ).hexdigest()


def descriptor(a):
    a = crop(a)
    ix = [np.minimum(((np.arange(16) + 0.5) * n / 16).astype(int), n - 1) for n in a.shape]
    return a[np.ix_(*ix)]


def coarse(d):
    return d.reshape(4, 4, 4, 4, 4, 4).sum(axis=(1, 3, 5)).reshape(64).astype(np.int16)


def bits(d):
    return int.from_bytes(np.packbits(d, bitorder="little").tobytes(), "little")


class NearIndex:
    def __init__(self, entries):
        self.entries = entries
        self.counts = np.array([e[0] for e in entries], dtype=np.int16).reshape((-1, 64))
        self.sizes = self.counts.sum(1)

    def match(self, a):
        for vi, d in enumerate(variants(descriptor(a))):
            co = coarse(d)
            size = int(co.sum())
            bi = bits(d)
            up = np.minimum(self.counts, co).sum(1)
            ids = np.flatnonzero(up * 1.9 >= 0.9 * (self.sizes + size) - 1e-10)
            for i in ids:
                inter = (bi & self.entries[int(i)][1]).bit_count()
                union = size + int(self.sizes[i]) - inter
                if union and inter * 10 >= union * 9:
                    return dict(source=self.entries[int(i)][2], iou=inter / union, transform=vi)
        return None


def entry(a, source):
    d = descriptor(a)
    return coarse(d), bits(d), source


def metrics(pred, target, prefix):
    p = occupancy(pred)
    t = occupancy(target)
    s = occupancy(prefix)
    inter = int((p & t).sum())
    union = int((p | t).sum())
    missing = t & ~s
    return dict(
        iou=inter / union if union else 0.0,
        precision=inter / int(p.sum()) if p.any() else 0.0,
        recall=inter / int(t.sum()) if t.any() else 0.0,
        missing_target_recall=(
            int((p & missing).sum()) / int(missing.sum()) if missing.any() else None
        ),
        normalized_D4_iou=max(
            int((descriptor(p) & v).sum()) / max(1, int((descriptor(p) | v).sum()))
            for v in variants(descriptor(t))
        ),
        pred_voxels=int(p.sum()),
        target_voxels=int(t.sum()),
        reference_bricks=len(lines(target)),
        initial_iou=int((s & t).sum()) / max(1, int((s | t).sum())),
    )
