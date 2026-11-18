"""BrickGPT legality and placement enumeration on the native occupancy grid."""

import math

import numpy as np
from brickgpt.data import Brick, BrickStructure as BrickStructure
from brickgpt.data.brick_library import brick_library
from brickgpt.models.brickgpt import BrickGPT

DIMS = sorted(
    {
        p
        for b in brick_library.values()
        for p in [(b["height"], b["width"]), (b["width"], b["height"])]
    }
)


def rectangle_sums(layer, h, w):
    integral = np.pad(np.asarray(layer, dtype=np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]


def policy_allows(brick, structure, policy):
    if policy is None:
        return True
    n = len(structure.bricks)
    if n == 0:
        return brick.z == 0 and (brick.h, brick.w) in [tuple(v) for v in policy["base_dimensions"]]
    if brick.z != max(b.z for b in structure.bricks) + 1:
        return False
    if n == 1:
        if (brick.h, brick.w) not in [(1, 8), (8, 1)]:
            return False
        root = structure.bricks[0]
        xl, xh = max(brick.x, root.x), min(brick.x + brick.h, root.x + root.h)
        yl, yh = max(brick.y, root.y), min(brick.y + brick.w, root.y + root.w)
        if max(0, xh - xl) * max(0, yh - yl) != 1:
            return False
        offset = math.hypot(
            brick.x + brick.h / 2 - (xl + xh) / 2, brick.y + brick.w / 2 - (yl + yh) / 2
        )
        return offset >= 2
    return True


def legal_actions(structure, policy=None):
    world = structure.world_dim
    occ = structure.voxel_occupancy > 0
    n = len(structure.bricks)
    if policy is None:
        zs = range(world)
    elif n == 0:
        zs = [0]
    else:
        zs = [max(b.z for b in structure.bricks) + 1]
    actions = []
    for z in zs:
        if z >= world:
            continue
        support = np.zeros((world, world), dtype=bool)
        if z > 0:
            support |= occ[:, :, z - 1]
        if z < world - 1:
            support |= occ[:, :, z + 1]
        for h, w in DIMS:
            if h > world or w > world:
                continue
            if policy and n == 0 and (h, w) not in [tuple(v) for v in policy["base_dimensions"]]:
                continue
            if policy and n == 1 and (h, w) not in [(1, 8), (8, 1)]:
                continue
            empty = rectangle_sums(occ[:, :, z], h, w) == 0
            attached = np.ones_like(empty) if z == 0 else rectangle_sums(support, h, w) > 0
            for x, y in np.argwhere(empty & attached):
                b = Brick(h=int(h), w=int(w), x=int(x), y=int(y), z=int(z))
                if policy_allows(b, structure, policy):
                    actions.append((b.h, b.w, b.x, b.y, b.z))
    return np.asarray(actions, dtype=np.int64).reshape(-1, 5)


def native_valid(raw, structure):
    return BrickGPT._try_adding_brick(
        raw, structure, set()
    ) == "success" and not structure.brick_floats(Brick.from_txt(raw))
