"""Builds the BVH (bounding volume hierarchy) that rays use to skip most triangles.

Splits are chosen with the Surface Area Heuristic (SAH). The chance of a ray hitting a
box grows with the box's surface area, so a split costs

    area(left) * triangles(left) + area(right) * triangles(right)

and we take the cheapest one. Every split position on every axis is tried. To keep that
fast in NumPy, all boxes on one level of the tree are split together.

native/bvh.cpp is the same thing in C++ and is used when it is compiled. Change both together.
"""
import numpy as np

from . import native

MAX_LEAF      = 8      # most triangles in a leaf
TRAVERSE_COST = 2.0    # cost of visiting a box, relative to testing one triangle
MAX_SAH_DEPTH = 36     # below this, halve instead, so depth stays under the 64-entry ray stack
BOX_PADDING   = 1e-4   # keeps boxes around flat geometry from having zero thickness


def _area(lo, hi):
    d = hi - lo
    return 2.0 * (d[:, 0] * d[:, 1] + d[:, 1] * d[:, 2] + d[:, 2] * d[:, 0])


def _split_costs(lo, hi, seg, start, end):
    """SAH cost of cutting after each triangle, for many boxes at once.

    lo, hi: triangle bounds in 0..1, sorted along one axis within each box.
    seg: which box each row belongs to; start, end: each box's row range.
    """
    # Running bounds from the left and from the right. Shifting each box's values by
    # 2 * its number makes the running min/max restart at every new box.
    shift = 2.0 * seg[:, None]
    left_area  = _area(np.minimum.accumulate(lo - shift) + shift,
                       np.maximum.accumulate(hi + shift) - shift)
    right_area = _area(np.minimum.accumulate((lo + shift)[::-1])[::-1] - shift,
                       np.maximum.accumulate((hi - shift)[::-1])[::-1] + shift)
    n_left  = np.arange(len(seg)) - start[seg] + 1
    n_right = (end - start)[seg] - n_left
    cost = left_area * n_left
    cost[:-1] += right_area[1:] * n_right[:-1]
    cost[end - 1] = np.inf  # cutting after the last triangle leaves nothing on the right
    return cost


def build_bvh(v0, v1, v2):
    """Build the tree in C++ if possible, otherwise in NumPy."""
    try:
        return native.build_bvh(v0, v1, v2)
    except native.NativeUnavailable as reason:
        print(f"[Build] Using the slower Python builder: C++ {reason}")
        return build_bvh_python(v0, v1, v2)


def build_bvh_python(v0, v1, v2):
    """Build the tree. Returns arrays ready for the backends:
      bbox_min, bbox_max : (N, 3) float32
      left, right        : (N,)   int32  child nodes, -1 for leaves
      tri_start, tri_end : (N,)   int32  range in `order` (leaves only)
      order              : (M,)   int32  triangle indices, grouped by leaf
    """
    tri_lo = np.minimum(np.minimum(v0, v1), v2).astype(np.float64)
    tri_hi = np.maximum(np.maximum(v0, v1), v2).astype(np.float64)
    centroid = (v0.astype(np.float64) + v1 + v2) / 3.0
    origin = tri_lo.min(axis=0)
    size = max((tri_hi.max(axis=0) - origin).max(), 1e-30)
    unit_lo, unit_hi = (tri_lo - origin) / size, (tri_hi - origin) / size

    n_tris = len(v0)
    order = np.empty(n_tris, dtype=np.int32)
    levels = []       # one (lo, hi, left, right, tri_start, tri_end) per tree level
    n_nodes = 0
    on_left = np.zeros(n_tris, dtype=bool)

    # The boxes of the current level. Triangles are kept sorted along each axis within
    # their box, so sorting happens only once, here.
    ids   = [np.argsort(centroid[:, axis], kind="stable") for axis in range(3)]
    start = np.array([0])            # row range of each box in ids
    end   = np.array([n_tris])
    slot  = np.array([0])            # where each box's triangles go in `order`

    while len(start):
        count = end - start
        n_boxes = len(count)
        seg = np.repeat(np.arange(n_boxes), count)
        rows = np.arange(len(seg))
        lo = np.minimum.reduceat(tri_lo[ids[0]], start)
        hi = np.maximum.reduceat(tri_hi[ids[0]], start)

        # Cheapest cut of each box over all three axes
        best_cost = np.full(n_boxes, np.inf)
        best_axis = np.zeros(n_boxes, dtype=np.int64)
        best_row  = end - 1
        for axis in range(3):
            cost = _split_costs(unit_lo[ids[axis]], unit_hi[ids[axis]], seg, start, end)
            lowest = np.minimum.reduceat(cost, start)
            matches = np.flatnonzero(cost == lowest[seg])
            first = matches[np.searchsorted(matches, start)]
            better = lowest < best_cost
            best_cost[better], best_axis[better], best_row[better] = lowest[better], axis, first[better]
        if len(levels) >= MAX_SAH_DEPTH:
            best_row = start + count // 2 - 1

        area = np.maximum(_area(lo / size, hi / size), 1e-30)
        split_is_worse = TRAVERSE_COST + best_cost / area >= count
        leaf = (count == 1) | ((count <= MAX_LEAF) & split_is_worse)
        split = ~leaf

        # Record this level. Children go on the next one, left and right side by side.
        left = np.full(n_boxes, -1, dtype=np.int32)
        left[split] = n_nodes + n_boxes + 2 * np.arange(split.sum())
        levels.append((lo - BOX_PADDING, hi + BOX_PADDING, left, np.where(leaf, -1, left + 1),
                       np.where(leaf, slot, 0), np.where(leaf, slot + count, 0)))
        n_nodes += n_boxes

        done = leaf[seg]
        order[(slot[seg] + rows - start[seg])[done]] = ids[0][done]
        if not split.any():
            break

        # Mark each triangle left or right, then partition all three sorted lists
        for axis in range(3):
            mine = best_axis[seg] == axis
            on_left[ids[axis][mine]] = (rows <= best_row[seg])[mine]
        n_left = (best_row - start + 1)[split]
        sizes = np.stack([n_left, count[split] - n_left], axis=1).ravel()
        new_end = np.cumsum(sizes)
        new_start = new_end - sizes
        box = np.cumsum(split)[seg[~done]] - 1          # position among the split boxes
        old_start = new_start[::2][box]
        for axis in range(3):
            kept = ids[axis][~done]
            goes_left = on_left[kept]
            lefts_before = np.cumsum(goes_left) - goes_left
            lefts_before -= lefts_before[old_start]     # count within the box
            rights_before = np.arange(len(kept)) - old_start - lefts_before
            target = np.where(goes_left, old_start + lefts_before,
                              new_start[1::2][box] + rights_before)
            ids[axis] = np.empty_like(kept)
            ids[axis][target] = kept
        slot = np.stack([slot[split], slot[split] + n_left], axis=1).ravel()
        start, end = new_start, new_end

    lo, hi, left, right, tri_start, tri_end = (np.concatenate(parts) for parts in zip(*levels))
    return (lo.astype(np.float32), hi.astype(np.float32), left.astype(np.int32),
            right.astype(np.int32), tri_start.astype(np.int32), tri_end.astype(np.int32), order)
