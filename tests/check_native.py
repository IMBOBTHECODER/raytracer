"""Check the C++ tree builder and ray search against the Python versions.

    python tests/check_native.py [model.obj]

Compares the trees, then sends the same rays through both ray searches. Uses random
triangles, awkward shapes and, if given, a model. Run this after changing native/.
"""
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from raytracer import mesh, native, objects, scene as scene_io
from raytracer.backends import cpp_cpu, numba_cpu
from raytracer.bvh import build_bvh_python

N_RAYS = 300_000


@njit(parallel=True)
def numba_hits(tris, bvh, origins, directions, t, index):
    for k in prange(len(origins)):
        o, d = origins[k], directions[k]
        stack = np.empty(numba_cpu.BVH_STACK_SIZE, np.int32)
        t[k], index[k], _, _ = numba_cpu.bvh_hit(tris, bvh, (o[0], o[1], o[2]), (d[0], d[1], d[2]),
                                                 1e-3, 1e30, stack)


def tree_cost(nodes, n):
    """SAH cost of a tree. Also checks that it is a valid one."""
    lo, hi, left, right, start, end, order = nodes
    assert (np.sort(order) == np.arange(n)).all(), "order is not a permutation"
    leaf = left == -1
    count = np.where(leaf, end - start, 0)
    covered = np.zeros(n + 1, np.int64)
    np.add.at(covered, start[leaf], 1)
    np.add.at(covered, end[leaf], -1)
    assert (np.cumsum(covered)[:-1] == 1).all(), "leaves don't cover every triangle once"
    kids = np.concatenate([left[~leaf], right[~leaf]])
    assert (np.sort(kids) == np.arange(1, len(left))).all(), "a node is missing or used twice"
    for kid in (left, right):
        assert (lo[kid[~leaf]] >= lo[~leaf]).all() and (hi[kid[~leaf]] <= hi[~leaf]).all(), "a child sticks out"
    size = (hi - lo).astype(np.float64)
    area = size[:, 0] * size[:, 1] + size[:, 1] * size[:, 2] + size[:, 2] * size[:, 0]
    return float((area * np.where(leaf, count, 2.0)).sum() / area[0])


def make_rays(corners, rng):
    """Half aimed at the model from outside, half leaving its surface."""
    low, high = corners.min((0, 1)), corners.max((0, 1))
    size = max(np.linalg.norm(high - low), 1e-3)
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    half = N_RAYS // 2
    outside = (low + high) / 2 + unit(rng.normal(size=(half, 3))) * size
    towards = corners[rng.integers(0, len(corners), half)].mean(1) + rng.normal(size=(half, 3)) * size * 0.02
    surface = corners[rng.integers(0, len(corners), half)].mean(1)
    directions = np.concatenate([unit(towards - outside), unit(rng.normal(size=(half, 3)))])
    directions[:300] = np.eye(3)[np.arange(300) % 3] * np.where(np.arange(300) < 150, 1, -1)[:, None]
    return np.concatenate([outside, surface]).astype(np.float32), directions.astype(np.float32)


def check(name, corners):
    v0, v1, v2 = corners.astype(np.float32).transpose(1, 0, 2)
    n = len(v0)
    start = time.perf_counter()
    python_tree = build_bvh_python(v0, v1, v2)
    middle = time.perf_counter()
    cpp_tree = native.build_bvh(v0, v1, v2)
    finish = time.perf_counter()
    python_cost, cpp_cost = tree_cost(python_tree, n), tree_cost(cpp_tree, n)

    # A scene with only the triangles filled in; ray search needs nothing else
    cross = np.cross(v1 - v0, v2 - v0)
    normal = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)
    model = type("Model", (), {})()
    zeros, vec, uv = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 2))
    model.textures = []
    model.tris = dict(tri_v0=v0, tri_v1=v1, tri_v2=v2, tri_normal=normal, tri_n0=normal, tri_n1=normal,
                      tri_n2=normal, tri_has_smooth=zeros, tri_uv0=uv, tri_uv1=uv, tri_uv2=uv,
                      tri_colour=vec, tri_roughness=zeros, tri_metalness=zeros, tri_transmission=zeros,
                      tri_emission=vec, tri_tex_id=zeros - 1, tri_emis_tex_id=zeros - 1)
    scene = scene_io.build(objects.World([model]))

    origins, directions = make_rays(corners, np.random.default_rng(1))
    pick = lambda cls, prefix: cls(*(np.ascontiguousarray(scene[prefix + f]) for f in cls._fields))
    tris, bvh = pick(numba_cpu.Tris, "tri_"), pick(numba_cpu.Bvh, "bvh_")
    t, index = np.empty(N_RAYS), np.empty(N_RAYS, np.int64)
    numba_hits(tris, bvh, origins[:9], directions[:9], t[:9], index[:9])  # compile
    numba_time = cpp_time = 1e9
    handle = cpp_cpu.SceneHandle(scene)
    t_cpp, index_cpp = np.empty(N_RAYS, np.float32), np.empty(N_RAYS, np.int32)
    for _ in range(3):
        begin = time.perf_counter()
        numba_hits(tris, bvh, origins, directions, t, index)
        numba_time = min(numba_time, time.perf_counter() - begin)
        begin = time.perf_counter()
        handle.closest_triangles(origins, directions, t_cpp, index_cpp)
        cpp_time = min(cpp_time, time.perf_counter() - begin)

    # Same hit, or the same distance (rays that hit a shared edge may pick either triangle)
    same = ((index >= 0) == (index_cpp >= 0)) & (np.abs(t - t_cpp) <= 1e-4 * np.maximum(1, np.abs(t)))
    ok = cpp_cost < python_cost * 1.001 and same.mean() > 0.999
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {n:,} triangles | tree {middle - start:.2f}s -> "
          f"{finish - middle:.3f}s, cost {python_cost:.2f} vs {cpp_cost:.2f} | rays {numba_time * 1000:.0f} -> "
          f"{cpp_time * 1000:.0f} ms ({numba_time / cpp_time:.1f}x), {same.mean():.3%} the same, "
          f"{(index >= 0).mean():.0%} hit")
    return ok


def main():
    rng = np.random.default_rng(0)
    around = lambda n, size: rng.uniform(-1, 1, (n, 1, 3)) + rng.normal(size=(n, 3, 3)) * size
    flat = around(3000, 0.05)
    flat[:, :, 1] = 0
    tests = {
        "one triangle": around(1, 0.5),
        "nine triangles": around(9, 0.5),
        "random": around(20_000, 0.03),
        "all in one spot": np.repeat(around(1, 0.3), 500, axis=0),
        "flat": flat,
        "mixed sizes": np.concatenate([around(5000, 0.001), around(50, 1.0)]),
        "long and thin": around(3000, 1.0) * [0.02, 1, 0.02],
    }
    if len(sys.argv) > 1:
        model = mesh.Mesh(sys.argv[1], np.ones(3))
        tests["model"] = np.stack([model.tris[f"tri_v{k}"] for k in range(3)], axis=1)
    results = [check(name, corners) for name, corners in tests.items()]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
