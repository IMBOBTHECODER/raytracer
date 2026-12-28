"""Numba backend: runs on any CPU, using every core.

warp_gpu.py, taichi_gpu.py and native/tracer.cpp hold the same algorithm. Change all four together,
then run tests/compare_backends.py. Vectors are plain
(x, y, z) tuples because small NumPy arrays are slow to allocate inside a kernel.
"""
from collections import namedtuple
from math import atan2, cos, pi, sin, sqrt

import numba
import numpy as np
from numba import njit, prange

from ..camera import Camera
from ..sampling import (PAIR_BOUNCE_BASE, PAIR_LENS, PAIR_LIGHT, PAIR_MATERIAL, PAIR_PIXEL,
                        PAIR_SCATTER, PAIRS_PER_BOUNCE, ROULETTE_BELOW)
from ..scene import TEX_SIZE
from .base import Backend

BVH_STACK_SIZE = 64
GLASS_IOR      = 1.5
FUZZ_MIN       = 0.02  # metal smoother than this counts as a mirror
BAND_ROWS      = 16   # rows per kernel call; between calls we report progress and allow Ctrl+C
CHUNK_PIXELS   = 64   # pixels a thread takes at a time, so slow regions are shared out

Tris    = namedtuple("Tris", "v0 v1 v2 colour roughness metalness transmission emission normal "
                             "n0 n1 n2 has_smooth uv0 uv1 uv2 tex_id emis_tex_id light_idx glass_side")
Bvh     = namedtuple("Bvh", "bbox_min bbox_max left right tri_start tri_end tri_indices")
Planes  = namedtuple("Planes", "point normal material metal_fuzz emission")
Spheres = namedtuple("Spheres", "center radius colour material metal_fuzz emission")
Env     = namedtuple("Env", "map light pdf row_cdf col_cdf limit")  # see environment.py
Scene   = namedtuple("Scene", "tris bvh planes n_planes spheres n_spheres atlas env env_on")

# How a path bounced last. It decides whether light rays could have found the same light
MATTE, FUZZY, MIRROR = 0, 1, 2  # FUZZY: blurry metal. MIRROR: also glass, and a ray from the camera

_jit = njit(cache=True, error_model="numpy")


# ── Vector helpers ───────────────────────────────────────────────────────────

@_jit
def vec(a, i):
    return (float(a[i, 0]), float(a[i, 1]), float(a[i, 2]))

@_jit
def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

@_jit
def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

@_jit
def mul(a, b):
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])

@_jit
def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)

@_jit
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

@_jit
def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

@_jit
def normalize(a):
    n = sqrt(dot(a, a))
    return scale(a, 1.0 / (n if n > 1e-8 else 1.0))

@_jit
def basis(w):
    """Two axes perpendicular to unit vector w."""
    up = (1.0, 0.0, 0.0) if abs(w[1]) > 0.9 else (0.0, 1.0, 0.0)
    a = normalize(cross(up, w))
    return a, cross(w, a)

@_jit
def combine(a, x, b, y, c, z):
    """a*x + b*y + c*z"""
    return (a[0]*x + b[0]*y + c[0]*z, a[1]*x + b[1]*y + c[1]*z, a[2]*x + b[2]*y + c[2]*z)


# ── Sampling and shading helpers ─────────────────────────────────────────────

# Same bit operations as the GPU versions. Numba widens uint32 products to 64 bits,
# so results are cut back to 32 with M32.
M32 = np.uint64(0xFFFFFFFF)

@_jit
def mix(h):
    """Turn a number into a well-scrambled 32-bit hash."""
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x85ebca6b)) & M32
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0xc2b2ae35)) & M32
    return h ^ (h >> np.uint64(16))

@_jit
def owen(x, seed):
    """Owen scramble of a bit-reversed number."""
    x ^= (x * np.uint64(0x3d20adea)) & M32
    x = (x + seed) & M32
    x = (x * ((seed >> np.uint64(16)) | np.uint64(1))) & M32
    x ^= (x * np.uint64(0x05526c56)) & M32
    return x ^ ((x * np.uint64(0x53a22864)) & M32)

@_jit
def to_unit(x):
    """Undo the bit reversal and scale to [0, 1). Keeps 24 bits, so it never rounds up to 1."""
    x = ((x & np.uint64(0x55555555)) << np.uint64(1)) | ((x >> np.uint64(1)) & np.uint64(0x55555555))
    x = ((x & np.uint64(0x33333333)) << np.uint64(2)) | ((x >> np.uint64(2)) & np.uint64(0x33333333))
    x = ((x & np.uint64(0x0F0F0F0F)) << np.uint64(4)) | ((x >> np.uint64(4)) & np.uint64(0x0F0F0F0F))
    x = ((x & np.uint64(0x00FF00FF)) << np.uint64(8)) | ((x >> np.uint64(8)) & np.uint64(0x00FF00FF))
    x = ((x << np.uint64(16)) & M32) | (x >> np.uint64(16))
    return float(x >> np.uint64(8)) / 16777216.0

@_jit
def sample_pair(table, s, pair, seed):
    """2D Sobol point for sample s, shuffled and scrambled per pixel and pair (see sampling.py)."""
    h = mix(np.uint64(seed) ^ ((np.uint64(pair + 1) * np.uint64(0x9E3779B9)) & M32))
    row = owen(np.uint64(table[s, 0]), h) & np.uint64(len(table) - 1)
    return (to_unit(owen(np.uint64(table[row, 0]), mix(h ^ np.uint64(0xA511E9B3)))),
            to_unit(owen(np.uint64(table[row, 1]), mix(h ^ np.uint64(0x63D83595)))))

@_jit
def background(d):
    t = 0.5 * (d[1] + 1.0)
    return (1.0 - 0.5 * t, 1.0 - 0.3 * t, 1.0)

@_jit
def power_heuristic(pdf_a, pdf_b):
    """Weight for sampler A: a² / (a² + b²), written as a ratio to avoid overflow."""
    if pdf_a <= 0.0:
        return 0.0
    ratio = pdf_b / pdf_a
    return 1.0 / (1.0 + ratio * ratio)

@_jit
def sample_texture(atlas, tex_id, u, v):
    x = (u % 1.0) * (TEX_SIZE - 1)
    y = (1.0 - (v % 1.0)) * (TEX_SIZE - 1)  # UV origin is bottom-left, image origin top-left
    x0 = int(x);  x1 = min(x0 + 1, TEX_SIZE - 1)
    y0 = int(y);  y1 = min(y0 + 1, TEX_SIZE - 1)
    fx, fy = x - x0, y - y0
    tex = atlas[tex_id]
    top = add(scale(vec(tex[y0], x0), 1.0 - fx), scale(vec(tex[y0], x1), fx))
    bot = add(scale(vec(tex[y1], x0), 1.0 - fx), scale(vec(tex[y1], x1), fx))
    return add(scale(top, 1.0 - fy), scale(bot, fy))


# ── Intersection ─────────────────────────────────────────────────────────────

@_jit
def aabb_hit(bvh, node, ray_o, inv_d, t_min, t_max):
    """Slab test."""
    for axis in range(3):
        t0 = (bvh.bbox_min[node, axis] - ray_o[axis]) * inv_d[axis]
        t1 = (bvh.bbox_max[node, axis] - ray_o[axis]) * inv_d[axis]
        if inv_d[axis] < 0:
            t0, t1 = t1, t0
        t_min = max(t_min, t0)
        t_max = min(t_max, t1)
    return t_max > t_min

@_jit
def tri_intersect(tris, i, ray_o, ray_d, t_min, t_max):
    """Möller-Trumbore. Returns (t, u, v); t < 0 means no hit."""
    miss = (-1.0, 0.0, 0.0)
    v0 = vec(tris.v0, i)
    edge1 = sub(vec(tris.v1, i), v0)
    edge2 = sub(vec(tris.v2, i), v0)
    h = cross(ray_d, edge2)
    a = dot(edge1, h)
    if abs(a) <= 1e-8:  # parallel
        return miss
    f = 1.0 / a
    s = sub(ray_o, v0)
    u = f * dot(s, h)
    if u < 0.0 or u > 1.0:
        return miss
    q = cross(s, edge1)
    v = f * dot(ray_d, q)
    if v < 0.0 or u + v > 1.0:
        return miss
    t = f * dot(edge2, q)
    if t < t_min or t > t_max:
        return miss
    return t, u, v

@_jit
def inv_or_big(x):
    return 1.0 / x if abs(x) > 1e-10 else 1e30

@_jit
def bvh_hit(tris, bvh, ray_o, ray_d, t_min, t_max, stack):
    """Iterative stack-based traversal. Returns (t, tri_idx, u, v)."""
    best_t, best_idx, best_u, best_v = -1.0, -1, 0.0, 0.0
    inv_d = (inv_or_big(ray_d[0]), inv_or_big(ray_d[1]), inv_or_big(ray_d[2]))
    far = t_max
    stack[0] = 0
    ptr = 1
    while ptr > 0:
        ptr -= 1
        node = stack[ptr]
        if not aabb_hit(bvh, node, ray_o, inv_d, t_min, far):
            continue
        if bvh.left[node] == -1:  # leaf
            for k in range(bvh.tri_start[node], bvh.tri_end[node]):
                i = bvh.tri_indices[k]
                t, u, v = tri_intersect(tris, i, ray_o, ray_d, t_min, far)
                if t > 0 and (best_t < 0 or t < best_t):
                    best_t, best_idx, best_u, best_v = t, i, u, v
                    far = t
        else:
            stack[ptr] = bvh.right[node]
            stack[ptr + 1] = bvh.left[node]
            ptr += 2
    return best_t, best_idx, best_u, best_v

@_jit
def plane_hit(planes, i, ray_o, ray_d, t_min, t_max):
    n = vec(planes.normal, i)
    denom = dot(ray_d, n)
    if abs(denom) > 1e-6:
        t = dot(sub(vec(planes.point, i), ray_o), n) / denom
        if t_min <= t <= t_max:
            return t
    return -1.0

@_jit
def sphere_hit(spheres, i, ray_o, ray_d, t_min, t_max):
    oc = sub(ray_o, vec(spheres.center, i))
    r = float(spheres.radius[i])
    a = dot(ray_d, ray_d)
    b = 2.0 * dot(oc, ray_d)
    disc = b * b - 4 * a * (dot(oc, oc) - r * r)
    if disc >= 0:
        sqrt_d = sqrt(disc)
        t1 = (-b - sqrt_d) / (2 * a)
        t2 = (-b + sqrt_d) / (2 * a)
        if t_min <= t1 <= t_max:
            return t1
        if t_min <= t2 <= t_max:
            return t2
    return -1.0

@_jit
def scene_hit(sc, ray_o, ray_d, t_min, t_max, stack):
    """Returns (t, hit_type, obj_idx, u, v). hit_type: -1=miss, 0=triangle, 1=plane, 2=sphere."""
    best_t, best_idx, best_u, best_v = bvh_hit(sc.tris, sc.bvh, ray_o, ray_d, t_min, t_max, stack)
    best_type = 0 if best_t > 0 else -1
    for i in range(sc.n_planes):
        t = plane_hit(sc.planes, i, ray_o, ray_d, t_min, best_t if best_t > 0 else t_max)
        if t > 0 and (best_t < 0 or t < best_t):
            best_t, best_type, best_idx = t, 1, i
    for i in range(sc.n_spheres):
        t = sphere_hit(sc.spheres, i, ray_o, ray_d, t_min, best_t if best_t > 0 else t_max)
        if t > 0 and (best_t < 0 or t < best_t):
            best_t, best_type, best_idx = t, 2, i
    return best_t, best_type, best_idx, best_u, best_v


# ── Lights and materials ─────────────────────────────────────────────────────

@_jit
def sphere_cone(spheres, i, point):
    """Cone the sphere light covers from `point`: (axis, cos_max, pdf); pdf=0 from inside."""
    to_center = sub(vec(spheres.center, i), point)
    dist2 = dot(to_center, to_center)
    r2 = float(spheres.radius[i]) ** 2
    if dist2 <= r2:
        return (0.0, 0.0, 0.0), 1.0, 0.0
    cos_max = sqrt(max(0.0, 1.0 - r2 / dist2))
    return normalize(to_center), cos_max, 1.0 / (2.0 * pi * (1.0 - cos_max))

@_jit
def sphere_light_sample(spheres, i, point, r1, r2):
    """Sample a direction toward a sphere light. Returns (dir, pdf)."""
    w, cos_max, pdf = sphere_cone(spheres, i, point)
    if pdf <= 0.0:
        return w, 0.0
    uu, vv = basis(w)
    cos_t = 1.0 - r1 * (1.0 - cos_max)
    sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t))
    phi = 2.0 * pi * r2
    return normalize(combine(uu, sin_t * cos(phi), vv, sin_t * sin(phi), w, cos_t)), pdf

@_jit
def sphere_light_pdf(spheres, i, point, direction):
    """PDF of sampling `direction` toward the sphere light (0 if it misses the cone)."""
    w, cos_max, pdf = sphere_cone(spheres, i, point)
    return pdf if dot(direction, w) > cos_max else 0.0

@_jit
def fuzz_pdf(mirror, fuzz, direction):
    """PDF of blurry metal reflecting towards `direction`: the bounce aims at a random point
    on a sphere of radius `fuzz` around the end of the mirror direction."""
    b = dot(mirror, direction)
    disc = b * b - 1.0 + fuzz * fuzz
    if disc <= 0.0:
        return 0.0
    root = max(sqrt(disc), 1e-3 * fuzz)
    near, far = max(b - root, 0.0), max(b + root, 0.0)
    return (near * near + far * far) / (4.0 * pi * fuzz * root)

@_jit
def scatter(roughness, metalness, transmission, d, normal, eta, r, su1, su2):
    """Choose a branch and bounce. Returns (direction, pdf, kind, did_scatter). eta: see glass_eta()."""
    if r < transmission:  # Glass
        cos_in = min(-dot(d, normal), 1.0)
        cos2_out = 1.0 - eta * eta * (1.0 - cos_in * cos_in)  # Snell's law; negative = can't get out
        cos_out = sqrt(max(cos2_out, 0.0))
        r0 = ((1 - GLASS_IOR) / (1 + GLASS_IOR)) ** 2
        cos_air = cos_out if eta > 1.0 else cos_in  # Schlick's formula needs the angle in the air
        if cos2_out <= 0.0 or su1 < r0 + (1 - r0) * (1 - cos_air) ** 5:
            return add(d, scale(normal, 2 * cos_in)), 1.0, MIRROR, True
        return add(scale(d, eta), scale(normal, eta * cos_in - cos_out)), 1.0, MIRROR, True

    if r < transmission + metalness:  # Metal — mirror direction plus uniform sphere fuzz
        phi = 2.0 * pi * su1
        cos_t = 1.0 - 2.0 * su2
        sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t))
        fuzz = (sin_t * cos(phi), cos_t, sin_t * sin(phi))
        mirror = sub(d, scale(normal, 2 * dot(d, normal)))
        out = add(mirror, scale(fuzz, roughness))
        if roughness < FUZZ_MIN:
            return out, 1.0, MIRROR, dot(out, normal) > 0
        return out, fuzz_pdf(mirror, roughness, normalize(out)), FUZZY, dot(out, normal) > 0

    # Diffuse — cosine-weighted hemisphere (Malley's method)
    phi = 2.0 * pi * su1
    sin_t, cos_t = sqrt(su2), sqrt(max(0.0, 1.0 - su2))
    tangent, bitangent = basis(normal)
    out = combine(tangent, sin_t * cos(phi), bitangent, sin_t * sin(phi), normal, cos_t)
    return out, cos_t / pi, MATTE, True

@_jit
def glass_eta(sc, hit_type, i, point, ray_d):
    """How much glass bends this ray: 1/IOR going in, IOR coming out, 1 for a single sheet."""
    facing = 0.0  # negative = going in
    if hit_type == 0:
        facing = dot(ray_d, vec(sc.tris.normal, i)) * sc.tris.glass_side[i]
    elif hit_type == 2:
        facing = dot(ray_d, sub(point, vec(sc.spheres.center, i)))
    if facing == 0.0:
        return 1.0
    return 1.0 / GLASS_IOR if facing < 0.0 else GLASS_IOR

@_jit
def surface(sc, hit_type, i, point, ray_d, u, v):
    """Normal and material at a hit:
    (normal, colour, roughness, metalness, transmission, emission)."""
    black = (0.0, 0.0, 0.0)
    if hit_type == 0:  # triangle
        tr = sc.tris
        w = 1.0 - u - v
        if tr.has_smooth[i]:
            normal = normalize(combine(vec(tr.n0, i), w, vec(tr.n1, i), u, vec(tr.n2, i), v))
        else:
            normal = vec(tr.normal, i)
        tu = tr.uv0[i, 0] * w + tr.uv1[i, 0] * u + tr.uv2[i, 0] * v
        tv = tr.uv0[i, 1] * w + tr.uv1[i, 1] * u + tr.uv2[i, 1] * v
        if tr.tex_id[i] >= 0:
            colour = sample_texture(sc.atlas, tr.tex_id[i], tu, tv)
        else:
            colour = vec(tr.colour, i)
        emission = vec(tr.emission, i)
        if tr.emis_tex_id[i] >= 0:
            emission = mul(emission, sample_texture(sc.atlas, tr.emis_tex_id[i], tu, tv))
        rough = float(tr.roughness[i])
        metal = float(tr.metalness[i])
        trans = float(tr.transmission[i])
    else:
        if hit_type == 1:  # plane — checkerboard
            normal = vec(sc.planes.normal, i)
            even = (int(np.floor(point[0])) + int(np.floor(point[2]))) % 2 == 0
            colour = (0.8, 0.8, 0.8) if even else (0.1, 0.1, 0.1)
            mat = sc.planes.material[i]
            fuzz, power = float(sc.planes.metal_fuzz[i]), float(sc.planes.emission[i])
        else:  # sphere
            normal = normalize(sub(point, vec(sc.spheres.center, i)))
            colour = vec(sc.spheres.colour, i)
            mat = sc.spheres.material[i]
            fuzz, power = float(sc.spheres.metal_fuzz[i]), float(sc.spheres.emission[i])
        rough = fuzz if mat == 1 else 1.0
        metal = 1.0 if mat == 1 else 0.0
        trans = 1.0 if mat == 2 else 0.0
        emission = scale(colour, power) if mat == 3 else black
    if dot(ray_d, normal) > 0:  # face the ray
        normal = scale(normal, -1.0)
    return normal, colour, rough, metal, trans, emission

@_jit
def tri_area(tris, i):
    n = cross(sub(vec(tris.v1, i), vec(tris.v0, i)), sub(vec(tris.v2, i), vec(tris.v0, i)))
    return 0.5 * sqrt(dot(n, n))

@_jit
def direct_light(sc, point, normal, colour, lu1, lu2, stack):
    """Next-event estimation: MIS-weighted light arriving straight from every emitter."""
    total = (0.0, 0.0, 0.0)
    brdf = scale(colour, 1.0 / pi)

    sph = sc.spheres
    for si in range(sc.n_spheres):
        if sph.material[si] != 3:
            continue
        ldir, lpdf = sphere_light_sample(sph, si, point, lu1, lu2)
        cos_s = dot(ldir, normal)
        if lpdf <= 0.0 or cos_s <= 0.0:
            continue
        to_c = sub(vec(sph.center, si), point)
        t_max = sqrt(dot(to_c, to_c)) + float(sph.radius[si])
        _, sh_type, sh_idx, _, _ = scene_hit(sc, point, ldir, 0.001, t_max, stack)
        if sh_type == 2 and sh_idx == si:
            w = power_heuristic(lpdf, cos_s / pi)
            light = scale(vec(sph.colour, si), float(sph.emission[si]))
            total = add(total, scale(mul(brdf, light), w * cos_s / lpdf))

    tr = sc.tris
    n_lights = len(tr.light_idx)
    if n_lights > 0:
        # Pick one light triangle, then reuse the rest of lu1 for the point on it
        pick = lu1 * n_lights
        li = min(int(pick), n_lights - 1)
        s1 = sqrt(pick - li)
        b0, b1, b2 = 1.0 - s1, s1 * (1.0 - lu2), s1 * lu2
        i = tr.light_idx[li]
        to_l = sub(combine(vec(tr.v0, i), b0, vec(tr.v1, i), b1, vec(tr.v2, i), b2), point)
        dist2 = dot(to_l, to_l)
        dist = sqrt(dist2)
        ldir = scale(to_l, 1.0 / dist)
        cos_s = dot(ldir, normal)
        cos_l = abs(dot(ldir, vec(tr.normal, i)))
        if not (cos_s > 0.0 and cos_l > 1e-6):
            return total
        _, sh_type, _, _, _ = scene_hit(sc, point, ldir, 0.001, dist * 0.9999, stack)
        if sh_type == -1:
            lpdf = dist2 / (n_lights * tri_area(tr, i) * cos_l)
            light = vec(tr.emission, i)
            if tr.emis_tex_id[i] >= 0:
                tu = tr.uv0[i, 0] * b0 + tr.uv1[i, 0] * b1 + tr.uv2[i, 0] * b2
                tv = tr.uv0[i, 1] * b0 + tr.uv1[i, 1] * b1 + tr.uv2[i, 1] * b2
                light = mul(light, sample_texture(sc.atlas, tr.emis_tex_id[i], tu, tv))
            w = power_heuristic(lpdf, cos_s / pi)
            total = add(total, scale(mul(brdf, light), w * cos_s / lpdf))
    return total


# ── HDRI background, see environment.py ──────────────────────────────────────

@_jit
def env_uv(d):
    """Where a direction is in the picture, both 0 to 1."""
    return 0.5 + atan2(d[2], d[0]) / (2.0 * pi), atan2(sqrt(d[0] * d[0] + d[2] * d[2]), d[1]) / pi

@_jit
def env_view(env, d):
    """What a camera or mirror ray sees, smoothly blended between pixels."""
    h, w = env.map.shape[0], env.map.shape[1]
    u, v = env_uv(d)
    if not (u >= 0.0 and v >= 0.0):  # a broken (NaN) direction must not read outside the picture
        return (0.0, 0.0, 0.0)
    x, y = u * w - 0.5, min(max(v * h - 0.5, 0.0), h - 1.0)
    left = np.floor(x)
    x0 = (int(left) + w) % w;  x1 = (x0 + 1) % w  # the left and right edges meet
    y0 = int(y);               y1 = min(y0 + 1, h - 1)
    fx, fy = x - left, y - y0
    top = add(scale(vec(env.map[y0], x0), 1.0 - fx), scale(vec(env.map[y0], x1), fx))
    bot = add(scale(vec(env.map[y1], x0), 1.0 - fx), scale(vec(env.map[y1], x1), fx))
    return add(scale(top, 1.0 - fy), scale(bot, fy))

@_jit
def sky(sc, d, kind, prev_pdf, detour):
    """Light from a ray that left the scene."""
    if not sc.env_on:
        return background(d)
    env = sc.env
    if kind == MIRROR:
        light = env_view(env, d)
        if detour:
            limit = float(env.limit[0])
            light = (min(light[0], limit), min(light[1], limit), min(light[2], limit))
        return light
    h, w = env.pdf.shape
    u, v = env_uv(d)
    if not (u >= 0.0 and v >= 0.0):
        return (0.0, 0.0, 0.0)
    row, col = min(int(v * h), h - 1), min(int(u * w), w - 1)
    return scale(vec(env.light[row], col), power_heuristic(prev_pdf, float(env.pdf[row, col])))

@_jit
def first_above(cdf, r):
    """Index of the first entry above r. The last entry is 1, so there always is one."""
    low, high = 0, len(cdf) - 1
    while low < high:
        middle = (low + high) // 2
        if cdf[middle] > r:
            high = middle
        else:
            low = middle + 1
    return low

@_jit
def env_sample(env, r1, r2):
    """Pick a direction, preferring the bright parts of the picture. Returns (dir, row, col)."""
    h, w = env.pdf.shape
    row = first_above(env.row_cdf, r1)
    before = float(env.row_cdf[row - 1]) if row > 0 else 0.0
    down = (r1 - before) / (float(env.row_cdf[row]) - before)
    columns = env.col_cdf[row]
    col = first_above(columns, r2)
    before = float(columns[col - 1]) if col > 0 else 0.0
    along = (r2 - before) / (float(columns[col]) - before)
    # Even over the pixel's patch of the sky, so the pdf is the same everywhere in it
    y = cos(pi * row / h) * (1.0 - down) + cos(pi * (row + 1) / h) * down
    level = sqrt(max(0.0, 1.0 - y * y))
    phi = 2.0 * pi * ((col + along) / w - 0.5)
    return (level * cos(phi), y, level * sin(phi)), row, col

@_jit
def env_direct(sc, point, ray_d, normal, colour, matte, metal, fuzz, lu1, lu2, detour, stack):
    """Next-event estimation for the HDRI. matte, metal: shares of the light each part reflects."""
    env = sc.env
    ldir, row, col = env_sample(env, lu1, lu2)
    pdf = float(env.pdf[row, col])
    cos_s = dot(ldir, normal)
    if pdf <= 0.0 or cos_s <= 0.0:
        return (0.0, 0.0, 0.0)
    diffuse = matte * cos_s / pi * power_heuristic(pdf, cos_s / pi) / pdf
    gloss = 0.0
    if metal > 0.0 and fuzz >= FUZZ_MIN:
        chance = fuzz_pdf(sub(ray_d, scale(normal, 2 * dot(ray_d, normal))), fuzz, ldir)
        gloss = metal * chance * power_heuristic(pdf, chance) / pdf
    if diffuse + gloss <= 0.0 or scene_hit(sc, point, ldir, 0.001, 1e30, stack)[1] != -1:
        return (0.0, 0.0, 0.0)
    light = vec(env.light[row], col)
    shine = scale(light, gloss)
    if detour:
        limit = float(env.limit[0])
        shine = (min(shine[0], limit), min(shine[1], limit), min(shine[2], limit))
    return mul(colour, add(scale(light, diffuse), shine))


# ── Path tracing ─────────────────────────────────────────────────────────────

@_jit
def ray_colour(sc, table, ray_o, ray_d, s, seed, depth_limit, stack):
    colour = (0.0, 0.0, 0.0)
    throughput = (1.0, 1.0, 1.0)
    prev_point = ray_o
    prev_pdf = 1.0
    kind = MIRROR  # camera ray: always include emission at full weight
    detour = False  # has it bounced off anything but a mirror or glass?

    for bounce in range(depth_limit):
        t, hit_type, i, u, v = scene_hit(sc, ray_o, ray_d, 0.001, 1e30, stack)
        if hit_type == -1:
            return add(colour, mul(throughput, sky(sc, ray_d, kind, prev_pdf, detour)))

        point = add(ray_o, scale(ray_d, t))
        normal, mat_colour, rough, metal, trans, emission = surface(sc, hit_type, i, point, ray_d, u, v)

        # Emissive — MIS-weighted BRDF contribution
        if max(emission[0], emission[1], emission[2]) > 0.0:
            w = 1.0
            if kind == MATTE:
                if hit_type == 2:
                    w = power_heuristic(prev_pdf, sphere_light_pdf(sc.spheres, i, prev_point, ray_d))
                elif hit_type == 0:
                    to_l = sub(point, prev_point)
                    cos_l = abs(dot(ray_d, vec(sc.tris.normal, i)))
                    if cos_l > 1e-6:
                        lpdf = dot(to_l, to_l) / (len(sc.tris.light_idx) * tri_area(sc.tris, i) * cos_l)
                        w = power_heuristic(prev_pdf, lpdf)
            colour = add(colour, scale(mul(throughput, emission), w))
            if hit_type != 0:  # spheres and planes only glow; triangles reflect light as well
                return colour

        base = PAIR_BOUNCE_BASE + bounce * PAIRS_PER_BOUNCE
        matte_share = max(0.0, 1.0 - trans - metal)  # the chances of each branch in scatter()
        metal_share = min(metal, 1.0 - trans)
        if matte_share > 0.0 or (sc.env_on and metal_share > 0.0 and rough >= FUZZ_MIN):
            lu1, lu2 = sample_pair(table, s, base + PAIR_LIGHT, seed)
            light = (0.0, 0.0, 0.0)
            if matte_share > 0.0:
                light = scale(direct_light(sc, point, normal, mat_colour, lu1, lu2, stack), matte_share)
            if sc.env_on:
                light = add(light, env_direct(sc, point, ray_d, normal, mat_colour, matte_share, metal_share,
                                              rough, lu1, lu2, detour, stack))
            colour = add(colour, mul(throughput, light))

        r_mat, r_stop = sample_pair(table, s, base + PAIR_MATERIAL, seed)
        su1, su2 = sample_pair(table, s, base + PAIR_SCATTER, seed)
        out, pdf, kind, did_scatter = scatter(rough, metal, trans, ray_d, normal,
                                              glass_eta(sc, hit_type, i, point, ray_d), r_mat, su1, su2)
        if not did_scatter:
            break
        throughput = mul(throughput, mat_colour)
        keep = max(throughput) / ROULETTE_BELOW  # Russian roulette, see sampling.py
        if keep < 1.0:
            if r_stop >= keep:
                break
            throughput = scale(throughput, 1.0 / keep)
        prev_point, prev_pdf = point, pdf
        detour = detour or kind != MIRROR
        ray_o, ray_d = point, normalize(out)
    return colour


@_jit
def render_pixel(sc, table, j, i, seed, spp, depth_limit, cam, stack):
    """Average of all samples of one pixel."""
    total = (0.0, 0.0, 0.0)
    for s in range(spp):
        du, dv = sample_pair(table, s, PAIR_PIXEL, seed)
        pixel = add(cam.pixel00, add(scale(cam.delta_u, i + du - 0.5),
                                     scale(cam.delta_v, j + dv - 0.5)))

        # random point in the aperture disk, aimed at the focal plane
        lens_u, lens_v = sample_pair(table, s, PAIR_LENS, seed)
        angle  = lens_u * 2.0 * pi
        radius = cam.aperture * sqrt(lens_v)
        ray_o  = combine(cam.center, 1.0, cam.u, radius * cos(angle), cam.v, radius * sin(angle))
        focal  = add(cam.center, scale(normalize(sub(pixel, cam.center)), cam.focus_dist))
        ray_d  = normalize(sub(focal, ray_o))
        total  = add(total, ray_colour(sc, table, ray_o, ray_d, s, seed, depth_limit, stack))
    return scale(total, 1.0 / spp)


@njit(cache=True, error_model="numpy", parallel=True)
def render_band(fb, row0, row1, spp, depth_limit, table, seeds,
                tris, bvh, planes, n_planes, spheres, n_spheres, atlas, env, env_on,
                center, cam_u, cam_v, pixel00, delta_u, delta_v, aperture, focus_dist):
    """Render rows row0..row1 into fb. Arguments are flat because Numba cannot pass
    nested tuples into a parallel loop."""
    width = fb.shape[1]
    for p in prange((row1 - row0) * width):
        j, i = row0 + p // width, p % width
        sc = Scene(tris, bvh, planes, n_planes, spheres, n_spheres, atlas, env, env_on)
        cam = Camera(center, cam_u, cam_v, pixel00, delta_u, delta_v, aperture, focus_dist)
        stack = np.empty(BVH_STACK_SIZE, dtype=np.int32)
        colour = render_pixel(sc, table, j, i, seeds[j, i], spp, depth_limit, cam, stack)
        fb[j, i, 0], fb[j, i, 1], fb[j, i, 2] = colour


class BackendImpl(Backend):

    @property
    def steps(self):
        return -(-self.height // BAND_ROWS)  # one step per band of rows, rounded up

    def setup(self):
        pick = lambda cls, prefix: cls(*(np.ascontiguousarray(self.scene[prefix + f])
                                         for f in cls._fields))
        self.arrays = Scene(pick(Tris, "tri_"), pick(Bvh, "bvh_"),
                            pick(Planes, "plane_"), self.n_planes,
                            pick(Spheres, "sphere_"), self.n_spheres, self.scene["tex_atlas"],
                            pick(Env, "env_"), bool(self.scene["env_on"]))

    def begin(self, camera):
        self.camera = ([tuple(float(x) for x in vec) for vec in camera[:6]]
                       + [camera.aperture, camera.focus_dist])
        self.framebuffer = np.zeros((self.height, self.width, 3), dtype=np.float32)

    def step(self, i):
        row = i * BAND_ROWS
        previous = numba.set_parallel_chunksize(CHUNK_PIXELS)
        try:
            render_band(self.framebuffer, row, min(row + BAND_ROWS, self.height), self.spp,
                        self.depth_limit, self.sobol_table, self.pixel_seeds,
                        *self.arrays, *self.camera)
        finally:
            numba.set_parallel_chunksize(previous)

    def image(self):
        return self.framebuffer
