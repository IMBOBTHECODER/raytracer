"""Taichi backend: runs on most GPUs (Vulkan, CUDA, Metal).

warp_gpu.py, numba_cpu.py and native/tracer.cpp hold the same algorithm. Change all four together,
then run tests/compare_backends.py.
"""
import numpy as np
import taichi as ti
import taichi.math as tm

from ..sampling import (PAIR_BOUNCE_BASE, PAIR_LENS, PAIR_LIGHT, PAIR_MATERIAL, PAIR_PIXEL,
                        PAIR_SCATTER, PAIRS_PER_BOUNCE, ROULETTE_BELOW)
from ..scene import TEX_SIZE
from .base import Backend, BackendUnavailable

GLASS_IOR      = 1.5
FUZZ_MIN       = 0.02  # metal smoother than this counts as a mirror
BVH_STACK_SIZE = 64   # max tree depth * 2; increase if your BVH is very deep

# How a path bounced last. It decides whether light rays could have found the same light
MATTE, FUZZY, MIRROR = 0, 1, 2  # FUZZY: blurry metal. MIRROR: also glass, and a ray from the camera

# Fields filled by BackendImpl.setup(). Kernels read them as globals.
_VEC3 = ("tri_v0", "tri_v1", "tri_v2", "tri_colour", "tri_emission", "tri_normal",
         "tri_n0", "tri_n1", "tri_n2", "tex_atlas", "bvh_bbox_min", "bvh_bbox_max",
         "plane_point", "plane_normal", "sphere_center", "sphere_colour", "env_map", "env_light")
_VEC2 = ("tri_uv0", "tri_uv1", "tri_uv2")
_F32  = ("tri_roughness", "tri_metalness", "tri_transmission",
         "plane_metal_fuzz", "plane_emission",
         "sphere_radius", "sphere_metal_fuzz", "sphere_emission",
         "env_pdf", "env_row_cdf", "env_col_cdf")
_I32  = ("tri_has_smooth", "tri_tex_id", "tri_emis_tex_id", "tri_light_idx", "tri_glass_side",
         "bvh_left", "bvh_right", "bvh_tri_start", "bvh_tri_end", "bvh_tri_indices",
         "plane_material", "sphere_material")

# Python-scope numbers captured when the kernel compiles
n_planes = n_spheres = n_tri_lights = 0
env_on = 0         # 1 = there is an HDRI background, see environment.py
env_limit = 0.0
img_height = img_width = spp = depth_limit = 0
tri_light_pdf_scale = 1.0   # = 1/n_tri_lights; pre-divided so the kernel never divides by 0

framebuffer = None  # vec3 (H, W)
sobol_buf   = None  # u32  (n, 2)
pixel_seeds = None  # u32  (H, W)


@ti.func
def mix(h: ti.u32) -> ti.u32:
    """Turn a number into a well-scrambled 32-bit hash."""
    h ^= h >> 16
    h *= ti.u32(0x85ebca6b)
    h ^= h >> 13
    h *= ti.u32(0xc2b2ae35)
    return h ^ (h >> 16)

@ti.func
def owen(x: ti.u32, seed: ti.u32) -> ti.u32:
    """Owen scramble of a bit-reversed number."""
    x ^= x * ti.u32(0x3d20adea)
    x += seed
    x *= (seed >> 16) | ti.u32(1)
    x ^= x * ti.u32(0x05526c56)
    return x ^ (x * ti.u32(0x53a22864))

@ti.func
def to_unit(x: ti.u32) -> ti.f32:
    """Undo the bit reversal and scale to [0, 1). Keeps 24 bits, so it never rounds up to 1."""
    x = ((x & ti.u32(0x55555555)) << 1) | ((x >> 1) & ti.u32(0x55555555))
    x = ((x & ti.u32(0x33333333)) << 2) | ((x >> 2) & ti.u32(0x33333333))
    x = ((x & ti.u32(0x0F0F0F0F)) << 4) | ((x >> 4) & ti.u32(0x0F0F0F0F))
    x = ((x & ti.u32(0x00FF00FF)) << 8) | ((x >> 8) & ti.u32(0x00FF00FF))
    x = (x << 16) | (x >> 16)
    return ti.cast(x >> 8, ti.f32) / 16777216.0

@ti.func
def sample_pair(s: ti.i32, pair: ti.i32, pixel_seed: ti.u32):
    """2D Sobol point for sample s, shuffled and scrambled per pixel and pair (see sampling.py)."""
    h   = mix(pixel_seed ^ (ti.cast(pair + 1, ti.u32) * ti.u32(0x9E3779B9)))
    row = ti.cast(owen(sobol_buf[s, 0], h) & ti.u32(sobol_buf.shape[0] - 1), ti.i32)
    return tm.vec2(to_unit(owen(sobol_buf[row, 0], mix(h ^ ti.u32(0xA511E9B3)))),
                   to_unit(owen(sobol_buf[row, 1], mix(h ^ ti.u32(0x63D83595)))))

@ti.func
def lerp(a, b, t):
    # Blend between a and b
    return a + t * (b - a)

@ti.func
def normalize(v):
    n = v.norm()
    return v / (n if n > 1e-8 else 1.0)

@ti.func
def background(direction):
    unit_direction = direction.normalized()
    t = 0.5 * (unit_direction[1] + 1.0)
    white = tm.vec3(1.0, 1.0, 1.0)
    blue  = tm.vec3(0.5, 0.7, 1.0)
    return (1.0 - t) * white + t * blue

@ti.func
def power_heuristic(pdf_a, pdf_b):
    """Weight for sampler A: a² / (a² + b²).
    Written as a ratio because squaring overflows f32 for far-away lights (inf/inf = NaN)."""
    w = 0.0
    if pdf_a > 0.0:
        ratio = pdf_b / pdf_a
        w = 1.0 / (1.0 + ratio * ratio)
    return w

@ti.func
def aabb_hit(node_idx, ray_o, ray_d, t_min, t_max):
    """Slab test — returns True if ray hits the AABB of this node."""
    for axis in ti.static(range(3)):
        inv_d = 1.0 / ray_d[axis] if ti.abs(ray_d[axis]) > 1e-10 else 1e30
        t0 = (bvh_bbox_min[node_idx][axis] - ray_o[axis]) * inv_d
        t1 = (bvh_bbox_max[node_idx][axis] - ray_o[axis]) * inv_d
        if inv_d < 0:
            t0, t1 = t1, t0
        t_min = tm.max(t_min, t0)
        t_max = tm.min(t_max, t1)
    return t_max > t_min  # check once after all 3 axes

@ti.func
def tri_intersect(tri_idx, ray_o, ray_d, t_min, t_max):
    """Möller-Trumbore intersection. Returns (t, u, v) — t < 0 means no hit."""
    v0 = tri_v0[tri_idx]
    edge1 = tri_v1[tri_idx] - v0
    edge2 = tri_v2[tri_idx] - v0

    h = tm.cross(ray_d, edge2)
    a = tm.dot(edge1, h)

    t, u, v = -1.0, 0.0, 0.0
    if ti.abs(a) > 1e-8:          # not parallel
        f = 1.0 / a
        s = ray_o - v0
        u = f * tm.dot(s, h)
        if u >= 0.0 and u <= 1.0:
            q = tm.cross(s, edge1)
            v = f * tm.dot(ray_d, q)
            if v >= 0.0 and u + v <= 1.0:
                t_hit = f * tm.dot(edge2, q)
                if t_min <= t_hit <= t_max:
                    t = t_hit
    return t, u, v

@ti.func
def bvh_hit(ray_o, ray_d, t_min, t_max):
    """Iterative stack-based BVH traversal. Returns (t, tri_idx, u, v)."""
    best_t   = -1.0
    best_idx = -1
    best_u   = 0.0
    best_v   = 0.0

    # Fixed-size stack — stores node indices to visit
    stack     = ti.Vector([0] * BVH_STACK_SIZE, dt=ti.i32)
    stack_ptr = 0
    stack[stack_ptr] = 0  # start at root (node 0)
    stack_ptr += 1

    while stack_ptr > 0:
        stack_ptr -= 1
        node_idx = stack[stack_ptr]

        far = best_t if best_t > 0 else t_max
        if not aabb_hit(node_idx, ray_o, ray_d, t_min, far):
            continue

        if bvh_left[node_idx] == -1:  # leaf node
            for k in range(bvh_tri_start[node_idx], bvh_tri_end[node_idx]):
                tri_idx = bvh_tri_indices[k]
                t, u, v = tri_intersect(tri_idx, ray_o, ray_d, t_min, far)
                if t > 0 and (best_t < 0 or t < best_t):
                    best_t   = t
                    best_idx = tri_idx
                    best_u   = u
                    best_v   = v
                    far = best_t  # tighten bound
        else:
            # push both children — right first so left is processed first
            stack[stack_ptr] = bvh_right[node_idx]
            stack_ptr += 1
            stack[stack_ptr] = bvh_left[node_idx]
            stack_ptr += 1

    return best_t, best_idx, best_u, best_v

@ti.func
def get_normal(tri_idx, ray_d, u, v):
    n = tm.vec3(0.0)
    if tri_has_smooth[tri_idx]:
        n = (1.0 - u - v) * tri_n0[tri_idx] + u * tri_n1[tri_idx] + v * tri_n2[tri_idx]
        n = normalize(n)
    else:
        n = tri_normal[tri_idx]
    # flip if ray hits the back face
    if tm.dot(ray_d, n) > 0:
        n = -n
    return n

@ti.func
def sample_texture(tex_id, uv):
    u  = uv[0] % 1.0
    v  = 1.0 - (uv[1] % 1.0)  # flip V: UV origin is bottom-left, image origin is top-left
    x  = u * (TEX_SIZE - 1)
    y  = v * (TEX_SIZE - 1)
    x0 = int(x);  x1 = min(x0 + 1, TEX_SIZE - 1)
    y0 = int(y);  y1 = min(y0 + 1, TEX_SIZE - 1)
    fx = x - float(x0)
    fy = y - float(y0)
    c00 = tex_atlas[tex_id, y0, x0]
    c10 = tex_atlas[tex_id, y0, x1]
    c01 = tex_atlas[tex_id, y1, x0]
    c11 = tex_atlas[tex_id, y1, x1]
    return (1.0-fx)*(1.0-fy)*c00 + fx*(1.0-fy)*c10 + (1.0-fx)*fy*c01 + fx*fy*c11

@ti.func
def sphere_light_sample(sphere_idx, hit_point, r1: ti.f32, r2: ti.f32):
    """Sample a direction toward sphere light. Returns (dir, pdf); pdf=0 on degenerate.
    r1, r2 are uniform samples in [0, 1]."""
    center = sphere_center[sphere_idx]
    radius = sphere_radius[sphere_idx]
    to_center = center - hit_point
    dist2 = to_center.norm_sqr()

    light_dir = tm.vec3(0.0)
    pdf = 0.0

    if dist2 > radius * radius:
        sin2_max = radius * radius / dist2
        cos_max  = tm.sqrt(tm.max(0.0, 1.0 - sin2_max))
        solid    = 2.0 * tm.pi * (1.0 - cos_max)
        pdf      = 1.0 / solid

        w = normalize(to_center)
        up = tm.vec3(0.0, 1.0, 0.0)
        if ti.abs(w[1]) > 0.9:
            up = tm.vec3(1.0, 0.0, 0.0)
        uu = normalize(tm.cross(up, w))
        vv = tm.cross(w, uu)

        cos_t = 1.0 - r1 * (1.0 - cos_max)
        sin_t = tm.sqrt(tm.max(0.0, 1.0 - cos_t * cos_t))
        phi   = 2.0 * tm.pi * r2
        light_dir = normalize(sin_t * tm.cos(phi) * uu + sin_t * tm.sin(phi) * vv + cos_t * w)

    return light_dir, pdf


@ti.func
def sphere_light_pdf(sphere_idx, hit_point, direction):
    """PDF of sampling `direction` toward sphere light (0 if direction misses the cone)."""
    center = sphere_center[sphere_idx]
    radius = sphere_radius[sphere_idx]
    to_center = center - hit_point
    dist2 = to_center.norm_sqr()
    pdf = 0.0
    if dist2 > radius * radius:
        sin2_max = radius * radius / dist2
        cos_max  = tm.sqrt(tm.max(0.0, 1.0 - sin2_max))
        solid    = 2.0 * tm.pi * (1.0 - cos_max)
        cos_dir  = tm.dot(direction, normalize(to_center))
        if cos_dir > cos_max:
            pdf = 1.0 / solid
    return pdf


@ti.func
def glass_eta(hit_type, i, point, ray_d) -> ti.f32:
    """How much glass bends this ray: 1/IOR going in, IOR coming out, 1 for a single sheet."""
    facing = 0.0  # negative = going in
    if hit_type == 0:
        facing = tm.dot(ray_d, tri_normal[i]) * tri_glass_side[i]
    elif hit_type == 2:
        facing = tm.dot(ray_d, point - sphere_center[i])
    eta = 1.0
    if facing < 0.0:
        eta = 1.0 / GLASS_IOR
    elif facing > 0.0:
        eta = GLASS_IOR
    return eta

@ti.func
def fuzz_pdf(mirror, fuzz: ti.f32, direction) -> ti.f32:
    """PDF of blurry metal reflecting towards `direction`: the bounce aims at a random point
    on a sphere of radius `fuzz` around the end of the mirror direction."""
    b    = tm.dot(mirror, direction)
    disc = b * b - 1.0 + fuzz * fuzz
    pdf  = 0.0
    if disc > 0.0:
        root = tm.max(tm.sqrt(disc), 1e-3 * fuzz)
        near = tm.max(b - root, 0.0)
        far  = tm.max(b + root, 0.0)
        pdf  = (near * near + far * far) / (4.0 * tm.pi * fuzz * root)
    return pdf

@ti.func
def scatter(colour, roughness, metalness, transmission, ray_d, normal, eta: ti.f32,
            r: ti.f32, su1: ti.f32, su2: ti.f32):
    """Material BRDF. r picks the branch; su1, su2 pick the direction. eta: see glass_eta()."""
    scatter_dir = tm.vec3(0.0)
    attenuation = colour
    did_scatter = False
    kind = MIRROR

    pdf = 0.0

    if r < transmission:  # Glass
        cos_in   = tm.min(-tm.dot(ray_d, normal), 1.0)
        cos2_out = 1.0 - eta * eta * (1.0 - cos_in * cos_in)  # Snell's law; negative = can't get out
        cos_out  = tm.sqrt(tm.max(cos2_out, 0.0))
        r0       = ((1 - GLASS_IOR) / (1 + GLASS_IOR)) ** 2
        cos_air  = cos_out if eta > 1.0 else cos_in  # Schlick's formula needs the angle in the air
        if cos2_out <= 0.0 or su1 < r0 + (1 - r0) * (1 - cos_air) ** 5:
            scatter_dir = ray_d + 2 * cos_in * normal
        else:
            scatter_dir = eta * ray_d + (eta * cos_in - cos_out) * normal
        attenuation = colour
        pdf = 1.0
        did_scatter = True

    elif r < transmission + metalness:  # Metal — uniform sphere fuzz via su1/su2
        d = normalize(ray_d)
        mirror = d - 2 * tm.dot(d, normal) * normal
        fuzz_phi   = 2.0 * tm.pi * su1
        fuzz_cos_t = 1.0 - 2.0 * su2
        fuzz_sin_t = tm.sqrt(tm.max(0.0, 1.0 - fuzz_cos_t * fuzz_cos_t))
        reflected = mirror + roughness * tm.vec3(fuzz_sin_t * tm.cos(fuzz_phi),
                                                 fuzz_cos_t,
                                                 fuzz_sin_t * tm.sin(fuzz_phi))
        did_scatter = tm.dot(reflected, normal) > 0
        pdf = 1.0
        if roughness >= FUZZ_MIN:
            kind = FUZZY
            pdf = fuzz_pdf(mirror, roughness, normalize(reflected))
        scatter_dir = reflected

    else:  # Diffuse — cosine-weighted hemisphere via su1/su2 (Malley's method)
        diff_phi   = 2.0 * tm.pi * su1
        diff_sin_t = tm.sqrt(su2)
        diff_cos_t = tm.sqrt(1.0 - su2)
        up = tm.vec3(0.0, 1.0, 0.0)
        if ti.abs(normal[1]) > 0.9:
            up = tm.vec3(1.0, 0.0, 0.0)
        tangent   = normalize(tm.cross(up, normal))
        bitangent = tm.cross(normal, tangent)
        scatter_dir = (diff_sin_t * tm.cos(diff_phi) * tangent
                       + diff_sin_t * tm.sin(diff_phi) * bitangent
                       + diff_cos_t * normal)
        pdf = diff_cos_t / tm.pi
        kind = MATTE
        did_scatter = True

    return scatter_dir, attenuation, pdf, kind, did_scatter


@ti.func
def plane_hit(plane_idx, ray_o, ray_d, t_min, t_max):
    """Ray-plane intersection. Returns t, or -1 on miss."""
    n = plane_normal[plane_idx]
    denom = tm.dot(ray_d, n)
    t = -1.0
    if ti.abs(denom) > 1e-6:
        t_hit = tm.dot(plane_point[plane_idx] - ray_o, n) / denom
        if t_min <= t_hit and t_hit <= t_max:
            t = t_hit
    return t


@ti.func
def sphere_hit(sphere_idx, ray_o, ray_d, t_min, t_max):
    """Ray-sphere intersection. Returns t, or -1 on miss."""
    oc = ray_o - sphere_center[sphere_idx]
    a  = tm.dot(ray_d, ray_d)
    b  = 2.0 * tm.dot(oc, ray_d)
    c  = tm.dot(oc, oc) - sphere_radius[sphere_idx] ** 2
    disc = b * b - 4 * a * c
    t = -1.0
    if disc >= 0:
        sqrt_d = tm.sqrt(disc)
        t1 = (-b - sqrt_d) / (2 * a)
        t2 = (-b + sqrt_d) / (2 * a)
        if t_min <= t1 and t1 <= t_max:
            t = t1
        elif t_min <= t2 and t2 <= t_max:
            t = t2
    return t


@ti.func
def scene_hit(ray_o, ray_d, t_min, t_max):
    """Check all objects. Returns (t, hit_type, obj_idx, u, v).
    hit_type: -1=miss, 0=triangle, 1=plane, 2=sphere."""
    best_t    = -1.0
    best_type = -1
    best_idx  = -1
    best_u    = 0.0
    best_v    = 0.0

    # Triangles via BVH
    t, tri_idx, u, v = bvh_hit(ray_o, ray_d, t_min, t_max)
    if t > 0:
        best_t = t;  best_type = 0;  best_idx = tri_idx
        best_u = u;  best_v = v

    # Planes
    for i in range(n_planes):
        far = best_t if best_t > 0 else t_max
        t = plane_hit(i, ray_o, ray_d, t_min, far)
        if t > 0 and (best_t < 0 or t < best_t):
            best_t = t;  best_type = 1;  best_idx = i

    # Spheres
    for i in range(n_spheres):
        far = best_t if best_t > 0 else t_max
        t = sphere_hit(i, ray_o, ray_d, t_min, far)
        if t > 0 and (best_t < 0 or t < best_t):
            best_t = t;  best_type = 2;  best_idx = i

    return best_t, best_type, best_idx, best_u, best_v


@ti.func
def tri_area(i):
    return 0.5 * tm.cross(tri_v1[i] - tri_v0[i], tri_v2[i] - tri_v0[i]).norm()

# ── HDRI background, see environment.py ──────────────────────────────────────

@ti.func
def env_uv(d):
    """Where a direction is in the picture, both 0 to 1."""
    return tm.vec2(0.5 + ti.atan2(d[2], d[0]) / (2.0 * tm.pi),
                   ti.atan2(tm.sqrt(d[0] * d[0] + d[2] * d[2]), d[1]) / tm.pi)

@ti.func
def env_view(uv):
    """What a camera or mirror ray sees, smoothly blended between pixels."""
    h, w = env_map.shape
    x    = uv[0] * w - 0.5
    y    = tm.min(tm.max(uv[1] * h - 0.5, 0.0), h - 1.0)
    left = ti.floor(x)
    x0   = (int(left) + w) % w
    x1   = (x0 + 1) % w  # the left and right edges meet
    y0   = int(y)
    y1   = ti.min(y0 + 1, h - 1)
    fx, fy = x - left, y - y0
    top    = env_map[y0, x0] * (1.0 - fx) + env_map[y0, x1] * fx
    bottom = env_map[y1, x0] * (1.0 - fx) + env_map[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy

@ti.func
def sky(d, kind, prev_pdf: ti.f32, detour):
    """Light from a ray that left the scene."""
    light = tm.vec3(0.0)
    if ti.static(env_on == 0):
        light = background(d)
    else:
        uv = env_uv(d)
        if uv[0] >= 0.0 and uv[1] >= 0.0:  # a broken (NaN) direction must not read outside the picture
            if kind == MIRROR:
                light = env_view(uv)
                if detour:
                    light = ti.min(light, env_limit)
            else:
                h, w  = env_pdf.shape
                row   = ti.min(int(uv[1] * h), h - 1)
                col   = ti.min(int(uv[0] * w), w - 1)
                light = env_light[row, col] * power_heuristic(prev_pdf, env_pdf[row, col])
    return light

@ti.func
def env_direct(point, ray_d, normal, colour, matte: ti.f32, metal: ti.f32, fuzz: ti.f32,
               lu1: ti.f32, lu2: ti.f32, detour):
    """Next-event estimation for the HDRI: aim at a direction, preferring the bright parts of
    the picture. matte, metal: shares of the light each part reflects."""
    h, w = env_pdf.shape

    # The first entry above the random number. The last entry is 1, so there always is one
    row, high = 0, h - 1
    while row < high:
        middle = (row + high) // 2
        if env_row_cdf[middle] > lu1:
            high = middle
        else:
            row = middle + 1
    before = 0.0
    if row > 0:
        before = env_row_cdf[row - 1]
    down = (lu1 - before) / (env_row_cdf[row] - before)

    col = 0
    high = w - 1
    while col < high:
        middle = (col + high) // 2
        if env_col_cdf[row, middle] > lu2:
            high = middle
        else:
            col = middle + 1
    before = 0.0
    if col > 0:
        before = env_col_cdf[row, col - 1]
    along = (lu2 - before) / (env_col_cdf[row, col] - before)

    # Even over the pixel's patch of the sky, so the pdf is the same everywhere in it
    y     = tm.cos(tm.pi * row / h) * (1.0 - down) + tm.cos(tm.pi * (row + 1) / h) * down
    level = tm.sqrt(tm.max(0.0, 1.0 - y * y))
    phi   = 2.0 * tm.pi * ((col + along) / w - 0.5)
    ldir  = tm.vec3(level * tm.cos(phi), y, level * tm.sin(phi))

    result = tm.vec3(0.0)
    pdf    = env_pdf[row, col]
    cos_s  = tm.dot(ldir, normal)
    if pdf > 0.0 and cos_s > 0.0:
        diffuse = matte * cos_s / tm.pi * power_heuristic(pdf, cos_s / tm.pi) / pdf
        gloss   = 0.0
        if metal > 0.0 and fuzz >= FUZZ_MIN:
            chance = fuzz_pdf(ray_d - 2.0 * tm.dot(ray_d, normal) * normal, fuzz, ldir)
            gloss  = metal * chance * power_heuristic(pdf, chance) / pdf
        if diffuse + gloss > 0.0:
            _, sh_type, _, _, _ = scene_hit(point, ldir, 0.001, 1e30)
            if sh_type == -1:
                light = env_light[row, col]
                shine = light * gloss
                if detour:
                    shine = ti.min(shine, env_limit)
                result = colour * (light * diffuse + shine)
    return result


@ti.func
def ray_colour(ray_o, ray_d, sample_idx: ti.i32, pixel_seed: ti.u32):
    colour     = tm.vec3(0.0)
    throughput = tm.vec3(1.0)
    prev_hit_point = ray_o
    prev_brdf_pdf  = 1.0
    kind   = MIRROR  # camera ray has no BRDF; treat like delta — always include emission
    detour = False   # has it bounced off anything but a mirror or glass?

    for bounce in range(depth_limit):
        t, hit_type, obj_idx, u, v = scene_hit(ray_o, ray_d, 0.001, 1e30)

        if hit_type == -1:
            colour += throughput * sky(ray_d, kind, prev_brdf_pdf, detour)
            break

        hit_point = ray_o + t * ray_d

        # ── Normal ───────────────────────────────────────────────────────────
        normal = tm.vec3(0.0)
        if hit_type == 0:  # triangle
            normal = get_normal(obj_idx, ray_d, u, v)
        elif hit_type == 1:  # plane
            normal = plane_normal[obj_idx]
            if tm.dot(ray_d, normal) > 0:
                normal = -normal
        else:  # sphere
            normal = normalize(hit_point - sphere_center[obj_idx])
            if tm.dot(ray_d, normal) > 0:
                normal = -normal

        # ── Material lookup ──────────────────────────────────────────────────
        mat_colour    = tm.vec3(0.0)
        mat_roughness = 1.0
        mat_metalness = 0.0
        mat_trans     = 0.0
        mat_emission  = tm.vec3(0.0)

        if hit_type == 0:  # triangle
            uv = tri_uv0[obj_idx] * (1.0 - u - v) + tri_uv1[obj_idx] * u + tri_uv2[obj_idx] * v
            tid = tri_tex_id[obj_idx]
            if tid >= 0:
                mat_colour = sample_texture(tid, uv)
            else:
                mat_colour = tri_colour[obj_idx]
            mat_roughness = tri_roughness[obj_idx]
            mat_metalness = tri_metalness[obj_idx]
            mat_trans     = tri_transmission[obj_idx]
            mat_emission  = tri_emission[obj_idx]
            etid = tri_emis_tex_id[obj_idx]
            if etid >= 0:
                mat_emission = mat_emission * sample_texture(etid, uv)
        elif hit_type == 1:  # plane — checkerboard diffuse
            cx = int(hit_point[0]) if hit_point[0] >= 0 else int(hit_point[0]) - 1
            cz = int(hit_point[2]) if hit_point[2] >= 0 else int(hit_point[2]) - 1
            if (cx + cz) % 2 == 0:
                mat_colour = tm.vec3(0.8, 0.8, 0.8)
            else:
                mat_colour = tm.vec3(0.1, 0.1, 0.1)
            smat = plane_material[obj_idx]
            mat_roughness = plane_metal_fuzz[obj_idx] if smat == 1 else 1.0
            mat_metalness = 1.0 if smat == 1 else 0.0
            mat_trans     = 1.0 if smat == 2 else 0.0
            mat_emission  = mat_colour * plane_emission[obj_idx] if smat == 3 else tm.vec3(0.0)
        else:  # sphere
            mat_colour    = sphere_colour[obj_idx]
            smat          = sphere_material[obj_idx]
            mat_roughness = sphere_metal_fuzz[obj_idx] if smat == 1 else 1.0
            mat_metalness = 1.0 if smat == 1 else 0.0
            mat_trans     = 1.0 if smat == 2 else 0.0
            mat_emission  = mat_colour * sphere_emission[obj_idx] if smat == 3 else tm.vec3(0.0)

        # ── Emissive — MIS-weighted BRDF contribution ────────────────────────
        if mat_emission.max() > 0.0:
            w_brdf = 1.0
            if kind == MATTE:
                if hit_type == 2:  # sphere — NEE counterpart exists
                    lpdf   = sphere_light_pdf(obj_idx, prev_hit_point, ray_d)
                    w_brdf = power_heuristic(prev_brdf_pdf, lpdf)
                elif hit_type == 0:  # triangle — find its solid-angle PDF for MIS
                    dist_sq = (hit_point - prev_hit_point).norm_sqr()
                    cos_l   = ti.abs(tm.dot(-ray_d, tri_normal[obj_idx]))
                    if cos_l > 1e-6:
                        lpdf   = dist_sq * tri_light_pdf_scale / (tri_area(obj_idx) * cos_l)
                        w_brdf = power_heuristic(prev_brdf_pdf, lpdf)
            colour += throughput * w_brdf * mat_emission
            if hit_type != 0:  # spheres and planes only glow; triangles reflect light as well
                break

        base = PAIR_BOUNCE_BASE + bounce * PAIRS_PER_BOUNCE  # sample pairs of this bounce

        # ── Direct light sampling (NEE) ──────────────────────────────────────
        matte = tm.max(0.0, 1.0 - mat_trans - mat_metalness)  # the chances of each branch in scatter()
        metal = tm.min(mat_metalness, 1.0 - mat_trans)
        lu1, lu2 = sample_pair(sample_idx, base + PAIR_LIGHT, pixel_seed)
        if ti.static(env_on != 0):
            if matte > 0.0 or (metal > 0.0 and mat_roughness >= FUZZ_MIN):
                colour += throughput * env_direct(hit_point, ray_d, normal, mat_colour, matte, metal,
                                                  mat_roughness, lu1, lu2, detour)
        if matte > 0.0:
            diffuse_brdf = matte * mat_colour / tm.pi
            for si in range(n_spheres):
                if sphere_material[si] == 3:
                    light_dir, lpdf = sphere_light_sample(si, hit_point, lu1, lu2)
                    if lpdf > 0.0:
                        cos_t = tm.dot(light_dir, normal)
                        if cos_t > 0.0:
                            t_max = (sphere_center[si] - hit_point).norm() + sphere_radius[si]
                            sh_t, sh_type, sh_idx, _, _ = scene_hit(hit_point, light_dir, 0.001, t_max)
                            if sh_type == 2 and sh_idx == si:
                                light_emission = sphere_colour[si] * sphere_emission[si]
                                brdf_pdf_for_light_dir = cos_t / tm.pi
                                w_light = power_heuristic(lpdf, brdf_pdf_for_light_dir)
                                colour += throughput * w_light * diffuse_brdf * cos_t * light_emission / lpdf

            # ── Triangle area-light NEE ───────────────────────────────────────
            if n_tri_lights > 0:
                # Pick one light triangle, then reuse the rest of lu1 for the point on it
                pick     = lu1 * n_tri_lights
                li       = ti.min(int(pick), n_tri_lights - 1)
                tidx     = tri_light_idx[li]
                lv0      = tri_v0[tidx];  lv1 = tri_v1[tidx];  lv2 = tri_v2[tidx]
                sqrt_lu1 = tm.sqrt(pick - li)
                lp       = ((1.0 - sqrt_lu1) * lv0
                            + sqrt_lu1 * (1.0 - lu2) * lv1
                            + sqrt_lu1 * lu2           * lv2)
                to_l     = lp - hit_point
                dist2    = to_l.norm_sqr()
                dist     = tm.sqrt(dist2)
                ldir     = to_l / dist
                cos_s    = tm.dot(ldir, normal)
                cos_l    = ti.abs(tm.dot(-ldir, tri_normal[tidx]))
                if cos_s > 0.0 and cos_l > 1e-6:
                    area  = tri_area(tidx)
                    lpdf  = dist2 * tri_light_pdf_scale / (area * cos_l)
                    sh_t, sh_type, sh_idx, _, _ = scene_hit(hit_point, ldir, 0.001, dist * 0.9999)
                    if sh_type == -1:
                        lem  = tri_emission[tidx]
                        letid = tri_emis_tex_id[tidx]
                        if letid >= 0:
                            luv = ((1.0 - sqrt_lu1)          * tri_uv0[tidx]
                                   + sqrt_lu1 * (1.0 - lu2)  * tri_uv1[tidx]
                                   + sqrt_lu1 * lu2           * tri_uv2[tidx])
                            lem = lem * sample_texture(letid, luv)
                        brdf_pdf = cos_s / tm.pi
                        w        = power_heuristic(lpdf, brdf_pdf)
                        colour  += throughput * w * diffuse_brdf * cos_s * lem / lpdf

        # ── BRDF scatter ──────────────────────────────────────────────────────
        r_mat, r_stop = sample_pair(sample_idx, base + PAIR_MATERIAL, pixel_seed)
        su1, su2 = sample_pair(sample_idx, base + PAIR_SCATTER, pixel_seed)

        scatter_dir, attenuation, brdf_pdf, kind, did_scatter = scatter(
            mat_colour, mat_roughness, mat_metalness, mat_trans, ray_d, normal,
            glass_eta(hit_type, obj_idx, hit_point, ray_d),
            r_mat, su1, su2
        )

        if not did_scatter:
            break

        throughput *= attenuation
        keep = throughput.max() / ROULETTE_BELOW  # Russian roulette, see sampling.py
        if keep < 1.0:
            if r_stop >= keep:
                break
            throughput /= keep
        prev_hit_point = hit_point
        detour = detour or kind != MIRROR
        prev_brdf_pdf  = brdf_pdf
        ray_o = hit_point
        ray_d = normalize(scatter_dir)
    return colour


@ti.kernel
def render_sample(s: ti.i32, camera_center: tm.vec3, u: tm.vec3, v: tm.vec3,
                  pixel00_loc: tm.vec3, pixel_delta_u: tm.vec3, pixel_delta_v: tm.vec3,
                  aperture: ti.f32, focus_dist: ti.f32):
    """Add sample `s` of every pixel to the framebuffer.
    The camera is passed in: plain Python values a kernel reads are frozen when it compiles."""
    for j, i in ti.ndrange(img_height, img_width):
        pseed = pixel_seeds[j, i]
        sample_du, sample_dv = sample_pair(s, PAIR_PIXEL, pseed)

        # 3D position of this sample on the viewport
        pixel_center = (pixel00_loc + (i + sample_du - 0.5) * pixel_delta_u
                        + (j + sample_dv - 0.5) * pixel_delta_v)

        # random point in the aperture disk
        lens_u, lens_v = sample_pair(s, PAIR_LENS, pseed)
        angle  = lens_u * 2.0 * tm.pi
        radius = tm.sqrt(lens_v)
        ray_o  = camera_center + aperture * radius * (tm.cos(angle) * u + tm.sin(angle) * v)

        # aim from the lens point at the focal plane
        focal_point = camera_center + focus_dist * normalize(pixel_center - camera_center)
        framebuffer[j, i] += ray_colour(ray_o, normalize(focal_point - ray_o), s, pseed)


class BackendImpl(Backend):

    def check(self):
        ti.init(arch=ti.gpu)
        if ti.cfg.arch in (ti.x64, ti.arm64):  # Taichi quietly drops to its own CPU mode
            ti.reset()
            raise BackendUnavailable("no usable GPU")

    def setup(self):
        g = globals()  # Taichi kernels read fields as module globals
        g.update(n_planes=self.n_planes, n_spheres=self.n_spheres, n_tri_lights=self.n_tri_lights,
                 env_on=int(self.scene["env_on"]), env_limit=float(self.scene["env_limit"][0]),
                 tri_light_pdf_scale=1.0 / max(self.n_tri_lights, 1),
                 img_height=self.height, img_width=self.width,
                 spp=self.spp, depth_limit=self.depth_limit)

        for names, make in (
            (_VEC3, lambda shape: ti.Vector.field(3, dtype=ti.f32, shape=shape[:-1])),
            (_VEC2, lambda shape: ti.Vector.field(2, dtype=ti.f32, shape=shape[:-1])),
            (_F32,  lambda shape: ti.field(dtype=ti.f32, shape=shape)),
            (_I32,  lambda shape: ti.field(dtype=ti.i32, shape=shape)),
        ):
            for name in names:
                data = self.scene[name]
                if len(data) == 0:  # Taichi disallows empty fields (no emissive triangles)
                    data = np.zeros((1,) + data.shape[1:], dtype=data.dtype)
                g[name] = make(data.shape)
                g[name].from_numpy(data)

        size = (self.height, self.width)
        g["framebuffer"] = ti.Vector.field(3, dtype=ti.f32, shape=size)
        g["sobol_buf"]   = ti.field(dtype=ti.u32, shape=self.sobol_table.shape)
        g["pixel_seeds"] = ti.field(dtype=ti.u32, shape=size)
        sobol_buf.from_numpy(self.sobol_table)
        pixel_seeds.from_numpy(self.pixel_seeds)

    def begin(self, camera):
        self.camera = ([tm.vec3(*(float(x) for x in vec)) for vec in camera[:6]]
                       + [camera.aperture, camera.focus_dist])
        framebuffer.fill(0.0)

    def step(self, i):
        render_sample(i, *self.camera)
        ti.sync()

    def image(self):
        return framebuffer.to_numpy() / self.spp

    def close(self):
        ti.reset()
