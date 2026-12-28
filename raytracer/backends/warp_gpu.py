"""Warp backend: for NVIDIA GPUs, using Warp's built-in ray-mesh BVH.

taichi_gpu.py, numba_cpu.py and native/tracer.cpp hold the same algorithm. Change all four together,
then run tests/compare_backends.py.

Warp notes: types are strict (no int/float mixing), and a variable that changes inside
a loop must start as float(...), int(...) or wp.vec3(...) rather than a bare literal.
"""
import time

import numpy as np
import warp as wp

from ..sampling import (PAIR_BOUNCE_BASE, PAIR_LENS, PAIR_LIGHT, PAIR_MATERIAL, PAIR_PIXEL,
                        PAIR_SCATTER, PAIRS_PER_BOUNCE, ROULETTE_BELOW)
from ..scene import TEX_SIZE
from .base import Backend, BackendUnavailable

wp.config.log_level = wp.LOG_ERROR  # hide the start-up banner
wp.set_module_options({"enable_backward": False})  # no gradients needed; compiles faster

PI    = float(np.pi)
GLASS_IOR = 1.5
T_MIN = 0.001   # ignore hits closer than this, so a bounce can't hit its own surface
T_MAX = 1e30
MAX_POLL_SECONDS = 20

MISS, TRIANGLE, PLANE, SPHERE = -1, 0, 1, 2

# How a path bounced last. It decides whether light rays could have found the same light
MATTE, FUZZY, MIRROR = 0, 1, 2  # FUZZY: blurry metal. MIRROR: also glass, and a ray from the camera
FUZZ_MIN = 0.02  # metal smoother than this counts as a mirror


@wp.struct
class Scene:
    mesh: wp.uint64
    n_planes: int
    n_spheres: int
    n_tri_lights: int

    tri_v0: wp.array(dtype=wp.vec3)
    tri_v1: wp.array(dtype=wp.vec3)
    tri_v2: wp.array(dtype=wp.vec3)
    tri_normal: wp.array(dtype=wp.vec3)
    tri_n0: wp.array(dtype=wp.vec3)
    tri_n1: wp.array(dtype=wp.vec3)
    tri_n2: wp.array(dtype=wp.vec3)
    tri_has_smooth: wp.array(dtype=wp.int32)
    tri_colour: wp.array(dtype=wp.vec3)
    tri_roughness: wp.array(dtype=float)
    tri_metalness: wp.array(dtype=float)
    tri_transmission: wp.array(dtype=float)
    tri_emission: wp.array(dtype=wp.vec3)
    tri_uv0: wp.array(dtype=wp.vec2)
    tri_uv1: wp.array(dtype=wp.vec2)
    tri_uv2: wp.array(dtype=wp.vec2)
    tri_tex_id: wp.array(dtype=wp.int32)
    tri_emis_tex_id: wp.array(dtype=wp.int32)
    tri_light_idx: wp.array(dtype=wp.int32)
    tri_glass_side: wp.array(dtype=wp.int32)
    tex_atlas: wp.array(dtype=wp.vec3, ndim=3)

    plane_point: wp.array(dtype=wp.vec3)
    plane_normal: wp.array(dtype=wp.vec3)
    plane_material: wp.array(dtype=wp.int32)
    plane_metal_fuzz: wp.array(dtype=float)
    plane_emission: wp.array(dtype=float)

    sphere_center: wp.array(dtype=wp.vec3)
    sphere_radius: wp.array(dtype=float)
    sphere_colour: wp.array(dtype=wp.vec3)
    sphere_material: wp.array(dtype=wp.int32)
    sphere_metal_fuzz: wp.array(dtype=float)
    sphere_emission: wp.array(dtype=float)

    env_on: int  # HDRI background, see environment.py
    env_map: wp.array(dtype=wp.vec3, ndim=2)
    env_light: wp.array(dtype=wp.vec3, ndim=2)
    env_pdf: wp.array(dtype=float, ndim=2)
    env_row_cdf: wp.array(dtype=float)
    env_col_cdf: wp.array(dtype=float, ndim=2)
    env_limit: wp.array(dtype=float)


@wp.struct
class Camera:
    center: wp.vec3
    u: wp.vec3
    v: wp.vec3
    pixel00: wp.vec3
    delta_u: wp.vec3
    delta_v: wp.vec3
    aperture: float
    focus_dist: float


@wp.struct
class Hit:
    t: float
    kind: int   # MISS, TRIANGLE, PLANE or SPHERE
    index: int
    u: float
    v: float


@wp.struct
class Surface:
    normal: wp.vec3
    colour: wp.vec3
    roughness: float
    metalness: float
    transmission: float
    emission: wp.vec3
    glass_eta: float  # how much glass bends this ray: 1/IOR going in, IOR coming out, 1 for a single sheet


@wp.struct
class LightSample:
    direction: wp.vec3
    pdf: float


@wp.struct
class Bounce:
    direction: wp.vec3
    pdf: float
    kind: int  # MATTE, FUZZY or MIRROR
    scattered: bool


# ── Sampling and shading helpers ─────────────────────────────────────────────

@wp.func
def mix(x: wp.uint32) -> wp.uint32:
    """Turn a number into a well-scrambled 32-bit hash."""
    h = x ^ (x >> wp.uint32(16))
    h = h * wp.uint32(0x85ebca6b)
    h = h ^ (h >> wp.uint32(13))
    h = h * wp.uint32(0xc2b2ae35)
    return h ^ (h >> wp.uint32(16))


@wp.func
def owen(value: wp.uint32, seed: wp.uint32) -> wp.uint32:
    """Owen scramble of a bit-reversed number."""
    x = value ^ (value * wp.uint32(0x3d20adea))
    x = x + seed
    x = x * ((seed >> wp.uint32(16)) | wp.uint32(1))
    x = x ^ (x * wp.uint32(0x05526c56))
    return x ^ (x * wp.uint32(0x53a22864))


@wp.func
def to_unit(value: wp.uint32) -> float:
    """Undo the bit reversal and scale to [0, 1). Keeps 24 bits, so it never rounds up to 1."""
    x = ((value & wp.uint32(0x55555555)) << wp.uint32(1)) | ((value >> wp.uint32(1)) & wp.uint32(0x55555555))
    x = ((x & wp.uint32(0x33333333)) << wp.uint32(2)) | ((x >> wp.uint32(2)) & wp.uint32(0x33333333))
    x = ((x & wp.uint32(0x0F0F0F0F)) << wp.uint32(4)) | ((x >> wp.uint32(4)) & wp.uint32(0x0F0F0F0F))
    x = ((x & wp.uint32(0x00FF00FF)) << wp.uint32(8)) | ((x >> wp.uint32(8)) & wp.uint32(0x00FF00FF))
    x = (x << wp.uint32(16)) | (x >> wp.uint32(16))
    return float(x >> wp.uint32(8)) / 16777216.0


@wp.func
def sample_pair(table: wp.array2d(dtype=wp.uint32), s: int, pair: int, seed: wp.uint32) -> wp.vec2:
    """2D Sobol point for sample s, shuffled and scrambled per pixel and pair (see sampling.py)."""
    h = mix(seed ^ (wp.uint32(pair + 1) * wp.uint32(0x9E3779B9)))
    row = int(owen(table[s, 0], h) & wp.uint32(table.shape[0] - 1))
    return wp.vec2(to_unit(owen(table[row, 0], mix(h ^ wp.uint32(0xA511E9B3)))),
                   to_unit(owen(table[row, 1], mix(h ^ wp.uint32(0x63D83595)))))


@wp.func
def background(d: wp.vec3) -> wp.vec3:
    t = 0.5 * (d[1] + 1.0)
    return wp.vec3(1.0 - 0.5 * t, 1.0 - 0.3 * t, 1.0)


@wp.func
def power_heuristic(pdf_a: float, pdf_b: float) -> float:
    """Weight for sampler A: a² / (a² + b²), written as a ratio to avoid overflow."""
    if pdf_a <= 0.0:
        return 0.0
    ratio = pdf_b / pdf_a
    return 1.0 / (1.0 + ratio * ratio)


@wp.func
def tangent_to(w: wp.vec3) -> wp.vec3:
    """A unit vector perpendicular to unit vector w."""
    up = wp.vec3(0.0, 1.0, 0.0)
    if wp.abs(w[1]) > 0.9:
        up = wp.vec3(1.0, 0.0, 0.0)
    return wp.normalize(wp.cross(up, w))


@wp.func
def sample_texture(atlas: wp.array(dtype=wp.vec3, ndim=3), tex_id: int, uv: wp.vec2) -> wp.vec3:
    last = TEX_SIZE - 1
    x = (uv[0] - wp.floor(uv[0])) * float(last)
    y = (1.0 - (uv[1] - wp.floor(uv[1]))) * float(last)  # UV origin is bottom-left, image top-left
    x0 = int(x)
    y0 = int(y)
    x1 = wp.min(x0 + 1, last)
    y1 = wp.min(y0 + 1, last)
    fx = x - float(x0)
    fy = y - float(y0)
    top = atlas[tex_id, y0, x0] * (1.0 - fx) + atlas[tex_id, y0, x1] * fx
    bottom = atlas[tex_id, y1, x0] * (1.0 - fx) + atlas[tex_id, y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


# ── Intersection ─────────────────────────────────────────────────────────────

@wp.func
def plane_hit(sc: Scene, i: int, ray_o: wp.vec3, ray_d: wp.vec3, t_max: float) -> float:
    n = sc.plane_normal[i]
    denom = wp.dot(ray_d, n)
    if wp.abs(denom) > 1e-6:
        t = wp.dot(sc.plane_point[i] - ray_o, n) / denom
        if t >= T_MIN and t <= t_max:
            return t
    return -1.0


@wp.func
def sphere_hit(sc: Scene, i: int, ray_o: wp.vec3, ray_d: wp.vec3, t_max: float) -> float:
    oc = ray_o - sc.sphere_center[i]
    r = sc.sphere_radius[i]
    a = wp.dot(ray_d, ray_d)
    b = 2.0 * wp.dot(oc, ray_d)
    disc = b * b - 4.0 * a * (wp.dot(oc, oc) - r * r)
    if disc >= 0.0:
        root = wp.sqrt(disc)
        t1 = (-b - root) / (2.0 * a)
        t2 = (-b + root) / (2.0 * a)
        if t1 >= T_MIN and t1 <= t_max:
            return t1
        if t2 >= T_MIN and t2 <= t_max:
            return t2
    return -1.0


@wp.func
def scene_hit(sc: Scene, ray_o: wp.vec3, ray_d: wp.vec3, t_max: float) -> Hit:
    """Nearest hit between T_MIN and t_max."""
    hit = Hit()
    hit.t = t_max
    hit.kind = MISS
    hit.index = -1

    # Warp has no minimum distance, so start the ray T_MIN further along
    query = wp.mesh_query_ray(sc.mesh, ray_o + ray_d * T_MIN, ray_d, t_max - T_MIN)
    if query.result:
        hit.t = query.t + T_MIN
        hit.kind = TRIANGLE
        hit.index = query.face
        # Warp weights the corners (u, v, 1-u-v); the rest of the code uses (1-u-v, u, v)
        hit.u = query.v
        hit.v = 1.0 - query.u - query.v

    for i in range(sc.n_planes):
        t = plane_hit(sc, i, ray_o, ray_d, hit.t)
        if t > 0.0:
            hit.t = t
            hit.kind = PLANE
            hit.index = i
    for i in range(sc.n_spheres):
        t = sphere_hit(sc, i, ray_o, ray_d, hit.t)
        if t > 0.0:
            hit.t = t
            hit.kind = SPHERE
            hit.index = i
    return hit


# ── Lights and materials ─────────────────────────────────────────────────────

@wp.func
def sphere_cone_cos(sc: Scene, i: int, point: wp.vec3) -> float:
    """Cosine of the half-angle the sphere light covers from `point`; 2 if inside it."""
    to_center = sc.sphere_center[i] - point
    dist2 = wp.dot(to_center, to_center)
    r2 = sc.sphere_radius[i] * sc.sphere_radius[i]
    if dist2 <= r2:
        return 2.0
    return wp.sqrt(wp.max(0.0, 1.0 - r2 / dist2))


@wp.func
def sphere_light_sample(sc: Scene, i: int, point: wp.vec3, r1: float, r2: float) -> LightSample:
    """Sample a direction toward a sphere light; pdf=0 from inside it."""
    out = LightSample()
    cos_max = sphere_cone_cos(sc, i, point)
    if cos_max > 1.0:
        return out
    w = wp.normalize(sc.sphere_center[i] - point)
    uu = tangent_to(w)
    vv = wp.cross(w, uu)
    cos_t = 1.0 - r1 * (1.0 - cos_max)
    sin_t = wp.sqrt(wp.max(0.0, 1.0 - cos_t * cos_t))
    phi = 2.0 * PI * r2
    out.direction = wp.normalize(uu * (sin_t * wp.cos(phi)) + vv * (sin_t * wp.sin(phi)) + w * cos_t)
    out.pdf = 1.0 / (2.0 * PI * (1.0 - cos_max))
    return out


@wp.func
def sphere_light_pdf(sc: Scene, i: int, point: wp.vec3, direction: wp.vec3) -> float:
    """PDF of sampling `direction` toward the sphere light (0 if it misses the cone)."""
    cos_max = sphere_cone_cos(sc, i, point)
    if wp.dot(direction, wp.normalize(sc.sphere_center[i] - point)) > cos_max:
        return 1.0 / (2.0 * PI * (1.0 - cos_max))
    return 0.0


@wp.func
def fuzz_pdf(mirror: wp.vec3, fuzz: float, direction: wp.vec3) -> float:
    """PDF of blurry metal reflecting towards `direction`: the bounce aims at a random point
    on a sphere of radius `fuzz` around the end of the mirror direction."""
    b = wp.dot(mirror, direction)
    disc = b * b - 1.0 + fuzz * fuzz
    if disc <= 0.0:
        return 0.0
    root = wp.max(wp.sqrt(disc), 0.001 * fuzz)
    near = wp.max(b - root, 0.0)
    far = wp.max(b + root, 0.0)
    return (near * near + far * far) / (4.0 * PI * fuzz * root)


@wp.func
def scatter(sf: Surface, d: wp.vec3, r: float, su1: float, su2: float) -> Bounce:
    """Choose a material branch with r and a direction with su1, su2."""
    out = Bounce()
    out.pdf = 1.0
    out.kind = MIRROR
    out.scattered = True
    phi = 2.0 * PI * su1

    if r < sf.transmission:  # Glass
        eta = sf.glass_eta
        cos_in = wp.min(-wp.dot(d, sf.normal), 1.0)
        cos2_out = 1.0 - eta * eta * (1.0 - cos_in * cos_in)  # Snell's law; negative = can't get out
        cos_out = wp.sqrt(wp.max(cos2_out, 0.0))
        r0 = (1.0 - GLASS_IOR) / (1.0 + GLASS_IOR)
        r0 = r0 * r0
        m = 1.0 - cos_in
        if eta > 1.0:
            m = 1.0 - cos_out  # Schlick's formula needs the angle in the air
        if cos2_out <= 0.0 or su1 < r0 + (1.0 - r0) * m * m * m * m * m:
            out.direction = d + sf.normal * (2.0 * cos_in)
        else:
            out.direction = d * eta + sf.normal * (eta * cos_in - cos_out)
        return out

    if r < sf.transmission + sf.metalness:  # Metal — mirror direction plus uniform sphere fuzz
        cos_t = 1.0 - 2.0 * su2
        sin_t = wp.sqrt(wp.max(0.0, 1.0 - cos_t * cos_t))
        fuzz = wp.vec3(sin_t * wp.cos(phi), cos_t, sin_t * wp.sin(phi))
        mirror = d - sf.normal * (2.0 * wp.dot(d, sf.normal))
        out.direction = mirror + fuzz * sf.roughness
        if sf.roughness >= FUZZ_MIN:
            out.kind = FUZZY
            out.pdf = fuzz_pdf(mirror, sf.roughness, wp.normalize(out.direction))
        out.scattered = wp.dot(out.direction, sf.normal) > 0.0
        return out

    # Diffuse — cosine-weighted hemisphere (Malley's method)
    sin_d = wp.sqrt(su2)
    cos_d = wp.sqrt(wp.max(0.0, 1.0 - su2))
    tangent = tangent_to(sf.normal)
    bitangent = wp.cross(sf.normal, tangent)
    out.direction = tangent * (sin_d * wp.cos(phi)) + bitangent * (sin_d * wp.sin(phi)) + sf.normal * cos_d
    out.pdf = cos_d / PI
    out.kind = MATTE
    return out


@wp.func
def simple_material(sf: Surface, material: int, fuzz: float, power: float) -> Surface:
    """Fill in a plane's or sphere's material: 1=metal, 2=glass, 3=emissive, else diffuse."""
    out = sf
    out.roughness = 1.0
    if material == 1:
        out.metalness = 1.0
        out.roughness = fuzz
    if material == 2:
        out.transmission = 1.0
    if material == 3:
        out.emission = sf.colour * power
    return out


@wp.func
def surface_at(sc: Scene, hit: Hit, point: wp.vec3, ray_d: wp.vec3) -> Surface:
    sf = Surface()
    i = hit.index
    facing = float(0.0)  # negative = going into glass
    if hit.kind == TRIANGLE:
        w = 1.0 - hit.u - hit.v
        sf.normal = sc.tri_normal[i]
        if sc.tri_has_smooth[i] != 0:
            sf.normal = wp.normalize(sc.tri_n0[i] * w + sc.tri_n1[i] * hit.u + sc.tri_n2[i] * hit.v)
        uv = sc.tri_uv0[i] * w + sc.tri_uv1[i] * hit.u + sc.tri_uv2[i] * hit.v
        sf.colour = sc.tri_colour[i]
        if sc.tri_tex_id[i] >= 0:
            sf.colour = sample_texture(sc.tex_atlas, sc.tri_tex_id[i], uv)
        sf.emission = sc.tri_emission[i]
        if sc.tri_emis_tex_id[i] >= 0:
            sf.emission = wp.cw_mul(sf.emission, sample_texture(sc.tex_atlas, sc.tri_emis_tex_id[i], uv))
        sf.roughness = sc.tri_roughness[i]
        sf.metalness = sc.tri_metalness[i]
        sf.transmission = sc.tri_transmission[i]
        facing = wp.dot(ray_d, sc.tri_normal[i]) * float(sc.tri_glass_side[i])
    elif hit.kind == PLANE:  # checkerboard
        sf.normal = sc.plane_normal[i]
        cell = wp.floor(point[0]) + wp.floor(point[2])
        shade = 0.8
        if cell - 2.0 * wp.floor(cell * 0.5) > 0.5:  # odd cell
            shade = 0.1
        sf.colour = wp.vec3(shade, shade, shade)
        sf = simple_material(sf, sc.plane_material[i], sc.plane_metal_fuzz[i], sc.plane_emission[i])
    else:
        sf.normal = wp.normalize(point - sc.sphere_center[i])
        facing = wp.dot(ray_d, sf.normal)
        sf.colour = sc.sphere_colour[i]
        sf = simple_material(sf, sc.sphere_material[i], sc.sphere_metal_fuzz[i], sc.sphere_emission[i])
    sf.glass_eta = 1.0
    if facing < 0.0:
        sf.glass_eta = 1.0 / GLASS_IOR
    elif facing > 0.0:
        sf.glass_eta = GLASS_IOR
    if wp.dot(ray_d, sf.normal) > 0.0:  # face the ray
        sf.normal = -sf.normal
    return sf


@wp.func
def tri_light_pdf(sc: Scene, i: int, dist2: float, cos_l: float) -> float:
    """Chance of picking light triangle i and then this direction."""
    area = 0.5 * wp.length(wp.cross(sc.tri_v1[i] - sc.tri_v0[i], sc.tri_v2[i] - sc.tri_v0[i]))
    return dist2 / (float(sc.n_tri_lights) * area * cos_l)


@wp.func
def direct_light(sc: Scene, point: wp.vec3, sf: Surface, lu1: float, lu2: float) -> wp.vec3:
    """Next-event estimation: MIS-weighted light arriving straight from every emitter."""
    total = wp.vec3(0.0, 0.0, 0.0)
    brdf = sf.colour / PI

    for si in range(sc.n_spheres):
        if sc.sphere_material[si] == 3:
            ls = sphere_light_sample(sc, si, point, lu1, lu2)
            cos_s = wp.dot(ls.direction, sf.normal)
            if ls.pdf > 0.0 and cos_s > 0.0:
                t_max = wp.length(sc.sphere_center[si] - point) + sc.sphere_radius[si]
                shadow = scene_hit(sc, point, ls.direction, t_max)
                if shadow.kind == SPHERE and shadow.index == si:
                    light = sc.sphere_colour[si] * sc.sphere_emission[si]
                    weight = power_heuristic(ls.pdf, cos_s / PI)
                    total = total + wp.cw_mul(brdf, light) * (weight * cos_s / ls.pdf)

    if sc.n_tri_lights > 0:
        # Pick one light triangle, then reuse the rest of lu1 for the point on it
        pick = lu1 * float(sc.n_tri_lights)
        li = wp.min(int(pick), sc.n_tri_lights - 1)
        s1 = wp.sqrt(pick - float(li))
        b0 = 1.0 - s1
        b1 = s1 * (1.0 - lu2)
        b2 = s1 * lu2
        i = sc.tri_light_idx[li]
        to_l = sc.tri_v0[i] * b0 + sc.tri_v1[i] * b1 + sc.tri_v2[i] * b2 - point
        dist2 = wp.dot(to_l, to_l)
        dist = wp.sqrt(dist2)
        ldir = to_l / dist
        cos_n = wp.dot(ldir, sf.normal)
        cos_l = wp.abs(wp.dot(ldir, sc.tri_normal[i]))
        if cos_n > 0.0 and cos_l > 1e-6:
            blocker = scene_hit(sc, point, ldir, dist * 0.9999)
            if blocker.kind == MISS:
                pdf = tri_light_pdf(sc, i, dist2, cos_l)
                glow = sc.tri_emission[i]
                if sc.tri_emis_tex_id[i] >= 0:
                    uv = sc.tri_uv0[i] * b0 + sc.tri_uv1[i] * b1 + sc.tri_uv2[i] * b2
                    glow = wp.cw_mul(glow, sample_texture(sc.tex_atlas, sc.tri_emis_tex_id[i], uv))
                share = power_heuristic(pdf, cos_n / PI)
                total = total + wp.cw_mul(brdf, glow) * (share * cos_n / pdf)
    return total


# ── HDRI background, see environment.py ──────────────────────────────────────

@wp.func
def env_uv(d: wp.vec3) -> wp.vec2:
    """Where a direction is in the picture, both 0 to 1."""
    return wp.vec2(0.5 + wp.atan2(d[2], d[0]) / (2.0 * PI),
                   wp.atan2(wp.sqrt(d[0] * d[0] + d[2] * d[2]), d[1]) / PI)


@wp.func
def env_view(sc: Scene, uv: wp.vec2) -> wp.vec3:
    """What a camera or mirror ray sees, smoothly blended between pixels."""
    h = sc.env_map.shape[0]
    w = sc.env_map.shape[1]
    x = uv[0] * float(w) - 0.5
    y = wp.clamp(uv[1] * float(h) - 0.5, 0.0, float(h - 1))
    left = wp.floor(x)
    x0 = (int(left) + w) % w
    x1 = (x0 + 1) % w  # the left and right edges meet
    y0 = int(y)
    y1 = wp.min(y0 + 1, h - 1)
    fx = x - left
    fy = y - float(y0)
    top = sc.env_map[y0, x0] * (1.0 - fx) + sc.env_map[y0, x1] * fx
    bottom = sc.env_map[y1, x0] * (1.0 - fx) + sc.env_map[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


@wp.func
def cap(a: wp.vec3, limit: float) -> wp.vec3:
    return wp.vec3(wp.min(a[0], limit), wp.min(a[1], limit), wp.min(a[2], limit))


@wp.func
def sky(sc: Scene, d: wp.vec3, kind: int, prev_pdf: float, detour: bool) -> wp.vec3:
    """Light from a ray that left the scene."""
    if sc.env_on == 0:
        return background(d)
    uv = env_uv(d)
    if not (uv[0] >= 0.0 and uv[1] >= 0.0):  # a broken (NaN) direction must not read outside the picture
        return wp.vec3(0.0, 0.0, 0.0)
    if kind == MIRROR:
        light = env_view(sc, uv)
        if detour:
            light = cap(light, sc.env_limit[0])
        return light
    h = sc.env_pdf.shape[0]
    w = sc.env_pdf.shape[1]
    row = wp.min(int(uv[1] * float(h)), h - 1)
    col = wp.min(int(uv[0] * float(w)), w - 1)
    return sc.env_light[row, col] * power_heuristic(prev_pdf, sc.env_pdf[row, col])


@wp.func
def env_direct(sc: Scene, point: wp.vec3, ray_d: wp.vec3, sf: Surface, matte: float, metal: float,
               lu1: float, lu2: float, detour: bool) -> wp.vec3:
    """Next-event estimation for the HDRI: aim at a direction, preferring the bright parts of
    the picture. matte, metal: shares of the light each part reflects."""
    nothing = wp.vec3(0.0, 0.0, 0.0)
    h = sc.env_pdf.shape[0]
    w = sc.env_pdf.shape[1]

    # The first entry above the random number. The last entry is 1, so there always is one
    row = int(0)
    high = int(h - 1)
    while row < high:
        middle = (row + high) // 2
        if sc.env_row_cdf[middle] > lu1:
            high = middle
        else:
            row = middle + 1
    before = float(0.0)
    if row > 0:
        before = sc.env_row_cdf[row - 1]
    down = (lu1 - before) / (sc.env_row_cdf[row] - before)

    col = int(0)
    high = w - 1
    while col < high:
        middle = (col + high) // 2
        if sc.env_col_cdf[row, middle] > lu2:
            high = middle
        else:
            col = middle + 1
    before = 0.0
    if col > 0:
        before = sc.env_col_cdf[row, col - 1]
    along = (lu2 - before) / (sc.env_col_cdf[row, col] - before)

    # Even over the pixel's patch of the sky, so the pdf is the same everywhere in it
    y = wp.cos(PI * float(row) / float(h)) * (1.0 - down) + wp.cos(PI * float(row + 1) / float(h)) * down
    level = wp.sqrt(wp.max(0.0, 1.0 - y * y))
    phi = 2.0 * PI * ((float(col) + along) / float(w) - 0.5)
    ldir = wp.vec3(level * wp.cos(phi), y, level * wp.sin(phi))

    pdf = sc.env_pdf[row, col]
    cos_s = wp.dot(ldir, sf.normal)
    if pdf <= 0.0 or cos_s <= 0.0:
        return nothing
    diffuse = matte * cos_s / PI * power_heuristic(pdf, cos_s / PI) / pdf
    gloss = 0.0
    if metal > 0.0 and sf.roughness >= FUZZ_MIN:
        chance = fuzz_pdf(ray_d - sf.normal * (2.0 * wp.dot(ray_d, sf.normal)), sf.roughness, ldir)
        gloss = metal * chance * power_heuristic(pdf, chance) / pdf
    if diffuse + gloss <= 0.0:
        return nothing
    blocker = scene_hit(sc, point, ldir, T_MAX)
    if blocker.kind != MISS:
        return nothing
    light = sc.env_light[row, col]
    shine = light * gloss
    if detour:
        shine = cap(shine, sc.env_limit[0])
    return wp.cw_mul(sf.colour, light * diffuse + shine)


# ── Path tracing ─────────────────────────────────────────────────────────────

@wp.func
def emission_weight(sc: Scene, hit: Hit, point: wp.vec3, prev_point: wp.vec3,
                    ray_d: wp.vec3, prev_pdf: float) -> float:
    """MIS weight for a diffuse bounce that landed on a light."""
    if hit.kind == SPHERE:
        return power_heuristic(prev_pdf, sphere_light_pdf(sc, hit.index, prev_point, ray_d))
    if hit.kind == TRIANGLE:
        cos_l = wp.abs(wp.dot(ray_d, sc.tri_normal[hit.index]))
        to_l = point - prev_point
        if cos_l > 1e-6:
            return power_heuristic(prev_pdf, tri_light_pdf(sc, hit.index, wp.dot(to_l, to_l), cos_l))
    return 1.0


@wp.func
def ray_colour(sc: Scene, table: wp.array2d(dtype=wp.uint32), origin: wp.vec3, direction: wp.vec3,
               s: int, seed: wp.uint32, depth_limit: int) -> wp.vec3:
    ray_o = wp.vec3(origin)
    ray_d = wp.vec3(direction)
    colour = wp.vec3(0.0, 0.0, 0.0)
    throughput = wp.vec3(1.0, 1.0, 1.0)
    prev_point = wp.vec3(origin)
    prev_pdf = float(1.0)
    kind = int(MIRROR)  # camera ray: always include emission at full weight
    detour = bool(False)  # has it bounced off anything but a mirror or glass?

    for bounce in range(depth_limit):
        hit = scene_hit(sc, ray_o, ray_d, T_MAX)
        if hit.kind == MISS:
            return colour + wp.cw_mul(throughput, sky(sc, ray_d, kind, prev_pdf, detour))

        point = ray_o + ray_d * hit.t
        sf = surface_at(sc, hit, point, ray_d)

        if wp.max(sf.emission) > 0.0:
            weight = 1.0
            if kind == MATTE:
                weight = emission_weight(sc, hit, point, prev_point, ray_d, prev_pdf)
            colour = colour + wp.cw_mul(throughput, sf.emission) * weight
            if hit.kind != TRIANGLE:  # spheres and planes only glow; triangles reflect light as well
                return colour

        base = PAIR_BOUNCE_BASE + bounce * PAIRS_PER_BOUNCE
        matte = wp.max(0.0, 1.0 - sf.transmission - sf.metalness)  # the chances of each branch in scatter()
        metal = wp.min(sf.metalness, 1.0 - sf.transmission)
        if matte > 0.0 or (sc.env_on != 0 and metal > 0.0 and sf.roughness >= FUZZ_MIN):
            lu = sample_pair(table, s, base + PAIR_LIGHT, seed)
            if matte > 0.0:
                light = direct_light(sc, point, sf, lu[0], lu[1]) * matte
                colour = colour + wp.cw_mul(throughput, light)
            if sc.env_on != 0:
                sunlight = env_direct(sc, point, ray_d, sf, matte, metal, lu[0], lu[1], detour)
                colour = colour + wp.cw_mul(throughput, sunlight)

        r_mat = sample_pair(table, s, base + PAIR_MATERIAL, seed)
        su = sample_pair(table, s, base + PAIR_SCATTER, seed)
        out = scatter(sf, ray_d, r_mat[0], su[0], su[1])
        if not out.scattered:
            return colour

        throughput = wp.cw_mul(throughput, sf.colour)
        keep = wp.max(throughput) / ROULETTE_BELOW  # Russian roulette, see sampling.py
        if keep < 1.0:
            if r_mat[1] >= keep:
                return colour
            throughput = throughput / keep
        prev_point = point
        prev_pdf = out.pdf
        kind = out.kind
        if kind != MIRROR:
            detour = True
        ray_o = point
        ray_d = wp.normalize(out.direction)
    return colour


@wp.kernel
def render_sample(framebuffer: wp.array2d(dtype=wp.vec3), sc: Scene, cam: Camera,
                  table: wp.array2d(dtype=wp.uint32), seeds: wp.array2d(dtype=wp.uint32),
                  s: int, depth_limit: int):
    """Add sample `s` of every pixel to the framebuffer."""
    j, i = wp.tid()
    seed = seeds[j, i]
    jitter = sample_pair(table, s, PAIR_PIXEL, seed)
    pixel = cam.pixel00 + cam.delta_u * (float(i) + jitter[0] - 0.5) + cam.delta_v * (float(j) + jitter[1] - 0.5)

    # random point in the aperture disk, aimed at the focal plane
    lens = sample_pair(table, s, PAIR_LENS, seed)
    angle = lens[0] * 2.0 * PI
    radius = cam.aperture * wp.sqrt(lens[1])
    ray_o = cam.center + cam.u * (radius * wp.cos(angle)) + cam.v * (radius * wp.sin(angle))
    focal = cam.center + wp.normalize(pixel - cam.center) * cam.focus_dist
    colour = ray_colour(sc, table, ray_o, wp.normalize(focal - ray_o), s, seed, depth_limit)
    framebuffer[j, i] = framebuffer[j, i] + colour


class Gpu:
    """One GPU with its own copy of the scene and its own framebuffer."""

    def __init__(self, backend, device):
        self.device = wp.get_device(device)
        self.busy = None  # event that fires when the current sample is done
        scene = backend.scene
        arrays = Scene()
        for name, spec in Scene.vars.items():
            if name in scene and isinstance(spec.type, wp.array):
                setattr(arrays, name, wp.array(scene[name], dtype=spec.type.dtype, device=device))
        arrays.n_planes = backend.n_planes
        arrays.n_spheres = backend.n_spheres
        arrays.n_tri_lights = backend.n_tri_lights
        arrays.env_on = int(scene["env_on"])

        # Three corners per triangle, in order, so Warp's face index is our triangle index
        corners = np.stack([scene[f"tri_v{k}"] for k in range(3)], axis=1).reshape(-1, 3)
        self.mesh = wp.Mesh(points=wp.array(corners, dtype=wp.vec3, device=device),
                            indices=wp.array(np.arange(len(corners), dtype=np.int32), device=device),
                            bvh_constructor="sah")
        arrays.mesh = self.mesh.id

        self.arrays = arrays
        self.table = wp.array(backend.sobol_table, dtype=wp.uint32, device=device)
        self.seeds = wp.array(backend.pixel_seeds, dtype=wp.uint32, device=device)
        self.framebuffer = wp.zeros((backend.height, backend.width), dtype=wp.vec3, device=device)
        wp.load_module(device=device)  # compile now, so problems show up before rendering

    def start(self, sample, camera, depth_limit):
        """Send one sample of every pixel to the GPU, without waiting for it."""
        wp.launch(render_sample, dim=self.framebuffer.shape, device=self.device,
                  inputs=[self.framebuffer, self.arrays, camera, self.table, self.seeds, sample, depth_limit])
        if self.device.is_cuda:  # on the CPU, launch() has already done the work
            self.busy = self.device.stream.record_event(self.busy)

    def is_free(self):
        return self.busy is None or self.busy.is_complete

    def wait(self):
        wp.synchronize_device(self.device)
        self.busy = None


class BackendImpl(Backend):
    """Uses every NVIDIA GPU: each renders different samples, and the results are added up."""

    devices = None  # default: all NVIDIA GPUs. Set to ["cpu"] to test without one (slow)

    def check(self):
        wp.init()
        if self.devices is None:
            self.devices = [device.alias for device in wp.get_cuda_devices()]
            if not self.devices:
                raise BackendUnavailable("no NVIDIA GPU found")

    def setup(self):
        self.gpus = []
        for device in self.devices:
            try:
                self.gpus.append(Gpu(self, device))
            except Exception as error:  # such as a GPU without enough memory
                print(f"[Backend] Not using {device}: {error}")
                failure = error
        if not self.gpus:
            raise failure
        if len(self.gpus) > 1:
            print(f"[Backend] {len(self.gpus)} GPUs: " + ", ".join(gpu.device.name for gpu in self.gpus))

    def begin(self, camera):
        self.camera = Camera()
        for name, value in camera._asdict().items():
            setattr(self.camera, name, value if np.isscalar(value) else wp.vec3(*map(float, value)))
        for gpu in self.gpus:
            gpu.framebuffer.zero_()

    def step(self, i):
        # The first free GPU takes the sample, so a faster one ends up doing more of them
        give_up = time.perf_counter() + MAX_POLL_SECONDS
        while not (free := [gpu for gpu in self.gpus if gpu.is_free()]):
            time.sleep(0.0002)
            if time.perf_counter() > give_up:  # a crashed GPU never reports back; wait() raises its error
                for gpu in self.gpus:
                    gpu.wait()
        free[0].start(i, self.camera, self.depth_limit)
        if len(self.gpus) == 1:
            self.gpus[0].wait()

    def image(self):
        for gpu in self.gpus:
            gpu.wait()
        return sum(gpu.framebuffer.numpy() for gpu in self.gpus) / self.spp

    def close(self):
        self.gpus = []
