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
def scatter(sf: Surface, d: wp.vec3, r: float, su1: float, su2: float) -> Bounce:
    """Choose a material branch with r and a direction with su1, su2."""
    out = Bounce()
    out.pdf = 1.0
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
        out.direction = d - sf.normal * (2.0 * wp.dot(d, sf.normal)) + fuzz * sf.roughness
        out.scattered = wp.dot(out.direction, sf.normal) > 0.0
        return out

    # Diffuse — cosine-weighted hemisphere (Malley's method)
    sin_d = wp.sqrt(su2)
    cos_d = wp.sqrt(wp.max(0.0, 1.0 - su2))
    tangent = tangent_to(sf.normal)
    bitangent = wp.cross(sf.normal, tangent)
    out.direction = tangent * (sin_d * wp.cos(phi)) + bitangent * (sin_d * wp.sin(phi)) + sf.normal * cos_d
    out.pdf = cos_d / PI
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
    prev_specular = bool(True)  # camera ray: always include emission at full weight

    for bounce in range(depth_limit):
        hit = scene_hit(sc, ray_o, ray_d, T_MAX)
        if hit.kind == MISS:
            return colour + wp.cw_mul(throughput, background(ray_d))

        point = ray_o + ray_d * hit.t
        sf = surface_at(sc, hit, point, ray_d)

        if wp.max(sf.emission) > 0.0:
            weight = 1.0
            if not prev_specular:
                weight = emission_weight(sc, hit, point, prev_point, ray_d, prev_pdf)
            colour = colour + wp.cw_mul(throughput, sf.emission) * weight
            if hit.kind != TRIANGLE:  # spheres and planes only glow; triangles reflect light as well
                return colour

        base = PAIR_BOUNCE_BASE + bounce * PAIRS_PER_BOUNCE
        specular = sf.metalness >= 0.5 or sf.transmission >= 0.5
        if not specular:
            lu = sample_pair(table, s, base + PAIR_LIGHT, seed)
            light = direct_light(sc, point, sf, lu[0], lu[1])
            colour = colour + wp.cw_mul(throughput, light)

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
        prev_specular = specular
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
