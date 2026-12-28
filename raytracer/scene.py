"""Flattens a World into plain NumPy arrays that either backend can render.

A scene is a dict of arrays. The keys are also the .npz cache format (--bvh).
"""
import cv2
import numpy as np

from . import environment
from .bvh import build_bvh
from .objects import Plane, Sphere

TEX_SIZE = 1024
INT_FIELDS = {"tri_has_smooth", "tri_tex_id", "tri_emis_tex_id", "tri_glass_side"}
MATERIALS = {None: 0, "metal": 1, "glass": 2, "emissive": 3, "absorbing": 4}


def _add_tri_lights(scene):
    """List the emissive triangles (ones with no area can't light anything)."""
    idx = np.where(scene["tri_emission"].max(axis=1) > 0)[0].astype(np.int32)
    e1 = scene["tri_v1"][idx] - scene["tri_v0"][idx]
    e2 = scene["tri_v2"][idx] - scene["tri_v0"][idx]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    scene["tri_light_idx"] = idx[area > 1e-10]
    print(f"[Build] {len(scene['tri_light_idx'])} emissive triangle(s) registered for area-light NEE")


def _glass_sides(tris):
    """Work out where the inside of the glass is, so light bends the right way when it leaves.

    tri_glass_side: 1 = part of a solid, normal points out; -1 = the same, normal points in;
    0 = a single sheet (such as a car window), which has no inside. Unused for other materials.
    Done per model, because one can be wound inside out while another isn't.
    """
    side = np.zeros(len(tris["tri_v0"]), dtype=np.int32)
    glass = np.where(np.asarray(tris["tri_transmission"]) > 0)[0]
    if len(glass) == 0:
        return side
    corners = np.stack([np.asarray(tris[f"tri_v{k}"])[glass] for k in range(3)], axis=1).astype(np.float64)
    low = corners.min(axis=(0, 1))
    size = max((corners.max(axis=(0, 1)) - low).max(), 1e-12)

    # Number the vertices; corners closer than a hundred-thousandth of the size are the same one
    grid = np.round((corners - low) / (size * 1e-5)).astype(np.int64).reshape(-1, 3)
    vertex = np.unique(grid @ np.array([1, 1 << 20, 1 << 40]), return_inverse=True)[1].reshape(-1, 3)

    # A closed solid uses each edge an even number of times. Any other edge is a rim
    edges = np.sort(vertex[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges, uses = np.unique(edges, axis=0, return_counts=True)
    is_open = np.zeros(vertex.max() + 1, dtype=bool)
    is_open[edges[uses % 2 == 1]] = True

    # Everything connected to a rim is a sheet, not a solid
    while True:
        spread = is_open[vertex].any(axis=1)
        before = is_open.sum()
        is_open[vertex[spread]] = True
        if is_open.sum() == before:
            break
    solid = ~is_open[vertex].any(axis=1)

    # The signed volume is negative when the triangles are wound inside out
    a, b, c = (corners[solid] - low).transpose(1, 0, 2)
    inside_out = np.einsum("ij,ij->", a, np.cross(b, c)) < 0
    side[glass[solid]] = -1 if inside_out else 1
    print(f"[Build] Glass: {solid.sum():,} triangle(s) in solids, {(~solid).sum():,} in single sheets")
    return side


def _planes_and_spheres(world):
    planes  = [o for o in world.objects if isinstance(o, Plane)]
    spheres = [o for o in world.objects if isinstance(o, Sphere)]
    # At least one (unused) row each: Taichi fields cannot be empty.
    np_, ns = max(len(planes), 1), max(len(spheres), 1)
    vec = lambda n: np.zeros((n, 3), dtype=np.float32)
    f32 = lambda n, fill=0.0: np.full(n, fill, dtype=np.float32)
    i32 = lambda n: np.zeros(n, dtype=np.int32)
    out = dict(
        n_planes=np.array(len(planes)), plane_point=vec(np_), plane_normal=vec(np_),
        plane_colour=vec(np_), plane_material=i32(np_), plane_metal_fuzz=f32(np_),
        plane_refraction_index=f32(np_, 1.5), plane_emission=f32(np_),
        n_spheres=np.array(len(spheres)), sphere_center=vec(ns), sphere_radius=f32(ns),
        sphere_colour=vec(ns), sphere_material=i32(ns), sphere_metal_fuzz=f32(ns),
        sphere_refraction_index=f32(ns, 1.5), sphere_emission=f32(ns),
    )
    for i, p in enumerate(planes):
        out["plane_point"][i]    = p.center
        out["plane_normal"][i]   = p.normal
        out["plane_colour"][i]   = 0.8  # checkerboard handled in the shader
        out["plane_material"][i] = MATERIALS.get(p.material, 0)
    for i, s in enumerate(spheres):
        out["sphere_center"][i]           = s.center
        out["sphere_radius"][i]           = s.radius
        out["sphere_colour"][i]           = s.colour
        out["sphere_material"][i]         = MATERIALS.get(s.material, 0)
        out["sphere_metal_fuzz"][i]       = s.metal_fuzz
        out["sphere_refraction_index"][i] = s.refraction_index
        out["sphere_emission"][i]         = s.emission_intensity
    return out


def build(world, atlas=None):
    """Collect every triangle, build the BVH and return the scene arrays.

    atlas: the texture atlas of an earlier build with the same models in the same order, to save time.
    """
    meshes = [obj for obj in world.objects if hasattr(obj, "tris")]
    if not meshes:
        raise ValueError("The scene needs at least one mesh")

    # ── Join the meshes; each one's texture ids move up past the earlier textures ──
    textures = []
    first_texture = {}  # a model used twice needs its textures only once
    parts = []
    for obj in meshes:
        tris = dict(obj.tris)
        source = getattr(obj, "mesh", obj)  # a Placed model keeps the result on its Mesh: moving doesn't change it
        if not hasattr(source, "glass_side"):
            source.glass_side = _glass_sides(source.tris)
        tris["tri_glass_side"] = source.glass_side
        if id(obj.textures) not in first_texture:
            first_texture[id(obj.textures)] = len(textures)
            textures.extend(obj.textures)
        for name in ("tri_tex_id", "tri_emis_tex_id"):
            tris[name] = np.where(tris[name] >= 0, tris[name] + first_texture[id(obj.textures)], -1)
        parts.append(tris)
    scene = {}
    for name in parts[0]:
        dtype = np.int32 if name in INT_FIELDS else np.float32
        scene[name] = np.concatenate([tris[name] for tris in parts]).astype(dtype)

    # ── BVH; triangles are stored in leaf order so neighbours are close in memory ──
    n = len(scene["tri_v0"])
    print(f"[Build] Building BVH for {n:,} triangles...")
    *nodes, order = build_bvh(scene["tri_v0"], scene["tri_v1"], scene["tri_v2"])
    for name in scene:
        scene[name] = scene[name][order]
    names = ("bbox_min", "bbox_max", "left", "right", "tri_start", "tri_end")
    scene.update({f"bvh_{name}": array for name, array in zip(names, nodes)})
    scene["bvh_tri_indices"] = np.arange(n, dtype=np.int32)
    print(f"[Build] BVH: {len(nodes[0]):,} nodes")

    # ── Texture atlas ────────────────────────────────────────────────────────
    if atlas is None:
        atlas = np.zeros((max(len(textures), 1), TEX_SIZE, TEX_SIZE, 3), dtype=np.float32)
        for k, img in enumerate(textures):
            atlas[k] = cv2.resize(img, (TEX_SIZE, TEX_SIZE), interpolation=cv2.INTER_LINEAR)
    scene.update(n_textures=np.array(len(textures)), tex_atlas=atlas)

    scene.update(_planes_and_spheres(world))
    scene.update(environment.none())  # the caller can add an HDRI
    _add_tri_lights(scene)
    print(f"[Build] {int(scene['n_planes'])} plane(s), {int(scene['n_spheres'])} sphere(s).")
    return scene


def save(scene, path):
    """Save the scene to a compressed .npz cache. An HDRI isn't included, so it can be changed freely."""
    print(f"[Scene] Saving to {path}...")
    np.savez_compressed(path, **{k: v for k, v in scene.items()
                                 if k != "tri_light_idx" and not k.startswith("env_")})


def load(path):
    """Load a scene saved by save(), skipping mesh loading and the BVH build."""
    print(f"[Scene] Loading from {path}...")
    with np.load(path) as data:
        scene = {k: data[k] for k in data.files}
    n = len(scene["tri_v0"])
    scene.setdefault("tri_emis_tex_id", np.full(n, -1, dtype=np.int32))  # older caches
    if "tri_glass_side" not in scene:  # older caches
        scene["tri_glass_side"] = _glass_sides(scene)
    scene.update(environment.none())
    _add_tri_lights(scene)
    print(f"[Scene] Loaded {n:,} triangles, {len(scene['bvh_left']):,} BVH nodes, "
          f"{int(scene['n_planes'])} plane(s), {int(scene['n_spheres'])} sphere(s).")
    return scene
