"""C++ backend: runs on CPUs with AVX2, using every core.

The tracing code is in native/tracer.cpp; this file only passes the data across.
numba_cpu.py does the same job more slowly where the C++ library isn't available.
"""
import ctypes

import numpy as np

from .. import native
from ..scene import TEX_SIZE
from .base import Backend, BackendUnavailable

BAND_ROWS = 16  # rows per step; between steps we report progress and allow Ctrl+C

# Arrays passed to C++. The order must match SceneDesc in native/tracer.cpp.
F, I = np.float32, np.int32
SCENE_FIELDS = [
    ("tri_v0", F), ("tri_v1", F), ("tri_v2", F), ("tri_colour", F), ("tri_roughness", F),
    ("tri_metalness", F), ("tri_transmission", F), ("tri_emission", F), ("tri_normal", F),
    ("tri_n0", F), ("tri_n1", F), ("tri_n2", F), ("tri_has_smooth", I),
    ("tri_uv0", F), ("tri_uv1", F), ("tri_uv2", F),
    ("tri_tex_id", I), ("tri_emis_tex_id", I), ("tri_glass_side", I), ("tri_light_idx", I),
    ("bvh_bbox_min", F), ("bvh_bbox_max", F), ("bvh_left", I), ("bvh_right", I),
    ("bvh_tri_start", I), ("bvh_tri_end", I), ("bvh_tri_indices", I),
    ("plane_point", F), ("plane_normal", F), ("plane_material", I),
    ("plane_metal_fuzz", F), ("plane_emission", F),
    ("sphere_center", F), ("sphere_radius", F), ("sphere_colour", F), ("sphere_material", I),
    ("sphere_metal_fuzz", F), ("sphere_emission", F),
    ("tex_atlas", F),
    ("env_map", F), ("env_light", F), ("env_pdf", F), ("env_row_cdf", F), ("env_col_cdf", F), ("env_limit", F),
]
COUNTS = ["n_tris", "n_lights", "n_planes", "n_spheres", "n_textures", "tex_size",
          "env_on", "env_height", "env_width", "env_light_height", "env_light_width"]


class _Scene(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name, _ in SCENE_FIELDS] + [(name, ctypes.c_int64) for name in COUNTS]


class _Camera(ctypes.Structure):
    _fields_ = ([(name, ctypes.c_float * 3) for name in ("center", "u", "v", "pixel00", "delta_u", "delta_v")]
                + [("aperture", ctypes.c_float), ("focus_dist", ctypes.c_float)])


class SceneHandle:
    """A scene copied into the C++ library. Freed by close() or when no longer used."""

    def __init__(self, scene):
        self.lib = native.load()
        self.pointer = None
        arrays = {name: np.ascontiguousarray(scene[name], dtype=dtype) for name, dtype in SCENE_FIELDS}
        # C++ reads these in place, so keep them alive
        self._in_place = [array for name, array in arrays.items() if name == "tex_atlas" or name.startswith("env_")]
        counts = dict(n_tris=len(arrays["tri_v0"]), n_lights=len(arrays["tri_light_idx"]),
                      n_planes=int(scene["n_planes"]), n_spheres=int(scene["n_spheres"]),
                      n_textures=len(arrays["tex_atlas"]), tex_size=TEX_SIZE, env_on=int(scene["env_on"]),
                      env_height=arrays["env_map"].shape[0], env_width=arrays["env_map"].shape[1],
                      env_light_height=arrays["env_pdf"].shape[0], env_light_width=arrays["env_pdf"].shape[1])
        desc = _Scene(**{name: native.pointer(arrays[name], dtype) for name, dtype in SCENE_FIELDS}, **counts)
        self.pointer = ctypes.c_void_p(self.lib.rt_scene_create(ctypes.byref(desc)))
        if not self.pointer:
            raise RuntimeError(native.error())

    def closest_triangles(self, origins, directions, t, index):
        """Fill in distance and triangle number for every ray (used by tests/check_native.py)."""
        if self.lib.rt_closest_triangles(self.pointer, native.pointer(origins, F), native.pointer(directions, F),
                                         ctypes.c_int64(len(origins)), native.pointer(t, F),
                                         native.pointer(index, I), 0):
            raise RuntimeError(native.error())

    def close(self):
        if self.pointer:
            self.lib.rt_scene_free(self.pointer)
            self.pointer = None

    __del__ = close


class BackendImpl(Backend):

    def check(self):
        try:
            native.load()
        except native.NativeUnavailable as reason:
            raise BackendUnavailable(str(reason)) from None

    @property
    def steps(self):
        return -(-self.height // BAND_ROWS)  # one step per band of rows, rounded up

    def setup(self):
        self.lib = native.load()
        self.handle = SceneHandle(self.scene)

    def begin(self, camera):
        vectors = [(ctypes.c_float * 3)(*vec) for vec in camera[:6]]
        self.camera = _Camera(*vectors, camera.aperture, camera.focus_dist)
        self.framebuffer = np.zeros((self.height, self.width, 3), dtype=np.float32)

    def step(self, i):
        row = i * BAND_ROWS
        if self.lib.rt_render(self.handle.pointer, ctypes.byref(self.camera),
                              native.pointer(self.sobol_table, np.uint32), len(self.sobol_table),
                              native.pointer(self.pixel_seeds, np.uint32), self.spp, self.depth_limit,
                              native.pointer(self.framebuffer, F), self.width,
                              row, min(row + BAND_ROWS, self.height), 0):
            raise RuntimeError(native.error())

    def image(self):
        return self.framebuffer

    def close(self):
        self.handle.close()
