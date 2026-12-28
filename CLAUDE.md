# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running

```bash
# Main renderer — takes a model file and CLI flags
python render.py models/bugatti.obj --scale 0.1 --samples 128

# Skip BVH rebuild by caching to disk
python render.py models/bugatti.obj --bvh scene.npz

# Multiple camera views in one pass (BVH built once)
python render.py models/bugatti.obj --views "5 2 8" "10 3 0"

# Force one backend (default: auto = Warp, then Taichi, then C++, then Numba)
python render.py models/bugatti.obj --backend cpp

# Compile the C++ modules (again after every change in native/)
python native/build.py

# Check that all backends draw the same picture
python tests/compare_backends.py

# Check the C++ BVH and ray search against the Python ones
python tests/check_native.py models/bugatti.obj
```

Output is saved to `img/render.png` and `img/render.npy` (raw HDR float32); change the base path with `--output`.

## Dependencies

```bash
pip install -r requirements.txt
pip install warp-lang   # NVIDIA GPUs only
```

Taichi has no wheels for Python 3.14+. FBX/GLB need the native Assimp library as well as `pyassimp`; `.blend` needs Blender on PATH.

## File Map

| File | Role |
|------|------|
| `render.py` | CLI entrypoint — parses args, builds or loads the scene, renders each view |
| `preview.py` | Window for arranging objects and the camera; writes a layout file. Drives a `Backend` directly at low resolution and changes `backend.spp` per frame |
| `raytracer/config.py` | `Config` dataclass — resolution, camera, spp, paths |
| `raytracer/objects.py` | `Plane`, `Sphere`, `World` scene container |
| `raytracer/mesh.py` | Mesh loading (OBJ/FBX/GLB/BLEND) into per-triangle arrays (`Mesh.tris`) |
| `raytracer/bvh.py` | `build_bvh()` — SAH BVH builder |
| `raytracer/scene.py` | Flattens a `World` into a dict of NumPy arrays; `.npz` cache |
| `raytracer/camera.py` | `make_camera()` — viewport from the current `Config` |
| `raytracer/sampling.py` | Sobol table, per-pixel seeds, sample numbering (`PAIR_*`) |
| `raytracer/backends/__init__.py` | `Renderer` — picks a backend, falls back on failure |
| `raytracer/backends/base.py` | `Backend` base class — shared settings, sample tables, render loop |
| `raytracer/backends/warp_gpu.py` | Warp backend (NVIDIA), uses `wp.Mesh` for the BVH |
| `raytracer/backends/taichi_gpu.py` | Taichi backend (any GPU) |
| `raytracer/backends/cpp_cpu.py` | C++ backend (CPU) — only passes data to `native/tracer.cpp` |
| `raytracer/backends/numba_cpu.py` | Numba backend (CPU) |
| `raytracer/native.py` | Loads the compiled library with `ctypes`; `NativeUnavailable` if it can't be used |
| `native/build.py` | Compiles `native/*.cpp` into `native/build/` (ignored by git) |
| `native/bvh.cpp` | C++ version of `bvh.py` |
| `native/tracer.cpp` | C++ tracing code, 8-wide BVH with AVX2 |
| `native/common.h` | Thread pool and error handling |
| `tests/check_native.py` | Compares the C++ BVH and ray search with the Python ones |
| `tests/compare_backends.py` | Renders one scene on every backend and compares the images |
| `raytracer/environment.py` | Reads an HDRI and prepares the `env_*` arrays, including the tables for aiming light rays |
| `raytracer/layout.py` | `Placed` (a mesh with its own scale, translate, rotate) and layout files (JSON) |
| `raytracer/postprocess.py` | Tone map, bloom, file output |
| `assets/background.hdr` | An HDRI, for `--hdri` |

## Architecture

### Backends

`Renderer("auto")` tries `warp` → `taichi` → `cpp` → `numba`; `cpu` means `cpp` → `numba`. It moves on if a backend is missing, raises, or returns over 1% NaN/inf pixels. Backend modules are imported lazily so a missing dependency only disables its own backend.

Each module defines `BackendImpl(Backend)` with `check()` (raise `BackendUnavailable` if there is no hardware), `setup()`, `begin(camera)`, `step(i)`, `image()` and `close()`. `Backend` supplies the settings, light counts, `sobol_table`, `pixel_seeds` and the `render()` loop. To add a backend, write the module and add it to `BACKENDS` and `CHOICES`.

**The tracing code exists four times and must stay in step** (three Python backends and `native/tracer.cpp`): same sample dimensions, constants and order of operations. After changing one, port it and run `tests/compare_backends.py`; without an NVIDIA card it runs the Warp code on the CPU.

**Several GPUs (Warp only):** `Gpu` holds one device's copy of the scene. `step()` gives the next sample to the first free GPU, so it may return before the sample is done; `image()` waits for all and adds up the framebuffers. `compare_backends.py` runs Warp on two CPU "devices" to check the splitting.

**C++:** one plain library loaded with `ctypes`, so it isn't tied to a Python version. It contains a hash of its source code, so after any edit in `native/` it is refused until you rebuild it. `SCENE_FIELDS`, `COUNTS` and `_Camera` in `cpp_cpu.py` must match the structs in `tracer.cpp`, in the same order. Exported functions must catch every exception (`set_error()`). On Windows, keep `-Wa,-muse-unaligned-vector-move`: without it g++ can produce AVX code that crashes.

Plain Python values a Taichi kernel reads are frozen when it compiles. Values that change between views (the camera) must be kernel arguments.

### Rendering Pipeline

1. **Scene build** (`scene.build()`) — joins the `Mesh.tris` arrays, builds the SAH BVH via `build_bvh()`, returns NumPy arrays
2. **Render** — Warp and Taichi: `render_sample()` kernel once per sample over all pixels, kept short to avoid the Windows GPU watchdog. C++ and Numba: 16-row bands shared between all cores. Samples come from `sample_pair()` (see Sampling)
3. **`ray_colour()`** — iterative MIS path tracer (loop up to `depth_limit`):
   - `scene_hit()` checks BVH triangles → planes → spheres
   - **NEE** (Next Event Estimation): for diffuse surfaces, samples every emissive sphere, plus one emissive triangle picked at random
   - **MIS** (Multiple Importance Sampling): `power_heuristic()` balances NEE and BRDF contributions; `kind` (how the path bounced last: `MATTE`, `FUZZY` or `MIRROR`) makes sure rays that NEE has no counterpart for include emission at full weight
4. **Post-processing** (`postprocess.save()`) — ACES filmic tone map (`tone_map()`), then multi-scale bloom (`apply_effect()`)

### Sampling (`raytracer/sampling.py`)

Every random choice takes a 2D point from `sample_pair(sample, pair, pixel_seed)`; the `PAIR_*` constants number the choices. The function exists in each backend with identical bit operations: it shuffles the sample order, then Owen-scrambles both values, using a hash of the pixel seed and the pair. The scramble only works on **bit-reversed** numbers, so `sobol_table()` stores them reversed and `to_unit()` reverses them back. Never use one pair for two different choices: that links them and biases the picture.

**Russian roulette:** a path whose throughput falls below `ROULETTE_BELOW` (0.1) goes on with probability `throughput / ROULETTE_BELOW` and is divided by it. It uses the second number of `PAIR_MATERIAL`. Don't switch to the textbook version (survival = throughput): it was measured, and it adds as much grain as it saves time, because Sobol samples already have so little. The constant is in `sampling.py` and again in `native/tracer.cpp`.

### MIS Implementation

Two-strategy balance between **BRDF sampling** and **light sampling (NEE)**:

- **NEE contribution** (per emissive sphere and for the picked triangle, multiplied by `matte`, the chance that `scatter()` picks the diffuse branch):
  `w_light = power_heuristic(lpdf, brdf_pdf_for_light_dir)`
  `colour += throughput * w_light * diffuse_brdf * cos_t * emission / lpdf`

- **BRDF contribution** (when BRDF ray hits an emitter):
  `w_brdf = 1.0` if the previous bounce was metal, glass or the camera ray (no NEE counterpart)
  `w_brdf = power_heuristic(prev_brdf_pdf, sphere_light_pdf(obj_idx, ...))` if previous was diffuse
  Uses only the hit light's pdf — NOT the sum across all lights.

The triangle light pdf includes `1/n_tri_lights` because one is picked at random. Never loop over the triangle lights: a glow texture can turn a whole model into thousands of them.

A triangle that glows still reflects light, so its path continues. Emissive spheres and planes end the path.

`power_heuristic()` works on the ratio of the pdfs: squaring them overflows f32 for distant lights and gives NaN.

### HDRI background (`raytracer/environment.py`)

`scene.build()` and `load()` add empty `env_*` arrays; `render.py` and `preview.py` replace them with `environment.load()` / `prepare()`. Rotation and strength are baked into the arrays, so the backends don't know about them. The `.npz` cache leaves `env_*` out.

- `sky()` returns the light for a ray that leaves the scene. `MIRROR` rays read the sharp `env_map`; the others read the small `env_light` with an MIS weight. Don't mix these: `env_pdf` belongs to the pixels of `env_light`, and blending those pixels would give white dots around the sun.
- `env_direct()` is the NEE part: it picks a pixel from `env_row_cdf`/`env_col_cdf`. Unlike lamps, it also covers blurry metal (`FUZZY`, roughness from `FUZZ_MIN`), using `fuzz_pdf()`.
- `env_pdf` is 0 for pixels darker than average (MIS compensation). Those are found by BRDF rays at full weight.
- `detour` is true after any matte or fuzzy bounce. Sunlight that then arrives through a mirror or glass can't be aimed at, so it is capped at `env_limit`. This loses some light on purpose, to avoid white dots.

To check the maths, set `env_pdf` to zeros: that turns NEE off, and the average must stay the same.

### Material System (PBR, per triangle)

Materials are float fields set per face during BVH build:

| Field | Type | Effect |
|-------|------|--------|
| `roughness` | f32 0–1 | Metal fuzz amount |
| `metalness` | f32 0–1 | Blend toward specular reflection |
| `transmission` | f32 0–1 | Blend toward glass/dielectric |
| `emission` | vec3 | Emitted radiance (unweighted) |

`scatter()` chooses branch by `r < transmission` → glass, then `r < transmission + metalness` → metal, else diffuse.

FBX/GLB materials are read in `mesh._map_material()`. Go through `_properties()`, because pyassimp's own `items()` drops the texture type. Metalness maps are not supported, so parts that use one get `metalness = 0`.

**Glass:** `scene._glass_sides()` fills `tri_glass_side`, one model at a time: `1`/`-1` for closed solids (normal points out/in), `0` for single sheets such as car windows, which light passes straight through. It is saved in the cache, and recomputed only for older caches. The shading normal is flipped to face the ray, so it can't tell entering from leaving; use `glass_eta` (Warp: `Surface.glass_eta`), which is based on the unflipped triangle normal.

### Scene Data Layout (`raytracer/scene.py`)

A scene is a dict of NumPy arrays. Taichi uploads them to fields of the same name, Warp to a `Scene` struct with the same names, and Numba groups them into namedtuples:

- **Triangles**: `tri_v0/v1/v2`, `tri_colour`, `tri_roughness`, `tri_metalness`, `tri_transmission`, `tri_emission`, `tri_normal`, `tri_n0/n1/n2`, `tri_has_smooth`, `tri_uv0/uv1/uv2`, `tri_tex_id`, `tri_glass_side`
- **Texture atlas**: `tex_atlas[tex_id, y, x]` — all textures resized to `TEX_SIZE×TEX_SIZE` (1024 px), bilinear sampled
- **BVH**: `bvh_bbox_min/max`, `bvh_left/right`, `bvh_tri_start/end`, `bvh_tri_indices` — iterative stack traversal with early-out (`BVH_STACK_SIZE = 64`)
- **HDRI**: `env_on`, `env_map`, `env_light`, `env_pdf`, `env_row_cdf`, `env_col_cdf`, `env_limit`
- **Planes/Spheres**: flat arrays, iterated linearly; in Taichi `n_planes`/`n_spheres` are Python-scope integers captured at kernel compile time

### BVH (`raytracer/bvh.py`)

`build_bvh()` builds one binary tree with the **SAH** (Surface Area Heuristic): it tries every split position on all 3 axes and takes the one minimising `area_left * count_left + area_right * count_right`. All boxes on a tree level are split together in NumPy, so there are no worker processes. A box with at most `MAX_LEAF` triangles becomes a leaf when splitting would not pay off (`TRAVERSE_COST`). Below `MAX_SAH_DEPTH` it halves instead, so depth fits the 64-entry ray stack in the backends.

`scene.build()` stores the triangles in leaf order, so `bvh_tri_indices` is just `0..n-1`. Taichi and Numba traverse this tree; C++ merges it into one with 8 children per box (`WideBuilder`); Warp builds its own SAH tree from the same triangles.

`build_bvh()` runs `native/bvh.cpp` if it is compiled, otherwise `build_bvh_python()`. Both must give equally good trees.

### Camera

Defined in `Config`: `lookfrom`, `lookat`, `vup`, `focal_length`, `viewport_height`, `aperture`, `focus_dist`. Depth of field uses uniform disk sampling scaled by `aperture`; ray direction targets the focal plane at `focus_dist`.

### Post-processing (`apply_effect()`)

Multi-scale bloom: three Gaussian blurs (51, 101, 251 px) on pixels above 0.6 threshold, blended `0.3/0.4/0.6`, scaled by `0.7`, tinted **cool/blue** `[0.8, 0.9, 1.2]`. Applied after the ACES tone map.
