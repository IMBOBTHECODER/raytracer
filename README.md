# raytracer

Homemade ray tracing for y'all.

A path tracer in Python. Give it a 3D model and it renders a physically based image on
your GPU. If the GPU isn't available, it switches to the CPU and gives you the same picture.

![Sample render: metal, glass and matte spheres on a checkerboard floor](img/render_bloomed.png)

*Rendered with an earlier version of this project.*

## Features

- **Runs on what you have:** [Warp](https://github.com/NVIDIA/warp) on NVIDIA GPUs, [Taichi](https://www.taichi-lang.org/) on other GPUs, C++ or [Numba](https://numba.pydata.org/) on the CPU, chosen automatically
- **Path tracing** with direct light sampling and multiple importance sampling
- **Russian roulette:** stops paths early once they carry almost no light
- **Materials:** matte, metal, glass and glowing surfaces, plus image textures
- **Models:** OBJ, FBX, GLB/glTF and Blender files
- **Fast ray search:** a BVH built with the Surface Area Heuristic (SAH)
- **Camera:** depth of field, and several views in one run
- **Finishing:** filmic tone mapping and bloom, with the raw HDR data saved too

## Install

```bash
git clone https://github.com/IMBOBTHECODER/raytracer.git
cd raytracer
pip install -r requirements.txt

# NVIDIA graphics card? Add this too:
pip install warp-lang
```

**Faster CPU rendering (recommended):** compile the C++ modules once. This also builds the ray
search tree much faster for the other backends.

```bash
python native/build.py
```

It needs g++ (on Windows from [MSYS2](https://www.msys2.org)) or clang++, and a CPU with AVX2, which
most Intel and AMD CPUs since about 2015 have. Without it everything still works, only slower. Run it
again after changing or updating the code in `native/`; until then the Python version is used.

**Python version:** Taichi has no build for Python 3.14+ yet, so the install skips it there.
On those versions you need an NVIDIA card (Warp) to render on the GPU; otherwise you get the CPU.

Some model formats need something extra:

| Format | Also needs |
|---|---|
| `.obj` | Nothing |
| `.fbx`, `.glb`, `.gltf` | The [Assimp](https://github.com/assimp/assimp) library (`pyassimp` is only a wrapper around it) |
| `.blend` | [Blender](https://www.blender.org/) installed and on your PATH |

## Usage

No models are included, so bring your own. The `models/` folder is ignored by git.

```bash
# Quick preview
python render.py models/car.obj --samples 4

# Better quality
python render.py models/car.obj --samples 128

# Several camera positions in one run
python render.py models/car.obj --views "5 2 8" "10 3 0" --lookat 0 1 -2

# Cache the processed scene so the next run starts faster
python render.py models/car.obj --bvh car.npz
```

Each render saves a finished image, `img/render.png`, and the raw HDR data, `img/render.npy`.
With `--views` the files are numbered: `render_001.png`, `render_002.png` and so on.

### Options

| Option | Default | What it does |
|---|---|---|
| `--backend NAME` | `auto` | `auto`, `gpu` (Warp or Taichi), `cpu` (C++ or Numba), or one of `warp`, `taichi`, `cpp`, `numba` |
| `--samples N` | 128 | Rays per pixel. Higher is cleaner but slower; powers of 2 (16, 64, 128) spread best |
| `--lookfrom X Y Z` | from config | Camera position |
| `--lookat X Y Z` | from config | Point the camera looks at |
| `--views "X Y Z" ...` | | Several camera positions, one image each |
| `--scale S` | 0.1 | Model size |
| `--translate X Y Z` | 0 -0.55 -2 | Model position |
| `--colour R G B` | blue | Model colour (0–1), when it has no materials of its own |
| `--metalness M` | 0 | 0–1, where 1 is fully metal |
| `--roughness R` | 1 | 0–1, how blurry metal reflections are |
| `--transmission T` | 0 | 0–1, where 1 is clear glass |
| `--ignore-fbx-materials` | off | Use the colour and material options above instead of the materials in an FBX or GLB file |
| `--output PATH` | `img/render` | Output path without the extension |
| `--bvh FILE.npz` | | Load the scene from this cache, or create it if missing |

A `--bvh` cache stores the model with its size, position, colour and material. Delete it after changing any of those.

Resolution, lens, focal length and bounce limit are set in [`raytracer/config.py`](raytracer/config.py).

## How a backend is chosen

With `--backend auto`, these are tried in order:

1. **Warp**, if there is an NVIDIA card
2. **Taichi**, on any other GPU
3. **C++**, on the CPU, if it has been compiled
4. **Numba**, on the CPU

The next one takes over if a backend:

- isn't installed, or has no matching hardware
- reports an error, such as running out of memory, even partway through
- produces an image full of invalid pixels

The interrupted view is rendered again from the start, and the rest of the run stays on the new
backend. The reason is always printed:

```
[Backend] Skipping Warp (NVIDIA GPU): no NVIDIA GPU found
[Backend] Using Taichi (GPU)
```

Naming one backend, such as `--backend cpp`, turns the fallback off, so a failure stops with an error.
If a graphics driver crash kills Python itself, nothing can take over; rerun with `--backend cpu`.

The first render on any backend except C++ spends extra time compiling, often 20–60 seconds.

## Project layout

```
render.py              Command-line entry point
raytracer/
  config.py            Resolution, camera and quality settings
  objects.py           Plane, Sphere and World
  mesh.py              Model loading
  bvh.py               Builds the tree that lets rays skip most triangles
  scene.py             Turns the world into arrays; saves and loads the cache
  camera.py            Camera setup
  native.py            Loads the compiled C++ modules
  sampling.py          Evenly spread (Sobol) random samples
  postprocess.py       Tone mapping, bloom and saving
  backends/
    __init__.py        Chooses a backend and handles the fallback
    base.py            What all backends share
    warp_gpu.py        NVIDIA GPUs
    taichi_gpu.py      Other GPUs
    cpp_cpu.py         CPU, passes the scene to the C++ code
    numba_cpu.py       CPU, when the C++ code isn't compiled
native/                C++ modules
  build.py             Compiles them
  bvh.cpp              Same job as raytracer/bvh.py
  tracer.cpp           The CPU renderer
CHANGELOG.md           What changed, with measurements
tests/                 Checks that all backends draw the same picture
assets/                Environment map (not used yet)
web/                   Dashboard mock-up (not connected yet)
img/, hdr/             Renders
```

The tracing code exists four times, written for different hardware: `warp_gpu.py`, `taichi_gpu.py`,
`numba_cpu.py` and `native/tracer.cpp`. If you change one, change the others and run
`python tests/compare_backends.py`. After changing C++ code, also run `python tests/check_native.py`.

## Known issues

- FBX and GLB: only colour and glow textures are used. Parts whose metalness comes from a texture are drawn matte.
- OBJ and `.blend` models use only their first texture, applied to the whole model. Plain colours from the `.mtl` file are ignored too.
- Glass with a hole or gap in its surface counts as a thin sheet, so it doesn't bend light.
