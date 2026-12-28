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
| | Windows: put `assimp.dll` in `native/assimp/`, for example from the [conda-forge package](https://anaconda.org/conda-forge/assimp/files). Ubuntu, Kaggle: `apt-get install libassimp5` |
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

### Arrange a scene in the preview window

```bash
# On a computer with a screen: place models, move the camera, press Enter to save
python preview.py models/room.glb models/car.glb --save scene.json

# Then render it, here or on another computer
python render.py scene.json --samples 256
```

| Camera | | Object | |
|---|---|---|---|
| W A S D, Q E | Move, down / up | Right drag | Select an object and slide it over the floor |
| Left drag | Look around | Tab | Select the next object, or a room you are inside |
| + − | Faster / slower | I K J L, U O | Move, down / up |
| R | Back to the start | Z X | Turn |
| Enter | Save and close | C V | Smaller / bigger (with Shift: half / double) |
| Esc | Close without saving | G | Drop onto whatever is below |
| [ ] | Turn the HDRI | , . | HDRI darker / brighter |
| F | Floor on / off | | |

`python preview.py scene.json` opens a saved scene again; add more model files to put them in it.

The layout file only names the models, so take those along to another computer. If they are in a
different folder there, say where: `python render.py scene.json --models /path/to/models`.

Without the window, `--add` places more models: `python render.py room.glb --scale 1 --add car.glb 1 0 -2 0.5 90`
puts the car at 1 0 -2, at half size, turned by 90 degrees.

### Use a photo as the background (HDRI)

```bash
python render.py models/car.obj --hdri assets/background.hdr
python render.py models/car.obj --hdri assets/background.hdr --hdri-rotate 120 --no-floor
```

The 360° photo surrounds the scene, shows up in reflections, and lights everything, with shadows from
its sun. `preview.py` takes `--hdri` as well and stores it in the layout file.

Use `.hdr` files; [Poly Haven](https://polyhaven.com/hdris) has many free ones. Ordinary photos (`.jpg`,
`.png`) work too, but their sun is too dim to cast real shadows.

### Options

| Option | Default | What it does |
|---|---|---|
| `--backend NAME` | `auto` | `auto`, `gpu` (Warp or Taichi), `cpu` (C++ or Numba), or one of `warp`, `taichi`, `cpp`, `numba` |
| `--samples N` | 128 | Rays per pixel. Higher is cleaner but slower; powers of 2 (16, 64, 128) spread best |
| `--resolution W H` | 3840 2160 | Image size in pixels |
| `--lookfrom X Y Z` | from config | Camera position |
| `--lookat X Y Z` | from config | Point the camera looks at |
| `--views "X Y Z" ...` | | Several camera positions, one image each |
| `--scale S` | 0.1 | Model size |
| `--translate X Y Z` | 0 -0.55 -2 | Model position |
| `--rotate X Y Z` | 0 0 0 | Turns the model, in degrees. Y turns it on the spot |
| `--add FILE X Y Z [SCALE [TURN]]` | | Adds another model. Can be used several times |
| `--models FOLDER` | | Where to find the models named in a layout file |
| `--hdri FILE` | | 360° photo (`.hdr`) that surrounds and lights the scene |
| `--hdri-rotate DEGREES` | 0 | Turns the photo, to move the sun |
| `--hdri-strength S` | 1 | Brightness of the photo |
| `--floor`, `--no-floor` | on | Shows or hides the checkerboard floor |
| `--colour R G B` | blue | Model colour (0–1), when it has no materials of its own |
| `--metalness M` | 0 | 0–1, where 1 is fully metal |
| `--roughness R` | 1 | 0–1, how blurry metal reflections are |
| `--transmission T` | 0 | 0–1, where 1 is clear glass |
| `--ignore-fbx-materials` | off | Use the colour and material options above instead of the materials in an FBX or GLB file |
| `--output PATH` | `img/render` | Output path without the extension |
| `--bvh FILE.npz` | | Load the scene from this cache, or create it if missing |

In a layout file each model has its own size and position, so `--scale` and `--translate` don't change those.

A `--bvh` cache stores the model with its size, position, colour and material. Delete it after changing any of those.
The HDRI and the floor aren't part of it, so those can be changed freely.

The default resolution, lens, focal length and bounce limit are set in [`raytracer/config.py`](raytracer/config.py).

## How a backend is chosen

With `--backend auto`, these are tried in order:

1. **Warp**, if there is an NVIDIA card. With several, it uses them all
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

With several NVIDIA GPUs, each one renders different samples and the results are added up. Every GPU
needs enough memory for the whole scene; one that doesn't have it is left out. To use only some of
them, set `CUDA_VISIBLE_DEVICES`, for example to `0`. Taichi and the CPU backends don't use extra GPUs.

Naming one backend, such as `--backend cpp`, turns the fallback off, so a failure stops with an error.
If a graphics driver crash kills Python itself, nothing can take over; rerun with `--backend cpu`.

The first render on any backend except C++ spends extra time compiling, often 20–60 seconds.

## Project layout

```
render.py              Command-line entry point
preview.py             Window for arranging a scene and finding the camera position
raytracer/
  config.py            Resolution, camera and quality settings
  objects.py           Plane, Sphere and World
  mesh.py              Model loading
  bvh.py               Builds the tree that lets rays skip most triangles
  scene.py             Turns the world into arrays; saves and loads the cache
  camera.py            Camera setup
  environment.py       HDRI backgrounds
  layout.py            Several models in one scene, layout files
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
assets/                An HDRI background
img/, hdr/             Renders
```

The tracing code exists four times, written for different hardware: `warp_gpu.py`, `taichi_gpu.py`,
`numba_cpu.py` and `native/tracer.cpp`. If you change one, change the others and run
`python tests/compare_backends.py`. After changing C++ code, also run `python tests/check_native.py`.

## Known issues

- FBX and GLB: only colour and glow textures are used. Parts whose metalness comes from a texture are drawn matte.
- OBJ and `.blend` models use only their first texture, applied to the whole model. Plain colours from the `.mtl` file are ignored too.
- Sunlight from an HDRI doesn't shine straight through glass, so car interiors look a bit too dark.
- Glass with a hole or gap in its surface counts as a thin sheet, so it doesn't bend light.
