# Changelog

## Unreleased

### Added: HDRI backgrounds (2026-12-28)

`--hdri FILE` surrounds the scene with a 360° photo that also lights it, on all four backends.
`--hdri-rotate` turns it, `--hdri-strength` sets the brightness, and `--no-floor` hides the checkerboard.
The preview window has keys for all of these and saves them in the layout file.

Light rays are aimed at the bright parts of the photo, such as the sun. In a test with matte and
metal balls this left 19 bright dots instead of 688 in the same time. The average brightness is within
0.1% of a slow render without aiming. That test takes about 1.6 times as long as with the plain sky.

### Fixed: half-metal materials were too bright (2026-12-28)

Materials with a metalness between 0 and 0.5 got their full matte light from lamps, plus the metal part.
A test ball with metalness 0.4 was 5% too bright. Other materials look the same as before.

### Added: several models and a preview window (2026-12-28)

- `preview.py` opens a live window to place, turn and resize models and to find the camera position.
  It saves a layout file, which `render.py` renders on any computer.
- `render.py` has new options: `--add` for more models, `--rotate`, and `--models` for layout files.
- Solid glass is now recognised per model, so one inside-out model no longer affects the others.
- The preview shows about 30 frames per second for the test car on an i5-13500H, and 14 in a closed room.

### Changed: several GPUs (2026-12-28)

Warp now uses every NVIDIA GPU. Each renders different samples, and the results are added up.

### Added: `--resolution` (2026-12-28)

`--resolution 1280 720` sets the image size. Before, it could only be changed in `config.py`.
The default is now 4K (3840×2160), which takes about 4 times as long as 1920×1080.

### Added: Russian roulette (2026-12-28)

Paths that carry less than 10% of their light may now stop early. Those that go on are brightened
to match, so the picture keeps the same brightness. All four backends do this.

| Render time, before → after | C++ | Numba | Taichi (Iris Xe) | Warp (on the CPU) |
|---|---|---|---|---|
| Dark closed room | **1.6× faster** | 1.7× | 1.5× | 1.8× |
| Light closed room | 1.1× | 1.2× | 1.1× | 1.2× |
| Test scene (open) | about 5% slower | same | 1.2× | 1.1× |
| Car (open) | same | same | 1.1× | not measured |

- Grain is up by at most 2% (dark room, 128 samples), and by 0.2% or less elsewhere.
- Differences under about 10% are within the measuring noise. In C++, the small loss in the test scene
  comes from the compiler arranging the code differently: it stays with roulette turned off.
- The textbook version, which stops paths much sooner, was tried first and dropped. It was up to 3.5×
  faster but added at least as much grain as it saved time.

**Checked:** all four backends agree on the test scene and the dark room. Not yet run on an NVIDIA card.

### Added: C++ modules (2026-12-28)

CPU rendering and the ray search tree (BVH) now run in C++. Compile once with
`python native/build.py`. Without that, the Python versions run as before.

| Car, 178,224 triangles, i5-13500H | Before | After |
|---|---|---|
| Whole run, 1024×1024 at 128 samples | 58.3 s | **6.9 s** (8.4× faster) |
| Render, 16 samples | 5.69 s | 1.13 s (5.0×) |
| Building the tree | about 3–4 s | 0.07 s |
| Ray search alone | 67 ms | 17 ms (3.9×) |

- The speed comes mainly from testing 8 boxes or 8 triangles at once (AVX2), visiting the nearest
  box first, and stopping shadow rays at the first thing they hit.
- New backend `cpp`. `auto` tries Warp, Taichi, C++, then Numba. `--backend cpu` now means C++, then
  Numba; use `--backend numba` for Numba only.
- GPU renders are not faster, but with Taichi the model is ready sooner.

**Checked:** all four backends draw the same picture; at least 99.99% of rays hit the same thing as
in Numba; the trees are equally good; clear glass in even light is invisible; no memory or thread
errors found by the compiler's checkers. Compiles on Windows (g++) and Linux (g++, clang++). Not tried
on macOS.

### Fixed: solid glass (2026-12-28)

- Light leaving glass now bends back out. Before, it bent as if it were entering a second time.
  Glass balls now show the scene upside down, as real ones do.
- Glass now also reflects light trapped inside it at shallow angles.
- Single sheets of glass, such as car windows, no longer bend light, because they have no inside.
  Loading a model works out which glass is solid and which is a sheet, and prints the count.
- Works for models with inside-out triangles, and with existing `--bvh` caches.

**Checked:** bending matches Snell's law, clear glass in even light is invisible (no light lost or
gained), and all three backends agree on an Iris Xe laptop, with Warp run on the CPU. Not yet run
on an NVIDIA card.

### Fixed: materials in FBX and GLB files (2026-12-28)

- Colour, metalness, roughness, transparency and glow are now read. Before, every untextured
  part came out plain white.
- Textures built into the file go to the right place. Some were mixed up, for example a glow
  picture used as the surface colour.
- Metalness *textures* are still not supported. Parts that use one are drawn matte.
- `pygltflib` is no longer needed.

### Fixed: glowing triangles (2026-12-28)

- They lit the scene too brightly: 3.5% on average in the test scene, up to 21% in places.
  The picture now matches a separate check render that has no light sampling.
- Each hit now samples one glowing triangle instead of all of them. A model with a glow texture
  has thousands: a 15,452-triangle helmet did not finish in 95 s before, and now takes seconds.
- Glowing triangles also reflect light, so the unlit parts of a glow texture no longer go black.

### Fixed: Sobol sampling (2026-12-28)

The Sobol points were scrambled in the wrong bit order, which turned them into ordinary random
numbers. They now keep their even spread, so there is less grain for the same render time.

| Grain at 128 samples | Before | After |
|---|---|---|
| Car | 0.0129 | 0.0078 (**1.6× less**, like 2.7× the samples) |
| Test scene with lights, metal and glass | 0.0208 | 0.0103 (2.0× less, partly from the light fix) |

- Position in the pixel and first bounce direction now use separate samples; they used to share one.
- The blue-noise tile (`bn_tile.npy`) is gone. The scramble cancelled its effect. Delete old copies.
- Sample counts that are powers of 2 (16, 64, 128) now work best, instead of square numbers.

Delete `--bvh` caches made from FBX or GLB files: they still hold the old materials.

**Checked**
- All three backends agree (`tests/compare_backends.py`) on an Iris Xe laptop and on each of two
  Tesla T4s. The T4 run also read all seven kinds of test material correctly from a GLB file.
- T4 render time, 1024×1024 at 64 samples (best of 10; the helmet has 15,452 glowing triangles):

| | Car, before | Car, after | Helmet, after |
|---|---|---|---|
| Warp | 610 ms | 632 ms | 1308 ms |
| Taichi | 1235 ms | 1264 ms | 3096 ms |

- After the T4 run, one line in `scene.py` changed: parts with a glow texture but zero glow no
  longer count as lights. That was only checked on the laptop.

### Changed: one better BVH instead of two (2026-12-28)

The BVH is the tree of boxes that lets a ray skip most triangles. Loading a model used to
build a good tree (SAH) in `mesh.py`, throw it away, and render with a simpler one (median
split) built in `scene.py`. Now a single SAH tree is built in `raytracer/bvh.py` and used for
rendering by Taichi and Numba. Warp still builds its own.

- `mesh.py` hands over plain arrays (`Mesh.tris`) instead of one Python object per triangle.
- Building no longer starts worker processes, so `num_workers` is gone from the config.
- Existing `--bvh` caches still load, but keep their old tree. Delete them to get the new one.

**Results** on two test models: an uneven "car" (178,224 triangles: dense wheels and bolts,
sparse body) and an evenly spread ball (176,000).

| | Car | Ball |
|---|---|---|
| Render, Taichi on a Tesla T4 | 649 → 305 ms (**2.1× faster**) | 357 → 321 ms (1.1×) |
| Render, Numba on Kaggle's 4-core CPU | 1643 → 1396 ms (1.2×) | 1323 → 1278 ms (1.0×) |
| Boxes tested per ray | 168 → 83 | 88 → 88 |
| Triangles tested per ray | 57.5 → 14.0 | 28.3 → 11.6 |
| Load, laptop | about 17 → 4.5 s | not measured |

GPU renders are 1024×1024 at 16 samples, CPU renders 512×512 at 4 samples, best of 7–9 runs,
compile time excluded. The pictures did not change.

**Checked**
- No wrong hits in 3,000 rays against brute force; identical, flat and tiny meshes also build correctly.
- Kaggle, 2× Tesla T4, Python 3.13: `tests/compare_backends.py` passes on each GPU for Warp,
  Taichi and Numba. `render.py` picks Warp by itself. A GLB model's shape loads correctly, but
  its materials did not (fixed above).
- For reference, Warp renders the same car view in 163 ms and the ball in 112 ms.
- Notebook (private): <https://www.kaggle.com/code/bobobobobobobobobobo/path-tracer-t4-smoke-test>
