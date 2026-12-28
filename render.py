"""Command-line entry point. See README.md or run: python render.py --help"""
import argparse
import os
import time
import numpy as np

from raytracer import environment, layout, objects
from raytracer import scene as scene_io
from raytracer.backends import CHOICES, Renderer
from raytracer.config import Config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Model (.obj, .fbx, .glb, .gltf, .blend), or a layout file (.json) "
                                      "made with preview.py")
    parser.add_argument("--scale",     type=float, default=0.1)
    parser.add_argument("--colour",    type=float, nargs=3, default=[0.192, 0.549, 0.906], metavar=("R", "G", "B"))
    parser.add_argument("--roughness",    type=float, default=1.0,
                        help="0-1, blur of metal reflections (needs --metalness)")
    parser.add_argument("--metalness",    type=float, default=0.0,
                        help="0-1, 1 = fully metal")
    parser.add_argument("--transmission", type=float, default=0.0,
                        help="0-1, 1 = clear glass")
    parser.add_argument("--translate", type=float, nargs=3, default=[0.0, -0.55, -2.0], metavar=("X", "Y", "Z"))
    parser.add_argument("--rotate",    type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                        help="Turn the model by these angles in degrees; Y turns it on the spot")
    parser.add_argument("--add",       nargs="+",  action="append", default=[], metavar="FILE X Y Z [SCALE [TURN]]",
                        help="Add another model at X Y Z. Can be used several times. "
                             "SCALE is the same as --scale if left out; TURN is in degrees")
    parser.add_argument("--models",    type=str,   default=None, metavar="FOLDER",
                        help="Folder to look in for the models and HDRI named in a layout file")
    parser.add_argument("--hdri",      type=str,   default=None, metavar="FILE",
                        help="360 degree photo (.hdr) that surrounds and lights the scene")
    parser.add_argument("--hdri-rotate", type=float, default=None, metavar="DEGREES",
                        help="Turn the HDRI, to move the sun")
    parser.add_argument("--hdri-strength", type=float, default=None, metavar="S",
                        help="Brightness of the HDRI. 1 = as photographed")
    parser.add_argument("--floor", action=argparse.BooleanOptionalAction, default=None,
                        help="Show the checkerboard floor (default), or leave it out with --no-floor")
    parser.add_argument("--output",    type=str,   default="img/render",
                        help="Base path for output files")
    parser.add_argument("--lookfrom",  type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Single camera position (overrides raytracer/config.py)")
    parser.add_argument("--lookat",    type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Camera target")
    parser.add_argument("--samples",   type=int,   default=None,
                        help="Samples per pixel (overrides raytracer/config.py)")
    parser.add_argument("--resolution", type=int,  nargs=2, default=None, metavar=("WIDTH", "HEIGHT"),
                        help="Image size in pixels (overrides raytracer/config.py)")
    parser.add_argument("--views",     type=str,   nargs="+", default=None,
                        metavar="\"X Y Z\"",
                        help="Multiple lookfrom positions — renders one image per view, "
                             "BVH built only once. Use with --lookat for the shared target. "
                             "Example: --views \"5 2 8\" \"10 3 0\" \"-5 2 8\"")
    parser.add_argument("--ignore-fbx-materials", action="store_true",
                        help="Ignore FBX material data and use --colour and the material flags instead")
    parser.add_argument("--bvh",       type=str,   default=None,
                        metavar="PATH",
                        help="Path to a .npz scene cache. If the file exists, skip BVH "
                             "build and load directly. If it doesn't exist, build and save it.")
    parser.add_argument("--backend",   choices=list(CHOICES),
                        default="auto",
                        help="auto (default): Warp on NVIDIA cards, Taichi on other GPUs, "
                             "then the CPU. gpu: Warp or Taichi. cpu: C++, then Numba. "
                             "Others use only that one")
    args = parser.parse_args()

    if args.samples is not None:
        Config.antialising_samples = args.samples
    if args.resolution is not None:
        if min(args.resolution) < 1:
            parser.error("--resolution needs two numbers above 0")
        Config.img_width, Config.img_height = args.resolution
        Config.aspect_ratio = Config.img_width / Config.img_height
        Config.viewport_width = Config.viewport_height * Config.aspect_ratio

    if any(len(extra) not in (4, 5, 6) for extra in args.add):
        parser.error("--add needs FILE X Y Z, then optionally SCALE and TURN")

    t_start = time.perf_counter()
    placed, saved = [], dict.fromkeys(layout.SETTINGS)
    if args.model.lower().endswith(".json"):
        placed, saved = layout.load(args.model, args.models)
    # An option on the command line wins from the layout file
    choose = lambda *options: next((o for o in options if o is not None), None)
    hdri = choose(args.hdri, saved["hdri"])
    if hdri:  # first, so a wrong path shows up before the slow part
        sky = environment.load(hdri, choose(args.hdri_rotate, saved["hdri_rotate"], 0.0),
                               choose(args.hdri_strength, saved["hdri_strength"], 1.0))
    elif args.hdri_rotate is not None or args.hdri_strength is not None:
        parser.error("--hdri-rotate and --hdri-strength need --hdri FILE")

    if args.bvh and os.path.exists(args.bvh):
        # Fast path — load pre-built scene from disk
        scene = scene_io.load(args.bvh)
    else:
        # Build from scratch
        world = objects.World()
        world.add_object(objects.Plane(
            point=np.array([0.0, -1.0, 0.0]),
            normal=np.array([0.0, 1.0, 0.0]),
        ))
        material = dict(colour=args.colour, roughness=args.roughness, metalness=args.metalness,
                        transmission=args.transmission, ignore_fbx_materials=args.ignore_fbx_materials)
        if not placed:
            placed.append(layout.Placed(args.model, args.scale, args.translate, args.rotate, **material))
        for file, *numbers in args.add:
            x, y, z, *rest = map(float, numbers)
            scale, turn = [*rest, *(args.scale, 0.0)[len(rest):]]
            placed.append(layout.Placed(file, scale, (x, y, z), (0, turn, 0), **material))
        for model in placed:
            world.add_object(model)
        # Key light — front-right, above the car
        # world.add_object(objects.Sphere(
        #     center=np.array([4.0, 5.0, 4.0]),
        #     radius=0.8,
        #     colour=np.array([1.0, 0.95, 0.85]),
        #     material="emissive",
        #     emission_intensity=12.0,
        # ))
        # Fill light — front-left, lower and softer
        # world.add_object(objects.Sphere(
        #     center=np.array([-4.0, 2.0, 3.0]),
        #     radius=0.8,
        #     colour=np.array([0.7, 0.8, 1.0]),
        #     material="emissive",
        #     emission_intensity=5.0,
        # ))
        scene = scene_io.build(world)
        if args.bvh:
            scene_io.save(scene, args.bvh)

    if hdri:
        scene.update(sky)
    if not choose(args.floor, saved["floor"], True):
        scene["n_planes"] = np.array(0)

    print(f"[Setup] Done in {time.perf_counter() - t_start:.1f}s")

    # Build list of (lookfrom, lookat) pairs to render
    lookat = np.array(choose(args.lookat, saved["lookat"], Config.lookat), dtype=np.float32)

    if args.views:
        camera_list = []
        for v in args.views:
            vals = [float(x) for x in v.split()]
            if len(vals) != 3:
                raise ValueError(f"--views entry must be 3 floats, got: {v!r}")
            camera_list.append(np.array(vals, dtype=np.float32))
    else:
        lookfrom = np.array(choose(args.lookfrom, saved["lookfrom"], Config.lookfrom), dtype=np.float32)
        camera_list = [lookfrom]

    renderer = Renderer(scene, args.backend)
    for idx, lookfrom in enumerate(camera_list, start=1):
        Config.lookfrom      = lookfrom
        Config.lookat        = lookat
        Config.camera_center = lookfrom
        Config.focus_dist    = float(np.linalg.norm(lookfrom - lookat))

        suffix = f"_{idx:03d}" if len(camera_list) > 1 else ""
        Config.save_path     = f"{args.output}{suffix}.png"
        Config.hdr_save_path = f"{args.output}{suffix}.npy"

        t_render = time.perf_counter()
        renderer.render()
        print(f"[Render {idx}/{len(camera_list)}] "
              f"lookfrom={lookfrom.tolist()} | "
              f"{time.perf_counter() - t_render:.1f}s | "
              f"saved {Config.save_path}")

    elapsed = time.perf_counter() - t_start
    print(f"[Done] Total: {elapsed:.1f}s ({elapsed/60:.1f} min)")
