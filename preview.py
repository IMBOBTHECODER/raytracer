"""Arrange a scene and find the camera position in a live window, then render it with render.py.

    python preview.py room.glb car.glb          place models, saves scene.json
    python preview.py scene.json                carry on with a saved scene
    python render.py scene.json --samples 256   the real render, here or on another computer

It shows a small, quick render. While nothing moves, the picture is rendered again with more
and more samples, so it clears up. Needs a screen, so it doesn't run on Kaggle or Colab.
"""
import argparse
import contextlib
import io
import math
import time

import cv2
import numpy as np

from raytracer import environment, layout, objects, scene as scene_io
from raytracer.backends import CHOICES, Renderer
from raytracer.camera import make_camera
from raytracer.config import Config
from raytracer.postprocess import tone_map

PREVIEW_HEIGHT = 270              # pixels rendered; the window shows them larger
WINDOW_HEIGHT  = 720
SAMPLE_STEPS   = [1, 4, 16, 64]   # samples per pixel: first while moving, then standing still
QUICK_REBUILD  = 0.08             # seconds; slower scenes show only the outline until the object stops
REBUILD_DELAY  = 0.25
FLOOR          = -1.0             # height of the checkerboard that render.py adds
HDRI_WIDTH     = 2048             # pixels; plenty for this small picture, and quick to turn
TITLE = "Preview"
CAMERA_HELP = ["CAMERA", "W A S D  move", "Q E  down / up", "left drag  look around", "+ -  speed", "R  back to start"]
OBJECT_HELP = ["OBJECT", "right drag  slide it", "Tab  select the next one", "I K J L  move", "U O  down / up",
               "Z X  turn", "C V  smaller / bigger", "  (with Shift: half / double)", "G  drop onto what is below"]
SCENE_HELP  = ["SCENE", "[ ]  turn the HDRI", ", .  HDRI darker / brighter", "F  floor on / off"]
END_HELP    = ["Enter  save and close", "Esc  close without saving"]
ENTER, ESCAPE, TAB = (10, 13), 27, 9


class FlyCamera:
    """Camera position and viewing direction, moved by keys and the mouse."""

    def __init__(self, lookfrom, lookat):
        self.start = np.array(lookfrom, dtype=np.float64), np.array(lookat, dtype=np.float64)
        self.reset()

    def reset(self):
        self.position, target = self.start[0].copy(), self.start[1]
        ahead = target - self.position
        # The saved target stays this far ahead, which is also the distance in focus
        self.distance = max(float(np.linalg.norm(ahead)), 1e-3)
        self.yaw = math.atan2(ahead[0], -ahead[2])
        self.pitch = math.asin(np.clip(ahead[1] / self.distance, -1, 1))
        self.turn(0, 0)
        self.speed = self.distance * 0.04

    def turn(self, right, up):
        """Turn by these angles. Stops just short of straight up or down, where "up" is undefined."""
        self.yaw += right
        self.pitch = float(np.clip(self.pitch + up, -1.55, 1.55))

    @property
    def forward(self):
        return np.array([math.sin(self.yaw) * math.cos(self.pitch), math.sin(self.pitch),
                         -math.cos(self.yaw) * math.cos(self.pitch)])

    @property
    def lookat(self):
        return self.position + self.forward * self.distance

    def level_axes(self):
        """Directions to the right and ahead, both level with the floor."""
        return (np.array([math.cos(self.yaw), 0.0, math.sin(self.yaw)]),
                np.array([math.sin(self.yaw), 0.0, -math.cos(self.yaw)]))

    def key(self, key):
        """Handle a key. Returns True if it was one of the camera's."""
        side = self.level_axes()[0]
        moves = {"w": self.forward, "s": -self.forward, "d": side, "a": -side,
                 "e": np.array([0.0, 1.0, 0.0]), "q": np.array([0.0, -1.0, 0.0])}
        if key in moves:
            self.position += moves[key] * self.speed
        elif key in "+=":
            self.speed *= 1.5
        elif key in "-_":
            self.speed /= 1.5
        elif key == "r":
            self.reset()
        else:
            return False
        return True

    def apply(self):
        """Make this the camera that make_camera() uses."""
        Config.lookfrom = Config.camera_center = self.position.astype(np.float32)
        Config.lookat = self.lookat.astype(np.float32)
        Config.focus_dist = self.distance


def closest_hit(obj, origin, direction):
    """Distance to an object along a ray (inf = missed). Möller-Trumbore on all triangles at once."""
    v0, v1, v2 = (obj.tris[name] for name in layout.POINTS)
    e1, e2, s = v1 - v0, v2 - v0, origin - v0
    h = np.cross(direction, e2)
    with np.errstate(all="ignore"):
        f = 1.0 / np.einsum("ij,ij->i", e1, h)
        u = f * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = f * (q @ direction)
        t = f * np.einsum("ij,ij->i", e2, q)
        hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    return float(t[hit].min()) if hit.any() else math.inf


class Preview:

    def __init__(self, placed, settings, backend="auto"):
        """settings: see layout.SETTINGS. lookfrom and lookat must be given."""
        self.objects = placed
        self.camera = FlyCamera(settings["lookfrom"], settings["lookat"])
        self.hdri = settings["hdri"]
        self.hdri_rotate = settings["hdri_rotate"] or 0.0
        self.hdri_strength = 1.0 if settings["hdri_strength"] is None else settings["hdri_strength"]
        self.floor = settings["floor"] is not False
        self.photo = environment.read(self.hdri) if self.hdri else None
        self.moved = True         # objects moved since the scene was built
        self.backend_name = backend
        self.renderer = self.scene = None
        self.selected = None      # index in objects
        self.look_from = None     # last mouse position while looking around
        self.grab = None          # (height, last point) while sliding an object
        self.rebuild_at = None    # when to put moved objects into the scene
        self.changed = True       # the picture has to be rendered again
        self.redraw = False       # only the outline and text changed
        self.last = None          # last picture and its number of samples
        self.result = None        # "save" or "quit" when done
        self.camera.apply()
        self.rebuild(quiet=False)

    # ── Scene ────────────────────────────────────────────────────────────────

    def rebuild(self, quiet=True):
        """Bring the scene up to date and restart the backend."""
        start = time.perf_counter()
        world = objects.World([objects.Plane(np.array([0.0, FLOOR, 0.0]), np.array([0.0, 1.0, 0.0])), *self.objects])
        with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            if self.moved:
                self.scene = scene_io.build(world, self.scene["tex_atlas"] if self.scene else None)
                self.moved = False
            if self.hdri:
                self.scene.update(environment.prepare(self.photo, self.hdri_rotate, self.hdri_strength, HDRI_WIDTH))
            self.scene["n_planes"] = np.array(int(self.floor))
            if self.renderer:
                self.renderer.close()
            # C++ first: it starts at once, and is quick enough at this size
            self.renderer = Renderer(self.scene, self.backend_name, prefer="cpp")
            self.backend = self.renderer.start()
        self.rebuild_time = time.perf_counter() - start
        self.rebuild_at = None
        self.changed = True

    def object_moved(self):
        self.moved = True
        self.rebuild_soon()

    def rebuild_soon(self):
        quick = self.rebuild_time < QUICK_REBUILD
        self.rebuild_at = time.perf_counter() + (0 if quick else REBUILD_DELAY)
        self.redraw = True

    # ── Between window and scene ─────────────────────────────────────────────

    def ray(self, x, y):
        """Direction into the scene through a window pixel."""
        cam = make_camera()
        pixel = (cam.pixel00 + cam.delta_u * (x * Config.img_width / self.window_width - 0.5)
                 + cam.delta_v * (y * Config.img_height / WINDOW_HEIGHT - 0.5))
        direction = pixel - cam.center
        return direction / np.linalg.norm(direction)

    def project(self, a, b):
        """Window pixels of the line a-b, or None if it is behind the camera."""
        cam = make_camera()
        back = np.cross(cam.u, cam.v)
        ends = []
        for p, other in ((a, b), (b, a)):
            depth, other_depth = -(p - cam.center) @ back, -(other - cam.center) @ back
            near = self.camera.distance * 1e-3
            if depth < near:  # cut the line where it passes the camera
                if other_depth < near:
                    return None
                p = p + (other - p) * (near - depth) / (other_depth - depth)
                depth = near
            d = (p - cam.center) * Config.focal_length / depth
            x = (d @ cam.u / Config.viewport_width + 0.5) * self.window_width
            y = (0.5 - d @ cam.v / Config.viewport_height) * WINDOW_HEIGHT
            ends.append((int(np.clip(x, -1e5, 1e5)), int(np.clip(y, -1e5, 1e5))))
        return ends

    def around_camera(self, obj):
        """Is the camera inside this object's box? Then it is a room, and not for grabbing."""
        corners = obj.corners()
        return bool(np.all(self.camera.position >= corners.min(0)) and np.all(self.camera.position <= corners.max(0)))

    @property
    def window_width(self):
        return round(Config.img_width * WINDOW_HEIGHT / Config.img_height)

    # ── Mouse and keys ───────────────────────────────────────────────────────

    def on_mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.look_from = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            self.look_from = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.start_slide(x, y)
        elif event == cv2.EVENT_RBUTTONUP:
            self.grab = None
        elif event == cv2.EVENT_MOUSEMOVE and self.look_from and flags & cv2.EVENT_FLAG_LBUTTON:
            # The scene follows the mouse, as if you were dragging the picture
            angle = Config.viewport_height / Config.focal_length / WINDOW_HEIGHT
            self.camera.turn((self.look_from[0] - x) * angle, (y - self.look_from[1]) * angle)
            self.look_from = x, y
            self.camera.apply()
            self.changed = True
        elif event == cv2.EVENT_MOUSEMOVE and self.grab and flags & cv2.EVENT_FLAG_RBUTTON:
            self.slide(x, y)

    def start_slide(self, x, y):
        """Select the object under the mouse and hold on to the point that was clicked."""
        direction = self.ray(x, y)
        hits = [closest_hit(obj, self.camera.position, direction) for obj in self.objects]
        nearest = int(np.argmin(hits))
        self.selected = self.grab = None
        if math.isfinite(hits[nearest]) and not self.around_camera(self.objects[nearest]):
            self.selected = nearest
            point = self.camera.position + direction * hits[nearest]
            self.grab = point[1], point
        self.redraw = True

    def slide(self, x, y):
        """Move the held object level with the floor, so the held point stays under the mouse."""
        height, last = self.grab
        direction = self.ray(x, y)
        drop = height - self.camera.position[1]
        if abs(direction[1]) < 1e-3 or drop / direction[1] <= 0:
            return  # pointing at or above the horizon
        distance = drop / direction[1]
        if distance > 50 * self.camera.distance:
            return
        point = self.camera.position + direction * distance
        self.objects[self.selected].translate += point - last
        self.grab = height, point
        self.object_moved()

    def drop(self, obj):
        """Lower or raise an object so it stands on whatever is under its middle."""
        corners = obj.corners()
        low, high = corners.min(0), corners.max(0)
        top = np.array([(low[0] + high[0]) / 2, high[1], (low[2] + high[2]) / 2])
        others = [other for other in self.objects if other is not obj]
        below = min([closest_hit(other, top, np.array([0.0, -1.0, 0.0])) for other in others], default=math.inf)
        ground = max(top[1] - below, FLOOR if self.floor else -math.inf)
        if math.isfinite(ground):
            obj.translate[1] += ground - low[1]

    def object_key(self, letter):
        obj = self.objects[self.selected]
        right, ahead = self.camera.level_axes()
        up = np.array([0.0, 1.0, 0.0])
        moves = {"l": right, "j": -right, "i": ahead, "k": -ahead, "o": up, "u": -up}
        key = letter.lower()
        if key in moves:
            obj.translate += moves[key] * self.camera.speed * 0.5
        elif key in "zx":
            obj.change(turn=5 if key == "z" else -5)
        elif key in "cv":
            step = 2.0 if letter.isupper() else 1.05
            obj.change(resize=step if key == "v" else 1 / step)
        elif key == "g":
            self.drop(obj)
        else:
            return
        self.object_moved()

    def scene_key(self, key):
        """Handle a key for the floor or the HDRI. Returns True if it was one."""
        if key == "f":
            self.floor = not self.floor
        elif self.hdri and key in "[]":
            self.hdri_rotate = (self.hdri_rotate + (5 if key == "[" else -5)) % 360
        elif self.hdri and key in ",.":
            self.hdri_strength *= 1.1 if key == "." else 1 / 1.1
        else:
            return False
        self.rebuild_soon()
        return True

    def on_key(self, code):
        if code < 0:
            return
        code &= 0xFF
        if code in ENTER:
            self.result = "save"
        elif code == ESCAPE:
            self.result = "quit"
        elif code == TAB:
            self.selected = 0 if self.selected is None else self.selected + 1
            if self.selected == len(self.objects):
                self.selected = None
            self.redraw = True
        elif self.camera.key(chr(code).lower()):
            self.camera.apply()
            self.changed = True
        elif self.scene_key(chr(code).lower()):
            pass
        elif self.selected is not None:
            self.object_key(chr(code))

    # ── Picture ──────────────────────────────────────────────────────────────

    def render(self, samples):
        """Render the view. Returns None if something moves meanwhile; the first, quick one always finishes."""
        self.backend.spp = samples
        self.backend.begin(make_camera())
        for i in range(self.backend.steps):
            self.backend.step(i)
            if samples > SAMPLE_STEPS[0]:
                self.on_key(cv2.pollKey())
                if self.changed or self.redraw or self.rebuild_at or self.result:
                    return None
        return self.backend.image()

    def show(self):
        hdr, samples = self.last
        picture = (tone_map(np.nan_to_num(hdr))[..., ::-1] * 255).astype(np.uint8)
        picture = cv2.resize(picture, (self.window_width, WINDOW_HEIGHT), interpolation=cv2.INTER_LINEAR)
        lines = [*CAMERA_HELP, "", *OBJECT_HELP, "", *SCENE_HELP, "", *END_HELP, "",
                 "camera " + " ".join(f"{x:.2f}" for x in self.camera.position) + f"   {samples} samples"]
        if self.hdri:
            lines.append(f"HDRI turned {self.hdri_rotate:.0f}, strength {self.hdri_strength:.2f}")
        if self.selected is not None:
            obj = self.objects[self.selected]
            corners = obj.corners()
            for i in range(8):
                for bit in (1, 2, 4):
                    if not i & bit and (line := self.project(corners[i], corners[i | bit])):
                        cv2.line(picture, *line, (0, 200, 255), 1, cv2.LINE_AA)
            lines.append(f"{obj.name}: at " + " ".join(f"{x:.2f}" for x in obj.translate)
                         + f", scale {obj.scale:.3g}, turned {obj.rotate[1]:.0f}")
        # A dark panel keeps the text readable. An outline of thicker letters doesn't line up:
        # some OpenCV versions space thick text wider.
        font = cv2.FONT_HERSHEY_SIMPLEX, 0.48
        width = max(cv2.getTextSize(line, *font, 1)[0][0] for line in lines)
        panel = picture[:24 + 21 * len(lines), :width + 24]
        panel[:] = panel * 0.35
        for n, line in enumerate(lines):
            cv2.putText(picture, line, (12, 24 + 21 * n), *font, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(TITLE, picture)

    def run(self):
        """Show the window until the user closes it. Returns True to save."""
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(TITLE, self.on_mouse)
        level = 0
        try:
            while self.result is None:
                if self.rebuild_at and time.perf_counter() >= self.rebuild_at:
                    self.rebuild()
                if self.changed:
                    self.changed = False
                    level = 0
                if level < len(SAMPLE_STEPS) and not (self.redraw and level):
                    image = self.render(SAMPLE_STEPS[level])
                    if image is not None:
                        self.last = image, SAMPLE_STEPS[level]
                        self.redraw = True
                        level += 1
                if self.redraw and self.last:
                    self.redraw = False
                    self.show()
                idle = level == len(SAMPLE_STEPS) and not self.rebuild_at
                self.on_key(cv2.waitKeyEx(30 if idle else 1))
                if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:  # closed with the X
                    self.result = self.result or "quit"
        finally:
            cv2.destroyAllWindows()
            self.renderer.close()
        return self.result == "save"


    def settings(self):
        """What to write into the layout file."""
        hdri = dict(hdri=self.hdri, hdri_rotate=round(self.hdri_rotate, 2),
                    hdri_strength=round(self.hdri_strength, 4)) if self.hdri else {}
        return dict(lookfrom=self.camera.position, lookat=self.camera.lookat, floor=self.floor, **hdri)


def view_of(placed):
    """A camera position from which all objects are in view."""
    corners = np.concatenate([obj.corners() for obj in placed])
    middle = (corners.min(0) + corners.max(0)) / 2
    size = max(np.linalg.norm(corners.max(0) - corners.min(0)), 1e-3)
    return middle + np.array([0.45, 0.3, 0.6]) * size, middle


def fit(obj, first):
    """Bring a newly added model to a sensible starting size. Models from different places
    can be thousands of times too big or small next to each other."""
    size = lambda o: float(np.ptp(o.corners(), axis=0).max())
    share = size(obj) / max(size(first), 1e-9)
    if share > 1 or share < 0.05:
        obj.change(resize=1 / (3 * max(share, 1e-9)))
        print(f"[Preview] {obj.name} is {share:.3g} times the size of {first.name}, so its scale is now {obj.scale:.3g}")


def main():
    parser = argparse.ArgumentParser(description="Arrange a scene and find the camera position in a live window.")
    parser.add_argument("files", nargs="+", help="Models (.obj, .fbx, .glb, .blend) and layout files (.json)")
    parser.add_argument("--save", default=None, metavar="FILE.json",
                        help="Where to save the layout. Default: the layout file that was opened, or scene.json")
    parser.add_argument("--scale", type=float, default=None,
                        help="Size of models that aren't in a layout yet. Without it, the first one keeps "
                             "its own size, and others far too big or small next to it are adjusted")
    parser.add_argument("--resolution", type=int, nargs=2, default=None, metavar=("WIDTH", "HEIGHT"),
                        help="Size of the final image; only its shape matters here")
    parser.add_argument("--hdri", default=None, metavar="FILE",
                        help="360 degree photo (.hdr) that surrounds and lights the scene")
    parser.add_argument("--backend", choices=list(CHOICES), default="auto")
    args = parser.parse_args()
    if args.resolution and min(args.resolution) < 1:
        parser.error("--resolution needs two numbers above 0")

    try:
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        cv2.destroyAllWindows()
    except cv2.error:
        raise SystemExit("The preview needs a screen, so it doesn't work on Kaggle or Colab. "
                         "Run it on your own computer and take the layout file there.")

    placed, settings, save_to = [], dict.fromkeys(layout.SETTINGS), args.save
    for file in args.files:
        if file.lower().endswith(".json"):
            more, saved = layout.load(file)
            placed += more
            save_to = save_to or file
            settings.update({name: value for name, value in saved.items() if value is not None})
        else:
            placed.append(layout.Placed(file, scale=args.scale or 1.0))
            if args.scale is None and len(placed) > 1:
                fit(placed[-1], placed[0])
    save_to = save_to or "scene.json"
    if args.hdri:
        settings["hdri"] = args.hdri
    if settings["lookfrom"] is None or settings["lookat"] is None:
        settings["lookfrom"], settings["lookat"] = view_of(placed)

    width, height = args.resolution or (Config.img_width, Config.img_height)
    Config.img_height = PREVIEW_HEIGHT
    Config.img_width = max(1, round(PREVIEW_HEIGHT * width / height))
    Config.viewport_width = Config.viewport_height * Config.img_width / Config.img_height
    Config.antialising_samples = SAMPLE_STEPS[-1]
    window = Preview(placed, settings, args.backend)
    if window.run():
        layout.save(save_to, placed, **window.settings())
        print(f'[Preview] Now render it:  python render.py "{save_to}" --samples 128')
    else:
        print("[Preview] Closed without saving")


if __name__ == "__main__":
    main()
