"""Several models in one scene, each with its own position, size and rotation.

A layout file is JSON. render.py and the preview window can write it, or make one by hand:

  {"lookfrom": [4, 2, 5], "lookat": [0, 1, 0],
   "hdri": "sunset.hdr", "hdri_rotate": 90, "hdri_strength": 1, "floor": false,
   "objects": [
     {"file": "room.glb", "scale": 1, "translate": [0, 0, 0], "rotate": [0, 0, 0]},
     {"file": "chair.obj", "scale": 0.5, "translate": [1, 0, -2], "rotate": [0, 90, 0],
      "colour": [0.8, 0.2, 0.1], "roughness": 1, "metalness": 0, "transmission": 0}
   ]}

Only "objects" with a "file" each is required. The material values are for models without materials of their own.
"""
import json
import os
from pathlib import Path

import numpy as np

from .mesh import Mesh

MATERIAL_KEYS = ("colour", "roughness", "metalness", "transmission", "ignore_fbx_materials")
SETTINGS = ("lookfrom", "lookat", "hdri", "hdri_rotate", "hdri_strength", "floor")
POINTS, NORMALS = ("tri_v0", "tri_v1", "tri_v2"), ("tri_normal", "tri_n0", "tri_n1", "tri_n2")
_loaded = {}  # models already read, so using one twice reads it once


def _read(path, material):
    key = os.path.abspath(path), repr(sorted(material.items()))
    if key not in _loaded:
        material = dict(material, colour=np.array(material.get("colour", (0.8, 0.8, 0.8)), dtype=np.float64))
        _loaded[key] = Mesh(str(path), **material)
    return _loaded[key]


class Placed:
    """A model placed in the scene. scene.build() uses it like a Mesh."""

    def __init__(self, path, scale=1.0, translate=(0, 0, 0), rotate=(0, 0, 0), **material):
        self.path = str(path)
        self.material = material
        self.mesh = _read(path, material)
        self.textures = self.mesh.textures
        self.scale = float(scale)
        self.translate = np.array(translate, dtype=np.float64)
        self.rotate = np.array(rotate, dtype=np.float64)  # degrees around x, y (up) and z
        points = np.concatenate([self.mesh.tris[name] for name in POINTS])
        self._low, self._high = points.min(axis=0), points.max(axis=0)
        self._placed_as = self._tris = None

    @property
    def name(self):
        return Path(self.path).stem

    def rotation(self):
        """Rotation matrix. The turn around the vertical axis comes last, so it never tips the model."""
        (cx, cy, cz), (sx, sy, sz) = (f(np.radians(self.rotate)) for f in (np.cos, np.sin))
        about_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        about_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        about_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        return about_y @ about_x @ about_z

    @property
    def tris(self):
        """The model's triangles in their place in the scene (same arrays as Mesh.tris)."""
        place = self.scale, *self.translate, *self.rotate
        if place != self._placed_as:
            turn = self.rotation()
            self._tris = dict(self.mesh.tris)
            for name in POINTS:
                self._tris[name] = self.mesh.tris[name] @ (turn.T * self.scale) + self.translate
            for name in NORMALS:
                self._tris[name] = self.mesh.tris[name] @ turn.T
            self._placed_as = place
        return self._tris

    # ── For the preview window ───────────────────────────────────────────────

    def corners(self):
        """The 8 corners of the box around the model, turned along with it."""
        pick = np.array([[i & 1, i >> 1 & 1, i >> 2 & 1] for i in range(8)])
        return np.where(pick, self._high, self._low) @ (self.rotation().T * self.scale) + self.translate

    def change(self, turn=0.0, resize=1.0):
        """Turn around the vertical axis and resize. The middle of the underside stays where it is."""
        before = self._foot()
        self.rotate[1] = (self.rotate[1] + turn) % 360
        self.scale *= resize
        self.translate += before - self._foot()

    def _foot(self):
        corners = self.corners()
        low, high = corners.min(axis=0), corners.max(axis=0)
        return np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])


def _find(file, folder, models):
    """A model or HDRI file, looked for in the `models` folder, beside the layout file, then in the current folder."""
    name = Path(file.replace("\\", "/")).name
    places = [folder / file, folder / name, Path(file)]
    if models:
        places = [Path(models) / file, Path(models) / name, *places]
    for candidate in places:
        if candidate.is_file():
            return candidate
    raise SystemExit(f"File not found: {file}. If the models are in another folder, add: --models FOLDER")


def load(path, models=None):
    """Read a layout file. Returns (objects, settings). settings has every name in SETTINGS;
    those that aren't in the file are None.

    models: a folder to look for the models and the HDRI in first.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data["objects"]
        objects = []
        for entry in entries:
            entry = dict(entry)
            unknown = set(entry) - {"file", "scale", "translate", "rotate", *MATERIAL_KEYS}
            if unknown:
                raise ValueError(f"unknown setting {sorted(unknown)[0]!r}")
            for name in ("translate", "rotate", "colour"):
                if name in entry and len(entry[name]) != 3:
                    raise ValueError(f"{name!r} needs 3 numbers")
            objects.append(Placed(_find(entry.pop("file"), path.parent, models), **entry))
        if not objects:
            raise ValueError("it lists no objects")
        settings = {name: data.get(name) for name in SETTINGS}
        if settings["hdri"]:
            settings["hdri"] = str(_find(settings["hdri"], path.parent, models))
    except FileNotFoundError:
        raise SystemExit(f"Layout file not found: {path}")
    except (ValueError, TypeError, KeyError) as error:
        reason = f"{error} is missing" if isinstance(error, KeyError) else error
        raise SystemExit(f"Can't read the layout file {path}: {reason}")
    return objects, settings


def save(path, objects, **settings):
    """Write a layout file. settings: any of SETTINGS. File paths are stored relative to it, so
    the folder can be moved."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    numbers = lambda values: [round(float(x), 5) for x in values]

    def relative(file):
        try:
            file = os.path.relpath(file, path.parent)
        except ValueError:  # on another drive
            file = os.path.abspath(file)
        return file.replace("\\", "/")

    entries = []
    for obj in objects:
        entries.append(dict(file=relative(obj.path), scale=float(f"{obj.scale:.6g}"),
                            translate=numbers(obj.translate), rotate=numbers(obj.rotate), **obj.material))
    data = {name: settings[name] for name in SETTINGS if settings.get(name) is not None}
    for name in ("lookfrom", "lookat"):
        if name in data:
            data[name] = numbers(data[name])
    if "hdri" in data:
        data["hdri"] = relative(data["hdri"])
    data["objects"] = entries
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"[Layout] Saved {path}")
