"""Check that every backend draws the same picture.

    python tests/compare_backends.py

Renders a small scene that uses every feature (textures, smooth normals, metal, glass,
sphere and triangle lights) with each installed backend and compares the results. Then once
more with an HDRI background that has a small, bright sun.
Without an NVIDIA card, Warp is run on the CPU so its code is still checked.
Run this after changing the tracing code in any backend.
"""
import importlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from raytracer import environment, objects, scene as scene_io
from raytracer.backends import BACKENDS, _has_nvidia_driver
from raytracer.backends.base import BackendUnavailable
from raytracer.camera import make_camera
from raytracer.config import Config

SIZE, SAMPLES = 128, 16
MAX_MEAN_DIFF = 0.001   # average difference per colour value; rounding alone gives about 0.0002
MAX_BAD_SHARE = 0.01    # share of pixels allowed to differ by more than 0.01
VIEWS = [((0, 1.5, 5), (0, 0.3, -2)), ((5, 2.5, 3), (0, 0.3, -2))]


class TestModel:
    """Stands in for mesh.Mesh: per-triangle arrays and two textures."""

    def __init__(self):
        rows = self.rows = []
        y, x = np.mgrid[0:64, 0:64] / 63.0
        checks = ((x * 8).astype(int) + (y * 8).astype(int)) % 2 * 0.6
        self.textures = [np.stack([x, y, checks], -1).astype(np.float32),
                         np.stack([x, 1 - x, np.ones_like(x)], -1).astype(np.float32)]

        self.ball((-2.2, 0, -2), 1.0, colour=(0.9, 0.3, 0.2))
        self.ball((0, 0, -3), 1.0, colour=(0.9, 0.9, 0.9), metalness=1.0, roughness=0.15)
        self.ball((2.2, 0, -2), 0.9, colour=(0.9, 1, 0.9), transmission=1.0)
        self.ball((0, -0.5, -0.6), 0.45, colour=(0.2, 0.4, 0.9), metalness=0.4, roughness=0.3)
        self.quad((-4, -1, -6), (4, -1, -6), (4, 3, -6), (-4, 3, -6), tex_id=0)
        self.quad((-3, 3, -3), (-2, 3, -3), (-2, 3, -2), (-3, 3, -2), emission=(6, 5, 3))
        self.quad((2, 2.6, -4), (3, 2.6, -4), (3, 3.4, -4), (2, 3.4, -4),
                  emission=(3, 3, 3), emis_tex_id=1)
        self.quad((-3.4, -1, -1), (-2.6, -1, -1.6), (-2.6, 1, -1.6), (-3.4, 1, -1),
                  colour=(0.8, 0.9, 1), transmission=1.0)  # a window: glass without an inside
        self.tris = {f"tri_{name}": np.array([row[name] for row in rows]) for name in rows[0]}

    def add(self, corners, **values):
        a, b, c = (np.asarray(p, dtype=np.float64) for p in corners)
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length > 1e-9:
            normal /= length
            row = dict(v0=a, v1=b, v2=c, normal=normal, n0=normal, n1=normal, n2=normal,
                       has_smooth="n0" in values, uv0=(0, 0), uv1=(0, 0), uv2=(0, 0),
                       colour=(1, 1, 1), roughness=1.0, metalness=0.0, transmission=0.0,
                       emission=(0, 0, 0), tex_id=-1, emis_tex_id=-1)
            row.update(values)
            self.rows.append(row)

    def quad(self, a, b, c, d, **kwargs):
        uv = [np.array(p, dtype=np.float32) for p in ((0, 0), (1, 0), (1, 1), (0, 1))]
        self.add((a, b, c), uv0=uv[0], uv1=uv[1], uv2=uv[2], **kwargs)
        self.add((a, c, d), uv0=uv[0], uv1=uv[2], uv2=uv[3], **kwargs)

    def ball(self, center, radius, n=14, **kwargs):
        def point(i, j):
            a, b = np.pi * i / n, 2 * np.pi * j / n
            return np.array([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)])
        for i in range(n):
            for j in range(n):
                p, q, r, s = point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)
                for t in ((p, q, r), (p, r, s)):
                    self.add([np.add(center, radius * x) for x in t], n0=t[0], n1=t[1], n2=t[2], **kwargs)


def make_world():
    ball = lambda center, radius, colour, **kw: objects.Sphere(np.array(center), radius, np.array(colour), **kw)
    return objects.World([
        objects.Plane(np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        TestModel(),
        ball((0, 4, -1), 0.6, (1, 0.9, 0.7), material="emissive", emission_intensity=10.0),
        ball((1.1, -0.7, -0.6), 0.3, (0.9, 0.7, 0.3), material="metal", metal_fuzz=0.05),
        ball((-1.1, -0.7, -0.6), 0.3, (1, 1, 1), material="glass"),
        ball((1.8, -0.75, -0.2), 0.25, (0.3, 0.8, 0.4)),
    ])


def make_sky():
    """A small HDRI: a gradient with a coloured patch and a tiny sun."""
    y, x = np.mgrid[0:64, 0:128] / 64.0
    sky = np.stack([0.3 + 0.3 * y, 0.5 + 0.1 * np.sin(np.pi * x), 0.9 - 0.4 * y], -1).astype(np.float32)
    sky[28:34, 10:30] = (0.2, 3, 1)
    sky[14, 90] = (900, 800, 600)
    return environment.prepare(sky, rotate=-30, strength=0.8)


def render_views(name, scene):
    module, label, _ = BACKENDS[name]
    impl = importlib.import_module(f"raytracer.backends.{module}").BackendImpl
    if name == "warp" and not _has_nvidia_driver():
        impl.devices = ["cpu", "cpu"]  # twice, to check that samples are split correctly
        label = "Warp (on the CPU)"
    backend = impl(scene)
    images = []
    for lookfrom, lookat in VIEWS:
        Config.lookfrom = Config.camera_center = np.array(lookfrom, dtype=np.float32)
        Config.lookat = np.array(lookat, dtype=np.float32)
        Config.focus_dist = float(np.linalg.norm(Config.lookfrom - Config.lookat))
        images.append(backend.render(make_camera(), lambda fraction: None))
    backend.close()
    return label, np.stack(images)


def compare(title, scene):
    """Render the scene with every backend. Returns 0 = all the same, 1 = different, 2 = can't tell."""
    print(f"\n{title}")
    results = []
    for name, (_, label, _) in BACKENDS.items():
        start = time.perf_counter()
        try:
            results.append(render_views(name, scene))
            print(f"rendered  {results[-1][0]} in {time.perf_counter() - start:.0f}s")
        except (ModuleNotFoundError, BackendUnavailable) as reason:
            print(f"skipped   {label}: {reason}")
    if len(results) < 2:
        print("Need at least two working backends to compare.")
        return 2

    ok = True
    reference_label, reference = results[-1]
    for label, images in results:
        difference = np.abs(images - reference)
        mean, share = difference.mean(), (difference.max(axis=-1) > 0.01).mean()
        passed = bool(np.isfinite(images).all() and mean < MAX_MEAN_DIFF and share < MAX_BAD_SHARE)
        ok &= passed
        if label != reference_label:
            print(f"{'PASS' if passed else 'FAIL'}  {label} vs {reference_label}: "
                  f"mean difference {mean:.6f}, {share:.2%} of pixels differ")
        elif not passed:
            print(f"FAIL  {label}: invalid pixels")
    return 0 if ok else 1


def main():
    Config.img_width = Config.img_height = SIZE
    Config.viewport_width = Config.viewport_height
    Config.antialising_samples = SAMPLES
    scene = scene_io.build(make_world())
    return max(compare("Lamps and the plain sky", scene), compare("HDRI background", {**scene, **make_sky()}))


if __name__ == "__main__":
    sys.exit(main())
