"""Camera setup, shared by all backends."""
from collections import namedtuple
import numpy as np

from .config import Config

Camera = namedtuple("Camera", "center u v pixel00 delta_u delta_v aperture focus_dist")


def _normalize(v):
    n = np.linalg.norm(v)
    return v / (n if n > 1e-8 else 1.0)


def make_camera() -> Camera:
    """Work out the viewport from the current Config values."""
    center = np.asarray(Config.camera_center, dtype=np.float64)
    # forward axis (pointing backwards), right axis, true up axis
    w = _normalize(np.asarray(Config.lookfrom, dtype=np.float64) - Config.lookat)
    u = _normalize(np.cross(Config.vup, w))
    v = np.cross(w, u)
    # how far to step in 3D space to move one pixel right / down
    delta_u = u * (Config.viewport_width / Config.img_width)
    delta_v = -v * (Config.viewport_height / Config.img_height)
    upper_left = (center - Config.focal_length * w
                  - (Config.viewport_width / 2) * u
                  + (Config.viewport_height / 2) * v)
    pixel00 = upper_left + 0.5 * (delta_u + delta_v)  # centre of the top-left pixel
    return Camera(center, u, v, pixel00, delta_u, delta_v,
                  float(Config.aperture), float(Config.focus_dist))
