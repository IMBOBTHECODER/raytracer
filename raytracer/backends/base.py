"""The base every backend is built on.

A backend only has to supply the tracing code for its own hardware. Everything else
(settings, sample tables, light counts, the render loop) is set up here, so all
backends start from identical inputs and produce the same picture.
"""
import numpy as np

from ..config import Config
from ..sampling import pixel_seed_map, sobol_table


class BackendUnavailable(Exception):
    """This machine can't run the backend (no matching hardware). Not a bug."""


class Backend:
    """One way of rendering. Subclasses fill in check, setup, begin, step and image."""

    label = "?"

    def __init__(self, scene):
        self.check()
        self.scene = scene
        self.height, self.width = Config.img_height, Config.img_width
        self.spp, self.depth_limit = Config.antialising_samples, Config.depth_limit
        self.n_planes     = int(scene["n_planes"])
        self.n_spheres    = int(scene["n_spheres"])
        self.n_tri_lights = len(scene["tri_light_idx"])
        self.sobol_table  = sobol_table(self.spp)                      # (n, 2) u32
        self.pixel_seeds  = pixel_seed_map(self.height, self.width)    # (H, W) u32
        self.setup()

    def render(self, camera, progress) -> np.ndarray:
        """Render one view and return the (H, W, 3) float32 HDR image.

        The work is split into short steps, so progress shows, Ctrl+C works, and no
        single GPU job runs long enough to trip the Windows GPU watchdog."""
        self.begin(camera)
        for i in range(self.steps):
            self.step(i)
            progress((i + 1) / self.steps)
        return self.image()

    @property
    def steps(self) -> int:
        """Steps per view. Default: one per sample."""
        return self.spp

    # ── For subclasses ───────────────────────────────────────────────────────

    def check(self):
        """Raise BackendUnavailable if the hardware is missing."""

    def setup(self):
        """Upload self.scene and the sample tables."""
        raise NotImplementedError

    def begin(self, camera):
        """Clear the image and store the camera for the coming steps."""
        raise NotImplementedError

    def step(self, i):
        """Do step i and wait for it to finish."""
        raise NotImplementedError

    def image(self) -> np.ndarray:
        """Return the finished, averaged image."""
        raise NotImplementedError

    def close(self):
        """Release memory."""
