"""Picks a rendering backend and switches to the next one if it fails.

Order for "auto": Warp (NVIDIA GPUs), Taichi (other GPUs), C++ (CPU), Numba (CPU).
"""
import ctypes
import importlib
import sys
import time

import numpy as np

from .. import postprocess
from ..camera import make_camera
from ..config import Config
from .base import BackendUnavailable

# name -> (module, label, packages it needs)
BACKENDS = {
    "warp":   ("warp_gpu",   "Warp (NVIDIA GPU)", "warp-lang"),
    "taichi": ("taichi_gpu", "Taichi (GPU)",      "taichi"),
    "cpp":    ("cpp_cpu",    "C++ (CPU)",         None),
    "numba":  ("numba_cpu",  "Numba (CPU)",       "numba"),
}
CHOICES = {
    "auto": ["warp", "taichi", "cpp", "numba"],
    "gpu":  ["warp", "taichi"],
    "cpu":  ["cpp", "numba"],
    **{name: [name] for name in BACKENDS},
}
MAX_BAD_PIXELS = 0.01  # treat a render as failed above this share of NaN/inf pixels


def _has_nvidia_driver():
    try:
        ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        return True
    except OSError:
        return False


def _progress(label):
    """Progress printer: one updating line, at most twice a second."""
    last = [0.0]
    def report(fraction):
        now = time.perf_counter()
        if fraction >= 1.0 or now - last[0] > 0.5:
            last[0] = now
            print(f"\r[{label}] {fraction:4.0%}", end="\n" if fraction >= 1.0 else "", flush=True)
    return report


class Renderer:
    """Renders views of one scene with the first backend in CHOICES[backend] that works."""

    def __init__(self, scene, backend="auto", prefer=None):
        """prefer: backend to try first, if it is one of the choices."""
        self.scene = scene
        self._queue = sorted(CHOICES[backend], key=lambda name: name != prefer)
        self._errors = []
        self._backend = None
        self.name = None

    @property
    def label(self):
        return BACKENDS[self.name][1]

    def _start_next(self):
        """Start the next backend that works."""
        while self._queue:
            self.name = self._queue.pop(0)
            module, label, package = BACKENDS[self.name]
            try:
                if self.name == "warp" and not _has_nvidia_driver():
                    raise BackendUnavailable("no NVIDIA GPU found")
                # Imported here so a missing package only rules out its own backend.
                backend_class = importlib.import_module(f".{module}", __package__).BackendImpl
                self._backend = backend_class(self.scene)
                print(f"[Backend] Using {label}")
                return
            except BackendUnavailable as reason:
                self._skip(str(reason))
            except ModuleNotFoundError as error:
                if package == "taichi" and sys.version_info >= (3, 14):
                    self._skip("Taichi needs Python 3.13 or older")
                else:
                    self._skip(f"{error.name} is not installed (pip install {package})")
            except Exception as error:
                self._fail(error)
        raise RuntimeError("No rendering backend worked:\n  " + "\n  ".join(self._errors))

    def start(self):
        """Start a backend, for callers that drive it themselves. Returns the Backend."""
        if self._backend is None:
            self._start_next()
        return self._backend

    def close(self):
        """Release the backend's memory."""
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def _skip(self, reason):
        self._errors.append(f"{self.label}: {reason}")
        print(f"[Backend] Skipping {self.label}: {reason}")

    def _fail(self, error):
        reason = f"{type(error).__name__}: {error}"
        self._errors.append(f"{self.label}: {reason}")
        print(f"\n[Backend] {self.label} failed: {reason}")
        if self._backend is not None:
            try:
                self._backend.close()
            except Exception:
                pass  # already broken; nothing left to release
            self._backend = None

    def render(self) -> np.ndarray:
        """Render the current Config camera and save it. Returns the HDR image."""
        while True:
            if self._backend is None:
                self._start_next()
            print(f"[Render] {Config.img_width}x{Config.img_height}, "
                  f"{Config.antialising_samples} spp on {self.label}")
            try:
                hdr = self._backend.render(make_camera(), _progress("Render"))
                bad = 1.0 - np.isfinite(hdr).all(axis=-1).mean()
                if bad > MAX_BAD_PIXELS:
                    raise RuntimeError(f"{bad:.0%} of the pixels are invalid")
                break
            except Exception as error:
                self._fail(error)
        postprocess.save(hdr, Config.save_path, Config.hdr_save_path)
        return hdr
