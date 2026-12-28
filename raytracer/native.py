"""Loads the compiled C++ library (see native/). Everything still works without it, only slower.

load() raises NativeUnavailable with the reason if the library can't be used here.
"""
import ctypes
import functools
import hashlib
import sys
from pathlib import Path

import numpy as np

SOURCE_DIR = Path(__file__).resolve().parent.parent / "native"
SUFFIX     = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
LIBRARY    = SOURCE_DIR / "build" / f"raytracer_native{SUFFIX}"
BUILD_HINT = "run: python native/build.py"


class NativeUnavailable(Exception):
    """The C++ library is missing, out of date, or doesn't work on this computer."""


def source_id():
    """Fingerprint of the C++ code. It is built into the library, so an old build is noticed."""
    digest = hashlib.sha256()
    for path in sorted([*SOURCE_DIR.glob("*.cpp"), *SOURCE_DIR.glob("*.h")]):
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))  # git may change line endings
    return digest.hexdigest()[:16]


@functools.cache
def load():
    """Return the library, ready to call."""
    if not LIBRARY.exists():
        raise NativeUnavailable(f"not compiled yet ({BUILD_HINT})")
    try:
        lib = ctypes.CDLL(str(LIBRARY))
        lib.rt_source_id.restype = lib.rt_error.restype = ctypes.c_char_p
        lib.rt_build_bvh.restype = ctypes.c_int64
        lib.rt_scene_create.restype = ctypes.c_void_p
        built_from = lib.rt_source_id().decode()
    except (OSError, AttributeError) as error:
        raise NativeUnavailable(f"the library doesn't load ({error}); {BUILD_HINT}") from None
    if built_from != source_id():
        raise NativeUnavailable(f"compiled from older code ({BUILD_HINT})")
    if not lib.rt_supported():
        raise NativeUnavailable("this CPU has no AVX2")
    return lib


def error():
    return load().rt_error().decode()


def pointer(array, dtype):
    """Address of an array that must already be contiguous and of this type."""
    if array.dtype != dtype or not array.flags.c_contiguous:
        raise TypeError(f"expected a contiguous {np.dtype(dtype)} array")
    return ctypes.c_void_p(array.ctypes.data)


def build_bvh(v0, v1, v2):
    """bvh.build_bvh_python() in C++. Same arguments and results."""
    lib = load()
    v0, v1, v2 = (np.ascontiguousarray(v, dtype=np.float32) for v in (v0, v1, v2))
    n = len(v0)
    lo, hi = np.empty((2 * n, 3), np.float32), np.empty((2 * n, 3), np.float32)
    left, right, start, end = (np.empty(2 * n, np.int32) for _ in range(4))
    order = np.empty(n, np.int32)
    count = lib.rt_build_bvh(*(pointer(v, np.float32) for v in (v0, v1, v2)), ctypes.c_int64(n),
                             pointer(lo, np.float32), pointer(hi, np.float32),
                             *(pointer(a, np.int32) for a in (left, right, start, end, order)), 0)
    if count < 0:
        raise RuntimeError(error())
    return (*(a[:count].copy() for a in (lo, hi, left, right, start, end)), order)
