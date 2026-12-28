"""HDRI backgrounds: a 360° photo that surrounds the scene and lights it.

The picture is prepared here once, already turned and brightened, so the backends only look things up:

  env_map       (H, W, 3)  what the camera, mirrors and glass see
  env_light     (h, w, 3)  a smaller copy that lights matte and blurry surfaces
  env_pdf       (h, w)     chance, per unit of solid angle, that a light ray is aimed at a pixel of env_light
  env_row_cdf   (h,)       running totals for picking a row, and then a column in that row:
  env_col_cdf   (h, w)     the first entry above a random number is the pick
  env_limit     (1,)       cap for light that takes a detour, see DETOUR_LIMIT
  env_on                   0 = no HDRI: use the plain sky

The sun can be 100,000 times brighter than the sky, but so small that random rays hardly ever
find it. Aiming light rays at the bright pixels is what keeps the picture free of white dots.

Row 0 is straight up. The middle column is in the +x direction and columns go on towards +z,
the same as in Blender and three.js.
"""
from pathlib import Path

import cv2
import numpy as np

MAX_WIDTH   = 8192   # wider pictures are shrunk, to save memory
LIGHT_WIDTH = 1024   # one pixel is 0.35°, a bit less than the sun

# Sunlight that reaches a matte surface by way of a mirror or glass can't be aimed at, so it would
# leave white dots. It is cut off at this many times the average brightness.
DETOUR_LIMIT = 10.0


def none():
    """The arrays for a scene without an HDRI."""
    return dict(env_on=np.array(0), env_map=np.zeros((1, 1, 3), np.float32),
                env_light=np.zeros((1, 1, 3), np.float32), env_pdf=np.zeros((1, 1), np.float32),
                env_row_cdf=np.ones(1, np.float32), env_col_cdf=np.ones((1, 1), np.float32),
                env_limit=np.zeros(1, np.float32))


def read(path):
    """Read a picture as (H, W, 3) float32 RGB, in linear light."""
    if not Path(path).is_file():
        raise SystemExit(f'HDRI not found: {path}\nIf the path has spaces, put quotes around it: "my skies/sunset.hdr"')
    try:  # not cv2.imread(), which can't open paths with accented letters on Windows
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        image = None
    if image is None:
        raise SystemExit(f"Can't read the HDRI {path}. Use a .hdr file (.exr isn't supported)")
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    whole_numbers = np.issubdtype(image.dtype, np.integer)
    largest = np.iinfo(image.dtype).max if whole_numbers else 1
    image = image[..., 2::-1].astype(np.float32)  # BGR(A) to RGB
    if whole_numbers:
        print(f"[HDRI] {Path(path).name} is an ordinary photo, so its sun won't cast real shadows. "
              "A .hdr file will")
        image = (image / largest) ** 2.2
    height, width = image.shape[:2]
    if abs(width / height - 2) > 0.02:
        print(f"[HDRI] Warning: {Path(path).name} is {width}x{height}. A 360° picture is twice as wide "
              "as it is high, so this one will look stretched")
    return np.clip(np.nan_to_num(image, nan=0.0, posinf=1e6, neginf=0.0), 0.0, 1e6)


def _shrink(image, width):
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def prepare(image, rotate=0.0, strength=1.0, max_width=MAX_WIDTH):
    """Turn a picture from read() into the arrays described above.

    rotate: degrees around the vertical axis, the same way round as a model's rotation.
    """
    light = _shrink(image, LIGHT_WIDTH) if image.shape[1] > LIGHT_WIDTH else image
    if image.shape[1] > max_width:
        image = _shrink(image, max_width)
    turn = lambda img: np.roll(img, -round(rotate / 360 * img.shape[1]), axis=1) * np.float32(strength)
    image, light = turn(image), turn(light)

    height, width = light.shape[:2]
    edges = np.cos(np.pi * np.arange(height + 1) / height)
    solid_angle = (edges[:-1] - edges[1:])[:, None] * (2 * np.pi / width)  # of one pixel; tiny near the poles
    brightness = light.astype(np.float64) @ [0.2126, 0.7152, 0.0722]
    average = float((brightness * solid_angle).sum() / (4 * np.pi))

    # Aim only at what is brighter than average. The rest is found well enough by random bounces,
    # and this leaves about 20% less grain (Karlik et al. 2019, "MIS Compensation")
    chance = np.maximum(brightness - average, 0.0) * solid_angle
    if chance.sum() <= 1e-6 * average:  # the same brightness everywhere
        chance = np.broadcast_to(solid_angle, brightness.shape)
    rows = np.cumsum(chance.sum(axis=1))
    columns = np.cumsum(chance, axis=1)
    totals = np.where(columns[:, -1:] > 0, columns[:, -1:], 1.0)
    row_cdf = (rows / rows[-1]).astype(np.float32)
    col_cdf = (columns / totals).astype(np.float32)
    # Exact chances of the rounded tables, so rounding can't make the picture too bright or dark
    pdf = np.diff(row_cdf.astype(np.float64), prepend=0.0)[:, None] * np.diff(col_cdf.astype(np.float64), axis=1, prepend=0.0)
    return dict(env_on=np.array(1), env_map=np.ascontiguousarray(image), env_light=np.ascontiguousarray(light),
                env_pdf=(pdf / solid_angle).astype(np.float32), env_row_cdf=row_cdf, env_col_cdf=col_cdf,
                env_limit=np.array([DETOUR_LIMIT * average], dtype=np.float32))


def load(path, rotate=0.0, strength=1.0):
    """Read an HDRI file and prepare it. Returns arrays to add to the scene."""
    image = read(path)
    print(f"[HDRI] {Path(path).name}: {image.shape[1]}x{image.shape[0]}, turned {rotate:g}°, strength {strength:g}")
    return prepare(image, rotate, strength)
