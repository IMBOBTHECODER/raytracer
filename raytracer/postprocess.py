"""Tone mapping, bloom and file output, shared by all backends."""
import os
import cv2
import numpy as np


def tone_map(hdr: np.ndarray) -> np.ndarray:
    """Apply filmic (ACES approximation) tone mapping to a float32 HDR image."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((hdr * (a * hdr + b)) / (hdr * (c * hdr + d) + e), 0.0, 1.0)


def apply_effect(linear: np.ndarray):
    """Apply bloom post-processing."""
    linear = linear.astype(np.float32)

    # Bloom — cinematic glow on bright highlights
    bright_hdr  = np.clip(linear - 0.6, 0, None)          # lower threshold = more surfaces glow
    blur_tight  = cv2.GaussianBlur(bright_hdr, (51,  51),  0)
    blur_mid    = cv2.GaussianBlur(bright_hdr, (101, 101), 0)
    blur_wide   = cv2.GaussianBlur(bright_hdr, (251, 251), 0)
    blur_hdr    = blur_tight * 0.3 + blur_mid * 0.4 + blur_wide * 0.6
    blur_hdr   *= 0.7
    # Cool/blue tint on bloom
    blur_hdr   *= np.array([0.8, 0.9, 1.2], dtype=np.float32)
    bloomed = linear + blur_hdr

    out = (np.clip(bloomed, 0, 1) * 255).astype(np.uint8)
    return out


def save(hdr: np.ndarray, png_path: str, hdr_path: str):
    """Write the raw HDR buffer and the finished PNG."""
    for path in (png_path, hdr_path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.save(hdr_path, hdr)
    # Bloom would smear a single NaN over the whole picture, so blank any first.
    clean = np.nan_to_num(hdr, nan=0.0, posinf=0.0, neginf=0.0)
    out = apply_effect(tone_map(clean))
    if not cv2.imwrite(png_path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write {png_path}")
