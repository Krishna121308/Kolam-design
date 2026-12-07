"""
stress.py -- Controlled image degradations for robustness curves.

A saturated benchmark (everything ~100%) cannot rank methods, and says little
about real photos. These degradations push the images toward real-world
conditions in measured steps so that accuracy-vs-severity curves can be drawn:

  noise     Gaussian pixel noise (sigma in grey levels)
  blur      Gaussian blur (sigma in pixels)
  contrast  blend toward the background colour (1.0 = original, 0.1 = faint)
  jpeg      JPEG re-compression quality (lower = worse)
  lighting  left-to-right illumination ramp (a = strength)
All are deterministic given the seed.
"""
from __future__ import annotations

import cv2
import numpy as np

LEVELS = {
    "noise":    [0, 15, 30, 50, 80],
    "blur":     [0, 1.0, 2.0, 3.0, 4.5],
    "contrast": [1.0, 0.5, 0.3, 0.2, 0.12],
    "jpeg":     [95, 50, 25, 10, 5],
    "lighting": [0.0, 0.2, 0.4, 0.6, 0.8],
}


def degrade(img: np.ndarray, kind: str, level: float, seed: int = 0) -> np.ndarray:
    """img: BGR uint8. Returns a degraded copy."""
    rng = np.random.default_rng(seed)
    if kind == "noise":
        if level == 0:
            return img.copy()
        out = img.astype(np.float32) + rng.normal(0, level, img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)
    if kind == "blur":
        if level == 0:
            return img.copy()
        return cv2.GaussianBlur(img, (0, 0), level)
    if kind == "contrast":
        bg = np.median(img.reshape(-1, 3), axis=0).astype(np.float32)
        out = bg + level * (img.astype(np.float32) - bg)
        return np.clip(out, 0, 255).astype(np.uint8)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "lighting":
        w = img.shape[1]
        ramp = 1.0 - level / 2 + level * np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        return np.clip(img.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
    raise ValueError(kind)
