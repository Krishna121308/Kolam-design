"""
sikku_dots.py -- Detect kolam dots as small, round, isolated blobs.

Kolam dots are small filled discs sitting inside loops, NOT touching the strands.
The strands form a few huge connected components, so dots can be separated from
them by shape and size, with no assumption about colour (white on maroon,
dark on paper, red on anything).

  1. ink mask: distance from the dominant background colour in Lab space, Otsu
  2. connected components; keep compact roundish blobs (fill ratio ~ pi/4,
     aspect ratio ~ 1)
  3. keep the dominant size: the most common area (log-histogram mode) +- factor 2
Returns centres as an (n, 2) float array of (x, y) pixels.
"""
from __future__ import annotations

import cv2
import numpy as np


def detect_blob_dots(img_bgr: np.ndarray, max_area_frac: float = 0.004):
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = np.median(lab.reshape(-1, 3), axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    d8 = np.clip(dist / max(dist.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    d8 = cv2.GaussianBlur(d8, (0, 0), 0.8)
    _, mask = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    n, lab_cc, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cand = []
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if area < 6 or area > max_area_frac * h * w:
            continue
        if not (0.65 <= bw / max(bh, 1) <= 1.5):
            continue
        if not (0.6 <= area / float(bw * bh) <= 0.95):
            continue
        cand.append((cent[k], area))
    if len(cand) < 3:
        return np.zeros((0, 2))
    areas = np.array([a for _, a in cand], float)
    hist, edges = np.histogram(np.log(areas), bins=max(6, int(np.sqrt(len(areas)) * 2)))
    m = int(hist.argmax())
    mode = np.exp(0.5 * (edges[m] + edges[m + 1]))
    keep = [c for (c, a) in cand if mode / 2.2 <= a <= mode * 2.2]
    return np.array(keep, float).reshape(-1, 2)
