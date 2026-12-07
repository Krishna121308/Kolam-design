"""
lattice_fit.py -- Fit the pulli lattice to the detected dots and cut out
rectified cell crops.

WHAT: Map lattice indices (col, row) -> image pixels with a homography, then
      warp every dot-to-dot cell to an upright S x S square.
WHY:  The old extract_cells() cut axis-aligned rectangles, so any rotation or
      perspective in a photo smeared the lines of one cell into its neighbours.
      A homography fitted to the dots handles rotation, tilt and perspective
      with the same code - this is the "perspective correction from the dot
      lattice" step.
HOW:  1. estimate the lattice rotation from nearest-neighbour vectors
      2. rotate the dots upright and assign each to an integer (col, row)
      3. cv2.findHomography (RANSAC) from indices to pixels
      4. cell corners = H applied to the four lattice corners of the cell

The SAME rectify_cell() is used when building training crops from labels and
when analysing a new image, so the CNN never sees a train/test crop mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CELL = 32


@dataclass
class LatticeFit:
    H: np.ndarray            # 3x3, lattice (col, row) -> pixel (x, y)
    rows: int                # dot rows
    cols: int                # dot cols
    inliers: int             # dots consistent with the fit
    rms_error: float         # reprojection error of inliers, in pixels
    rotation_deg: float      # estimated in-plane rotation of the lattice
    support: float = 1.0     # share of lattice nodes that have a detected dot nearby
    explained: float = 1.0   # share of detections that lie on the lattice

    def corners(self, r: int, c: int) -> np.ndarray:
        """Pixel corners (TL, TR, BR, BL) of tile cell (r, c)."""
        lat = np.array([[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]], dtype=np.float64)
        return cv2.perspectiveTransform(lat.reshape(-1, 1, 2), self.H).reshape(4, 2)


def _estimate_rotation(centers: np.ndarray, spacing: float) -> float:
    """Median angle of nearest-neighbour vectors, folded into (-45, 45]."""
    d = centers[:, None, :] - centers[None, :, :]
    dist = np.linalg.norm(d, axis=2)
    np.fill_diagonal(dist, np.inf)
    angs = []
    for i in range(len(centers)):
        for j in np.where(dist[i] < 1.35 * spacing)[0]:
            a = np.degrees(np.arctan2(d[i, j, 1], d[i, j, 0]))
            angs.append(((a + 45.0) % 90.0) - 45.0)
    return float(np.median(angs)) if angs else 0.0


def fit_lattice(
    dot_centers: np.ndarray,
    rows: int,
    cols: int,
    spacing: float,
) -> LatticeFit | None:
    """Fit a homography from lattice indices to the detected dot centres.

    Returns None if there are too few consistent dots (caller should fall back
    to the axis-aligned extraction).
    """
    pts = np.asarray(dot_centers, dtype=np.float64)
    if len(pts) < 4 or rows < 2 or cols < 2 or spacing < 3:
        return None

    theta = _estimate_rotation(pts, spacing)
    ang = np.radians(-theta)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    centroid = pts.mean(axis=0)
    u = (pts - centroid) @ R.T / spacing

    # Anchor the index grid at the up-left-most dot of the dots that fit the lattice.
    best = None
    for anchor in np.argsort(u[:, 0] + u[:, 1])[:4]:
        rel = u - u[anchor]
        idx = np.round(rel)
        resid = np.linalg.norm(rel - idx, axis=1)
        keep = (resid < 0.3) & (idx[:, 0] >= 0) & (idx[:, 0] < cols) & (idx[:, 1] >= 0) & (idx[:, 1] < rows)
        if best is None or keep.sum() > best[0].sum():
            best = (keep, idx)
    keep, idx = best
    if keep.sum() < 4:
        return None

    src = idx[keep].astype(np.float32)          # (col, row)
    dst = pts[keep].astype(np.float32)          # (x, y)
    if len(np.unique(src, axis=0)) < 4:
        return None
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransacReprojThreshold=max(2.0, 0.15 * spacing))
    if H is None:
        return None
    inl = mask.ravel().astype(bool)
    proj = cv2.perspectiveTransform(src[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - dst[inl]) ** 2, axis=1)))) if inl.any() else 1e9
    nodes = np.array([[c, r] for r in range(rows) for c in range(cols)], np.float32).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(nodes, H).reshape(-1, 2)
    d = np.linalg.norm(proj[:, None, :] - pts[None, :, :], axis=2).min(axis=1)
    support = float((d < 0.3 * spacing).mean())
    explained = float(inl.sum() / len(pts))
    return LatticeFit(H=H, rows=rows, cols=cols, inliers=int(inl.sum()), rms_error=rms, rotation_deg=theta,
                      support=support, explained=explained)


def rectify_cell(gray: np.ndarray, quad: np.ndarray, size: int = CELL) -> np.ndarray:
    """Warp the quadrilateral `quad` (TL, TR, BR, BL pixel corners) to size x size.

    Works on grayscale or BGR colour images (colour is kept so that the ink map
    can use hue as well as brightness)."""
    src = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(gray, M, (size, size), flags=cv2.INTER_AREA,
                               borderMode=cv2.BORDER_REPLICATE)


def extract_cells_rectified(gray: np.ndarray, fit: LatticeFit, size: int = CELL):
    """2-D list [tile_row][tile_col] of rectified size x size cell crops."""
    return [[rectify_cell(gray, fit.corners(r, c), size) for c in range(fit.cols - 1)]
            for r in range(fit.rows - 1)]
