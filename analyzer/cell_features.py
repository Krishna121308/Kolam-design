"""
cell_features.py -- Polarity-invariant cell preprocessing and a template-matching
classical classifier.

WHAT: Turn a raw grayscale crop of one Kolam cell into an "ink map" (line = 1,
      background = 0) and classify the tile by matching it against templates
      drawn with the SAME geometry the renderer uses.
WHY:  Kolams come with white lines on dark floors, dark lines on paper, etc.
      A model fed raw intensities has to learn that polarity problem on top of
      the actual tile problem. Normalising first removes it.
      The original gradient-orientation baseline cannot tell the two curved
      tiles apart (it predicts CROSS for every cell, i.e. chance level), so it
      is not a meaningful baseline. Template matching is a fair classical one.
HOW:  1. background = median of the cell, ink = |cell - background|
      2. rescale ink to [0, 1] using a robust high percentile
      3. mask out the four corners (where the pulli dots sit - they carry no
         information about the tile)
      4. normalised cross-correlation against three templates (CROSS, A, B)

INPUT:  grayscale cell crop (any size).
OUTPUT: ink map (float32, CELL x CELL) / (TileType, confidence).
"""

from __future__ import annotations

import cv2
import numpy as np

from kolam.models import TileType

CELL = 32                     # working resolution of one cell
_CORNER_MASK_FRAC = 0.22      # radius of the dot mask, as a fraction of the cell


def _corner_mask(size: int = CELL) -> np.ndarray:
    """1 where the pixel is informative, 0 inside the four corner discs."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = _CORNER_MASK_FRAC * size
    mask = np.ones((size, size), dtype=np.float32)
    for cy, cx in ((0, 0), (0, size), (size, 0), (size, size)):
        mask[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 0.0
    return mask


_MASK = _corner_mask()


def normalize_cell(cell: np.ndarray, size: int = CELL) -> np.ndarray:
    """Return a polarity- and hue-invariant, dot-masked ink map in [0, 1].

    Accepts a grayscale (H, W) or BGR colour (H, W, 3) crop.
    For colour input the ink value is the distance from the background colour
    in CIE Lab space, so a red line on a navy floor is visible even though the
    two have the same brightness (which plain grayscale would erase).
    """
    if cell.shape[:2] != (size, size):
        cell = cv2.resize(cell, (size, size), interpolation=cv2.INTER_AREA)
    valid = _MASK > 0
    if cell.ndim == 3:
        lab = cv2.cvtColor(cell, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg = np.median(lab[valid], axis=0)
        ink = np.linalg.norm(lab - bg, axis=2) * _MASK
    else:
        c = cell.astype(np.float32)
        bg = float(np.median(c[valid]))
        ink = np.abs(c - bg) * _MASK
    scale = float(np.percentile(ink[valid], 99))
    if scale < 1e-3:
        return np.zeros((size, size), dtype=np.float32)
    return np.clip(ink / scale, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Templates (same geometry as kolam.renderer: straight lines for CROSS,
# quadratic Bezier with the cell centre as control point for the curves).
# ---------------------------------------------------------------------------

_PORT_XY = {  # (x, y) in unit-cell coordinates, y grows DOWN (image coordinates)
    "N": (0.5, 0.0), "E": (1.0, 0.5), "S": (0.5, 1.0), "W": (0.0, 0.5),
}


def _bezier(p0, c, p2, n: int = 60) -> np.ndarray:
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(c) + t ** 2 * np.array(p2)


def _draw(points: np.ndarray, size: int, thickness: int) -> np.ndarray:
    img = np.zeros((size, size), dtype=np.uint8)
    pts = np.round(points * (size - 1)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, 255, thickness, cv2.LINE_AA)
    return img


def _make_template(tile: TileType, size: int = CELL) -> np.ndarray:
    centre = (0.5, 0.5)
    segs = {
        TileType.CROSS: [("N", "S"), ("W", "E")],
        TileType.CURVE_A: [("N", "E"), ("S", "W")],
        TileType.CURVE_B: [("N", "W"), ("S", "E")],
    }[tile]
    img = np.zeros((size, size), dtype=np.float32)
    for a, b in segs:
        p0, p2 = _PORT_XY[a], _PORT_XY[b]
        if tile is TileType.CROSS:
            pts = np.linspace(p0, p2, 60)
        else:
            pts = _bezier(p0, centre, p2)
        img = np.maximum(img, _draw(pts, size, 2).astype(np.float32) / 255.0)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)     # tolerate small misalignment
    img = img * _MASK
    return img


_TEMPLATES: dict[TileType, np.ndarray] | None = None
_ORDER = [TileType.CROSS, TileType.CURVE_A, TileType.CURVE_B]


def get_templates() -> dict[TileType, np.ndarray]:
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = {t: _make_template(t) for t in _ORDER}
    return _TEMPLATES


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-9 else 0.0


def classify_cell_template(cell: np.ndarray) -> tuple[TileType, float]:
    """Classical classifier: best normalised cross-correlation with a template.

    Returns (tile, confidence) where confidence is the margin-aware softmax
    probability of the winning template (0.33 = no idea, 1.0 = certain).
    """
    ink = normalize_cell(cell)
    if ink.max() < 0.05:
        return TileType.CROSS, 0.1            # empty cell: no evidence
    tmpl = get_templates()
    scores = np.array([_ncc(ink, tmpl[t]) for t in _ORDER])
    e = np.exp(8.0 * (scores - scores.max()))
    probs = e / e.sum()
    k = int(scores.argmax())
    return _ORDER[k], float(probs[k])


def classify_grid_template(cells):
    """Classify a 2-D list of cell crops with the template classifier."""
    tiles, confs = [], []
    for row in cells:
        tr, cr = [], []
        for cell in row:
            t, c = classify_cell_template(cell)
            tr.append(t)
            cr.append(c)
        tiles.append(tr)
        confs.append(cr)
    return tiles, confs


# ---------------------------------------------------------------------------
# Path-integral classifier: how much strand lies ALONG each candidate curve?
# ---------------------------------------------------------------------------
_PATHS: dict | None = None


def _tile_paths(size: int = CELL) -> dict:
    global _PATHS
    if _PATHS is None:
        centre = (0.5, 0.5)
        segs = {TileType.CROSS: [("N", "S"), ("W", "E")],
                TileType.CURVE_A: [("N", "E"), ("S", "W")],
                TileType.CURVE_B: [("N", "W"), ("S", "E")]}
        out = {}
        for t, ss in segs.items():
            pts = []
            for a, b in ss:
                p0, p2 = _PORT_XY[a], _PORT_XY[b]
                pts.append(np.linspace(p0, p2, 40) if t is TileType.CROSS else _bezier(p0, centre, p2, 40))
            out[t] = np.concatenate(pts) * (size - 1)
        _PATHS = out
    return _PATHS


def path_scores(ink: np.ndarray, tiles, tol: int = 2) -> dict:
    """Mean ink within +-tol pixels of each tile's curve (dot corners excluded)."""
    size = ink.shape[0]
    dil = cv2.dilate(ink, np.ones((2 * tol + 1, 2 * tol + 1), np.uint8))
    paths = _tile_paths(size)
    yy = np.arange(size)
    out = {}
    for t in tiles:
        pts = paths[t]
        keep = (_MASK[np.clip(pts[:, 1].round().astype(int), 0, size - 1), np.clip(pts[:, 0].round().astype(int), 0, size - 1)] > 0)
        q = pts[keep]
        out[t] = float(dil[np.clip(q[:, 1].round().astype(int), 0, size - 1), np.clip(q[:, 0].round().astype(int), 0, size - 1)].mean())
    return out
