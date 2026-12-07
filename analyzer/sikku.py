"""
sikku.py -- Analyze a diamond-layout (checkerboard-lattice) kolam image and
rebuild it with the same engine that generates kolams (kolam.closed).

WHAT: image -> dots -> checker-lattice fit -> one hug/cross decision per cell ->
      tile grid -> closed design (loops, steps).
WHY:  The first analyzer assumed dots on EVERY corner of a square grid. Real
      kolams use the diamond layout (dots on alternate vertices), so it fitted a
      wrong lattice through the dots and then read tiles from empty space.
HOW:
  1. Dots: analyzer.dot_detector (unchanged).
  2. Lattice: nearest-neighbour vectors give the dot-lattice direction theta
     (circular mean of 4*angle). The tile lattice is rotated 45 deg from it and its
     unit is s = d_nn / sqrt(2). Dots get integer tile coordinates (x, y) with
     x + y even; a RANSAC homography maps tile coordinates -> pixels.
  3. Frame: the bounding box of the dots plus one ring of cells gives an N x N
     extended grid with the dots on the interior checker vertices (the generator's
     convention), N made even.
  4. Cells: each cell is rectified to 32x32 and matched (normalised cross
     correlation on a polarity/hue-invariant ink map) against two templates only:
     CROSS, or the one curve tile that wraps the cell's two dots.
  5. Support gate: the result is rejected unless most expected dot positions have
     a detected dot and most detections lie on the lattice. This is what stops
     random blobs (lamps, vases) from being turned into a "kolam".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from analyzer.cell_features import normalize_cell, get_templates, _ncc, path_scores
from analyzer.sikku_dots import detect_blob_dots
from analyzer.lattice_fit import rectify_cell
from kolam.closed import (CROSS, CA, CB, hug_tile, dots_for, build_arcs, trace_loops, enclosure, Design,
                          cells_touching)
from kolam.models import TileType

_TT = {CROSS: TileType.CROSS, CA: TileType.CURVE_A, CB: TileType.CURVE_B}
MIN_SUPPORT = 0.6        # expected dot positions that must have a detection
MIN_EXPLAINED = 0.6      # detections that must lie on the fitted lattice


@dataclass
class SikkuResult:
    success: bool
    reason: str = ""
    N: int = 0
    tiles: list = field(default_factory=list)
    confidences: list = field(default_factory=list)
    design: Design | None = None
    support: float = 0.0
    explained: float = 0.0
    dots_detected: int = 0
    dot_centers: np.ndarray | None = None
    cell_quads: list = field(default_factory=list)       # [(i, j, 4x2 pixel corners)]
    image: np.ndarray | None = None                       # the (resized) BGR image analysed
    theta_deg: float = 0.0
    mean_confidence: float = 0.0
    low_confidence: list = field(default_factory=list)
    scale: float = 1.0                                    # analysed pixels = original pixels * scale
    H: np.ndarray | None = None                           # tile coords (before the shift) -> analysed pixels
    shift: tuple = (0, 0)                                 # (sx, sy): shifted tile coords = original + (sx, sy)


def _circ_theta(angles_deg: np.ndarray) -> float:
    """Direction modulo 90 degrees as a circular mean, in (-45, 45]."""
    z = np.exp(1j * np.radians(4.0 * angles_deg)).mean()
    return float(np.degrees(np.angle(z)) / 4.0)


def fit_checker(centers: np.ndarray):
    """Fit tile-coordinate homography to dot centres. Returns dict or (None, reason)."""
    pts = np.asarray(centers, float)
    if len(pts) < 6:
        return None, "fewer than 6 dots were detected"
    D = cdist(pts, pts)
    np.fill_diagonal(D, np.inf)
    d = float(np.median(D.min(axis=1)))
    ii, jj = np.where((D > 0.7 * d) & (D < 1.3 * d))
    if len(ii) < 6:
        return None, "the dots are too irregular to form a lattice"
    v = pts[jj] - pts[ii]
    theta = _circ_theta(np.degrees(np.arctan2(v[:, 1], v[:, 0])))
    a = np.radians(theta + 45.0)                       # tile-lattice axes
    e1, e2 = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    s = d / np.sqrt(2.0)

    best = None
    for k in np.argsort(np.linalg.norm(pts - pts.mean(0), axis=1))[:5]:   # try a few origin dots
        rel = pts - pts[k]
        c = np.stack([rel @ e1, rel @ e2], axis=1) / s
        r = np.round(c)
        ok = (np.linalg.norm(c - r, axis=1) < 0.3) & (((r[:, 0] + r[:, 1]) % 2) == 0)
        if best is None or ok.sum() > best[0].sum():
            best = (ok, r)
    ok, r = best
    if ok.sum() < 6:
        return None, "detected dots do not sit on a regular diamond lattice"
    src = r[ok].astype(np.float32)
    dst = pts[ok].astype(np.float32)
    thr = max(2.0, 0.2 * d)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransacReprojThreshold=thr)
    if H is None:
        return None, "could not fit a lattice"
    # Refine: with a homography (not just a uniform grid) dots far from the origin can be
    # assigned correctly under perspective. Re-assign every dot through H^-1 and refit.
    for _ in range(4):
        try:
            c = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), np.linalg.inv(H)).reshape(-1, 2)
        except np.linalg.LinAlgError:
            break
        r2 = np.round(c)
        ok2 = (np.linalg.norm(c - r2, axis=1) < 0.3) & (((r2[:, 0] + r2[:, 1]) % 2) == 0)
        if ok2.sum() < 6:
            break
        H2, m2 = cv2.findHomography(r2[ok2].astype(np.float32), pts[ok2].astype(np.float32), cv2.RANSAC, ransacReprojThreshold=thr)
        if H2 is None:
            break
        H, mask, src, dst = H2, m2, r2[ok2].astype(np.float32), pts[ok2].astype(np.float32)
    inl = mask.ravel().astype(bool)
    return dict(H=H, src=src[inl], dst=dst[inl], d=d, theta=theta, n_inliers=int(inl.sum()),
                explained=float(inl.sum() / len(pts))), ""


ANALYSIS_SIZE = 900          # longer side, in pixels, of the image the analysis runs on


def load_for_analysis(image_path, size: int = ANALYSIS_SIZE):
    """Read an image and resize it UNIFORMLY (aspect ratio kept) so its longer side is `size`.
    The older preprocessing squashed every image into a square, which distorts real photos."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a readable image")
    h, w = img.shape[:2]
    scale = size / float(max(h, w))
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=interp), scale


SIZES = (900, 560)           # analysis sizes tried; blurry images read better when scaled down


def analyze_sikku(image_path, min_support: float = MIN_SUPPORT, low_conf: float = 0.2, classifier: str = "ncc",
                  sizes=SIZES) -> SikkuResult:
    """Analyze at each size in `sizes` and keep the best result (a successful one with the highest
    lattice support, then the highest mean cell confidence). A heavily blurred or noisy photo often
    reads better after scaling down, a crisp one after scaling up."""
    best = None
    for sz in sizes:
        r = _analyze_at(image_path, sz, min_support, low_conf, classifier)
        key = (r.success, round(r.support, 2), r.mean_confidence)
        if best is None or key > best[0]:
            best = (key, r)
        if r.success and r.support >= 0.95 and r.mean_confidence >= 0.25:
            break                                   # clearly good: no need to try the other size
    return best[1]


def _analyze_at(image_path, size, min_support, low_conf, classifier) -> SikkuResult:
    img, scale = load_for_analysis(image_path, size)
    centers = detect_blob_dots(img)
    res = SikkuResult(False, image=img, dots_detected=len(centers), dot_centers=centers, scale=scale)

    fit, why = fit_checker(centers)
    if fit is None:
        res.reason = f"No diamond dot lattice found: {why}."
        return res
    res.theta_deg, res.explained = fit["theta"], fit["explained"]

    # Region: every checker vertex inside the convex hull of the lattice dots (so a missed dot
    # does not shrink the region), then every cell that touches one of those dots. This covers
    # rectangles (diamond-looking kolams), diamonds (square-looking kolams) and similar blocks.
    src = fit["src"].astype(np.float32)
    hull = cv2.convexHull(src.reshape(-1, 1, 2))
    xs, ys = src[:, 0], src[:, 1]
    region = []
    for y in range(int(ys.min()), int(ys.max()) + 1):
        for x in range(int(xs.min()), int(xs.max()) + 1):
            if (x + y) % 2 == 0 and cv2.pointPolygonTest(hull, (float(x), float(y)), True) >= -1e-6:
                region.append((x, y))
    cells0 = cells_touching(region, 2)               # cells BETWEEN two dots: caps then wrap the outermost dots
    if len(region) < 6 or len(cells0) > 1500:
        res.reason = f"The dot region ({len(region)} dots) is outside the supported size."
        return res
    i0, j0 = min(c[0] for c in cells0), min(c[1] for c in cells0)
    sx, sy = -j0 + ((i0 + j0) % 2), -i0                  # shift to >= 0 while keeping dots on even x+y
    dots_s = [(x + sx, y + sy) for x, y in region]
    cells_s = sorted((i + sy, j + sx) for i, j in cells0)
    Hn = max(c[0] for c in cells_s) + 1
    Wn = max(c[1] for c in cells_s) + 1
    res.N = max(Hn, Wn)

    # support: expected dot positions that have a detection
    H = fit["H"]
    res.H, res.shift = H, (sx, sy)
    exp_orig = np.array(region, np.float32)
    proj = cv2.perspectiveTransform(exp_orig.reshape(-1, 1, 2), H).reshape(-1, 2)
    near = cdist(proj, centers).min(axis=1) < 0.3 * fit["d"]
    res.support = float(near.mean())
    if res.support < min_support or res.explained < MIN_EXPLAINED:
        res.reason = (f"Only {res.support:.0%} of the expected dot positions have a dot and "
                      f"{res.explained:.0%} of the detected circles fit the lattice, so this "
                      f"is probably not a clean kolam dot grid.")
        return res

    templates = get_templates()
    tiles = [[None] * Wn for _ in range(Hn)]
    confs = [[0.0] * Wn for _ in range(Hn)]
    quads = []
    for (i, j) in cells_s:
        lat = np.array([[j - sx, i - sy], [j + 1 - sx, i - sy], [j + 1 - sx, i + 1 - sy], [j - sx, i + 1 - sy]],
                       np.float32).reshape(-1, 1, 2)
        quad = cv2.perspectiveTransform(lat, H).reshape(4, 2)
        quads.append((i, j, quad))
        ink = normalize_cell(rectify_cell(img, quad))
        h = hug_tile(i, j)
        if classifier == "path":
            ps = path_scores(ink, [_TT[CROSS], _TT[h]])
            sc_cross, sc_hug = ps[_TT[CROSS]], ps[_TT[h]]
        else:
            sc_cross = _ncc(ink, templates[_TT[CROSS]])
            sc_hug = _ncc(ink, templates[_TT[h]])
        if ink.max() < 0.05:
            t, conf = h, 0.0                          # empty cell: no evidence, default to the ring tile
        else:
            t = CROSS if sc_cross > sc_hug else h
            conf = float(abs(sc_cross - sc_hug))
        tiles[i][j], confs[i][j] = t, conf
    res.tiles, res.confidences, res.cell_quads = tiles, confs, quads
    flat = [confs[i][j] for i, j in cells_s]
    res.mean_confidence = float(np.mean(flat))
    res.low_confidence = [[i, j] for i, j in cells_s if confs[i][j] < low_conf]

    # cap phase: take the one under which every dot is enclosed (prefer fewer loops)
    cands = []
    for ph in (0, 1):
        arcs = build_arcs(tiles, ph, cells_s)
        ok = enclosure(arcs, None, dots=dots_s)[0]
        loops = trace_loops(arcs)
        cands.append((not ok, len(loops), ph, arcs, loops))
    cands.sort(key=lambda c: (c[0], c[1]))
    bad, _, ph, arcs, loops = cands[0]
    curved = float(np.mean([tiles[i][j] != CROSS for i, j in cells_s]))
    res.design = Design(res.N, "none", tiles, ph, arcs, loops, 0.0, curved, lattice="checker",
                        dots=dots_s, cells=frozenset(cells_s))
    res.success = True
    if bad:
        res.reason = "Reconstructed, but some dots are not enclosed (tiles may be misread)."
    return res
