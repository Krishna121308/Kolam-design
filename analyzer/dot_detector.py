"""
dot_detector.py — Detect pulli dots in a Kolam image (IMPROVED).

WHAT: Find the dot positions in a Kolam image.
WHY:  Dots define the grid. Once we know grid size and dot positions,
      we can partition the image into cells for tile classification.
HOW:  Multi-strategy approach:
      Strategy 1: Color-based detection (for rendered images with known dot color)
      Strategy 2: Contour-based detection on binary image
      Strategy 3: HoughCircles fallback
      Then: fit a regular grid via nearest-neighbor spacing + RANSAC-like fitting.

INPUT:  Grayscale or color image.
OUTPUT: Dot positions, grid dimensions, fitted lattice.

IMPROVEMENT NOTES (Phase 11):
- Previous version got 17% grid accuracy on synthetic images.
- Root cause: adaptive threshold on dark backgrounds with colored dots
  produces poor binary images. The dots (red on dark navy) get lost.
- Fix: try color-based detection first (HSV filtering for red dots),
  then contour detection with MULTIPLE threshold strategies,
  then HoughCircles, picking the best result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np


@dataclass
class DotDetectionResult:
    """Result of dot detection."""
    dot_centers: np.ndarray      # (N, 2) array of (x, y) centers
    dot_count: int = 0
    grid_rows: int = 0
    grid_cols: int = 0
    spacing: float = 0.0
    origin: tuple[float, float] = (0.0, 0.0)
    fitted_dots: np.ndarray | None = None  # Regular grid positions
    confidence: float = 0.0
    strategy: str = ""           # Which strategy found the dots

    def to_dict(self) -> dict:
        return {
            "dot_count": self.dot_count,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "spacing": round(self.spacing, 1),
            "confidence": round(self.confidence, 3),
            "strategy": self.strategy,
        }


def detect_dots(
    binary: np.ndarray,
    original: np.ndarray | None = None,
    min_radius: int = 2,
    max_radius: int = 20,
) -> DotDetectionResult:
    """Detect pulli dots using multiple strategies, pick the best.

    Strategy order (highest priority first):
    1. Color-based (HSV red filter) — works great on rendered images
    2. Contour-based with multiple thresholding approaches
    3. HoughCircles fallback

    For each strategy that finds >= 4 dots, we fit a grid and score it.
    We return the result with the highest confidence (best grid fit).

    Args:
        binary: Binary image (white = foreground).
        original: Original color image (BGR). Enables color-based detection.
        min_radius: Minimum expected dot radius in pixels.
        max_radius: Maximum expected dot radius in pixels.

    Returns:
        DotDetectionResult with detected and fitted dot positions.
    """
    candidates_list: list[tuple[list[tuple], str]] = []

    # ── Strategy 1: Color-based detection (if color image available) ──
    if original is not None and len(original.shape) == 3:
        color_candidates = _detect_by_color(original, min_radius, max_radius)
        if len(color_candidates) >= 4:
            candidates_list.append((color_candidates, "color_hsv"))

    # ── Strategy 2a: Contour on provided binary ──
    contour_candidates = _detect_by_contour(binary, min_radius, max_radius)
    if len(contour_candidates) >= 4:
        candidates_list.append((contour_candidates, "contour_binary"))

    # ── Strategy 2b: Contour on inverted binary ──
    inv_binary = cv2.bitwise_not(binary)
    inv_candidates = _detect_by_contour(inv_binary, min_radius, max_radius)
    if len(inv_candidates) >= 4:
        candidates_list.append((inv_candidates, "contour_inverted"))

    # ── Strategy 2c: Multi-threshold contour on grayscale ──
    if original is not None:
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if len(original.shape) == 3 else original
        for block_size in [11, 21, 31, 51]:
            for C_val in [5, 10, 15, 20]:
                try:
                    thresh = cv2.adaptiveThreshold(
                        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY_INV, block_size, C_val,
                    )
                    tc = _detect_by_contour(thresh, min_radius, max_radius)
                    if len(tc) >= 4:
                        candidates_list.append((tc, f"contour_adaptive_{block_size}_{C_val}"))
                except cv2.error:
                    continue

        # Otsu thresholding
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        otsu_c = _detect_by_contour(otsu, min_radius, max_radius)
        if len(otsu_c) >= 4:
            candidates_list.append((otsu_c, "contour_otsu"))

        # Also try Otsu on inverted
        _, otsu_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_inv_c = _detect_by_contour(otsu_inv, min_radius, max_radius)
        if len(otsu_inv_c) >= 4:
            candidates_list.append((otsu_inv_c, "contour_otsu_inv"))

    # ── Strategy 3: HoughCircles ──
    hough_candidates = _hough_fallback(binary, min_radius, max_radius)
    if len(hough_candidates) >= 4:
        candidates_list.append((hough_candidates, "hough_circles"))

    if original is not None:
        gray_h = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if len(original.shape) == 3 else original
        hough_gray = _hough_fallback(gray_h, min_radius, max_radius)
        if len(hough_gray) >= 4:
            candidates_list.append((hough_gray, "hough_gray"))

    # ── Score all candidates and pick the best ──
    if not candidates_list:
        return DotDetectionResult(dot_centers=np.array([]), dot_count=0)

    best_result = None
    best_score = -1.0

    for candidates, strategy_name in candidates_list:
        centers = np.array([(c[0], c[1]) for c in candidates])
        grid_rows, grid_cols, spacing, origin, fitted = _fit_grid(centers)

        if grid_rows < 2 or grid_cols < 2:
            continue

        confidence = _compute_confidence(centers, fitted) if fitted is not None else 0.0

        # Score: combine confidence with how "regular" the grid is
        # Bonus for grids that are roughly square (Kolams are usually square)
        aspect_score = 1.0 - abs(grid_rows - grid_cols) / max(grid_rows, grid_cols) * 0.3
        # Bonus for having the right number of dots (rows * cols)
        expected_dots = grid_rows * grid_cols
        coverage = min(len(centers), expected_dots) / max(len(centers), expected_dots)
        score = confidence * aspect_score * coverage

        if score > best_score:
            best_score = score
            best_result = DotDetectionResult(
                dot_centers=centers,
                dot_count=len(centers),
                grid_rows=grid_rows,
                grid_cols=grid_cols,
                spacing=spacing,
                origin=origin,
                fitted_dots=fitted,
                confidence=confidence,
                strategy=strategy_name,
            )

    if best_result is not None:
        return best_result

    # Last resort: return the first candidate even without a good grid
    candidates, strategy_name = candidates_list[0]
    centers = np.array([(c[0], c[1]) for c in candidates])
    return DotDetectionResult(
        dot_centers=centers,
        dot_count=len(centers),
        strategy=strategy_name,
    )


# ─────────────────────────────────────────────
# Detection Strategies
# ─────────────────────────────────────────────

def _detect_by_color(
    color_img: np.ndarray,
    min_radius: int,
    max_radius: int,
) -> list[tuple]:
    """Detect dots by color (HSV filtering for red/warm dots).

    Our synthetic images use red (#e94560) dots on varied backgrounds.
    We detect in HSV space, looking for red-ish blobs.
    Also tries other common dot colors.
    """
    hsv = cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV)
    all_candidates = []

    # Red hue wraps around 0/180 in OpenCV HSV
    # Lower red: H=0-10, S>50, V>50
    mask_red1 = cv2.inRange(hsv, (0, 60, 60), (12, 255, 255))
    # Upper red: H=160-180
    mask_red2 = cv2.inRange(hsv, (160, 60, 60), (180, 255, 255))
    mask_red = mask_red1 | mask_red2

    # Also try detecting bright spots (high saturation dots on dark bg)
    mask_bright = cv2.inRange(hsv, (0, 80, 100), (180, 255, 255))

    for mask, name in [(mask_red, "red"), (mask_bright, "bright")]:
        # Clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            radius = np.sqrt(area / np.pi)

            # More lenient radius for color-detected dots
            if 1.5 <= radius <= max_radius * 1.5 and circularity > 0.4:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                    all_candidates.append((cx, cy, radius, circularity))

    # Deduplicate close candidates
    return _deduplicate(all_candidates, min_dist=min_radius * 2)


def _detect_by_contour(
    binary: np.ndarray,
    min_radius: int,
    max_radius: int,
) -> list[tuple]:
    """Detect dots using contour analysis on a binary image."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        radius = np.sqrt(area / np.pi)

        if min_radius <= radius <= max_radius and circularity > 0.5:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                candidates.append((cx, cy, radius, circularity))

    return candidates


def _hough_fallback(
    binary: np.ndarray,
    min_radius: int,
    max_radius: int,
) -> list[tuple]:
    """Fallback dot detection using HoughCircles."""
    if len(binary.shape) == 3:
        gray = cv2.cvtColor(binary, cv2.COLOR_BGR2GRAY)
    else:
        gray = binary

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    candidates = []
    # Try multiple parameter sets
    for dp in [1.0, 1.2, 1.5]:
        for param2 in [20, 30, 40]:
            circles = cv2.HoughCircles(
                blurred,
                cv2.HOUGH_GRADIENT,
                dp=dp,
                minDist=min_radius * 3,
                param1=50,
                param2=param2,
                minRadius=min_radius,
                maxRadius=max_radius,
            )
            if circles is not None:
                for x, y, r in circles[0]:
                    candidates.append((float(x), float(y), float(r), 1.0))

    return _deduplicate(candidates, min_dist=min_radius * 2)


def _deduplicate(
    candidates: list[tuple],
    min_dist: float = 5.0,
) -> list[tuple]:
    """Remove duplicate detections that are too close together."""
    if not candidates:
        return candidates

    result = [candidates[0]]
    for c in candidates[1:]:
        is_dup = False
        for r in result:
            dist = np.sqrt((c[0] - r[0])**2 + (c[1] - r[1])**2)
            if dist < min_dist:
                is_dup = True
                break
        if not is_dup:
            result.append(c)
    return result


# ─────────────────────────────────────────────
# Grid Fitting
# ─────────────────────────────────────────────

def _fit_grid(
    centers: np.ndarray,
    tolerance: float = 0.3,
) -> tuple[int, int, float, tuple[float, float], np.ndarray | None]:
    """Fit a regular grid to detected dot centers.

    Algorithm:
    1. Compute nearest-neighbor distances for each dot
    2. Take the median NN distance as spacing estimate
    3. Determine origin (top-left dot)
    4. Assign each dot to the nearest grid position
    5. Determine grid dimensions
    6. Refine by checking if the grid makes sense (sensible rows/cols)

    Args:
        centers: (N, 2) array of dot positions.
        tolerance: Max distance (as fraction of spacing) for grid assignment.

    Returns:
        (grid_rows, grid_cols, spacing, origin, fitted_grid_positions)
    """
    if len(centers) < 4:
        return 0, 0, 0.0, (0.0, 0.0), None

    from scipy.spatial.distance import cdist, pdist

    # Compute nearest-neighbor distances
    dist_matrix = cdist(centers, centers)
    np.fill_diagonal(dist_matrix, np.inf)
    nn_dists = dist_matrix.min(axis=1)

    # Spacing = median of nearest-neighbor distances
    spacing = float(np.median(nn_dists))
    if spacing < 5:
        # Fallback: use pairwise distances
        all_dists = pdist(centers)
        spacing = float(np.percentile(all_dists[all_dists > 0], 10))
    if spacing < 5:
        return 0, 0, 0.0, (0.0, 0.0), None

    # Find origin (top-left-most dot)
    scores = centers[:, 0] + centers[:, 1]
    origin_idx = np.argmin(scores)
    origin = (float(centers[origin_idx, 0]), float(centers[origin_idx, 1]))

    # Assign dots to grid positions
    grid_positions = np.round((centers - np.array(origin)) / spacing).astype(int)
    grid_positions = grid_positions - grid_positions.min(axis=0)  # shift to 0-based

    # Filter out outlier assignments (grid positions too far from any expected)
    max_grid = max(15, int(np.sqrt(len(centers)) * 2))
    valid_mask = (
        (grid_positions[:, 0] >= 0) & (grid_positions[:, 0] < max_grid) &
        (grid_positions[:, 1] >= 0) & (grid_positions[:, 1] < max_grid)
    )
    grid_positions = grid_positions[valid_mask]

    if len(grid_positions) < 4:
        return 0, 0, 0.0, (0.0, 0.0), None

    grid_cols = int(grid_positions[:, 0].max()) + 1
    grid_rows = int(grid_positions[:, 1].max()) + 1

    # Sanity check: grid shouldn't be too large or too narrow
    if grid_rows > 15 or grid_cols > 15:
        return 0, 0, 0.0, (0.0, 0.0), None
    if grid_rows < 2 or grid_cols < 2:
        return 0, 0, 0.0, (0.0, 0.0), None

    # Reconstruct fitted grid
    fitted = np.zeros((grid_rows * grid_cols, 2))
    for r in range(grid_rows):
        for c in range(grid_cols):
            fitted[r * grid_cols + c] = [
                origin[0] + c * spacing,
                origin[1] + r * spacing,
            ]

    return grid_rows, grid_cols, spacing, origin, fitted


def _compute_confidence(
    detected: np.ndarray,
    fitted: np.ndarray,
) -> float:
    """Compute confidence score for the grid fit.

    Measures how well detected dots match the fitted regular grid.
    Score = fraction of fitted grid positions that have a nearby detected dot.
    """
    if fitted is None or len(detected) == 0 or len(fitted) == 0:
        return 0.0

    from scipy.spatial.distance import cdist
    distances = cdist(fitted, detected)
    min_dists = distances.min(axis=1)

    # Compute spacing from fitted grid
    if len(fitted) > 1:
        xs = np.sort(np.unique(np.round(fitted[:, 0], 1)))
        if len(xs) > 1:
            spacing = float(np.median(np.diff(xs)))
        else:
            ys = np.sort(np.unique(np.round(fitted[:, 1], 1)))
            spacing = float(np.median(np.diff(ys))) if len(ys) > 1 else 20.0
    else:
        spacing = 20.0

    threshold = spacing * 0.35
    matched = np.sum(min_dists < threshold)
    confidence = matched / len(fitted)

    return float(confidence)
