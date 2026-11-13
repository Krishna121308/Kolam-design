"""
dot_detector.py — Detect pulli dots in a Kolam image.

WHAT: Find the dot positions in a preprocessed Kolam image.
WHY:  Dots define the grid. Once we know grid size and dot positions,
      we can partition the image into cells for tile classification.
HOW:  1. Detect circular blobs using HoughCircles or contour analysis
      2. Filter by size and circularity
      3. Fit a regular grid to the detected dots (RANSAC-like)
      4. Determine grid dimensions (rows × cols)

INPUT:  PreprocessResult (binary image).
OUTPUT: Dot positions, grid dimensions, fitted lattice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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

    def to_dict(self) -> dict:
        return {
            "dot_count": self.dot_count,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "spacing": round(self.spacing, 1),
            "confidence": round(self.confidence, 3),
        }


def detect_dots(
    binary: np.ndarray,
    original: np.ndarray | None = None,
    min_radius: int = 2,
    max_radius: int = 15,
) -> DotDetectionResult:
    """Detect pulli dots in a binary Kolam image.

    Strategy 1 (primary): contour-based detection
      - Find contours, filter by circularity and size
      - More robust than HoughCircles for varied dot sizes

    Strategy 2 (fallback): HoughCircles

    After detecting dots, fit a regular grid to determine
    rows, cols, spacing, and origin.

    Args:
        binary: Binary image (white = foreground).
        original: Original color image (for visualization).
        min_radius: Minimum expected dot radius in pixels.
        max_radius: Maximum expected dot radius in pixels.

    Returns:
        DotDetectionResult with detected and fitted dot positions.
    """
    # Strategy 1: Contour-based detection
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue

        # Circularity: 4π × area / perimeter²  (1.0 for perfect circle)
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        # Size filter
        radius = np.sqrt(area / np.pi)
        if min_radius <= radius <= max_radius and circularity > 0.5:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                candidates.append((cx, cy, radius, circularity))

    if len(candidates) < 4:
        # Fallback: try HoughCircles
        candidates = _hough_fallback(binary, min_radius, max_radius)

    if len(candidates) < 4:
        return DotDetectionResult(dot_centers=np.array([]), dot_count=0)

    centers = np.array([(c[0], c[1]) for c in candidates])

    # Fit a regular grid
    grid_rows, grid_cols, spacing, origin, fitted = _fit_grid(centers)

    confidence = _compute_confidence(centers, fitted) if fitted is not None else 0.0

    return DotDetectionResult(
        dot_centers=centers,
        dot_count=len(centers),
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        spacing=spacing,
        origin=origin,
        fitted_dots=fitted,
        confidence=confidence,
    )


def _hough_fallback(
    binary: np.ndarray,
    min_radius: int,
    max_radius: int,
) -> list[tuple]:
    """Fallback dot detection using HoughCircles."""
    # Need grayscale input
    if len(binary.shape) == 3:
        gray = cv2.cvtColor(binary, cv2.COLOR_BGR2GRAY)
    else:
        gray = binary

    # Blur for HoughCircles
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_radius * 3,
        param1=50,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    candidates = []
    if circles is not None:
        for x, y, r in circles[0]:
            candidates.append((float(x), float(y), float(r), 1.0))

    return candidates


def _fit_grid(
    centers: np.ndarray,
    tolerance: float = 0.3,
) -> tuple[int, int, float, tuple[float, float], np.ndarray | None]:
    """Fit a regular grid to detected dot centers.

    Algorithm:
    1. Compute pairwise distances between all dots
    2. Find the most common small distance → spacing
    3. Determine origin (top-left dot)
    4. Assign each dot to the nearest grid position
    5. Determine grid dimensions

    Args:
        centers: (N, 2) array of dot positions.
        tolerance: Max distance (as fraction of spacing) for grid assignment.

    Returns:
        (grid_rows, grid_cols, spacing, origin, fitted_grid_positions)
    """
    if len(centers) < 4:
        return 0, 0, 0.0, (0.0, 0.0), None

    # Compute pairwise distances
    from scipy.spatial.distance import pdist
    dists = pdist(centers)

    if len(dists) == 0:
        return 0, 0, 0.0, (0.0, 0.0), None

    # Find spacing: histogram of distances, find first peak
    min_dist = np.percentile(dists, 5)
    max_expected = np.percentile(dists, 50)

    # Filter to small distances (likely nearest neighbors)
    small_dists = dists[(dists > min_dist * 0.5) & (dists < max_expected)]
    if len(small_dists) == 0:
        small_dists = dists[dists > 0]

    # Use median of small distances as spacing estimate
    spacing = float(np.median(small_dists[:max(len(small_dists)//3, 4)]))
    if spacing < 5:
        spacing = float(np.median(dists))

    # Find origin (top-left-most dot)
    # Score each dot by x + y (smallest = top-left)
    scores = centers[:, 0] + centers[:, 1]
    origin_idx = np.argmin(scores)
    origin = (float(centers[origin_idx, 0]), float(centers[origin_idx, 1]))

    # Assign dots to grid positions
    grid_positions = np.round((centers - np.array(origin)) / spacing).astype(int)
    grid_positions = grid_positions - grid_positions.min(axis=0)  # shift to 0-based

    grid_rows = int(grid_positions[:, 1].max()) + 1
    grid_cols = int(grid_positions[:, 0].max()) + 1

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
    if fitted is None or len(detected) == 0:
        return 0.0

    from scipy.spatial.distance import cdist
    distances = cdist(fitted, detected)
    min_dists = distances.min(axis=1)

    # Average spacing for threshold
    if len(fitted) > 1:
        spacing = np.median(np.diff(np.sort(fitted[:, 0])))
        if spacing < 1:
            spacing = np.median(np.diff(np.sort(fitted[:, 1])))
    else:
        spacing = 20.0

    threshold = spacing * 0.3
    matched = np.sum(min_dists < threshold)
    confidence = matched / len(fitted)

    return float(confidence)
