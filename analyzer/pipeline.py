"""
pipeline.py — Full Kolam analysis pipeline.

WHAT: End-to-end pipeline that takes a Kolam image and produces:
      - Detected grid size and dot positions
      - Symmetry type
      - Tile grid (recovered from image)
      - Reconstructed Kolam via our engine
      - Reconstruction error score
      - Step-by-step drawing instructions

WHY:  This is Mode 2 — the analyzer. It demonstrates that our engine
      can not only GENERATE Kolams but also ANALYZE existing ones.

HOW:  preprocess → detect dots → fit grid → extract cells →
      classify tiles (classical or CNN) → reconstruct → validate →
      compare to original → output results.

INPUT:  An image file path.
OUTPUT: AnalysisResult with all detected properties and reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from kolam.models import KolamGrid, TileType
from kolam.tracer import trace_all_loops
from kolam.validator import validate, ValidationResult
from kolam.symmetry import detect_symmetry, SymmetryType
from kolam.renderer import render
from kolam.lattice import get_cell_center

from analyzer.preprocessing import preprocess, PreprocessResult
from analyzer.dot_detector import detect_dots, DotDetectionResult
from analyzer.tile_classifier import (
    extract_cells, classify_grid_classical, classify_grid_cnn,
)
from analyzer.lattice_fit import fit_lattice, extract_cells_rectified, LatticeFit
from analyzer.cell_features import classify_grid_template
from analyzer.cnn_v2 import classify_cells_cnn_v2, DEFAULT_MODEL as CNN_V2_MODEL

# method names accepted by analyze():
#   "classical" - original gradient-orientation baseline (kept for comparison;
#                 it cannot separate the two curved tiles, so it is ~chance)
#   "template"  - classical template matching on rectified, normalised cells
#   "cnn"       - original CNN (v1, raw grayscale crops)
#   "cnn_v2"    - CNN on rectified, polarity/hue-normalised cells
METHODS = ("classical", "template", "cnn", "cnn_v2")


@dataclass
class AnalysisResult:
    """Complete result of analyzing a Kolam image."""
    # Input info
    image_path: str = ""
    image_size: tuple[int, int] = (0, 0)

    # Detection results
    preprocess: PreprocessResult | None = None
    dot_detection: DotDetectionResult | None = None
    grid_rows: int = 0
    grid_cols: int = 0

    # Classification results
    predicted_tiles: list[list[TileType]] = field(default_factory=list)
    tile_confidences: list[list[float]] = field(default_factory=list)
    method: str = "classical"       # "classical" or "cnn"

    # Reconstruction
    reconstructed_grid: KolamGrid | None = None
    validation: ValidationResult | None = None
    symmetry: SymmetryType = SymmetryType.NONE

    # Scores
    lattice: LatticeFit | None = None
    reconstruction_error: float = 1.0    # 0 = perfect match
    mean_confidence: float = 0.0
    loop_count: int = 0

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "grid_size": f"{self.grid_rows}x{self.grid_cols}",
            "method": self.method,
            "symmetry": self.symmetry.value,
            "loop_count": self.loop_count,
            "reconstruction_error": round(self.reconstruction_error, 4),
            "mean_confidence": round(self.mean_confidence, 4),
            "is_valid": self.validation.is_valid if self.validation else False,
            "tiles": [[t.value for t in row] for row in self.predicted_tiles]
                     if self.predicted_tiles else [],
        }

    def __str__(self) -> str:
        lines = [
            f"Kolam Analysis: {self.image_path}",
            f"  Grid: {self.grid_rows}x{self.grid_cols}",
            f"  Method: {self.method}",
            f"  Symmetry: {self.symmetry.value}",
            f"  Loops: {self.loop_count}",
            f"  Mean confidence: {self.mean_confidence:.3f}",
            f"  Reconstruction error: {self.reconstruction_error:.4f}",
            f"  Valid: {self.validation.is_valid if self.validation else 'N/A'}",
        ]
        return "\n".join(lines)


def locate_cells(image_path: str | Path, target_size: int = 512):
    """Steps 1-3 of the pipeline: preprocess -> dots -> lattice -> cell crops.

    Returns (prep, dot_result, lattice_fit_or_None, cells_or_None). cells is None
    when no usable dot grid was found. Cells are homography-rectified colour
    crops when the lattice fit succeeds, otherwise axis-aligned grayscale boxes.
    Split out so evaluation can run dot detection once and compare several
    tile classifiers on identical crops.
    """
    prep = preprocess(image_path, target_size=target_size)
    dot_result = detect_dots(prep.cleaned, prep.original)

    if dot_result.grid_rows < 2 or dot_result.grid_cols < 2:
        prep_inv = preprocess(image_path, target_size=target_size, invert=True)
        dot_inv = detect_dots(prep_inv.cleaned, prep_inv.original)
        if dot_inv.confidence > dot_result.confidence:
            dot_result, prep = dot_inv, prep_inv

    if dot_result.grid_rows < 2 or dot_result.grid_cols < 2:
        return prep, dot_result, None, None

    fit = fit_lattice(dot_result.dot_centers, dot_result.grid_rows,
                      dot_result.grid_cols, dot_result.spacing)
    if fit is not None and (fit.support < 0.6 or fit.explained < 0.5):
        # the "lattice" is mostly empty space / random blobs: refuse instead of inventing a kolam
        return prep, dot_result, fit, None
    if fit is not None:
        cells = extract_cells_rectified(prep.original, fit, size=32)
    else:
        cells = extract_cells(prep.gray, dot_result.grid_rows, dot_result.grid_cols,
                              dot_result.spacing, dot_result.origin, cell_size=32)
    return prep, dot_result, fit, cells


def classify_cells(cells, method: str, cnn_model_path: str | None = None):
    """Run one tile classifier on a 2-D list of cell crops -> (tiles, confidences)."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    gray = lambda rows: [[c if c.ndim == 2 else cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in r] for r in rows]
    if method == "cnn_v2":
        return classify_cells_cnn_v2(cells, cnn_model_path or CNN_V2_MODEL)
    if method == "template":
        return classify_grid_template(cells)
    if method == "cnn":
        return classify_grid_cnn(gray(cells), cnn_model_path or "models/tile_cnn.pth")
    return classify_grid_classical(gray(cells))


def analyze(
    image_path: str | Path,
    method: str = "classical",
    target_size: int = 512,
    cnn_model_path: str = "models/tile_cnn.pth",
) -> AnalysisResult:
    """Run the full Kolam analysis pipeline.

    Steps:
    1. Preprocess the image
    2. Detect dots and fit grid
    3. Extract cell images
    4. Classify each cell's tile
    5. Build a KolamGrid from predictions
    6. Trace loops and validate
    7. Detect symmetry
    8. Compute reconstruction error
    9. Return complete result

    Args:
        image_path: Path to the Kolam image.
        method: "classical" or "cnn" for tile classification.
        target_size: Image preprocessing size.
        cnn_model_path: Path to trained CNN weights (for method="cnn").

    Returns:
        AnalysisResult with all detected properties.
    """
    result = AnalysisResult(image_path=str(image_path), method=method)

    # Steps 1-3: preprocess, find dots, fit lattice, cut out cells
    prep, dot_result, fit, cells = locate_cells(image_path, target_size)
    result.preprocess = prep
    result.image_size = prep.target_size
    result.dot_detection = dot_result
    result.lattice = fit
    if cells is None:
        return result  # Cannot analyze - not enough dots detected
    result.grid_rows = dot_result.grid_rows
    result.grid_cols = dot_result.grid_cols

    # Step 4: Classify tiles
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    if method == "cnn_v2":
        try:
            tiles, confs = classify_cells_cnn_v2(cells, cnn_model_path if "v2" in str(cnn_model_path) else CNN_V2_MODEL)
        except Exception:
            tiles, confs = classify_grid_template(cells)
            result.method = "template (cnn_v2 fallback)"
    elif method == "template":
        tiles, confs = classify_grid_template(cells)
    elif method == "cnn":
        gray_cells = [[c if c.ndim == 2 else cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in row] for row in cells]
        try:
            tiles, confs = classify_grid_cnn(gray_cells, cnn_model_path)
        except Exception:
            tiles, confs = classify_grid_classical(gray_cells)
            result.method = "classical (cnn fallback)"
    else:
        gray_cells = [[c if c.ndim == 2 else cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in row] for row in cells]
        tiles, confs = classify_grid_classical(gray_cells)

    result.predicted_tiles = tiles
    result.tile_confidences = confs

    # Mean confidence
    all_confs = [c for row in confs for c in row]
    result.mean_confidence = sum(all_confs) / len(all_confs) if all_confs else 0.0

    # Step 5: Build KolamGrid
    try:
        grid = KolamGrid(
            rows=dot_result.grid_rows,
            cols=dot_result.grid_cols,
            tiles=tiles,
            spacing=dot_result.spacing,
        )
        result.reconstructed_grid = grid
    except (ValueError, IndexError):
        return result

    # Step 6: Trace and validate
    val = validate(grid)
    result.validation = val
    result.loop_count = val.loop_count

    # Step 7: Detect symmetry
    result.symmetry = detect_symmetry(grid)

    # Step 8: Reconstruction error
    result.reconstruction_error = _compute_reconstruction_error(
        prep.gray, grid, dot_result
    )

    return result


def _compute_reconstruction_error(
    original_gray: np.ndarray,
    grid: KolamGrid,
    dot_result: DotDetectionResult,
) -> float:
    """Compute how well the reconstructed Kolam matches the original image.

    Method: Re-render the predicted tile grid, convert to grayscale,
    and compare with the original using normalized cross-correlation.

    Score: 0.0 = perfect match, 1.0 = no match.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        fig = render(grid, show_dots=True, color_by_loop=False,
                     line_width=2.5, figsize=(4, 4))
        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        rendered = np.asarray(buf)
        plt.close(fig)

        # Convert to grayscale and resize to match original
        rendered_gray = cv2.cvtColor(rendered, cv2.COLOR_RGBA2GRAY)
        h, w = original_gray.shape[:2]
        rendered_gray = cv2.resize(rendered_gray, (w, h))

        # Normalized cross-correlation
        orig_norm = original_gray.astype(np.float64) / 255.0
        rend_norm = rendered_gray.astype(np.float64) / 255.0

        # Correlation
        orig_mean = orig_norm.mean()
        rend_mean = rend_norm.mean()
        orig_std = orig_norm.std()
        rend_std = rend_norm.std()

        if orig_std < 0.01 or rend_std < 0.01:
            return 1.0

        correlation = np.mean(
            (orig_norm - orig_mean) * (rend_norm - rend_mean)
        ) / (orig_std * rend_std)

        # Convert correlation (range [-1, 1]) to error (range [0, 1])
        error = max(0.0, 1.0 - max(0.0, correlation))
        return float(error)

    except Exception:
        return 1.0


def analyze_and_compare(
    image_path: str | Path,
    ground_truth: dict | None = None,
    method: str = "classical",
) -> dict:
    """Analyze a Kolam image and compare to ground truth if available.

    Args:
        image_path: Path to Kolam image.
        ground_truth: Optional dict with true grid_rows, grid_cols, tiles, symmetry.
        method: Classification method.

    Returns:
        Dict with analysis results and accuracy metrics.
    """
    result = analyze(image_path, method=method)
    report = result.to_dict()

    if ground_truth:
        # Grid accuracy
        report["grid_correct"] = (
            result.grid_rows == ground_truth.get("grid_rows", 0) and
            result.grid_cols == ground_truth.get("grid_cols", 0)
        )

        # Tile accuracy
        true_tiles = ground_truth.get("tiles", [])
        pred_tiles = [[t.value for t in row] for row in result.predicted_tiles]

        if true_tiles and pred_tiles and len(true_tiles) == len(pred_tiles):
            correct = 0
            total = 0
            for r in range(len(true_tiles)):
                if len(true_tiles[r]) == len(pred_tiles[r]):
                    for c in range(len(true_tiles[r])):
                        total += 1
                        if true_tiles[r][c] == pred_tiles[r][c]:
                            correct += 1
            report["tile_accuracy"] = correct / total if total > 0 else 0.0
        else:
            report["tile_accuracy"] = 0.0

        # Symmetry accuracy
        true_sym = ground_truth.get("symmetry", "none")
        report["symmetry_correct"] = (result.symmetry.value == true_sym)

    return report
