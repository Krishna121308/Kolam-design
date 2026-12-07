"""
evaluate.py — Evaluation metrics and experiment runner (Phase 10).

WHAT: Run systematic evaluation of the analyzer pipeline.
WHY:  We need quantitative metrics for the report/paper:
      - Grid detection accuracy
      - Per-cell tile accuracy (classical vs CNN)
      - Symmetry detection accuracy
      - Reconstruction error scores
      - Generator validity rate

HOW:  Run the analyzer on all synthetic (and real) images with
      ground truth, compute metrics, produce a results summary.

INPUT:  Dataset directory with labeled images.
OUTPUT: Evaluation report with tables and statistics.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class EvaluationMetrics:
    """Aggregated evaluation metrics."""
    # Counts
    total_images: int = 0
    analyzed_images: int = 0  # images where grid was detected

    # Grid detection
    grid_correct: int = 0
    grid_accuracy: float = 0.0

    # Tile classification
    total_tiles: int = 0
    correct_tiles: int = 0
    tile_accuracy: float = 0.0
    per_tile_accuracy: dict[str, float] = field(default_factory=dict)

    # Symmetry detection
    symmetry_correct: int = 0
    symmetry_accuracy: float = 0.0

    # Reconstruction
    mean_reconstruction_error: float = 0.0
    mean_confidence: float = 0.0

    # Timing
    mean_time_per_image: float = 0.0

    def to_dict(self) -> dict:
        return {
            "total_images": self.total_images,
            "analyzed_images": self.analyzed_images,
            "grid_accuracy": round(self.grid_accuracy * 100, 1),
            "tile_accuracy": round(self.tile_accuracy * 100, 1),
            "per_tile_accuracy": {
                k: round(v * 100, 1) for k, v in self.per_tile_accuracy.items()
            },
            "symmetry_accuracy": round(self.symmetry_accuracy * 100, 1),
            "mean_reconstruction_error": round(self.mean_reconstruction_error, 4),
            "mean_confidence": round(self.mean_confidence, 4),
            "mean_time_per_image": round(self.mean_time_per_image, 3),
        }

    def __str__(self) -> str:
        lines = [
            "=" * 50,
            "  EVALUATION RESULTS",
            "=" * 50,
            f"  Images: {self.analyzed_images}/{self.total_images} analyzed",
            f"  Grid accuracy:     {self.grid_accuracy*100:.1f}%",
            f"  Tile accuracy:     {self.tile_accuracy*100:.1f}%",
            f"  Symmetry accuracy: {self.symmetry_accuracy*100:.1f}%",
            f"  Reconstruction:    {self.mean_reconstruction_error:.4f} (lower=better)",
            f"  Mean confidence:   {self.mean_confidence:.3f}",
            f"  Avg time/image:    {self.mean_time_per_image:.3f}s",
        ]
        if self.per_tile_accuracy:
            lines.append("  Per-tile accuracy:")
            for tile, acc in self.per_tile_accuracy.items():
                lines.append(f"    {tile}: {acc*100:.1f}%")
        lines.append("=" * 50)
        return "\n".join(lines)


def evaluate_on_dataset(
    dataset_dir: str = "datasets/synthetic",
    method: str = "classical",
    max_images: int | None = None,
    cnn_model_path: str = "models/tile_cnn.pth",
    split: str | None = "val",
) -> EvaluationMetrics:
    """Evaluate the analyzer on a labeled dataset.

    NOTE: earlier versions scored EVERY label file, so training images were mixed
    into the reported accuracy. `split` now defaults to "val"; pass split=None to
    reproduce the old behaviour. For the full honest protocol (oracle grid,
    end-to-end, true-symmetry metric, confidence intervals) use
    analyzer/evaluate_v2.py.

    Args:
        dataset_dir: Path to dataset with images/ and labels/ dirs.
        method: "classical" or "cnn".
        max_images: Max images to evaluate (None = all).
        cnn_model_path: Path to CNN weights.

    Returns:
        EvaluationMetrics with all computed scores.
    """
    import matplotlib
    matplotlib.use("Agg")
    from analyzer.pipeline import analyze_and_compare

    dataset_path = Path(dataset_dir)
    labels_dir = dataset_path / "labels"
    images_dir = dataset_path / "images"

    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels not found at {labels_dir}")

    label_files = sorted(labels_dir.glob("*.json"))
    if split is not None:
        label_files = [lf for lf in label_files
                       if json.loads(lf.read_text(encoding="utf-8")).get("split", "train") == split]
    if max_images:
        label_files = label_files[:max_images]

    metrics = EvaluationMetrics(total_images=len(label_files))

    recon_errors = []
    confidences = []
    times = []

    # Per-tile tracking
    tile_correct = {"+": 0, "/": 0, "\\": 0}
    tile_total = {"+": 0, "/": 0, "\\": 0}

    for i, lf in enumerate(label_files):
        with open(lf, "r", encoding="utf-8") as f:
            gt_data = json.load(f)

        img_path = images_dir / gt_data["image_file"]
        if not img_path.exists():
            continue

        gt = {
            "grid_rows": gt_data["kolam"]["grid_rows"],
            "grid_cols": gt_data["kolam"]["grid_cols"],
            "tiles": gt_data["kolam"]["tiles"],
            "symmetry": gt_data["kolam"]["symmetry"],
        }

        start = time.time()
        report = analyze_and_compare(str(img_path), ground_truth=gt, method=method)
        elapsed = time.time() - start
        times.append(elapsed)

        # Grid accuracy
        if report.get("grid_correct", False):
            metrics.grid_correct += 1

        # Tile accuracy (per-cell)
        true_tiles = gt["tiles"]
        pred_tiles = report.get("tiles", [])
        if true_tiles and pred_tiles and len(true_tiles) == len(pred_tiles):
            metrics.analyzed_images += 1
            for r in range(len(true_tiles)):
                if r < len(pred_tiles) and len(true_tiles[r]) == len(pred_tiles[r]):
                    for c in range(len(true_tiles[r])):
                        tt = true_tiles[r][c]
                        pt = pred_tiles[r][c]
                        metrics.total_tiles += 1
                        tile_total[tt] = tile_total.get(tt, 0) + 1
                        if tt == pt:
                            metrics.correct_tiles += 1
                            tile_correct[tt] = tile_correct.get(tt, 0) + 1

        # Symmetry
        if report.get("symmetry_correct", False):
            metrics.symmetry_correct += 1

        # Reconstruction error
        re = report.get("reconstruction_error", 1.0)
        recon_errors.append(re)

        conf = report.get("mean_confidence", 0.0)
        confidences.append(conf)

        if (i + 1) % 10 == 0:
            print(f"  Evaluated {i+1}/{len(label_files)}...")

    # Compute aggregates
    n = metrics.total_images
    if n > 0:
        metrics.grid_accuracy = metrics.grid_correct / n
        metrics.symmetry_accuracy = metrics.symmetry_correct / n

    if metrics.total_tiles > 0:
        metrics.tile_accuracy = metrics.correct_tiles / metrics.total_tiles

    for tile in ["+", "/", "\\"]:
        if tile_total.get(tile, 0) > 0:
            metrics.per_tile_accuracy[tile] = tile_correct[tile] / tile_total[tile]

    if recon_errors:
        metrics.mean_reconstruction_error = float(np.mean(recon_errors))
    if confidences:
        metrics.mean_confidence = float(np.mean(confidences))
    if times:
        metrics.mean_time_per_image = float(np.mean(times))

    return metrics


def evaluate_generator(
    grid_sizes: list[int] = [3, 4, 5, 6, 7],
    symmetries: list[str] = ["none", "2-fold", "4-fold"],
    trials_per: int = 100,
) -> dict:
    """Evaluate the generator's validity rate.

    For each (grid_size, symmetry) combination, generate many patterns
    and measure what fraction are valid.

    Returns:
        Dict with validity rates per configuration.
    """
    from kolam.generator import GeneratorConfig, generate
    from kolam.symmetry import SymmetryType
    from kolam.validator import validate

    sym_map = {
        "none": SymmetryType.NONE,
        "2-fold": SymmetryType.TWOFOLD,
        "4-fold": SymmetryType.FOURFOLD,
        "8-fold": SymmetryType.FULL,
    }

    results = {}

    for gs in grid_sizes:
        for sym_str in symmetries:
            sym = sym_map.get(sym_str, SymmetryType.NONE)
            try:
                # Check if symmetry requires square grid
                if sym in (SymmetryType.FOURFOLD, SymmetryType.FULL):
                    if gs - 1 != gs - 1:  # always true for square
                        continue
            except ValueError:
                continue

            valid_count = 0
            total_loops = []

            for seed in range(trials_per):
                try:
                    config = GeneratorConfig(
                        rows=gs, cols=gs, symmetry=sym,
                        seed=seed, max_attempts=1,
                    )
                    result = generate(config)
                    if result.success and result.grid:
                        v = validate(result.grid)
                        if v.is_valid:
                            valid_count += 1
                            total_loops.append(v.loop_count)
                except Exception:
                    pass

            key = f"{gs}x{gs}_{sym_str}"
            results[key] = {
                "valid_rate": valid_count / trials_per,
                "avg_loops": float(np.mean(total_loops)) if total_loops else 0,
                "trials": trials_per,
            }

    return results
