"""Run comparative evaluation: Classical CV vs CNN tile classifier.

This is the KEY experiment for the research paper.
It answers: does CNN trained on synthetic data outperform classical CV?
"""
import sys
import os
import json
import time

sys.path.insert(0, os.getcwd())
os.environ["PYTHONIOENCODING"] = "utf-8"

import matplotlib
matplotlib.use("Agg")

from analyzer.evaluate import evaluate_on_dataset

print("=" * 60)
print("  COMPARATIVE EVALUATION: CLASSICAL vs CNN")
print("=" * 60)
print()

# --- Classical baseline ---
print(">>> Evaluating CLASSICAL method (val split only)...")
t0 = time.time()
classical = evaluate_on_dataset(
    dataset_dir="datasets/synthetic",
    method="classical",
    max_images=None,
)
t1 = time.time()
print(f"Classical evaluation took {t1-t0:.1f}s")
print(classical)
print()

# --- CNN ---
print(">>> Evaluating CNN method (val split only)...")
t0 = time.time()
cnn = evaluate_on_dataset(
    dataset_dir="datasets/synthetic",
    method="cnn",
    cnn_model_path="models/tile_cnn.pth",
    max_images=None,
)
t1 = time.time()
print(f"CNN evaluation took {t1-t0:.1f}s")
print(cnn)
print()

# --- Comparison Table ---
print("=" * 60)
print("  COMPARISON TABLE")
print("=" * 60)
print(f"{'Metric':<30} {'Classical':>12} {'CNN':>12}")
print("-" * 54)
print(f"{'Grid accuracy':<30} {classical.grid_accuracy*100:>11.1f}% {cnn.grid_accuracy*100:>11.1f}%")
print(f"{'Tile accuracy (overall)':<30} {classical.tile_accuracy*100:>11.1f}% {cnn.tile_accuracy*100:>11.1f}%")
for tile in ["+", "/", "\\"]:
    ca = classical.per_tile_accuracy.get(tile, 0) * 100
    cn = cnn.per_tile_accuracy.get(tile, 0) * 100
    name = {"+" : "CROSS (+)", "/": "CURVE_A (/)", "\\": "CURVE_B (\\\\)"}[tile]
    print(f"  {name:<28} {ca:>11.1f}% {cn:>11.1f}%")
print(f"{'Symmetry accuracy':<30} {classical.symmetry_accuracy*100:>11.1f}% {cnn.symmetry_accuracy*100:>11.1f}%")
print(f"{'Mean recon error':<30} {classical.mean_reconstruction_error:>12.4f} {cnn.mean_reconstruction_error:>12.4f}")
print(f"{'Mean confidence':<30} {classical.mean_confidence:>12.3f} {cnn.mean_confidence:>12.3f}")
print(f"{'Avg time/image (s)':<30} {classical.mean_time_per_image:>12.3f} {cnn.mean_time_per_image:>12.3f}")
print("=" * 60)

# Save comparison results
results = {
    "classical": classical.to_dict(),
    "cnn": cnn.to_dict(),
    "dataset": "datasets/synthetic",
    "cnn_model": "models/tile_cnn.pth",
    "note": "CNN trained on synthetic train split, evaluated on all images",
}

os.makedirs("output", exist_ok=True)
with open("output/comparison_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print("\nResults saved to output/comparison_results.json")
