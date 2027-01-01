"""Comparative evaluation of the square-grid tile classifiers (end to end).

Methods: the gradient baseline ("classical"), template matching, CNN v1, CNN v2.
Protocol: analyzer/evaluate_v2.py -- ONE split only (default "val"); a wrongly
detected grid counts all of its cells as wrong; symmetry is compared with the
true symmetry of the ground-truth tiles.

Usage:  python run_comparison.py [--dataset datasets/synthetic_v2] [--split val]

This says nothing about real photos, and nothing about the diamond analyzer
(scripts/sikku_eval.py and scripts/eval_real_sikku.py cover that).
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.getcwd())

import matplotlib
matplotlib.use("Agg")

import cv2
import numpy

from analyzer import evaluate_v2 as ev
from analyzer.pipeline import METHODS, CNN_V2_MODEL

CNN_V1_MODEL = "models/tile_cnn.pth"
DEFAULT_DATASET = "datasets/synthetic_v2"


def _sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--split", default="val")
    ap.add_argument("--output", default="output/comparison_results.json")
    args = ap.parse_args()

    labels = sorted((Path(args.dataset) / "labels").glob("*.json"))
    in_split = [p for p in labels
                if json.loads(p.read_text(encoding="utf-8")).get("split", "train") == args.split]
    if not in_split:
        sys.exit(f"No '{args.split}' labels in {args.dataset}.\n"
                 f"Create the dataset first:  python scripts/gen_dataset_v2.py 1500 7")

    print(f"Evaluating {len(in_split)} '{args.split}' images of {args.dataset} (of {len(labels)} total)")
    with tempfile.TemporaryDirectory() as tmp:          # fresh cache, never stale results
        cache = str(Path(tmp) / "e2e.jsonl")
        done, total = ev.run_e2e(args.dataset, args.split, cache, time_budget_s=float("inf"))
        records = ev.load_cache(cache)
    scores = {m: ev.score(records, m, e2e=True) for m in METHODS}
    print(ev.format_table(scores, f"END-TO-END - {args.dataset} [{args.split}]"))

    results = {
        m: {
            "grid_accuracy": round(s["grid_acc"] * 100, 1),
            "tile_accuracy": round(s["tile_acc"] * 100, 1),
            "tile_accuracy_ci95": [round(v * 100, 1) for v in s["tile_acc_ci95"]],
            "per_tile_accuracy_when_grid_found": {
                k: round(v * 100, 1) for k, v in s["per_class_recall"].items()},
            "exact_kolam_rate": round(s["exact_kolam_rate"] * 100, 1),
            "symmetry_accuracy": round(s["symmetry_acc"] * 100, 1),
        }
        for m, s in scores.items()
    }
    results.update({
        "dataset": args.dataset,
        "split": args.split,
        "images_evaluated": done,
        "images_in_dataset": len(labels),
        "labels_sha256": _sha(in_split),
        "models": {"cnn": CNN_V1_MODEL, "cnn_v2": CNN_V2_MODEL},
        "model_sha256": {"cnn": _sha([CNN_V1_MODEL]), "cnn_v2": _sha([CNN_V2_MODEL])},
        "environment": {"python": platform.python_version(), "numpy": numpy.__version__,
                        "opencv": cv2.__version__, "matplotlib": matplotlib.__version__},
        "command": f"python run_comparison.py --dataset {args.dataset} --split {args.split}",
        "note": f"End-to-end results on the '{args.split}' split only, on synthetic images; "
                "not a measure of accuracy on real photos.",
    })
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
