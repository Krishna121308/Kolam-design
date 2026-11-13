"""
run_evaluation.py — Run all evaluations and print results.

Usage: python run_evaluation.py
"""

import matplotlib
matplotlib.use("Agg")

import json
import sys
sys.path.insert(0, ".")

from analyzer.evaluate import evaluate_generator, evaluate_on_dataset


def main():
    print("=" * 60)
    print("  KOLAM PROJECT — EVALUATION")
    print("=" * 60)

    # 1. Generator validity
    print("\n[1] Generator Validity Rate")
    print("-" * 50)
    gen_results = evaluate_generator(
        grid_sizes=[3, 4, 5, 6],
        symmetries=["none", "2-fold", "4-fold"],
        trials_per=50,
    )
    print(f"{'Config':<20} {'Valid%':>8} {'AvgLoops':>10}")
    print("-" * 40)
    for key, val in sorted(gen_results.items()):
        print(f"{key:<20} {val['valid_rate']*100:>6.0f}%  {val['avg_loops']:>8.1f}")

    # 2. Analyzer on synthetic dataset
    print("\n[2] Analyzer (Classical CV) on Synthetic Dataset")
    print("-" * 50)
    try:
        metrics = evaluate_on_dataset(
            dataset_dir="datasets/synthetic",
            method="classical",
            max_images=30,
        )
        print(metrics)
    except FileNotFoundError as e:
        print(f"  Skipped: {e}")

    # 3. Save results
    results = {
        "generator": gen_results,
    }
    with open("output/evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to output/evaluation_results.json")


if __name__ == "__main__":
    main()
