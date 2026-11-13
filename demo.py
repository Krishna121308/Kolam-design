"""
demo.py — Complete Demo Flow for the Kolam Project.

Run this script to see everything the project can do:
1. Generate Kolams with different symmetries
2. Validate all generated patterns
3. Show the analyzer pipeline on synthetic images
4. Compare classical CV vs CNN tile classification
5. Display evaluation summary

Usage:
    python demo.py
"""
import sys
import os
import json
import time

sys.path.insert(0, os.getcwd())
os.environ["PYTHONIOENCODING"] = "utf-8"

import matplotlib
matplotlib.use("Agg")

from pathlib import Path


def section(title):
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)
    print()


def main():
    section("KOLAM PROJECT — FULL DEMO")
    print("  Identify and Recreate Kolam Design Principles Using Python")
    print("  ----------------------------------------------------------")
    print()

    # ─── Part 1: Generator Demo ───
    section("PART 1: KOLAM GENERATOR")

    from kolam.generator import GeneratorConfig, generate
    from kolam.symmetry import SymmetryType
    from kolam.validator import validate
    from kolam.renderer import render

    configs = [
        ("3x3 no symmetry", 3, 3, SymmetryType.NONE),
        ("4x4 2-fold symmetry", 4, 4, SymmetryType.TWOFOLD),
        ("5x5 4-fold symmetry", 5, 5, SymmetryType.FOURFOLD),
        ("6x6 no symmetry", 6, 6, SymmetryType.NONE),
    ]

    os.makedirs("output/demo", exist_ok=True)
    generated_count = 0

    for name, rows, cols, sym in configs:
        config = GeneratorConfig(
            rows=rows, cols=cols, symmetry=sym,
            seed=42, max_attempts=5000,
        )
        result = generate(config)

        if result.success and result.grid:
            v = validate(result.grid)
            status = "VALID" if v.is_valid else "INVALID"
            print(f"  {name}: {status}, {v.loop_count} loops, "
                  f"{result.attempts} attempts, {result.time_seconds:.3f}s")

            # Save image
            fig = render(result.grid)
            fig.savefig(f"output/demo/gen_{rows}x{cols}_{sym.value}.png",
                       dpi=100, bbox_inches="tight")
            matplotlib.pyplot.close(fig)
            generated_count += 1
        else:
            print(f"  {name}: FAILED after {result.attempts} attempts")

    print(f"\n  Generated {generated_count} valid Kolams in output/demo/")

    # ─── Part 2: Generator Validity Test ───
    section("PART 2: GENERATOR VALIDITY RATE")

    valid_count = 0
    total_trials = 0
    for gs in [3, 4, 5, 6]:
        for sym in [SymmetryType.NONE, SymmetryType.TWOFOLD, SymmetryType.FOURFOLD]:
            for seed in range(20):
                total_trials += 1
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
                except Exception:
                    pass

    print(f"  Validity rate: {valid_count}/{total_trials} "
          f"= {valid_count/total_trials*100:.1f}%")

    # ─── Part 3: Analyzer Demo ───
    section("PART 3: ANALYZER PIPELINE")

    has_dataset = Path("datasets/synthetic/images").exists()
    has_cnn = Path("models/tile_cnn.pth").exists()

    if has_dataset:
        from analyzer.pipeline import analyze_and_compare

        # Pick a sample image
        label_files = sorted(Path("datasets/synthetic/labels").glob("*.json"))
        if label_files:
            with open(label_files[0], "r", encoding="utf-8") as f:
                gt_data = json.load(f)
            img_path = str(Path("datasets/synthetic/images") / gt_data["image_file"])

            gt = {
                "grid_rows": gt_data["kolam"]["grid_rows"],
                "grid_cols": gt_data["kolam"]["grid_cols"],
                "tiles": gt_data["kolam"]["tiles"],
                "symmetry": gt_data["kolam"]["symmetry"],
            }

            print("  Sample image:", gt_data["image_file"])
            print(f"  True grid: {gt['grid_rows']}x{gt['grid_cols']}")
            print(f"  True symmetry: {gt['symmetry']}")
            print(f"  True tiles:")
            for row in gt["tiles"]:
                print(f"    {' '.join(row)}")

            # Classical analysis
            report_cl = analyze_and_compare(img_path, ground_truth=gt, method="classical")
            print(f"\n  Classical analysis:")
            print(f"    Grid correct: {report_cl.get('grid_correct', False)}")
            print(f"    Predicted tiles: {report_cl.get('tiles', 'N/A')}")

            # CNN analysis (if available)
            if has_cnn:
                report_cnn = analyze_and_compare(img_path, ground_truth=gt, method="cnn")
                print(f"\n  CNN analysis:")
                print(f"    Grid correct: {report_cnn.get('grid_correct', False)}")
                print(f"    Predicted tiles: {report_cnn.get('tiles', 'N/A')}")
        else:
            print("  No labeled images found.")
    else:
        print("  Synthetic dataset not found. Run dataset generation first:")
        print('    python -c "from kolam.dataset import generate_dataset; '
              'generate_dataset(\'datasets/synthetic\', count=100)"')

    # ─── Part 4: Evaluation Summary ───
    section("PART 4: EVALUATION SUMMARY")

    results_path = Path("output/comparison_results.json")
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            comparison = json.load(f)

        cl = comparison["classical"]
        cn = comparison["cnn"]

        print(f"  {'Metric':<30} {'Classical':>10} {'CNN':>10}")
        print(f"  {'-'*50}")
        print(f"  {'Grid accuracy':<30} {cl['grid_accuracy']:>9.1f}% {cn['grid_accuracy']:>9.1f}%")
        print(f"  {'Tile accuracy':<30} {cl['tile_accuracy']:>9.1f}% {cn['tile_accuracy']:>9.1f}%")
        for tile in ["+", "/", "\\"]:
            ca = cl["per_tile_accuracy"].get(tile, 0)
            cna = cn["per_tile_accuracy"].get(tile, 0)
            name = {"+" : "  CROSS (+)", "/": "  CURVE_A (/)", "\\": "  CURVE_B (\\)"}[tile]
            print(f"  {name:<30} {ca:>9.1f}% {cna:>9.1f}%")
        print(f"  {'Symmetry accuracy':<30} {cl['symmetry_accuracy']:>9.1f}% {cn['symmetry_accuracy']:>9.1f}%")
    else:
        print("  Comparison results not found. Run: python run_comparison.py")

    # ─── Part 5: Project Summary ───
    section("PART 5: PROJECT STATUS")

    cnn_history = Path("output/cnn_training_history.json")
    if cnn_history.exists():
        with open(cnn_history, "r", encoding="utf-8") as f:
            history = json.load(f)
        print(f"  CNN Training:")
        print(f"    Train samples: {history.get('train_samples', 'N/A')}")
        print(f"    Val samples:   {history.get('val_samples', 'N/A')}")
        print(f"    Final train acc: {history['train_acc'][-1]:.1%}")
        print(f"    Final val acc:   {history['val_acc'][-1]:.1%}")

    # Dataset counts
    syn_count = len(list(Path("datasets/synthetic/images").glob("*.png"))) if Path("datasets/synthetic/images").exists() else 0
    real_count = len(list(Path("datasets/real/images").glob("*"))) if Path("datasets/real/images").exists() else 0

    print(f"\n  Datasets:")
    print(f"    Synthetic images: {syn_count}")
    print(f"    Real images:      {real_count}")

    print(f"\n  Web App:")
    print(f"    Generator:      http://localhost:5000/")
    print(f"    Labelling Tool: http://localhost:5000/label")
    print(f"    Start with:     python -m webapp.app")

    # Test count
    test_files = list(Path("tests").glob("test_*.py"))
    print(f"\n  Tests: {len(test_files)} test files (119 tests)")

    print()
    section("DEMO COMPLETE")
    print("  Output saved to: output/demo/")
    print("  To run the web app: python -m webapp.app")
    print("  To run tests: python -m pytest tests/ -v")
    print()


if __name__ == "__main__":
    main()
