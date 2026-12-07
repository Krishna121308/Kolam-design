"""
ablation_study.py — Vary training data size and measure CNN accuracy.

This produces a key figure for the research paper: how does CNN accuracy
change as we increase the synthetic training dataset from 50 → 100 → 200 → 500?

Results are saved to output/ablation_results.json and plotted.
"""
import sys, os, json, time, shutil
sys.path.insert(0, os.getcwd())
os.environ["PYTHONIOENCODING"] = "utf-8"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

def run_ablation():
    from kolam.dataset import generate_dataset, DatasetConfig
    from analyzer.tile_classifier import train_cnn
    from analyzer.evaluate import evaluate_on_dataset

    dataset_sizes = [50, 100, 200, 500]
    results = {}

    for size in dataset_sizes:
        print(f"\n{'='*60}")
        print(f"  ABLATION: {size} training images")
        print(f"{'='*60}")

        # Generate dataset of this size
        ablation_dir = f"datasets/ablation_{size}"
        print(f"\n  Generating {size} images...")
        t0 = time.time()
        config = DatasetConfig(
            output_dir=ablation_dir,
            count=size,
            seed=42,
            image_size=256,
        )
        manifest = generate_dataset(config)
        gen_time = time.time() - t0
        print(f"  Generated in {gen_time:.1f}s")

        # Train CNN
        model_path = f"models/ablation_cnn_{size}.pth"
        print(f"\n  Training CNN on {size} images...")
        t0 = time.time()
        history = train_cnn(
            dataset_dir=ablation_dir,
            epochs=20,
            batch_size=32,
            lr=0.001,
            model_save_path=model_path,
        )
        train_time = time.time() - t0

        if "error" in history:
            print(f"  ERROR: {history['error']}")
            continue

        print(f"  Trained in {train_time:.1f}s")
        print(f"  Final train acc: {history['train_acc'][-1]:.1%}")
        print(f"  Final val acc:   {history['val_acc'][-1]:.1%}")

        # Evaluate on the same dataset (val split)
        print(f"\n  Evaluating...")
        t0 = time.time()
        metrics = evaluate_on_dataset(
            dataset_dir=ablation_dir,
            method="cnn",
            cnn_model_path=model_path,
        )
        eval_time = time.time() - t0

        results[str(size)] = {
            "train_samples": history["train_samples"],
            "val_samples": history["val_samples"],
            "final_train_acc": history["train_acc"][-1],
            "final_val_acc": history["val_acc"][-1],
            "best_val_acc": max(history["val_acc"]),
            "tile_accuracy": round(metrics.tile_accuracy * 100, 1),
            "grid_accuracy": round(metrics.grid_accuracy * 100, 1),
            "per_tile": {k: round(v * 100, 1) for k, v in metrics.per_tile_accuracy.items()},
            "images_analyzed": metrics.analyzed_images,
            "gen_time": round(gen_time, 1),
            "train_time": round(train_time, 1),
            "eval_time": round(eval_time, 1),
            "history": {
                "train_acc": history["train_acc"],
                "val_acc": history["val_acc"],
                "train_loss": history["train_loss"],
            },
        }

        # Clean up dataset (keep model)
        shutil.rmtree(ablation_dir, ignore_errors=True)

    # Save results
    os.makedirs("output", exist_ok=True)
    with open("output/ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print summary table
    print(f"\n{'='*60}")
    print(f"  ABLATION RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Size':<8} {'Train Acc':>10} {'Val Acc':>10} {'Tile Acc':>10} {'Grid Acc':>10}")
    print(f"  {'-'*48}")
    for size_str, r in results.items():
        print(f"  {size_str:<8} {r['final_train_acc']:>9.1%} {r['final_val_acc']:>9.1%} "
              f"{r['tile_accuracy']:>9.1f}% {r['grid_accuracy']:>9.1f}%")

    # Plot learning curves
    try:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Plot 1: Val accuracy vs dataset size
        sizes = [int(s) for s in results.keys()]
        val_accs = [results[str(s)]["best_val_acc"] for s in sizes]
        tile_accs = [results[str(s)]["tile_accuracy"] for s in sizes]

        axes[0].plot(sizes, [v * 100 for v in val_accs], 'o-', color='#e94560', linewidth=2, markersize=8, label='Val Accuracy')
        axes[0].plot(sizes, tile_accs, 's-', color='#2a9d8f', linewidth=2, markersize=8, label='Tile Accuracy')
        axes[0].set_xlabel("Training Dataset Size")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_title("Accuracy vs Training Data Size")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xscale('log')

        # Plot 2: Learning curves for each size
        for size_str, r in results.items():
            epochs = list(range(1, len(r["history"]["val_acc"]) + 1))
            axes[1].plot(epochs, [v * 100 for v in r["history"]["val_acc"]],
                        label=f'{size_str} images', linewidth=1.5)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Val Accuracy (%)")
        axes[1].set_title("Validation Accuracy During Training")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("output/ablation_plots.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n  Plots saved to output/ablation_plots.png")
    except Exception as e:
        print(f"\n  Warning: Could not save plots: {e}")

    print(f"  Results saved to output/ablation_results.json")
    return results


if __name__ == "__main__":
    run_ablation()
