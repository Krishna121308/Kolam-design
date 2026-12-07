"""Retrain CNN on 500-image dataset with 30 epochs."""
import sys, os, json
sys.path.insert(0, os.getcwd())
os.environ["PYTHONIOENCODING"] = "utf-8"

from analyzer.tile_classifier import train_cnn

print("=" * 60)
print("  RETRAINING CNN ON 500-IMAGE DATASET")
print("=" * 60)

history = train_cnn(
    dataset_dir="datasets/synthetic",
    epochs=30,
    batch_size=32,
    lr=0.001,
    model_save_path="models/tile_cnn.pth",
)

print()
if "error" in history:
    print(f"ERROR: {history['error']}")
else:
    print(f"Train samples: {history['train_samples']}")
    print(f"Val samples:   {history['val_samples']}")
    print(f"Final train accuracy: {history['train_acc'][-1]:.1%}")
    print(f"Final val accuracy:   {history['val_acc'][-1]:.1%}")
    print(f"Best val accuracy:    {max(history['val_acc']):.1%}")

    os.makedirs("output", exist_ok=True)
    with open("output/cnn_training_history_500.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("Saved to output/cnn_training_history_500.json")
