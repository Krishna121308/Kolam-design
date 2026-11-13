"""Train the tile CNN and report results."""
import sys
import os
sys.path.insert(0, os.getcwd())

from analyzer.tile_classifier import train_cnn

print("=" * 60)
print("PHASE 8: CNN TILE CLASSIFIER TRAINING")
print("=" * 60)
print()

history = train_cnn(
    dataset_dir="datasets/synthetic",
    epochs=20,
    batch_size=32,
    lr=0.001,
    model_save_path="models/tile_cnn.pth",
)

print()
print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

if "error" in history:
    print(f"ERROR: {history['error']}")
else:
    print(f"Train samples: {history['train_samples']}")
    print(f"Val samples:   {history['val_samples']}")
    print(f"Final train accuracy: {history['train_acc'][-1]:.1%}")
    print(f"Final val accuracy:   {history['val_acc'][-1]:.1%}")
    print(f"Best val accuracy:    {max(history['val_acc']):.1%}")

    # Save history
    import json
    os.makedirs("output", exist_ok=True)
    with open("output/cnn_training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("Training history saved to output/cnn_training_history.json")
