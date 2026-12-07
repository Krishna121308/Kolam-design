"""Generate 500 synthetic images."""
import sys, os
sys.path.insert(0, os.getcwd())
os.environ["PYTHONIOENCODING"] = "utf-8"

import matplotlib
matplotlib.use("Agg")

from kolam.dataset import generate_dataset, DatasetConfig

print("Generating 500 synthetic images...")
config = DatasetConfig(
    output_dir="datasets/synthetic",
    count=500,
    seed=42,
    image_size=256,
)
manifest = generate_dataset(config)
print(f"\nDone! {manifest['total_images']} images generated.")
print(f"Train: {manifest['train_count']}, Val: {manifest['val_count']}")
print(f"Tile counts: {manifest['tile_counts']}")
