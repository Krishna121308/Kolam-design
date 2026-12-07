"""Quick evaluation of improved dot detection on the existing dataset."""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
os.environ["PYTHONIOENCODING"] = "utf-8"

import matplotlib
matplotlib.use("Agg")

from analyzer.evaluate import evaluate_on_dataset

print("=" * 60)
print("  QUICK EVAL: IMPROVED DOT DETECTION")
print("=" * 60)

# Classical with improved detection
print("\n>>> Classical method (improved dot detection)...")
t0 = time.time()
cl = evaluate_on_dataset("datasets/synthetic", method="classical", max_images=50)
t1 = time.time()
print(f"  Time: {t1-t0:.1f}s")
print(cl)

# CNN with improved detection
print("\n>>> CNN method (improved dot detection)...")
t0 = time.time()
cnn = evaluate_on_dataset("datasets/synthetic", method="cnn", max_images=50)
t1 = time.time()
print(f"  Time: {t1-t0:.1f}s")
print(cnn)

print("\n" + "=" * 60)
print(f"  IMPROVEMENT SUMMARY (vs previous 17.0% grid accuracy)")
print(f"  Grid accuracy: Classical={cl.grid_accuracy*100:.1f}%, CNN={cnn.grid_accuracy*100:.1f}%")
print(f"  Tile accuracy: Classical={cl.tile_accuracy*100:.1f}%, CNN={cnn.tile_accuracy*100:.1f}%")
print(f"  Images analyzed: Classical={cl.analyzed_images}/{cl.total_images}, CNN={cnn.analyzed_images}/{cnn.total_images}")
print("=" * 60)
