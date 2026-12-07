"""
Generate the v2 synthetic dataset: exact cell geometry, minimum line/background
contrast, and dots that are sometimes drawn in the line colour.

Writes to datasets/synthetic_v2 (a NEW folder; generate_dataset() deletes its
output folder first, so never point it at a dataset you want to keep).

Usage:  python scripts/gen_dataset_v2.py [count] [seed]
"""
import sys, os, time, json
sys.path.insert(0, os.getcwd())
import matplotlib
matplotlib.use("Agg")
from kolam.dataset import generate_dataset, DatasetConfig

count = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
t0 = time.time()
manifest = generate_dataset(DatasetConfig(output_dir="datasets/synthetic_v2", count=count, seed=seed))
print(f"Generated in {time.time() - t0:.0f}s")
print(json.dumps({k: v for k, v in manifest.items()}, indent=2)[:600])
