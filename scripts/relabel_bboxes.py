"""
relabel_bboxes.py -- Fix the per-cell boxes of an existing synthetic dataset.

The original generator assumed a fixed 0.5*spacing margin around the dots, but
render() calls tight_layout(), so the real margin is different. Every stored
cell box was ~8% too large and ~7 px off, which meant the CNN was trained on
different crops from the ones the analyzer sees at test time.

This script recomputes the boxes (and adds exact 4-corner quads that follow the
rotation augmentation) WITHOUT regenerating the images, so the train/val split
and the images stay identical.

Usage:  python scripts/relabel_bboxes.py [dataset_dir]
"""
import sys, os, json, shutil
from pathlib import Path
sys.path.insert(0, os.getcwd())

import matplotlib
matplotlib.use("Agg")

from kolam.models import KolamGrid
from kolam.dataset import _render_to_pil, _compute_cell_bboxes


def main(dataset_dir="datasets/synthetic"):
    labels_dir = Path(dataset_dir) / "labels"
    backup = Path(dataset_dir) / "labels_backup_v1"
    if not backup.exists():
        shutil.copytree(labels_dir, backup)
        print(f"Backed up original labels to {backup}")

    geom_cache = {}
    n = 0
    for lf in sorted(labels_dir.glob("*.json")):
        d = json.loads(lf.read_text(encoding="utf-8"))
        k = d["kolam"]
        size = d["image_properties"]["width"]
        key = (k["grid_rows"], k["grid_cols"], size)
        grid = KolamGrid.from_symbols(k["grid_rows"], k["grid_cols"], k["tiles"], spacing=60.0)
        if key not in geom_cache:
            _, geom_cache[key] = _render_to_pil(grid, size, "#ffffff", "#000000", 2.0)
        rot = next((a["angle"] for a in d.get("augmentations", []) if a["type"] == "rotation"), 0.0)
        d["per_cell_labels"] = _compute_cell_bboxes(grid, size, geom_cache[key], rot)
        d["label_version"] = 2
        lf.write_text(json.dumps(d, indent=2), encoding="utf-8")
        n += 1
    print(f"Relabelled {n} files. Geometry per grid size:")
    for key, g in sorted(geom_cache.items()):
        print(f"  {key[0]}x{key[1]}: origin=({g['origin'][0]:.1f},{g['origin'][1]:.1f}) spacing={g['spacing']:.2f}")


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
