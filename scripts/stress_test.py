"""Accuracy-vs-severity curves (oracle grid, so only tile classification is stressed).
Usage: python scripts/stress_test.py [dataset] [split] [max_images]"""
import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyzer.stress import degrade, LEVELS
from analyzer.lattice_fit import rectify_cell
from analyzer.pipeline import classify_cells
from analyzer.evaluate_v2 import _labels

ds = sys.argv[1] if len(sys.argv) > 1 else "datasets/synthetic_v2"
split = sys.argv[2] if len(sys.argv) > 2 else "val"
maxn = int(sys.argv[3]) if len(sys.argv) > 3 else 120
METHODS = ["template", "cnn", "cnn_v2"]

items = []
for d in _labels(ds, split):
    img = cv2.imread(f"{ds}/images/{d['image_file']}", cv2.IMREAD_COLOR)
    items.append((d, img))
rng = np.random.default_rng(0)
sel = rng.permutation(len(items))[:maxn]
items = [items[i] for i in sel]
print(f"{len(items)} images, {sum(len(d['per_cell_labels']) for d,_ in items)} cells")

res = {}
for kind, levels in LEVELS.items():
    res[kind] = {}
    for lv in levels:
        corr = {m: 0 for m in METHODS}; tot = 0
        for j, (d, img) in enumerate(items):
            dg = degrade(img, kind, lv, seed=j)
            k = d["kolam"]; tr, tc = k["grid_rows"] - 1, k["grid_cols"] - 1
            cells = [[None] * tc for _ in range(tr)]
            for c in d["per_cell_labels"]:
                r, cc = c["cell"]; cells[r][cc] = rectify_cell(dg, np.array(c["corners"]), 32)
            for m in METHODS:
                tiles, _ = classify_cells(cells, m)
                corr[m] += sum(t.value == g for tr_, gr in zip(tiles, k["tiles"]) for t, g in zip(tr_, gr))
            tot += tr * tc
        res[kind][str(lv)] = {m: corr[m] / tot for m in METHODS}
        print(f"{kind:9s} {str(lv):>5s}  " + "  ".join(f"{m}={corr[m]/tot*100:5.1f}%" for m in METHODS))

os.makedirs("output", exist_ok=True)
json.dump(res, open("output/stress_results.json", "w"), indent=2)
fig, axes = plt.subplots(1, len(LEVELS), figsize=(4 * len(LEVELS), 3.4), sharey=True)
for ax, (kind, levels) in zip(axes, LEVELS.items()):
    for m, st in zip(METHODS, ["o-", "s--", "^-"]):
        ax.plot(range(len(levels)), [res[kind][str(l)][m] * 100 for l in levels], st, label=m)
    ax.set_xticks(range(len(levels))); ax.set_xticklabels([str(l) for l in levels], fontsize=8)
    ax.set_title(kind); ax.set_ylim(30, 101); ax.grid(alpha=.3)
axes[0].set_ylabel("tile accuracy (%)"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("output/stress_curves.png", dpi=130)
print("saved output/stress_curves.png")
