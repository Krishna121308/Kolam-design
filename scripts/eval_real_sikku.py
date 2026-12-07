"""
Score the diamond analyzer against hand-corrected labels of REAL photos.

Workflow: in the labelling tool (/label) upload a photo, click "Auto-fit diamond grid",
click the cells that are wrong, "Save diamond labels" -> datasets/real/labels/<image>_sikku.json.
Then run:  python scripts/eval_real_sikku.py

For every labelled image the analyzer is run again; predicted cells are matched to labelled cells
by centre position (they come from the same fit, so this is robust to the cell indexing).
Reported: per-cell accuracy, ring-vs-cross confusion, and two baselines that need no image at all
(all cells "ring", and the majority label). A real result must beat these.

CAUTION: the labels start from the analyzer's own guesses, so an annotator who accepts them without
checking will inflate the score. The number is only meaningful if every cell was actually inspected.
"""
import sys, os, json
from pathlib import Path
sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib; matplotlib.use("Agg")
from analyzer.sikku import analyze_sikku

def centre(q): return np.mean(np.asarray(q, float), axis=0)

def evaluate(images_dir="datasets/real/images", labels_dir="datasets/real/labels", classifier="ncc"):
    rows, tot = [], dict(n=0, ok=0, ring_true=0, cross_true=0, conf=np.zeros((2, 2), int))
    for lf in sorted(Path(labels_dir).glob("*_sikku.json")):
        lab = json.loads(lf.read_text(encoding="utf-8"))
        res = analyze_sikku(str(Path(images_dir) / lab["image_file"]), classifier=classifier)
        if not res.success:
            rows.append((lab["image_file"], None, 0, res.reason)); continue
        pred = [(centre(q) / res.scale, res.tiles[i][j]) for (i, j, q) in res.cell_quads]
        pc = np.array([p[0] for p in pred])
        n = ok = 0; conf = np.zeros((2, 2), int)
        for c in lab["cells"]:
            k = int(np.argmin(np.linalg.norm(pc - centre(c["quad"]), axis=1)))
            if np.linalg.norm(pc[k] - centre(c["quad"])) > 0.35 * np.linalg.norm(np.asarray(c["quad"][0]) - np.asarray(c["quad"][1])):
                continue                                    # no predicted cell there
            truth = 0 if c["label"] == "hug" else 1         # 0 ring, 1 cross
            guess = 1 if pred[k][1] == "+" else 0
            conf[truth, guess] += 1; n += 1; ok += truth == guess
        rows.append((lab["image_file"], ok / n if n else None, n, ""))
        tot["n"] += n; tot["ok"] += ok; tot["conf"] += conf
    return rows, tot

if __name__ == "__main__":
    rows, tot = evaluate()
    if not rows: print("No *_sikku.json labels found in datasets/real/labels. Label some images first."); sys.exit(0)
    for name, acc, n, why in rows:
        print(f"{name:28s} " + (f"cell accuracy {acc:.1%} over {n} cells" if acc is not None else f"analysis refused: {why}"))
    if tot["n"]:
        c = tot["conf"]; ring, cross = c[0].sum(), c[1].sum()
        print(f"\nOVERALL  {tot['ok']}/{tot['n']} = {tot['ok']/tot['n']:.1%}")
        print(f"baseline 'all ring'  : {ring/tot['n']:.1%}     baseline 'majority label': {max(ring, cross)/tot['n']:.1%}")
        print(f"confusion (rows = truth ring/cross, cols = predicted ring/cross): {c.tolist()}")
