"""
evaluate_v2.py -- Honest evaluation of the Kolam analyzer.

Differences from evaluate.py (kept for reference):
  * Only the requested split is evaluated (default "val"). The old runner looped
    over EVERY label file, so training images were mixed into reported accuracy.
  * Two modes that separate the error sources:
      - oracle : crops come from the ground-truth cell corners -> pure
                 tile-classification accuracy
      - e2e    : detect dots -> fit lattice -> crop -> classify -> rebuild.
                 A wrongly detected grid counts ALL of its cells as wrong
                 (the old code skipped such images, which inflated accuracy).
  * Symmetry is compared with the symmetry the ground-truth TILES actually have
    (detect_symmetry on the true grid), not with the generation constraint,
    which differs from the real symmetry in ~20% of images
    (e.g. most "4-fold" images are really 8-fold).
  * Majority-class baseline, per-class recall, confusion matrix and a 95%
    bootstrap confidence interval (resampling images) are reported.
  * Per-image results are cached in a JSONL file, so a long run can be resumed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from kolam.models import KolamGrid
from kolam.symmetry import detect_symmetry
from analyzer.lattice_fit import rectify_cell
from analyzer.pipeline import locate_cells, classify_cells, METHODS

SYMS = ["+", "/", "\\"]


def _true_symmetry(k: dict) -> str:
    g = KolamGrid.from_symbols(k["grid_rows"], k["grid_cols"], k["tiles"])
    return detect_symmetry(g).value


def _pred_symmetry(rows: int, cols: int, tiles: list[list[str]]) -> str:
    try:
        return detect_symmetry(KolamGrid.from_symbols(rows, cols, tiles)).value
    except Exception:
        return "?"


def _labels(dataset_dir: str, split: str):
    for lf in sorted((Path(dataset_dir) / "labels").glob("*.json")):
        d = json.loads(lf.read_text(encoding="utf-8"))
        if d.get("split", "train") == split:
            yield d


# ---------------------------------------------------------------- oracle mode
def run_oracle(dataset_dir: str, split: str = "val", methods=METHODS) -> list[dict]:
    recs = []
    for d in _labels(dataset_dir, split):
        img = cv2.imread(str(Path(dataset_dir) / "images" / d["image_file"]), cv2.IMREAD_COLOR)
        k = d["kolam"]
        tr, tc = k["grid_rows"] - 1, k["grid_cols"] - 1
        cells = [[None] * tc for _ in range(tr)]
        for c in d["per_cell_labels"]:
            r, cc = c["cell"]
            cells[r][cc] = rectify_cell(img, np.array(c["corners"]), 32)
        rec = {"image": d["image_file"], "gt": k["tiles"], "gt_sym": _true_symmetry(k),
               "bg": d["image_properties"]["background"], "line": d["image_properties"]["line_color"],
               "pred": {}}
        for m in methods:
            tiles, _ = classify_cells(cells, m)
            rec["pred"][m] = [[t.value for t in row] for row in tiles]
        recs.append(rec)
    return recs


# ------------------------------------------------------------------- e2e mode
def run_e2e(dataset_dir: str, split: str, cache_path: str, methods=METHODS,
            time_budget_s: float = 240.0) -> tuple[int, int]:
    """Process images not yet in the cache until the time budget is used.

    Returns (done, total). Call repeatedly until done == total.
    """
    cache = Path(cache_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    done_set = set()
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_set.add(json.loads(line)["image"])
    todo = [d for d in _labels(dataset_dir, split) if d["image_file"] not in done_set]
    total = len(done_set) + len(todo)
    t0 = time.time()
    with cache.open("a", encoding="utf-8") as fh:
        for d in todo:
            if time.time() - t0 > time_budget_s:
                break
            k = d["kolam"]
            rec = {"image": d["image_file"], "gt": k["tiles"], "gt_sym": _true_symmetry(k),
                   "gt_rows": k["grid_rows"], "gt_cols": k["grid_cols"],
                   "bg": d["image_properties"]["background"], "line": d["image_properties"]["line_color"],
                   "dot": d["image_properties"].get("dot_color"),
                   "rotated": any(a["type"] == "rotation" for a in d.get("augmentations", [])),
                   "det_rows": 0, "det_cols": 0, "pred": {}, "pred_sym": {}}
            try:
                prep, dots, fit, cells = locate_cells(str(Path(dataset_dir) / "images" / d["image_file"]))
                rec["det_rows"], rec["det_cols"] = dots.grid_rows, dots.grid_cols
                rec["lattice_fit"] = fit is not None
                if cells is not None and (dots.grid_rows, dots.grid_cols) == (k["grid_rows"], k["grid_cols"]):
                    for m in methods:
                        tiles, _ = classify_cells(cells, m)
                        sym_tiles = [[t.value for t in row] for row in tiles]
                        rec["pred"][m] = sym_tiles
                        rec["pred_sym"][m] = _pred_symmetry(dots.grid_rows, dots.grid_cols, sym_tiles)
            except Exception as e:                      # keep going, record the failure
                rec["error"] = repr(e)[:120]
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    n_done = sum(1 for _ in cache.read_text(encoding="utf-8").splitlines() if _.strip())
    return n_done, total


def load_cache(cache_path: str) -> list[dict]:
    return [json.loads(l) for l in Path(cache_path).read_text(encoding="utf-8").splitlines() if l.strip()]


# --------------------------------------------------------------------- scoring
def _bootstrap_ci(correct: np.ndarray, total: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """95% CI of sum(correct)/sum(total), resampling IMAGES (cells within an image
    are correlated, so resampling cells would give an interval that is too narrow)."""
    rng = np.random.default_rng(seed)
    n = len(correct)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(correct[idx].sum() / max(total[idx].sum(), 1))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def score(recs: list[dict], method: str, e2e: bool) -> dict:
    corr, tot = [], []
    conf = np.zeros((3, 3), int)
    grid_ok = sym_ok = exact = 0
    cond_corr = cond_tot = 0
    class_counts = np.zeros(3, int)
    for r in recs:
        gt = r["gt"]
        n_cells = sum(len(row) for row in gt)
        pred = r["pred"].get(method)
        for row in gt:
            for t in row:
                class_counts[SYMS.index(t)] += 1
        if pred is None:                        # grid not found / wrong size
            corr.append(0); tot.append(n_cells)
            continue
        grid_ok += 1
        c = 0
        for gr, pr in zip(gt, pred):
            for g, p in zip(gr, pr):
                conf[SYMS.index(g), SYMS.index(p)] += 1
                c += (g == p)
        corr.append(c); tot.append(n_cells)
        cond_corr += c; cond_tot += n_cells
        exact += (c == n_cells)
        sym_ok += ((r.get("pred_sym", {}).get(method) or _pred_symmetry(len(gt) + 1, len(gt[0]) + 1, pred)) == r["gt_sym"])
    corr, tot = np.array(corr), np.array(tot)
    lo, hi = _bootstrap_ci(corr, tot)
    n = len(recs)
    per_class = {s: (conf[i, i] / conf[i].sum() if conf[i].sum() else float("nan")) for i, s in enumerate(SYMS)}
    return {
        "images": n,
        "tile_acc": float(corr.sum() / tot.sum()), "tile_acc_ci95": (lo, hi),
        "tile_acc_given_grid": float(cond_corr / cond_tot) if cond_tot else float("nan"),
        "grid_acc": grid_ok / n if e2e else 1.0,
        "exact_kolam_rate": exact / n,
        "symmetry_acc": sym_ok / n,
        "per_class_recall": per_class,
        "confusion_rows_true_cols_pred": conf.tolist(),
        "majority_baseline": float(class_counts.max() / class_counts.sum()),
    }


def format_table(results: dict[str, dict], title: str) -> str:
    lines = [title, "-" * len(title),
             f"{'method':<11}{'tile acc':>9}{'95% CI':>17}{'| given grid':>13}{'grid':>7}{'exact':>7}{'sym':>7}"]
    for m, s in results.items():
        ci = f"[{s['tile_acc_ci95'][0]*100:.1f}, {s['tile_acc_ci95'][1]*100:.1f}]"
        lines.append(f"{m:<11}{s['tile_acc']*100:>8.1f}%{ci:>17}{s['tile_acc_given_grid']*100:>12.1f}%"
                     f"{s['grid_acc']*100:>6.1f}%{s['exact_kolam_rate']*100:>6.1f}%{s['symmetry_acc']*100:>6.1f}%")
    any_s = next(iter(results.values()))
    lines.append(f"(majority-class baseline: {any_s['majority_baseline']*100:.1f}%, images: {any_s['images']})")
    return "\n".join(lines)
