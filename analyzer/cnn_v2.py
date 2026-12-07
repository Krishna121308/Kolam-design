"""
cnn_v2.py -- Tile CNN trained on rectified, polarity-normalised cell crops.

What changed compared with train_cnn() in tile_classifier.py:
  * Crops come from the exact 4-corner labels and the SAME rectify_cell()
    used at analysis time (no train/test crop mismatch).
  * Input is the polarity-invariant "ink map" (cell_features.normalize_cell),
    so the network does not have to learn light-vs-dark lines.
  * Label-preserving augmentation taken from the Kolam symmetry itself:
    flipping or rotating a cell by 90 degrees swaps CURVE_A and CURVE_B and
    leaves CROSS unchanged. Corner jitter simulates small dot-detection errors.
  * Training uses the "train" split only. The model is NOT chosen by its
    validation score: it is the final epoch, so the reported validation
    accuracy is not selected on the data it is reported on.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

from analyzer.cell_features import normalize_cell
from analyzer.lattice_fit import rectify_cell
from analyzer.tile_classifier import build_cnn_model, _TILE_TO_LABEL, _LABEL_TO_TILE
from kolam.models import TileType

# label ids: 0 = CROSS, 1 = CURVE_A, 2 = CURVE_B
_SWAP_AB = {0: 0, 1: 2, 2: 1}
DEFAULT_MODEL = "models/tile_cnn_v2.pth"


def load_cell_records(dataset_dir: str, split: str | None = None):
    """Return [(BGR image, corners(4,2), label_id, image_name)] for a split."""
    out = []
    for lf in sorted((Path(dataset_dir) / "labels").glob("*.json")):
        d = json.loads(lf.read_text(encoding="utf-8"))
        if split is not None and d.get("split", "train") != split:
            continue
        img = cv2.imread(str(Path(dataset_dir) / "images" / d["image_file"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        for c in d["per_cell_labels"]:
            if "corners" not in c:
                raise ValueError(
                    f"{lf.name} has no 'corners'. Run: python scripts/relabel_bboxes.py {dataset_dir}")
            out.append((img, np.array(c["corners"], dtype=np.float32),
                        _TILE_TO_LABEL[TileType(c["tile"])], d["image_file"]))
    return out


def _photometric(crop64: np.ndarray, rng: random.Random) -> np.ndarray:
    """Random noise / blur / low-contrast applied to a 64x64 BGR crop (train only)."""
    c = crop64.astype(np.float32)
    f = rng.uniform(0.25, 1.0)                                  # contrast toward background
    bg = np.median(c.reshape(-1, c.shape[-1]), axis=0) if c.ndim == 3 else np.median(c)
    c = bg + f * (c - bg)
    s_blur = rng.uniform(0.0, 2.5)
    if s_blur > 0.3:
        c = cv2.GaussianBlur(c, (0, 0), s_blur)
    sig = rng.uniform(0.0, 110.0)                               # at 64 px; halves after 2x downsampling
    c = c + np.random.default_rng(rng.randint(0, 2**31)).normal(0, sig, c.shape)
    return np.clip(c, 0, 255).astype(np.uint8)


def _crops(records, jitter: float = 0.0, rng: random.Random | None = None, photometric: bool = False):
    X, y = [], []
    for img, quad, lab, _ in records:
        q = quad.copy()
        if jitter > 0 and rng is not None:
            side = float(np.linalg.norm(q[1] - q[0]))
            q = q + np.array([[rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)]
                              for _ in range(4)], dtype=np.float32) * side
        if photometric and rng is not None:
            big = _photometric(rectify_cell(img, q, 64), rng)
            crop = cv2.resize(big, (32, 32), interpolation=cv2.INTER_AREA)
        else:
            crop = rectify_cell(img, q)
        X.append(normalize_cell(crop))
        y.append(lab)
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64)


def train_cnn_v2(
    dataset_dir: str = "datasets/synthetic",
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    jitter_copies: int = 3,
    jitter: float = 0.04,
    seed: int = 0,
    model_save_path: str = DEFAULT_MODEL,
) -> dict:
    import torch
    import torch.nn as nn

    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_rec = load_cell_records(dataset_dir, "train")
    val_rec = load_cell_records(dataset_dir, "val")
    if not train_rec:
        return {"error": "no training cells found"}

    Xs, ys = [], []
    X0, y0 = _crops(train_rec)
    Xs.append(X0); ys.append(y0)
    for _ in range(jitter_copies):
        Xj, yj = _crops(train_rec, jitter=jitter, rng=rng, photometric=True)
        Xs.append(Xj); ys.append(yj)
    X_train = np.concatenate(Xs); y_train = np.concatenate(ys)
    X_val, y_val = _crops(val_rec) if val_rec else (None, None)

    swap = torch.tensor([_SWAP_AB[i] for i in range(3)])
    Xt = torch.from_numpy(X_train).unsqueeze(1)
    yt = torch.from_numpy(y_train)
    Xv = torch.from_numpy(X_val).unsqueeze(1) if X_val is not None else None
    yv = torch.from_numpy(y_val) if y_val is not None else None

    model = build_cnn_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "train_acc": [], "val_acc": []}

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot_loss = correct = n = 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xt[idx].clone(), yt[idx].clone()
            # symmetry augmentation (label-preserving, A<->B swap on odd transforms),
            # applied to the whole batch with masks instead of a Python loop
            t = torch.randint(0, 4, (len(xb),))            # 0 none, 1 hflip, 2 vflip, 3 rot90
            xb = torch.where((t == 1).view(-1, 1, 1, 1), torch.flip(xb, dims=[3]), xb)
            xb = torch.where((t == 2).view(-1, 1, 1, 1), torch.flip(xb, dims=[2]), xb)
            xb = torch.where((t == 3).view(-1, 1, 1, 1), torch.rot90(xb, 1, dims=[2, 3]), xb)
            yb = torch.where(t > 0, swap[yb], yb)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(xb)
            correct += out.argmax(1).eq(yb).sum().item()
            n += len(xb)
        sched.step()
        va = 0.0
        if Xv is not None:
            model.eval()
            with torch.no_grad():
                va = model(Xv).argmax(1).eq(yv).float().mean().item()
        hist["train_loss"].append(round(tot_loss / n, 4))
        hist["train_acc"].append(round(correct / n, 4))
        hist["val_acc"].append(round(va, 4))
        print(f"  epoch {ep + 1:02d}/{epochs}  loss={tot_loss / n:.4f}  "
              f"train_acc={correct / n:.3f}  val_acc={va:.3f}")

    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_save_path)
    hist.update(train_samples=int(len(Xt)), train_cells_unique=len(train_rec),
                val_samples=len(val_rec), seed=seed, epochs=epochs,
                note="final-epoch model; val split never used for model selection")
    return hist


_MODEL_CACHE: dict = {}


def load_model(path: str = DEFAULT_MODEL):
    import torch
    if path not in _MODEL_CACHE:
        m = build_cnn_model()
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        m.eval()
        _MODEL_CACHE[path] = m
    return _MODEL_CACHE[path]


def classify_cells_cnn_v2(cells, model_path: str = DEFAULT_MODEL):
    """Classify a 2-D list of gray cell crops. Returns (tiles, confidences)."""
    import torch
    model = load_model(model_path)
    flat = [c for row in cells for c in row]
    if not flat:
        return [], []
    X = torch.from_numpy(np.stack([normalize_cell(c) for c in flat])).unsqueeze(1)
    with torch.no_grad():
        p = torch.softmax(model(X), dim=1)
    conf, pred = p.max(1)
    tiles, confs, k = [], [], 0
    for row in cells:
        tr, cr = [], []
        for _ in row:
            tr.append(_LABEL_TO_TILE[int(pred[k])]); cr.append(float(conf[k])); k += 1
        tiles.append(tr); confs.append(cr)
    return tiles, confs
