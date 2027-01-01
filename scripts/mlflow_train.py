"""Train or evaluate the tile CNNs and record every run in MLflow.

    python scripts/mlflow_train.py --existing                 # record the two models in models/
    python scripts/mlflow_train.py --model v2 --epochs 8      # train a new model and record it
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

New models are saved to output/mlflow_models/, never over models/*.pth.
Metrics are measured on the "val" split using the TRUE cell positions from the labels,
so they judge the classifier only, not grid detection.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch

from analyzer import cnn_v2, tile_classifier as v1

EXPERIMENT = "kolam-tile-classifier"
EXISTING = {"v1": ROOT / "models" / "tile_cnn.pth", "v2": ROOT / "models" / "tile_cnn_v2.pth"}


def val_cells(version, dataset):
    """Validation crops prepared the way each model version expects them."""
    records = cnn_v2.load_cell_records(dataset, "val")
    if version == "v2":
        return cnn_v2._crops(records)
    import cv2
    X, y = [], []
    for lf in sorted((Path(dataset) / "labels").glob("*.json")):
        d = json.loads(lf.read_text(encoding="utf-8"))
        if d.get("split", "train") != "val":
            continue
        img = cv2.imread(str(Path(dataset) / "images" / d["image_file"]), cv2.IMREAD_GRAYSCALE)
        for c in d["per_cell_labels"]:
            x1, y1, x2, y2 = c["bbox"]
            crop = img[max(0, y1):y2, max(0, x1):x2]
            X.append(cv2.resize(crop, (32, 32)).astype(np.float32) / 255.0)
            y.append(v1._TILE_TO_LABEL[v1.TileType(c["tile"])])
    return np.stack(X), np.array(y, dtype=np.int64)


def evaluate(version, model_path, dataset):
    model = v1.build_cnn_model()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    X, y = val_cells(version, dataset)
    with torch.no_grad():
        logits = torch.cat([model(torch.from_numpy(X[i:i + 512]).unsqueeze(1))
                            for i in range(0, len(X), 512)])
        loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(y)).item()
    pred = logits.argmax(1).numpy()
    n = logits.shape[1]
    cm = np.zeros((n, n), dtype=int)                 # rows = true, columns = predicted
    np.add.at(cm, (y, pred), 1)
    tp = cm.diagonal().astype(float)
    precision = tp / np.maximum(cm.sum(0), 1)
    recall = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    names = [{"+": "cross", "/": "curve_a", "\\": "curve_b"}[v1._LABEL_TO_TILE[i].value]
             for i in range(n)]
    metrics = {"val_accuracy": tp.sum() / cm.sum(), "val_loss": loss,
               "val_precision_macro": precision.mean(), "val_recall_macro": recall.mean(),
               "val_f1_macro": f1.mean(), "val_cells": int(cm.sum())}
    for i, name in enumerate(names):
        metrics.update({f"precision_{name}": precision[i], f"recall_{name}": recall[i],
                        f"f1_{name}": f1[i]})
    return {k: float(x) for k, x in metrics.items()}, cm, names


def log_confusion(cm, names):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for (i, j), count in np.ndenumerate(cm):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if count > cm.max() / 2 else "black")
    fig.tight_layout()
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)


def dataset_info(dataset):
    h, splits = hashlib.sha256(), {}
    for lf in sorted((Path(dataset) / "labels").glob("*.json")):
        data = lf.read_bytes()
        h.update(data)
        split = json.loads(data).get("split", "train")
        splits[split] = splits.get(split, 0) + 1
    if not splits.get("val"):
        sys.exit(f"No validation labels in {dataset}.\n"
                 "Create the dataset with:  python scripts/gen_dataset_v2.py 1500 7")
    return {"dataset": Path(dataset).name, "labels_sha256": h.hexdigest()[:16],
            "train_images": splits.get("train", 0), "val_images": splits["val"]}


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def setup_mlflow():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI")
                            or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        location = os.environ.get("MLFLOW_ARTIFACTS") or (ROOT / "mlartifacts").as_uri()
        mlflow.create_experiment(EXPERIMENT, artifact_location=location)
    mlflow.set_experiment(EXPERIMENT)


def run(version, dataset, params=None, model_path=None, name=None, out_dir=None):
    """One MLflow run. With params it trains a new model, otherwise it evaluates model_path."""
    info = dataset_info(dataset)
    training = params is not None
    name = name or f"cnn_{version}_{'train' if training else 'existing'}_{datetime.now():%m%d_%H%M%S}"
    with mlflow.start_run(run_name=name) as active:
        mlflow.log_params({"model": f"cnn_{version}", **info, **(params or {})})
        mlflow.set_tags({"mode": "trained" if training else "existing", "git_commit": git_commit()})
        if training:
            out_dir = Path(out_dir or ROOT / "output" / "mlflow_models")
            out_dir.mkdir(parents=True, exist_ok=True)
            model_path = out_dir / f"{name}.pth"
            torch.manual_seed(params["seed"])
            kwargs = dict(dataset_dir=str(dataset), epochs=params["epochs"], lr=params["lr"],
                          batch_size=params["batch_size"], model_save_path=str(model_path))
            started = time.time()
            if version == "v2":
                history = cnn_v2.train_cnn_v2(seed=params["seed"], **kwargs)
            else:
                history = v1.train_cnn(**kwargs)
            if "error" in history:
                raise RuntimeError(history["error"])
            mlflow.log_metric("training_seconds", time.time() - started)
            for key in ("train_loss", "train_acc", "val_acc"):
                for epoch, value in enumerate(history[key], 1):
                    mlflow.log_metric(key, value, step=epoch)
        metrics, cm, names = evaluate(version, model_path, dataset)
        mlflow.log_metrics(metrics)
        log_confusion(cm, names)
        mlflow.log_artifact(str(model_path), "model")
        print(f"{name}: val_accuracy={metrics['val_accuracy']:.4f}  f1={metrics['val_f1_macro']:.4f}")
        return active.info.run_id


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--existing", action="store_true", help="record the models already in models/")
    ap.add_argument("--model", choices=["v1", "v2"], default="v2")
    ap.add_argument("--dataset", default=str(ROOT / "datasets" / "synthetic_v2"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    dataset_info(args.dataset)                      # fail early with a helpful message
    setup_mlflow()
    if args.existing:
        for version, path in EXISTING.items():
            run(version, args.dataset, model_path=path)
    else:
        run(args.model, args.dataset, params={"epochs": args.epochs, "batch_size": args.batch_size,
                                              "lr": args.lr, "seed": args.seed, "optimizer": "Adam"})


if __name__ == "__main__":
    main()
