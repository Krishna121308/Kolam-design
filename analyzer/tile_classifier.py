"""
tile_classifier.py — Classify tiles in each cell (Classical + CNN).

WHAT: Given a Kolam image partitioned into cells, classify each cell's
      tile type (CROSS, CURVE_A, CURVE_B).
WHY:  This is the core of the analyzer — recovering the tile grid from
      an image lets us reconstruct and validate the pattern.
HOW:
  Classical baseline: Analyze curve direction in each cell using
    edge orientation histograms.
  CNN: Small 3-class classifier trained on synthetic cell crops.

INPUT:  Image + grid info (cell bounding boxes).
OUTPUT: Tile grid (2D list of predicted tile types).

CONNECTS TO: pipeline.py (integrates all analyzer steps)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from kolam.models import TileType


# ─────────────────────────────────────────────
# 1. Cell Extraction
# ─────────────────────────────────────────────

def extract_cells(
    image: np.ndarray,
    grid_rows: int,
    grid_cols: int,
    spacing: float,
    origin: tuple[float, float],
    cell_size: int = 32,
) -> list[list[np.ndarray]]:
    """Extract and resize each cell from the image.

    Args:
        image: Grayscale or binary image.
        grid_rows, grid_cols: Dot grid dimensions.
        spacing: Pixel distance between dots.
        origin: (x, y) of top-left dot.
        cell_size: Output size for each cell crop.

    Returns:
        2D list [tile_row][tile_col] of cell images, each cell_size × cell_size.
    """
    tile_rows = grid_rows - 1
    tile_cols = grid_cols - 1
    cells = []

    for r in range(tile_rows):
        row_cells = []
        for c in range(tile_cols):
            # Cell bounding box in image coordinates
            x1 = int(origin[0] + c * spacing)
            y1 = int(origin[1] + r * spacing)
            x2 = int(origin[0] + (c + 1) * spacing)
            y2 = int(origin[1] + (r + 1) * spacing)

            # Clamp to image bounds
            h, w = image.shape[:2]
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                cell = np.zeros((cell_size, cell_size), dtype=np.uint8)
            else:
                cell = image[y1:y2, x1:x2]
                if len(cell.shape) == 3:
                    cell = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
                cell = cv2.resize(cell, (cell_size, cell_size))

            row_cells.append(cell)
        cells.append(row_cells)

    return cells


# ─────────────────────────────────────────────
# 2. Classical Baseline Classifier
# ─────────────────────────────────────────────

def classify_cell_classical(cell: np.ndarray) -> tuple[TileType, float]:
    """Classify a cell's tile type using edge orientation analysis.

    Algorithm:
    1. Compute Sobel gradients (horizontal and vertical)
    2. Compute gradient orientation at each pixel
    3. Analyze dominant orientations:
       - CROSS: strong horizontal AND vertical edges
       - CURVE_A (/): dominant top-right to bottom-left gradient
       - CURVE_B (\\): dominant top-left to bottom-right gradient

    Args:
        cell: Grayscale cell image (32×32).

    Returns:
        (predicted_tile_type, confidence_score)
    """
    if cell.size == 0 or cell.std() < 5:
        return TileType.CROSS, 0.1  # Low confidence default

    # Compute Sobel gradients
    gx = cv2.Sobel(cell, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(cell, cv2.CV_64F, 0, 1, ksize=3)

    # Gradient magnitude and orientation
    mag = np.sqrt(gx**2 + gy**2)
    angle = np.arctan2(gy, gx)  # radians, -pi to pi

    # Weight angles by magnitude (only consider strong edges)
    threshold = mag.max() * 0.2 if mag.max() > 0 else 0
    mask = mag > threshold
    if mask.sum() < 10:
        return TileType.CROSS, 0.1

    weighted_angles = angle[mask]
    weights = mag[mask]

    # Compute directional scores
    # Horizontal/vertical edges → CROSS
    # Diagonal edges → CURVE_A or CURVE_B

    # Score for each direction using weighted histogram
    h_score = np.sum(weights[np.abs(np.abs(weighted_angles) - 0) < 0.4])        # ~0°
    v_score = np.sum(weights[np.abs(np.abs(weighted_angles) - np.pi/2) < 0.4])  # ~90°
    d1_score = np.sum(weights[np.abs(np.abs(weighted_angles) - np.pi/4) < 0.4]) # ~45° (/)
    d2_score = np.sum(weights[np.abs(np.abs(weighted_angles) + np.pi/4) < 0.4]) # ~-45° (\)
    # Also check angles near pi for horizontal
    h_score += np.sum(weights[np.abs(np.abs(weighted_angles) - np.pi) < 0.4])

    total = h_score + v_score + d1_score + d2_score + 1e-8

    cross_score = (h_score + v_score) / total
    curve_a_score = d1_score / total
    curve_b_score = d2_score / total

    # Pick the highest
    scores = {
        TileType.CROSS: cross_score,
        TileType.CURVE_A: curve_a_score,
        TileType.CURVE_B: curve_b_score,
    }
    best = max(scores, key=scores.get)
    confidence = scores[best]

    return best, float(confidence)


def classify_grid_classical(
    cells: list[list[np.ndarray]],
) -> tuple[list[list[TileType]], list[list[float]]]:
    """Classify all cells in the grid using the classical method.

    Args:
        cells: 2D list of cell images.

    Returns:
        (tile_grid, confidence_grid)
    """
    tile_grid = []
    conf_grid = []
    for row in cells:
        tile_row = []
        conf_row = []
        for cell in row:
            tile, conf = classify_cell_classical(cell)
            tile_row.append(tile)
            conf_row.append(conf)
        tile_grid.append(tile_row)
        conf_grid.append(conf_row)
    return tile_grid, conf_grid


# ─────────────────────────────────────────────
# 3. CNN Classifier
# ─────────────────────────────────────────────

# CNN model definition and training
_TILE_TO_LABEL = {TileType.CROSS: 0, TileType.CURVE_A: 1, TileType.CURVE_B: 2}
_LABEL_TO_TILE = {v: k for k, v in _TILE_TO_LABEL.items()}


def build_cnn_model():
    """Build a small CNN for tile classification.

    Architecture:
        Input: 1×32×32 grayscale cell image
        Conv(16, 3×3) → ReLU → MaxPool
        Conv(32, 3×3) → ReLU → MaxPool
        Flatten → FC(64) → ReLU → FC(3)

    Returns:
        PyTorch model (or None if torch not available).
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("PyTorch not available — CNN classifier disabled.")
        return None

    class TileCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(32 * 8 * 8, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 3),
            )

        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x

    return TileCNN()


def train_cnn(
    dataset_dir: str = "datasets/synthetic",
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 0.001,
    model_save_path: str = "models/tile_cnn.pth",
) -> dict:
    """Train the CNN tile classifier on synthetic data.

    Loads cell crops from the synthetic dataset, trains the CNN,
    and saves the model weights.

    Args:
        dataset_dir: Path to synthetic dataset.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        lr: Learning rate.
        model_save_path: Where to save trained weights.

    Returns:
        Training history dict with loss and accuracy per epoch.
    """
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        return {"error": "PyTorch not available"}

    import json
    from pathlib import Path

    dataset_path = Path(dataset_dir)
    labels_path = dataset_path / "labels"
    images_path = dataset_path / "images"

    if not labels_path.exists():
        return {"error": f"Dataset not found at {dataset_dir}"}

    # Load training data: extract cells from each image
    train_cells = []
    train_labels = []
    val_cells = []
    val_labels = []

    label_files = sorted(labels_path.glob("*.json"))
    print(f"Loading {len(label_files)} labeled images...")

    for lf in label_files:
        with open(lf, "r", encoding="utf-8") as f:
            label_data = json.load(f)

        img_path = images_path / label_data["image_file"]
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        split = label_data.get("split", "train")

        for cell_info in label_data.get("per_cell_labels", []):
            bbox = cell_info["bbox"]
            tile_sym = cell_info["tile"]
            tile = TileType(tile_sym)
            label_idx = _TILE_TO_LABEL[tile]

            x1, y1, x2, y2 = bbox
            x1, x2 = max(0, x1), min(img.shape[1], x2)
            y1, y2 = max(0, y1), min(img.shape[0], y2)

            if x2 <= x1 or y2 <= y1:
                continue

            cell = img[y1:y2, x1:x2]
            cell = cv2.resize(cell, (32, 32))

            if split == "train":
                train_cells.append(cell)
                train_labels.append(label_idx)
            else:
                val_cells.append(cell)
                val_labels.append(label_idx)

    if len(train_cells) == 0:
        return {"error": "No training data found"}

    print(f"Training data: {len(train_cells)} cells, Val: {len(val_cells)} cells")

    # Convert to tensors
    X_train = torch.FloatTensor(np.array(train_cells)).unsqueeze(1) / 255.0
    y_train = torch.LongTensor(train_labels)
    X_val = torch.FloatTensor(np.array(val_cells)).unsqueeze(1) / 255.0 if val_cells else None
    y_val = torch.LongTensor(val_labels) if val_labels else None

    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    # Build and train model
    model = build_cnn_model()
    if model is None:
        return {"error": "Cannot build model"}

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(y_batch).sum().item()
            total += y_batch.size(0)

        epoch_loss = total_loss / total
        epoch_acc = correct / total
        history["train_loss"].append(round(epoch_loss, 4))
        history["train_acc"].append(round(epoch_acc, 4))

        # Validation
        val_acc = 0.0
        if X_val is not None and len(X_val) > 0:
            model.eval()
            with torch.no_grad():
                val_out = model(X_val)
                _, val_pred = val_out.max(1)
                val_acc = val_pred.eq(y_val).float().mean().item()
        history["val_acc"].append(round(val_acc, 4))

        print(f"  Epoch {epoch+1}/{epochs}: "
              f"loss={epoch_loss:.4f}, acc={epoch_acc:.3f}, val_acc={val_acc:.3f}")

    # Save model
    save_path = Path(model_save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

    history["train_samples"] = len(train_cells)
    history["val_samples"] = len(val_cells)
    return history


def classify_cell_cnn(
    cell: np.ndarray,
    model=None,
    model_path: str = "models/tile_cnn.pth",
) -> tuple[TileType, float]:
    """Classify a single cell using the trained CNN.

    Args:
        cell: Grayscale 32×32 cell image.
        model: Pre-loaded model (or None to load from disk).
        model_path: Path to saved model weights.

    Returns:
        (predicted_tile_type, confidence)
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return classify_cell_classical(cell)

    if model is None:
        model = build_cnn_model()
        if model is None:
            return classify_cell_classical(cell)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)

    model.eval()
    cell_resized = cv2.resize(cell, (32, 32)) if cell.shape != (32, 32) else cell
    tensor = torch.FloatTensor(cell_resized).unsqueeze(0).unsqueeze(0) / 255.0

    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1)
        conf, pred = probs.max(1)

    tile = _LABEL_TO_TILE[pred.item()]
    return tile, float(conf.item())


def classify_grid_cnn(
    cells: list[list[np.ndarray]],
    model_path: str = "models/tile_cnn.pth",
) -> tuple[list[list[TileType]], list[list[float]]]:
    """Classify all cells using the CNN.

    Args:
        cells: 2D list of cell images.
        model_path: Path to saved model weights.

    Returns:
        (tile_grid, confidence_grid)
    """
    try:
        import torch
        model = build_cnn_model()
        if model is None:
            return classify_grid_classical(cells)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except Exception:
        return classify_grid_classical(cells)

    tile_grid = []
    conf_grid = []
    for row in cells:
        tile_row = []
        conf_row = []
        for cell in row:
            tile, conf = classify_cell_cnn(cell, model=model)
            tile_row.append(tile)
            conf_row.append(conf)
        tile_grid.append(tile_row)
        conf_grid.append(conf_row)
    return tile_grid, conf_grid
