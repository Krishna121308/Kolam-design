"""
dataset.py — Synthetic dataset generation and augmentation.

WHAT: Generate labeled Kolam images for training the tile classifier CNN.
WHY:  We need thousands of images with per-cell tile labels. Our engine
      generates perfect labels for free — no manual annotation needed.
HOW:  1. Generate diverse Kolam patterns (varied grid, symmetry, tiles)
      2. Render each to a clean image
      3. Apply augmentations (blur, noise, perspective, thickness variation)
      4. Save image + JSON metadata with per-cell bounding boxes

INPUT:  Dataset configuration (count, grid sizes, augmentations).
OUTPUT: Directory of images + JSON sidecar files, plus a manifest.

CONNECTS TO: Phase 8 (CNN trains on this data)
"""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter, ImageDraw

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kolam.models import KolamGrid, TileType
from kolam.generator import GeneratorConfig, generate
from kolam.symmetry import SymmetryType
from kolam.validator import validate
from kolam.renderer import render
from kolam.lattice import get_cell_center


# ─────────────────────────────────────────────
# 1. Configuration
# ─────────────────────────────────────────────

@dataclass
class DatasetConfig:
    """Configuration for synthetic dataset generation."""
    output_dir: str = "datasets/synthetic"
    count: int = 500                  # Total images to generate
    grid_sizes: list[int] = field(default_factory=lambda: [3, 4, 5, 6])
    symmetries: list[str] = field(default_factory=lambda: [
        "none", "2-fold", "4-fold", "8-fold"
    ])
    seed: int = 42                    # Master seed for reproducibility
    image_size: int = 256             # Output image size (square)
    train_ratio: float = 0.8         # Train/val split ratio
    augment: bool = True              # Apply augmentations
    line_thickness_range: tuple[float, float] = (1.5, 4.0)
    bg_colors: list[str] = field(default_factory=lambda: [
        "#ffffff", "#f5f0e8", "#1a1a2e", "#2d2d44"
    ])
    line_colors: list[str] = field(default_factory=lambda: [
        "#000000", "#333333", "#f5f5f5", "#e94560"
    ])


# ─────────────────────────────────────────────
# 2. Augmentation Pipeline
# ─────────────────────────────────────────────

@dataclass
class AugmentationRecord:
    """Record of augmentations applied to an image."""
    applied: list[dict] = field(default_factory=list)

    def to_list(self) -> list[dict]:
        return self.applied


def apply_augmentations(
    img: Image.Image,
    rng: random.Random,
) -> tuple[Image.Image, AugmentationRecord]:
    """Apply random augmentations to a Kolam image.

    Augmentations (each applied with 50% probability):
    1. Gaussian blur (sigma 0.5-2.0)
    2. Gaussian noise (sigma 5-25)
    3. Perspective warp (mild)
    4. Brightness/contrast variation
    5. Slight rotation (±5°)

    Args:
        img: Input PIL Image.
        rng: Random number generator.

    Returns:
        (augmented_image, record_of_augmentations)
    """
    record = AugmentationRecord()
    img = img.copy()

    # 1. Gaussian blur
    if rng.random() < 0.5:
        sigma = rng.uniform(0.5, 2.0)
        img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
        record.applied.append({"type": "gaussian_blur", "sigma": round(sigma, 2)})

    # 2. Gaussian noise
    if rng.random() < 0.5:
        sigma = rng.uniform(5, 25)
        arr = np.array(img, dtype=np.float32)
        noise = np.random.RandomState(rng.randint(0, 2**31)).normal(0, sigma, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        record.applied.append({"type": "gaussian_noise", "sigma": round(sigma, 1)})

    # 3. Brightness variation
    if rng.random() < 0.4:
        factor = rng.uniform(0.7, 1.3)
        arr = np.array(img, dtype=np.float32)
        arr = np.clip(arr * factor, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        record.applied.append({"type": "brightness", "factor": round(factor, 2)})

    # 4. Slight rotation
    if rng.random() < 0.3:
        angle = rng.uniform(-5, 5)
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=(128, 128, 128))
        record.applied.append({"type": "rotation", "angle": round(angle, 1)})

    return img, record


# ─────────────────────────────────────────────
# 3. Single Image Generation
# ─────────────────────────────────────────────

def _render_to_pil(
    grid: KolamGrid,
    image_size: int,
    bg_color: str,
    line_color: str,
    line_width: float,
) -> Image.Image:
    """Render a KolamGrid to a PIL Image.

    Uses matplotlib to render, then converts to PIL.
    """
    from kolam.renderer import render as mpl_render, COLORS

    # Temporarily override colors
    old_bg = COLORS["background"]
    old_curve = COLORS["curve"]
    COLORS["background"] = bg_color
    COLORS["curve"] = line_color

    fig = mpl_render(
        grid,
        show_dots=True,
        color_by_loop=False,
        line_width=line_width,
        figsize=(4, 4),
    )

    # Convert figure to PIL Image
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    arr = np.asarray(buf)
    img = Image.fromarray(arr)
    img = img.resize((image_size, image_size), Image.LANCZOS)
    plt.close(fig)

    # Restore colors
    COLORS["background"] = old_bg
    COLORS["curve"] = old_curve

    return img


def _compute_cell_bboxes(
    grid: KolamGrid,
    image_size: int,
) -> list[dict]:
    """Compute bounding boxes for each cell in image coordinates.

    Maps tile grid positions to pixel coordinates in the rendered image.
    """
    # The renderer uses spacing and a padding of 0.5*spacing
    spacing = grid.spacing
    pad = spacing * 0.5
    total_w = (grid.cols - 1) * spacing + 2 * pad
    total_h = (grid.rows - 1) * spacing + 2 * pad

    scale_x = image_size / total_w
    scale_y = image_size / total_h

    cells = []
    for r in range(grid.tile_rows):
        for c in range(grid.tile_cols):
            # Cell bounds in Kolam coordinates
            x1 = c * spacing + pad
            y1 = r * spacing + pad
            x2 = (c + 1) * spacing + pad
            y2 = (r + 1) * spacing + pad

            # Convert to pixel coordinates
            cells.append({
                "cell": [r, c],
                "tile": grid.get_tile(r, c).value,
                "bbox": [
                    int(x1 * scale_x),
                    int(y1 * scale_y),
                    int(x2 * scale_x),
                    int(y2 * scale_y),
                ],
            })

    return cells


# ─────────────────────────────────────────────
# 4. Dataset Generation
# ─────────────────────────────────────────────

def generate_dataset(config: DatasetConfig) -> dict:
    """Generate a complete synthetic dataset.

    Args:
        config: Dataset configuration.

    Returns:
        Manifest dict with dataset statistics.
    """
    output_dir = Path(config.output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    rng = random.Random(config.seed)
    sym_map = {
        "none": SymmetryType.NONE,
        "2-fold": SymmetryType.TWOFOLD,
        "4-fold": SymmetryType.FOURFOLD,
        "8-fold": SymmetryType.FULL,
    }

    manifest = {
        "version": "1.0",
        "total_images": 0,
        "train_count": 0,
        "val_count": 0,
        "grid_sizes": {},
        "symmetries": {},
        "tile_counts": {"+": 0, "/": 0, "\\": 0},
        "seed": config.seed,
        "image_size": config.image_size,
    }

    generated = 0
    attempts = 0

    while generated < config.count and attempts < config.count * 5:
        attempts += 1

        # Random parameters
        grid_size = rng.choice(config.grid_sizes)
        sym_str = rng.choice(config.symmetries)

        # 4-fold and 8-fold need square grid (always true since rows=cols)
        symmetry = sym_map[sym_str]

        seed_i = rng.randint(0, 2**31)
        bg_color = rng.choice(config.bg_colors)
        line_color = rng.choice(config.line_colors)

        # Ensure contrast
        if bg_color == line_color:
            continue

        line_width = rng.uniform(*config.line_thickness_range)

        # Generate the Kolam
        try:
            gen_config = GeneratorConfig(
                rows=grid_size, cols=grid_size,
                symmetry=symmetry,
                seed=seed_i,
                spacing=60.0,
                max_attempts=100,
            )
            result = generate(gen_config)
            if not result.success:
                continue
        except (ValueError, Exception):
            continue

        grid = result.grid
        val_result = validate(grid)
        if not val_result.is_valid:
            continue

        # Render to image
        img = _render_to_pil(grid, config.image_size, bg_color, line_color, line_width)

        # Apply augmentations
        aug_record = AugmentationRecord()
        if config.augment:
            img, aug_record = apply_augmentations(img, rng)

        # Determine split
        split = "train" if rng.random() < config.train_ratio else "val"

        # Save image
        img_name = f"kolam_{generated:05d}.png"
        img_path = images_dir / img_name
        img.save(str(img_path))

        # Compute cell bounding boxes
        cell_bboxes = _compute_cell_bboxes(grid, config.image_size)

        # Save label JSON
        label = {
            "version": "1.0",
            "image_file": img_name,
            "source": "synthetic",
            "split": split,
            "kolam": {
                "grid_rows": grid.rows,
                "grid_cols": grid.cols,
                "tiles": grid.to_symbol_grid(),
                "symmetry": sym_str,
                "loop_count": grid.loop_count,
            },
            "image_properties": {
                "width": config.image_size,
                "height": config.image_size,
                "background": bg_color,
                "line_color": line_color,
                "line_thickness": round(line_width, 1),
            },
            "augmentations": aug_record.to_list(),
            "per_cell_labels": cell_bboxes,
            "annotator": "engine_v0.1",
        }

        label_path = labels_dir / f"kolam_{generated:05d}.json"
        with open(label_path, "w", encoding="utf-8") as f:
            json.dump(label, f, indent=2)

        # Update manifest
        generated += 1
        manifest["total_images"] = generated
        if split == "train":
            manifest["train_count"] += 1
        else:
            manifest["val_count"] += 1

        gs_key = f"{grid_size}x{grid_size}"
        manifest["grid_sizes"][gs_key] = manifest["grid_sizes"].get(gs_key, 0) + 1
        manifest["symmetries"][sym_str] = manifest["symmetries"].get(sym_str, 0) + 1

        for row in grid.to_symbol_grid():
            for tile in row:
                manifest["tile_counts"][tile] += 1

        if generated % 50 == 0:
            print(f"  Generated {generated}/{config.count} images...")

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Save README
    readme = f"""# Synthetic Kolam Dataset

Generated by the Kolam engine (v0.1.0).

## Statistics
- **Total images**: {manifest['total_images']}
- **Train / Val**: {manifest['train_count']} / {manifest['val_count']}
- **Grid sizes**: {manifest['grid_sizes']}
- **Symmetries**: {manifest['symmetries']}
- **Tile distribution**: {manifest['tile_counts']}
- **Image size**: {config.image_size}x{config.image_size} pixels
- **Master seed**: {config.seed}

## Structure
```
synthetic/
├── images/          # PNG images
│   ├── kolam_00000.png
│   └── ...
├── labels/          # JSON per-image labels
│   ├── kolam_00000.json
│   └── ...
├── manifest.json    # Dataset manifest
└── README.md        # This file
```

## Label Format
Each JSON file contains:
- Grid dimensions and tile symbols
- Symmetry type and loop count
- Per-cell bounding boxes with tile labels (for CNN training)
- Augmentation record (for reproducibility)

## Honest Counts
This dataset is **entirely synthetic** — generated by our engine, not
collected from real-world images. We state this clearly.
"""
    readme_path = output_dir / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme)

    print(f"\nDataset generated: {manifest['total_images']} images")
    print(f"  Train: {manifest['train_count']}, Val: {manifest['val_count']}")
    print(f"  Saved to: {output_dir}")

    return manifest
