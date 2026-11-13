"""
app.py — Flask web app for the Kolam Generator & Labelling Tool.

WHAT: Web interface for Mode 1 (Generator) and Phase 6 (Labelling Tool).
WHY:  Makes the engine accessible without Python knowledge.
      The labelling tool lets users annotate real Kolam images.
HOW:  Flask serves HTML pages with controls. API endpoints
      generate Kolams, handle image uploads, and save labels.

ENDPOINTS:
  GET  /                 → Main page — Generator (HTML + JS)
  POST /api/generate     → Generate a Kolam, return SVG + data
  GET  /api/health       → Health check
  GET  /label            → Labelling tool page
  POST /api/label/upload → Upload a Kolam image for labelling
  POST /api/label/save   → Save tile labels for an image
  GET  /api/label/list   → List images available for labelling
"""

from __future__ import annotations

import io
import json
import os
import uuid
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory

from kolam.models import KolamGrid
from kolam.generator import GeneratorConfig, generate
from kolam.symmetry import SymmetryType
from kolam.validator import validate
from kolam.tracer import trace_all_loops
from kolam.lattice import get_port_position, get_cell_center

app = Flask(__name__)

# Paths for real dataset
REAL_IMAGES_DIR = Path(__file__).parent.parent / "datasets" / "real" / "images"
REAL_LABELS_DIR = Path(__file__).parent.parent / "datasets" / "real" / "labels"
REAL_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
REAL_LABELS_DIR.mkdir(parents=True, exist_ok=True)


@app.route("/")
def index():
    """Serve the main generator page."""
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "version": "0.1.0"})


@app.route("/api/generate", methods=["POST"])
def api_generate():
    """Generate a Kolam pattern.

    Request JSON:
        {
            "rows": 5,
            "cols": 5,
            "symmetry": "4-fold",
            "target_loops": null,
            "seed": null,
            "spacing": 60
        }

    Response JSON:
        {
            "success": true,
            "svg": "<svg>...</svg>",
            "loops": 3,
            "attempts": 1,
            "time": 0.001,
            "stroke_order": [...],
            "tiles": [["+", "/", ...], ...],
            "symmetry": "4-fold"
        }
    """
    data = request.get_json(force=True)

    rows = data.get("rows", 5)
    cols = data.get("cols", 5)
    symmetry_str = data.get("symmetry", "none")
    target_loops = data.get("target_loops", None)
    seed = data.get("seed", None)
    spacing = data.get("spacing", 60)

    # Map string to SymmetryType
    sym_map = {
        "none": SymmetryType.NONE,
        "h": SymmetryType.HORIZONTAL,
        "v": SymmetryType.VERTICAL,
        "2-fold": SymmetryType.TWOFOLD,
        "4-fold": SymmetryType.FOURFOLD,
        "8-fold": SymmetryType.FULL,
    }
    symmetry = sym_map.get(symmetry_str, SymmetryType.NONE)

    try:
        config = GeneratorConfig(
            rows=rows, cols=cols,
            symmetry=symmetry,
            target_loops=target_loops,
            seed=seed,
            spacing=spacing,
            max_attempts=10000,
        )
        result = generate(config)
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400

    if not result.success:
        return jsonify({
            "success": False,
            "error": f"Could not find a pattern after {result.attempts} attempts",
            "attempts": result.attempts,
            "time": round(result.time_seconds, 3),
        })

    # Generate SVG
    svg = _generate_svg(result.grid, spacing)

    return jsonify({
        "success": True,
        "svg": svg,
        "loops": result.grid.loop_count,
        "attempts": result.attempts,
        "time": round(result.time_seconds, 3),
        "stroke_order": result.stroke_order,
        "tiles": result.grid.to_symbol_grid(),
        "symmetry": symmetry_str,
        "grid_size": f"{rows}x{cols}",
    })


# ─────────────────────────────────────────────
# SVG Rendering
# ─────────────────────────────────────────────

LOOP_COLORS = [
    "#f5f5f5", "#e94560", "#0f3460", "#00b4d8",
    "#e9c46a", "#2a9d8f", "#e76f51", "#6a4c93",
]


def _generate_svg(grid: KolamGrid, spacing: float) -> str:
    """Generate an SVG string for the Kolam pattern."""
    pad = spacing * 0.6
    width = (grid.cols - 1) * spacing + 2 * pad
    height = (grid.rows - 1) * spacing + 2 * pad

    parts = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width:.1f} {height:.1f}" '
        f'width="100%" height="100%" '
        f'style="max-width:{width:.0f}px">'
    )

    # Background
    parts.append(
        f'<rect width="{width}" height="{height}" fill="#1a1a2e" rx="12"/>'
    )

    ox, oy = pad, pad

    # Draw curves by loop (for animation grouping)
    if grid.loops:
        for loop in grid.loops:
            color = LOOP_COLORS[loop.loop_id % len(LOOP_COLORS)]
            group_id = f"loop-{loop.loop_id}"
            parts.append(f'<g id="{group_id}" class="kolam-loop">')

            for i, step in enumerate(loop.path):
                p1 = get_port_position(
                    step.cell_row, step.cell_col,
                    step.enter_port.value, spacing, (ox, oy))
                p2 = get_port_position(
                    step.cell_row, step.cell_col,
                    step.exit_port.value, spacing, (ox, oy))
                center = get_cell_center(
                    step.cell_row, step.cell_col, spacing, (ox, oy))

                from kolam.models import Port
                straight = {
                    frozenset({Port.N, Port.S}),
                    frozenset({Port.E, Port.W}),
                }
                pair = frozenset({step.enter_port, step.exit_port})

                seg_id = f"seg-{loop.loop_id}-{i}"
                if pair in straight:
                    parts.append(
                        f'<line id="{seg_id}" class="kolam-seg" '
                        f'x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" '
                        f'x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" '
                        f'stroke="{color}" stroke-width="2.5" '
                        f'stroke-linecap="round" opacity="0" '
                        f'data-loop="{loop.loop_id}" data-step="{i}"/>'
                    )
                else:
                    parts.append(
                        f'<path id="{seg_id}" class="kolam-seg" '
                        f'd="M {p1[0]:.1f} {p1[1]:.1f} '
                        f'Q {center[0]:.1f} {center[1]:.1f} '
                        f'{p2[0]:.1f} {p2[1]:.1f}" '
                        f'fill="none" stroke="{color}" stroke-width="2.5" '
                        f'stroke-linecap="round" opacity="0" '
                        f'data-loop="{loop.loop_id}" data-step="{i}"/>'
                    )

            parts.append('</g>')

    # Draw dots
    parts.append('<g class="kolam-dots">')
    for r in range(grid.rows):
        for c in range(grid.cols):
            x = c * spacing + ox
            y = r * spacing + oy
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" '
                f'fill="#e94560" class="kolam-dot"/>'
            )
    parts.append('</g>')

    parts.append('</svg>')
    return '\n'.join(parts)


if __name__ == "__main__":
    app.run(debug=True, port=5000)


# ─────────────────────────────────────────────
# Labelling Tool Routes (Phase 6)
# ─────────────────────────────────────────────

@app.route("/label")
def label_page():
    """Serve the labelling tool page."""
    return render_template("label.html")


@app.route("/api/label/upload", methods=["POST"])
def label_upload():
    """Upload a Kolam image for labelling.

    Accepts multipart form with 'file' field.
    Saves to datasets/real/images/ and returns the filename.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Generate a safe unique filename
    ext = Path(file.filename).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        return jsonify({"error": "Unsupported format. Use PNG/JPG/BMP."}), 400

    safe_name = f"real_{uuid.uuid4().hex[:8]}{ext}"
    save_path = REAL_IMAGES_DIR / safe_name
    file.save(str(save_path))

    return jsonify({
        "success": True,
        "filename": safe_name,
        "message": f"Uploaded as {safe_name}",
    })


@app.route("/api/label/save", methods=["POST"])
def label_save():
    """Save tile labels for an image.

    Request JSON:
    {
        "image_file": "real_abc12345.png",
        "grid_rows": 5,
        "grid_cols": 5,
        "symmetry": "none",
        "tiles": [["+", "/", "\\\\", "+"], ...],
        "grid_origin_x": 50,
        "grid_origin_y": 50,
        "grid_spacing": 80,
        "notes": "Hand-drawn with chalk"
    }
    """
    data = request.get_json(force=True)

    image_file = data.get("image_file", "")
    if not image_file:
        return jsonify({"error": "No image_file specified"}), 400

    # Check image exists
    if not (REAL_IMAGES_DIR / image_file).exists():
        return jsonify({"error": f"Image {image_file} not found"}), 404

    grid_rows = data.get("grid_rows", 3)
    grid_cols = data.get("grid_cols", 3)
    tiles = data.get("tiles", [])
    symmetry = data.get("symmetry", "unknown")
    origin_x = data.get("grid_origin_x", 0)
    origin_y = data.get("grid_origin_y", 0)
    spacing = data.get("grid_spacing", 80)
    notes = data.get("notes", "")

    # Build per-cell labels with bounding boxes
    per_cell = []
    tile_rows = grid_rows - 1
    tile_cols = grid_cols - 1
    for r in range(min(tile_rows, len(tiles))):
        for c in range(min(tile_cols, len(tiles[r]) if r < len(tiles) else 0)):
            x1 = int(origin_x + c * spacing)
            y1 = int(origin_y + r * spacing)
            x2 = int(origin_x + (c + 1) * spacing)
            y2 = int(origin_y + (r + 1) * spacing)
            per_cell.append({
                "cell": [r, c],
                "tile": tiles[r][c],
                "bbox": [x1, y1, x2, y2],
            })

    label_data = {
        "version": "1.0",
        "image_file": image_file,
        "source": "real",
        "split": "test",
        "kolam": {
            "grid_rows": grid_rows,
            "grid_cols": grid_cols,
            "tiles": tiles,
            "symmetry": symmetry,
            "dot_spacing": spacing,
        },
        "image_properties": {
            "grid_origin_x": origin_x,
            "grid_origin_y": origin_y,
            "grid_spacing": spacing,
        },
        "per_cell_labels": per_cell,
        "annotator": "manual_labelling_tool",
        "notes": notes,
    }

    # Save label JSON
    label_name = Path(image_file).stem + ".json"
    label_path = REAL_LABELS_DIR / label_name
    with open(label_path, "w", encoding="utf-8") as f:
        json.dump(label_data, f, indent=2)

    return jsonify({
        "success": True,
        "label_file": label_name,
        "cells_labelled": len(per_cell),
        "message": f"Saved {len(per_cell)} cell labels",
    })


@app.route("/api/label/list")
def label_list():
    """List all real images and their labelling status."""
    images = sorted(REAL_IMAGES_DIR.glob("*"))
    items = []
    for img_path in images:
        if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
            label_path = REAL_LABELS_DIR / (img_path.stem + ".json")
            items.append({
                "filename": img_path.name,
                "labelled": label_path.exists(),
            })
    return jsonify({"images": items, "total": len(items)})


@app.route("/real_images/<path:filename>")
def serve_real_image(filename):
    """Serve uploaded real images for display in the labelling tool."""
    return send_from_directory(str(REAL_IMAGES_DIR), filename)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
