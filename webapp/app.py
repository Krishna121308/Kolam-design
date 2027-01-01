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
import secrets
import uuid
from pathlib import Path
import base64
import tempfile
import threading

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory

from kolam.models import KolamGrid
from kolam.generator import GeneratorConfig, generate
from kolam.symmetry import SymmetryType
from kolam.validator import validate
from kolam.tracer import trace_all_loops
from kolam.lattice import get_port_position, get_cell_center
from webapp.config import load_config, debug_enabled
from webapp.logging_setup import init_logging

app = Flask(__name__)
init_logging(app)
load_config(app)
_ANALYZE_LOCK = threading.Lock()   # matplotlib (used inside analyze) is not thread-safe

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

    from kolam.tracer import min_possible_loops
    if target_loops is not None and target_loops < min_possible_loops(rows, cols):
        return jsonify({
            "success": False,
            "error": (f"A {rows}x{cols} grid always has at least "
                      f"{min_possible_loops(rows, cols)} loops in this tile model "
                      f"(curves that reach the edge bounce back, giving "
                      f"{min_possible_loops(rows, cols)} open strokes), so a target of "
                      f"{target_loops} is impossible."),
        }), 400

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

    from kolam.tracer import split_loops
    _open, _closed = split_loops(result.grid)
    return jsonify({
        "success": True,
        "svg": svg,
        "loops": result.grid.loop_count,
        "open_strokes": len(_open),
        "closed_loops": len(_closed),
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
            if not label_path.exists():
                label_path = REAL_LABELS_DIR / (img_path.stem + "_sikku.json")
            items.append({
                "filename": img_path.name,
                "labelled": label_path.exists(),
            })
    return jsonify({"images": items, "total": len(items)})


# ─────────────────────────────────────────────
# Diamond-kolam labelling: auto-fit the lattice, correct the cells, save ground truth
# ─────────────────────────────────────────────

@app.route("/api/label/autofit", methods=["POST"])
def label_autofit():
    """Fit the diamond lattice to an uploaded image and return every cell with its predicted
    label ("+" cross or "hug" ring), in ORIGINAL image pixel coordinates."""
    from analyzer.sikku import analyze_sikku
    data = request.get_json(silent=True) or {}
    name = Path(str(data.get("filename", ""))).name
    path = REAL_IMAGES_DIR / name
    if not name or not path.exists():
        return jsonify({"success": False, "error": "Image not found."}), 404
    try:
        with _ANALYZE_LOCK:
            res = analyze_sikku(str(path))
    except Exception as e:
        return jsonify({"success": False, "error": f"Could not analyze image: {e}"}), 422
    sc = res.scale
    dots = (np.asarray(res.dot_centers) / sc).round(1).tolist() if len(res.dot_centers) else []
    if not res.success:
        return jsonify({"success": False, "error": res.reason, "dots": dots})
    cells = []
    for (i, j, quad) in res.cell_quads:
        t = res.tiles[i][j]
        cells.append({"i": int(i), "j": int(j), "quad": (np.asarray(quad) / sc).round(1).tolist(),
                      "tile": "+" if t == "+" else "hug", "confidence": round(float(res.confidences[i][j]), 3)})
    return jsonify({"success": True, "cells": cells, "dots": dots, "support": round(res.support, 3),
                    "dots_in_region": len(res.design.dots)})


@app.route("/api/label/save_sikku", methods=["POST"])
def label_save_sikku():
    """Save corrected diamond-kolam labels: one entry per cell, label "+" or "hug"."""
    data = request.get_json(silent=True) or {}
    name = Path(str(data.get("image_file", ""))).name
    if not name or not (REAL_IMAGES_DIR / name).exists():
        return jsonify({"success": False, "error": "Image not found."}), 404
    cells = data.get("cells")
    if not isinstance(cells, list) or not cells:
        return jsonify({"success": False, "error": "No cells to save."}), 400
    clean = []
    for c in cells:
        try:
            q = [[float(x), float(y)] for x, y in c["quad"]]
            if len(q) != 4 or c["label"] not in ("+", "hug"):
                raise ValueError
            clean.append({"i": int(c["i"]), "j": int(c["j"]), "quad": q, "label": c["label"]})
        except (KeyError, TypeError, ValueError):
            return jsonify({"success": False, "error": "Malformed cell entry."}), 400
    payload = {
        "version": "1.0", "format": "sikku-cells", "source": "real", "split": "test",
        "image_file": name, "cells": clean, "annotator": "manual",
        "corrected_cells": int(data.get("corrected", 0)),
        "notes": str(data.get("notes", ""))[:500],
    }
    out = REAL_LABELS_DIR / (Path(name).stem + "_sikku.json")
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return jsonify({"success": True, "label_file": out.name, "cells_saved": len(clean)})


@app.route("/real_images/<path:filename>")
def serve_real_image(filename):
    """Serve uploaded real images for display in the labelling tool."""
    return send_from_directory(str(REAL_IMAGES_DIR), filename)


# ─────────────────────────────────────────────
# Analyzer Routes (Mode 2: upload -> identify -> reconstruct -> steps)
# ─────────────────────────────────────────────

_ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_ANALYZE_METHODS = {"cnn_v2", "template"}
LOW_CONF = 0.9


def _png_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _debug_overlay(result) -> str:
    """Resized input with detected dots (green) and fitted cell outlines (yellow)."""
    img = result.preprocess.original.copy()
    dd = result.dot_detection
    if dd is not None and len(dd.dot_centers):
        for x, y in dd.dot_centers:
            cv2.circle(img, (int(x), int(y)), 6, (0, 220, 0), 2)
    if result.lattice is not None:
        for r in range(result.grid_rows - 1):
            for c in range(result.grid_cols - 1):
                q = result.lattice.corners(r, c).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [q], True, (0, 200, 255), 1, cv2.LINE_AA)
    return _png_data_url(img)


def _analyze_sikku_response(path):
    """Diamond-lattice (classic sikku) analysis -> same JSON shape as the square analyzer."""
    from analyzer.sikku import analyze_sikku
    from kolam.closed import design_to_svg, design_stroke_order, detect_symmetry_checker, dots_for
    res = analyze_sikku(path)
    vis = res.image.copy()
    for x, y in res.dot_centers:
        cv2.circle(vis, (int(x), int(y)), 5, (0, 220, 0), 2)
    for _i, _j, q in res.cell_quads:
        cv2.polylines(vis, [q.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 255), 1, cv2.LINE_AA)
    overlay = _png_data_url(vis)
    if not res.success:
        return jsonify({"success": False, "overlay": overlay, "dots_found": res.dots_detected,
                        "error": res.reason + " Use a clear, front-on image of a kolam with its dots visible "
                                 "(crop away the room around it)."})
    d = res.design
    warn = []
    if res.reason:
        warn.append(res.reason)
    low = [{"cell": c, "confidence": round(res.confidences[c[0]][c[1]], 3)} for c in res.low_confidence]
    return jsonify({
        "success": True, "style": "sikku",
        "grid_size": f"{len(d.dots)} dots, {len(d.cells)} cells",
        "symmetry": detect_symmetry_checker(d.tiles),
        "loops": len(d.loops),
        "valid": not warn,
        "mean_confidence": round(min(1.0, res.mean_confidence / 0.3), 3),
        "low_confidence_cells": low,
        "dots_found": res.dots_detected,
        "lattice_support": round(res.support, 3),
        "svg": design_to_svg(d, orientation="diamond", colors=LOOP_COLORS),
        "stroke_order": design_stroke_order(d),
        "overlay": overlay,
        "warnings": warn,
    })


@app.route("/analyze")
def analyze_page():
    """Serve the analyzer page."""
    return render_template("analyze.html")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Analyze an uploaded Kolam image and rebuild it with our own engine.

    multipart/form-data: file=<image>, method=cnn_v2|template
    The reconstruction is drawn by the rule engine from the recovered tile grid;
    nothing is generated by an image model.
    """
    from analyzer.pipeline import analyze
    from kolam.generator import _build_stroke_order
    from kolam.symmetry import detect_symmetry

    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"success": False, "error": "No image uploaded."}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in _ALLOWED_EXT:
        return jsonify({"success": False, "error": f"Unsupported file type {ext!r}."}), 400
    style = request.form.get("style", "sikku")
    if style not in ("sikku", "square"):
        return jsonify({"success": False, "error": f"Unknown style {style!r}."}), 400
    method = request.form.get("method", "cnn_v2")
    if method not in _ANALYZE_METHODS:
        return jsonify({"success": False, "error": f"Unknown method {method!r}."}), 400

    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    tmp.close()
    try:
        f.save(tmp.name)
        crop = request.form.get("crop", "").strip()
        if crop:
            try:
                cx, cy, cw, ch = [int(float(v)) for v in crop.split(",")]
            except ValueError:
                return jsonify({"success": False, "error": "Invalid crop box."}), 400
            full = cv2.imread(tmp.name)
            if full is None:
                raise ValueError("not a readable image")
            H_, W_ = full.shape[:2]
            cx, cy = max(0, cx), max(0, cy)
            cw, ch = min(cw, W_ - cx), min(ch, H_ - cy)
            if cw < 40 or ch < 40:
                return jsonify({"success": False, "error": "The selected area is too small."}), 400
            cv2.imwrite(tmp.name, full[cy:cy + ch, cx:cx + cw])
        if style == "sikku":
            return _analyze_sikku_response(tmp.name)
        with _ANALYZE_LOCK:
            result = analyze(tmp.name, method=method)
    except Exception as e:                                   # unreadable / corrupt image etc.
        return jsonify({"success": False, "error": f"Could not analyze image: {e}"}), 422
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    overlay = _debug_overlay(result)
    if result.grid_rows < 2 or not result.predicted_tiles:
        return jsonify({
            "success": False, "overlay": overlay,
            "dots_found": int(result.dot_detection.dot_count) if result.dot_detection else 0,
            "error": "Could not find a regular dot grid. Use a clear, front-on image "
                     "where the pulli dots are visible.",
        })

    spacing = 60
    grid = KolamGrid(rows=result.grid_rows, cols=result.grid_cols,
                     tiles=result.predicted_tiles, spacing=spacing)
    loops = trace_all_loops(grid)
    grid.loops = loops
    from kolam.tracer import split_loops
    open_strokes, closed_loops = split_loops(grid, loops)
    sym = detect_symmetry(grid).value
    val = validate(grid)

    low = []
    for r, row in enumerate(result.tile_confidences):
        for c, conf in enumerate(row):
            if conf < LOW_CONF:
                low.append({"cell": [r, c], "tile": result.predicted_tiles[r][c].value,
                            "confidence": round(conf, 3)})

    return jsonify({
        "success": True,
        "method": method,
        "grid_size": f"{result.grid_rows}x{result.grid_cols}",
        "symmetry": sym,
        "loops": len(loops),
        "open_strokes": len(open_strokes),
        "closed_loops": len(closed_loops),
        "valid": bool(val.is_valid),
        "mean_confidence": round(result.mean_confidence, 3),
        "low_confidence_cells": low,
        "lattice_rotation_deg": round(result.lattice.rotation_deg, 2) if result.lattice else None,
        "dots_found": int(result.dot_detection.dot_count),
        "tiles": grid.to_symbol_grid(),
        "svg": _generate_svg(grid, spacing),
        "stroke_order": _build_stroke_order(grid, loops),
        "overlay": overlay,
    })


# ─────────────────────────────────────────────
# Proper Kolam generator (closed border, every dot enclosed)
# ─────────────────────────────────────────────

@app.route("/api/kolam", methods=["POST"])
def api_kolam():
    """Generate a closed, symmetric kolam (rings around dots linked by crossings).

    JSON: size (cells per side, even, 4-16), symmetry, target_loops (opt), seed (opt),
          orientation ("diamond"|"square"), shape, avoid (opt: fingerprints already shown)

    Without a seed a new random one is drawn and a design not listed in "avoid" is
    returned. With a seed the same design is always returned and "avoid" is ignored.
    Uses kolam.closed: extended tile grid + closed border + every-dot-enclosed rule.
    """
    from kolam.closed import (generate_design, design_to_svg, design_stroke_order, SYMMETRIES,
                              all_designs, design_fingerprint)
    data = request.get_json(silent=True) or {}
    try:
        size = int(data.get("size", 8))
        symmetry = data.get("symmetry", "4-fold")
        target = data.get("target_loops")
        target = int(target) if target not in (None, "") else None
        seed = data.get("seed")
        seed = int(seed) if seed not in (None, "") else None
        orientation = data.get("orientation", "diamond")
        shape = data.get("shape", "diamond")
        avoid = data.get("avoid") or []
        if not isinstance(avoid, list):
            raise ValueError
        avoid = {str(a) for a in avoid[-500:]}
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Invalid parameters."}), 400
    if symmetry not in SYMMETRIES or orientation not in ("diamond", "square") or shape not in ("diamond", "square"):
        return jsonify({"success": False, "error": "Unknown symmetry, shape or orientation."}), 400
    if size < 4 or size > 16 or size % 2:
        return jsonify({"success": False, "error": "Size must be an even number from 4 to 16."}), 400
    budget = min(1.5 + 0.2 * size, 5.0)
    user_seed = seed is not None

    def make(s):
        return generate_design(size, symmetry, target_loops=target, seed=s, time_budget=budget,
                               lattice="checker", shape=shape)

    try:
        if user_seed:
            d = make(seed)
            fp = design_fingerprint(d) if d else None
        else:
            pool = all_designs(size, symmetry, target, shape)    # None = too large to enumerate
            d = fp = None
            exhausted = bool(pool) and all(design_fingerprint(x) in avoid for x in pool)
            if not exhausted:
                # Picking from a cached pool is instant; a fresh search takes seconds.
                for _ in range(3 if pool is None else 5000):
                    seed = secrets.randbelow(2 ** 31)
                    cand = make(seed)
                    if cand is None:
                        if pool is not None:
                            break
                        continue
                    cand_fp = design_fingerprint(cand)
                    if cand_fp not in avoid:
                        d, fp = cand, cand_fp
                        break
                    exhausted = True
            if d is None and exhausted:
                count = len(pool) if pool is not None else None
                msg = (f"All {count} different design(s) possible with these settings have been shown."
                       if count else "No new design was found with these settings.")
                return jsonify({"success": False, "code": "no_new_design", "distinct_designs": count,
                                "error": msg + " Change the size, symmetry, shape or loop count for more."})
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    if d is None:
        msg = "No valid design found"
        if target is not None:
            msg += f" with exactly {target} loop(s) for this symmetry and size (symmetric designs keep a separate ring around the centre dot, so try more loops or no symmetry)"
        return jsonify({"success": False, "error": msg + "."}), 422
    return jsonify({
        "success": True,
        "svg": design_to_svg(d, orientation=orientation, colors=LOOP_COLORS),
        "stroke_order": design_stroke_order(d),
        "grid_size": f"{len(d.dots)} dots, {len(d.cells)} cells ({shape} shape)",
        "symmetry": symmetry,
        "loops": len(d.loops),
        "time": round(d.seconds, 1),
        "curved_fraction": round(d.curved_fraction, 2),
        "seed": seed,
        "fingerprint": fp,
    })


if __name__ == "__main__":
    app.run(debug=debug_enabled(), port=5000)
