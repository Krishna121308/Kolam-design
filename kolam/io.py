"""
io.py — Save and load Kolam patterns as JSON.

WHAT: Serialize/deserialize KolamGrid objects to/from the JSON format
      defined in the Phase 0 spec.
WHY:  We need to save generated Kolams, load them for analysis, and
      create dataset metadata files.
HOW:  Convert KolamGrid ↔ dict ↔ JSON string/file.

INPUT:  KolamGrid object or JSON file path.
OUTPUT: JSON file/string or KolamGrid object.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from kolam.models import KolamGrid, TileType


def kolam_to_dict(grid: KolamGrid) -> dict[str, Any]:
    """Convert a KolamGrid to the spec-defined JSON dict format.

    Returns a dict matching the schema in SPEC.md Section 2.
    """
    return {
        "version": "1.0",
        "name": grid.name,
        "grid": {
            "rows": grid.rows,
            "cols": grid.cols,
            "spacing": grid.spacing,
            "grid_type": grid.grid_type,
        },
        "tiles": grid.to_symbol_grid(),
        "symmetry": {
            "type": grid.symmetry_type,
        },
        "loops": [loop.to_dict() for loop in grid.loops],
        "loop_count": grid.loop_count,
        "is_valid": all(loop.is_closed for loop in grid.loops) if grid.loops else False,
        "metadata": {
            "source": "engine",
            "created_at": datetime.now().isoformat(),
            "engine_version": "0.1.0",
        },
    }


def dict_to_kolam(data: dict[str, Any]) -> KolamGrid:
    """Create a KolamGrid from a spec-format JSON dict.

    Note: this restores the tile grid but NOT the traced loops.
    Call trace_all_loops() on the result to re-trace.
    """
    g = data["grid"]
    grid = KolamGrid.from_symbols(
        rows=g["rows"],
        cols=g["cols"],
        symbol_grid=data["tiles"],
        spacing=g.get("spacing", 60.0),
        grid_type=g.get("grid_type", "square"),
        name=data.get("name", ""),
    )
    if "symmetry" in data:
        grid.symmetry_type = data["symmetry"].get("type", "none")
    return grid


def save_kolam(grid: KolamGrid, filepath: str | Path) -> None:
    """Save a KolamGrid to a JSON file.

    Args:
        grid: The KolamGrid to save.
        filepath: Output file path (e.g., "output/my_kolam.json").
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    data = kolam_to_dict(grid)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_kolam(filepath: str | Path) -> KolamGrid:
    """Load a KolamGrid from a JSON file.

    Args:
        filepath: Path to a Kolam JSON file.

    Returns:
        A KolamGrid object (loops not traced — call trace_all_loops).
    """
    filepath = Path(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return dict_to_kolam(data)
