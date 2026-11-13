"""
lattice.py — Dot lattice (pulli grid) generation.

WHAT: Generates the (x, y) positions of dots in a Kolam grid.
WHY:  The dot positions are needed for rendering and for the analyzer
      (to know where to look for dots in an image).
HOW:  Simple arithmetic — dot (r, c) is at position (c * spacing, r * spacing).

INPUT:  rows, cols, spacing
OUTPUT: 2D numpy array of shape (rows, cols, 2) containing (x, y) positions.
"""

from __future__ import annotations

import numpy as np


def generate_square_lattice(
    rows: int,
    cols: int,
    spacing: float = 60.0,
    origin: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Generate dot positions for a square pulli grid.

    Args:
        rows: Number of dot rows.
        cols: Number of dot columns.
        spacing: Distance between adjacent dots.
        origin: (x, y) offset for the top-left dot.

    Returns:
        numpy array of shape (rows, cols, 2) where result[r][c] = (x, y).

    Example:
        >>> dots = generate_square_lattice(3, 3, spacing=60)
        >>> dots[0, 0]  # top-left dot
        array([0., 0.])
        >>> dots[1, 2]  # row 1, col 2
        array([120.,  60.])
    """
    if rows < 2 or cols < 2:
        raise ValueError(f"Need at least 2×2 dots, got {rows}×{cols}")

    ox, oy = origin
    # Create coordinate grids
    xs = np.arange(cols, dtype=float) * spacing + ox
    ys = np.arange(rows, dtype=float) * spacing + oy
    # Combine into (rows, cols, 2) array
    grid_x, grid_y = np.meshgrid(xs, ys)
    dots = np.stack([grid_x, grid_y], axis=-1)
    return dots


def get_cell_center(
    cell_row: int,
    cell_col: int,
    spacing: float = 60.0,
    origin: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Get the (x, y) center of a cell in the tile grid.

    Cell (r, c) is bounded by dots (r, c), (r, c+1), (r+1, c), (r+1, c+1).
    Its center is at ((c + 0.5) * spacing, (r + 0.5) * spacing).

    Args:
        cell_row: Row index in the tile grid.
        cell_col: Column index in the tile grid.
        spacing: Distance between adjacent dots.
        origin: (x, y) offset for the top-left dot.

    Returns:
        (x, y) position of the cell center.
    """
    ox, oy = origin
    x = (cell_col + 0.5) * spacing + ox
    y = (cell_row + 0.5) * spacing + oy
    return (x, y)


def get_port_position(
    cell_row: int,
    cell_col: int,
    port: str,
    spacing: float = 60.0,
    origin: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Get the (x, y) position of a specific port on a cell.

    Ports are at the midpoints of cell edges:
        N = top edge midpoint
        E = right edge midpoint
        S = bottom edge midpoint
        W = left edge midpoint

    Args:
        cell_row, cell_col: Cell position in the tile grid.
        port: One of "N", "E", "S", "W".
        spacing: Distance between adjacent dots.
        origin: (x, y) offset for the top-left dot.

    Returns:
        (x, y) position of the port.
    """
    cx, cy = get_cell_center(cell_row, cell_col, spacing, origin)
    half = spacing / 2.0
    offsets = {
        "N": (0, -half),
        "S": (0,  half),
        "E": ( half, 0),
        "W": (-half, 0),
    }
    if port not in offsets:
        raise ValueError(f"Unknown port '{port}', use N/E/S/W")
    dx, dy = offsets[port]
    return (cx + dx, cy + dy)
