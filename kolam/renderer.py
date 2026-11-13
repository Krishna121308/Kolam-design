"""
renderer.py — Matplotlib-based rendering for Kolam patterns.

WHAT: Draws a Kolam pattern as a figure with dots, curves, and grid lines.
WHY:  We need to SEE what the engine produces to verify correctness.
      Matplotlib is our Phase 1 quick renderer; Phase 4 will use SVG/Canvas.
HOW:  For each cell, draw the 2 curve segments defined by its tile type
      using Bézier curves (quadratic arcs). Draw dots as circles.

INPUT:  A KolamGrid (with or without traced loops).
OUTPUT: A matplotlib figure, optionally saved to a file.

CONNECTS TO: Phase 4 will replace this with SVG rendering for the web app.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath

from kolam.models import KolamGrid, TileType, Port
from kolam.lattice import get_cell_center, get_port_position


# ─────────────────────────────────────────────
# Color palette
# ─────────────────────────────────────────────
COLORS = {
    "background": "#1a1a2e",      # dark navy
    "dot":        "#e94560",      # coral red
    "curve":      "#f5f5f5",      # off-white
    "grid_line":  "#16213e",      # subtle grid
    "cell_label": "#0f3460",      # cell text
}

# Loop colors for multi-loop Kolams
LOOP_COLORS = [
    "#f5f5f5",   # white
    "#e94560",   # coral
    "#0f3460",   # deep blue
    "#00b4d8",   # cyan
    "#e9c46a",   # gold
    "#2a9d8f",   # teal
    "#e76f51",   # orange
    "#6a4c93",   # purple
]


def render(
    grid: KolamGrid,
    show_dots: bool = True,
    show_grid: bool = False,
    show_tile_labels: bool = False,
    color_by_loop: bool = True,
    line_width: float = 2.5,
    dot_size: float = 8.0,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Render a Kolam pattern using matplotlib.

    Args:
        grid: The KolamGrid to render.
        show_dots: Draw the pulli dots.
        show_grid: Draw faint cell boundary lines.
        show_tile_labels: Show tile type (+, /, \\) in each cell.
        color_by_loop: Color each loop differently (needs traced loops).
        line_width: Width of curve lines.
        dot_size: Radius of dot markers.
        figsize: Figure size in inches. Auto-calculated if None.
        title: Optional title string.
        save_path: If given, save the figure to this file path.

    Returns:
        The matplotlib Figure object.
    """
    spacing = grid.spacing

    # Auto figure size
    if figsize is None:
        w = grid.cols * spacing / 60 + 1
        h = grid.rows * spacing / 60 + 1
        figsize = (max(w, 4), max(h, 4))

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.set_facecolor(COLORS["background"])
    fig.patch.set_facecolor(COLORS["background"])

    # Set axis limits with padding
    pad = spacing * 0.5
    ax.set_xlim(-pad, (grid.cols - 1) * spacing + pad)
    ax.set_ylim((grid.rows - 1) * spacing + pad, -pad)  # y-axis inverted
    ax.set_aspect("equal")
    ax.axis("off")

    # ── Draw grid lines ──
    if show_grid:
        for r in range(grid.rows):
            y = r * spacing
            ax.axhline(y, color=COLORS["grid_line"], linewidth=0.5, alpha=0.3)
        for c in range(grid.cols):
            x = c * spacing
            ax.axvline(x, color=COLORS["grid_line"], linewidth=0.5, alpha=0.3)

    # ── Draw curves ──
    if grid.loops and color_by_loop:
        # Color each loop differently
        for loop in grid.loops:
            color = LOOP_COLORS[loop.loop_id % len(LOOP_COLORS)]
            for step in loop.path:
                _draw_curve_segment(
                    ax, step.cell_row, step.cell_col,
                    step.enter_port, step.exit_port,
                    spacing, color, line_width,
                )
    else:
        # Draw all curves in default color (from tile definitions)
        for r in range(grid.tile_rows):
            for c in range(grid.tile_cols):
                tile = grid.get_tile(r, c)
                _draw_tile_curves(ax, r, c, tile, spacing,
                                  COLORS["curve"], line_width)

    # ── Draw tile labels ──
    if show_tile_labels:
        for r in range(grid.tile_rows):
            for c in range(grid.tile_cols):
                cx, cy = get_cell_center(r, c, spacing)
                tile = grid.get_tile(r, c)
                ax.text(cx, cy, tile.value,
                        ha="center", va="center",
                        fontsize=10, color=COLORS["cell_label"],
                        fontweight="bold", alpha=0.6)

    # ── Draw dots ──
    if show_dots:
        for r in range(grid.rows):
            for c in range(grid.cols):
                x = c * spacing
                y = r * spacing
                dot = plt.Circle((x, y), dot_size / 2,
                                 color=COLORS["dot"], zorder=10)
                ax.add_patch(dot)

    # ── Title ──
    if title:
        ax.set_title(title, color="#f5f5f5", fontsize=14,
                     fontweight="bold", pad=15)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())

    return fig


def _draw_curve_segment(
    ax: plt.Axes,
    cell_row: int, cell_col: int,
    enter_port: Port, exit_port: Port,
    spacing: float, color: str, line_width: float,
) -> None:
    """Draw a single curve segment (one enter→exit connection in a cell).

    Uses quadratic Bézier curves for smooth arcs:
    - Straight connections (N↔S or W↔E): just a straight line
    - Curved connections (N↔E, N↔W, S↔E, S↔W): arc through cell center
    """
    p1 = get_port_position(cell_row, cell_col, enter_port.value, spacing)
    p2 = get_port_position(cell_row, cell_col, exit_port.value, spacing)
    center = get_cell_center(cell_row, cell_col, spacing)

    # Check if it's a straight or curved connection
    straight_pairs = {
        frozenset({Port.N, Port.S}),
        frozenset({Port.E, Port.W}),
    }
    pair = frozenset({enter_port, exit_port})

    if pair in straight_pairs:
        # Straight line
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                color=color, linewidth=line_width,
                solid_capstyle="round", zorder=5)
    else:
        # Quadratic Bézier curve through cell center
        _draw_bezier(ax, p1, center, p2, color, line_width)


def _draw_bezier(
    ax: plt.Axes,
    p1: tuple[float, float],
    control: tuple[float, float],
    p2: tuple[float, float],
    color: str, line_width: float,
) -> None:
    """Draw a quadratic Bézier curve from p1 to p2 with a control point."""
    verts = [p1, control, p2]
    codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
    path = MplPath(verts, codes)
    patch = mpatches.FancyArrowPatch(
        path=path,
        arrowstyle="-",
        color=color,
        linewidth=line_width,
        capstyle="round",
        zorder=5,
    )
    ax.add_patch(patch)


def _draw_tile_curves(
    ax: plt.Axes,
    cell_row: int, cell_col: int,
    tile: TileType, spacing: float,
    color: str, line_width: float,
) -> None:
    """Draw both curve segments of a tile (without loop info).

    Each tile has 2 curve segments connecting pairs of ports.
    """
    from kolam.models import TILE_PAIRINGS

    # Get the 2 unique connections for this tile
    pairings = TILE_PAIRINGS[tile]
    drawn: set[frozenset[Port]] = set()

    for enter, exit_p in pairings.items():
        pair = frozenset({enter, exit_p})
        if pair not in drawn:
            drawn.add(pair)
            _draw_curve_segment(
                ax, cell_row, cell_col,
                enter, exit_p,
                spacing, color, line_width,
            )
