"""
models.py — Core data structures for the Kolam engine.

This file defines the fundamental types used everywhere:
  - TileType: the 3 possible tiles (CROSS, CURVE_A, CURVE_B)
  - Port: the 4 directions a curve can enter/exit a cell (N, E, S, W)
  - TILE_PAIRINGS: how each tile connects its ports
  - KolamGrid: the complete representation of a Kolam pattern
  - Loop: a single traced closed curve

WHY these choices:
  - Enums prevent typos (you can't accidentally write "X" instead of "+")
  - Dataclasses give us __repr__, __eq__, and type hints for free
  - TILE_PAIRINGS is the single source of truth for tile behavior
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ─────────────────────────────────────────────
# 1. Tile Types
# ─────────────────────────────────────────────

class TileType(Enum):
    """The 3 possible curve tiles in a cell.

    Each cell has 4 ports (N, E, S, W). A tile pairs them into 2 connections.
    With 4 ports, there are exactly 3 perfect matchings (pairings).

    Visual intuition (looking at a single cell):

        CROSS (+):     CURVE_A (/):    CURVE_B (\\):
           |              ╭──           ──╮
        ───┼───          │    →         ←    │
           |              ╰──           ──╯
        N↔S, W↔E        N↔E, S↔W       N↔W, S↔E
    """
    CROSS   = "+"
    CURVE_A = "/"
    CURVE_B = "\\"


class Port(Enum):
    """The 4 edge midpoints of a cell where curves enter/exit."""
    N = "N"  # top
    E = "E"  # right
    S = "S"  # bottom
    W = "W"  # left


# ─────────────────────────────────────────────
# 2. Tile Pairings (the core lookup table)
# ─────────────────────────────────────────────

TILE_PAIRINGS: dict[TileType, dict[Port, Port]] = {
    TileType.CROSS: {
        Port.N: Port.S,
        Port.S: Port.N,
        Port.W: Port.E,
        Port.E: Port.W,
    },
    TileType.CURVE_A: {
        Port.N: Port.E,
        Port.E: Port.N,
        Port.S: Port.W,
        Port.W: Port.S,
    },
    TileType.CURVE_B: {
        Port.N: Port.W,
        Port.W: Port.N,
        Port.S: Port.E,
        Port.E: Port.S,
    },
}

# Opposite port — used for moving between cells
OPPOSITE_PORT: dict[Port, Port] = {
    Port.N: Port.S,
    Port.S: Port.N,
    Port.E: Port.W,
    Port.W: Port.E,
}

# Direction deltas — how to move to the neighboring cell
# If we exit through Port.N, we move row-1 (up); enter the neighbor through Port.S
PORT_DELTA: dict[Port, tuple[int, int]] = {
    Port.N: (-1,  0),  # move up one row
    Port.S: ( 1,  0),  # move down one row
    Port.E: ( 0,  1),  # move right one column
    Port.W: ( 0, -1),  # move left one column
}


# ─────────────────────────────────────────────
# 3. Loop (a single traced curve)
# ─────────────────────────────────────────────

@dataclass
class TraversalStep:
    """One step in a loop: entering a cell through one port, exiting another."""
    cell_row: int
    cell_col: int
    enter_port: Port
    exit_port: Port

    def to_dict(self) -> dict:
        return {
            "cell": [self.cell_row, self.cell_col],
            "enter_port": self.enter_port.value,
            "exit_port": self.exit_port.value,
        }


@dataclass
class Loop:
    """A single closed curve traced through the tile grid."""
    loop_id: int
    path: list[TraversalStep] = field(default_factory=list)
    is_closed: bool = False

    @property
    def length(self) -> int:
        """Number of cell traversals in this loop."""
        return len(self.path)

    def to_dict(self) -> dict:
        return {
            "id": self.loop_id,
            "path": [step.to_dict() for step in self.path],
            "is_closed": self.is_closed,
            "length": self.length,
        }


# ─────────────────────────────────────────────
# 4. KolamGrid (the complete Kolam)
# ─────────────────────────────────────────────

@dataclass
class KolamGrid:
    """Complete representation of a Kolam pattern.

    Attributes:
        rows: Number of dot rows in the pulli grid.
        cols: Number of dot columns in the pulli grid.
        tiles: 2D list of TileType, size (rows-1) × (cols-1).
               tiles[r][c] is the tile in the cell bounded by dots
               (r,c), (r,c+1), (r+1,c), (r+1,c+1).
        spacing: Visual distance between adjacent dots (for rendering).
        grid_type: "square" (Phase 1) or "diagonal" (Phase 2).
        name: Optional human-readable name.
        loops: Traced loops (filled in by the tracer).
        symmetry_type: Detected or specified symmetry label.
    """
    rows: int
    cols: int
    tiles: list[list[TileType]]
    spacing: float = 60.0
    grid_type: str = "square"
    name: str = ""
    loops: list[Loop] = field(default_factory=list)
    symmetry_type: str = "none"

    def __post_init__(self):
        """Validate that the tile grid dimensions are correct."""
        expected_rows = self.rows - 1
        expected_cols = self.cols - 1
        if len(self.tiles) != expected_rows:
            raise ValueError(
                f"Tile grid should have {expected_rows} rows "
                f"(dots={self.rows}), got {len(self.tiles)}"
            )
        for r, row in enumerate(self.tiles):
            if len(row) != expected_cols:
                raise ValueError(
                    f"Tile row {r} should have {expected_cols} columns "
                    f"(dots={self.cols}), got {len(row)}"
                )

    @property
    def tile_rows(self) -> int:
        """Number of rows in the tile grid."""
        return self.rows - 1

    @property
    def tile_cols(self) -> int:
        """Number of columns in the tile grid."""
        return self.cols - 1

    @property
    def loop_count(self) -> int:
        """Number of traced loops."""
        return len(self.loops)

    def get_tile(self, r: int, c: int) -> TileType:
        """Get tile at cell position (r, c) with bounds checking."""
        if not (0 <= r < self.tile_rows and 0 <= c < self.tile_cols):
            raise IndexError(f"Cell ({r},{c}) out of bounds for "
                             f"{self.tile_rows}×{self.tile_cols} grid")
        return self.tiles[r][c]

    def set_tile(self, r: int, c: int, tile: TileType) -> None:
        """Set tile at cell position (r, c)."""
        if not (0 <= r < self.tile_rows and 0 <= c < self.tile_cols):
            raise IndexError(f"Cell ({r},{c}) out of bounds")
        self.tiles[r][c] = tile

    @classmethod
    def from_symbols(cls, rows: int, cols: int,
                     symbol_grid: list[list[str]], **kwargs) -> KolamGrid:
        """Create a KolamGrid from a grid of symbol strings (+, /, \\).

        Example:
            grid = KolamGrid.from_symbols(3, 3, [
                ["/", "\\"],
                ["\\", "/"],
            ])
        """
        symbol_to_tile = {t.value: t for t in TileType}
        tiles = []
        for row in symbol_grid:
            tile_row = []
            for sym in row:
                if sym not in symbol_to_tile:
                    raise ValueError(f"Unknown tile symbol: '{sym}'. "
                                     f"Use +, /, or \\")
                tile_row.append(symbol_to_tile[sym])
            tiles.append(tile_row)
        return cls(rows=rows, cols=cols, tiles=tiles, **kwargs)

    def to_symbol_grid(self) -> list[list[str]]:
        """Convert tiles back to symbol strings for display/serialization."""
        return [[tile.value for tile in row] for row in self.tiles]

    def __str__(self) -> str:
        """Pretty-print the tile grid."""
        lines = [f"KolamGrid {self.rows}×{self.cols} dots, "
                 f"{self.tile_rows}×{self.tile_cols} cells:"]
        for row in self.tiles:
            lines.append("  " + " ".join(t.value for t in row))
        if self.loops:
            lines.append(f"  Loops: {self.loop_count}")
        return "\n".join(lines)
