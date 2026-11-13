"""
validator.py — Validation checks for Kolam patterns.

WHAT: Checks whether a KolamGrid is a valid Kolam.
WHY:  The generator needs to know if a tile assignment produces a valid
      Kolam. The analyzer needs to verify reconstructions.
HOW:  Run the tracer, then check four properties:
      1. All loops are closed (guaranteed by mirror-curve math)
      2. All dots are enclosed by curves
      3. No illegal crossings (enforced by the tile model)
      4. All cells are used (every cell has curves passing through)

INPUT:  A KolamGrid (tiles must be assigned).
OUTPUT: A ValidationResult with pass/fail for each check.
"""

from __future__ import annotations

from dataclasses import dataclass
from kolam.models import KolamGrid, Port
from kolam.tracer import trace_all_loops


@dataclass
class ValidationResult:
    """Result of validating a Kolam pattern."""
    all_loops_closed: bool = False
    all_dots_enclosed: bool = False
    no_illegal_crossings: bool = True  # always True with our tile model
    all_cells_used: bool = False
    loop_count: int = 0

    @property
    def is_valid(self) -> bool:
        """A Kolam is valid if all checks pass."""
        return (self.all_loops_closed
                and self.all_dots_enclosed
                and self.no_illegal_crossings
                and self.all_cells_used)

    def to_dict(self) -> dict:
        return {
            "is_valid": self.is_valid,
            "all_loops_closed": self.all_loops_closed,
            "all_dots_enclosed": self.all_dots_enclosed,
            "no_illegal_crossings": self.no_illegal_crossings,
            "all_cells_used": self.all_cells_used,
            "loop_count": self.loop_count,
        }

    def __str__(self) -> str:
        status = "✅ VALID" if self.is_valid else "❌ INVALID"
        lines = [
            f"Validation: {status}",
            f"  Loops closed:       {'✅' if self.all_loops_closed else '❌'}",
            f"  Dots enclosed:      {'✅' if self.all_dots_enclosed else '❌'}",
            f"  No illegal crosses: {'✅' if self.no_illegal_crossings else '❌'}",
            f"  All cells used:     {'✅' if self.all_cells_used else '❌'}",
            f"  Loop count:         {self.loop_count}",
        ]
        return "\n".join(lines)


def validate(grid: KolamGrid) -> ValidationResult:
    """Run all validation checks on a KolamGrid.

    Steps:
    1. Trace all loops (this also fills grid.loops)
    2. Check that every loop is closed
    3. Check that every cell is traversed
    4. Check that every interior dot is enclosed
       (A dot is "enclosed" if all 4 surrounding cells have curves
        passing adjacent to it — which happens when all cells are used.)

    Args:
        grid: A KolamGrid with tiles assigned.

    Returns:
        A ValidationResult object.
    """
    result = ValidationResult()

    # Step 1: Trace loops
    loops = trace_all_loops(grid)
    grid.loops = loops
    result.loop_count = len(loops)

    # Step 2: Check all loops are closed
    result.all_loops_closed = all(loop.is_closed for loop in loops)

    # Step 3: Check all cells are used
    # Every cell should appear in at least one loop traversal.
    # Actually, every cell is traversed EXACTLY twice (2 curve segments per cell,
    # since each tile pairs 4 ports into 2 connections).
    used_cells: set[tuple[int, int]] = set()
    for loop in loops:
        for step in loop.path:
            used_cells.add((step.cell_row, step.cell_col))

    total_cells = grid.tile_rows * grid.tile_cols
    result.all_cells_used = len(used_cells) == total_cells

    # Step 4: Check all dots are enclosed
    # An interior dot (r, c) where 0 < r < rows-1 and 0 < c < cols-1
    # is enclosed if all 4 surrounding cells are used.
    # Border dots are enclosed by boundary reflection.
    result.all_dots_enclosed = _check_dots_enclosed(grid, used_cells)

    # Step 5: Illegal crossings — impossible with our 3-tile model
    # Each tile defines exactly 2 non-crossing curve segments.
    result.no_illegal_crossings = True

    return result


def _check_dots_enclosed(
    grid: KolamGrid,
    used_cells: set[tuple[int, int]],
) -> bool:
    """Check that every dot in the grid is enclosed by curves.

    A dot at position (r, c) in the dot grid is surrounded by up to 4 cells:
      - Cell (r-1, c-1): top-left
      - Cell (r-1, c):   top-right
      - Cell (r, c-1):   bottom-left
      - Cell (r, c):     bottom-right

    For interior dots, all 4 cells must be used.
    For border/corner dots, only the cells that exist must be used.

    If all cells are used (result.all_cells_used == True), then all dots
    are automatically enclosed. This check is mostly relevant if we later
    allow empty cells.
    """
    for r in range(grid.rows):
        for c in range(grid.cols):
            # Find all cells adjacent to this dot
            adjacent_cells = []
            for dr, dc in [(-1, -1), (-1, 0), (0, -1), (0, 0)]:
                cr, cc = r + dr, c + dc
                if 0 <= cr < grid.tile_rows and 0 <= cc < grid.tile_cols:
                    adjacent_cells.append((cr, cc))

            # All adjacent cells must be used
            for cell in adjacent_cells:
                if cell not in used_cells:
                    return False

    return True
