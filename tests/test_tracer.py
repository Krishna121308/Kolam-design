"""
test_tracer.py — Tests for the loop tracing algorithm.

Verified invariants (for any tile assignment on any grid):
  - Every loop is closed
  - total_steps = 4 × number_of_cells
    (each cell has 4 ports; boundary reflections mean each port is entered
     once AND exited once across all traversal steps)
  - Each (cell, port) pair appears exactly twice: once as enter, once as exit
"""

import random
import pytest
from kolam.models import KolamGrid, TileType, Port
from kolam.tracer import trace_all_loops


class TestSingleCell:
    """2×2 dots = 1 cell — simplest possible case."""

    def test_cross_single_cell(self):
        grid = KolamGrid.from_symbols(2, 2, [["+"]])
        loops = trace_all_loops(grid)
        for loop in loops:
            assert loop.is_closed
        # 1 cell × 4 = 4 steps
        assert sum(lp.length for lp in loops) == 4

    def test_curve_a_single_cell(self):
        grid = KolamGrid.from_symbols(2, 2, [["/"]])
        loops = trace_all_loops(grid)
        for loop in loops:
            assert loop.is_closed
        assert sum(lp.length for lp in loops) == 4

    def test_curve_b_single_cell(self):
        grid = KolamGrid.from_symbols(2, 2, [["\\"]])
        loops = trace_all_loops(grid)
        for loop in loops:
            assert loop.is_closed
        assert sum(lp.length for lp in loops) == 4


class TestSmallGrids:
    def test_2x2_all_cross(self):
        grid = KolamGrid.from_symbols(3, 3, [["+", "+"], ["+", "+"]])
        loops = trace_all_loops(grid)
        for loop in loops:
            assert loop.is_closed
        # 4 cells × 4 = 16 steps
        assert sum(lp.length for lp in loops) == 16

    def test_2x2_checkerboard(self):
        grid = KolamGrid.from_symbols(3, 3, [["/", "\\"], ["\\", "/"]])
        loops = trace_all_loops(grid)
        for loop in loops:
            assert loop.is_closed
        assert sum(lp.length for lp in loops) == 16

    def test_3x3_all_curve_a(self):
        grid = KolamGrid.from_symbols(4, 4, [
            ["/", "/", "/"],
            ["/", "/", "/"],
            ["/", "/", "/"],
        ])
        loops = trace_all_loops(grid)
        for loop in loops:
            assert loop.is_closed
        # 9 cells × 4 = 36 steps
        assert sum(lp.length for lp in loops) == 36


class TestInvariants:
    """Mathematical invariants that must hold for ANY tile assignment."""

    @pytest.mark.parametrize("rows,cols", [(2, 2), (3, 3), (4, 4), (3, 5), (5, 3), (6, 6)])
    def test_total_traversals(self, rows, cols):
        """Total steps = 4 × number_of_cells."""
        random.seed(42)
        tiles = [
            [random.choice(list(TileType)) for _ in range(cols - 1)]
            for _ in range(rows - 1)
        ]
        grid = KolamGrid(rows=rows, cols=cols, tiles=tiles)
        loops = trace_all_loops(grid)
        total_cells = (rows - 1) * (cols - 1)
        total_steps = sum(lp.length for lp in loops)
        assert total_steps == 4 * total_cells, (
            f"Expected {4 * total_cells} steps, got {total_steps}"
        )

    @pytest.mark.parametrize("rows,cols", [(2, 2), (3, 3), (4, 4), (4, 5), (7, 7)])
    def test_all_loops_close(self, rows, cols):
        """Every loop must close for any tile assignment."""
        random.seed(123)
        tiles = [
            [random.choice(list(TileType)) for _ in range(cols - 1)]
            for _ in range(rows - 1)
        ]
        grid = KolamGrid(rows=rows, cols=cols, tiles=tiles)
        loops = trace_all_loops(grid)
        for loop in loops:
            assert loop.is_closed

    @pytest.mark.parametrize("rows,cols", [(2, 2), (3, 3), (4, 4), (5, 5)])
    def test_every_port_visited_twice(self, rows, cols):
        """Each (cell, port) appears exactly 2 times across all steps:
        once as enter_port and once as exit_port."""
        random.seed(999)
        tiles = [
            [random.choice(list(TileType)) for _ in range(cols - 1)]
            for _ in range(rows - 1)
        ]
        grid = KolamGrid(rows=rows, cols=cols, tiles=tiles)
        loops = trace_all_loops(grid)

        enter_count: dict[tuple, int] = {}
        exit_count: dict[tuple, int] = {}
        for loop in loops:
            for step in loop.path:
                ek = (step.cell_row, step.cell_col, step.enter_port.value)
                xk = (step.cell_row, step.cell_col, step.exit_port.value)
                enter_count[ek] = enter_count.get(ek, 0) + 1
                exit_count[xk] = exit_count.get(xk, 0) + 1

        # Each port is entered exactly once and exited exactly once
        total_cells = (rows - 1) * (cols - 1)
        assert len(enter_count) == 4 * total_cells
        assert len(exit_count) == 4 * total_cells
        for key, count in enter_count.items():
            assert count == 1, f"Port {key} entered {count} times"
        for key, count in exit_count.items():
            assert count == 1, f"Port {key} exited {count} times"
