"""
generator.py — Kolam pattern generator with goal search.

WHAT: Generate valid Kolam patterns given constraints:
      - Grid size (rows × cols dots)
      - Symmetry type (none, 2-fold, 4-fold, 8-fold)
      - Target loop count (1 = single-stroke, or any specific number)
WHY:  The generator is Mode 1 of the project — the main deliverable.
      It creates new Kolams that obey design rules.
HOW:  1. Compute the fundamental region for the chosen symmetry
      2. Randomly assign tiles to fundamental region cells
      3. Propagate using symmetry
      4. Trace loops and count them
      5. If loop count matches target → success!
      6. If not → retry with a different random assignment
      Strategy: pure random search first (fast for small grids),
      with optional backtracking for harder targets.

INPUT:  Grid size, symmetry, target loop count, random seed.
OUTPUT: A valid KolamGrid with traced loops and stroke order.

CONNECTS TO: Phase 4 (web API serves generator results)
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Optional

from kolam.models import KolamGrid, TileType, Loop
from kolam.tracer import trace_all_loops
from kolam.validator import validate
from kolam.symmetry import (
    SymmetryType, get_fundamental_region, apply_symmetry,
    check_symmetry,
)


@dataclass
class GeneratorConfig:
    """Configuration for the Kolam generator."""
    rows: int = 5               # Dot grid rows
    cols: int = 5               # Dot grid columns
    symmetry: SymmetryType = SymmetryType.FOURFOLD
    target_loops: Optional[int] = None  # None = any valid, 1 = single-stroke
    max_attempts: int = 10000   # Max random tries
    seed: Optional[int] = None  # Random seed for reproducibility
    spacing: float = 60.0       # Dot spacing for rendering

    def __post_init__(self):
        if self.rows < 2 or self.cols < 2:
            raise ValueError(f"Need at least 2×2 dots, got {self.rows}×{self.cols}")
        if self.symmetry in (SymmetryType.FOURFOLD, SymmetryType.FULL):
            if (self.rows - 1) != (self.cols - 1):
                raise ValueError(
                    f"4-fold/full symmetry requires square tile grid. "
                    f"{self.rows}×{self.cols} dots → "
                    f"{self.rows-1}×{self.cols-1} tile grid (not square)"
                )


@dataclass
class GeneratorResult:
    """Result of a generation attempt."""
    success: bool
    grid: Optional[KolamGrid] = None
    attempts: int = 0
    time_seconds: float = 0.0
    stroke_order: list[list[dict]] = field(default_factory=list)

    def __str__(self) -> str:
        if self.success:
            loops = self.grid.loop_count if self.grid else 0
            return (f"Generated in {self.attempts} attempts "
                    f"({self.time_seconds:.2f}s): "
                    f"{loops} loop(s)")
        else:
            return (f"Failed after {self.attempts} attempts "
                    f"({self.time_seconds:.2f}s)")


def generate(config: GeneratorConfig) -> GeneratorResult:
    """Generate a Kolam pattern matching the given configuration.

    Strategy:
    1. Get the fundamental region for the symmetry
    2. For each attempt:
       a. Randomly assign tiles to fundamental cells
       b. Propagate symmetry to fill entire grid
       c. Trace loops
       d. Check if loop count matches target (if specified)
       e. If match → return success

    Args:
        config: Generator configuration.

    Returns:
        GeneratorResult with the generated grid (or failure info).
    """
    rng = random.Random(config.seed)
    tile_choices = list(TileType)
    tr = config.rows - 1
    tc = config.cols - 1
    fund = get_fundamental_region(tr, tc, config.symmetry)

    start_time = time.time()

    for attempt in range(1, config.max_attempts + 1):
        # Step 1: Create a grid with random tiles in fundamental region
        tiles = [[TileType.CROSS] * tc for _ in range(tr)]
        grid = KolamGrid(
            rows=config.rows, cols=config.cols,
            tiles=tiles, spacing=config.spacing,
        )

        # Step 2: Assign random tiles to fundamental region
        for r, c in fund:
            grid.set_tile(r, c, rng.choice(tile_choices))

        # Step 3: Propagate symmetry
        apply_symmetry(grid, config.symmetry)

        # Step 4: Trace loops
        loops = trace_all_loops(grid)
        grid.loops = loops

        # Step 5: Check target
        if config.target_loops is None or len(loops) == config.target_loops:
            elapsed = time.time() - start_time
            grid.name = (f"kolam_{config.rows}x{config.cols}_"
                         f"{config.symmetry.value}_"
                         f"{len(loops)}loops")
            grid.symmetry_type = config.symmetry.value

            # Build stroke order
            stroke_order = _build_stroke_order(grid, loops)

            return GeneratorResult(
                success=True,
                grid=grid,
                attempts=attempt,
                time_seconds=elapsed,
                stroke_order=stroke_order,
            )

    elapsed = time.time() - start_time
    return GeneratorResult(
        success=False,
        attempts=config.max_attempts,
        time_seconds=elapsed,
    )


def generate_many(config: GeneratorConfig, count: int = 10) -> list[GeneratorResult]:
    """Generate multiple distinct Kolam patterns.

    Args:
        config: Base configuration (seed will be varied).
        count: Number of patterns to generate.

    Returns:
        List of successful GeneratorResults.
    """
    results = []
    base_seed = config.seed if config.seed is not None else 0

    for i in range(count * 10):  # Try extra to get enough successes
        cfg = GeneratorConfig(
            rows=config.rows, cols=config.cols,
            symmetry=config.symmetry,
            target_loops=config.target_loops,
            max_attempts=config.max_attempts // 10,
            seed=base_seed + i,
            spacing=config.spacing,
        )
        result = generate(cfg)
        if result.success:
            # Check it's not a duplicate
            new_tiles = result.grid.to_symbol_grid()
            is_dup = any(
                r.grid.to_symbol_grid() == new_tiles
                for r in results
            )
            if not is_dup:
                results.append(result)
                if len(results) >= count:
                    break

    return results


# ─────────────────────────────────────────────
# Stroke Order (step-by-step drawing instructions)
# ─────────────────────────────────────────────

def _build_stroke_order(grid: KolamGrid, loops: list[Loop]) -> list[list[dict]]:
    """Build step-by-step drawing instructions from traced loops.

    Each loop becomes a list of drawing steps. Each step tells you:
    - Which cell you're in
    - The curve segment to draw (from port to port)
    - The (x, y) coordinates to draw between

    Returns:
        List of loops, each containing a list of step dicts.
    """
    from kolam.lattice import get_port_position, get_cell_center

    stroke_order = []

    for loop in loops:
        loop_steps = []
        for i, step in enumerate(loop.path):
            start_pos = get_port_position(
                step.cell_row, step.cell_col,
                step.enter_port.value, grid.spacing,
            )
            end_pos = get_port_position(
                step.cell_row, step.cell_col,
                step.exit_port.value, grid.spacing,
            )
            center = get_cell_center(
                step.cell_row, step.cell_col, grid.spacing,
            )

            loop_steps.append({
                "step": i + 1,
                "cell": [step.cell_row, step.cell_col],
                "from_port": step.enter_port.value,
                "to_port": step.exit_port.value,
                "from_xy": list(start_pos),
                "to_xy": list(end_pos),
                "control_xy": list(center),
                "instruction": _describe_step(step),
            })

        stroke_order.append(loop_steps)

    return stroke_order


def _describe_step(step) -> str:
    """Generate a human-readable instruction for a drawing step."""
    from kolam.models import Port

    directions = {
        Port.N: "top",
        Port.S: "bottom",
        Port.E: "right",
        Port.W: "left",
    }
    enter = directions[step.enter_port]
    exit_ = directions[step.exit_port]

    # Determine curve type
    straight = {frozenset({Port.N, Port.S}), frozenset({Port.E, Port.W})}
    pair = frozenset({step.enter_port, step.exit_port})

    if pair in straight:
        curve_type = "straight through"
    else:
        curve_type = "curve"

    return (f"Enter cell ({step.cell_row},{step.cell_col}) from {enter}, "
            f"{curve_type} to {exit_}")
