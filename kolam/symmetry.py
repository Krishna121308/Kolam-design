"""
symmetry.py — Symmetry operations for Kolam patterns.

WHAT: Apply rotation and reflection symmetry to tile grids.
WHY:  Real Kolams are almost always symmetric (2-fold, 4-fold, 8-fold).
      The generator needs to create symmetric patterns efficiently by
      only assigning tiles in a "fundamental region" then propagating.
HOW:  Define transformation groups, map cell coordinates under each
      transform, and transform tile types accordingly.

KEY MATH:
  When you rotate a cell 90° clockwise:
    - CROSS (+) stays CROSS (it's rotationally symmetric)
    - CURVE_A (/) becomes CURVE_B (\) — the curve flips
    - CURVE_B (\) becomes CURVE_A (/) — the curve flips
  When you reflect horizontally (flip left-right):
    - CROSS stays CROSS
    - CURVE_A (/) becomes CURVE_B (backslash)
    - CURVE_B (backslash) becomes CURVE_A (/)
  When you reflect vertically (flip top-bottom):
    - Same as horizontal: A and B swap

  This means rotations and reflections BOTH swap CURVE_A and CURVE_B,
  while CROSS is invariant. This simplifies everything!

INPUT:  A KolamGrid + desired symmetry type
OUTPUT: A symmetry-verified KolamGrid, or a report of symmetry violations

CONNECTS TO: Phase 3 (generator uses this to create symmetric Kolams)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from kolam.models import KolamGrid, TileType


# ─────────────────────────────────────────────
# 1. Symmetry Types
# ─────────────────────────────────────────────

class SymmetryType(Enum):
    """Supported symmetry types for square grids."""
    NONE = "none"           # No symmetry constraint
    HORIZONTAL = "h"        # Reflection across horizontal axis
    VERTICAL = "v"          # Reflection across vertical axis
    TWOFOLD = "2-fold"      # 180° rotational symmetry
    FOURFOLD = "4-fold"     # 90° rotational symmetry (requires square grid)
    FULL = "8-fold"         # 4 rotations + 4 reflections (full dihedral D4)


# ─────────────────────────────────────────────
# 2. Tile Transformations
# ─────────────────────────────────────────────

def transform_tile(tile: TileType, rotation_90_count: int = 0,
                   reflect_h: bool = False, reflect_v: bool = False) -> TileType:
    """Transform a tile type under rotation and/or reflection.

    CROSS is invariant under all transforms.
    Any single rotation or reflection swaps CURVE_A ↔ CURVE_B.
    Two swaps cancel out (A→B→A).

    Args:
        tile: The original tile type.
        rotation_90_count: Number of 90° clockwise rotations (0-3).
        reflect_h: Whether to reflect horizontally (left-right).
        reflect_v: Whether to reflect vertically (top-bottom).

    Returns:
        The transformed tile type.
    """
    if tile == TileType.CROSS:
        return TileType.CROSS

    # Count total number of flips. Each rotation by 90° flips once.
    # Each reflection flips once. Even flips = no change, odd = swap.
    flip_count = (rotation_90_count % 4) + int(reflect_h) + int(reflect_v)

    if flip_count % 2 == 0:
        return tile  # Even flips: no change
    else:
        # Odd flips: swap A↔B
        return TileType.CURVE_B if tile == TileType.CURVE_A else TileType.CURVE_A


# ─────────────────────────────────────────────
# 3. Coordinate Transformations
# ─────────────────────────────────────────────

def rotate_cell_90cw(r: int, c: int, tile_rows: int, tile_cols: int) -> tuple[int, int]:
    """Rotate cell (r, c) by 90° clockwise within the tile grid.

    For a square grid (tile_rows == tile_cols == N):
      (r, c) → (c, N-1-r)

    Requires a square tile grid.
    """
    assert tile_rows == tile_cols, "90° rotation requires square tile grid"
    n = tile_rows
    return (c, n - 1 - r)


def rotate_cell_180(r: int, c: int, tile_rows: int, tile_cols: int) -> tuple[int, int]:
    """Rotate cell (r, c) by 180° within the tile grid.

    (r, c) → (tile_rows-1-r, tile_cols-1-c)

    Works for any grid dimensions.
    """
    return (tile_rows - 1 - r, tile_cols - 1 - c)


def reflect_cell_h(r: int, c: int, tile_rows: int, tile_cols: int) -> tuple[int, int]:
    """Reflect cell (r, c) horizontally (left-right).

    (r, c) → (r, tile_cols-1-c)
    """
    return (r, tile_cols - 1 - c)


def reflect_cell_v(r: int, c: int, tile_rows: int, tile_cols: int) -> tuple[int, int]:
    """Reflect cell (r, c) vertically (top-bottom).

    (r, c) → (tile_rows-1-r, c)
    """
    return (tile_rows - 1 - r, c)


def reflect_cell_diag_main(r: int, c: int, tile_rows: int, tile_cols: int) -> tuple[int, int]:
    """Reflect cell across the main diagonal (top-left to bottom-right).

    (r, c) → (c, r)

    Requires square tile grid.
    """
    assert tile_rows == tile_cols, "Diagonal reflection requires square tile grid"
    return (c, r)


def reflect_cell_diag_anti(r: int, c: int, tile_rows: int, tile_cols: int) -> tuple[int, int]:
    """Reflect cell across the anti-diagonal (top-right to bottom-left).

    (r, c) → (tile_cols-1-c, tile_rows-1-r)

    Requires square tile grid.
    """
    assert tile_rows == tile_cols, "Anti-diagonal reflection requires square tile grid"
    n = tile_rows
    return (n - 1 - c, n - 1 - r)


# ─────────────────────────────────────────────
# 4. Symmetry Orbit (all equivalent cells)
# ─────────────────────────────────────────────

def get_orbit(r: int, c: int, tile_rows: int, tile_cols: int,
              symmetry: SymmetryType) -> list[tuple[int, int, int, bool, bool]]:
    """Get the symmetry orbit of cell (r, c).

    Returns a list of (row, col, rotation_count, reflect_h, reflect_v) tuples
    for all cells that must have the same (transformed) tile.

    The first element is always the identity (r, c, 0, False, False).
    """
    orbit = [(r, c, 0, False, False)]
    tr, tc = tile_rows, tile_cols

    if symmetry == SymmetryType.NONE:
        return orbit

    if symmetry == SymmetryType.HORIZONTAL:
        # Add horizontal reflection
        rr, rc = reflect_cell_h(r, c, tr, tc)
        orbit.append((rr, rc, 0, True, False))

    elif symmetry == SymmetryType.VERTICAL:
        # Add vertical reflection
        rr, rc = reflect_cell_v(r, c, tr, tc)
        orbit.append((rr, rc, 0, False, True))

    elif symmetry == SymmetryType.TWOFOLD:
        # Add 180° rotation
        rr, rc = rotate_cell_180(r, c, tr, tc)
        orbit.append((rr, rc, 2, False, False))

    elif symmetry == SymmetryType.FOURFOLD:
        # 4 rotations: 0°, 90°, 180°, 270°
        assert tr == tc, "4-fold symmetry requires square tile grid"
        r1, c1 = rotate_cell_90cw(r, c, tr, tc)
        r2, c2 = rotate_cell_180(r, c, tr, tc)
        r3, c3 = rotate_cell_90cw(r2, c2, tr, tc)  # 270° = rotate 180° then 90°
        orbit.append((r1, c1, 1, False, False))
        orbit.append((r2, c2, 2, False, False))
        orbit.append((r3, c3, 3, False, False))

    elif symmetry == SymmetryType.FULL:
        # Full D4: 4 rotations + 4 reflections = 8 elements
        assert tr == tc, "Full symmetry requires square tile grid"
        n = tr
        r90, c90 = rotate_cell_90cw(r, c, tr, tc)
        r180, c180 = rotate_cell_180(r, c, tr, tc)
        r270, c270 = rotate_cell_90cw(r180, c180, tr, tc)

        rh, ch = reflect_cell_h(r, c, tr, tc)
        rv, cv = reflect_cell_v(r, c, tr, tc)
        rd, cd = reflect_cell_diag_main(r, c, tr, tc)
        ra, ca = reflect_cell_diag_anti(r, c, tr, tc)

        orbit = [
            (r, c, 0, False, False),         # identity
            (r90, c90, 1, False, False),      # 90° rotation
            (r180, c180, 2, False, False),    # 180° rotation
            (r270, c270, 3, False, False),    # 270° rotation
            (rh, ch, 0, True, False),         # horizontal reflection
            (rv, cv, 0, False, True),         # vertical reflection
            (rd, cd, 1, True, False),         # diagonal reflection (= rot90 + reflH)
            (ra, ca, 1, False, True),         # anti-diag reflection (= rot90 + reflV)
        ]

    # Remove duplicates (cells on symmetry axes map to themselves)
    seen = set()
    unique = []
    for item in orbit:
        key = (item[0], item[1])
        if key not in seen:
            seen.add(key)
            unique.append(item)

    return unique


# ─────────────────────────────────────────────
# 5. Fundamental Region
# ─────────────────────────────────────────────

def get_fundamental_region(tile_rows: int, tile_cols: int,
                           symmetry: SymmetryType) -> list[tuple[int, int]]:
    """Get the cells in the fundamental region for a given symmetry.

    The fundamental region is the smallest set of cells from which
    the entire grid can be reconstructed using symmetry operations.

    Returns:
        List of (row, col) cell positions in the fundamental region.
    """
    all_cells = set()
    fundamental = []

    for r in range(tile_rows):
        for c in range(tile_cols):
            if (r, c) not in all_cells:
                fundamental.append((r, c))
                # Mark all orbit members as covered
                orbit = get_orbit(r, c, tile_rows, tile_cols, symmetry)
                for item in orbit:
                    all_cells.add((item[0], item[1]))

    return fundamental


# ─────────────────────────────────────────────
# 6. Apply Symmetry (propagate from fundamental region)
# ─────────────────────────────────────────────

def apply_symmetry(grid: KolamGrid, symmetry: SymmetryType) -> KolamGrid:
    """Propagate tiles from the fundamental region using symmetry.

    For each cell in the fundamental region, compute the orbit under
    the symmetry group and set all orbit cells to the appropriately
    transformed tile.

    Args:
        grid: A KolamGrid with tiles set (at minimum in the fundamental region).
        symmetry: The symmetry type to apply.

    Returns:
        The same grid with tiles propagated by symmetry.
    """
    tr, tc = grid.tile_rows, grid.tile_cols
    fundamental = get_fundamental_region(tr, tc, symmetry)

    for r, c in fundamental:
        base_tile = grid.get_tile(r, c)
        orbit = get_orbit(r, c, tr, tc, symmetry)

        for or_, oc, rot, ref_h, ref_v in orbit:
            transformed = transform_tile(base_tile, rot, ref_h, ref_v)
            grid.set_tile(or_, oc, transformed)

    grid.symmetry_type = symmetry.value
    return grid


# ─────────────────────────────────────────────
# 7. Check Symmetry (verify a grid has claimed symmetry)
# ─────────────────────────────────────────────

@dataclass
class SymmetryCheckResult:
    """Result of checking whether a grid has a specific symmetry."""
    symmetry_type: SymmetryType
    is_symmetric: bool
    violations: list[str]

    def __str__(self) -> str:
        status = "SYMMETRIC" if self.is_symmetric else "NOT SYMMETRIC"
        s = f"{self.symmetry_type.value}: {status}"
        if self.violations:
            s += f" ({len(self.violations)} violations)"
            for v in self.violations[:5]:
                s += f"\n  - {v}"
            if len(self.violations) > 5:
                s += f"\n  ... and {len(self.violations) - 5} more"
        return s


def check_symmetry(grid: KolamGrid, symmetry: SymmetryType) -> SymmetryCheckResult:
    """Check whether a grid actually has the specified symmetry.

    For each cell in the fundamental region, verify that all orbit
    cells have the correctly transformed tile.

    Args:
        grid: The KolamGrid to check.
        symmetry: The symmetry to verify.

    Returns:
        A SymmetryCheckResult with is_symmetric and violation details.
    """
    tr, tc = grid.tile_rows, grid.tile_cols
    violations = []
    fundamental = get_fundamental_region(tr, tc, symmetry)

    for r, c in fundamental:
        base_tile = grid.get_tile(r, c)
        orbit = get_orbit(r, c, tr, tc, symmetry)

        for or_, oc, rot, ref_h, ref_v in orbit:
            if (or_, oc) == (r, c):
                continue  # Skip self
            expected = transform_tile(base_tile, rot, ref_h, ref_v)
            actual = grid.get_tile(or_, oc)
            if actual != expected:
                violations.append(
                    f"Cell ({r},{c})={base_tile.value} -> "
                    f"Cell ({or_},{oc}) expected {expected.value} "
                    f"got {actual.value} "
                    f"(rot={rot}, ref_h={ref_h}, ref_v={ref_v})"
                )

    return SymmetryCheckResult(
        symmetry_type=symmetry,
        is_symmetric=len(violations) == 0,
        violations=violations,
    )


def detect_symmetry(grid: KolamGrid) -> SymmetryType:
    """Detect the highest symmetry a grid has.

    Tests from highest to lowest: FULL → FOURFOLD → TWOFOLD →
    HORIZONTAL → VERTICAL → NONE.

    Args:
        grid: The KolamGrid to analyze.

    Returns:
        The highest SymmetryType that the grid satisfies.
    """
    tr, tc = grid.tile_rows, grid.tile_cols
    is_square = (tr == tc)

    # Test in order of highest to lowest
    if is_square:
        if check_symmetry(grid, SymmetryType.FULL).is_symmetric:
            return SymmetryType.FULL
        if check_symmetry(grid, SymmetryType.FOURFOLD).is_symmetric:
            return SymmetryType.FOURFOLD

    if check_symmetry(grid, SymmetryType.TWOFOLD).is_symmetric:
        return SymmetryType.TWOFOLD
    if check_symmetry(grid, SymmetryType.HORIZONTAL).is_symmetric:
        return SymmetryType.HORIZONTAL
    if check_symmetry(grid, SymmetryType.VERTICAL).is_symmetric:
        return SymmetryType.VERTICAL

    return SymmetryType.NONE
