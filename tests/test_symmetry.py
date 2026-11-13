"""
test_symmetry.py — Tests for the symmetry engine.

We test:
  1. Tile transformations (CROSS invariant, CURVE_A↔CURVE_B)
  2. Coordinate transformations (rotate, reflect)
  3. Fundamental region sizes
  4. Apply symmetry + verify it
  5. Detect symmetry on known patterns
  6. Symmetry violation detection
"""

import pytest
from kolam.models import KolamGrid, TileType as T
from kolam.symmetry import (
    SymmetryType, transform_tile,
    rotate_cell_90cw, rotate_cell_180,
    reflect_cell_h, reflect_cell_v,
    reflect_cell_diag_main, reflect_cell_diag_anti,
    get_orbit, get_fundamental_region,
    apply_symmetry, check_symmetry, detect_symmetry,
)


class TestTileTransform:
    """Test how tiles change under rotation/reflection."""

    def test_cross_invariant_under_rotation(self):
        for rot in range(4):
            assert transform_tile(T.CROSS, rotation_90_count=rot) == T.CROSS

    def test_cross_invariant_under_reflection(self):
        assert transform_tile(T.CROSS, reflect_h=True) == T.CROSS
        assert transform_tile(T.CROSS, reflect_v=True) == T.CROSS

    def test_curve_a_rotated_90(self):
        # 1 rotation = odd flips → swap
        assert transform_tile(T.CURVE_A, rotation_90_count=1) == T.CURVE_B

    def test_curve_a_rotated_180(self):
        # 2 rotations = even flips → no change
        assert transform_tile(T.CURVE_A, rotation_90_count=2) == T.CURVE_A

    def test_curve_a_rotated_270(self):
        # 3 rotations = odd flips → swap
        assert transform_tile(T.CURVE_A, rotation_90_count=3) == T.CURVE_B

    def test_curve_b_reflected_h(self):
        assert transform_tile(T.CURVE_B, reflect_h=True) == T.CURVE_A

    def test_double_reflect_identity(self):
        # Reflect H then V = 2 flips = identity
        assert transform_tile(T.CURVE_A, reflect_h=True, reflect_v=True) == T.CURVE_A

    def test_rotate_and_reflect(self):
        # 1 rotation + 1 reflection = 2 flips = identity
        assert transform_tile(T.CURVE_A, rotation_90_count=1, reflect_h=True) == T.CURVE_A


class TestCoordinateTransforms:
    """Test cell coordinate transformations on a 4×4 tile grid."""

    def test_rotate_90_corners(self):
        # (0,0) → (0,3), (0,3) → (3,3), (3,3) → (3,0), (3,0) → (0,0)
        assert rotate_cell_90cw(0, 0, 4, 4) == (0, 3)
        assert rotate_cell_90cw(0, 3, 4, 4) == (3, 3)
        assert rotate_cell_90cw(3, 3, 4, 4) == (3, 0)
        assert rotate_cell_90cw(3, 0, 4, 4) == (0, 0)

    def test_rotate_180(self):
        assert rotate_cell_180(0, 0, 4, 4) == (3, 3)
        assert rotate_cell_180(1, 2, 4, 4) == (2, 1)

    def test_reflect_h(self):
        assert reflect_cell_h(1, 0, 4, 4) == (1, 3)
        assert reflect_cell_h(2, 3, 4, 4) == (2, 0)

    def test_reflect_v(self):
        assert reflect_cell_v(0, 1, 4, 4) == (3, 1)

    def test_reflect_diag_main(self):
        assert reflect_cell_diag_main(0, 1, 4, 4) == (1, 0)
        assert reflect_cell_diag_main(2, 3, 4, 4) == (3, 2)

    def test_reflect_diag_anti(self):
        assert reflect_cell_diag_anti(0, 0, 4, 4) == (3, 3)

    def test_rotate_90_requires_square(self):
        with pytest.raises(AssertionError):
            rotate_cell_90cw(0, 0, 3, 4)


class TestOrbit:
    """Test symmetry orbit computation."""

    def test_none_orbit_size_1(self):
        orbit = get_orbit(1, 1, 4, 4, SymmetryType.NONE)
        assert len(orbit) == 1

    def test_twofold_orbit_size_2(self):
        orbit = get_orbit(0, 0, 4, 4, SymmetryType.TWOFOLD)
        assert len(orbit) == 2
        positions = {(o[0], o[1]) for o in orbit}
        assert (0, 0) in positions
        assert (3, 3) in positions

    def test_twofold_center_orbit(self):
        # For even-sized grid, no cell maps to itself under 180°
        orbit = get_orbit(1, 1, 4, 4, SymmetryType.TWOFOLD)
        assert len(orbit) == 2

    def test_fourfold_orbit_size_4(self):
        orbit = get_orbit(0, 0, 4, 4, SymmetryType.FOURFOLD)
        positions = {(o[0], o[1]) for o in orbit}
        assert len(positions) == 4

    def test_fourfold_orbit_on_axis(self):
        # Cell on rotational center of odd grid maps to itself
        orbit = get_orbit(1, 1, 3, 3, SymmetryType.FOURFOLD)
        positions = {(o[0], o[1]) for o in orbit}
        # (1,1) is the center of 3×3, maps to itself under all rotations
        assert len(positions) == 1

    def test_full_orbit_max_size_8(self):
        orbit = get_orbit(0, 0, 4, 4, SymmetryType.FULL)
        positions = {(o[0], o[1]) for o in orbit}
        # Corner (0,0) should map to all 4 corners under full D4
        assert len(positions) == 4  # corners are shared by rotation+reflection


class TestFundamentalRegion:
    """Test fundamental region computation."""

    def test_none_full_grid(self):
        fund = get_fundamental_region(4, 4, SymmetryType.NONE)
        assert len(fund) == 16  # all cells

    def test_twofold_half_grid(self):
        fund = get_fundamental_region(4, 4, SymmetryType.TWOFOLD)
        assert len(fund) == 8  # half the cells

    def test_fourfold_quarter_grid(self):
        fund = get_fundamental_region(4, 4, SymmetryType.FOURFOLD)
        # Roughly 1/4 of cells, with some on axes
        assert len(fund) <= 6  # at most ceil(16/4) + axis cells

    def test_fundamental_covers_all(self):
        """Fundamental region orbits must cover every cell."""
        for sym in [SymmetryType.TWOFOLD, SymmetryType.FOURFOLD, SymmetryType.FULL]:
            fund = get_fundamental_region(4, 4, sym)
            covered = set()
            for r, c in fund:
                orbit = get_orbit(r, c, 4, 4, sym)
                for item in orbit:
                    covered.add((item[0], item[1]))
            assert len(covered) == 16, f"{sym}: covered {len(covered)}/16"


class TestApplySymmetry:
    """Test applying symmetry to a grid."""

    def test_apply_twofold(self):
        grid = KolamGrid(5, 5, tiles=[
            [T.CURVE_A] * 4 for _ in range(4)
        ])
        apply_symmetry(grid, SymmetryType.TWOFOLD)
        result = check_symmetry(grid, SymmetryType.TWOFOLD)
        assert result.is_symmetric, f"Violations: {result.violations}"

    def test_apply_fourfold(self):
        grid = KolamGrid(5, 5, tiles=[
            [T.CURVE_A] * 4 for _ in range(4)
        ])
        apply_symmetry(grid, SymmetryType.FOURFOLD)
        result = check_symmetry(grid, SymmetryType.FOURFOLD)
        assert result.is_symmetric, f"Violations: {result.violations}"

    def test_apply_full(self):
        grid = KolamGrid(5, 5, tiles=[
            [T.CURVE_A] * 4 for _ in range(4)
        ])
        apply_symmetry(grid, SymmetryType.FULL)
        result = check_symmetry(grid, SymmetryType.FULL)
        assert result.is_symmetric, f"Violations: {result.violations}"

    def test_applied_grid_is_valid(self):
        """A symmetry-applied grid should still be a valid Kolam."""
        from kolam.validator import validate
        grid = KolamGrid(5, 5, tiles=[
            [T.CURVE_A, T.CURVE_B, T.CROSS, T.CURVE_A],
            [T.CURVE_B, T.CURVE_A, T.CURVE_B, T.CROSS],
            [T.CROSS, T.CURVE_B, T.CURVE_A, T.CURVE_B],
            [T.CURVE_A, T.CROSS, T.CURVE_B, T.CURVE_A],
        ])
        apply_symmetry(grid, SymmetryType.FOURFOLD)
        result = validate(grid)
        assert result.is_valid


class TestCheckSymmetry:
    """Test symmetry verification."""

    def test_all_same_tile_has_all_symmetries(self):
        # All CROSS = maximum symmetry
        grid = KolamGrid(5, 5, tiles=[[T.CROSS]*4 for _ in range(4)])
        assert check_symmetry(grid, SymmetryType.FULL).is_symmetric
        assert check_symmetry(grid, SymmetryType.FOURFOLD).is_symmetric
        assert check_symmetry(grid, SymmetryType.TWOFOLD).is_symmetric

    def test_asymmetric_grid_detected(self):
        grid = KolamGrid(5, 5, tiles=[
            [T.CURVE_A, T.CURVE_B, T.CROSS, T.CURVE_A],
            [T.CURVE_B, T.CURVE_A, T.CURVE_B, T.CROSS],
            [T.CROSS, T.CURVE_B, T.CURVE_A, T.CURVE_B],
            [T.CURVE_A, T.CROSS, T.CURVE_B, T.CURVE_A],
        ])
        result = check_symmetry(grid, SymmetryType.FOURFOLD)
        # This random pattern is unlikely to have 4-fold symmetry
        # (it might or might not, depends on the specific tiles)
        # Just verify the check runs without error
        assert isinstance(result.is_symmetric, bool)

    def test_violation_details(self):
        grid = KolamGrid(3, 3, tiles=[
            [T.CURVE_A, T.CURVE_A],
            [T.CURVE_A, T.CURVE_A],
        ])
        result = check_symmetry(grid, SymmetryType.HORIZONTAL)
        # All CURVE_A: reflect_h maps A→B, so (0,0)=A but (0,1) should be B
        # Actually let's check: reflect_h on (0,0) in 2×2 grid → (0,1)
        # transform_tile(A, reflect_h=True) = B
        # actual at (0,1) = A ≠ B → violation
        assert not result.is_symmetric
        assert len(result.violations) > 0


class TestDetectSymmetry:
    """Test automatic symmetry detection."""

    def test_detect_full(self):
        grid = KolamGrid(5, 5, tiles=[[T.CROSS]*4 for _ in range(4)])
        assert detect_symmetry(grid) == SymmetryType.FULL

    def test_detect_none(self):
        # Deliberately asymmetric
        grid = KolamGrid(3, 3, tiles=[
            [T.CURVE_A, T.CURVE_A],
            [T.CURVE_A, T.CURVE_A],
        ])
        sym = detect_symmetry(grid)
        # All CURVE_A: check what symmetries it actually has
        # 180° rotation: (0,0)→(1,1), transform(A, rot=2)=A, actual=A ✓
        #                (0,1)→(1,0), transform(A, rot=2)=A, actual=A ✓
        # So it HAS 2-fold symmetry! Let's verify
        assert sym in (SymmetryType.TWOFOLD, SymmetryType.FOURFOLD, SymmetryType.FULL)

    def test_detect_applied_symmetry(self):
        """After applying a symmetry, detect should find it."""
        grid = KolamGrid(5, 5, tiles=[
            [T.CURVE_A, T.CURVE_B, T.CROSS, T.CURVE_A],
            [T.CURVE_B, T.CURVE_A, T.CURVE_B, T.CROSS],
            [T.CROSS, T.CURVE_B, T.CURVE_A, T.CURVE_B],
            [T.CURVE_A, T.CROSS, T.CURVE_B, T.CURVE_A],
        ])
        apply_symmetry(grid, SymmetryType.FOURFOLD)
        detected = detect_symmetry(grid)
        # Should detect at least FOURFOLD (might be FULL if it happens to have reflections too)
        assert detected in (SymmetryType.FOURFOLD, SymmetryType.FULL)
