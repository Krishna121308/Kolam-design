"""
test_validator.py — Tests for Kolam validation.
"""

import pytest
from kolam.models import KolamGrid
from kolam.validator import validate, ValidationResult


class TestValidation:
    def test_valid_2x2_grid(self):
        grid = KolamGrid.from_symbols(3, 3, [["/", "\\"], ["\\", "/"]])
        result = validate(grid)
        assert result.is_valid
        assert result.loop_count > 0

    def test_valid_all_cross(self):
        grid = KolamGrid.from_symbols(3, 3, [["+", "+"], ["+", "+"]])
        result = validate(grid)
        assert result.is_valid

    def test_valid_all_curve_a(self):
        grid = KolamGrid.from_symbols(4, 4, [
            ["/", "/", "/"],
            ["/", "/", "/"],
            ["/", "/", "/"],
        ])
        result = validate(grid)
        assert result.is_valid

    def test_loops_stored_on_grid(self):
        grid = KolamGrid.from_symbols(3, 3, [["/", "\\"], ["\\", "/"]])
        result = validate(grid)
        assert len(grid.loops) == result.loop_count

    def test_single_cell_valid(self):
        for sym in ["+", "/", "\\"]:
            grid = KolamGrid.from_symbols(2, 2, [[sym]])
            result = validate(grid)
            assert result.is_valid

    def test_validation_result_string(self):
        grid = KolamGrid.from_symbols(3, 3, [["/", "\\"], ["\\", "/"]])
        result = validate(grid)
        assert "VALID" in str(result)


class TestValidationResult:
    def test_all_true_is_valid(self):
        r = ValidationResult(
            all_loops_closed=True, all_dots_enclosed=True,
            no_illegal_crossings=True, all_cells_used=True, loop_count=1,
        )
        assert r.is_valid

    def test_one_false_is_invalid(self):
        r = ValidationResult(
            all_loops_closed=True, all_dots_enclosed=False,
            no_illegal_crossings=True, all_cells_used=True, loop_count=1,
        )
        assert not r.is_valid

    def test_to_dict(self):
        r = ValidationResult(
            all_loops_closed=True, all_dots_enclosed=True,
            no_illegal_crossings=True, all_cells_used=True, loop_count=2,
        )
        d = r.to_dict()
        assert d["is_valid"] is True
        assert d["loop_count"] == 2
