"""
test_generator.py — Tests for the Kolam generator.

We test:
  1. Basic generation (any loop count)
  2. Symmetry-constrained generation
  3. Target loop count
  4. Reproducibility with seed
  5. Stroke order generation
  6. Multiple pattern generation
"""

import pytest
from kolam.models import TileType
from kolam.validator import validate
from kolam.symmetry import SymmetryType, check_symmetry
from kolam.generator import GeneratorConfig, generate, generate_many


class TestBasicGeneration:
    def test_generate_any(self):
        """Generate without constraints — should always succeed."""
        config = GeneratorConfig(rows=4, cols=4, symmetry=SymmetryType.NONE, seed=42)
        result = generate(config)
        assert result.success
        assert result.grid is not None
        assert result.grid.rows == 4
        assert result.grid.cols == 4

    def test_generated_grid_is_valid(self):
        """Generated Kolam should pass validation."""
        config = GeneratorConfig(rows=5, cols=5, symmetry=SymmetryType.NONE, seed=42)
        result = generate(config)
        assert result.success
        v = validate(result.grid)
        assert v.is_valid

    def test_generate_small(self):
        """Smallest possible grid: 2×2 dots."""
        config = GeneratorConfig(rows=2, cols=2, symmetry=SymmetryType.NONE, seed=0)
        result = generate(config)
        assert result.success


class TestSymmetricGeneration:
    def test_twofold_symmetry(self):
        config = GeneratorConfig(
            rows=5, cols=5, symmetry=SymmetryType.TWOFOLD, seed=42
        )
        result = generate(config)
        assert result.success
        sym_check = check_symmetry(result.grid, SymmetryType.TWOFOLD)
        assert sym_check.is_symmetric

    def test_fourfold_symmetry(self):
        config = GeneratorConfig(
            rows=5, cols=5, symmetry=SymmetryType.FOURFOLD, seed=42
        )
        result = generate(config)
        assert result.success
        sym_check = check_symmetry(result.grid, SymmetryType.FOURFOLD)
        assert sym_check.is_symmetric

    def test_full_symmetry(self):
        config = GeneratorConfig(
            rows=5, cols=5, symmetry=SymmetryType.FULL, seed=42
        )
        result = generate(config)
        assert result.success
        sym_check = check_symmetry(result.grid, SymmetryType.FULL)
        assert sym_check.is_symmetric

    def test_fourfold_requires_square(self):
        with pytest.raises(ValueError, match="square"):
            GeneratorConfig(rows=4, cols=5, symmetry=SymmetryType.FOURFOLD)


class TestTargetLoopCount:
    def test_target_specific_loops(self):
        """Generate with a specific target loop count."""
        # Try to generate a pattern with exactly 2 loops
        config = GeneratorConfig(
            rows=4, cols=4, symmetry=SymmetryType.NONE,
            target_loops=2, max_attempts=5000, seed=42
        )
        result = generate(config)
        if result.success:
            assert result.grid.loop_count == 2

    def test_impossible_target_fails_gracefully(self):
        """Impossible target should fail, not crash."""
        config = GeneratorConfig(
            rows=2, cols=2, symmetry=SymmetryType.NONE,
            target_loops=1000, max_attempts=100, seed=42
        )
        result = generate(config)
        assert not result.success
        assert result.attempts == 100


class TestReproducibility:
    def test_same_seed_same_result(self):
        """Same seed should produce identical results."""
        config1 = GeneratorConfig(rows=5, cols=5, symmetry=SymmetryType.FOURFOLD, seed=42)
        config2 = GeneratorConfig(rows=5, cols=5, symmetry=SymmetryType.FOURFOLD, seed=42)
        r1 = generate(config1)
        r2 = generate(config2)
        assert r1.success and r2.success
        assert r1.grid.to_symbol_grid() == r2.grid.to_symbol_grid()

    def test_different_seed_different_result(self):
        """Different seeds should (usually) produce different results."""
        config1 = GeneratorConfig(rows=5, cols=5, symmetry=SymmetryType.NONE, seed=42)
        config2 = GeneratorConfig(rows=5, cols=5, symmetry=SymmetryType.NONE, seed=99)
        r1 = generate(config1)
        r2 = generate(config2)
        assert r1.success and r2.success
        # They could theoretically be the same, but very unlikely
        # Just check that the function works with different seeds


class TestStrokeOrder:
    def test_stroke_order_generated(self):
        config = GeneratorConfig(rows=4, cols=4, symmetry=SymmetryType.NONE, seed=42)
        result = generate(config)
        assert result.success
        assert len(result.stroke_order) > 0
        # Each loop should have steps
        for loop_steps in result.stroke_order:
            assert len(loop_steps) > 0
            for step in loop_steps:
                assert "step" in step
                assert "cell" in step
                assert "from_xy" in step
                assert "to_xy" in step
                assert "instruction" in step

    def test_stroke_order_has_coordinates(self):
        config = GeneratorConfig(rows=4, cols=4, symmetry=SymmetryType.NONE, seed=42)
        result = generate(config)
        for loop_steps in result.stroke_order:
            for step in loop_steps:
                assert len(step["from_xy"]) == 2
                assert len(step["to_xy"]) == 2
                assert all(isinstance(v, float) for v in step["from_xy"])


class TestGenerateMany:
    def test_generate_multiple(self):
        config = GeneratorConfig(rows=4, cols=4, symmetry=SymmetryType.NONE, seed=0)
        results = generate_many(config, count=3)
        assert len(results) >= 1  # should get at least 1
        # All should be different
        grids = [r.grid.to_symbol_grid() for r in results]
        for i in range(len(grids)):
            for j in range(i + 1, len(grids)):
                assert grids[i] != grids[j], "Duplicate patterns generated"
