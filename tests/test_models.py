"""
test_models.py — Tests for the core data model.
"""

import pytest
from kolam.models import (
    TileType, Port, KolamGrid,
    TILE_PAIRINGS, OPPOSITE_PORT,
)


class TestTileType:
    def test_exactly_three_tiles(self):
        assert len(TileType) == 3

    def test_symbols(self):
        assert TileType.CROSS.value == "+"
        assert TileType.CURVE_A.value == "/"
        assert TileType.CURVE_B.value == "\\"

    def test_from_symbol(self):
        assert TileType("+") == TileType.CROSS
        assert TileType("/") == TileType.CURVE_A
        assert TileType("\\") == TileType.CURVE_B


class TestTilePairings:
    def test_all_tiles_have_pairings(self):
        for tile in TileType:
            assert tile in TILE_PAIRINGS

    def test_all_ports_covered(self):
        for tile in TileType:
            assert set(TILE_PAIRINGS[tile].keys()) == set(Port)

    def test_pairings_are_symmetric(self):
        for tile in TileType:
            pairing = TILE_PAIRINGS[tile]
            for port_a, port_b in pairing.items():
                assert pairing[port_b] == port_a

    def test_pairings_no_self_map(self):
        for tile in TileType:
            for port, partner in TILE_PAIRINGS[tile].items():
                assert port != partner

    def test_cross_pairing(self):
        p = TILE_PAIRINGS[TileType.CROSS]
        assert p[Port.N] == Port.S
        assert p[Port.W] == Port.E

    def test_curve_a_pairing(self):
        p = TILE_PAIRINGS[TileType.CURVE_A]
        assert p[Port.N] == Port.E
        assert p[Port.S] == Port.W

    def test_curve_b_pairing(self):
        p = TILE_PAIRINGS[TileType.CURVE_B]
        assert p[Port.N] == Port.W
        assert p[Port.S] == Port.E


class TestKolamGrid:
    def test_create_valid_grid(self):
        grid = KolamGrid.from_symbols(3, 3, [["+", "/"], ["\\", "+"]])
        assert grid.rows == 3
        assert grid.cols == 3
        assert grid.tile_rows == 2
        assert grid.tile_cols == 2

    def test_wrong_tile_rows_raises(self):
        with pytest.raises(ValueError):
            KolamGrid.from_symbols(3, 3, [["+", "/"], ["\\", "+"], ["/", "\\"]])

    def test_wrong_tile_cols_raises(self):
        with pytest.raises(ValueError):
            KolamGrid.from_symbols(3, 3, [["+", "/", "\\"], ["\\", "+", "/"]])

    def test_invalid_symbol_raises(self):
        with pytest.raises(ValueError):
            KolamGrid.from_symbols(3, 3, [["X", "/"], ["\\", "+"]])

    def test_symbol_roundtrip(self):
        original = [["+", "/"], ["\\", "+"]]
        grid = KolamGrid.from_symbols(3, 3, original)
        assert grid.to_symbol_grid() == original

    def test_get_tile(self):
        grid = KolamGrid.from_symbols(3, 3, [["/", "\\"], ["+", "/"]])
        assert grid.get_tile(0, 0) == TileType.CURVE_A
        assert grid.get_tile(1, 0) == TileType.CROSS

    def test_get_tile_out_of_bounds(self):
        grid = KolamGrid.from_symbols(3, 3, [["+", "/"], ["\\", "+"]])
        with pytest.raises(IndexError):
            grid.get_tile(2, 0)

    def test_str_representation(self):
        grid = KolamGrid.from_symbols(3, 3, [["+", "/"], ["\\", "+"]])
        s = str(grid)
        assert "3×3" in s
