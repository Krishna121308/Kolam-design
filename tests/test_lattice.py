"""
test_lattice.py — Tests for dot lattice generation.
"""

import numpy as np
import pytest
from kolam.lattice import generate_square_lattice, get_cell_center, get_port_position


class TestSquareLattice:
    def test_shape(self):
        dots = generate_square_lattice(3, 4, spacing=60)
        assert dots.shape == (3, 4, 2)

    def test_origin(self):
        dots = generate_square_lattice(3, 3, spacing=60)
        np.testing.assert_array_equal(dots[0, 0], [0.0, 0.0])

    def test_corners(self):
        dots = generate_square_lattice(3, 4, spacing=50)
        np.testing.assert_array_equal(dots[0, 0], [0, 0])
        np.testing.assert_array_equal(dots[0, 3], [150, 0])
        np.testing.assert_array_equal(dots[2, 0], [0, 100])
        np.testing.assert_array_equal(dots[2, 3], [150, 100])

    def test_spacing(self):
        spacing = 60.0
        dots = generate_square_lattice(5, 5, spacing=spacing)
        for r in range(5):
            for c in range(4):
                dist = np.linalg.norm(dots[r, c + 1] - dots[r, c])
                assert abs(dist - spacing) < 1e-10

    def test_custom_origin(self):
        dots = generate_square_lattice(2, 2, spacing=60, origin=(100, 200))
        np.testing.assert_array_equal(dots[0, 0], [100, 200])
        np.testing.assert_array_equal(dots[1, 1], [160, 260])

    def test_minimum_size(self):
        with pytest.raises(ValueError):
            generate_square_lattice(1, 3)


class TestCellCenter:
    def test_first_cell(self):
        cx, cy = get_cell_center(0, 0, spacing=60)
        assert cx == 30.0
        assert cy == 30.0

    def test_offset_cell(self):
        cx, cy = get_cell_center(1, 2, spacing=60)
        assert cx == 150.0
        assert cy == 90.0


class TestPortPosition:
    def test_ports_of_first_cell(self):
        n = get_port_position(0, 0, "N", 60)
        assert n == (30.0, 0.0)
        s = get_port_position(0, 0, "S", 60)
        assert s == (30.0, 60.0)
        e = get_port_position(0, 0, "E", 60)
        assert e == (60.0, 30.0)
        w = get_port_position(0, 0, "W", 60)
        assert w == (0.0, 30.0)

    def test_invalid_port(self):
        with pytest.raises(ValueError):
            get_port_position(0, 0, "X", 60)
