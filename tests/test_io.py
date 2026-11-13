"""
test_io.py — Tests for JSON save/load round-tripping.
"""

import json
import tempfile
from pathlib import Path
from kolam.models import KolamGrid
from kolam.tracer import trace_all_loops
from kolam.io import kolam_to_dict, dict_to_kolam, save_kolam, load_kolam


class TestRoundTrip:
    def test_dict_roundtrip(self):
        grid = KolamGrid.from_symbols(3, 3, [["/", "\\"], ["\\", "/"]], name="test")
        trace_all_loops(grid)  # fill loops
        d = kolam_to_dict(grid)
        restored = dict_to_kolam(d)
        assert restored.rows == grid.rows
        assert restored.cols == grid.cols
        assert restored.to_symbol_grid() == grid.to_symbol_grid()
        assert restored.name == "test"

    def test_file_roundtrip(self):
        grid = KolamGrid.from_symbols(4, 4, [
            ["/", "/", "/"],
            ["\\", "+", "\\"],
            ["/", "/", "/"],
        ], name="file_test")

        with tempfile.TemporaryDirectory() as tmpdir:
            fp = Path(tmpdir) / "test_kolam.json"
            save_kolam(grid, fp)
            assert fp.exists()

            loaded = load_kolam(fp)
            assert loaded.rows == 4
            assert loaded.cols == 4
            assert loaded.to_symbol_grid() == grid.to_symbol_grid()

    def test_json_valid(self):
        grid = KolamGrid.from_symbols(3, 3, [["+", "/"],["+", "+"]])
        d = kolam_to_dict(grid)
        s = json.dumps(d)  # must not throw
        parsed = json.loads(s)
        assert parsed["grid"]["rows"] == 3
