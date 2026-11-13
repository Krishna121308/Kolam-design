"""
test_analyzer.py — Tests for the analyzer pipeline.

We test:
  1. Preprocessing produces correct output shapes
  2. Dot detection on clean synthetic images
  3. Cell extraction dimensions
  4. Classical classifier returns valid tile types
  5. Full pipeline runs without crashing
"""

import json
import pytest
import numpy as np
import cv2
from pathlib import Path

from analyzer.preprocessing import preprocess
from analyzer.dot_detector import detect_dots
from analyzer.tile_classifier import (
    extract_cells, classify_cell_classical, classify_grid_classical,
)
from kolam.models import TileType


class TestPreprocessing:
    def test_from_numpy(self):
        """Preprocess a solid color image."""
        img = np.ones((200, 200, 3), dtype=np.uint8) * 128
        result = preprocess(img, target_size=256)
        assert result.gray.shape == (256, 256)
        assert result.binary.shape == (256, 256)
        assert result.cleaned.shape == (256, 256)

    def test_target_size(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        result = preprocess(img, target_size=128)
        assert result.gray.shape == (128, 128)


class TestDotDetection:
    def test_detect_synthetic_dots(self):
        """Create an image with known dots and detect them."""
        img = np.zeros((256, 256), dtype=np.uint8)
        # Draw dots in a 3x3 grid
        spacing = 60
        ox, oy = 68, 68
        for r in range(3):
            for c in range(3):
                x = ox + c * spacing
                y = oy + r * spacing
                cv2.circle(img, (x, y), 5, 255, -1)

        result = detect_dots(img, min_radius=3, max_radius=10)
        assert result.dot_count >= 4  # Should detect most dots

    def test_empty_image(self):
        """Empty image should detect 0 dots."""
        img = np.zeros((256, 256), dtype=np.uint8)
        result = detect_dots(img)
        assert result.dot_count == 0


class TestCellExtraction:
    def test_extract_dimensions(self):
        """Extract cells from a grid and check dimensions."""
        img = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
        cells = extract_cells(img, grid_rows=4, grid_cols=4,
                              spacing=50, origin=(25, 25), cell_size=32)
        assert len(cells) == 3  # tile_rows = grid_rows - 1
        assert len(cells[0]) == 3  # tile_cols = grid_cols - 1
        assert cells[0][0].shape == (32, 32)


class TestClassicalClassifier:
    def test_returns_valid_tile(self):
        """Classifier should return a valid TileType."""
        cell = np.random.randint(0, 255, (32, 32), dtype=np.uint8)
        tile, conf = classify_cell_classical(cell)
        assert isinstance(tile, TileType)
        assert 0 <= conf <= 1

    def test_uniform_image(self):
        """Uniform image should have low confidence."""
        cell = np.ones((32, 32), dtype=np.uint8) * 128
        tile, conf = classify_cell_classical(cell)
        assert conf < 0.5  # Low confidence for uniform image

    def test_grid_classifier(self):
        """Grid classifier should return correct dimensions."""
        cells = [
            [np.random.randint(0, 255, (32, 32), dtype=np.uint8) for _ in range(3)]
            for _ in range(3)
        ]
        tiles, confs = classify_grid_classical(cells)
        assert len(tiles) == 3
        assert len(tiles[0]) == 3
        for row in tiles:
            for t in row:
                assert isinstance(t, TileType)


class TestPipelineIntegration:
    def test_pipeline_on_synthetic(self):
        """Run full pipeline on a synthetic image if dataset exists."""
        img_dir = Path("datasets/synthetic/images")
        if not img_dir.exists():
            pytest.skip("Synthetic dataset not generated")

        images = sorted(img_dir.glob("*.png"))
        if not images:
            pytest.skip("No images in dataset")

        from analyzer.pipeline import analyze
        result = analyze(str(images[0]), method="classical")
        # Should not crash, result should have basic fields
        assert result.image_path == str(images[0])
        assert result.method in ("classical", "classical (cnn fallback)")
