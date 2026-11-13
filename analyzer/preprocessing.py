"""
preprocessing.py — Image preprocessing for the Kolam analyzer.

WHAT: Clean up a Kolam image for analysis.
WHY:  Real/scanned images have noise, uneven lighting, perspective
      distortion. We need a clean binary image to detect dots and curves.
HOW:  Resize → grayscale → adaptive threshold → denoise → morphological ops.

INPUT:  A raw image (PIL Image or file path).
OUTPUT: Preprocessed binary image + intermediate results.

CONNECTS TO: dot_detector.py (next step in the pipeline)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


@dataclass
class PreprocessResult:
    """Result of preprocessing a Kolam image."""
    original: np.ndarray          # Original image (BGR)
    gray: np.ndarray              # Grayscale
    binary: np.ndarray            # Binary (thresholded)
    cleaned: np.ndarray           # After morphological cleanup
    target_size: tuple[int, int] = (512, 512)

    def to_dict(self) -> dict:
        return {
            "original_shape": list(self.original.shape[:2]),
            "target_size": list(self.target_size),
        }


def preprocess(
    image: np.ndarray | Image.Image | str | Path,
    target_size: int = 512,
    invert: bool = False,
) -> PreprocessResult:
    """Preprocess a Kolam image for analysis.

    Pipeline:
    1. Load and resize to target_size × target_size
    2. Convert to grayscale
    3. Adaptive threshold to get binary image
    4. Morphological close to connect broken lines
    5. Remove small noise blobs

    Args:
        image: Input image (numpy BGR, PIL Image, or file path).
        target_size: Resize to this square size.
        invert: If True, invert the binary image (for dark-on-light Kolams).

    Returns:
        PreprocessResult with all intermediate images.
    """
    # Load image
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image}")
    elif isinstance(image, Image.Image):
        img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    else:
        img = image.copy()

    # Resize
    original = cv2.resize(img, (target_size, target_size))

    # Grayscale
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    # Adaptive threshold
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=21,
        C=10,
    )

    if invert:
        binary = cv2.bitwise_not(binary)

    # Morphological close to connect broken curves
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Remove small noise (connected components < 50 pixels)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 50:
            cleaned[labels == i] = 0

    return PreprocessResult(
        original=original,
        gray=gray,
        binary=binary,
        cleaned=cleaned,
        target_size=(target_size, target_size),
    )
