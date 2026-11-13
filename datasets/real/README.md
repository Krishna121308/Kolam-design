# Real Kolam Dataset

## Purpose
This directory contains real-world Kolam images and their manually created labels.
Used ONLY for testing — never for training the CNN.

## Collection Process
1. Open the labelling tool: `python -m webapp.app` → navigate to `/label`
2. Upload a Kolam image (photo, scan, or digital drawing)
3. Adjust the grid overlay (rows, cols, origin, spacing) to align with dots
4. Click each cell to assign its tile type (+, /, \)
5. Save the labels

## Accepted Image Sources
- Own hand-drawn Kolams (chalk, rice flour, pen & paper)
- Own digital drawings
- Public domain / CC-licensed Kolam images (with attribution)
- Scans from books (with permission / fair use for research)

## Current Status
- **Images collected: 0**
- **Images labelled: 0**
- Tool: built and tested

> **Honesty note**: This dataset will be small (target 50-100 images).
> We state the true count in all reports and the paper.

## Directory Structure
```
datasets/real/
├── images/          # Uploaded Kolam images (PNG/JPG)
├── labels/          # JSON label files (one per image)
└── README.md        # This file
```

## Label Format
Each JSON label file follows the project's standard metadata format:
```json
{
  "version": "1.0",
  "image_file": "real_abc12345.png",
  "source": "real",
  "split": "test",
  "kolam": {
    "grid_rows": 5,
    "grid_cols": 5,
    "tiles": [["+", "/", "\\", "+"], ...],
    "symmetry": "4-fold",
    "dot_spacing": 80
  },
  "image_properties": {
    "grid_origin_x": 50,
    "grid_origin_y": 50,
    "grid_spacing": 80
  },
  "per_cell_labels": [
    {"cell": [0, 0], "tile": "+", "bbox": [50, 50, 130, 130]},
    ...
  ],
  "annotator": "manual_labelling_tool",
  "notes": "Hand-drawn with chalk on floor"
}
```
