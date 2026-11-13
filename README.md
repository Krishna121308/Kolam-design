# Identify and Recreate Kolam Design Principles Using Python

A web-based **Kolam Analyzer and Generator** built on a shared Python rule engine using a **mirror-curve tile model**.

> **Research Objective:** Identify the fundamental design principles of Kolam (dot lattice, symmetry, rotation, reflection, curved paths, closed loops) and represent them as computational rules that can analyze, recreate, and generate Kolam designs.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-Web_App-green)
![OpenCV](https://img.shields.io/badge/OpenCV-CV_Pipeline-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-red)

---

## Features

### Mode 1: Kolam Generator
- Pick grid size, symmetry (none/2/4/8-fold), and target loop count
- Engine searches valid tile assignments with backtracking
- Traces closed loops and validates structural correctness
- SVG rendering with **step-by-step drawing animation**
- Download generated Kolams as SVG

### Mode 2: Kolam Analyzer
- Upload a Kolam image (scans, line drawings, digital designs)
- Classical CV pipeline: preprocessing → dot detection → lattice fitting → tile classification
- CNN tile classifier trained on synthetic data (80.9% val accuracy)
- Reconstruction through the same engine → error score comparison

### Labelling Tool
- Upload real Kolam images
- Adjustable grid overlay aligned with dots
- Click cells to assign tile types (+, /, \\)
- Saves labels in standard JSON format for evaluation

---

## Tile Model

We model Kolams using 3 tile types placed in cells between dots:

```
 CROSS (+)     CURVE_A (/)    CURVE_B (\)
  │              ╲              ╱
──┼──           ──╲──         ──╱──
  │              ╲              ╱
N↔S, E↔W       N↔E, S↔W      N↔W, S↔E
```

The Kolam is the set of **closed loops** traced by following these curve connections. This gives us:
- **Real validation**: trace loops, check they close, verify every dot is enclosed
- **Exact symmetry**: assign tiles on a fundamental region, propagate with rotation/reflection
- **Stroke order for free**: the traced loop IS the drawing sequence

**Known limitation**: This covers pulli-based loop Kolams, not freehand or non-lattice designs.

---

## Project Structure

```
kolam-project/
├── kolam/                  # Core engine (Phase 1-3)
│   ├── models.py           # TileType, Port, KolamGrid, Loop
│   ├── lattice.py          # Dot grid generation, cell/port positions
│   ├── tracer.py           # Loop tracing with boundary reflection
│   ├── validator.py        # Structural validation (4 checks)
│   ├── symmetry.py         # Symmetry engine (6 types)
│   ├── generator.py        # Pattern generation with search
│   ├── renderer.py         # Matplotlib rendering
│   ├── io.py               # JSON save/load
│   └── dataset.py          # Synthetic dataset generation
├── analyzer/               # Image analysis (Phase 7-8)
│   ├── preprocessing.py    # Resize, threshold, denoise
│   ├── dot_detector.py     # Contour + HoughCircles dot detection
│   ├── tile_classifier.py  # Classical baseline + CNN classifier
│   ├── pipeline.py         # End-to-end analysis pipeline
│   └── evaluate.py         # Evaluation metrics and runner
├── webapp/                 # Web interface (Phase 4, 6)
│   ├── app.py              # Flask backend with API endpoints
│   └── templates/
│       ├── index.html      # Generator UI with animation
│       └── label.html      # Labelling tool UI
├── datasets/
│   ├── synthetic/          # Generated training data
│   └── real/               # Real images + manual labels
├── tests/                  # 119 unit tests
├── train_cnn.py            # CNN training script
├── run_comparison.py       # Classical vs CNN evaluation
├── run_evaluation.py       # Full evaluation suite
└── requirements.txt        # Python dependencies
```

---

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd kolam-project

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Requirements
- Python 3.10+
- numpy, matplotlib, Pillow
- opencv-python, scipy
- flask
- torch (for CNN training)
- pytest (for testing)

---

## Quick Start

### 1. Run the Web App
```bash
python -m webapp.app
# Open http://localhost:5000 for the Generator
# Open http://localhost:5000/label for the Labelling Tool
```

### 2. Generate a Kolam (CLI)
```bash
python -m kolam
# Generates demo patterns in output/
```

### 3. Generate Synthetic Dataset
```bash
python -c "from kolam.dataset import generate_dataset; generate_dataset('datasets/synthetic', count=100)"
```

### 4. Train the CNN
```bash
python train_cnn.py
# Trains on synthetic data, saves to models/tile_cnn.pth
```

### 5. Run Evaluation
```bash
python run_comparison.py
# Compares classical CV vs CNN on the dataset
```

### 6. Run Tests
```bash
python -m pytest tests/ -v
# 119 tests covering all engine components
```

---

## Evaluation Results

### CNN vs Classical Tile Classification

| Metric | Classical | CNN | Improvement |
|--------|-----------|-----|-------------|
| **Tile accuracy (overall)** | 27.9% | **69.1%** | +41.2pp |
| CROSS (+) | 100.0% | 52.6% | – |
| CURVE_A (/) | 0.0% | **95.2%** | +95.2pp |
| CURVE_B (\\) | 0.0% | **60.7%** | +60.7pp |
| Symmetry accuracy | 13.0% | **37.0%** | +24.0pp |

### Generator Validity
- **100% validity rate** across all tested grid sizes (3×3 to 7×7) and symmetries

### Key Findings
1. Classical CV (edge orientation) cannot distinguish curve directions — it only detects CROSS tiles
2. CNN trained purely on synthetic data learns curve distinctions effectively
3. The main bottleneck is **dot detection** (only 18/100 grids detected correctly), not tile classification

---

## Datasets (Honest Counts)

| Dataset | Images | Source | Usage |
|---------|--------|--------|-------|
| Synthetic | 100 (1,352 cells) | Engine-generated + augmentation | Training (84) + Validation (16) |
| Real | 0 | To be collected via labelling tool | Testing only |

> We do not claim a large external dataset. All counts are actual verified numbers.

---

## Research Paper Angle

**RQ1:** Can synthetic-only training generalize to real Kolam images?
- CNN achieves 80.9% validation accuracy on synthetic data
- Real-image testing pending (labelling tool built, awaiting collection)

**RQ2:** Which symmetry constraints permit single-loop Kolams?
- Generator validity is 100% — all symmetry-constrained patterns produce valid closed loops

---

## Team

| Person | Phases | Responsibility |
|--------|--------|----------------|
| Person A | 1-4 | Core engine, symmetry, generator, web app |
| Person B | 5-8 | Datasets, CV pipeline, CNN, reconstruction |
| Both | 0, 9-11 | Spec, evaluation, packaging, stretch goals |

---

## Known Limitations

1. **Scope**: Only covers pulli-based loop Kolams (not freehand or non-lattice)
2. **Dot detection**: 17% grid accuracy — main bottleneck in the analyzer
3. **Real data**: 0 real images labelled yet (tool built, collection pending)
4. **CNN CROSS accuracy**: CNN performs worse than classical on CROSS tiles (52.6% vs 100%)
5. **Gen AI layer**: Not implemented (stretch goal)

---

## Future Work

- Improve dot detection with template matching and color-based filtering
- Collect and label 50-100 real Kolam images
- Larger synthetic dataset (500-1000 images) for better CNN training
- Gen AI layer: natural language → generator parameters, vision model for verification
- Diagonal dot lattices (currently square only)
- Web-based real-time collaborative labelling

---

## License

This project is for educational and research purposes as a college mini-project.
