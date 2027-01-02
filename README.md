# Identify and Recreate Kolam Design Principles Using Python

A web-based **Kolam Analyzer and Generator** built on a shared Python rule engine using a **mirror-curve tile model**.

> **Research Objective:** Identify the fundamental design principles of Kolam (dot lattice, symmetry, rotation, reflection, curved paths, closed loops) and represent them as computational rules that can analyze, recreate, and generate Kolam designs.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-Web_App-green)
![OpenCV](https://img.shields.io/badge/OpenCV-CV_Pipeline-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-red)

---

## Features

### Mode 1: Kolam Generator (`/`)
Generates **closed, symmetric sikku kolams**: a ring round every dot, rings linked by crossings into long interlaced curves, with the border curves hugging the outermost dots.
- Every click without a seed gives a different design; the seed used is shown, and typing it back with the same settings rebuilds that design. Small settings have only a few valid designs, and the page says when they are used up
- Size (6-14), **shape** (Diamond outline, or Square block of dots like the one on a cloth/rangoli), symmetry (none / mirror / 2 / 4 / 8-fold), optional loop count and seed
- SVG with a **step-by-step drawing animation** and plain-English instructions
- Built by `kolam/closed.py` (see "How the generator works")

### Mode 2: Kolam Analyzer (`/analyze`)
- Upload an image, **drag a box around the kolam** (recommended for photos), and it finds the dots, fits the lattice, reads every cell, and rebuilds the kolam with the generator's engine and the same step-by-step animation
- Handles any block of dots (diamond-outline or square-block kolams, rotated, tilted), keeps the photo's aspect ratio, and **refuses with a reason** when there is no regular dot lattice
- A legacy "square grid tiles" mode is still available

### Labelling Tool (`/label`)
- **Diamond mode (use this for real photos):** "Auto-fit diamond grid" finds the dots, fits the grid and guesses every cell; you **click only the cells that are wrong** (ring <-> cross; yellow outline = low confidence, red outline = you changed it). Saves `datasets/real/labels/<image>_sikku.json`. Score the analyzer against these with `python scripts/eval_real_sikku.py`.
- Square-grid mode: **drag** the picture to move the grid, **scroll** to resize (Shift = fine), **arrow keys** to nudge, click a cell to label it.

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
├── kolam/                  # Core engine
│   ├── closed.py           # Closed-border generator used by the web page (and analyzer rebuild)
│   ├── models.py           # TileType, Port, KolamGrid, Loop
│   ├── lattice.py          # Dot grid generation, cell/port positions
│   ├── tracer.py           # Loop tracing with boundary reflection (legacy engine)
│   ├── validator.py        # Structural validation
│   ├── symmetry.py         # Symmetry engine
│   ├── generator.py        # Legacy tile generator
│   ├── renderer.py         # Matplotlib rendering
│   ├── io.py               # JSON save/load
│   ├── dataset.py          # Synthetic dataset generation
│   ├── demo.py             # Command-line demo patterns
│   └── __main__.py         # `python -m kolam`
├── analyzer/               # Image analysis
│   ├── sikku.py            # Diamond-lattice analyzer (default on /analyze)
│   ├── sikku_dots.py       # Dot detector for sikku.py
│   ├── preprocessing.py    # Resize, threshold, denoise
│   ├── dot_detector.py     # Contour + HoughCircles dot detection
│   ├── lattice_fit.py      # Homography fit + rectified cell crops
│   ├── cell_features.py    # Ink map + template classifier
│   ├── tile_classifier.py  # Gradient baseline + CNN v1
│   ├── cnn_v2.py           # CNN v2
│   ├── pipeline.py         # Square-grid analysis pipeline
│   ├── stress.py           # Controlled degradations
│   ├── evaluate.py         # Older split-aware evaluator
│   └── evaluate_v2.py      # Oracle + end-to-end evaluation with confidence intervals
├── webapp/
│   ├── app.py              # Flask routes and API
│   └── templates/          # index.html, analyze.html, label.html
├── scripts/                # Dataset generation, evaluation and experiment scripts
├── models/                 # tile_cnn.pth, tile_cnn_v2.pth
├── datasets/               # synthetic/, synthetic_v2/ (generated, git-ignored), real/
├── tests/                  # pytest suite; tests/js/ holds the labelling-page UI checks
├── test_labelling.py       # Labelling-tool flow test (uses temporary folders)
├── run_comparison.py       # Classifier comparison on the synthetic_v2 val split
├── run_evaluation.py       # Generator validity + classical analyzer on the older dataset
├── train_cnn.py            # CNN v1 training script
├── demo.py                 # End-to-end demo
├── Dockerfile, docker-compose.yml
└── requirements.txt
```

---

## Installation

```bash
git clone <repository-url>
cd kolam-project

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements-dev.txt   # app + test tools
# pip install -r requirements.txt     # app only
```

Python 3.11+. `cairosvg` also needs the system Cairo library. Without it some round-trip tests are skipped.

---

## Quick Start

```bash
python -m webapp.app                 # http://localhost:5000  (also /analyze and /label)
docker compose up --build            # the same app in Docker
python -m kolam                      # command-line demo patterns (legacy engine)
python demo.py                       # walk-through of the project

python scripts/gen_dataset_v2.py 1500 7                        # build datasets/synthetic_v2
python run_comparison.py                                       # compare classifiers on its val split
python -c "from analyzer.cnn_v2 import train_cnn_v2; train_cnn_v2('datasets/synthetic_v2', epochs=8)"   # retrain CNN v2 (overwrites the model)
```

---

## Configuration and logs

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | random per start | Flask secret key. Docker Compose reads it from `.env`; for `python -m webapp.app` set it in the shell |
| `FLASK_DEBUG` | off | `1` turns on debug mode for local development |
| `LOG_DIR` | `logs/` | Where `app.log` is written (rotated at 1 MB) |
| `LOG_LEVEL` | `INFO` | Logging level |
| `DISABLE_LABELLING` | off | `1` turns off the labelling tool, for public deployments |
| `PORT` | `5000` | Port used by gunicorn in Docker |

Each request is logged with an id, status and latency; failures include the reason.

---

## Experiment tracking (MLflow)

```bash
python scripts/gen_dataset_v2.py 1500 7                  # only if datasets/synthetic_v2 is missing; replaces that folder
python scripts/mlflow_train.py --existing                # record the shipped CNN v1 and v2
python scripts/mlflow_train.py --model v2 --epochs 8     # train and record a new model
python scripts/mlflow_train.py --model v2 --epochs 8 --lr 0.003
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001     # http://localhost:5001
```

Each run stores parameters, per-epoch loss and accuracy, validation precision, recall and F1, a confusion matrix and the model file. Metrics use the true cell positions, so they measure the classifier, not grid detection. New models go to `output/mlflow_models/`; `models/` is not changed.

---

## Testing

```bash
python -m pytest tests/ test_labelling.py -q          # 207 tests
cd /tmp && npm i jsdom && node <project>/tests/js/label_ui.test.js <project>   # 14 UI checks
```

Last run: 207 passed, 0 failed, 0 skipped (Linux, Python 3.11), plus 14/14 UI checks. The tests write uploads and labels to temporary folders, not to `datasets/real/`.

---

## How the generator works (`kolam/closed.py`)

Why the first generator produced meaningless squiggles: it put random tiles between the outer dots, never closed the border (curves bounced back, leaving open strokes) and had no rule that dots must be enclosed.

1. **Same three tiles** (CROSS, CURVE_A, CURVE_B) = the only three ways a curve can pass through a cell.
2. **Diamond (checker) lattice:** dots sit on alternate vertices (x+y even), the classic pulli layout. Every cell then touches exactly two dots and one curve tile wraps both, so "every cell wraps its dots" gives one ring per dot. Turning cells into CROSS links neighbouring rings into long curves - how sikku kolam is drawn by hand. (On a full square lattice a cell touches four dots but can wrap only two, so rings round every dot are impossible.)
3. **Cells = the cells between two dots.** (An earlier version also kept a ring of cells outside the outermost dots; that drew an extra scalloped line that real kolams do not have - found by overlaying a reconstruction on a photo.) The border of this cell set is walked as a closed cycle and every curve reaching it is joined to the next border port by a cap, so each port has exactly two arcs and everything splits into closed curves (tested). Convex, straight and reflex corners get differently shaped caps, so **any region works**, not only rectangles.
4. **Cap phase:** of the two ways to pair border ports, the generator keeps a phase under which the drawing is symmetric **and** the caps wrap the dots (checked, not assumed).
5. **Enclosure rule:** a design is accepted only if every dot has its own region, by flood-filling a raster of the curves.
6. **Symmetry** by assigning one tile per symmetry orbit.
7. **Search:** settings with at most 10 free symmetry orbits are checked exhaustively and the seed picks one of the valid designs. For larger ones, random assignments almost never satisfy the enclosure rule, so it anneals from the valid all-rings design, flipping orbits and keeping only valid designs, maximising "few long loops + plenty of curves". With a seed the search runs a fixed number of steps, so the result does not depend on machine speed.

Shapes: `diamond` = a rectangle of cells on the tile grid (outline looks like a diamond after the 45 deg view turn); `square` = a diamond of dots on the tile grid (a square block of dots, like the cloth kolam).
Observed, not proven: with 2/4/8-fold symmetry the designs found often keep a separate ring or tip loops, so a single loop was found mostly without symmetry.

## Analyzer for diamond kolams (`analyzer/sikku.py`)

Why the first analyzer failed on real photos: (a) it assumed dots on every corner of a square grid; (b) the shared preprocessing **squashed every image into a 512x512 square**, distorting any non-square photo (a 16:9 photo by >40%); (c) it would read "tiles" from whatever lattice it could fit, so objects in a room became a "kolam".

Pipeline: aspect-preserving resize (tries 900 px, then 560 px, keeps the more reliable result) -> blob dot detector (small round isolated blobs of the dominant size, any colour) -> lattice from nearest-neighbour vectors -> RANSAC homography with refinement (rotation, perspective) -> region = every checker vertex inside the convex hull of the lattice dots (a missed dot does not shrink it), cells = those between two dots -> each cell rectified and matched (polarity/hue-invariant ink map) against two templates: CROSS or the ring tile for its two dots -> rebuild with `kolam.closed`.
**Support gate:** at least 60% of the expected dot positions need a detected dot and at least 60% of detected circles must fit the lattice, otherwise it refuses.

### Round-trip results (`scripts/sikku_eval.py`, 24 generated designs: diamond and square shapes, sizes 8-12, all symmetries)
Exact = every cell correct, up to the rotation/reflection of the analysis frame. **These are synthetic images from the same renderer: they show the pipeline is correct, not that real photos work.**

| Condition | Exact | Refused | Mean cell accuracy |
|---|---|---|---|
| clean; blur 1.5; noise 25; blur 1 + noise 15; contrast 0.35; JPEG q20; dark-on-paper; cream-on-maroon | 24/24 each | 0 | 1.000 |
| rotation 17 deg; perspective tilt; rotation 30 + tilt; noise 60; contrast 0.15; 320 px image | 24/24 each | 0 | 1.000 |
| **blur sigma 3 (heavy)** | **16/24** | 0 | 0.983 |
| **blur 2 + noise 30 + contrast 0.4 together** | **18/24** | 0 | 0.987 |

An earlier version of this table (ring border, 512 px squash) reported 32/32 on heavy blur; after the fixes below, heavy blur is a real weak spot and is reported as one.

### Real photos (no hand labels yet)
Two photos were run by hand: a framed diamond kolam (37 dots, cropped) and the cloth kolam (81 dots, 144 cells). `scripts/photo_fidelity.py` projects the reconstruction onto the photo and measures how many curve points lie on a strand centre-line (precision) and how many centre-line pixels lie near a curve (recall), with controls:

| Photo | Reading (p / r) | Random tiles, same lattice | Lattice shifted half a cell |
|---|---|---|---|
| framed kolam | 0.94 / 0.97 | 0.89 / 0.89 | 0.24 / 0.37 |
| cloth kolam (two crops) | 0.70 / 0.80-0.82 | 0.63-0.64 / 0.71-0.73 | 0.17 / 0.25 |

Reading it honestly: the **lattice and region fit are right** (shifting it destroys the score), and the **reading beats random tiles by about 6-9 points**, but that is not a per-cell accuracy: the metric also penalises small geometry differences (the cloth's loops are rounder and thicker than the model's), and a good share of cell shapes are common to many tilings. 28 of the cloth's 144 cells are flagged low-confidence. **The way to get a real number is to hand-correct the auto-fit in the labelling tool and run `scripts/eval_real_sikku.py`.** The same photo **without** a crop box is refused.

---

## Evaluation Results

All numbers below are from `datasets/synthetic_v2` (1,500 images, seed 7; models trained on its
`train` split only) and are measured on its **291 held-out `val` images**. Reproduce with
`scripts/gen_dataset_v2.py`, `run_comparison.py` and `scripts/stress_test.py`.

A re-run on a regenerated copy of the dataset (same script and seed, Python 3.12) gave grid detection 96.9%
and end-to-end tile accuracy 96.4% for template, CNN v1 and CNN v2, about 1 point below the tables here
(gradient baseline 33.2%). `output/comparison_results.json` records that run and its library versions. The cause of
the difference has not been investigated; re-run on your own machine before quoting either set.

### What the evaluation protocol fixes
Earlier numbers in this README (27.9% / 69.1% / 13% / 37%, "17% grid accuracy") came from a protocol with four problems:
1. **Wrong cell boxes.** The dataset code assumed a fixed margin, but `render()` calls `tight_layout()`, so stored boxes were ~8% too large and ~7 px off. The CNN trained on different crops from the ones it saw at test time. Fixed (`scripts/relabel_bboxes.py` repairs old datasets).
2. **Training images were scored.** `evaluate_on_dataset` looped over every label file. Now `split="val"` by default.
3. **Unreadable images.** The generator allowed e.g. near-white lines on white paper (CIE-Lab distance 6 to 9). 156 of the 500 original images (31%) had a line/background CIE-Lab distance under 40, and 93 (19%) under 20. On the original validation cells, tile accuracy was 78.5% where luminance contrast was under 40 grey levels and 100% above. Such pairs are now rejected (`min_contrast_lab=40`).
4. **Ill-defined symmetry metric.** The label is the generation *constraint*, not the real symmetry (e.g. 243 of 368 "4-fold" images are actually 8-fold), capping any analyzer at 79%. Now compared with `detect_symmetry` on the ground-truth tiles.

Dot detection was **not** the bottleneck any more: the stale "17%" figure no longer applies (97.4% on the original 500 images; 91% with colour removed).

### Tile classification, ground-truth grid (isolates the classifier)
| Method | Tile accuracy | 95% CI |
|---|---|---|
| Gradient orientation (original "classical") | 34.2% | [31.8, 36.5] |
| Majority-class baseline | 34.2% | |
| Template matching (new classical) | 100.0% | |
| CNN v1 (original, raw grayscale) | 100.0% | |
| CNN v2 | 100.0% | |

The original classical baseline predicts CROSS for every cell (chance level): gradient orientation cannot separate the two curved tiles. **On clean synthetic images every sensible classifier saturates at 100%, so this benchmark cannot rank them.** Use the stress tests and real images for that.

### End-to-end (dot detection + lattice fit + classification)
| Method | Tile acc. (all cells) | 95% CI (resampling images) | Given grid found | Exact Kolam | Symmetry |
|---|---|---|---|---|---|
| Gradient (original) | 33.7% | [31.1, 36.1] | 34.6% | 5.5% | 41.9% |
| Template matching | 97.4% | [95.0, 99.3] | 99.9% | 97.6% | 97.6% |
| CNN v1 | 97.3% | [94.9, 99.3] | 99.8% | 97.6% | 97.6% |
| CNN v2 | 97.4% | [95.0, 99.3] | 99.9% | 97.6% | 97.6% |

Grid detection: 97.9% (285/291). All six failures are on the dark blue-grey background. A failed grid counts all its cells as wrong.

### Robustness (stress tests, 80 val images, 1,180 cells, ground-truth grid) - `output/stress_curves.png`
- **Blur** (sigma 4.5): template 100%, CNN v2 99.9%, **CNN v1 82.5%**.
- **Low contrast** (12% of original): template 100%, CNN v2 100%, CNN v1 97.5%.
- **JPEG quality 5, uneven lighting:** all methods >= 98%.
- **Pixel noise** (sigma 50 / 80): **CNN v1 98.1% / 93.6%** beats CNN v2 (95.6% / 90.4%) and template (96.4% / 90.8%). Per-cell normalisation amplifies noise; noise augmentation did not close the gap.

### Loop structure of the tile model (`scripts/loop_structure_experiment.py`)
**A single-loop Kolam is impossible in this model.** Curves that reach the grid edge bounce back through the same port, so each boundary-to-boundary chain becomes an out-and-back "loop". Verified on 1,000 random grids: exactly (rows-1)+(cols-1) loops touch the boundary, and all 8,000 of them traverse every arc in both directions. Therefore `loop_count >= 2(n-1)` for any tiles, "all loops close" holds by construction, and the generator's "target loops = 1" can never succeed (the API now rejects it). `kolam.tracer.split_loops` separates open strokes from genuine closed loops.
Within that model the number of genuine closed loops depends strongly on symmetry and on dot-count parity, e.g. for 7x7 dots the share of tile assignments with no interior closed loop is 63.8% (no symmetry), 13.9% (horizontal mirror), 44.8% (4-fold), 8.8% (8-fold). These are properties of this model, not of Kolam in general.

---

## Datasets (Honest Counts)

| Dataset | Images | Cells | Source | Usage |
|---|---|---|---|---|
| `synthetic` (v1) | 500 | 6,393 | Engine-generated + augmentation; labels repaired by `relabel_bboxes.py` | Legacy |
| `synthetic_v2` | 1,500 (1,209 train / 291 val) | 20,426 | Engine-generated, min contrast enforced, dots in line colour half the time | Training + validation |
| Real | 9 uploaded, 0 labelled | 0 | Uploaded through the labelling tool | Testing only, once labelled |

> Synthetic accuracy says nothing yet about real photos. The synthetic images are clean renders of exactly the tile geometry the classifiers were built for. RQ1 (does synthetic-only training generalise to real Kolams?) is **still unanswered** until real images are labelled.

---

## Research Questions

**RQ1:** Can synthetic-only training generalise to real Kolam images? - *Open.* Needs the real test set.

**RQ2:** How do symmetry constraints shape the loop structure?
- *Legacy tile engine:* curves bounce off the edge, so single-loop designs are impossible there (see "Loop structure" above).
- *Current generator (`kolam/closed.py`):* the border is closed with caps, so curves wrap the outermost dots and every curve is a closed loop. With 2/4/8-fold symmetry the designs found often keep a separate ring or tip loops; single loops were found mostly without symmetry. This is an observation from the search, not a proof or a systematic count. A systematic study across sizes and symmetries is open.

---

## Team

| Person | Phases | Responsibility |
|--------|--------|----------------|
| Person A | 1-4 | Core engine, symmetry, generator, web app |
| Person B | 5-8 | Datasets, CV pipeline, CNN, reconstruction |
| Both | 0, 9-11 | Spec, evaluation, packaging, stretch goals |

---

## Known Limitations

1. **Scope:** kolams whose dots lie on the diamond (checker) lattice and whose strands are "ring around each dot, or cross" (hug/cross cells). Other construction styles, freehand designs and non-lattice kolams are not represented. On the cloth photo the model's loops do not match the real strands exactly.
2. **No ground-truth accuracy on real photos yet.** Everything above on real images is a fit-quality measurement, not a cell accuracy; synthetic round trips are easy by construction.
3. **Photos need a crop box** (otherwise round objects in the room break the lattice and the analyzer refuses). One kolam per image, front-on or mildly tilted, outer dots visible; at least 6 detected dots and at most 1,500 cells.
4. **Heavy blur** (sigma 3 at 640 px) drops exact reconstructions to 67%.
5. **Legacy engine:** the random-tile engine and the square-lattice analyzer/CNN are kept for the labelling tool and comparison. Their border bounces curves, so patterns have open strokes; their accuracy numbers are on clean synthetic data only.
6. **Cap shape** (smooth arcs around the outermost dots) is a design choice; hand-drawn kolams sometimes end in sharper tip loops.
7. **Gen AI layer:** not implemented (stretch goal).
8. The labelling page was tested with simulated mouse/keyboard events in jsdom (`tests/js/label_ui.test.js`), not in a real browser.

---

## Future Work

- Collect and label 50-100 real Kolam images; run `scripts/run_evaluation_v2.py` on them (zero-shot first, then fine-tuning with cross-validation)
- Label 50+ real kolam photos with the diamond labelling mode and score them with `scripts/eval_real_sikku.py`; automatic kolam localisation (so the crop box is optional); other dot layouts (hexagonal, stars) and other strand styles
- Tip loops (single loops around outer tip dots) instead of uniform scalloped caps
- Noise-robust normalisation (denoise before scaling) and harder synthetic conditions (perspective, shadows, powder texture)
- Gen AI layer: natural language -> generator parameters (validated), vision model as a second opinion
- Diagonal dot lattices

---

## License

This project is for educational and research purposes as a college mini-project.
