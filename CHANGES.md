# Changes in this update

## Update 7: ready for deployment
- Docker runs gunicorn and honours `PORT`; datasets, tests, docs and output stay out of the image.
- `DISABLE_LABELLING=1` switches off the labelling tool on a public site.

## Update 6: MLflow experiment tracking
- `scripts/mlflow_train.py` records training and evaluation runs for CNN v1 and v2.
- `mlflow` added to `requirements-dev.txt`; the run database and artifacts are git-ignored.

## Update 5: logging, configuration, pinned versions
- Application log in `logs/app.log` and the console: request id, status, latency, failure reason, tracebacks.
- `SECRET_KEY` is read from the environment; debug mode is off unless `FLASK_DEBUG=1`.
- Dependencies pinned; torch listed; test tools moved to `requirements-dev.txt`.
- CI and Docker install the CPU build of torch first; CI also runs `test_labelling.py`.
- 207 tests passed (Linux, Python 3.11).

Test counts below in Updates 1-3 are the counts at the time of each update.
Current: **202 passed, 0 failed, 0 skipped** (`python -m pytest tests/ test_labelling.py`) and 14 JS UI checks.

## Update 4: reliability fixes
- **Animation no longer scrolls the page** (`scrollIntoView` replaced by scrolling only the step list). Generating a new kolam stops the running animation; playing a fully drawn kolam now starts from an empty canvas.
- **New design on every click:** small search spaces are enumerated, the page sends the designs already shown, and the API reports when none are left.
- **Seeds reproduce:** seeded searches run a fixed number of steps instead of a time limit. Seeds from before this update give different designs.
- `run_comparison.py` uses the `synthetic_v2` val split, all four classifiers and the `evaluate_v2` protocol.
- Labelling tests use temporary folders; `datasets/synthetic_v2/` is git-ignored; `demo.py` reads the test count from pytest.

## Update 3: your cloth kolam + labelling tool (reported: "analyzer not working", "can't move the squares")
- **Analyzer style was set to "Square grid tiles (legacy)"** in your screenshot, which gives the old "Could not find a regular dot grid" message. In the diamond style your cloth kolam *also* failed, for a deeper reason: it is a **square block of dots**, which on the tile grid is a diamond-shaped region, and the model only supported full rectangles (hence "lattice spans 18-20 cells").
- **Model generalised to any region** (`kolam/closed.py`: `boundary_cycles`, `Layout`, `make_layout`, shapes `diamond`/`square`). Generator has a **Shape** option; the Analyzer builds the region from the detected dots.
- **Border fixed:** cells are now only those *between two dots*, so caps wrap the outermost dots. The earlier extra outer ring drew a scalloped line that real kolams lack (found by overlaying the reconstruction on your photo). `border="ring"` keeps the old behaviour.
- **Aspect ratio:** the shared preprocessing squashed every image to 512x512; the diamond analyzer now resizes uniformly and tries two sizes.
- **Labelling tool:** drag/scroll/arrow keys for the square grid (it had no mouse handling at all; the "Shift+scroll" hint had no code behind it), and a **diamond mode**: auto-fit, click the wrong cells, save. `scripts/eval_real_sikku.py` scores the analyzer against those labels.
- Bugs found on the way: `build_arcs` with dict tiles used `dict.get(i, j)`; symmetric cap phase chosen without checking that it wraps the dots.
- **Honest result changes:** heavy-blur robustness is lower than previously reported (see README); real-photo fit is measured, but per-cell accuracy needs your labels.
- 193 tests (+ `tests/js/label_ui.test.js`, 14 UI checks).

# Update 2

## Update 2: proper kolams (reported: "generator makes meaningless curves; analyzer reads the wrong part of the image")
- **Generator rebuilt** (`kolam/closed.py`, `/api/kolam`): closed border, diamond dot lattice, every dot enclosed, symmetric, scored search. Previews: `ui_sheet.png`.
- **Analyzer for real diamond kolams** (`analyzer/sikku.py`, `sikku_dots.py`): finds dots, fits the diamond lattice with a homography, reads each cell, rebuilds with the generator's engine. Photo test: `photo_result.png`.
- **No more invented kolams:** support gate on both analyzers; the room photo without a crop is now refused with a reason.
- **Drag-to-crop** on the Analyzer page (`crop` form field).
- 29 new tests (suite = 174), `scripts/sikku_eval.py` round-trip evaluation.
- Root causes found: random tiles never enclose every dot (<0.5% pass on 5x5); a full square dot lattice cannot ring every dot (a cell touches 4 dots but wraps 2); the old analyzer assumed a square lattice but real kolams use the diamond (checker) layout.

# Update 1

## Bugs found and fixed
| # | Problem | Evidence | Fix |
|---|---|---|---|
| 1 | Stored cell boxes ignored `tight_layout()`: ~8% too large, ~7 px off. CNN trained on different crops from those used at analysis time. | label origin 42 / spacing 85.5 vs detected 48.7 / 78.8 (3x3) | `kolam/dataset.py` reads the real transform; `scripts/relabel_bboxes.py` repairs existing datasets (median corner error now 0.72 px) |
| 2 | `evaluate_on_dataset` scored train + val images | no split filter in the loop | `split="val"` default; `analyzer/evaluate_v2.py` |
| 3 | Gradient "classical" baseline = chance level (predicts CROSS everywhere, 33.6% = majority class) | confusion matrix | kept for reference; new template-matching baseline |
| 4 | Generator produced unreadable images (near-white on white, dark grey on navy) | 156/500 under Lab distance 40 | `min_contrast_lab=40` |
| 5 | Symmetry metric compared with the generation constraint, not true symmetry (capped at 79%) | 243/368 "4-fold" images are 8-fold | compare with `detect_symmetry` on ground-truth tiles |
| 6 | `app.run()` placed before the `/label` routes: labelling tool absent when started with `python -m webapp.app` | file order | moved to end of file |
| 7 | Single-loop Kolams impossible; "loops" at the border are open strokes traced out and back | 1000/1000 grids, 8000/8000 boundary loops | `split_loops`, `min_possible_loops`; API rejects impossible targets; **model change recommended (see README)** |
| 8 | README "17% grid accuracy" stale | measured 97.4% (500 imgs) | README rewritten with verified numbers |

## New
- `analyzer/cell_features.py` polarity/hue-invariant ink maps + template classifier
- `analyzer/lattice_fit.py` homography lattice fit, rectified crops (rotation / perspective)
- `analyzer/cnn_v2.py` CNN on normalised crops, symmetry (A<->B swap) + noise/blur/contrast augmentation, no model selection on val
- `analyzer/evaluate_v2.py`, `scripts/run_evaluation_v2.py` honest oracle / end-to-end evaluation, bootstrap CIs
- `analyzer/stress.py`, `scripts/stress_test.py` robustness curves
- `/analyze` page + `/api/analyze` upload -> detect -> rebuild -> step-by-step animation
- `scripts/gen_dataset_v2.py`, `scripts/loop_structure_experiment.py`
- `tests/test_analyzer_v2.py` (26 tests; suite is now 145)

## To apply on your machine
```
python scripts/relabel_bboxes.py                 # repair datasets/synthetic labels (backs up originals)
python scripts/gen_dataset_v2.py 1500 7          # creates datasets/synthetic_v2 (does not touch datasets/synthetic)
python -c "from analyzer.cnn_v2 import train_cnn_v2; train_cnn_v2('datasets/synthetic_v2', epochs=8)"
python scripts/run_evaluation_v2.py e2e && python scripts/run_evaluation_v2.py report
python -m webapp.app                              # http://localhost:5000/analyze
```
`models/tile_cnn_v2.pth` is included (trained on `synthetic_v2`, seed 7).
