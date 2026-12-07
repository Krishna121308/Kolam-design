"""Tests for the v2 analyzer pieces: normalisation, template classifier, lattice
fit / rectification, dataset geometry, loop split, and the web API."""
import io
import json
import os

import cv2
import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

from kolam.models import KolamGrid, TileType
from kolam.tracer import trace_all_loops, split_loops, min_possible_loops
from kolam.dataset import _render_to_pil, _compute_cell_bboxes, lab_distance
from analyzer.cell_features import normalize_cell, classify_cell_template, get_templates
from analyzer.lattice_fit import fit_lattice, rectify_cell, extract_cells_rectified

TILES = [TileType.CROSS, TileType.CURVE_A, TileType.CURVE_B]


def _grid(n=5, seed=0):
    rng = np.random.default_rng(seed)
    t = [[TILES[rng.integers(3)] for _ in range(n - 1)] for _ in range(n - 1)]
    return KolamGrid(rows=n, cols=n, tiles=t, spacing=60.0)


def _bgr(pil):
    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- normalisation
def test_normalize_is_polarity_invariant():
    tmpl = get_templates()[TileType.CURVE_A]
    light_on_dark = (30 + 200 * tmpl).astype(np.uint8)
    dark_on_light = (230 - 200 * tmpl).astype(np.uint8)
    a, b = normalize_cell(light_on_dark), normalize_cell(dark_on_light)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99


def test_normalize_sees_hue_only_contrast():
    # red line on a navy background with the SAME gray brightness
    img = np.full((32, 32, 3), (46, 26, 26), np.uint8)           # BGR navy
    gray_navy = cv2.cvtColor(img[:1, :1], cv2.COLOR_BGR2GRAY)[0, 0]
    red = None
    for v in range(10, 255):
        px = np.array([[[v // 3, v // 3, v]]], np.uint8)          # reddish BGR
        if abs(int(cv2.cvtColor(px, cv2.COLOR_BGR2GRAY)[0, 0]) - int(gray_navy)) <= 1:
            red = px[0, 0]
            break
    assert red is not None
    img[14:18, :] = red
    assert cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[16, 16] == pytest.approx(gray_navy, abs=2)
    assert normalize_cell(img)[16, 16] > 0.5                      # grayscale would see nothing


def test_flat_cell_has_no_ink():
    assert normalize_cell(np.full((32, 32), 120, np.uint8)).max() == 0.0


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("polarity", [1, -1])
def test_template_classifier_recovers_each_tile(tile, polarity):
    t = get_templates()[tile]
    cell = (128 + polarity * 100 * t).astype(np.uint8)
    assert classify_cell_template(cell)[0] == tile


# ------------------------------------------------------------- dataset geometry
def test_label_corners_match_rendered_dots():
    """The stored cell corners must sit on the dots that were actually drawn."""
    g = _grid(4)
    pil, geom = _render_to_pil(g, 256, "#ffffff", "#000000", 2.0, dot_color="#ff0000")
    img = _bgr(pil)
    mask = cv2.inRange(img, (0, 0, 180), (80, 80, 255))            # the red dots
    n, _, _, cent = cv2.connectedComponentsWithStats(mask)
    dots = cent[1:]
    assert len(dots) == 16
    cells = _compute_cell_bboxes(g, 256, geom)
    for c in cells:
        for x, y in c["corners"]:
            assert np.min(np.hypot(dots[:, 0] - x, dots[:, 1] - y)) < 2.0


def test_rotation_is_applied_to_corners():
    g = _grid(3)
    _, geom = _render_to_pil(g, 256, "#ffffff", "#000000", 2.0)
    a = _compute_cell_bboxes(g, 256, geom, 0.0)[0]["corners"]
    b = _compute_cell_bboxes(g, 256, geom, 5.0)[0]["corners"]
    assert a != b


def test_lab_distance_orders_contrast():
    assert lab_distance("#ffffff", "#f5f5f5") < 15
    assert lab_distance("#ffffff", "#000000") > 200


# --------------------------------------------------------------- lattice fit
def _lattice_points(rows, cols, sp, angle_deg, origin=(100, 80)):
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = [R @ np.array([c * sp, r * sp]) + origin for r in range(rows) for c in range(cols)]
    return np.array(pts)


@pytest.mark.parametrize("angle", [0, 4, -7, 12])
def test_lattice_fit_recovers_rotation(angle):
    pts = _lattice_points(5, 5, 40, angle)
    fit = fit_lattice(pts, 5, 5, 40)
    assert fit is not None and fit.inliers == 25
    assert fit.rotation_deg == pytest.approx(angle, abs=0.5)
    # corner of cell (0,0) must be the first dot
    assert np.allclose(fit.corners(0, 0)[0], pts[0], atol=0.5)


def test_lattice_fit_survives_missing_and_spurious_dots():
    pts = _lattice_points(6, 6, 35, 3)
    pts = np.delete(pts, [4, 17], axis=0)                       # two dots missed
    pts = np.vstack([pts, [[250.0, 20.0]]])                      # one false detection
    fit = fit_lattice(pts, 6, 6, 35)
    assert fit is not None and fit.inliers >= 33
    assert fit.rms_error < 1.0


def test_rectify_cell_roundtrip_on_rotated_image():
    g = _grid(4, seed=3)
    pil, geom = _render_to_pil(g, 256, "#ffffff", "#000000", 2.5)
    rot = pil.rotate(6, fillcolor=(255, 255, 255))
    img = _bgr(rot)
    cells = _compute_cell_bboxes(g, 256, geom, 6.0)
    ok = 0
    for c in cells:
        crop = rectify_cell(img, np.array(c["corners"]))
        ok += classify_cell_template(crop)[0].value == c["tile"]
    assert ok == len(cells)


# --------------------------------------------------------------- loop split
def test_loop_split_invariant_on_random_grids():
    for n in (3, 4, 5, 6):
        for seed in range(40):
            g = _grid(n, seed)
            loops = trace_all_loops(g)
            open_s, closed = split_loops(g, loops)
            assert len(open_s) == min_possible_loops(n, n)
            assert len(open_s) + len(closed) == len(loops)
            assert len(loops) >= min_possible_loops(n, n)


def test_single_loop_is_impossible():
    # exhaustive for 3x3 dots (2x2 cells)
    import itertools
    for combo in itertools.product(TILES, repeat=4):
        g = KolamGrid(rows=3, cols=3, tiles=[list(combo[:2]), list(combo[2:])], spacing=60.0)
        assert len(trace_all_loops(g)) >= 4


# --------------------------------------------------------------------- web API
@pytest.fixture(scope="module")
def client():
    from webapp.app import app
    return app.test_client()


def _png_bytes(g, bg="#ffffff", line="#000000"):
    pil, _ = _render_to_pil(g, 256, bg, line, 2.5, dot_color=line)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def test_analyze_page_loads(client):
    assert client.get("/analyze").status_code == 200


def test_api_analyze_rebuilds_known_kolam(client):
    g = _grid(5, seed=11)
    r = client.post("/api/analyze", data={"file": (io.BytesIO(_png_bytes(g)), "k.png"), "method": "template", "style": "square"},
                    content_type="multipart/form-data").get_json()
    assert r["success"] and r["grid_size"] == "5x5"
    assert r["tiles"] == g.to_symbol_grid()
    assert r["open_strokes"] == 8 and r["stroke_order"]


def test_api_analyze_rejects_bad_input(client):
    post = lambda **kw: client.post("/api/analyze", content_type="multipart/form-data", **kw)
    assert post(data={}).status_code == 400
    assert post(data={"file": (io.BytesIO(b"x"), "k.exe")}).status_code == 400
    assert post(data={"file": (io.BytesIO(b"x"), "k.png"), "method": "nope"}).status_code == 400
    assert post(data={"file": (io.BytesIO(b"notanimage"), "k.png")}).status_code == 422


def test_api_analyze_reports_missing_grid(client):
    blank = np.full((200, 200, 3), 255, np.uint8)
    ok, buf = cv2.imencode(".png", blank)
    r = client.post("/api/analyze", data={"file": (io.BytesIO(buf.tobytes()), "b.png"), "style": "square"},
                    content_type="multipart/form-data").get_json()
    assert r["success"] is False and "dot grid" in r["error"]


@pytest.mark.skipif(not os.path.exists("models/tile_cnn_v2.pth"), reason="CNN v2 weights not present")
def test_api_analyze_cnn_v2(client):
    pytest.importorskip("torch")
    g = _grid(4, seed=5)
    r = client.post("/api/analyze", data={"file": (io.BytesIO(_png_bytes(g)), "k.png"), "method": "cnn_v2", "style": "square"},
                    content_type="multipart/form-data").get_json()
    assert r["success"] and r["tiles"] == g.to_symbol_grid()


def test_generate_rejects_impossible_loop_target(client):
    r = client.post("/api/generate", json={"rows": 5, "cols": 5, "symmetry": "none", "target_loops": 1})
    assert r.status_code == 400 and "impossible" in r.get_json()["error"]
    ok = client.post("/api/generate", json={"rows": 5, "cols": 5, "symmetry": "4-fold", "seed": 1}).get_json()
    assert ok["success"] and ok["open_strokes"] == 8
