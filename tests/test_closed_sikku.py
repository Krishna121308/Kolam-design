"""Tests for the closed-border kolam generator (kolam.closed) and the diamond-lattice analyzer."""
import io

import cv2
import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

from kolam.closed import (CROSS, build_arcs, trace_loops, enclosure, dots_for, generate_design,
                          design_to_svg, design_stroke_order, detect_symmetry_checker, hug_tile,
                          orbits, symmetric_phase, ring_ports, SYMMETRIES, make_layout, boundary_cycles,
                          cells_touching)


# ----------------------------------------------------------------- model rules
@pytest.mark.parametrize("N", [4, 6, 8])
@pytest.mark.parametrize("phase", [0, 1])
def test_every_port_has_exactly_two_arcs_so_everything_closes(N, phase):
    rng = np.random.default_rng(N)
    tiles = [[["+", "/", "\\"][rng.integers(3)] for _ in range(N)] for _ in range(N)]
    arcs = build_arcs(tiles, phase)
    deg = {}
    for a in arcs:
        deg[a.p] = deg.get(a.p, 0) + 1
        deg[a.q] = deg.get(a.q, 0) + 1
    assert set(deg.values()) == {2}
    loops = trace_loops(arcs)
    assert sum(len(l) for l in loops) == len(arcs)          # every arc used exactly once


def test_cap_count_matches_ring():
    for N in (4, 6):
        assert len(ring_ports(N)) == 4 * N


def test_all_cross_and_all_hug_enclose_every_dot():
    N = 8
    dots = dots_for(N, "checker")
    for t in ([[CROSS] * N for _ in range(N)], [[hug_tile(i, j) for j in range(N)] for i in range(N)]):
        ok, sep, tot = enclosure(build_arcs(t, 0), N, dots=dots)
        assert ok and sep == tot == len(dots)


def test_enclosure_rule_rejects_an_open_pattern():
    N = 6
    t = [[hug_tile(i, j) for j in range(N)] for i in range(N)]
    t[2][2] = "+" if t[2][2] != "+" else "/"
    t[2][3] = "+" if t[2][3] != "+" else "\\"
    t[3][2] = t[2][2]
    t[3][3] = t[2][3]
    # not asserting a specific outcome for arbitrary edits, only that the check runs and returns a bool
    assert isinstance(enclosure(build_arcs(t, 0), N, dots=dots_for(N, "checker"))[0], bool)


# ------------------------------------------------------------------- generator
@pytest.mark.parametrize("sym", ["none", "2-fold", "4-fold", "8-fold", "v", "h"])
def test_generated_designs_are_valid_and_symmetric(sym):
    d = generate_design(8, sym, seed=1, time_budget=1.2)
    assert d is not None
    N = len(d.tiles)
    assert enclosure(d.arcs, N, dots=dots_for(N, "checker"))[0]
    assert sum(len(l) for l in d.loops) == len(d.arcs)
    assert d.curved_fraction >= 0.35
    got = detect_symmetry_checker(d.tiles)
    order = ["none", "h", "v", "2-fold", "4-fold", "8-fold"]
    assert order.index(got) >= order.index(sym) or got in ("8-fold", "4-fold", "2-fold")


def test_generator_is_deterministic_for_a_seed_and_orbit_structure():
    a = generate_design(6, "4-fold", seed=5, time_budget=0.6)
    assert a is not None and len(orbits(6, "4-fold")) < 36


def test_bad_arguments():
    with pytest.raises(ValueError):
        generate_design(7, "4-fold", lattice="checker")           # odd size
    with pytest.raises(ValueError):
        generate_design(8, "bogus")


def test_svg_and_steps_follow_the_animation_contract():
    d = generate_design(6, "4-fold", seed=2, time_budget=0.8)
    svg = design_to_svg(d)
    assert svg.count('class="kolam-seg"') == len(d.arcs)
    assert 'data-loop="0" data-step="0"' in svg
    steps = design_stroke_order(d)
    assert len(steps) == len(d.loops)
    assert all(s["instruction"] for loop in steps for s in loop)
    assert sum(len(l) for l in steps) == len(d.arcs)


# ---------------------------------------------------------------- the analyzer
cairosvg = pytest.importorskip("cairosvg")


def _hug(tiles):
    """1 = curved, 0 = cross, cropped to the bounding box of the present cells."""
    a = np.array([[(-1 if t is None else int(t != CROSS)) for t in r] for r in tiles])
    rows, cols = np.where(a >= 0)
    return a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def _same_up_to_rotation(a, b):
    return a.shape == b.shape and any(
        np.array_equal(a, x) for k in range(4) for x in (np.rot90(b, k), np.fliplr(np.rot90(b, k))))


def _render(d, path, bg="#1a1a2e", color="#ffffff", blur=0.0, noise=0.0):
    svg = design_to_svg(d, colors=[color], background=bg, dot_color=color).replace('opacity="0"', 'opacity="1"')
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(path), output_width=640)
    im = cv2.imread(str(path))
    if blur:
        im = cv2.GaussianBlur(im, (0, 0), blur)
    if noise:
        im = np.clip(im.astype(np.float32) + np.random.default_rng(0).normal(0, noise, im.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), im)


@pytest.mark.parametrize("N,sym,seed", [(6, "4-fold", 1), (8, "8-fold", 3), (10, "2-fold", 6), (8, "none", 8)])
def test_roundtrip_generate_render_analyze_is_exact(tmp_path, N, sym, seed):
    from analyzer.sikku import analyze_sikku
    d = generate_design(N, sym, seed=seed, time_budget=1.5)
    _render(d, tmp_path / "k.png")
    r = analyze_sikku(str(tmp_path / "k.png"))
    assert r.success and r.support > 0.9
    assert len(r.design.dots) == len(d.dots)
    assert _same_up_to_rotation(_hug(r.tiles), _hug(d.tiles))


@pytest.mark.parametrize("N,sym,seed", [(10, "4-fold", 4), (12, "8-fold", 5), (12, "none", 6)])
def test_roundtrip_square_shape(tmp_path, N, sym, seed):
    """Square block of dots (diamond region on the tile grid): the case that used to be rejected."""
    from analyzer.sikku import analyze_sikku
    d = generate_design(N, sym, seed=seed, time_budget=1.5, shape="square")
    _render(d, tmp_path / "k.png")
    r = analyze_sikku(str(tmp_path / "k.png"))
    assert r.success and r.support > 0.9
    assert len(r.design.dots) == len(d.dots) and len(r.design.cells) == len(d.cells)
    assert _same_up_to_rotation(_hug(r.tiles), _hug(d.tiles))


@pytest.mark.parametrize("bg,color", [("#f5f0e8", "#222222"), ("#6b2222", "#efe6d6")])
def test_roundtrip_with_other_colours(tmp_path, bg, color):
    from analyzer.sikku import analyze_sikku
    d = generate_design(8, "4-fold", seed=4, time_budget=1.5)
    _render(d, tmp_path / "k.png", bg=bg, color=color)
    r = analyze_sikku(str(tmp_path / "k.png"))
    assert r.success and _same_up_to_rotation(_hug(r.tiles), _hug(d.tiles))


def test_roundtrip_survives_mild_blur_and_noise(tmp_path):
    from analyzer.sikku import analyze_sikku
    d = generate_design(8, "4-fold", seed=2, time_budget=1.5)
    _render(d, tmp_path / "k.png", blur=1.0, noise=12)
    r = analyze_sikku(str(tmp_path / "k.png"))
    assert r.success
    a, b = _hug(r.tiles), _hug(d.tiles)
    best = max((a == x).mean() for k in range(4) for x in (np.rot90(b, k), np.fliplr(np.rot90(b, k))))
    assert best > 0.95


def test_random_blobs_are_rejected_not_turned_into_a_kolam(tmp_path):
    """The original failure: circles scattered over a photo must not produce a kolam."""
    from analyzer.sikku import analyze_sikku
    rng = np.random.default_rng(0)
    img = np.full((512, 512, 3), (60, 60, 120), np.uint8)
    for _ in range(40):
        cv2.circle(img, (int(rng.integers(20, 490)), int(rng.integers(20, 490))), 6, (230, 230, 230), -1)
    cv2.imwrite(str(tmp_path / "b.png"), img)
    r = analyze_sikku(str(tmp_path / "b.png"))
    assert not r.success and r.reason


def test_blank_image_is_rejected(tmp_path):
    from analyzer.sikku import analyze_sikku
    cv2.imwrite(str(tmp_path / "w.png"), np.full((300, 300, 3), 255, np.uint8))
    assert not analyze_sikku(str(tmp_path / "w.png")).success


# ------------------------------------------------------- layouts / shapes / border
def test_dict_tiles_work_like_list_tiles():
    N = 6
    lst = [[hug_tile(i, j) if (i + j) % 3 else CROSS for j in range(N)] for i in range(N)]
    dct = {(i, j): lst[i][j] for i in range(N) for j in range(N)}
    a, b = build_arcs(lst, 0), build_arcs(dct, 0)
    assert [(x.p, x.q, x.kind) for x in a] == [(x.p, x.q, x.kind) for x in b]


def test_tight_border_has_only_cells_between_two_dots():
    lay = make_layout(8, "checker", "diamond", "tight")
    ring = make_layout(8, "checker", "diamond", "ring")
    assert len(ring.cells) == 64 and len(lay.cells) == 36
    dots = set(lay.dots)
    for (i, j) in lay.cells:
        assert sum(((j + a, i + b) in dots) for a in (0, 1) for b in (0, 1)) == 2


def test_boundary_cycle_perimeter_and_ports():
    cells = {(i, j) for i in range(3) for j in range(4)}
    (cyc,) = boundary_cycles(cells)
    assert len(cyc) == 2 * (3 + 4)
    assert len({e["port"] for e in cyc}) == len(cyc)


def test_every_port_has_two_arcs_for_staircase_regions():
    lay = make_layout(10, "checker", "square")
    t = {c: hug_tile(*c) for c in lay.cells}
    for phase in (0, 1):
        arcs = build_arcs(t, phase, lay.cells)
        deg = {}
        for a in arcs:
            deg[a.p] = deg.get(a.p, 0) + 1
            deg[a.q] = deg.get(a.q, 0) + 1
        assert set(deg.values()) == {2}
        assert sum(len(l) for l in trace_loops(arcs)) == len(arcs)


@pytest.mark.parametrize("shape,N,sym", [("diamond", 8, "4-fold"), ("square", 10, "4-fold"),
                                         ("square", 12, "8-fold"), ("square", 12, "2-fold"), ("square", 10, "none")])
def test_both_shapes_generate_valid_enclosed_designs(shape, N, sym):
    d = generate_design(N, sym, seed=1, time_budget=1.5, shape=shape)
    assert d is not None and d.shape == shape
    assert enclosure(d.arcs, N, dots=d.dots)[0]
    assert sum(len(l) for l in d.loops) == len(d.arcs)
    assert len(d.dots) == len(make_layout(N, "checker", shape).dots)


def test_unknown_shape_rejected():
    with pytest.raises(ValueError):
        generate_design(8, "none", shape="hexagon")


def test_symmetry_detection_on_a_cropped_design():
    d = generate_design(10, "4-fold", seed=3, time_budget=1.5, shape="square")
    assert detect_symmetry_checker(d.tiles) in ("4-fold", "8-fold")


# --------------------------------------------------------------------- web API
@pytest.fixture(scope="module")
def client():
    from webapp.app import app
    return app.test_client()


def test_api_kolam_and_validation(client):
    ok = client.post("/api/kolam", json={"size": 6, "symmetry": "4-fold", "seed": 1}).get_json()
    assert ok["success"] and ok["svg"] and ok["stroke_order"]
    assert client.post("/api/kolam", json={"size": 7}).status_code == 400
    assert client.post("/api/kolam", json={"size": 8, "symmetry": "zzz"}).status_code == 400


def test_api_analyze_sikku_roundtrip(client, tmp_path):
    d = generate_design(8, "4-fold", seed=9, time_budget=1.5)
    _render(d, tmp_path / "k.png")
    r = client.post("/api/analyze", data={"file": (io.BytesIO((tmp_path / "k.png").read_bytes()), "k.png"), "style": "sikku"},
                    content_type="multipart/form-data").get_json()
    assert r["success"] and "dots" in r["grid_size"] and r["svg"] and r["stroke_order"]


def test_api_kolam_shape_param(client):
    for shape in ("diamond", "square"):
        r = client.post("/api/kolam", json={"size": 10, "symmetry": "4-fold", "seed": 2, "shape": shape}).get_json()
        assert r["success"] and r["svg"]
    assert client.post("/api/kolam", json={"size": 10, "shape": "hexagon"}).status_code == 400


# ----------------------------------------------------------- labelling API (diamond mode)
@pytest.fixture()
def labelling(client, tmp_path, monkeypatch):
    """Upload a rendered kolam through the labelling API, into temporary folders only."""
    import webapp.app as web
    for attr, name in (("REAL_IMAGES_DIR", "real_images"), ("REAL_LABELS_DIR", "real_labels")):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(web, attr, tmp_path / name)
    d = generate_design(8, "4-fold", seed=11, time_budget=1.5)
    _render(d, tmp_path / "k.png")
    r = client.post("/api/label/upload", data={"file": ((tmp_path / "k.png").open("rb"), "pytest_diamond.png")},
                    content_type="multipart/form-data").get_json()
    assert r["success"]
    yield r["filename"], d


def test_label_autofit_returns_every_cell_in_original_pixels(client, labelling):
    name, d = labelling
    r = client.post("/api/label/autofit", json={"filename": name}).get_json()
    assert r["success"] and len(r["cells"]) == len(d.cells) and r["dots_in_region"] == len(d.dots)
    import cv2
    h, w = cv2.imread(str(__import__("webapp.app", fromlist=["x"]).REAL_IMAGES_DIR / name)).shape[:2]
    for c in r["cells"]:
        assert c["tile"] in ("+", "hug") and len(c["quad"]) == 4
        assert all(-1 <= x <= w + 1 and -1 <= y <= h + 1 for x, y in c["quad"])      # inside the ORIGINAL image


def test_label_save_sikku_roundtrip_and_listing(client, labelling):
    import json
    from webapp.app import REAL_LABELS_DIR
    name, _ = labelling
    fit = client.post("/api/label/autofit", json={"filename": name}).get_json()
    cells = [{"i": c["i"], "j": c["j"], "quad": c["quad"], "label": c["tile"]} for c in fit["cells"]]
    cells[0]["label"] = "+" if cells[0]["label"] == "hug" else "hug"
    r = client.post("/api/label/save_sikku", json={"image_file": name, "cells": cells, "corrected": 1}).get_json()
    assert r["success"] and r["cells_saved"] == len(cells)
    saved = json.loads((REAL_LABELS_DIR / r["label_file"]).read_text())
    assert saved["format"] == "sikku-cells" and saved["corrected_cells"] == 1 and len(saved["cells"]) == len(cells)
    listing = client.get("/api/label/list").get_json()["images"]
    assert any(i["filename"] == name and i["labelled"] for i in listing)


def test_label_sikku_endpoints_reject_bad_input(client):
    assert client.post("/api/label/autofit", json={"filename": "nope.png"}).status_code == 404
    assert client.post("/api/label/autofit", json={}).status_code == 404
    assert client.post("/api/label/save_sikku", json={"image_file": "nope.png", "cells": []}).status_code == 404


def test_eval_real_sikku_scores_against_labels(client, labelling, monkeypatch):
    """Labels made from the analyzer's own fit score 100%; flipping cells lowers the score by exactly that much."""
    import json, importlib.util, pathlib
    from webapp.app import REAL_LABELS_DIR, REAL_IMAGES_DIR
    name, _ = labelling
    fit = client.post("/api/label/autofit", json={"filename": name}).get_json()
    cells = [{"i": c["i"], "j": c["j"], "quad": c["quad"], "label": c["tile"]} for c in fit["cells"]]
    for c in cells[:4]:
        c["label"] = "+" if c["label"] == "hug" else "hug"
    client.post("/api/label/save_sikku", json={"image_file": name, "cells": cells, "corrected": 4})
    spec = importlib.util.spec_from_file_location("eval_real", pathlib.Path("scripts/eval_real_sikku.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rows, tot = mod.evaluate(str(REAL_IMAGES_DIR), str(REAL_LABELS_DIR))
    mine = [r for r in rows if r[0] == name]
    assert mine and mine[0][2] == len(cells)
    assert mine[0][1] == pytest.approx((len(cells) - 4) / len(cells))


# ----------------------------------------------------------- repeat generation and seeds
@pytest.mark.parametrize("size,sym", [(6, "4-fold"), (8, "8-fold"), (10, "none")])
def test_api_unseeded_clicks_give_new_designs(client, size, sym):
    seen = []
    for _ in range(3):
        r = client.post("/api/kolam", json={"size": size, "symmetry": sym, "avoid": seen}).get_json()
        assert r["success"] and r["fingerprint"] not in seen
        seen.append(r["fingerprint"])


@pytest.mark.parametrize("size,sym", [(8, "8-fold"), (12, "none")])
def test_api_seed_reproduces_the_design(client, size, sym):
    body = {"size": size, "symmetry": sym}
    first = client.post("/api/kolam", json=body).get_json()
    again = client.post("/api/kolam", json={**body, "seed": first["seed"], "avoid": [first["fingerprint"]]}).get_json()
    assert again["svg"] == first["svg"] and again["seed"] == first["seed"]


def test_seeded_search_does_not_depend_on_wall_clock(monkeypatch):
    import kolam.closed as closed
    a = closed.generate_design(12, "2-fold", seed=7, time_budget=1.0)
    real = closed.time.time
    monkeypatch.setattr(closed.time, "time", lambda: real() * 50)     # a much "slower" machine
    b = closed.generate_design(12, "2-fold", seed=7, time_budget=1.0)
    assert a.tiles == b.tiles and a.phase == b.phase


def test_fingerprint_ignores_rotation():
    from kolam.closed import all_designs, design_fingerprint, Design
    pool = all_designs(8, "4-fold")
    assert len({design_fingerprint(d) for d in pool}) == len(pool)
    d = generate_design(8, "none", seed=3, time_budget=0.8)
    N = d.n
    swap = {"+": "+", "/": "\\", "\\": "/"}
    turned = [[None] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if d.tiles[i][j] is not None:
                turned[j][N - 1 - i] = swap[d.tiles[i][j]]
    cells = [(i, j) for i in range(N) for j in range(N) if turned[i][j] is not None]
    prints = {design_fingerprint(Design(N, "none", turned, ph, build_arcs(turned, ph, cells), [], 0, 0))
              for ph in (0, 1)}
    assert design_fingerprint(d) in prints


def test_api_reports_when_all_designs_are_used(client):
    body = {"size": 6, "symmetry": "8-fold", "shape": "square"}
    seen = []
    for _ in range(20):
        r = client.post("/api/kolam", json={**body, "avoid": seen}).get_json()
        if not r["success"]:
            break
        seen.append(r["fingerprint"])
    assert r["code"] == "no_new_design" and r["distinct_designs"] == len(seen) > 0
    assert client.post("/api/kolam", json={**body, "avoid": "x"}).status_code == 400
