"""
Round-trip evaluation of the diamond-kolam analyzer.

generate a design -> render it as an image -> degrade -> analyze -> compare the
recovered cell grid with the true one (up to the 8 rotations/reflections of the
square, because the analysis frame is only defined up to a 90-degree turn).

Metrics: exact reconstruction rate, mean cell accuracy, and how often the analyzer
refused (success=False). Needs cairosvg. Usage: python scripts/sikku_eval.py
"""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
import numpy as np, cv2, cairosvg
import matplotlib; matplotlib.use("Agg")
from kolam.closed import generate_design, design_to_svg, CROSS
from analyzer.sikku import analyze_sikku

def hug(t):
    a = np.array([[(-1 if x is None else int(x != CROSS)) for x in r] for r in t])
    rows, cols = np.where(a >= 0)
    return a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
dih = lambda a: [x for k in range(4) for x in (np.rot90(a, k), np.fliplr(np.rot90(a, k)))]

CONDS = {
    "clean":            dict(),
    "blur 1.5":         dict(blur=1.5),
    "noise 25":         dict(noise=25),
    "blur 1 + noise 15": dict(blur=1.0, noise=15),
    "low contrast 0.35": dict(contrast=0.35),
    "jpeg q20":         dict(jpeg=20),
    "dark on paper":    dict(bg="#f5f0e8", color="#222222"),
    "cream on maroon":  dict(bg="#6b2222", color="#efe6d6"),
}

HARD = {
    "rotate 17 deg":        dict(rotate=17),
    "perspective tilt":     dict(tilt=0.12),
    "rotate 30 + tilt":     dict(rotate=30, tilt=0.10),
    "noise 60":             dict(noise=60),
    "blur 3":               dict(blur=3.0),
    "low contrast 0.15":    dict(contrast=0.15),
    "small image (320 px)": dict(size=320),
    "blur 2 + noise 30 + contrast 0.4": dict(blur=2.0, noise=30, contrast=0.4),
}
if "--hard" in sys.argv:
    CONDS = HARD


def render(d, path, bg="#1a1a2e", color="#ffffff", blur=0, noise=0, contrast=1.0, jpeg=0, size=640, seed=0, rotate=0, tilt=0):
    svg = design_to_svg(d, colors=[color], background=bg, dot_color=color).replace('opacity="0"', 'opacity="1"')
    cairosvg.svg2png(bytestring=svg.encode(), write_to=path, output_width=size)
    im = cv2.imread(path)
    if rotate or tilt:
        h, w = im.shape[:2]
        fill = tuple(int(v) for v in np.median(im.reshape(-1, 3), axis=0))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rotate, 0.8)
        M3 = np.vstack([M, [0, 0, 1]])
        if tilt:
            src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            dst = np.float32([[tilt * w, tilt * h], [w, 0], [w, h], [0, (1 - tilt) * h]])
            M3 = cv2.getPerspectiveTransform(src, dst) @ M3 if rotate else cv2.getPerspectiveTransform(src, dst) @ np.diag([0.85, 0.85, 1.0]) + np.array([[0, 0, 0.07 * w], [0, 0, 0.07 * h], [0, 0, 0]])
        im = cv2.warpPerspective(im, M3, (w, h), borderValue=fill)
    if contrast < 1:
        b = np.median(im.reshape(-1, 3), axis=0).astype(np.float32)
        im = np.clip(b + contrast * (im.astype(np.float32) - b), 0, 255).astype(np.uint8)
    if blur: im = cv2.GaussianBlur(im, (0, 0), blur)
    if noise: im = np.clip(im.astype(np.float32) + np.random.default_rng(seed).normal(0, noise, im.shape), 0, 255).astype(np.uint8)
    if jpeg:
        _, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, jpeg]); im = cv2.imdecode(buf, 1)
    cv2.imwrite(path, im)

designs = []
t0 = time.time()
for shape in ("diamond", "square"):
    for N in (8, 10, 12):
        for sym in ("none", "2-fold", "4-fold", "8-fold"):
            d = generate_design(N, sym, seed=N, time_budget=1.0, shape=shape)
            if d is not None: designs.append((N, sym, d))
print(f"{len(designs)} designs generated in {time.time()-t0:.0f}s (shapes: diamond and square)")

out = {}
for name, kw in CONDS.items():
    ex = acc = ref = 0
    for k, (N, sym, d) in enumerate(designs):
        render(d, "/tmp/ev.png", seed=k, **kw)
        r = analyze_sikku("/tmp/ev.png")
        if not r.success:
            ref += 1; continue
        a, b = hug(r.tiles), hug(d.tiles)
        if a.shape == b.shape:
            best = max((a == x).mean() for x in dih(b)); acc += best; ex += best == 1.0
    n = len(designs); done = n - ref
    out[name] = dict(designs=n, refused=ref, exact=int(ex), exact_rate=ex / n, mean_cell_acc_when_analysed=(acc / done if done else None))
    print(f"{name:20s} exact {ex:2d}/{n} ({ex/n:.0%})  refused {ref:2d}  cell-acc {acc/max(done,1):.3f}")
os.makedirs("output", exist_ok=True)
json.dump(out, open("output/sikku_roundtrip_hard_results.json" if "--hard" in sys.argv else "output/sikku_roundtrip_results.json", "w"), indent=2)
