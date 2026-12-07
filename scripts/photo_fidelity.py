"""
How well does an analyzer reconstruction sit on the real strands of a photo?

No ground-truth labels are needed: reconstructed arcs are projected into the photo and
compared with the strand pixels (foreground = far from the background colour in Lab, Otsu).
  precision : share of reconstructed-curve points that lie on a strand (within `tol` px)
  recall    : share of strand pixels inside the kolam region that lie near a reconstructed curve
CONTROL: the same lattice with random hug/cross tiles. A real reading must beat the control
by a wide margin, otherwise the number says nothing.
Usage: python scripts/photo_fidelity.py image.png [more images...]
"""
import sys, os, random
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import analyzer.sikku as S
from kolam.closed import cells_touching, build_arcs, hug_tile, CROSS

def strand_mask(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = np.median(lab.reshape(-1, 3), axis=0)
    d = np.linalg.norm(lab - bg, axis=2)
    d8 = np.clip(d / max(d.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(cv2.GaussianBlur(d8, (0, 0), 1.0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m > 0

def project(arcs, H, sx, sy):
    out = []
    for a in arcs:
        p = np.array([[x - sx, y - sy] for x, y in a.points(16)], np.float32).reshape(-1, 1, 2)
        out.append(cv2.perspectiveTransform(p, H).reshape(-1, 2))
    return out

def ridge_of(mask):
    """Strand centre-lines: local maxima of the distance transform inside the strand mask."""
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    mx = cv2.dilate(dt, np.ones((5, 5), np.uint8))
    return (mask & (dt >= mx - 1e-6) & (dt >= 2.0))


def fidelity(polys, ridge, tol=3):
    """precision: curve points within `tol` px of a strand centre-line.
    recall: centre-line pixels (inside the curves' hull) within `tol` px of a curve."""
    h, w = ridge.shape
    d_ridge = cv2.distanceTransform((~ridge).astype(np.uint8), cv2.DIST_L2, 5)
    pts = np.concatenate(polys)
    ij = np.clip(np.round(pts).astype(int), 0, [w - 1, h - 1])
    precision = float((d_ridge[ij[:, 1], ij[:, 0]] <= tol).mean())
    canvas = np.zeros((h, w), np.uint8)
    for p in polys:
        cv2.polylines(canvas, [np.round(p).astype(np.int32).reshape(-1, 1, 2)], False, 255, 1)
    d_curve = cv2.distanceTransform((canvas == 0).astype(np.uint8), cv2.DIST_L2, 5)
    hull = cv2.convexHull(np.round(pts).astype(np.int32))
    region = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(region, hull, 255)
    inside = ridge & (region > 0)
    recall = float((d_curve[inside] <= tol).mean()) if inside.any() else 0.0
    return precision, recall


def run(path, controls=20, tol=None, classifier="ncc"):
    r = S.analyze_sikku(path, classifier=classifier, sizes=(900,))      # fixed size so numbers are comparable
    if not r.success:
        print(path, "->", r.reason); return
    img, H, (sx, sy) = r.image, r.H, r.shift
    d = np.median([np.linalg.norm(H[:2, 0]), np.linalg.norm(H[:2, 1])]) * 2 ** 0.5     # dot spacing in px
    cells = sorted(r.design.cells); ridge = ridge_of(strand_mask(img))
    tol = tol or max(2, int(round(0.055 * d)))      # 3 px at a dot spacing of 55 px
    base = project(r.design.arcs, H, sx, sy)
    pr, rc = fidelity(base, ridge, tol)
    half = d / 2 ** 0.5 / 2
    sh = [p + np.array([half, half]) for p in base]            # same curves, shifted half a cell
    spr, src_ = fidelity(sh, ridge, tol)
    rng = random.Random(0); cp, cr = [], []
    for _ in range(controls):
        t = {c: (hug_tile(*c) if rng.random() < 0.55 else CROSS) for c in cells}
        arcs = build_arcs(t, r.design.phase, cells)
        a_, b_ = fidelity(project(arcs, H, sx, sy), ridge, tol); cp.append(a_); cr.append(b_)
    print(f"{classifier:4s} {os.path.basename(path):16s} dots={len(r.design.dots):3d} cells={len(cells):3d} tol={tol}px | "
          f"READING p={pr:.2f} r={rc:.2f} | random tiles p={np.mean(cp):.2f}+-{np.std(cp):.2f} r={np.mean(cr):.2f}+-{np.std(cr):.2f} | shifted p={spr:.2f} r={src_:.2f}")

if __name__ == "__main__":
    for p in [a for a in sys.argv[1:] if not a.startswith('--')]:
        for c in ('ncc', 'path'): run(p, classifier=c)
