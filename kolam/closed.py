"""
closed.py -- Proper (closed, every-dot-enclosed) Kolam generator.

WHY THIS EXISTS
The original engine put tiles only BETWEEN the outer dots and let curves bounce
off the edge, so (a) every pattern had open strokes running into the border and
(b) nothing forced the dots to be enclosed. Random tiles then look like
meaningless squiggles.

THE MODEL (same three tiles, three fixes)
1. EXTENDED GRID. For an n x n dot lattice use (n+1) x (n+1) tile cells, with the
   dots on the INTERIOR vertices. Every dot now has four surrounding cells, so the
   outer ring of cells can wrap the outermost dots from outside.
2. CLOSED BORDER. Curves that reach the outside are joined to the NEXT port along
   the border by a cap (a 45-degree mirror). Every port then has exactly two arcs
   (a tile arc and/or a cap), so everything decomposes into closed curves.
3. ENCLOSURE RULE. A design is accepted only if every dot lies in its own region of
   the drawing (no region holds two dots, no dot is outside the pattern). This is
   checked on a raster of the curves, not by eye.
Symmetry (2/4/8-fold, mirrors) is built in by assigning one tile per symmetry
orbit, then a random search keeps valid designs and scores them (few loops,
plenty of curves).

Tiles: "+" CROSS (two straight lines crossing), "/" CURVE_A (arcs N-E and S-W),
"\\" CURVE_B (arcs N-W and S-E). Port = midpoint of a dot-to-dot segment.
"""

from __future__ import annotations

import functools
import hashlib
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

CROSS, CA, CB = "+", "/", "\\"
PAIRS = {CROSS: [("N", "S"), ("W", "E")], CA: [("N", "E"), ("S", "W")], CB: [("N", "W"), ("S", "E")]}
_SWAP = {CROSS: CROSS, CA: CB, CB: CA}
SYMMETRIES = ("none", "h", "v", "2-fold", "4-fold", "8-fold")


# ---------------------------------------------------------------- ports / arcs
def cell_ports(i, j):
    return {"N": ("H", i, j), "S": ("H", i + 1, j), "W": ("V", i, j), "E": ("V", i, j + 1)}


def port_xy(p):
    k, y, x = p
    return (x + 0.5, y) if k == "H" else (x, y + 0.5)


def port_from_xy(x, y):
    """Inverse of port_xy for a midpoint given in (possibly float) coordinates."""
    if abs(x - round(x)) > 1e-6:                 # x is k+0.5 -> horizontal edge
        return ("H", int(round(y)), int(round(x - 0.5)))
    return ("V", int(round(y - 0.5)), int(round(x)))


def _verts(p):
    k, y, x = p
    return {(x, y), (x + 1, y)} if k == "H" else {(x, y), (x, y + 1)}


def ring_ports(N):
    r = [("H", 0, x) for x in range(N)]
    r += [("V", y, N) for y in range(N)]
    r += [("H", N, x) for x in range(N - 1, -1, -1)]
    r += [("V", y, 0) for y in range(N - 1, -1, -1)]
    return r


# ----------------------------------------------------------------- layouts / border
SHAPES = ("diamond", "square")


@dataclass
class Layout:
    cells: frozenset          # (i, j) tile cells that exist
    dots: list                # (x, y) dot vertices
    N: int                    # frame size (symmetry is about N/2, N/2)
    shape: str = "diamond"


def cells_touching(dots, min_dots=1):
    """Cells with at least `min_dots` dots at their corners (cell (i,j) has corners (j,i)..(j+1,i+1)).
    min_dots=2 keeps only cells that lie BETWEEN two dots, so the border caps wrap the outermost
    dots themselves (no extra outer ring, as in hand-drawn kolams)."""
    dotset = set(dots)
    cand = set()
    for x, y in dotset:
        for dy in (-1, 0):
            for dx in (-1, 0):
                cand.add((y + dy, x + dx))
    return {(i, j) for (i, j) in cand
            if sum(((j + a, i + b) in dotset) for a in (0, 1) for b in (0, 1)) >= min_dots}


def boundary_cycles(cells):
    """Border of a union of cells as closed clockwise cycles of unit edges.

    Each boundary edge carries one port (the edge midpoint). Consecutive edges share a
    vertex; the cap that joins their ports wraps that vertex. Returns a list of cycles,
    each a list of dicts {a, b, port, n}: start vertex, end vertex, port, outward normal.
    """
    cells = set(cells)
    out = {}

    def add(a, b, port, nrm):
        out.setdefault(a, []).append((b, port, nrm))

    for (i, j) in cells:
        if (i - 1, j) not in cells:
            add((j, i), (j + 1, i), ("H", i, j), (0, -1))
        if (i, j + 1) not in cells:
            add((j + 1, i), (j + 1, i + 1), ("V", i, j + 1), (1, 0))
        if (i + 1, j) not in cells:
            add((j + 1, i + 1), (j, i + 1), ("H", i + 1, j), (0, 1))
        if (i, j - 1) not in cells:
            add((j, i + 1), (j, i), ("V", i, j), (-1, 0))
    used, cycles = set(), []
    for start in sorted(out, key=lambda v: (v[1], v[0])):
        for first in out[start]:
            if (start, first[1]) in used:
                continue
            cyc, a, cur = [], start, first
            while True:
                used.add((a, cur[1]))
                b = cur[0]
                cyc.append({"a": a, "b": b, "port": cur[1], "n": cur[2]})
                cands = out[b]
                if len(cands) > 1:                      # corner contact: take the right-most turn
                    d1 = (b[0] - a[0], b[1] - a[1])
                    cands = sorted(cands, key=lambda c: -(d1[0] * (c[0][1] - b[1]) - d1[1] * (c[0][0] - b[0])))
                a, cur = b, cands[0]
                if (a, cur[1]) in used:
                    break
            cycles.append(cyc)
    return cycles


@dataclass
class Arc:
    p: tuple
    q: tuple
    kind: str                      # "tile" | "cap"
    ctrl: tuple | None             # None = straight line, else quadratic Bezier control point
    cell: tuple | None = None
    tile: str | None = None
    hug: tuple | None = None       # lattice vertex the curve wraps (tile curves)

    def points(self, n=10):
        (x0, y0), (x1, y1) = port_xy(self.p), port_xy(self.q)
        if self.ctrl is None:
            return [(x0, y0), (x1, y1)]
        cx, cy = self.ctrl
        t = np.linspace(0, 1, n)
        return [((1 - s) ** 2 * x0 + 2 * (1 - s) * s * cx + s * s * x1,
                 (1 - s) ** 2 * y0 + 2 * (1 - s) * s * cy + s * s * y1) for s in t]


_HUG = {("N", "E"): (1, 0), ("N", "W"): (0, 0), ("S", "E"): (1, 1), ("S", "W"): (0, 1)}


def build_arcs(tiles, phase=0, cells=None):
    """Arcs for the given tiles. tiles: N x N list (None = absent cell) or {(i, j): tile}.
    cells: iterable of present cells (default: every cell of the N x N list)."""
    if isinstance(tiles, dict):
        get = lambda i, j: tiles[(i, j)]
        cellset = sorted(cells) if cells is not None else sorted(tiles)
    else:
        N0 = len(tiles)
        get = lambda i, j: tiles[i][j]
        cellset = sorted(cells) if cells is not None else [(i, j) for i in range(N0) for j in range(N0)]
    arcs = []
    for (i, j) in cellset:
        t = get(i, j)
        ports = cell_ports(i, j)
        for a, b in PAIRS[t]:
            if t == CROSS:
                arcs.append(Arc(ports[a], ports[b], "tile", None, (i, j), t))
            else:
                dx, dy = _HUG[(a, b)]
                arcs.append(Arc(ports[a], ports[b], "tile", (j + 0.5, i + 0.5), (i, j), t, (j + dx, i + dy)))
    for cyc in boundary_cycles(cellset):
        L = len(cyc)
        for m in range(L // 2):
            k = 2 * m + phase
            e1, e2 = cyc[k % L], cyc[(k + 1) % L]
            vx, vy = e1["b"]
            sx, sy = e1["n"][0] + e2["n"][0], e1["n"][1] + e2["n"][1]
            norm = math.hypot(sx, sy)
            if norm == 0:
                sx, sy, norm = e1["n"][0], e1["n"][1], 1.0
            d1 = (e1["b"][0] - e1["a"][0], e1["b"][1] - e1["a"][1])
            d2 = (e2["b"][0] - e2["a"][0], e2["b"][1] - e2["a"][1])
            z = d1[0] * d2[1] - d1[1] * d2[0]
            c = 1.0 if z == 0 else (1.25 if z > 0 else 0.5)        # straight / convex / reflex corner
            arcs.append(Arc(e1["port"], e2["port"], "cap", (vx + c * sx / norm, vy + c * sy / norm)))
    return arcs


def trace_loops(arcs):
    """Closed curves as lists of (arc_index, forward?). Every port has exactly 2 arcs."""
    adj = defaultdict(list)
    for k, a in enumerate(arcs):
        adj[a.p].append(k)
        adj[a.q].append(k)
    used = [False] * len(arcs)
    loops = []
    for k0 in range(len(arcs)):
        if used[k0]:
            continue
        loop, k, cur = [], k0, arcs[k0].p
        while True:
            used[k] = True
            a = arcs[k]
            fwd = a.p == cur
            nxt = a.q if fwd else a.p
            loop.append((k, fwd))
            ks = adj[nxt]
            k = ks[0] if ks[1] == k else ks[1]
            cur = nxt
            if k == k0:
                break
        loops.append(loop)
    return loops


# --------------------------------------------------------------- enclosure rule
def dots_for(N, lattice="full", shape="diamond"):
    """Dot vertices. "full": every interior vertex. "checker": interior vertices with even
    x+y (the diamond / pulli layout of classical sikku kolam)."""
    dots = [(x, y) for y in range(1, N) for x in range(1, N) if lattice == "full" or (x + y) % 2 == 0]
    if lattice == "checker" and shape == "square":        # square block of dots (diamond on the tile grid)
        dots = [(x, y) for x, y in dots if abs(x - N / 2) + abs(y - N / 2) <= N / 2 - 1]
    return dots


def make_layout(N, lattice="checker", shape="diamond", border="tight"):
    """border="tight": cells between two dots only (caps wrap the outermost dots);
    border="ring": also the ring of cells outside the outermost dots (scalloped extra edge)."""
    dots = dots_for(N, lattice, shape)
    if lattice == "full":
        cells = frozenset((i, j) for i in range(N) for j in range(N))
    else:
        cells = frozenset(cells_touching(dots, 2 if border == "tight" else 1))
    return Layout(cells, dots, N, shape)


def hug_tile(i, j):
    """Curve tile that wraps BOTH dots of cell (i, j) on the checker lattice."""
    return CB if (i + j) % 2 == 0 else CA


def enclosure(arcs, N=None, scale=14, dots=None):
    """Return (ok, n_dots_enclosed_separately, n_dots). ok = every dot has its own region."""
    pts = [p for a in arcs for p in a.points(8)]
    x0 = min(p[0] for p in pts) - 1.0
    y0 = min(p[1] for p in pts) - 1.0
    W = int((max(p[0] for p in pts) - x0 + 1.0) * scale) + 2
    H = int((max(p[1] for p in pts) - y0 + 1.0) * scale) + 2
    img = np.zeros((H, W), np.uint8)
    for a in arcs:
        q = np.array([[(x - x0) * scale, (y - y0) * scale] for x, y in a.points(8)], np.int32)
        cv2.polylines(img, [q.reshape(-1, 1, 2)], False, 255, 2)
    _, lab = cv2.connectedComponents((img == 0).astype(np.uint8), connectivity=4)
    outer = lab[0, 0]
    seen, ok = set(), True
    if dots is None:
        dots = dots_for(N, "full")
    for x, y in dots:
        l = lab[int((y - y0) * scale), int((x - x0) * scale)]
        if l == 0 or l == outer or l in seen:
            ok = False
        seen.add(l)
    return ok, len(seen - {outer, 0}), len(dots)


# ---------------------------------------------------------------------- symmetry
def _gens(sym, N):
    R90 = (lambda i, j: (j, N - 1 - i), True, lambda x, y: (N - y, x))
    R180 = (lambda i, j: (N - 1 - i, N - 1 - j), False, lambda x, y: (N - x, N - y))
    LR = (lambda i, j: (i, N - 1 - j), True, lambda x, y: (N - x, y))
    TB = (lambda i, j: (N - 1 - i, j), True, lambda x, y: (x, N - y))
    return {"none": [], "h": [TB], "v": [LR], "2-fold": [R180], "4-fold": [R90], "8-fold": [R90, LR]}[sym]


def orbits(N, sym, cells=None):
    """[(cells_with_parity, can_curve)] ; parity 1 = tile is swapped relative to the rep."""
    gens = _gens(sym, N)
    present = set(cells) if cells is not None else {(i, j) for i in range(N) for j in range(N)}
    seen, out = set(), []
    for (i, j) in sorted(present):
        if True:
            if (i, j) in seen:
                continue
            rel, stack, conflict = {(i, j): 0}, [(i, j)], False
            while stack:
                c = stack.pop()
                for cm, sw, _ in gens:
                    d = cm(*c)
                    if d not in present:
                        raise ValueError("this shape does not have the requested symmetry")
                    par = rel[c] ^ (1 if sw else 0)
                    if d not in rel:
                        rel[d] = par
                        stack.append(d)
                    elif rel[d] != par:
                        conflict = True
            seen |= set(rel)
            out.append((list(rel.items()), not conflict))
    return out


def _pairs(arcs):
    return {frozenset((a.p, a.q)) for a in arcs}


def symmetric_phases(tiles, sym, cells=None):
    """All cap phases (0/1) under which the whole drawing (caps included) has the requested symmetry."""
    N = len(tiles)
    gens = _gens(sym, N)
    good_phases = []
    for phase in (0, 1):
        arcs = build_arcs(tiles, phase, cells)
        P = _pairs(arcs)
        good = True
        for _, _, pm in gens:
            for pr in P:
                p, q = tuple(pr)
                mp = frozenset((port_from_xy(*pm(*port_xy(p))), port_from_xy(*pm(*port_xy(q)))))
                if mp not in P:
                    good = False
                    break
            if not good:
                break
        if good:
            good_phases.append(phase)
    return good_phases


def symmetric_phase(tiles, sym, cells=None):
    """First symmetric cap phase, else None (kept for compatibility)."""
    ph = symmetric_phases(tiles, sym, cells)
    return ph[0] if ph else None


# ------------------------------------------------------------------------ search
@dataclass
class Design:
    n: int
    symmetry: str
    tiles: list
    phase: int
    arcs: list
    loops: list
    score: float
    curved_fraction: float
    seed: int | None = None
    tried: int = 0
    seconds: float = 0.0
    lattice: str = "full"
    dots: list | None = None
    cells: frozenset | None = None
    shape: str = "diamond"


def _score(tiles, loops, arcs):
    present = [t for row in tiles for t in row if t is not None]
    curved = sum(t != CROSS for t in present) / len(present)
    largest = max(len(l) for l in loops) / len(arcs)
    return 4.0 * curved - 1.0 * len(loops) + 3.0 * largest, curved


def _tiles_from(orbs, choice, N, lattice="full"):
    tiles = [[None] * N for _ in range(N)]
    for (cells, _), t in zip(orbs, choice):
        for (i, j), par in cells:
            if lattice == "checker":
                tiles[i][j] = hug_tile(i, j) if t else CROSS
            else:
                tiles[i][j] = _SWAP[t] if par else t
    return tiles


# ------------------------------------------------------- identity / small spaces
EXHAUSTIVE_MAX_FREE = 10          # up to 2**10 choices: check every one instead of sampling


def design_fingerprint(design):
    """ID of the drawn curves. Rotated or mirrored copies of a drawing get the same ID."""
    N = design.n
    maps = []
    for mirror in (False, True):
        for turns in range(4):
            def move(x, y, mirror=mirror, turns=turns):
                x = N - x if mirror else x
                for _ in range(turns):
                    x, y = N - y, x
                return x, y
            maps.append(move)
    forms = [sorted(tuple(sorted((port_from_xy(*m(*port_xy(a.p))), port_from_xy(*m(*port_xy(a.q))))))
                    for a in design.arcs) for m in maps]
    return hashlib.sha1(repr(min(forms)).encode()).hexdigest()[:16]


def _free_orbits(N, symmetry, lattice, shape, border):
    layout = make_layout(N, lattice, shape, border)
    return sum(c for _, c in orbits(N, symmetry, layout.cells))


@functools.lru_cache(maxsize=64)
def _all_designs(N, symmetry, target_loops, min_curved, shape, border):
    """Every distinct valid checker-lattice design for a small search space (cached)."""
    layout = make_layout(N, "checker", shape, border)
    cells, dots = sorted(layout.cells), layout.dots
    orbs = orbits(N, symmetry, layout.cells)
    base = _tiles_from(orbs, [False] * len(orbs), N, "checker")
    phases = [0, 1] if symmetry == "none" else symmetric_phases(base, symmetry, cells)
    start = _tiles_from(orbs, [True] * len(orbs), N, "checker")
    phase = next((ph for ph in phases if enclosure(build_arcs(start, ph, cells), N, dots=dots)[0]), None)
    if phase is None:
        return ()
    found = {}
    free = [k for k, (_, can_curve) in enumerate(orbs) if can_curve]
    for bits in range(2 ** len(free)):
        choice = [False] * len(orbs)
        for b, k in enumerate(free):
            choice[k] = bool(bits >> b & 1)
        tiles = _tiles_from(orbs, choice, N, "checker")
        arcs = build_arcs(tiles, phase, cells)
        if not enclosure(arcs, N, dots=dots)[0]:
            continue
        loops = trace_loops(arcs)
        sc, curved = _score(tiles, loops, arcs)
        if curved < min_curved or (target_loops is not None and len(loops) != target_loops):
            continue
        d = Design(N, symmetry, tiles, phase, arcs, loops, sc, curved, dots=dots,
                   cells=layout.cells, shape=shape, lattice="checker")
        found.setdefault(design_fingerprint(d), d)
    return tuple(found[key] for key in sorted(found))


def all_designs(n, symmetry, target_loops=None, shape="diamond", min_curved=0.35, border="tight"):
    """All distinct valid designs if the search space is small enough to check completely, else None."""
    if _free_orbits(n, symmetry, "checker", shape, border) > EXHAUSTIVE_MAX_FREE:
        return None
    return _all_designs(n, symmetry, target_loops, min_curved, shape, border)


def generate_design(n, symmetry="4-fold", target_loops=None, seed=None, time_budget=4.0,
                    min_curved=0.35, lattice="checker", shape="diamond", border="tight",
                    iterations=None):
    """Constrained random search for a valid, symmetric, curvy design.

    n is the number of cells per side of the extended grid (checker lattice) or the
    number of dots per side (full lattice; the grid then has n+1 cells).

    "checker" lattice (classical diamond / pulli layout): every cell touches exactly
    two dots and the curve tile wraps both, so starting from "every cell wraps its
    dots" gives one ring per dot. Turning cells into CROSS links neighbouring rings
    into long curves. This is the way sikku kolam is built by hand.
    "full" lattice: dots on every vertex; valid designs are woven grids.

    Small search spaces are enumerated completely and the seed picks one of the valid
    designs. Larger ones are annealed; with a seed the search runs a fixed number of
    iterations (scaled by time_budget), so the same seed gives the same design.

    The search keeps only designs in which every dot has its own region, anneals on
    a score (few long loops, plenty of curves), and returns the best Design or None.
    """
    if lattice not in ("checker", "full"):
        raise ValueError("lattice must be 'checker' or 'full'")
    N = n if lattice == "checker" else n + 1
    if N < 2 or N > 16:
        raise ValueError("size out of range")
    if lattice == "checker" and N % 2:
        raise ValueError("checker lattice needs an even number of cells per side")
    if symmetry not in SYMMETRIES:
        raise ValueError(f"unknown symmetry {symmetry!r}")
    if shape not in SHAPES:
        raise ValueError("shape must be 'diamond' or 'square'")
    rng = random.Random(seed)
    if lattice == "checker":
        pool = all_designs(N, symmetry, target_loops, shape, min_curved, border)
        if pool is not None:
            if not pool:
                return None
            return replace(rng.choice(pool), seed=seed, tried=len(pool))
    if iterations is None and seed is not None:       # a seed must not depend on how fast the machine is
        iterations = max(200, int(time_budget * 9000 / N ** 1.5))
    layout = make_layout(N, lattice, shape, border)
    cells, dots = sorted(layout.cells), layout.dots
    orbs = orbits(N, symmetry, layout.cells)

    base = _tiles_from(orbs, [CROSS if lattice == "full" else False] * len(orbs), N, lattice)
    phases = [0, 1] if symmetry == "none" else symmetric_phases(base, symmetry, cells)
    if not phases:
        raise ValueError(f"{symmetry} symmetry is not possible for this size (try another size)")

    domain = (CROSS, CA, CB) if lattice == "full" else (False, True)

    def evaluate(choice):
        tiles = _tiles_from(orbs, choice, N, lattice)
        arcs = build_arcs(tiles, phase, cells)
        if not enclosure(arcs, N, dots=dots)[0]:
            return None
        loops = trace_loops(arcs)
        sc, curved = _score(tiles, loops, arcs)
        if target_loops is not None:
            sc -= 2.0 * abs(len(loops) - target_loops)
        return tiles, arcs, loops, sc, curved

    start = [CROSS] * len(orbs) if lattice == "full" else [True] * len(orbs)
    cur = None
    for phase in phases:                  # use a phase under which the starting design encloses every dot
        cur = evaluate(start)
        if cur is not None:
            break
    if cur is None:
        return None
    cur_choice = start
    best, tried = None, 0
    t0 = time.time()
    while (tried < iterations) if iterations is not None else (time.time() - t0 < time_budget):
        frac = tried / iterations if iterations is not None else (time.time() - t0) / time_budget
        tried += 1
        temp = 1.5 * (1 - frac) + 0.05
        cand_choice = list(cur_choice)
        for _ in range(1 if rng.random() < 0.7 else 2):
            k = rng.randrange(len(orbs))
            cand_choice[k] = rng.choice(domain) if orbs[k][1] else domain[0]
        if cand_choice == cur_choice:
            continue
        cand = evaluate(cand_choice)
        if cand is None:
            continue
        if cand[3] >= cur[3] or rng.random() < math.exp((cand[3] - cur[3]) / temp):
            cur_choice, cur = cand_choice, cand
            tiles, arcs, loops, sc, curved = cand
            if curved >= min_curved and (target_loops is None or len(loops) == target_loops):
                if best is None or sc > best.score:
                    best = Design(N if lattice == "checker" else n, symmetry, tiles, phase, arcs, loops, sc, curved, seed,
                                  dots=dots, cells=layout.cells, shape=shape)
    if best is not None:
        best.tried, best.seconds = tried, time.time() - t0
        best.lattice = lattice
    return best


# ------------------------------------------------------------ rendering / steps
_COLORS = ["#ffd166", "#06d6a0", "#ef476f", "#118ab2", "#c77dff", "#ff9f1c", "#9bf6ff", "#caffbf"]


def _dir_word(dx, dy):
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def describe_arc(design, k, fwd):
    """One plain-English drawing instruction for arc k traversed forwards/backwards."""
    a = design.arcs[k]
    p, q = (a.p, a.q) if fwd else (a.q, a.p)
    (x0, y0), (x1, y1) = port_xy(p), port_xy(q)
    if a.kind == "cap":
        return "Sweep around the outside edge to the next gap"
    if a.tile == CROSS:
        return f"Go straight {_dir_word(x1 - x0, y1 - y0)}, crossing the other line"
    hx, hy = a.hug
    turn = "clockwise" if ((x0 - hx) * (y1 - hy) - (y0 - hy) * (x1 - hx)) > 0 else "anticlockwise"
    if (hx, hy) in set(design.dots if design.dots is not None else dots_for(len(design.tiles), design.lattice)):
        return f"Curve {turn} around the dot at row {hy}, column {hx}"
    return f"Bend {turn} between the dots"


def design_stroke_order(design):
    out = []
    for loop in design.loops:
        steps = []
        for si, (k, fwd) in enumerate(loop):
            a = design.arcs[k]
            p, q = (a.p, a.q) if fwd else (a.q, a.p)
            steps.append({"step": si + 1, "from_xy": list(port_xy(p)), "to_xy": list(port_xy(q)),
                          "instruction": describe_arc(design, k, fwd)})
        out.append(steps)
    return out


def design_to_svg(design, scale=50, orientation="diamond", colors=None, background="#1a1a2e", dot_color="#f5f5f5"):
    """SVG matching the web animation contract: .kolam-seg elements carrying
    data-loop / data-step, hidden (opacity 0) so the animation can reveal them."""
    colors = colors or _COLORS
    dots = design.dots if design.dots is not None else dots_for(len(design.tiles), design.lattice)
    pts = [p for a in design.arcs for p in a.points(8)] + [(float(x), float(y)) for x, y in dots]
    m = 0.5
    x0, x1 = min(p[0] for p in pts) - m, max(p[0] for p in pts) + m
    y0, y1 = min(p[1] for p in pts) - m, max(p[1] for p in pts) + m
    w, h = (x1 - x0) * scale, (y1 - y0) * scale
    diamond = orientation == "diamond"
    X = lambda x: (x - x0) * scale
    Y = lambda y: (y - y0) * scale
    cxp, cyp = w / 2, h / 2
    tx = ty = 0.0
    if diamond:                                    # exact bounds of the points after the 45 degree turn
        c = s_ = math.sqrt(0.5)
        rot = [(cxp + (X(px) - cxp) * c - (Y(py) - cyp) * s_, cyp + (X(px) - cxp) * s_ + (Y(py) - cyp) * c)
               for px, py in pts]
        mg = 0.5 * scale
        rx0, rx1 = min(r[0] for r in rot) - mg, max(r[0] for r in rot) + mg
        ry0, ry1 = min(r[1] for r in rot) - mg, max(r[1] for r in rot) + mg
        full_w, full_h, tx, ty = rx1 - rx0, ry1 - ry0, -rx0, -ry0
    else:
        full_w, full_h = w, h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {full_w:.1f} {full_h:.1f}" '
             f'width="100%" height="100%" style="max-width:{full_w:.0f}px">',
             f'<rect width="{full_w:.1f}" height="{full_h:.1f}" fill="{background}" rx="12"/>']
    if diamond:
        parts.append(f'<g transform="translate({tx:.1f},{ty:.1f}) rotate(45 {cxp:.1f} {cyp:.1f})">')
    else:
        parts.append("<g>")
    for li, loop in enumerate(design.loops):
        col = colors[li % len(colors)]
        parts.append(f'<g id="loop-{li}" class="kolam-loop">')
        for si, (k, fwd) in enumerate(loop):
            a = design.arcs[k]
            p, q = (a.p, a.q) if fwd else (a.q, a.p)
            (px, py), (qx, qy) = port_xy(p), port_xy(q)
            if a.ctrl is None:
                d = f"M {X(px):.1f} {Y(py):.1f} L {X(qx):.1f} {Y(qy):.1f}"
            else:
                d = f"M {X(px):.1f} {Y(py):.1f} Q {X(a.ctrl[0]):.1f} {Y(a.ctrl[1]):.1f} {X(qx):.1f} {Y(qy):.1f}"
            parts.append(f'<path id="seg-{li}-{si}" class="kolam-seg" d="{d}" fill="none" stroke="{col}" '
                         f'stroke-width="3.2" stroke-linecap="round" opacity="0" data-loop="{li}" data-step="{si}"/>')
        parts.append("</g>")
    parts.append('<g class="kolam-dots">')
    for x, y in dots:
        parts.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4.5" fill="{dot_color}" class="kolam-dot"/>')
    parts.append("</g></g></svg>")
    return "\n".join(parts)

def detect_symmetry_checker(tiles):
    """Highest symmetry of a design, judged on which present cells are 'curved'.
    tiles: 2-D list (None = absent cell) or {(i, j): tile}. Symmetry is about the centre
    of the bounding box of the present cells."""
    if isinstance(tiles, dict):
        cells = dict(tiles)
    else:
        cells = {(i, j): t for i, row in enumerate(tiles) for j, t in enumerate(row) if t is not None}
    hug = {c: t != CROSS for c, t in cells.items()}
    ii = [c[0] for c in cells]
    jj = [c[1] for c in cells]
    cy, cx = (min(ii) + max(ii) + 1) / 2.0, (min(jj) + max(jj) + 1) / 2.0
    maps = {
        "R90": lambda x, y: (cx - (y - cy), cy + (x - cx)),
        "R180": lambda x, y: (2 * cx - x, 2 * cy - y),
        "LR": lambda x, y: (2 * cx - x, y),
        "TB": lambda x, y: (x, 2 * cy - y),
    }

    def invariant(name):
        f = maps[name]
        for (i, j), v in hug.items():
            x, y = f(j + 0.5, i + 0.5)
            jn, in_ = x - 0.5, y - 0.5
            if abs(jn - round(jn)) > 1e-6 or abs(in_ - round(in_)) > 1e-6:
                return False
            if hug.get((int(round(in_)), int(round(jn)))) != v:
                return False
        return True

    if invariant("R90") and invariant("LR"):
        return "8-fold"
    if invariant("R90"):
        return "4-fold"
    if invariant("R180"):
        return "2-fold"
    if invariant("LR"):
        return "v"
    if invariant("TB"):
        return "h"
    return "none"
