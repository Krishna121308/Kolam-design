"""
RQ2 (revised): how do symmetry constraints affect the loop structure?

FINDING THAT RESHAPED THIS EXPERIMENT: in this tile model a "single-loop" Kolam is
impossible. Curves that reach the grid edge bounce back through the same port, so
every boundary-to-boundary chain becomes an out-and-back "loop". There are always
exactly (n-1)+(n-1) such open strokes, hence loop_count >= 2(n-1) for any tiles.
Only loops that never touch the boundary are genuine closed curves.

So instead of "exactly 1 loop" we measure, per grid size and symmetry:
  * the fraction of tile assignments with NO interior closed loop (the pattern is
    nothing but the forced open strokes),
  * the mean number of interior closed loops,
  * the minimum loop_count seen (must equal 2(n-1)).
  * If the search space 3^f (f = free cells in the fundamental region) is small,
    it is enumerated EXHAUSTIVELY -> exact fractions.
  * Otherwise it is estimated by uniform Monte-Carlo sampling (seeded) with a
    95% Wilson interval; a zero count is reported as an upper bound only.
Results are written to output/loop_structure_results.json and printed as a table.

Usage: python scripts/single_loop_experiment.py [max_n] [mc_samples]
"""
import sys, os, json, math, random, itertools, time
sys.path.insert(0, os.getcwd())
from kolam.models import KolamGrid, TileType
from kolam.symmetry import SymmetryType, get_fundamental_region, apply_symmetry
from kolam.tracer import trace_all_loops, split_loops

MAX_N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MC = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
EXHAUSTIVE_LIMIT = 70_000
SYMS = [SymmetryType.NONE, SymmetryType.HORIZONTAL, SymmetryType.VERTICAL,
        SymmetryType.TWOFOLD, SymmetryType.FOURFOLD, SymmetryType.FULL]
TILES = list(TileType)


def loops_for(n, fund, assignment):
    g = KolamGrid(rows=n, cols=n, tiles=[[TileType.CROSS] * (n - 1) for _ in range(n - 1)], spacing=60.0)
    for (r, c), t in zip(fund, assignment):
        g.set_tile(r, c, t)
    return g


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


results = {}
rng = random.Random(12345)
print(f"{'n':>2} {'sym':>7} {'free':>4} {'mode':>10} {'samples':>9} {'no closed':>10} {'fraction':>9} {'mean closed':>11} {'95% CI':>18} {'min loops':>9}")
t_all = time.time()
for n in range(3, MAX_N + 1):
    for sym in SYMS:
        fund = get_fundamental_region(n - 1, n - 1, sym)
        f = len(fund)
        exhaustive = 3 ** f <= EXHAUSTIVE_LIMIT
        k = tot = 0
        sum_closed = 0
        min_loops = 10 ** 9
        it = itertools.product(TILES, repeat=f) if exhaustive else (
            tuple(rng.choice(TILES) for _ in range(f)) for _ in range(MC))
        for assignment in it:
            g = loops_for(n, fund, assignment)
            apply_symmetry(g, sym)
            lps = trace_all_loops(g)
            nl = len(lps)
            n_closed = len(split_loops(g, lps)[1])
            tot += 1
            k += (n_closed == 0)
            sum_closed += n_closed
            min_loops = min(min_loops, nl)
        lo, hi = (k / tot, k / tot) if exhaustive else wilson(k, tot)
        key = f"{n}x{n}_{sym.value}"
        results[key] = {"n": n, "symmetry": sym.value, "free_cells": f, "mode": "exhaustive" if exhaustive else "monte_carlo",
                        "samples": tot, "no_closed_loop": k, "fraction": k / tot, "mean_closed_loops": sum_closed / tot, "expected_min_loops": 2 * (n - 1), "ci95": [lo, hi], "min_loops_seen": min_loops}
        ci = "exact" if exhaustive else f"[{lo*100:.2f}, {hi*100:.2f}]%"
        print(f"{n:>2} {sym.value:>7} {f:>4} {results[key]['mode']:>10} {tot:>9} {k:>10} {k/tot*100:>8.2f}% {sum_closed/tot:>11.2f} {ci:>18} {min_loops:>9}", flush=True)
print(f"done in {time.time()-t_all:.0f}s")
os.makedirs("output", exist_ok=True)
json.dump(results, open("output/loop_structure_results.json", "w"), indent=2)
