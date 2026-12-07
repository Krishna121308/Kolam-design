"""
Honest evaluation. Usage:
  python scripts/run_evaluation_v2.py oracle  [dataset] [split]
  python scripts/run_evaluation_v2.py e2e     [dataset] [split]   (resumable; call again until done)
  python scripts/run_evaluation_v2.py report  [dataset] [split]
"""
import sys, os, json
sys.path.insert(0, os.getcwd())
import matplotlib
matplotlib.use("Agg")
from analyzer import evaluate_v2 as ev
from analyzer.pipeline import METHODS

mode = sys.argv[1] if len(sys.argv) > 1 else "report"
ds = sys.argv[2] if len(sys.argv) > 2 else "datasets/synthetic_v2"
split = sys.argv[3] if len(sys.argv) > 3 else "val"
tag = os.path.basename(ds.rstrip("/")) + "_" + split
cache = f"output/eval_e2e_{tag}.jsonl"
os.makedirs("output", exist_ok=True)

if mode == "oracle":
    recs = ev.run_oracle(ds, split)
    res = {m: ev.score(recs, m, e2e=False) for m in METHODS}
    print(ev.format_table(res, f"ORACLE grid (tile classification only) - {ds} [{split}]"))
    json.dump(res, open(f"output/eval_oracle_{tag}.json", "w"), indent=2)
elif mode == "e2e":
    done, total = ev.run_e2e(ds, split, cache, time_budget_s=float(os.environ.get("BUDGET", 230)))
    print(f"e2e progress: {done}/{total}")
else:
    recs = ev.load_cache(cache)
    res = {m: ev.score(recs, m, e2e=True) for m in METHODS}
    print(ev.format_table(res, f"END-TO-END (detected grid) - {ds} [{split}]"))
    json.dump(res, open(f"output/eval_e2e_{tag}.json", "w"), indent=2)
