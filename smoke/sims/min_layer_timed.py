"""The min-layer gate timed on the test split (#65 step 2), beside the every-head gate and the sparse gate in the same runs.

Reads smoke/results/a100/<size>/cluster/exit_timing_a100_test_new_min_layer_r{1,2,3}.json (hpc/timing.sbatch min_layer
on the course A100) and prints, for each rule, the speedup over the full pass as one CUDA graph timed in the same run
(the mean over the three runs of that run's ratio of mean times, as paper/figures/latency_agreement.py computes Table 3),
its range over the runs, and the mean, median and 95th percentile time, the share of layers run and the host reads per
request, averaged over the runs. Speeds, depth and reads only: no agreement count from the test split.
Run from the repository root:  python smoke/sims/min_layer_timed.py
After the fact: computed after the test split was scored; it changes no setting.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "a100"
FULL = "full | blocking | graphs"
for tag in ("kev-4b", "kev-9b"):
    zero = json.loads((R / tag / "sparse_gate.json").read_text())["every_head_same_criterion"]["setting"]
    runs = [json.loads((R / tag / "cluster" / f"exit_timing_a100_test_new_min_layer_r{i}.json").read_text()) for i in (1, 2, 3)]
    sps = [r["splits"]["test_new"] for r in runs]
    print(f"== {tag}: n = {sps[0]['n']}, full pass as one graph {sum(s[FULL]['mean_ms'] for s in sps) / 3:.3f} ms, {runs[0]['environment']['gpu']}")
    for k in sps[0]:
        if not k.endswith("| graphs") or k == FULL or not k.startswith((f"learned ({zero:g})", "sparse gate", "min-layer")): continue
        xs = [s[FULL]["mean_ms"] / s[k]["mean_ms"] for s in sps]
        m = lambda f: sum(s[k][f] for s in sps) / 3
        print(f"  {k:52s} {sum(xs) / 3:.3f}x [{min(xs):.3f}-{max(xs):.3f}]  mean {m('mean_ms'):.2f} ms, median {m('p50_ms'):.2f},"
              f" p95 {m('p95_ms'):.2f}, layers {m('depth'):.3f}, reads {m('syncs'):.2f}")
