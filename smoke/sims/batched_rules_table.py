"""Every rule of Table 3 in batches (#71): the tables of the issue's results comment, from the run files.

Reads smoke/results/a100/<size>/cluster/exit_timing_batched_test_new_{rules,entropy}_r{1,2,3}.json (hpc/batched.sbatch
rules on the course A100: the new-task test requests in batches of 8 and 64 of like length, finished requests leaving
the batch, CUDA graphs). For each size, batch size and rule it prints the mean over the three runs of: ms per request,
requests per second, the speedup over the batched full pass in the same run (the run's own `speedup`, which is the
full pass's ms per batch over the rule's), the share of layers run, and energy per request and its ratio to the full
pass's in the same run; and the range of the speedup over the runs. Entropy is timed in runs of its own, beside a full
pass of its own. Then, per rule and batch size: captured graphs, capture seconds, and GPU memory after capture (peak
allocated, and reserved), the mean over the runs. Speeds, depth, memory and energy only: no agreement count.
Run from the repository root:  python smoke/sims/batched_rules_table.py
After the fact: computed after the test split was scored; it changes no setting.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "a100"
FULL = "full | wait | graphs"


def label(rule, zero):
    if rule == "full": return "Full pass"
    if rule.startswith("learned ("): return "Every-head gate" if rule == f"learned ({zero:g})" else None   # the 0% setting only
    if rule.startswith("sparse gate"): return "Sparse gate, standard tuning"
    if rule.startswith("unseen-task gate"): return "Sparse gate, tasks left out"
    if rule.startswith("few-check threshold"): return "Threshold, few layers"
    if rule.startswith("few-check entropy"): return "Entropy, gate's layers"


def main():
    for size in ("kev-0.8b", "kev-4b", "kev-9b"):
        zero = json.loads((R / size / "sparse_gate.json").read_text())["every_head_same_criterion"]["setting"]
        runs = {k: [json.loads((R / size / "cluster" / f"exit_timing_batched_test_new_{k}_r{i}.json").read_text()) for i in (1, 2, 3)]
                for k in ("rules", "entropy")}
        print(f"\n== {size} ({runs['rules'][0]['environment']['gpu']}, commit {runs['rules'][0]['environment'].get('commit', '?')[:7]})")
        for b in runs["rules"][0]["batch_sizes"]:
            bs = runs["rules"][0]["batch_sizes"][b]
            print(f"  batch {b}: {bs['requests']} requests in {bs['batches']} batches ({bs['left_over']} left over, not timed)")
            for kind, rs in runs.items():
                for row in rs[0]["batch_sizes"][b]["rows"]:
                    rule = row.split(" | ")[0]
                    lab = label(rule, zero)
                    if lab is None or (kind == "entropy" and rule == "full"): continue
                    rows = [r["batch_sizes"][b]["rows"][row] for r in rs]
                    m = lambda f: sum(x[f] for x in rows) / 3
                    me = lambda f: sum(x["energy"][f] for x in rows) / 3
                    sp = [x["speedup"] for x in rows]
                    fms = sum(r["batch_sizes"][b]["rows"][FULL]["ms_per_request"] for r in rs) / 3
                    print(f"    {lab:30s} {m('ms_per_request'):7.3f} ms/req {m('requests_per_s'):7.1f} req/s  {sum(sp) / 3:.3f}x [{min(sp):.3f}-{max(sp):.3f}]"
                          f"  layers {m('depth_work'):.3f}  {me('joules_per_request'):.3f} J/req ({me('energy_vs_full'):.3f} of full)"
                          + (f"  [own full pass {fms:.3f} ms/req]" if kind == "entropy" else "") + f"  [{rule}]")
            for kind, rs in runs.items():
                for rule in rs[0]["batch_sizes"][b].get("by_rule", {}):
                    lab = label(rule, zero) or ("Every-head gate (graphs captured under its other setting)" if rule.startswith("learned") else None)
                    if lab is None or (kind == "entropy" and rule == "full"): continue
                    xs = [r["batch_sizes"][b]["by_rule"][rule] for r in rs]
                    m = lambda f: sum(x[f] for x in xs) / 3
                    print(f"      memory {lab:30s} graphs {m('graphs'):6.0f} failed {m('graphs_failed'):.0f}  capture {m('capture_seconds'):5.1f} s"
                          f"  peak allocated {m('gpu_memory_peak_allocated_gb'):6.3f} GB  reserved {m('gpu_memory_reserved_gb'):6.3f} GB  [{rule}]")


if __name__ == "__main__":
    main()
