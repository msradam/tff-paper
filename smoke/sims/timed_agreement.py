"""Speed and agreement from the same timed run, on the 764 new-task test requests (#67).

Reads the course A100's timing runs of the test split, which keep every request's answer, exit and time
(smoke/results/a100/<size>/cluster/exit_timing_a100_test_new{,_plain,_merged,_entropy}_r{1,2,3}.{json,npz}), and for each
rule of Table 3 that they hold gives, per run:

  - disagreements with the full model counted in the timed run itself, against two sets of full-model answers:
      padded:   the full pass timed beside it as a CUDA graph, which reads the same padded input (what the run's
                agree_vs_full counts against)
      offline:  the full model's answers from the offline pass, unpadded (exit_heads_test_new.npz, the answers
                test_scores.json counts against)
  - the offline count for the same rule (test_scores.json), for comparison
  - per-request time: each request's median over the run's 3 repetitions, then the mean, median and 99th percentile
    over the 764 requests, and the share of requests slower than the full pass on the same request.

Run from the repository root:  python smoke/sims/timed_agreement.py
Writes smoke/results/a100/<size>/cluster/timed_agreement_test_new.json and prints one table per size.
After the fact: computed after the test split was scored; it changes no setting.
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results" / "a100"
SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
SPLIT = "test_new"
FULL = "full | blocking | graphs"
SETS = {"": "exit head as in the paper", "_plain": "exit head as in the paper, timed beside the merged head",
        "_merged": "merged exit head", "_entropy": "entropy runs (hpc/timing.sbatch split_entropy): the full pass and the entropy rules"}


def rules(size):
    """Table 3's rows: (label, name prefix in the run, mode, offline name in test_scores.json['new'])."""
    zero = json.loads((RES / size / "sparse_gate.json").read_text())["every_head_same_criterion"]["setting"]
    return [("Full model", "full |", "blocking", None),
            ("Every-head gate", f"learned ({zero:g})", "pipelined", "gate_no_familiar_disagreement/learned"),
            ("Sparse gate, standard", "sparse gate (", "blocking", "sparse_gate/learned"),
            ("Sparse gate, tasks left out", "unseen-task gate (", "blocking", "learned, unseen tasks"),
            ("Threshold, few layers", "few-check threshold on own heads", "blocking", "threshold, own heads"),
            ("Threshold, few layers, tasks left out", "few-check threshold tuned on unseen tasks", "blocking", "threshold, unseen tasks"),
            ("Entropy, gate's layers", "few-check entropy on gate's heads", "blocking", "entropy, gate's heads")]


def one_run(size, stem, offline_full, offline):
    h = json.loads((RES / size / "cluster" / f"{stem}.json").read_text())
    z = np.load(RES / size / "cluster" / f"{stem}.npz")
    sp = h["splits"][SPLIT]
    q = np.asarray(sp["questions"])
    key = lambda name, what: f"{SPLIT}/{name.replace(' | ', '/')}/{what}"
    full_ms = np.median(z[key(FULL, "answer_ms")], 1)
    full_ans = z[key(FULL, "answer")]
    out = {}
    for label, prefix, mode, off_name in rules(size):
        hit = [n for n in sp if isinstance(sp[n], dict) and n.startswith(prefix) and n.endswith(f"| {mode} | graphs")]
        if not hit:
            continue
        assert len(hit) == 1, (stem, prefix, hit)
        name = hit[0]
        ms = np.median(z[key(name, "answer_ms")], 1)   # each request: median of its repetitions, as the run's mean_ms
        ans = z[key(name, "answer")]
        padded = int((ans != full_ans).sum())
        assert abs(padded - 764 * (1 - sp[name]["agree_vs_full"])) < 0.5 + 764 * 0.0005, (stem, name)   # the run's own rounded count
        row = {"name": name,
               "disagree_vs_padded_full": padded,
               "disagree_vs_offline_full": int((ans != offline_full[q]).sum()),
               "disagree_offline": None if off_name is None else offline[off_name]["disagree"],
               "mean_ms": round(float(ms.mean()), 3), "median_ms": round(float(np.median(ms)), 3),
               "p99_ms": round(float(np.percentile(ms, 99)), 3),
               "x_full_mean": round(float(full_ms.mean() / ms.mean()), 3),
               "share_slower_than_full": round(float((ms > full_ms).mean()), 4),
               "checks": round(float(z[key(name, "reads")].mean()), 2)}
        assert abs(row["mean_ms"] - sp[name]["mean_ms"]) < 0.002, (stem, name, row["mean_ms"], sp[name]["mean_ms"])
        out[label] = row
    return {"gpu": h["environment"]["gpu"], "commit": h["environment"].get("commit"), "full_answers_padded_vs_offline":
            int((full_ans != offline_full[q]).sum()), "rows": out}


def main():
    for size, title in SIZES.items():
        offline_full = np.load(RES / size / "exit_heads_test_new.npz")["arg"][:, -1]
        offline = json.loads((RES / size / "test_scores.json").read_text())["new"]
        res = {"split": SPLIT, "n": 764, "after_the_fact": "computed after the test split was scored; changes no setting",
               "sets": {}}
        for suffix, what in SETS.items():
            runs = {r: one_run(size, f"exit_timing_a100_{SPLIT}{suffix}_r{r}", offline_full, offline) for r in (1, 2, 3)
                    if (RES / size / "cluster" / f"exit_timing_a100_{SPLIT}{suffix}_r{r}.npz").exists()}
            res["sets"][f"exit_timing_a100_{SPLIT}{suffix}"] = {"what": what, "runs": runs}
        (RES / size / "cluster" / "timed_agreement_test_new.json").write_text(json.dumps(res, indent=1) + "\n")
        print(f"\n== {title}")
        for stem, s in res["sets"].items():
            print(f"  {stem} ({s['what']}); full answers, padded against offline, differ on",
                  [r["full_answers_padded_vs_offline"] for r in s["runs"].values()])
            labels = list(next(iter(s["runs"].values()))["rows"])
            for lab in labels:
                rs = [r["rows"][lab] for r in s["runs"].values()]
                f = lambda k: "/".join(str(r[k]) for r in rs)
                print(f"    {lab:40s} offline {str(rs[0]['disagree_offline']):>4s} | timed vs padded {f('disagree_vs_padded_full'):>8s}"
                      f" vs offline {f('disagree_vs_offline_full'):>8s} | x {f('x_full_mean'):>17s} | median {f('median_ms'):>20s}"
                      f" p99 {f('p99_ms'):>20s} | slower {f('share_slower_than_full')}")


if __name__ == "__main__":
    main()
