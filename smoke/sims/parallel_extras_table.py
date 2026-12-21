"""Tables for two follow-ups to the parallel runs: the merged exit head with K requests on K streams, and K processes
on one GPU with and without CUDA MPS. Reads the run files in smoke/results/a100/<size>/cluster/.

  uv run python smoke/sims/parallel_extras_table.py            # print every table
  uv run python smoke/sims/parallel_extras_table.py --json out  # also write the numbers to out

Every ratio is the mean over the three runs of the ratio within each run; [lo-hi] is its range.
"""
import argparse, json, os, statistics as S

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "a100")
SIZES = ["kev-0.8b", "kev-4b", "kev-9b"]
RUNS = ["r1", "r2", "r3"]
KS = [1, 2, 4, 8]


def load(size, stem):
    out = []
    for r in RUNS:
        p = os.path.join(ROOT, size, "cluster", f"{stem}_{r}.json")
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def rules_of(rows, suffix):
    return [k[: -len(suffix)] for k in rows if k.endswith(suffix)]


def stat(vals):
    return {"mean": S.mean(vals), "lo": min(vals), "hi": max(vals), "runs": vals}


def fmt(s, d=2):
    return f"{s['mean']:.{d}f} [{s['lo']:.{d}f}-{s['hi']:.{d}f}]"


def streams(size):
    merged, plain = load(size, "exit_timing_parallel_merged"), load(size, "exit_timing_parallel")
    if not merged:
        return None
    rows0 = merged[0]["streams"]["rows"]
    out = {"runs": {"merged": len(merged), "plain": len(plain)}, "rules": {}}
    for rule in rules_of(rows0, " | main thread"):
        rr = {}
        for k in KS:
            key = f"{rule} | {k} in flight"
            m = [d["streams"]["rows"][key] for d in merged]
            p = [d["streams"]["rows"][key] for d in plain]
            rr[k] = {
                "merged_rps": stat([x["requests_per_s"] for x in m]),
                "plain_rps": stat([x["requests_per_s"] for x in p]),
                "merged_x_one": stat([x["x_one_stream"] for x in m]),
                "plain_x_one": stat([x["x_one_stream"] for x in p]),
                "merged_x_full": stat([x["x_full_same_streams"] for x in m]),
                "plain_x_full": stat([x["x_full_same_streams"] for x in p]),
                "merged_over_plain": S.mean([x["requests_per_s"] for x in m]) / S.mean([x["requests_per_s"] for x in p]),
                "merged_agree": [x["agree_vs_full"] for x in m],
                "merged_differ": [x["differ_from_one_at_a_time"] for x in m],
            }
        out["rules"][rule] = rr
    out["checks"] = [{"vs_eager": d["checks"]["worker_0_vs_eager"], "failed_graphs": d["graphs"]["failed"],
                      "gpu": d["environment"]["gpu"]} for d in merged]
    return out


def procs(size, mps):
    stem = "exit_timing_procs_mps" if mps else "exit_timing_procs"
    runs, plain = load(size, stem), load(size, "exit_timing_parallel")
    if not runs:
        return None
    ks = runs[0]["procs"]["processes"]
    out = {"runs": len(runs), "processes": ks, "mps_on": [d["mps"]["on"] for d in runs],
           "skipped": [d["processes"]["skipped"] for d in runs], "rules": {}}
    rows0 = runs[0]["procs"]["rows"]
    for rule in rules_of(rows0, " | 1 processes"):
        rr = {}
        for k in ks:
            x = [d["procs"]["rows"][f"{rule} | {k} processes"] for d in runs]
            st = [d["streams"]["rows"][f"{rule} | {k} in flight"] for d in plain]
            rr[k] = {
                "rps": stat([y["requests_per_s"] for y in x]),
                "x_one": stat([y["x_one_process"] for y in x]),
                "x_full": stat([y["x_full_same_processes"] for y in x]),
                "ms_p50": stat([y["ms_p50"] for y in x]),
                "streams_rps": stat([y["requests_per_s"] for y in st]),
                "over_streams": S.mean([y["requests_per_s"] for y in x]) / S.mean([y["requests_per_s"] for y in st]),
                "agree": [y["agree_vs_full"] for y in x],
                "differ": [y["differ_from_one_at_a_time"] for y in x],
            }
        out["rules"][rule] = rr
    out["at_once_differ"] = [sum(len(v) for v in d["checks"]["at_once_vs_process_0_alone"].values()) for d in runs]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {}
    for size in SIZES:
        res[size] = {"streams": streams(size), "procs": procs(size, False), "procs_mps": procs(size, True)}
        s = res[size]["streams"]
        print(f"\n=== {size}: merged head, K requests on K streams (runs: {s['runs']})")
        print("rule | K | merged req/s | plain req/s | merged/plain | merged x one | plain x one | merged x full | plain x full")
        for rule, rr in s["rules"].items():
            for k, v in rr.items():
                print(f"{rule} | {k} | {v['merged_rps']['mean']:.1f} | {v['plain_rps']['mean']:.1f} | {v['merged_over_plain']:.3f} | "
                      f"{fmt(v['merged_x_one'])} | {fmt(v['plain_x_one'])} | {fmt(v['merged_x_full'])} | {fmt(v['plain_x_full'])}")
        print("checks:", [(c["vs_eager"]["decisions_checked"], c["vs_eager"]["decisions_that_differ_unpadded"], c["failed_graphs"]) for c in s["checks"]])
        for tag in ("procs", "procs_mps"):
            p = res[size][tag]
            if not p:
                print(f"--- {size}: {tag}: no full runs")
                continue
            print(f"\n--- {size}: {tag} (runs {p['runs']}, K {p['processes']}, MPS on {p['mps_on']}, skipped {p['skipped']}, at-once differ {p['at_once_differ']})")
            print("rule | K | req/s | x one process | x full same K | median ms | streams req/s | over streams")
            for rule, rr in p["rules"].items():
                for k, v in rr.items():
                    print(f"{rule} | {k} | {fmt(v['rps'], 1)} | {fmt(v['x_one'])} | {fmt(v['x_full'])} | {v['ms_p50']['mean']:.2f} | "
                          f"{v['streams_rps']['mean']:.1f} | {v['over_streams']:.2f}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
