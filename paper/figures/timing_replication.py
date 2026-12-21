"""Compare a replication of the A100 timing runs with the committed ones, row by row (#37).
The committed runs are smoke/results/a100/<size>/exit_timing_a100*_r?.json; the replication's are the same files in a
folder inside it (default cluster/). For each row of the paper's timing tables it prints the time, the speedup over the
full pass run as one CUDA graph and the agreement on the new tasks, from both, and marks a speedup that moves by more
than 0.05 and a rule that is on different sides of 99% agreement. Each speedup is taken within its own run file, as
latency_agreement.py takes it. A second pair of columns gives the speedup by the time until the GPU is idle, which
counts the stretch a pipelined loop has queued when it exits. Reads results only.
    python paper/figures/timing_replication.py                      # every size that has a cluster/ folder
    python paper/figures/timing_replication.py --other second_machine --write
"""
import argparse, json, re
from collections import defaultdict
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "smoke" / "results" / "a100"
SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
KEV, FULL = "full, Kev serving | blocking", "full | blocking | graphs"
MOVE, LINE = 0.05, 0.99


def load(folder, split="heldout"):
    """-> {configuration: means over the runs that hold it}, the full pass's ms, the run files' environment.
    As latency_agreement.load: the main runs give most rows, a configuration timed only in a later run comes from there,
    and every speedup is against the full pass timed in the same file."""
    files = sorted(folder.glob("exit_timing_a100*_r[0-9].json"))
    main = [f for f in files if re.fullmatch(r"exit_timing_a100_r\d\.json", f.name)]
    rows, base, env = defaultdict(lambda: defaultdict(list)), None, {}
    for group in (main, [f for f in files if f not in main]):
        seen, fulls = set(rows), []
        for f in group:
            report = json.loads(f.read_text()); h = report["splits"][split]
            env = env or report["environment"] | {"graphs": report.get("exit_loop_graphs", {})}
            fulls.append(h[FULL]["mean_ms"])
            for name, r in h.items():
                if isinstance(r, dict) and name not in seen:
                    for k in ("agree_vs_full", "depth"): rows[name][k].append(r[k])
                    rows[name]["x"].append(h[FULL]["mean_ms"] / r["mean_ms"])
                    rows[name]["x_idle"].append(h[FULL]["idle_mean_ms"] / r["idle_mean_ms"])
        if base is None and fulls: base = sum(fulls) / len(fulls)
    out = {n: {k: sum(v) / len(v) for k, v in r.items()} for n, r in rows.items()}
    for r in out.values(): r["ms"] = base / r["x"]
    return out, base, env, len(files)


def pick(rows, family, tail):
    hit = [n for n in rows if (n.startswith(family + " (") or n.startswith(family + " |")) and n.endswith(tail)]
    return hit[0] if len(hit) == 1 else None


def table_rows(R):
    """[(the paper's label, the configuration's name in R or None)], in the order of the appendix timing table."""
    gate = next((re.search(r"\((.*?)\)", n).group(1) for n in R if n.startswith("learned@attn")), None)
    P, B = "| pipelined | graphs", "| blocking | graphs"
    return [("Kev's serving pass", KEV if KEV in R else None), ("Eager full pass", "full | blocking" if "full | blocking" in R else None),
            ("Fixed layer", pick(R, "fixed", B)), ("Threshold", pick(R, "threshold", P)), ("Threshold, blocking", pick(R, "threshold", B)),
            ("Threshold, attention-only reads", pick(R, "threshold@attn", P)),
            ("Full pass with every head and read", pick(R, "full + checks", P)),
            ("Learned gate, blocking", pick(R, f"learned ({gate})", B)), ("Learned gate", pick(R, f"learned ({gate})", P)),
            ("Learned gate, attention-only reads", pick(R, "learned@attn", P)),
            ("Learned gate at the fixed layer's depth", next((n for x in ("0.9855", "0.9945") if (n := pick(R, f"learned ({x})", P))), None)),
            ("Learned gate, strict setting", pick(R, "learned (0.995)", P)), ("Sparse gate", pick(R, "sparse gate", P))]


def compare(tag, other, split):
    A, a_full, a_env, a_n = load(RES / tag, split)
    B, b_full, b_env, b_n = load(RES / tag / other, split)
    if not a_n or not b_n: return None
    n = json.loads(next((RES / tag).glob("exit_timing_a100_r[0-9].json")).read_text())["splits"][split]["n"]
    lines = [f"### {SIZES[tag]}", "",
             f"Committed: {a_n} run files, {a_env['gpu']}, {a_env['cpu']}, commit {a_env['commit'][:7]}. "
             f"Replication (`{other}/`): {b_n} run files, {b_env['gpu']}, {b_env['cpu']}, commit {b_env['commit'][:7]}.",
             f"Full pass as one CUDA graph: {a_full:.2f} ms committed, {b_full:.2f} ms replicated. {n} requests; 99% allows {int(n * (1 - LINE))} disagreements.",
             "", "| Row | ms | | Speedup | | Moves | Agreement, % | | Disagreements | | Speedup by idle time | |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
             "| | committed | replicated | committed | replicated | | committed | replicated | committed | replicated | committed | replicated |"]
    moved, crossed = [], []
    for label, name in table_rows(A):
        a, b = A.get(name), B.get(name)
        if a is None: continue
        if b is None:
            lines.append(f"| {label} | {a['ms']:.2f} | not run | {a['x']:.2f} | | | {100 * a['agree_vs_full']:.1f} | | | | {a['x_idle']:.2f} | |"); continue
        d = b["x"] - a["x"]
        cross = (a["agree_vs_full"] >= LINE) != (b["agree_vs_full"] >= LINE)
        if abs(d) > MOVE: moved.append(f"{label} ({a['x']:.2f} to {b['x']:.2f})")
        if cross: crossed.append(f"{label} ({100 * a['agree_vs_full']:.1f}% to {100 * b['agree_vs_full']:.1f}%)")
        wrong = lambda r: round(n * (1 - r["agree_vs_full"]))
        lines.append(f"| {label} | {a['ms']:.2f} | {b['ms']:.2f} | {a['x']:.2f} | {b['x']:.2f} | {d:+.2f}{' **>0.05**' if abs(d) > MOVE else ''} | "
                     f"{100 * a['agree_vs_full']:.1f} | {100 * b['agree_vs_full']:.1f}{' **crosses 99**' if cross else ''} | {wrong(a)} | {wrong(b)} | "
                     f"{a['x_idle']:.2f} | {b['x_idle']:.2f} |")
    lines += ["", "Speedups that move by more than 0.05: " + ("; ".join(moved) if moved else "none") + ".",
              "Rules on different sides of 99%: " + ("; ".join(crossed) if crossed else "none") + ".", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--other", default="cluster", help="the replication's folder inside each size's results folder")
    ap.add_argument("--split", default="heldout", choices=("heldout", "familiar"))
    ap.add_argument("--write", action="store_true", help="also write the tables to smoke/results/a100/timing_replication_<other>.md")
    args = ap.parse_args()
    parts = [t for tag in SIZES if (RES / tag / args.other).is_dir() and (t := compare(tag, args.other, args.split))]
    text = (f"# The timing table, committed runs against `{args.other}/`\n\nFrom `paper/figures/timing_replication.py`, "
            f"{'new tasks' if args.split == 'heldout' else 'familiar tasks'}. The speedup is over the full pass as one CUDA graph, "
            "within each run file; the last two columns divide the full pass's time until the GPU is idle by the row's.\n\n" + "\n".join(parts))
    print(text if parts else f"no size has run files in {args.other}/")
    if args.write and parts: (RES / f"timing_replication_{args.other}.md").write_text(text)
