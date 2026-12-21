"""The exit head merged into fewer kernels, on two machines, and the layer search at its cheaper check (Q&A 61).
exit_timing_torch.py --merged-head 1 folds the norm's gain, the biases and the scale into the head's weights and leaves
the softmax and the max to the host: 9 or 10 kernels where the head launched 24.

The first machine timed it once per size on the new-task test requests (exit_timing_a100_test_merged_r1.json, beside
the original head's three runs, exit_timing_a100_test_r?.json). The third machine timed both heads back to back with the
same seed, three seeds each, on the test requests and on the development requests (hpc/timing.sbatch merged, which
writes cluster/exit_timing_a100_<split>_plain_r?.json and ..._merged_r?.json). For both machines this prints each gate's
speedup over the full pass as one CUDA graph, taken within each run file, and the cost of a check in the timed loop as
sims/sparse_gate.py takes it: the every-layer gate's time beyond its layers, per read.

From the test requests it reads times, layers and checks only; their disagreement counts stay the offline ones in
test_scores.json. Disagreements are read on the development requests, where the merged head's last bits can move a call.

It also sets the layer search (sims/sparse_gate.py; hpc/layer_search.sbatch) at four costs of a check beside the frozen
sparse gate: the third machine's original head (a control: the same search on another machine's costs), its merged head,
0.02 ms, about the read alone, and a check that costs nothing (cluster/sparse_gate_plain_check.json, sparse_gate_merged.json,
sparse_gate_read_only.json and sparse_gate_free.json). The search reads development examples only, and its speedups are
the cost model's predictions.
    python paper/figures/merged_head.py            # the tables
    python paper/figures/merged_head.py --write    # also smoke/results/a100/merged_head.md
"""
import argparse, json, re
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "smoke" / "results" / "a100"
SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
FULL = "full | {} | graphs"
SEARCHES = (("sparse_gate.json", "frozen gate (first machine, original head)"), ("cluster/sparse_gate_plain_check.json", "third machine, original head"),
            ("cluster/sparse_gate_merged.json", "third machine, merged head"), ("cluster/sparse_gate_read_only.json", "a check at 0.02 ms, about the read alone"),
            ("cluster/sparse_gate_free.json", "a check that costs nothing"))


def runs(pattern, merged):
    """The run files that match, checked to be of the head their name says."""
    out = []
    for f in sorted(RES.glob(pattern)):
        report = json.loads(f.read_text())
        assert ("merged head" in report["backend"]) == merged, f"{f}: its backend line says the other head"
        out.append((f, report))
    return out


def rows(report, split, settings=None):
    """-> {(family, mode): row}: the every-layer gate at its 1% and 0% settings, and the few-check gate. A merged-head run
    times the gate at those two settings only, so its file names them; a file with more settings is told which two."""
    h = report["splits"][split]
    gate = sorted({float(m.group(1)) for n in h if (m := re.fullmatch(r"learned \(([\d.]+)\) \| pipelined \| graphs", n))})
    one, zero = settings or (gate[0], gate[-1])
    assert settings or len(gate) == 2, f"{len(gate)} gate settings timed: name the 1% and the 0% one"
    sparse = [m.group(1) for n in h if (m := re.fullmatch(r"(sparse gate \(.*?\)) \| blocking \| graphs", n))]
    assert len(sparse) == 1, sparse
    return h, (one, zero), {(fam, mode): h[f"{name} | {mode} | graphs"]
                            for fam, name in (("every1", f"learned ({one:g})"), ("every0", f"learned ({zero:g})"), ("few", sparse[0])) for mode in ("blocking", "pipelined")}, sparse[0]


def stats(files, split, settings=None):
    """Per configuration, over the run files: its speedup over the blocking full pass of the same file, as the paper's
    tables take it, its time, depth, reads and disagreements; and per file the full pass's time and the cost of a check."""
    out = {"n_runs": len(files), "full_ms": [], "check_ms": [], "x": {}, "depth": {}, "syncs": {}, "wrong": {}, "ms": {}}
    for f, report in files:
        h, out["settings"], R, out["sparse"] = rows(report, split, settings)
        full, fullp = h[FULL.format("blocking")]["mean_ms"], h[FULL.format("pipelined")]["mean_ms"]
        g1 = R[("every1", "pipelined")]
        out["full_ms"].append(full); out["check_ms"].append((g1["mean_ms"] - g1["depth"] * fullp) / g1["syncs"]); out["n"] = h["n"]
        for k, r in R.items():
            out["x"].setdefault(k, []).append(full / r["mean_ms"]); out["ms"].setdefault(k, []).append(r["mean_ms"])
            out["depth"].setdefault(k, []).append(r["depth"]); out["syncs"].setdefault(k, []).append(r["syncs"])
            out["wrong"].setdefault(k, []).append(round(h["n"] * (1 - r["agree_vs_full"])))
    return out


mean = lambda v: sum(v) / len(v)
spread = lambda v: max(abs(x - mean(v)) for x in v)
LABEL = {("every0", "pipelined"): "Every-layer gate, 0% setting", ("every0", "blocking"): "Every-layer gate, 0% setting, blocking",
         ("every1", "pipelined"): "Every-layer gate, 1% setting", ("few", "blocking"): "Few-check gate", ("few", "pipelined"): "Few-check gate, pipelined"}


def machine_table(title, per_size, counts):
    """One table: a row per configuration, plain and merged at the three sizes."""
    lines = [f"### {title}", "", "| | " + " | ".join(f"{SIZES[t]}, original | merged" for t in per_size) + " |", "| --- |" + " --- | --- |" * len(per_size)]
    cell = lambda fmt, v: fmt.format(mean(v))
    for k, label in LABEL.items():
        lines.append(f"| {label} | " + " | ".join(f"{cell('{:.2f}x', a['x'][k])} | {cell('{:.2f}x', b['x'][k])}" for a, b in per_size.values()) + " |")
    lines.append("| Full pass, ms | " + " | ".join(f"{cell('{:.2f}', a['full_ms'])} | {cell('{:.2f}', b['full_ms'])}" for a, b in per_size.values()) + " |")
    lines.append("| A check in the timed loop, ms | " + " | ".join(f"{cell('{:.3f}', a['check_ms'])} | {cell('{:.3f}', b['check_ms'])}" for a, b in per_size.values()) + " |")
    lines.append("| Share of layers run, few-check gate | " + " | ".join(f"{cell('{:.1%}', a['depth'][('few', 'blocking')])} | {cell('{:.1%}', b['depth'][('few', 'blocking')])}" for a, b in per_size.values()) + " |")
    lines.append("| Reads per request, every-layer gate at 0% | " + " | ".join(f"{cell('{:.1f}', a['syncs'][('every0', 'pipelined')])} | {cell('{:.1f}', b['syncs'][('every0', 'pipelined')])}" for a, b in per_size.values()) + " |")
    lines.append("| Run files | " + " | ".join(f"{a['n_runs']} | {b['n_runs']}" for a, b in per_size.values()) + " |")
    if counts:
        for k in (("every0", "pipelined"), ("every1", "pipelined"), ("few", "blocking")):
            lines.append(f"| Disagreements per run, {LABEL[k].lower()} | " + " | ".join(f"{', '.join(map(str, a['wrong'][k]))} | {', '.join(map(str, b['wrong'][k]))}" for a, b in per_size.values()) + " |")
    worst = max(spread(s["x"][k]) for a, b in per_size.values() for s in (a, b) for k in LABEL)
    gain = lambda k: ", ".join(f"{100 * (mean(b['x'][k]) / mean(a['x'][k]) - 1):+.1f}%" for a, b in per_size.values())
    cost = ", ".join(f"{100 * mean(b['check_ms']) / mean(a['check_ms']):.0f}%" for a, b in per_size.values())
    ahead = ", ".join(f"{100 * (mean(b['x'][('few', 'blocking')]) / mean(b['x'][('every0', 'pipelined')]) - 1):.0f}%" for a, b in per_size.values())
    lines += ["", f"The merged head changes the every-layer gate's speedup by {gain(('every0', 'pipelined'))} and the few-check gate's by {gain(('few', 'blocking'))}. "
              f"With it the few-check gate is ahead by {ahead}. A check costs {cost} of what it did. A run's speedup is within {worst:.4f} of its mean over the runs.", ""]
    return "\n".join(lines)


def profile_table():
    """The head's own kernels and GPU time, from the first machine's profiles of the two heads."""
    cells = []
    for tag in SIZES:
        a, b = (json.loads((RES / tag / f"exit_timing_a100_profile{kind}.json").read_text()) for kind in ("", "_merged"))
        assert "merged head" not in a["backend"] and "merged head" in b["backend"]
        cells.append([r["profile"]["kernels"]["per_part"]["head"] for r in (a, b)])
    row = lambda label, fmt, key: f"| {label} | " + " | ".join(f"{fmt.format(a[key])} | {fmt.format(b[key])}" for a, b in cells) + " |"
    return "\n".join(["### The head by itself (the first machine's profile)", "", "| | " + " | ".join(f"{s}, original | merged" for s in SIZES.values()) + " |",
                      "| --- |" + " --- | --- |" * len(SIZES), row("Kernels", "{:.0f}", "kernels"), row("GPU time, ms", "{:.3f}", "gpu_ms"), ""])


def moved_table(per_size):
    """Requests of the development split where the merged head exits at another layer or gives another answer than the
    original head, in the run with the same seed: the largest count over the seeds. Reads the runs' .npz files."""
    try: import numpy as np
    except ImportError: return "### What the merged head moves on the development requests\n\nNot shown: reading the runs' .npz files needs numpy.\n"
    lines = ["### What the merged head moves on the development requests", "", "| Requests of 764 (most over the seeds) | " + " | ".join(SIZES[t] for t in per_size) + " |",
             "| --- |" + " --- |" * len(per_size)]
    cells = {}
    for tag, (a, b) in per_size.items():
        one, zero = a["settings"]; sparse = a["sparse"]
        for label, name in (("Full pass, another answer", ("full/blocking/graphs", "answer")), ("Every-layer gate at 0%, another exit layer", (f"learned ({zero:g})/pipelined/graphs", "exit")),
                            ("Every-layer gate at 0%, another answer", (f"learned ({zero:g})/pipelined/graphs", "answer")), ("Every-layer gate at 1%, another exit layer", (f"learned ({one:g})/pipelined/graphs", "exit")),
                            ("Every-layer gate at 1%, another answer", (f"learned ({one:g})/pipelined/graphs", "answer")), ("Few-check gate, another exit layer", (f"{sparse}/blocking/graphs", "exit")),
                            ("Few-check gate, another answer", (f"{sparse}/blocking/graphs", "answer"))):
            worst = 0
            for fa, fb in zip(sorted((RES / tag / "cluster").glob("exit_timing_a100_devcheck_plain_r[0-9].npz")), sorted((RES / tag / "cluster").glob("exit_timing_a100_devcheck_merged_r[0-9].npz"))):
                za, zb = np.load(fa), np.load(fb); k = f"devcheck/{name[0]}/{name[1]}"
                worst = max(worst, int((za[k] != zb[k]).sum()))
            cells.setdefault(label, []).append(worst)
    lines += [f"| {label} | " + " | ".join(map(str, v)) + " |" for label, v in cells.items()] + [""]
    return "\n".join(lines)


def search_table():
    """The layer search at each cost of a check. The last column sets the frozen gate's layers and setting at the row's costs:
    its development depth and checks per request (from the search that returns it) in the search's own cost model."""
    lines = ["### The layer search at four costs of a check, beside the frozen gate", "",
             "Development examples only. A speedup is the cost model's prediction on the new-task development examples, not a timing.", "",
             "| Size | Costs from | A check, ms | In layers | Layers chosen | Setting | Checks per request | Layers run % | Disagreements of 764 | Predicted speedup | The frozen layers at this cost |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    notes = []
    for tag, size in SIZES.items():
        rows = [(label, json.loads((RES / tag / name).read_text())) for name, label in SEARCHES if (RES / tag / name).exists()]
        if not rows: continue
        frozen = (rows[0][1]["heads"], rows[0][1]["setting"])
        base = next((s for _, s in rows[1:] if (s["heads"], s["setting"]) == frozen), None)   # a search on this machine's costs that returns the frozen gate
        if base:
            c, n = base["costs"], base["new"]; L = (n["predicted_ms"] - n["heads"] * c["head_and_read_ms"]) / (n["depth"] * c["layer_ms"])
            assert abs(L - round(L)) < 1e-6, (tag, L)
        moved = []
        for i, (label, s) in enumerate(rows):
            c, n = s["costs"], s["new"]
            at = f"{c['full_pass_ms'] / (base['new']['depth'] * round(L) * c['layer_ms'] + base['new']['heads'] * c['head_and_read_ms']):.2f}x" if base and i else ""
            lines.append(f"| {size} | {label} | {c['head_and_read_ms']:.3f} | {c['head_and_read_ms'] / c['layer_ms']:.2f} | {', '.join(map(str, s['heads']))} | {s['setting']:g} | {n['heads']:.2f} | "
                         f"{100 * n['depth']:.1f} | {n['disagree']} | {c['full_pass_ms'] / n['predicted_ms']:.2f}x | {at} |")
            if i and (s["heads"], s["setting"]) != frozen: moved.append(label)
        notes.append(f"{size}: " + ("every search returns the frozen gate's layers and setting" if not moved else "the search returns other layers than the frozen gate's for " + "; ".join(moved)) + ".")
    return "\n".join(lines + [""] + notes + [""])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="also write the tables to smoke/results/a100/merged_head.md")
    args = ap.parse_args()
    first, third_test, third_dev = {}, {}, {}
    for tag in SIZES:
        m = runs(f"{tag}/exit_timing_a100_test_merged_r[0-9].json", True)
        if m:
            b = stats(m, "test_new")
            first[tag] = (stats(runs(f"{tag}/exit_timing_a100_test_r[0-9].json", False), "test_new", b["settings"]), b)
        for split, into in (("test_new", third_test), ("devcheck", third_dev)):
            a, b = (runs(f"{tag}/cluster/exit_timing_a100_{split}_{kind}_r[0-9].json", kind == "merged") for kind in ("plain", "merged"))
            if a and b:
                assert [json.loads(f.read_text())["seed"] for f, _ in a] == [json.loads(f.read_text())["seed"] for f, _ in b], "the two heads were not timed with the same seeds"
                into[tag] = (stats(a, split), stats(b, split))
    parts = ["# The exit head merged into fewer kernels\n\nFrom `paper/figures/merged_head.py`. Speedups are over the full pass as one CUDA graph (blocking), within each run file. "
             "The every-layer gate is quoted pipelined and the few-check gate blocking, as in the talk. A check's cost is the every-layer gate's time at the 1% setting beyond its layers, per read.\n"]
    parts.append(profile_table())
    if first: parts.append(machine_table("First machine, new-task test requests (the original head: three runs; merged: one run)", first, False))
    if third_test: parts.append(machine_table("Third machine, new-task test requests (both heads back to back with the same seed)", third_test, False))
    if third_dev: parts.append(machine_table("Third machine, new-task development requests", third_dev, True))
    if third_dev: parts.append(moved_table(third_dev))
    parts.append(search_table())
    text = "\n".join(parts)
    print(text)
    if args.write: (RES / "merged_head.md").write_text(text)
