"""The exit loop in parallel on one GPU (#58): K requests at a time on K CUDA streams, and the exit heads on a second
stream beside the layers. Both were timed on the third machine by smoke/exit_timing_parallel.py (hpc/parallel.sbatch
full: three runs per size, seeds 1 to 3, the 764 new-task development requests), which writes
cluster/exit_timing_parallel_r?.json.

This prints every part the plan on #58 promised, from those files:
- streams: requests per second for each rule at each K with one worker thread per stream, that rate over one stream and
  over the full pass at the same K, and a request's own time; the same streams driven by one host thread; the full pass
  with its check waited for through a CUDA event;
- beside them, batches of the same size from exit_timing_batched.py on the same machine and requests
  (cluster/exit_timing_batched_r?.json for batches of 4, #45; cluster/exit_timing_batched_b8_r?.json for batches of 8);
- side heads: time to the answer, time until the GPU is idle and requests per second back to back, beside the same rule
  with its heads in the stretch's own graph, blocking and pipelined;
- the checks each run made before the clock, and the numbers the plan named as primary, with the spread of the runs.

Two additions to the plan, posted on #58 after those results and before any timing of them, follow in the same file:
- streams and side heads together (hpc/parallel.sbatch together -> cluster/exit_timing_parallel_together_r?.json): K
  requests in flight, each as the blocking loop, the pipelined loop and the side loop;
- the same stream and side-head tables on the new-task test requests (hpc/parallel.sbatch split ->
  cluster/exit_timing_parallel_test_new_r?.json), speeds, depth and reads only, and each primary ratio beside its
  development value. No count of agreement is read from those files.

A rate is the mean of the runs' rates (each the median of a run's passes); a ratio is taken within a run and then
averaged, and `+-` is the largest distance of a run from that mean. The batch runs are other jobs, so a stream rate over
a batch rate is the ratio of the two means.
    python paper/figures/parallel_streams.py            # the tables
    python paper/figures/parallel_streams.py --write    # also smoke/results/a100/parallel.md and paper/figures/tab_streams.tex
"""
import argparse, json
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "smoke" / "results" / "a100"
SIZES = {"kev-0.8b": "Kev-0.8B", "kev-4b": "Kev-4B", "kev-9b": "Kev-9B"}
RULES = (("full", "Full pass"), ("fixed", "Fixed layer"), ("threshold", "Threshold after every layer"), ("sparse gate", "Few-check gate"))
SIDE = (("full + checks", "Full pass, a check after every layer"), ("threshold", "Threshold after every layer"), ("learned", "Every-layer gate"), ("sparse gate", "Few-check gate"))
LOOPS = (("blocking", "heads in the stretch, blocking"), ("pipelined", "heads in the stretch, pipelined"),
         ("two graphs, one stream", "heads as a second graph on the same stream, pipelined"), ("side heads", "side heads"))
CLOSE = 0.001                                                    # a gap between two ranges of runs smaller than this is within what the files keep
TEST = ("test_new", "new-task test requests")                    # the split of the second addition, and what the text calls it
family = lambda name: name.split(" (")[0]
mean = lambda v: sum(v) / len(v)
spread = lambda v: max(abs(x - mean(v)) for x in v)
pm = lambda v, d=2: f"{mean(v):.{d}f} +- {spread(v):.{d}f}"
pct = lambda x, d=1: f"{100 * x:.{d}f}%"                           # a share; the files keep it to four decimals, so d = 2 prints it as stored


def load(size, pattern):
    return [json.loads(f.read_text()) for f in sorted((RES / size / "cluster").glob(pattern))]


def stream_rows(report):
    """-> {(family, requests in flight (0 = the main thread, no worker), driver): row}"""
    out = {}
    for name, row in report["streams"]["rows"].items():
        rule, where, *tail = name.split(" | ")
        key = (family(rule), 0 if where == "main thread" else int(where.split()[0]), tail[0] if tail else "threads")
        assert key not in out, key
        out[key] = row
    return out


def side_rows(report):
    """-> {(family, loop): row}"""
    out = {}
    for name, row in report["side_heads"]["rows"].items():
        rule, loop = name.rsplit(" | ", 1)
        assert (family(rule), loop) not in out, name
        out[(family(rule), loop)] = row
    return out


def together_rows(report):
    """-> {(family, requests in flight, loop): row}; the loop is "blocking", "pipelined" or "side heads"."""
    out = {}
    for name, row in report["together"]["rows"].items():
        rule, where, *tail = name.split(" | ")
        key = (family(rule), int(where.split()[0]), tail[0] if tail else "blocking")
        assert key not in out, key
        out[key] = row
    return out


def batch_rows(reports, B):
    """-> {(family, "wait" | "drop"): [a row per run]} for batches of B, the graphed rows."""
    out = {}
    for r in reports:
        if str(B) not in r["batch_sizes"]: continue
        for name, row in r["batch_sizes"][str(B)]["rows"].items():
            rule, mode, how = name.split(" | ")
            if how == "graphs": out.setdefault((family(rule), mode), []).append(row)
    return out


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def build(test=False):
    """The tables of the plan's two parts -> (text, the primary ratios {(what, rule or K): {size: [a value per run]}}).
    test: the same from the runs on the test requests, with no batch beside them and no count of agreement."""
    out, data, primary, ratios = [], {}, [], {}
    stem, split = ("exit_timing_parallel_" + TEST[0], TEST[0]) if test else ("exit_timing_parallel", "heldout")
    for size in SIZES:
        runs = load(size, f"{stem}_r?.json")
        if not runs: continue
        assert all(r["split"] == split and not r["sample"] for r in runs), size
        assert len({(r["n"], tuple(r["streams"]["workers"])) for r in runs}) == 1, f"{size}: the runs differ in requests or streams"
        data[size] = {"runs": runs, "streams": [stream_rows(r) for r in runs], "side": [side_rows(r) for r in runs if r["side_heads"]],
                      "b4": {} if test else batch_rows(load(size, "exit_timing_batched_r?.json"), 4), "b8": {} if test else batch_rows(load(size, "exit_timing_batched_b8_r?.json"), 8)}
    if not data:
        if test: return "", {}, {}
        raise SystemExit(f"no exit_timing_parallel_r?.json under {RES}/*/cluster")
    sizes = list(data)
    Ks = data[sizes[0]]["runs"][0]["streams"]["workers"]
    assert all(d["runs"][0]["streams"]["workers"] == Ks for d in data.values()), "the sizes were run with different streams"
    col = lambda s, k: [x[k] for x in data[s]["streams"]]        # a configuration's row in each run of a size
    val = lambda s, k, f: [row[f] for row in col(s, k)]
    n = {s: data[s]["runs"][0]["n"] for s in sizes}

    if test:
        out += [f"# Addition: the {TEST[1]}", "",
                f"The stream and side-head tables above again, from `cluster/{stem}_r?.json` (`hpc/parallel.sbatch split`, which passes `hpc/freeze_guard.sh` before it reads the split): "
                f"the same rules and settings, and the script as extended for the two additions (no line of a timed loop changed), on the {TEST[1]} (" + ", ".join(f"{n[s]} at {SIZES[s]}" for s in sizes) + "), " + ", ".join(f"{len(data[s]['runs'])} runs at {SIZES[s]}" for s in sizes)
                + ". The plan for this part was posted on #58 after the results above and before any timing of it. Speeds, depth and reads only: no count of agreement with the full model or "
                "with the labels is taken from these runs, and no batch was timed on these requests. Rates and ratios are formed as above. The files keep a ratio and a time to three decimals and a rate to "
                "0.1 request a second, so at two decimals the last digit of a mean of three can be off by one where it falls near a 5. A share of layers is printed to two decimals, as the files keep it.", ""]
    else: out += ["# The exit loop in parallel on one GPU (#58)", "",
            "From `paper/figures/parallel_streams.py`, which reads `cluster/exit_timing_parallel_r?.json` (`smoke/exit_timing_parallel.py`, "
            "`hpc/parallel.sbatch full`). Third machine (the course cluster's A100), the new-task development requests ("
            + ", ".join(f"{n[s]} at {SIZES[s]}" for s in sizes) + "), " + ", ".join(f"{len(data[s]['runs'])} runs at {SIZES[s]}" for s in sizes)
            + ". A rate is the mean of the runs' rates, each the median of a run's " + str(data[sizes[0]]["runs"][0]["streams"]["passes"])
            + " passes. A ratio is taken within a run, then averaged; `+-` is the largest distance of a run from that mean.", "",
            "Names: the few-check gate is the paper's sparse gate at its frozen layers and setting, and the every-layer gate is the paper's every-head gate at its default setting (0.98). "
            "The threshold rule and the fixed layer are at their tuned settings.", "",
            "The stream ratios are the run files' own (`x_one_stream`, `x_full_same_streams`: within a run, the quotient of two rates as the file stores them, to 0.1 a second, kept to three decimals) and then averaged over the runs, "
            "so dividing two rates of a table can differ from them in the last digit.", ""]

    # ---- streams
    for driver, title, note in (("threads", "Streams: requests per second, K requests at a time, one worker thread per stream",
                                 "Each worker runs the one-request blocking loop on its own CUDA stream with its own buffers and graphs. `main thread` is the same loop with no worker thread."),
                                ("event read", "Streams: the same worker threads, each check waited for through a CUDA event",
                                 "The check is copied to pinned memory and the thread waits for the copy's event, in place of the blocking read. This is the read the one-thread driver uses."),
                                ("one thread", "Streams: requests per second, the same K streams driven by one host thread",
                                 "One thread queues a stretch per request, polls the checks' CUDA events, and queues the next stretch or the next request. An addition to the plan, made before any timing.")):
        if (RULES[0][0], Ks[0], driver) not in data[sizes[0]]["streams"][0]: continue
        out += [f"## {title}", "", note, ""]
        for s in sizes:
            head = [SIZES[s]] + (["main thread"] if driver == "threads" else []) + [f"K = {K}" for K in Ks] + [f"x one stream, K = {K}" for K in Ks if K > 1]
            rows = []
            for fam, label in RULES:
                if (fam, Ks[0], driver) not in data[s]["streams"][0]: continue
                r = [label] + ([f"{mean(val(s, (fam, 0, 'threads'), 'requests_per_s')):.0f}"] if driver == "threads" else [])
                r += [f"{mean(val(s, (fam, K, driver), 'requests_per_s')):.0f}" for K in Ks]
                r += [pm(val(s, (fam, K, driver), "x_one_stream")) for K in Ks if K > 1]
                rows.append(r)
            out += table(head, rows)
        out += ["Each rule over the full pass at the same K (the rule's speedup, K requests at a time):", ""]
        head = [""] + [f"{SIZES[s]}, K = {K}" for s in sizes for K in Ks]
        out += table(head, [[label] + [f"{mean(val(s, (fam, K, driver), 'x_full_same_streams')):.2f}" for s in sizes for K in Ks]
                            for fam, label in RULES[1:] if (fam, Ks[0], driver) in data[sizes[0]]["streams"][0]])

    out += ["## Streams and early exit together: each rule at K streams over the full pass one at a time", "",
            "Requests per second over the full pass's on one stream, worker threads, within a run: the product of the two ratios above, each as the run file stores it.", ""]
    both = lambda s, fam, K: [x[(fam, K, "threads")]["x_one_stream"] * x[(fam, 1, "threads")]["x_full_same_streams"] for x in data[s]["streams"]]
    out += table([""] + [f"{SIZES[s]}, K = {K}" for s in sizes for K in Ks], [[label] + [pm(both(s, fam, K)) for s in sizes for K in Ks] for fam, label in RULES])

    has = lambda driver: (RULES[0][0], Ks[0], driver) in data[sizes[0]]["streams"][0]
    over = lambda s, fam, K, top, bottom: mean([a / b for a, b in zip(val(s, (fam, K, top), "requests_per_s"), val(s, (fam, K, bottom), "requests_per_s"))])
    ratio_table = lambda top, bottom: table([""] + [f"{SIZES[s]}, K = {K}" for s in sizes for K in Ks],
                                            [[label] + [f"{over(s, fam, K, top, bottom):.2f}" for s in sizes for K in Ks] for fam, label in RULES if (fam, Ks[0], top) in data[sizes[0]]["streams"][0]])
    if has("event read") or has("one thread"): out += ["## Do the host threads limit the rate?", ""]
    if has("event read"): out += ["The read alone: worker threads with the event read over worker threads with the blocking read, requests per second at the same K.", ""] + ratio_table("event read", "threads")
    if has("event read") and has("one thread"):
        out += ["The threads alone: one host thread over K worker threads, both with the event read.", ""] + ratio_table("one thread", "event read")
    elif has("one thread"): out += ["One host thread (event read) over K worker threads (blocking read).", ""] + ratio_table("one thread", "threads")
    if has("one thread") and "sweeps_with_nothing_ready" in data[sizes[0]]["streams"][0][(RULES[0][0], Ks[0], "one thread")]:
        out += ["The share of the one thread's sweeps over the requests in flight that found no check ready. Near 100%, the thread waits for the GPU.", ""]
        out += table([""] + [f"{SIZES[s]}, K = {K}" for s in sizes for K in Ks],
                     [[label] + [f"{100 * mean(val(s, (fam, K, 'one thread'), 'sweeps_with_nothing_ready')):.1f}%" for s in sizes for K in Ks] for fam, label in RULES if (fam, Ks[0], "one thread") in data[sizes[0]]["streams"][0]])

    out += ["## A request's own time with K in flight, worker threads: mean and 95th percentile, ms", "",
            "From when a worker takes the request to when its answer is on the host, over every request of every pass.", ""]
    for s in sizes:
        out += table([SIZES[s], "main thread"] + [f"K = {K}" for K in Ks],
                     [[label] + [f"{mean(val(s, (fam, K, 'threads'), 'ms_mean')):.2f} / {mean(val(s, (fam, K, 'threads'), 'ms_p95')):.2f}" for K in [0] + Ks]
                      for fam, label in RULES if (fam, Ks[0], "threads") in data[s]["streams"][0]])

    # ---- beside batches of the same size
    if not test: out += ["## Streams beside batches of the same size, requests per second", "",
            "Batches from `exit_timing_batched.py` on the same machine and requests, sorted by length (`cluster/exit_timing_batched_r?.json` for 4, #45; "
            "`cluster/exit_timing_batched_b8_r?.json` for 8). `waiting`: an exit rule's batch runs until its last request exits. `leaving`: a request that exits leaves the batch. "
            "The batch runs are other jobs, so the last columns are ratios of means.", "",
            "The two rates are not measured the same way. A stream rate is requests over the time of a whole pass, back to back. A batch rate is the batch size over the mean time of one batch, "
            "each batch timed alone until the GPU is idle (the median of its repetitions), over the requests that fill a batch."
            + (" One request at a time, the same two measures of the full pass differ by "
               + ", ".join(f"{100 * (mean([x[('full', 1, 'threads')]['requests_per_s'] for x in data[s]['streams']]) * mean([x[('full', 'blocking')]['idle_mean_ms'] for x in data[s]['side']]) / 1000 - 1):.0f}%" for s in sizes)
               + " in these runs (the pass rate is the higher), so read a difference of a few percent between a stream row and a batch row as no difference." if all(d["side"] for d in data.values()) else ""), ""]
    for s in sizes:
        rows = []
        for B, key in ((4, "b4"), (8, "b8")):
            if B not in Ks or not data[s][key]: continue
            for fam, label in RULES:
                if (fam, B, "threads") not in data[s]["streams"][0] or (fam, "wait") not in data[s][key]: continue
                st = val(s, (fam, B, "threads"), "requests_per_s")
                wait, drop = ([x["requests_per_s"] for x in data[s][key][(fam, m)]] for m in ("wait", "drop") if (fam, m) in data[s][key]) if fam != "full" else ([x["requests_per_s"] for x in data[s][key][(fam, "wait")]],) * 2
                rows.append([f"{label}, {B}", pm(st, 0), pm(wait, 0), pm(drop, 0) if fam != "full" else "", f"{mean(st) / mean(wait):.2f}", f"{mean(st) / mean(drop):.2f}" if fam != "full" else ""])
                if fam == "sparse gate": primary.append(f"{SIZES[s]}, the few-check gate at {B} streams over its batch of {B} with finished requests leaving: {mean(st) / mean(drop):.2f} "
                                                        f"({mean(st):.0f} +- {spread(st):.0f} against {mean(drop):.0f} +- {spread(drop):.0f} requests per second)")
        if rows: out += table([SIZES[s], "K streams", "batch, waiting", "batch, leaving", "streams / waiting", "streams / leaving"], rows)

    # ---- side heads
    if all(d["side"] for d in data.values()):
        sv = lambda s, k, f: [x[k][f] for x in data[s]["side"]]
        out += ["## Side heads: the exit heads on a second stream, one request at a time", "",
                "`x full` is over the full pass with no check, in the same run. Time to the answer is from the request's start to its answer on the host; the idle time also waits for whatever is still queued. "
                "`queued` is the share of layers run counting the stretch left queued at the exit. `reads per request` counts every read of the GPU: the checks, and the final answer for a request that passes none (the full pass reads once)."]
        earlier = {s: [json.loads(f.read_text())["splits"]["heldout"]["full | blocking | graphs"]["mean_ms"] for f in sorted((RES / s / "cluster").glob("exit_timing_a100_r?.json"))] for s in sizes}
        if all(earlier.values()) and not test:
            out += ["", "The full pass as one CUDA graph takes " + ", ".join(f"{mean(sv(s, ('full', 'blocking'), 'mean_ms')):.2f}" for s in sizes) + " ms here and "
                    + ", ".join(f"{mean(earlier[s]):.2f}" for s in sizes) + " ms in the earlier runs on this machine (`cluster/exit_timing_a100_r?.json`), "
                    "which time eager rows between the graph rows. So compare rows within these runs, not across the two sets."]
        out += [""]
        for s in sizes:
            full = ("full", "blocking")
            rows = [["Full pass, no check", f"{mean(sv(s, full, 'mean_ms')):.2f}", "1.00", f"{mean(sv(s, full, 'idle_mean_ms')):.2f}", "1.00", f"{mean(sv(s, full, 'requests_per_s')):.0f}", "1.00"] + [pct(1, 2 if test else 1)] * 2 + ["1.00"]]
            for fam, label in SIDE:
                for loop, loop_label in LOOPS:
                    if (fam, loop) not in data[s]["side"][0]: continue
                    k = (fam, loop)
                    rows.append([f"{label}, {loop_label}", f"{mean(sv(s, k, 'mean_ms')):.2f}", pm(sv(s, k, "speedup_mean")), f"{mean(sv(s, k, 'idle_mean_ms')):.2f}", pm(sv(s, k, "speedup_idle")),
                                 f"{mean(sv(s, k, 'requests_per_s')):.0f}", pm(sv(s, k, "x_full_requests_per_s")), pct(mean(sv(s, k, 'depth')), 2 if test else 1), pct(mean(sv(s, k, 'depth_with_queued')), 2 if test else 1), f"{mean(sv(s, k, 'reads')):.2f}"])
            out += table([SIZES[s], "to the answer, ms", "x full", "until idle, ms", "x full", "back to back, requests/s", "x full", "layers run", "queued", "reads per request"], rows)
        if ("full + checks", "blocking") in data[sizes[0]]["side"][0]:
            out += ["What a check costs in each loop, ms: the full pass with a check after every layer, less the full pass with none, per added read (it reads once per layer, the full pass once; "
                    "time to the answer, within a run).", ""]
            cost = lambda s, loop: [(x[("full + checks", loop)]["mean_ms"] - x[("full", "blocking")]["mean_ms"]) / (x[("full + checks", loop)]["reads"] - 1) for x in data[s]["side"]]
            out += table([""] + [SIZES[s] for s in sizes], [[label[0].upper() + label[1:]] + [pm(cost(s, loop), 3) for s in sizes] for loop, label in LOOPS if ("full + checks", loop) in data[sizes[0]]["side"][0]])
        out += ["Side heads over the same rule with its heads in the stretch (within a run):", ""]
        rows = []
        for fam, label in SIDE:
            if (fam, "side heads") not in data[sizes[0]]["side"][0]: continue
            a = {s: [p / q for p, q in zip(sv(s, (fam, "pipelined"), "mean_ms"), sv(s, (fam, "side heads"), "mean_ms"))] for s in sizes}
            b = {s: [p / q for p, q in zip(sv(s, (fam, "side heads"), "requests_per_s"), sv(s, (fam, "blocking"), "requests_per_s"))] for s in sizes}
            c = {s: [p / q for p, q in zip(sv(s, (fam, "side heads"), "requests_per_s"), sv(s, (fam, "pipelined"), "requests_per_s"))] for s in sizes}
            rows += [[f"{label}: time to the answer, pipelined / side heads"] + [pm(a[s]) for s in sizes], [f"{label}: back to back, side heads / blocking"] + [pm(b[s]) for s in sizes],
                     [f"{label}: back to back, side heads / pipelined"] + [pm(c[s]) for s in sizes]]
            if (fam, "two graphs, one stream") in data[sizes[0]]["side"][0]:   # the control: what the second stream adds to the same two graphs
                rows += [[f"{label}: time to the answer, two graphs on one stream / side heads"]
                         + [pm([p / q for p, q in zip(sv(s, (fam, "two graphs, one stream"), "mean_ms"), sv(s, (fam, "side heads"), "mean_ms"))]) for s in sizes],
                         [f"{label}: time to the answer, pipelined / two graphs on one stream"]
                         + [pm([p / q for p, q in zip(sv(s, (fam, "pipelined"), "mean_ms"), sv(s, (fam, "two graphs, one stream"), "mean_ms"))]) for s in sizes]]
            if fam in ("learned", "sparse gate"):
                ratios[("time to the answer, pipelined / side heads", fam)], ratios[("back to back, side heads / blocking", fam)] = a, b
                name = "every-layer gate" if fam == "learned" else "few-check gate"
                primary += [f"{SIZES[s]}, the {name} with side heads: time to the answer {pm(a[s])} times shorter than pipelined with the heads in the stretch; "
                            f"back to back {pm(b[s])} of the blocking loop's requests per second" for s in sizes]
        out += table([""] + [SIZES[s] for s in sizes], rows)

    # ---- the plan's primary numbers
    for s in sizes:
        for K in (4, 8):
            if ("sparse gate", K, "threads") in data[s]["streams"][0]:
                ratios.setdefault(("streams over one stream", K), {})[s] = val(s, ("sparse gate", K, "threads"), "x_one_stream")
                primary.insert(0, f"{SIZES[s]}, the few-check gate at {K} streams over one stream: {pm(val(s, ('sparse gate', K, 'threads'), 'x_one_stream'))} "
                                  f"({mean(val(s, ('sparse gate', K, 'threads'), 'requests_per_s')):.0f} against {mean(val(s, ('sparse gate', 1, 'threads'), 'requests_per_s')):.0f} requests per second)")
    out += ["## The numbers the plan named as primary" + (", those that need no batch" if test else ""), ""] + [f"- {p}" for p in sorted(primary, key=lambda p: list(SIZES.values()).index(p.split(",")[0]))] + [""]

    # ---- checks
    out += ["## Checks before the clock, and in every timed pass", ""]
    rows = []
    for s in sizes:
        for i, r in enumerate(data[s]["runs"], 1):
            c, g = r["checks"], r["graphs"]
            at_once = c["workers_at_once_vs_worker_0"]
            timed = [row["differ_from_one_at_a_time"] for row in r["streams"]["rows"].values()]
            if r["side_heads"]: timed += [max(row["differ_from_one_at_a_time"], row["differ_from_one_at_a_time_back_to_back"]) for row in r["side_heads"]["rows"].values()]
            not_graphed = sum(row["stretches_not_graphed"] for row in r["side_heads"]["rows"].values()) if r["side_heads"] else 0
            side, side2 = c.get("side_loop_alone_vs_worker_0"), c.get("side_loop_on_two_streams_vs_worker_0")
            rows.append([f"{SIZES[s]}, run {i}", f"{c['worker_0_vs_eager']['max_abs_logit_diff_same_padded_row']:.1e}", str(c["worker_0_vs_eager"]["decisions_checked"]),
                         f"{c['other_workers_alone_vs_worker_0']['max_abs_logit_diff']:.1e}", f"{max(x['max_abs_logit_diff'] for x in at_once.values()):.1e}",
                         f"{side['max_abs_logit_diff']:.1e}" if side else "", f"{side2['max_abs_logit_diff']:.1e}" if side2 else "",
                         str(sum(x["traces_that_differ"] for x in [c["other_workers_alone_vs_worker_0"], *at_once.values()] + [x for x in (side, side2) if x])),
                         str(sum(len(x["decisions_that_differ"]) for x in [c["other_workers_alone_vs_worker_0"], *at_once.values()] + [x for x in (side, side2) if x])),
                         str(max(timed)), str(sum(g["per_worker"]) + sum(g["side_loop"] or [])), str(len(g["failed"]) + not_graphed), f"{g['gpu_memory_reserved_gb']:.1f}"]
                        + ([] if test else [f"{r['full_answer_matches_offline']:.4f}"]))   # a count of answers: not taken from a test run
    out += table(["", "one worker against the eager loop, same padded row: largest logit difference", "decisions checked (none differs, or the run stops)", "other workers alone against it",
                  "all workers at once against it", "side loop on one stream against it", "side loop on two streams against it", "traces with any difference in those four", "decisions that differ in those four",
                  "most answers or exit layers that differ from one request at a time, any timed row",
                  "CUDA graphs", "stretches not graphed", "GPU memory reserved after capture, GB"] + ([] if test else ["full pass's answers equal to the offline ones"]), rows)
    env = data[sizes[0]]["runs"][0]["environment"]
    out += [f"Machine: {env.get('gpu')}, {env.get('cpu')}, {env.get('cpus')} logical cores for the job ({env.get('cpu_threads_per_core')} threads per core); torch {env.get('torch')}.", ""]
    return "\n".join(out), ratios, data


def together():
    """Streams and side heads together -> text ("" if no run is there)."""
    data = {}
    for size in SIZES:
        runs = load(size, "exit_timing_parallel_together_r?.json")
        if not runs: continue
        assert all(r["split"] == "heldout" and not r["sample"] and r["together"] for r in runs), size
        assert len({(r["n"], tuple(r["together"]["workers"])) for r in runs}) == 1, f"{size}: the runs differ in requests or streams"
        data[size] = {"runs": runs, "rows": [together_rows(r) for r in runs]}
    if not data: return ""
    sizes = list(data)
    Ks = data[sizes[0]]["runs"][0]["together"]["workers"]
    assert all(d["runs"][0]["together"]["workers"] == Ks for d in data.values()), "the sizes were run with different streams"
    val = lambda s, k, f: [x[k][f] for x in data[s]["rows"]]
    here = lambda k: k in data[sizes[0]]["rows"][0]
    loops = (("blocking", "blocking"), ("pipelined", "pipelined"), ("side heads", "side heads"))
    wide = [""] + [f"{SIZES[s]}, K = {K}" for s in sizes for K in Ks]
    out = ["# Addition: streams and side heads together", "",
           "From `cluster/exit_timing_parallel_together_r?.json` (`smoke/exit_timing_parallel.py --together 1`, `hpc/parallel.sbatch together`). The plan for this part was posted on #58 after the "
           "results above and before any timing of it. Third machine, the new-task development requests (" + ", ".join(f"{data[s]['runs'][0]['n']} at {SIZES[s]}" for s in sizes) + "), "
           + ", ".join(f"{len(data[s]['runs'])} runs at {SIZES[s]}" for s in sizes) + ". K requests in flight, each in a worker thread of its own. `blocking` and `pipelined` have a stretch's exit heads "
           "in the stretch's own graph, on the request's one stream; `side heads` has them as a second graph on a second stream of the request's own, so K requests use 2K streams. "
           "Rates and ratios are formed as above; the ratios are the run files' own (`x_blocking_same_streams`, `x_pipelined_same_streams`, `x_full_same_streams`, `x_one_stream`), "
           "except in the table of the two gates, which divides the stored rates. The files keep a ratio and a time to three decimals and a rate to 0.1 request a second, so at two decimals the last "
           "digit of a mean of three can be off by one where it falls near a 5; the three tables of one loop over another are given to three decimals.", "",
           "## Together: requests per second, K requests in flight", ""]
    for s in sizes:
        rows = [["Full pass, no check"] + [f"{mean(val(s, ('full', K, 'blocking'), 'requests_per_s')):.0f}" for K in Ks]]
        rows += [[f"{label}, {name}"] + [f"{mean(val(s, (fam, K, loop), 'requests_per_s')):.0f}" for K in Ks] for fam, label in SIDE for loop, name in loops if here((fam, Ks[0], loop))]
        out += table([SIZES[s]] + [f"K = {K}" for K in Ks], rows)
    for title, loop, field in (("Together: the side loop over the same rule's blocking loop at the same K", "side heads", "x_blocking_same_streams"),
                               ("Together: the side loop over the same rule's pipelined loop at the same K", "side heads", "x_pipelined_same_streams"),
                               ("Together: the pipelined loop over the same rule's blocking loop at the same K", "pipelined", "x_blocking_same_streams")):
        out += [f"## {title}", "", "Requests per second, within a run, to three decimals.", ""]
        out += table(wide, [[label] + [pm(val(s, (fam, K, loop), field), 3) for s in sizes for K in Ks] for fam, label in SIDE if here((fam, Ks[0], loop))])
    out += ["## Together: each row over the full pass with no check at the same K", "", "Requests per second, within a run.", ""]
    out += table(wide, [[f"{label}, {name}"] + [f"{mean(val(s, (fam, K, loop), 'x_full_same_streams')):.2f}" for s in sizes for K in Ks] for fam, label in SIDE for loop, name in loops if here((fam, Ks[0], loop))])
    out += ["## Together: each row at K in flight over the full pass one at a time", "",
            "Requests per second over the full pass's with one request in flight, within a run: the row over the full pass at the same K, times the full pass at K over the full pass at 1, each as the run file stores it.", ""]
    one = lambda s, k: [x[k]["x_one_stream"] if k[0] == "full" else x[k]["x_full_same_streams"] * x[("full", k[1], "blocking")]["x_one_stream"] for x in data[s]["rows"]]
    out += table(wide, [["Full pass, no check"] + [pm(one(s, ("full", K, "blocking"))) for s in sizes for K in Ks]]
                 + [[f"{label}, {name}"] + [pm(one(s, (fam, K, loop))) for s in sizes for K in Ks] for fam, label in SIDE for loop, name in loops if here((fam, Ks[0], loop))])
    out += ["## Together: a request's own time, mean and 95th percentile, ms", "", "From when a worker takes the request to when its answer is on the host, over every request of every pass.", ""]
    for s in sizes:
        rows = [["Full pass, no check"] + [f"{mean(val(s, ('full', K, 'blocking'), 'ms_mean')):.2f} / {mean(val(s, ('full', K, 'blocking'), 'ms_p95')):.2f}" for K in Ks]]
        rows += [[f"{label}, {name}"] + [f"{mean(val(s, (fam, K, loop), 'ms_mean')):.2f} / {mean(val(s, (fam, K, loop), 'ms_p95')):.2f}" for K in Ks] for fam, label in SIDE for loop, name in loops if here((fam, Ks[0], loop))]
        out += table([SIZES[s]] + [f"K = {K}" for K in Ks], rows)
    out += ["## Together: layers run and reads", "",
            "The share of layers a request runs to its exit, and counting the stretch the pipelined loop and the side loop leave queued at the exit; reads of the GPU per request. The same at every K.", ""]
    rows = []
    for fam, label in SIDE:
        if not here((fam, Ks[0], "blocking")): continue
        for s in sizes: assert len({x[(fam, K, loop)]["depth"] for x in data[s]["rows"] for K in Ks for loop, _ in loops}) == 1, (s, fam)   # every loop and K exits where the rule says
        rows.append([label] + [c for s in sizes for c in (pct(mean(val(s, (fam, Ks[0], 'blocking'), 'depth')), 2), pct(mean(val(s, (fam, Ks[0], 'side heads'), 'depth_with_queued')), 2),
                                                              f"{mean(val(s, (fam, Ks[0], 'blocking'), 'reads')):.2f}")])
    out += table([""] + [f"{SIZES[s]}: {c}" for s in sizes for c in ("layers run", "with the queued stretch", "reads")], rows)

    if here(("learned", Ks[0], "blocking")) and here(("sparse gate", Ks[0], "blocking")):
        out += ["## Together: the two gates' blocking loops at the same K (an observation after the results, not in the addition)", "",
                "Requests per second of the every-layer gate's blocking loop over the few-check gate's, within a run. The every-layer gate is at its default setting and the few-check gate at the setting with "
                "no disagreement on the familiar examples, so this does not rank the two gates; it shows how the cost of a check after every layer changes with K.", ""]
        gates = lambda s, K: [x[("learned", K, "blocking")]["requests_per_s"] / x[("sparse gate", K, "blocking")]["requests_per_s"] for x in data[s]["rows"]]
        out += table(wide, [["Every-layer gate / few-check gate, both blocking"] + [pm(gates(s, K)) for s in sizes for K in Ks]])
    exits = [(fam, label) for fam, label in SIDE if fam != "full + checks" and here((fam, Ks[0], "side heads"))]
    if exits:
        out += ["## Together: the stretch left queued at an exit, beside the rates (an observation after the results, not in the addition)", "",
                "A request that exits in the pipelined loop or in the side loop has already queued its next stretch, and the GPU runs it for nothing. `layers` is the layers the blocking loop runs over "
                f"the layers run counting that stretch (the two columns of the table above). Beside it, the pipelined loop's and the side loop's requests per second over the blocking loop's, at K = {Ks[0]} "
                f"and at K = {Ks[-1]}, from the tables above. Three decimals.", ""]
        layers = lambda s, fam: mean(val(s, (fam, Ks[0], "blocking"), "depth")) / mean(val(s, (fam, Ks[0], "side heads"), "depth_with_queued"))
        cols = [("layers", None, None)] + [(f"{name}, K = {K}", loop, K) for loop, name in loops[1:] for K in (Ks[0], Ks[-1])]
        out += table([""] + [f"{SIZES[s]}: {c[0]}" for s in sizes for c in cols],
                     [[label] + [f"{layers(s, fam):.3f}" if loop is None else f"{mean(val(s, (fam, K, loop), 'x_blocking_same_streams')):.3f}" for s in sizes for _, loop, K in cols] for fam, label in exits])
    primary = []
    for s in sizes:
        for fam, name in (("learned", "every-layer gate"), ("sparse gate", "few-check gate")):
            for K in (4, 8):
                if K in Ks and here((fam, K, "side heads")):
                    primary.append(f"{SIZES[s]}, the {name} with the side loop at {K} in flight over its blocking loop at {K}: {pm(val(s, (fam, K, 'side heads'), 'x_blocking_same_streams'), 3)} "
                                   f"({mean(val(s, (fam, K, 'side heads'), 'requests_per_s')):.0f} against {mean(val(s, (fam, K, 'blocking'), 'requests_per_s')):.0f} requests per second)")
    out += ["## Together: the numbers the addition named as primary", ""] + [f"- {p}" for p in primary] + [""]

    out += ["## Together: checks before the clock, and in every timed pass", ""]
    rows = []
    for s in sizes:
        for i, r in enumerate(data[s]["runs"], 1):
            c, g = r["checks"], r["graphs"]
            parts = [c["other_workers_alone_vs_worker_0"], *c["workers_at_once_vs_worker_0"].values(), c["side_loops_alone_vs_worker_0"], *c["side_loops_at_once_vs_worker_0"].values()]
            rows.append([f"{SIZES[s]}, run {i}", f"{c['worker_0_vs_eager']['max_abs_logit_diff_same_padded_row']:.1e}", str(c["worker_0_vs_eager"]["decisions_checked"]),
                         f"{c['other_workers_alone_vs_worker_0']['max_abs_logit_diff']:.1e}", f"{max(x['max_abs_logit_diff'] for x in c['workers_at_once_vs_worker_0'].values()):.1e}",
                         f"{c['side_loops_alone_vs_worker_0']['max_abs_logit_diff']:.1e}", f"{max(x['max_abs_logit_diff'] for x in c['side_loops_at_once_vs_worker_0'].values()):.1e}",
                         str(sum(x["traces_that_differ"] for x in parts)), str(sum(x["traces"] for x in parts)), str(sum(len(x["decisions_that_differ"]) for x in parts)),
                         str(max(row["differ_from_one_at_a_time"] for row in r["together"]["rows"].values())),
                         str(sum(g["per_worker"]) + sum(a + b for a, b in g["per_worker_side_loop"])), str(len(g["failed"])), str(g["streams_that_run_at_once"]), f"{g['gpu_memory_reserved_gb']:.1f}"])
    out += table(["", "one worker against the eager loop, same padded row: largest logit difference", "decisions checked (none differs, or the run stops)", "other workers alone against it",
                  "all workers at once against it", "each worker's side loop alone against it", "K side loops at once against it", "traces with any difference in those four", "traces compared in those four",
                  "decisions that differ in those four", "most answers or exit layers that differ from one request at a time, any timed row",
                  "CUDA graphs", "graphs that failed to capture", "streams that run at once (with the default stream)", "GPU memory reserved after capture, GB"], rows)
    return "\n".join(out)


def compare(dev, test):
    """Each primary ratio that needs no batch, on the test requests beside the development requests -> text."""
    if not test: return ""
    names = {"learned": "every-layer gate", "sparse gate": "few-check gate"}
    show = lambda v: f"{mean(v):.3f} ({min(v):.3f} to {max(v):.3f})"
    rows = []
    for (what, which), by_size in dev.items():
        if (what, which) not in test: continue
        label = f"Few-check gate, {which} streams over one stream" if isinstance(which, int) else f"{names[which][0].upper() + names[which][1:]} with side heads: {what}"
        for s in by_size:
            if s not in test[(what, which)]: continue
            d, t = by_size[s], test[(what, which)][s]
            gap = max(min(t) - max(d), min(d) - max(t))               # above 0: the ranges are that far apart; below: they overlap by that much
            rows.append([f"{label}, {SIZES[s]}", show(d), show(t), "yes" if gap <= 0 else "no", f"{round(gap, 4) + 0.0:+.4f}", f"{round(mean(t) - mean(d), 4) + 0.0:+.4f}"])
    differ, close = sum(r[3] == "no" for r in rows), [r for r in rows if abs(float(r[4])) < CLOSE]
    far = max(rows, key=lambda r: abs(float(r[5])))
    return "\n".join([f"## The {TEST[1]} beside the development requests: the primary ratios that need no batch", "",
                      "The mean of the runs, and the lowest and highest run, to three decimals. The ranges overlap when neither set of runs lies wholly above the other; the plan's addition calls two ratios "
                      f"different only if they do not. `gap` is the distance between the two ranges (below zero: they overlap by that much). By that rule {differ} of the {len(rows)} differ. "
                      f"For {len(close)} of the {len(rows)} the gap is under {CLOSE} either way: "
                      + "; ".join(f"{r[0]} ({'different' if r[3] == 'no' else 'not different'})" for r in close) + ". Of those, a ratio of two rates cannot be settled, since the files keep a rate to 0.1 "
                      "request a second: " + "; ".join(r[0] for r in close if "back to back" in r[0]) + f". The largest difference of the means is {far[5]} ({far[0]}).", ""]
                     + table(["", "development", "test", "ranges overlap", "gap", "test less development"], rows))


def beside(dev, test):
    """The main stream and side-head numbers on the development requests and on the test requests, cell by cell -> text."""
    if not test: return ""
    sizes = [s for s in dev if s in test]
    Ks = dev[sizes[0]]["runs"][0]["streams"]["workers"]
    pair = lambda f, d: lambda a, b: f"{a:.{d}f} / {b:.{d}f}"
    cell = lambda s, k, f, part="streams": (mean([x[k][f] for x in dev[s][part]]), mean([x[k][f] for x in test[s][part]]))
    out = [f"## The {TEST[1]} beside the development requests: the main tables", "", "Each cell is development / test, the mean of the runs.", "",
           "Streams, requests per second, K requests at a time, one worker thread per stream:", ""]
    out += table([""] + [f"{SIZES[s]}, K = {K}" for s in sizes for K in Ks], [[label] + [pair(0, 0)(*cell(s, (fam, K, "threads"), "requests_per_s")) for s in sizes for K in Ks] for fam, label in RULES])
    out += ["Streams, K streams over one stream (the same rule):", ""]
    out += table([""] + [f"{SIZES[s]}, K = {K}" for s in sizes for K in Ks if K > 1], [[label] + [pair(0, 2)(*cell(s, (fam, K, "threads"), "x_one_stream")) for s in sizes for K in Ks if K > 1] for fam, label in RULES])
    out += ["Streams, each rule over the full pass at the same K:", ""]
    out += table([""] + [f"{SIZES[s]}, K = {K}" for s in sizes for K in Ks], [[label] + [pair(0, 2)(*cell(s, (fam, K, "threads"), "x_full_same_streams")) for s in sizes for K in Ks] for fam, label in RULES[1:]])
    out += ["Streams, a request's own mean time, ms:", ""]
    out += table([""] + [f"{SIZES[s]}, K = {K}" for s in sizes for K in Ks], [[label] + [pair(0, 1)(*cell(s, (fam, K, "threads"), "ms_mean")) for s in sizes for K in Ks] for fam, label in RULES])
    out += ["Side heads, one request at a time. `x full` is over the full pass with no check in the same run; `layers run` is the share of layers to the exit; `reads` counts every read of the GPU per request:", ""]
    for s in sizes:
        rows = [["Full pass, no check", pair(0, 2)(*cell(s, ("full", "blocking"), "mean_ms", "side")), "1.00 / 1.00", pair(0, 0)(*cell(s, ("full", "blocking"), "requests_per_s", "side")), "1.00 / 1.00", f"{pct(1, 2)} / {pct(1, 2)}", "1.00 / 1.00"]]
        for fam, label in SIDE:
            for loop, loop_label in LOOPS:
                k = (fam, loop)
                if k not in dev[s]["side"][0]: continue
                d, u = cell(s, k, "depth", "side")
                rows.append([f"{label}, {loop_label}", pair(0, 2)(*cell(s, k, "mean_ms", "side")), pair(0, 2)(*cell(s, k, "speedup_mean", "side")), pair(0, 0)(*cell(s, k, "requests_per_s", "side")),
                             pair(0, 2)(*cell(s, k, "x_full_requests_per_s", "side")), f"{pct(d, 2)} / {pct(u, 2)}", pair(0, 2)(*cell(s, k, "reads", "side"))])
        out += table([SIZES[s], "to the answer, ms", "x full", "back to back, requests/s", "x full", "layers run", "reads per request"], rows)
    cost = lambda data, s, loop: mean([(x[("full + checks", loop)]["mean_ms"] - x[("full", "blocking")]["mean_ms"]) / (x[("full + checks", loop)]["reads"] - 1) for x in data[s]["side"]])
    out += ["What a check costs in each loop, ms per added read (the full pass with a check after every layer, less the full pass with none):", ""]
    out += table([""] + [SIZES[s] for s in sizes], [[label[0].upper() + label[1:]] + [f"{cost(dev, s, loop):.3f} / {cost(test, s, loop):.3f}" for s in sizes] for loop, label in LOOPS])
    return "\n".join(out)


def tex():
    """The appendix table's rows: requests a second for the full pass and the sparse gate, K at a time on K streams, and
    in length-sorted batches of the same size with finished requests leaving. The mean of the runs."""
    P = lambda x: f"\\pilot{{{x:.0f}}}"
    runs = {s: [stream_rows(r) for r in load(s, "exit_timing_parallel_r?.json")] for s in SIZES}
    Ks = sorted({k[1] for k in runs["kev-0.8b"][0] if k[1]})
    out = []
    for K in Ks:
        cells = [P(mean([x[(fam, K, "threads")]["requests_per_s"] for x in runs[s]])) for s in SIZES for fam in ("full", "sparse gate")]
        out.append(f"    {K} & {'One stream' if K == 1 else 'Streams'} & " + " & ".join(cells) + " \\\\\n")
        batches = {s: batch_rows(load(s, "exit_timing_batched_r?.json" if K == 4 else f"exit_timing_batched_b{K}_r?.json"), K) for s in SIZES} if K > 1 else {}
        if batches and all(batches.values()):
            cells = [P(mean([x["requests_per_s"] for x in batches[s][key]])) for s in SIZES for key in (("full", "wait"), ("sparse gate", "drop"))]
            out.append("     & Batch & " + " & ".join(cells) + " \\\\\n")
        if K != Ks[-1]: out.append("    \\midrule\n")
    return "".join(out) + "    \\bottomrule\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="also write smoke/results/a100/parallel.md")
    args = ap.parse_args()
    text, dev, dev_data = build()
    more, test, test_data = build(test=True)
    text = "\n".join(x for x in (text, together(), more, beside(dev_data, test_data), compare(dev, test)) if x)
    print(text)
    if args.write:
        (RES / "parallel.md").write_text(text)
        (Path(__file__).resolve().parent / "tab_streams.tex").write_text(tex())
