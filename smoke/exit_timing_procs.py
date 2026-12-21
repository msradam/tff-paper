"""The exit loop in K processes on one GPU, timed. exit_timing_parallel.py runs K requests at a time as K threads of one
process, so they share the Python interpreter and one CUDA context. Here each request in flight has a process of its
own (torch.multiprocessing, spawn): K processes, each with its own interpreter, CUDA context, model, exit heads, rules,
buffers and CUDA graphs, loaded as exit_timing_parallel.py loads them for one worker. A process runs
exit_timing_torch.blocking() on its default stream, one request at a time. --procs 1,2,4,8 says which K are timed.

Without MPS the GPU runs one context at a time and switches between them in time slices: K processes share it in turn,
not side by side. With CUDA MPS (an nvidia-cuda-mps-control daemon, which hpc/parallel.sbatch procs starts) their work
goes through one server and can run at once, as the threads' streams do. The run records whether MPS was on: the
control pipe under CUDA_MPS_PIPE_DIRECTORY (default /tmp/nvidia-mps), and whether nvidia-smi lists the MPS server once
every process is up. --mps 1 stops the run if there is no control pipe, --mps 0 if there is one.

The processes start one after another, each after the one before it is ready, so their loads do not compete. The
processes are kept as long as the GPU has room: a new one starts only while the free memory the last one saw is above
1.1 times what process 0 took, plus 1 GB (fits). A K with more processes than fit is skipped, and the output says so.
Every process stays up to the end; one that is not in a configuration waits for its next command and queues no work.

Checks before the clock, in every process: the unrolled loop against the model's forward pass (the first 5 requests),
and its graphs against the eager loop on the same padded rows of its first --check-n requests (exit_timing_torch.
check_graphs): a different exit layer or answer stops the run. Then each process runs every rule on every request one at
a time; a decision (exit layer, answer) that differs from process 0's is counted. Then, per rule and K, one untimed
pass with K processes at once, which also warms them up; a decision that differs from process 0's one at a time is
counted. More than --allow-different of these together stops the run. Each timed pass is compared the same way, and the
row says how many differ.

A pass, as in exit_timing_parallel.py: every request once, in a seeded shuffled order, K processes taking the next
request off a shared counter (a multiprocessing.Value and its lock) as soon as the last one's answer is on the host.
They wait on a barrier with the main process and start together. Times are time.monotonic_ns(), one clock for every
process on a machine (CLOCK_MONOTONIC on Linux). A pass's wall time runs from the first party's release from the barrier
to the last answer; a request's time from the moment its process took it to its answer. --passes passes, the
configurations in a fresh random order each pass. A row gives requests per second (the median of the passes), that rate
over the same rule in one process and over the full pass in as many processes, a request's mean, median and 95th
percentile milliseconds, and how many requests each process took.

    EXIT_OUT=results/a100/kev-0.8b python exit_timing_procs.py --n 64 --sample --passes 2 --procs 1,2,4,8   # a small run first
    EXIT_OUT=results/a100/kev-0.8b python exit_timing_procs.py --seed 1 --mps 0 --out exit_timing_procs_r1.json
    python exit_timing_procs.py --self-test      # the scheduling and the tables with made-up work in real processes: no model, no GPU
"""
import argparse, gc, json, os, queue, subprocess, threading, time, traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.multiprocessing as mp

import exit_timing_torch as ett
from exit_timing_torch import g, OUT, MODEL

RULES = "full,threshold"                                         # the sparse gate is added when its file is there
WAIT = 900                                                       # seconds a barrier waits for every party before the run stops


def fits(free_gb, footprint_gb, margin_gb=1.0):
    """Whether one more process, taking what process 0 took, leaves room on the GPU."""
    return free_gb >= 1.1 * footprint_gb + margin_gb


def mps_state():
    """What the process can see of CUDA MPS: a control daemon listens on a pipe named `control` in its pipe directory."""
    env = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    pipe = Path(env or "/tmp/nvidia-mps")
    return {"pipe_directory": str(pipe), "pipe_directory_from_env": env is not None, "log_directory": os.environ.get("CUDA_MPS_LOG_DIRECTORY"),
            "control_pipe_exists": (pipe / "control").exists()}


def compute_apps():
    """nvidia-smi's processes on the GPU -> [(pid, name, memory)], None without nvidia-smi. Under MPS the server is one."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        return [[x.strip() for x in line.split(",")] for line in out.stdout.splitlines() if line.strip()] if out.returncode == 0 else None
    except Exception: return None


def aggregate(n, released, recs):
    """One pass from its parties' records. `released` is each party's time (ns) out of the barrier; `recs` per process a
    list of (request, start ns, end ns, exit layer, answer, host reads) -> (requests per second from the first release to
    the last answer, each request's milliseconds in request order, (exit layer, answer, host reads) per request,
    requests per process). Every request must be there once."""
    ms, out, seen = np.zeros(n), [None] * n, np.zeros(n, int)
    for rs in recs:
        for i, t0, t1, *o in rs: seen[i] += 1; ms[i] = (t1 - t0) / 1e6; out[i] = tuple(o)
    if (seen != 1).any(): raise SystemExit(f"a pass sent requests {np.flatnonzero(seen != 1)[:10].tolist()} {sorted(set(seen.tolist()))} times, not once")
    end = max(t1 for rs in recs for _, _, t1, *_ in rs)
    return n / ((end - min(released)) / 1e9), ms, out, [len(rs) for rs in recs]


# ---------------------------------------------------------------- one process

def setup(k, a, chosen):
    """Process k's model, heads, rules, requests and graphs, loaded as exit_timing_parallel.py loads them for one worker,
    and its checks before the clock -> SimpleNamespace(L, rules, Q, run(rule, q), info)."""
    import exit_timing_parallel as etp
    from kev.api import SystemOneRequest, to_record
    from kev.checkpoint import Checkpoint, LoadOptions, fused_available, is_hub_id
    from kev.model import rows_of
    t_start = time.time()
    if not torch.cuda.is_available(): raise SystemExit("CUDA graphs need a GPU")
    if not fused_available(): raise SystemExit("the graph loop needs Kev's fused kernels (flash-linear-attention 0.5.2)")
    device = torch.device("cuda")
    torch.cuda.init()
    free0 = torch.cuda.mem_get_info()[0]                         # after the context: what this process takes beyond it
    saved, tuned, inputs = ett.read_inputs()
    ck = Checkpoint(MODEL)
    tok, m = ck.load(str(device), LoadOptions(dtype=torch.bfloat16, fused=True, temperature=1.0))
    lm = m.lm
    L, on = len(lm.layers), next(lm.parameters()).device
    inputs |= {"layers": L, "model_revision": Path(ck.path).name if is_hub_id(MODEL) else None, "base": ck.meta.base, "base_revision": ck.meta.base_revision}
    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    attn = [i + 1 for i, kind in enumerate(lm.config.layer_types[:L]) if kind == "full_attention"]
    made = ett.make_rules(tuned, gate, L, attn)
    sparse = json.loads((OUT / "sparse_gate.json").read_text()) if a["sparse_gate"] and (OUT / "sparse_gate.json").exists() else None
    if sparse: made.append(ett.sparse_rule(sparse, L))
    rules = [r for r in made if r.family in set(a["rules"].split(",")) | {"full"} or (sparse and r.family == "sparse gate")]
    heads = ett.Heads(lm.norm, saved | {L - 1: m.head.state_dict()}, device)
    eager = ett.Eager(lm, heads)

    def encode(row):
        rec, _ = to_record(SystemOneRequest.model_validate(row))
        enc = m.encode(tok, rec)
        S, Sp, (r,) = rows_of(enc)
        return SimpleNamespace(ids=torch.tensor([S + r["ids"]], device=device), pos=torch.tensor([Sp + r["pos"]], device=device),
                               idx=torch.tensor([len(S) + r["decide"], *[len(S) + o for o in r["opts"]]], device=device), state=len(S), n=len(S) + len(r["ids"]))

    rows = ett.splits()[a["split"]]
    arg_off = g.load(a["split"])[0]
    if arg_off.shape != (len(rows), L): raise SystemExit(f"{OUT} has {arg_off.shape} saved answers for {a['split']}, the run needs {(len(rows), L)}")
    Q = [encode(rows[i]) for i in chosen]
    for i, q in zip(chosen, Q): q.where = f"{a['split']} {i}"
    keep = [j for j, q in enumerate(Q) if not ett.over_long(q.state, q.n)]
    Q = [Q[j] for j in keep]
    gap = max(ett.loop_gap(lm, q) for q in Q[:5])
    if gap > 1e-3: raise SystemExit(f"process {k}: the unrolled loop does not reproduce the model's forward pass ({gap:.2e})")
    segs = ett.Segments(lm, heads, etp.Pool(on), m.pad_id, max(len(q.idx) for q in Q) - 1)
    for q in Q: segs.prepare(q)
    segs.capture([s for r in rules for s in r.steps])
    failed = [{"graph": [str(x) for x in key], "why": why} for key, why in segs.failed.items()]
    if failed: raise SystemExit(f"process {k}: not every stretch was captured as a CUDA graph; the first: {failed[0]}")
    vs_eager, differ = ett.check_graphs(eager, segs, Q[:a["check_n"]], rules, L)
    if differ["padded"] or vs_eager["padded"] != vs_eager["padded"]: raise SystemExit(f"process {k}: the graph loop does not reproduce the eager loop on the same padded rows: {differ['padded'][:5]}")
    run = lambda rule, q: ett.blocking(segs, q, rule, L)
    alone = {r.name: [run(r, q) for q in Q] for r in rules}      # one request at a time: what process 0's become the reference of
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    info = {"L": L, "rules": [r.name for r in rules], "kept": keep, "where": [q.where for q in Q], "alone": alone, "sparse_gate": sparse and {x: sparse[x] for x in ("heads", "setting")},
            "free_gb": round(free / 2 ** 30, 2), "total_gb": round(total / 2 ** 30, 2), "footprint_gb": round((free0 - free) / 2 ** 30, 2), "setup_seconds": round(time.time() - t_start),
            "loop_vs_forward_max_rel_gap": gap, "graphs": sum(seg.graph is not None for B in segs.buckets.values() for seg in B.segs.values()), "buckets": sorted(segs.buckets),
            "vs_eager": {"requests": min(a["check_n"], len(Q)), "max_abs_logit_diff_same_padded_row": vs_eager["padded"], "max_abs_logit_diff_unpadded": vs_eager["unpadded"],
                         "decisions_that_differ_unpadded": len(differ["unpadded"])},
            "mps": mps_state(), "pid": os.getpid()}
    if k == 0:
        info |= {"inputs": inputs, "environment": ett.environment(device, m, True)}
    return SimpleNamespace(L=L, rules=rules, Q=Q, run=run, sync=torch.cuda.synchronize, info=info)


def made_up(a):
    """exit_timing_parallel.self_check's made-up answers, the same in every process: (L, rules, requests)."""
    rng = np.random.default_rng(0)
    L, n = 24, a["n"]
    settle, final = rng.integers(1, L, n), rng.integers(0, 3, n)
    late = np.arange(L)[None] >= settle[:, None]
    arg = np.where(late, final[:, None], rng.integers(0, 3, (n, L)))
    top = np.clip(0.45 + 0.4 * late + 0.2 * rng.standard_normal((n, L)), 0.34, 1).astype(np.float32)
    torch.manual_seed(0)
    gate = g.fit_gate(arg, top)
    rules = ett.make_rules({"threshold": {"setting": [0.7, 5]}, "fixed": {"setting": L // 2}}, gate, L, list(range(4, L + 1, 4)))
    rules = [r for r in rules if r.family in set(a["rules"].split(",")) | {"full"}]
    return L, rules, [SimpleNamespace(checks={l + 1: [float(top[q, l]), int(arg[q, l])] for l in range(L)}) for q in range(n)]


def setup_made_up(k, a, chosen):
    """setup() for the self-test: made-up checks in place of a model, a short sleep per stretch in place of the GPU.
    a["flip"] = k makes process k answer request 0 differently."""
    L, rules, Q = made_up(a)

    class Fake:
        def start(self, q): self.c, self.q = q.checks, q
        def advance(self, a_, b, heads):
            time.sleep(1e-4)
            return torch.tensor([[t, (ans + 1) % 3 if k == a.get("flip") and self.q is Q[0] else ans] for t, ans in (self.c[l] for l in heads)])
    run = lambda rule, q: ett.blocking(Fake(), q, rule, L)
    info = {"L": L, "rules": [r.name for r in rules], "kept": list(range(len(Q))), "where": [f"made up {i}" for i in range(len(Q))],
            "alone": {r.name: [run(r, q) for q in Q] for r in rules}, "free_gb": 1e9, "total_gb": 1e9, "footprint_gb": 0.0, "setup_seconds": 0,
            "mps": mps_state(), "pid": os.getpid()}
    return SimpleNamespace(L=L, rules=rules, Q=Q, run=run, sync=lambda: None, info=info)


def child(k, a, chosen, cmds, res, barriers, counter, order):
    """Process k: set up, say so, then run what the main process asks: ("run", rule name, K, n) is one pass with K
    processes over the first n entries of `order`, ("stop",) ends it."""
    try:
        S = (setup_made_up if a["self_test"] else setup)(k, a, chosen)
        res.put(("ready", k, S.info))
        by = {r.name: r for r in S.rules}
        while True:
            msg = cmds.get()
            if msg[0] == "stop": return
            _, name, K, n = msg
            rule, recs = by[name], []
            S.sync(); gc.collect(); gc.disable()
            try:
                barriers[K].wait(WAIT)
                released = time.monotonic_ns()
                while True:
                    with counter.get_lock():                     # the next request: no two processes get the same one
                        i = counter.value; counter.value = i + 1
                    if i >= n: break
                    q = order[i]
                    t0 = time.monotonic_ns(); o = S.run(rule, S.Q[q]); recs.append((q, t0, time.monotonic_ns(), *o))
            finally:
                gc.enable()
            res.put(("done", k, released, recs))
    except BaseException as e:
        res.put(("error", k, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))


# ---------------------------------------------------------------- the main process

class Pool:
    """The K processes and what they share: a command queue each, one queue for their answers, a barrier per K (with the
    main process as one more party), the request counter and the order of a pass."""

    def __init__(self, a, chosen, ks, n_max):
        self.ctx = mp.get_context("spawn")
        self.a, self.chosen, self.procs, self.cmds, self.infos = a, chosen, [], [], []
        self.res = self.ctx.Queue()
        self.barriers = {K: self.ctx.Barrier(K + 1) for K in ks}
        self.counter, self.order = self.ctx.Value("i", 0), self.ctx.Array("i", n_max, lock=False)

    def receive(self, want):
        """`want` answers from the processes; a process's error or death stops the run."""
        got = []
        while len(got) < want:
            try: msg = self.res.get(timeout=5)
            except queue.Empty:
                dead = [k for k, p in enumerate(self.procs) if not p.is_alive()]
                if dead: raise SystemExit(f"process {dead[0]} ended with exit code {self.procs[dead[0]].exitcode}")
                continue
            if msg[0] == "error": raise SystemExit(f"process {msg[1]} stopped:\n{msg[2]}")
            got.append(msg)
        return sorted(got, key=lambda x: x[1])

    def start(self):
        """One more process, once the last is ready -> its info."""
        k, cmd = len(self.procs), self.ctx.Queue()
        p = self.ctx.Process(target=child, args=(k, self.a, self.chosen, cmd, self.res, self.barriers, self.counter, self.order))
        p.start(); self.procs.append(p); self.cmds.append(cmd)
        self.infos.append(self.receive(1)[0][2])
        return self.infos[-1]

    def run(self, name, K, perm):
        """One pass of rule `name` with processes 0..K-1 over the requests in the order `perm` -> aggregate()."""
        n = len(perm)
        self.order[:n] = [int(i) for i in perm]
        self.counter.value = 0
        for c in self.cmds[:K]: c.put(("run", name, K, n))
        try: self.barriers[K].wait(WAIT)
        except threading.BrokenBarrierError:
            self.receive(K)                                      # a process's error says why
            raise SystemExit(f"the processes did not reach the barrier within {WAIT}s")
        released = time.monotonic_ns()
        got = self.receive(K)
        return aggregate(n, [released] + [m[2] for m in got], [m[3] for m in got])

    def stop(self):
        for c in self.cmds: c.put(("stop",))
        for p in self.procs:
            p.join(30)
            if p.is_alive(): p.terminate()


def summary(rate, ms, outs, served, alone, full_ans, L):
    """A row from its passes: `ms` is [passes, requests], `outs` each pass's (exit layer, answer, host reads) per request."""
    o = np.array(outs[0])
    return {"requests_per_s": round(float(np.median(rate)), 1), "requests_per_s_passes": [round(x, 1) for x in rate],
            "ms_mean": round(float(ms.mean()), 3), "ms_p50": round(float(np.median(ms)), 3), "ms_p95": round(float(np.percentile(ms, 95)), 3),
            "depth": round(float((o[:, 0] / L).mean()), 4), "reads": round(float(o[:, 2].mean()), 2), "agree_vs_full": round(float((o[:, 1] == full_ans).mean()), 4),
            "differ_from_one_at_a_time": max(sum(tuple(x[:2]) != tuple(y[:2]) for x, y in zip(out, alone)) for out in outs),
            "requests_per_process": [int(np.median(c)) for c in np.array(served).T]}


def differ(got, ref, where, name, K=None):
    """The requests whose (exit layer, answer) differ between two lists of (exit layer, answer, host reads)."""
    return [{"request": where[i], "rule": name, "processes": K, "got": list(x[:2]), "reference": list(y[:2])} for i, (x, y) in enumerate(zip(got, ref)) if tuple(x[:2]) != tuple(y[:2])]


def timed(a, chosen, ks, log=print):
    """Start the processes, check them, time every rule at every K that fits -> the report's parts (and the per-request
    arrays for the .npz)."""
    P = Pool(a, chosen, ks, len(chosen))
    try:
        t_start = time.time()
        info0 = P.start()
        log(f"process 0 ready in {info0['setup_seconds']}s: {info0['footprint_gb']} GB on the GPU, {info0['free_gb']} of {info0['total_gb']} GB free", flush=True)
        while len(P.procs) < max(ks) and fits(P.infos[-1]["free_gb"], info0["footprint_gb"]):
            info = P.start()
            log(f"process {len(P.procs) - 1} ready in {info['setup_seconds']}s: {info['footprint_gb']} GB, {info['free_gb']} GB free", flush=True)
        up = len(P.procs)
        run_ks = [K for K in ks if K <= up]
        skipped = {str(K): f"{K} processes do not fit: {up} started, the last saw {P.infos[-1]['free_gb']} GB free, process 0 took {info0['footprint_gb']} GB" for K in ks if K > up}
        for why in skipped.values(): log(f"SKIPPED: {why}", flush=True)
        apps = None if a["self_test"] else compute_apps()
        names, L, n, where = info0["rules"], info0["L"], len(info0["kept"]), info0["where"]
        for k, info in enumerate(P.infos[1:], 1):
            if info["rules"] != names or info["kept"] != info0["kept"]: raise SystemExit(f"process {k} has other rules or requests than process 0: {info['rules']} {len(info['kept'])}")

        # ---- checks before the clock: every process alone against process 0, then each K at once against process 0 alone
        alone = info0["alone"]
        checks = {"vs_eager": [info.get("vs_eager") for info in P.infos],
                  "other_processes_alone_vs_process_0": [d for k, info in enumerate(P.infos[1:], 1) for r in names for d in differ(info["alone"][r], alone[r], where, r, f"process {k}")],
                  "at_once_vs_process_0_alone": {}}
        rng = np.random.default_rng(a["seed"])
        for K in run_ks:
            for r in names:
                _, _, out, _ = P.run(r, K, rng.permutation(n))
                checks["at_once_vs_process_0_alone"][f"{r} | {K} processes"] = differ(out, alone[r], where, r, K)
        wrong = checks["other_processes_alone_vs_process_0"] + [d for x in checks["at_once_vs_process_0_alone"].values() for d in x]
        log(f"checks: {len(checks['other_processes_alone_vs_process_0'])} decisions of the other processes alone and "
            f"{len(wrong) - len(checks['other_processes_alone_vs_process_0'])} of the processes at once differ from process 0 alone; {time.time() - t_start:.0f}s since the start", flush=True)
        if len(wrong) > a["allow_different"]: raise SystemExit(f"{len(wrong)} decisions differ from process 0 alone, more than --allow-different {a['allow_different']}: {wrong[:5]}")

        # ---- back to back
        cfgs = [(r, K) for r in names for K in run_ks]
        rate, ms, outs, served = ({c: [] for c in cfgs} for _ in range(4))
        t_start = time.time()
        for p in range(a["passes"]):
            order = rng.permutation(n)
            for j in rng.permutation(len(cfgs)):
                c = cfgs[j]
                x, t, o, s = P.run(*c, order)
                rate[c].append(x); ms[c].append(t); outs[c].append(o); served[c].append(s)
            log(f"processes, pass {p + 1}/{a['passes']} {time.time() - t_start:.0f}s", flush=True)
        seconds = round(time.time() - t_start)
    finally:
        P.stop()
    full = names[0]                                              # make_rules puts the full pass first
    full_ans = np.array([x[1] for x in alone[full]])
    rows, per_q = {}, {}
    for r, K in cfgs:
        name = f"{r} | {K} processes"
        rows[name] = summary(rate[(r, K)], np.array(ms[(r, K)]), outs[(r, K)], served[(r, K)], alone[r], full_ans, L)
        per_q |= {f"procs/{r}/{K}/ms": np.array(ms[(r, K)]), f"procs/{r}/{K}/exit": np.array(outs[(r, K)][0])[:, 0]}
    for r, K in cfgs:
        x = rows[f"{r} | {K} processes"]
        x |= {"x_one_process": round(x["requests_per_s"] / rows[f"{r} | 1 processes"]["requests_per_s"], 3),
              "x_full_same_processes": round(x["requests_per_s"] / rows[f"{full} | {K} processes"]["requests_per_s"], 3)}
    procs = {"requested": ks, "started": up, "timed": run_ks, "skipped": skipped, "compute_apps": apps,
             "per_process": [{x: info.get(x) for x in ("pid", "setup_seconds", "footprint_gb", "free_gb", "graphs", "loop_vs_forward_max_rel_gap", "mps")} for info in P.infos]}
    return SimpleNamespace(info0=info0, names=names, L=L, n=n, cfgs=cfgs, rows=rows, per_q=per_q, checks=checks, procs=procs, seconds=seconds, full_ans=full_ans)


def self_check():
    """aggregate() and fits() alone, then the whole schedule in real processes on made-up work: each pass sends every
    request once, the decisions are those of one request at a time, the ratios are where they should be, and a process
    that decides differently stops the run."""
    recs = [[(0, 10, 2_000_010, 24, 1, 1), (2, 5, 1_000_005, 12, 0, 3)], [(1, 7, 3_000_007, 24, 2, 1)]]
    rate, ms, out, served = aggregate(3, [5, 6], recs)
    assert abs(rate - 3 / (3_000_002 / 1e9)) < 1e-6 and ms.tolist() == [2, 3, 1] and out[2] == (12, 0, 3) and served == [2, 1]
    for bad in ([recs[0], recs[0]], [recs[0][:1], recs[1]]):     # a request twice, a request missing
        try: aggregate(3, [0], bad); raise AssertionError("aggregate() let a pass through that did not send every request once")
        except SystemExit: pass
    assert fits(10, 2) and not fits(3, 2) and not fits(0.5, 0)
    a = {"self_test": True, "n": 60, "rules": "full,threshold,fixed", "seed": 0, "passes": 2, "allow_different": 0}
    L, rules, Q = made_up(a)
    got = timed(a, list(range(60)), [1, 2, 3], log=lambda *x, **kw: None)
    assert got.procs["started"] == 3 and got.procs["timed"] == [1, 2, 3] and got.names == [r.name for r in rules]
    for r in rules:
        want = [ett.blocking(ett.Recorded(q.checks), None, r, L) for q in Q]
        assert got.info0["alone"][r.name] == want, r.name
        for K in (1, 2, 3):
            x = got.rows[f"{r.name} | {K} processes"]
            assert x["differ_from_one_at_a_time"] == 0 and x["requests_per_s"] > 0 and len(x["requests_per_s_passes"]) == 2 and sum(x["requests_per_process"]) <= 60, (r.name, K)
            assert len(x["requests_per_process"]) == K, (r.name, K, x["requests_per_process"])
            assert x["x_one_process"] == 1 if K == 1 else x["x_one_process"] > 0
            assert x["x_full_same_processes"] == 1 if r.family == "full" else x["x_full_same_processes"] > 0
    assert not got.checks["other_processes_alone_vs_process_0"] and not any(got.checks["at_once_vs_process_0_alone"].values())
    try: timed(a | {"flip": 1}, list(range(60)), [1, 2], log=lambda *x, **kw: None); raise AssertionError("a process that decides differently was let through")
    except SystemExit as e: assert "differ from process 0" in str(e), e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", default="1,2,4,8", help="comma-separated numbers of processes; 1 is always timed, a number whose processes do not fit the GPU is skipped")
    ap.add_argument("--passes", type=int, default=5, help="back-to-back passes per configuration")
    ap.add_argument("--rules", default=RULES, help="comma-separated rule families of exit_timing_torch.py; 'full' is always timed")
    ap.add_argument("--sparse-gate", type=int, default=1, help="1 = also the gate over the few heads in EXIT_OUT/sparse_gate.json, if the file is there")
    ap.add_argument("--split", default="heldout", choices=("heldout", "familiar"))
    ap.add_argument("--n", type=int, default=0, help="requests of the split (0 = all)")
    ap.add_argument("--sample", action="store_true", help="a seeded random sample of --n requests, not the first n")
    ap.add_argument("--seed", type=int, default=0, help="the sample, each pass's order of requests and of configurations")
    ap.add_argument("--check-n", type=int, default=16, help="requests each process runs against the eager loop before the clock")
    ap.add_argument("--allow-different", type=int, default=0, help="decisions that may differ from process 0 alone before the run stops")
    ap.add_argument("--mps", type=int, default=-1, help="1 = stop unless an MPS control pipe is there, 0 = stop if one is, -1 = record it only")
    ap.add_argument("--self-test", action="store_true", help="run the schedule on made-up work in real processes and stop: no model, no GPU")
    ap.add_argument("--out", default="exit_timing_procs.json", help="file name under EXIT_OUT; every pass's times go next to it as .npz")
    args = ap.parse_args()
    if args.self_test: self_check(); print("self-test passed"); return
    ks = sorted({1, *(int(x) for x in args.procs.split(","))})
    mps = mps_state()
    print(f"MPS: {'a control pipe at ' + mps['pipe_directory'] if mps['control_pipe_exists'] else 'no control pipe at ' + mps['pipe_directory']}", flush=True)
    if args.mps == 1 and not mps["control_pipe_exists"]: raise SystemExit(f"--mps 1: no MPS control daemon listens at {mps['pipe_directory']}")
    if args.mps == 0 and mps["control_pipe_exists"]: raise SystemExit(f"--mps 0: an MPS control daemon listens at {mps['pipe_directory']}")
    ett.read_inputs()                                            # stops here, before any process starts, if an input is missing
    rows = ett.splits()[args.split]
    arg_off = g.load(args.split)[0]
    n_all = min(args.n, len(rows)) if args.n else len(rows)
    rng = np.random.default_rng(args.seed)
    chosen = np.sort(rng.choice(len(rows), n_all, replace=False)) if args.sample and args.n else np.arange(n_all)
    a = {"self_test": False, "rules": args.rules, "sparse_gate": args.sparse_gate, "split": args.split, "check_n": args.check_n, "seed": args.seed,
         "passes": args.passes, "allow_different": args.allow_different}
    t = timed(a, chosen.tolist(), ks)
    i0 = t.info0
    kept = chosen[i0["kept"]]
    if len(kept) < len(chosen): print(f"DROPPED, too long for Kev's graphed passes: {sorted(set(chosen.tolist()) - set(kept.tolist()))}", flush=True)
    mps_on = mps["control_pipe_exists"]
    server = None if t.procs["compute_apps"] is None else any("mps-server" in x[1] for x in t.procs["compute_apps"] if len(x) > 1)
    env = i0["environment"]
    report = {"backend": f"torch bf16 ({env.get('gpu')}), fused Triton kernels, heads fp32 on the GPU, CUDA graphs, batch 1, one process per request in flight"
                         f"{', CUDA MPS' if mps_on else ', no MPS'}",
              "inputs": i0["inputs"], "environment": env, "mps": mps | {"on": mps_on, "requested": args.mps, "server_in_nvidia_smi": server},
              "seed": args.seed, "sample": bool(args.sample), "split": args.split, "n": t.n, "questions": kept.tolist(),
              "full_answer_matches_offline": float((t.full_ans == arg_off[kept, -1]).mean()), "loop_vs_forward_max_rel_gap": i0["loop_vs_forward_max_rel_gap"],
              "graphs": {"buckets": i0["buckets"], "per_process": i0["graphs"]}, "checks": t.checks, "sparse_gate": i0["sparse_gate"], "processes": t.procs,
              "procs": {"processes": t.procs["timed"], "passes": args.passes, "order": "requests and configurations shuffled per pass",
                        "clock": "time.monotonic_ns in every process; a pass from the first release from the barrier to the last answer", "seconds": t.seconds, "rows": t.rows}}
    print(f"\n== processes{' under MPS' if mps_on else ''}: {args.split} (n = {t.n}), back to back, requests per second (the median of {args.passes} passes); {t.seconds}s")
    print(f"  {'config':52s} {'req/s':>8s} {'x 1 proc':>9s} {'x full':>7s} {'ms mean':>8s} {'ms p50':>8s} {'ms p95':>8s} {'depth':>6s} {'agree':>6s} {'differ':>6s}")
    for r, K in t.cfgs:
        name = f"{r} | {K} processes"
        x = t.rows[name]
        print(f"  {name:52s} {x['requests_per_s']:8.1f} {x['x_one_process']:9.2f} {x['x_full_same_processes']:7.2f} {x['ms_mean']:8.3f} {x['ms_p50']:8.3f} {x['ms_p95']:8.3f} "
              f"{x['depth']:6.3f} {x['agree_vs_full']:6.3f} {x['differ_from_one_at_a_time']:6d}", flush=True)
    (OUT / args.out).write_text(json.dumps(report, indent=1))
    np.savez(OUT / Path(args.out).with_suffix(".npz").name, questions=kept, **t.per_q)
    print(f"wrote {OUT / args.out}")


if __name__ == "__main__":
    main()
