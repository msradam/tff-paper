"""Two ways to run the exit loop in parallel on one GPU, timed (#58). exit_timing_torch.py runs one request at a time
on one CUDA stream: a stretch of layers, its exit heads, a host read, the next stretch. This script keeps that loop,
its exit heads, its rules and their settings, and runs things side by side:

  streams      K requests at a time (--streams 1,2,4,8). K worker threads, each with a CUDA stream, a set of buffers and
               a set of graphs of its own (one exit_timing_torch.Segments per worker). A worker takes the next request
               off a shared counter and runs it through exit_timing_torch.blocking() on its stream. Each request is
               padded to its own length bucket and stops at its own layer: no request waits for another's exit and none
               is padded to another's length, the two costs of exits in a batch (exit_timing_batched.py). What the
               requests share is the GPU, and the Python interpreter between two GPU calls.
  side heads   one request at a time, with each stretch as two graphs (class SideHeads): its layers on the request's
               stream, its exit heads on a second stream. The loop queues the next stretch's layers before it reads a
               check, as exit_timing_torch.pipelined() does, so a stretch's heads run beside the next stretch's layers
               and not between the two. A fired exit leaves one stretch of layers queued, as in the pipelined loop.

Graphs that replay at the same time share nothing they write. Each worker, and each of the side loop's two kinds of
graph, has its own memory pool and its own capture stream (class Pool): PyTorch lets graphs share a pool only if they
never replay at once, and it keeps cuBLAS's workspace per stream. The weights and the exit heads are read only.

Checks before the clock, on every request and rule:
- worker 0's graphs against the eager loop on the same padded row, as exit_timing_torch.check_graphs does it: a
  different exit layer or answer stops the run;
- every other worker's graphs, and the side loop's, against worker 0's, run alone: the logits should be equal to the
  last bit (the same kernels on the same shapes). The side loop is checked twice: its two graphs per stretch on one
  stream, and as it is timed, on two streams, with every stretch of a rule queued before anything is read
  (launched_trace), which is the most its heads can overlap the layers after them;
- all the workers at once against worker 0 alone: the same, so a buffer shared by mistake would show here.
A decision (exit layer or answer) that differs in the last two stops the run unless --allow-different permits it. Each
timed pass is also compared, request by request, with the rule run one request at a time.

Streams are timed back to back, as exit_timing_torch.py --throughput: a pass sends every request once, in a shuffled
order, a worker starting its next request as soon as its last answer is on the host. --passes passes per
configuration, the configurations in a fresh random order each pass. A row gives requests per second (the median of
the passes), that rate over the same rule on one stream and over the full pass on as many streams, and a request's
time from the moment a worker takes it to its answer. "main thread" rows are the same loop with no worker thread, on
the default stream, which is what --throughput measures.

With K worker threads the requests share the host as well as the GPU: the Python interpreter, the CUDA driver's
locks, the cores. Two more kinds of row say whether the host threads limit a rate. "one thread" rows drive the same
K streams from the calling thread alone (one_thread_pass): it queues a stretch per request, polls the checks' CUDA
events, and for each finished check decides and queues that request's next stretch or the stream's next request; a
row also gives the share of its sweeps that found no check ready. That driver reads a check through a copy to pinned
memory and a CUDA event, where a worker's blocking loop reads it with .tolist(). So "event read" rows are the worker
threads with the one-thread driver's read (blocking_event): they differ from the "one thread" rows by the number of
host threads alone, and from the plain rows by the read alone.

A pass's last K - 1 requests run with fewer than K in flight, under 1% of a pass of several hundred requests.

The side loop is timed as exit_timing_torch.py times a rule: one request at a time with an idle GPU before it, --reps
repetitions, the time to the answer and the time until the GPU is idle, beside the same rule with its heads in the
stretch's own graph (blocking and pipelined); then back to back. Its speedups are over the full pass as one CUDA
graph with no check, in the same run. "two graphs, one stream" rows are the control: the
side loop's two graphs per stretch, replayed one after the other on the request's stream by the pipelined loop, so the
side loop differs from them by the second stream alone.

--together 1 times the two at once, and nothing else: every worker gets the side loop's two graphs per stretch and a
second stream of its own, so K requests in flight use 2K streams. The rows are the side rules at each K three ways,
each in K worker threads: the blocking loop and the pipelined loop (the heads in the stretch's own graph, one stream
per request) and the side loop; the full pass at each K is their base. A worker's layer graphs for the side loop go in
the memory pool of its other graphs, which it never replays beside them; its head graphs get a pool of their own. The
checks before the clock add every worker's side loop alone, on that worker's stream, and all of them at once, against
worker 0 alone.

--merged-head 1 runs the exit head as exit_timing_torch.py --merged-head does (Heads.merge: fewer kernels, the softmax and
the max on the host), in the stream rows only: it needs --side 0 and no --together, because the side loop's head graphs
compute the plain head. The merged head writes its normed rows to a scratch buffer (Heads.X) that its graphs capture,
so every worker gets a copy of the heads with a scratch buffer of its own (own_scratch); the weights stay shared, read
only. A check is then the question's option logits, so each worker's pinned buffers are as wide as Heads.ROWS - 1. The
checks before the clock are the same, against an eager loop with the merged head.

--split-file NAME=path.jsonl times another scored split in place of --split, as exit_timing_torch.py does: for a test
split after the freeze. hpc/parallel.sbatch split passes hpc/freeze_guard.sh before it reads one.

    EXIT_OUT=results/a100/kev-0.8b python exit_timing_parallel.py --n 64 --sample --passes 2 --streams 1,2,4   # a small run first
    EXIT_OUT=results/a100/kev-0.8b python exit_timing_parallel.py --seed 1 --out exit_timing_parallel_r1.json
    EXIT_OUT=results/a100/kev-0.8b python exit_timing_parallel.py --merged-head 1 --side 0 --seed 1 --out exit_timing_parallel_merged_r1.json
    python exit_timing_parallel.py --self-test      # the two drivers on made-up answers: no model, no GPU
"""
import argparse, contextlib, copy, gc, itertools, json, re, sys, threading, time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import exit_timing_torch as ett
from exit_timing_torch import g, OUT, MODEL

RULES = "full,fixed,threshold"                                   # the stream rows; the sparse gate is added when its file is there
SIDE_RULES = "full + checks,threshold,learned"                    # the side rows; the same

sync = lambda: None                                               # torch.cuda.synchronize once a GPU is in use (main)


class Pool:
    """What exit_timing_torch.Segments needs of kev.cuda_graphs.CudaGraphs, and none of its serving buffers: the pending
    and captured graphs, and Kev's capture procedure as it is (capture_pending: a warm-up pass, then the capture, on a
    side stream), with a memory pool and a capture stream of its own."""

    def __init__(self, device):
        from kev.cuda_graphs import CudaGraphs
        self.kev, self.device = CudaGraphs, device
        self.pool, self.stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
        self.graphs, self.pending, self.eager_runs, self.failed, self.captures = OrderedDict(), {}, {}, {}, 0

    def capture_pending(self, limit=None): return self.kev.capture_pending(self, limit)

    def stats(self): return self.kev.stats(self)


def own_scratch(heads):
    """The heads for one worker. The plain head writes nothing outside a stretch's own buffers, so it is shared as it is.
    The merged head writes its normed rows to Heads.X, which every graph that holds it captures: a copy of the heads with
    an X of its own, the weights (W, M) shared and read only."""
    if not heads.merged: return heads
    mine = copy.copy(heads)
    mine.X = torch.ones_like(heads.X)                            # its last column stays 1, as Heads.merge sets it
    return mine


class Worker:
    """One of the K requests in flight: a stream, and the exit loop's buffers and graphs for it alone. With --together,
    `side` is the side loop for it alone as well: its two graphs per stretch and a second stream."""

    def __init__(self, lm, heads, pad_id, options, device, L):
        self.stream = torch.cuda.Stream()
        heads = own_scratch(heads)                               # the merged head's scratch rows, which its graphs write, are the worker's own
        self.segs = ett.Segments(lm, heads, Pool(device), pad_id, options)
        self.checks = ett.Checks(device, L, ett.Heads.ROWS - 1 if heads.merged else 2)   # pinned memory and events, for the event read and the pipelined loop
        self.side = None


class SideHeads(ett.Segments):
    """Segments with every stretch as two graphs. `run` holds the layers; after each layer that has a head it copies the
    rows the head reads (the <decide> position, then each option's closing token) into the stretch's own buffer. `head`
    holds the stretch's exit heads, computed from that buffer as Heads.plain computes them from the hidden state. The
    two are captured in different pools, so `head` can replay on the side stream while the next stretch's `run` replays
    on the request's stream and overwrites the hidden state."""

    def __init__(self, lm, heads, graphs, head_graphs, pad_id, options, checks):
        super().__init__(lm, heads, graphs, pad_id, options)
        self.H, self.checks = head_graphs, checks
        self.side, self.done = torch.cuda.Stream(), torch.cuda.Event()

    def body(self, B, a, b, heads, seg):
        def run(row=None):
            if a == 0:
                h, _, rot = ett.embedded(self.lm, B.ids, B.pos)
                for buf, new in zip(B.rot, rot): buf.copy_(new)
            else: h = B.h
            i = 0
            for l in range(a + 1, b + 1):
                h = self.layers[l - 1](h, **B.kws[l - 1])
                if l in heads: seg.x[i].copy_(h[0, B.idx]); i += 1
            if b < len(self.layers): B.h.copy_(h)
        return run

    def head_body(self, B, heads, seg):
        def run(row=None):
            for i, l in enumerate(heads):
                x = self.heads.norm(seg.x[i]).float()
                qw, qb, kw, kb = self.heads.W[l]
                z = ((x[1:] @ kw.T + kb) @ (x[0] @ qw.T + qb)) * self.heads.scale + B.mask
                seg.z[i].copy_(z); seg.check[i].copy_(self.heads.check(z)[0])
        return run

    @torch.inference_mode()
    def capture(self, steps):
        """Two graphs per stretch in `steps` and bucket, the layers first: their warm-up pass fills the rows the heads read."""
        width, dtype = self.lm.config.hidden_size, next(self.lm.parameters()).dtype
        for Lb, B in self.buckets.items():
            for a, b, heads in dict.fromkeys(steps):
                if (a, b, heads) in B.segs: continue
                new = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=B.h.device)
                seg = B.segs[(a, b, heads)] = SimpleNamespace(check=new(len(heads), 2), z=new(len(heads), self.options),
                                                              x=new(len(heads), 1 + self.options, width, dtype=dtype), graph=None, head_graph=None)
                seg.run, seg.head = self.body(B, a, b, heads, seg), self.head_body(B, heads, seg)
                for G, part, kept in ((self.G, "run", "graph"), (self.H, "head", "head_graph")):
                    key = (f"exit {part}", Lb, a, b, heads)
                    G.pending[key], G.eager_runs[key] = (getattr(seg, part), B.row), 1
                    G.capture_pending()
                    if key in G.graphs:
                        graph = G.graphs.pop(key)[0]
                        setattr(seg, kept, graph); setattr(seg, part, graph.replay)
                    else: self.failed[key] = G.failed.pop(key)[0]

    def not_graphed(self, rule):
        return sum(seg.graph is None or seg.head_graph is None for B in self.buckets.values() for seg in (B.segs[step] for step in rule.steps))

    def advance(self, a, b, heads):
        """A stretch with its heads right after its layers, on one stream: for the checks before the clock, and for the
        "two graphs, one stream" rows, which say what the split into two graphs costs without the second stream."""
        seg = self.B.segs[(a, b, heads)]
        seg.run(); seg.head(); self.z = seg.z
        return seg.check

    def start(self, q):
        super().start(q)
        self.home = torch.cuda.current_stream()                  # the request's stream: the layers run on it

    def launch(self, a, b, heads):
        """Queue a stretch and wait for nothing: its layers on the request's stream; on the side stream, once those
        layers are done, its heads and the copy of their checks to pinned memory -> what read() takes."""
        seg = self.B.segs[(a, b, heads)]
        seg.run(); self.done.record(self.home)
        torch.cuda.set_stream(self.side)                         # two calls per stretch, in place of a `with torch.cuda.stream(...)` block
        try:
            self.side.wait_event(self.done)
            seg.head()
            return self.checks.send(b, seg.check)
        finally:
            torch.cuda.set_stream(self.home)

    def read(self, handle):
        return self.checks.read(handle)


@torch.inference_mode()
def side_loop(ex, q, rule, L):
    """exit_timing_torch.pipelined() over launch() and read(): each stretch is queued before the host reads the one
    before it -> (exit layer, answer, host reads)."""
    ex.start(q)
    arg, top = [0] * L, [0.0] * L

    def decide(b, heads, handle):
        for l, (t, ans) in zip(heads, ex.read(handle)): top[l - 1], arg[l - 1] = t, int(ans)
        return b == L or rule.fires(b, arg[:b], top[:b])

    last = None                                                  # the stretch queued but not read yet
    for n, (a, b, heads) in enumerate(rule.steps):
        handle = ex.launch(a, b, heads)
        if last and decide(*last): return last[0], arg[last[0] - 1], n
        last = (b, heads, handle)
    decide(*last)
    return last[0], arg[last[0] - 1], len(rule.steps)


@torch.inference_mode()
def launched_trace(ex, q, steps, options):
    """exit_timing_torch.trace for the side loop as it is timed: every stretch goes through launch() with no read
    between two of them, so each stretch's heads run on the side stream beside the layers queued after it. Then the
    logits each head left in its stretch's own buffer -> {layer: (logits, [top, answer])}."""
    ex.start(q)
    handles = [ex.launch(a, b, heads) for a, b, heads in steps]
    sync()
    out = {}
    for (a, b, heads), handle in zip(steps, handles):
        seg, rows = ex.B.segs[(a, b, heads)], ex.read(handle)
        for i, l in enumerate(heads): out[l] = (seg.z[i][:options].float().cpu(), rows[i])
    return out


@torch.inference_mode()
def blocking_event(ex, q, rule, L, checks):
    """exit_timing_torch.blocking() with the read the one-thread driver uses: a stretch's checks are copied to pinned
    memory and the host waits for that copy's CUDA event. Nothing is queued ahead -> (exit layer, answer, host reads)."""
    ex.start(q)
    arg, top = [0] * L, [0.0] * L
    for n, (a, b, heads) in enumerate(rule.steps, 1):
        rows = ett.pairs(ex, checks.read(checks.send(b, ex.advance(a, b, heads))))
        for l, (t, ans) in zip(heads, rows): top[l - 1], arg[l - 1] = t, int(ans)
        if b == L or rule.fires(b, arg[:b], top[:b]): return b, arg[b - 1], n


def parallel_pass(workers, Q, run):
    """Every request of Q once, len(workers) at a time. Each worker is a thread on its own stream; it takes the next
    request off a shared counter and calls run(worker, request). The clock starts when every worker is ready and stops
    when the last has returned and the GPU is idle -> (requests per second, each request's milliseconds from the moment
    a worker took it to its answer, what run returned per request)."""
    n, take = len(Q), itertools.count()                          # next() on it is one C call: no two workers get the same request
    out, ms, errors, clock = [None] * n, np.zeros(n), [], {}
    ready = threading.Barrier(len(workers) + 1, action=lambda: clock.update(t0=time.perf_counter()))   # the clock starts as the barrier lets everyone go

    def work(w):
        try:
            with torch.cuda.stream(w.stream) if w.stream is not None else contextlib.nullcontext():
                ready.wait()
                while True:
                    i = next(take)
                    if i >= n: return
                    t0 = time.perf_counter(); out[i] = run(w, Q[i]); ms[i] = (time.perf_counter() - t0) * 1000
        except threading.BrokenBarrierError: pass
        except BaseException as e:                               # reported by the caller: a thread's own traceback would not stop the run
            errors.append(e); ready.abort()

    threads = [threading.Thread(target=work, args=(w,), daemon=True) for w in workers]
    for t in threads: t.start()
    sync()
    try: ready.wait()
    except threading.BrokenBarrierError: pass
    for t in threads: t.join()
    sync(); t1 = time.perf_counter()
    if errors: raise errors[0]
    return n / (t1 - clock["t0"]), ms, out


@torch.inference_mode()
def one_thread_pass(workers, Q, rule, L, polls=None):
    """Every request of Q once, len(workers) at a time, from the calling thread alone. A request's stretch is queued on
    its worker's stream with its checks copied to pinned memory behind a CUDA event (exit_timing_torch.Checks). The
    thread polls the events of the requests in flight; for each finished check it decides, and queues that request's
    next stretch or the worker's next request. The loop is blocking()'s: a stretch is queued only after the check
    before it is read, so an exit leaves nothing queued. No second Python thread: the requests share the GPU and one
    host thread's attention -> as parallel_pass. `polls`, a list, gets the share of the thread's sweeps over the requests
    in flight that found no check ready: near 1, the thread waits for the GPU; near 0, the GPU waits for the thread."""
    n, steps, taken, sweeps, empty = len(Q), rule.steps, 0, 0, 0
    out, ms = [None] * n, np.zeros(n)
    home = torch.cuda.current_stream() if workers[0].stream is not None else None
    on = lambda w: w.stream is not None and torch.cuda.set_stream(w.stream)

    def queue(w):                                                # the worker's next stretch, on its stream; nothing waits
        a, b, heads = steps[w.step]
        w.handle = w.checks.send(b, w.segs.advance(a, b, heads))

    def take(w):                                                 # the next request, if one is left
        nonlocal taken
        if taken == n: return False
        w.i, taken = taken, taken + 1
        w.t0, w.arg, w.top, w.step = time.perf_counter(), [0] * L, [0.0] * L, 0
        on(w); w.segs.start(Q[w.i]); queue(w)
        return True

    sync(); start = time.perf_counter()
    live = [w for w in workers if take(w)]
    while live:
        ended, found = False, False
        for w in live:
            if w.checks.cuda and not w.checks.events[w.handle[0]].query(): continue
            found = True
            a, b, heads = steps[w.step]
            for l, (t, ans) in zip(heads, ett.pairs(w.segs, w.checks.read(w.handle))): w.top[l - 1], w.arg[l - 1] = t, int(ans)
            if b == L or rule.fires(b, w.arg[:b], w.top[:b]):
                out[w.i] = (b, w.arg[b - 1], w.step + 1); ms[w.i] = (time.perf_counter() - w.t0) * 1000
                if not take(w): w.i = None; ended = True
            else:
                w.step += 1; on(w); queue(w)
        sweeps += 1; empty += not found
        if ended: live = [w for w in live if w.i is not None]
    if home is not None: torch.cuda.set_stream(home)
    sync(); end = time.perf_counter()
    if polls is not None: polls.append(empty / sweeps)
    return n / (end - start), ms, out


def serial_pass(Q, run):
    """The same pass with no worker thread: the calling thread sends every request, back to back, on its current stream."""
    out, ms = [None] * len(Q), np.zeros(len(Q))
    sync(); start = time.perf_counter()
    for i, q in enumerate(Q):
        t0 = time.perf_counter(); out[i] = run(q); ms[i] = (time.perf_counter() - t0) * 1000
    sync(); end = time.perf_counter()
    return len(Q) / (end - start), ms, out


def queued_depth(rule, exits, L):
    """The share of layers a loop that queues one stretch ahead runs: a request's exit layer plus the stretch it had
    queued when its exit was read (none after the last layer)."""
    after = {b: rule.steps[i + 1][1] - b if i + 1 < len(rule.steps) else 0 for i, (_, b, _) in enumerate(rule.steps)}
    return float(np.mean([(e + after[e]) / L for e in exits]))


def trace_gap(got, ref):
    """Two traces of one request (exit_timing_torch.trace) -> (largest absolute logit difference, whether anything differs)."""
    gaps = [float((z - ref[l][0]).abs().max()) for l, (z, _) in got.items()]
    gap = float("nan") if any(x != x for x in gaps) else max(gaps)   # max() alone would drop a NaN that is not first
    return gap, gap != 0 or any(rows != ref[l][1] for l, (_, rows) in got.items())


def decision(t, rule, L):
    """The exit layer and answer `rule` reaches on a trace's checks."""
    return ett.blocking(ett.Recorded({l: check for l, (_, check) in t.items()}), None, rule, L)[:2]


def compare_traces(got, ref, rules, L, where):
    """Per rule, each request's trace against its reference -> {largest logit difference, requests with any difference,
    decisions that differ}. `got` and `ref` are {rule name: [trace per request]}."""
    gap, any_diff, differ = 0.0, 0, []
    for r in rules:
        for i, (a, b) in enumerate(zip(got[r.name], ref[r.name])):
            d, diff = trace_gap(a, b)
            gap = d if d != d else max(gap, d)                   # a NaN stays
            any_diff += diff
            if decision(a, r, L) != decision(b, r, L): differ.append({"request": where[i], "rule": r.name, "got": decision(a, r, L), "reference": decision(b, r, L)})
    return {"max_abs_logit_diff": gap, "traces_that_differ": any_diff, "traces": sum(len(got[r.name]) for r in rules), "decisions_that_differ": differ}


def self_check():
    """Both drivers against exit_timing_torch.blocking on made-up answers, with no model: every request gets its own
    answer whichever worker takes it, and the side loop decides as the blocking loop does."""
    rng = np.random.default_rng(0)
    L, n = 24, 120
    settle, final = rng.integers(1, L, n), rng.integers(0, 3, n)
    late = np.arange(L)[None] >= settle[:, None]
    arg = np.where(late, final[:, None], rng.integers(0, 3, (n, L)))
    top = np.clip(0.45 + 0.4 * late + 0.2 * rng.standard_normal((n, L)), 0.34, 1).astype(np.float32)
    torch.manual_seed(0)
    gate = g.fit_gate(arg, top)
    settings = {"fixed": L // 2, "threshold": [0.7, 5], "patience": [2, 6], "patience+threshold": [1, 0.9, 4], "learned": 0.74}
    rules = ett.make_rules({f: {"setting": s} for f, s in settings.items()}, gate, L, list(range(4, L + 1, 4)))

    class Fake:                                                  # an executor over a request's recorded checks
        def start(self, q): self.c = q.checks
        def advance(self, a, b, heads): return torch.tensor([self.c[l] for l in heads])
        def launch(self, a, b, heads): return [self.c[l] for l in heads]
        def read(self, handle): return handle

    Q = [SimpleNamespace(checks={l + 1: [float(top[q, l]), int(arg[q, l])] for l in range(L)}) for q in range(n)]
    for r in rules:
        want = [ett.blocking(ett.Recorded(q.checks), None, r, L) for q in Q]
        assert r.family.startswith("full") or any(e < L for e, *_ in want), r.name
        for K in (1, 3, 8):
            workers = [SimpleNamespace(stream=None, segs=Fake()) for _ in range(K)]
            rate, ms, out = parallel_pass(workers, Q, lambda w, q, r=r: ett.blocking(w.segs, q, r, L))
            assert out == want and rate > 0 and (ms > 0).all(), (r.name, K)
            for w in workers: w.checks = ett.Checks(torch.device("cpu"), L)
            polls = []
            rate, ms, out = one_thread_pass(workers, Q, r, L, polls)
            assert out == want and rate > 0 and (ms > 0).all() and polls == [0.0], (r.name, K)
            rate, ms, out = parallel_pass(workers, Q, lambda w, q, r=r: blocking_event(w.segs, q, r, L, w.checks))
            assert out == want and rate > 0, (r.name, K)
            for w in workers: w.side = Fake()                    # --together: the pipelined loop and the side loop in worker threads
            assert parallel_pass(workers, Q, lambda w, q, r=r: ett.pipelined(w.segs, q, r, L, w.checks))[2] == want, (r.name, K)
            assert parallel_pass(workers, Q, lambda w, q, r=r: side_loop(w.side, q, r, L))[2] == want, (r.name, K)
        assert serial_pass(Q, lambda q, r=r: ett.blocking(Fake(), q, r, L))[2] == want, r.name
        assert [side_loop(Fake(), q, r, L) for q in Q] == want, r.name
    k = 3                                                        # --merged-head: a check is a row of option logits, the question's own k first, read on the host
    z = (3 * rng.standard_normal((n, L, 5))).astype(np.float32); z[..., k:] = 100   # a row that ignored host_k would answer a missing option
    Zq = [SimpleNamespace(z=z[q], checks={l + 1: ett.host_check(z[q, l, :k].tolist()) for l in range(L)}) for q in range(n)]

    class Merged(Fake):
        def start(self, q): self.c, self.host_k = q.z, k
        def advance(self, a, b, heads): return torch.from_numpy(self.c[[l - 1 for l in heads]])
    for r in rules:
        want = [ett.blocking(ett.Recorded(q.checks), None, r, L) for q in Zq]
        for K in (1, 3):
            workers = [SimpleNamespace(stream=None, segs=Merged(), checks=ett.Checks(torch.device("cpu"), L, ett.Heads.ROWS - 1)) for _ in range(K)]
            assert parallel_pass(workers, Zq, lambda w, q, r=r: ett.blocking(w.segs, q, r, L))[2] == want, (r.name, K)
            assert one_thread_pass(workers, Zq, r, L)[2] == want, (r.name, K)
            assert parallel_pass(workers, Zq, lambda w, q, r=r: blocking_event(w.segs, q, r, L, w.checks))[2] == want, (r.name, K)
    h = ett.Heads.__new__(ett.Heads)                             # own_scratch: a scratch buffer per worker, the weights shared
    h.merged, h.X, h.M = True, torch.ones(ett.Heads.ROWS, 9), {1: torch.zeros(2)}
    a, b = own_scratch(h), own_scratch(h)
    assert a.X is not h.X and a.X.data_ptr() != b.X.data_ptr() and a.M is h.M and a.merged and bool((a.X == 1).all())
    h.merged = False
    assert own_scratch(h) is h
    by = {r.family: r for r in rules}
    assert queued_depth(by["full"], [L, L], L) == 1 and queued_depth(by["threshold@attn"], [8, L], L) == (12 + L) / (2 * L)

    def fails(w, q): raise ValueError("stop")
    try: parallel_pass([SimpleNamespace(stream=None) for _ in range(3)], Q, fails); raise AssertionError("a worker's error was lost")
    except ValueError: pass


def main():
    global sync
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="1,2,4,8", help="comma-separated numbers of requests in flight; 1 is always timed")
    ap.add_argument("--passes", type=int, default=5, help="back-to-back passes per configuration")
    ap.add_argument("--reps", type=int, default=3, help="repetitions per request when the side loop is timed one request at a time")
    ap.add_argument("--rules", default=RULES, help="comma-separated rule families of exit_timing_torch.py for the stream rows; 'full' is always timed")
    ap.add_argument("--side", type=int, default=1, help="0 = no side-head rows")
    ap.add_argument("--side-rules", default=SIDE_RULES, help="comma-separated rule families for the side-head rows")
    ap.add_argument("--sparse-gate", type=int, default=1, help="1 = also the gate over the few heads in EXIT_OUT/sparse_gate.json, in both parts, if the file is there")
    ap.add_argument("--together", type=int, default=0, help="1 = streams and side heads together, and no other row: each worker gets the side loop's graphs and a second stream, "
                    "and the side rules are timed at each K as the blocking loop, the pipelined loop and the side loop")
    ap.add_argument("--merged-head", type=int, default=0, help="1 = the exit head in fewer kernels, as exit_timing_torch.py --merged-head (Heads.merge), each worker with scratch rows of its own; "
                    "the stream rows only: needs --side 0 and no --together")
    ap.add_argument("--split", default="heldout", choices=("heldout", "familiar"))
    ap.add_argument("--split-file", default="", help="NAME=path.jsonl: time the split NAME read from that file, in place of --split, with its answers in "
                    "EXIT_OUT/exit_heads_NAME.npz (exit_heads.py --score NAME path); for a test split after the freeze")
    ap.add_argument("--n", type=int, default=0, help="requests of the split (0 = all)")
    ap.add_argument("--sample", action="store_true", help="a seeded random sample of --n requests, not the first n")
    ap.add_argument("--seed", type=int, default=0, help="the sample, each pass's order of requests and of configurations")
    ap.add_argument("--warmup", type=int, default=32, help="requests run through every configuration before timing")
    ap.add_argument("--allow-different", type=int, default=0, help="decisions that may differ between workers, or in parallel, before the run stops")
    ap.add_argument("--self-test", action="store_true", help="run the drivers on made-up answers and stop: no model, no GPU")
    ap.add_argument("--out", default="exit_timing_parallel.json", help="file name under EXIT_OUT; every pass's times go next to it as .npz")
    args = ap.parse_args()
    self_check()
    if args.self_test: print("self-test passed"); return
    streams = sorted({1, *(int(x) for x in args.streams.split(","))})
    if args.merged_head and (args.side or args.together):        # SideHeads.head_body computes the plain head
        raise SystemExit("--merged-head times the stream rows only: the side loop's head graphs run the plain head. Give --side 0, and no --together")
    saved, tuned, inputs = ett.read_inputs()
    if not torch.cuda.is_available(): raise SystemExit("CUDA streams and CUDA graphs need a GPU")

    from kev.api import SystemOneRequest, to_record
    from kev.checkpoint import Checkpoint, LoadOptions, fused_available, is_hub_id
    from kev.model import rows_of
    if not fused_available(): raise SystemExit("the graph loop needs Kev's fused kernels (flash-linear-attention 0.5.2)")
    device = torch.device("cuda")
    sync = torch.cuda.synchronize
    ck = Checkpoint(MODEL)
    tok, m = ck.load(str(device), LoadOptions(dtype=torch.bfloat16, fused=True, temperature=1.0))
    lm = m.lm
    L, on = len(lm.layers), next(lm.parameters()).device
    inputs |= {"layers": L, "model_revision": Path(ck.path).name if is_hub_id(MODEL) else None, "base": ck.meta.base, "base_revision": ck.meta.base_revision}
    env = ett.environment(device, m, True) | {"switch_interval_s": sys.getswitchinterval()}
    print(json.dumps({"inputs": inputs, "environment": env}, indent=1), flush=True)
    try:                                                         # hyperthreads share a core: a worker that spins takes one
        cpuinfo = Path("/proc/cpuinfo").read_text()
        env["cpu_threads_per_core"] = int(re.search(r"siblings\s*:\s*(\d+)", cpuinfo).group(1)) / int(re.search(r"cpu cores\s*:\s*(\d+)", cpuinfo).group(1))
    except Exception: env["cpu_threads_per_core"] = None
    if max(streams) >= env["cpus"]: print(f"NOTE: {max(streams)} workers and the main thread on {env['cpus']} cores: a worker that waits for the GPU spins on a core", flush=True)

    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    attn = [i + 1 for i, kind in enumerate(lm.config.layer_types[:L]) if kind == "full_attention"]
    made = ett.make_rules(tuned, gate, L, attn)
    sparse = json.loads((OUT / "sparse_gate.json").read_text()) if args.sparse_gate and (OUT / "sparse_gate.json").exists() else None
    if sparse: made.append(ett.sparse_rule(sparse, L))
    families = lambda names: [r for r in made if r.family in names or (sparse and r.family == "sparse gate")]
    rules = families(set(args.rules.split(",")) | {"full"})
    side_rules = families(set(args.side_rules.split(","))) if args.side or args.together else []
    full = next(r for r in rules if r.family == "full")
    if any(r.name == full.name for r in side_rules): raise SystemExit("--side-rules: the full pass is the side rows' baseline already; 'full + checks' is the full pass with every check")
    if args.together: rules = [full] + side_rules                 # every worker runs the side rules, with their heads in the stretch and beside it
    every_rule = list({r.name: r for r in rules + side_rules}.values())
    heads = ett.Heads(lm.norm, saved | {L - 1: m.head.state_dict()}, device, bool(args.merged_head))   # the eager loop's; each worker takes a copy (own_scratch)
    eager = ett.Eager(lm, heads)

    def encode(row):
        rec, _ = to_record(SystemOneRequest.model_validate(row))
        enc = m.encode(tok, rec)
        S, Sp, (r,) = rows_of(enc)
        return SimpleNamespace(ids=torch.tensor([S + r["ids"]], device=device), pos=torch.tensor([Sp + r["pos"]], device=device),
                               idx=torch.tensor([len(S) + r["decide"], *[len(S) + o for o in r["opts"]]], device=device), state=len(S), n=len(S) + len(r["ids"]))

    rng = np.random.default_rng(args.seed)
    sets = ett.splits()
    if args.split_file:
        args.split, path = args.split_file.split("=", 1)
        if args.split in sets: raise SystemExit(f"--split-file: {args.split} is a development split already")
        if not (OUT / f"exit_heads_{args.split}.npz").exists(): raise SystemExit(f"{OUT} has no exit_heads_{args.split}.npz: score the split first (exit_heads.py --score)")
        sets[args.split] = list(ett.single_questions(Path(path)))[:ett.LIMIT]
    rows = sets[args.split]
    arg_off = g.load(args.split)[0]
    if arg_off.shape != (len(rows), L): raise SystemExit(f"{OUT} has {arg_off.shape} saved answers for {args.split}, the run needs {(len(rows), L)}")
    n_all = min(args.n, len(rows)) if args.n else len(rows)
    chosen = np.sort(rng.choice(len(rows), n_all, replace=False)) if args.sample and args.n else np.arange(n_all)
    Q = [encode(rows[i]) for i in chosen]
    for i, q in zip(chosen, Q): q.where = f"{args.split} {i}"
    keep = [j for j, q in enumerate(Q) if not ett.over_long(q.state, q.n)]
    if len(keep) < len(Q): print(f"DROPPED, too long for Kev's graphed passes: {[Q[j].where for j in range(len(Q)) if j not in keep]}", flush=True)
    Q, chosen = [Q[j] for j in keep], chosen[keep]
    n, options, where = len(Q), max(len(q.idx) for q in Q) - 1, [q.where for q in Q]
    gap = max(ett.loop_gap(lm, q) for q in Q[:5])
    print(f"{args.split}: {n} requests, at most {options} options; unrolled loop against the model's forward pass, largest relative gap on the first 5: {gap:.2e}", flush=True)
    if gap > 1e-3: raise SystemExit("the unrolled loop does not reproduce the model's forward pass")

    # ---- capture: one set of graphs per worker, and the side loop's two per stretch
    t_start = time.time()
    workers = [Worker(lm, heads, m.pad_id, options, on, L) for _ in range(max(streams))]
    for k, w in enumerate(workers):
        for q in Q: w.segs.prepare(q)
        w.segs.capture([s for r in (every_rule if k == 0 else rules) for s in r.steps])   # worker 0 also runs the side rules with their heads in the stretch
    side = None
    if args.together:
        for w in workers:                                        # the layer graphs in the worker's own pool (it never replays them beside its other graphs), the head graphs in a new one
            w.side = SideHeads(lm, heads, w.segs.G, Pool(on), m.pad_id, options, ett.Checks(device, L))
            for q in Q: w.side.prepare(q)
            w.side.capture([s for r in side_rules for s in r.steps])
    elif side_rules:
        side = SideHeads(lm, heads, Pool(on), Pool(on), m.pad_id, options, ett.Checks(device, L))
        for q in Q: side.prepare(q)
        side.capture([s for r in side_rules for s in r.steps])
    side_loops = [w.side for w in workers if w.side] + ([side] if side else [])
    at_once = [w.stream.cuda_stream for w in workers] + [s.side.cuda_stream for s in side_loops] + [torch.cuda.default_stream().cuda_stream]
    if len(set(at_once)) < len(at_once): raise SystemExit(f"two of the {len(at_once)} streams that run at once are one CUDA stream: PyTorch hands out 32 and then starts again")
    captured_on = [w.segs.G.stream.cuda_stream for w in workers] + [s.H.stream.cuda_stream for s in side_loops] + ([side.G.stream.cuda_stream] if side else [])
    if len(set(captured_on)) < len(captured_on):                 # graphs captured on one stream share cuBLAS's workspace for it
        raise SystemExit(f"two of the {len(captured_on)} memory pools whose graphs replay at once were captured on one CUDA stream: PyTorch hands out 32 and then starts again")
    count = lambda segs, kept="graph": sum(getattr(seg, kept) is not None for B in segs.buckets.values() for seg in B.segs.values())
    owners = [(f"worker {k}", w.segs) for k, w in enumerate(workers)] + [(f"worker {k}, side loop", w.side) for k, w in enumerate(workers) if w.side] + ([("side loop", side)] if side else [])
    failed = [{"where": who, "graph": [str(x) for x in key], "why": why} for who, s in owners for key, why in s.failed.items()]
    graph_info = {"buckets": sorted(workers[0].segs.buckets), "per_worker": [count(w.segs) for w in workers],
                  "side_loop": [count(side), count(side, "head_graph")] if side else None, "failed": failed, "capture_seconds": round(time.time() - t_start),
                  "gpu_memory_allocated_gb": round(torch.cuda.memory_allocated() / 2 ** 30, 2), "gpu_memory_reserved_gb": round(torch.cuda.memory_reserved() / 2 ** 30, 2)}
    if args.together: graph_info |= {"per_worker_side_loop": [[count(w.side), count(w.side, "head_graph")] for w in workers], "streams_that_run_at_once": len(at_once)}
    print(f"graphs: {graph_info['per_worker']} per worker for {len(graph_info['buckets'])} length buckets {graph_info['buckets']}, side loop {graph_info['side_loop']}, "
          + (f"each worker's side loop {graph_info['per_worker_side_loop']}, " if args.together else "") +
          f"{len(failed)} failed, {graph_info['capture_seconds']}s; GPU memory {graph_info['gpu_memory_allocated_gb']} GB allocated, {graph_info['gpu_memory_reserved_gb']} GB reserved", flush=True)
    if failed: raise SystemExit(f"not every stretch was captured as a CUDA graph; the first: {failed[0]}")

    # ---- checks before the clock
    t_start = time.time()
    vs_eager, differ = ett.check_graphs(eager, workers[0].segs, Q, every_rule, L)
    print(f"worker 0 against the eager loop on {n} requests x {len(every_rule)} rules: largest absolute logit difference {vs_eager['padded']:.2e} on the same padded row, "
          f"{vs_eager['unpadded']:.2e} on the row unpadded; decisions that differ: {len(differ['padded'])} and {len(differ['unpadded'])}; {time.time() - t_start:.0f}s", flush=True)
    if differ["padded"] or vs_eager["padded"] != vs_eager["padded"]: raise SystemExit(f"worker 0's graph loop does not reproduce the eager loop on the same padded rows: {differ['padded'][:5]}")
    t_start = time.time()
    tr = lambda segs, r: (lambda q: ett.trace(segs, q, r.steps, len(q.idx) - 1))
    first = {r.name: [tr(workers[0].segs, r)(q) for q in Q] for r in every_rule}
    checks = {"worker_0_vs_eager": {"max_abs_logit_diff_same_padded_row": vs_eager["padded"], "max_abs_logit_diff_unpadded": vs_eager["unpadded"],
                                    "max_abs_logit_diff_eager_twice": vs_eager["eager_twice"], "decisions_checked": n * len(every_rule),
                                    "decisions_that_differ_unpadded": len(differ["unpadded"])}}
    checks["other_workers_alone_vs_worker_0"] = compare_traces(
        {r.name: [tr(w.segs, r)(q) for w in workers[1:] for q in Q] for r in rules}, {r.name: first[r.name] * (len(workers) - 1) for r in rules}, rules, L, where * (len(workers) - 1))
    checks["workers_at_once_vs_worker_0"] = {}
    for K in [k for k in streams if k > 1]:
        got = {r.name: parallel_pass(workers[:K], Q, lambda w, q, r=r: ett.trace(w.segs, q, r.steps, len(q.idx) - 1))[2] for r in rules}
        checks["workers_at_once_vs_worker_0"][str(K)] = compare_traces(got, first, rules, L, where)
    if side:
        checks["side_loop_alone_vs_worker_0"] = compare_traces({r.name: [tr(side, r)(q) for q in Q] for r in side_rules}, first, side_rules, L, where)   # its two graphs on one stream
        checks["side_loop_on_two_streams_vs_worker_0"] = compare_traces(                                                                               # as it is timed
            {r.name: [launched_trace(side, q, r.steps, len(q.idx) - 1) for q in Q] for r in side_rules}, first, side_rules, L, where)
    flat = [("other workers alone", checks["other_workers_alone_vs_worker_0"])] + [(f"{K} workers at once", c) for K, c in checks["workers_at_once_vs_worker_0"].items()] \
        + ([("side loop on one stream", checks["side_loop_alone_vs_worker_0"]), ("side loop on two streams, every stretch queued at once", checks["side_loop_on_two_streams_vs_worker_0"])] if side else [])
    if args.together:                                            # each worker's side loop as it is timed: in a thread on its two streams, every stretch of a rule queued before a read
        launched = lambda w, q, r: launched_trace(w.side, q, r.steps, len(q.idx) - 1)
        checks["side_loops_alone_vs_worker_0"] = compare_traces(
            {r.name: [t for w in workers for t in parallel_pass([w], Q, lambda w, q, r=r: launched(w, q, r))[2]] for r in side_rules},
            {r.name: first[r.name] * len(workers) for r in side_rules}, side_rules, L, where * len(workers))
        checks["side_loops_at_once_vs_worker_0"] = {}
        for K in [k for k in streams if k > 1]:
            got = {r.name: parallel_pass(workers[:K], Q, lambda w, q, r=r: launched(w, q, r))[2] for r in side_rules}
            checks["side_loops_at_once_vs_worker_0"][str(K)] = compare_traces(got, first, side_rules, L, where)
        flat += [("each worker's side loop alone", checks["side_loops_alone_vs_worker_0"])] + [(f"{K} side loops at once", c) for K, c in checks["side_loops_at_once_vs_worker_0"].items()]
    for name, c in flat:
        print(f"{name} against worker 0 alone: largest absolute logit difference {c['max_abs_logit_diff']:.2e}, {c['traces_that_differ']} of {c['traces']} traces differ, "
              f"{len(c['decisions_that_differ'])} decisions differ", flush=True)
    print(f"checks: {time.time() - t_start:.0f}s", flush=True)
    wrong = [d for _, c in flat for d in c["decisions_that_differ"]]
    if len(wrong) > args.allow_different: raise SystemExit(f"{len(wrong)} decisions differ from worker 0 alone, more than --allow-different {args.allow_different}: {wrong[:5]}")

    alone = {r.name: [ett.blocking(workers[0].segs, q, r, L) for q in Q] for r in every_rule}   # one request at a time: what every timed pass is compared with
    full_ans = np.array([a for _, a, _ in alone[full.name]])
    report = {"backend": f"torch bf16 ({env.get('gpu')}), fused Triton kernels, heads fp32 on the GPU{', merged head' if args.merged_head else ''}, CUDA graphs, batch 1", "inputs": inputs, "environment": env,
              "seed": args.seed, "sample": bool(args.sample), "split": args.split, "n": n, "questions": chosen.tolist(), "full_answer_matches_offline": float((full_ans == arg_off[chosen, -1]).mean()),
              "loop_vs_forward_max_rel_gap": gap, "graphs": graph_info, "checks": checks, "sparse_gate": sparse and {k: sparse[k] for k in ("heads", "setting")},
              "streams": None, "together": None, "side_heads": None}
    part = "together" if args.together else "streams"            # the back-to-back rows are one or the other
    report[part] = {"workers": streams, "passes": args.passes, "order": "requests and configurations shuffled per pass", "rows": {}}
    per_q = {"questions": chosen}

    def summary(r, rate, ms, outs):
        """A row from its passes: `ms` is [passes, requests], `outs` each pass's (exit layer, answer, host reads) per request.
        A request's time is taken over every request of every pass, so the 95th percentile is a tail under that load."""
        o = np.array(outs[0])
        return {"requests_per_s": round(float(np.median(rate)), 1), "requests_per_s_passes": [round(x, 1) for x in rate],
                "ms_mean": round(float(ms.mean()), 3), "ms_p50": round(float(np.median(ms)), 3), "ms_p95": round(float(np.percentile(ms, 95)), 3),
                "depth": round(float((o[:, 0] / L).mean()), 4), "reads": round(float(o[:, 2].mean()), 2), "agree_vs_full": round(float((o[:, 1] == full_ans).mean()), 4),
                "differ_from_one_at_a_time": max(sum(tuple(a[:2]) != tuple(b[:2]) for a, b in zip(out, alone[r.name])) for out in outs)}

    # ---- streams, back to back
    cfgs = []                                                    # (name, rule, requests in flight (0 = the main thread, no worker), call (None = the one-thread driver))
    if args.together:
        cfgs += [(f"{full.name} | {K} in flight", full, K, lambda w, q: ett.blocking(w.segs, q, full, L)) for K in streams]
        for r in side_rules:
            for K in streams:
                cfgs += [(f"{r.name} | {K} in flight", r, K, lambda w, q, r=r: ett.blocking(w.segs, q, r, L)),
                         (f"{r.name} | {K} in flight | pipelined", r, K, lambda w, q, r=r: ett.pipelined(w.segs, q, r, L, w.checks)),
                         (f"{r.name} | {K} in flight | side heads", r, K, lambda w, q, r=r: side_loop(w.side, q, r, L))]
    for r in [] if args.together else rules:
        cfgs.append((f"{r.name} | main thread", r, 0, lambda q, r=r: ett.blocking(workers[0].segs, q, r, L)))
        cfgs += [(f"{r.name} | {K} in flight", r, K, lambda w, q, r=r: ett.blocking(w.segs, q, r, L)) for K in streams]
        cfgs += [(f"{r.name} | {K} in flight | event read", r, K, lambda w, q, r=r: blocking_event(w.segs, q, r, L, w.checks)) for K in streams]
        cfgs += [(f"{r.name} | {K} in flight | one thread", r, K, None) for K in streams]
    assert len({name for name, *_ in cfgs}) == len(cfgs), "two configurations have one name"
    polls = {name: [] for name, _, _, call in cfgs if call is None}   # the one-thread driver's sweeps that found nothing ready, per pass

    def one_pass(r, K, call, order, polls=None):
        Qo = [Q[i] for i in order]
        if K == 0: return serial_pass(Qo, call)
        return one_thread_pass(workers[:K], Qo, r, L, polls) if call is None else parallel_pass(workers[:K], Qo, call)
    for name, r, K, call in cfgs: one_pass(r, K, call, range(min(args.warmup, n)))
    sync()
    rate, ms, outs = ({name: [] for name, *_ in cfgs} for _ in range(3))
    gc.collect(); gc.freeze(); gc.disable(); t_start = time.time()
    try:
        for p in range(args.passes):
            order = rng.permutation(n)
            for j in rng.permutation(len(cfgs)):
                name, r, K, call = cfgs[j]
                x, t, o = one_pass(r, K, call, order, polls.get(name))
                back = np.argsort(order)                         # per request, in Q's order
                rate[name].append(x); ms[name].append(t[back]); outs[name].append([o[i] for i in back])
                gc.collect()
            print(f"streams, pass {p + 1}/{args.passes} {time.time() - t_start:.0f}s", flush=True)
    finally:
        gc.enable()
    res = report[part]["rows"]
    for name, r, K, _ in cfgs:
        res[name] = summary(r, rate[name], np.array(ms[name]), outs[name])
        if name in polls: res[name]["sweeps_with_nothing_ready"] = round(float(np.median(polls[name])), 4)
        per_q |= {f"{part}/{name.replace(' | ', '/')}/ms": np.array(ms[name]), f"{part}/{name.replace(' | ', '/')}/exit": np.array(outs[name][0])[:, 0]}
    for name, r, K, _ in cfgs:
        tail = name.split(" | ", 2)[2:]                          # "event read" and "one thread" rows are compared among themselves
        of = lambda rule, k: res[" | ".join([f"{rule.name} | {k} in flight"] + tail)]["requests_per_s"]
        over = lambda kind: round(res[name]["requests_per_s"] / res[" | ".join([f"{r.name} | {K} in flight"] + kind)]["requests_per_s"], 3)   # the same rule and K, its heads another way
        if args.together:                                        # every row over the full pass on as many streams; a pipelined or side row also over the rule's blocking loop
            res[name] |= {"x_one_stream": round(res[name]["requests_per_s"] / of(r, 1), 3), "x_full_same_streams": round(res[name]["requests_per_s"] / res[f"{full.name} | {K} in flight"]["requests_per_s"], 3)}
            if tail: res[name] |= {"x_blocking_same_streams": over([]), "depth_with_queued": round(queued_depth(r, np.array(outs[name][0])[:, 0], L), 4)}
            if tail == ["side heads"]: res[name]["x_pipelined_same_streams"] = over(["pipelined"])
        elif K: res[name] |= {"x_one_stream": round(res[name]["requests_per_s"] / of(r, 1), 3), "x_full_same_streams": round(res[name]["requests_per_s"] / of(full, K), 3)}
    report[part]["seconds"] = round(time.time() - t_start)
    print(f"\n== {'streams and side heads together' if args.together else 'streams'}: {args.split} (n = {n}), back to back, requests per second (the median of {args.passes} passes); {report[part]['seconds']}s")
    print(f"  {'config':52s} {'req/s':>8s} {'x 1 stream':>10s} {'x full':>7s} {'x block':>7s} {'ms mean':>8s} {'ms p95':>8s} {'depth':>6s} {'agree':>6s} {'differ':>6s}")
    for name, *_ in cfgs:
        x = res[name]
        show = lambda key: f"{x[key]:.2f}" if key in x else ""
        print(f"  {name:52s} {x['requests_per_s']:8.1f} {show('x_one_stream'):>10s} {show('x_full_same_streams'):>7s} {show('x_blocking_same_streams'):>7s} {x['ms_mean']:8.3f} {x['ms_p95']:8.3f} "
              f"{x['depth']:6.3f} {x['agree_vs_full']:6.3f} {x['differ_from_one_at_a_time']:6d}", flush=True)
    (OUT / args.out).write_text(json.dumps(report, indent=1))    # the side loop may still fail: keep the stream rows

    # ---- side heads: one request at a time, then back to back
    if side:
        w0 = workers[0]
        cfgs = [(f"{full.name} | blocking", full, lambda q: ett.blocking(w0.segs, q, full, L))]
        for r in side_rules:
            cfgs += [(f"{r.name} | blocking", r, lambda q, r=r: ett.blocking(w0.segs, q, r, L)),
                     (f"{r.name} | pipelined", r, lambda q, r=r: ett.pipelined(w0.segs, q, r, L, w0.checks)),
                     (f"{r.name} | two graphs, one stream", r, lambda q, r=r: ett.pipelined(side, q, r, L, side.checks)),   # the control: the side loop's graphs, no second stream
                     (f"{r.name} | side heads", r, lambda q, r=r: side_loop(side, q, r, L))]
        for q in Q[:args.warmup]:
            for *_, call in cfgs: call(q)
        sync()
        ans, idle = ({name: np.zeros((n, args.reps)) for name, *_ in cfgs} for _ in range(2))
        got = {name: [None] * n for name, *_ in cfgs}
        rate, outs = ({name: [] for name, *_ in cfgs} for _ in range(2))
        gc.collect(); gc.disable(); t_start = time.time()
        try:
            for i, q in enumerate(Q):
                for j in rng.permutation(len(cfgs)):
                    name, _, call = cfgs[j]
                    for k in range(args.reps):
                        sync(); t0 = time.perf_counter(); o = call(q)
                        t1 = time.perf_counter(); sync(); t2 = time.perf_counter()
                        ans[name][i, k], idle[name][i, k] = (t1 - t0) * 1000, (t2 - t0) * 1000
                    got[name][i] = o
                gc.collect()
                if i % 100 == 0: print(f"side heads {i}/{n} {time.time() - t_start:.0f}s", flush=True)
            for p in range(args.passes):
                order = rng.permutation(n)
                for j in rng.permutation(len(cfgs)):
                    name, _, call = cfgs[j]
                    x, _, o = serial_pass([Q[i] for i in order], call)
                    rate[name].append(x); outs[name].append([o[i] for i in np.argsort(order)])
                    gc.collect()
                print(f"side heads back to back, pass {p + 1}/{args.passes} {time.time() - t_start:.0f}s", flush=True)
        finally:
            gc.enable()
        t = {name: np.median(ans[name], 1) for name in ans}; t_idle = {name: np.median(idle[name], 1) for name in idle}
        base, res = f"{full.name} | blocking", {}
        for name, r, _ in cfgs:
            o, kind = np.array(got[name]), name.rsplit(" | ", 1)[1]
            same = lambda other: sum(tuple(a[:2]) != tuple(b[:2]) for a, b in zip(other, alone[r.name]))
            res[name] = {"mean_ms": round(float(t[name].mean()), 3), "p50_ms": round(float(np.median(t[name])), 3), "p95_ms": round(float(np.percentile(t[name], 95)), 3),
                         "idle_mean_ms": round(float(t_idle[name].mean()), 3), "speedup_mean": ett.speedups(t[base], t[name])[0], "speedup_idle": ett.speedups(t_idle[base], t_idle[name])[0],
                         "requests_per_s": round(float(np.median(rate[name])), 1), "requests_per_s_passes": [round(x, 1) for x in rate[name]],
                         "x_full_requests_per_s": round(float(np.median(rate[name]) / np.median(rate[base])), 3),
                         "depth": round(float((o[:, 0] / L).mean()), 4), "depth_with_queued": round(queued_depth(r, o[:, 0], L) if kind != "blocking" else float((o[:, 0] / L).mean()), 4),
                         "reads": round(float(o[:, 2].mean()), 2), "agree_vs_full": round(float((o[:, 1] == full_ans).mean()), 4),
                         "differ_from_one_at_a_time": same(got[name]), "differ_from_one_at_a_time_back_to_back": max(same(out) for out in outs[name]),
                         "stretches_not_graphed": (side if kind in ("side heads", "two graphs, one stream") else w0.segs).not_graphed(r)}
            key = f"side/{name.replace(' | ', '/')}"
            per_q |= {f"{key}/answer_ms": ans[name], f"{key}/idle_ms": idle[name], f"{key}/exit": o[:, 0], f"{key}/answer": o[:, 1]}
        report["side_heads"] = {"reps": args.reps, "passes": args.passes, "latency": "per request, the median of its repetitions; garbage collector off while timing",
                                "order": "configurations shuffled per request", "seconds": round(time.time() - t_start), "rows": res}
        print(f"\n== side heads: {args.split} (n = {n}), one request at a time, then back to back; {report['side_heads']['seconds']}s")
        print(f"  {'config':52s} {'mean':>8s} {'p95':>8s} {'idle':>8s} {'x full':>7s} {'x idle':>7s} {'req/s':>8s} {'x full':>7s} {'depth':>6s} {'queued':>6s} {'agree':>6s} {'differ':>6s}")
        for name, *_ in cfgs:
            x = res[name]
            print(f"  {name:52s} {x['mean_ms']:8.3f} {x['p95_ms']:8.3f} {x['idle_mean_ms']:8.3f} {x['speedup_mean']:7.2f} {x['speedup_idle']:7.2f} {x['requests_per_s']:8.1f} "
                  f"{x['x_full_requests_per_s']:7.2f} {x['depth']:6.3f} {x['depth_with_queued']:6.3f} {x['agree_vs_full']:6.3f} {x['differ_from_one_at_a_time']:6d}", flush=True)
    (OUT / args.out).write_text(json.dumps(report, indent=1))
    np.savez(OUT / Path(args.out).with_suffix(".npz").name, **per_q)
    print(f"wrote {OUT / args.out}")


if __name__ == "__main__":
    main()
