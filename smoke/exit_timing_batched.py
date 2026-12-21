"""Early exit in a batch, timed on the GPU (#45). exit_timing_torch.py times one request at a time; a server batches
requests, and the rows of a batch want to stop at different layers. This script times two ways to exit in a batch,
for the rules and settings of exit_timing_torch.py and with the same exit heads:

  wait   the batch runs until its last row can exit. Every row's answer is the one at its own exit layer, so the
         answers are the rule's; only the work is the slowest row's.
  drop   a row that exits leaves the batch. The eager loop shrinks the batch to the rows still running. The graph
         loop can only run the batch sizes it has graphs for, so it shrinks to the next size of a ladder (the batch
         size halved down to 1) and fills the spare slots with rows that have already exited.

Each is run as the eager loop and with every stretch of layers between two host reads as one CUDA graph per batch
size and length bucket, as exit_timing_torch.Segments does for one row. A batch is B requests of a shuffled split,
right-padded to Kev's bucket for its longest row (the model is causal, so pads after a row's last token cannot reach
it). By default the shuffled requests are sorted by bucket first, so a batch holds requests of like length, as a
server that batches by length would form it; --group mixed takes the shuffled order as it is, and then one long
request pads its whole batch. Requests left over after the last full batch are not timed.

Before the clock, every rule is run one request at a time in the eager loop, unpadded, and each batched
configuration's exit layer and answer are compared with that: `same_as_one_at_a_time`. Padding a row to a longer
bucket moves its logits in the last bits, so a decision on its threshold can flip, as in exit_timing_torch.py.

Per configuration and batch size the report gives: ms per batch (the median of the repetitions, the mean over
batches), requests per second, the speedup over the batched full pass of the same kind (eager against eager, graphs
against graphs), the share of layer-rows run (`depth_work`), the mean exit layer over L (`depth_exit`), agreement
with the batched full pass, and host reads per batch.

    EXIT_OUT=results/a100/kev-0.8b python exit_timing_batched.py --n 64 --batch-sizes 4,16      # a small run first
    EXIT_OUT=results/a100/kev-0.8b python exit_timing_batched.py --out exit_timing_batched_r1.json --seed 1
"""
import argparse, gc, json, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import exit_timing_torch as ett
from exit_timing_torch import g, OUT, MODEL, KEV_SERVING

RULES = "full,fixed,threshold,learned"


def batch_logits(heads, l, h, idx, rows):
    """Layer l's option logits for every row: Heads.logits with a batch dimension. idx is [rows, 1 + options]."""
    x = heads.norm(h[rows[:, None], idx]).float()
    qw, qb, kw, kb = heads.W[l]
    return torch.einsum("bkd,bd->bk", x[:, 1:] @ kw.T + kb, x[:, 0] @ qw.T + qb) * heads.scale


def batch_check(z):
    """-> [rows, 2]: each row's top probability and answer, the numbers the host reads."""
    top, arg = torch.softmax(z, 1).max(1)
    return torch.stack([top, arg.float()], 1)


def batch_entropy_check(z):
    """-> [rows, 2]: each row's 1 - entropy / log(options) and answer, as exit_timing_torch.entropy_check for one row
    (--few-entropy). A masked option has logit -inf, adds no entropy and is not counted."""
    p = torch.softmax(z, 1)
    return torch.stack([1 - torch.special.entr(p).sum(1) / torch.log(torch.isfinite(z).sum(1)), p.argmax(1).float()], 1)


CHECK = [batch_check]                                            # main() swaps in batch_entropy_check for an entropy run


def energy_mj():
    """The GPU's energy counter in mJ (NVML, Volta and later), or None if NVML cannot be read here."""
    try:
        import pynvml
        pynvml.nvmlInit()
        return float(pynvml.nvmlDeviceGetTotalEnergyConsumption(pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())))
    except Exception:
        return None


class PowerSampler:
    """nvidia-smi's power draw sampled every 50 ms in a child process, when the energy counter cannot be read."""

    def __enter__(self):
        import subprocess
        self.p = subprocess.Popen(["nvidia-smi", f"--id={torch.cuda.current_device()}", "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                                   "-lms", "50"], stdout=subprocess.PIPE, text=True)
        return self

    def __exit__(self, *exc):
        self.p.terminate(); out, _ = self.p.communicate()
        self.watts = [float(x) for x in out.split() if x.replace(".", "", 1).isdigit()]


def cut(v, sel, n):
    """v with its rows `sel`, if v (or each tensor in a tuple) has one row per batch row; anything else unchanged."""
    if isinstance(v, tuple): return tuple(cut(x, sel, n) for x in v)
    return v[sel] if torch.is_tensor(v) and v.dim() >= 2 and v.shape[0] == n else v


class EagerBatch:
    """The batched loop as transformers runs it: one call per layer for the whole batch, the heads between them."""

    def __init__(self, lm, heads):
        self.lm, self.layers, self.heads = lm, list(lm.layers), heads

    def sizes(self, B): return list(range(B, 0, -1))             # it can shrink to any size

    def start(self, b):
        self.n, self.idx, self.mask = b.n, b.idx, b.mask
        self.rows = torch.arange(b.n, device=b.ids.device)
        self.h, kws = ett.unrolled(self.lm, b.ids, b.pos)
        self.kinds = {id(kw): kw for kw in kws}                   # the two argument sets, by layer type
        self.kws = [id(kw) for kw in kws]

    def advance(self, a, b, heads):
        out = []
        for l in range(a + 1, b + 1):
            self.h = self.layers[l - 1](self.h, **self.kinds[self.kws[l - 1]])
            if l in heads: out.append(CHECK[0](batch_logits(self.heads, l, self.h, self.idx, self.rows) + self.mask))
        return torch.stack(out)

    def keep(self, sel):
        sel = torch.tensor(sel, device=self.h.device)
        self.h, self.idx, self.mask = self.h[sel], self.idx[sel], self.mask[sel]
        self.kinds = {k: {name: cut(v, sel, self.n) for name, v in kw.items()} for k, kw in self.kinds.items()}
        self.n = len(sel); self.rows = self.rows[:self.n]


class GraphBatch:
    """The batched loop as CUDA graphs: one graph per stretch, batch size and length bucket, captured through Kev's
    CudaGraphs as exit_timing_torch.Segments captures them. A (batch size, bucket) owns fixed buffers; start() copies a
    batch in, advance() replays a stretch, keep() copies the rows that go on into the buffers of a smaller size."""

    def __init__(self, lm, heads, graphs, options):
        self.lm, self.layers, self.heads, self.G, self.options = lm, list(lm.layers), heads, graphs, options
        self.bufs, self.failed = {}, {}

    def sizes(self, B):
        out = [B]
        while out[-1] > 1: out.append(max(1, out[-1] // 2))
        return out

    @torch.inference_mode()
    def buffers(self, n, b):
        """The buffers of batch size n at b's bucket, made from b's first n rows."""
        if (n, b.Lb) in self.bufs: return self.bufs[(n, b.Lb)]
        F = self.bufs[(n, b.Lb)] = SimpleNamespace(ids=b.ids[:n].clone(), pos=b.pos[:n].clone(), idx=b.idx[:n].clone(), mask=b.mask[:n].clone(),
                                                   rows=torch.arange(n, device=b.ids.device), n=n, Lb=b.Lb, segs={})
        h, kws = ett.unrolled(self.lm, F.ids, F.pos)             # no row is masked, so the layers' arguments do not depend on the rows
        F.h, F.rot = h.clone(), tuple(r.clone() for r in kws[0]["position_embeddings"])
        F.kws = [dict(kw, position_embeddings=F.rot) for kw in kws]
        return F

    def body(self, F, a, b, heads, seg):
        def run(row=None):
            if a == 0:
                h, _, rot = ett.embedded(self.lm, F.ids, F.pos)
                for buf, new in zip(F.rot, rot): buf.copy_(new)
            else: h = F.h
            i = 0
            for l in range(a + 1, b + 1):
                h = self.layers[l - 1](h, **F.kws[l - 1])
                if l in heads: seg.check[i].copy_(CHECK[0](batch_logits(self.heads, l, h, F.idx, F.rows) + F.mask)); i += 1
            if b < len(self.layers): F.h.copy_(h)
        return run

    @torch.inference_mode()
    def capture(self, F, steps):
        G = self.G
        for a, b, heads in dict.fromkeys(steps):
            if (a, b, heads) in F.segs: continue
            seg = F.segs[(a, b, heads)] = SimpleNamespace(check=torch.zeros(len(heads), F.n, 2, device=F.h.device), graph=None)
            seg.run = self.body(F, a, b, heads, seg)
            key = ("batch", F.n, F.Lb, a, b, heads)
            G.pending[key], G.eager_runs[key] = (seg.run, F.ids), 1
            G.capture_pending()
            if key in G.graphs: seg.graph = G.graphs.pop(key)[0]; seg.run = seg.graph.replay
            else: self.failed[key] = G.failed.pop(key)[0]

    def start(self, b):
        self.F = F = self.bufs[(b.n, b.Lb)]
        F.ids.copy_(b.ids); F.pos.copy_(b.pos); F.idx.copy_(b.idx); F.mask.copy_(b.mask)

    def advance(self, a, b, heads):
        seg = self.F.segs[(a, b, heads)]
        seg.run()
        return seg.check

    def keep(self, sel):
        old, sel = self.F, torch.tensor(sel, device=self.F.h.device)
        self.F = F = self.bufs[(len(sel), old.Lb)]
        F.h.copy_(old.h[sel]); F.idx.copy_(old.idx[sel]); F.mask.copy_(old.mask[sel])
        for buf, r in zip(F.rot, old.rot): buf.copy_(r[sel] if r.shape[0] == old.n and r.dim() >= 2 else r)


@torch.inference_mode()
def run_batch(ex, b, rule, L, drop, sizes):
    """One batch through the exit loop, the host reading each stretch's checks before it queues the next.
    -> (exit layer per row, answer per row, layer-rows run, host reads). `sizes` are the batch sizes ex can shrink to."""
    n = b.n
    ex.start(b)
    arg, top = [[0] * L for _ in range(n)], [[0.0] * L for _ in range(n)]
    exit_l, slots, left, work = [0] * n, list(range(n)), n, 0    # slots: the request in each row of the running batch
    for reads, (a, e, heads) in enumerate(rule.steps, 1):
        rows = ex.advance(a, e, heads).tolist()                  # the host waits for the GPU here
        work += (e - a) * len(slots)
        for i, l in enumerate(heads):
            for s, (t, ans) in zip(slots, rows[i]):
                if not exit_l[s]: top[s][l - 1], arg[s][l - 1] = t, int(ans)
        for s in slots:
            if not exit_l[s] and (e == L or rule.fires(e, arg[s][:e], top[s][:e])): exit_l[s] = e; left -= 1
        if not left: break
        if drop:
            size = min(x for x in sizes if x >= left)
            if size < len(slots):
                go = [i for i, s in enumerate(slots) if not exit_l[s]]
                go += [i for i, s in enumerate(slots) if exit_l[s]][:size - left]   # rows that have exited fill the spare slots
                ex.keep(go); slots = [slots[i] for i in go]
    return exit_l, [arg[s][exit_l[s] - 1] for s in range(n)], work, reads


def make_batches(qs, B, order, pad_id, options, bucket):
    """The next B requests of `order` at a time -> batches with their padded rows on the GPU."""
    out = []
    for i in range(0, len(order) - B + 1, B):
        group = [qs[j] for j in order[i:i + B]]
        Lb = bucket(max(q.ids.shape[1] for q in group))
        pad = lambda x, value: torch.nn.functional.pad(x[0], (0, Lb - x.shape[1]), value=value)
        mask = torch.zeros(B, options, device=group[0].ids.device)
        for r, q in enumerate(group): mask[r, len(q.idx) - 1:] = -torch.inf
        out.append(SimpleNamespace(n=B, Lb=Lb, which=order[i:i + B], encs=[q.enc for q in group], mask=mask,
                                   ids=torch.stack([pad(q.ids, pad_id) for q in group]), pos=torch.stack([pad(q.pos, 0) for q in group]),
                                   idx=torch.stack([torch.cat([q.idx, q.idx[:1].expand(options - len(q.idx) + 1)]) for q in group])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-sizes", default="4,16,64")
    ap.add_argument("--n", type=int, default=0, help="requests of the split (0 = all)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rules", default=RULES, help="comma-separated rule families of exit_timing_torch.py; 'full' is always timed")
    ap.add_argument("--gate-settings", default="", help="comma-separated extra settings of the every-head learned gate, e.g. 0.9915 (the sparse gate's zero-disagreement setting), so the two gates can be compared at one setting")
    ap.add_argument("--sparse-gate", type=int, default=1, help="1 = also the gate over the few heads in EXIT_OUT/sparse_gate.json, if the file is there")
    ap.add_argument("--split", default="heldout", help="heldout, familiar, or the NAME of --split-file")
    ap.add_argument("--split-file", default="", help="NAME=path.jsonl: the split NAME read from that file, as in exit_timing_torch.py (hpc/batched.sbatch puts the freeze guard before a test split)")
    ap.add_argument("--few-threshold", default="", help="semicolon-separated names (the names hold commas) in EXIT_OUT/sparse_simple.json of threshold rules with few checks to time, e.g. 'threshold, own heads' (#71)")
    ap.add_argument("--few-entropy", default="", help="the same for entropy rules, e.g. \"entropy, gate's heads\": every check then returns 1 - entropy, so only with --rules full")
    ap.add_argument("--unseen", type=int, default=0, help="1 = also the gate tuned with tasks left out, EXIT_OUT/unseen_gate.json")
    ap.add_argument("--ways", default="wait,drop", help="wait, drop or both: how an exit rule leaves the batch")
    ap.add_argument("--rule-memory", type=int, default=0, help="1 = capture the graphs rule by rule and record each rule's graphs, capture seconds and GPU memory after it (#71)")
    ap.add_argument("--energy-seconds", type=float, default=0, help="after the timing, run each configuration back to back over the batches for at least this long and read the "
                    "GPU's energy (NVML counter, else nvidia-smi power samples): joules per request (#71); 0 = none")
    ap.add_argument("--seed", type=int, default=0, help="shuffles the requests into batches, and the configurations within a batch")
    ap.add_argument("--group", default="bucket", choices=("bucket", "mixed"), help="bucket = a batch holds requests of like length (the shuffled requests, "
                    "sorted by Kev's length bucket); mixed = the shuffled order as it is, so one long request pads its whole batch")
    ap.add_argument("--graphs", type=int, default=1)
    ap.add_argument("--eager", type=int, default=1, help="0 = CUDA graph rows only")
    ap.add_argument("--kev-serving", type=int, default=1, help="1 = add Kev's own batched full pass")
    ap.add_argument("--out", default="exit_timing_batched.json")
    args = ap.parse_args()
    sizes_B = [int(x) for x in args.batch_sizes.split(",")]
    saved, tuned, inputs = ett.read_inputs()

    from kev.api import SystemOneRequest, to_record
    from kev.checkpoint import Checkpoint, LoadOptions, fused_available, is_hub_id
    from kev.cuda_graphs import CudaGraphs, bucket
    from kev.model import rows_of
    device = torch.device("cuda")
    ck = Checkpoint(MODEL)
    tok, m = ck.load(str(device), LoadOptions(dtype=torch.bfloat16, fused=fused_available(), temperature=1.0))
    lm = m.lm
    L = len(lm.layers)
    inputs |= {"layers": L, "model_revision": Path(ck.path).name if is_hub_id(MODEL) else None, "base": ck.meta.base}
    G = CudaGraphs(lm, m.pad_id)
    if args.kev_serving: m.graphs = G
    env = ett.environment(device, m, fused_available())
    print(json.dumps({"inputs": inputs, "environment": env}, indent=1), flush=True)
    sync = torch.cuda.synchronize

    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    attn = [i + 1 for i, kind in enumerate(lm.config.layer_types[:L]) if kind == "full_attention"]
    want = set(args.rules.split(",")) | {"full"}
    rules = [r for r in ett.make_rules(tuned, gate, L, attn, [float(x) for x in args.gate_settings.split(",") if x]) if r.family in want]
    if args.sparse_gate and (OUT / "sparse_gate.json").exists(): rules.append(ett.sparse_rule(json.loads((OUT / "sparse_gate.json").read_text()), L))
    if args.unseen: rules.append(ett.unseen_rule(json.loads((OUT / "unseen_gate.json").read_text())["rules"]["learned"], L))
    few = json.loads((OUT / "sparse_simple.json").read_text()) if args.few_threshold or args.few_entropy else {}
    if args.few_threshold: rules += ett.few_rules({k: few[k] for k in args.few_threshold.split(";")}, L)
    if args.few_entropy:
        if [r.family for r in rules] != ["full"]: raise SystemExit("--few-entropy reads the entropy in every check: only with --rules full and no other rule")
        rules += ett.few_rules({k: few[k] for k in args.few_entropy.split(";")}, L, "entropy"); CHECK[0] = batch_entropy_check
        ett.Heads.check = staticmethod(ett.entropy_check)          # the one-at-a-time reference reads the entropy too
    heads = ett.Heads(lm.norm, saved | {L - 1: m.head.state_dict()}, device)
    eager1 = ett.Eager(lm, heads)

    def encode(row):
        rec, _ = to_record(SystemOneRequest.model_validate(row))
        enc = m.encode(tok, rec)
        S, Sp, (r,) = rows_of(enc)
        return SimpleNamespace(ids=torch.tensor([S + r["ids"]], device=device), pos=torch.tensor([Sp + r["pos"]], device=device),
                               idx=torch.tensor([len(S) + r["decide"], *[len(S) + o for o in r["opts"]]], device=device),
                               enc=enc, state=len(S), n=len(S) + len(r["ids"]))

    sets = ett.splits()
    if args.split_file:
        name, path = args.split_file.split("=", 1)
        assert name not in sets, "that name is a development split"
        sets[name] = list(ett.single_questions(Path(path)))[:ett.LIMIT]
    rows = sets[args.split]
    n_all = min(args.n, len(rows)) if args.n else len(rows)
    qs = [encode(rows[i]) for i in range(n_all)]
    keep = [i for i, q in enumerate(qs) if not ett.over_long(q.state, q.n)]
    qs = [qs[i] for i in keep]
    options = max(len(q.idx) for q in qs) - 1
    print(f"{args.split}: {len(qs)} requests, at most {options} options", flush=True)

    # One request at a time in the eager loop, unpadded: what every batched configuration is compared with.
    t_start = time.time()
    alone = {r.name: np.array([ett.blocking(eager1, q, r, L)[:2] for q in qs]) for r in rules}
    print(f"one request at a time, every rule: {time.time() - t_start:.0f}s", flush=True)

    report = {"backend": f"torch bf16 ({env.get('gpu')}), fused Triton kernels, heads fp32 on the GPU", "inputs": inputs, "environment": env,
              "reps": args.reps, "seed": args.seed, "group": args.group, "split": args.split, "questions": keep, "rules": [r.name for r in rules],
              "latency": "per batch, the median of its repetitions; garbage collector off while timing", "batch_sizes": {}}
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(qs)).tolist()
    execs = ([("eager", EagerBatch(lm, heads))] if args.eager else []) + ([("graphs", GraphBatch(lm, heads, G, options))] if args.graphs else [])
    for B in sizes_B:
        fits = order[:len(order) - len(order) % B]               # the requests left over are the last of the shuffled order, whatever their length
        if args.group == "bucket": fits = sorted(fits, key=lambda j: bucket(qs[j].ids.shape[1]))   # stable: shuffled within a bucket
        batches = make_batches(qs, B, fits, m.pad_id, options, bucket)
        if not batches: print(f"batch {B}: fewer than {B} requests, skipped", flush=True); continue
        used = [j for b in batches for j in b.which]
        cfgs = []                                                # (name, rule, way, kind, call)
        for kind, ex in execs:
            for r in rules:
                for way in (("wait",) if r.family == "full" else tuple(args.ways.split(","))):
                    cfgs.append((f"{r.name} | {way} | {kind}", r, way, kind,
                                 (lambda b, ex=ex, r=r, drop=way == "drop", s=ex.sizes(B): run_batch(ex, b, r, L, drop, s))))
        info = {"batches": len(batches), "requests": len(used), "left_over": len(qs) - len(used), "buckets": sorted({b.Lb for b in batches})}
        if args.graphs:
            t_start, gb = time.time(), dict(execs)["graphs"]
            count = lambda: sum(len(F.segs) for (n, _), F in gb.bufs.items() if n in gb.sizes(B))
            memory = {}
            for r in (rules if args.rule_memory else [None]):   # None: every rule at once, as before
                t_rule, before, failed = time.time(), count(), len(gb.failed)
                sync(); torch.cuda.reset_peak_memory_stats()
                for b in batches:
                    for n in gb.sizes(B):
                        F = gb.buffers(n, b)
                        gb.capture(F, [s for x in ([r] if r else rules) for s in x.steps if n == B or (s[0] > 0 and x.family != "full")])
                sync()
                if r: memory[r.name] = {"graphs": count() - before, "graphs_failed": len(gb.failed) - failed, "capture_seconds": round(time.time() - t_rule, 1),
                                        "gpu_memory_allocated_gb": round(torch.cuda.memory_allocated() / 2 ** 30, 3), "gpu_memory_reserved_gb": round(torch.cuda.memory_reserved() / 2 ** 30, 3),
                                        "gpu_memory_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}
            if memory:
                info["by_rule"] = memory                         # in capture order; a graph a rule shares with an earlier one counts for the earlier
                for name, x in memory.items(): print(f"batch {B}: {name}: {x}", flush=True)
            info |= {"gpu_memory_allocated_gb": round(torch.cuda.memory_allocated() / 2 ** 30, 3), "gpu_memory_reserved_gb": round(torch.cuda.memory_reserved() / 2 ** 30, 3)}
            info |= {"graphs": sum(len(F.segs) for (n, _), F in gb.bufs.items() if n in gb.sizes(B)), "graphs_failed": len(gb.failed),
                     "ladder": gb.sizes(B), "capture_seconds": round(time.time() - t_start)}
            print(f"batch {B}: {info['graphs']} graphs for sizes {gb.sizes(B)} and buckets {info['buckets']}, {len(gb.failed)} failed, {info['capture_seconds']}s", flush=True)
            if gb.failed: print(f"NOT GRAPHED, the first: {next(iter(gb.failed.items()))}", flush=True)
        kev = None
        if args.kev_serving and args.graphs:
            @torch.inference_mode()
            def kev(b):
                ps, _ = m.probs_batch(b.encs, [None] * b.n, [False] * b.n)
                return [L] * b.n, [int(p[0].argmax()) for p in ps], L * b.n, 1
            try:
                with torch.inference_mode():
                    for b in batches: kev(b)
                    G.capture_pending(); sync()
                info["kev_serving_graphs"] = G.stats()
                cfgs.append((f"{KEV_SERVING} | wait | graphs", None, "wait", "kev", kev))
            except Exception as err:                             # Kev's batched pass is a reference row, not a result: go on without it
                print(f"batch {B}: Kev's serving pass not timed: {type(err).__name__}: {err}", flush=True); info["kev_serving_error"] = str(err)
        for b in batches[:2]:                                    # warm-up
            for *_, call in cfgs: call(b)
        sync()
        ms = {name: np.zeros((len(batches), args.reps)) for name, *_ in cfgs}
        got = {name: [] for name, *_ in cfgs}
        gc.collect(); gc.disable(); t_start = time.time()
        try:
            for i, b in enumerate(batches):
                for j in rng.permutation(len(cfgs)):
                    name, *_, call = cfgs[j]
                    for k in range(args.reps):
                        sync(); t0 = time.perf_counter(); o = call(b); sync()
                        ms[name][i, k] = (time.perf_counter() - t0) * 1000   # until the GPU is idle: nothing is left queued in a blocking loop
                    got[name].append(o)
                gc.collect()
        finally:
            gc.enable()
        res = {}
        for name, r, way, kind, _ in cfgs:
            t = np.median(ms[name], 1)
            ex_l = np.array([l for o in got[name] for l in o[0]]); ans = np.array([a for o in got[name] for a in o[1]])
            full = f"full | wait | {'graphs' if kind == 'kev' else kind}"
            full_ans = np.array([a for o in got[full] for a in o[1]])
            row = {"ms_per_batch": round(float(t.mean()), 3), "ms_per_request": round(float(t.mean()) / B, 4), "requests_per_s": round(1000 * B / float(t.mean()), 1),
                   "speedup": round(float(np.median(ms[full], 1).mean() / t.mean()), 3),
                   "depth_work": round(sum(o[2] for o in got[name]) / (L * len(used)), 4), "depth_exit": round(float(ex_l.mean()) / L, 4),
                   "agree_vs_full": round(float((ans == full_ans).mean()), 4), "reads_per_batch": round(float(np.mean([o[3] for o in got[name]])), 2)}
            if r is not None:
                one = alone[r.name][used]
                row |= {"same_as_one_at_a_time": round(float(((ex_l == one[:, 0]) & (ans == one[:, 1])).mean()), 4),
                        "same_answer_as_one_at_a_time": round(float((ans == one[:, 1]).mean()), 4)}
            res[name] = row
        info["seconds"] = round(time.time() - t_start)
        if args.energy_seconds:                                  # each configuration alone, back to back over the batches, for at least that long
            for name, *_, call in cfgs:
                if name.endswith("| eager"): continue
                for b in batches[:2]: call(b)
                sync(); e0, done, t0 = energy_mj(), 0, time.perf_counter()
                sampler = PowerSampler() if e0 is None else None
                if sampler: sampler.__enter__()
                while time.perf_counter() - t0 < args.energy_seconds or done == 0:
                    for b in batches: call(b); done += b.n
                sync(); secs, e1 = time.perf_counter() - t0, energy_mj()
                if sampler: sampler.__exit__(None, None, None)
                joules = (e1 - e0) / 1000 if e0 is not None else (float(np.mean(sampler.watts)) * secs if sampler.watts else None)
                res[name] |= {"energy": {"method": "nvml energy counter" if e0 is not None else "nvidia-smi power, 50 ms samples",
                                         "seconds": round(secs, 2), "requests": done, "joules_per_request": None if joules is None else round(joules / done, 5),
                                         "mean_watts": None if joules is None else round(joules / secs, 1)}}
                print(f"  energy {name}: {res[name]['energy']}", flush=True)
            f = res["full | wait | graphs"].get("energy", {}).get("joules_per_request") if "full | wait | graphs" in res else None
            for name in res:
                e = res[name].get("energy")
                if e and f and e["joules_per_request"]: e["energy_vs_full"] = round(e["joules_per_request"] / f, 3)
        report["batch_sizes"][str(B)] = info | {"rows": res}
        print(f"\n== batch {B}: {len(batches)} batches, {len(used)} requests, {info['seconds']}s")
        print(f"  {'config':52s} {'ms/batch':>9s} {'req/s':>8s} {'x full':>7s} {'work':>6s} {'exit':>6s} {'agree':>6s} {'=alone':>7s} {'reads':>6s}")
        for name, *_ in cfgs:
            x = res[name]
            print(f"  {name:52s} {x['ms_per_batch']:9.3f} {x['requests_per_s']:8.1f} {x['speedup']:7.2f} {x['depth_work']:6.3f} {x['depth_exit']:6.3f} "
                  f"{x['agree_vs_full']:6.3f} {x.get('same_as_one_at_a_time', float('nan')):7.3f} {x['reads_per_batch']:6.2f}", flush=True)
        (OUT / args.out).write_text(json.dumps(report, indent=1))   # after every batch size: a later one that fails keeps the earlier ones
        if args.graphs:                                          # this size's buffers and graphs are not needed again
            gb.bufs.clear(); gc.collect(); torch.cuda.empty_cache()
    print(f"wrote {OUT / args.out}")


if __name__ == "__main__":
    main()
