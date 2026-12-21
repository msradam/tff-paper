"""A100 latency of the exit loop with its checks included: exit_timing.py's measurement in PyTorch on Kev's CUDA path
(bf16, the fused Triton kernels when flash-linear-attention is installed), batch 1, on the development questions (#8).

One run reads one folder. The model is EXIT_MODEL (a Hub id and revision, as exit_heads.py reads it; default Kev-0.8B at the
pilot revision) and every input comes from EXIT_OUT (default results/): the heads exit_heads.py trained there
(exit_heads.pt), its per-layer answers (exit_heads_preds.npz) and the settings gate_rules.py tuned to 99% on familiar
tasks (gate_rules.json). The layer count comes from the loaded model, so Kev-4B and Kev-9B (32 layers) run as Kev-0.8B (24)
does. The run stops before timing if the heads, the answers or the folder's exit_heads.json belong to another model or
another EXIT_LIMIT. The output goes to the same folder and records it, the Hub commit the weights resolved to and each
input file's sha256.

The loop is transformers' Qwen3_5TextModel.forward unrolled: the same embedding, masks and rotary positions, then one
decoder layer at a time, with the exit head (fp32, on the GPU) read at the layers a rule can use. A rule is a list of
stretches of layers (Rule.steps): the loop queues a stretch with its heads, the host reads them, and the rule decides.
The default configurations are those of #8: the full model, the full model with a check after every layer, the tuned
fixed layer, the threshold and the learned gate. A family with no setting in gate_rules.json (it never reached 99% on
familiar tasks) is not timed, and the output says so.

Two more default rows read the GPU only right after the full-attention layers (every fourth layer, taken from the model's
config: 5 reads before the last layer on Kev-0.8B in place of 23, 7 in place of 31 on Kev-4B and 9B): threshold@attn and
learned@attn, the same rules with the same tuned settings.
- The threshold reads one head per check, so its heads run at those layers only.
- The learned gate's inputs span the layers in between (the last three layers' top probabilities, how many layers the
  answer has held, the best probability so far). Its head therefore still runs after every layer, on the GPU, and the
  host reads the skipped layers' checks together with the full-attention layer's. Its decision there is the every-layer
  gate's decision at that layer: it saves host reads, not head evaluations.
The offline simulation of both is the every-layer rule allowed to fire only at those layers.

On CUDA with the fused kernels there is one more row, "full, Kev
serving": Kev's own fastest full pass (kev.cuda_graphs: the fused kernels replayed as CUDA graphs, a state pass then a
question pass, no cached state), so the exit rules are also compared with the full model as Kev would serve it, not only
with our layer-by-layer loop. Its graphs are captured before timing, after one eager pass over every question.

A check is two numbers per layer, the head's answer and its top probability, both computed on the GPU.
- blocking: the host reads them with .tolist() after each stretch, which waits for the GPU.
- pipelined: they are copied to pinned host memory without blocking and a CUDA event marks the copy; the host queues
  the next stretch and its heads before it waits for the last one's event, so a fired exit leaves one stretch of work in
  flight. This is the CUDA form of exit_timing.py's mx.async_eval. The full model and the fixed layer are one stretch, so
  they have nothing to run ahead of.
Each run records the time to the answer and the time until the GPU is idle.

Both development splits are timed by default (heldout = the new tasks, familiar). Each question runs every configuration,
interleaved in a fresh random order per question so drift and position hit them alike, --reps times with Python's garbage
collector off (it collects between questions, off the clock). A question's latency is the median of its repetitions, and
every repetition is in the .npz. Each row also reports how many times the host read the GPU per question (syncs) and its
speedup against the eager full pass and against Kev's serving pass, each as the ratio of the two means and as the mean of
the per-question ratios. A question too long for Kev's graphed passes (kev.cuda_graphs' bucket limits) is dropped from
every configuration before any timing, and the output lists it.

Every exit layer is compared with the offline simulation on the folder's exit_heads_preds.npz and, when the folder holds
them and a run covers the whole split, with the M5 Pro's exits in exit_timing_m5pro_r1.npz (only results/ does: those
exits belong to the pilot heads). Before timing, the unrolled loop is checked against the model's own forward pass, and
the loop's decisions against the offline simulation on made-up answers (self_check, no model).

On CUDA with the fused kernels every rule is also timed as CUDA graphs (the rows ending in "| graphs", class Segments):
each stretch of layers between two host reads is one graph per length bucket, its exit heads included, so a stretch is
one launch where the eager loop issues every kernel from Python. Rows are right-padded to Kev's buckets, which is exact
for a causal model up to rounding. A rule that reads after every layer replays one graph per layer, one that reads after
the full-attention layers one graph per four layers, the full model one graph. Every graph is captured before the clock
starts. Then, for every question and rule, the graph loop is run against the eager loop (check_graphs): against the eager
loop on the same padded row a different exit layer or answer stops the run; against the eager loop as timed, on the
unpadded row, it stops the run too unless --padding-flips allows that many, and the output lists them. Both largest
absolute logit differences are reported. A stretch whose capture fails runs eagerly from the same buffers: the run says
so, lists it with its layer types, and its rows count the stretches not graphed.

--profile times nothing above. On 30 sampled questions of the first split (--n for another count) it says where one
eager pass's time goes (profile()): the host time spent issuing kernels against the kernels' own GPU time and count
(torch.profiler), per layer by type (Gated DeltaNet, full attention), the exit head, the wait at each blocking read, an
empty host round trip, Kev's graph replay of the same questions, and the same pass replayed as one CUDA graph and as one
graph per layer. Its last line answers whether the eager loop is limited by kernel launches or by GPU compute.

Run from this directory (on the A100: sbatch hpc/timing.sbatch, see docs/running-the-code.md):
    python exit_timing_torch.py --n 30 --sample --out exit_timing_a100_small.json     # a small sample first
    python exit_timing_torch.py --profile                                             # -> exit_timing_a100_profile.json
    python exit_timing_torch.py --seed 1 --out exit_timing_a100_r1.json               # every question of both splits
    EXIT_MODEL=jaredpalmer/kev-4b@v1.0 EXIT_OUT=results/a100/kev-4b python exit_timing_torch.py --n 30 --sample
It also runs on a Mac (--device mps or cpu, the reference DeltaNet kernels): slow, and only good for checking the exits.
"""
import argparse, datetime, gc, hashlib, json, math, os, platform, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "ext" / "kev"))
import gate_rules as g  # noqa: E402
from exit_heads import LIMIT, MODEL, single_questions, splits  # noqa: E402

OUT = g.OUT   # EXIT_OUT as gate_rules.py and exit_heads.py read it: one folder for the heads, the answers, the settings and the timings
INPUTS = ("exit_heads.pt", "exit_heads_preds.npz", "gate_rules.json")
FAMILIES = ("full", "full + checks", "fixed", "threshold", "threshold@attn", "patience", "patience+threshold", "learned", "learned@attn")
DEFAULT_RULES = "full,full + checks,fixed,threshold,learned,threshold@attn,learned@attn"
KEV_SERVING = "full, Kev serving"


# ---------------------------------------------------------------- rules

def gate_logit(l, arg, top, w, b):
    """The learned gate's logit at layer l (1-based) from the answers and top probabilities of layers 1..l: one row of
    gate_rules.features() times the gate's weights `w` (a list), in plain Python because the loop runs it between two
    layers. The row's one-hot layer column picks w[8 + l - 1]."""
    i = l - 1
    prev = lambda x, k: x[max(i - k, 0)]
    run = 1
    while run < 8 and i - run >= 0 and arg[i - run] == arg[i]: run += 1
    same1, same2 = float(arg[i] == prev(arg, 1)), float(arg[i] == prev(arg, 2))
    cols = (top[i], prev(top, 1), prev(top, 2), same1, same2, run / 8, max(top[:l]), top[i] * same1)
    return sum(c * x for c, x in zip(cols, w)) + w[8 + i] + b


class Rule:
    """A rule as the loop runs it. The exit head runs after the layers in `heads`; after each layer in `syncs` the host
    reads every head computed since its last read and asks fires(l, arg, top), given the answers and top probabilities of
    layers 1..l (zeros where no head ran). `steps` says the same as stretches: (a, b, heads) queues layers a+1..b, then
    the host reads. `key` names the rule's fire matrix in gate_rules.rules(), for the offline simulation."""

    def __init__(self, name, heads, syncs, fires, key=None):
        self.name, self.family, self.fires, self.key = name, name.split(" (")[0], fires, key
        syncs = sorted(set(syncs))
        assert set(syncs) <= set(heads), name                    # a decision at layer l reads layer l's head
        self.steps = [(a, b, tuple(l for l in range(a + 1, b + 1) if l in heads)) for a, b in zip([0] + syncs[:-1], syncs)]


def make_rules(tuned, gate, L, attn, extra=()):
    """Every rule the loop can time on an L-layer model whose full-attention layers are `attn` (1-based), with the settings
    in `tuned` (gate_rules.json's tuned_familiar_0.99; a family that never reached the target there is left out). An
    "@attn" rule is the rule before it, read by the host only after the full-attention layers at or past its minimum
    layer: the threshold needs no other head, the learned gate keeps a head at every layer because its features do.
    `extra` adds the learned gate at other settings (--gate-settings), timed with CUDA graphs only."""
    at = lambda first: [l for l in attn if l >= first] + [L]
    never, every = (lambda l, a, t: False), (lambda first: range(first, L + 1))
    run_len = lambda arg: next((n for n in range(1, len(arg)) if arg[-1 - n] != arg[-1]), len(arg))
    s = {f: tuple(r["setting"]) if isinstance(r["setting"], list) else r["setting"] for f, r in tuned.items()}
    rules = [Rule("full", [L], [L], never), Rule("full + checks", every(1), every(1), never)]
    if "fixed" in s:
        rules.append(Rule(f"fixed ({s['fixed']})", [s["fixed"]], [s["fixed"]], lambda l, a, t: True, ("fixed", s["fixed"])))
    if "threshold" in s:
        t_t, t_m = s["threshold"]
        over = lambda l, a, t: t[-1] >= t_t
        rules.append(Rule(f"threshold ({t_t}, {t_m})", every(t_m), every(t_m), over, ("threshold", s["threshold"])))
        rules.append(Rule(f"threshold@attn ({t_t}, {t_m})", at(t_m), at(t_m), over, ("threshold", s["threshold"])))
    if "patience" in s:
        p_k, p_m = s["patience"]
        rules.append(Rule(f"patience ({p_k}, {p_m})", every(max(1, p_m - p_k)), every(p_m), lambda l, a, t: run_len(a) >= p_k + 1,
                          ("patience", s["patience"])))
    if "patience+threshold" in s:
        pt_k, pt_t, pt_m = s["patience+threshold"]
        rules.append(Rule(f"patience+threshold ({pt_k}, {pt_t}, {pt_m})", every(max(1, pt_m - pt_k)), every(pt_m),
                          lambda l, a, t: run_len(a) >= pt_k + 1 and t[-1] >= pt_t, ("patience+threshold", s["patience+threshold"])))
    if "learned" in s:
        w, b = gate.lin.weight.detach()[0].tolist(), gate.lin.bias.item()
        if len(w) != 8 + L: raise SystemExit(f"the learned gate was fit on {len(w) - 8}-layer answers, the model has {L} layers")
        tau = next((x for x in np.linspace(0.5, 0.995, 34) if round(float(x), 3) == s["learned"]), s["learned"])   # the exact grid float g.rules used
        sure = lambda l, a, t: 1 / (1 + math.exp(-gate_logit(l, a, t, w, b))) >= tau
        rules.append(Rule(f"learned ({s['learned']})", every(1), every(1), sure, ("learned", s["learned"])))
        rules.append(Rule(f"learned@attn ({s['learned']})", every(1), at(1), sure, ("learned", s["learned"])))
        for x in extra:
            rules.append(Rule(f"learned ({x})", every(1), every(1), lambda l, a, t, x=x: 1 / (1 + math.exp(-gate_logit(l, a, t, w, b))) >= x, ("learned", x)))
            rules[-1].graphs_only = True
    return rules


def sparse_rule(sp, L, family="sparse gate"):
    """The gate over a few exit heads from sims/sparse_gate.py (sparse_gate.json): heads and host reads only at its layers
    and the last, its inputs computed over those layers in order. Timed with CUDA graphs only."""
    S, w, b, tau = sp["heads"], sp["weights"], sp["bias"], sp["setting"]

    def sure(l, a, t):
        if l not in S: return True                               # the last layer answers
        k = S.index(l) + 1
        return 1 / (1 + math.exp(-gate_logit(k, [a[x - 1] for x in S[:k]], [t[x - 1] for x in S[:k]], w, b))) >= tau
    heads = '-'.join(map(str, S)) if family == "sparse gate" else f"{S[0]}-{S[-1]}"          # a gate from a minimum layer: its first and last head
    r = Rule(f"{family} ({heads}; {tau})", S + [L], S + [L], sure, (family, tau))
    r.graphs_only = True
    return r


def sparse_fire(sp, arg, top):
    """The sparse gate's fire matrix [Q, L] for the offline simulation: false wherever it has no head."""
    cols = [x - 1 for x in sp["heads"]] + [arg.shape[1] - 1]
    X = g.features(arg[:, cols], top[:, cols])
    fire = np.zeros(arg.shape, bool)
    fire[:, cols] = 1 / (1 + np.exp(-(X @ np.array(sp["weights"], np.float32) + sp["bias"]))) >= sp["setting"]
    return fire


def unseen_rule(e, L):
    """The gate with few checks whose heads, weights and setting sims/unseen_gate.py tuned on tasks the exit heads had not seen."""
    r = sparse_rule(e, L)
    r.name, r.key = r.name.replace("sparse gate", "unseen-task gate"), ("unseen-task gate", e["setting"])
    return r


def few_rules(few, L, kind="threshold"):
    """The threshold or entropy rule (`kind`) with few checks, from sims/sparse_simple.py (sparse_simple.json): on the head layers its own search
    chose, and on the sparse gate's. Heads and host reads only at those layers and the last. Timed with CUDA graphs only."""
    rules = []
    for name, r in few.items():
        if not name.startswith(kind): continue
        S, s = sorted(r["heads"]), r["setting"] if kind == "threshold" else round(1 - r["setting"], 6)   # entropy_check's number, 1 - entropy
        rules.append(Rule(f"few-check {name.replace(', ', ' on ')} ({'-'.join(map(str, S))}; {s})", S + [L], S + [L],
                          lambda l, a, t, s=s: t[-1] >= s, ("few-check", name)))
        rules[-1].graphs_only = True
    return rules


def offline_exit(rule, fire, arg):
    """The offline simulation's exit layer per question: the first layer the host reads at (rule.steps) where the rule's
    fire matrix from gate_rules.rules() is true, else the last layer."""
    reads = np.zeros(arg.shape[1], bool); reads[[b - 1 for _, b, _ in rule.steps]] = True
    return g.exits(arg, fire & reads)[0] + 1


# ---------------------------------------------------------------- the loop

def embedded(lm, ids, pos):
    """Qwen3_5TextModel.forward's embedding and rotary tables -> (hidden states, text positions, rotary tables). No host
    read, so a CUDA graph can hold it."""
    h = lm.embed_tokens(ids)
    position_ids = pos[None, ...].expand(4, pos.shape[0], -1)
    return h, position_ids[0], lm.rotary_emb(h, position_ids[1:])


def unrolled(lm, ids, pos):
    """Qwen3_5TextModel.forward up to its layer loop -> (hidden states, the keyword arguments every layer gets by type).
    Building the masks reads the GPU (transformers checks on the host that no token is masked)."""
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    h, text_pos, rot = embedded(lm, ids, pos)
    mask = dict(config=lm.config, inputs_embeds=h, attention_mask=torch.ones_like(ids), past_key_values=None, position_ids=text_pos)
    masks = {"full_attention": create_causal_mask(**mask), "linear_attention": create_recurrent_attention_mask(**mask)}
    kw = {t: dict(position_embeddings=rot, attention_mask=m, position_ids=text_pos, past_key_values=None, use_cache=None) for t, m in masks.items()}
    return h, [kw[t] for t in lm.config.layer_types[:len(lm.layers)]]


class Heads:
    """Every layer's exit head on the GPU in fp32, from exit_heads.pt plus the model's own head for the last layer."""

    ROWS = 65                                                    # the merged head's scratch rows: <decide> and up to 64 options

    def __init__(self, norm, saved, device, merged=False):
        self.norm, self.merged = norm, merged
        self.W = {l + 1: tuple(sd[k].float().to(device) for k in ("q.weight", "q.bias", "k.weight", "k.bias")) for l, sd in saved.items()}
        self.scale = 1 / math.sqrt(self.W[1][0].shape[0])
        if merged: self.merge(device)

    def merge(self, device):
        """The same head in fewer kernels (--merged-head). The norm is x / |x| times a gain per dimension, so the gain,
        the biases and the scale are folded into two matrices that act on [x / |x|, 1]: one row gather, one norm, one
        divide, three matrix products. The softmax and the max move to the host (host_check), so check() hands the
        logits on. It differs from plain() in the last bits only: that one rounds the normed states to the model's dtype
        before it projects them, and adds the norm's eps (1e-6) under the root."""
        if type(self.norm).__name__ != "Qwen3_5RMSNorm": raise SystemExit(f"--merged-head folds Qwen3_5RMSNorm's gain into the head; the model's final norm is {type(self.norm).__name__}")
        d = self.norm.weight.numel()
        gain = ((1 + self.norm.weight.float()) * math.sqrt(d)).to(device)
        self.M = {l: (torch.cat([qw * gain, qb[:, None]], 1).contiguous(), (torch.cat([kw * gain, kb[:, None]], 1) * self.scale).T.contiguous())
                  for l, (qw, qb, kw, kb) in self.W.items()}
        self.X = torch.ones(self.ROWS, d + 1, device=device)       # [x / |x|, 1] per row; the last column stays 1
        self.check = lambda z: z[None]
        h = torch.randn(1, 40, d, generator=torch.Generator().manual_seed(0)).to(device, self.norm.weight.dtype)
        idx = torch.tensor([39, 3, 11, 17, 30], device=device)
        for l in (1, max(self.W)):
            ref, got = self.plain(l, h, idx), self.logits(l, h, idx)
            gap = float((ref - got).abs().max() / ref.abs().max())
            if not gap < 2e-2: raise SystemExit(f"the merged head does not reproduce the head at layer {l}: relative gap {gap:.2e}")
        print(f"merged head: reproduces the head on random states, largest relative logit gap {gap:.1e} at the last layer", flush=True)

    def plain(self, l, h, idx):
        x = self.norm(h[0, idx]).float()
        qw, qb, kw, kb = self.W[l]
        return ((x[1:] @ kw.T + kb) @ (x[0] @ qw.T + qb)) * self.scale

    def logits(self, l, h, idx, out=None):
        """Layer l's option logits from hidden states h, read at idx = the <decide> position then each option's closing token."""
        if not self.merged: return self.plain(l, h, idx)
        n = idx.shape[0]; assert n <= self.ROWS, n
        x = h[0].index_select(0, idx).float()
        X = self.X[:n]
        torch.div(x, torch.linalg.vector_norm(x, dim=-1, keepdim=True), out=X[:, :-1])
        Wq, WkT = self.M[l]
        return torch.mv(torch.mm(X[1:], WkT), torch.mv(Wq, X[0]), out=out)

    @staticmethod
    def check(z):
        """-> [[top probability, answer]]: the two numbers the host reads."""
        top, arg = torch.softmax(z, 0).max(0)
        return torch.stack([top, arg.float()])[None]


def host_check(row):
    """[top probability, answer] of one row of option logits: the softmax and the max that the merged head leaves to the host."""
    m = max(row)
    return [1 / sum(math.exp(x - m) for x in row), row.index(m)]


def pairs(ex, rows, heads=()):
    """A stretch's rows as [top probability, answer]. The merged head sends each head's option logits, a question's real
    options first (ex.host_k of them), and the host does the rest. With no head in the graphs (NoHead) the rows read are
    blank, and the recorded checks of the stretch's `heads` stand in for them."""
    rec = getattr(ex, "rec", None)
    if rec is not None: return [rec[l] for l in heads]
    k = getattr(ex, "host_k", None)
    return rows if k is None else [host_check(r[:k]) for r in rows]


def entropy_check(z):
    """-> [[1 - entropy / log(options), answer]]: Heads.check for the entropy rule (--few-entropy), still two numbers to read.
    An option the graph loop masks out has logit -inf, adds no entropy and is not counted."""
    p = torch.softmax(z, 0)
    return torch.stack([1 - torch.special.entr(p).sum() / torch.log(torch.isfinite(z).sum()), p.argmax().float()])[None]


class Eager:
    """The loop as transformers runs it: one call per decoder layer, the heads between them. advance() queues a stretch
    and returns its checks, one row per head, still on the GPU; `z` keeps the stretch's logits."""

    def __init__(self, lm, heads):
        self.lm, self.layers, self.heads = lm, list(lm.layers), heads

    def start(self, q):
        self.idx = q.idx
        self.host_k = len(q.idx) - 1 if self.heads.merged else None
        self.h, self.kws = unrolled(self.lm, q.ids, q.pos)

    def advance(self, a, b, heads):
        out, self.z = [], []
        for l in range(a + 1, b + 1):
            self.h = self.layers[l - 1](self.h, **self.kws[l - 1])
            if l in heads: self.z.append(self.heads.logits(l, self.h, self.idx)); out.append(self.heads.check(self.z[-1]))
        return out[0] if len(out) == 1 else torch.cat(out)


class Recorded:
    """Per-layer checks ({layer: [top, answer]}) replayed in place of a model, so the loop's decisions can be run alone."""

    def __init__(self, checks):
        self.checks = checks

    def start(self, q): pass

    def advance(self, a, b, heads):
        return torch.tensor([self.checks[l] for l in heads])


class Checks:
    """How the host reads a stretch's checks without waiting for the work queued after them: send() copies them to pinned
    host memory without blocking and a CUDA event marks the copy, read() waits for that event only."""

    def __init__(self, device, L, width=2):
        self.cuda = device.type == "cuda"
        if self.cuda:
            self.pinned = torch.empty(L + 1, L, width, dtype=torch.float32).pin_memory()
            self.events = [torch.cuda.Event() for _ in range(L + 1)]

    def send(self, b, check):
        if not self.cuda: return check                           # no events off CUDA: the read below is the wait
        n, w = check.shape
        self.pinned[b, :n, :w].copy_(check, non_blocking=True)
        self.events[b].record()
        return b, n, w

    def read(self, handle):
        if not self.cuda: return handle.tolist()
        b, n, w = handle
        self.events[b].synchronize()                             # waits for this stretch's copy only, not for the stretch queued after it
        return self.pinned[b, :n, :w].tolist()


@torch.inference_mode()
def blocking(ex, q, rule, L):
    """One request through the exit loop, the host reading each stretch's checks before it queues the next
    -> (exit layer, answer, host reads)."""
    ex.start(q)
    arg, top = [0] * L, [0.0] * L
    for n, (a, b, heads) in enumerate(rule.steps, 1):
        rows = pairs(ex, ex.advance(a, b, heads).tolist(), heads)   # the host waits for the GPU here
        for l, (t, ans) in zip(heads, rows): top[l - 1], arg[l - 1] = t, int(ans)
        if b == L or rule.fires(b, arg[:b], top[:b]): return b, arg[b - 1], n


@torch.inference_mode()
def pipelined(ex, q, rule, L, checks):
    """Like blocking(), but each stretch is queued before the host reads the one before it."""
    ex.start(q)
    arg, top = [0] * L, [0.0] * L

    def decide(b, heads, handle):
        for l, (t, ans) in zip(heads, pairs(ex, checks.read(handle), heads)): top[l - 1], arg[l - 1] = t, int(ans)
        return b == L or rule.fires(b, arg[:b], top[:b])

    last = None                                                  # the stretch queued but not read yet
    for n, (a, b, heads) in enumerate(rule.steps):
        handle = checks.send(b, ex.advance(a, b, heads))
        if last and decide(*last): return last[0], arg[last[0] - 1], n
        last = (b, heads, handle)
    decide(*last)
    return last[0], arg[last[0] - 1], len(rule.steps)


class Segments:
    """The exit loop as CUDA graphs: each stretch of layers between two host reads (Rule.steps) is one graph per length
    bucket, its exit heads included. Kev serves this way because at these lengths a pass is bound by kernel launches,
    and a replay issues a stretch's kernels in one call.

    A row is right-padded to kev.cuda_graphs.bucket(its length) with no mask: the model is causal, so pads after the last
    real token cannot reach a real token, and the layers run as in the eager loop (same kernels, SDPA's causal path). A
    bucket owns fixed buffers that its graphs read and write: the row (token ids, positions, readout positions), the option
    mask (the head scores as many options as the longest question has, and -inf hides the ones a question lacks), the hidden
    state handed from one stretch to the next, the rotary tables, and per stretch its checks and logits. start() copies a
    question's row in, advance() replays one stretch.

    The graphs are captured through Kev's CudaGraphs (capture_pending): its memory pool and capture stream, a warm-up pass
    before each capture, and its handling of a capture that fails. A stretch whose capture fails runs eagerly from the
    same buffers, and `failed` says why. With bare=True no graph holds a head (NoHead)."""

    def __init__(self, lm, heads, graphs, pad_id, options, bare=False):
        self.lm, self.layers, self.heads, self.G, self.pad_id, self.options, self.bare = lm, list(lm.layers), heads, graphs, pad_id, options, bare
        self.buckets, self.failed = {}, {}

    @torch.inference_mode()
    def prepare(self, q):
        """Give q its bucket, its padded row and option mask on the GPU (q.row, q.mask) and the same padded row as the eager
        loop takes it (q.padded); a new bucket gets its buffers."""
        from kev.cuda_graphs import bucket
        n, k = q.ids.shape[1], len(q.idx) - 1
        Lb = q.bucket = bucket(n)
        pad = lambda x, value: torch.nn.functional.pad(x[0], (0, Lb - n), value=value)
        q.row = torch.cat([pad(q.ids, self.pad_id), pad(q.pos, 0), q.idx, q.idx[:1].expand(self.options - k)])   # a missing option reads the <decide> position
        q.mask = torch.zeros(self.options, device=q.row.device); q.mask[k:] = -torch.inf
        q.padded = SimpleNamespace(ids=q.row[None, :Lb], pos=q.row[None, Lb:2 * Lb], idx=q.idx)
        if Lb in self.buckets: return
        B = self.buckets[Lb] = SimpleNamespace(row=q.row.clone(), mask=q.mask.clone(), segs={})
        B.ids, B.pos, B.idx = B.row[None, :Lb], B.row[None, Lb:2 * Lb], B.row[2 * Lb:]
        h, kws = unrolled(self.lm, B.ids, B.pos)                 # the layers' arguments as the eager loop builds them, once: no row of a bucket is masked
        B.h, B.rot = h.clone(), tuple(r.clone() for r in kws[0]["position_embeddings"])
        B.kws = [dict(kw, position_embeddings=B.rot) for kw in kws]

    def body(self, B, a, b, heads, seg):
        """What one graph holds: layers a+1..b from the bucket's hidden state back into it, their heads' logits and checks
        into seg's buffers. No host read, and nothing it allocates outlives it."""
        def run(row=None):                                       # capture_pending passes the input buffer; it is B.row already
            if a == 0:
                h, _, rot = embedded(self.lm, B.ids, B.pos)
                for buf, new in zip(B.rot, rot): buf.copy_(new)
            else: h = B.h
            i = 0
            for l in range(a + 1, b + 1):
                h = self.layers[l - 1](h, **B.kws[l - 1])
                if l in heads and not self.bare:
                    if self.heads.merged: self.heads.logits(l, h, B.idx, out=seg.z[i])   # no mask and no check on the GPU: the host reads the real options' logits
                    else:
                        z = self.heads.logits(l, h, B.idx) + B.mask
                        seg.z[i].copy_(z); seg.check[i].copy_(self.heads.check(z)[0])
                    i += 1
            if b < len(self.layers): B.h.copy_(h)
        return run

    @torch.inference_mode()
    def capture(self, steps):
        """One graph per stretch in `steps` and bucket. Each is taken out of Kev's store as soon as it is captured, so the
        store's limit (GRAPHS_KEPT, least recently used evicted) never costs Kev's own graphs or ours."""
        G, kept = self.G, self.G.stats()["kept"]
        for Lb, B in self.buckets.items():
            for a, b, heads in dict.fromkeys(steps):
                if (a, b, heads) in B.segs: continue
                seg = B.segs[(a, b, heads)] = SimpleNamespace(check=torch.zeros(len(heads), 2, device=B.h.device),
                                                              z=torch.zeros(len(heads), self.options, device=B.h.device), graph=None)
                seg.run = self.body(B, a, b, heads, seg)
                key = ("exit, no head" if self.bare else "exit", Lb, a, b, heads)
                G.pending[key], G.eager_runs[key] = (seg.run, B.row), 1
                G.capture_pending()
                if key in G.graphs: seg.graph = G.graphs.pop(key)[0]; seg.run = seg.graph.replay
                else: self.failed[key] = G.failed.pop(key)[0]
        if G.stats()["kept"] != kept: raise SystemExit("capturing the exit loop's graphs changed how many graphs Kev keeps (kev.cuda_graphs.GRAPHS_KEPT)")

    def not_graphed(self, rule):
        """How many of `rule`'s stretches, over all buckets, run eagerly because their capture failed."""
        return sum(B.segs[step].graph is None for B in self.buckets.values() for step in rule.steps)

    def start(self, q):
        self.B = B = self.buckets[q.bucket]
        self.host_k = len(q.idx) - 1 if self.heads.merged else None
        B.row.copy_(q.row); B.mask.copy_(q.mask)

    def advance(self, a, b, heads):
        seg = self.B.segs[(a, b, heads)]
        seg.run(); self.z = seg.z
        return seg.z if self.heads.merged else seg.check


class NoHead:
    """The graph loop with the exit head left out of every graph (--no-head): the same stretches, cuts and host reads, but
    a read returns a buffer no kernel wrote, and pairs() gives the loop the real head's recorded checks (q.rec) in its
    place. So the loop exits where the real one does and what is timed is a check whose head costs nothing: the floor
    under any faster head."""

    def __init__(self, segs): self.segs = segs

    def start(self, q): self.rec = q.rec; self.segs.start(q)

    def advance(self, a, b, heads): return self.segs.advance(a, b, heads)


@torch.inference_mode()
def trace(ex, q, steps, options):
    """Every stretch run with no exit -> {layer: (its head's logits over the question's `options`, [top, answer])}."""
    out = {}
    ex.start(q)
    for a, b, heads in steps:
        rows = pairs(ex, ex.advance(a, b, heads).tolist(), heads)
        for i, l in enumerate(heads): out[l] = (ex.z[i][:options].float().cpu(), rows[i])
    return out


NUDGES = (0.0025, 0.005)                                          # the sizes of the graph loop's logit difference from the eager loop's (#46)


def nudged(logits, rules, L, draws, sizes=NUDGES, seed=0):
    """Can a logit difference this small move a rule's agreement? `logits` is per question {layer: its head's logits}, every layer.
    Each rule decides from them as they are, then `draws` times with every logit moved up or down by a size in `sizes`, at random.
    -> {size: {rule: disagreements with the full model as they are, their range over the draws, and how many questions change
    their exit layer or answer}}. The full model's answer is the last layer's under the same nudge."""
    gen = torch.Generator().manual_seed(seed)

    def decisions(zs):
        rec = Recorded({l: Heads.check(z)[0].tolist() for l, z in zs.items()})
        return [blocking(rec, None, r, L)[:2] for r in rules], int(rec.checks[L][1])
    out = {}
    for e in sizes:
        dis, chg, ever = np.zeros((len(rules), draws + 1), int), np.zeros((len(rules), draws + 1), int), np.zeros(len(rules), int)
        for zs in logits:
            base, any_draw = None, np.zeros(len(rules), bool)
            for d in range(draws + 1):                           # draw 0 is the logits as they are
                got, full = decisions(zs if d == 0 else {l: z + e * (torch.randint(0, 2, z.shape, generator=gen) * 2 - 1) for l, z in zs.items()})
                base = base or got
                for i, (x, x0) in enumerate(zip(got, base)):
                    dis[i, d] += x[1] != full; chg[i, d] += x != x0; any_draw[i] |= x != x0
            ever += any_draw
        out[str(e)] = {r.name: {"disagree": int(dis[i, 0]), "disagree_min": int(dis[i, 1:].min()), "disagree_max": int(dis[i, 1:].max()),
                                "disagree_by_draw": dis[i, 1:].tolist(), "changed_mean": round(float(chg[i, 1:].mean()), 2), "changed_max": int(chg[i, 1:].max()),
                                "questions_ever_changed": int(ever[i])} for i, r in enumerate(rules)} if draws else {}
    return out


@torch.inference_mode()
def logit_gap_parts(eager, segs, qs, rules, L, draws=0):
    """Where the graph loop's logits leave the eager loop's on the same padded row (#46). The layers run the same
    kernels on the same shapes in both, and the head does not: a graph's head scores as many options as the longest
    question has, the eager head only the question's own. So per layer, on the padded row and with eager kernels only:
    - the hidden states the graph loop hands on against the eager loop's (the layers);
    - the head on the question's own options against the head on the graph's wider row, same hidden state (the shape);
    - each against the same head in float64 (rounding), and the normed inputs of the two (the norm);
    - the head with its norm in fp32, on the own and the wider row (would a fp32 norm remove the difference);
    - the graph's logits against the eager head on the wider row (the replay itself).
    -> the largest absolute difference of each over `qs`, and per layer for the shape."""
    heads, every = eager.heads, [(l - 1, l, (l,)) for l in range(1, L + 1)]
    rule = max(rules, key=lambda r: sum(len(h) for *_, h in r.steps))
    out = {k: 0.0 for k in ("own_vs_wide_eager", "graph_vs_wide_eager", "graph_vs_own_eager", "normed_inputs_own_vs_wide", "own_vs_float64", "wide_vs_float64",
                            "wide_bf16_inputs_fp64_head_vs_own", "own_vs_wide_fp32_norm", "fp32_norm_vs_timed_head_own")}
    by_layer, worst, logits = [0.0] * L, None, []
    up = lambda key, v: out.__setitem__(key, max(out[key], float(v)))
    for q in qs:
        logits.append({})
        k, p = len(q.idx) - 1, q.padded
        wide = torch.cat([q.idx, q.idx[:1].expand(segs.options - k)])
        got = trace(segs, q, rule.steps, k)
        eager.start(p)
        for l in range(1, L + 1):
            h = eager.h = eager.layers[l - 1](eager.h, **eager.kws[l - 1])   # one layer, no head: the heads below read this state
            own, wid = heads.logits(l, h, q.idx).float().cpu(), heads.logits(l, h, wide)[:k].float().cpu()
            x_own, x_wid = heads.norm(h[0, q.idx]).float(), heads.norm(h[0, wide]).float()[:k + 1]
            qw, qb, kw, kb = (w.double() for w in heads.W[l])
            f64 = lambda x: (((x[1:].double() @ kw.T + kb) @ (x[0].double() @ qw.T + qb)) * heads.scale).float().cpu()
            ref = f64(x_own)
            logits[-1][l] = wid                                   # the graph loop's logits (graph_vs_wide_eager is 0)
            d = (own - wid).abs().max(); by_layer[l - 1] = max(by_layer[l - 1], float(d))
            if worst is None or float(d) > worst["diff"]:
                worst = {"diff": float(d), "question": q.where, "layer": l, "options": k, "wide": segs.options, "largest_logit": float(own.abs().max())}
            up("own_vs_wide_eager", d); up("normed_inputs_own_vs_wide", (x_own - x_wid).abs().max())
            up("own_vs_float64", (own - ref).abs().max()); up("wide_vs_float64", (wid - ref).abs().max())
            up("wide_bf16_inputs_fp64_head_vs_own", (f64(x_wid) - ref).abs().max())
            f32 = lambda idx: (lambda x: ((x[1:] @ heads.W[l][2].T + heads.W[l][3]) @ (x[0] @ heads.W[l][0].T + heads.W[l][1])) * heads.scale)(heads.norm(h[0, idx].float()).float())
            n_own, n_wid = f32(q.idx).cpu(), f32(wide)[:k].cpu()     # the same head with its norm in fp32: does the shape still matter, and how far is it from the timed head
            up("own_vs_wide_fp32_norm", (n_own - n_wid).abs().max()); up("fp32_norm_vs_timed_head_own", (n_own - own).abs().max())
            if l in got:
                up("graph_vs_wide_eager", (got[l][0] - wid).abs().max()); up("graph_vs_own_eager", (got[l][0] - own).abs().max())
    return out | {"own_vs_wide_eager_by_layer": [round(x, 6) for x in by_layer], "worst": worst, "rule_for_graphs": rule.name, "questions": len(qs),
                  "nudged": {"draws": draws, "by_size": nudged(logits, rules, L, draws)} if draws else None}


def check_graphs(eager, segs, qs, rules, L):
    """Before the clock, on every question: each rule's stretches as graphs against the eager loop, layer by layer, twice.
    - "padded": the eager loop on the same padded row. The layers run the same kernels on the same shapes (only the head
      differs: it scores the masked options too), so a different exit layer or answer is a fault in the graph loop.
    - "unpadded": the eager loop as it is timed. Padding to a bucket changes the shapes, so the logits may move in the
      last bits and a decision that sits on its threshold may flip.
    -> per reference, the largest absolute logit difference (NaN if any logit is) and the decisions that differ:
    [{question, rule, graphs: (exit layer, answer), eager: (exit layer, answer)}]."""
    every = [(l - 1, l, (l,)) for l in range(1, L + 1)]
    decide = lambda t, r: blocking(Recorded({l: check for l, (_, check) in t.items()}), None, r, L)[:2]
    gap, differ = {"padded": 0.0, "unpadded": 0.0, "eager_twice": 0.0, "by_layer": [0.0] * L}, {"padded": [], "unpadded": []}
    for q in qs:
        k = len(q.idx) - 1
        ref = {"padded": trace(eager, q.padded, every, k), "unpadded": trace(eager, q, every, k)}
        again = trace(eager, q.padded, every, k)                 # the eager loop a second time on the same padded row: 0 if its kernels repeat exactly (#46)
        gap["eager_twice"] = max(gap["eager_twice"], float(torch.stack([(z - ref["padded"][l][0]).abs().max() for l, (z, _) in again.items()]).max()))
        for r in rules:
            got = trace(segs, q, r.steps, k)
            for name, t in ref.items():
                d = float(torch.stack([(z - t[l][0]).abs().max() for l, (z, _) in got.items()]).max())
                gap[name] = d if d != d else max(gap[name], d)   # a NaN stays
                if name == "padded":                              # where along the layers the graph loop leaves the eager loop
                    for l, (z, _) in got.items(): gap["by_layer"][l - 1] = max(gap["by_layer"][l - 1], float((z - t[l][0]).abs().max()))
                if decide(got, r) != decide(t, r): differ[name].append({"question": q.where, "rule": r.name, "graphs": decide(got, r), "eager": decide(t, r)})
    return gap, differ


@torch.inference_mode()
def loop_gap(lm, q):
    """The unrolled loop against the model's own forward pass on q's readout tokens -> largest relative gap."""
    h, kws = unrolled(lm, q.ids, q.pos)
    for layer, kw in zip(lm.layers, kws): h = layer(h, **kw)
    ref = lm(input_ids=q.ids, position_ids=q.pos, attention_mask=torch.ones_like(q.ids)).last_hidden_state[0, q.idx].float()
    return float((lm.norm(h[0, q.idx]).float() - ref).abs().max() / ref.abs().max())


# ---------------------------------------------------------------- inputs and environment

def read_inputs():
    """The heads, the tuned settings and a record of the files they came from, all from OUT."""
    missing = [f for f in INPUTS if not (OUT / f).exists()]
    if missing:
        raise SystemExit(f"{OUT} has no {', '.join(missing)}: run exit_heads.py, then gate_rules.py, with the same EXIT_MODEL and EXIT_OUT")
    run = json.loads((OUT / "exit_heads.json").read_text())["config"] if (OUT / "exit_heads.json").exists() else {}
    if run.get("model", MODEL) != MODEL:
        raise SystemExit(f"{OUT} holds the heads of {run['model']}, not of {MODEL}: EXIT_OUT and EXIT_MODEL name different runs")
    stamp = lambda p: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                       "modified": datetime.datetime.fromtimestamp(p.stat().st_mtime, datetime.timezone.utc).isoformat(timespec="seconds")}
    info = {"folder": str(OUT.resolve()), "model": MODEL, "heads_run": run or None, "files": {f: stamp(OUT / f) for f in INPUTS}}
    tuned = json.loads((OUT / "gate_rules.json").read_text())["tuned_familiar_0.99"]
    return torch.load(OUT / "exit_heads.pt", map_location="cpu"), tuned, info


def over_long(state, row):
    """Whether a question, given its state's and its whole row's token counts, is outside Kev's graphed serving passes
    (one new state, one question row, each padded to a bucket)."""
    from kev.cuda_graphs import CudaGraphs
    return not CudaGraphs.admits(state, [row - state], False)


def speedups(base, t):
    """How much faster `t` is than `base`, both per-question latencies -> (ratio of the means, mean of the ratios)."""
    if base is None: return None, None
    return round(float(base.mean() / t.mean()), 3), round(float((base / t).mean()), 3)


def cpu_model():
    try: return next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration): return platform.processor() or None


def environment(device, m, fused):
    import transformers
    env = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
           "device": str(device), "dtype": m.dtype, "fused": bool(fused), "platform": platform.platform(), "cpu": cpu_model(),
           "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()}   # the cores this job may use
    for name in ("fla", "triton", "causal_conv1d"):
        try: env[name] = __import__(name).__version__
        except Exception: env[name] = None
    if device.type == "cuda":
        env |= {"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)}
        try: env["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception: env["driver"] = None
    try: env["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent, timeout=20).stdout.strip() or None
    except Exception: env["commit"] = None
    env["commit"] = env["commit"] or os.environ.get("EXIT_COMMIT")   # hpc/timing.sbatch sets it: the container may have no git
    return env


# ---------------------------------------------------------------- where the time goes

def by_part(spans, kernels):
    """GPU activity sorted into the host spans it started in. spans: (start, end, part); kernels: (start, microseconds,
    name), same clock -> {part: {kernels, copies, gpu_ms}}, with "outside" for a kernel in no span."""
    import bisect
    spans = sorted(spans)
    starts, parts = [s[0] for s in spans], {}
    for start, us, name in kernels:
        i = bisect.bisect_right(starts, start) - 1
        part = parts.setdefault(spans[i][2] if i >= 0 and start <= spans[i][1] else "outside", {"kernels": 0, "copies": 0, "gpu_ms": 0.0})
        part["copies" if name.lower().startswith(("memcpy", "memset")) else "kernels"] += 1
        part["gpu_ms"] += us / 1000
    return parts


@torch.inference_mode()
def kernel_profile(eager, qs, L, kinds, sync):
    """One eager pass per question under torch.profiler, with a host wait after every part (the start, each layer, each
    head) so that each GPU kernel runs inside its part's span on the host clock -> per part kind, per pass:
    {kernels, copies, gpu_ms}. Its host times are inflated by the profiler and the waits, so only the counts and the
    kernels' own durations are used."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile as torch_profile, record_function
    with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for q in qs:
            with record_function("part:start"): eager.start(q); sync()
            for l in range(1, L + 1):
                with record_function(f"part:{kinds[l - 1]}"): eager.h = eager.layers[l - 1](eager.h, **eager.kws[l - 1]); sync()
                with record_function("part:head"): eager.heads.check(eager.heads.logits(l, eager.h, eager.idx)); sync()
    events = prof.events()
    spans = [(e.time_range.start, e.time_range.end, e.name[5:]) for e in events if e.device_type == DeviceType.CPU and e.name.startswith("part:")]
    if len(spans) != len(qs) * (1 + 2 * L): raise RuntimeError(f"torch.profiler recorded {len(spans)} of the {len(qs) * (1 + 2 * L)} parts")
    parts = by_part(spans, [(e.time_range.start, e.time_range.elapsed_us(), e.name) for e in events if e.device_type == DeviceType.CUDA and not e.is_user_annotation])
    if not parts: raise RuntimeError("torch.profiler recorded no GPU kernels")
    return {kind: {k: v / len(qs) for k, v in part.items()} for kind, part in parts.items()}


def profile(eager, checks, qs, L, kinds, sync, reps, run_kev=None, segs=None):
    """Where one eager pass's time goes, on a few questions: is the loop limited by kernel launches or by GPU compute?
    Host clocks only, plus torch.profiler for the kernels (kernel_profile). Two passes per question and repetition:
    - full: no read until the last layer's head. `issue` is the host time spent queuing kernels (the launches), `wait` the
      time the last read then blocks: how far the GPU had fallen behind. A loop bound by launches waits about one empty
      round trip; one bound by compute waits long.
    - checks: a head and a blocking read after every layer, each timed.
    With `segs` (the full model and the check after every layer as CUDA graphs) the same kernels are also replayed with no
    launches between them: the pass as one graph, and one graph per layer with a read after each.
    Every number is the median over the repetitions, then the mean over the questions, in ms unless named otherwise."""
    perf, layers, heads = time.perf_counter, eager.layers, eager.heads
    attn = np.array([kind == "full_attention" for kind in kinds])

    @torch.inference_mode()
    def one(q, checked):
        """-> (ms to start, [issuing each layer, issuing its head, waiting for its read] by layer in ms, ms in all)."""
        row = np.zeros((3, L))
        sync(); t0 = perf()
        eager.start(q); start = perf() - t0                      # the embedding, the masks (two host reads) and the rotary tables
        for l in range(1, L + 1):
            ta = perf(); eager.h = layers[l - 1](eager.h, **eager.kws[l - 1]); tb = perf()
            row[0, l - 1] = tb - ta
            if checked or l == L:
                check = heads.check(heads.logits(l, eager.h, eager.idx)); tc = perf()
                check.tolist(); row[1, l - 1], row[2, l - 1] = tc - tb, perf() - tc
        return start * 1000, row * 1000, (perf() - t0) * 1000

    def measure(checked):
        runs = [[one(q, checked) for _ in range(reps)] for q in qs]
        part = lambda i: np.median(np.array([[r[i] for r in per_q] for per_q in runs]), 1).mean(0)
        start, row, wall = part(0), part(1), part(2)
        return {"wall_ms": float(wall), "start_ms": float(start), "issue_ms": float(start + row[:2].sum()), "wait_ms": float(row[2].sum()),
                "layer_issue_ms": {"linear_attention": float(row[0][~attn].mean()) if (~attn).any() else None,
                                   "full_attention": float(row[0][attn].mean()) if attn.any() else None},
                "head_issue_ms": float(row[1][row[1] > 0].mean()), "read_wait_ms": float(row[2][row[2] > 0].mean()),
                "by_layer_ms": {"layer_issue": row[0].tolist(), "head_issue": row[1].tolist(), "read_wait": row[2].tolist()}}

    def timed(f, n=200):
        ts = []
        for _ in range(n): t = perf(); f(); ts.append(perf() - t)
        return float(np.median(ts))

    for q in qs: one(q, True)                                    # every length once before the clock
    gc.disable()
    try:
        p = {"n": len(qs), "reps": reps, "layers": {"linear_attention": int((~attn).sum()), "full_attention": int(attn.sum())},
             "full": measure(False), "checks": measure(True)}
        ready = torch.zeros(1, 2, device=eager.h.device); sync()
        p["round_trip_us"] = {name: timed(f) * 1e6 for name, f in (("tolist", ready.tolist), ("synchronize", sync),
                                                                    ("pinned_copy_and_event", lambda: checks.read(checks.send(0, ready))))}
        if run_kev is not None:
            p["kev_serving_ms"] = float(np.mean([np.median([timed(lambda: run_kev(q), 1) for _ in range(reps)]) for q in qs]) * 1000)
        if segs is not None:
            full = Rule("full", [L], [L], lambda l, a, t: False)

            @torch.inference_mode()
            def by_layer(q):
                row = np.zeros(L)
                segs.start(q); sync()
                for l in range(1, L + 1): t = perf(); segs.advance(l - 1, l, (l,)).tolist(); row[l - 1] = perf() - t
                return row * 1000

            p["graph_full_ms"] = float(np.mean([np.median([timed(lambda: blocking(segs, q, full, L), 1) for _ in range(reps)]) for q in qs]) * 1000)
            row = np.array([np.median([by_layer(q) for _ in range(reps)], 0) for q in qs]).mean(0)
            p["graph_layer_ms"] = {"linear_attention": float(row[~attn].mean()) if (~attn).any() else None,   # a layer, its head and the read
                                   "full_attention": float(row[attn].mean()) if attn.any() else None, "by_layer": row.tolist()}
    finally:
        gc.enable()
    try:
        parts = kernel_profile(eager, qs, L, kinds, sync)
        n = {"linear_attention": p["layers"]["linear_attention"], "full_attention": p["layers"]["full_attention"], "head": L}
        zero = {"kernels": 0.0, "copies": 0.0, "gpu_ms": 0.0}
        p["kernels"] = {"per_part": {kind: {k: v / n.get(kind, 1) for k, v in part.items()} for kind, part in parts.items()},   # one layer, one head
                        "full_pass": {k: sum(parts.get(kind, zero)[k] / (L if kind == "head" else 1) for kind in ("start", "linear_attention", "full_attention", "head")) for k in zero}}
    except Exception as e:   # the profiler is optional evidence (it needs CUPTI in the container): keep the host clocks without it
        p["kernels"], p["kernels_error"] = None, f"{type(e).__name__}: {e}"
    wall, wait = p["full"]["wall_ms"], p["full"]["wait_ms"]
    graph, kernels = p.get("graph_full_ms"), p["kernels"] and p["kernels"]["full_pass"]["gpu_ms"]
    gpu = graph or kernels
    launches = gpu < 0.5 * wall if gpu else wait < 0.2 * wall
    p["verdict"] = (f"the eager loop is limited by {'kernel launches' if launches else 'GPU compute'}: of a {wall:.2f} ms full pass the host issues kernels for "
                    f"{p['full']['issue_ms']:.2f} ms and then waits {wait:.2f} ms for the GPU"
                    + (f"; its kernels run for {kernels:.2f} ms on the GPU" if kernels else "") + (f"; replayed as one CUDA graph the pass takes {graph:.2f} ms" if graph else "")
                    + (f"; Kev's serving graphs take {p['kev_serving_ms']:.2f} ms" if "kev_serving_ms" in p else ""))
    p["verdict_rule"] = ("kernel launches when the GPU needs under half the eager pass's time for the same kernels: by the pass replayed as one CUDA graph, "
                         "else by torch.profiler's kernel times, else (with neither) when the last read waits under a fifth of the pass")
    return p


def print_profile(p):
    full, checks, k = p["full"], p["checks"], p["kernels"]
    part = lambda kind: "" if not k or kind not in k["per_part"] else f"   {k['per_part'][kind]['gpu_ms']:7.3f} on the GPU   {k['per_part'][kind]['kernels']:6.1f} kernels"
    show = lambda v: "       " if v is None else f"{v:7.3f}"
    print(f"\n== profile (n = {p['n']}, median of {p['reps']} repetitions, mean over questions; ms)")
    print(f"  eager full pass                 {full['wall_ms']:7.3f}   issuing kernels {full['issue_ms']:.3f}, then waiting for the GPU {full['wait_ms']:.3f}")
    if k: print(f"  GPU kernel time in that pass    {k['full_pass']['gpu_ms']:7.3f}   {k['full_pass']['kernels']:.0f} kernels and {k['full_pass']['copies']:.0f} copies (torch.profiler)")
    else: print(f"  NO KERNEL COUNTS: {p['kernels_error']}")
    if "kev_serving_ms" in p: print(f"  Kev serving, CUDA graphs        {p['kev_serving_ms']:7.3f}")
    if "graph_full_ms" in p:
        by = p["graph_layer_ms"]
        print(f"  the pass as one CUDA graph      {p['graph_full_ms']:7.3f}   as one graph per layer with a read after each: "
              f"Gated DeltaNet {show(by['linear_attention']).strip()}, full attention {show(by['full_attention']).strip()} per layer")
    print(f"  one Gated DeltaNet layer ({p['layers']['linear_attention']:2d})   {show(full['layer_issue_ms']['linear_attention'])} to issue{part('linear_attention')}")
    print(f"  one full-attention layer ({p['layers']['full_attention']:2d})   {show(full['layer_issue_ms']['full_attention'])} to issue{part('full_attention')}")
    print(f"  one exit head                   {checks['head_issue_ms']:7.3f} to issue{part('head')}")
    print(f"  one blocking read after a layer {checks['read_wait_ms']:7.3f} waiting    (full + checks pass: {checks['wall_ms']:.3f}, of which waiting {checks['wait_ms']:.3f})")
    print("  empty round trip, microseconds  " + ", ".join(f"{name} {us:.1f}" for name, us in p["round_trip_us"].items()))
    print(f"  -> {p['verdict']}", flush=True)


def self_check():
    """The loop's decisions against gate_rules' offline simulation, on made-up answers that settle at a random layer."""
    rng = np.random.default_rng(0)
    for L in (24, 32):
        Q = 60
        settle, final = rng.integers(1, L, Q), rng.integers(0, 3, Q)
        late = np.arange(L)[None] >= settle[:, None]
        arg = np.where(late, final[:, None], rng.integers(0, 3, (Q, L)))
        top = np.clip(0.45 + 0.4 * late + 0.2 * rng.standard_normal((Q, L)), 0.34, 1).astype(np.float32)
        torch.manual_seed(0)
        gate = g.fit_gate(arg, top)
        w, b = gate.lin.weight.detach()[0].tolist(), gate.lin.bias.item()
        X = g.features(arg, top).astype(np.float64)
        for q in range(5):
            for l in range(1, L + 1):
                assert abs(gate_logit(l, arg[q].tolist(), top[q].tolist(), w, b) - (X[q, l - 1] @ np.array(w) + b)) < 1e-6, (L, q, l)
        settings = {"fixed": L // 2, "threshold": [0.7, 5], "patience": [2, 6], "patience+threshold": [1, 0.9, 4], "learned": 0.74}
        attn = list(range(4, L + 1, 4))
        rules = make_rules({f: {"setting": s} for f, s in settings.items()}, gate, L, attn)
        assert [r.family for r in rules] == list(FAMILIES)
        by = {r.family: r for r in rules}
        assert [b for _, b, _ in by["threshold@attn"].steps] == attn[1:] and all(heads == (b,) for _, b, heads in by["threshold@attn"].steps)
        assert by["learned@attn"].steps[:2] == [(0, 4, (1, 2, 3, 4)), (4, 8, (5, 6, 7, 8))] and len(by["learned@attn"].steps) == L // 4   # 5 early reads of 23, 7 of 31
        fire, checks = g.rules(arg, top, gate), Checks(torch.device("cpu"), L)
        for r in rules:
            want = offline_exit(r, fire[r.key], arg) if r.key else np.full(Q, L)
            if "@attn" in r.family:   # the every-layer rule, allowed to fire only at the full-attention layers
                assert (want == g.exits(arg, fire[r.key] & np.isin(np.arange(1, L + 1), attn))[0] + 1).all() and (want % 4 == 0).all(), r.name
            assert r.family in ("full", "full + checks") or 0 < (want < L).mean(), r.name   # the made-up data makes every rule exit early somewhere
            for q in range(Q):
                ex = Recorded({l + 1: [float(top[q, l]), int(arg[q, l])] for l in range(L)})
                got = blocking(ex, None, r, L)
                reads = next(n for n, (_, b, _) in enumerate(r.steps, 1) if b == want[q])
                assert got == pipelined(ex, None, r, L, checks) == (want[q], arg[q, want[q] - 1], reads), (L, r.name, q)
            rec = {l + 1: [float(top[0, l]), int(arg[0, l])] for l in range(L)}   # --no-head: blank reads, the recorded checks decide
            blank = SimpleNamespace(rec=rec, start=lambda q: None, advance=lambda a, b, heads: torch.zeros(len(heads), 2))
            assert blocking(blank, None, r, L) == pipelined(blank, None, r, L, checks) == blocking(Recorded(rec), None, r, L), (L, r.name)
    assert make_rules({}, None, 24, [])[0].steps == [(0, 24, (24,))] and len(make_rules({}, None, 24, [])[1].steps) == 24
    assert speedups(np.array([4.0, 8.0]), np.array([2.0, 2.0])) == (3.0, 3.0) and speedups(np.array([2.0, 9.0]), np.array([1.0, 9.0])) == (1.1, 1.5)
    z = torch.tensor([2.0, 0.5, -1.0]); p = torch.softmax(z, 0); want = 1 + float((p * p.log()).sum()) / math.log(3)
    for logits in (z, torch.cat([z, torch.full((4,), -torch.inf)])):
        assert abs(entropy_check(logits)[0, 0] - want) < 1e-6 and entropy_check(logits)[0, 1] == 0
    assert not over_long(384, 1024) and over_long(1025, 1040) and over_long(100, 1200)
    top, ans = host_check(z.tolist()); assert abs(top - float(p.max())) < 1e-6 and ans == 0   # the merged head's softmax and max, done on the host
    assert by_part([(10, 20, "b"), (0, 9, "a")], [(1, 500, "gemm"), (12, 250, "Memcpy DtoH"), (19, 250, "norm"), (25, 1000, "late")]) == {
        "a": {"kernels": 1, "copies": 0, "gpu_ms": 0.5}, "b": {"kernels": 1, "copies": 1, "gpu_ms": 0.5}, "outside": {"kernels": 1, "copies": 0, "gpu_ms": 1.0}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="questions per split (0 = all)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--modes", default="blocking,pipelined", help="comma-separated: blocking, pipelined")
    ap.add_argument("--rules", default=DEFAULT_RULES, help=f"comma-separated rule families, or 'all': {', '.join(FAMILIES)}")
    ap.add_argument("--splits", default="heldout,familiar", help="comma-separated: heldout (the new tasks), familiar")
    ap.add_argument("--split-file", default="", help="NAME=path.jsonl: also offer the split NAME to --splits, read from that file, with its answers in EXIT_OUT/exit_heads_NAME.npz (exit_heads.py --score); for timing a test split after the freeze")
    ap.add_argument("--sample", action="store_true", help="a seeded random sample of --n questions per split, not the first n")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the first of those available)")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--fused", type=int, default=None, help="1 = Kev's fused Triton kernels, 0 = transformers' layers (default: 1 on CUDA when fla is installed)")
    ap.add_argument("--kev-serving", type=int, default=None, help="1 = add the row for Kev's own full pass with CUDA graphs (needs CUDA; default: 1 on CUDA with the fused kernels)")
    ap.add_argument("--kev-cached", type=int, default=0, help="1 = with --kev-serving, add a row for Kev's serving pass with the request's state already cached (a prefix-cache hit: the row pass only). Every question's state stays on the GPU, so use it with a small --n")
    ap.add_argument("--merged-head", type=int, default=0, help="1 = the exit head in six kernels, not 24: the norm's gain, the biases and the scale folded into its weights, and the softmax and max done on the host (Heads.merge). Its logits differ from the saved ones in the last bits, so read the agree column")
    ap.add_argument("--no-head", type=int, default=0, help="1 = also time every CUDA graph row with the exit head left out of its graphs: each stretch is still cut and read, and the loop exits where the real head made it exit (its checks are recorded first). The cost of a check whose head is free")
    ap.add_argument("--graphs", type=int, default=None, help="1 = also time every rule with each stretch of layers as one CUDA graph (needs CUDA; default: 1 on CUDA with the fused kernels)")
    ap.add_argument("--padding-flips", type=int, default=0, help="decisions (question, rule) of the graph loop that may differ from the eager loop on the unpadded row before the run stops")
    ap.add_argument("--logit-gap", type=int, default=0, help="N = on the first N questions, say which part of the head makes the graph loop's logits differ from the eager loop's, write it and stop (#46)")
    ap.add_argument("--logit-nudge", type=int, default=0, help="with --logit-gap: D = also let every rule decide D times with each logit moved up or down by the size of that difference, and count the answers that change")
    ap.add_argument("--gate-settings", default="", help="comma-separated extra settings of the learned gate, e.g. 0.9855,0.995: timed with CUDA graphs only")
    ap.add_argument("--sparse-gate", type=int, default=0, help="1 = also time the gate over a few heads in EXIT_OUT/sparse_gate.json (sims/sparse_gate.py), with CUDA graphs only")
    ap.add_argument("--few-threshold", type=int, default=0, help="1 = also time the threshold rule with few checks, EXIT_OUT/sparse_simple.json (sims/sparse_simple.py), with CUDA graphs only")
    ap.add_argument("--few-entropy", type=int, default=0, help="1 = time the entropy rules with few checks (sparse_simple.json, unseen_gate.json) against the full pass, in a run of their own with --rules full")
    ap.add_argument("--min-layer-gate", type=int, default=0, help="1 = also time the every-head gate from a minimum layer in EXIT_OUT/every_head_min_layer.json (sims/every_head_min_layer.py, #65), with CUDA graphs only")
    ap.add_argument("--unseen", type=int, default=0, help="1 = also time the gate and the threshold rule of EXIT_OUT/unseen_gate.json (sims/unseen_gate.py), with CUDA graphs only")
    ap.add_argument("--eager", default=None, help="comma-separated rule families to time in the eager loop too (default: all); the rest get CUDA graph rows only")
    ap.add_argument("--throughput", type=int, default=0, help="passes that send every question of a split back to back, with no wait for an idle GPU between questions: requests per second for every configuration (0 = none)")
    ap.add_argument("--warmup", type=int, default=10, help="questions run through every configuration before timing")
    ap.add_argument("--profile", action="store_true", help="time nothing; say where one eager pass's time goes, on --n sampled questions (default 30) of the first split")
    ap.add_argument("--out", default=None, help="file name under EXIT_OUT (default exit_timing_a100.json, or exit_timing_a100_profile.json); every repetition's times go next to it as .npz")
    args = ap.parse_args()
    modes, names = args.modes.split(","), args.splits.split(",")
    if args.profile: names, args.n, args.sample = names[:1], args.n or 30, True
    out_name = args.out or ("exit_timing_a100_profile.json" if args.profile else "exit_timing_a100.json")
    want = list(FAMILIES) if args.rules == "all" else args.rules.split(",")
    if set(want) - set(FAMILIES): raise SystemExit(f"unknown rule families: {sorted(set(want) - set(FAMILIES))}")
    self_check()
    saved, tuned, inputs = read_inputs()                         # before the model loads: a wrong folder stops here

    from kev.api import SystemOneRequest, to_record
    from kev.checkpoint import Checkpoint, LoadOptions, fused_available, is_hub_id
    from kev.model import rows_of
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    fused = device.type == "cuda" and (fused_available() if args.fused is None else bool(args.fused))
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    ck = Checkpoint(MODEL)
    tok, m = ck.load(str(device), LoadOptions(dtype=dtype, fused=fused, temperature=1.0))
    lm = m.lm
    L, widths = len(lm.layers), sorted({sd["q.weight"].shape[1] for sd in saved.values()})
    if sorted(saved) != list(range(L - 1)) or widths != [lm.config.hidden_size]:
        raise SystemExit(f"{OUT / 'exit_heads.pt'} holds heads for layers {min(saved) + 1} to {max(saved) + 1} of width {widths}, but {MODEL} "
                         f"has {L} layers of width {lm.config.hidden_size}: EXIT_OUT and EXIT_MODEL name different runs")
    inputs |= {"layers": L, "model_revision": Path(ck.path).name if is_hub_id(MODEL) else None, "model_snapshot": ck.path,
               "base": ck.meta.base, "base_revision": ck.meta.base_revision}
    kev_serving = fused if args.kev_serving is None else bool(args.kev_serving)
    graphs = fused if args.graphs is None else bool(args.graphs)
    if kev_serving or graphs:
        from kev.cuda_graphs import CudaGraphs
        G = CudaGraphs(lm, m.pad_id)                             # one capture stream and memory pool for Kev's serving passes and the exit loop's stretches
        if kev_serving: m.graphs = G                             # read by run_kev only; the exit loop calls the layers itself
    env = environment(device, m, fused)
    print(json.dumps({"inputs": inputs, "environment": env}, indent=1), flush=True)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device.type, lambda: None)

    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    attn = [i + 1 for i, kind in enumerate(lm.config.layer_types[:L]) if kind == "full_attention"]
    extra = [float(x) for x in args.gate_settings.split(",") if x]
    if extra and not graphs: raise SystemExit("--gate-settings rows are CUDA graph rows; they need --graphs 1")
    rules = make_rules(tuned, gate, L, attn, extra)
    untuned = sorted(set(want) - {r.family for r in rules})
    if untuned: print(f"NOT TIMED: {', '.join(untuned)} has no setting in {OUT / 'gate_rules.json'} (it never reached 99% agreement on familiar tasks)", flush=True)
    rules = [r for r in rules if r.family in (("full", "full + checks") if args.profile else want)]
    sparse = json.loads((OUT / "sparse_gate.json").read_text()) if args.sparse_gate and not args.profile else None
    if sparse:
        if not graphs: raise SystemExit("--sparse-gate rows are CUDA graph rows; they need --graphs 1")
        rules.append(sparse_rule(sparse, L))
    min_layer = json.loads((OUT / "every_head_min_layer.json").read_text())["chosen"] if args.min_layer_gate and not args.profile else None
    if min_layer:
        if not graphs: raise SystemExit("--min-layer-gate rows are CUDA graph rows; they need --graphs 1")
        rules.append(sparse_rule(min_layer, L, "min-layer gate"))
    few = json.loads((OUT / "sparse_simple.json").read_text()) if args.few_threshold and not args.profile else {}
    unseen = json.loads((OUT / "unseen_gate.json").read_text())["rules"] if args.unseen and not args.profile else None
    if unseen:
        if not graphs: raise SystemExit("--unseen rows are CUDA graph rows; they need --graphs 1")
        rules.append(unseen_rule(unseen["learned"], L)); few["threshold tuned on unseen tasks"] = unseen["threshold"]
    if few:
        if not graphs: raise SystemExit("--few-threshold rows are CUDA graph rows; they need --graphs 1")
        rules += few_rules(few, L)
    if args.few_entropy:                                         # its own run: every check then returns 1 - entropy in place of the top probability
        if not graphs or args.profile or [r.family for r in rules] != ["full"]: raise SystemExit("--few-entropy needs CUDA graphs and --rules full, with no other rules")
        few = json.loads((OUT / "sparse_simple.json").read_text()) | {"entropy tuned on unseen tasks": json.loads((OUT / "unseen_gate.json").read_text())["rules"]["entropy"]}
        if args.merged_head: raise SystemExit("--few-entropy reads the entropy off the GPU; --merged-head has no check there")
        rules += few_rules(few, L, "entropy"); Heads.check = staticmethod(entropy_check)
    if args.merged_head and (args.logit_gap or args.logit_nudge): raise SystemExit("--logit-gap takes the head apart as plain() runs it; not with --merged-head")
    if args.no_head and (not graphs or args.merged_head or args.profile): raise SystemExit("--no-head rows are CUDA graph rows with the plain head's recorded checks: they need --graphs 1, and not --merged-head or --profile")
    eager, checks = Eager(lm, Heads(lm.norm, saved | {L - 1: m.head.state_dict()}, device, bool(args.merged_head))), Checks(device, L, Heads.ROWS - 1 if args.merged_head else 2)

    def run_kev(q):
        """Kev's serving pass for one request, no cached state -> (L, answer, 1). Its one host read is the last line of
        probs_batch, which returns CPU tensors, so it has waited for the GPU."""
        (p,), _ = m.probs_batch([q.enc], [None], [False])
        return L, int(p[0].argmax()), 1

    def run_kev_cached(q):
        """Kev's serving pass when the request's state is already cached, as on the second request of a task: no state pass."""
        (p,), _ = m.probs_batch([q.enc], [q.prefix], [False])
        return L, int(p[0].argmax()), 1

    def encode(row):
        rec, _ = to_record(SystemOneRequest.model_validate(row))
        enc = m.encode(tok, rec)
        S, Sp, (r,) = rows_of(enc)
        return SimpleNamespace(ids=torch.tensor([S + r["ids"]], device=device), pos=torch.tensor([Sp + r["pos"]], device=device),
                               idx=torch.tensor([len(S) + r["decide"], *[len(S) + o for o in r["opts"]]], device=device),
                               enc=enc, state=len(S), n=len(S) + len(r["ids"]))

    # Everything that can stop the run happens here, before the first timed pass: the questions of every split are encoded
    # and checked against Kev's graph limits, the loop against the model, and Kev's serving graphs are captured.
    sets = splits()
    if args.split_file:
        name, path = args.split_file.split("=", 1)
        assert name not in sets, "that name is a development split"
        sets[name] = list(single_questions(Path(path)))[:LIMIT]
    rng = np.random.default_rng(args.seed)
    order_rng = np.random.default_rng(args.seed + 1)              # its own stream, so --sample picks are unchanged
    qs, pick, dropped, gaps = {}, {}, {}, {}
    for split in names:
        n_all, saved_shape = len(sets[split]), g.load(split)[0].shape
        if saved_shape != (n_all, L):
            raise SystemExit(f"{OUT / 'exit_heads_preds.npz'} has {saved_shape} answers for {split}, the run needs {(n_all, L)}: "
                             "it was written for another model or with another EXIT_LIMIT")
        if args.sample and args.n: chosen = np.sort(rng.choice(n_all, min(args.n, n_all), replace=False))
        else: chosen = np.arange(min(args.n, n_all) if args.n else n_all)
        encoded = [encode(sets[split][i]) for i in chosen]
        for i, q in zip(chosen, encoded): q.where = f"{split} {i}"
        long = np.array([kev_serving and over_long(q.state, q.n) for q in encoded], bool)
        dropped[split] = [{"question": int(i), "state_tokens": q.state, "row_tokens": q.n} for i, q, drop in zip(chosen, encoded, long) if drop]
        if long.any(): print(f"DROPPED from {split}, too long for Kev's graphed passes: {dropped[split]}", flush=True)
        qs[split], pick[split] = [q for q, drop in zip(encoded, long) if not drop], chosen[~long]
        gaps[split] = max(loop_gap(lm, q) for q in qs[split][:5])
        print(f"{split}: {len(qs[split])} questions; unrolled loop against the model's forward pass, largest relative gap on the first 5: {gaps[split]:.2e}", flush=True)
        if gaps[split] > 1e-3: raise SystemExit("the unrolled loop does not reproduce the model's forward pass")
    run = {"blocking": lambda q, r: blocking(eager, q, r, L), "pipelined": lambda q, r: pipelined(eager, q, r, L, checks)}
    in_eager = lambda r: not getattr(r, "graphs_only", False) and (args.eager is None or r.family in args.eager.split(","))
    cfgs = [(f"{r.name} | {mode}", r, mode, (lambda q, r=r, f=run[mode]: f(q, r))) for r in rules if in_eager(r) for mode in modes]
    if graphs:                                                   # the same drivers on the stretches as CUDA graphs (segs, captured below)
        run_g = {"blocking": lambda q, r: blocking(segs, q, r, L), "pipelined": lambda q, r: pipelined(segs, q, r, L, checks)}
        cfgs += [(f"{r.name} | {mode} | graphs", r, mode, (lambda q, r=r, f=run_g[mode]: f(q, r))) for r in rules for mode in modes]
        if args.no_head:                                         # and on graphs that hold no head (bare, captured below)
            run_b = {"blocking": lambda q, r: blocking(bare, q, r, L), "pipelined": lambda q, r: pipelined(bare, q, r, L, checks)}
            cfgs += [(f"{r.name} | {mode} | graphs, no head", r, mode, (lambda q, r=r, f=run_b[mode]: f(q, r))) for r in rules for mode in modes]
    kev_graphs = None
    if kev_serving:
        t_start = time.time()
        cfgs.append((f"{KEV_SERVING} | blocking", None, "blocking", run_kev))
        for split in names:
            for q in qs[split]: run_kev(q)                       # every bucket once eagerly, then capture its graph
        if args.kev_cached:
            cfgs.append((f"{KEV_SERVING}, cached state | blocking", None, "blocking", run_kev_cached))
            for split in names:
                for q in qs[split]:
                    q.prefix = m.probs_batch([q.enc], [None], [True])[1][0]; assert q.prefix is not None, q.where   # the state Kev holds after a task's first request
                same = sum(run_kev_cached(q)[1] == run_kev(q)[1] for q in qs[split])                             # also runs every cached-state bucket once, so its graph is captured below
                print(f"{split}: Kev's serving pass gives the same answer with and without its cached state on {same} of {len(qs[split])}; "
                      f"the cached states hold {torch.cuda.memory_allocated() / 2**30:.1f} GB with the model", flush=True)
        m.graphs.capture_pending(); sync()
        kev_graphs = m.graphs.stats()
        print(f"Kev serving graphs {kev_graphs}, {time.time() - t_start:.0f}s", flush=True)
        if kev_graphs["failed"] or kev_graphs["pending"]: raise SystemExit("not every Kev serving pass was captured as a CUDA graph")
    segs, bare, graph_info = None, None, None
    if graphs:
        t_start, every_q, kinds = time.time(), [q for split in names for q in qs[split]], lm.config.layer_types
        segs = Segments(lm, eager.heads, G, m.pad_id, max(len(q.idx) for q in every_q) - 1)
        for q in every_q: segs.prepare(q)
        segs.capture([step for r in rules for step in r.steps])
        failed = [{"bucket": Lb, "layers": [a + 1, b], "types": sorted(set(kinds[a:b])), "why": why} for (_, Lb, a, b, _), why in segs.failed.items()]
        n_graphs = sum(len(B.segs) for B in segs.buckets.values()) - len(failed)
        print(f"exit loop graphs: {n_graphs} captured for {len(segs.buckets)} length buckets {sorted(segs.buckets)}, {time.time() - t_start:.0f}s", flush=True)
        if failed:
            print(f"NOT GRAPHED: {len(failed)} stretches run eagerly in the '| graphs' rows, of layer types "
                  f"{sorted({t for f in failed for t in f['types']})}; the first: {failed[0]}", flush=True)
        if args.logit_gap:
            parts = logit_gap_parts(eager, segs, every_q[:args.logit_gap], rules, L, args.logit_nudge)
            print("logit gap, graph loop against eager loop, by part (#46):\n" + json.dumps(parts, indent=1), flush=True)
            (OUT / (args.out or "exit_timing_a100_logit_gap.json")).write_text(json.dumps({"inputs": inputs, "environment": env, "logit_gap": parts}, indent=1))
            return
        gap, differ = check_graphs(eager, segs, every_q, rules, L)
        graph_info = {"buckets": sorted(segs.buckets), "captured": n_graphs, "failed": failed, "max_abs_logit_diff_vs_eager_same_padded_row": gap["padded"],
                      "max_abs_logit_diff_vs_eager_as_timed": gap["unpadded"],
                      "max_abs_logit_diff_eager_twice_same_padded_row": gap["eager_twice"], "max_abs_logit_diff_vs_eager_same_padded_row_by_layer": [round(x, 6) for x in gap["by_layer"]], "decisions_checked": len(every_q) * len(rules),
                      "decisions_differ_from_eager_as_timed": differ["unpadded"], "seconds": round(time.time() - t_start)}
        print(f"graph loop against the eager loop on {len(every_q)} questions x {len(rules)} rules: largest absolute logit difference {gap['padded']:.2e} on the "
              f"same padded row, {gap['unpadded']:.2e} on the row as timed, {gap['eager_twice']:.2e} between two eager passes on the same padded row; decisions that differ: {len(differ['padded'])} and {len(differ['unpadded'])}; "
              f"{graph_info['seconds']}s", flush=True)
        if differ["padded"] or gap["padded"] != gap["padded"] or gap["unpadded"] != gap["unpadded"]:
            raise SystemExit(f"the graph loop does not reproduce the eager loop on the same padded rows (--graphs 0 times without it): {differ['padded'][:5]}")
        if len(differ["unpadded"]) > args.padding_flips:
            raise SystemExit(f"padding to a bucket changes {len(differ['unpadded'])} decisions against the eager loop as timed, more than --padding-flips "
                             f"{args.padding_flips} (--graphs 0 times without the graph loop): {differ['unpadded'][:5]}")

    if args.no_head:                                             # after the graph loop is checked: its checks are what the bare loop decides on
        bare = NoHead(Segments(lm, eager.heads, G, m.pad_id, segs.options, bare=True))
        for q in every_q:
            bare.segs.prepare(q)
            q.rec = {l: row for r in rules for l, (_, row) in trace(segs, q, r.steps, len(q.idx) - 1).items()}
        bare.segs.capture([step for r in rules for step in r.steps])
        if bare.segs.failed: raise SystemExit(f"--no-head: {len(bare.segs.failed)} stretches without a head were not captured as CUDA graphs")
        print(f"no head: {sum(len(B.segs) for B in bare.segs.buckets.values())} graphs without an exit head captured", flush=True)

    report = {"backend": f"torch {args.dtype} ({env.get('gpu', device.type)}), {'fused Triton kernels' if fused else 'transformers layers'}, heads fp32 on the GPU{', merged head' if args.merged_head else ''}, batch 1",
              "inputs": inputs, "environment": env, "reps": args.reps, "sample": bool(args.sample), "seed": args.seed,
              "kev_serving_graphs": kev_graphs, "exit_loop_graphs": graph_info, "dropped_over_long": dropped}
    if args.profile:
        split = names[0]
        report |= {"split": split, "questions": pick[split].tolist(),
                   "profile": profile(eager, checks, qs[split], L, lm.config.layer_types[:L], sync, args.reps, run_kev if kev_serving else None, segs)}
        print_profile(report["profile"])
        (OUT / out_name).write_text(json.dumps(report, indent=1))
        return
    m5_file = OUT / "exit_timing_m5pro_r1.npz"
    m5 = np.load(m5_file) if m5_file.exists() else None
    report |= {"latency": "per question, the median of its repetitions; garbage collector off while timing", "settings": "tuned_familiar_0.99",
               "rules_not_timed": untuned, "gate_settings_extra": extra, "sparse_gate": sparse and {k: sparse[k] for k in ("heads", "setting", "weights", "bias")}, "unseen_gate": unseen and {k: unseen["learned"][k] for k in ("heads", "setting", "weights", "bias")}, "few_threshold": {k: {x: r[x] for x in ("heads", "setting")} for k, r in few.items() if k.startswith("entropy" if args.few_entropy else "threshold")}, "eager_families": args.eager, "attention_layers": attn, "modes": modes, "order": "shuffled per question", "throughput_passes": args.throughput, "splits": {}}
    per_q = {}
    base_mode = "blocking" if "blocking" in modes else modes[0]
    gc.collect(); gc.freeze()                                    # the model and the questions leave the collector's sight: collecting between questions stays cheap
    for split in names:
        Q, n = qs[split], len(qs[split])
        arg_off, top_off = (x[pick[split]] for x in g.load(split))
        fire = g.rules(arg_off, top_off, gate)
        fire |= {("learned", x): gate(arg_off, top_off) >= x for x in extra}
        if sparse: fire[("sparse gate", sparse["setting"])] = sparse_fire(sparse, arg_off, top_off)
        if min_layer: fire[("min-layer gate", min_layer["setting"])] = sparse_fire(min_layer, arg_off, top_off)
        if unseen: fire[("unseen-task gate", unseen["learned"]["setting"])] = sparse_fire(unseen["learned"], arg_off, top_off)
        fire |= {("few-check", k): top_off >= r["setting"] for k, r in few.items() if k.startswith("threshold")}   # offline_exit keeps the layers the host reads
        if args.few_entropy:
            scored = OUT / f"exit_heads_{split}.npz"                # a split scored at the freeze keeps its arrays without a prefix
            z, pre = (np.load(scored), ("", "")) if scored.exists() else (np.load(OUT / "exit_heads_preds.npz"), (f"{split}_trained_", f"{split}_"))
            ent = 1 - g.entropy(z[pre[0] + "probs"], z[pre[1] + "K"], g.load(split)[1])[pick[split]]
            fire |= {("few-check", k): ent >= round(1 - r["setting"], 6) for k, r in few.items() if k.startswith("entropy")}
        t_start = time.time()
        for q in Q[:args.warmup]:                                # warm-up (on CUDA the first passes also compile the Triton kernels)
            for *_, call in cfgs: call(q)
        sync(); print(f"{split}: warm-up {time.time() - t_start:.0f}s", flush=True)
        ms = {name: np.zeros((n, args.reps)) for name, *_ in cfgs}; idle = {name: np.zeros((n, args.reps)) for name, *_ in cfgs}
        out = {name: np.zeros((n, 3), int) for name, *_ in cfgs}  # exit layer, answer, host reads
        t_start = time.time()
        gc.disable()
        try:
            for i, q in enumerate(Q):
                for j in order_rng.permutation(len(cfgs)):
                    name, *_, call = cfgs[j]
                    for k in range(args.reps):
                        sync(); t0 = time.perf_counter(); o = call(q)
                        t1 = time.perf_counter(); sync(); t2 = time.perf_counter()
                        ms[name][i, k], idle[name][i, k] = (t1 - t0) * 1000, (t2 - t0) * 1000
                    out[name][i] = o
                gc.collect()                                     # between questions, off the clock
                if i % 25 == 0: print(f"{split} {i}/{n} {time.time() - t_start:.0f}s", flush=True)
        finally:
            gc.enable()
        rate, rate_same = {name: [] for name, *_ in cfgs}, {name: True for name, *_ in cfgs}
        if args.throughput:                                      # back to back: a question starts as soon as the last one's answer is on the host, so the
            gc.disable()                                         # stretch a pipelined loop left queued delays the next question and is on the clock
            try:
                for k in range(args.throughput):
                    for j in order_rng.permutation(len(cfgs)):
                        name, *_, call = cfgs[j]
                        got = []
                        sync(); t0 = time.perf_counter()
                        for q in Q: got.append(call(q))
                        sync(); t1 = time.perf_counter()
                        rate[name].append(n / (t1 - t0))
                        rate_same[name] &= bool((np.array(got) == out[name]).all())   # the same exit, answer and reads as with an idle GPU before each question
                        gc.collect()
                    print(f"{split} back to back, pass {k + 1}/{args.throughput} {time.time() - t_start:.0f}s", flush=True)
            finally:
                gc.enable()
        t = {name: np.median(ms[name], 1) for name in ms}
        ref = next((f"{r.name} | {base_mode}" for r in rules if r.family in ("full", "full + checks")), None)   # the configuration whose answers stand for the full model
        full = out[ref][:, 1] if ref else arg_off[:, -1]
        full_graph = out.get(f"{ref} | graphs")                  # graph rows are scored against the graph full pass: both read the same padded row
        base_full, base_kev = t.get(f"full | {base_mode}"), t.get(f"{KEV_SERVING} | blocking")
        base_idle = np.median(idle[f"full | {base_mode}"], 1) if base_full is not None else None
        res = {"n": n, "questions": pick[split].tolist(), "seconds": round(time.time() - t_start), "loop_vs_forward_max_rel_gap": gaps[split],
               "full_answer_matches_offline": float((full == arg_off[:, -1]).mean())}
        for name, r, mode, _ in cfgs:
            e, key = out[name][:, 0], f"{split}/{name.replace(' | ', '/')}"
            off = offline_exit(r, fire[r.key], arg_off) if r is not None and r.key else None
            m5_exit = m5[f"{key}/exit"][pick[split]] if m5 is not None and f"{key}/exit" in m5.files and len(m5[f"{key}/exit"]) == len(sets[split]) else None
            row = {"mean_ms": round(float(t[name].mean()), 3), "p50_ms": round(float(np.median(t[name])), 3),
                   "p95_ms": round(float(np.percentile(t[name], 95)), 3), "idle_mean_ms": round(float(np.median(idle[name], 1).mean()), 3),
                   "depth": round(float((e / L).mean()), 3), "syncs": round(float(out[name][:, 2].mean()), 2),
                   "agree_vs_full": round(float((out[name][:, 1] == (full_graph[:, 1] if full_graph is not None and " | graphs" in name else full)).mean()), 3),
                   "exit_matches_offline": None if off is None else round(float((e == off).mean()), 4),
                   "exit_matches_m5pro": None if m5_exit is None else round(float((e == m5_exit).mean()), 4)}
            row["speedup_mean"], row["speedup_per_question"] = speedups(base_full, t[name])
            row["speedup_vs_kev_mean"], row["speedup_vs_kev_per_question"] = speedups(base_kev, t[name])
            row["speedup_idle"] = speedups(base_idle, np.median(idle[name], 1))[0]   # idle time over idle time
            if args.throughput: row |= {"requests_per_s": round(float(np.median(rate[name])), 1), "requests_per_s_passes": [round(x, 1) for x in rate[name]],
                                        "back_to_back_same_as_timed": rate_same[name]}
            same = lambda other: int((out[name][:, :2] == out[other][:, :2]).all(1).sum())
            if mode != "blocking" and "blocking" in modes: row["same_exit_and_answer_as_blocking"] = same(name.replace(f"| {mode}", "| blocking"))
            if name.endswith(" | graphs"):
                row["stretches_not_graphed"] = segs.not_graphed(r)
                if name.removesuffix(" | graphs") in out: row["same_exit_and_answer_as_eager"] = same(name.removesuffix(" | graphs"))
            if name.endswith(", no head"): row["same_exit_and_answer_as_graphs"] = same(name.removesuffix(", no head"))   # the recorded checks reproduce the real head's decisions
            res[name] = row
            per_q |= {f"{key}/answer_ms": ms[name], f"{key}/idle_ms": idle[name], f"{key}/exit": e, f"{key}/answer": out[name][:, 1], f"{key}/reads": out[name][:, 2]}
        per_q[f"{split}/questions"] = pick[split]
        report["splits"][split] = res
        show = lambda v, w, fmt="": f"{'' if v is None else format(v, fmt):>{w}}"
        print(f"\n== {split} (n = {n}, full answer matches offline on {res['full_answer_matches_offline']:.3f}, {res['seconds']}s; "
              "x full and x Kev: ratio of means / mean of per-question ratios)")
        print(f"  {'config':48s} {'mean':>8s} {'p95':>8s} {'idle':>8s} {'x full':>11s} {'x Kev':>11s} {'depth':>6s} {'syncs':>6s} {'agree':>6s} {'=offline':>9s} {'=m5pro':>7s} {'=blocking':>9s} {'=eager':>6s}")
        if args.throughput:
            print("  back to back, requests per second (median of the passes; x the full pass): " + "; ".join(
                f"{name} {res[name]['requests_per_s']:.0f}" + ("" if res[name]["back_to_back_same_as_timed"] else " DIFFERENT ANSWERS") for name, *_ in cfgs))
        for name, *_ in cfgs:
            x = res[name]
            pair = lambda a, b: "" if x[a] is None else f"{x[a]:.2f}/{x[b]:.2f}"
            print(f"  {name:48s} {x['mean_ms']:8.3f} {x['p95_ms']:8.3f} {x['idle_mean_ms']:8.3f} {pair('speedup_mean', 'speedup_per_question'):>11s} "
                  f"{pair('speedup_vs_kev_mean', 'speedup_vs_kev_per_question'):>11s} {x['depth']:6.3f} {x['syncs']:6.2f} {x['agree_vs_full']:6.3f} "
                  f"{show(x['exit_matches_offline'], 9)} {show(x['exit_matches_m5pro'], 7)} {show(x.get('same_exit_and_answer_as_blocking'), 9)} {show(x.get('same_exit_and_answer_as_eager'), 6)}"
                  + (f"  {x['stretches_not_graphed']} stretches NOT GRAPHED" if x.get("stretches_not_graphed") else ""))
    (OUT / out_name).write_text(json.dumps(report, indent=1))
    np.savez(OUT / Path(out_name).with_suffix(".npz").name, **per_q)


if __name__ == "__main__":
    main()
