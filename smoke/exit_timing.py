"""M5 latency of each exit rule with its checks included: the exit head, the rule and a host sync at every layer where
the rule can fire, on real questions, batch 1.

Kev's MLX backend runs its pointer head in PyTorch on the CPU, which would add a GPU-to-CPU copy to every check, so the
heads saved by exit_heads.py run here in MLX on the GPU (fp32 math on the bf16 hidden states). Heads are computed only at
the layers a rule reads, lazily, and the host waits for the GPU only where the rule can fire: the threshold from its
minimum layer, patience from k layers before its minimum layer, the learned gate at every layer (its features read the
whole history), the fixed layer once. Tokenization is not timed.

Each question runs every configuration (interleaved, in a fresh random order per question, so drift and position hit them alike), 3 times; the median is its latency. The
rule settings are the familiar-99% ones in results/gate_rules.json. Every exit layer is compared with the offline
simulation on results/exit_heads_preds.npz, which ran the same heads in PyTorch on fp16 cached states.

Pipelined mode (--modes blocking,pipelined): layer l+1 is queued on the GPU (mx.async_eval) before the host reads layer
l's head, so a fired exit leaves one layer of wasted work in flight. Each pipelined run records the time to the answer and
the time until the GPU is idle. The full model and the fixed layer know their exit layer in advance and do not run ahead.
Every pipelined exit and answer is compared with the blocking run of the same question.

Run from this directory, after exit_heads.py and gate_rules.py:
    uv run --project ext/kev --extra mlx python exit_timing.py [--n 200]   # -> results/exit_timing.json
    uv run --project ext/kev --extra mlx python exit_timing.py --modes blocking,pipelined --n 150 --sample \
        --out exit_timing_pipelined.json      # also writes the per-question times next to it as .npz
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "ext" / "kev"))
import gate_rules as g  # noqa: E402
from exit_heads import splits  # noqa: E402
from exit_probe import KEV, OUT  # noqa: E402

L = 24
EYE = np.eye(L, dtype=np.float32)


def gate_features(l, arg, top):
    """features() of gate_rules.py for layer l (1-based) only, from the answers and top probabilities of layers 1..l."""
    i = l - 1
    prev = lambda x, k: x[max(i - k, 0)]
    run = 1
    while run < 8 and i - run >= 0 and arg[i - run] == arg[i]: run += 1
    same1, same2 = float(arg[i] == prev(arg, 1)), float(arg[i] == prev(arg, 2))
    cols = [top[i], prev(top, 1), prev(top, 2), same1, same2, run / 8, max(top[:l]), top[i] * same1]
    return np.concatenate([np.array(cols, np.float32), EYE[i]])


class Rule:
    """When a rule needs heads (`first_head`), when it can fire (`first_sync`), and whether it fires at layer l."""

    def __init__(self, name, first_head, first_sync, fires):
        self.name, self.first_head, self.first_sync, self.fires = name, first_head, first_sync, fires


def rules_from(tuned, gate):
    w, b = gate.lin.weight.detach().numpy()[0], float(gate.lin.bias.item())
    s = tuned["learned"]["setting"]   # the exact grid float g.rules used, or the setting itself if it is off that grid
    tau = next((t for t in np.linspace(0.5, 0.995, 34) if round(float(t), 3) == s), s)
    run_len = lambda arg: next((n for n in range(1, len(arg)) if arg[-1 - n] != arg[-1]), len(arg))
    (t_t, t_m), (p_k, p_m), (pt_k, pt_t, pt_m) = (tuned[f]["setting"] for f in ("threshold", "patience", "patience+threshold"))
    fixed = tuned["fixed"]["setting"]
    return [
        Rule("full", L, L, lambda l, a, t: False),
        Rule("full + checks", 1, 1, lambda l, a, t: False),
        Rule(f"fixed ({fixed})", fixed, fixed, lambda l, a, t: True),
        Rule(f"threshold ({t_t}, {t_m})", t_m, t_m, lambda l, a, t: t[-1] >= t_t),
        Rule(f"patience ({p_k}, {p_m})", max(1, p_m - p_k), p_m, lambda l, a, t: run_len(a) >= p_k + 1),
        Rule(f"patience+threshold ({pt_k}, {pt_t}, {pt_m})", max(1, pt_m - pt_k), pt_m,
             lambda l, a, t: run_len(a) >= pt_k + 1 and t[-1] >= pt_t),
        Rule(f"learned ({tuned['learned']['setting']})", 1, 1,
             lambda l, a, t: 1 / (1 + math.exp(-(gate_features(l, a, t) @ w + b))) >= tau),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="questions per split (0 = all)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--modes", default="blocking", help="comma-separated: blocking, pipelined")
    ap.add_argument("--sample", action="store_true", help="a seeded random sample of --n questions per split, not the first n")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="exit_timing.json", help="file name under results/")
    args = ap.parse_args()
    modes = args.modes.split(",")
    self_check()

    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    from kev.api import SystemOneRequest, to_record
    from kev.checkpoint import LoadOptions, load as load_kev
    from kev.model import rows_of
    tok, m = load_kev(KEV, "mps", LoadOptions(backend="mlx", temperature=1.0))
    tm = m.text
    saved = torch.load(OUT / "exit_heads.pt") | {L - 1: m.head.state_dict()}
    W = {l + 1: tuple(mx.array(sd[k].float().numpy()) for k in ("q.weight", "q.bias", "k.weight", "k.bias")) for l, sd in saved.items()}
    scale = 1 / math.sqrt(W[1][0].shape[0])

    torch.manual_seed(0)
    gate = g.fit_gate(*g.load("train"))
    tuned = json.load(open(OUT / "gate_rules.json"))["tuned_familiar_0.99"]
    for f in tuned: tuned[f]["setting"] = tuple(tuned[f]["setting"]) if isinstance(tuned[f]["setting"], list) else tuned[f]["setting"]
    rules = rules_from(tuned, gate)

    def head(l, h, idx):
        x = tm.norm(h[0][idx]).astype(mx.float32)
        qw, qb, kw, kb = W[l]
        return mx.softmax(((x[1:] @ kw.T + kb) @ (x[0] @ qw.T + qb)) * scale)

    def run(q, rule):
        """One request through the exit loop -> (exit layer, answer)."""
        ids, idx = q
        h = tm.embed_tokens(ids)
        fa, ssm = create_attention_mask(h, None), create_ssm_mask(h, None)
        pending, arg, top = [], [], []
        for l, layer in enumerate(tm.layers, 1):
            h = layer(h, mask=ssm if layer.is_linear else fa, cache=None)
            if l < rule.first_head: continue
            pending.append(head(l, h, idx))
            if l < rule.first_sync and l < L: continue
            for p in pending:                                   # the host waits for the GPU here
                p = np.array(p); arg.append(int(p.argmax())); top.append(float(p.max()))
            pending = []
            if l == L or rule.fires(l, [0] * (rule.first_head - 1) + arg, [0.0] * (rule.first_head - 1) + top):
                return l, arg[-1]

    def run_pipelined(q, rule):
        """Like run(), but layer l+1 is queued before the host reads layer l's head (probes/p4_pipeline.py)."""
        if rule.name == "full" or rule.name.startswith("fixed"):
            return run(q, rule)                                 # its exit layer is known in advance: nothing to hide
        ids, idx = q
        h = tm.embed_tokens(ids)
        fa, ssm = create_attention_mask(h, None), create_ssm_mask(h, None)
        pending, arg, top = [], [], []

        def decide(l):                                          # read heads up to layer l, then apply the rule at l
            nonlocal pending
            for lp, p in pending:
                if lp > l: break
                p = np.array(p); arg.append(int(p.argmax())); top.append(float(p.max()))
            pending = [(lp, p) for lp, p in pending if lp > l]
            return rule.fires(l, [0] * (rule.first_head - 1) + arg, [0.0] * (rule.first_head - 1) + top)

        for l, layer in enumerate(tm.layers, 1):
            h = layer(h, mask=ssm if layer.is_linear else fa, cache=None)
            if l >= rule.first_head: pending.append((l, head(l, h, idx)))
            mx.async_eval(h, *[p for _, p in pending])
            if l - 1 >= rule.first_sync and l - 1 < L and decide(l - 1): return l - 1, arg[-1]
        decide(L)
        return L, arg[-1]

    runner = {"blocking": run, "pipelined": run_pipelined}

    def encode(row):
        rec, _ = to_record(SystemOneRequest.model_validate(row))
        S, _, (r,) = rows_of(m.encode(tok, rec))
        return (mx.array([S + r["ids"]], dtype=mx.int32),
                mx.array([len(S) + r["decide"], *[len(S) + o for o in r["opts"]]], dtype=mx.int32))

    sets = splits()
    z = np.load(OUT / "exit_heads_preds.npz")
    report = {"backend": "mlx bf16 (M5 GPU), heads fp32 in MLX, batch 1", "reps": args.reps, "settings": "tuned_familiar_0.99",
              "modes": modes, "sample": bool(args.sample), "seed": args.seed, "order": "shuffled per question", "splits": {}}
    per_q = {}
    rng = np.random.default_rng(args.seed)
    order_rng = np.random.default_rng(args.seed + 1)              # its own stream, so --sample picks are unchanged
    for split in ("familiar", "heldout"):
        n_all = len(sets[split])
        if args.sample and args.n: pick = np.sort(rng.choice(n_all, min(args.n, n_all), replace=False))
        else: pick = np.arange(min(args.n, n_all) if args.n else n_all)
        qs = [encode(sets[split][i]) for i in pick]
        arg_off, top_off = z[f"{split}_trained_arg"][pick], z[f"{split}_trained_top"][pick]
        offline = g.rules(arg_off, top_off, gate)
        for q in qs[:10]:                                       # warm-up
            for rule in rules:
                for mode in modes: runner[mode](q, rule)
        cfgs = [(r, m_) for r in rules for m_ in modes]
        ms = {(r.name, m_): [] for r, m_ in cfgs}; idle = {(r.name, m_): [] for r, m_ in cfgs}
        ex = {(r.name, m_): [] for r, m_ in cfgs}; ans = {(r.name, m_): [] for r, m_ in cfgs}
        t_start = time.time()
        for i, q in enumerate(qs):
            for j in order_rng.permutation(len(cfgs)):
                r, m_ = cfgs[j]; ta, ti = [], []
                for _ in range(args.reps):
                    mx.synchronize(); t0 = time.perf_counter(); out = runner[m_](q, r)
                    t1 = time.perf_counter(); mx.synchronize(); t2 = time.perf_counter()
                    ta.append((t1 - t0) * 1000); ti.append((t2 - t0) * 1000)
                ms[(r.name, m_)].append(float(np.median(ta))); idle[(r.name, m_)].append(float(np.median(ti)))
                ex[(r.name, m_)].append(out[0]); ans[(r.name, m_)].append(out[1])
            if i % 25 == 0: print(f"{split} {i}/{len(qs)} {time.time() - t_start:.0f}s", flush=True)
        full = np.array(ans[("full", "blocking")] if "blocking" in modes else ans[("full", modes[0])])
        res = {"n": len(qs), "questions": pick.tolist(), "full_answer_matches_offline": float((full == arg_off[:, -1]).mean())}
        keys = {"fixed": ("fixed", tuned["fixed"]["setting"])} | {f: (f, tuned[f]["setting"]) for f in ("threshold", "patience", "patience+threshold", "learned")}
        base = {m_: float(np.mean(ms[("full", m_)])) for m_ in modes}
        for r, m_ in cfgs:
            k = (r.name, m_); tt, e = np.array(ms[k]), np.array(ex[k])
            fam = r.name.split(" (")[0]
            off = (g.exits(arg_off, offline[keys[fam]])[0] + 1) if fam in keys else None
            row = {"mean_ms": round(float(tt.mean()), 2), "p50_ms": round(float(np.median(tt)), 2),
                   "p95_ms": round(float(np.percentile(tt, 95)), 2), "idle_mean_ms": round(float(np.mean(idle[k])), 2),
                   "depth": round(float((e / L).mean()), 3), "agree_vs_full": round(float((np.array(ans[k]) == full).mean()), 3),
                   "exit_matches_offline": None if off is None else round(float((e == off).mean()), 3),
                   "speedup_mean": round(base["blocking" if "blocking" in modes else m_] / float(tt.mean()), 2),
                   "speedup_idle": round(base["blocking" if "blocking" in modes else m_] / float(np.mean(idle[k])), 2)}
            if m_ != "blocking" and "blocking" in modes:
                row["same_exit_and_answer_as_blocking"] = int(sum(a == b and c == d for a, b, c, d in
                    zip(ex[k], ex[(r.name, "blocking")], ans[k], ans[(r.name, "blocking")])))
            res[f"{r.name} | {m_}"] = row
            per_q[f"{split}/{r.name}/{m_}/answer_ms"] = np.array(ms[k]); per_q[f"{split}/{r.name}/{m_}/idle_ms"] = np.array(idle[k])
            per_q[f"{split}/{r.name}/{m_}/exit"] = e
        report["splits"][split] = res
        print(f"\n== {split} (n = {len(qs)}, full answer matches offline on {res['full_answer_matches_offline']:.3f})")
        print(f"  {'config':44s} {'mean':>7s} {'idle':>7s} {'speedup':>8s} {'idle x':>7s} {'depth':>6s} {'agree':>6s} {'exit=offline':>12s} {'=blocking':>9s}")
        for r, m_ in cfgs:
            x = res[f"{r.name} | {m_}"]
            print(f"  {r.name + ' | ' + m_:44s} {x['mean_ms']:7.2f} {x['idle_mean_ms']:7.2f} {x['speedup_mean']:7.2f}x {x['speedup_idle']:6.2f}x "
                  f"{x['depth']:6.3f} {x['agree_vs_full']:6.3f} {'' if x['exit_matches_offline'] is None else x['exit_matches_offline']:>12} "
                  f"{x.get('same_exit_and_answer_as_blocking', ''):>9}")
    (OUT / args.out).write_text(json.dumps(report, indent=1))
    if args.out != "exit_timing.json": np.savez(OUT / Path(args.out).with_suffix(".npz").name, **per_q)

def self_check():
    rng = np.random.default_rng(0)
    arg, top = rng.integers(0, 3, (5, L)), rng.random((5, L))
    F = g.features(arg, top)
    for q in range(5):
        for l in range(1, L + 1):
            assert np.allclose(gate_features(l, arg[q].tolist(), top[q].tolist()), F[q, l - 1]), (q, l)


if __name__ == "__main__":
    main()
