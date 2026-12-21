"""Trained exit heads: does a copy of Kev's pointer head, self-distilled at each layer, beat the zero-training readout?

Caches the final-normed hidden states at the <decide> and option-closing tokens after every layer (MLX on Apple silicon by default),
trains one head per layer on Kev's own trained-source rows (decision-v7 calibration plus 70% of development) with a KL
loss against the final layer, then compares exits on the other 30% of development (familiar) and on transfer-v4
development (held out). The 70/30 split is by question group (`_meta.group_id`), so contrastive and composition
variants of one question never straddle it. No test split is read.

Saves the heads to results/exit_heads.pt (in git; rerunning overwrites the heads every number depends on) and every layer's answer, top
probability and full option distribution to results/exit_heads_preds.npz.

Run from this directory:
    uv run --project ext/kev --extra mlx python exit_heads.py
Cache one split's per-layer hidden states and the final head's weights (for sims/h4_head_adapt.py):
    uv run --project ext/kev --extra mlx python exit_heads.py --cache heldout   # -> results/cache/heldout.npz (not in git)
    uv run --project ext/kev --extra mlx python exit_heads.py --cache NAME path/to/split.jsonl   # another split, with SPLIT=NAME
Either backend builds it, and hpc/exit_heads.sbatch does on the A100. It holds every layer of 3,296 token rows in half
precision, the same arrays the saved answers were read from, so the sims reproduce those answers exactly from it: 0.16 GB
for Kev-0.8B, 0.54 GB for Kev-4B (32 layers of 2,560) and 0.86 GB for Kev-9B (32 layers of 4,096).
Score another split with the saved heads (the test splits, once, at the freeze):
    uv run --project ext/kev --extra mlx python exit_heads.py --score NAME path/to/split.jsonl   # -> results/exit_heads_NAME.npz

Other models and the GPU runs (hpc/) set these; unset, the run is the MLX one of the early Kev-0.8B pilot:
    EXIT_MODEL    Hub id and revision, e.g. jaredpalmer/kev-4b@v1.0 (default: Kev-0.8B at the pilot revision)
    EXIT_BACKEND  mlx (default) or torch (PyTorch, Kev's reference path; the one the A100 runs)
    EXIT_DEVICE   mps (default), cuda or cpu
    EXIT_OUT      folder for every output (default: results/)
    EXIT_LIMIT    keep the first N questions of each split, for a quick check of a new setup
Test the torch path on a laptop before spending GPU hours:
    EXIT_BACKEND=torch EXIT_LIMIT=20 EXIT_OUT=results/torch_check uv run --project ext/kev --extra mlx python exit_heads.py
"""
import copy, json, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent / "ext" / "kev"))
from exit_probe import KEV, OUT, ece  # noqa: E402

MODEL = os.environ.get("EXIT_MODEL") or KEV
BACKEND = os.environ.get("EXIT_BACKEND") or "mlx"
DEVICE = os.environ.get("EXIT_DEVICE") or "mps"
OUT = Path(os.environ.get("EXIT_OUT") or OUT)
LIMIT = int(os.environ["EXIT_LIMIT"]) if os.environ.get("EXIT_LIMIT") else None
# The context a request is encoded in. Default: Kev's training context (384-token state, 1,024-token row), which every
# suite scored for the paper was admitted to. EXIT_MAX_STATE and EXIT_MAX_BRANCH name another suite's own context (the
# "context" in its manifest), and a request is then encoded strictly, as kev.predictors.LocalPredictor does: nothing is cut.
# Set both or neither: one alone would leave the training context in place, which cuts a long state without saying so.


def context(env):
    """-> the limits to pass to Kev's encoder, from the environment `env`; {} is its training context."""
    state, branch = env.get("EXIT_MAX_STATE"), env.get("EXIT_MAX_BRANCH")
    if bool(state) != bool(branch): raise SystemExit("set EXIT_MAX_STATE and EXIT_MAX_BRANCH together, or neither")
    return {"max_state": int(state), "max_branch": int(branch), "strict": True} if state else {}


CONTEXT = context(os.environ)

EVALS = Path(__file__).parent / "ext" / "kev" / "evals"
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999)
TAU, EPOCHS, BATCH, LR = 2.0, 5, 64, 3e-4


def single_questions(path):
    """Each record split into one record per question, so every row has exactly one decision."""
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        for k, q in row["questions"].items():
            yield {**row, "questions": {k: q}}


def splits():
    """Train (calibration plus 70% of development), familiar (the other 30%) and held out (transfer-v4 development),
    one question per row. The 70/30 split is by question group."""
    dev = list(single_questions(EVALS / "v7/decision-v7/development.jsonl"))
    key = lambda r: r["_meta"]["group_id"]                              # calibration.jsonl shares no group with development
    groups = sorted({key(r) for r in dev})
    hold = set(random.Random(0).sample(groups, int(0.3 * len(groups))))
    sets = {"train": list(single_questions(EVALS / "v7/decision-v7/calibration.jsonl")) + [r for r in dev if key(r) not in hold],
            "familiar": [r for r in dev if key(r) in hold],
            "heldout": list(single_questions(EVALS / "v4/transfer-v4/development.jsonl"))}
    return {k: v[:LIMIT] for k, v in sets.items()}


# ---------------------------------------------------------------- hidden-state cache

def backbone(m):
    """The decoder layers and the final norm, for either backend."""
    if BACKEND == "mlx": return m.text.layers, m.text.norm
    lm = m.lm.get_base_model() if hasattr(m.lm, "get_base_model") else m.lm
    return lm.layers, lm.norm


def cache(rows, tok, m):
    """-> H [tokens, L, d] fp16 (decide row then K option rows per question), start, K, gold, src."""
    return (cache_mlx if BACKEND == "mlx" else cache_torch)(rows, tok, m)


def cache_torch(rows, tok, m):
    """cache_mlx's output from PyTorch on any device: hooks catch every decoder layer's output, the final norm is
    applied to each, and the first 50 questions must reproduce Kev's own answer, as in cache_mlx."""
    from kev.api import SystemOneRequest, to_record
    from kev.benchmark import labels
    from kev.model import rows_of
    layers, norm = backbone(m)
    seen = []
    hooks = [layer.register_forward_hook(lambda mod, inp, out: seen.append(out[0] if isinstance(out, tuple) else out))
             for layer in layers]
    hdev = next(m.head.parameters()).device
    H, start, K, gold, src, at = [], [], [], [], [], 0
    try:
        for n, row in enumerate(rows):
            rec, _ = to_record(SystemOneRequest.model_validate(row))
            enc = m.encode(tok, rec, **CONTEXT)
            S, Sp, (r,) = rows_of(enc)
            ids, pos, att = m._pad_rows([(S + r["ids"], Sp + r["pos"])])   # exactly how Kev feeds one question row
            idx = torch.tensor([len(S) + r["decide"], *[len(S) + o for o in r["opts"]]])
            seen.clear()
            with torch.no_grad():
                m.lm(input_ids=ids, position_ids=pos, attention_mask=att)
                x = torch.stack([norm(h[0, idx.to(h.device)].to(norm.weight.device)) for h in seen], 1)
                x = x.to(torch.float16).cpu().numpy()                          # [1+K, L, d]
                if n < 50:
                    t = torch.from_numpy(x[:, -1].astype(np.float32)).to(hdev)
                    ref = torch.softmax(m.forward(enc)[0].float(), -1)
                    assert torch.allclose(torch.softmax(m.head(t[0], t[1:]), -1), ref, atol=3e-3), "cache does not reproduce Kev"
            (q,) = row["questions"].values()
            H.append(x); start.append(at); K.append(len(r["opts"])); gold.append(labels(q)[1]); src.append(q.get("src", "?"))
            at += x.shape[0]
    finally:
        for h in hooks: h.remove()
    return np.concatenate(H), np.array(start), np.array(K), np.array(gold), np.array(src)


def head_on_cpu(m):
    """The heads train and read out in float32 on the CPU, as with MLX (where the head already is)."""
    m.head.to("cpu", torch.float32)


def cache_mlx(rows, tok, m):
    """The MLX cache (the early pilot, on Apple silicon)."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    from kev.api import SystemOneRequest, to_record
    from kev.benchmark import labels
    from kev.model import rows_of
    tm, H, start, K, gold, src, at = m.text, [], [], [], [], [], 0
    for n, row in enumerate(rows):
        rec, _ = to_record(SystemOneRequest.model_validate(row))
        S, _, (r,) = rows_of(m.encode(tok, rec, **CONTEXT))
        ids = mx.array([S + r["ids"]], dtype=mx.int32)
        idx = mx.array([len(S) + r["decide"], *[len(S) + o for o in r["opts"]]], dtype=mx.int32)
        h = tm.embed_tokens(ids)
        fa, ssm = create_attention_mask(h, None), create_ssm_mask(h, None)
        picked = []
        for layer in tm.layers:
            h = layer(h, mask=ssm if layer.is_linear else fa, cache=None)
            picked.append(tm.norm(h[0][idx]))
        x = np.asarray(mx.stack(picked, 1).astype(mx.float16))           # [1+K, L, d]
        if n < 50:                                                       # the cached readout must reproduce Kev's own answer
            with torch.no_grad():
                t = torch.from_numpy(x[:, -1].astype(np.float32))
                ref = torch.softmax(m.forward_rows(m.encode(tok, rec, **CONTEXT))[0], -1)
                assert torch.allclose(torch.softmax(m.head(t[0], t[1:]), -1), ref, atol=3e-3), "cache does not reproduce Kev"
        (q,) = row["questions"].values()
        H.append(x); start.append(at); K.append(len(r["opts"])); gold.append(labels(q)[1]); src.append(q.get("src", "?"))
        at += x.shape[0]
    return np.concatenate(H), np.array(start), np.array(K), np.array(gold), np.array(src)


# ---------------------------------------------------------------- heads

def seg_log_softmax(z, owner, n):
    top = torch.full((n,), -torch.inf).scatter_reduce(0, owner, z, "amax")
    e = (z - top[owner]).exp()
    return z - top[owner] - torch.zeros(n).index_add(0, owner, e).log()[owner]


def batch(Hl, start, K, qs):
    """Decide rows, option rows and the question each option belongs to, for question ids qs."""
    opt = np.concatenate([np.arange(start[q] + 1, start[q] + 1 + K[q]) for q in qs])
    owner = torch.from_numpy(np.repeat(np.arange(len(qs)), K[qs]))
    return Hl[start[qs]], Hl[opt], owner


def readout(head, Hl, start, K):
    """-> list of per-question probability vectors from `head` on layer slice Hl."""
    with torch.no_grad():
        D, O, owner = batch(Hl, start, K, np.arange(len(start)))
        p = seg_log_softmax(head.many(D, O, owner), owner, len(start)).exp().numpy()
    return np.split(p, np.cumsum(K)[:-1])


def train_head(base, Hl, H24, start, K, seed=0):
    """Copy of the final head, trained so its softened distribution matches the final layer's (KL at TAU)."""
    head, teacher = copy.deepcopy(base).train(), base
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    with torch.no_grad():
        D, O, owner = batch(H24, start, K, np.arange(len(start)))
        tlog = seg_log_softmax(teacher.many(D, O, owner) / TAU, owner, len(start))
    first = np.concatenate([[0], np.cumsum(K)[:-1]])
    for _ in range(EPOCHS):
        for qs in torch.randperm(len(start), generator=g).split(BATCH):
            qs = qs.numpy()
            D, O, owner = batch(Hl, start, K, qs)
            slog = seg_log_softmax(head.many(D, O, owner) / TAU, owner, len(qs))
            t = torch.cat([tlog[first[q]:first[q] + K[q]] for q in qs])
            loss = (t.exp() * (t - slog)).sum() / len(qs) * TAU ** 2
            opt.zero_grad(); loss.backward(); opt.step()
    return head.eval()


# ---------------------------------------------------------------- metrics

def evaluate(arg, top, gold, allowed=None):
    """arg, top: [Q, L]. Exit rules check only `allowed` layers (1-based; default every layer)."""
    Q, L = arg.shape
    final = arg[:, -1]
    agree = arg == final[:, None]
    mask = np.zeros(L, bool); mask[[l - 1 for l in (allowed or range(1, L))]] = True; mask[-1] = True
    gate = []
    for t in THRESHOLDS:
        hit = (top >= t) & mask
        ex = np.where(hit.any(1), hit.argmax(1), L - 1)
        gate.append({"t": t, "layers": float(((ex + 1) / L).mean()), "agree": float(agree[np.arange(Q), ex].mean()),
                     "acc": float((arg[np.arange(Q), ex] == gold).mean())})
    curve = agree.mean(0)
    last_off = np.where(agree.all(1), -1, L - 1 - np.fliplr(~agree).argmax(1))
    need = lambda pts, target: min([p for p, a in pts if a >= target], default=1.0)
    fixed = [((l + 1) / L, curve[l]) for l in range(L) if mask[l]]
    return {"agree_by_layer": curve.round(4).tolist(), "acc_by_layer": (arg == gold[:, None]).mean(0).round(4).tolist(),
            "gate": gate, "oracle_layers": float(np.minimum((last_off + 2) / L, 1).mean()),
            "layers_for": {str(a): {"gate": need([(g["layers"], g["agree"]) for g in gate], a), "fixed": need(fixed, a)}
                           for a in (0.95, 0.98)}}


def pack(per_layer):
    """L lists of per-question distributions -> answer and top probability [Q, L], and every option's
    probability [sum K, L] (fp16; question q owns rows sum(K[:q]) to sum(K[:q+1]))."""
    return {"arg": np.stack([[p.argmax() for p in layer] for layer in per_layer], 1),
            "top": np.stack([[p.max() for p in layer] for layer in per_layer], 1),
            "probs": np.stack([np.concatenate(layer) for layer in per_layer], 1).astype(np.float16)}


def saved_readout(m, H, s, K):
    """-> L lists of per-question distributions from the heads saved by a full run (the last layer is Kev's own head)."""
    saved = torch.load(OUT / "exit_heads.pt")
    head_on_cpu(m)
    L = H.shape[1]
    per_layer = []
    for l in range(L):
        head = m.head
        if l < L - 1:
            head = copy.deepcopy(m.head); head.load_state_dict(saved[l]); head.eval()
        per_layer.append(readout(head, torch.from_numpy(H[:, l].astype(np.float32)), s, K))
    return per_layer


def score(name, path, tok, m):
    """Read out another split with the heads saved by a full run; writes results/exit_heads_{name}.npz."""
    assert name not in ("train", "familiar", "heldout"), "that name would replace a development split in gate_rules.load"
    H, s, K, gold, src = cache(list(single_questions(path))[:LIMIT], tok, m)
    per_layer = saved_readout(m, H, s, K)
    from kev.model import MAX_BRANCH, MAX_STATE
    used = [CONTEXT.get("max_state", MAX_STATE), CONTEXT.get("max_branch", MAX_BRANCH)]   # the context these answers were encoded in
    np.savez(OUT / f"exit_heads_{name}.npz", **pack(per_layer), K=K, gold=gold, src=src, context=used)
    (OUT / "cache").mkdir(exist_ok=True)
    np.savez(OUT / "cache" / f"decide_{name}.npz", **{name: H[s]})     # hidden states for gate_ladder.py's probe
    print(f"scored {name}: {len(K)} questions -> results/exit_heads_{name}.npz")


def best_at(gate, depth):
    """Highest agreement among gate settings using at most `depth` of the layers on average."""
    return max([g["agree"] for g in gate if g["layers"] <= depth], default=float("nan"))


def load_model():
    """-> tokenizer and Kev as every run here loads it: raw logits (temperature 1), 16-bit weights."""
    from kev.checkpoint import LoadOptions, load as load_kev
    opts = LoadOptions(backend=BACKEND, temperature=1.0, dtype=torch.bfloat16 if BACKEND == "torch" else None)   # MLX runs bf16 as stored
    tok, m = load_kev(MODEL, DEVICE, opts)
    m.head.eval()
    return tok, m


def self_check():
    assert context({}) == {} and context({"EXIT_MAX_STATE": "8192", "EXIT_MAX_BRANCH": "8192"}) == {"max_state": 8192, "max_branch": 8192, "strict": True}
    for half in ({"EXIT_MAX_STATE": "8192"}, {"EXIT_MAX_BRANCH": "8192"}):
        try: context(half)
        except SystemExit: continue
        raise AssertionError(f"one context variable alone was accepted: {half}")
    z = torch.tensor([1.0, 2.0, 0.5, 0.5, 3.0]); owner = torch.tensor([0, 0, 1, 1, 1])
    ref = torch.cat([F.log_softmax(z[:2], 0), F.log_softmax(z[2:], 0)])
    assert torch.allclose(seg_log_softmax(z, owner, 2), ref)
    arg = np.array([[0, 1, 1], [1, 1, 1]]); top = np.array([[0.99, 0.5, 0.9], [0.2, 0.99, 0.9]])
    r = evaluate(arg, top, np.array([1, 1]))
    g = {x["t"]: x for x in r["gate"]}[0.99]
    assert g["agree"] == 0.5 and abs(g["layers"] - (1 / 3 + 2 / 3) / 2) < 1e-9 and r["agree_by_layer"] == [0.5, 1.0, 1.0]


def main():
    self_check()
    torch.manual_seed(0)
    tok, m = load_model()
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:2] == ["--score"]:
        return score(sys.argv[2], Path(sys.argv[3]), tok, m)
    if sys.argv[1:2] == ["--cache"]:                                     # train, familiar or heldout, or NAME and a file
        if len(sys.argv) > 3:
            assert sys.argv[2] not in ("train", "familiar", "heldout"), "that name would replace a development split's cache"
            questions = list(single_questions(Path(sys.argv[3])))[:LIMIT]
        else:
            questions = splits()[sys.argv[2]]
        H, s, K, gold, src = cache(questions, tok, m)
        head_on_cpu(m)
        (OUT / "cache").mkdir(exist_ok=True)
        np.savez(OUT / "cache" / f"{sys.argv[2]}.npz", H=H, start=s, K=K, gold=gold, src=src, head_temperature=m.head.temperature,
                 **{f"head24_{k}": v.numpy() for k, v in m.head.state_dict().items()})
        return print(f"cached {sys.argv[2]}: {len(K)} questions, {H.shape[0]} token rows, {H.shape[1]} layers of {H.shape[2]}, "
                     f"{H.nbytes / 1e9:.2f} GB -> {OUT / 'cache' / sys.argv[2]}.npz")
    sets = splits()
    data = {}
    for name, rows in sets.items():
        t0 = time.time(); data[name] = cache(rows, tok, m)
        print(f"cached {name}: {len(rows)} questions, {data[name][0].shape[0]} token rows, {time.time() - t0:.0f}s", flush=True)
    head_on_cpu(m)
    # Each question's hidden state at its decide token after every layer, [Q, L, d] per split: enough for rules that read
    # the hidden state (how much it changes from one layer to the next, as in CALM) and for a gate that reads it directly.
    (OUT / "cache").mkdir(exist_ok=True)
    np.savez(OUT / "cache" / "decide.npz", **{n: d[0][d[1]] for n, d in data.items()})

    Htr, s_tr, K_tr, _, _ = data["train"]
    L = Htr.shape[1]
    full_attn = tuple(range(4, L, 4))   # ponytail: Qwen3.5's full_attention_interval of 4; read the config if a base differs
    H24 = torch.from_numpy(Htr[:, -1].astype(np.float32))
    preds = {n: {"b2": [], "trained": []} for n in ("familiar", "heldout", "train")}
    heads = {}
    t0 = time.time()
    for l in range(L):
        Hl = torch.from_numpy(Htr[:, l].astype(np.float32))
        head = m.head if l == L - 1 else train_head(m.head, Hl, H24, s_tr, K_tr, seed=l)
        if l < L - 1: heads[l] = head.state_dict()
        for n in preds:
            Hn, s, K, _, _ = data[n]
            Hnl = torch.from_numpy(Hn[:, l].astype(np.float32))
            preds[n]["b2"].append(readout(m.head, Hnl, s, K))
            preds[n]["trained"].append(readout(head, Hnl, s, K))
    print(f"trained {L - 1} heads in {time.time() - t0:.0f}s", flush=True)
    torch.save(heads, OUT / "exit_heads.pt")

    report = {"config": {"tau": TAU, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "model": MODEL, "backend": BACKEND,
                         "device": DEVICE, "layers": L, "n": {k: int(len(v[1])) for k, v in data.items()}}}
    arrays = {}
    for n in preds:
        gold, src = data[n][3], data[n][4]
        report[n] = {}
        for method, per_layer in preds[n].items():
            p = pack(per_layer); arg, top = p["arg"], p["top"]
            arrays |= {f"{n}_{method}_{k}": v for k, v in p.items()}
            r = evaluate(arg, top, gold) | {"full_attention_only": evaluate(arg, top, gold, full_attn)}
            r["ece_vs_final_mid"] = ece(top[:, L // 2 - 1], arg[:, L // 2 - 1] == arg[:, -1])
            if n == "heldout":
                dl = src == "contrastive_deadline"
                r["deadline"] = {"agree_layer8": float((arg[dl, 7] == arg[dl, -1]).mean()),
                                 "agree_layer12": float((arg[dl, 11] == arg[dl, -1]).mean()),
                                 "gate99": evaluate(arg[dl], top[dl], gold[dl])["gate"][THRESHOLDS.index(0.99)]}
            report[n][method] = r
        arrays[f"{n}_gold"], arrays[f"{n}_src"], arrays[f"{n}_K"] = gold, src, data[n][2]
    (OUT / "exit_heads.json").write_text(json.dumps(report, indent=1))
    np.savez(OUT / "exit_heads_preds.npz", **arrays)

    for n in ("familiar", "heldout", "train"):
        print(f"\n== {n} (n = {report['config']['n'][n]})")
        for method in ("b2", "trained"):
            r = report[n][method]; g = {x["t"]: x for x in r["gate"]}
            print(f"{method:8s} agree@L8 {r['agree_by_layer'][7]:.3f} L12 {r['agree_by_layer'][11]:.3f} L16 {r['agree_by_layer'][15]:.3f} "
                  f"L20 {r['agree_by_layer'][19]:.3f} | gate0.99 layers {g[0.99]['layers']:.3f} agree {g[0.99]['agree']:.3f} | "
                  f"best agree at <=0.75 depth {best_at(r['gate'], 0.75):.3f}, <=0.5 {best_at(r['gate'], 0.5):.3f} | "
                  f"depth for 95%: gate {r['layers_for']['0.95']['gate']:.3f} fixed {r['layers_for']['0.95']['fixed']:.3f}; "
                  f"98%: gate {r['layers_for']['0.98']['gate']:.3f} fixed {r['layers_for']['0.98']['fixed']:.3f} | oracle {r['oracle_layers']:.3f}"
                  + (f" | deadline agree L8 {r['deadline']['agree_layer8']:.2f} L12 {r['deadline']['agree_layer12']:.2f}" if n == "heldout" else ""))


if __name__ == "__main__":
    main()
