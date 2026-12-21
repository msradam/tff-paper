"""The whole pipeline repeated over head seeds and fold splits (#69): how much the headline moves when the exit heads are
trained again, and how often the left-out test picks the better tuning.

One run is one size. Each replicate trains the serving heads (on every familiar training example) and five sets of fold heads
(each without one fold of tasks), then runs the frozen recipe unchanged: the sparse gate's layer search and standard setting
(sims/sparse_gate.py), its agreement on the left-out answers, the 99% rule, and tuning with tasks left out
(sims/unseen_gate.py). Both tunings are then scored on the new-task development and test examples with the serving heads.

  original    the original seeds and folds, from hidden states computed again. Training is repeatable, but a second pass of
              the model in 16 bits moves a few answers near a tie (about 6 of 2,616 per layer on Kev-0.8B), so this row
              shows how far that alone moves the rules
  seeds-N     the original folds, every head trained with another seed (the original seed of layer l is l)
  folds-N     the original seeds, the familiar tasks split into five folds of whole tasks another way

After the fact: the original run stays the paper's, nothing here changes a setting, and the test examples only score
rules that were tuned without them. The costs are the original run's (sparse_gate.json), so only the heads vary.

Needs the hidden states, which are not in git (a GPU machine, minutes per size):
    EXIT_OUT=results/a100/kev-4b EXIT_MODEL=... EXIT_BACKEND=torch EXIT_DEVICE=cuda hpc/run.sh python exit_heads.py --cache train
    ... --cache familiar;  ... --cache heldout;  ... --cache test_new_states ext/kev/evals/v4/transfer-v4/test.jsonl
then, on its CPU, from smoke/:
    EXIT_OUT=results/a100/kev-4b hpc/run.sh python sims/replicates.py [--each 4] [--only seeds-2]
-> EXIT_OUT/replicates.json, rewritten after every replicate, and EXIT_OUT/replicates/NAME.npz with that replicate's answers
(left-out, development and test), so a later analysis needs no GPU.
"""
import argparse, collections, copy, json, sys, time
import numpy as np, torch
sys.path.insert(0, sys.path[0] + "/..")
import gate_rules as g
import exit_heads as eh
import unseen_gate as u

FINE = u.FINE
OFFSET = 1000   # seed of layer l in seed replicate r is l + OFFSET * r


def cached(name):
    """A cached split as a dict of arrays. Python 3.13.8's zip check rejects a member over 4 GB ("Overlapped entries"), which
    Kev-9B's training states are, so the check's end offset is cleared; the arrays read back whole (shape and values checked)."""
    import zipfile
    zf = zipfile.ZipFile(g.OUT / "cache" / f"{name}.npz")
    for zi in zf.infolist(): zi._end_offset = None
    out = {}
    for zi in zf.infolist():
        with zf.open(zi) as f: out[zi.filename[:-4]] = np.lib.format.read_array(f)
    return out


def units(src, grp):
    """Tasks that share a question group, as unseen_gate.folds joins them: they move between folds together."""
    root = {t: t for t in set(src)}
    def find(t):
        while root[t] != t: t = root[t]
        return t
    first = {}
    for t, q in zip(src, grp): root[find(t)] = find(first.setdefault(q, t))
    out = collections.defaultdict(list)
    for t in sorted(root): out[find(t)].append(t)
    return list(out.values())


def random_folds(src, grp, seed, k=5):
    """Whole tasks dealt to k folds in a random order, each unit to the fold with the fewest examples so far."""
    n, of, size, us = collections.Counter(src), {}, np.zeros(k, int), units(src, grp)
    for i in np.random.default_rng(seed).permutation(len(us)):
        f = int(size.argmin()); size[f] += sum(n[t] for t in us[i])
        for t in us[i]: of[t] = f
    return np.array([of[t] for t in src])


def heads_for(base, H, last, start, K, fit, offset, reads):
    """Train one head per layer on the questions `fit` -> for each (H, start, K) in `reads`, per-layer lists of distributions."""
    L, out = H.shape[1], [[] for _ in reads]
    for l in range(L):
        head = base if l == L - 1 else eh.train_head(base, torch.from_numpy(H[:, l].astype(np.float32)), last, start[fit], K[fit], seed=l + offset)
        for o, (Hr, s, k) in zip(out, reads): o.append(eh.readout(head, torch.from_numpy(Hr[:, l].astype(np.float32)), s, k))
    return out


def standard(tr, fam, cost):
    """sims/sparse_gate.py's search: grow the layers while the predicted familiar time falls, no familiar example may disagree."""
    L = tr["arg"].shape[1]
    def fit(S):
        cols = [l - 1 for l in sorted(S)] + [L - 1]; torch.manual_seed(0)
        return g.fit_gate(tr["arg"][:, cols], tr["top"][:, cols]), cols
    def run(gate, cols, d, tau):
        ex, ok = g.exits(d["arg"][:, cols], gate(d["arg"][:, cols], d["top"][:, cols]) >= tau)
        return ok, np.array(cols)[ex] + 1, ex + 1
    def ms(gate, cols, tau):
        _, layer, heads = run(gate, cols, fam, tau); return float((layer * cost["layer_ms"] + heads * cost["head_and_read_ms"]).mean())
    setting = lambda gate, cols: g.walk(FINE, lambda t: not (~run(gate, cols, fam, t)[0]).any())
    S, best = [], None
    while True:
        cand = []
        for l in range(1, L):
            if l in S: continue
            gate, cols = fit(S + [l]); tau = setting(gate, cols)
            if tau is not None: cand.append((ms(gate, cols, tau), l))
        if not cand or (best is not None and min(cand)[0] >= best - 1e-4): break
        best, l = min(cand); S.append(l)
    if not S: return None
    gate, cols = fit(S)
    return {"heads": sorted(S), "setting": float(setting(gate, cols)), "gate": gate}


def score(rule, d, cost, gold):
    """A rule (layers, setting, gate) on a split's answers from the serving heads."""
    L = d["arg"].shape[1]; cols = [l - 1 for l in rule["heads"]] + [L - 1]
    ex, ok = g.exits(d["arg"][:, cols], rule["gate"](d["arg"][:, cols], d["top"][:, cols]) >= rule["setting"])
    layer = np.array(cols)[ex] + 1
    t = float((layer * cost["layer_ms"] + (ex + 1) * cost["head_and_read_ms"]).mean())
    return {"disagree": int((~ok).sum()), "agree": float(ok.mean()), "accuracy": float((d["arg"][np.arange(len(ex)), np.array(cols)[ex]] == gold).mean()),
            "depth": float(layer.mean() / L), "checks": float((ex + 1).mean()), "predicted_x": cost["full_pass_ms"] / t}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--each", type=int, default=4); ap.add_argument("--only")
    args = ap.parse_args()
    from kev.model import PointerHead
    C = {s: cached(s) for s in ("train", "familiar", "heldout", "test_new_states")}
    cost = json.loads((g.OUT / "sparse_gate.json").read_text())["costs"]
    rows = eh.splits(); fam_rows = rows["train"] + rows["familiar"]
    H = np.concatenate([C["train"]["H"], C["familiar"]["H"]]); K = np.concatenate([C["train"]["K"], C["familiar"]["K"]])
    src = np.concatenate([C["train"]["src"], C["familiar"]["src"]]).astype(str)
    start = np.concatenate([C["train"]["start"], C["familiar"]["start"] + len(C["train"]["H"])])
    assert [next(iter(r["questions"].values())).get("src", "?") for r in fam_rows] == src.tolist()
    grp = np.array([str(r["_meta"]["group_id"]) for r in fam_rows]); train = np.arange(len(K)) < len(C["train"]["K"]); ntr = int(train.sum())
    w = {k[7:]: torch.from_numpy(C["train"][k]).float() for k in C["train"] if k.startswith("head24_")}
    base = PointerHead(H.shape[2], w["q.weight"].shape[0]).float(); base.load_state_dict(w); base.temperature = float(C["train"]["head_temperature"]); base.eval()
    last = torch.from_numpy(H[:, -1].astype(np.float32))
    new = {n: (C[c]["H"], C[c]["start"], C[c]["K"]) for n, c in (("development", "heldout"), ("test", "test_new_states"))}
    gold = {"development": C["heldout"]["gold"], "test": C["test_new_states"]["gold"]}
    plan = [("original", 0, None)] + [(f"seeds-{r}", OFFSET * r, None) for r in range(1, args.each + 1)] + [(f"folds-{r}", 0, r) for r in range(1, args.each + 1)]
    path = g.OUT / "replicates.json"; done = json.loads(path.read_text()) if path.exists() else {"costs": cost, "replicates": []}
    served = {}
    (g.OUT / "replicates").mkdir(exist_ok=True)
    for kind, offset, fold_seed in plan:
        if (args.only is not None and kind != args.only) or any(r["name"] == kind for r in done["replicates"]): continue
        t0 = time.time()
        if offset not in served:                      # the serving heads: trained on every familiar training example, read on every split
            fam_all, dev, test = heads_for(base, H, last, start, K, np.flatnonzero(train), offset, [(H, start, K), new["development"], new["test"]])
            served = {offset: {"all": eh.pack(fam_all), "development": eh.pack(dev), "test": eh.pack(test)}}
        sv = served[offset]
        tr, fam = ({k: sv["all"][k][m] for k in ("arg", "top")} for m in (train, ~train))
        fold = u.folds(src, grp) if fold_seed is None else random_folds(src, grp, fold_seed)
        per_layer = [[None] * len(K) for _ in range(H.shape[1])]
        for f in range(5):                            # the fold heads: each example answered by heads that did not train on its fold
            fit, read = np.flatnonzero(train & (fold != f)), np.flatnonzero(fold == f)
            for l, layer in enumerate(heads_for(base, H, last, start, K, fit, offset, [(H, start[read], K[read])])[0]):
                for q, p in zip(read, layer): per_layer[l][q] = p
        left = eh.pack(per_layer); d = {"arg": left["arg"], "top": left["top"], "fold": fold, "group": grp}
        std = standard(tr, fam, cost); L = H.shape[1]
        cols = [l - 1 for l in std["heads"]] + [L - 1]
        ok = g.exits(d["arg"][:, cols], std["gate"](d["arg"][:, cols], d["top"][:, cols]) >= std["setting"])[1]
        S, s, _ = u.search(d, "learned", cost)
        lo = None if s is None else {"heads": S, "setting": float(s), "gate": u.fit(d, S, np.ones(len(K), bool))}
        pick = "standard" if ok.mean() >= 0.99 else "tasks left out"
        row = {"name": kind, "seed_offset": offset, "fold_seed": fold_seed, "fold_sizes": np.bincount(fold, minlength=5).tolist(),
               "left_out_agreement_of_standard": float(ok.mean()), "pick": pick, "seconds": None,
               "standard": {"heads": std["heads"], "setting": std["setting"]} | {n: score(std, sv[n], cost, gold[n]) for n in new},
               "tasks left out": None if lo is None else {"heads": lo["heads"], "setting": lo["setting"]} | {n: score(lo, sv[n], cost, gold[n]) for n in new}}
        if lo is not None:
            other = "tasks left out" if pick == "standard" else "standard"
            row["pick_is_better_or_equal"] = {n: row[pick][n]["disagree"] <= row[other][n]["disagree"] for n in new}
        row["seconds"] = round(time.time() - t0); done["replicates"].append(row)
        path.write_text(json.dumps(done, indent=1))
        np.savez_compressed(g.OUT / "replicates" / f"{kind}.npz", fold=fold.astype(np.int8), left_arg=left["arg"].astype(np.int16), left_top=left["top"].astype(np.float32),
                            **{f"{n}_{k}": sv[n][k].astype(np.int16 if k == "arg" else np.float32) for n in new for k in ("arg", "top")})
        print(f"{kind}: standard {row['standard']['heads']} at {row['standard']['setting']}, left-out agreement {100 * ok.mean():.1f}% -> {pick}; "
              + "; ".join(f"{n} {row['standard'][n]['disagree']} standard, {row['tasks left out'][n]['disagree'] if lo else '-'} left out" for n in new)
              + f" ({row['seconds']}s)", flush=True)
        if kind == "original":                                 # the original run, to compare by eye: heads retrained from 16-bit states may flip a few answers
            o, un = json.loads((g.OUT / "sparse_gate.json").read_text()), json.loads((g.OUT / "unseen_gate.json").read_text())
            print(f"  original: standard {o['heads']} at {o['setting']}, left-out agreement {100 * un['sparse_gate_on_unseen_task_answers']:.1f}%, "
                  f"tasks left out {un['rules']['learned']['heads']} at {un['rules']['learned']['setting']}; here tasks left out {lo and lo['heads']} at {lo and lo['setting']}", flush=True)


def self_check():
    src = np.array(["a", "a", "b", "c", "c", "d", "e", "f"]); grp = np.array(["1", "2", "2", "3", "4", "5", "6", "7"])
    f = random_folds(src, grp, 0, k=3)
    assert f[0] == f[1] == f[2] and f[3] == f[4] and len(set(f)) == 3     # a and b share group 2, so they stay together; every fold is used
    assert [sorted(x) for x in units(src, grp)][0] == ["a", "b"]


if __name__ == "__main__":
    self_check(); main()
