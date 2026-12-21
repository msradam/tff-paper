# Simulate H2 (per-task re-tuning) on transfer-v4 dev: per task draw 20 questions by group, re-tune each family to the cheapest
# setting with 0 disagreements on those 20, score the rest; compare with the frozen (familiar-99%) setting on the same rest.
# EXIT_OUT picks another model's folder, as for gate_rules.py; it writes retune_deepen.json there (retune_deepen_{SPLIT}.json for another SPLIT, see gate_rules.py).
import sys, json, random, collections; sys.path.insert(0, "."); import numpy as np, torch, gate_rules as g
torch.manual_seed(0); gate = g.fit_gate(*g.load("train"))
arg, top = g.load(g.SPLIT); src = g.new_labels()[0]
rows = g.new_rows()
assert [list(r["questions"].values())[0]["src"] for r in rows] == src.tolist()
grp = np.array([r["_meta"]["group_id"] for r in rows])
fires = g.rules(arg, top, gate); L = arg.shape[1]
EX = {k: g.exits(arg, f) for k, f in fires.items()}
tuned = json.load(open(g.OUT / "gate_rules.json"))["tuned_familiar_0.99"]   # the settings gate_rules.py chose
frozen = {f: tuple(tuned[f]["setting"]) if isinstance(tuned[f]["setting"], list) else tuned[f]["setting"]
          for f in ("learned", "threshold", "patience", "fixed")}
stricter = lambda s, f: all(x >= y for x, y in zip(np.atleast_1d(s), np.atleast_1d(f)))   # every rule exits later as each setting grows
fam_keys = collections.defaultdict(list)
for k in fires: fam_keys[k[0]].append(k)
rng = random.Random(0); R = 200
acc = {f: {"rt": [], "fz": []} for f in frozen}
for r in range(R):
    rest = np.zeros(len(arg), bool); choice = {f: np.zeros(len(arg), int) for f in frozen}
    for t in sorted(set(src)):
        gs = sorted(set(grp[src == t])); rng.shuffle(gs); cal = []
        for gid in gs:
            idx = np.where(grp == gid)[0]
            if len(cal) + len(idx) <= 20: cal += idx.tolist()
            if len(cal) == 20: break
        assert len(cal) == 20, t
        m = (src == t); c = np.zeros(len(arg), bool); c[cal] = True; rest |= m & ~c
        for f in frozen:
            # never shallower: only settings at least as strict as the frozen one in every component, so no question
            # exits earlier than under the frozen rule (a mean-depth check on the 20 let looser settings through)
            ok = [(((EX[k][0][c] + 1) / L).mean(), k) for k in fam_keys[f] if EX[k][1][c].all() and stricter(k[1], frozen[f])]
            choice[f][m] = fam_keys[f].index(min(ok, key=lambda x: x[0])[1]) if ok else -1
    for f in frozen:
        ex = np.array([EX[fam_keys[f][choice[f][i]]][0][i] if choice[f][i] >= 0 else L - 1 for i in range(len(arg))])
        ok = arg[np.arange(len(arg)), ex] == arg[:, -1]
        acc[f]["rt"].append((((ex[rest] + 1) / L).mean(), ok[rest].mean()))
        fe, fo = EX[(f, frozen[f])]
        acc[f]["fz"].append((((fe[rest] + 1) / L).mean(), fo[rest].mean()))
    if r == 0: print("scored per draw:", rest.sum())
for f in frozen:
    rt, fz = np.array(acc[f]["rt"]), np.array(acc[f]["fz"])
    print(f"{f:10s} retuned depth {rt[:,0].mean():.3f} agree {rt[:,1].mean():.3f} (p5 {np.percentile(rt[:,1],5):.3f}) | "
          f"frozen depth {fz[:,0].mean():.3f} agree {fz[:,1].mean():.3f} | retuned>frozen agree in {(rt[:,1]>fz[:,1]).mean():.0%} of draws")
json.dump({f: round(float(np.array(acc[f]["rt"])[:, 0].mean()), 3) for f in frozen}, open(g.OUT / f"retune_deepen{g.TAG}.json", "w"), indent=1)  # read by matched.py
