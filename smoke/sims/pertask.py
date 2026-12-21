import sys, json; sys.path.insert(0, "."); import numpy as np, torch, gate_rules as g
torch.manual_seed(0); gate = g.fit_gate(*g.load("train"))
arg, top = g.load("heldout"); src = np.load("results/exit_heads_preds.npz")["heldout_src"]
fires = g.rules(arg, top, gate)
tuned = json.load(open("results/gate_rules.json"))["tuned_familiar_0.99"]   # the settings gate_rules.py chose
for name in ("learned", "fixed"):
    key = (name, tuned[name]["setting"])
    ex, ok = g.exits(arg, fires[key])
    print(name, "pooled depth %.3f agree %.3f" % (((ex+1)/24).mean(), ok.mean()))
    for s in sorted(set(src)):
        m = src == s; n = m.sum(); d = ((ex[m]+1)/24).mean()
        print(f"  {s:30s} n={n:3d} depth {d:.2f} agree {ok[m].mean():.3f} | depth floor with 20 full runs {20/n + (n-20)/n*0:.2f}")
