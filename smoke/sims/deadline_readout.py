"""Deadline task (40 questions, same three ordered options): which option each layer picks under the raw readout
(the final head applied to intermediate layers) and under the trained exit heads."""
import numpy as np, collections
R="results/"
z=np.load(R+"kev-0.8b_transfer-v4-dev_probs.npz", allow_pickle=False)
src=z["src"]; gold=z["gold"]
keys=[k for k in z.files if k.startswith("arr_")]
P=[z[f"arr_{i}"] for i in range(len(keys))]
ii=np.flatnonzero(src=="contrastive_deadline")
print("n deadline", len(ii), "option counts", collections.Counter(P[i].shape[1] for i in ii))
arg=np.array([P[i].argmax(-1) for i in ii]); top=np.array([P[i].max(-1) for i in ii])
final=arg[:,-1]
print("final answer counts", collections.Counter(final.tolist()), "gold", collections.Counter(gold[ii].tolist()))
print("acc", (final==gold[ii]).mean())
for l in range(24):
    c=collections.Counter(arg[:,l].tolist())
    print(f"L{l+1:2d} counts {dict(c)} top min {top[:,l].min():.4f} median {np.median(top[:,l]):.4f} max {top[:,l].max():.4f} agree {(arg[:,l]==final).mean():.3f}")
# also exit_heads b2
e=np.load(R+"exit_heads_preds.npz")
s=e["heldout_src"]; d=s=="contrastive_deadline"
a=e["heldout_b2_arg"][d]; t=e["heldout_b2_top"][d]
print("exit_heads b2 n", d.sum())
for l in range(6,13):
    print(f"b2 L{l+1} counts {dict(collections.Counter(a[:,l].tolist()))} top min {t[:,l].min():.4f} med {np.median(t[:,l]):.4f}")
print("b2 final", dict(collections.Counter(a[:,-1].tolist())))
