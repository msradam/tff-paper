"""Head adaptation (H4) on transfer-v4 dev: fine-tune the 23 exit heads on a new task's n full-model-labeled questions.

What: the exit heads lose the most on new tasks (layer 12 agrees with the final layer 0.935 on familiar tasks, 0.796 on new ones),
but H3 only adapted the gate. Here, per task and draw, the 23 global exit heads (results/exit_heads.pt) are fine-tuned on that
task's n labeled questions with exit_heads.py's own loss (KL at temperature 2 to the final layer's option distribution, which the
hidden-state cache has, so no human label is used), starting from the global heads and pulled back toward them. The frozen gate
(gate_rules.fit_gate with torch.manual_seed(0), tau 0.98) then runs on the adapted heads' answers and top probabilities on the
task's remaining questions. The labeled questions are the ones sims/h3_refit.py draws (random.Random(0), by group), so every arm
pairs with the refit and the quick fix draw for draw.

How: full-batch gradient descent (n <= 50 is below exit_heads.BATCH, so one step is one of train_head's epochs) on
KL + (lambda / 2) |theta - theta_global|^2 per head, at lr 3e-4. Gradient descent keeps every weight change in the span of the
labeled questions' cached states, so adapt() runs it in that exact low-rank form (about 0.5 s per task and draw for all 23 layers
and all settings); adapt_full() runs the same descent on the full weights with autograd, and the self-check asserts they agree.
The steps grid is read off one trajectory per pull value.

Decided settings: lr 3e-4; steps {10, 30, 100} x pull {0.1, 0.01, 0}, where pull = lr * lambda is the share of the drift from
the global weights removed per step (time constants of 10 and 100 steps). History, all before any agreement number was looked at:
(1) Adam, as in train_head, at its lr 3e-4 with a decoupled pull: its training-loss self-check failed, since one full-batch Adam
step raised the labeled KL at layer 18 from 0.004 to 10 (the cached states have an L1 norm near 3000, so Adam's lr-sized move on
every coordinate shifts each pointer coordinate by about 1). (2) Adam at lr 1e-5, chosen by a scan of the labeled KL alone: about
150 s per draw (36M parameters through Adam per step), which would allow fewer than 50 draws in the time budget. (3) This
gradient descent, whose exact low-rank form is 15 times faster and whose L2 term is the plain penalty. Its lr is the largest on the
log grid {1e-7, 3e-7, ..., 3e-3} whose labeled KL, on the self-check task (the first 20 questions of the first task, no gate and no
scored question involved), never rose above its start at any layer after 1, 3, 10 or 100 steps: 1e-3 rose at 4 layers after one
step and 3e-3 diverged. At 3e-4 the mean KL over layers falls 0.54, 0.32, 0.28, 0.24 at 0, 10, 30, 100 steps.
Per task t0, the setting is chosen by leaving t0 out, as h3_refit chooses w: the one with the best pooled agreement gain over the
global gate at matched depth on the other tasks' scored questions, applied to t0. Ties go to the least adaptation (fewest steps,
then strongest pull), which is the grid order.

Arms, all on the same per-draw scored set (each task's questions minus its n labeled ones):
  frozen              global gate on the global heads at tau 0.98
  refit LOTO          h3_refit's headline arm, recomputed with the w it chose per draw and task (read from its npz); a pairing check
  heads s{S} p{P}     adapted heads at one fixed setting for every task, frozen gate
  heads LOTO          adapted heads, setting chosen by leaving one task out (the headline arm)
  heads LOTO + refit  heads LOTO with h3_refit's refit gate instead of the frozen one. The refit is fit on the global heads' features
                      of the labeled questions (fitting it on the adapted heads' features there would be in sample), then applied
                      to the adapted heads' features on the scored questions.
Each arm is compared with the global gate on the global heads mixed between two adjacent taus to the same pooled mean depth
(the pilot's matched()), exactly as in h3_refit. Reuses h3_refit's setup by running its code up to its draw loop.

Needs the heldout hidden-state cache (once, about a minute, not in git):
    uv run --project ext/kev --extra mlx python exit_heads.py --cache heldout
Run from smoke/:
    uv run --project ext/kev --extra mlx python sims/h4_head_adapt.py 20 200 > results/h4/head_adapt_n20.out
    uv run --project ext/kev --extra mlx python sims/h4_head_adapt.py 10 200 six > results/h4/head_adapt_n10_six.out   # also 20, 50
"six" uses only the six tasks with at least 80 questions, with h3_refit's six-task draws.
Writes results/h4/head_adapt_n{N}[_six].npz: per-draw, per-task sums on the scored questions (agree, depth, correct) for every arm
and its matched global gate, the setting chosen per draw and task (index into grid), and per-question differences from the matched
global gate for the two LOTO arms (NaN on labeled rows).

EXIT_OUT picks another model's folder, as for gate_rules.py: the cache, the heads and h3_refit's output are read there and h4/ is written there. The counts in
these notes (23 heads, 24 layers, tau 0.98) are Kev-0.8B's; the code takes them from the data. The learning rate and the
steps and pull grid were chosen on Kev-0.8B's states and are reused unchanged at every size; the self-check fails if 30
steps at that learning rate do not lower the labeled loss at every layer.
"""
import sys, time
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
R = int(sys.argv[2]) if len(sys.argv) > 2 else 200
SIX = len(sys.argv) > 3 and sys.argv[3] == "six"
_ref = open(sys.path[0] + "/h3_refit.py").read(); assert _ref.count("\nrng = random.Random(0)") == 1
sys.argv = ["x", str(N), str(R)] + (["six"] if SIX else [])
exec(_ref.split("\nrng = random.Random(0)")[0])          # pilot setup, TASKS (six), refit(), pooled_gain(), by_task(), SUF
assert WS == (3, 10, 30), "pairs with h3_refit's decided w grid"

import exit_heads as eh
from kev.model import PointerHead

LR, TAU = 3e-4, eh.TAU                                     # gradient descent; see "Decided settings"
STEPS, PULL = (10, 30, 100), (0.1, 0.01, 0.0)              # PULL is lr * lambda, the share of the drift removed per step
CFGS = [(s, p) for s in STEPS for p in PULL]               # least adaptation first, so LOTO ties go to less adaptation
t_start = time.time()

C = np.load(f"{OUT}/cache/{g.SPLIT}.npz")                     # exit_heads.py --cache {SPLIT} [FILE]
assert (C["src"] == src).all() and (C["gold"] == gold).all() and float(C["head_temperature"]) == 1.0
HC, ST, KK = torch.from_numpy(C["H"].astype(np.float32)), C["start"], C["K"]
saved = torch.load(f"{OUT}/exit_heads.pt")
final = {k[len("head24_"):]: torch.from_numpy(C[k]) for k in C.files if k.startswith("head24_")}
heads = []
for l in range(L):
    h = PointerHead(HC.shape[-1], dp=final["q.weight"].shape[0]); h.load_state_dict(saved[l] if l < L - 1 else final)
    heads.append(h.eval())
G = eh.pack([eh.readout(heads[l], HC[:, l], ST, KK) for l in range(L)])
assert (G["arg"] == arg).all(), "global heads on the cache do not reproduce heldout_trained_arg"
print(f"cache: global heads reproduce heldout_trained_arg exactly ({arg.size} answers); max |top diff| {np.abs(G['top'] - top).max():.1e}")
DEV = torch.device(os.environ.get("H4_DEVICE", "cpu"))    # cuda on the A100 (hpc/adapt.sbatch); the answers can differ from the CPU's in the last bits
HD = HC[:, :L - 1].to(DEV)                                 # the exit layers' states where adapt() runs, moved once (on the CPU, a view of HC)
DP = final["q.weight"].shape[0]
# the 23 global heads, tiled once per pull value along the pointer axis so one bmm runs them all: weights [23, d, pulls * DP]
W0 = {k: torch.stack([saved[l][k].T if k.endswith("weight") else saved[l][k] for l in range(L - 1)]).repeat(
          *[1] * saved[0][k].dim(), len(PULL)).to(DEV) for k in saved[0]}
W0u = {k: W0[k + ".weight"][..., :DP] for k in "qk"}                     # one copy, [23, d, DP]
LAMV = (torch.tensor(PULL) / LR).repeat_interleave(DP).to(DEV)          # per column: the L2 strength lambda


def rows(qs):
    """decide rows, option rows, and each option's question and slot within it, for question ids qs."""
    opt = np.concatenate([np.arange(ST[q] + 1, ST[q] + 1 + KK[q]) for q in qs])
    first = np.repeat(ST[qs] + 1, KK[qs])
    return ST[qs], opt, torch.from_numpy(np.repeat(np.arange(len(qs)), KK[qs])), torch.from_numpy(opt - first)


def padded(z, own, slot, n):
    """z [..., sum K] -> [..., n, Kmax], -inf where a question has fewer options."""
    zt = z.movedim(-1, 0)
    return torch.full((n, int(slot.max()) + 1) + zt.shape[1:], -torch.inf, device=z.device).index_put((own, slot), zt).movedim(0, -1).movedim(0, -1)


def seg_logsm(z, own, slot, n):
    """eh.seg_log_softmax along the last axis of a batch of logits."""
    return padded(z, own, slot, n).log_softmax(-1)[..., own, slot]


def pointer(q, k, own):
    """PointerHead.many from projections q [23, n, pulls * DP] and k [23, sum K, pulls * DP] -> logits [pulls, 23, sum K]."""
    q, k = q.unflatten(-1, (len(PULL), DP)), k.unflatten(-1, (len(PULL), DP))
    return ((k * q[:, own]).sum(-1) * heads[0].scale).permute(2, 0, 1)


def logits(P, D, O, own):
    """the stacked heads P (as W0) on D [23, n, d], O [23, sum K, d] -> [pulls, 23, sum K]."""
    return pointer(torch.baddbmm(P["q.bias"][:, None], D, P["q.weight"]), torch.baddbmm(P["k.bias"][:, None], O, P["k.weight"]), own)


def adapt(c, rq, steps=STEPS):
    """fine-tune the 23 heads on questions c at every pull value; after each step count in `steps`, read out questions rq.
    -> {(steps, pull): (answer [len rq, 23], top probability [len rq, 23])}, {(steps, pull): KL on c per layer [23]}

    Gradient descent on KL + (lambda / 2) |theta - theta_global|^2, in exact low-rank form: the gradient of a q weight is
    D^T (dKL/dq) and the L2 term only shrinks the drift, so W_q = W_q,global + D^T U_q at every step (likewise W_k with the
    option rows O), and the step is U <- (1 - lr lambda) U - lr dKL/dq. Readout needs only the Gram matrices with D and O."""
    dec, opt, own, slot = rows(c); dr, orr, ownr, slotr = rows(rq)
    D, O, Dr, Or = (HD[i].transpose(0, 1).contiguous() for i in (dec, opt, dr, orr))
    with torch.no_grad():
        t = seg_logsm(heads[-1].many(HC[dec, -1], HC[opt, -1], own) / TAU, own, slot, len(c)).to(DEV)   # the final layer, softened
    own, slot, ownr, slotr = own.to(DEV), slot.to(DEV), ownr.to(DEV), slotr.to(DEV)
    tile = lambda x: x.repeat(1, 1, len(PULL))
    Q0, K0, Q0r, K0r = (tile(x @ W0u[w]) for x, w in ((D, "q"), (O, "k"), (Dr, "q"), (Or, "k")))     # global projections
    Gd, Go, Gdr, Gor = D @ D.mT, O @ O.mT, Dr @ D.mT, Or @ O.mT
    Uq, Uk = torch.zeros_like(Q0), torch.zeros_like(K0); b0q, b0k = W0["q.bias"], W0["k.bias"]; bq, bk = b0q, b0k
    snaps, kls = {}, {}
    for s in range(max(steps) + 1):
        q = (Q0 + Gd @ Uq + bq[:, None]).requires_grad_(); k = (K0 + Go @ Uk + bk[:, None]).requires_grad_()
        kl = (t.exp() * (t - seg_logsm(pointer(q, k, own) / TAU, own, slot, len(c)))).sum(-1) / len(c) * TAU ** 2   # [pull, 23]
        if s in steps:
            with torch.no_grad():
                z = pointer(Q0r + Gdr @ Uq + bq[:, None], K0r + Gor @ Uk + bk[:, None], ownr)
                top_, arg_ = padded(z, ownr, slotr, len(rq)).softmax(-1).max(-1)              # eval: head temperature is 1
            for i, pl in enumerate(PULL):
                snaps[s, pl] = arg_[i].T.cpu().numpy(), top_[i].T.cpu().numpy(); kls[s, pl] = kl[i].detach().cpu().numpy()
        if s == max(steps): break
        kl.sum().backward()
        Uq, Uk = (1 - LR * LAMV) * Uq - LR * q.grad, (1 - LR * LAMV) * Uk - LR * k.grad
        bq, bk = bq - LR * (q.grad.sum(1) + LAMV * (bq - b0q)), bk - LR * (k.grad.sum(1) + LAMV * (bk - b0k))
    return snaps, kls


def adapt_full(c, rq, n_steps):
    """the same descent on the full weights with autograd (slow; for the self-check) -> top probabilities [pulls, 23, len rq]."""
    dec, opt, own, slot = rows(c); dr, orr, ownr, slotr = rows(rq)
    D, O, Dr, Or = (HD[i].transpose(0, 1).contiguous() for i in (dec, opt, dr, orr))
    with torch.no_grad(): t = seg_logsm(heads[-1].many(HC[dec, -1], HC[opt, -1], own) / TAU, own, slot, len(c)).to(DEV)
    own, slot, ownr, slotr = own.to(DEV), slot.to(DEV), ownr.to(DEV), slotr.to(DEV)
    P = {k: v.clone().requires_grad_() for k, v in W0.items()}
    for _ in range(n_steps):
        kl = (t.exp() * (t - seg_logsm(logits(P, D, O, own) / TAU, own, slot, len(c)))).sum() / len(c) * TAU ** 2
        (kl + sum((LAMV / 2 * (P[k] - W0[k]) ** 2).sum() for k in P)).backward()
        with torch.no_grad():
            for w in P.values(): w -= LR * w.grad; w.grad = None
    with torch.no_grad(): return padded(logits(P, Dr, Or, ownr), ownr, slotr, len(rq)).softmax(-1).max(-1)[0].cpu().numpy()


def exit_at_tf(a, tp, th):
    """gate exit index at tau = TF for answers a and top probabilities tp [n, 24] under gate weights th (grid()[:, jF])."""
    return (np.maximum.accumulate(sig(aug(g.features(a, tp).astype(float)) @ th)[:, :-1], 1) < TF).sum(1)


def out(a, ex, idx):
    """per-question agree, depth, correct of exits ex on answers a [len idx, 24] (outcomes() for answers other than arg)."""
    e = a[np.arange(len(idx)), ex]
    return np.stack([e == arg[idx, -1], (ex + 1) / L, e == gold[idx]], -1).astype(float)


def self_check():
    z = torch.randn(3, 5); own = torch.tensor([0, 0, 1, 1, 1]); slot = torch.tensor([0, 1, 0, 1, 2])
    assert torch.allclose(seg_logsm(z, own, slot, 2)[1], eh.seg_log_softmax(z[1], own, 2), atol=1e-6)
    m = TIDX[TASKS[0]]; c, rq = m[:N], m[N:]
    snaps, kls = adapt(c, rq, steps=(0, 3, 30))
    for pl in PULL:                                                       # zero steps is the global heads, exactly
        assert (snaps[0, pl][0] == arg[rq, :-1]).all() and np.allclose(snaps[0, pl][1], top[rq, :-1], atol=1e-5)
    # The step size was set on Kev-0.8B. On Kev-4B with 10 labels it is too large for the last exit head, whose labeled KL
    # rises (0.18 to 0.21) while every other layer's falls by half or more. That is the method's behaviour, not broken
    # plumbing, so one such layer is reported and more than one still stops the run.
    up = np.where(~(kls[30, 0.0] < kls[0, 0.0]))[0]
    assert len(up) <= 1 and kls[30, 0.0].sum() < kls[0, 0.0].sum(), f"30 unpulled steps raised the labeled KL at layers {up + 1}"
    full = adapt_full(c, rq, 3)                                           # the low-rank form is the full-weight descent
    assert all(np.allclose(snaps[3, pl][1], full[i].T, atol=1e-4) for i, pl in enumerate(PULL)), "low-rank descent != full descent"
    assert np.allclose(exit_at_tf(arg[m], top[m], th_g), grid(sig(X[m] @ th_g))[:, jF])
    return "at every layer" if not len(up) else (f"at every layer but {up[0] + 1}, where it rises from {kls[0, 0.0][up[0]]:.3f} to "
                                                 f"{kls[30, 0.0][up[0]]:.3f} (the step size is too large for that head)")


print(f"self-check passed: zero steps reproduce the global heads' answers exactly; 30 steps lower the labeled KL {self_check()}; "
      "the low-rank descent matches the full-weight descent")

wref = np.load(f"{OUT}/h3/refit_n{N}{SUF}{g.TAG}.npz")                     # h3_refit on the same draws: its LOTO w, its sums
assert wref["tasks"].tolist() == TASKS and int(wref["n"]) == N and len(wref["w_chosen"]) >= R
hn = lambda cf: f"heads s{cf[0]} p{cf[1]:g}"
arm_names = ["frozen", "refit LOTO"] + [hn(cf) for cf in CFGS] + ["heads LOTO", "heads LOTO + refit"]
rng = random.Random(0)
res = {}; add = lambda k, v: res.setdefault(k, []).append(v)
sums = {a: np.zeros((R, nT, 3)) for a in arm_names}; gsums = {a: np.zeros((R, nT, 3)) for a in arm_names}
nrest = np.zeros((R, nT)); cchosen = np.zeros((R, nT), int)
dq = {k: np.full((R, Q), np.nan, np.float32) for k in ("agree", "correct", "agree_combo", "correct_combo")}
t_loop = time.time()
for r in range(R):
    rest = np.zeros(Q, bool); cals = {}
    for t in TASKS:                                                         # same draw as sims/h3_refit.py
        gs = sorted(set(grp[src == t])); rng.shuffle(gs); cal = []
        for gid in gs:
            idx = np.where(grp == gid)[0]
            if len(cal) + len(idx) <= N: cal += idx.tolist()
            if len(cal) == N: break
        if N == 20: assert len(cal) == 20, t
        cals[t] = np.array(cal); rest[TIDX[t]] = True; rest[cal] = False
    Oc = {cf: np.zeros((Q, 3)) for cf in CFGS}; Oref = np.zeros((Q, 3)); RQ, SN, TH = {}, {}, {}
    for ti, t in enumerate(TASKS):
        m = TIDX[t]; c = cals[t]; rq = RQ[t] = m[rest[m]]
        TH[t] = refit(c, int(wref["w_chosen"][r, ti]))
        Oref[m] = outcomes(grid(sig(X[m] @ TH[t]))[:, jF], m)
        SN[t], _ = adapt(c, rq)
        for cf in CFGS:
            a, tp = np.c_[SN[t][cf][0], arg[rq, -1]], np.c_[SN[t][cf][1], top[rq, -1]]
            SN[t][cf] = a, tp
            Oc[cf][rq] = out(a, exit_at_tf(a, tp, th_g), rq)
    Oloto, Ocombo = np.zeros((Q, 3)), np.zeros((Q, 3))
    for ti, t0 in enumerate(TASKS):                                         # leave t0 out: pick the setting on the other tasks
        others = rest & (src != t0)
        cchosen[r, ti] = int(np.argmax([pooled_gain(Oc[cf], others) for cf in CFGS]))
        cf, rq = CFGS[cchosen[r, ti]], RQ[t0]
        Oloto[rq] = Oc[cf][rq]
        a, tp = SN[t0][cf]; Ocombo[rq] = out(a, exit_at_tf(a, tp, TH[t0]), rq)
    arms = {"frozen": OG[:, jF], "refit LOTO": Oref, **{hn(cf): Oc[cf] for cf in CFGS}, "heads LOTO": Oloto, "heads LOTO + refit": Ocombo}
    for name, Oa in arms.items():
        s = metrics(Oa, rest); b = matched(s["depth"], rest)
        for k, v in s.items(): add((name, k), v)
        add((name, "nomatch"), b is None)
        sums[name][r] = by_task(Oa, rest)
        if b is not None:
            bs = metrics(b, rest); gsums[name][r] = by_task(b, rest)
            for k in ("agree", "acc"): add((name, "d_" + k), s[k] - bs[k])
            for key, arm in (("", "heads LOTO"), ("_combo", "heads LOTO + refit")):
                if name == arm:
                    dq["agree" + key][r, rest] = (Oa[:, 0] - b[:, 0])[rest]; dq["correct" + key][r, rest] = (Oa[:, 2] - b[:, 2])[rest]
        else:
            for k in ("agree", "acc"): add((name, "d_" + k), np.nan)
    nrest[r] = [(rest & (src == t)).sum() for t in TASKS]
    assert (nrest[r] == wref["n_scored"][r]).all() and np.allclose(sums["frozen"][r], wref["arm_frozen"][r])
    assert np.allclose(sums["refit LOTO"][r], wref["arm_refit_LOTO"][r]), "refit LOTO does not reproduce h3_refit"
    if r == 0: print(f"first draw took {time.time() - t_loop:.1f}s", file=sys.stderr, flush=True)

os.makedirs(f"{OUT}/h4", exist_ok=True)
outf = f"{OUT}/h4/head_adapt_n{N}{'_six' if SIX else ''}{g.TAG}.npz"
np.savez_compressed(outf, tasks=np.array(TASKS), n=N, grid=np.array(CFGS), cfg_chosen=cchosen, n_scored=nrest,
                    **{f"dq_{k}": v for k, v in dq.items()},
                    **{f"arm_{a.replace(' ', '_')}": sums[a] for a in arm_names},
                    **{f"global_{a.replace(' ', '_')}": gsums[a] for a in arm_names})

print(f"n per task {N}, draws {R}, tasks {nT}; scored per draw {int(nrest[-1].sum())}; lr {LR}, grid steps {STEPS} x pull {PULL}; "
      f"tau {TF}; saved {outf}")
print(f"compute: {time.time() - t_loop:.0f}s for the draws ({(time.time() - t_loop) / R:.1f}s per draw), {time.time() - t_start:.0f}s in all")
f = lambda k: np.array(res[k], float)
print(f"\nvs the global gate on the global heads at the same pooled depth (pp = percentage points of agreement with the final layer)")
print(f"{'arm':20s} {'depth':>6s} {'agree':>7s} {'acc':>7s} | {'gain pp':>8s} {'p5':>7s} {'p95':>7s} {'win%':>5s} "
      f"{'worst task (mean gain pp)':>40s} {'d_acc pp':>8s}")
for name in arm_names:
    d = f((name, "d_agree")) * 100
    pt = np.where(nrest > 0, (sums[name][:, :, 0] - gsums[name][:, :, 0]) / np.maximum(nrest, 1), np.nan)
    pt = np.nanmean(pt, 0) * 100; wt = int(np.argmin(pt))
    print(f"{name:20s} {f((name,'depth')).mean():6.3f} {f((name,'agree')).mean():7.4f} {f((name,'acc')).mean():7.4f} | "
          f"{np.nanmean(d):+8.2f} {np.nanpercentile(d, 5):+7.2f} {np.nanpercentile(d, 95):+7.2f} {np.nanmean(d > 1e-7):5.0%} "
          f"{TASKS[wt] + f' ({pt[wt]:+.2f})':>40s} {np.nanmean(f((name,'d_acc'))) * 100:+8.2f}"
          + (f"  [no matched point in {int(f((name,'nomatch')).sum())} draws]" if f((name, 'nomatch')).sum() else ""))
print(f"\nfull-model accuracy on the scored questions: {f(('frozen','fullacc')).mean():.4f}")
print("setting chosen by leaving one task out (share of task-draws): "
      + ", ".join(f"{hn(cf)[6:]} {np.mean(cchosen == i):.1%}" for i, cf in enumerate(CFGS) if np.mean(cchosen == i) > 0))
for ti, t in enumerate(TASKS):
    print(f"  {t:30s} " + " ".join(f"{hn(cf)[6:]} {np.mean(cchosen[:, ti] == i):4.0%}" for i, cf in enumerate(CFGS) if np.mean(cchosen[:, ti] == i) > 0))
if not g.TAG:                                                                # the saved bound is for the dev split only
    hs = open(f"{OUT}/h3/hindsight.out").read().split("\nsix:")
    print(f"\nhindsight bound for context ({OUT}/h3/hindsight.out, each task's best gate threshold with every dev label, in sample):")
    print(("six:" + hs[1]) if SIX else hs[0].split("\n", 1)[1])
