"""Method figure: (a) Kev-0.8B's 24 layers with an exit head after each of layers 1 to 23 for the every-head gate, and at three
layers for the sparse gate; (b) the paper's two support tickets through the sparse gate, from results/a100/kev-0.8b/sparse_example.out.
Also draws exit_loop.pdf for the appendix: the exit loop with blocking and pipelined checks, as a timeline of the host and the GPU.

Run from the repo root or from smoke/:
    uv run --project smoke/ext/kev python paper/figures/method.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

HERE = Path(__file__).parent
BLUE, LIGHT, ORANGE, RED, GRAY = "#1f5fbf", "#cfdcf2", "#d9822b", "#c0392b", "#555555"
plt.rcParams.update({"font.size": 6.5, "hatch.linewidth": 0.5})

FW, FH, AW = 5.5, 1.7, 0.56                                        # figure size in inches; (a)'s share of the width
fig = plt.figure(figsize=(FW, FH))
A = fig.add_axes([0.0, 0.0, AW, 1.0]); B = fig.add_axes([AW + 0.03, 0.0, 1 - AW - 0.03, 1.0])
YMAX = 9.6
ROUND = (FH / YMAX) / (FW * AW / 28)                                 # x units per y unit in (a), so a dot stays round
for ax in (A, B): ax.set_axis_off()


def dot(ax, x, y, r=0.2, color=ORANGE):
    """a circle of radius r (in y units) that stays round although the axes are not square."""
    ax.add_patch(Ellipse((x, y), 2 * r * ROUND, 2 * r, fc=color, ec="none", zorder=3))


def box(ax, x0, x1, y0, y1, fc, ec="none", text="", tc="black", hatch=None, lw=0.6, fs=6.5, z=2):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec=ec, lw=lw, hatch=hatch, zorder=z))
    if text: ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", color=tc, fontsize=fs, zorder=z + 1)


def arrow(ax, p, q, color=GRAY, lw=0.8, style="-|>", z=1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=6, lw=lw, color=color, zorder=z, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- (a) a head after every layer, and heads at three layers
SPARSE = (14, 15, 20)                                                # the heads the sparse gate keeps on Kev-0.8B (tab_sparse.tex)
A.set(xlim=(0, 28), ylim=(0, YMAX))
A.text(0.1, 9.2, "(a)", fontweight="bold", va="center")
for x, c, t in ((2.2, LIGHT, "Gated DeltaNet"), (11.3, BLUE, "full attention"), (19.4, ORANGE, "exit head")):
    if c == ORANGE: dot(A, x + 0.35, 9.2, r=0.25)
    else: box(A, x, x + 0.7, 8.9, 9.5, c)
    A.text(x + 0.95, 9.2, t, va="center", fontsize=7)
X0, W, STEP = 5.4, 0.72, 0.81
for y, name, cost, heads in ((6.1, "every-head\ngate", "23 heads: up to 13.3 layers of extra time", range(1, 24)),
                             (2.0, "sparse\ngate", "3 heads: up to 1.7 layers of extra time", SPARSE)):
    A.text(0.1, y + 0.6, name, va="center", fontsize=6.3, fontweight="bold")
    for i in range(24):
        full, x = (i + 1) % 4 == 0, X0 + STEP * i
        box(A, x, x + W, y, y + 1.2, BLUE if full else LIGHT)
        if i + 1 in heads:
            A.plot([x + W / 2] * 2, [y, y - 0.45], color=GRAY, lw=0.5, zorder=1); dot(A, x + W / 2, y - 0.65, r=0.22)
            if len(heads) == 3: A.text(x + W / 2 + {14: -0.22, 15: 0.22}.get(i + 1, 0), y + 1.65, str(i + 1), ha="center", va="center", fontsize=6, zorder=4)
    box(A, X0 + STEP * 24 + 0.1, 27.6, y, y + 1.2, "white", ec=GRAY, text="pointer\nhead", fs=5.6)
    A.text(X0, y - 1.5, cost, va="center", fontsize=7, color=GRAY)

# ---------------------------------------------------------------- (b) two tickets through the sparse gate
B.set(xlim=(0, 22), ylim=(0, YMAX))
B.text(0.1, 9.2, "(b)", fontweight="bold", va="center"); B.text(1.8, 9.2, "the sparse gate, setting $\\tau = 0.991$", va="center", fontsize=7)
CW, RUN, EXIT = 4.9, "#f7ead9", "#bfe3cb"
TICKETS = (("\u201cI was charged twice for order 1182\u2026\u201d", ("billing\n0.984", "billing\n0.993", None, None), 1, "exits at layer 15 after 2 checks"),
           ("\u201cThe shoes are too small, and you\u2026\u201d", ("billing\n0.957", "returns\n0.847", "billing\n0.908", "returns"), 3, "no score reaches $\\tau$: runs all 24 layers"))
for y, (msg, cells, ex, note) in zip((5.3, 0.9), TICKETS):
    B.text(0.6, y + 2.8, msg, va="center", fontsize=7, style="italic")
    for i, (cell, where) in enumerate(zip(cells, ("layer 14", "layer 15", "layer 20", "layer 24"))):
        x = 0.6 + i * (CW + 0.35)
        box(B, x, x + CW, y, y + 1.6, "white" if cell is None else EXIT if i == ex else RUN, ec="#bbbbbb" if cell is None else GRAY, text=cell or "skipped",
            tc="#999999" if cell is None else "black", fs=6.6)
        B.text(x + CW / 2, y + 2.05, where, ha="center", va="center", fontsize=6.2, color=GRAY)
    B.text(0.6, y - 0.6, note, va="center", fontsize=6.8, color=GRAY)

# ---------------------------------------------------------------- exit_loop.pdf (appendix): the exit loop, host and GPU
fig2 = plt.figure(figsize=(2.6, 1.85)); B = fig2.add_axes([0, 0, 1, 1]); B.set_axis_off()
B.set(xlim=(0, 22), ylim=(0, 10.6))
T0, U = 3.0, 1.05                                                   # time zero and width of one time unit (a layer takes 4, a head 2)


def lane_row(y, label, blocking):
    """host lane at y+1.5, GPU lane at y; returns the time the answer is ready. A check is the exit head's kernels on the
    GPU and then the host's read of the head's answer. Widths follow Kev-0.8B's measured costs: a head about half a layer,
    a read about a fifth of a head."""
    B.text(0.1, y + 3.15, label, fontweight="bold", va="center", fontsize=6)
    B.text(T0 - 0.4, y + 2.05, "host", ha="right", va="center", color=GRAY, fontsize=6); B.text(T0 - 0.4, y + 0.55, "GPU", ha="right", va="center", color=GRAY, fontsize=6)
    gy, hy = (y, y + 1.1), (y + 1.5, y + 2.6)
    LAYER, HEAD, READ = 4 * U, 2 * U, 0.45 * U
    t = T0
    for k in (1, 2):
        box(B, t, t + LAYER, *gy, BLUE, text=f"layer {k}", tc="white", fs=6); t += LAYER
        box(B, t, t + HEAD, *gy, ORANGE, text="head", tc="white", fs=5.4); t += HEAD
        box(B, t, t + READ, *hy, ORANGE)                              # the read starts when the head is done
        B.text(t - 0.2, y + 2.05, "read", ha="right", va="center", color=ORANGE, fontsize=5.4)
        if blocking:                                                  # the GPU idles for the read, then gets the next layer
            box(B, t, t + READ, *gy, "#eeeeee", ec="#999999", hatch="////", lw=0.3); t += READ
    end = t if blocking else t + READ
    if not blocking:                                                  # layer 3 was issued before the second read came back
        box(B, t, t + 0.8 * LAYER, *gy, "white", ec=RED, hatch="////", lw=0.6, text="")
        B.text(t + 0.4 * LAYER, y + 0.55, "wasted", ha="center", va="center", color=RED, fontsize=5.2, zorder=5,
               bbox=dict(fc="white", ec="none", pad=0.3))
    B.plot([end, end], [y - 0.15, y + 2.8], color="black", lw=0.8, ls="--", zorder=4)
    B.text(end + 0.25, y + 2.05, "answer\nready", fontsize=5.6, va="center", ha="left")
    return end


e1 = lane_row(6.2, "blocking: the GPU waits for each read", True)
e2 = lane_row(1.7, "pipelined: the next layer is issued first", False)
arrow(B, (T0, 0.5), (19.6, 0.5)); B.text(19.9, 0.5, "time", va="center", fontsize=5.8)

for ext in ("pdf", "png"):
    fig.savefig(HERE / f"method.{ext}", dpi=220); fig2.savefig(HERE / f"exit_loop.{ext}", dpi=220)
from matplotlib.transforms import Bbox                                 # slides/ shows the two panels apart, without (a)'s legend row
fig.savefig(HERE / "method_heads_slide.png", dpi=400, bbox_inches=Bbox([[0, 0.02], [FW * AW, 1.33]]))
fig.savefig(HERE / "method_tickets_slide.png", dpi=400, bbox_inches=Bbox([[FW * (AW + 0.03), 0], [FW, FH]]))
print("wrote", HERE / "method.pdf", "and exit_loop.pdf")
