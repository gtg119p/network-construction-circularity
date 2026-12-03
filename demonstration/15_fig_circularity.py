"""Figure 1 - where the circularity enters a network-based prediction pipeline.

Drawn at 10 in wide, placed at 6.5 in -> drawn font x 0.65 = printed font.
Body 14 pt drawn ~= 9 pt printed.
"""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family": "DejaVu Sans"})
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch

FIG_W, FIG_H = 10.0, 9.4
DISPLAY_W = 6.5
FP_BODY = round(9 * FIG_W / DISPLAY_W)    # ~14
FP_SMALL = round(7.5 * FIG_W / DISPLAY_W)  # ~12
FP_TITLE = round(10.5 * FIG_W / DISPLAY_W)  # ~16
FP_BAND = round(10 * FIG_W / DISPLAY_W)    # ~15

C_DATA = "#dbe9f6"
C_SUBJ = "#d7efd9"
C_POOL = "#fbdcdc"
C_MODEL = "#ece3f5"
C_OUT = "#fdf0d0"
E_OK = "#2c6fad"
E_BAD = "#c0392b"
E_GREY = "#666666"


def box(fig, ax, x, y, text, fc, ec, fs=FP_BODY, fw="normal", ha="center", va="center", pad=0.42):
    t = ax.text(x, y, text, ha=ha, va=va, fontsize=fs, fontweight=fw,
                multialignment="center", linespacing=1.35, clip_on=False,
                bbox=dict(boxstyle=f"round,pad={pad}", facecolor=fc, edgecolor=ec, linewidth=1.3))
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    return t, bb


def arrow(ax, p0, p1, color=E_GREY, style="-|>", lw=1.5, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=15,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2, clip_on=False))


def flow_row(fig, ax, y, items, x0=0.5, gap=0.55):
    """Place boxes left to right using measured extents; return list of bboxes."""
    bbs, x = [], x0
    for text, fc, ec, fw in items:
        t, bb = box(fig, ax, x, y, text, fc, ec, fw=fw, ha="left")
        # re-anchor: ax.text with ha='left' puts x at left edge of text, bbox pads outside
        bbs.append(bb)
        x = bb.x1 + gap
    return bbs


fig = plt.figure(figsize=(FIG_W, FIG_H))
fig.patch.set_facecolor("white")
gs = GridSpec(3, 1, figure=fig, height_ratios=[1.0, 1.15, 1.05], hspace=0.28)
axes = [fig.add_subplot(gs[i]) for i in range(3)]
for ax in axes:
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10)
    ax.axis("off")

# ── Band A: acyclic pipeline ────────────────────────────────────────────────
axA = axes[0]
axA.text(0.2, 9.9, "A   Acyclic pipeline: every construction step uses only the subject's own data",
         fontsize=FP_BAND, fontweight="bold", va="top", ha="left")
itemsA = [
    ("Subject $i$\ntime series", C_DATA, E_OK, "normal"),
    ("Connectivity\nestimated from\nsubject $i$ only", C_SUBJ, E_OK, "normal"),
    ("Threshold set\nfrom subject $i$'s\ndata only", C_SUBJ, E_OK, "normal"),
    ("Network $i$\nGraph measures", C_SUBJ, E_OK, "normal"),
    ("Cross-validation\nsplit", C_MODEL, E_OK, "normal"),
    ("Honest\naccuracy", C_OUT, E_OK, "bold"),
]
bbsA = flow_row(fig, axA, 6.0, itemsA, x0=0.4, gap=0.5)
for a, b in zip(bbsA[:-1], bbsA[1:]):
    arrow(axA, (a.x1, 6.0), (b.x0, 6.0), color=E_OK)
axA.text(10.0, 2.6, "Group labels are used only to score predictions — never to build features.",
         fontsize=FP_SMALL, style="italic", ha="center", color="#333333")

# ── Band B: the circular pipeline ───────────────────────────────────────────
axB = axes[1]
axB.text(0.2, 9.9, "B   Construction-stage circularity: group labels enter before the split",
         fontsize=FP_BAND, fontweight="bold", va="top", ha="left")
itemsB = [
    ("All subjects'\ntime series\n+ group labels", C_POOL, E_BAD, "normal"),
    ("Significance or\nthreshold computed\nACROSS subjects", C_POOL, E_BAD, "bold"),
    ("Network $i$\ninherits group\nstructure", C_POOL, E_BAD, "normal"),
    ("Graph measures\n(betweenness,\nmiddleman power)", C_MODEL, E_GREY, "normal"),
    ("Cross-validation\nsplit", C_MODEL, E_GREY, "normal"),
    ("Inflated\naccuracy", C_OUT, E_BAD, "bold"),
]
bbsB = flow_row(fig, axB, 5.6, itemsB, x0=0.4, gap=0.5)
for a, b in zip(bbsB[:-1], bbsB[1:]):
    arrow(axB, (a.x1, 5.6), (b.x0, 5.6), color=E_BAD)

# the leakage site marker
site_x = (bbsB[1].x0 + bbsB[1].x1) / 2
axB.text(site_x, bbsB[1].y0 - 1.25, "LEAKAGE SITE", fontsize=FP_BODY, fontweight="bold",
         color=E_BAD, ha="center", va="top")
arrow(axB, (site_x, bbsB[1].y0 - 1.00), (site_x, bbsB[1].y0 - 0.08), color=E_BAD, lw=2.0)

# the split comes too late
split_x = (bbsB[4].x0 + bbsB[4].x1) / 2
axB.text(split_x, bbsB[4].y0 - 1.25, "the split happens here —\nthree steps too late",
         fontsize=FP_SMALL, ha="center", va="top", color=E_BAD, style="italic")
arrow(axB, (split_x, bbsB[4].y0 - 1.00), (split_x, bbsB[4].y0 - 0.08), color=E_BAD, ls=(0, (3, 2)))

# ── Band C: why validation cannot detect it ─────────────────────────────────
axC = axes[2]
axC.text(0.2, 9.9, "C   Why resampling cannot detect it, and what can",
         fontsize=FP_BAND, fontweight="bold", va="top", ha="left")
rows = [
    ("Stricter cross-validation\n(leave-one-out,\nrepeated $k$-fold)", "does not help", E_BAD,
     "the held-out subject's own\nnetwork already carries the label"),
    ("Permutation test on labels", "does not help", E_BAD,
     "permuting labels leaves the\nconstructed networks untouched"),
    ("Within- vs between-group\nnetwork similarity", "detects strong forms", E_OK,
     "compared with own-data networks;\ncan miss mild pooling"),
    ("Within-group variance of\nthe derived measure", "detects pooling", "#b9770e",
     "falls with or without labels,\nso it does not show label use"),
]
y = 7.9
for label, verdict, col, why in rows:
    t1, b1 = box(fig, axC, 0.4, y, label, "#f2f2f2", E_GREY, fs=FP_SMALL, ha="left", va="top")
    t2, b2 = box(fig, axC, 7.3, y, verdict, "#ffffff", col, fs=FP_SMALL, fw="bold", ha="left", va="top")
    t3 = axC.text(b2.x1 + 0.55, y - 0.05, why, fontsize=FP_SMALL, ha="left", va="top",
                  color="#333333", linespacing=1.3)
    fig.canvas.draw()
    b3 = t3.get_window_extent(fig.canvas.get_renderer()).transformed(axC.transData.inverted())
    y = min(b1.y0, b2.y0, b3.y0) - 0.8

fig.savefig("figure1_circularity.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig("figure1_circularity.svg", bbox_inches="tight", facecolor="white", format="svg")
print("saved figure1_circularity.png/.svg")
