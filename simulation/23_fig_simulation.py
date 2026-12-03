"""Figure 2: simulation of construction-stage circularity. Reads sim_results.json (default: the reported results in ../expected/), writes figure2_simulation.png.

Usage: python 23_fig_simulation.py [--results ../expected/sim_results.json] [--out figure2_simulation.png]"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

_ap = argparse.ArgumentParser()
_ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "expected", "sim_results.json"))
_ap.add_argument("--out", default="figure2_simulation.png")
ARGS = _ap.parse_args()


def apply_figure_style(*, frame="open", font=None, sizes=(8, 7, 6), grid=False):
    """Set matplotlib rcParams for publication-grade output. Call once before plotting.

    This sets mechanics (role-mapped font-size ladder, outward ticks, frameless
    legends, 300-dpi save, Type-42 embedded fonts) — not a house aesthetic.
    Frame, font and the size ladder are parameters.

    frame : 'open' (bottom+left spines, default) | 'boxed' (all four) | 'none'
    font  : sans-serif family name; None = system default sans-serif
    sizes : (base, secondary, tick) — titles/axis-labels, legend/annotation, ticks
    grid  : whether to draw axes.grid (default False)
    """
    import matplotlib as mpl
    if frame not in ("open", "boxed", "none"):
        raise ValueError(f"frame must be 'open'|'boxed'|'none', got {frame!r}")

    try:
        import os, sys, glob, matplotlib.font_manager as fm
        fdir = os.path.join(os.environ.get("CONDA_PREFIX") or sys.prefix, "fonts")
        if os.path.isdir(fdir):
            known = {f.fname for f in fm.fontManager.ttflist}
            for f in glob.glob(os.path.join(fdir, "*.ttf")):
                if f not in known:
                    fm.fontManager.addfont(f)
    except Exception:
        pass
    base, secondary, tick = sizes
    boxed = (frame == "boxed")
    rc = {
        "font.family": "sans-serif",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "legend.fontsize": secondary,
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed,
        "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
        "axes.grid": bool(grid),
        "legend.frameon": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.labelweight": "normal",
        "lines.linewidth": 1.2,
        "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    if font:
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    mpl.rcParams.update(rc)


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case="lower", fontsize=None):
    """Bold panel letter outside the top-left corner of the axes."""
    import matplotlib.pyplot as plt
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    s = letter.lower() if case == "lower" else letter.upper()
    ax.text(dx, dy, s, transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


SR = json.load(open(ARGS.results))
D_ = pd.DataFrame(SR["rows"])

COL = {"leaky": "#D55E00", "label_free": "#0072B2", "in_fold": "#009E73"}
NAME = {"leaky": "label-stratified, before split", "label_free": "label-free, before split", "in_fold": "label-stratified, inside folds"}


def series(d, cons, col):
    sub = D_[(D_.effect == d) & ((D_.construction == cons) | (D_.construction == "honest"))]
    g = sub.groupby("lam")[col]
    return g.mean().index.values, g.mean().values, sub


SIM = {}
S5 = D_[D_.effect == 0.5].groupby(["construction", "lam"]).lr_kfold.mean()
SIM["honest_d5"] = S5[("honest", 0.0)]
SIM["in_fold_d5_lam03"] = S5[("in_fold", 0.3)]



apply_figure_style(sizes=(8, 7, 6))
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
for ax, d in ((axs[0, 0], 0.0), (axs[0, 1], 0.5)):
    for cons in ("label_free", "in_fold", "leaky"):
        x, m_, sub = series(d, cons, "lr_kfold"); sub = sub[sub.construction == cons]
        ax.scatter(sub.lam + np.random.RandomState(1).uniform(-0.008, 0.008, len(sub)), 100 * sub.lr_kfold, s=4, color=COL[cons], alpha=0.25, lw=0)
        ax.plot(x, 100 * m_, "--" if cons == "in_fold" else "-", marker="o", color=COL[cons], ms=3.5 if cons != "in_fold" else 2.5, lw=1.6 if cons == "leaky" else 1.1, zorder=4 if cons == "in_fold" else 3)
    honest = D_[(D_.effect == d) & (D_.construction == "honest")].lr_kfold.mean()
    ax.axhline(50, ls=":", color="0.5", lw=0.8); ax.text(0.93, 51.5, "chance", ha="right", va="bottom", color="0.4", fontsize=6)
    ax.set_ylim(35, 103); ax.set_xlabel("pooled influence on each network (λ)"); ax.margins(x=0.04)
axs[0, 0].set_ylabel("cross-validated accuracy (%)")
axs[0, 0].set_title("No true group difference: only label-stratified\npooling before the split inflates accuracy", loc="left")
axs[0, 1].set_title("True group difference (d = 0.5): pooling inside the\nfolds stays near own-data accuracy up to λ = 0.5", loc="left")
for cons, yv in (("leaky", 93), ("label_free", 44), ("in_fold", 39)):
    axs[0, 0].text(0.52, yv, NAME[cons], color=COL[cons], fontsize=7, va="center")
axs[0, 1].text(0.02, 58, f"λ = 0, each network from own data: {SIM['honest_d5'] * 100:.0f}%", fontsize=6, color="0.3")
ax = axs[1, 0]
for d, ls in ((0.0, "-"), (0.5, "--")):
    for cons in ("leaky", "label_free"):
        x, m_, _ = series(d, cons, "gap_z"); ax.plot(x, m_, ls, marker="o", ms=3, color=COL[cons], lw=1.3 if cons == "leaky" else 1.0)
    ax.axhline(D_[(D_.effect == d) & (D_.construction == "honest")].own_gap_z.mean(), color="0.35", lw=0.8, ls=ls)
ax.set_yscale("symlog", linthresh=2); ax.set_yticks([0, 1, 2, 5, 10, 20, 50, 100]); ax.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
ax.set_ylim(-1, 130); ax.set_xlabel("pooled influence on each network (λ)"); ax.set_ylabel("within- minus between-group\nsimilarity, permutation z")
ax.set_title("Diagnostic 1 (permutation z) flags label-stratified\npooling against own-data networks (grey)", loc="left")
ax.text(0.99, 8.3, "own data, d = 0.5", ha="right", fontsize=6, color="0.3"); ax.text(0.6, 0.5, "own data, d = 0", ha="right", fontsize=6, color="0.3")
ax.text(0.99, 0.03, "solid: d = 0   dashed: d = 0.5", ha="right", va="bottom", fontsize=6, color="0.3", transform=ax.transAxes)
ax = axs[1, 1]
for cons in ("label_free", "in_fold", "leaky"):
    x, m_, _ = series(0.0, cons, "cv_ratio_to_own")
    ax.plot(x, m_, "--" if cons == "in_fold" else "-", marker="o", ms=3 if cons == "leaky" else 2, color=COL[cons], lw=2.4 if cons == "label_free" else (1.4 if cons == "leaky" else 1.0), zorder={"label_free": 2, "leaky": 3, "in_fold": 4}[cons])
ax.set_ylim(-0.04, 1.06); ax.set_xlabel("pooled influence on each network (λ)"); ax.set_ylabel("within-group spread of node degree\n(ratio to own-data networks)")
ax.set_title("Diagnostic 2 falls with any pooling, with or\nwithout labels, so it detects pooling only", loc="left")
ax.text(0.12, 0.22, "the three constructions coincide\n(no true group difference)", fontsize=6, color="0.3")
for a_, l in zip(axs.ravel(), "abcd"):
    panel_letter(a_, l)
fig.tight_layout(h_pad=1.6, w_pad=1.4)
fig.savefig(ARGS.out, dpi=300)
