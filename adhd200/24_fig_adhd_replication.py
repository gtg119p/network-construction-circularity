"""Figure 3: ADHD-200 replication. Reads adhd_results.json (default: the reported results in ../expected/), writes figure3_adhd200.png.

Usage: python 24_fig_adhd_replication.py [--results ../expected/adhd_results.json] [--out figure3_adhd200.png]"""
import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ap = argparse.ArgumentParser()
_ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "expected", "adhd_results.json"))
_ap.add_argument("--out", default="figure3_adhd200.png")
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


AR = json.load(open(ARGS.results))

# Apply figure style

apply_figure_style(sizes=(8, 7, 6))

COL = {"leaky": "#D55E00", "label_free": "#0072B2", "in_fold": "#009E73"}

R_ = {(r_["kind"], r_["lam"]): r_ for r_ in AR["rows"]}
own = R_[("own", 0.0)]

fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})

ax = axs[0]
for cons in ("label_free", "in_fold", "leaky"):
    xs = [0.0] + AR["meta"]["lams"]
    ys = [own["logreg_kfold"]] + [R_[(f"blend:{cons}", l)]["logreg_kfold"] for l in AR["meta"]["lams"]]
    ax.plot(xs, [100 * v for v in ys], "--" if cons == "in_fold" else "-", marker="o", ms=3, color=COL[cons], lw=1.6 if cons == "leaky" else 1.1)
ax.axhline(50, ls=":", color="0.5", lw=0.8)
ax.set_ylim(40, 103)
ax.set_xlabel("pooled influence (λ)")
ax.set_ylabel("balanced accuracy, 5-fold (%)")
ax.set_title("Blended construction", loc="left")
ax.text(0.56, 84, "label-stratified,\nbefore split", color=COL["leaky"], fontsize=6.5, va="center")
ax.text(0.45, 66, "label-free,\nbefore split", color=COL["label_free"], fontsize=6.5)
ax.text(0.45, 42, "label-stratified,\ninside folds", color=COL["in_fold"], fontsize=6.5)

ax = axs[1]
labs = ["own\ndata", "label-\nfree", "inside\nfolds", "label-\nstratified"]
vals = [own, R_[("consensus:label_free", 0.0)], R_[("consensus:in_fold", 0.0)], R_[("consensus:leaky", 0.0)]]
cols_ = ["0.55", COL["label_free"], COL["in_fold"], COL["leaky"]]
xb = np.arange(4)
ax.bar(xb - 0.18, [100 * v["logreg_kfold"] for v in vals], 0.36, color=cols_, label="5-fold")
ax.bar(xb + 0.18, [100 * v["logreg_loso"] for v in vals], 0.36, color=cols_, alpha=0.45, hatch="///", edgecolor="white", label="leave-site-out")
ax.axhline(50, ls=":", color="0.5", lw=0.8)
ax.set_xticks(xb)
ax.set_xticklabels(labs, fontsize=6.5)
ax.set_ylim(40, 103)
ax.set_xlabel("consensus mask built")
ax.set_title("Group consensus mask", loc="left")
ax.legend(frameon=False, fontsize=6, loc="upper left")

ax = axs[2]
names = ["own data", "blend, label-free", "blend, label-strat.", "mask, label-free", "mask, label-strat."]
zs = [own["gap_z"], R_[("blend:label_free", 0.3)]["gap_z"], R_[("blend:leaky", 0.3)]["gap_z"], R_[("consensus:label_free", 0.0)]["gap_z"], R_[("consensus:leaky", 0.0)]["gap_z"]]
cz = ["0.55", COL["label_free"], COL["leaky"], COL["label_free"], COL["leaky"]]
ax.barh(np.arange(5)[::-1], zs, color=cz)
ax.set_xscale("log")
ax.set_yticks(np.arange(5)[::-1])
ax.set_yticklabels(names, fontsize=6.5)
for yi, z in zip(np.arange(5)[::-1], zs):
    ax.text(z * 1.2, yi, f"{z:.1f}", va="center", fontsize=6)
ax.set_xlim(0.1, 5000)
ax.set_xlabel("permutation z, within- minus\nbetween-group similarity")
ax.set_title("Diagnostic 1 (blends at λ = 0.3)", loc="left")

for a_, l in zip(axs, "abc"):
    panel_letter(a_, l)

fig.tight_layout(w_pad=0.8)
fig.savefig(ARGS.out, dpi=300)
plt.close(fig)
