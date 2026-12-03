#!/usr/bin/env python
"""Figure 5: demonstration results across network-construction settings.

Reads threshold_sweep_demonstration.json (written by 20_threshold_sweep.py); draws nothing that is not in it.
Usage: python 21_fig_threshold_sweep.py --sweep threshold_sweep_demonstration.json --out figure5_threshold_sweep.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                            "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                            "axes.spines.top": False, "axes.spines.right": False})
C_CON, C_OWN, C_B = "#c0392b", "#4878a8", "#7f7f7f"
C_W, C_BT = "#6a3d9a", "#33a02c"     # similarity panels use their own colours (not the accuracy colours)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="threshold_sweep_demonstration.json")
    ap.add_argument("--out", default="figure5_threshold_sweep.png")
    a = ap.parse_args()
    S = json.load(open(a.sweep))
    Pp = [r for r in S if r["kind"] == "p"]
    Pk = [r for r in S if r["kind"] == "k"]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), sharey="row")
    panels = [(Pp, "significance threshold ($p$ <)", [f"{r['value']:g}" for r in Pp]),
              (Pk, "fixed density (% of possible connections)", [f"{r['density_pct']:.0f}" for r in Pk])]
    for col, (R, xl, labs) in enumerate(panels):
        x = np.arange(len(R))
        ev = np.array([r["participants_with_no_connections"] == 0 for r in R])
        ax = axes[0, col]
        for i in np.where(~ev)[0]:
            ax.axvspan(i - 0.5, i + 0.5, color="#eeeeee", lw=0)
        ax.plot(x[ev], [100 * r["loso_acc"] for r, e in zip(R, ev) if e], "o-", color=C_CON, ms=4,
                label="networks as constructed")
        xo = [i for i, r in enumerate(R) if "own_acc" in r and ev[i]]
        ax.plot(xo, [100 * R[i]["own_acc"] for i in xo], "s-", color=C_OWN, ms=4, label="own connectivity (single $k$)")
        ax.axhline(25, color="#555555", ls="--", lw=0.8)
        ax.set_ylim(0, 108)
        ax.set_xticks(x); ax.set_xticklabels(labs)
        ax.set_title(("a" if col == 0 else "b") + "  Accuracy, all 132 participants", loc="left")
        if col == 0:
            ax.set_ylabel("classification accuracy (%)")
            if (~ev).any():
                mid = np.where(~ev)[0].mean()
                ax.text(mid, 50, "networks\nmostly empty", ha="center", va="center", fontsize=7, color="#666666")
                ax.text(mid, 26.5, "chance", fontsize=7, color="#555555", ha="center", va="bottom")
        ax = axes[1, col]
        for i in np.where(~ev)[0]:
            ax.axvspan(i - 0.5, i + 0.5, color="#eeeeee", lw=0)
        ax.plot(x[ev], [r["jaccard_within_mean"] for r, e in zip(R, ev) if e], "-", color=C_W, ms=4, marker="D", label="pairs within a group")
        ax.plot(x[ev], [r["jaccard_between_mean"] for r, e in zip(R, ev) if e], "-", color=C_BT, ms=4, marker="^", label="pairs between groups")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_xlabel(xl)
        ax.set_title(("c" if col == 0 else "d") + "  Similarity of participant pairs", loc="left")
        if col == 0:
            ax.set_ylabel("mean Jaccard similarity")
    axes[0, 1].legend(frameon=False, loc="center right")
    axes[1, 1].legend(frameon=False, loc="center right")
    fig.tight_layout(h_pad=1.4, w_pad=1.2)
    fig.savefig(a.out, dpi=300, bbox_inches="tight", facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
