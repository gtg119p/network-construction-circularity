#!/usr/bin/env python
"""Figure 4: three signatures in the previously reported networks, all at one construction (top 2,800 edges, 7% density).

Every number drawn is read from demonstration_verification.json, written by
18_verify_demonstration.py; the network and betweenness values are recomputed here with the
same functions so that the figure and the receipt cannot diverge (asserted below).

Usage: python 16_fig_evidence.py --data-root ADNI_DIR --receipt demonstration_verification.json
"""
import argparse
import importlib.util
import json
import os

import igraph as ig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("v18", os.path.join(here, "18_verify_demonstration.py"))
v18 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v18)
GROUPS = v18.GROUPS
COL = {"NC": "#4878a8", "EMCI": "#6aa84f", "LMCI": "#e69138", "AD": "#c0392b"}

matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
                            "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                            "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder containing deconvolved/SEC, SEC_pvalue, SFC (data/README.md)")
    ap.add_argument("--receipt", default="demonstration_verification.json")
    ap.add_argument("--out", default="figure4_evidence.png")
    a = ap.parse_args()
    R = json.load(open(a.receipt)); K = R["K2800"]; B = R["BC_K2800"]

    PV = {g: sio.loadmat(os.path.join(a.data_root, "deconvolved/SEC_pvalue", f"p_{g}1.mat"))[f"p_{g}1"] for g in GROUPS}
    nets = v18.build(PV, "K2800")
    n = {g: nets[g].shape[0] for g in GROUPS}
    wi, bw = [], []
    for gi, g in enumerate(GROUPS):
        A = nets[g].reshape(n[g], -1)
        wi += [v18.jac(A[i], A[j]) for i in range(n[g]) for j in range(i + 1, n[g])]
        for h in GROUPS[gi + 1:]:
            Bm = nets[h].reshape(n[h], -1)
            bw += [v18.jac(A[i], Bm[j]) for i in range(n[g]) for j in range(n[h])]
    assert len(wi) == K["n_pairs_within"] and len(bw) == K["n_pairs_between"]
    assert abs(np.mean(wi) - K["jaccard_within_mean"]) < 1e-4 and abs(np.mean(bw) - K["jaccard_between_mean"]) < 1e-4

    node = B["nodes"][0]
    roi = node["roi"]
    bc = {g: np.array([ig.Graph.Adjacency(nets[g][s].astype(int).tolist(), mode="directed").betweenness(directed=True)[roi - 1]
                       for s in range(n[g])]) for g in GROUPS}
    for gi, g in enumerate(GROUPS):
        assert abs(bc[g].mean() - node["means"][gi]) < 0.06
    med_cv = 100 * float(np.median(node["cv"]))

    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})

    ax = axes[0]
    bins = np.linspace(0, 1, 51)
    ax.hist(bw, bins=bins, color="#9e9e9e", label=f"between ({len(bw):,})")
    ax.hist(wi, bins=bins, color="#c0392b", label=f"within ({len(wi):,})")
    ax.set_xlabel("Jaccard similarity of binary networks")
    ax.set_ylabel("participant pairs")
    ax.set_title(f"a  Within {K['jaccard_within_mean']:.2f}, between {K['jaccard_between_mean']:.2f}", loc="left")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.6, 0.6), title="group pairs", title_fontsize=7)

    ax = axes[1]
    rng = np.random.RandomState(0)
    for i, g in enumerate(GROUPS):
        ax.scatter(i + rng.uniform(-0.18, 0.18, n[g]), bc[g], s=6, color=COL[g], alpha=0.8, lw=0)
        ax.plot([i - 0.28, i + 0.28], [bc[g].mean()] * 2, color="black", lw=1.2)
    ax.set_xticks(range(4)); ax.set_xticklabels(GROUPS)
    rname = node["name"][0].upper() + node["name"][1:].lower()
    ax.set_ylabel(f"betweenness, {rname.lower()}")
    ax.set_title(f"b  {rname}\nmedian within-group CV {med_cv:.1f}%", loc="left")

    ax = axes[2]
    acc_c, acc_o = 100 * K["loso_acc"], 100 * K["own_sec_k_label_free"]["loso_acc"]
    bars = ax.bar([0, 1], [acc_c, acc_o], color=["#c0392b", "#4878a8"], width=0.62)
    ax.axhline(25, color="#555555", ls="--", lw=0.9)
    ax.text(1.58, 25, "chance", fontsize=7, color="#555555", ha="left", va="center", clip_on=False)
    for b_, v in zip(bars, [acc_c, acc_o]):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=7.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["networks as\nconstructed", "own\nconnectivity"])
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(0, 115)
    ax.set_ylabel("classification accuracy (%)")
    ax.set_title(f"c  Permutation $p$ = {K['perm_p']:.3f}\nfor the 100% result", loc="left")

    fig.tight_layout(w_pad=1.2)
    fig.savefig(a.out, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(a.out.replace(".png", ".svg"), bbox_inches="tight", facecolor="white")
    print(json.dumps({"roi": roi, "name": node["name"], "median_cv_pct": round(med_cv, 1),
                      "acc_constructed": acc_c, "acc_own_label_free": acc_o, "perm_p": K["perm_p"]}))


if __name__ == "__main__":
    main()
