#!/usr/bin/env python
"""Reported networks of the ADNI demonstration: every number in Table 1 (except the controls computed by 19_additional_analyses.py) and Figure 4.

Constructions
  P05   : edge iff the previously reported per-connection p < 0.05 (significance-thresholded networks)
  K2800 : top 2,800 edges by the previously reported p-value per participant (7% density; the
          construction used for betweenness centrality in Figure 4)

For each construction:
  - consensus templates (majority: edge in >50% of group) and strict templates
    (edge in 100% of group), edge counts
  - pairwise Jaccard, within vs between group, all pairs
  - LOSO template matching on the constructed networks
  - repeated stratified 5-fold template matching (10 repeats)
  - label-permutation test of LOSO accuracy, networks NOT rebuilt (1,000 perms)
  - own-SEC control with k depending on the TRUE group (test-network-only control)
  - own-SEC control with a single label-free k (grand mean edge count)
Betweenness at K2800: monotone screen (all six ordered one-sided t-tests
p<0.05), BH-FDR on the worst p, node labels, within-group CV.

Usage: python 18_verify_demonstration.py --data-root ADNI_DIR --labels roi_labels.csv
"""
import argparse
import json
import os

import igraph as ig
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats

GROUPS = ["NC", "EMCI", "LMCI", "AD"]
OFF = ~np.eye(200, dtype=bool)
COMP = [("NC", "EMCI"), ("NC", "LMCI"), ("NC", "AD"), ("EMCI", "LMCI"), ("EMCI", "AD"), ("LMCI", "AD")]


def bh(p):
    p = np.asarray(p, float); n = p.size; o = np.argsort(p); r = p[o]
    q = np.minimum.accumulate((r * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = q
    return out


def jac(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


def build(PV, mode, K=2800):
    nets = {}
    for g in GROUPS:
        P = PV[g]; ns = P.shape[2]; m = np.zeros((ns, 200, 200), bool)
        for s in range(ns):
            pv = P[:, :, s].copy(); pv[~OFF] = 1.1
            if mode == "P05":
                a = pv < 0.05
            else:
                a = pv < np.partition(pv.ravel(), K)[K]
            a &= OFF
            m[s] = a
        nets[g] = m
    return nets


def flat(nets):
    X = np.concatenate([nets[g].reshape(nets[g].shape[0], -1) for g in GROUPS])
    y = np.concatenate([[i] * nets[g].shape[0] for i, g in enumerate(GROUPS)])
    return X, y


def classify(Xtr, ytr, Xte):
    tpl = [Xtr[ytr == c].mean(0) > 0.5 for c in range(4)]
    return np.array([int(np.argmax([jac(x, t) for t in tpl])) for x in Xte])


def loso(X, y, Xtest=None):
    Xtest = X if Xtest is None else Xtest
    pred = np.empty_like(y)
    for i in range(len(y)):
        tr = np.ones(len(y), bool); tr[i] = False
        pred[i] = classify(X[tr], y[tr], Xtest[i:i + 1])[0]
    return float((pred == y).mean())


def kfold(X, y, reps=10, seed=0):
    from sklearn.model_selection import StratifiedKFold
    accs = []
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(X, y):
            accs.append(float((classify(X[tr], y[tr], X[te]) == y[te]).mean()))
    return float(np.mean(accs)), float(np.std(accs))


def perm_loso(X, y, n=1000, seed=0):
    """Permute labels; networks are NOT rebuilt. Fast LOSO via leave-one-out template sums."""
    rng = np.random.RandomState(seed)
    Xf = X.astype(np.int32)

    def fast(yy):
        sums = np.stack([Xf[yy == c].sum(0) for c in range(4)])
        cnt = np.array([(yy == c).sum() for c in range(4)])
        correct = 0
        for i in range(len(yy)):
            s = sums.copy(); c = cnt.copy()
            s[yy[i]] -= Xf[i]; c[yy[i]] -= 1
            tpl = s > (c[:, None] / 2.0)
            inter = (tpl & X[i]).sum(1); uni = (tpl | X[i]).sum(1)
            correct += int(np.argmax(inter / np.maximum(uni, 1)) == yy[i])
        return correct / len(yy)

    true = fast(y)
    null = np.array([fast(rng.permutation(y)) for _ in range(n)])
    return true, float(null.mean()), float((1 + (null >= true).sum()) / (n + 1))


def own_sec_nets(SEC, k_by_group):
    out = {}
    for g in GROUPS:
        E = SEC[g]; ns = E.shape[2]; m = np.zeros((ns, 200, 200), bool)
        for s in range(ns):
            Es = E[:, :, s].copy(); np.fill_diagonal(Es, -np.inf)
            k = k_by_group[g]
            thr = np.sort(Es[OFF])[-k]
            a = Es >= thr; a &= OFF
            m[s] = a
        out[g] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder containing deconvolved/SEC, SEC_pvalue, SFC (data/README.md)")
    ap.add_argument("--labels", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "roi_labels.csv"))
    ap.add_argument("--out", default="demonstration_verification.json")
    ap.add_argument("--n-perm", type=int, default=1000)
    a = ap.parse_args()

    PV = {g: sio.loadmat(os.path.join(a.data_root, "deconvolved/SEC_pvalue", f"p_{g}1.mat"))[f"p_{g}1"] for g in GROUPS}
    SEC = {g: sio.loadmat(os.path.join(a.data_root, "deconvolved/SEC", f"{g}1_EC.mat"))[f"{g}1_conmat"] for g in GROUPS}
    n = {g: PV[g].shape[2] for g in GROUPS}
    R = {"n_per_group": n}

    for mode in ["P05", "K2800"]:
        nets = build(PV, mode)
        X, y = flat(nets)
        r = {}
        r["edges_per_subject_mean"] = {g: round(float(nets[g].sum((1, 2)).mean()), 1) for g in GROUPS}
        r["template_majority_edges"] = {g: int((nets[g].mean(0) > 0.5).sum()) for g in GROUPS}
        r["template_strict_edges"] = {g: int(nets[g].all(0).sum()) for g in GROUPS}
        wi, bw = [], []
        for gi, g in enumerate(GROUPS):
            A = nets[g].reshape(n[g], -1)
            wi += [jac(A[i], A[j]) for i in range(n[g]) for j in range(i + 1, n[g])]
            for h in GROUPS[gi + 1:]:
                B = nets[h].reshape(n[h], -1)
                bw += [jac(A[i], B[j]) for i in range(n[g]) for j in range(n[h])]
        r["jaccard_within_mean"] = round(float(np.mean(wi)), 4)
        r["jaccard_within_min"] = round(float(np.min(wi)), 4)
        r["jaccard_between_mean"] = round(float(np.mean(bw)), 4)
        r["jaccard_between_max"] = round(float(np.max(bw)), 4)
        r["n_pairs_within"], r["n_pairs_between"] = len(wi), len(bw)
        r["loso_acc"] = loso(X, y)
        r["kfold5x10_acc_mean"], r["kfold5x10_acc_sd"] = kfold(X, y)
        t, nm, p = perm_loso(X, y, n=a.n_perm)
        r["perm_true"], r["perm_null_mean"], r["perm_p"], r["perm_n"] = t, nm, p, a.n_perm
        k_grp = {g: int(round(nets[g].sum((1, 2)).mean())) for g in GROUPS}
        k_one = int(round(np.mean(np.concatenate([nets[g].sum((1, 2)) for g in GROUPS]))))
        for tag, kk in [("own_sec_k_by_true_group", k_grp), ("own_sec_k_label_free", {g: k_one for g in GROUPS})]:
            own = own_sec_nets(SEC, kk)
            Xo, _ = flat(own)
            r[tag] = {"k": kk, "loso_acc": loso(X, y, Xtest=Xo)}
        R[mode] = r
        print(mode, json.dumps(r), flush=True)

    # betweenness at K2800
    nets = build(PV, "K2800")
    BC = {g: np.array([ig.Graph.Adjacency(nets[g][s].astype(int).tolist(), mode="directed").betweenness(directed=True)
                       for s in range(n[g])]) for g in GROUPS}
    sig = np.ones(200, bool); worst = np.zeros(200)
    for g1, g2 in COMP:
        t, p2 = stats.ttest_ind(BC[g1], BC[g2], axis=0)
        p1 = np.nan_to_num(np.where(t > 0, p2 / 2, 1 - p2 / 2), nan=1.0)
        sig &= p1 < 0.05; worst = np.maximum(worst, p1)
    q = bh(worst)
    lab = pd.read_csv(a.labels); lab.columns = [c.strip() for c in lab.columns]
    name = dict(zip(lab["ROI no."], lab["ROI name"].astype(str).str.strip()))
    hits = np.where(sig & (q < 0.05))[0]
    nodes = []
    for h in hits:
        means = [float(BC[g][:, h].mean()) for g in GROUPS]
        cvs = [float(BC[g][:, h].std() / BC[g][:, h].mean()) if BC[g][:, h].mean() > 0 else None for g in GROUPS]
        nodes.append({"roi": int(h + 1), "name": name.get(h + 1), "means": [round(m, 1) for m in means],
                      "cv": [round(c, 4) if c is not None else None for c in cvs],
                      "worst_p": float(worst[h]), "q": float(q[h])})
    nodes.sort(key=lambda d: d["worst_p"])
    allbc = np.vstack([BC[g] for g in GROUPS]); nz = allbc.sum(0) > 0
    med_cv = {g: round(100 * float(np.median(BC[g][:, nz].std(0) / BC[g][:, nz].mean(0).clip(1e-12))), 1) for g in GROUPS}
    R["BC_K2800"] = {"n_monotone_unc": int(sig.sum()), "n_monotone_fdr": int(len(hits)), "nodes": nodes,
                     "active_nodes": int(nz.sum()), "median_within_cv_pct_all_active_nodes": med_cv}
    print("BC", json.dumps(R["BC_K2800"]), flush=True)
    json.dump(R, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
