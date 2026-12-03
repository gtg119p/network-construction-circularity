#!/usr/bin/env python
"""Threshold sweep of the demonstration: the same constructions, classifier and control as
18_verify_demonstration.py, repeated across significance thresholds and fixed densities.

For each setting: connections per participant, within/between-group Jaccard similarity (all pairs),
leave-one-subject-out template-matching accuracy, label-permutation test (networks not rebuilt), and the
own-connectivity control with one label-free edge count k (the grand-mean edge count of the setting).
The two settings already reported (p < 0.05; 2,800 connections) are asserted to reproduce
demonstration_verification.json exactly.

Usage: python 20_threshold_sweep.py --data-root ADNI_DIR --receipt demonstration_verification.json
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
from scipy.stats import binomtest

GROUPS = ["NC", "EMCI", "LMCI", "AD"]
OFF = ~np.eye(200, dtype=bool)
NPOSS = int(OFF.sum())                        # 39,800 possible directed connections
P_GRID = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
K_GRID = [398, 796, 1194, 1990, 2800, 3980, 5970, 7960]


def load(root):
    PV = {g: sio.loadmat(os.path.join(root, "deconvolved/SEC_pvalue", f"p_{g}1.mat"))[f"p_{g}1"] for g in GROUPS}
    EC = {g: sio.loadmat(os.path.join(root, "deconvolved/SEC", f"{g}1_EC.mat"))[f"{g}1_conmat"] for g in GROUPS}
    return PV, EC


def build(PV, kind, val):
    """Binary directed networks, identical in definition to 18_verify_demonstration.build."""
    X, y = [], []
    for gi, g in enumerate(GROUPS):
        P = PV[g]
        for s in range(P.shape[2]):
            pv = P[:, :, s].copy(); pv[~OFF] = 1.1
            a = (pv < val) if kind == "p" else (pv < np.partition(pv.ravel(), val)[val])
            a &= OFF
            X.append(a.ravel()); y.append(gi)
    return np.array(X), np.array(y)


def own_nets(EC, k):
    X = []
    for g in GROUPS:
        E = EC[g]
        for s in range(E.shape[2]):
            Es = E[:, :, s].copy(); np.fill_diagonal(Es, -np.inf)
            thr = np.sort(Es[OFF])[-k]
            a = (Es >= thr) & OFF
            X.append(a.ravel())
    return np.array(X)


def loso(X, y, Xtest=None):
    """Leave-one-subject-out template matching; majority-consensus templates from training participants."""
    Xtest = X if Xtest is None else Xtest
    Xi = X.astype(np.int32)
    sums = np.stack([Xi[y == c].sum(0) for c in range(4)])
    cnt = np.array([(y == c).sum() for c in range(4)])
    correct = 0
    for i in range(len(y)):
        s = sums.copy(); c = cnt.copy()
        s[y[i]] -= Xi[i]; c[y[i]] -= 1
        tpl = s > (c[:, None] / 2.0)
        inter = (tpl & Xtest[i]).sum(1); uni = (tpl | Xtest[i]).sum(1)
        correct += int(np.argmax(inter / np.maximum(uni, 1)) == y[i])
    return correct / len(y)


def jaccard_summary(X, y):
    Xf = X.astype(np.float32)
    inter = Xf @ Xf.T
    sz = Xf.sum(1)
    uni = sz[:, None] + sz[None, :] - inter
    J = np.where(uni > 0, inter / np.maximum(uni, 1), 0.0)
    iu = np.triu_indices(len(y), 1)
    same = (y[:, None] == y[None, :])[iu]
    Jv = J[iu]
    return {"within_mean": float(Jv[same].mean()), "within_min": float(Jv[same].min()),
            "between_mean": float(Jv[~same].mean()), "between_max": float(Jv[~same].max()),
            "n_within": int(same.sum()), "n_between": int((~same).sum())}


def run_setting(args):
    kind, val, root, n_perm = args
    PV, EC = load(root)
    X, y = build(PV, kind, val)
    n = len(y)
    edges = X.sum(1)
    out = {"kind": kind, "value": val,
           "density_pct": round(100 * (val / NPOSS if kind == "k" else edges.mean() / NPOSS), 3),
           "edges_mean_by_group": {g: round(float(edges[y == i].mean()), 1) for i, g in enumerate(GROUPS)},
           "participants_with_no_connections": int((edges == 0).sum())}
    out.update({"jaccard_" + k: v for k, v in jaccard_summary(X, y).items()})
    acc = loso(X, y)
    rng = np.random.RandomState(0)
    null = np.array([loso(X, rng.permutation(y)) for _ in range(n_perm)])
    out.update({"loso_acc": acc, "perm_null_mean": float(null.mean()),
                "perm_p": float((1 + (null >= acc).sum()) / (n_perm + 1)), "perm_n": n_perm})
    k_one = int(round(edges.mean()))
    if k_one >= 1:
        a_own = loso(X, y, Xtest=own_nets(EC, k_one))
        kk = int(round(a_own * n))
        out.update({"own_k": k_one, "own_acc": a_own, "own_binom_p": float(binomtest(kk, n, 0.25, alternative="greater").pvalue)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder containing deconvolved/SEC, SEC_pvalue, SFC (data/README.md)")
    ap.add_argument("--receipt", default="demonstration_verification.json")
    ap.add_argument("--out", default="threshold_sweep_demonstration.json")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [("p", v, a.data_root, a.n_perm) for v in P_GRID] + [("k", v, a.data_root, a.n_perm) for v in K_GRID]
    with Pool(a.workers) as pool:
        res = pool.map(run_setting, jobs)
    # Benjamini-Hochberg and Holm correction of the own-connectivity binomial p-values across evaluable settings
    ev = [r for r in res if r["participants_with_no_connections"] == 0 and "own_binom_p" in r]
    p = np.array([r["own_binom_p"] for r in ev]); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    h = np.empty(n); h[o] = np.minimum(1, np.maximum.accumulate(p[o] * (n - np.arange(n))))
    for r, qq, hh in zip(ev, q, h):
        r["own_binom_q_bh"] = float(qq); r["own_binom_p_holm"] = float(hh)
    R = json.load(open(a.receipt))
    chk = {("p", 0.05): R["P05"], ("k", 2800): R["K2800"]}
    for r in res:
        ref = chk.get((r["kind"], r["value"]))
        if ref is None:
            continue
        assert abs(r["loso_acc"] - ref["loso_acc"]) < 1e-12, (r["kind"], r["loso_acc"], ref["loso_acc"])
        assert abs(r["jaccard_within_mean"] - ref["jaccard_within_mean"]) < 1e-3
        assert abs(r["jaccard_between_mean"] - ref["jaccard_between_mean"]) < 1e-3
        assert abs(r["own_acc"] - ref["own_sec_k_label_free"]["loso_acc"]) < 1e-12, (r["own_acc"], ref["own_sec_k_label_free"])
        assert abs(r["perm_p"] - ref["perm_p"]) < 1e-12
    json.dump(res, open(a.out, "w"), indent=1)
    print("reference settings reproduced; wrote", a.out)


if __name__ == "__main__":
    main()
