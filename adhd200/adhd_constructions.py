#!/usr/bin/env python
"""ADHD-200 replication, stage 2: honest versus pooled network constructions under identical evaluation.

Input: out/adhd_ec_pvalues.npz from adhd_surrogates.py (per-participant CPGC C, surrogate p-values P, Pearson FC).

Each participant's own construction score is s_i = -log10 p_i (directed, off-diagonal), i.e. their own
surrogate-test evidence. Networks keep the k strongest connections (7% density). Constructions:

  own            s_i only (each network from that participant's data alone)
  blend, lam     (1 - lam) z(s_i) + lam z(R_i), with R_i as in the simulation:
                   leaky       mean of s over all members of participant i's diagnostic group (whole sample)
                   label_free  mean of s over all participants (whole sample, no labels)
                   in_fold     training: mean over training members of their group; held-out: mean over all
                               training participants (label unknown)
  consensus      a group-consensus mask, as commonly used: the 2k connections most often present in the own
                 networks of a reference set; each participant's network = their own k strongest connections
                 inside the mask
                   leaky       mask from the participant's own diagnostic group (whole sample)
                   label_free  one mask from all participants
                   in_fold     training: mask of their group from training members; held-out: label-free mask
                               from all training participants

Evaluation, identical for every construction: balanced accuracy of nearest-centroid, 1-nearest-neighbour
(Jaccard) and L2 logistic regression on the binary edges, under stratified 5-fold cross-validation (strata =
site x diagnosis) repeated 5 times, and under leave-one-site-out. Also logistic regression on the continuous
effective and functional connectivity (no thresholding). Label permutation (networks not rebuilt; 100
permutations, logistic regression, one 5-fold split) for own, leaky blend lam = 0.3, leaky consensus and
label-free blend lam = 0.3.
Diagnostics: mean within/between-group Jaccard, permutation z of the within-minus-between gap, and median
within-group CV of node out-degree, for each construction and for the own networks.

Usage: python adhd_constructions.py --input out/adhd_ec_pvalues.npz --out adhd_results.json --workers 8
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

DENSITY = 0.07
LAMS = [0.1, 0.3, 0.5, 1.0]
G = {}


def zrows(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def topk(S, k):
    thr = np.partition(S, -k, axis=1)[:, -k][:, None]
    return S >= thr


def jac(A, B=None):
    B = A if B is None else B
    a, b = A.astype(np.float32), B.astype(np.float32)
    inter = a @ b.T
    return inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter + 1e-12)


def bacc(yt, yp):
    return float(np.mean([np.mean(yp[yt == c] == c) for c in (0, 1)]))


def centroid(Xtr, ytr, Xte):
    F = np.stack([Xtr[ytr == c].mean(0) for c in (0, 1)]).astype(np.float64)
    F -= F.mean(1, keepdims=True)
    X = Xte.astype(np.float64); X -= X.mean(1, keepdims=True)
    return np.argmax((X @ F.T) / (np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(F, axis=1)[None] + 1e-12), 1)


def nn1(Xtr, ytr, Xte):
    return ytr[np.argmax(jac(Xte, Xtr), 1)]


def logreg(Xtr, ytr, Xte, C=0.1, scale=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if scale:
        sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
    return m.predict(Xte)


CLASSIFIERS = {"centroid": centroid, "nn1": nn1, "logreg": logreg}


def build(kind, lam, train, test):
    """Binary networks for all participants. train/test: boolean masks (in_fold uses only training data)."""
    S, y, k = G["S"], G["y"], G["k"]
    if kind == "own":
        return G["own"]
    family, cons = kind.split(":")
    if family == "blend":
        Z = G["Z"]
        if cons == "leaky":
            R = np.stack([Z[y == c].mean(0) for c in (0, 1)])[y]
        elif cons == "label_free":
            R = np.repeat(Z.mean(0, keepdims=True), len(Z), 0)
        else:
            R = np.empty_like(Z)
            gm = {c: Z[train & (y == c)].mean(0) for c in (0, 1)}
            R[train] = np.stack([gm[c] for c in y[train]]); R[test] = Z[train].mean(0)
        return topk((1 - lam) * Z + lam * R, k)
    own, Z = G["own"], G["Z"]

    def mask(ref):                       # the 2k connections most often present in the reference set's own networks
        f = own[ref].mean(0) + 1e-9 * G["tie"]
        m = np.zeros(f.size, bool); m[np.argpartition(f, -2 * k)[-2 * k:]] = True
        return m
    if cons == "leaky":
        masks = np.stack([mask(y == c) for c in (0, 1)])[y]
    elif cons == "label_free":
        masks = np.repeat(mask(np.ones(len(y), bool))[None], len(y), 0)
    else:
        masks = np.empty_like(own)
        gm = {c: mask(train & (y == c)) for c in (0, 1)}
        masks[train] = np.stack([gm[c] for c in y[train]]); masks[test] = mask(train)
    return topk(np.where(masks, Z, -np.inf), k)          # each participant's own k strongest inside the mask


def splits():
    y, site = G["y"], G["site"]
    out = []
    strata = site * 2 + y
    for r in range(5):
        rng = np.random.RandomState(100 + r)
        fold = np.empty(len(y), int)
        for s in np.unique(strata):
            idx = rng.permutation(np.flatnonzero(strata == s)); fold[idx] = np.arange(idx.size) % 5
        out += [("kfold", fold == f) for f in range(5)]
    out += [("loso", site == s) for s in np.unique(site)]
    return out


def evaluate(task):
    kind, lam = task
    y = G["y"]
    res = {"kind": kind, "lam": lam}
    fixed = None if kind.endswith("in_fold") else build(kind, lam, None, None)
    pred = {(c, s): [] for c in CLASSIFIERS for s in ("kfold", "loso")}
    for scheme, te in splits():
        tr = ~te
        A = fixed if fixed is not None else build(kind, lam, tr, te)
        for cname, fn in CLASSIFIERS.items():
            pred[(cname, scheme)].append(bacc(y[te], fn(A[tr], y[tr], A[te])))
    for (cname, scheme), v in pred.items():
        res[f"{cname}_{scheme}"] = float(np.mean(v))
        res[f"{cname}_{scheme}_sd"] = float(np.std(v))
    D = fixed if fixed is not None else build(kind.replace("in_fold", "label_free"), lam, None, None)
    res.update(diagnostics(D, y))
    return res


def gap_z(J, y, n_perm=200, seed=12345):
    rng = np.random.RandomState(seed)
    iu = np.triu_indices(len(y), 1); v = J[iu]

    def gap(yy):
        same = (yy[:, None] == yy[None])[iu]
        return v[same].mean() - v[~same].mean()
    g0 = gap(y); null = np.array([gap(rng.permutation(y)) for _ in range(n_perm)])
    return float((g0 - null.mean()) / (null.std() + 1e-12))


def diagnostics(A, y):
    J = jac(A); iu = np.triu_indices(len(y), 1); same = (y[:, None] == y[None])[iu]
    q = G["q"]; deg = A.reshape(len(y), -1)
    full = np.zeros((len(y), q * q), bool); full[:, G["offidx"]] = deg
    od = full.reshape(len(y), q, q).sum(1)                     # C[i, j] = j -> i, so column sums are out-degree of j
    cv = []
    for c in (0, 1):
        dg = od[y == c]; mu = dg.mean(0); ok = mu > 0
        cv.append(float(np.median(dg[:, ok].std(0) / mu[ok])))
    return {"jac_within": float(J[iu][same].mean()), "jac_between": float(J[iu][~same].mean()),
            "gap_z": gap_z(J, y), "cv_degree": float(np.median(cv)), "edges_mean": float(A.sum(1).mean())}


def perm_test(kind, lam, n_perm=100):
    y = G["y"]; A = build(kind, lam, None, None)
    te_sets = [te for s, te in splits() if s == "kfold"][:5]

    def cv(yy):
        return float(np.mean([bacc(yy[te], logreg(A[~te], yy[~te], A[te])) for te in te_sets]))
    rng = np.random.RandomState(7)
    t = cv(y); null = np.array([cv(rng.permutation(y)) for _ in range(n_perm)])
    return {"kind": kind, "lam": lam, "true": t, "null_mean": float(null.mean()), "null_max": float(null.max()),
            "p": float((1 + (null >= t).sum()) / (n_perm + 1))}


def continuous(name):
    y = G["y"]; X = G[name]
    res = {}
    for scheme in ("kfold", "loso"):
        v = [bacc(y[te], logreg(X[~te], y[~te], X[te], C=0.01, scale=True)) for s, te in splits() if s == scheme]
        res[scheme], res[scheme + "_sd"] = float(np.mean(v)), float(np.std(v))
    return name, res


def init(path):
    z = np.load(path)
    P = z["P"]; n, q, _ = P.shape
    off = ~np.eye(q, dtype=bool)
    G["q"], G["offidx"] = q, np.flatnonzero(off.ravel())
    G["S"] = -np.log10(P.reshape(n, -1)[:, G["offidx"]].astype(np.float64))
    G["Z"] = zrows(G["S"] + 1e-6 * np.random.RandomState(0).randn(*G["S"].shape))   # tiny jitter breaks ties in p
    G["k"] = int(round(DENSITY * off.sum()))
    G["own"] = topk(G["Z"], G["k"])
    G["tie"] = np.random.RandomState(1).rand(G["Z"].shape[1])
    G["y"] = z["adhd"].astype(int); G["site"] = z["site"].astype(int)
    G["EC"] = z["C"].reshape(n, -1)[:, G["offidx"]].astype(np.float32)
    iu = np.triu_indices(q, 1)
    G["FC"] = np.arctanh(np.clip(z["FC"][:, iu[0], iu[1]], -0.999, 0.999)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="out/adhd_ec_pvalues.npz")
    ap.add_argument("--out", default="adhd_results.json")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    init(a.input)
    tasks = [("own", 0.0)] + [(f"blend:{c}", l) for c in ("leaky", "label_free", "in_fold") for l in LAMS] + \
            [(f"consensus:{c}", 0.0) for c in ("leaky", "label_free", "in_fold")]
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.input,)) as pool:
        rows = []
        for r in pool.imap_unordered(evaluate, tasks):
            rows.append(r); print(f"{r['kind']} {r['lam']}: logreg kfold {r['logreg_kfold']:.3f}, gap_z {r['gap_z']:.1f} ({time.time() - t0:.0f}s)", flush=True)
        perms = pool.starmap(perm_test, [("own", 0.0), ("blend:leaky", 0.3), ("consensus:leaky", 0.0), ("blend:label_free", 0.3)])
        cont = dict(pool.map(continuous, ["EC", "FC"]))
    y, site = G["y"], G["site"]
    meta = {"n": int(len(y)), "adhd": int(y.sum()), "controls": int((1 - y).sum()), "sites": {int(s): [int(((site == s) & (y == 0)).sum()), int(((site == s) & (y == 1)).sum())] for s in np.unique(site)},
            "k": G["k"], "density": DENSITY, "lams": LAMS, "own_frac_p_lt_0.05": float((G["S"] > -np.log10(0.05)).mean())}
    json.dump({"meta": meta, "rows": rows, "permutation": perms, "continuous_logreg": cont}, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
