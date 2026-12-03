#!/usr/bin/env python
"""Controlled simulation of construction-stage circularity.

Participants. Two groups of n participants. Each participant has a directed q x q connectivity matrix
    W_i = B + d * g_i * E + Z_i,
where B is a shared baseline (fixed per run), E a fixed group-difference pattern (unit variance, nonzero on a
fraction of connections), g_i = +1/2 or -1/2 the group, d the true effect size (in units of the individual
noise SD), and Z_i independent N(0, 1) individual variation.

Construction. Each participant's binary network keeps the k strongest connections of a construction score
    S_i = (1 - lam) * W_i + lam * R_i,
where lam in [0, 1] sets how much of the network a step pooling information across participants determines,
and R_i depends on the construction:
    leaky       R_i = mean of W over all members of participant i's group (labels used, whole sample,
                before any split)                                 -> construction-stage circularity
    label_free  R_i = mean of W over all participants (no labels, whole sample, before any split)
    in_fold     for training participants, R_i = mean over the TRAINING members of their group; for the
                held-out participant, whose label is unknown, R_i = mean over all training participants
                (the label-stratified step done correctly, inside each fold)
lam = 0 is the fully honest construction (each network from that participant's data alone).

Evaluation. Template matching (majority-consensus group templates, Jaccard similarity), nearest centroid
(correlation with group edge frequencies; included because majority templates are nearly empty for sparse
own-data networks) and 1-nearest-neighbour (Jaccard) under leave-one-subject-out; the same three and L2 logistic
regression on the binary edges under stratified 5-fold cross-validation repeated 5 times. Under the within-fold
construction the networks are rebuilt for every split.
Diagnostics: Diagnostic 1 is the permutation z-score of the mean within-group minus mean between-group Jaccard
similarity (labels shuffled, networks fixed; 200 permutations); Diagnostic 2 is the median within-group
coefficient of variation of node out-degree relative to that of each participant's own-data network (lam = 0).
The within-fold networks differ between folds, so for that construction both diagnostics are computed on the
label-free networks.
Label permutation (labels shuffled, networks not rebuilt), for the leaky construction (label-stratified, before
the split) with d = 0 at lam = 0, 0.1, 0.3 and 1.0 in the first five samples: template matching under leave-one-out (200 permutations) and
logistic regression on one stratified 5-fold split (100 permutations).

Usage: python simulate_construction_leakage.py --reps 20 --workers 8 --out sim_results.json
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

Q, N_PER, K_FRAC, E_FRAC = 60, 50, 0.07, 0.10
LAMS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
EFFECTS = [0.0, 0.2, 0.5]
CONSTRUCTIONS = ["leaky", "label_free", "in_fold"]
OFF = ~np.eye(Q, dtype=bool)


def topk(S, k):
    """Binary networks keeping the k largest off-diagonal entries of each row-flattened score matrix."""
    v = S[:, OFF.ravel()]
    thr = np.partition(v, -k, axis=1)[:, -k][:, None]
    A = np.zeros_like(S, dtype=bool)
    A[:, OFF.ravel()] = v >= thr
    return A


def jac_matrix(A, Bm=None):
    Bm = A if Bm is None else Bm
    a, b = A.astype(np.float32), Bm.astype(np.float32)
    inter = a @ b.T
    return inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter)


def template_predict(Xtr, ytr, Xte):
    T = np.stack([Xtr[ytr == c].mean(0) > 0.5 for c in (0, 1)])
    J = jac_matrix(Xte, T)
    return np.argmax(J, 1)


def centroid_predict(Xtr, ytr, Xte):
    """Nearest group centroid: correlation of a network with each group's edge frequencies (no majority vote)."""
    F = np.stack([Xtr[ytr == c].mean(0) for c in (0, 1)]).astype(np.float64)
    F = F - F.mean(1, keepdims=True)
    X = Xte.astype(np.float64); X = X - X.mean(1, keepdims=True)
    num = X @ F.T
    den = np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(F, axis=1)[None, :] + 1e-12
    return np.argmax(num / den, 1)


def nn_predict(Xtr, ytr, Xte):
    return ytr[np.argmax(jac_matrix(Xte, Xtr), 1)]


def lr_predict(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    if Xtr.std(0).max() == 0:
        return np.zeros(len(Xte), int)
    m = LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, ytr)
    return m.predict(Xte)


def build_scores(W, y, lam, construction, train=None, test=None):
    """Construction scores for the given participants. W: n x q*q, y: labels."""
    if construction == "leaky":
        R = np.stack([W[y == c].mean(0) for c in (0, 1)])[y]
    elif construction == "label_free":
        R = np.repeat(W.mean(0, keepdims=True), len(W), 0)
    else:  # in_fold: computed on training participants only
        gm = {c: W[train][y[train] == c].mean(0) for c in (0, 1)}
        allm = W[train].mean(0)
        R = np.empty_like(W)
        R[train] = np.stack([gm[c] for c in y[train]])
        R[test] = allm
    return (1 - lam) * W + lam * R


def gap_z(J, y, rng, n_perm=200):
    """Permutation z-score of mean within-group minus mean between-group Jaccard (labels shuffled, networks fixed)."""
    iu = np.triu_indices(len(y), 1)
    v = J[iu]

    def gap(yy):
        same = (yy[:, None] == yy[None])[iu]
        return v[same].mean() - v[~same].mean()
    g0 = gap(y)
    null = np.array([gap(rng.permutation(y)) for _ in range(n_perm)])
    return float((g0 - null.mean()) / (null.std() + 1e-12))


def diagnostics(A, y):
    J = jac_matrix(A)
    iu = np.triu_indices(len(y), 1)
    same = (y[:, None] == y[None])[iu]
    deg = A.reshape(len(y), Q, Q).sum(2)
    cvs = []
    for c in (0, 1):
        dg = deg[y == c]
        mu = dg.mean(0)
        ok = mu > 0
        cvs.append(np.median(dg[:, ok].std(0) / mu[ok]))
    return float(J[iu][same].mean()), float(J[iu][~same].mean()), float(np.median(cvs))


def evaluate(W, y, lam, construction, k, rng, do_perm=False):
    n = len(y)
    out = {}
    # leave-one-subject-out: template matching, nearest centroid, 1-NN
    for name, fn in (("template_loso", template_predict), ("centroid_loso", centroid_predict), ("nn_loso", nn_predict)):
        correct = 0
        for i in range(n):
            tr = np.ones(n, bool); tr[i] = False
            if construction == "in_fold":
                A = topk(build_scores(W, y, lam, construction, tr, ~tr), k)
            else:
                A = topk(build_scores(W, y, lam, construction), k)
            correct += int(fn(A[tr], y[tr], A[i:i + 1])[0] == y[i])
        out[name] = correct / n
    # repeated stratified 5-fold: all four classifiers
    accs = {"template_kfold": [], "centroid_kfold": [], "nn_kfold": [], "lr_kfold": []}
    Afix = None if construction == "in_fold" else topk(build_scores(W, y, lam, construction), k)
    for r in range(5):
        perm = rng.permutation(n)
        folds = [np.sort(np.concatenate([perm[y[perm] == c][f::5] for c in (0, 1)])) for f in range(5)]
        for te_idx in folds:
            te = np.zeros(n, bool); te[te_idx] = True; tr = ~te
            A = Afix if Afix is not None else topk(build_scores(W, y, lam, construction, tr, te), k)
            for name, fn in (("template_kfold", template_predict), ("centroid_kfold", centroid_predict), ("nn_kfold", nn_predict), ("lr_kfold", lr_predict)):
                accs[name].append(float((fn(A[tr], y[tr], A[te]) == y[te]).mean()))
    out.update({k_: float(np.mean(v)) for k_, v in accs.items()})
    Ad = Afix if Afix is not None else topk(build_scores(W, y, lam, "label_free"), k)   # in_fold: label-free view
    out["jac_within"], out["jac_between"], out["cv_degree"] = diagnostics(Ad, y)
    # the same diagnostics on each participant's own-data network (lam = 0), and the excess of the constructed
    # networks over it: a real group difference raises both, construction-stage leakage only the constructed one
    Aown = topk(W, k)
    ow, ob, ocv = diagnostics(Aown, y)
    out["own_jac_within"], out["own_jac_between"], out["own_cv_degree"] = ow, ob, ocv
    out["excess_within_minus_between"] = (out["jac_within"] - out["jac_between"]) - (ow - ob)
    out["cv_ratio_to_own"] = out["cv_degree"] / ocv
    out["gap_z"] = gap_z(jac_matrix(Ad), y, np.random.RandomState(12345))          # same permutations for both
    out["own_gap_z"] = gap_z(jac_matrix(Aown), y, np.random.RandomState(12345))
    if do_perm and Afix is not None:
        X = Afix.astype(np.int32)

        def fast_loso(yy):
            sums = np.stack([X[yy == c].sum(0) for c in (0, 1)]); cnt = np.array([(yy == c).sum() for c in (0, 1)])
            correct = 0
            for i in range(n):
                s = sums.copy(); cc = cnt.copy(); s[yy[i]] -= X[i]; cc[yy[i]] -= 1
                T = s > (cc[:, None] / 2.0)
                inter = (T & Afix[i]).sum(1); uni = (T | Afix[i]).sum(1)
                correct += int(np.argmax(inter / np.maximum(uni, 1)) == yy[i])
            return correct / n
        true = fast_loso(y)
        null = np.array([fast_loso(rng.permutation(y)) for _ in range(200)])
        out["perm_true"], out["perm_null_mean"], out["perm_p"] = true, float(null.mean()), float((1 + (null >= true).sum()) / 201)
        # logistic regression, one stratified 5-fold split, 100 permutations, networks not rebuilt
        perm5 = rng.permutation(n)
        folds = [np.sort(np.concatenate([perm5[y[perm5] == c][f::5] for c in (0, 1)])) for f in range(5)]

        def lr_cv(yy):
            acc = []
            for te_idx in folds:
                te = np.zeros(n, bool); te[te_idx] = True
                acc.append(float((lr_predict(Afix[~te], yy[~te], Afix[te]) == yy[te]).mean()))
            return float(np.mean(acc))
        t_lr = lr_cv(y)
        n_lr = np.array([lr_cv(rng.permutation(y)) for _ in range(100)])
        out["perm_lr_true"], out["perm_lr_null_mean"], out["perm_lr_p"] = t_lr, float(n_lr.mean()), float((1 + (n_lr >= t_lr).sum()) / 101)
    return out


def one_run(args):
    d, rep, seed = args
    rng = np.random.RandomState(seed)
    n = 2 * N_PER
    y = np.repeat([0, 1], N_PER)
    Bm = rng.randn(Q * Q)
    E = np.zeros(Q * Q)
    idx = rng.choice(np.flatnonzero(OFF.ravel()), int(E_FRAC * OFF.sum()), replace=False)
    E[idx] = rng.choice([-1.0, 1.0], idx.size)
    W = Bm[None] + d * np.where(y == 1, 0.5, -0.5)[:, None] * E[None] + rng.randn(n, Q * Q)
    k = int(round(K_FRAC * OFF.sum()))
    res = []
    for construction in CONSTRUCTIONS:
        for lam in LAMS:
            if lam == 0 and construction != "leaky":
                continue                                  # lam = 0 is the same honest construction for all three
            r = evaluate(W, y, lam, construction, k, np.random.RandomState(seed + 17), do_perm=(construction == "leaky" and d == 0 and rep < 5 and lam in (0.0, 0.1, 0.3, 1.0)))
            r.update({"effect": d, "rep": rep, "construction": construction if lam > 0 else "honest", "lam": lam})
            res.append(r)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--out", default="sim_results.json")
    a = ap.parse_args()
    jobs = [(d, r, 1000 * i + r) for i, d in enumerate(EFFECTS) for r in range(a.reps)]
    t0 = time.time(); rows = []
    with Pool(a.workers) as pool:
        for j, res in enumerate(pool.imap_unordered(one_run, jobs)):
            rows += res
            if (j + 1) % 10 == 0:
                print(f"{j + 1}/{len(jobs)} runs, {time.time() - t0:.0f}s", flush=True)
    json.dump({"settings": {"q": Q, "n_per_group": N_PER, "density": K_FRAC, "effect_fraction": E_FRAC, "lams": LAMS,
                            "effects": EFFECTS, "reps": a.reps}, "rows": rows}, open(a.out, "w"))
    print("wrote", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
