#!/usr/bin/env python
"""Additional analyses of the demonstration dataset (Zhao et al. 2019 connectivity results): controls and baselines.

matched_construction     Matched-construction control: templates/training networks and test networks built the same way, from each
      participant's own effective connectivity (top k), for k = 2,792 (7% density) and k = 184. Classifiers that
      remain valid on sparse own-data networks: nearest centroid (correlation with group edge frequencies),
      1-nearest-neighbour (Jaccard) and L2 logistic regression; the manuscript's majority-template classifier is
      reported for completeness with its assignment counts.
      Also the constructed networks (7% density, and p < 0.05) with the same classifiers.
continuous_logreg        L2 logistic regression directly on the continuous effective connectivity and on functional connectivity
      (Fisher z), no thresholding.
fixed_threshold          One fixed weight threshold for everyone, chosen in advance (effective-connectivity values >= 0.25, 0.5, 0.75, 1.0, 1.5),
      edge counts free to vary; nearest centroid, 1-NN and logistic regression (majority template omitted); every
      threshold reported, and classification skipped where some participant has no connections (1.5).
pair_jaccard             Mean Jaccard similarity for every pair of groups, constructed and own-data networks.
constructed_edge_counts  Edge counts of the fixed-density networks and ties in the p-values at the k-th smallest value.

Evaluation: four-way balanced accuracy (chance 25%), leave-one-subject-out and stratified 5-fold repeated 10
times; one-sided binomial test of the LOSO correct count against 25%.

Usage: python 19_additional_analyses.py --data-root ADNI_DIR --out additional_analyses.json
"""
import argparse
import json

import numpy as np
import scipy.io as sio
from scipy import stats

GROUPS = ["NC", "EMCI", "LMCI", "AD"]
OFF = ~np.eye(200, dtype=bool)


def load(p):
    m = sio.loadmat(p)
    return m[[k for k in m if not k.startswith("__")][0]]


def flat(D):
    X = np.concatenate([np.stack([D[g][:, :, s][OFF] for s in range(D[g].shape[2])]) for g in GROUPS])
    y = np.concatenate([[i] * D[g].shape[2] for i, g in enumerate(GROUPS)])
    return X, y


def topk(S, k):
    thr = np.sort(S, axis=1)[:, -k][:, None]
    return S >= thr


def jac(A, B=None):
    B = A if B is None else B
    a, b = A.astype(np.float32), B.astype(np.float32)
    i = a @ b.T
    return i / (a.sum(1)[:, None] + b.sum(1)[None] - i + 1e-12)


def template(Xtr, ytr, Xte):
    T = np.stack([Xtr[ytr == c].mean(0) > 0.5 for c in range(4)])
    return np.argmax(jac(Xte, T), 1)


def centroid(Xtr, ytr, Xte):
    F = np.stack([Xtr[ytr == c].mean(0) for c in range(4)]).astype(np.float64)
    F -= F.mean(1, keepdims=True)
    X = Xte.astype(np.float64); X -= X.mean(1, keepdims=True)
    return np.argmax((X @ F.T) / (np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(F, axis=1)[None] + 1e-12), 1)


def nn1(Xtr, ytr, Xte):
    return ytr[np.argmax(jac(Xte, Xtr), 1)]


def logreg(Xtr, ytr, Xte, C=0.1, scale=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if scale:
        s = StandardScaler().fit(Xtr); Xtr, Xte = s.transform(Xtr), s.transform(Xte)
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, ytr).predict(Xte)


def bacc(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(4)]))


def evaluate(X, y, fn, **kw):
    n = len(y); pred = np.empty(n, int)
    for i in range(n):
        tr = np.arange(n) != i
        pred[i] = fn(X[tr], y[tr], X[i:i + 1], **kw)[0]
    correct = int((pred == y).sum())
    from sklearn.model_selection import RepeatedStratifiedKFold
    kf = [bacc(y[te], fn(X[tr], y[tr], X[te], **kw)) for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0).split(X, y)]
    return {"loso_bacc": bacc(y, pred), "loso_correct": correct, "loso_binom_p": float(stats.binomtest(correct, n, 0.25, alternative="greater").pvalue),
            "kfold_bacc_mean": float(np.mean(kf)), "kfold_bacc_sd": float(np.std(kf)), "pred_counts": np.bincount(pred, minlength=4).tolist()}


def battery(X, y):
    return {"template": evaluate(X, y, template), "centroid": evaluate(X, y, centroid), "nn1": evaluate(X, y, nn1),
            "logreg": evaluate(X.astype(np.float32), y, logreg)}


def pair_jaccard(A, y):
    J = jac(A); out = {}
    for a in range(4):
        for b in range(a, 4):
            blk = J[np.ix_(y == a, y == b)]
            v = blk[np.triu_indices_from(blk, 1)] if a == b else blk.ravel()
            out[f"{GROUPS[a]}-{GROUPS[b]}"] = float(v.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder containing deconvolved/SEC, SEC_pvalue, SFC (data/README.md)")
    ap.add_argument("--out", default="additional_analyses.json")
    a = ap.parse_args()
    D = f"{a.data_root}/deconvolved"
    P = {g: load(f"{D}/SEC_pvalue/p_{g}1.mat") for g in GROUPS}
    S = {g: load(f"{D}/SEC/{g}1_EC.mat") for g in GROUPS}
    F = {g: load(f"{D}/SFC/{g}1_FC.mat") for g in GROUPS}
    Pf, y = flat(P); Sf, _ = flat(S)
    iu = np.triu_indices(200, 1)
    Ff = np.concatenate([np.stack([np.arctanh(np.clip(F[g][:, :, s][iu], -0.999, 0.999)) for s in range(F[g].shape[2])]) for g in GROUPS])
    res = {"n_per_group": np.bincount(y).tolist()}
    # constructed networks, as in the manuscript (k smallest p-values; ties at the k-th value excluded)
    Ac = np.stack([p < np.partition(p, 2800)[2800] for p in Pf])
    res["constructed_edge_counts"] = {"min": int(Ac.sum(1).min()), "max": int(Ac.sum(1).max()), "mean": float(Ac.sum(1).mean()),
                                           "n_exactly_2800": int((Ac.sum(1) == 2800).sum()),
                                           "ties_at_kth_value_min_max": [int(min((p == np.partition(p, 2800)[2800]).sum() for p in Pf)),
                                                                         int(max((p == np.partition(p, 2800)[2800]).sum() for p in Pf))],
                                           "p_value_resolution": 0.001}
    res["constructed_7pct"] = battery(Ac, y)
    # significance-thresholded networks (per-connection p < 0.05), as in Table 1
    res["constructed_p05"] = battery(Pf < 0.05, y)
    res["matched_construction"] = {}
    for k in (2792, 184):
        Ao = topk(Sf, k)
        res["matched_construction"][str(k)] = battery(Ao, y)
        if k == 2792:
            res["pair_jaccard"] = {"constructed_7pct": pair_jaccard(Ac, y), "own_7pct": pair_jaccard(Ao, y)}
    res["continuous_logreg"] = {"effective_connectivity": evaluate(Sf.astype(np.float32), y, logreg, C=0.01, scale=True),
                                     "functional_connectivity": evaluate(Ff.astype(np.float32), y, logreg, C=0.01, scale=True)}
    res["fixed_threshold"] = {}
    for T in (0.25, 0.5, 0.75, 1.0, 1.5):
        A = Sf >= T
        e = A.sum(1)
        r = {"edges_min_max_mean": [int(e.min()), int(e.max()), float(e.mean())],
             "edges_group_means": [float(e[y == c].mean()) for c in range(4)],
             "participants_without_edges": int((e == 0).sum())}
        if (e > 0).all():
            r.update({k_: v for k_, v in battery(A, y).items() if k_ != "template"})
        res["fixed_threshold"][str(T)] = r
        print("T", T, r["edges_min_max_mean"], {k_: round(v["kfold_bacc_mean"], 3) for k_, v in r.items() if isinstance(v, dict)}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "fixed_threshold"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
