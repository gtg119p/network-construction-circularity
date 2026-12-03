#!/usr/bin/env python
"""ADHD-200 replication, stage 1: per-participant effective connectivity and surrogate p-values.

For every participant, from that participant's time series alone:
  - correlation-purged Granger causality (CPGC, order 5; same estimator as the ADNI analysis),
  - 1,000 phase-randomised surrogates, giving p = (1 + #surrogates >= observed) / (n_surr + 1)
    for every directed connection,
  - Pearson correlation (functional connectivity), for the direct-connectivity baselines.

Input : adhd_inc_timeseries.npz (ts: object array of q x T series; id, site, adhd)
Output: out/adhd_ec_pvalues.npz  (C, P as float32 arrays n x q x q; FC; id, site, adhd; n_surr)

Usage: python adhd_surrogates.py --n-surr 1000 --workers 48
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np


def cpgc_all_pairs(Xr, p=5):
    q, T = Xr.shape
    Teff = T - p
    inst = Xr[:, p:]
    lags = np.stack([Xr[:, p - n:T - n] for n in range(1, p + 1)], axis=1)
    B = np.concatenate([inst[:, None, :], lags], axis=1)
    Bf = B.reshape(q * (p + 1), Teff)
    G = (Bf @ Bf.T).reshape(q, p + 1, q, p + 1)
    I, J = np.meshgrid(np.arange(q), np.arange(q), indexing="ij")
    mask = I != J
    Ii, Jj = I[mask], J[mask]
    M = Ii.size
    d = 2 * p + 1
    rois = np.concatenate([Jj[:, None], np.repeat(Ii[:, None], p, 1), np.repeat(Jj[:, None], p, 1)], axis=1)
    comps = np.concatenate([np.zeros((M, 1), int), np.tile(np.arange(1, p + 1), (M, 1)),
                            np.tile(np.arange(1, p + 1), (M, 1))], axis=1)
    A = G[rois[:, :, None], comps[:, :, None], rois[:, None, :], comps[:, None, :]]
    rhs = G[rois, comps, Ii[:, None], 0]
    A[:, np.arange(d), np.arange(d)] += 1e-8 * np.trace(A, axis1=1, axis2=2)[:, None] / d
    beta = np.linalg.solve(A, rhs[..., None])[..., 0]
    C = np.zeros((q, q))
    C[Ii, Jj] = (beta[:, p + 1:] ** 2).sum(1)          # C[i, j]: influence of j on i
    return C


def phase_randomize(Xr, rng):
    q, T = Xr.shape
    F = np.fft.rfft(Xr, axis=1)
    ph = rng.uniform(0, 2 * np.pi, size=(q, F.shape[1]))
    ph[:, 0] = 0
    if T % 2 == 0:
        ph[:, -1] = 0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=T, axis=1)


def work(args):
    X, seed, n_surr = args
    X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    C = cpgc_all_pairs(X)
    rng = np.random.RandomState(seed)
    cnt = np.zeros(C.shape, dtype=np.int32)
    for _ in range(n_surr):
        cnt += cpgc_all_pairs(phase_randomize(X, rng)) >= C
    P = (1.0 + cnt) / (n_surr + 1.0)
    np.fill_diagonal(P, 1.0)
    FC = np.corrcoef(X)
    return C.astype(np.float32), P.astype(np.float32), FC.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="adhd_inc_timeseries.npz")
    ap.add_argument("--n-surr", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first k participants")
    a = ap.parse_args()
    z = np.load(a.input, allow_pickle=True)
    ts, ids = z["ts"], z["id"]
    n = len(ts) if not a.limit else a.limit
    jobs = [(np.asarray(ts[i], float), 104729 + int(ids[i]), a.n_surr) for i in range(n)]
    t0 = time.time()
    out = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(work, jobs, chunksize=1)):
            out.append(r)
            if (k + 1) % 25 == 0 or k + 1 == n:
                print(f"{k + 1}/{n} participants, {time.time() - t0:.0f}s", flush=True)
    os.makedirs("out", exist_ok=True)
    np.savez_compressed("out/adhd_ec_pvalues.npz", C=np.stack([r[0] for r in out]), P=np.stack([r[1] for r in out]),
                        FC=np.stack([r[2] for r in out]), id=ids[:n], site=z["site"][:n], adhd=z["adhd"][:n], n_surr=a.n_surr)
    print("wrote out/adhd_ec_pvalues.npz")


if __name__ == "__main__":
    main()
