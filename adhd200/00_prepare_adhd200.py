#!/usr/bin/env python
"""ADHD-200 analysis set: select participants and write their time series for adhd_surrogates.py.

Inputs (see data/README.md): ts_adhd_dc.mat (deconvolved CC200 time series, one cell per participant, grouped by
diagnosis) and ADHD_Data_info_all.xlsx (participant table in the same order).
Outputs: adhd_inc_timeseries.npz (time series of the included participants) and adhd_subjects.csv (all participants,
with inclusion and the reason for any exclusion).

Inclusion: sites with both typically developing and ADHD participants in sufficient number (Peking, KKI, NeuroIMAGE,
NYU, OHSU), and no region with zero variance. Pittsburgh (4 ADHD participants, all inattentive type) and WashU (no
ADHD participants) are excluded.

Usage: python 00_prepare_adhd200.py --data-dir ADHD_DIR
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.io as sio

SITE = {1: "Peking", 3: "KKI", 4: "NeuroIMAGE", 5: "NYU", 6: "OHSU", 7: "Pittsburgh", 8: "WashU"}
INCLUDED_SITES = [1, 3, 4, 5, 6]
EXCLUSION_REASON = {7: "site with too few ADHD participants (Pittsburgh: 4, all inattentive type)",
                    8: "site without ADHD participants (WashU)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder containing ts_adhd_dc.mat and ADHD_Data_info_all.xlsx")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    m = sio.loadmat(os.path.join(a.data_dir, "ts_adhd_dc.mat"))
    info = pd.read_excel(os.path.join(a.data_dir, "ADHD_Data_info_all.xlsx"))
    rows, series = [], []
    for dx, key in {0: "controls", 1: "adhd1", 2: "adhd2", 3: "adhd3"}.items():
        cells = m[f"ts_adhd_dc_{key}"][:, 0]
        sub = info[info.DX == dx].reset_index(drop=True)
        assert len(cells) == len(sub), (key, len(cells), len(sub))
        for i, c in enumerate(cells):
            x = np.asarray(c, float)                      # time points x 190 regions
            rows.append({"id": int(sub["ScanDir ID"][i]), "site": int(sub.Site[i]), "dx": int(dx), "age": sub.Age[i],
                         "sex": sub.Gender[i], "T": x.shape[0], "zero_var_rois": int((x.std(0) == 0).sum())})
            series.append(x.T.astype(np.float32))
    A = pd.DataFrame(rows)
    A["included"] = A.site.isin(INCLUDED_SITES) & (A.zero_var_rois == 0)
    A["exclusion"] = [EXCLUSION_REASON.get(s, "zero-variance regions" if z > 0 else "")
                      for s, z in zip(A.site, A.zero_var_rois)]
    A["adhd"] = (A.dx > 0).astype(int)
    A["site_name"] = A.site.map(SITE)
    inc = A[A.included].reset_index()
    ts = np.empty(len(inc), dtype=object)
    for j, i in enumerate(inc["index"]):
        ts[j] = series[i]
    np.savez(os.path.join(a.out_dir, "adhd_inc_timeseries.npz"), ts=ts, id=inc.id.values, site=inc.site.values,
             adhd=inc.adhd.values, allow_pickle=True)
    A.to_csv(os.path.join(a.out_dir, "adhd_subjects.csv"), index=False)
    print(pd.crosstab(inc.site_name, inc.adhd, margins=True))


if __name__ == "__main__":
    main()
