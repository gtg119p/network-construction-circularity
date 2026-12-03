#!/usr/bin/env python
"""Summarise the two raters' classifications of the 80 checked studies.

Reads the two rating workbooks, the model's classifications and the category-A table, and writes
  ratings_summary.json          agreement, the raters' consensus, the category-A judgements, and stratified estimates
                                (with a 5,000-replicate stratified bootstrap) of how many of the 428 studies fall in each
                                category;
  table2_rater_judgements.csv   each rater's category and judgement of form for the 36 category-A studies.
Agreement statistics are computed by score_checking.py (run first; its output is read with --agreement).

The 80 studies were sampled in six strata of the 428-study frame (sizes in NS). Within a stratum, each study counts
half for each rater; the stratum's proportions are scaled to the stratum size and summed.

Usage: python summarise_ratings.py --r1 ratings/ratings_rater_1.xlsx --r2 ratings/ratings_rater_2.xlsx \
           --model ratings/model_classifications.csv --agreement checking_agreement.json \
           --table2 ../expected/table2_category_A.csv --out-dir .
"""
import argparse
import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("score_checking", os.path.join(HERE, "score_checking.py"))
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

NS = {"A": 36, "B": 85, "C": 2, "unresolved": 7, "no (repeated assessment)": 107, "no (initial assessment only)": 191}
CATS = ["A", "B", "C", "not counted", "not eligible", "unclear"]
N_BOOT = 5000
LABEL = {"network construction": "construction", "feature selection": "feature selection",
         "other recognized leakage": "other recognised leakage", "not applicable": "not applicable", "": "–"}
# Studies shown in Table 2: chosen to illustrate each judgement of form, among those both raters confirmed as A
# with the same judgement (checked below).
TABLE2 = {"construction": ["35524072", "36072710", "32361946", "29515348", "30425631", "36329777", "36435399"],
          "feature selection": ["28077184", "34280873"],
          "other recognised leakage": ["25907414", "38166747"]}


def estimate(c1, c2, strata, index=None):
    E = {c: 0.0 for c in CATS}
    for s, N in NS.items():
        ii = strata.index[strata == s] if index is None else [x for x in index if strata[x] == s]
        w = pd.concat([c1[ii], c2[ii]]).value_counts() / (2 * len(ii))
        for c in CATS:
            E[c] += N * w.get(c, 0)
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", required=True)
    ap.add_argument("--r2", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--agreement", required=True)
    ap.add_argument("--table2", required=True)
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    A = sc.load(a.r1)
    B = sc.load(a.r2).loc[A.index]
    sheet = pd.read_excel(a.r1, sheet_name="Checking", dtype=str).fillna("").set_index("Code").loc[A.index]
    M = pd.read_csv(a.model, dtype=str).fillna("").set_index("code").loc[A.index]
    AG = json.load(open(a.agreement))
    assert all(len(M.index[M.stratum == s]) > 0 for s in NS)

    E0 = estimate(A.category, B.category, M.stratum)
    rng = np.random.default_rng(1)
    idx = {s: M.index[M.stratum == s].values for s in NS}
    Bt = pd.DataFrame([estimate(A.category, B.category, M.stratum,
                                [x for s in NS for x in rng.choice(idx[s], len(idx[s]), replace=True)])
                       for _ in range(N_BOOT)])
    Bt["pooled"] = Bt.A + Bt.B + Bt.C
    est = {c: float(round(E0[c], 1)) for c in CATS}
    est["pooled"] = float(round(E0["A"] + E0["B"] + E0["C"], 1))
    ci = {c: Bt[c].quantile([0.025, 0.975]).round(1).tolist() for c in ["A", "B", "C", "pooled", "unclear"]}

    model = M.model_category.replace({"no": "not counted", "unresolved": "unclear"})
    counted = lambda s: s.map(lambda x: "pooled" if x in ("A", "B", "C") else x)
    agreed = A.category == B.category
    cons = A.category[agreed]
    bothA = A.index[(M.stratum == "A") & (A.category == "A") & (B.category == "A")]
    q7 = (A.Q7[bothA] + " | " + B.Q7[bothA]).value_counts()
    unclear = A.index[(A.category == "unclear") | (B.category == "unclear")]

    T2A = pd.read_csv(a.table2, dtype=str)
    code_of = {sheet.loc[c, "PMID"]: c for c in A.index}
    T2A["code"] = T2A.key.str[4:].map(code_of)
    assert T2A.code.notna().all(), "category-A study missing from the rating sheets"
    TJ = pd.DataFrame({"key": T2A.key, "Study": T2A.Study, "rA": T2A.code.map(A.category).values,
                       "rB": T2A.code.map(B.category).values, "judgeA": T2A.code.map(A.Q7).fillna("").map(LABEL).values,
                       "judgeB": T2A.code.map(B.Q7).fillna("").map(LABEL).values}).fillna("")
    for g, ks in TABLE2.items():
        for k in ks:
            r = TJ[TJ.key == "lit_" + k].iloc[0]
            assert r.rA == r.rB == "A" and r.judgeA == r.judgeB == g, k

    RS = {"n_checked": int(len(A)), "strata_sizes": NS, "rater_rater": AG["checker_vs_checker"],
          "model_vs_A": AG["model_vs_checker_1"], "model_vs_B": AG["model_vs_checker_2"],
          "model_vs_consensus": AG["model_vs_consensus"], "agreed_n": int(agreed.sum()),
          "consensus_counts": {k: int(v) for k, v in counted(cons).value_counts().items()},
          "consensus_pooled_model_not": int(((counted(cons) == "pooled")
                                             & counted(model)[cons.index].isin(["not counted", "unclear"])).sum()),
          "consensus_notpooled_model_pooled": int((counted(cons).isin(["not counted", "not eligible"])
                                                   & (counted(model)[cons.index] == "pooled")).sum()),
          "unclear_either": int(len(unclear)), "full_text_all": True,
          "A_confirmed_both": int(len(bothA)), "A_q7_both": {k: int(v) for k, v in q7.items()},
          "estimate": est, "estimate_ci95": ci, "bootstrap": N_BOOT, "table2_selection": TABLE2,
          "ratings_round": "redone with full texts"}
    json.dump(RS, open(os.path.join(a.out_dir, "ratings_summary.json"), "w"), indent=1, ensure_ascii=False)
    TJ.to_csv(os.path.join(a.out_dir, "table2_rater_judgements.csv"), index=False)
    print(f"pooled estimate {est['pooled']:.0f} ({ci['pooled'][0]:.0f}–{ci['pooled'][1]:.0f}); "
          f"category A confirmed by both raters: {len(bothA)}")


if __name__ == "__main__":
    main()
