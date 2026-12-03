#!/usr/bin/env python
"""Score the human check of the literature-review classifications.

Reads the two completed checking workbooks and the model's classifications, derives each checker's category
from their answers (same rule as the workbook), and reports:
  - agreement between the two checkers (percent and Cohen's kappa), per question and for the category;
  - agreement of each checker, and of their consensus where they agree, with the model;
  - for the 36 category-A studies: how many each checker confirms as A, and Q7 (construction vs other leakage);
  - stratified estimates: within each sampling stratum, the proportion the checkers confirm.

Usage: python score_checking.py --c1 ratings/ratings_rater_1.xlsx --c2 ratings/ratings_rater_2.xlsx \
           --model ratings/model_classifications.csv --out checking_agreement.json
"""
import argparse
import json

import pandas as pd

QS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"]


def category(r):
    if r["Q1"] == "":
        return ""
    if r["Q1"] == "no":
        return "not eligible"
    if r["Q2"] == "unclear":
        return "unclear"
    if r["Q2"] != "yes" or r["Q4"] == "yes":
        return "not counted"
    if r["Q6"] == "no":
        return "C"
    if r["Q6"] == "unclear":                 # same rule as the workbook formula and the instructions
        return "unclear"
    return {"yes": "A", "no": "B"}.get(r["Q5"], "unclear")


def load(path):
    d = pd.read_excel(path, sheet_name="Checking", dtype=str).fillna("")
    d = d[["Code"] + QS + ["Minutes"]].copy()
    for q in QS:
        d[q] = d[q].str.strip()
    d["category"] = d.apply(category, axis=1)
    return d.set_index("Code")


def kappa(a, b):
    a, b = pd.Series(list(a)), pd.Series(list(b))
    labels = sorted(set(a) | set(b))
    po = float((a.values == b.values).mean())
    pe = float(sum((a == l).mean() * (b == l).mean() for l in labels))
    return None if pe == 1 else (po - pe) / (1 - pe)


def agree(a, b):
    keep = (a != "") & (b != "")
    return {"n": int(keep.sum()), "agreement": float((a[keep] == b[keep]).mean()) if keep.any() else None,
            "kappa": kappa(a[keep], b[keep]) if keep.any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1", required=True)
    ap.add_argument("--c2", required=True)
    ap.add_argument("--model", default="ratings/model_classifications.csv")
    ap.add_argument("--out", default="checking_agreement.json")
    a = ap.parse_args()
    c1, c2 = load(a.c1), load(a.c2)
    M = pd.read_csv(a.model, dtype=str).fillna("").set_index("code")
    assert set(c1.index) == set(c2.index) == set(M.index), "codes differ between files"
    c2, M = c2.loc[c1.index], M.loc[c1.index]
    incomplete = {"checker_1": c1.index[c1["Q1"] == ""].tolist(), "checker_2": c2.index[c2["Q1"] == ""].tolist()}
    model = M["model_category"].replace({"no": "not counted", "unresolved": "unclear"})   # same labels as checkers
    # binary 'counted' view: A/B/C versus not counted / not eligible
    counted = lambda s: s.map(lambda x: "" if x == "" else ("counted" if x in ("A", "B", "C") else ("unclear" if x == "unclear" else "not counted")))
    res = {"incomplete": incomplete,
           "checker_vs_checker": {q: agree(c1[q], c2[q]) for q in QS} | {"category": agree(c1["category"], c2["category"]),
                                                                          "counted": agree(counted(c1["category"]), counted(c2["category"]))}}
    cons = c1["category"].where(c1["category"] == c2["category"], "")
    res["model_vs_checker_1"] = {"category": agree(model, c1["category"]), "counted": agree(counted(model), counted(c1["category"]))}
    res["model_vs_checker_2"] = {"category": agree(model, c2["category"]), "counted": agree(counted(model), counted(c2["category"]))}
    res["model_vs_consensus"] = {"category": agree(model, cons), "counted": agree(counted(model), counted(cons))}
    A = M.index[M["model_category"] == "A"]
    res["category_A"] = {"n": int(len(A)),
                         "confirmed_A_checker_1": int((c1.loc[A, "category"] == "A").sum()),
                         "confirmed_A_checker_2": int((c2.loc[A, "category"] == "A").sum()),
                         "confirmed_A_both": int(((c1.loc[A, "category"] == "A") & (c2.loc[A, "category"] == "A")).sum()),
                         "Q7_checker_1": c1.loc[A, "Q7"].value_counts().to_dict(),
                         "Q7_checker_2": c2.loc[A, "Q7"].value_counts().to_dict()}
    strata = {}
    for s, idx in M.groupby("stratum").groups.items():
        strata[s] = {"n": int(len(idx)),
                     "checker_1_categories": c1.loc[idx, "category"].value_counts().to_dict(),
                     "checker_2_categories": c2.loc[idx, "category"].value_counts().to_dict(),
                     "consensus_categories": cons.loc[idx].replace("", "disagree").value_counts().to_dict()}
    res["by_stratum"] = strata
    mins = pd.to_numeric(pd.concat([c1["Minutes"], c2["Minutes"]]), errors="coerce")
    res["minutes_per_study_median"] = float(mins.median()) if mins.notna().any() else None
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
