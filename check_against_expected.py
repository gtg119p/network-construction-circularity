#!/usr/bin/env python
"""Compare rerun results with the results reported in the manuscript (expected/).

Every result file found in --results is compared value by value with the reported file of the same name in
--expected (missing values compare equal to missing values). Simulation rows are compared after sorting by
(effect, construction, lam, rep), since the order in which worker processes finish does not matter. The review
recount (review_recount.json) is compared with review_flow.json. Study tables built without the article texts
(*_unchecked.csv) are compared in every column except the quotations, which in the published tables are shortened
to the part found in the article.

Exits with status 1 if any rerun result differs from the reported one.

Usage: python check_against_expected.py --results results [--expected expected]
"""
import argparse
import json
import math
import os
import sys

import pandas as pd

JSON_FILES = ["demonstration_verification.json", "threshold_sweep_demonstration.json", "additional_analyses.json",
              "sim_results.json", "adhd_results.json", "checking_agreement.json", "ratings_summary.json"]
CSV_FILES = [("adhd_subjects.csv", "adhd_subjects.csv", []),
             ("tableS1_review_studies.csv", "tableS1_review_studies.csv", []),
             ("tableS1_review_studies_unchecked.csv", "tableS1_review_studies.csv", ["Pooled step (quoted)"]),
             ("table2_category_A.csv", "table2_category_A.csv", []),
             ("table2_category_A_unchecked.csv", "table2_category_A.csv",
              ["Pooled step (quoted)", "Use of the predicted variable (quoted)", "Link to predictive features (quoted)"]),
             ("table2_rater_judgements.csv", "table2_rater_judgements.csv", [])]


def walk(x, y, path=""):
    if isinstance(x, dict) and isinstance(y, dict):
        out = []
        for k in sorted(set(x) | set(y), key=str):
            if k not in x or k not in y:
                out.append((f"{path}/{k}", x.get(k, "missing"), y.get(k, "missing")))
            else:
                out += walk(x[k], y[k], f"{path}/{k}")
        return out
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        return [d for i, (u, v) in enumerate(zip(x, y)) for d in walk(u, v, f"{path}[{i}]")]
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return []
    return [] if x == y else [(path, x, y)]


def sim_rows(d):
    key = ["effect", "construction", "lam", "rep"]
    rows = sorted(d["rows"], key=lambda r: tuple(r[k] for k in key))
    return {**{k: v for k, v in d.items() if k != "rows"}, "rows": rows}


def report(name, d):
    print(f"{name:38s} {'identical' if not d else f'{len(d)} differences'}")
    for p, u, v in d[:10]:
        print(f"    {p}: rerun {str(u)[:40]}, reported {str(v)[:40]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--expected", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected"))
    a = ap.parse_args()
    n_diff, n_checked = 0, 0
    for f in JSON_FILES:
        got = os.path.join(a.results, f)
        if not os.path.exists(got):
            print(f"{f:38s} not rerun")
            continue
        x, y = json.load(open(got)), json.load(open(os.path.join(a.expected, f)))
        if f == "sim_results.json":
            x, y = sim_rows(x), sim_rows(y)
        d = walk(x, y); report(f, d); n_diff += len(d); n_checked += 1
    got = os.path.join(a.results, "review_recount.json")
    if os.path.exists(got):
        ok = not json.load(open(got))["mismatches"]   # 22_recount_review.py compares every count with review_flow.json
        print(f"{'review_recount.json':38s} {'all counts reproduced' if ok else 'some counts differ (see recount output)'}")
        n_diff += 0 if ok else 1; n_checked += 1
    for got_name, exp_name, skip in CSV_FILES:
        got = os.path.join(a.results, got_name)
        if not os.path.exists(got):
            continue
        x = pd.read_csv(got, dtype=str, keep_default_na=False)
        y = pd.read_csv(os.path.join(a.expected, exp_name), dtype=str, keep_default_na=False)
        cols = [c for c in y.columns if c not in skip]
        if list(x.columns) != list(y.columns) or len(x) != len(y):
            d = [("shape", (len(x), list(x.columns)), (len(y), list(y.columns)))]
        else:
            d = [(f"row {i}/{c}", x.iloc[i][c], y.iloc[i][c]) for i in range(len(y)) for c in cols if x.iloc[i][c] != y.iloc[i][c]]
        report(got_name + (" (quotations not compared)" if skip else ""), d)
        n_diff += len(d); n_checked += 1
    if n_checked == 0:
        print("\nNo rerun results found."); sys.exit(1)
    print("\nAll rerun results identical to the reported results." if n_diff == 0 else
          "\nSome rerun results differ from the reported results (listed above); see README, Exact reproduction.")
    sys.exit(1 if n_diff else 0)


if __name__ == "__main__":
    main()
