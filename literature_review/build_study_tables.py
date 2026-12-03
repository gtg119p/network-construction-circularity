#!/usr/bin/env python
"""Build the two study tables of the literature review from the saved review records.

  tableS1_review_studies.csv  every study with a pooled construction step (categories A, B, C) and every study the
                              repeated assessment did not resolve: category, step type, quoted pooled step, journal,
                              DOI and the tally of valid assessments (Supplementary Table S3)
  table2_category_A.csv       the 36 category-A studies: prediction target and three quotations (Table 2, Table S4)

Each quotation is taken from an assessment that gave the study's final answer. With --fulltext, a quotation is kept
only if it appears in the article text; otherwise it is shortened to its longest opening that does (at least 60
characters, marked "[…]"), or left blank. The article texts are not distributed (most are copyrighted); readers can
place their own copies, one plain-text file per study named <PMID>.txt, in a folder and pass it with --fulltext.
Without --fulltext the quotations are reproduced as the assessments gave them, unchecked, and the files are named
*_unchecked.csv; eight quotations then differ from the published tables, which give only the part found in the article.

With --check, the tables built are compared with those in --expected and any difference is reported.

Usage: python build_study_tables.py --records review_records [--fulltext DIR] --out-dir . [--check --expected ../expected]
"""
import argparse
import importlib.util
import json
import os
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


adj = load_module("adjudicate", os.path.join(HERE, "review_code", "04_adjudicate.py"))
ver = load_module("verify", os.path.join(HERE, "review_code", "05_verify.py"))

STEP = {"node_definition": "Node definition", "mask_template_or_consensus": "Mask, template or consensus",
        "edge_or_threshold_selection": "Edge or threshold selection", "other": "Other"}
QUOTES = [("Pooled step (quoted)", "pooled_step_quote"), ("Use of the predicted variable (quoted)", "target_quote"),
          ("Link to predictive features (quoted)", "link_quote")]


def majority(v):
    """Answers of the first valid assessment that gave the final answer."""
    for r in v["readings"]:
        if ver.label(r["decision"]) == v["answer"] and r.get("answers"):
            return r["answers"]
    return {}


def verified_quote(q, body_n):
    """Quotation if it appears in the article; else its longest opening (>= 60 characters) that does; else None."""
    if body_n is None:
        return q.strip().strip('"') or None
    qn = adj.norm(q).strip(' "')
    if qn and qn in body_n:
        return q.strip().strip('"')
    words = q.strip().strip('"').split()
    for n in range(len(words) - 1, 5, -1):
        pre = " ".join(words[:n])
        if adj.norm(pre) in body_n and len(pre) >= 60:
            return pre.rstrip(",;:") + " […]"
    return None


def tally(v):
    labs = Counter(ver.label(r["decision"]) for r in v["readings"] if ver.label(r["decision"]) != "fail")
    return ", ".join(f"{k} {n}" for k, n in sorted(labs.items(), key=lambda x: -x[1]))


def journal(m):
    t = (m.get("container-title") or [""])[0]
    if not t and m.get("type") == "posted-content" and m.get("institution"):
        t = f"{m['institution'][0]['name']} (preprint)"
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=os.path.join(HERE, "review_records"))
    ap.add_argument("--fulltext", default=None)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--expected", default=os.path.join(HERE, "..", "expected"))
    a = ap.parse_args()
    J = lambda f: json.load(open(os.path.join(a.records, f)))
    FIN = J("verification_final_predictive.json")["records"]
    first = {**J("adjudication_predictive_first.json")["records"], **J("adjudication_predictive_uploads.json")["records"]}
    CR = J("crossref_metadata_studies.json")
    SN = pd.read_csv(os.path.join(HERE, "study_names.csv"), dtype=str)
    NAMES = dict(zip(SN.key, SN.Study))   # names as printed in the tables (year letters as in the references)

    def body(p):
        if not a.fulltext:
            return None
        path = os.path.join(a.fulltext, f"{p}.txt")
        return adj.norm(open(path).read()) if os.path.exists(path) else None

    missing_text, blank = [], []
    rows = []
    for p in sorted(p for p in FIN if FIN[p]["answer"] in ("A", "B", "C", "unresolved")):
        v, k = FIN[p], f"lit_{p}"
        ans = majority(v) if v["answer"] != "unresolved" else {}
        b = body(p)
        if a.fulltext and b is None:
            missing_text.append(p)
        q = verified_quote(ans.get("pooled_step_quote", ""), b) if ans else None
        if ans and q is None:
            blank.append((p, "Pooled step (quoted)"))
        rows.append({"key": k, "PMID": p, "Category": v["answer"] if v["answer"] != "unresolved" else "Not resolved",
                     "Pooled step type": STEP.get(ans.get("step_type"), "") if ans else "", "Pooled step (quoted)": q or "",
                     "Journal": journal(CR[k]), "DOI": CR[k].get("DOI") or "", "Readings": tally(v)})
    S = pd.DataFrame(rows)

    rows = []
    for p in sorted(p for p in FIN if FIN[p]["answer"] == "A"):
        k, ans, b = f"lit_{p}", majority(FIN[p]), body(p)
        au = CR[k]["author"]
        out = {"Study": NAMES[k],
               "Prediction target": (first[p]["answers"].get("prediction_target") or "").strip().rstrip(".")}
        for col, key in QUOTES:
            q = verified_quote(ans.get(key, ""), b)
            if q is None:
                blank.append((p, col))
            out[col] = q or ""
        out["_first"], out["key"] = au[0].get("family", ""), k
        rows.append(out)
    T = pd.DataFrame(rows).sort_values(["_first", "key"]).reset_index(drop=True)

    os.makedirs(a.out_dir, exist_ok=True)
    suffix = "" if a.fulltext else "_unchecked"   # quotations not checked against the articles
    S.to_csv(os.path.join(a.out_dir, f"tableS1_review_studies{suffix}.csv"), index=False)
    T.drop(columns=["_first"]).to_csv(os.path.join(a.out_dir, f"table2_category_A{suffix}.csv"), index=False)
    print(f"{len(S)} studies in Table S3, {len(T)} category-A studies; quotations "
          + ("checked against the article texts" if a.fulltext else "not checked (no --fulltext)"))
    if missing_text:
        print(f"article text missing for {len(missing_text)} studies; their quotations were left blank: {missing_text}")
    if blank:
        print(f"quotations not found in the article: {blank}")

    if a.check:
        E = pd.read_csv(os.path.join(a.expected, "tableS1_review_studies.csv"), dtype=str).fillna("")
        diff = [(i, c) for i in range(len(E)) for c in E.columns if str(S.iloc[i][c]) != E.iloc[i][c]] \
            if list(S.PMID) == list(E.PMID) else ["study list differs"]
        print("Table S3 source:", "identical" if not diff else f"{len(diff)} differences, e.g. {diff[:5]}")
        E2 = pd.read_csv(os.path.join(a.expected, "table2_category_A.csv"), dtype=str).fillna("").set_index("key")
        T2 = T.set_index("key")
        cols = ["Study", "Prediction target"] + [c for c, _ in QUOTES]
        diff2 = [(k, c) for k in E2.index for c in cols if T2.loc[k, c] != E2.loc[k, c]] \
            if sorted(E2.index) == sorted(T2.index) else ["study list differs"]
        print("Category-A table source:", "identical" if not diff2 else f"{len(diff2)} differences, e.g. {diff2[:5]}")


if __name__ == "__main__":
    main()
