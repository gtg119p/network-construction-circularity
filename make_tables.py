#!/usr/bin/env python
"""Write every table of the manuscript and supplement as CSV, from the result files.

Reads the outputs of the analysis scripts (default: the copies in expected/) and writes tables/*.csv:
  table1.csv   ADNI dataset: networks as constructed and controls       (demonstration_verification.json,
                                                                         additional_analyses.json)
  table2.csv   illustrative category-A studies with raters' judgements  (table2_category_A.csv, ratings)
  table3.csv   literature-review flow                                   (review_flow.json, ratings_summary.json)
  tableS1.csv  simulation, all settings                                 (sim_results.json)
  tableS2.csv  ADHD-200, all constructions                              (adhd_results.json)
  tableS3.csv  the 123 studies and 7 unresolved studies                 (tableS1_review_studies.csv, literature_review/study_names.csv)
  tableS4.csv  the 36 category-A studies with raters' judgements        (table2_category_A.csv, ratings)
  tableS5.csv  rater agreement and stratified estimates                 (ratings_summary.json)
Table 4 (reporting items) involves no computation.

Usage: python make_tables.py [--results expected] [--out tables]
"""
import argparse
import json
import os
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def pc(v, d=1):
    q = Decimal("1") if d == 0 else Decimal("1." + "0" * d)
    return f"{Decimal(str(100 * v)).quantize(q, rounding=ROUND_HALF_UP)}%"


def slash(d, fmt="{}"):
    return " / ".join(fmt.format(d[g]) for g in ("NC", "EMCI", "LMCI", "AD"))


NAMES = {"centroid": "nearest centroid", "nn1": "1-nearest neighbour", "logreg": "logistic regression"}
JUDGE = {"construction": "network construction only", "feature selection": "equivalent to feature selection on the whole sample",
         "other recognised leakage": "equivalent to another known leakage pathway"}
JUDGE_S4 = {"construction": "network construction only", "feature selection": "equivalent to feature selection",
            "other recognised leakage": "equivalent to another known pathway", "not applicable": "not applicable", "–": "–"}
Q7 = {"network construction": "construction", "feature selection": "feature selection",
      "other recognized leakage": "other recognised leakage", "not applicable": "not applicable", "": "–"}


def binom_p(k, n, p0=0.25):
    from scipy.stats import binomtest
    return binomtest(k, n, p0, alternative="greater").pvalue


def table1(DV, QA):
    P, K = DV["P05"], DV["K2800"]
    rows = [("Quantity", "Significance-thresholded (p < 0.05)", "Fixed density (7%)"),
            ("Connections per participant, group means", slash(P["edges_per_subject_mean"], "{:.1f}"),
             slash(K["edges_per_subject_mean"], "{:.0f}")),
            ("Majority-consensus template connections", slash(P["template_majority_edges"]), slash(K["template_majority_edges"])),
            ("Connections present in every group member", slash(P["template_strict_edges"]), slash(K["template_strict_edges"])),
            ("Jaccard similarity within groups, mean (min)", f"{P['jaccard_within_mean']:.3f} ({P['jaccard_within_min']:.3f})",
             f"{K['jaccard_within_mean']:.3f} ({K['jaccard_within_min']:.3f})"),
            ("Jaccard similarity between groups, mean (max)", f"{P['jaccard_between_mean']:.3f} ({P['jaccard_between_max']:.3f})",
             f"{K['jaccard_between_mean']:.3f} ({K['jaccard_between_max']:.3f})"),
            ("Leave-one-subject-out accuracy: template matching; nearest centroid, 1-nearest neighbour, logistic regression",
             f"{pc(P['loso_acc'])}; " + ", ".join(pc(QA["constructed_p05"][c]["loso_bacc"]) for c in NAMES),
             f"{pc(K['loso_acc'])}; " + ", ".join(pc(QA["constructed_7pct"][c]["loso_bacc"]) for c in NAMES)),
            ("Stratified 5-fold × 10 accuracy, mean (SD)", f"{pc(P['kfold5x10_acc_mean'])} ({100 * P['kfold5x10_acc_sd']:.1f})",
             f"{pc(K['kfold5x10_acc_mean'])} ({100 * K['kfold5x10_acc_sd']:.1f})"),
            (f"Label permutation ({P['perm_n']:,} permutations): null mean; p", f"{pc(P['perm_null_mean'])}; {P['perm_p']:.3f}",
             f"{pc(K['perm_null_mean'])}; {K['perm_p']:.3f}")]

    def own(d, label_free):
        r = d["own_sec_k_label_free" if label_free else "own_sec_k_by_true_group"]
        k = round(r["loso_acc"] * 132)
        pre = f"k = {r['k']['NC']:,}: " if label_free else ""
        return f"{pre}{pc(r['loso_acc'])} ({k}/132; p = {binom_p(k, 132):.3f})"
    rows += [("Test-network-only control, single k (label-free)", own(P, True), own(K, True)),
             ("Test-network-only control, k from true group", own(P, False), own(K, False))]
    MO = QA["matched_construction"]
    for c in NAMES:
        a, b = MO["184"][c], MO["2792"][c]
        rows.append((f"Matched-construction control, {NAMES[c]}", f"k = 184: {pc(a['loso_bacc'])} (p = {a['loso_binom_p']:.3f})",
                     f"k = 2,792: {pc(b['loso_bacc'])} (p = {b['loso_binom_p']:.3f})"))
    tm = [MO[k]["template"]["pred_counts"] for k in ("184", "2792")]
    rows.append(("Matched-construction control, template matching", f"all 132 assigned to one group {tm[0]}",
                 f"all 132 assigned to one group {tm[1]}"))
    return pd.DataFrame(rows[1:], columns=rows[0])


def rater_frame(results):
    T2A = pd.read_csv(os.path.join(results, "table2_category_A.csv"), dtype=str).fillna("")
    TJ = pd.read_csv(os.path.join(results, "table2_rater_judgements.csv"), dtype=str).fillna("")
    assert list(T2A.key) == list(TJ.key)
    return T2A, TJ


def study_names(results):
    SN = pd.read_csv(os.path.join(HERE, "literature_review", "study_names.csv"), dtype=str).fillna("")
    return dict(zip(SN.key, SN.Study))


def table2(results, RS):
    T2A, TJ = rater_frame(results)
    NM = study_names(results)
    order = {"construction": 0, "feature selection": 1, "other recognised leakage": 2}
    keep = {k: g for g, ks in RS["table2_selection"].items() for k in ks}
    rows = []
    for (_, a), (_, j) in zip(T2A.iterrows(), TJ.iterrows()):
        pm = a.key[4:]
        if pm in keep:
            assert j.rA == j.rB == "A" and j.judgeA == j.judgeB == keep[pm], pm
            rows.append((order[keep[pm]], NM[a.key], [NM[a.key], a["Prediction target"], a["Pooled step (quoted)"],
                         a["Use of the predicted variable (quoted)"], a["Link to predictive features (quoted)"], JUDGE[keep[pm]]]))
    rows.sort(key=lambda x: (x[0], x[1]))
    cols = ["Study", "Prediction target", "Pooled step (quoted)", "Use of the predicted variable (quoted)",
            "Link to predictive features (quoted)", "Raters' judgement of form"]
    return pd.DataFrame([r[2] for r in rows], columns=cols)


def table3(RF, RS):
    p, c = RF["pred"], RF["circ"]
    est, ci = RS["estimate"], RS["estimate_ci95"]
    rows = [("Predictive-modelling studies returned by the search", f"{p['records']:,}"),
            ("…retained at screening", f"{p['to_fulltext']:,}"),
            ("…assessed from the full article", f"{p['assessed_fulltext']:,}"),
            ("…describing both network construction and validation", f"{p['described_construction_and_validation']:,}"),
            ("…describing pooled network construction not confined to training data", f"{p['confirmed']['total']}"),
            ("…in category A (the pooled step uses the prediction target)", f"{p['confirmed']['A']}"),
            ("…in category B", f"{p['confirmed']['B']}"), ("…in category C", f"{p['confirmed']['C']}"),
            ("…not resolved by repeated assessment", f"{len(p['unresolved'])}"),
            ("…of the 428, classified independently by two raters", f"{RS['n_checked']}"),
            ("…category A confirmed by both raters", f"{RS['A_confirmed_both']} of {p['confirmed']['A']}"),
            ("…estimated from the raters' classifications to describe pooled network construction",
             f"{est['pooled']:.0f} ({ci['pooled'][0]:.0f}–{ci['pooled'][1]:.0f})"),
            ("Studies returned by the searches on circular analysis and data leakage", f"{c['records']:,}"),
            ("…retained at screening", f"{c['to_fulltext']:,}"),
            ("…assessed from the full article", f"{c['fulltext']:,}"),
            ("…identifying a pooled construction step as a source of circularity or leakage", f"{len(c['identifies'])}")]
    return pd.DataFrame(rows, columns=["Stage", "Studies"])


def tableS1(SIM):
    name = {"honest": "own data", "leaky": "label-stratified, before split", "label_free": "label-free, before split",
            "in_fold": "label-stratified, within folds"}
    cols = ["template_loso", "centroid_loso", "nn_loso", "centroid_kfold", "lr_kfold", "gap_z", "cv_ratio_to_own"]
    M = SIM.groupby(["effect", "construction", "lam"])[cols].mean().reset_index()
    M["o"] = M.construction.map({"honest": 0, "leaky": 1, "label_free": 2, "in_fold": 3})
    M = M.sort_values(["effect", "o", "lam"])
    f1 = lambda v: f"{100 * v:.1f}"
    return pd.DataFrame({"d": M.effect.map(lambda v: f"{v:g}"), "Construction": M.construction.map(name),
                         "λ": M.lam.map(lambda v: f"{v:g}"), "Template, leave-one-out": M.template_loso.map(f1),
                         "Centroid, leave-one-out": M.centroid_loso.map(f1), "1-NN, leave-one-out": M.nn_loso.map(f1),
                         "Centroid, 5-fold": M.centroid_kfold.map(f1), "Logistic, 5-fold": M.lr_kfold.map(f1),
                         "Diagnostic 1 (z)": M.gap_z.map(lambda v: f"{v:.2f}"),
                         "Diagnostic 2 (ratio)": M.cv_ratio_to_own.map(lambda v: f"{v:.3f}")})


def tableS2(AR):
    kname = {"own": ("own data", ""), "blend:leaky": ("blend", "label-stratified, before split"),
             "blend:label_free": ("blend", "label-free, before split"), "blend:in_fold": ("blend", "label-stratified, within folds"),
             "consensus:leaky": ("consensus mask", "label-stratified, before split"),
             "consensus:label_free": ("consensus mask", "label-free, before split"),
             "consensus:in_fold": ("consensus mask", "label-stratified, within folds")}
    order = list(kname)
    f = lambda v: f"{100 * v:.1f}"
    return pd.DataFrame([{
        "Construction": kname[r["kind"]][0], "Reference set": kname[r["kind"]][1],
        "λ": "" if r["kind"].startswith(("own", "consensus")) else f"{r['lam']:g}",
        "Logistic, 5-fold": f(r["logreg_kfold"]), "Logistic, site out": f(r["logreg_loso"]),
        "Centroid, 5-fold": f(r["centroid_kfold"]), "Centroid, site out": f(r["centroid_loso"]),
        "1-NN, 5-fold": f(r["nn1_kfold"]), "1-NN, site out": f(r["nn1_loso"]),
        "Jaccard within / between": f"{r['jac_within']:.3f} / {r['jac_between']:.3f}",
        "Diagnostic 1 (z)": f"{r['gap_z']:.1f}", "Diagnostic 2": f"{r['cv_degree']:.3f}"}
        for r in sorted(AR["rows"], key=lambda r: (order.index(r["kind"]), r["lam"]))])


def tableS3(results):
    """The 123 studies counted and the 7 unresolved studies, by category and then study name."""
    S = pd.read_csv(os.path.join(results, "tableS1_review_studies.csv"), dtype=str)
    NM = study_names(results)
    corder = {"A": 0, "B": 1, "C": 2, "Not resolved": 3}
    rows = []
    for i, r in S.iterrows():
        ident = f"doi:{r.DOI}" if isinstance(r.DOI, str) and r.DOI else f"PMID {r.PMID}"
        rows.append((corder[r.Category], NM[r.key], i, [NM[r.key], r.Category,
                     r["Pooled step type"] if isinstance(r["Pooled step type"], str) else "", r["Pooled step (quoted)"]
                     if isinstance(r["Pooled step (quoted)"], str) else f"Assessments did not converge ({r.Readings})",
                     f"{r.Journal}; {ident}"]))
    rows.sort(key=lambda x: x[:3])
    return pd.DataFrame([r[3] for r in rows], columns=["Study", "Category", "Pooled step type", "Pooled step (quoted)",
                                                         "Journal; identifier"])


def tableS4(results):
    T2A, TJ = rater_frame(results)
    NM = study_names(results)
    T1S = pd.read_csv(os.path.join(results, "tableS1_review_studies.csv"), dtype=str).set_index("PMID")
    rows = []
    for (_, a), (_, j) in zip(T2A.iterrows(), TJ.iterrows()):
        jm = T1S.loc[a.key[4:]]
        ja, jb = JUDGE_S4.get(j.judgeA, j.judgeA), JUDGE_S4.get(j.judgeB, j.judgeB)
        jud = ja if ja == jb else f"{ja} / {jb}"
        cat = f"{j.rA} / {j.rB}"
        rows.append([f"{NM[a.key]}. {jm['Journal']}; doi:{jm['DOI']}", a["Prediction target"], a["Pooled step (quoted)"],
                     a["Use of the predicted variable (quoted)"], a["Link to predictive features (quoted)"],
                     f"{cat}; {jud}" if jud != "–" else cat])
    return pd.DataFrame(rows, columns=["Study", "Prediction target", "Pooled step (quoted)", "Use of the predicted variable (quoted)",
                                       "Link to predictive features (quoted)", "Raters 1 / 2"])


def tableS5(RS):
    rr = RS["rater_rater"]
    lab = {"Q1": "Q1 Network construction and validation both described",
           "Q2": "Q2 A construction step uses data from more than one participant", "Q3": "Q3 Kind of step",
           "Q4": "Q4 Stated to be within training folds, fixed in advance or external",
           "Q5": "Q5 The step uses the prediction target", "Q6": "Q6 The step is linked to the predictive features",
           "Q7": "Q7 Network construction only, or equivalent in form to a known leakage pathway",
           "category": "Category (A, B, C, not counted, not eligible, unclear)", "counted": "Pooled step counted (A, B or C) or not"}
    rows = [("Rater 1 vs rater 2", "", "", "")]
    for q in lab:
        v = rr[q]; rows.append((lab[q], str(v["n"]), pc(v["agreement"]), f"{v['kappa']:.2f}"))
    rows.append(("Model vs rater", "", "", ""))
    for nm, key in [("Rater 1", "model_vs_A"), ("Rater 2", "model_vs_B"), ("Both raters, where they agreed", "model_vs_consensus")]:
        for q, l in [("category", "category"), ("counted", "pooled step counted or not")]:
            v = RS[key][q]; rows.append((f"{nm}: {l}", str(v["n"]), pc(v["agreement"]), f"{v['kappa']:.2f}"))
    rows.append(("Estimated number among the 428 studies (95% interval)", "Estimate", "95% interval", ""))
    est, ci = RS["estimate"], RS["estimate_ci95"]
    for c, l in [("A", "Category A"), ("B", "Category B"), ("C", "Category C"), ("pooled", "A, B or C"), ("unclear", "Unclear")]:
        rows.append((l, f"{est[c]:.0f}", f"{ci[c][0]:.0f}–{ci[c][1]:.0f}", ""))
    return pd.DataFrame(rows, columns=["Comparison", "n", "Agreement", "Cohen's κ"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="expected")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    J = lambda f: json.load(open(os.path.join(a.results, f)))
    DV, QA, RF, RS, AR = (J("demonstration_verification.json"), J("additional_analyses.json"), J("review_flow.json"),
                          J("ratings_summary.json"), J("adhd_results.json"))
    SIM = pd.DataFrame(J("sim_results.json")["rows"])
    os.makedirs(a.out, exist_ok=True)
    T = {"table1": table1(DV, QA), "table2": table2(a.results, RS), "table3": table3(RF, RS), "tableS1": tableS1(SIM),
         "tableS2": tableS2(AR), "tableS3": tableS3(a.results),
         "tableS4": tableS4(a.results), "tableS5": tableS5(RS)}
    for k, df in T.items():
        df.to_csv(os.path.join(a.out, f"{k}.csv"), index=False)
        print(f"{k}: {len(df)} rows")


if __name__ == "__main__":
    main()
