#!/usr/bin/env python
"""Recount every literature-review number reported in the manuscript from the saved review records.

The article texts themselves are not distributed (most are copyrighted), so this script does not re-read
articles; it recomputes all counts from the per-study decisions and readings saved during the review, applying
the convergence rule afresh, and compares them with the reported values in expected/review_flow.json.

Usage: python 22_recount_review.py [--records review_records] [--expected ../expected/review_flow.json]
"""
import argparse
import importlib.util
import json
import os
from collections import Counter

import numpy as np
from scipy.stats import beta


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def converged(labels):
    """Leading answer holds >= 2/3 of valid readings and leads the runner-up by >= 3 (as in 05_verify.py)."""
    valid = [l for l in labels if l != "fail"]
    if len(valid) < 3:
        return None
    c = Counter(valid).most_common()
    lead = c[0][1] - (c[1][1] if len(c) > 1 else 0)
    return c[0][0] if (c[0][1] * 3 >= 2 * len(valid) and lead >= 3) else None


def kappa(x, y):
    x, y = np.array(x), np.array(y)
    po = (x == y).mean()
    pe = sum((x == c).mean() * (y == c).mean() for c in set(x) | set(y))
    return float(po), float((po - pe) / (1 - pe))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_records"))
    ap.add_argument("--expected", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "expected", "review_flow.json"))
    a = ap.parse_args()
    R = lambda f: json.load(open(os.path.join(a.records, f)))
    ver = load_module("ver", os.path.join(a.records, "..", "review_code", "05_verify.py"))
    E = json.load(open(a.expected))
    got, bad = {}, []

    def check(name, value, expected):
        got[name] = value
        ok = (abs(value - expected) < 0.051) if isinstance(expected, float) else value == expected
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {value} (reported {expected})")
        if not ok:
            bad.append(name)

    # search and screening --------------------------------------------------------------------------
    SP = R("search_predictive.json")["records"]
    SC = R("search_circularity.json")["records"]
    check("predictive records", len(SP), E["pred"]["records"])
    check("circularity records", len(SC), E["circ"]["records"])
    scr = R("screen_predictive.json")["records"]
    v2 = R("second_review_predictive.json")["records"]
    inc = {p for p, v in scr.items() if v["decision"] == "include"}
    rein = {p for p, v in v2.items() if v["final_decision"] == "reinstated"}
    check("predictive exclusions second-reviewed", len(v2), E["pred"]["exclusions_second_reviewed"])
    check("predictive reinstated", len(rein), E["pred"]["reinstated"])
    elig_p = inc | rein
    check("predictive retained at screening", len(elig_p), E["pred"]["to_fulltext"])
    scc = R("screen_circularity.json")["records"]
    v2c = R("second_review_circularity.json")["records"]
    keep_c = {p for p, v in scc.items() if v["decision"] in ("leakage_other_site", "leakage_unclear_site", "network_construction_site")}
    rein_c = {p for p, v in v2c.items() if v["final_decision"] == "reinstated"}
    check("circularity exclusions second-reviewed", len(v2c), E["circ"]["exclusions_second_reviewed"])
    check("circularity reinstated", len(rein_c), E["circ"]["reinstated"])
    check("circularity retained at screening", len(keep_c | rein_c), E["circ"]["to_fulltext"])
    check("circularity excluded on title (model did not assess)", sum(v["decision"] == "screen_failed" for v in scc.values()),
          E["circ"]["screen_failed_excluded_on_title"])

    # retrieval -------------------------------------------------------------------------------------
    LP = R("retrieval_log_predictive.json")
    LC = R("retrieval_log_circularity.json")
    check("predictive full articles", sum(bool(LP.get(p, {}).get("usable")) for p in elig_p), E["pred"]["fulltext"])
    check("circularity full articles", sum(bool(LC.get(p, {}).get("usable")) for p in keep_c | rein_c), E["circ"]["fulltext"])

    # first-pass assessment -------------------------------------------------------------------------
    A1 = {**R("adjudication_predictive_first.json")["records"], **R("adjudication_predictive_uploads.json")["records"]}
    check("predictive articles assessed", len(A1), E["pred"]["assessed_fulltext"])
    reviewed = [p for p, v in A1.items() if v.get("decision") and v["decision"]["reviewed"]]
    check("describing construction and validation", len(reviewed), E["pred"]["described_construction_and_validation"])
    flagged = lambda v: (not v.get("decision")) or v["decision"]["construction"] or v["decision"]["unclear"]
    unflag = [p for p, v in A1.items() if v.get("decision") and v["decision"]["reviewed"] and not flagged(v)]
    check("not identified by initial assessment", len(unflag), E["pred"]["unflagged_eligible"])

    # repeated assessment and convergence -----------------------------------------------------------
    F = R("verification_final_predictive.json")["records"]
    ans = {}
    for p, v in F.items():
        labs = [ver.label(r["decision"]) for r in v["readings"]]
        c = converged(labs)
        ans[p] = c if c is not None else "unresolved"
    assert all(ans[p] == F[p]["answer"] for p in F), "stored answers differ from recomputed convergence"
    pos = [p for p in ans if ans[p] in ("A", "B", "C")]
    cat = Counter(ans[p] for p in pos)
    check("confirmed total", len(pos), E["pred"]["confirmed"]["total"])
    for k in "ABC":
        check(f"category {k}", cat[k], E["pred"]["confirmed"][k])
    check("unresolved", sum(v == "unresolved" for v in ans.values()), len(E["pred"]["unresolved"]))
    assert all(p in reviewed for p in pos)

    def majority(p):
        for r in F[p]["readings"]:
            if ver.label(r["decision"]) == ans[p] and r.get("answers"):
                return r["answers"]
        return {}
    st = Counter(majority(p).get("step_type") for p in pos)
    for k, n in E["pred"]["step_types_confirmed"].items():
        check(f"step type {k}", st[k], n)
    stA = Counter(majority(p).get("step_type") for p in pos if ans[p] == "A")
    for k, n in E["pred"]["step_types_A"].items():
        check(f"category-A step type {k}", stA[k], n)

    # random sample of studies not identified initially --------------------------------------------
    ctrl = [p for p in F if p in set(unflag)]
    k = sum(ans[p] in ("A", "B", "C") for p in ctrl)
    n = len(ctrl)
    rest = len(unflag) - n
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    check("control sample", n, E["pred"]["control_sample"])
    check("positives in control sample", k, E["pred"]["confirmed_in_controls"])
    check("unsampled studies", rest, E["pred"]["unflagged_not_sampled"])
    for name, val, ref in zip(["estimated missed", "estimated missed, lower 95%", "estimated missed, upper 95%"],
                              [k / n * rest, lo * rest, hi * rest], E["pred"]["estimated_missed_in_unsampled_unflagged"]):
        check(name, round(val, 1), float(ref))

    # test-retest of the initial assessment --------------------------------------------------------
    RT = R("adjudication_retest.json")["records"]
    both = [p for p in RT if RT[p].get("decision") and A1.get(p, {}).get("decision")]
    po, kp = kappa([A1[p]["decision"]["construction"] for p in both], [RT[p]["decision"]["construction"] for p in both])
    check("retest pairs", len(both), E["pred"]["retest_first_pass"]["n"])
    check("retest agreement", round(po, 3), float(E["pred"]["retest_first_pass"]["construction_agreement"]))
    check("retest kappa", round(kp, 3), float(E["pred"]["retest_first_pass"]["construction_kappa"]))

    # circularity literature -----------------------------------------------------------------------
    VC = R("verification_final_circularity.json")
    lab = lambda r: "fail" if r["decision"] is None else ("yes" if r["decision"]["identifies"] else "no")
    cans = {}
    for part in ("round1", "round2"):
        for p, v in VC[part].items():
            cans[p] = converged([lab(r) for r in v["readings"]]) or "unresolved"
    check("circularity studies assessed repeatedly", len(cans), E["circ"]["verified"])
    check("circularity studies identifying the pathway", sorted(p for p, x in cans.items() if x == "yes"), E["circ"]["identifies"])

    json.dump({"counts": got, "mismatches": bad}, open("review_recount.json", "w"), indent=1, default=str)
    print("\nALL REVIEW COUNTS REPRODUCED" if not bad else f"\n{len(bad)} MISMATCHES: {bad}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
