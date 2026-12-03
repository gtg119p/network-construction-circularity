"""Stage 2 of the literature review: title/abstract screening.

A language model answers each criterion question for each record as yes / no / unclear, with a short
reason. The inclusion decision is NOT made by the model: it is computed from those answers by the fixed
rule in decide_* below (a record is excluded only when at least one required criterion is answered "no";
"unclear" never excludes). The model identifier, raw outputs and decisions are saved for every study, so every
decision can be audited without rerunning the model. Each prompt is the template below filled with the study's
PubMed record; the records' abstracts are not redistributed and can be re-fetched with 01_search.py.

The model is called through a function supplied by the caller, llm(requests, max_concurrency=...), which takes a
list of request dicts ({"prompt", "model", "max_tokens", ...}) and returns a list of {"text": ...} results in the
same order. The saved outputs make every count reproducible without calling a model (../22_recount_review.py).
"""
import json
import re

PRED_CRITERIA = {
    "original_research": "Is this an original research study (not a review, meta-analysis, editorial, commentary, "
                         "erratum, or protocol without results)?",
    "fmri": "Does the study analyse functional MRI data (resting-state or task; alone or with other modalities)? "
            "Answer no if the only functional data are EEG, MEG, fNIRS or PET.",
    "connectivity_features": "Are connectivity or network measures derived from the fMRI data (functional or effective "
                             "connectivity, connectivity matrices, graph-theoretical measures, brain networks) used as "
                             "features or inputs?",
    "predictive_model": "Are those features used in a predictive model of a participant-level label or score (for example "
                        "diagnosis, group membership, symptom severity, cognitive score or treatment outcome), by "
                        "classification or regression including machine learning and deep learning, as opposed to "
                        "group comparison or correlation only?",
}

CIRC_CRITERIA = {
    "addresses_leakage": "Does the work address circular analysis, double dipping, data leakage, or optimistic bias arising "
                         "from improper separation of data used for model building and evaluation (in statistics, "
                         "machine learning or neuroimaging)? Answer no if 'leakage' refers to a physical or clinical "
                         "leak (e.g. anastomotic, cerebrospinal fluid, blood-brain barrier, current or gas leakage).",
    "network_construction_site": "Does it identify the construction of brain networks (thresholding, binarising, masking "
                                 "or selecting connections using information pooled across participants or groups) as a "
                                 "source of leakage or circularity?",
}

SYSTEM = ("You screen bibliographic records for a systematic literature review. Judge only from the title and abstract "
          "given. Answer each question with yes, no or unclear, and give a reason of at most 20 words. Reply with a "
          "single JSON object and nothing else.")


def prompt(rec, criteria):
    qs = "\n".join(f'"{k}": {v}' for k, v in criteria.items())
    keys = ", ".join(f'"{k}": {{"answer": "yes|no|unclear", "reason": "..."}}' for k in criteria)
    return (f"TITLE: {rec['title']}\nPUBLICATION TYPES: {', '.join(rec.get('pub_types', []))}\n"
            f"ABSTRACT: {rec['abstract'] or '(no abstract available)'}\n\nQUESTIONS:\n{qs}\n\n"
            f"Reply as JSON: {{{keys}}}")


def parse(text, criteria):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for k in criteria:
        v = d.get(k)
        if not isinstance(v, dict) or str(v.get("answer", "")).lower() not in ("yes", "no", "unclear"):
            return None
        out[k] = {"answer": v["answer"].lower(), "reason": str(v.get("reason", ""))[:300]}
    return out


def decide_predictive(ans):
    """Eligible unless some required criterion is answered 'no'."""
    return "exclude" if any(ans[k]["answer"] == "no" for k in PRED_CRITERIA) else "include"


def decide_circularity(ans):
    if ans["addresses_leakage"]["answer"] == "no":
        return "not_about_leakage"
    if ans["network_construction_site"]["answer"] == "yes":
        return "network_construction_site"
    if ans["network_construction_site"]["answer"] == "unclear":
        return "leakage_unclear_site"
    return "leakage_other_site"


def run(records, criteria, decide, llm, model, retries=2, max_concurrency=8):
    """Screen records; returns {pmid: {prompt, model, raw, answers, decision, attempts}}."""
    out, todo = {}, list(records)
    for attempt in range(1, retries + 2):
        if not todo:
            break
        reqs = [{"prompt": prompt(records[p], criteria), "system": SYSTEM, "model": model, "max_tokens": 700} for p in todo]
        res = []
        for i in range(0, len(reqs), 400):          # requests are sent in batches of 400
            res += llm(reqs[i:i + 400], max_concurrency=max_concurrency)
        nxt = []
        for p, rq, o in zip(todo, reqs, res):
            ans = parse(o.get("text"), criteria)
            if ans is None and attempt <= retries:
                nxt.append(p)
                continue
            out[p] = {"prompt": rq["prompt"], "system": SYSTEM, "model": o.get("model", model), "raw": o.get("text"),
                      "error": o.get("error"), "answers": ans, "decision": decide(ans) if ans else "screen_failed",
                      "attempts": attempt}
        todo = nxt
    return out


VERIFY_SYSTEM = ("You are the second reviewer in a systematic literature review. A first reviewer excluded a record because "
                 "one or more eligibility criteria were judged not met. Check each such judgement against the abstract. "
                 "Reply with a single JSON object and nothing else.")


def verify_prompt(rec, criteria, failed):
    items = "\n".join(f'"{k}": {criteria[k]}' for k in failed)
    keys = ", ".join(f'"{k}": {{"established": "yes|no", "quote": "exact sentence from the abstract or title"}}' for k in failed)
    return (f"TITLE: {rec['title']}\nPUBLICATION TYPES: {', '.join(rec.get('pub_types', []))}\n"
            f"ABSTRACT: {rec['abstract'] or '(no abstract available)'}\n\n"
            f"The first reviewer answered NO to these criteria:\n{items}\n\n"
            "For each, answer established = yes only if the title, publication type or abstract clearly shows the criterion "
            "is NOT met, and give the exact words (copied verbatim) that show it. If the abstract is silent or ambiguous, "
            f"answer established = no.\nReply as JSON: {{{keys}}}")


def verify_exclusions(records, screen, criteria, llm, model, max_concurrency=12, exclude_label="exclude",
                       exclusion_criteria=None, only=None, max_tokens=700):
    """Second review of every exclusion. An exclusion stands only if at least one failed criterion is confirmed
    ('established' = yes) with a quote found verbatim in the title, publication types or abstract."""
    exclusion_criteria = exclusion_criteria or list(criteria)
    todo = [p for p, v in screen.items() if v["decision"] == exclude_label and (only is None or p in only)]
    reqs, fails = [], {}
    for p in todo:
        fails[p] = [k for k in exclusion_criteria if screen[p]["answers"][k]["answer"] == "no"]
        reqs.append({"prompt": verify_prompt(records[p], criteria, fails[p]), "system": VERIFY_SYSTEM, "model": model, "max_tokens": max_tokens})
    res = []
    for i in range(0, len(reqs), 400):
        res += llm(reqs[i:i + 400], max_concurrency=max_concurrency)
    out = {}
    norm = lambda t: re.sub(r"\s+", " ", (t or "")).strip().lower()
    for p, rq, o in zip(todo, reqs, res):
        rec = records[p]
        hay = norm(rec["title"] + " " + " ".join(rec.get("pub_types", [])) + " " + rec["abstract"])
        m = re.search(r"\{.*\}", o.get("text") or "", re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            d = {}
        conf = {}
        for k in fails[p]:
            v = d.get(k) if isinstance(d.get(k), dict) else {}
            q = norm(v.get("quote", "")).strip('"')
            conf[k] = {"established": str(v.get("established", "")).lower() == "yes", "quote": v.get("quote", ""),
                       "quote_verbatim": len(q) >= 8 and q[:150] in hay}
        stands = any(c["established"] and c["quote_verbatim"] for c in conf.values())
        out[p] = {"prompt": rq["prompt"], "system": VERIFY_SYSTEM, "model": o.get("model", model), "raw": o.get("text"),
                  "error": o.get("error"), "checks": conf, "max_tokens": max_tokens,
                  "final_decision": exclude_label if stands else "reinstated"}
    return out


def retry_empty(records, screen, verified, criteria, llm, model, exclude_label="exclude", exclusion_criteria=None,
                max_tokens=2000, max_concurrency=12):
    """Re-query only the second-review calls that returned no reply (for example because the reply limit was
    reached), with a larger reply limit. Prompts, criteria and the decision rule are unchanged. The first
    attempt is kept under 'first_attempt'."""
    empty = {p for p, v in verified.items() if not (v.get("raw") or "").strip()}
    new = verify_exclusions(records, screen, criteria, llm, model, max_concurrency=max_concurrency,
                            exclude_label=exclude_label, exclusion_criteria=exclusion_criteria, only=empty,
                            max_tokens=max_tokens)
    for p, v in new.items():
        v["first_attempt"] = {k: verified[p].get(k) for k in ("raw", "error", "max_tokens", "final_decision")}
        verified[p] = v
    return verified, sorted(empty)
