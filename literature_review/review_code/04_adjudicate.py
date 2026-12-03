"""Stage 4 of the literature review: full-text adjudication.

For each study, a language model reads the article (references removed) and answers fixed questions,
supplying a verbatim quotation for every positive answer. The counts and categories are NOT taken from
the model: they are computed by decide_predictive() / decide_circularity() below, and an answer counts
only if its quotation is found verbatim in the article text (check_quote).

Criteria (as stated in the manuscript, Materials and Methods):
  reviewed      - the article describes how its networks were constructed AND evaluates subject-level
                  prediction by cross-validation or on held-out data.
  pooled_any    - information pooled across the sample (including participants later used for testing) was
                  used before or outside the cross-validation / held-out evaluation (any step).
  construction  - that pooled step is part of network construction: defining nodes, edges, masks, templates,
                  thresholds or sparsity from more than one participant. Not counted: steps stated to be
                  performed within training folds, thresholds set separately for each participant, fixed
                  thresholds chosen in advance, and templates or atlases from external data.
  category      - A: the pooled construction step uses the prediction target (e.g. a patient-control contrast,
                     threshold chosen by classification performance) and the article links the constructed
                     networks to the predictive features;
                  B: the step does not use the prediction target and the link is stated;
                  C: the link to the predictive features is not established by the text.
"""
import json
import re
import unicodedata

MAX_CHARS = 90000

SYSTEM = ("You are assessing the Methods of a published neuroimaging study for a systematic literature review. "
          "Base every answer only on the article text given. Every quotation must be copied exactly, character for "
          "character, from the article (one or two consecutive sentences). If the article does not state something, "
          "answer no or unclear; do not infer. Reply with a single JSON object and nothing else.")

PRED_QUESTIONS = """Answer these questions about the study.

1. construction_described: Does the article describe how the connectivity networks or connectivity features were constructed (e.g. node definition, connectivity estimation, thresholding or edge selection)? yes/no, with construction_quote.
2. validation_described: Does it evaluate prediction of a participant-level label or score by cross-validation (including leave-one-out) or on held-out/independent data? yes/no, with validation_quote.
3. pooled_before_validation: Was any step that used data from multiple participants - including participants later used for testing - performed before or outside the cross-validation or held-out evaluation? Examples: feature selection on the whole sample, group-level statistical tests used to choose features, normalisation over the whole sample, group-level masks, templates, thresholds or edge selection. yes/no/unclear, with pooled_quote describing that step.
4. pooled_in_construction: Is such a pooled step part of NETWORK CONSTRUCTION, that is, does it determine the network from which the predictive features are then computed - the nodes, the edges or connections retained, a mask, template or consensus network applied to each participant's network, or a threshold or sparsity level - using data from more than one participant of this study? Answer no if the step only chooses which already-computed connectivity values or measures enter the classifier on the basis of a statistical test or ranking (that is feature selection, covered by question 3). Answer no if the step is stated to be done within training folds, if thresholds are set separately for each participant, if a fixed threshold was chosen in advance, or if the template/atlas comes from an external dataset. yes/no/unclear, with construction_pooling_quote.
5. step_type (only if 4 is yes): one of "edge_or_threshold_selection", "mask_template_or_consensus", "node_definition" (e.g. group ICA or parcellation derived from this sample), "other".
6. uses_prediction_target (only if 4 is yes): does that pooled construction step use the variable being predicted (e.g. a patient-versus-control contrast, group-specific templates, or a threshold chosen by classification performance)? yes/no/unclear, with target_quote.
7. link_to_features (only if 4 is yes): does the article state that the networks produced by that step are the ones whose measures or edges enter the predictive model? yes/no, with link_quote.
8. within_folds_stated (only if 3 is yes): does the article state that the pooled step you quoted in question 3 (or 4) was itself performed separately within each training fold, using training participants only? Answer no if only some other step (for example model fitting or a separate feature-selection step) is stated to be within folds. yes/no, with within_folds_quote.
9. prediction_target: a short phrase naming what is predicted (e.g. "schizophrenia vs controls (classification)").

Reply as JSON with keys: construction_described, construction_quote, validation_described, validation_quote, pooled_before_validation, pooled_quote, pooled_in_construction, construction_pooling_quote, step_type, uses_prediction_target, target_quote, link_to_features, link_quote, within_folds_stated, within_folds_quote, prediction_target. Use "" for quotes that do not apply."""

CIRC_QUESTIONS = """Answer these questions about the article.

1. addresses_leakage: Is the article about circular analysis, double dipping, data leakage, or optimistic bias from improper separation of data used for model building and evaluation? yes/no, with leakage_quote.
2. mentions_network_construction: Does it mention the construction of brain networks or connectivity graphs, or thresholding/edge selection of connectivity, in any context? yes/no, with network_quote.
3. network_construction_as_leakage_site: Does it identify network construction (thresholding, binarising, masking, templates or edge selection using information pooled across participants or groups) as a source of leakage or circularity? yes/no, with site_quote.
4. mentions_thresholding: Does it mention thresholding of any kind? yes/no, with threshold_quote, and threshold_context: a short phrase saying what is being thresholded.

Reply as JSON with keys: addresses_leakage, leakage_quote, mentions_network_construction, network_quote, network_construction_as_leakage_site, site_quote, mentions_thresholding, threshold_quote, threshold_context. Use "" for quotes that do not apply."""


def strip_back_matter(t):
    m = re.search(r"\n\s*(References|REFERENCES|Bibliography|Acknowledg(e)?ments?)\s*\n", t)
    return t[:m.start()] if m and m.start() > len(t) * 0.4 else t


def prepare(text):
    t = strip_back_matter(text)
    return t[:MAX_CHARS], len(t) > MAX_CHARS


def prompt(title, text, questions):
    body, _ = prepare(text)
    return f"TITLE: {title}\n\nARTICLE TEXT:\n{body}\n\n{questions}"


def norm(t):
    t = (t or "")
    for a, b in (("\u2013", "-"), ("\u2014", "-"), ("\u2010", "-"), ("\u2011", "-"), ("\u2019", "'"), ("\u2018", "'"),
                 ("\u201c", '"'), ("\u201d", '"'), ("\u00a0", " "), ("\ufb01", "fi"), ("\ufb02", "fl")):
        t = t.replace(a, b)
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"[-\ufffe\u00ad]\s*\n\s*", "", t)   # PDF line-break hyphenation (incl. U+FFFE / soft hyphen markers)
    t = re.sub(r"[-\ufffe\u00ad]", "", t)            # hyphens ignored on both sides of the comparison
    return re.sub(r"\s+", " ", t).strip().lower()


def check_quote(quote, text):
    """True if the quotation (possibly with an ellipsis) occurs verbatim in the article text."""
    q = norm(quote).strip(' "')
    if len(q) < 25:
        return False
    body = norm(text)
    segs = [s.strip() for s in re.split(r"\s*(?:\.\.\.|\u2026|\[\u2026\])\s*", q) if len(s.strip()) >= 15]
    return bool(segs) and all(s[:160] in body for s in segs)


def parse(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def yes(d, k):
    return str(d.get(k, "")).strip().lower() == "yes"


def decide_predictive(d, text):
    v = {k: check_quote(d.get(k), text) for k in
         ("construction_quote", "validation_quote", "pooled_quote", "construction_pooling_quote", "target_quote", "link_quote",
          "within_folds_quote")}
    reviewed = yes(d, "construction_described") and v["construction_quote"] and yes(d, "validation_described") and v["validation_quote"]
    within = yes(d, "within_folds_stated") and v["within_folds_quote"]
    pooled_any = reviewed and yes(d, "pooled_before_validation") and v["pooled_quote"] and not within
    construction = pooled_any and yes(d, "pooled_in_construction") and v["construction_pooling_quote"]
    cat = None
    if construction:
        link = yes(d, "link_to_features") and v["link_quote"]
        target = yes(d, "uses_prediction_target") and v["target_quote"]
        cat = ("A" if target else "B") if link else "C"
    unclear = bool(reviewed and not construction and not within and (
        str(d.get("pooled_before_validation", "")).lower() == "unclear"
        or str(d.get("pooled_in_construction", "")).lower() == "unclear"))
    return {"reviewed": bool(reviewed), "pooled_any": bool(pooled_any), "construction": bool(construction),
            "category": cat, "step_type": d.get("step_type") if construction else None,
            "flag_for_review": bool(construction or unclear), "unclear": unclear, "quotes_verbatim": v}


def decide_circularity(d, text):
    v = {k: check_quote(d.get(k), text) for k in ("leakage_quote", "network_quote", "site_quote", "threshold_quote")}
    leak = yes(d, "addresses_leakage") and v["leakage_quote"]
    return {"addresses_leakage": bool(leak),
            "mentions_network_construction": bool(leak and yes(d, "mentions_network_construction") and v["network_quote"]),
            "network_construction_as_leakage_site": bool(leak and yes(d, "network_construction_as_leakage_site") and v["site_quote"]),
            "mentions_thresholding": bool(leak and yes(d, "mentions_thresholding") and v["threshold_quote"]),
            "threshold_context": d.get("threshold_context") if leak else None, "quotes_verbatim": v}


def run(items, questions, decide, llm, model, max_tokens=4000, retries=2, max_concurrency=8):
    """items: {pmid: (title, text)}. Returns {pmid: record} with prompt metadata, raw reply, answers and decision."""
    out, todo = {}, list(items)
    for attempt in range(1, retries + 2):
        if not todo:
            break
        reqs = [{"prompt": prompt(items[p][0], items[p][1], questions), "system": SYSTEM, "model": model,
                 "max_tokens": max_tokens * attempt} for p in todo]
        res = []
        for i in range(0, len(reqs), 100):
            res += llm(reqs[i:i + 100], max_concurrency=max_concurrency)
        nxt = []
        for p, o in zip(todo, res):
            d = parse(o.get("text"))
            if d is None and attempt <= retries:
                nxt.append(p)
                continue
            _, trunc = prepare(items[p][1])
            out[p] = {"model": o.get("model", model), "attempts": attempt, "max_tokens": max_tokens * attempt,
                      "text_truncated": trunc, "raw": o.get("text"), "error": o.get("error"), "answers": d,
                      "decision": decide(d, items[p][1]) if d else None}
        todo = nxt
    return out


QUOTE_TO_ANSWER = {"construction_quote": "construction_described", "validation_quote": "validation_described",
                   "pooled_quote": "pooled_before_validation", "construction_pooling_quote": "pooled_in_construction",
                   "target_quote": "uses_prediction_target", "link_quote": "link_to_features",
                   "within_folds_quote": "within_folds_stated", "leakage_quote": "addresses_leakage",
                   "network_quote": "mentions_network_construction", "site_quote": "network_construction_as_leakage_site",
                   "threshold_quote": "mentions_thresholding"}


def repair_quotes(out, items, decide, llm, model, max_concurrency=8):
    """For every 'yes' answer whose quotation is not found verbatim, ask once for the exact sentence.
    The repaired quotation is used only if it verifies; the original is kept under 'quote_repairs'."""
    reqs, keys = [], []
    for p, v in out.items():
        a = v.get("answers") or {}
        bad = [q for q, ans in QUOTE_TO_ANSWER.items() if q in a and str(a.get(ans, "")).lower() == "yes"
               and not check_quote(a.get(q), items[p][1])]
        if not bad:
            continue
        body, _ = prepare(items[p][1])
        ask = "\n".join(f'"{q}": previously given as: "{a.get(q)}"' for q in bad)
        reqs.append({"prompt": (f"ARTICLE TEXT:\n{body}\n\nThe following quotations were not found word for word in the "
                                f"article. For each, copy the exact sentence(s) from the article text that support it, "
                                f"character for character, or reply \"none\" if no sentence supports it.\n{ask}\n\n"
                                f"Reply as JSON with the same keys."),
                     "system": SYSTEM, "model": model, "max_tokens": 3000})
        keys.append((p, bad))
    res = []
    for i in range(0, len(reqs), 100):
        res += llm(reqs[i:i + 100], max_concurrency=max_concurrency)
    for (p, bad), o in zip(keys, res):
        d = parse(o.get("text")) or {}
        v = out[p]; v["quote_repairs"] = {}
        for q in bad:
            new = d.get(q)
            v["quote_repairs"][q] = {"original": v["answers"].get(q), "repaired": new,
                                     "verified": bool(new) and str(new).lower() != "none" and check_quote(new, items[p][1])}
            if v["quote_repairs"][q]["verified"]:
                v["answers"][q] = new
        v["decision"] = decide(v["answers"], items[p][1])
    return out
