"""Stage 5 of the literature review: independent verification of the full-text assessment.

Every study identified by stage 4 (pooled network construction, unclear, or no reply), and a random sample of the
others, is assessed again by independent readings. Each reading sees the full article, the criteria and the first
reading's claim, and is instructed to test the claim against the article. A reading counts only if its quotations
are found verbatim in the article (check_quote from 04_adjudicate.py). Three readings are made; while no answer
holds at least two thirds of the valid readings and leads the next by at least three, two more are added, up to
eleven valid readings (converged(), extend_until_converged()). Studies that do not converge are reported as
unresolved. Every reading is saved with its rationale.
"""
import json
import re
from collections import Counter

CRITERIA = """CRITERIA (apply exactly):
A study COUNTS if (1) it evaluates prediction of a participant-level label or score by cross-validation or on
held-out data, and (2) at least one NETWORK-CONSTRUCTION step used data from more than one participant of this
study - including participants later used for testing - and was performed before or outside that evaluation.
Network construction means a step that determines the network from which the predictive features are then
computed: the nodes (e.g. group ICA or a parcellation derived from this sample), the connections retained, a
mask/template/consensus network applied to each participant's network, or a threshold or sparsity level.
It does NOT count if: the step only selects which already-computed connectivity values or measures enter the
classifier by a statistical test or ranking (feature selection); the step is stated to be done within training
folds; thresholds are set separately for each participant; a fixed threshold was chosen in advance; or the
template/atlas comes from an external dataset.
CATEGORY (only if it counts): A = the pooled step uses the variable being predicted (e.g. a patient-control
contrast, group-specific templates, a threshold chosen by classification performance) AND the article states that
the resulting networks supply the predictive features; B = the step does not use the predicted variable, and the
link to the features is stated; C = the link to the predictive features is not established by the text."""

VERIFY_SYSTEM = ("You are an independent verifier in a systematic literature review, checking another reader's "
                 "assessment of a published study's Methods. Your job is to find out whether the claim is correct, "
                 "and in particular to look for evidence that refutes it. Base every judgement only on the article "
                 "text. Every quotation must be copied exactly, character for character, from the article. Reply with "
                 "a single JSON object and nothing else.")


def first_reading_summary(rec):
    d = rec.get("decision") or {}
    a = rec.get("answers") or {}
    if not d:
        return "The first reader produced no assessment of this study."
    if d.get("construction"):
        return (f"The first reader judged that the study COUNTS, category {d.get('category')}, step type "
                f"{d.get('step_type')}. Quoted pooled step: \"{a.get('construction_pooling_quote', '')}\"")
    if d.get("unclear"):
        return ("The first reader could not decide whether a pooled network-construction step exists. "
                f"Quoted passage: \"{a.get('construction_pooling_quote') or a.get('pooled_quote', '')}\"")
    return "The first reader judged that the study does NOT count (no pooled network-construction step found)."


def prompt(title, body, first):
    return (f"TITLE: {title}\n\nARTICLE TEXT:\n{body}\n\n{CRITERIA}\n\nFIRST READING: {first}\n\n"
            "Decide independently whether the study counts under the criteria. Check specifically: is the step "
            "really part of network construction rather than feature selection; is it stated anywhere to be done "
            "within training folds or per participant; does the template come from external data; is prediction "
            "evaluated by cross-validation or held-out data.\n\n"
            "Reply as JSON with keys: verdict (\"counts\" or \"does_not_count\"), pooled_step_quote, "
            "evaluation_quote, uses_predicted_variable (yes/no), target_quote, link_stated (yes/no), link_quote, "
            "refuting_quote (a passage that argues against counting, or \"\"), step_type (edge_or_threshold_selection | "
            "mask_template_or_consensus | node_definition | other | none), rationale (at most 60 words).")


def parse(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def decide(d, text, check_quote):
    """Verdict counts only with verbatim quotes; category from the same rule as stage 4."""
    if not d:
        return None
    ok = {k: check_quote(d.get(k), text) for k in ("pooled_step_quote", "evaluation_quote", "target_quote", "link_quote")}
    counts = str(d.get("verdict", "")).lower() == "counts" and ok["pooled_step_quote"] and ok["evaluation_quote"]
    cat = None
    if counts:
        link = str(d.get("link_stated", "")).lower() == "yes" and ok["link_quote"]
        target = str(d.get("uses_predicted_variable", "")).lower() == "yes" and ok["target_quote"]
        cat = ("A" if target else "B") if link else "C"
    return {"counts": bool(counts), "category": cat, "step_type": d.get("step_type") if counts else None, "quotes_verbatim": ok}


def label(dec):
    return "fail" if dec is None else (dec["category"] if dec["counts"] else "no")


def combine(readings):
    """Majority over the three readings; unanimous -> final, else needs adjudication."""
    labs = [label(r["decision"]) for r in readings]
    valid = [l for l in labs if l != "fail"]
    if len(valid) == 3 and len(set(valid)) == 1:
        return {"labels": labs, "consensus": valid[0], "unanimous": True}
    top = Counter(valid).most_common(1)
    return {"labels": labs, "consensus": top[0][0] if top and top[0][1] >= 2 else None, "unanimous": False}


FINAL_SYSTEM = ("You are the final adjudicator in a systematic literature review. Three independent readers "
                "disagreed about a study. Read the article and their rationales, apply the criteria exactly, and "
                "decide. Every quotation must be copied exactly from the article. Reply with a single JSON object.")


def final_prompt(title, body, readings):
    rs = "\n".join(f"Reader {i + 1}: verdict {r['answers'].get('verdict') if r.get('answers') else 'none'}; "
                   f"rationale: {(r.get('answers') or {}).get('rationale', '')}" for i, r in enumerate(readings))
    return (f"TITLE: {title}\n\nARTICLE TEXT:\n{body}\n\n{CRITERIA}\n\nTHE THREE READINGS:\n{rs}\n\n"
            "Reply as JSON with the same keys as the readers: verdict, pooled_step_quote, evaluation_quote, "
            "uses_predicted_variable, target_quote, link_stated, link_quote, refuting_quote, step_type, rationale.")


def run(items, first, llm, model, prepare, check_quote, n=3, max_tokens=5000, max_concurrency=8):
    """items: {pmid: [title, text]}; first: {pmid: stage-4 record}. Returns {pmid: {readings, combined}}."""
    out = {p: {"readings": []} for p in items}
    for k in range(n):
        todo = list(items)
        for attempt in (1, 2):
            reqs = [{"prompt": prompt(items[p][0], prepare(items[p][1])[0], first_reading_summary(first.get(p, {}))),
                     "system": VERIFY_SYSTEM, "model": model, "max_tokens": max_tokens * attempt} for p in todo]
            res = []
            for i in range(0, len(reqs), 100):
                res += llm(reqs[i:i + 100], max_concurrency=max_concurrency)
            nxt = []
            for p, o in zip(todo, res):
                d = parse(o.get("text"))
                if d is None and attempt == 1:
                    nxt.append(p)
                    continue
                out[p]["readings"].append({"run": k + 1, "model": o.get("model", model), "raw": o.get("text"),
                                           "error": o.get("error"), "answers": d,
                                           "decision": decide(d, items[p][1], check_quote)})
            todo = nxt
            if not todo:
                break
    for p in out:
        out[p]["combined"] = combine(out[p]["readings"])
    return out


def adjudicate(out, items, llm, model, prepare, check_quote, max_tokens=8000, max_concurrency=6):
    todo = [p for p, v in out.items() if not v["combined"]["unanimous"]]
    reqs = [{"prompt": final_prompt(items[p][0], prepare(items[p][1])[0], out[p]["readings"]), "system": FINAL_SYSTEM,
             "model": model, "max_tokens": max_tokens} for p in todo]
    res = []
    for i in range(0, len(reqs), 100):
        res += llm(reqs[i:i + 100], max_concurrency=max_concurrency)
    for p, o in zip(todo, res):
        d = parse(o.get("text"))
        dec = decide(d, items[p][1], check_quote)
        out[p]["final"] = {"model": o.get("model", model), "raw": o.get("text"), "answers": d, "decision": dec}
        out[p]["combined"]["final_label"] = label(dec)
    for p, v in out.items():
        if v["combined"]["unanimous"]:
            v["combined"]["final_label"] = v["combined"]["consensus"]
    return out


CIRC_CRITERIA = """QUESTION: Does this article identify the CONSTRUCTION of brain networks - thresholding, binarising,
masking, templates, consensus networks or edge selection that define the network, using information pooled
across participants or groups - as a source of data leakage or circularity? It does NOT count if the article
discusses only feature selection of already-computed connectivity values, leakage from repeated participants,
site or family structure, covariate regression, hyperparameter tuning, or circularity unrelated to how the
network is built."""


def circ_prompt(title, body, first):
    return (f"TITLE: {title}\n\nARTICLE TEXT:\n{body}\n\n{CIRC_CRITERIA}\n\nFIRST READING: {first}\n\n"
            "Decide independently. Reply as JSON with keys: verdict (\"identifies\" or \"does_not_identify\"), "
            "site_quote (the passage naming network construction as a leakage source, or \"\"), refuting_quote, "
            "what_it_addresses (at most 20 words), rationale (at most 60 words).")


def circ_decide(d, text, check_quote):
    if not d:
        return None
    return {"identifies": str(d.get("verdict", "")).lower() == "identifies" and check_quote(d.get("site_quote"), text)}


def run_circ(items, first_summaries, llm, model, prepare, check_quote, n=3, max_tokens=4000, max_concurrency=8):
    out = {p: {"readings": []} for p in items}
    for k in range(n):
        reqs = [{"prompt": circ_prompt(items[p][0], prepare(items[p][1])[0], first_summaries[p]), "system": VERIFY_SYSTEM,
                 "model": model, "max_tokens": max_tokens} for p in items]
        res = llm(reqs, max_concurrency=max_concurrency)
        for p, o in zip(items, res):
            d = parse(o.get("text"))
            out[p]["readings"].append({"run": k + 1, "model": o.get("model", model), "raw": o.get("text"), "answers": d,
                                       "decision": circ_decide(d, items[p][1], check_quote)})
    for p, v in out.items():
        labs = ["fail" if r["decision"] is None else ("yes" if r["decision"]["identifies"] else "no") for r in v["readings"]]
        valid = [l for l in labs if l != "fail"]
        top = Counter(valid).most_common(1)
        v["combined"] = {"labels": labs, "final_label": top[0][0] if top and top[0][1] >= 2 else None,
                         "unanimous": len(valid) == 3 and len(set(valid)) == 1}
    return out


def converged(labels):
    """Stopping rule: the leading answer holds >= 2/3 of valid readings and leads the runner-up by >= 3."""
    valid = [l for l in labels if l != "fail"]
    if len(valid) < 3:
        return None
    c = Counter(valid).most_common()
    lead = c[0][1] - (c[1][1] if len(c) > 1 else 0)
    return c[0][0] if (c[0][1] * 3 >= 2 * len(valid) and lead >= 3) else None


def extend_until_converged(out, items, first, llm, model, prepare, check_quote, step=2, cap=11, max_tokens=5000,
                           max_concurrency=8, circ=False, max_attempts=None):
    """Add independent memoryless readings, `step` at a time, to every study whose readings have not converged,
    until converged() returns an answer or the study has `cap` readings (then 'unresolved')."""
    lab = (lambda r: "fail" if r["decision"] is None else ("yes" if r["decision"]["identifies"] else "no")) if circ \
        else (lambda r: label(r["decision"]))
    mk = (lambda p: circ_prompt(items[p][0], prepare(items[p][1])[0], first[p])) if circ \
        else (lambda p: prompt(items[p][0], prepare(items[p][1])[0], first_reading_summary(first.get(p, {}))))
    dec = (lambda d, t: circ_decide(d, t, check_quote)) if circ else (lambda d, t: decide(d, t, check_quote))
    rounds = 0
    while True:
        # cap counts VALID readings only; failed calls (empty or unparsable replies) are retried up to max_attempts in total
        max_attempts = max_attempts or 2 * cap
        nvalid = lambda v: sum(lab(r) != "fail" for r in v["readings"])
        todo = [p for p, v in out.items() if converged([lab(r) for r in v["readings"]]) is None
                and nvalid(v) < cap and len(v["readings"]) < max_attempts]
        if not todo:
            break
        rounds += 1
        for _ in range(step):
            todo_k = [p for p in todo if nvalid(out[p]) < cap and len(out[p]["readings"]) < max_attempts]
            reqs = [{"prompt": mk(p), "system": VERIFY_SYSTEM, "model": model, "max_tokens": max_tokens} for p in todo_k]
            res = []
            for i in range(0, len(reqs), 100):
                res += llm(reqs[i:i + 100], max_concurrency=max_concurrency)
            for p, o in zip(todo_k, res):
                d = parse(o.get("text"))
                out[p]["readings"].append({"run": len(out[p]["readings"]) + 1, "model": o.get("model", model), "raw": o.get("text"),
                                           "error": o.get("error"), "answers": d, "decision": dec(d, items[p][1])})
    for p, v in out.items():
        labs = [lab(r) for r in v["readings"]]
        c = converged(labs)
        v["convergence"] = {"labels": labs, "n_readings": len(labs), "answer": c if c is not None else "unresolved"}
    return out, rounds
