#!/usr/bin/env python
"""Stage 3 of the literature review: full-text retrieval for every record that passed screening.

Sources, in order: PubMed Central XML; Europe PMC XML; an open-access PDF located through Unpaywall.
A retrieval counts only if the text contains an article body (Methods-length text), not just front matter.
Articles that cannot be retrieved are listed in missing_fulltext.csv for manual download through a library;
uploaded PDFs placed in uploads/<PMID>.pdf are converted by --ingest-uploads.

Usage: python 03_retrieve.py --screen eligible_pmids.json --records search_predictive.json --out fulltext/ [--email ADDRESS]
       python 03_retrieve.py --ingest-uploads uploads/ --out fulltext/
"""
import argparse
import csv
import html
import io
import json
import os
import re
import time

import requests

EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
INLINE = (r"</?(?:italic|bold|sub|sup|sc|underline|monospace|inline-formula|mml:[\w]+|named-content|styled-content|"
          r"xref|ext-link|uri)\b[^>]*>")


def xml_text(xml):
    body = re.search(r"<body\b.*?</body>", xml, re.S)
    if not body:
        return ""
    x = body.group(0)
    x = re.sub(r"<(table-wrap|fig)(?=[\s>]).*?</\1>", " ", x, flags=re.S)
    x = re.sub(r"<mml:annotation\b.*?</mml:annotation>", "", x, flags=re.S)
    x = re.sub(INLINE, "", x)
    x = re.sub(r"</(p|title|sec)>", "\n", x)
    t = re.sub(r"<[^>]+>", " ", x)
    return re.sub(r"[ \t]+", " ", html.unescape(t)).strip()


def get(url, params=None, tries=3, **kw):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90, **kw)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 404, 410):
                return None
        except requests.RequestException:
            pass
        time.sleep(1.5 * (k + 1))
    return None


def from_pmc(pmcid):
    r = get(f"{EU}/efetch.fcgi", {"db": "pmc", "retmode": "xml", "id": pmcid.replace("PMC", "")})
    return xml_text(r.text) if r else ""


def from_europepmc(pmcid):
    r = get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML")
    return xml_text(r.text) if r else ""


def pdf_to_text(data):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(io.BytesIO(data))
    return "\n".join(pdf[i].get_textpage().get_text_range() for i in range(len(pdf)))


def from_unpaywall(doi, email):
    if not (doi and email):
        return "", None
    r = get(f"https://api.unpaywall.org/v2/{doi}", {"email": email})
    if not r:
        return "", None
    locs = [l for l in (r.json().get("oa_locations") or []) if l.get("url_for_pdf")]
    for loc in locs:
        p = get(loc["url_for_pdf"])
        if p and p.content[:4] == b"%PDF":
            try:
                return pdf_to_text(p.content), loc["url_for_pdf"]
            except Exception:
                continue
    return "", None


def usable(t):
    return len(t) > 8000 and re.search(r"\b(method|materials|participants|subjects|data acquisition)", t, re.I) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen")
    ap.add_argument("--records")
    ap.add_argument("--out", default="fulltext")
    ap.add_argument("--email", default=os.environ.get("CONTACT_EMAIL"))
    ap.add_argument("--ingest-uploads")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "retrieval_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}
    if a.ingest_uploads:
        for f in sorted(os.listdir(a.ingest_uploads)):
            m = re.match(r"(\d+)\.pdf$", f)
            if not m:
                continue
            t = pdf_to_text(open(os.path.join(a.ingest_uploads, f), "rb").read())
            open(os.path.join(a.out, f"{m.group(1)}.txt"), "w").write(t)
            log[m.group(1)] = {"source": "library_upload", "chars": len(t), "usable": usable(t)}
        json.dump(log, open(log_path, "w"), indent=1)
        print("ingested", sum(v["source"] == "library_upload" for v in log.values()))
        return
    pmids = json.load(open(a.screen))
    recs = json.load(open(a.records))["records"]
    for n, p in enumerate(pmids, 1):
        if p in log and log[p]["usable"]:
            continue
        r = recs[p]
        t, src = "", None
        if r.get("pmcid"):
            t = from_pmc(r["pmcid"]); src = "pmc"; time.sleep(0.35)
            if not usable(t):
                t = from_europepmc(r["pmcid"]); src = "europepmc"
        if not usable(t):
            t, url = from_unpaywall(r.get("doi"), a.email); src = f"unpaywall:{url}" if url else None
        ok = usable(t)
        if ok:
            open(os.path.join(a.out, f"{p}.txt"), "w").write(t)
        log[p] = {"source": src if ok else None, "chars": len(t), "usable": ok}
        if n % 50 == 0:
            json.dump(log, open(log_path, "w"), indent=1)
            print(n, "done |", sum(v["usable"] for v in log.values()), "usable", flush=True)
    json.dump(log, open(log_path, "w"), indent=1)
    miss = [p for p in pmids if not log[p]["usable"]]
    with open(os.path.join(a.out, "missing_fulltext.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["PMID", "DOI", "Year", "Journal", "Title", "Save uploaded PDF as"])
        for p in miss:
            r = recs[p]
            w.writerow([p, r.get("doi") or "", r.get("year"), r.get("journal"), r.get("title"), f"{p}.pdf"])
    print(f"eligible {len(pmids)} | retrieved {len(pmids) - len(miss)} | missing {len(miss)}")


if __name__ == "__main__":
    main()
