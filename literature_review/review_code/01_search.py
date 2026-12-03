#!/usr/bin/env python
"""Stage 1 of the literature review: PubMed search, uncapped and without an open-access filter.

Runs each query in the chosen set, retrieves every matching record (no cap), and saves title, abstract,
journal, year, publication types, DOI and PMCID for each unique PMID, with the queries that returned it.

Usage: python 01_search.py --set predictive --out search_predictive.json
       python 01_search.py --set circularity --queries circularity_queries.json --out search_circularity.json
"""
import argparse
import datetime
import json
import re
import time
import xml.etree.ElementTree as ET

import requests

EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

PREDICTIVE = {
    "graph_clf": '((graph theory[Title/Abstract] OR "graph theoretical"[Title/Abstract] OR "network measures"[Title/Abstract] '
                 'OR centrality[Title/Abstract]) AND (classification[Title/Abstract] OR classifier[Title/Abstract] OR '
                 '"machine learning"[Title/Abstract] OR prediction[Title/Abstract]) AND (fMRI[Title/Abstract] OR '
                 '"functional connectivity"[Title/Abstract] OR "resting-state"[Title/Abstract]))',
    "conn_clf": '("functional connectivity"[Title/Abstract] AND ("support vector"[Title/Abstract] OR "random forest"[Title/Abstract] '
                'OR "machine learning"[Title/Abstract]) AND (diagnosis[Title/Abstract] OR classification[Title/Abstract]) AND '
                '(threshold[Title/Abstract] OR sparsity[Title/Abstract] OR binariz*[Title/Abstract]))',
    "ec_clf": '(("effective connectivity"[Title/Abstract] OR "Granger causality"[Title/Abstract] OR "directed connectivity"'
              '[Title/Abstract]) AND (classification[Title/Abstract] OR "machine learning"[Title/Abstract] OR prediction[Title/Abstract]))',
}


def get(url, params, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"request failed: {url}")


def esearch_all(term):
    r = get(f"{EU}/esearch.fcgi", {"db": "pubmed", "term": term, "retmode": "json", "retmax": 100000}).json()
    time.sleep(0.35)
    return r["esearchresult"]["idlist"], int(r["esearchresult"]["count"])


def text_of(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def efetch_records(pmids):
    out = {}
    for i in range(0, len(pmids), 200):
        chunk = pmids[i:i + 200]
        x = get(f"{EU}/efetch.fcgi", {"db": "pubmed", "id": ",".join(chunk), "retmode": "xml"}).text
        time.sleep(0.35)
        root = ET.fromstring(x)
        for art in root.findall(".//PubmedArticle"):
            pmid = art.findtext(".//MedlineCitation/PMID")
            a = art.find(".//Article")
            abst = " ".join(((t.get("Label") + ": ") if t.get("Label") else "") + text_of(t)
                            for t in a.findall(".//Abstract/AbstractText"))
            ids = {e.get("IdType"): (e.text or "").strip() for e in art.findall(".//PubmedData/ArticleIdList/ArticleId")}
            year = art.findtext(".//JournalIssue/PubDate/Year") or (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4]
            out[pmid] = {"pmid": pmid, "title": text_of(a.find("ArticleTitle")), "abstract": abst,
                         "journal": a.findtext("Journal/Title") or "", "year": year,
                         "pub_types": [text_of(p) for p in a.findall(".//PublicationTypeList/PublicationType")],
                         "doi": ids.get("doi"), "pmcid": ids.get("pmc")}
        for bk in root.findall(".//PubmedBookArticle"):
            doc = bk.find(".//BookDocument")
            pmid = doc.findtext("PMID")
            title = text_of(doc.find("ArticleTitle")) or text_of(doc.find(".//BookTitle"))
            book = text_of(doc.find(".//Book/BookTitle"))
            abst = " ".join(((t.get("Label") + ": ") if t.get("Label") else "") + text_of(t)
                            for t in doc.findall(".//Abstract/AbstractText"))
            ids = {e.get("IdType"): (e.text or "").strip() for e in bk.findall(".//PubmedBookData/ArticleIdList/ArticleId")}
            ids.update({e.get("IdType"): (e.text or "").strip() for e in doc.findall("ArticleIdList/ArticleId")})
            year = doc.findtext(".//Book/PubDate/Year") or ""
            out[pmid] = {"pmid": pmid, "title": title, "abstract": abst, "journal": "Book: " + book, "year": year,
                         "pub_types": [text_of(p) for p in doc.findall(".//PublicationType")] or ["Book Chapter"],
                         "doi": ids.get("doi"), "pmcid": ids.get("pmc")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["predictive", "circularity"], required=True)
    ap.add_argument("--queries", default="circularity_queries.json", help="query file for --set circularity")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Q = PREDICTIVE if a.set == "predictive" else json.load(open(a.queries))
    hits, counts = {}, {}
    for name, term in Q.items():
        idl, n = esearch_all(term)
        assert len(idl) == n, (name, len(idl), n)
        counts[name] = n
        for p in idl:
            hits.setdefault(p, []).append(name)
    recs = efetch_records(sorted(hits))
    for p, r in recs.items():
        r["queries"] = hits[p]
    missing = sorted(set(hits) - set(recs))
    json.dump({"date": datetime.date.today().isoformat(), "queries": Q, "counts": counts,
               "unique_records": len(hits), "records_missing_metadata": missing, "records": recs},
              open(a.out, "w"), indent=1)
    print(f"{a.set}: per query {counts} | unique {len(hits)} | metadata {len(recs)} | missing {len(missing)}")


if __name__ == "__main__":
    main()
