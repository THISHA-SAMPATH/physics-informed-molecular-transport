"""Reproducible literature search (PubMed, Europe PMC incl. preprints, arXiv). Saves every hit with the query that found it.

    .\\.venv\\Scripts\\python.exe examples\\literature_search.py --out results\\literature_search_2026-12-23
"""
import argparse
import csv
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

SPT = '("single-particle tracking" OR "single particle tracking" OR "single-molecule tracking" OR "single molecule tracking" OR "particle trajectories" OR "single particle trajectories" OR "particle tracking")'
QUERIES = {
    "B1_estimation": f'{SPT} AND (diffusion OR diffusive OR Brownian) AND (likelihood OR Bayesian OR estimator OR estimators OR "Fisher information" OR "Cramer-Rao")',
    "B2_uncertainty": f'{SPT} AND (diffusion OR diffusive OR Brownian) AND (uncertainty OR uncertainties OR "confidence interval" OR "confidence intervals" OR "credible interval" OR "credible intervals" OR bootstrap OR identifiability OR identifiable)',
    "B3_confined": f'{SPT} AND ("Ornstein-Uhlenbeck" OR "confined diffusion" OR "confined motion" OR "harmonic potential" OR confinement) AND (likelihood OR Bayesian OR estimation OR noise OR error)',
}
ARXIV = {
    "A1": '(abs:"particle tracking" OR abs:"molecule tracking" OR abs:"particle trajectories") AND (abs:diffusion OR abs:Brownian) AND (abs:likelihood OR abs:Bayesian OR abs:estimator)',
    "A2": '(abs:"particle tracking" OR abs:"molecule tracking" OR abs:"particle trajectories") AND (abs:diffusion OR abs:Brownian) AND (abs:uncertainty OR abs:confidence OR abs:credible OR abs:identifiability)',
    "A3": 'abs:"Ornstein-Uhlenbeck" AND abs:noise AND (abs:"parameter estimation" OR abs:identifiability OR abs:"confidence interval" OR abs:"confidence intervals")',
}
# Papers already known to be relevant. A search that misses them is not good enough.
KNOWN = {"Berglund 2010": "statisticsofcamerabasedsingleparticletracking", "Michalet & Berglund 2012": "optimaldiffusioncoefficientestimationinsingleparticletracking",
         "Vestergaard 2014": "optimalestimationofdiffusioncoefficientsfromsingleparticletrajectories", "Calderon 2013": "correctingforbiasofmolecularconfinementparameters",
         "Bullerjahn & Hummer 2021": "maximumlikelihoodestimatesofdiffusioncoefficients", "Hoze & Holcman 2015": "recoveringastochasticprocessfromsuperresolutionnoisyensembles",
         "Anchored BM 2026": "anchoredbrownianmotionandbayesianmethods"}
TERMS = {"interval": r"confidence interval|credible interval|confidence region|error bars?\b|confidence limit", "coverage": r"\bcoverage|calibrat",
         "identif": r"identifiab|profile likelihood|likelihood ratio", "reml": r"restricted (maximum )?likelihood|\bREML\b", "bayes": r"bayes|posterior",
         "short": r"short (single[- ])?(particle )?(trajector|track)|small[- ]sample|finite[- ]length|limited data", "noise": r"locali[sz]ation (error|noise|uncertaint|precision)|measurement noise|motion blur"}


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "literature-search-script/1.0"}), timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(4 * (i + 1))


def pubmed(q):
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    s = json.loads(get(base + "esearch.fcgi?" + urllib.parse.urlencode({"db": "pubmed", "term": re.sub(r'"[^"]+"|\b(?!AND\b|OR\b)[A-Za-z]+\b', lambda m: m.group(0) + "[tiab]", q), "retmax": 1500, "retmode": "json"})))["esearchresult"]
    time.sleep(0.5)
    if not s["idlist"]:
        return int(s["count"]), []
    arts, ids = [], s["idlist"]
    for i in range(0, len(ids), 200):
        x = ET.fromstring(get(base + "efetch.fcgi?" + urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids[i:i + 200]), "retmode": "xml"})))
        arts += list(x.iter("PubmedArticle"))
        time.sleep(0.5)
    out = []
    for a in arts:
        title = a.find(".//ArticleTitle")
        out.append({"title": "".join(title.itertext()), "year": (a.findtext(".//PubDate/Year") or a.findtext(".//PubDate/MedlineDate") or "")[:4],
                    "doi": next((i.text for i in a.findall("./PubmedData/ArticleIdList/ArticleId") if i.get("IdType") == "doi"), ""),
                    "authors": "; ".join((u.findtext("LastName") or "") for u in a.findall(".//Author")[:4]),
                    "abstract": " ".join("".join(t.itertext()) for t in a.findall(".//AbstractText"))})
    return int(s["count"]), out


def europepmc(q):
    # title and abstract only: full-text matching returns thousands of papers that merely mention the terms
    parts = re.sub(r'"[^"]+"|\b(?!AND\b|OR\b)[A-Za-z]+\b', lambda m: f"TITLE_ABS:{m.group(0)}", q)
    r = json.loads(get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        {"query": parts, "format": "json", "resultType": "core", "pageSize": 1000})))
    return r["hitCount"], [{"title": h.get("title", ""), "year": h.get("pubYear", ""), "doi": h.get("doi", ""), "authors": h.get("authorString", "")[:120],
                            "abstract": h.get("abstractText", "")} for h in r["resultList"]["result"]]


def arxiv(q):
    x = ET.fromstring(get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "max_results": 400})))
    time.sleep(3.5)
    n = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/", "x": "http://arxiv.org/schemas/atom"}
    return int(x.findtext("o:totalResults", namespaces=n)), [
        {"title": " ".join(e.findtext("a:title", namespaces=n).split()), "year": e.findtext("a:published", namespaces=n)[:4],
         "doi": e.findtext("x:doi", default="", namespaces=n) or e.findtext("a:id", namespaces=n),
         "authors": "; ".join(u.findtext("a:name", namespaces=n) for u in e.findall("a:author", n)[:4]),
         "abstract": " ".join(e.findtext("a:summary", namespaces=n).split())} for e in x.findall("a:entry", n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    if (out / "hits.csv").exists():
        raise SystemExit("this search already has results; use a new folder")
    out.mkdir(parents=True, exist_ok=True)
    log, hits = [], {}
    jobs = [("pubmed", k, q, pubmed) for k, q in QUERIES.items()] + [("europepmc", k, q, europepmc) for k, q in QUERIES.items()] + \
           [("arxiv", k, q, arxiv) for k, q in ARXIV.items()]
    for db, k, q, f in jobs:
        try:
            total, rows = f(q)
            log.append({"database": db, "id": k, "query": q, "total": total, "retrieved": len(rows), "error": ""})
        except Exception as e:
            rows = []
            log.append({"database": db, "id": k, "query": q, "total": "", "retrieved": 0, "error": repr(e)[:150]})
        print(db, k, log[-1]["total"], log[-1]["retrieved"], log[-1]["error"], flush=True)
        for r in rows:
            key = re.sub(r"[^a-z0-9]", "", r["title"].lower())[:90]
            h = hits.setdefault(key, {**r, "found_by": []})
            h["found_by"].append(f"{db}:{k}")
            if len(r["abstract"] or "") > len(h["abstract"] or ""):
                h["abstract"] = r["abstract"]
    for h in hits.values():
        text = f"{h['title']} {h['abstract']}"
        h["terms"] = " ".join(k for k, r in TERMS.items() if re.search(r, text, re.I))
    for name, rows in (("queries", log), ("hits", [{**h, "found_by": " ".join(h["found_by"])} for h in hits.values()])):
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(len(hits), "unique records")
    for name, k in KNOWN.items():
        print("known paper", name, "FOUND" if any(h.startswith(k[:60]) or k[:60] in h for h in hits) else "MISSED")


if __name__ == "__main__":
    main()
