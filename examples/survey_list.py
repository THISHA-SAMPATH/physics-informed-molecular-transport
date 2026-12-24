"""Paper list and scoring page of the survey, docs/paper_survey/specification.md.

python examples/survey_list.py list      search Europe PMC once, put the papers in random order, lock the list
python examples/survey_list.py practice  write the scoring page for the 12 practice papers
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import urllib.parse
import urllib.request

OUT = Path(__file__).resolve().parents[1] / "docs/paper_survey"
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=1000&query="
QUERY = ('TITLE_ABS:("single particle tracking" OR "single-particle tracking" OR "single molecule tracking" OR "single-molecule tracking") '
         "AND TITLE_ABS:(cell OR cells OR cellular OR bacteria OR bacterial OR neuron OR neurons OR yeast) "
         'AND OPEN_ACCESS:y AND IN_EPMC:y AND PUB_TYPE:"research-article" AND FIRST_PDATE:[2022-01-01 TO 2026-12-01]')
PRACTICE = "PMC12963976 PMC11984983 PMC12727127 PMC12595501 PMC12939413 PMC13746270 PMC10198881 PMC12260545 PMC11109639 PMC12684252 PMC12327448 PMC11647921".split()
SEED = 99990018
FIELDS = ("order", "pmcid", "doi", "year", "journal", "last_author", "title")


def search(query: str) -> list[dict]:
    with urllib.request.urlopen(urllib.request.Request(API + urllib.parse.quote(query), headers={"User-Agent": "python-urllib"}), timeout=120) as r:
        d = json.load(r)
    x = d["resultList"]["result"]
    if len(x) != d["hitCount"]:
        raise SystemExit(f"incomplete answer: {len(x)} of {d['hitCount']}")
    return x


def row(x: dict) -> dict:
    a = (x.get("authorList") or {}).get("author") or [{}]
    return {"pmcid": x["pmcid"], "doi": x.get("doi", ""), "year": x["pubYear"], "journal": x["journalInfo"]["journal"]["title"], "last_author": a[-1].get("fullName") or a[-1].get("collectiveName", ""), "title": x["title"]}


def make_list() -> None:
    path, lock = OUT / "papers.csv", OUT / "list_lock.json"
    if path.exists() or lock.exists():
        raise SystemExit("the list is locked already")
    found = sorted((row(x) for x in search(QUERY)), key=lambda r: r["pmcid"])
    rows = [r for r in found if r["pmcid"] not in PRACTICE]
    if len({r["pmcid"] for r in rows}) != len(rows):
        raise SystemExit("a paper appears twice")
    random.Random(SEED).shuffle(rows)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows({"order": i, **r} for i, r in enumerate(rows, 1))
    info = {"searched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "query": QUERY, "found": len(found), "practice_removed": len(found) - len(rows), "papers": len(rows), "seed": SEED,
            "sha256_lf": hashlib.sha256(path.read_bytes()).hexdigest()}
    lock.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(info, indent=2))


def page(papers: list[dict], name: str) -> str:
    data = json.dumps({"name": name, "papers": papers}, ensure_ascii=False).replace("<", "\\u003c")
    return (Path(__file__).with_name("survey_page.html")).read_text(encoding="utf-8").replace("__DATA__", data)


def practice() -> None:
    found = {r["pmcid"]: r for r in map(row, search("PMCID:(" + " OR ".join(PRACTICE) + ")"))}
    rows = [{"order": i, **found[k]} for i, k in enumerate(PRACTICE, 1)]
    (OUT / "score_practice.html").write_text(page(rows, "practice"), encoding="utf-8", newline="\n")
    print(len(rows), "practice papers")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("list", "practice"))
    {"list": make_list, "practice": practice}[p.parse_args().step]()
