"""Check the survey answers of one reader against the frozen list and calculate the shares.

python examples/survey_result.py docs/paper_survey/reader2.csv [figure.png]
"""
import csv, hashlib, math, sys
from collections import Counter
from pathlib import Path

HERE = Path("docs/paper_survey")
WHY = {"review", "method or simulation only", "not in living cells", "no comparison of motion between groups",
       "groups are within the same cells", "tracks whole cells or animals", "text not available", "other",
       "group already scored", "supplied our own data"}


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


def draw(c, n, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"A": "Tracks or molecules", "B": "Cells or movies", "C": "Repeats of the experiment",
             "D": "Model that keeps the groups", "E": "Not clear from the main text"}
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    for i, (k, name) in enumerate(names.items()):
        lo, hi = wilson(c[k], n)
        ax.barh(i, 100 * c[k] / n, height=.55, color="#2a78d6" if k == "A" else "#b9b8b2")
        ax.plot([100 * lo, 100 * hi], [i, i], color="#0b0b0b", lw=1.2)
        ax.text(100 * hi + 1, i, f"{c[k]} of {n}", va="center", color="#0b0b0b", fontsize=9)
    ax.set_yticks(range(5), names.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 60)
    ax.set_xlabel("Share of papers (%), line = 95% interval")
    ax.set_title("What was counted in the first tested comparison of motion", loc="left", fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(.01, .01, "Preliminary, scored by one AI reader, not checked by a person", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(out)


def main(path, figure=None):
    papers = {r["pmcid"]: r for r in csv.DictReader(open(HERE / "papers.csv", encoding="utf-8"))}
    order = sorted(papers, key=lambda p: int(papers[p]["order"]))
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert [r["pmcid"] for r in rows] == order[:len(rows)], "papers are missing or out of order"
    for r in rows:
        assert (r["use"] == "yes" and r["cat"] in set("ABCDEN") and not r["why"]) or \
               (r["use"] == "no" and r["why"] in WHY and not r["cat"]), r
    used = [r for r in rows if r["use"] == "yes"]
    c = Counter(r["cat"] for r in used)
    n = sum(c[x] for x in "ABCDE")
    assert n <= 60 and (n < 60 or rows[-1]["cat"] in set("ABCDE")), "screening must stop at the 60th paper"
    lo, hi = wilson(c["A"], n)
    word = "common" if lo > .25 else "rare" if hi < .10 else "occurs; how often remains uncertain"
    print("file sha256", hashlib.sha256(Path(path).read_bytes()).hexdigest())
    print(f"screened {len(rows)}, included {len(used)}, with a statistical result {n}, without (N) {c['N']}")
    print("excluded:", dict(Counter(r["why"] for r in rows if r["use"] == "no").most_common()))
    for x in "ABCDE":
        a, b = wilson(c[x], n)
        print(f"{x} {c[x]:3d}/{n} = {c[x]/n:.1%}  ({a:.1%} to {b:.1%})")
    print(f"range of A if no E / every E is A: {c['A']/n:.1%} to {(c['A']+c['E'])/n:.1%}")
    known = n - c["E"]
    print(f"A among papers with a clear answer: {c['A']}/{known} = {c['A']/known:.1%} (not planned)")
    print("fixed wording:", word if n >= 40 else "fewer than 40 papers: counts only")
    for col in ("cells", "repeats"):
        print(col, Counter(r[col] for r in used))
    print("by year", {y: dict(Counter(r["cat"] for r in used if papers[r["pmcid"]]["year"] == y))
                      for y in sorted({papers[r["pmcid"]]["year"] for r in used})})

    if figure:
        draw(c, n, figure)


if __name__ == "__main__":
    main(*sys.argv[1:3])
