"""Description promised in docs/group_comparison/specification.md: what happens when crops of one movie are counted as movies (Zenodo 7905013).

Movies of one marker are split at random into two groups (whole movies, all crops stay together); then crops or movies are counted. No criterion.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import re
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sptcompare import read_tracks, summarize  # noqa: E402

VES = ROOT / "data/raw/vesicles_7905013/v1/Archive.zip"
OUT = ROOT / "results/group_vesicles_v1"


def source(name: str) -> str:
    """Acquisition number of the movie, e.g. MS137_004; two SCAMP3 series are kept apart."""
    s = Path(name).stem
    m = re.search(r"(MS\d+)(.*)$", s, re.I)
    n = re.findall(r"(?<!\d)(\d{3})(?!\d)", re.sub(r"(?i)crop[_ ]?\d+", "", m[2]))
    return m[1].upper() + ("GFP" if "SCAMP3GFP" in s else "mch" if "SCAMP3mch" in s else "") + "_" + n[-1]


def one(name: str) -> dict:
    with tempfile.TemporaryDirectory() as t, zipfile.ZipFile(VES) as z:
        p = Path(t) / "a.xml"
        p.write_bytes(z.read(name))
        d, _ = read_tracks(p)
        v = summarize([d], name).values
        dt = float(re.search(rb'timeinterval="([^"]+)"', p.read_bytes())[1])
    return {"marker": name.split("/")[2], "file": name.split("/")[-1], "movie": source(name), "dt": round(dt, 3), "tracks": len(v), "sum": v.sum(), "mean": v.mean()}


def main() -> None:
    with zipfile.ZipFile(VES) as z:
        names = sorted((i for i in z.infolist() if i.filename.startswith("AllData/Data/") and i.filename.endswith(".xml")), key=lambda i: -i.file_size)
    with ProcessPoolExecutor(3) as ex:
        d = pd.DataFrame(ex.map(one, [i.filename for i in names]))
    OUT.mkdir(parents=True, exist_ok=True)
    d.sort_values(["marker", "movie", "file"]).to_csv(OUT / "crops.csv", index=False)
    rows, rng = [], np.random.default_rng(99990015)
    for g, q in d[d.tracks >= 10].groupby("marker"):
        q = q[q.dt == q.dt.mode()[0]]
        by = [x for _, x in q.groupby("movie")]
        n = len(by)
        if n < 4:
            continue
        k = min(n // 2, 5)
        splits = [(a, b) for a in combinations(range(n), k) for b in combinations([i for i in range(n) if i not in a], k) if a < b]
        if len(splits) > 1000:
            splits = [splits[i] for i in rng.choice(len(splits), 1000, replace=False)]
        crop, joined = [x["mean"].to_numpy() for x in by], np.array([x["sum"].sum() / x.tracks.sum() for x in by])
        p = np.array([(stats.ttest_ind(np.concatenate([crop[i] for i in a]), np.concatenate([crop[i] for i in b]), equal_var=False).pvalue,
                       stats.ttest_ind(joined[list(a)], joined[list(b)], equal_var=False).pvalue) for a, b in splits])
        c = len(q)
        within = sum(((x - x.mean()) ** 2).sum() for x in crop) / max(c - n, 1)
        m0 = (c - sum(len(x) ** 2 for x in crop) / c) / (n - 1)
        between = max(0, (sum(len(x) * (x.mean() - q["mean"].mean()) ** 2 for x in crop) / (n - 1) - within) / m0)
        rows.append({"marker": g, "movies": n, "crops": c, "per_side": k, "splits": len(splits), "crops_counted": (p[:, 0] < .05).mean(), "movies_counted": (p[:, 1] < .05).mean(), "share_between_movies": between / (between + within)})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "summary.csv", index=False)
    print(r.round(3).to_string(index=False), "\nmean\n", r[["crops_counted", "movies_counted", "share_between_movies"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
