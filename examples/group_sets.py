"""Recording sets above the movie: replicate numbers, dates and folders named in the public files, and how much they matter (exploratory).

Writes docs/group_comparison/tables/recording_sets.csv (one row per movie used) and set_variance.csv.
"""
import io
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.group_data import ZIPS  # noqa: E402

T = ROOT / "docs/group_comparison/tables"


def date_in_folder(b: str) -> str:
    m = re.match(r"(20\d\d_[A-Za-z]+_?\d+)_(?:exp)?\d+$", b)
    return m[1] if m else ""


def movies() -> pd.DataFrame:
    a, b = (pd.read_csv(T / f"{f}_movies.csv", dtype={"batch": str}) for f in ("proteins", "other_laboratories"))
    a = a[a.groupby("group").group.transform("size") >= 6]
    m = pd.concat([a, b])[["data", "group", "file", "batch", "tracks", "mean"]].rename(columns={"batch": "set"})
    m["date"] = [date_in_folder(s) if d == "mrna" else "" for d, s in zip(m.data, m.set)]
    with zipfile.ZipFile(ZIPS["pol2"]) as z:
        for i in np.flatnonzero(m.data == "pol2"):
            s = loadmat(io.BytesIO(z.read(m.file.iloc[i])), squeeze_me=True, struct_as_record=False, variable_names=["settings"])["settings"]
            d = re.match(r"(20\d{6})_", str(s.Filename))
            m.iloc[i, m.columns.get_loc("date")] = d[1] if d else ""
    m.loc[m.data == "pol2", "set"] = m.date[m.data == "pol2"]
    return m


def variance(q: pd.DataFrame) -> dict:
    """Movie means: sets nested in conditions; share of the variance between sets (analysis of variance, movies weighted equally)."""
    q = q[q.groupby("group").set.transform("nunique") > 1]
    g = q.groupby(["group", "set"])["mean"]
    n, m = g.size(), g.mean()
    c = q.groupby("group")["mean"].mean()
    within = ((q["mean"] - g.transform("mean")) ** 2).sum()
    between = (n * (m - c.reindex(m.index.get_level_values(0)).to_numpy()) ** 2).sum()
    dw, db = len(q) - len(n), len(n) - len(c)
    n0 = (n.sum() - (n ** 2).groupby(level=0).sum().div(n.groupby(level=0).sum()).sum()) / db
    F = (between / db) / (within / dw)
    s2 = (between / db - within / dw) / n0
    return {"conditions": len(c), "sets": len(n), "movies": len(q), "F": F, "p": stats.f.sf(F, db, dw), "share_between_sets": s2 / (s2 + within / dw)}


if __name__ == "__main__":
    m = movies()
    m.to_csv(T / "recording_sets.csv", index=False, lineterminator="\n")
    print(m.groupby(["data", "group"]).agg(movies=("file", "size"), sets=("set", "nunique"), dates=("date", lambda x: x[x != ""].nunique()), no_date=("date", lambda x: (x == "").sum())).to_string())
    print(m[m.data == "pol2"].groupby(["group", "set"])["mean"].agg(["size", "mean", "std"]).round(3))
    v = pd.DataFrame([{"data": d, **variance(q)} for d, q in m.groupby("data") if (q.groupby("group").set.nunique() > 1).any()])
    v.round(5).to_csv(T / "set_variance.csv", index=False, lineterminator="\n")
    print(v.round(4).to_string())
    for g, q in m[m.data == "pol2"].groupby("group"):
        x = [s["mean"].to_numpy() for _, s in q.groupby("set") if len(s) >= 3]
        print(g, [(len(a), len(b), round(stats.ttest_ind(a, b, equal_var=False).pvalue, 4)) for i, a in enumerate(x) for b in x[:i]])
