"""Summarise a Milestone 12 development-grid run (examples/m12_dev_grid.py output).

Reads ``<run>/shards/*.csv`` and writes, into ``<run>/summary/``:
  method_overall.csv   coverage (identified intervals only) and category rates per class x method
  method_cells.csv     the same per grid cell
  timing.csv           seconds per track (all methods together) per class x length
Coverage uses Wilson 95% intervals; ``coverage_reported`` also scores one-sided outputs. Misses are split into below/above the true log D.
Truth is used here only, for scoring.

    .\\.venv\\Scripts\\python.exe examples\\m12_summarise.py --run results\\m12_dev_grid_smoke_v1
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

CELL_KEYS = ["cell", "class", "n_frames", "reduced_noise", "peclet", "kappa_dt", "gaps", "blur_r"]
CATS = ("identified", "bounded_one_side", "not_identified", "not_computable")


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ident = df["category"] == "identified"
    df["covered"] = ident & (df["lower"] <= df["log_D_true"]) & (df["log_D_true"] <= df["upper"])
    df["miss_below"] = ident & (df["upper"] < df["log_D_true"])
    df["miss_above"] = ident & (df["lower"] > df["log_D_true"])
    df["width"] = np.where(ident, df["upper"] - df["lower"], np.nan)
    # Guard against a method gaining coverage by abstaining: score identified + one-sided outputs together,
    # a one-sided output covering iff the truth lies on its finite side (the open side runs to the D bound).
    one = df["category"] == "bounded_one_side"
    is_open = lambda c: df[c].isin(["open_at_bound", "open_at_kappa_bound"])  # noqa: E731
    lo_open = one & is_open("lower_status")
    hi_open = one & is_open("upper_status")
    df["reported"] = ident | one
    df["covered_reported"] = df["covered"] | (lo_open & (df["log_D_true"] <= df["upper"])) | \
        (hi_open & (df["log_D_true"] >= df["lower"]))
    return df


def table(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, dropna=False, sort=True):
        k = k if isinstance(k, tuple) else (k,)
        n = len(g)
        ni = int((g["category"] == "identified").sum())
        cov = int(g["covered"].sum())
        lo, hi = wilson(cov, ni)
        nr = int(g["reported"].sum())
        cr = int(g["covered_reported"].sum())
        rlo, rhi = wilson(cr, nr)
        row = dict(zip(keys, k))
        row.update(n_tracks=n, n_identified=ni, coverage=cov / ni if ni else math.nan, cov_lo=lo, cov_hi=hi,
                   miss_below=int(g["miss_below"].sum()), miss_above=int(g["miss_above"].sum()),
                   n_reported=nr, coverage_reported=cr / nr if nr else math.nan, cov_rep_lo=rlo,
                   cov_rep_hi=rhi, median_width=float(g["width"].median()) if ni else math.nan)
        for c in CATS:
            row[f"rate_{c}"] = float((g["category"] == c).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    files = sorted((args.run / "shards").glob("cell_*.csv"))
    if not files:
        raise SystemExit("no shards found")
    df = score(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    out = args.run / "summary"
    out.mkdir(exist_ok=True)
    overall = table(df, ["class", "method"])
    overall.to_csv(out / "method_overall.csv", index=False, lineterminator="\n")
    table(df, CELL_KEYS + ["method"]).to_csv(out / "method_cells.csv", index=False, lineterminator="\n")
    if "track_seconds" in df:
        one = df.drop_duplicates(["cell", "track"])
        timing = one.groupby(["class", "n_frames"])["track_seconds"].agg(["mean", "median", "max", "sum"]).reset_index()
    else:  # runs before methods_version v3
        timing = df.groupby(["class", "method"])["seconds"].agg(["mean", "median", "max", "sum"]).reset_index()
    timing.to_csv(out / "timing.csv", index=False, lineterminator="\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"{len(files)} cells, {df['track'].count()} method-track rows")
        print(overall[["class", "method", "n_tracks", "n_identified", "coverage", "cov_lo", "cov_hi", "miss_below",
                       "miss_above", "coverage_reported", "median_width", "rate_not_identified", "rate_not_computable"]].round(3))
        print(timing.round(2))


if __name__ == "__main__":
    main()
