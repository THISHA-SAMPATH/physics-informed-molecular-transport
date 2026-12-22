"""Milestone 13: score the pre-registered criteria S1-S4 (spec section 7, amendment A2). Written before any confirmation data existed.

S1  per class and sigma mode (full_known, full_ext): among confirmation cells with >= 100 identified intervals, the share whose Wilson 95%
    interval contains or lies above 0.95 must be >= 0.90.
S2  confined with x >= 1 and kappa*dt >= 0.3, and directed with n <= 35: pooled coverage of identified intervals must be higher for the full
    method than for ``plain``, with non-overlapping Wilson intervals. Coverage over all reported intervals is shown next to it.
S3  cell-level Spearman correlation of the ``not_identified`` rate with x (+), kappa*dt (+, confined) and n (-): expected sign and one-sided
    p < 0.05. A constant rate counts as not supported.
S4  every eligible cell that fails S1 is listed, and so is the number of cells that were not eligible.

    .\\.venv\\Scripts\\python.exe examples\\m13_evaluate_criteria.py --run results\\m13_confirmation_v1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples.m12_summarise import CELL_KEYS, score, table  # noqa: E402

FULL = ("full_known", "full_ext")
MIN_IDENTIFIED = 100
NOMINAL = 0.95
S1_SHARE = 0.90
ALPHA = 0.05


def s1(cells: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    rows, failing = [], []
    for (cls, m), g in cells[cells.method.isin(FULL)].groupby(["class", "method"]):
        e = g[g.n_identified >= MIN_IDENTIFIED]
        ok = e.cov_hi >= NOMINAL
        rows.append({"class": cls, "method": m, "n_cells": len(g), "n_eligible": len(e), "n_pass": int(ok.sum()),
                     "share": float(ok.mean()) if len(e) else math.nan, "pass": bool(len(e) and ok.mean() >= S1_SHARE)})
        failing.append(e[~ok])
    return rows, pd.concat(failing) if failing else cells.iloc[:0]


def s2(df: pd.DataFrame) -> list[dict]:
    regimes = {"confined": (df["class"] == "confined") & (df.reduced_noise >= 1) & (df.kappa_dt >= 0.3),
               "directed": (df["class"] == "directed") & (df.n_frames <= 35)}
    rows = []
    for name, mask in regimes.items():
        t = table(df[mask], ["method"]).set_index("method") if mask.any() else pd.DataFrame()
        for m in FULL:
            if m not in t.index or "plain" not in t.index:
                rows.append({"regime": name, "method": m, "pass": False, "note": "no data"})
                continue
            f, p = t.loc[m], t.loc["plain"]
            rows.append({"regime": name, "method": m, "coverage": f.coverage, "ci": [f.cov_lo, f.cov_hi], "n_identified": int(f.n_identified),
                         "plain_coverage": p.coverage, "plain_ci": [p.cov_lo, p.cov_hi], "plain_n_identified": int(p.n_identified),
                         "coverage_reported": f.coverage_reported, "plain_coverage_reported": p.coverage_reported,
                         "pass": bool(f.cov_lo > p.cov_hi)})
    return rows


def s3(cells: pd.DataFrame) -> list[dict]:
    rows = []
    for (cls, m), g in cells[cells.method.isin(FULL)].groupby(["class", "method"]):
        for var, sign in (("reduced_noise", 1), ("kappa_dt", 1), ("n_frames", -1)):
            if var == "kappa_dt" and cls != "confined":
                continue
            row = {"class": cls, "method": m, "variable": var, "expected_sign": sign}
            if g.rate_not_identified.nunique() < 2 or g[var].nunique() < 2:
                rows.append({**row, "rho": math.nan, "p": math.nan, "pass": False, "note": "constant rate"})
                continue
            r = spearmanr(g[var], g.rate_not_identified, alternative="greater" if sign > 0 else "less")
            rows.append({**row, "rho": float(r.statistic), "p": float(r.pvalue), "pass": bool(r.pvalue < ALPHA)})
    return rows


def evaluate(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    df = score(df)
    cells = table(df, CELL_KEYS + ["method"])
    r1, failing = s1(cells)
    full = cells[cells.method.isin(FULL)]
    return {"S1": r1, "S2": s2(df), "S3": s3(cells),
            "S4": {"n_failing_cells": len(failing), "n_not_eligible": int((full.n_identified < MIN_IDENTIFIED).sum())}}, failing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    cfg = json.loads((args.run / "run_config.json").read_text(encoding="utf-8"))
    if cfg["experiment"] != "m13_confirmation":
        raise SystemExit(f"not a confirmation run: {cfg['experiment']}")
    main_cells = {c["cell"] for c in cfg["grid"] if c["part"] == "confirmation"}
    df = pd.concat([pd.read_csv(f) for f in sorted((args.run / "shards").glob("cell_*.csv"))], ignore_index=True)
    missing = main_cells - set(df.cell)
    if missing:
        raise SystemExit(f"incomplete run, {len(missing)} confirmation cells missing: {sorted(missing)[:10]}")
    out = args.run / "criteria"
    out.mkdir(exist_ok=True)
    res, failing = evaluate(df[df.cell.isin(main_cells)])
    (out / "criteria.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    failing.to_csv(out / "s1_failing_cells.csv", index=False, lineterminator="\n")
    extra = df[~df.cell.isin(main_cells)]
    if len(extra):
        table(score(extra), CELL_KEYS + ["method"]).to_csv(out / "extrapolation_cells.csv", index=False, lineterminator="\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
