"""E2 scoring (docs/e2_competitors/specification.md, sections 4-5). Written before any E2 data existed. Truth is used only here.

    .\\.venv\\Scripts\\python.exe examples\\e2_score.py --run results\\e2_competitors_v1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples.m12_summarise import wilson  # noqa: E402

CLASSES = ("brownian", "directed", "confined")
METHODS = ("profile", "wald", "bayes_et", "bayes_hpd", "bayes_et_w", "profile_ml")
RIVALS = ("wald", "bayes_et", "bayes_hpd")
W_LO, W_HI = math.log(1e-4), math.log(1e2)
INFORMATIVE = math.log(10.0)
FLOOR, MIN_N, MIN_GAIN, Z = 0.93, 100, 0.05, 1.959963984540054
CELL_KEYS = ["cell", "class", "n_frames", "reduced_noise", "peclet", "kappa_dt"]


def measure(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ok = (df.category != "not_computable") & np.isfinite(df.lower) & np.isfinite(df.upper)
    df["hit"] = ok & (df.lower <= df.log_D_true) & (df.log_D_true <= df.upper)
    df["below"] = ok & (df.upper < df.log_D_true)  # interval too low
    df["above"] = ok & (df.lower > df.log_D_true)
    clipped = df.upper.clip(W_LO, W_HI) - df.lower.clip(W_LO, W_HI)
    df["cwidth"] = np.where(ok, clipped, W_HI - W_LO)
    df["informative"] = ok & (df.cwidth <= INFORMATIVE)
    return df


def summary(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, dropna=False, sort=True):
        inf = g[g.informative]
        (a, b), (c, d) = wilson(int(g.hit.sum()), len(g)), wilson(int(inf.hit.sum()), len(inf))
        rows.append({**dict(zip(keys, k)), "n": len(g), "coverage": g.hit.mean(), "cov_lo": a, "cov_hi": b, "n_informative": len(inf),
                     "coverage_informative": inf.hit.mean() if len(inf) else math.nan, "inf_lo": c, "inf_hi": d,
                     "share_informative": g.informative.mean(), "mean_cwidth": g.cwidth.mean(), "median_cwidth": g.cwidth.median(),
                     "miss_below": g.below.mean(), "miss_above": g.above.mean(), "share_not_computable": (g.category == "not_computable").mean(),
                     "mean_seconds": g.seconds.mean()})
    return pd.DataFrame(rows)


def acceptable(pooled: pd.Series, cells: pd.DataFrame) -> dict:
    a_low = cells[(cells.n >= MIN_N) & (cells.cov_hi < FLOOR)]
    b_low = cells[(cells.n_informative >= MIN_N) & (cells.inf_hi < FLOOR)]
    out = {"coverage": pooled.coverage, "ci": [pooled.cov_lo, pooled.cov_hi], "coverage_informative": pooled.coverage_informative,
           "ci_informative": [pooled.inf_lo, pooled.inf_hi], "n_informative": int(pooled.n_informative), "mean_cwidth": pooled.mean_cwidth,
           "bad_cells": sorted(int(c) for c in a_low.cell), "bad_cells_informative": sorted(int(c) for c in b_low.cell),
           "s1_cells_ok": f"{int((cells.cov_hi >= 0.95).sum())}/{len(cells)}"}
    out["acceptable"] = bool(pooled.cov_lo > FLOOR and pooled.inf_lo > FLOOR and not len(a_low) and not len(b_low))
    return out


def paired(a: pd.Series, b: pd.Series) -> tuple[float, float, float]:
    """Mean of a - b over the same tracks, with a normal 95% interval."""
    d = a.astype(float).to_numpy() - b.astype(float).to_numpy()
    se = d.std(ddof=1) / math.sqrt(d.size)
    return float(d.mean()), float(d.mean() - Z * se), float(d.mean() + Z * se)


def verdict(p_ok: bool, r_ok: bool, cov: tuple, width: tuple, p_mean: float, r_mean: float) -> str:
    """cov and width are paired differences, profile minus rival."""
    if p_ok != r_ok:
        if p_ok and cov[1] > 0:
            return "profile better"
        if r_ok and cov[2] < 0:
            return "rival better"
        return "no clear difference"
    if not p_ok:
        return "neither acceptable"
    if width[2] < 0 and p_mean <= (1 - MIN_GAIN) * r_mean:
        return "profile better"
    if width[1] > 0 and r_mean <= (1 - MIN_GAIN) * p_mean:
        return "rival better"
    return "no clear difference"


def evaluate(df: pd.DataFrame) -> dict:
    """Acceptability and verdicts for one sigma mode."""
    pooled = summary(df, ["class", "method"]).set_index(["class", "method"])
    cells = summary(df, CELL_KEYS + ["method"])
    acc = {c: {m: acceptable(pooled.loc[(c, m)], cells[(cells["class"] == c) & (cells.method == m)]) for m in METHODS} for c in CLASSES}
    verdicts = []
    for c in CLASSES:
        g = df[df["class"] == c]
        by = {m: g[g.method == m].set_index(["cell", "track"]).sort_index() for m in ("profile", *RIVALS)}
        for r in RIVALS:
            if not by["profile"].index.equals(by[r].index):
                raise ValueError("methods were not run on the same tracks")
            cov, width = (paired(by["profile"][v], by[r][v]) for v in ("hit", "cwidth"))
            verdicts.append({"class": c, "rival": r, "coverage_difference": cov, "width_difference": width,
                             "verdict": verdict(acc[c]["profile"]["acceptable"], acc[c][r]["acceptable"], cov, width,
                                                acc[c]["profile"]["mean_cwidth"], acc[c][r]["mean_cwidth"])})
    return {"acceptable": acc, "verdicts": verdicts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    cfg = json.loads((args.run / "run_config.json").read_text(encoding="utf-8"))
    if cfg["experiment"] != "e2_competitors":
        raise SystemExit(f"not an E2 run: {cfg['experiment']}")
    df = pd.concat([pd.read_csv(f) for f in sorted((args.run / "shards").glob("cell_*.csv"))], ignore_index=True)
    want = len(cfg["grid"]) * cfg["tracks_per_cell"] * 2 * len(METHODS)
    if len(df) != want:
        raise SystemExit(f"incomplete run: {len(df)} of {want} rows")
    df = measure(df)
    out = args.run / "scores"
    out.mkdir(exist_ok=True)
    res = {"primary_external": evaluate(df[df.sigma_mode == "external"]), "secondary_free": evaluate(df[df.sigma_mode == "free"])}
    (out / "criteria.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    keys = ["sigma_mode", "class", "peclet", "kappa_dt", "method"]
    summary(df, ["sigma_mode", "class", "method"]).to_csv(out / "overall.csv", index=False, lineterminator="\n")
    summary(df, keys).to_csv(out / "by_truth.csv", index=False, lineterminator="\n")
    summary(df, ["sigma_mode", *CELL_KEYS, "method"]).to_csv(out / "cells.csv", index=False, lineterminator="\n")
    hard = df[(df["class"] == "confined") & (df.reduced_noise == 2.0)]
    summary(hard, ["sigma_mode", "kappa_dt", "method"]).to_csv(out / "hard_regime.csv", index=False, lineterminator="\n")
    print(json.dumps(res["primary_external"], indent=1))


if __name__ == "__main__":
    main()
