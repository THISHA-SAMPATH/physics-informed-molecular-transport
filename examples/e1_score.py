"""E1: apply the motion-type rules to stored per-class results and score criteria C0-C5 (docs/e1_motion_type/specification.md, section 5).

Written before any E1 data existed. Truth is used only here.

    .\\.venv\\Scripts\\python.exe examples\\e1_score.py --run results\\e1_motion_type_v1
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

from examples.m12_summarise import score, table  # noqa: E402
from src.uncertainty.global_profile import OPEN_STATUSES, categorise  # noqa: E402

MODELS = ("brownian", "directed", "confined")
N_PARAMS = {"brownian": 2, "directed": 4, "confined": 5}
REJECT = {"brownian": 11.344866730144373, "directed": 6.6348966010212145, "confined": math.inf}  # chi2 99% with 3 and 1 df
CELL_KEYS = ["cell", "class", "n_frames", "reduced_noise", "peclet", "kappa_dt"]
TRACK_KEYS = ["sigma_mode", "cell", "track"]
RESULT = ["category", "log_d_hat", "lower", "upper", "lower_status", "upper_status"]
MIN_IDENTIFIED, NOMINAL, SHARE, HARM = 100, 0.95, 0.90, 0.90
CANDIDATES = ("bic", "always_confined", "union")
HARM_PAIRS = (("directed", "peclet", 3.0, "always_brownian"), ("confined", "kappa_dt", 0.6, "always_brownian"),
              ("confined", "kappa_dt", 0.6, "always_directed"))


def choose(l_ml: dict[str, float], m: int) -> dict:
    """Class picked by BIC and AICc, and the classes kept by the union rule. None/empty if any likelihood is missing."""
    if not all(math.isfinite(l_ml[k]) for k in MODELS):
        return {"bic": None, "aicc": None, "union": ()}
    n = 2 * m
    bic = {k: -2 * l_ml[k] + N_PARAMS[k] * math.log(n) for k in MODELS}
    aicc = {k: -2 * l_ml[k] + 2 * N_PARAMS[k] * n / (n - N_PARAMS[k] - 1) if n > N_PARAMS[k] + 1 else math.inf for k in MODELS}
    kept = tuple(k for k in MODELS if 2 * (l_ml["confined"] - l_ml[k]) <= REJECT[k])
    return {"bic": min(MODELS, key=bic.get), "aicc": min(MODELS, key=aicc.get), "union": kept}


def hull(rows: list[dict]) -> dict:
    """Union of intervals as one interval. Open if any member is open at that end; not computable if any member is not."""
    if not rows or any(r["category"] == "not_computable" for r in rows):
        return {"category": "not_computable", "log_d_hat": math.nan, "lower": math.nan, "upper": math.nan,
                "lower_status": "failed", "upper_status": "failed"}
    lo = "open_at_bound" if any(r["lower_status"] in OPEN_STATUSES for r in rows) else "crossed"
    hi = "open_at_bound" if any(r["upper_status"] in OPEN_STATUSES for r in rows) else "crossed"
    return {"category": categorise(lo, hi), "log_d_hat": math.nan, "lower": min(r["lower"] for r in rows),
            "upper": max(r["upper"] for r in rows), "lower_status": lo, "upper_status": hi}


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """One row per track, sigma mode and rule."""
    out = []
    failed = hull([])
    for _, g in df.groupby(TRACK_KEYS, sort=True):
        by = {r["model"]: r for r in g.to_dict("records")}
        if set(by) != set(MODELS) or len(g) != 3:
            raise ValueError("every track needs exactly one result per class")
        first = by["brownian"]
        base = {k: first[k] for k in [*CELL_KEYS, "track", "sigma_mode", "log_D_true"]}
        pick = choose({k: by[k]["l_ml"] for k in MODELS}, int(first["m_increments"]))
        res = {f"always_{k}": (by[k], k) for k in MODELS}
        if first["class"] in MODELS:
            res["correct"] = (by[first["class"]], first["class"])
        for r in ("bic", "aicc"):
            res[r] = (by[pick[r]], pick[r]) if pick[r] else (failed, "")
        res["union"] = (hull([by[k] for k in pick["union"]]), "+".join(pick["union"]))
        out.extend({**base, "rule": rule, "used": used, **{k: r[k] for k in RESULT}} for rule, (r, used) in res.items())
    return pd.DataFrame(out)


def coverage_test(cells: pd.DataFrame) -> dict:
    e = cells[cells.n_identified >= MIN_IDENTIFIED]
    ok = e.cov_hi >= NOMINAL
    return {"n_cells": len(cells), "n_eligible": len(e), "n_pass": int(ok.sum()), "share": float(ok.mean()) if len(e) else None,
            "pass": bool(len(e) and ok.mean() >= SHARE), "failing_cells": [int(c) for c in e.cell[~ok]]}


def evaluate(scored: pd.DataFrame) -> dict:
    """Criteria C0-C5 on the primary (external sigma) results."""
    p = scored[scored.sigma_mode == "external"]
    cells = table(p, CELL_KEYS + ["rule"])
    overall = table(p, ["class", "rule"]).set_index(["class", "rule"])
    test = {r: {c: coverage_test(cells[(cells.rule == r) & (cells["class"] == c)]) for c in MODELS} for r in ("correct", *CANDIDATES)}
    passed = {r: all(t["pass"] for t in v.values()) for r, v in test.items()}
    c1 = []
    for cls, var, value, rule in HARM_PAIRS:
        t = table(p[(p["class"] == cls) & (p[var] == value) & (p.rule == rule)], ["rule"]).iloc[0]
        c1.append({"truth": cls, var: value, "rule": rule, "n_identified": int(t.n_identified), "coverage": t.coverage,
                   "ci": [t.cov_lo, t.cov_hi], "supported": bool(t.cov_hi < HARM)})
    closed = {r: {c: float(overall.loc[(c, r)].rate_identified) for c in MODELS} for r in ("correct", *CANDIDATES)}
    ok = [r for r in CANDIDATES if passed[r]]
    drift = cells[cells["class"] == "switch_drift"]
    return {"coverage_tests": test, "C0": passed["correct"], "C1": c1, "C2": passed["bic"], "C3": passed["union"],
            "C4": {"closed_share": closed, "pass": all(closed["union"][c] >= 0.5 * closed["correct"][c] for c in MODELS)},
            "C5": {r: coverage_test(drift[drift.rule == r]) for r in CANDIDATES},
            "recommended": max(ok, key=lambda r: np.mean(list(closed[r].values()))) if ok else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    cfg = json.loads((args.run / "run_config.json").read_text(encoding="utf-8"))
    if cfg["experiment"] != "e1_motion_type":
        raise SystemExit(f"not an E1 run: {cfg['experiment']}")
    df = pd.concat([pd.read_csv(f) for f in sorted((args.run / "shards").glob("cell_*.csv"))], ignore_index=True)
    want = len(cfg["grid"]) * cfg["tracks_per_cell"] * 6
    if len(df) != want:
        raise SystemExit(f"incomplete run: {len(df)} of {want} rows")
    rules = score(apply_rules(df))
    res = evaluate(rules)
    out = args.run / "scores"
    out.mkdir(exist_ok=True)
    (out / "criteria.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    keys = ["sigma_mode", "class", "peclet", "kappa_dt", "rule"]
    table(rules, ["sigma_mode", "class", "rule"]).to_csv(out / "overall.csv", index=False, lineterminator="\n")
    table(rules, keys).to_csv(out / "by_truth.csv", index=False, lineterminator="\n")
    table(rules, ["sigma_mode", *CELL_KEYS, "rule"]).to_csv(out / "cells.csv", index=False, lineterminator="\n")
    used = rules[rules.rule.isin(["bic", "aicc", "union"])].groupby([*keys, "used"], dropna=False).size()
    used.rename("tracks").reset_index().to_csv(out / "classes_used.csv", index=False, lineterminator="\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
