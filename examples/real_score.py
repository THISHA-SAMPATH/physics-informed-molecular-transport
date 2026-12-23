"""Scoring of the real-data tests (docs/real_data/specification.md). Written before any interval was computed on real tracks."""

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

from examples.e1_score import MODELS, choose, hull  # noqa: E402
from examples.e2_score import measure  # noqa: E402
from src.uncertainty.global_profile import OPEN_STATUSES  # noqa: E402

B, SEED = 4000, 1
R1_FLOOR, MIN_INFORMATIVE = 0.90, 100
NARROW, CONSISTENT = 0.02, 0.05
R1_METHODS = {"profile_confined": "profile", "wald": "wald", "bayes_et": "bayes_et"}


def cluster_ci(hit: pd.Series, cluster: pd.Series) -> tuple[float, float, float]:
    t = hit.astype(float).groupby(cluster.to_numpy()).agg(["sum", "size"]).to_numpy()
    s = t[np.random.default_rng(SEED).integers(len(t), size=(B, len(t)))].sum(axis=1)
    return (float(t[:, 0].sum() / t[:, 1].sum()), *(float(q) for q in np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])))


# ---------- R1 ----------

def r1_methods(df: pd.DataFrame) -> pd.DataFrame:
    keys, rows = ["us", "n", "x", "track", "file", "D_ref"], []
    for k, g in df.groupby(keys):
        by = {r["method"]: r for r in g.to_dict("records")}
        base = dict(zip(keys, k))
        rows += [{**by[m], **base, "method": name} for m, name in R1_METHODS.items()]
        p = {c: by[f"profile_{c}"] for c in MODELS}
        kept = choose({c: p[c]["l_ml"] for c in MODELS}, int(p["brownian"]["m_increments"]))["union"]
        rows.append({**hull([p[c] for c in kept]), **base, "method": "union"})
    return pd.DataFrame(rows)


def r1_evaluate(df: pd.DataFrame) -> list[dict]:
    out = []
    for (us, x, m), g in df.groupby(["us", "x", "method"]):
        inf = g[g.informative]
        a = cluster_ci(g.hit, g.file)
        b = cluster_ci(inf.hit, inf.file) if len(inf) >= MIN_INFORMATIVE else None
        out.append({"us": int(us), "x": float(x), "method": m, "n": len(g), "coverage": a, "n_informative": len(inf), "coverage_informative": b,
                    "too_low": float(g.below.mean()), "too_high": float(g.above.mean()), "mean_cwidth": float(g.cwidth.mean()),
                    "by_n": {int(k): round(float(h.hit.mean()), 4) for k, h in g.groupby("n")},
                    "pass": bool(a[1] > R1_FLOOR and b is not None and b[1] > R1_FLOOR)})
    return out


# ---------- R2 ----------

def disagree(a: dict, b: dict) -> bool | None:
    """True if the estimates differ by more than the combined facing half-widths; None if an open or failed end leaves nothing to compare."""
    if "not_computable" in (a["category"], b["category"]):
        return None
    lo, hi = (a, b) if a["log_d_hat"] <= b["log_d_hat"] else (b, a)
    if lo["upper_status"] in OPEN_STATUSES or hi["lower_status"] in OPEN_STATUSES:
        return None
    return bool(hi["log_d_hat"] - lo["log_d_hat"] > math.hypot(lo["upper"] - lo["log_d_hat"], hi["log_d_hat"] - hi["lower"]))


def compare(p1: dict[str, dict], p2: dict[str, dict], method: str) -> bool | None:
    """union: the parts agree if any pair of kept classes agrees."""
    if method != "union":
        return disagree(p1[method], p2[method])
    kept = [choose({c: p[c]["l_ml"] for c in MODELS}, int(p["brownian"]["m_increments"]))["union"] for p in (p1, p2)]
    if not kept[0] or not kept[1]:
        return None
    res = [disagree(p1[a], p2[b]) for a in kept[0] for b in kept[1]]
    return False if False in res else None if None in res else True


def r2_pairs(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (group, movie, track), g in df.groupby(["group", "movie", "track"]):
        parts = {p: {r["model"]: r for r in h.to_dict("records")} for p, h in g.groupby("part")}
        for method in ("union", "brownian", "confined"):
            row = {"group": group, "movie": movie, "track": track, "n": int(g.n.iloc[0]), "method": method}
            for kind in ("half", "cross"):
                d = compare(parts[f"{kind}_1"], parts[f"{kind}_2"], method)
                row |= {f"{kind}_disagree": d is True, f"{kind}_empty": d is None}
            rows.append(row)
    return pd.DataFrame(rows)


def r2_evaluate(p: pd.DataFrame) -> list[dict]:
    """An empty comparison counts as no disagreement, in the data and in the control alike; its share is reported."""
    out = []
    for method, q in p.groupby("method"):
        c = q[q.group == "control"]
        e = float(c.cross_disagree.mean())
        for group, g in q.groupby("group"):
            cluster = g.track if group == "control" else g.movie
            half, cross = cluster_ci(g.half_disagree, cluster), cluster_ci(g.cross_disagree, cluster)
            diff = cluster_ci(g.half_disagree.astype(float) - g.cross_disagree.astype(float), cluster)
            row = {"method": method, "group": group, "n": len(g), "half": half, "cross": cross, "difference": diff, "expected": e,
                   "empty_half": float(g.half_empty.mean()), "empty_cross": float(g.cross_empty.mean())}
            if group != "control":
                row["R2a"] = "consistent" if cross[2] < e + CONSISTENT else "too narrow" if cross[1] > e + NARROW else "undecided"
                row["R2b_changes"] = bool(diff[1] > 0)
            out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    from examples.real_run import jobs
    cfg = json.loads((args.run / "run_config.json").read_text(encoding="utf-8"))
    missing = [j["name"] for j in jobs(args.run, cfg["control_tracks"]) if not (args.run / "shards" / f"{j['name']}.csv").exists()]
    if missing:
        raise SystemExit(f"incomplete run: {len(missing)} jobs missing")
    read = lambda *pats: pd.concat([pd.read_csv(f) for pat in pats for f in sorted((args.run / "shards").glob(pat))], ignore_index=True)  # noqa: E731
    r1 = r1_methods(read("r1_*.csv"))
    pairs = r2_pairs(read("r2_*.csv", "control_*.csv"))
    res = {"experiment": cfg["experiment"], "R1": {"reference": r1_evaluate(measure(r1.assign(log_D_true=np.log(r1.D_ref)))),
                                                    "theory": r1_evaluate(measure(r1.assign(log_D_true=math.log(cfg["D_theory"]))))}, "R2": r2_evaluate(pairs)}
    out = args.run / "scores"
    out.mkdir(exist_ok=False)
    pairs.to_csv(out / "r2_pairs.csv", index=False, lineterminator="\n")
    (out / "criteria.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
