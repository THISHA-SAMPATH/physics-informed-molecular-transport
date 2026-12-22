"""Recompute the profile intervals of Phase 3.3 and Milestones 3-4 with the global-search engine.

Reason: docs/milestone10_contribution/profiler_defect.md. The same tracks are regenerated from the recorded seeds and only the
profile intervals are recomputed. Historical files are read, never changed; output goes to a new directory.
Two versions of each new interval are kept: ``crossing`` (likelihood crossing, comparable with the old tables) and
``kappa_rule`` (an end point held only by the kappa bound counts as open).

    .\\.venv\\Scripts\\python.exe examples\\recompute_profiles_v2.py --part phase33 --out results\\phase3_3_profile_global_v1 `
        --archive results\\archive\\m3_identifiability_run1\\<zip> --run-dir D:\\Downloads\\phase3_3_B200_extract\\phase3_3_full_B200
    .\\.venv\\Scripts\\python.exe examples\\recompute_profiles_v2.py --part m3 --out results\\m3_confined_global_v1
    .\\.venv\\Scripts\\python.exe examples\\recompute_profiles_v2.py --part m4 --out results\\m4_directed_global_v1
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
import types

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.evaluation.interval_reporting import summarize, wilson  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track  # noqa: E402
from src.uncertainty.global_profile import profile_global  # noqa: E402
from src.uncertainty.identifiable_intervals import IntervalSpec  # noqa: E402

SOURCES = ["examples/recompute_profiles_v2.py", "src/uncertainty/global_profile.py", "src/physics/gaussian_models.py",
           "src/evaluation/interval_reporting.py"]
CFG = MechanisticFitConfig()
LB, UB = (math.log(b) for b in CFG.d_bounds)


def new_interval(inc, spec) -> dict:
    t = time.time()
    r = profile_global(inc, spec)
    side = lambda s: "crossed" if s == "open_at_kappa_bound" else s  # noqa: E731
    return {"new_log_D_hat": r.log_d_hat, "new_l_hat": r.l_hat, "new_log_kappa_hat": r.log_kappa_hat,
            "new_lower": r.lower_crossing if math.isfinite(r.lower_crossing) else r.lower,
            "new_upper": r.upper_crossing if math.isfinite(r.upper_crossing) else r.upper,
            "new_lower_status": side(r.lower_status), "new_upper_status": side(r.upper_status),
            "rule_lower": r.lower, "rule_upper": r.upper, "rule_lower_status": r.lower_status,
            "rule_upper_status": r.upper_status, "seconds": time.time() - t}


def job_phase33(a) -> list[dict]:
    zpath, c_idx, cond, rep, wanted = a
    import run_phase3_3_interval_validation as p33
    from src.simulation.benchmark_v2 import generate_benchmark_v2
    _, _, run_cfg = p33._archive(Path(zpath))
    ns = types.SimpleNamespace(root_seed=run_cfg["root_seed"], tracks_per_class=run_cfg["tracks_per_class_per_shard"])
    obs, gt = generate_benchmark_v2(p33.m3.shard_config(cond, c_idx, rep, ns))
    gt, groups, rows = gt.set_index("track_id"), dict(list(obs.groupby("track_id"))), []
    for tid, cls, log_d in wanted:
        if not math.isclose(math.log(gt.loc[tid, "D"]), log_d, abs_tol=1e-10):
            raise RuntimeError(f"track {tid}: regenerated truth differs from the historical file")
        g = groups[tid]
        inc = increments_from_track(g.frame.to_numpy(), g.x.to_numpy(), g.y.to_numpy(), g.time.to_numpy())
        rows.append({"track_id": tid, **new_interval(inc, IntervalSpec(cls, reml=False))})
    return rows


def phase33(args, ex) -> pd.DataFrame:
    import run_phase3_3_interval_validation as p33
    from report_phase3_3_intervals import load_main_shards
    hist, _ = load_main_shards(args.run_dir.resolve())
    _, _, run_cfg = p33._archive(args.archive)
    jobs = []
    for c_idx, cond, rep, _name in p33.shard_jobs(run_cfg, None):
        h = hist[(hist.condition == cond["name"]) & (hist.replicate == rep)]
        w = list(zip(h.track_id, h["class"], h.log_D_true))
        jobs += [(str(args.archive), c_idx, cond, rep, w[i:i + 25]) for i in range(0, len(w), 25)]
    rows = [r for rs in ex.map(job_phase33, jobs) for r in rs]
    df = hist.merge(pd.DataFrame(rows), on="track_id", validate="one_to_one")
    if len(df) != len(hist):
        raise RuntimeError("not every historical track was recomputed")
    df["l_gain"] = df.new_l_hat - df.loglik_saved
    out = []
    for tag in ("historical", "crossing", "kappa_rule"):
        d = df.copy()
        if tag != "historical":
            p = "new" if tag == "crossing" else "rule"
            for s in ("lower", "upper"):
                d[f"profile_{s}"] = d[f"{p}_{s}"]
                d[f"profile_{s}_status"] = d[f"{p}_{s}_status"].replace("open_at_kappa_bound", "open_at_bound")
            d["profile_status"] = "ok"
        for keys in (["class"], ["class", "n_frames"], ["class", "noise"]):
            out.append(summarize(d, keys, methods=("profile",)).assign(version=tag, grouping="+".join(keys)))
    summ = pd.concat(out, ignore_index=True)
    summ.to_csv(args.out / "summary.csv", index=False, lineterminator="\n")
    print(summ[summ.grouping == "class"][["class", "version", "n_informative_closed", "n_open_or_infinite", "n_not_computable",
                                          "coverage_defined", "coverage_informative"]].round(4).to_string())
    print("likelihood gain over the archived fit:", df.groupby("class").l_gain.agg(["min", "median", "max"]).round(4).to_dict("index"),
          "| share > 0.02:", df.groupby("class").l_gain.apply(lambda s: float((s > 0.02).mean())).round(4).to_dict())
    return df


def job_m3(a) -> dict:
    import m3_confined_ablation as m3
    c_idx, (n, x, kdt), i, variant = a
    inc, kappa, sigma = m3.simulate(n, x, kdt, np.random.default_rng(np.random.SeedSequence([m3.ROOT_SEED, c_idx, i])))
    if variant == "sigma_known":
        spec = IntervalSpec("confined", reml=False, sigma_mode="known", sigma_ext=sigma)
    elif variant == "kappa_known":
        tight = (kappa * (1 - m3.NARROW), kappa * (1 + m3.NARROW))
        spec = IntervalSpec("confined", reml=False, cfg=replace(CFG, kappa_bounds=tight))
    else:
        spec = IntervalSpec("confined", reml=False)
    return {"n_frames": n, "reduced_noise": x, "kappa_dt": kdt, "rep": i, "variant": variant, **new_interval(inc, spec)}


def job_m4(a) -> dict:
    import m4_directed_bias as m4
    c_idx, (n, x), i = a
    inc, _, _ = m4.simulate(n, x, True, np.random.default_rng(np.random.SeedSequence([m4.ROOT_SEED, 1, c_idx, i])))
    return {"n_frames": n, "reduced_noise": x, "rep": i, **new_interval(inc, IntervalSpec("directed", reml=False))}


def pilot(args, ex, which: str) -> pd.DataFrame:
    if which == "m3":
        old = pd.read_csv(REPO_ROOT / "results/m3_confined_pilot_v1/tracks.csv")
        cfg = json.loads((REPO_ROOT / "results/m3_confined_pilot_v1/config.json").read_text())
        jobs = [(c, tuple(cell), i, v) for c, cell in enumerate(cfg["cells"]) for i in range(cfg["tracks_per_cell"]) for v in cfg["variants"]]
        new, on, keys = list(ex.map(job_m3, jobs, chunksize=4)), ["n_frames", "reduced_noise", "kappa_dt", "rep", "variant"], ["variant"]
        cell_keys, lt = ["n_frames", "reduced_noise", "kappa_dt", "variant"], math.log(0.3)
    else:
        old = pd.read_csv(REPO_ROOT / "results/m4_directed_bias_v1/part_b_intervals.csv")
        old = old[old.method == "profile"]
        cfg = json.loads((REPO_ROOT / "results/m4_directed_bias_v1/config.json").read_text())
        cells = [(n, x) for n in cfg["lengths_b"] for x in cfg["reduced_noise"]]
        jobs = [(c, cell, i) for c, cell in enumerate(cells) for i in range(cfg["tracks_b"])]
        new, on, keys = list(ex.map(job_m4, jobs, chunksize=4)), ["n_frames", "reduced_noise", "rep"], ["n_frames"]
        cell_keys, lt = ["n_frames", "reduced_noise"], math.log(0.3)
    df = old.merge(pd.DataFrame(new), on=on, validate="one_to_one", suffixes=("_old", ""))
    if not len(df) == len(old) == len(new):
        raise RuntimeError("tracks do not match the historical file")
    df["covered_old"] = (df.lower <= lt) & (lt <= df.upper)
    df["covered_new"] = (df.new_lower <= lt) & (lt <= df.new_upper)
    df["covered_rule"] = (df.rule_lower <= lt) & (lt <= df.rule_upper)
    df["true_below_new"] = lt < df.new_lower
    df["true_above_new"] = lt > df.new_upper
    df["closed_rule"] = (df.rule_lower_status == "crossed") & (df.rule_upper_status == "crossed")
    rows = []
    for ks in (keys, cell_keys):
        for k, g in df.groupby(ks):
            k = k if isinstance(k, tuple) else (k,)
            lo, hi = wilson(int(g.covered_new.sum()), len(g))
            rows.append({"grouping": "+".join(ks), **dict(zip(ks, k)), "n": len(g), "old": g.covered_old.mean(), "crossing": g.covered_new.mean(),
                         "ci_low": lo, "ci_high": hi, "true_below": int(g.true_below_new.sum()), "true_above": int(g.true_above_new.sum()),
                         "kappa_rule": g.covered_rule.mean(), "n_closed_rule": int(g.closed_rule.sum()),
                         "kappa_rule_closed_only": g.loc[g.closed_rule, "covered_rule"].mean()})
    s = pd.DataFrame(rows)
    s.to_csv(args.out / "summary.csv", index=False, lineterminator="\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.round(3).to_string())
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["phase33", "m3", "m4"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; outputs are never overwritten")
    args.out.mkdir(parents=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        df = phase33(args, ex) if args.part == "phase33" else pilot(args, ex, args.part)
    df.to_csv(args.out / "tracks.csv", index=False, lineterminator="\n")
    write_json_atomic(args.out / "provenance.json", {"part": args.part, "seconds": time.time() - t0, "n": len(df),
                                                     "provenance": collect_provenance(SOURCES)})
    print(f"{len(df)} rows in {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
