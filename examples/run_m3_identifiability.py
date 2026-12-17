"""Milestone 3: does Fisher-predicted SE(log D) predict the realised D-estimation error?

Two subcommands:

  run        Generate shortcut-controlled tracks shard by shard, fit M1-M3, and
             compute quality and identifiability diagnostics. Resumable:
             completed shards are skipped, and a shard is written atomically.
  summarize  Read the completed shards and write metrics, plots and provenance.

Ground truth (D, sigma, class) is used *only* in ``summarize``, to compute
errors. The diagnostics are computed from observed columns only.

Pre-specified decision thresholds (fixed in code before any full run):
  primary metric: Spearman rho(SE(log D), |log D_hat - log D_true|) on held-out
  tracks, for well-specified fits (brownian->M1, directed->M2, confined->M3).
  rho >= 0.5 -> diagnostics informative; rho < 0.3 -> not informative; between -> inconclusive.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.run_provenance import ShardStore, collect_provenance, write_json_atomic  # noqa: E402
from src.physics.gaussian_models import (  # noqa: E402
    MechanisticFitConfig,
    fit_brownian,
    fit_confined,
    fit_directed,
    increments_from_track,
)
from src.reliability.identifiability import assess_fit  # noqa: E402
from src.reliability.quality import track_quality  # noqa: E402
from src.simulation.benchmark_v2 import BenchmarkV2Config, generate_benchmark_v2  # noqa: E402

SOURCE_FILES = [
    "examples/run_m3_identifiability.py",
    "src/simulation/benchmark_v2.py",
    "src/simulation/models.py",
    "src/simulation/simulator.py",
    "src/simulation/config.py",
    "src/physics/gaussian_models.py",
    "src/reliability/quality.py",
    "src/reliability/identifiability.py",
    "src/data/run_provenance.py",
]
LENGTHS = (10, 20, 35, 60, 120)
NOISE_REGIMES = {"low": (1e-3, 1e-2), "mid": (3e-2, 3e-1), "high": (1.0, 10.0)}
GAP_REGIMES = {"none": (0.0, 0.0), "gapped": (0.1, 0.3)}
MATCHED_MODEL = {"brownian": "brownian", "directed": "directed", "confined": "confined"}
RHO_SUCCESS, RHO_FAILURE = 0.5, 0.3
FITTERS = (("brownian", fit_brownian), ("directed", fit_directed), ("confined", fit_confined))
QUALITY_KEEP = ("track_status", "n_observations", "n_increments", "gap_fraction", "max_gap_frames",
                "step_kurtosis", "cve_status", "cve_reduced_noise")


def conditions() -> list[dict[str, Any]]:
    out = []
    for n in LENGTHS:
        for nk, nr in NOISE_REGIMES.items():
            for gk, gr in GAP_REGIMES.items():
                out.append({"name": f"n{n:03d}_noise-{nk}_gaps-{gk}", "n_frames": n, "noise": nk,
                            "reduced_noise_range": nr, "gaps": gk, "p_missing_range": gr})
    return out


def run_config(args: argparse.Namespace) -> dict[str, Any]:
    return {"experiment": "m3_identifiability", "root_seed": args.root_seed, "replicates": args.replicates,
            "tracks_per_class_per_shard": args.tracks_per_class, "conditions": conditions(),
            "fit_config": MechanisticFitConfig().__dict__ if hasattr(MechanisticFitConfig(), "__dict__") else str(MechanisticFitConfig()),
            "rho_success": RHO_SUCCESS, "rho_failure": RHO_FAILURE}


def shard_config(cond: dict[str, Any], c_idx: int, rep: int, args: argparse.Namespace) -> BenchmarkV2Config:
    seed = int(np.random.SeedSequence([args.root_seed, c_idx, rep]).generate_state(1)[0])
    return BenchmarkV2Config(tracks_per_class=args.tracks_per_class, base_seed=seed,
                             n_frames_range=(cond["n_frames"], cond["n_frames"]),
                             reduced_noise_range=cond["reduced_noise_range"],
                             p_missing_range=cond["p_missing_range"],
                             start_track_id=c_idx * 1_000_000 + rep * 10_000 + 1)


def _peak_rss_mb() -> float | None:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: kB
    except ImportError:
        return None


def process_shard(cond: dict[str, Any], c_idx: int, rep: int, args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    bcfg = shard_config(cond, c_idx, rep, args)
    obs, gt = generate_benchmark_v2(bcfg)
    fcfg = MechanisticFitConfig()
    rows = []
    for tid, g in obs.groupby("track_id", sort=True):  # observed columns only from here on
        f, x, y, t = (g[c].to_numpy() for c in ("frame", "x", "y", "time"))
        row: dict[str, Any] = {"track_id": int(tid)}
        q = track_quality(f, x, y, t)
        row.update({f"q_{k}": q.get(k) for k in QUALITY_KEEP})
        try:
            inc = increments_from_track(f, x, y, t)
        except Exception as exc:  # recorded, never hidden
            row["increments_error"] = repr(exc)[:200]
            rows.append(row)
            continue
        for name, fitter in FITTERS:
            try:
                fit = fitter(inc, fcfg)
                res = assess_fit(inc, fit, fcfg)
                row.update(res.flat(name))
                row[f"{name}_loglik"] = fit.loglik
            except Exception as exc:
                row[f"{name}_fit_status"] = "exception"
                row[f"{name}_error"] = repr(exc)[:200]
        rows.append(row)
    diag = pd.DataFrame(rows)
    # Ground truth is merged after all diagnostics are computed, for evaluation only.
    truth = gt[["track_id", "nominal_label", "realised_label", "D", "sigma", "reduced_noise", "n_frames"]].rename(
        columns=lambda c: c if c == "track_id" else f"truth_{c}")
    out = diag.merge(truth, on="track_id", how="left", validate="one_to_one")
    out.insert(1, "condition", cond["name"])
    out.insert(2, "replicate", rep)
    out["split"] = np.where(out["track_id"] % 2 == 0, "calibration", "heldout")
    meta = {"condition": cond["name"], "replicate": rep, "base_seed": bcfg.base_seed,
            "seconds": round(time.time() - t0, 2), "peak_rss_mb": _peak_rss_mb()}
    return out, meta


def _worker(job):
    cond, c_idx, rep, args = job
    return cond["name"], rep, *process_shard(cond, c_idx, rep, args)


def cmd_run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    store = ShardStore(out, run_config(args))
    prov = out / "provenance_runs.jsonl"
    with open(prov, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(collect_provenance(SOURCE_FILES), default=str) + "\n")
    done = set(store.completed())
    jobs = [(c, i, r, args) for i, c in enumerate(conditions()) for r in range(args.replicates)
            if f"{c['name']}_rep{r:02d}" not in done]
    if args.max_shards is not None:
        jobs = jobs[: args.max_shards]
    print(f"{len(done)} shards already complete; running {len(jobs)}", flush=True)
    if args.n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            for name, rep, frame, meta in ex.map(_worker, jobs):
                store.write(f"{name}_rep{rep:02d}", frame, meta)
                print(f"done {name} rep{rep} {meta['seconds']}s", flush=True)
    else:
        for job in jobs:
            name, rep, frame, meta = _worker(job)
            store.write(f"{name}_rep{rep:02d}", frame, meta)
            print(f"done {name} rep{rep} {meta['seconds']}s", flush=True)


# ---------------------------------------------------------------------------
# Summary (ground truth used here only)
# ---------------------------------------------------------------------------


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic) if len(a) >= 5 else math.nan


def _oracle_rho(se: np.ndarray, rng: np.random.Generator, reps: int = 200) -> float:
    """Expected rho if errors were exactly N(0, SE^2): the ceiling the metric can reach given these SEs."""
    if len(se) < 5:
        return math.nan
    return float(np.mean([_spearman(se, np.abs(se * rng.standard_normal(len(se)))) for _ in range(reps)]))


def matched_table(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for cls, model in MATCHED_MODEL.items():
        sub = df[df["truth_nominal_label"] == cls]
        cols = {f"{model}_{k}": k for k in ("fit_status", "matrix_status", "D_estimate", "D_se", "D_status", "D_conditional", "sigma_status")}
        cols = {k: v for k, v in cols.items() if k in sub.columns}
        t = sub[["track_id", "condition", "split", "truth_D", "truth_nominal_label", "q_n_observations"] + list(cols)].rename(columns=cols)
        t["model"] = model
        parts.append(t)
    m = pd.concat(parts, ignore_index=True)
    m["abs_log_err"] = np.abs(np.log(m["D_estimate"].astype(float)) - np.log(m["truth_D"].astype(float)))
    return m


def summarize_group(g: pd.DataFrame, rng: np.random.Generator, k95: float | None) -> dict[str, Any]:
    n = len(g)
    failed = g["fit_status"].isin(["fit_failed", "exception"]) | g["fit_status"].isna()
    usable = g[~failed & np.isfinite(g["D_se"].astype(float)) & np.isfinite(g["abs_log_err"])]
    se, err = usable["D_se"].to_numpy(float), usable["abs_log_err"].to_numpy(float)
    out = {"n_tracks": n, "fit_failed_rate": float(failed.mean()) if n else math.nan,
           "not_converged_rate": float((g["fit_status"] == "not_converged").mean()) if n else math.nan,
           "D_nonfinite_se_rate": float((~np.isfinite(g["D_se"].astype(float))).mean()) if n else math.nan,
           "D_at_bound_rate": float((g["D_status"] == "at_bound").mean()) if n else math.nan,
           "D_weak_rate": float((g["D_status"] == "weakly_identified").mean()) if n else math.nan,
           "D_conditional_rate": float(g["D_conditional"].astype(bool).mean()) if n else math.nan,
           "sigma_not_identified_rate": float((g["sigma_status"] != "identified").mean()) if n else math.nan,
           "n_usable": len(usable), "spearman_rho": _spearman(se, err), "oracle_rho": _oracle_rho(se, rng),
           "wald95_coverage": float(np.mean(err <= 1.96 * se)) if len(se) else math.nan,
           "median_se": float(np.median(se)) if len(se) else math.nan,
           "median_abs_log_err": float(np.median(err)) if len(err) else math.nan}
    if k95 is not None and len(se):
        out["calibrated_coverage"] = float(np.mean(err <= k95 * se))
    return out


def cmd_summarize(args: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    store = ShardStore(out, run_config(args))
    sdir = out / f"summary_{time.strftime('%Y%m%dT%H%M%S')}"
    sdir.mkdir()
    df = store.read_all()
    if df.empty:
        raise SystemExit("no completed shards")
    rng = np.random.default_rng(0)
    m = matched_table(df)
    cal = m[(m.split == "calibration") & np.isfinite(m.D_se.astype(float)) & np.isfinite(m.abs_log_err)]
    k95 = float(np.quantile(cal.abs_log_err / cal.D_se.astype(float), 0.95)) if len(cal) else None
    held = m[m.split == "heldout"]
    overall = summarize_group(held, rng, k95)
    usable = held[np.isfinite(held.D_se.astype(float)) & np.isfinite(held.abs_log_err)]
    boots = []
    for _ in range(1000):
        idx = rng.integers(0, len(usable), len(usable))
        boots.append(_spearman(usable.D_se.to_numpy(float)[idx], usable.abs_log_err.to_numpy(float)[idx]))
    overall["spearman_rho_ci95"] = [float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))]
    rho = overall["spearman_rho"]
    overall["decision"] = ("informative" if rho >= RHO_SUCCESS else "not_informative" if rho < RHO_FAILURE else "inconclusive")
    overall["calibration_multiplier_k95"] = k95
    overall["n_conditions_complete"] = int(df.condition.nunique())
    overall["n_conditions_total"] = len(conditions())
    rows = []
    for (cond, model), g in held.groupby(["condition", "model"]):
        rows.append({"condition": cond, "model": model, **summarize_group(g, rng, k95)})
    by = pd.DataFrame(rows)
    by.to_csv(sdir / "by_condition_model.csv", index=False)
    meta = pd.DataFrame([json.loads((store.shard_dir / f"{n}.done.json").read_text()) | {"shard": n} for n in store.completed()])
    meta.to_csv(sdir / "shard_runtime.csv", index=False)
    overall["total_shard_seconds"] = float(meta.seconds.sum())
    overall["max_peak_rss_mb"] = float(meta.peak_rss_mb.max()) if meta.peak_rss_mb.notna().any() else None
    write_json_atomic(sdir / "overall_heldout.json", overall)
    write_json_atomic(sdir / "provenance.json", collect_provenance(SOURCE_FILES))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for ax, (nk, _) in zip(axes, NOISE_REGIMES.items()):
        s = usable[usable.condition.str.contains(f"noise-{nk}_")]
        ax.loglog(s.D_se.astype(float), s.abs_log_err.clip(lower=1e-6), ".", ms=2, alpha=0.4)
        ax.plot([1e-3, 1e2], [1e-3, 1e2], "k--", lw=0.8)
        ax.set_title(f"noise {nk}: rho={_spearman(s.D_se.to_numpy(float), s.abs_log_err.to_numpy(float)):.2f}")
        ax.set_xlabel("Fisher SE(log D)")
    axes[0].set_ylabel("|log D_hat - log D_true| (held-out)")
    fig.tight_layout()
    fig.savefig(sdir / "se_vs_error.png", dpi=130)
    print(json.dumps(overall, indent=2, default=str))
    print(f"written to {sdir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("run", "summarize"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--root-seed", type=int, default=20270301)
    ap.add_argument("--replicates", type=int, default=4)
    ap.add_argument("--tracks-per-class", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--max-shards", type=int, default=None, help="process at most this many new shards")
    args = ap.parse_args()
    cmd_run(args) if args.command == "run" else cmd_summarize(args)


if __name__ == "__main__":
    main()
