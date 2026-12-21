"""Phase 3.3: profile-likelihood and parametric-bootstrap intervals vs fitted-point Fisher (Wald).

Held-out matched-model tracks (oracle model selection: brownian->M1, directed->M2,
confined->M3) of the Milestone 3 archive. Tracks are regenerated deterministically from the
recorded shard seeds; each regenerated shard must match the archive (seed, truth, observation
counts, and the log-likelihood at the archived estimates).

Subcommands:
  run        resumable, one output shard per archive shard (ShardStore). Options:
             --max-shards, --tracks-per-shard (subsample, deterministic), --n-boot, --n-jobs
  summarize  coverage, width, asymmetry, status rates and strata; writes a timestamped summary_* folder

Settings fixed before evaluation: chi2_1(0.95) profile threshold, percentile bootstrap as
primary (basic as secondary), MIN_BOOT_SUCCESS = 20, MAX_BOOT_FAIL_FRAC = 0.10. Nothing is tuned.
Ground truth (D_true) is used only to score coverage in ``summarize``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
import types
import zipfile

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.data.run_provenance import ShardStore, collect_provenance, sha256_file, write_json_atomic  # noqa: E402
from src.evaluation.profile_bootstrap import (  # noqa: E402
    CHI2_1_95, MAX_BOOT_FAIL_FRAC, MIN_BOOT_SUCCESS, loglik, nuisance_of, parametric_bootstrap, profile_interval,
)
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track  # noqa: E402
from src.simulation.benchmark_v2 import generate_benchmark_v2  # noqa: E402
import run_m3_identifiability as m3  # noqa: E402

MATCHED = ("brownian", "directed", "confined")
BOOT_ROOT_SEED = 20270333
Z95 = 1.959964
LOGLIK_RTOL = 1e-6
BOUND_TOL = 1e-3  # log-space tolerance for "at the D bound" (as in src/evaluation/profile_bootstrap.py)
SOURCES = ["examples/run_phase3_3_interval_validation.py", "src/evaluation/profile_bootstrap.py",
           "src/physics/gaussian_models.py", "src/reliability/identifiability.py", "src/simulation/benchmark_v2.py",
           "examples/run_m3_identifiability.py", "tests/test_profile_bootstrap.py"]


def _archive(zpath: Path):
    z = zipfile.ZipFile(zpath)
    root = z.namelist()[0].split("/")[0] + "/"
    return z, root, json.loads(z.read(root + "run_config.json"))


def shard_jobs(run_cfg: dict, max_shards: int | None, stride: int = 1) -> list[tuple[int, dict, int, str]]:
    conds = m3.conditions()
    if [c["name"] for c in conds] != [c["name"] for c in run_cfg["conditions"]]:
        raise SystemExit("runner condition list differs from archived run_config")
    jobs = [(i, c, r, f"{c['name']}_rep{r:02d}") for i, c in enumerate(conds) for r in range(run_cfg["replicates"])]
    jobs = jobs[::stride]
    return jobs[:max_shards] if max_shards else jobs


def replicate_frame(track_id: int, br, logd_star: np.ndarray) -> pd.DataFrame:
    """One row per requested bootstrap replicate. All per-replicate fields must have length n_requested."""
    cols = {"outcome": br.replicate_outcome, "log_D_star": logd_star, "log_sigma_star": br.replicate_log_sigma,
            "converged": br.replicate_converged}
    bad = {k: len(v) for k, v in cols.items() if len(v) != br.n_requested}
    if bad:
        raise RuntimeError(f"track {track_id}: per-replicate fields misaligned with n_requested={br.n_requested}: {bad}")
    return pd.DataFrame({"track_id": track_id, "replicate": np.arange(br.n_requested), **cols})


def process_shard(job, zpath: str, n_boot: int, tracks_per_shard: int | None) -> tuple[str, pd.DataFrame, pd.DataFrame, dict]:
    c_idx, cond, rep, name = job
    t0 = time.time()
    z, root, run_cfg = _archive(Path(zpath))
    done = json.loads(z.read(f"{root}shards/{name}.done.json"))
    saved = pd.read_csv(io.BytesIO(z.read(f"{root}shards/{name}.csv"))).set_index("track_id")
    args = types.SimpleNamespace(root_seed=run_cfg["root_seed"], tracks_per_class=run_cfg["tracks_per_class_per_shard"])
    bcfg = m3.shard_config(cond, c_idx, rep, args)
    if bcfg.base_seed != done["base_seed"]:
        raise RuntimeError(f"{name}: seed mismatch")
    obs, gt = generate_benchmark_v2(bcfg)
    gt = gt.set_index("track_id")
    s = saved.loc[gt.index]
    if not (np.allclose(gt.D, s.truth_D, rtol=1e-12, atol=0) and np.allclose(gt.sigma, s.truth_sigma, rtol=1e-12, atol=0)
            and (obs.groupby("track_id").size().reindex(gt.index).to_numpy() == s.q_n_observations.to_numpy()).all()):
        raise RuntimeError(f"{name}: regenerated truth/observations differ from archive")
    held = s[(s.split == "heldout") & s.truth_nominal_label.isin(MATCHED)].index.to_numpy()
    if tracks_per_shard:
        held = np.sort(np.random.default_rng([BOOT_ROOT_SEED, c_idx, rep]).choice(held, min(tracks_per_shard, len(held)), replace=False))
    cfg = MechanisticFitConfig()
    rows, rep_rows = [], []
    obs_by = {k: g for k, g in obs.groupby("track_id")}
    for tid in held:
        r, g, t = s.loc[tid], obs_by[tid], gt.loc[tid]
        cls = r.truth_nominal_label
        inc = increments_from_track(g.frame.to_numpy(), g.x.to_numpy(), g.y.to_numpy(), g.time.to_numpy())
        if cls == "brownian":
            params = {"D": r.brownian_D_estimate, "sigma": r.brownian_sigma_estimate}
        elif cls == "directed":
            params = {"D": r.directed_D_estimate, "sigma": r.directed_sigma_estimate, "v": (r.directed_vx_estimate, r.directed_vy_estimate)}
        else:
            params = {"D": r.confined_D_estimate, "kappa": r.confined_kappa_estimate, "sigma": r.confined_sigma_estimate,
                      "a": (r.confined_ax_estimate, r.confined_ay_estimate)}
        params = {k: (tuple(float(x) for x in v) if isinstance(v, tuple) else float(v)) for k, v in params.items()}
        ll_here = loglik(inc, cls, math.log(params["D"]), nuisance_of(cls, params))
        ll_saved = float(r[f"{cls}_loglik"])
        if not math.isclose(ll_here, ll_saved, rel_tol=LOGLIK_RTOL, abs_tol=1e-6):
            raise RuntimeError(f"{name}/{tid}: log-likelihood at archived estimates differs ({ll_here} vs {ll_saved})")
        psi = math.log(params["D"])
        se = float(r[f"{cls}_D_se"])
        row = {"track_id": int(tid), "class": cls, "condition": r.condition, "replicate": int(r.replicate),
               "n_frames": int(t.n_frames), "n_observations": int(r.q_n_observations),
               "log_D_hat": psi, "log_D_true": math.log(float(t.D)), "sigma_hat": params["sigma"],
               "saved_D_status": r[f"{cls}_D_status"],
               "saved_D_conditional": str(r[f"{cls}_D_conditional"]).lower() == "true",
               "fisher_se": se, "loglik_saved": ll_saved, "loglik_recomputed": ll_here}
        if math.isfinite(se):
            row.update(fisher_lower=psi - Z95 * se, fisher_upper=psi + Z95 * se, fisher_status="closed")
        else:
            row.update(fisher_lower=-math.inf, fisher_upper=math.inf,
                       fisher_status="infinite_non_identifiable" if math.isinf(se) else "not_computable")
        t1 = time.time()
        try:
            pr = profile_interval(inc, cls, params, cfg)
            row.update(profile_lower=pr.lower, profile_upper=pr.upper, profile_lower_status=pr.lower_status,
                       profile_upper_status=pr.upper_status, profile_status=pr.status, profile_l_hat=pr.l_hat,
                       profile_fit_suboptimal=pr.fit_suboptimal, profile_nonmonotone=pr.nonmonotone, profile_n_evals=pr.n_evals)
        except Exception as exc:  # recorded, never hidden
            row.update(profile_status="exception", profile_error=repr(exc)[:200])
        row["profile_seconds"] = time.time() - t1
        t2 = time.time()
        seed = int(np.random.SeedSequence([BOOT_ROOT_SEED, int(tid)]).generate_state(1)[0])
        br, logd_star = parametric_bootstrap(inc, cls, params, n_boot, seed, cfg)
        rep_rows.append(replicate_frame(int(tid), br, logd_star))
        row.update(boot_status=br.status, boot_n_requested=br.n_requested, boot_n_success=br.n_success,
                   boot_n_failed=br.n_failed, boot_n_D_at_lower_bound=br.n_D_at_lower_bound,
                   boot_n_D_at_upper_bound=br.n_D_at_upper_bound, boot_n_sigma_at_lower_bound=br.n_sigma_at_lower_bound,
                   boot_n_not_converged=br.n_not_converged, boot_lower=br.lower, boot_upper=br.upper,
                   boot_basic_lower=br.basic_lower, boot_basic_upper=br.basic_upper, boot_median_log_d=br.median_log_d,
                   boot_seed=seed, boot_failure_messages=" | ".join(br.failure_messages))
        row["boot_seconds"] = time.time() - t2
        rows.append(row)
    meta = {"shard": name, "base_seed": bcfg.base_seed, "n_tracks": len(rows), "seconds": round(time.time() - t0, 2)}
    reps = pd.concat(rep_rows, ignore_index=True) if rep_rows else pd.DataFrame()
    return name, pd.DataFrame(rows), reps, meta


def run_config(args) -> dict:
    return {"experiment": "phase3_3_interval_validation", "archive_sha256": args.archive_sha256, "n_boot": args.n_boot,
            "tracks_per_shard": args.tracks_per_shard, "shard_stride": args.shard_stride, "boot_root_seed": BOOT_ROOT_SEED, "chi2": CHI2_1_95,
            "min_boot_success": MIN_BOOT_SUCCESS, "max_boot_fail_frac": MAX_BOOT_FAIL_FRAC,
            "primary_bootstrap_interval": "percentile", "model_selection": "oracle (true class)"}


def cmd_run(args) -> None:
    zpath = Path(args.zip)
    args.archive_sha256 = sha256_file(zpath)
    _, _, run_cfg = _archive(zpath)
    store = ShardStore(args.out, run_config(args))
    with open(Path(args.out) / "provenance_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(collect_provenance(SOURCES), default=str) + "\n")
    done = set(store.completed())
    jobs = [j for j in shard_jobs(run_cfg, args.max_shards, args.shard_stride) if j[3] not in done]
    print(f"{len(done)} shards complete; running {len(jobs)}", flush=True)
    work = [(j, str(zpath), args.n_boot, args.tracks_per_shard) for j in jobs]
    if args.n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            for res in ex.map(_call, work):
                _store(store, *res)
    else:
        for w in work:
            _store(store, *_call(w))


def _store(store: ShardStore, name: str, frame: pd.DataFrame, reps: pd.DataFrame, meta: dict) -> None:
    """Replicates are written first, then the main shard. Only the main shard marks completion, and
    rerun skipping keys on it. If a crash left the replicate shard complete without its main shard, the
    deterministic recomputation must reproduce the replicate file byte for byte; otherwise this stops."""
    rep_name = f"{name}__replicates"
    if store.is_complete(rep_name):
        stored = json.loads((store.shard_dir / f"{rep_name}.done.json").read_text())["sha256"]
        new = hashlib.sha256(reps.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        if new != stored:
            raise RuntimeError(f"{rep_name}: recomputed replicates differ from the completed shard")
    else:
        store.write(rep_name, reps, {"shard": name, "rows": len(reps)})
    store.write(name, frame, meta)
    print(f"done {name} {meta['n_tracks']} tracks {meta['seconds']}s", flush=True)


def _call(w):
    return process_shard(*w)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

METHODS = {"fisher_wald": ("fisher_lower", "fisher_upper"), "profile": ("profile_lower", "profile_upper"),
           "bootstrap_percentile": ("boot_lower", "boot_upper"), "bootstrap_basic": ("boot_basic_lower", "boot_basic_upper")}


def interval_category(df: pd.DataFrame, method: str) -> pd.Series:
    if method == "fisher_wald":
        return df.fisher_status
    if method == "profile":
        cat = np.where(df.profile_status != "ok", "not_computable",
                       np.where((df.profile_lower_status == "open_at_bound") | (df.profile_upper_status == "open_at_bound"),
                                "open_at_bound", "closed"))
        return pd.Series(cat, index=df.index)
    # An end at the D bound (because >= 2.5% of replicates hit the bound) means the interval is open
    # there; this is classed like an open profile end, not as a closed but very wide interval. The rule
    # was fixed after the smoke test and before any full run. For the basic interval, the reflected end
    # is uninformative in the same cases, so the same flag is used.
    lb, ub = (math.log(b) for b in MechanisticFitConfig().d_bounds)
    open_end = (df.boot_lower <= lb + BOUND_TOL) | (df.boot_upper >= ub - BOUND_TOL)
    ok = df.boot_status.isin(["ok", "unreliable_failures"])
    cat = np.where(~ok, "not_computable",
                   np.where(open_end, "open_at_bound",
                            np.where(df.boot_status == "unreliable_failures", "closed_unreliable", "closed")))
    return pd.Series(cat, index=df.index)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p, z = k / n, 1.959964
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize_methods(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    groups = df.groupby(keys) if keys else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        for m, (lo, hi) in METHODS.items():
            cat = interval_category(g, m)
            defined = cat != "not_computable"
            covered = (g[lo] <= g.log_D_true) & (g.log_D_true <= g[hi])
            closed = cat.isin(["closed", "closed_unreliable"])
            width = (g[hi] - g[lo])[closed]
            up, dn = (g[hi] - g.log_D_hat)[closed], (g.log_D_hat - g[lo])[closed]
            pos = (up > 0) & (dn > 0)
            asym = np.log(up[pos] / dn[pos])  # log(upper arm / lower arm); 0 = symmetric
            k, n = int(covered[defined].sum()), int(defined.sum())
            kc, nc = int(covered[closed].sum()), int(closed.sum())
            ci = wilson(k, n)
            rows.append({**dict(zip(keys, key)), "method": m, "n_tracks": len(g),
                         "n_closed": nc, "n_open_or_infinite": int((defined & ~closed).sum()),
                         "n_not_computable": int((~defined).sum()), "n_unreliable": int((cat == "closed_unreliable").sum()),
                         "coverage_all_defined": k / n if n else math.nan, "coverage_ci_low": ci[0], "coverage_ci_high": ci[1],
                         "coverage_closed_only": kc / nc if nc else math.nan,
                         "miss_below_rate": float(((g.log_D_true < g[lo]) & defined).sum() / n) if n else math.nan,
                         "miss_above_rate": float(((g.log_D_true > g[hi]) & defined).sum() / n) if n else math.nan,
                         "median_width_closed": float(width.median()) if len(width) else math.nan,
                         "p90_width_closed": float(width.quantile(0.9)) if len(width) else math.nan,
                         "median_log_asymmetry_closed": float(asym.median()) if len(asym) else math.nan})
    return pd.DataFrame(rows)


def cmd_summarize(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    store = ShardStore(out, json.loads((out / "run_config.json").read_text()))
    mains = [n for n in store.completed() if not n.endswith("__replicates")]
    df = pd.concat([pd.read_csv(store.shard_dir / f"{n}.csv") for n in mains], ignore_index=True) if mains else pd.DataFrame()
    if df.empty:
        raise SystemExit("no completed shards")
    parts = df.condition.str.extract(r"noise-(?P<noise>\w+)_gaps-(?P<gaps>\w+)")
    df["noise"], df["gaps"] = parts.noise, parts.gaps
    df["identifiability"] = df.saved_D_status
    sdir = out / f"summary_{time.strftime('%Y%m%dT%H%M%S')}"
    sdir.mkdir()
    tables = {"by_model": ["class"], "by_model_length": ["class", "n_frames"], "by_model_noise": ["class", "noise"],
              "by_model_gaps": ["class", "gaps"], "by_model_identifiability": ["class", "identifiability"],
              "by_model_se_type": ["class", "saved_D_conditional"]}
    res = {k: summarize_methods(df, v) for k, v in tables.items()}
    for k, t in res.items():
        t.to_csv(sdir / f"{k}.csv", index=False)
    common = df[(interval_category(df, "fisher_wald") == "closed") & (interval_category(df, "profile") == "closed")
                & interval_category(df, "bootstrap_percentile").isin(["closed"])]
    summarize_methods(common, ["class"]).to_csv(sdir / "by_model_common_closed_subset.csv", index=False)
    boot = df.groupby("class").agg(n=("track_id", "size"), boot_replicates=("boot_n_requested", "sum"),
                                   boot_failed=("boot_n_failed", "sum"), boot_D_at_lower=("boot_n_D_at_lower_bound", "sum"),
                                   boot_D_at_upper=("boot_n_D_at_upper_bound", "sum"), boot_sigma_at_lower=("boot_n_sigma_at_lower_bound", "sum"),
                                   boot_not_converged=("boot_n_not_converged", "sum"),
                                   tracks_unreliable=("boot_status", lambda s: int((s == "unreliable_failures").sum())),
                                   tracks_not_computable=("boot_status", lambda s: int(s.isin(["not_computable", "simulation_failed"]).sum())),
                                   profile_failed=("profile_status", lambda s: int((s != "ok").sum())),
                                   profile_fit_suboptimal=("profile_fit_suboptimal", "sum"),
                                   profile_nonmonotone=("profile_nonmonotone", "sum"),
                                   profile_seconds_mean=("profile_seconds", "mean"), boot_seconds_mean=("boot_seconds", "mean")).reset_index()
    boot.to_csv(sdir / "failures_boundaries_runtime.csv", index=False)
    write_json_atomic(sdir / "summary.json", {"n_tracks": len(df), "n_shards": len(mains),
                                              "by_model": res["by_model"].to_dict(orient="records"),
                                              "failures": boot.to_dict(orient="records"),
                                              "run_config": json.loads((out / "run_config.json").read_text())})
    write_json_atomic(sdir / "provenance.json", collect_provenance(SOURCES))
    t = res["by_model_length"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for j, cls in enumerate(MATCHED):
        for m in METHODS:
            s = t[(t["class"] == cls) & (t.method == m)].sort_values("n_frames")
            yerr = [(s.coverage_all_defined - s.coverage_ci_low).clip(lower=0), (s.coverage_ci_high - s.coverage_all_defined).clip(lower=0)]
            axes[0, j].errorbar(s.n_frames, s.coverage_all_defined, yerr=yerr, marker="o", capsize=2, label=m)
            axes[1, j].plot(s.n_frames, s.median_width_closed, marker="o", label=m)
        axes[0, j].axhline(0.95, color="k", ls="--", lw=0.7)
        axes[0, j].set_title(f"{cls}: coverage (95% nominal)")
        axes[1, j].set_title(f"{cls}: median width of closed intervals (log D)")
        axes[1, j].set_xscale("log"); axes[1, j].set_xlabel("frames")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(sdir / "coverage_width_by_length.png", dpi=140); plt.close(fig)
    print(res["by_model"].round(3).to_string())
    print(boot.round(3).to_string())
    print(f"written to {sdir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("run", "summarize"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--zip")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--tracks-per-shard", type=int, default=None)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--shard-stride", type=int, default=1, help="take every k-th shard (smoke tests)")
    args = ap.parse_args()
    if args.command == "run":
        if not args.zip:
            raise SystemExit("--zip is required for run")
        cmd_run(args)
    else:
        cmd_summarize(args)


if __name__ == "__main__":
    main()
