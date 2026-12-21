"""Milestone 2 diagnostics: reproduce and explain the Phase 3.3 profile-likelihood failures.

For each requested track this script

1. rebuilds the track's observed increments and the archived point estimates exactly as the
   Phase 3.3 runner did (same archive, same seeds, same checks on truth and log-likelihood);
2. reruns the committed ``profile_interval`` with an instrumented profiler that logs every
   evaluation (psi, warm start used, optimum found from each start, value returned);
3. evaluates an independent dense-grid profile with a multi-start nuisance optimisation that has
   no memory between grid points;
4. writes machine-readable logs and a per-track summary to a NEW output directory.

Read only with respect to historical outputs. Usage (PowerShell, repository root):

    .\\.venv\\Scripts\\python.exe examples\\diagnose_profile_failures.py `
        --zip results\\archive\\m3_identifiability_run1\\m3_identifiability_run1-20261217T131425Z-1-001.zip `
        --run-dir D:\\Downloads\\phase3_3_B200_extract\\phase3_3_full_B200 `
        --out results\\milestone2_profile_diagnostics_v1
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import sys
import time
import types

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
import src.evaluation.profile_bootstrap as pb  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track  # noqa: E402
from src.simulation.benchmark_v2 import generate_benchmark_v2  # noqa: E402
import run_m3_identifiability as m3  # noqa: E402
import run_phase3_3_interval_validation as p33  # noqa: E402

SOURCES = ["examples/diagnose_profile_failures.py", "src/evaluation/profile_bootstrap.py",
           "examples/run_phase3_3_interval_validation.py", "src/physics/gaussian_models.py"]


def load_tracks(zpath: Path, wanted: pd.DataFrame) -> dict[int, dict]:
    """Rebuild increments and archived estimates for the wanted tracks (columns track_id, condition, replicate)."""
    z, root, run_cfg = p33._archive(zpath)
    jobs = {name: (c_idx, cond, rep) for c_idx, cond, rep, name in p33.shard_jobs(run_cfg, None)}
    out = {}
    for (cond_name, rep), grp in wanted.groupby(["condition", "replicate"]):
        name = f"{cond_name}_rep{int(rep):02d}"
        c_idx, cond, rep_i = jobs[name]
        done = json.loads(z.read(f"{root}shards/{name}.done.json"))
        saved = pd.read_csv(io.BytesIO(z.read(f"{root}shards/{name}.csv"))).set_index("track_id")
        args = types.SimpleNamespace(root_seed=run_cfg["root_seed"], tracks_per_class=run_cfg["tracks_per_class_per_shard"])
        bcfg = m3.shard_config(cond, c_idx, rep_i, args)
        if bcfg.base_seed != done["base_seed"]:
            raise RuntimeError(f"{name}: seed mismatch")
        obs, gt = generate_benchmark_v2(bcfg)
        gt = gt.set_index("track_id")
        for tid in grp.track_id:
            r, t = saved.loc[tid], gt.loc[tid]
            if not (math.isclose(float(t.D), float(r.truth_D), rel_tol=1e-12)):
                raise RuntimeError(f"{tid}: regenerated truth differs from archive")
            g = obs[obs.track_id == tid].sort_values("frame")
            inc = increments_from_track(g.frame.to_numpy(), g.x.to_numpy(), g.y.to_numpy(), g.time.to_numpy())
            cls = r.truth_nominal_label
            if cls == "brownian":
                params = {"D": r.brownian_D_estimate, "sigma": r.brownian_sigma_estimate}
            elif cls == "directed":
                params = {"D": r.directed_D_estimate, "sigma": r.directed_sigma_estimate,
                          "v": (r.directed_vx_estimate, r.directed_vy_estimate)}
            else:
                params = {"D": r.confined_D_estimate, "kappa": r.confined_kappa_estimate, "sigma": r.confined_sigma_estimate,
                          "a": (r.confined_ax_estimate, r.confined_ay_estimate)}
            params = {k: (tuple(float(x) for x in v) if isinstance(v, tuple) else float(v)) for k, v in params.items()}
            ll_here = pb.loglik(inc, cls, math.log(params["D"]), pb.nuisance_of(cls, params))
            if not math.isclose(ll_here, float(r[f"{cls}_loglik"]), rel_tol=p33.LOGLIK_RTOL, abs_tol=1e-6):
                raise RuntimeError(f"{tid}: archived log-likelihood not reproduced")
            out[int(tid)] = {"inc": inc, "cls": cls, "params": params, "log_D_true": math.log(float(t.D)),
                             "condition": cond_name, "n_obs": int(len(g))}
    return out


class LoggingProfiler(pb._Profiler):
    """The committed _Profiler, unchanged in behaviour, recording every evaluation."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.log: list[dict] = []
        self.phase = "init"

    def __call__(self, psi: float) -> float:
        warm_in = self.warm.copy()
        rec = {"call": self.n + 1, "phase": self.phase, "psi": float(psi), "warm_in": warm_in.tolist()}
        vals = []
        for label, x0 in (("warm", self.warm), ("fitted", self.nuis0)):
            def negll(th, psi=psi):
                v = pb.loglik(self.inc, self.model, psi, th)
                return -v if math.isfinite(v) else 1e300
            r = minimize(negll, x0, method="L-BFGS-B", bounds=self.bounds, options={"maxiter": self.cfg.maxiter})
            vals.append((label, -float(r.fun), bool(r.success), int(r.nit)))
            rec[f"l_from_{label}"] = -float(r.fun)
            rec[f"conv_from_{label}"] = bool(r.success)
        out = super().__call__(psi)  # identical computation; the value actually used by profile_interval
        rec["l_returned"] = out
        rec["warm_out"] = self.warm.tolist()
        self.log.append(rec)
        return out


def run_logged_profile(inc, cls, params, cfg):
    """profile_interval with the committed algorithm, but using LoggingProfiler and recording the search phase."""
    orig = pb._Profiler
    holder = {}

    class _P(LoggingProfiler):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder["p"] = self

    pb._Profiler = _P
    orig_brentq = pb.brentq

    def brentq_logged(f, a, b, **kw):
        holder["p"].phase = "brentq"
        try:
            return orig_brentq(f, a, b, **kw)
        finally:
            holder["p"].phase = "search"

    pb.brentq = brentq_logged
    try:
        res = pb.profile_interval(inc, cls, params, cfg)
    finally:
        pb._Profiler, pb.brentq = orig, orig_brentq
    return res, holder["p"].log


def dense_profile(inc, cls, params, cfg, psis, n_starts=8, seed=0):
    """Memoryless multi-start profile: each psi uses the fitted nuisance plus random starts inside the bounds."""
    bounds = pb.nuisance_bounds(cls, cfg)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    nu0 = np.clip(pb.nuisance_of(cls, params), lo, hi)
    rng = np.random.default_rng(seed)
    starts = [nu0] + [lo + rng.random(lo.size) * (hi - lo) for _ in range(n_starts - 1)]
    rows = []
    for psi in psis:
        best = -math.inf
        for x0 in starts:
            def negll(th, psi=psi):
                v = pb.loglik(inc, cls, psi, th)
                return -v if math.isfinite(v) else 1e300
            r = minimize(negll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": cfg.maxiter})
            if r.fun < 1e299:
                best = max(best, -float(r.fun))
        rows.append({"psi": float(psi), "l_dense": best})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path, help="historical Phase 3.3 run directory (read only)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--track", type=int, action="append", help="restrict to these track ids")
    ap.add_argument("--grid-points", type=int, default=81)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; outputs are never overwritten")
    shards = [f for f in (args.run_dir / "shards").glob("*.csv") if not f.name.endswith("__replicates.csv")]
    hist = pd.concat([pd.read_csv(f) for f in shards], ignore_index=True)
    if args.track:
        fails = hist[hist.track_id.isin(args.track)]
        if len(fails) != len(set(args.track)):
            raise SystemExit("some requested tracks are not in the historical run")
    else:
        fails = hist[hist.profile_status != "ok"]
    cfg = MechanisticFitConfig()
    t0 = time.time()
    tracks = load_tracks(args.zip, fails[["track_id", "condition", "replicate"]])
    args.out.mkdir(parents=True)
    summary, evals = [], []
    for _, f in fails.iterrows():
        tr = tracks[int(f.track_id)]
        inc, cls, params = tr["inc"], tr["cls"], tr["params"]
        t1 = time.time()
        res, log = run_logged_profile(inc, cls, params, cfg)
        for rec in log:
            evals.append({"track_id": int(f.track_id), **{k: v for k, v in rec.items() if not k.startswith("warm")},
                          "warm_in": json.dumps(rec["warm_in"]), "warm_out": json.dumps(rec["warm_out"])})
        target = res.l_hat - pb.CHI2_1_95 / 2
        psi_hat = math.log(params["D"])
        lo_g = psi_hat - 3.0 if math.isnan(res.lower) else min(res.lower, psi_hat) - 1.0
        hi_g = psi_hat + 4.0
        grid = np.linspace(lo_g, hi_g, args.grid_points)
        dense = dense_profile(inc, cls, params, cfg, grid)
        dense["track_id"] = int(f.track_id)
        dense["above_target"] = dense.l_dense > target
        dense.to_csv(args.out / f"dense_profile_{int(f.track_id)}.csv", index=False, lineterminator="\n")
        above = dense[dense.psi >= psi_hat]
        cross = above[~above.above_target]
        dense_upper = float(cross.psi.iloc[0]) if len(cross) else math.nan
        brentq_calls = [r for r in log if r["phase"] == "brentq"]
        summary.append({
            "track_id": int(f.track_id), "class": cls, "condition": tr["condition"], "n_obs": tr["n_obs"],
            "historical_lower_status": f.profile_lower_status, "historical_upper_status": f.profile_upper_status,
            "replay_lower_status": res.lower_status, "replay_upper_status": res.upper_status,
            "replay_lower": res.lower, "replay_upper": res.upper, "psi_hat": psi_hat, "log_D_true": tr["log_D_true"],
            "l_hat": res.l_hat, "target": target, "n_evals": res.n_evals, "n_brentq_evals": len(brentq_calls),
            "max_l_gain_warm_vs_fitted": max((abs(r["l_from_warm"] - r["l_from_fitted"]) for r in log), default=math.nan),
            "dense_upper_first_grid_below_target": dense_upper,
            "dense_grid_step": float(grid[1] - grid[0]), "seconds": time.time() - t1})
    pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(evals).to_csv(args.out / "profile_evaluations.csv", index=False, lineterminator="\n")
    write_json_atomic(args.out / "provenance.json", {"experiment": "milestone2_profile_diagnostics",
                                                     "provenance": collect_provenance(SOURCES), "zip": str(args.zip),
                                                     "run_dir": str(args.run_dir), "tracks": [int(t) for t in fails.track_id],
                                                     "grid_points": args.grid_points, "seconds": time.time() - t0})
    print(pd.DataFrame(summary)[["track_id", "class", "historical_upper_status", "replay_upper_status", "replay_lower_status",
                                 "n_brentq_evals", "max_l_gain_warm_vs_fitted", "seconds"]].to_string())
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
