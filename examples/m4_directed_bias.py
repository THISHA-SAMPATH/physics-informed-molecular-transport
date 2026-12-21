"""Milestone 4: why percentile-bootstrap intervals for log D undercover on directed tracks.

Hypothesis (written before the run): the MLE of D is biased downwards in short tracks, through two
sources: (i) the boundary trade-off between sigma^2 and D (sigma-hat > 0 absorbs diffusive variance)
and (ii) the degree of freedom used by the fitted drift. A parametric bootstrap that simulates from
the fitted parameters reproduces the bias, so the percentile interval lies about two biases below the
truth, while the basic interval cancels the bias to first order.

Part A (estimator bias; fits only): Brownian and directed tracks, project simulator, fixed D,
crossed n and reduced noise. Fit variants, each its own MLE:
  brownian data: ``full`` (sigma free), ``sigma_known``;
  directed data: ``full`` (drift, sigma free), ``sigma_known``, ``drift_known`` (true drift subtracted,
  then Brownian fit with sigma free), ``both_known``.
Oracle variants are diagnostics only.

Part B (interval methods): directed tracks, sigma and drift free, B parametric bootstrap replicates.
Compares percentile, basic and bias-corrected (BC) percentile intervals and the profile interval on the
same tracks.

    .\\.venv\\Scripts\\python.exe examples\\m4_directed_bias.py --out results\\m4_directed_bias_v1
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.evaluation.interval_reporting import wilson  # noqa: E402
from src.evaluation.profile_bootstrap import parametric_bootstrap  # noqa: E402
from src.evaluation.profile_robust import profile_interval_robust  # noqa: E402
from src.physics.gaussian_models import (MechanisticFitConfig, fit_brownian, fit_directed,  # noqa: E402
                                         increments_from_track)
from src.simulation.models import apply_localization_noise, simulate_directed  # noqa: E402

SOURCES = ["examples/m4_directed_bias.py", "src/evaluation/profile_bootstrap.py", "src/evaluation/profile_robust.py",
           "src/physics/gaussian_models.py", "src/simulation/models.py"]
ROOT_SEED = 20261223
DT = 0.05
D_TRUE = 0.3
PECLET = 4.0
NARROW = 1e-9


def simulate(n: int, x: float, directed: bool, rng: np.random.Generator):
    t_total = (n - 1) * DT
    v = 2.0 * PECLET * math.sqrt(D_TRUE / t_total) if directed else 0.0
    angle = float(rng.uniform(-math.pi, math.pi))
    sigma = math.sqrt(x * D_TRUE * DT)
    pos = simulate_directed(num_observations=n, dt=DT, diffusion_coefficient=D_TRUE, velocity=v, direction_angle=angle,
                            initial_position=(0.0, 0.0), rng=rng)
    obs = apply_localization_noise(pos, sigma, rng)
    frames = np.arange(n)
    inc = increments_from_track(frames, obs[:, 0], obs[:, 1], frames * DT)
    drift = (v * math.cos(angle) * DT, v * math.sin(angle) * DT)
    return inc, sigma, drift


def sigma_fixed(cfg: MechanisticFitConfig, sigma: float) -> MechanisticFitConfig:
    return replace(cfg, sigma_bounds=(sigma * (1 - NARROW), sigma * (1 + NARROW)))


def part_a(args, base) -> pd.DataFrame:
    rows = []
    cells = list(itertools.product(args.lengths, args.reduced_noise, ("brownian", "directed")))
    for c_idx, (n, x, cls) in enumerate(cells):
        for i in range(args.tracks_a):
            rng = np.random.default_rng(np.random.SeedSequence([ROOT_SEED, 0, c_idx, i]))
            inc, sigma, drift = simulate(n, x, cls == "directed", rng)
            no_drift = replace(inc, dx=inc.dx - drift[0] * inc.gaps, dy=inc.dy - drift[1] * inc.gaps)
            variants = {"full": lambda: (fit_brownian if cls == "brownian" else fit_directed)(inc, base),
                        "sigma_known": lambda: (fit_brownian if cls == "brownian" else fit_directed)(inc, sigma_fixed(base, sigma))}
            if cls == "directed":
                variants["drift_known"] = lambda: fit_brownian(no_drift, base)
                variants["both_known"] = lambda: fit_brownian(no_drift, sigma_fixed(base, sigma))
            for v, f in variants.items():
                fit = f()
                rows.append({"part": "A", "class": cls, "n_frames": n, "reduced_noise": x, "rep": i, "variant": v,
                             "sigma_true": sigma, "D_hat": fit.params["D"], "sigma_hat": fit.params["sigma"],
                             "log_D_error": math.log(fit.params["D"] / D_TRUE)})
        print(f"A cell {c_idx + 1}/{len(cells)}", flush=True)
    return pd.DataFrame(rows)


def part_b(args, base) -> pd.DataFrame:
    rows = []
    lt = math.log(D_TRUE)
    cells = list(itertools.product(args.lengths_b, args.reduced_noise))
    for c_idx, (n, x) in enumerate(cells):
        for i in range(args.tracks_b):
            rng = np.random.default_rng(np.random.SeedSequence([ROOT_SEED, 1, c_idx, i]))
            inc, sigma, _ = simulate(n, x, True, rng)
            fit = fit_directed(inc, base)
            params = dict(fit.params)
            ld = math.log(params["D"])
            res, logd = parametric_bootstrap(inc, "directed", params, args.n_boot,
                                             int(np.random.SeedSequence([ROOT_SEED, 2, c_idx, i]).generate_state(1)[0]), base)
            ok = logd[np.isfinite(logd)]
            q_lo, q_hi = np.quantile(ok, [0.025, 0.975])
            frac = (np.sum(ok < ld) + 0.5 * np.sum(ok == ld)) / len(ok)
            z0 = norm.ppf(min(max(frac, 0.5 / len(ok)), 1 - 0.5 / len(ok)))
            bc_lo, bc_hi = np.quantile(ok, [norm.cdf(2 * z0 + norm.ppf(0.025)), norm.cdf(2 * z0 + norm.ppf(0.975))])
            pr = profile_interval_robust(inc, "directed", params, base)
            ints = {"percentile": (q_lo, q_hi), "basic": (2 * ld - q_hi, 2 * ld - q_lo), "bc_percentile": (bc_lo, bc_hi),
                    "profile": (pr.lower, pr.upper)}
            for m, (lo, hi) in ints.items():
                rows.append({"part": "B", "n_frames": n, "reduced_noise": x, "rep": i, "method": m, "lower": lo, "upper": hi,
                             "log_D_hat": ld, "boot_median_shift": float(np.median(ok) - ld), "n_boot_ok": len(ok),
                             "profile_status": pr.status, "covered": bool(lo <= lt <= hi),
                             "miss_below": bool(lt < lo), "miss_above": bool(lt > hi)})
        print(f"B cell {c_idx + 1}/{len(cells)}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--lengths", type=int, nargs="+", default=[10, 20, 35, 120])
    ap.add_argument("--reduced-noise", type=float, nargs="+", default=[0.003, 0.1])
    ap.add_argument("--tracks-a", type=int, default=300)
    ap.add_argument("--lengths-b", type=int, nargs="+", default=[20, 35])
    ap.add_argument("--tracks-b", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; outputs are never overwritten")
    base = MechanisticFitConfig()
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(root_seed=ROOT_SEED, dt=DT, D_true=D_TRUE, peclet=PECLET, fit_config=base.__dict__, gaps="none")
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    t0 = time.time()
    a = part_a(args, base)
    a.to_csv(args.out / "part_a_fits.csv", index=False, lineterminator="\n")
    sa = a.groupby(["class", "n_frames", "reduced_noise", "variant"]).agg(
        n=("log_D_error", "size"), mean_log_D_error=("log_D_error", "mean"), median_log_D_error=("log_D_error", "median"),
        se_mean=("log_D_error", lambda s: s.std(ddof=1) / math.sqrt(len(s))),
        frac_sigma_hat_above_true=("sigma_hat", lambda s: float(np.mean(s > a.loc[s.index, "sigma_true"] * 1.0001))),
        frac_D_at_lower_bound=("D_hat", lambda s: float(np.mean(s <= base.d_bounds[0] * 1.001)))).reset_index()
    sa.to_csv(args.out / "part_a_summary.csv", index=False, lineterminator="\n")
    b = part_b(args, base)
    b.to_csv(args.out / "part_b_intervals.csv", index=False, lineterminator="\n")
    sb = []
    for key, g in b.groupby(["n_frames", "reduced_noise", "method"]):
        k, m = int(g.covered.sum()), len(g)
        lo, hi = wilson(k, m)
        sb.append({**dict(zip(["n_frames", "reduced_noise", "method"], key)), "n": m, "coverage": k / m, "ci_low": lo,
                   "ci_high": hi, "n_miss_below": int(g.miss_below.sum()), "n_miss_above": int(g.miss_above.sum()),
                   "median_width": float(np.median(g.upper - g.lower))})
    sb = pd.DataFrame(sb)
    sb.to_csv(args.out / "part_b_summary.csv", index=False, lineterminator="\n")
    write_json_atomic(args.out / "provenance.json", {"experiment": "m4_directed_bias", "config": config,
                                                     "provenance": collect_provenance(SOURCES), "seconds": time.time() - t0})
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(sa.pivot_table(index=["class", "reduced_noise", "n_frames"], columns="variant", values="mean_log_D_error").round(3))
        print(sb.round(3).to_string())
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
