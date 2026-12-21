"""Milestone 3: controlled experiment on confined (OU) profile-interval undercoverage.

Hypothesis under test (H1): when kappa * dt is not small, the OU positions decorrelate within about
one frame, so localisation noise (white, variance sigma^2) and a fast confined process (near-white,
variance D/kappa) are nearly interchangeable. The likelihood can then trade sigma for (D, kappa),
inflating D-hat. The profile interval for log D, computed with sigma and kappa free, then undercovers
from above (true D below the interval).

Design: tracks simulated with the project's own OU simulator and noise model
(``simulate_confined_ou``, ``apply_localization_noise``), no gaps, D fixed, fully crossed factors:
length n, reduced noise x = sigma^2 / (D dt), and kappa * dt. Three interval variants for each track,
each with its own restricted MLE:

* ``full``: sigma and kappa free (the Phase 3.3 setting);
* ``sigma_known``: sigma fixed at its true value;
* ``kappa_known``: kappa fixed at its true value.

Prediction under H1: full coverage is low when x and kappa*dt are both large and near nominal when either is
small; fixing sigma restores coverage; fixing kappa helps less. The variants with a known parameter
are diagnostic oracles only, not proposed methods.

All profile intervals use ``profile_interval_robust`` (Milestone 2). Outputs go to a new directory.

    .\\.venv\\Scripts\\python.exe examples\\m3_confined_ablation.py --out results\\m3_confined_pilot_v1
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.evaluation.interval_reporting import wilson  # noqa: E402
from src.evaluation.profile_robust import profile_interval_robust  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig, fit_confined, increments_from_track  # noqa: E402
from src.simulation.models import apply_localization_noise, simulate_confined_ou  # noqa: E402

SOURCES = ["examples/m3_confined_ablation.py", "src/evaluation/profile_robust.py", "src/physics/gaussian_models.py",
           "src/simulation/models.py"]
ROOT_SEED = 20261222
DT = 0.05
D_TRUE = 0.3
NARROW = 1e-9  # relative half-width used to fix a parameter through its bounds


def simulate(n: int, x: float, kdt: float, rng: np.random.Generator):
    kappa = kdt / DT
    sigma = math.sqrt(x * D_TRUE * DT)
    pos = simulate_confined_ou(num_observations=n, dt=DT, diffusion_coefficient=D_TRUE, confinement_strength=kappa,
                               confinement_center=(0.0, 0.0), initial_position=(0.0, 0.0), rng=rng)
    obs = apply_localization_noise(pos, sigma, rng)
    frames = np.arange(n)
    return increments_from_track(frames, obs[:, 0], obs[:, 1], frames * DT), kappa, sigma


def interval(inc, cfg):
    fit = fit_confined(inc, cfg)
    pr = profile_interval_robust(inc, "confined", dict(fit.params), cfg)
    return fit, pr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--lengths", type=int, nargs="+", default=[10, 35])
    ap.add_argument("--reduced-noise", type=float, nargs="+", default=[0.03, 3.0])
    ap.add_argument("--kappa-dt", type=float, nargs="+", default=[0.1, 1.0])
    ap.add_argument("--tracks-per-cell", type=int, default=50)
    ap.add_argument("--variants", nargs="+", default=["full", "sigma_known", "kappa_known"])
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; outputs are never overwritten")
    base = MechanisticFitConfig()
    cells = list(itertools.product(args.lengths, args.reduced_noise, args.kappa_dt))
    config = {"root_seed": ROOT_SEED, "dt": DT, "D_true": D_TRUE, "cells": cells, "tracks_per_cell": args.tracks_per_cell,
              "variants": args.variants, "fit_config": base.__dict__, "narrow_relative_halfwidth": NARROW,
              "profile": "profile_interval_robust", "gaps": "none"}
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    rows = []
    t0 = time.time()
    for c_idx, (n, x, kdt) in enumerate(cells):
        for i in range(args.tracks_per_cell):
            rng = np.random.default_rng(np.random.SeedSequence([ROOT_SEED, c_idx, i]))
            inc, kappa, sigma = simulate(n, x, kdt, rng)
            for v in args.variants:
                cfg = base
                if v == "sigma_known":
                    cfg = replace(base, sigma_bounds=(sigma * (1 - NARROW), sigma * (1 + NARROW)))
                elif v == "kappa_known":
                    cfg = replace(base, kappa_bounds=(kappa * (1 - NARROW), kappa * (1 + NARROW)))
                t1 = time.time()
                fit, pr = interval(inc, cfg)
                lt = math.log(D_TRUE)
                rows.append({"cell": c_idx, "n_frames": n, "reduced_noise": x, "kappa_dt": kdt, "rep": i, "variant": v,
                             "kappa_true": kappa, "sigma_true": sigma,
                             "D_hat": fit.params["D"], "kappa_hat": fit.params["kappa"], "sigma_hat": fit.params["sigma"],
                             "fit_ok": fit.converged if hasattr(fit, "converged") else None,
                             "status": pr.status, "lower_status": pr.lower_status, "upper_status": pr.upper_status,
                             "lower": pr.lower, "upper": pr.upper, "n_multimodal": pr.n_multimodal,
                             "covered": (pr.lower <= lt <= pr.upper) if pr.status == "ok" else None,
                             "miss_below": (lt < pr.lower) if pr.status == "ok" else None,
                             "miss_above": (lt > pr.upper) if pr.status == "ok" else None,
                             "seconds": time.time() - t1})
        print(f"cell {c_idx + 1}/{len(cells)} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "tracks.csv", index=False, lineterminator="\n")
    summ = []
    for key, g in df.groupby(["n_frames", "reduced_noise", "kappa_dt", "variant"]):
        ok = g[g.status == "ok"]
        k, m = int(ok.covered.sum()), len(ok)
        lo, hi = wilson(k, m)
        summ.append({**dict(zip(["n_frames", "reduced_noise", "kappa_dt", "variant"], key)), "n": len(g), "n_ok": m,
                     "coverage": k / m if m else math.nan, "ci_low": lo, "ci_high": hi,
                     "n_miss_below": int(ok.miss_below.sum()), "n_miss_above": int(ok.miss_above.sum()),
                     "n_open": int(((ok.lower_status == "open_at_bound") | (ok.upper_status == "open_at_bound")).sum()),
                     "median_log_D_error": float(np.median(np.log(g.D_hat / D_TRUE))),
                     "median_log_sigma_error": float(np.median(np.log(g.sigma_hat / g.sigma_true))),
                     "median_log_kappa_error": float(np.median(np.log(g.kappa_hat / g.kappa_true))),
                     "median_seconds": float(g.seconds.median())})
    s = pd.DataFrame(summ)
    s.to_csv(args.out / "summary.csv", index=False, lineterminator="\n")
    write_json_atomic(args.out / "provenance.json", {"experiment": "m3_confined_ablation", "config": config,
                                                     "provenance": collect_provenance(SOURCES), "seconds": time.time() - t0})
    with pd.option_context("display.width", 250):
        print(s[["n_frames", "reduced_noise", "kappa_dt", "variant", "n_ok", "coverage", "ci_low", "ci_high",
                 "n_miss_below", "n_miss_above", "n_open", "median_log_D_error", "median_log_sigma_error"]].round(3).to_string())
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
