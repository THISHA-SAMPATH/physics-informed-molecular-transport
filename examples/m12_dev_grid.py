"""Milestone 11/12: development-grid evaluation of identifiability-aware D intervals (spec §4–6).

Every method and ablation is applied to the *same* simulated tracks. Truth (log D) is attached only for
scoring, after estimation. Resumable: one shard per grid cell (``shards/cell_XXXX.csv`` + ``.done.json``);
existing completed shards are skipped. Cells can be split across sessions with --cells.

Grid (development; spec §6): class x n x reduced noise x {Pe | kappa*dt} x gaps x R. R > 0 only for Brownian and
directed tracks (blur is not modelled for OU in v1).

Methods (all on the same track):
  full_known    REML + sigma known (true sigma) + blur R      (oracle sigma information)
  full_ext      REML + external sigma (true sigma, log-sd 0.2) + blur R
  full_ext_s0.5 full_ext with a wrong external sigma: 0.5 x true (log-sd still 0.2; misspecification test)
  full_ext_s2   full_ext with a wrong external sigma: 2 x true
  abl_noreml    full_known without REML
  abl_sigmafree full without sigma information (sigma free)
  abl_noblur    full_known with R = 0 (only when the true R > 0)
  plain         no REML, sigma free, no blur (Phase 3.3 setting, robust profiler)
  wald_plain    Wald interval on log D from the observed information of the plain fit

    .\\.venv\\Scripts\\python.exe examples\\m12_dev_grid.py --out results\\m12_dev_grid_smoke --tracks-per-cell 2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track  # noqa: E402
from src.simulation.blurred import simulate_blurred_drift_diffusion  # noqa: E402
from src.simulation.models import apply_localization_noise, simulate_confined_ou  # noqa: E402
from src.uncertainty.identifiable_intervals import (IntervalSpec, TrackLikelihood, fit,  # noqa: E402
                                                    profile_identifiable)

SOURCES = ["examples/m12_dev_grid.py", "src/uncertainty/identifiable_intervals.py", "src/simulation/blurred.py",
           "src/simulation/models.py", "src/physics/gaussian_models.py", "src/physics/motion_blur.py"]
ROOT_SEED = 20261225
DT = 0.05
D_RANGE = (0.05, 1.0)
P_MISS = 0.2
EXT_LOG_SD = 0.2
SIGMA_MISSPEC = (0.5, 2.0)
METHODS_VERSION = "v2: 7 methods + full_ext_s0.5, full_ext_s2"
Z95 = 1.959963984540054

# Measured CPU-seconds per track (all 9 methods), by class and length, from the smoke run
# results/m12_dev_grid_smoke_v1 (the two misspecified-sigma methods costed as full_ext). Used only to balance chunks.
CELL_COST = {"brownian": {10: 1.66, 20: 1.96, 35: 1.52, 60: 1.69, 120: 2.49},
             "directed": {10: 2.37, 20: 2.42, 35: 2.44, 60: 2.62, 120: 3.30},
             "confined": {10: 11.54, 20: 13.04, 35: 19.50, 60: 29.82, 120: 58.66}}

LENGTHS = (10, 20, 35, 60, 120)
NOISE = (0.01, 0.1, 1.0, 3.0)
PECLET = (1.0, 4.0)
KAPPA_DT = (0.03, 0.3, 1.0)
GAPS = ("none", "gapped")
BLUR_R = (0.0, 1.0 / 6.0)


def grid() -> list[dict]:
    cells = []
    for cls in ("brownian", "directed", "confined"):
        extra = {"brownian": [None], "directed": PECLET, "confined": KAPPA_DT}[cls]
        rs = (0.0,) if cls == "confined" else BLUR_R
        for n, x, e, g, r in itertools.product(LENGTHS, NOISE, extra, GAPS, rs):
            cells.append({"class": cls, "n_frames": n, "reduced_noise": x,
                          "peclet": e if cls == "directed" else None, "kappa_dt": e if cls == "confined" else None,
                          "gaps": g, "blur_r": r})
    for i, c in enumerate(cells):
        c["cell"] = i
    return cells


def chunk_cells(cells: list[dict], index: int, n_chunks: int) -> list[dict]:
    """Deterministic cost-balanced partition (longest-processing-time greedy); index is 1-based."""
    if not 1 <= index <= n_chunks:
        raise ValueError("chunk index must be in 1..n_chunks")
    order = sorted(cells, key=lambda c: (-CELL_COST[c["class"]][c["n_frames"]], c["cell"]))
    loads, parts = [0.0] * n_chunks, [[] for _ in range(n_chunks)]
    for c in order:
        j = min(range(n_chunks), key=lambda q: (loads[q], q))
        parts[j].append(c)
        loads[j] += CELL_COST[c["class"]][c["n_frames"]]
    return sorted(parts[index - 1], key=lambda c: -CELL_COST[c["class"]][c["n_frames"]])


def simulate(cell: dict, rng: np.random.Generator):
    n = cell["n_frames"]
    d = float(math.exp(rng.uniform(*np.log(D_RANGE))))
    sigma = math.sqrt(cell["reduced_noise"] * d * DT)
    if cell["class"] == "confined":
        kappa = cell["kappa_dt"] / DT
        pos = simulate_confined_ou(num_observations=n, dt=DT, diffusion_coefficient=d, confinement_strength=kappa,
                                   confinement_center=(0.0, 0.0), initial_position=(0.0, 0.0), rng=rng)
        obs = apply_localization_noise(pos, sigma, rng)
    else:
        v = 2.0 * cell["peclet"] * math.sqrt(d / ((n - 1) * DT)) if cell["class"] == "directed" else 0.0
        pulse = 6.0 * cell["blur_r"] * DT
        obs = simulate_blurred_drift_diffusion(n=n, dt=DT, d=d, velocity=v, angle=float(rng.uniform(-math.pi, math.pi)),
                                               sigma=sigma, pulse=pulse, rng=rng, substeps=60)
    keep = np.ones(n, dtype=bool)
    if cell["gaps"] == "gapped" and n > 3:
        keep[1:-1] = rng.random(n - 2) >= P_MISS
        if keep.sum() < 3:
            keep[1] = True
    f = np.flatnonzero(keep)
    return increments_from_track(f, obs[f, 0], obs[f, 1], f * DT), d, sigma


def wald(inc, model: str, cfg: MechanisticFitConfig) -> dict:
    spec = IntervalSpec(model, reml=False, sigma_mode="free", cfg=cfg)
    psi, l_hat, nuis = fit(inc, spec)
    tl = TrackLikelihood(inc, spec)
    th = np.concatenate([[psi], nuis])
    k, h = th.size, 1e-4
    f = lambda v: tl(v[0], v[1:])  # noqa: E731
    hess = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            val = (f(th + ei + ej) - f(th + ei - ej) - f(th - ei + ej) + f(th - ei - ej)) / (4 * h * h)
            hess[i, j] = hess[j, i] = val
    info = -hess
    out = {"category": "not_computable", "log_d_hat": psi, "lower": math.nan, "upper": math.nan}
    try:
        if np.all(np.isfinite(info)) and np.all(np.linalg.eigvalsh(info) > 0):
            se = math.sqrt(np.linalg.inv(info)[0, 0])
            out.update(category="identified", lower=psi - Z95 * se, upper=psi + Z95 * se)
    except np.linalg.LinAlgError:
        pass
    return out


def run_cell(cell: dict, tracks: int, out_dir: str, deadline: float = math.inf) -> str:
    shard = Path(out_dir) / "shards" / f"cell_{cell['cell']:04d}.csv"
    done = shard.with_suffix(".done.json")
    if done.exists():
        return f"skip {cell['cell']}"
    if time.time() > deadline:
        return f"deferred {cell['cell']} (time budget reached; rerun to resume)"
    cfg = MechanisticFitConfig()
    model = cell["class"]
    rows = []
    t_cell = time.time()
    for i in range(tracks):
        rng = np.random.default_rng(np.random.SeedSequence([ROOT_SEED, cell["cell"], i]))
        inc, d, sigma = simulate(cell, rng)
        r = cell["blur_r"]
        blur = {"blur_r": r, "frame_interval": DT} if r > 0 else {}
        specs = {"full_known": IntervalSpec(model, reml=True, sigma_mode="known", sigma_ext=sigma, cfg=cfg, **blur),
                 "full_ext": IntervalSpec(model, reml=True, sigma_mode="external", sigma_ext=sigma,
                                          sigma_ext_log_sd=EXT_LOG_SD, cfg=cfg, **blur),
                 **{f"full_ext_s{f:g}": IntervalSpec(model, reml=True, sigma_mode="external", sigma_ext=f * sigma,
                                                     sigma_ext_log_sd=EXT_LOG_SD, cfg=cfg, **blur)
                    for f in SIGMA_MISSPEC},
                 "abl_noreml": IntervalSpec(model, reml=False, sigma_mode="known", sigma_ext=sigma, cfg=cfg, **blur),
                 "abl_sigmafree": IntervalSpec(model, reml=True, sigma_mode="free", cfg=cfg, **blur),
                 "plain": IntervalSpec(model, reml=False, sigma_mode="free", cfg=cfg)}
        if r > 0:
            specs["abl_noblur"] = IntervalSpec(model, reml=True, sigma_mode="known", sigma_ext=sigma, cfg=cfg)
        base = {**{k: v for k, v in cell.items()}, "track": i, "m_increments": inc.m, "log_D_true": math.log(d),
                "sigma_true": sigma}
        for name, spec in specs.items():
            t0 = time.time()
            try:
                res = profile_identifiable(inc, spec).as_dict()
            except Exception as exc:  # recorded, never dropped
                res = {"category": "not_computable", "notes": repr(exc)[:160]}
            rows.append({**base, "method": name, **res, "seconds": time.time() - t0})
        t0 = time.time()
        rows.append({**base, "method": "wald_plain", **wald(inc, model, cfg), "seconds": time.time() - t0})
    df = pd.DataFrame(rows)
    shard.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard.with_suffix(".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(shard)
    write_json_atomic(done, {"cell": cell["cell"], "tracks": tracks, "rows": len(df), "seconds": time.time() - t_cell})
    return f"cell {cell['cell']} ({cell['class']}, n={cell['n_frames']}) {time.time() - t_cell:.1f}s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tracks-per-cell", type=int, default=200)
    ap.add_argument("--cells", type=str, default="all", help="'all' or 'start:stop' (half-open)")
    ap.add_argument("--chunk", type=str, default=None, help="'i/k': run chunk i of k cost-balanced chunks")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="start no new cell after this many hours (running cells finish); rerun to resume")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    cells = grid()
    if args.cells != "all":
        a, b = (int(v) for v in args.cells.split(":"))
        cells = cells[a:b]
    if args.chunk:
        i, k = (int(v) for v in args.chunk.split("/"))
        cells = chunk_cells(cells, i, k)
    deadline = time.time() + 3600 * args.max_hours if args.max_hours else math.inf
    cfg_path = args.out / "run_config.json"
    run_cfg = {"experiment": "m12_dev_grid", "root_seed": ROOT_SEED, "dt": DT, "d_range": D_RANGE, "p_miss": P_MISS,
               "ext_log_sd": EXT_LOG_SD, "sigma_misspec": SIGMA_MISSPEC, "methods_version": METHODS_VERSION,
               "tracks_per_cell": args.tracks_per_cell, "n_cells_total": len(grid()),
               "grid": grid()}
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old["tracks_per_cell"] != args.tracks_per_cell or old.get("methods_version") != METHODS_VERSION:
            raise SystemExit("existing run has a different tracks_per_cell or method set; use a new --out")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(run_cfg, indent=1), encoding="utf-8")
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_cell, c, args.tracks_per_cell, str(args.out), deadline) for c in cells]
            for fut in as_completed(futs):
                print(fut.result(), flush=True)
    else:
        for c in cells:
            print(run_cell(c, args.tracks_per_cell, str(args.out), deadline), flush=True)
    with open(args.out / "provenance_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"cells": args.cells, "chunk": args.chunk, "seconds": time.time() - t0,
                             "provenance": collect_provenance(SOURCES)}) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
