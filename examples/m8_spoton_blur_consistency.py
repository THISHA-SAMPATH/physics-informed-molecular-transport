"""Milestone 8: internal-consistency test of D estimates across the Spot-On excitation series (no ground truth).

Question: is the excitation-dependence of the NLS step statistics (Milestone 7) explained by motion blur?

Prediction if it is: blur lowers MSD(1) and raises the lag-1 covariance, but the covariance-based estimator
(CVE; Vestergaard et al. 2014), D = (m2 + 2 m11) / (2 dt), is blur-invariant for free Brownian motion
(Berglund 2010, Eq. 8: the blur term cancels). The CVE D should then be the same across excitation regimes, and
the implied static noise sigma^2 = c + 2 D R dt should not need to be negative.
If the CVE D still changes with excitation, something besides blur differs between regimes, for example
excitation-dependent detection or linking of fast molecules, photophysics, or non-Brownian motion.

Unit of analysis: the cell (cells are independent; tracks within a cell are not). Per cell, consecutive
increments (gap = 1) are pooled from tracks with >= MIN_LEN points. Regime summaries are medians over cells
with percentile-bootstrap CIs over cells (2,000 resamples, seed 20261224).

Blur coefficient for a rectangular pulse tau within frame interval dt: R = tau / (6 dt). For "cont", the
illumination window is taken as the 9.5 ms camera exposure (Zenodo record), so R = 0.0095 / (6 * 0.01).
The frame interval is the data's nominal 0.01 s (the record states about 9.95 ms; a 0.5% effect).

    .\\.venv\\Scripts\\python.exe examples\\m8_spoton_blur_consistency.py --data-dir data\\raw\\spoton_834781\\v1 --out results\\m8_spoton_blur_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.data.spoton import list_files, load_cell  # noqa: E402
from src.physics.motion_blur import blur_coefficient_rect_pulse, cve_moments  # noqa: E402

SOURCES = ["examples/m8_spoton_blur_consistency.py", "src/data/spoton.py", "src/physics/motion_blur.py"]
ZIPS = ["CSV_U2OS_NLS_ExpA_PAJF549.zip", "CSV_U2OS_H2B_ExpA_PAJF549.zip"]
DT = 0.01
CONT_WINDOW_S = 0.0095
PULSE_S = {"1ms": 0.001, "2ms": 0.002, "4ms": 0.004, "7ms": 0.007, "cont": CONT_WINDOW_S}
SEED = 20261224


def cell_stats(df: pd.DataFrame, min_len: int, r: float) -> dict:
    lengths = df.groupby("track_id").size()
    df = df[df.track_id.isin(lengths.index[lengths >= min_len])].sort_values(["track_id", "frame"])
    tid = df.track_id.to_numpy()
    same = tid[1:] == tid[:-1]
    gap = np.diff(df.frame.to_numpy())
    dx, dy = np.diff(df.x.to_numpy()), np.diff(df.y.to_numpy())
    ok = same & (gap == 1)
    idx = np.flatnonzero(ok)
    if idx.size < 2:
        return {"n_tracks": int((lengths >= min_len).sum()), "n_steps": int(idx.size), "n_pairs": 0}
    sel_t = tid[1:][idx]
    pair = (np.diff(idx) == 1) & (sel_t[1:] == sel_t[:-1])
    d_cve, c = cve_moments(dx[idx], dy[idx], DT, pair_mask=pair)
    m2 = float(np.mean(np.concatenate([dx[idx] ** 2, dy[idx] ** 2])))
    return {"n_tracks": int((lengths >= min_len).sum()), "n_steps": int(idx.size), "n_pairs": int(pair.sum()),
            "D_msd1": m2 / (2 * DT), "D_cve": d_cve, "c_eff_um2": c, "R": r,
            "sigma2_blur_um2": c + 2 * d_cve * r * DT}


def boot_median(x: np.ndarray, rng: np.random.Generator, b: int = 2000) -> tuple[float, float, float]:
    x = x[np.isfinite(x)]
    meds = np.median(rng.choice(x, size=(b, x.size), replace=True), axis=1)
    return float(np.median(x)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-len", type=int, nargs="+", default=[3, 10])
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; outputs are never overwritten")
    t0 = time.time()
    rows = []
    for zname in ZIPS:
        zp = args.data_dir / zname
        for f in list_files(zp):
            df, _, info = load_cell(zp, f)
            r = blur_coefficient_rect_pulse(PULSE_S[info.excitation], DT)
            for ml in args.min_len:
                rows.append({"file": info.name, "protein": info.protein, "excitation": info.excitation,
                             "pulse_s": PULSE_S[info.excitation], "replicate": info.replicate, "cell": info.cell,
                             "min_len": ml, **cell_stats(df, ml, r)})
            print(info.name, flush=True)
    cells = pd.DataFrame(rows)
    args.out.mkdir(parents=True)
    cells.to_csv(args.out / "per_cell.csv", index=False, lineterminator="\n")
    rng = np.random.default_rng(SEED)
    out, trend = [], []
    for (prot, ml), g in cells.groupby(["protein", "min_len"]):
        for exc, h in g.groupby("excitation"):
            rec = {"protein": prot, "min_len": ml, "excitation": exc, "pulse_s": PULSE_S[exc], "cells": len(h),
                   "steps_total": int(h.n_steps.sum())}
            for col in ("D_msd1", "D_cve", "c_eff_um2", "sigma2_blur_um2"):
                m, lo, hi = boot_median(h[col].to_numpy(dtype=float), rng)
                rec.update({col: m, col + "_lo": lo, col + "_hi": hi})
            rec["frac_cells_sigma2_blur_negative"] = float(np.mean(h.sigma2_blur_um2 < 0))
            out.append(rec)
        for col in ("D_msd1", "D_cve"):
            rho, p = spearmanr(g.pulse_s, g[col], nan_policy="omit")
            trend.append({"protein": prot, "min_len": ml, "quantity": col, "spearman_rho_vs_pulse": float(rho),
                          "p_value": float(p), "n_cells": int(g[col].notna().sum())})
    summ, trend = pd.DataFrame(out), pd.DataFrame(trend)
    summ.to_csv(args.out / "summary.csv", index=False, lineterminator="\n")
    trend.to_csv(args.out / "trend_tests.csv", index=False, lineterminator="\n")
    write_json_atomic(args.out / "provenance.json", {"analysis": "m8_spoton_blur_v1", "dt": DT, "pulse_s": PULSE_S,
                                                     "seed": SEED, "provenance": collect_provenance(SOURCES),
                                                     "seconds": time.time() - t0})
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summ.round(4).to_string())
        print(trend.round(4).to_string())
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
