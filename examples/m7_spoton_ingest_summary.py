"""Milestone 7: descriptive ingestion summary for the Spot-On experimental data (no model fitting).

Per cell file: track counts, track lengths, frame gaps, single-frame step sizes, and the lag-1
increment covariance. For pure Brownian motion with static localisation noise sigma, sampled at regular frames,
Cov(dx_k, dx_{k+1}) = -sigma^2 (Berglund 2010; Michalet 2010), so

    sigma2_lag1 = -mean over adjacent consecutive increment pairs of (dx_k dx_{k+1} + dy_k dy_{k+1}) / 2

is a moment estimate of sigma^2 **under that model only**. It is reported as descriptive, not as a calibration:
motion blur, confinement, binding and state switching all change the lag-1 covariance. Negative values
of sigma2_lag1 (positive covariance) are reported as they are.

Only increments between consecutive frames (gap = 1) are used for steps and lag-1 pairs; gapped
increments are counted separately.

    .\\.venv\\Scripts\\python.exe examples\\m7_spoton_ingest_summary.py --data-dir data\\raw\\spoton_834781\\v1 --out results\\m7_spoton_ingest_v1
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.data.spoton import SOURCE_DOI, STATED_EXPA_INTERVAL_S, list_files, load_cell  # noqa: E402

SOURCES = ["examples/m7_spoton_ingest_summary.py", "src/data/spoton.py", "src/data/validation.py"]
ZIPS = ["CSV_U2OS_NLS_ExpA_PAJF549.zip", "CSV_U2OS_H2B_ExpA_PAJF549.zip"]


def md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def per_cell(df: pd.DataFrame) -> dict:
    df = df.sort_values(["track_id", "frame"])
    same = df.track_id.to_numpy()[1:] == df.track_id.to_numpy()[:-1]
    gap = np.diff(df.frame.to_numpy())[same]
    dx = np.diff(df.x.to_numpy())[same]
    dy = np.diff(df.y.to_numpy())[same]
    tid = df.track_id.to_numpy()[1:][same]
    one = gap == 1
    r2 = (dx**2 + dy**2)[one]
    # adjacent pairs of consecutive increments within the same track, both with gap 1
    pair = (tid[1:] == tid[:-1]) & one[1:] & one[:-1]
    cov = (dx[1:] * dx[:-1] + dy[1:] * dy[:-1])[pair] / 2.0
    lengths = df.groupby("track_id").size()
    return {"n_obs": len(df), "n_tracks": len(lengths), "n_tracks_len1": int((lengths == 1).sum()),
            "len_median": float(lengths.median()), "len_p90": float(lengths.quantile(0.9)), "len_max": int(lengths.max()),
            "n_tracks_ge10": int((lengths >= 10).sum()), "n_tracks_ge20": int((lengths >= 20).sum()),
            "n_increments": int(gap.size), "frac_gapped_increments": float(np.mean(gap > 1)) if gap.size else np.nan,
            "n_steps_gap1": int(one.sum()), "msd1_um2": float(np.mean(r2)) if r2.size else np.nan,
            "step_median_um": float(np.median(np.sqrt(r2))) if r2.size else np.nan,
            "n_lag1_pairs": int(pair.sum()), "sigma2_lag1_um2": float(-np.mean(cov)) if cov.size else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; outputs are never overwritten")
    t0 = time.time()
    rows, hashes = [], {}
    for zname in ZIPS:
        zp = args.data_dir / zname
        hashes[zname] = md5(zp)
        for f in list_files(zp):
            df, meta, info = load_cell(zp, f)
            rows.append({"file": info.name, "protein": info.protein, "dye": info.dye, "excitation": info.excitation,
                         "rate_hz": info.rate_hz, "replicate": info.replicate, "cell": info.cell,
                         "frame_interval_s": meta.frame_interval, **per_cell(df)})
            print(f"{info.name}: {rows[-1]['n_tracks']} tracks", flush=True)
    cells = pd.DataFrame(rows)
    args.out.mkdir(parents=True)
    cells.to_csv(args.out / "per_cell.csv", index=False, lineterminator="\n")
    g = cells.groupby(["protein", "excitation"])
    summ = g.agg(cells=("file", "size"), tracks=("n_tracks", "sum"), tracks_ge10=("n_tracks_ge10", "sum"),
                 tracks_ge20=("n_tracks_ge20", "sum"), median_len_median=("len_median", "median"),
                 frac_gapped_median=("frac_gapped_increments", "median"), msd1_median_um2=("msd1_um2", "median"),
                 sigma2_lag1_median_um2=("sigma2_lag1_um2", "median")).reset_index()
    summ["sigma_lag1_median_nm"] = 1000 * np.sqrt(summ.sigma2_lag1_median_um2.clip(lower=0))
    summ["D_naive_msd1_um2_s"] = summ.msd1_median_um2 / (4 * 0.01)
    summ.to_csv(args.out / "summary.csv", index=False, lineterminator="\n")
    write_json_atomic(args.out / "provenance.json", {
        "analysis": "m7_spoton_ingest_v1", "source_doi": SOURCE_DOI, "zip_md5": hashes,
        "frame_interval_used_s": 0.01, "stated_expa_interval_s": STATED_EXPA_INTERVAL_S,
        "provenance": collect_provenance(SOURCES), "seconds": time.time() - t0})
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summ.round(5).to_string())
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
