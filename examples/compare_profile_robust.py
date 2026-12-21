"""Milestone 2: before/after comparison of the original and the path-consistent profile interval.

Tracks: every Phase 3.3 track whose profile interval was not computed, plus a stratified random
control sample of tracks where it was (``--controls-per-cell`` per class x length, fixed seed).
For each track: the historical interval (B200 run, Colab), the original algorithm rerun locally,
and the robust algorithm. Nothing historical is modified; outputs go to a new directory.

    .\\.venv\\Scripts\\python.exe examples\\compare_profile_robust.py `
        --zip results\\archive\\m3_identifiability_run1\\m3_identifiability_run1-20261217T131425Z-1-001.zip `
        --run-dir D:\\Downloads\\phase3_3_B200_extract\\phase3_3_full_B200 `
        --out results\\milestone2_profile_comparison_v1
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from diagnose_profile_failures import load_tracks  # noqa: E402
from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.evaluation.profile_bootstrap import profile_interval  # noqa: E402
from src.evaluation.profile_robust import profile_interval_robust  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig  # noqa: E402

SOURCES = ["examples/compare_profile_robust.py", "examples/diagnose_profile_failures.py",
           "src/evaluation/profile_robust.py", "src/evaluation/profile_bootstrap.py"]
SEED = 20261221


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--controls-per-cell", type=int, default=4)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; outputs are never overwritten")
    shards = [f for f in (args.run_dir / "shards").glob("*.csv") if not f.name.endswith("__replicates.csv")]
    hist = pd.concat([pd.read_csv(f) for f in sorted(shards)], ignore_index=True).sort_values("track_id")
    failed = hist[hist.profile_status != "ok"].assign(group="historical_failure")
    ok = hist[hist.profile_status == "ok"]
    controls = ok.groupby(["class", "n_frames"]).sample(n=args.controls_per_cell, random_state=SEED).assign(group="control")
    if controls[["class", "n_frames"]].isna().any().any() or len(controls) != 15 * args.controls_per_cell:
        raise SystemExit("control sample is malformed")
    sel = pd.concat([failed, controls], ignore_index=True)
    cfg = MechanisticFitConfig()
    t0 = time.time()
    tracks = load_tracks(args.zip, sel[["track_id", "condition", "replicate"]])
    args.out.mkdir(parents=True)
    rows = []
    for _, h in sel.iterrows():
        tr = tracks[int(h.track_id)]
        row = {"track_id": int(h.track_id), "group": h.group, "class": h["class"], "n_frames": int(h.n_frames),
               "condition": h.condition, "saved_D_status": h.saved_D_status, "log_D_hat": h.log_D_hat,
               "log_D_true": tr["log_D_true"], "hist_status": h.profile_status, "hist_lower_status": h.profile_lower_status,
               "hist_upper_status": h.profile_upper_status, "hist_lower": h.profile_lower, "hist_upper": h.profile_upper}
        for tag, fn in (("orig_local", profile_interval), ("robust", profile_interval_robust)):
            t1 = time.time()
            r = fn(tr["inc"], tr["cls"], tr["params"], cfg)
            row.update({f"{tag}_status": r.status, f"{tag}_lower_status": r.lower_status, f"{tag}_upper_status": r.upper_status,
                        f"{tag}_lower": r.lower, f"{tag}_upper": r.upper, f"{tag}_n_evals": r.n_evals,
                        f"{tag}_seconds": time.time() - t1})
            if tag == "robust":
                row.update(robust_n_multimodal=r.n_multimodal, robust_n_cache_hits=r.n_cache_hits,
                           robust_failure_reasons="; ".join(r.failure_reasons))
        for tag in ("hist", "orig_local", "robust"):
            st = row[f"{tag}_status"]
            row[f"{tag}_covers"] = (bool(row[f"{tag}_lower"] <= row["log_D_true"] <= row[f"{tag}_upper"])
                                    if st == "ok" else None)
        row["robust_vs_hist_max_abs_end_diff"] = (max(abs(row["robust_lower"] - row["hist_lower"]),
                                                      abs(row["robust_upper"] - row["hist_upper"]))
                                                  if row["hist_status"] == "ok" and row["robust_status"] == "ok" else math.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "comparison.csv", index=False, lineterminator="\n")
    summ = df.groupby("group").agg(
        n=("track_id", "size"),
        hist_ok=("hist_status", lambda s: int((s == "ok").sum())),
        orig_local_ok=("orig_local_status", lambda s: int((s == "ok").sum())),
        robust_ok=("robust_status", lambda s: int((s == "ok").sum())),
        robust_covers=("robust_covers", lambda s: int((s == True).sum())),  # noqa: E712
        status_pattern_changed_vs_hist=("track_id", lambda s: int(
            ((df.loc[s.index, "robust_lower_status"] != df.loc[s.index, "hist_lower_status"])
             | (df.loc[s.index, "robust_upper_status"] != df.loc[s.index, "hist_upper_status"])).sum())),
        max_end_diff_vs_hist=("robust_vs_hist_max_abs_end_diff", "max"),
        median_seconds_orig=("orig_local_seconds", "median"), median_seconds_robust=("robust_seconds", "median"),
        tracks_with_multimodal_nuisance=("robust_n_multimodal", lambda s: int((s > 0).sum())),
    ).reset_index()
    summ.to_csv(args.out / "summary.csv", index=False, lineterminator="\n")
    write_json_atomic(args.out / "provenance.json", {
        "experiment": "milestone2_profile_comparison", "provenance": collect_provenance(SOURCES), "zip": str(args.zip),
        "run_dir": str(args.run_dir), "control_seed": SEED, "controls_per_cell": args.controls_per_cell,
        "n_tracks": len(df), "seconds": time.time() - t0})
    print(summ.to_string())
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
