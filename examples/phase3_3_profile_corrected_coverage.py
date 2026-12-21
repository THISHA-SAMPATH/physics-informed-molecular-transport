"""Versioned corrected analysis: Phase 3.3 profile-likelihood coverage after the Milestone 2 fix.

Takes the historical B200 per-track results (read only) and replaces the profile interval of
exactly those tracks whose historical profile was not computed with the robust-profiler result from
``results/milestone2_profile_comparison_v1/comparison.csv``. Every other track keeps its
historical profile interval: on 60 stratified control tracks the robust profiler changed no status and moved no
end by more than 6e-4, so rerunning all 3,600 tracks is not needed for this table.
Writes historical and corrected profile summaries side by side to a new directory.

    .\\.venv\\Scripts\\python.exe examples\\phase3_3_profile_corrected_coverage.py `
        --run-dir D:\\Downloads\\phase3_3_B200_extract\\phase3_3_full_B200 `
        --comparison results\\milestone2_profile_comparison_v1\\comparison.csv `
        --out results\\phase3_3_profile_corrected_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from report_phase3_3_intervals import load_main_shards  # noqa: E402
from src.data.run_provenance import collect_provenance, sha256_file, write_json_atomic  # noqa: E402
from src.evaluation.interval_reporting import summarize  # noqa: E402

SOURCES = ["examples/phase3_3_profile_corrected_coverage.py", "src/evaluation/interval_reporting.py",
           "src/evaluation/profile_robust.py"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--comparison", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; outputs are never overwritten")
    hist, _ = load_main_shards(args.run_dir.resolve())
    comp = pd.read_csv(args.comparison)
    fix = comp[comp.group == "historical_failure"].set_index("track_id")
    failed_ids = set(hist.loc[hist.profile_status != "ok", "track_id"])
    if set(fix.index) != failed_ids:
        raise SystemExit("comparison file does not cover exactly the historically failed tracks")
    corr = hist.copy()
    idx = corr.track_id.isin(fix.index)
    f = fix.loc[corr.loc[idx, "track_id"]]
    corr.loc[idx, "profile_status"] = f.robust_status.to_numpy()
    corr.loc[idx, "profile_lower_status"] = f.robust_lower_status.to_numpy()
    corr.loc[idx, "profile_upper_status"] = f.robust_upper_status.to_numpy()
    corr.loc[idx, "profile_lower"] = f.robust_lower.to_numpy()
    corr.loc[idx, "profile_upper"] = f.robust_upper.to_numpy()
    args.out.mkdir(parents=True)
    out = []
    for tag, df in (("historical", hist), ("corrected", corr)):
        for keys in (["class"], ["class", "n_frames"], ["class", "noise"]):
            s = summarize(df, keys, methods=("profile",)).assign(version=tag, grouping="+".join(keys))
            out.append(s)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(args.out / "profile_coverage_historical_vs_corrected.csv", index=False, lineterminator="\n")
    changed = corr.loc[idx, ["track_id", "class", "n_frames", "noise", "gaps", "profile_status", "profile_lower_status",
                             "profile_upper_status", "profile_lower", "profile_upper", "log_D_true"]]
    changed.to_csv(args.out / "changed_tracks.csv", index=False, lineterminator="\n")
    write_json_atomic(args.out / "provenance.json", {
        "analysis": "phase3_3_profile_corrected_v1", "provenance": collect_provenance(SOURCES),
        "run_dir": str(args.run_dir), "comparison": str(args.comparison), "comparison_sha256": sha256_file(args.comparison),
        "n_tracks_replaced": int(idx.sum())})
    v = res[res.grouping == "class"].pivot_table(index="class", columns="version",
                                                  values=["n_not_computable", "n_informative_closed", "n_open_or_infinite",
                                                          "coverage_defined", "coverage_informative"])
    print(v.round(4).to_string())
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
