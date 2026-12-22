"""Compare the bootstrap baselines with the grid methods on exactly the same tracks (joined by cell and track).

    .\\.venv\\Scripts\\python.exe examples\\m12_compare_bootstrap.py --boot results\\m12_bootstrap_v1 --grid results\\m12_dev_grid_v2 --out results\\m12_bootstrap_v1\\comparison
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples.m12_summarise import score, table  # noqa: E402


def read(run: Path) -> pd.DataFrame:
    return pd.concat([pd.read_csv(f) for f in sorted((run / "shards").glob("cell_*.csv"))], ignore_index=True)


def combine(boot: pd.DataFrame, grid: pd.DataFrame | None) -> pd.DataFrame:
    """Bootstrap rows (always closed intervals) stacked with the grid rows of the same tracks. Fails if the tracks differ."""
    boot = boot.copy()
    boot["category"] = np.where(np.isfinite(boot.lower) & np.isfinite(boot.upper), "identified", "not_computable")
    for c in ("lower_status", "upper_status"):
        boot[c] = "crossed"
    if grid is None:
        return boot
    truth = boot.drop_duplicates(["cell", "track"])[["cell", "track", "log_D_true"]]
    g = grid.merge(truth, on=["cell", "track"], suffixes=("", "_boot"))
    if g.drop_duplicates(["cell", "track"]).shape[0] != len(truth):
        raise ValueError("some bootstrap tracks are missing from the grid run")
    if not np.allclose(g.log_D_true, g.log_D_true_boot, atol=1e-9):
        raise ValueError("the runs do not contain the same tracks")
    return pd.concat([boot, g.drop(columns="log_D_true_boot")], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", required=True, type=Path)
    ap.add_argument("--grid", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; outputs are never overwritten")
    df = score(combine(read(args.boot), read(args.grid) if args.grid else None))
    args.out.mkdir(parents=True)
    for name, keys in (("by_class", ["class", "method"]), ("by_class_length", ["class", "n_frames", "method"]),
                       ("by_class_noise", ["class", "reduced_noise", "method"])):
        t = table(df, keys)
        t.to_csv(args.out / f"{name}.csv", index=False, lineterminator="\n")
        if name == "by_class":
            print(t[["class", "method", "n_tracks", "n_identified", "coverage", "cov_lo", "cov_hi", "miss_below", "miss_above",
                     "coverage_reported", "median_width"]].round(3).to_string())


if __name__ == "__main__":
    main()
