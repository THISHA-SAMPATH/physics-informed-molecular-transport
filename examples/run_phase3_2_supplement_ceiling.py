"""Phase 3.2 supplement: attainable within-condition rho ("ceiling") for each SE variant.

If |e| = SE * |Z| with Z ~ N(0,1) exactly, the expected Spearman rho(SE, |e|) within a
condition is limited by how much SE varies there. This script computes that ceiling per
variant on the same held-out paired tracks and compares it with the observed rho.
It reads results/phase3_2_fisher_plugin_coupling/track_level_paired.csv and writes NEW files
supplement_ceiling_*.csv/json in the same folder (refusing to overwrite them).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "examples")]
from run_phase3_2_fisher_plugin_coupling import MIN_CELL, spearman  # noqa: E402

D = REPO_ROOT / "results/phase3_2_fisher_plugin_coupling"
VARIANTS = ("fitted", "oracle_D", "full_oracle")
SEED, REPS = 33, 500


def main() -> None:
    outs = [D / "supplement_ceiling_by_condition.csv", D / "supplement_ceiling_summary.csv"]
    if any(p.exists() for p in outs):
        raise SystemExit("supplement outputs exist; refusing to overwrite")
    df = pd.read_csv(D / "track_level_paired.csv")
    h = df[df.split == "heldout"]
    ok = np.isfinite(h.e)
    for v in VARIANTS:
        ok &= np.isfinite(h[f"se_{v}"]) & (h[f"se_{v}"] > 0)
    h = h[ok]
    rng = np.random.default_rng(SEED)
    rows = []
    for (cls, cond), g in h.groupby(["class", "condition"]):
        if len(g) < MIN_CELL:
            continue
        r = {"class": cls, "condition": cond, "n": len(g)}
        for v in VARIANTS:
            se = g[f"se_{v}"].to_numpy()
            r[f"observed_{v}"] = spearman(se, g.abs_e)
            r[f"ceiling_{v}"] = float(np.nanmean([spearman(se, np.abs(se * rng.standard_normal(len(se)))) for _ in range(REPS)]))
            r[f"sd_log_se_{v}"] = float(np.std(np.log(se)))
        rows.append(r)
    t = pd.DataFrame(rows)
    summ = t.groupby("class").agg(n_tracks=("n", "sum"), n_cells=("n", "size"),
                                  **{f"{k}_{v}": (f"{k}_{v}", "mean") for k in ("observed", "ceiling", "sd_log_se") for v in VARIANTS}).reset_index()
    t.to_csv(outs[0], index=False)
    summ.to_csv(outs[1], index=False)
    print(summ.round(3).T.to_string())


if __name__ == "__main__":
    main()
