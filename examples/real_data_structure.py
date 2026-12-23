"""Structure of the real datasets before any interval is computed (docs/real_data/plan.md): units, time steps, gaps, lengths, trap jumps."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAP = ROOT / "data/raw/variance_sum_rule_10705766/v1/SwitchingTrap.zip"
GEM = ROOT / "data/raw/gem_24546145/v1"
LAGS = (1, 2, 5, 10, 20, 50, 100, 200, 500)


def trap(name: str) -> dict:
    with zipfile.ZipFile(TRAP) as z, z.open(name) as f:
        t, x, force = pd.read_csv(f, sep=r"\s+", header=None, dtype=np.float64).to_numpy().T
    dt = np.diff(t)
    # force = s (x - centre): high-frequency increments give the slope, because the centre is constant between jumps
    slope = np.polyfit(np.diff(x), np.diff(force), 1)[0]
    centre = x - force / slope
    c = pd.Series(centre).rolling(50, center=True, min_periods=1).median().to_numpy()
    lo, hi = np.quantile(c, [0.05, 0.95])
    up = c > (lo + hi) / 2
    jumps = np.flatnonzero(np.diff(up.astype(int)))
    dwell = np.diff(np.r_[0, jumps, len(x)]) * np.median(dt)
    return {"file": name.split("/")[-1], "n": len(x), "dt_us": np.median(dt) * 1e6, "irregular_steps": int((np.abs(dt / np.median(dt) - 1) > 0.05).sum()),
            "seconds": t[-1] - t[0], "slope_pN_per_nm": slope, "centre_gap_nm": hi - lo, "centre_sd_within_nm": float(np.std(c[up] - np.median(c[up]))),
            "n_jumps": len(jumps), "median_dwell_ms": float(np.median(dwell) * 1e3), "dwell_over_30ms": int((dwell > 0.03).sum()),
            "sd_x_minus_centre_nm": float(np.std(x - c)), **{f"var_inc_lag{k}": float(np.var(x[k:] - x[:-k])) for k in LAGS}}


def gem(path: str) -> tuple[dict, np.ndarray]:
    d = pd.read_csv(path)
    n = d.groupby("Trajectory").size().to_numpy()
    s = d.Trajectory.to_numpy()[1:] == d.Trajectory.to_numpy()[:-1]
    gap = np.diff(d.Frame.to_numpy())[s]
    step = np.hypot(np.diff(d.x), np.diff(d.y))[s]
    p = Path(path).stem
    return {"file": p, "cell": "yeast" if "Basal" in p else "hela_or_unknown", "particle": "PfV 40 nm" if "PfV" in p else "QtE 50 nm", "tracks": n.size, "frames": int(d.Frame.max()) + 1,
            "median_length": float(np.median(n)), "n_ge_10": int((n >= 10).sum()), "n_ge_30": int((n >= 30).sum()), "n_ge_60": int((n >= 60).sum()), "gap_share": float((gap > 1).mean()),
            "max_gap": int(gap.max()), "bad_order": int((gap < 1).sum()), "nan": int(d[["x", "y"]].isna().sum().sum()), "duplicate_steps": float((step == 0).mean()),
            "median_step": float(np.median(step)), "x_max": float(d.x.max()), "y_max": float(d.y.max())}, n


def main() -> None:
    out = Path(sys.argv[1])
    with zipfile.ZipFile(TRAP) as z:
        names = sorted(i.filename for i in z.infolist() if i.filename.endswith(".txt") and "__MACOSX" not in i.filename)
    with ProcessPoolExecutor(3) as ex:
        t = pd.DataFrame(ex.map(trap, names))
        g = pd.DataFrame([r for r, _ in ex.map(gem, sorted(str(p) for p in GEM.glob("Traj*.csv")))])
    t.to_csv(out / "trap_files.csv", index=False, lineterminator="\n")
    g.to_csv(out / "gem_files.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_rows", 100)
    print(t.iloc[:, :12].round(3).to_string())
    print(t.iloc[:, [0, *range(12, 21)]].round(2).to_string())
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
