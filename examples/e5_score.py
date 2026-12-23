"""E5 scoring (docs/e5_video/specification.md, section 5). Written before any E5 data existed. Truth is used only here.

Tracks from one video share D, so every interval below resamples whole videos (cluster bootstrap).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples.e2_score import measure  # noqa: E402

FLOOR, B, SEED, MIN_INFORMATIVE = 0.92, 4000, 1, 100
NOISE_OK = (0.8, 1.25)
KEYS = ["class", "density", "exposure"]


def boot_share(g: pd.DataFrame, column: str = "hit") -> tuple[float, float, float]:
    """Share and 95% cluster-bootstrap interval over videos. A perfect score gets the rule-of-three lower limit instead of 1."""
    t = g.groupby(["cell", "video"])[column].agg(["sum", "size"]).to_numpy(float)
    p = t[:, 0].sum() / t[:, 1].sum()
    if p == 1.0:
        return 1.0, 1.0 - 3.0 / len(t), 1.0
    i = np.random.default_rng(SEED).integers(len(t), size=(B, len(t)))
    s = t[i].sum(axis=1)
    lo, hi = np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])
    return float(p), float(lo), float(hi)


def group_result(g: pd.DataFrame) -> dict:
    inf = g[g.informative]
    c = boot_share(g)
    ci = boot_share(inf) if len(inf) >= MIN_INFORMATIVE else None
    return {"n_tracks": len(g), "n_videos": int(g.groupby(["cell", "video"]).ngroups), "coverage": c, "n_informative": len(inf), "coverage_informative": ci,
            "share_informative": float(g.informative.mean()), "median_cwidth": float(g.cwidth.median()),
            "interval_too_low": float(g.below.mean()), "interval_too_high": float(g.above.mean()), "not_computable": float((g.category == "not_computable").mean()),
            "mixed_tracks": float((g.n_owners > 1).mean()), "acceptable": bool(c[1] > FLOOR and ci is not None and ci[1] > FLOOR)}


def linking_effect(g: pd.DataFrame) -> tuple[float, float, float]:
    """Coverage with true links minus coverage with the linker, resampling videos."""
    t = g[g.method.isin(["ideal_links", "video"])].groupby(["cell", "video", "method"]).hit.agg(["sum", "size"]).unstack(fill_value=0)
    a = t[[("sum", "ideal_links"), ("size", "ideal_links"), ("sum", "video"), ("size", "video")]].to_numpy(float)
    f = lambda s: s[..., 0] / s[..., 1] - s[..., 2] / s[..., 3]  # noqa: E731
    s = a[np.random.default_rng(SEED).integers(len(a), size=(B, len(a)))].sum(axis=1)
    return (float(f(a.sum(axis=0))), *(float(q) for q in np.quantile(f(s), [0.025, 0.975])))


def evaluate(df: pd.DataFrame, videos: pd.DataFrame) -> list[dict]:
    out = []
    for k, g in df.groupby(KEYS):
        vid = videos[(videos[KEYS] == list(k)).all(axis=1)]
        ratio = float(vid.median_error_ratio.median())
        out.append({**dict(zip(KEYS, (k[0], int(k[1]), float(k[2])))), "methods": {m: group_result(h) for m, h in g.groupby("method")},
                    "linking_effect": linking_effect(g), "noise_ratio": ratio, "noise_ok": bool(NOISE_OK[0] <= ratio <= NOISE_OK[1])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    cfg = json.loads((args.run / "run_config.json").read_text(encoding="utf-8"))
    if cfg["experiment"] != "e5_video":
        raise SystemExit(f"not an E5 run: {cfg['experiment']}")
    n = len(list((args.run / "shards").glob("*.done.json")))
    if n != len(cfg["grid"]):
        raise SystemExit(f"incomplete run: {n} of {len(cfg['grid'])} cells")
    read = lambda pat: pd.concat([pd.read_csv(f) for f in sorted((args.run / "shards").glob(pat))], ignore_index=True)  # noqa: E731
    df, videos = measure(read("cell_*.csv")), read("videos_*.csv")
    res = evaluate(df, videos)
    out = args.run / "scores"
    out.mkdir(exist_ok=True)
    (out / "criteria.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    rows = []
    for k, g in df.groupby(["cell", *KEYS, "photons", "method"]):
        r = group_result(g)
        rows.append({**dict(zip(["cell", *KEYS, "photons", "method"], k)), **{a: b[0] if isinstance(b, tuple) else b for a, b in r.items() if a != "acceptable"}})
    pd.DataFrame(rows).to_csv(out / "cells.csv", index=False, lineterminator="\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
