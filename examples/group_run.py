"""The single confirmation run (docs/group_comparison/specification.md).

    python examples/group_run.py freeze            # hash code, design and data
    python examples/group_run.py run               # refuses without a matching freeze or if results exist
    python examples/group_run.py rehearse          # practice data only
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples import group_data, group_study as gs  # noqa: E402
from examples.group_comparison_check import gem, per_movie, spoton  # noqa: E402

SEED, MIN_POINTS = 99990013, 5
FREEZE, OUT = ROOT / "docs/group_comparison/freeze.json", ROOT / "results/group_v1"
CODE = ["examples/group_run.py", "examples/group_data.py", "examples/group_study.py", "examples/group_methods_pilot.py", "examples/group_comparison_check.py", "docs/group_comparison/specification.md"]
SETS = {"proteins": ("saspt",), "other laboratories": ("mrna", "dhodh", "pol2")}
CONTROL = {"proteins": ("u2os_h2b-halotag_pajfx549", "u2os_halotag_pajfx549"), "other laboratories": ("Halo-RPB1", "1xNLS-Halo"), "rehearsal": ("H2B 7ms", "NLS 7ms")}


def file_hash(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b.replace(b"\r\n", b"\n") if p.suffix in (".py", ".md") else b)
    return h.hexdigest()


def hashes() -> dict:
    data = [*map(Path, group_data.files("saspt")), *group_data.ZIPS.values()]
    return {"code": {p: file_hash(ROOT / p) for p in CODE}, "data": {p.name: file_hash(p) for p in data}}


def noise_free(d: pd.DataFrame) -> float:
    """ln of the covariance-based 4 D dt of one movie: mean squared step plus twice the mean product of neighbouring steps."""
    d = d.sort_values(["track", "frame"])
    ok = ((d.track.diff() == 0) & (d.frame.diff() == 1)).to_numpy()
    dx, dy = d.x.diff().to_numpy(), d.y.diff().to_numpy()
    both = ok[1:] & ok[:-1]
    v = np.mean(dx[ok] ** 2 + dy[ok] ** 2) + 2 * np.mean((dx[1:] * dx[:-1] + dy[1:] * dy[:-1])[both])
    return float(np.log(v)) if v > 0 else np.nan


def movie(job: tuple[str, str]) -> dict | None:
    meta, d = group_data.load(job)
    if not group_data.keep(meta):
        return None
    m = per_movie(d, MIN_POINTS, meta)
    return m and {**m, "clean": noise_free(d)}


def repeats(ms: list[dict]) -> pd.DataFrame:
    """Whole repeats of one condition against each other (at least 3 movies each); a difference may be real variation between days."""
    rows = []
    for g in sorted({m["group"] for m in ms}):
        b = pd.DataFrame([(m["batch"], m["v"].mean()) for m in ms if m["group"] == g], columns=["b", "m"]).groupby("b").m.apply(np.array)
        for i, j in combinations([k for k in b.index if len(b[k]) >= 3], 2):
            rows.append({"group": g, "a": i, "b": j, "n_a": len(b[i]), "n_b": len(b[j]), "p": float(stats.ttest_ind(b[i], b[j], equal_var=False).pvalue)})
    return pd.DataFrame(rows, columns=["group", "a", "b", "n_a", "n_b", "p"])


def control(ms: list[dict], names: tuple[str, str], k: int = 5, splits: int = 2000) -> dict:
    a, b = (np.array([m["v"].mean() for m in ms if m["group"] == n]) for n in names)
    rng = np.random.default_rng([SEED, 7])
    x, y = (np.array([rng.permutation(v)[:k] for _ in range(splits)]) for v in (a, b))
    found = float((stats.ttest_ind(x, y, axis=1, equal_var=False).pvalue < .05).mean())
    return {"groups": names, "movies": (len(a), len(b)), "ln_difference": float(b.mean() - a.mean()), "found": found, "pass": found >= .95}


def score(name: str, ms: list[dict], development: list[dict], mapper, splits: int = gs.SPLITS) -> tuple[dict, dict]:
    t = gs.table(ms, development, SEED, splits, mapper)
    out = gs.criteria(t, development, SEED)
    out["G5"] = control(ms, CONTROL[name])
    r = repeats(ms)
    out["repeats"] = {"pairs": len(r), "share_p_below_0.05": float((r.p < .05).mean()) if len(r) else None}
    if all("clean" in m for m in ms):
        c = [{**m, "v": np.full(2, m["clean"])} for m in ms if np.isfinite(m["clean"])]
        rows, rng = [], np.random.default_rng([SEED, 8])
        for g in gs.spreads(c).index:
            v = np.array([m["clean"] for m in c if m["group"] == g])
            k = min(5, len(v) // 2)
            o = np.array([rng.permutation(len(v))[:2 * k] for _ in range(splits)])
            rows.append(float((stats.ttest_ind(v[o[:, :k]], v[o[:, k:]], axis=1, equal_var=False).pvalue < .05).mean()))
        out["noise_free"] = {"movies_without_value": len(ms) - len(c), "welch_false_rate": float(np.mean(rows)), "worst": float(max(rows))}
    movies = pd.DataFrame([{k: v for k, v in m.items() if k not in ("v", "steps")} | {"tracks": len(m["v"]), "mean": m["v"].mean(), "sampling_var": m["v"].var(ddof=1) / len(m["v"])} for m in ms])
    return out, {"rates": t, "repeats": r, "movies": movies}


def clean(x):
    return {str(k): clean(v) for k, v in x.items()} if isinstance(x, dict) else [clean(v) for v in x] if isinstance(x, (list, tuple)) else x.item() if isinstance(x, np.generic) else x


def main() -> None:
    mode, t0 = sys.argv[1], time.time()
    if mode == "freeze":
        if FREEZE.exists():
            sys.exit("freeze exists")
        FREEZE.write_text(json.dumps({"seed": SEED, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, **hashes()}, indent=1), encoding="utf-8", newline="\n")
        print("frozen")
        return
    with ProcessPoolExecutor(3) as ex:
        if mode == "rehearse":
            print(json.dumps(clean(score("rehearsal", spoton(), gem(), ex.map, 500)[0]), indent=1))
        elif mode == "run":
            if not FREEZE.exists() or OUT.exists():
                sys.exit("no freeze, or results exist")
            f = json.loads(FREEZE.read_text(encoding="utf-8"))
            if {k: f[k] for k in ("code", "data")} != hashes():
                sys.exit("code, design or data differ from the freeze")
            dev = gem() + spoton()
            result = {}
            OUT.mkdir(parents=True)
            for name, parts in SETS.items():
                ms = [m for m in ex.map(movie, [(n, p) for n in parts for p in group_data.files(n)], chunksize=4) if m]
                result[name], tables = score(name, ms, dev, ex.map)
                for k, v in tables.items():
                    v.to_csv(OUT / f"{name.replace(' ', '_')}_{k}.csv", index=False)
            (OUT / "criteria.json").write_text(json.dumps(clean(result), indent=1), encoding="utf-8", newline="\n")
            print(json.dumps(clean(result), indent=1))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
