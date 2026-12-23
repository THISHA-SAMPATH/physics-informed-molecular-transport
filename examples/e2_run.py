"""E2 runner: profile, Wald and Bayesian intervals on the same tracks (docs/e2_competitors/specification.md).

    --write-freeze FILE   record source hashes (once, with user approval)
    --smoke               pilot seed, for timing and crash checks; never score its output as E2 data
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples import e1_motion_type as e1  # noqa: E402
from examples.e2_competitors import bayes_intervals, wald_interval  # noqa: E402
from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig  # noqa: E402
from src.uncertainty.global_profile import GlobalProfile, TrackSpectra, profile_global  # noqa: E402
from src.uncertainty.identifiable_intervals import IntervalSpec  # noqa: E402

E2_SEED = 20270201
SMOKE_SEED = 99990003
TRACKS = 300
WINDOW = (1e-4, 1e2)
SOURCES = sorted({"examples/e2_run.py", "examples/e2_competitors.py", "examples/e2_score.py", "examples/e1_motion_type.py",
                  "examples/m12_summarise.py", *(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "src").rglob("*.py"))})


def grid() -> list[dict]:
    return [{**c, "cell": i} for i, c in enumerate(c for c in e1.grid() if c["class"] in e1.IN_FAMILY)]


def analyse(inc, model: str, sigma_ext: float, cfg: MechanisticFitConfig) -> list[dict]:
    """All methods for both sigma modes. Uses observable data, the motion class and the external sigma only."""
    spectra = TrackSpectra(inc, cfg)
    spectra.parts(model == "confined")  # shared decompositions, so that method times are comparable
    window = MechanisticFitConfig(d_bounds=WINDOW)
    rows = []
    for mode in e1.SIGMA_MODES:
        kw = {"sigma_mode": mode, **({"sigma_ext": sigma_ext, "sigma_ext_log_sd": e1.EXT_LOG_SD} if mode == "external" else {})}
        spec = IntervalSpec(model, reml=True, cfg=cfg, **kw)
        spec_w = IntervalSpec(model, reml=True, cfg=window, **kw)
        state = {}

        def profile():
            state["p"] = profile_global(inc, spec, spectra).as_dict()
            return {"profile": state["p"]}

        def wald():
            p = state["p"]
            if p["category"] == "not_computable":
                raise ValueError("no maximum")
            return {"wald": wald_interval(GlobalProfile(inc, spec, spectra), p["log_d_hat"], p["log_kappa_hat"], p["log_sigma_hat"])}

        def bayes():
            return bayes_intervals(GlobalProfile(inc, spec, spectra))

        def bayes_w():
            return {"bayes_et_w": bayes_intervals(GlobalProfile(inc, spec_w, TrackSpectra(inc, window)))["bayes_et"]}

        def profile_ml():
            return {"profile_ml": profile_global(inc, IntervalSpec(model, reml=False, cfg=cfg, **kw), spectra).as_dict()}

        for names, fn in ((("profile",), profile), (("wald",), wald), (("bayes_et", "bayes_hpd"), bayes), (("bayes_et_w",), bayes_w),
                          (("profile_ml",), profile_ml)):
            t = time.perf_counter()
            try:
                res = fn()
            except Exception as exc:  # recorded, never dropped
                res = {n: {"category": "not_computable", "notes": repr(exc)[:160]} for n in names}
            sec = time.perf_counter() - t
            rows.extend({"sigma_mode": mode, "method": n, "seconds": sec, **r} for n, r in res.items())
    return rows


def run_cell(cell: dict, tracks: int, out: str, deadline: float, seed: int) -> str:
    shard = Path(out) / "shards" / f"cell_{cell['cell']:04d}.csv"
    done = shard.with_suffix(".done.json")
    if done.exists():
        return f"skip {cell['cell']}"
    if time.time() > deadline:
        return f"deferred {cell['cell']} (time budget reached; rerun to resume)"
    cfg, rows, t0 = MechanisticFitConfig(), [], time.time()
    for i in range(tracks):
        inc, sigma_ext, truth = e1.simulate(cell, np.random.default_rng(np.random.SeedSequence([seed, cell["cell"], i])))
        base = {**cell, "track": i, "m_increments": inc.m, **truth, "sigma_ext": sigma_ext}
        rows.extend({**base, **r} for r in analyse(inc, cell["class"], sigma_ext, cfg))
    shard.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(shard)
    write_json_atomic(done, {"cell": cell["cell"], "tracks": tracks, "rows": len(rows), "seconds": time.time() - t0})
    return f"cell {cell['cell']} ({cell['class']}, n={cell['n_frames']}) {time.time() - t0:.1f}s"


def hashes() -> dict[str, str]:
    return {s: hashlib.sha256((REPO_ROOT / s).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for s in SOURCES}


def check_freeze(path: Path | None) -> None:
    if path is None or not path.exists():
        raise SystemExit("E2 run refused: no freeze file (--freeze). Use --smoke for timing checks")
    frozen, now = json.loads(path.read_text(encoding="utf-8"))["source_sha256"], hashes()
    changed = sorted(k for k in set(frozen) | set(now) if frozen.get(k) != now.get(k))
    if changed:
        raise SystemExit(f"E2 run refused: code changed since the freeze: {changed}")


def chunk(cells: list[dict], index: int, k: int) -> list[dict]:
    """Confined cells first (they take most of the time), longest first, dealt out in turn."""
    if not 1 <= index <= k:
        raise ValueError("chunk index must be in 1..k")
    return sorted(cells, key=lambda c: (c["class"] != "confined", -c["n_frames"], c["cell"]))[index - 1::k]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--freeze", type=Path)
    ap.add_argument("--write-freeze", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tracks", type=int, default=1, help=f"smoke only; the real run always uses {TRACKS}")
    ap.add_argument("--chunk", default="1/1")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.write_freeze:
        if args.write_freeze.exists():
            raise SystemExit("a freeze file already exists; it is never overwritten")
        write_json_atomic(args.write_freeze, {"experiment": "e2_competitors", "root_seed": E2_SEED, "tracks": TRACKS,
                                              "n_cells": len(grid()), "source_sha256": hashes()})
        print(f"code frozen -> {args.write_freeze}")
        return
    if args.out is None:
        raise SystemExit("--out is required")
    if not args.smoke:
        check_freeze(args.freeze)
    seed, tracks = (SMOKE_SEED, args.tracks) if args.smoke else (E2_SEED, TRACKS)
    cfg = {"experiment": "e2_smoke" if args.smoke else "e2_competitors", "root_seed": seed, "tracks_per_cell": tracks, "grid": grid()}
    path = args.out / "run_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != cfg:
            raise SystemExit("existing run has different settings; use a new --out")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, cfg)
    i, k = (int(v) for v in args.chunk.split("/"))
    deadline = time.time() + 3600 * args.max_hours if args.max_hours else math.inf
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(run_cell, c, tracks, str(args.out), deadline, seed) for c in chunk(grid(), i, k)]):
            print(fut.result(), flush=True)
    with open(args.out / "provenance_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"chunk": args.chunk, "smoke": args.smoke, "seconds": time.time() - t0,
                             "provenance": collect_provenance(SOURCES)}) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
