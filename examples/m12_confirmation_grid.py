"""Milestone 13: confirmation grid and extrapolation set (spec sections 6-7, amendment A2). RUN ONCE, after the code freeze.

Same estimators, scoring columns and shards as ``m12_dev_grid.py`` (its ``run_cell`` is called unchanged), with new grid values and a new
root seed. Without ``--smoke`` it needs a freeze file whose SHA-256 values match every source file, so results cannot come
from code that changed after the freeze.

    --write-freeze docs/milestone13_confirmation/code_freeze.json     record the hashes (do this once, with user approval)
    --smoke        different root seed, for timing and crash checks; its output must never be used as confirmation
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples import m12_dev_grid as dev  # noqa: E402
from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.physics.gaussian_models import increments_from_track  # noqa: E402

CONFIRM_SEED = 20261231
SMOKE_SEED = 99990001
TRACKS = 300
LENGTHS = (15, 45, 90)
NOISE = (0.03, 0.3, 2.0)
KAPPA_DT = (0.1, 0.6)
PECLET = 2.0
R_RECT = 1.0 / 6.0
R_MAX = 0.25
# Everything the run can import, plus the scoring code, so that neither can change unnoticed after the freeze.
SOURCES = sorted({"examples/m12_confirmation_grid.py", "examples/m12_dev_grid.py", "examples/m12_summarise.py", "examples/m13_evaluate_criteria.py",
                  *(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "src").rglob("*.py"))})
COST = {"brownian": 0.3, "directed": 0.3, "confined": 22.0}  # CPU-s per track, from the development smoke run; chunk balance only


def _cell(cls, n, x, extra, gaps, r, part):
    return {"class": cls, "n_frames": n, "reduced_noise": x, "peclet": PECLET if cls == "directed" else None,
            "kappa_dt": extra if cls == "confined" else None, "gaps": gaps, "blur_r": r, "part": part}


def grid() -> list[dict]:
    """108 confirmation cells (interpolation), then 16 extrapolation cells (one factor outside the range at a time)."""
    cells = []
    for cls in ("brownian", "directed", "confined"):
        extras = KAPPA_DT if cls == "confined" else (None,)
        rs = (0.0,) if cls == "confined" else dev.BLUR_R
        for n, x, e, g, r in itertools.product(LENGTHS, NOISE, extras, dev.GAPS, rs):
            cells.append(_cell(cls, n, x, e, g, r, "confirmation"))
    for cls in ("brownian", "directed", "confined"):
        for e in (KAPPA_DT if cls == "confined" else (None,)):
            cells.append(_cell(cls, 200, 0.3, e, "none", 0.0, "extrapolation_n"))
            cells.append(_cell(cls, 45, 10.0, e, "none", 0.0, "extrapolation_noise"))
    for x in NOISE:
        cells.append(_cell("confined", 45, x, 3.0, "none", 0.0, "extrapolation_kappa"))
    for cls in ("brownian", "directed"):
        for x in (0.3, 2.0):
            cells.append(_cell(cls, 45, x, None, "none", R_MAX, "extrapolation_blur"))
    cells.append(_cell("confined", 200, 2.0, 0.1, "none", 0.0, "extrapolation_n"))
    for i, c in enumerate(cells):
        c["cell"] = i
    return cells


def simulate(cell: dict, rng):
    """dev.simulate, plus the R = 1/4 case, which a rectangular shutter cannot produce (its maximum is 1/6).

    R = 1/4 is the largest possible blur: half of the light at the start and half at the end of each frame, so the observation is the mean
    of the positions at the two frame ends plus noise.
    """
    if cell["blur_r"] <= R_RECT + 1e-12:
        return dev.simulate(cell, rng)
    import numpy as np
    n, dt = cell["n_frames"], dev.DT
    d = float(math.exp(rng.uniform(*np.log(dev.D_RANGE))))
    sigma = math.sqrt(cell["reduced_noise"] * d * dt)
    v = 2.0 * cell["peclet"] * math.sqrt(d / ((n - 1) * dt)) if cell["class"] == "directed" else 0.0
    ang = float(rng.uniform(-math.pi, math.pi))
    steps = rng.normal(0.0, math.sqrt(2.0 * d * dt), size=(n, 2)) + np.array([math.cos(ang), math.sin(ang)]) * v * dt
    pos = np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])
    obs = 0.5 * (pos[:-1] + pos[1:]) + rng.normal(0.0, sigma, size=(n, 2))
    f = np.arange(n)
    return increments_from_track(f, obs[:, 0], obs[:, 1], f * dt), d, sigma


def _worker(cell: dict, tracks: int, out: str, deadline: float, seed: int) -> str:
    """run_cell with this grid's seed and simulator. Set here because worker processes do not inherit changed globals."""
    old = dev.ROOT_SEED, dev.simulate
    try:
        dev.ROOT_SEED = seed
        if cell["blur_r"] > R_RECT + 1e-12:
            dev.simulate = simulate
        return dev.run_cell(cell, tracks, out, deadline)
    finally:
        dev.ROOT_SEED, dev.simulate = old


def hashes() -> dict[str, str]:
    """SHA-256 of each source file, with line endings normalised so that Windows and Linux checkouts agree."""
    return {s: hashlib.sha256((REPO_ROOT / s).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for s in SOURCES}


def check_freeze(path: Path | None) -> None:
    if path is None or not path.exists():
        raise SystemExit("confirmation run refused: no code-freeze file (--freeze). Use --smoke for timing checks")
    frozen = json.loads(path.read_text(encoding="utf-8"))["source_sha256"]
    now = hashes()
    changed = sorted(k for k in set(frozen) | set(now) if frozen.get(k) != now.get(k))
    if changed:
        raise SystemExit(f"confirmation run refused: code changed since the freeze: {changed}")


def chunk(cells: list[dict], index: int, k: int) -> list[dict]:
    if not 1 <= index <= k:
        raise ValueError("chunk index must be in 1..k")
    cost = lambda c: COST[c["class"]] * (2.0 if c["n_frames"] == 200 else 1.0)  # noqa: E731
    loads, parts = [0.0] * k, [[] for _ in range(k)]
    for c in sorted(cells, key=lambda c: (-cost(c), c["cell"])):
        j = min(range(k), key=lambda q: (loads[q], q))
        parts[j].append(c)
        loads[j] += cost(c)
    return parts[index - 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--freeze", type=Path)
    ap.add_argument("--write-freeze", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tracks", type=int, default=None, help=f"smoke only; the confirmation always uses {TRACKS}")
    ap.add_argument("--chunk", default="1/1")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.write_freeze:
        if args.write_freeze.exists():
            raise SystemExit("a freeze file already exists; it is never overwritten")
        args.write_freeze.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(args.write_freeze, {"methods_version": dev.METHODS_VERSION, "root_seed": CONFIRM_SEED, "tracks": TRACKS,
                                              "n_cells": len(grid()), "source_sha256": hashes()})
        print(f"code frozen -> {args.write_freeze}")
        return
    if args.out is None:
        raise SystemExit("--out is required")
    if args.smoke:
        seed, tracks = SMOKE_SEED, args.tracks or 1
    else:
        if args.tracks not in (None, TRACKS):
            raise SystemExit(f"the confirmation run uses exactly {TRACKS} tracks per cell")
        check_freeze(args.freeze)
        seed, tracks = CONFIRM_SEED, TRACKS
    cfg = {"experiment": "m12_confirmation_smoke" if args.smoke else "m13_confirmation", "root_seed": seed, "tracks_per_cell": tracks,
           "methods_version": dev.METHODS_VERSION, "grid": grid()}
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
        for fut in as_completed([ex.submit(_worker, c, tracks, str(args.out), deadline, seed) for c in chunk(grid(), i, k)]):
            print(fut.result(), flush=True)
    with open(args.out / "provenance_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"chunk": args.chunk, "smoke": args.smoke, "seconds": time.time() - t0,
                             "provenance": collect_provenance(SOURCES)}) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
