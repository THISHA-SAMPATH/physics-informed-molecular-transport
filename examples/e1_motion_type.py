"""E1: intervals for D when the motion type is wrong or unknown (docs/e1_motion_type/specification.md).

Stores, for every track, the frozen interval and the maximised ML log-likelihood under each motion class. The rules (BIC, union, ...)
are applied afterwards by ``e1_score.py``. Nothing in the frozen Milestone 13 code is changed; it is only imported.

    --write-freeze FILE   record source hashes (once, with user approval)
    --smoke               pilot seed, for timing and crash checks; never score its output as E1 data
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

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track  # noqa: E402
from src.simulation import models as sim  # noqa: E402
from src.simulation.config import BrownianParams, DirectedParams, SwitchingParams, SwitchingStateSpec  # noqa: E402
from src.uncertainty.global_profile import GlobalProfile, TrackSpectra, profile_global  # noqa: E402
from src.uncertainty.identifiable_intervals import IntervalSpec  # noqa: E402

E1_SEED = 20270115
SMOKE_SEED = 99990002
TRACKS = 300
DT = 0.05
D_RANGE = (0.05, 1.0)
EXT_LOG_SD = 0.2
LENGTHS = (15, 45, 90)
NOISE = (0.03, 0.3, 2.0)
P_SWITCH = 0.05
SWITCH_PE = 3.0
D_RATIO = 10.0
CTRW_ALPHA = 0.7
CTRW_MIN_WAIT = DT / 2
MODELS = ("brownian", "directed", "confined")
SIGMA_MODES = ("external", "free")
IN_FAMILY = MODELS
TRUTHS = (("brownian", None), ("directed", 1.0), ("directed", 3.0), ("confined", 0.1), ("confined", 0.6),
          ("switch_drift", None), ("switch_d", None), ("ctrw", None))
SOURCES = sorted({"examples/e1_motion_type.py", "examples/e1_score.py", "examples/m12_summarise.py",
                  *(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "src").rglob("*.py"))})


def grid() -> list[dict]:
    return [{"cell": i, "class": cls, "n_frames": n, "reduced_noise": x, "peclet": e if cls == "directed" else None,
             "kappa_dt": e if cls == "confined" else None}
            for i, ((cls, e), n, x) in enumerate(itertools.product(TRUTHS, LENGTHS, NOISE))]


def ctrw_jump_scale(d: float, duration: float) -> float:
    """Per-axis jump SD for which the asymptotic mean number of jumps gives MSD(T) = 4 D T."""
    a = CTRW_ALPHA
    mean_jumps = math.sin(math.pi * a) / (math.pi * a) * (duration / CTRW_MIN_WAIT) ** a
    return math.sqrt(2.0 * d * duration / mean_jumps)


def simulate(cell: dict, rng: np.random.Generator):
    """(observed increments, external sigma, truth used only for scoring)."""
    n, cls = cell["n_frames"], cell["class"]
    duration = (n - 1) * DT
    d = float(math.exp(rng.uniform(*np.log(D_RANGE))))
    sigma = math.sqrt(cell["reduced_noise"] * d * DT)
    start, angle = (0.0, 0.0), float(rng.uniform(-math.pi, math.pi))
    common = {"num_observations": n, "dt": DT, "rng": rng}
    truth = {"log_D_true": math.log(d), "log_D_nominal": math.log(d), "sigma_true": sigma, "n_events": math.nan}
    if cls == "brownian":
        pos = sim.simulate_brownian(diffusion_coefficient=d, initial_position=start, **common)
    elif cls == "directed":
        v = 2.0 * cell["peclet"] * math.sqrt(d / duration)
        pos = sim.simulate_directed(diffusion_coefficient=d, velocity=v, direction_angle=angle, initial_position=start, **common)
    elif cls == "confined":
        kappa = cell["kappa_dt"] / DT
        first = tuple(rng.normal(0.0, math.sqrt(d / kappa), size=2))  # stationary start
        pos = sim.simulate_confined_ou(diffusion_coefficient=d, confinement_strength=kappa, confinement_center=start,
                                       initial_position=first, **common)
    elif cls in ("switch_drift", "switch_d"):
        if cls == "switch_drift":
            v = 2.0 * SWITCH_PE * math.sqrt(d / duration)
            second = SwitchingStateSpec("b", "directed", DirectedParams(diffusion_coefficient=d, velocity=v, direction_angle=angle))
        else:
            second = SwitchingStateSpec("b", "brownian", BrownianParams(diffusion_coefficient=d / D_RATIO))
            truth["log_D_true"] = math.nan
        params = SwitchingParams(states=(SwitchingStateSpec("a", "brownian", BrownianParams(diffusion_coefficient=d)), second),
                                 transition_matrix=((1 - P_SWITCH, P_SWITCH), (P_SWITCH, 1 - P_SWITCH)))
        pos, labels = sim.simulate_switching(switching_params=params, initial_position=start, **common)
        used = labels[:-1]  # the last state produces no step
        truth["n_events"] = sum(a != b for a, b in zip(used, used[1:]))
    elif cls == "ctrw":
        truth["log_D_true"] = math.nan
        pos, truth["n_events"] = sim.simulate_subdiffusion_ctrw(waiting_time_exponent=CTRW_ALPHA, min_waiting_time=CTRW_MIN_WAIT,
                                                                jump_scale=ctrw_jump_scale(d, duration), initial_position=start, **common)
    else:
        raise ValueError(cls)
    obs = sim.apply_localization_noise(pos, sigma, rng)
    sigma_ext = sigma * math.exp(EXT_LOG_SD * float(rng.standard_normal()))
    f = np.arange(n)
    return increments_from_track(f, obs[:, 0], obs[:, 1], f * DT), sigma_ext, truth


def analyse(inc, sigma_ext: float, cfg: MechanisticFitConfig) -> list[dict]:
    """Frozen interval and maximised ML log-likelihood for each motion class and sigma mode. Uses observable data only."""
    spectra = TrackSpectra(inc, cfg)
    rows = []
    for mode, model in itertools.product(SIGMA_MODES, MODELS):
        kw = {"sigma_mode": mode, "cfg": cfg, **({"sigma_ext": sigma_ext, "sigma_ext_log_sd": EXT_LOG_SD} if mode == "external" else {})}
        row = {"sigma_mode": mode, "model": model, "l_ml": math.nan}
        try:
            row.update(profile_global(inc, IntervalSpec(model, reml=True, **kw), spectra).as_dict())
            if model == "brownian":  # no mean parameters: REML and ML are the same
                row["l_ml"] = row["l_hat"]
            else:
                prof = GlobalProfile(inc, IntervalSpec(model, reml=False, **kw), spectra)
                row["l_ml"] = prof.maximum(prof.coarse())[1]
        except Exception as exc:  # recorded, never dropped
            row.update(category="not_computable", notes=repr(exc)[:160])
        rows.append(row)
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
        inc, sigma_ext, truth = simulate(cell, np.random.default_rng(np.random.SeedSequence([seed, cell["cell"], i])))
        t = time.time()
        res = analyse(inc, sigma_ext, cfg)
        base = {**cell, "track": i, "m_increments": inc.m, **truth, "sigma_ext": sigma_ext, "track_seconds": time.time() - t}
        rows.extend({**base, **r} for r in res)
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
        raise SystemExit("E1 run refused: no freeze file (--freeze). Use --smoke for timing checks")
    frozen, now = json.loads(path.read_text(encoding="utf-8"))["source_sha256"], hashes()
    changed = sorted(k for k in set(frozen) | set(now) if frozen.get(k) != now.get(k))
    if changed:
        raise SystemExit(f"E1 run refused: code changed since the freeze: {changed}")


def chunk(cells: list[dict], index: int, k: int) -> list[dict]:
    """Every k-th cell after sorting by length, so that chunks have similar cost. Longest first."""
    if not 1 <= index <= k:
        raise ValueError("chunk index must be in 1..k")
    return sorted(cells, key=lambda c: (-c["n_frames"], c["cell"]))[index - 1::k]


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
        write_json_atomic(args.write_freeze, {"experiment": "e1_motion_type", "root_seed": E1_SEED, "tracks": TRACKS,
                                              "n_cells": len(grid()), "source_sha256": hashes()})
        print(f"code frozen -> {args.write_freeze}")
        return
    if args.out is None:
        raise SystemExit("--out is required")
    if not args.smoke:
        check_freeze(args.freeze)
    seed, tracks = (SMOKE_SEED, args.tracks) if args.smoke else (E1_SEED, TRACKS)
    cfg = {"experiment": "e1_smoke" if args.smoke else "e1_motion_type", "root_seed": seed, "tracks_per_cell": tracks, "grid": grid()}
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
