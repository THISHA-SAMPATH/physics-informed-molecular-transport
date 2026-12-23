"""E5 runner: video -> tracks -> frozen interval for D (docs/e5_video/specification.md).

    --write-freeze FILE   record source hashes (once, with user approval)
    --smoke               pilot seed, for timing and crash checks; never score its output as E5 data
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

from examples import e5_video as v  # noqa: E402
from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track  # noqa: E402
from src.uncertainty.global_profile import TrackSpectra, profile_global  # noqa: E402
from src.uncertainty.identifiable_intervals import IntervalSpec  # noqa: E402

E5_SEED = 20270301
SMOKE_SEED = 99990005
VIDEOS = 60
FRAMES = 100
MAX_TRACKS = 10  # per video and link type, drawn at random, so that crowded videos do not dominate
D_RANGE = (0.005, 0.5)
DENSITY = (5, 25)
PHOTONS = (200.0, 1000.0)
EXPOSURE = (0.2, 1.0)
EXT_LOG_SD = 0.2
CAM = v.Camera()
TRACKER = v.Tracker()
SOURCES = sorted({"examples/e5_video.py", "examples/e5_run.py", "examples/e5_score.py", "examples/e2_score.py", "examples/m12_summarise.py",
                  *(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "src").rglob("*.py"))})


def grid() -> list[dict]:
    combos = [(m, k, p, e) for m, k, p, e in itertools.product(("brownian", "directed", "confined"), DENSITY, PHOTONS, EXPOSURE)
              if not (m == "confined" and e == 1.0)]  # the confined model has no blur term
    return [{"cell": i, "class": m, "density": k, "photons": p, "exposure": e} for i, (m, k, p, e) in enumerate(combos)]


def arms(cell: dict) -> list[tuple[str, str, str, bool]]:
    """(name, links used, sigma mode, blur corrected)."""
    out = [("ideal_links", "ideal", "external", True), ("video", "tracked", "external", True), ("video_free", "tracked", "free", True)]
    if cell["class"] != "confined":
        out.append(("video_noblur", "tracked", "external", False))
    return out


def analyse_track(loc: dict, idx: np.ndarray, cell: dict, names, cfg) -> list[dict]:
    """Uses the localisations, the frame times, the exposure and the motion class only."""
    f = loc["frame"][idx]
    inc = increments_from_track(f, loc["x"][idx], loc["y"][idx], f * CAM.dt)
    sigma = float(np.sqrt(np.mean(loc["sd"][idx] ** 2)))
    spectra, rows = TrackSpectra(inc, cfg), []
    for name, _, mode, blur in names:
        t = time.perf_counter()
        kw = {"sigma_ext": sigma, "sigma_ext_log_sd": EXT_LOG_SD} if mode == "external" else {}
        if blur and cell["class"] != "confined":
            kw |= {"blur_r": cell["exposure"] / 6.0, "frame_interval": CAM.dt}
        try:
            res = profile_global(inc, IntervalSpec(cell["class"], reml=True, sigma_mode=mode, cfg=cfg, **kw), spectra).as_dict()
        except Exception as exc:  # recorded, never dropped
            res = {"category": "not_computable", "notes": repr(exc)[:160]}
        rows.append({"method": name, "n_detections": idx.size, "sigma_ext": sigma, "seconds": time.perf_counter() - t, **res})
    return rows


def analyse_video(cell: dict, video: int, seed: int) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, cell["cell"], video]))
    d = float(math.exp(rng.uniform(*np.log(D_RANGE))))
    images, truth = v.simulate_video(motion=cell["class"], d=d, density=cell["density"], photons=cell["photons"], exposure=cell["exposure"],
                                     frames=FRAMES, rng=rng, cam=CAM)
    loc = v.localise(images, CAM, TRACKER)
    owner = v.match_truth(loc, truth)
    links = {"tracked": v.link(loc, TRACKER), "ideal": v.true_links(loc, owner, TRACKER)}
    cfg, rows, good = MechanisticFitConfig(), [], owner >= 0
    err = np.concatenate([loc[a][good] - truth[a][owner[good], loc["frame"][good]] for a in ("x", "y")]) if good.any() else np.array([math.nan])
    for kind, tracks in links.items():
        names = [a for a in arms(cell) if a[1] == kind]
        for j in np.sort(rng.permutation(len(tracks))[:MAX_TRACKS]):
            ids, counts = np.unique(owner[tracks[j]], return_counts=True)
            rows += [{**cell, "video": video, "track": int(j), "log_D_true": math.log(d), "n_owners": int((ids >= 0).sum()),
                      "main_owner_share": counts.max() / tracks[j].size, **r} for r in analyse_track(loc, tracks[j], cell, names, cfg)]
    info = {**cell, "video": video, "log_D_true": math.log(d), "n_localisations": int(owner.size), "false_share": float(1 - good.mean()) if owner.size else 0.0,
            "n_tracks": len(links["tracked"]), "n_ideal": len(links["ideal"]), "median_error_ratio":
            float(np.median(np.abs(err)) / 0.6745 / np.median(loc["sd"][good])) if good.any() else math.nan, "rms_error_um": float(np.sqrt(np.mean(err**2)))}
    return rows, info


def run_cell(cell: dict, videos: int, out: str, deadline: float, seed: int) -> str:
    shard = Path(out) / "shards" / f"cell_{cell['cell']:04d}.csv"
    done = shard.with_suffix(".done.json")
    if done.exists():
        return f"skip {cell['cell']}"
    if time.time() > deadline:
        return f"deferred {cell['cell']} (time budget reached; rerun to resume)"
    t0, rows, infos = time.time(), [], []
    for i in range(videos):
        r, info = analyse_video(cell, i, seed)
        rows += r
        infos.append(info)
    shard.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(infos).to_csv(shard.with_name(f"videos_{cell['cell']:04d}.csv"), index=False, lineterminator="\n")
    tmp = shard.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(shard)
    write_json_atomic(done, {"cell": cell["cell"], "videos": videos, "rows": len(rows), "seconds": time.time() - t0})
    return f"cell {cell['cell']} ({cell['class']}, density {cell['density']}) {time.time() - t0:.1f}s"


def hashes() -> dict[str, str]:
    return {s: hashlib.sha256((REPO_ROOT / s).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for s in SOURCES}


def check_freeze(path: Path | None) -> None:
    if path is None or not path.exists():
        raise SystemExit("E5 run refused: no freeze file (--freeze). Use --smoke for timing checks")
    frozen, now = json.loads(path.read_text(encoding="utf-8"))["source_sha256"], hashes()
    changed = sorted(k for k in set(frozen) | set(now) if frozen.get(k) != now.get(k))
    if changed:
        raise SystemExit(f"E5 run refused: code changed since the freeze: {changed}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--freeze", type=Path)
    ap.add_argument("--write-freeze", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--videos", type=int, default=1, help=f"smoke only; the real run always uses {VIDEOS}")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.write_freeze:
        if args.write_freeze.exists():
            raise SystemExit("a freeze file already exists; it is never overwritten")
        write_json_atomic(args.write_freeze, {"experiment": "e5_video", "root_seed": E5_SEED, "videos": VIDEOS, "n_cells": len(grid()),
                                              "source_sha256": hashes()})
        print(f"code frozen -> {args.write_freeze}")
        return
    if args.out is None:
        raise SystemExit("--out is required")
    if not args.smoke:
        check_freeze(args.freeze)
    seed, videos = (SMOKE_SEED, args.videos) if args.smoke else (E5_SEED, VIDEOS)
    cfg = {"experiment": "e5_smoke" if args.smoke else "e5_video", "root_seed": seed, "videos_per_cell": videos, "grid": grid()}
    path = args.out / "run_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != cfg:
            raise SystemExit("existing run has different settings; use a new --out")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, cfg)
    deadline = time.time() + 3600 * args.max_hours if args.max_hours else math.inf
    t0 = time.time()
    order = sorted(grid(), key=lambda c: (c["class"] != "confined", -c["density"]))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(run_cell, c, videos, str(args.out), deadline, seed) for c in order]):
            print(fut.result(), flush=True)
    with open(args.out / "provenance_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"smoke": args.smoke, "seconds": time.time() - t0, "provenance": collect_provenance(SOURCES)}) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
