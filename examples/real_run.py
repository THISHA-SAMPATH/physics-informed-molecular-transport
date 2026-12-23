"""Real-data tests R1 (trapped bead, known D) and R2 (split tracks in living cells). Rules: docs/real_data/specification.md.

    --prepare        cut the recordings and tracks; computes no interval
    --smoke          the same code on simulated recordings and tracks with another seed; never score as real data
    --write-freeze   record source hashes (once, with user approval)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples.e2_competitors import bayes_intervals, wald_interval  # noqa: E402
from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track  # noqa: E402
from src.uncertainty.global_profile import GlobalProfile, TrackSpectra, profile_global  # noqa: E402
from src.uncertainty.identifiable_intervals import IntervalSpec  # noqa: E402

SEED, SMOKE_SEED = 20270401, 99990007
TRAP = REPO_ROOT / "data/raw/variance_sum_rule_10705766/v1/SwitchingTrap.zip"
GEM = REPO_ROOT / "data/raw/gem_24546145/v1"
MODELS = ("brownian", "directed", "confined")
STEP = 0.05  # time units per step seen by the method, as in the simulations
EXT_LOG_SD = 0.2
# R1
RAW_DT = 1e-5  # s
STRIDES = {300: 30, 100: 10}  # us -> samples
LENGTHS = (15, 45, 90)
NOISE = (0.0, 0.3, 2.0)  # 0 = as recorded, sigma free
R1_TRACKS = {300: 360, 100: 180}  # 20 and 10 per recording
JUMPS_OK = (80, 200)
AFTER, BEFORE = 2000, 100  # samples dropped after and before a jump (20 ms, 1 ms)
FIT_LAGS = (5, 10, 20, 50, 100, 200, 500)
D_THEORY = 1.380649e-23 * 298.15 / (6 * math.pi * 0.89e-3 * 1.5e-6) * 1e12  # um^2/s; 3 um sphere, water at 25 C
# R2
MIN_POINTS, MAX_POINTS, PER_MOVIE, CONTROL_TRACKS = 30, 60, 40, 1000
PIXEL = 0.1  # arbitrary length per pixel; only ratios of D are used
BLOCK = 25
SOURCES = sorted({"examples/real_run.py", "examples/real_score.py", "examples/e1_score.py", "examples/e2_score.py", "examples/e2_competitors.py",
                  "examples/m12_summarise.py", *(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "src").rglob("*.py"))})


# ---------- R1: recordings to tracks ----------

def read_recordings():
    with zipfile.ZipFile(TRAP) as z:
        for name in sorted(i.filename for i in z.infolist() if i.filename.endswith(".txt") and "__MACOSX" not in i.filename):
            with z.open(name) as f:
                _, x, force = pd.read_csv(f, sep=r"\s+", header=None, dtype=np.float64).to_numpy().T
            yield name.split("/")[-1], x, force


def quiet_pieces(x: np.ndarray, force: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """(pieces without a trap jump as sample ranges, number of jumps). Uses the force to find the trap centre."""
    slope = np.polyfit(np.diff(x), np.diff(force), 1)[0]
    centre = pd.Series(x - force / slope).rolling(50, center=True, min_periods=1).median().to_numpy()
    lo, hi = np.quantile(centre, [0.05, 0.95])
    jumps = np.flatnonzero(np.diff((centre > (lo + hi) / 2).astype(int))) + 1
    edges = np.r_[0, jumps, x.size]
    return [(a + AFTER, b - BEFORE) for a, b in zip(edges[:-1], edges[1:]) if b - BEFORE > a + AFTER], jumps.size


def by_second(pieces, parity: int) -> list[tuple[int, int]]:
    """Parts of the pieces inside seconds with this parity (0: 1st, 3rd, ... second of the recording)."""
    s, out = int(round(1 / RAW_DT)), []
    for a, b in pieces:
        for k in range(a // s, (b - 1) // s + 1):
            if k % 2 == parity and min(b, (k + 1) * s) > max(a, k * s):
                out.append((max(a, k * s), min(b, (k + 1) * s)))
    return out


def reference(x_um: np.ndarray, pieces) -> dict:
    """D from the displacement variance of a trapped bead."""
    v = []
    for k in FIT_LAGS:
        d = np.concatenate([x_um[a + k:b] - x_um[a:b - k] for a, b in pieces if b - a > k])
        v.append(np.mean(d * d))
    s = np.array(FIT_LAGS) * RAW_DT
    f = lambda t, a, kappa, c: 2 * a * (1 - np.exp(-kappa * t)) + c  # noqa: E731
    p, _ = curve_fit(f, s, np.array(v) * 1e6, p0=(80.0, 2000.0, 0.0), sigma=np.array(v) * 1e6)
    return {"kT_over_k_nm2": p[0], "kappa_per_s": p[1], "offset_nm2": p[2], "D_ref": p[0] * p[1] * 1e-6}


def r1_tracks(recordings, seed: int, per_condition: dict[int, int]) -> tuple[dict[str, np.ndarray], list[dict]]:
    info, use = [], []
    for name, x, force in recordings:
        pieces, jumps = quiet_pieces(x, force)
        row = {"file": name, "jumps": jumps, "used": JUMPS_OK[0] <= jumps <= JUMPS_OK[1]}
        if row["used"]:
            x_um = x * 1e-3
            row |= reference(x_um, by_second(pieces, 0))
            use.append((len(info), x_um, by_second(pieces, 1)))
        info.append(row)
    out = {}
    for us, stride in STRIDES.items():
        for n in LENGTHS:
            span, tracks, files = (n - 1) * stride + 1, [], []
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1, us, n]))
            pairs = []
            for i, x_um, pieces in use:
                starts = [s for a, b in pieces for s in range(a, b - span + 1, span)]
                starts = rng.permutation(np.array(starts, dtype=int))
                pairs.append([(i, x_um, starts[2 * j], starts[2 * j + 1]) for j in range(len(starts) // 2)])
            j = 0
            while len(tracks) < per_condition[us] and any(j < len(p) for p in pairs):  # evenly over recordings
                for p in pairs:
                    if j < len(p) and len(tracks) < per_condition[us]:
                        i, x_um, a, b = p[j]
                        tracks.append([x_um[a:a + span:stride], x_um[b:b + span:stride]])
                        files.append(i)
                j += 1
            out[f"xy_{us}_{n}"], out[f"file_{us}_{n}"] = np.array(tracks), np.array(files)
    return out, info


def simulated_recordings(rng: np.random.Generator, count: int = 2, seconds: float = 15.0):
    """Trapped bead with a jumping centre, in the format of the real files. For tests and timing only."""
    n, d, kappa, k = int(seconds / RAW_DT), 0.163, 2050.0, 0.0515
    for c in range(count):
        a, sd = math.exp(-kappa * RAW_DT), math.sqrt(d / kappa) * 1e3
        flips = np.cumsum(rng.random(n) < RAW_DT * 8.0) % 2
        centre = 70.0 * flips
        e, x, x0 = rng.normal(size=n) * sd * math.sqrt(1 - a * a), np.empty(n), 0.0
        for i in range(n):
            x0 = centre[i] + a * (x0 - centre[i]) + e[i]
            x[i] = x0
        yield f"simulated_{c}", x, -k * (x - centre)


# ---------- shared analysis ----------

def fit_classes(inc, mode: str, sigma_ext: float, cfg, spectra=None) -> list[dict]:
    """Frozen interval and maximised ML likelihood for each motion class, as in E1 (the input of the union rule)."""
    spectra, rows = spectra or TrackSpectra(inc, cfg), []
    for model in MODELS:
        kw = {"sigma_mode": mode, "cfg": cfg, **({"sigma_ext": sigma_ext, "sigma_ext_log_sd": EXT_LOG_SD} if mode == "external" else {})}
        row = {"model": model, "l_ml": math.nan}
        try:
            row.update(profile_global(inc, IntervalSpec(model, reml=True, **kw), spectra).as_dict())
            if model == "brownian":
                row["l_ml"] = row["l_hat"]
            else:
                prof = GlobalProfile(inc, IntervalSpec(model, reml=False, **kw), spectra)
                row["l_ml"] = prof.maximum(prof.coarse())[1]
        except Exception as exc:  # recorded, never dropped
            row.update(category="not_computable", notes=repr(exc)[:160])
        rows.append(row)
    return rows


def r1_track(xy: np.ndarray, us: int, x_noise: float, d_ref: float, rng, cfg) -> list[dict]:
    """Lengths and times are scaled together so that one step is STEP and the numerical value of D (um^2/s) does not change."""
    dt = us * 1e-6
    sigma = math.sqrt(x_noise * d_ref * dt)
    noisy = xy + sigma * rng.normal(size=xy.shape)
    s, n = math.sqrt(STEP / dt), xy.shape[1]
    f = np.arange(n)
    inc = increments_from_track(f, s * noisy[0], s * noisy[1], f * STEP)
    mode = "external" if x_noise > 0 else "free"
    ext = s * sigma * math.exp(EXT_LOG_SD * float(rng.standard_normal())) if x_noise > 0 else math.nan
    spectra = TrackSpectra(inc, cfg)
    rows = [{"method": f"profile_{r['model']}", **r} for r in fit_classes(inc, mode, ext, cfg, spectra)]
    kw = {"sigma_mode": mode, **({"sigma_ext": ext, "sigma_ext_log_sd": EXT_LOG_SD} if mode == "external" else {})}
    spec, p = IntervalSpec("confined", reml=True, cfg=cfg, **kw), rows[-1]
    for name, fn in (("wald", lambda: wald_interval(GlobalProfile(inc, spec, spectra), p["log_d_hat"], p["log_kappa_hat"], p["log_sigma_hat"])),
                     ("bayes_et", lambda: bayes_intervals(GlobalProfile(inc, spec, spectra))["bayes_et"])):
        try:
            res = fn()
        except Exception as exc:
            res = {"category": "not_computable", "notes": repr(exc)[:160]}
        rows.append({"method": name, "model": "confined", **res})
    return [{"m_increments": inc.m, **r} for r in rows]


def split(x: np.ndarray, y: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """First and second half, and the crossed control."""
    h = min(x.size, MAX_POINTS) // 2
    x1, x2, y1, y2 = x[:h], x[h:2 * h], y[:h], y[h:2 * h]
    return {"half_1": (x1, y1), "half_2": (x2, y2), "cross_1": (x1, y2), "cross_2": (y1, x2)}


def r2_track(x: np.ndarray, y: np.ndarray, cfg) -> list[dict]:
    rows = []
    for part, (a, b) in split(PIXEL * x, PIXEL * y).items():
        f = np.arange(a.size)
        inc = increments_from_track(f, a, b, f * STEP)
        rows += [{"part": part, "m_increments": inc.m, **r} for r in fit_classes(inc, "free", math.nan, cfg)]
    return rows


# ---------- R2: tracks ----------

def gem_group(stem: str) -> str:
    return ("yeast" if "Basal" in stem else "hela") + ("_40nm" if "PfV" in stem else "_50nm")


def r2_tracks(seed: int) -> pd.DataFrame:
    out = []
    for m, path in enumerate(sorted(GEM.glob("Traj*.csv"))):
        d = pd.read_csv(path, usecols=["Trajectory", "Frame", "x", "y"])
        n = d.groupby("Trajectory").size()
        ids = np.array(n.index[n >= MIN_POINTS])
        pick = np.random.default_rng(np.random.SeedSequence([seed, 2, m])).permutation(ids)[:PER_MOVIE]
        g = d[d.Trajectory.isin(pick)].copy()
        if (g.groupby("Trajectory").Frame.diff().dropna() != 1).any():
            raise ValueError(f"gap in {path.name}")
        out.append(g.assign(movie=path.stem, group=gem_group(path.stem)))
    return pd.concat(out, ignore_index=True)


def control_track(i: int, seed: int, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Constant D; Brownian and confined in turn; noise and D (in pixel units) drawn at random. Lengths are those of the real tracks."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3, i]))
    n, kind = int(rng.choice(lengths)), ("brownian", "confined")[i % 2]
    step2 = math.exp(rng.uniform(math.log(0.05), math.log(1.0)))  # 2 D dt in pixel^2
    noise = math.sqrt(math.exp(rng.uniform(math.log(0.03), math.log(1.0))) * step2 / 2)
    if kind == "brownian":
        p = np.cumsum(math.sqrt(step2) * rng.normal(size=(2, n)), axis=1)
    else:
        k = math.exp(rng.uniform(math.log(0.1), math.log(0.6)))
        a, var = math.exp(-k), step2 / (2 * k)
        p = np.empty((2, n))
        p[:, 0] = math.sqrt(var) * rng.normal(size=2)
        for j in range(1, n):
            p[:, j] = a * p[:, j - 1] + math.sqrt(var * (1 - a * a)) * rng.normal(size=2)
    p = p + noise * rng.normal(size=p.shape)
    return p[0], p[1], kind


# ---------- running ----------

def run_job(job: dict, out: str, seed: int) -> str:
    out = Path(out)
    shard = out / "shards" / f"{job['name']}.csv"
    if shard.exists():
        return f"skip {job['name']}"
    t0, cfg, rows = time.time(), MechanisticFitConfig(), []
    if job["test"] == "r1":
        us, n, x = job["us"], job["n"], job["x"]
        with np.load(out / "r1_tracks.npz") as z:
            xy, files = z[f"xy_{us}_{n}"], z[f"file_{us}_{n}"]
        info = json.loads((out / "r1_recordings.json").read_text(encoding="utf-8"))
        for i in range(*job["range"]):
            rec = info[files[i]]
            rng = np.random.default_rng(np.random.SeedSequence([seed, 4, us, n, int(10 * x), i]))
            rows += [{"us": us, "n": n, "x": x, "track": i, "file": rec["file"], "D_ref": rec["D_ref"], **r} for r in r1_track(xy[i], us, x, rec["D_ref"], rng, cfg)]
    elif job["test"] == "r2":
        d = pd.read_csv(out / "r2_tracks.csv")
        for tid, g in d[d.movie == job["movie"]].groupby("Trajectory"):
            rows += [{"group": g.group.iloc[0], "movie": job["movie"], "track": tid, "n": len(g), **r} for r in r2_track(g.x.to_numpy(), g.y.to_numpy(), cfg)]
    else:
        lengths = np.array(json.loads((out / "control_lengths.json").read_text(encoding="utf-8")))
        for i in range(*job["range"]):
            x, y, kind = control_track(i, seed, lengths)
            rows += [{"group": "control", "movie": kind, "track": i, "n": x.size, **r} for r in r2_track(x, y, cfg)]
    shard.parent.mkdir(exist_ok=True)
    tmp = shard.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(shard)
    return f"{job['name']} {time.time() - t0:.0f}s"


def jobs(out: Path, control: int) -> list[dict]:
    res = []
    with np.load(out / "r1_tracks.npz") as z:
        for us in STRIDES:
            for n in LENGTHS:
                size = len(z[f"file_{us}_{n}"])
                res += [{"test": "r1", "us": us, "n": n, "x": x, "range": (a, min(a + BLOCK, size)), "name": f"r1_{us}_{n}_{x}_{a:04d}"}
                        for x in NOISE for a in range(0, size, BLOCK)]
    if (out / "r2_tracks.csv").exists():
        res += [{"test": "r2", "movie": m, "name": f"r2_{m}"} for m in sorted(pd.read_csv(out / "r2_tracks.csv", usecols=["movie"]).movie.unique())]
    res += [{"test": "control", "range": (a, min(a + BLOCK, control)), "name": f"control_{a:04d}"} for a in range(0, control, BLOCK)]
    return res


def prepare(out: Path, smoke: bool) -> None:
    out.mkdir(parents=True, exist_ok=False)
    seed = SMOKE_SEED if smoke else SEED
    recs = simulated_recordings(np.random.default_rng(seed)) if smoke else read_recordings()
    tracks, info = r1_tracks(recs, seed, {300: 6, 100: 3} if smoke else R1_TRACKS)
    np.savez_compressed(out / "r1_tracks.npz", **tracks)
    write_json_atomic(out / "r1_recordings.json", [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in info])
    if smoke:
        lengths = [30, 40, 60]
    else:
        d = r2_tracks(seed)
        d.to_csv(out / "r2_tracks.csv", index=False, lineterminator="\n")
        lengths = [int(v) for v in d.groupby(["movie", "Trajectory"]).size()]
    write_json_atomic(out / "control_lengths.json", lengths)
    files = ["r1_tracks.npz", "r1_recordings.json", "control_lengths.json", *([] if smoke else ["r2_tracks.csv"])]
    write_json_atomic(out / "run_config.json", {"experiment": "real_smoke" if smoke else "real_data", "root_seed": seed, "D_theory": D_THEORY,
                                                "control_tracks": 12 if smoke else CONTROL_TRACKS,
                                                "input_sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files}})


def hashes() -> dict[str, str]:
    return {s: hashlib.sha256((REPO_ROOT / s).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for s in SOURCES}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--freeze", type=Path)
    ap.add_argument("--write-freeze", type=Path)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.prepare:
        prepare(args.out, args.smoke)
        return
    cfg = json.loads((args.out / "run_config.json").read_text(encoding="utf-8"))
    if args.write_freeze:
        if args.write_freeze.exists():
            raise SystemExit("a freeze file already exists; it is never overwritten")
        write_json_atomic(args.write_freeze, {"experiment": "real_data", "root_seed": SEED, "source_sha256": hashes(), "input_sha256": cfg["input_sha256"]})
        return
    if not args.smoke:
        if args.freeze is None:
            raise SystemExit("refused: no freeze file")
        fr = json.loads(args.freeze.read_text(encoding="utf-8"))
        if cfg["experiment"] != "real_data" or fr["source_sha256"] != hashes() or fr["input_sha256"] != cfg["input_sha256"]:
            raise SystemExit("refused: code or inputs differ from the freeze")
    for f, h in cfg["input_sha256"].items():
        if hashlib.sha256((args.out / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"refused: {f} changed")
    todo, t0 = jobs(args.out, cfg["control_tracks"]), time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for k, fut in enumerate(as_completed([ex.submit(run_job, j, str(args.out), cfg["root_seed"]) for j in todo]), 1):
            print(f"[{k}/{len(todo)}] {fut.result()}", flush=True)
    with open(args.out / "provenance_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"smoke": args.smoke, "seconds": time.time() - t0, "provenance": collect_provenance(SOURCES)}) + "\n")
    print("all jobs finished")


if __name__ == "__main__":
    main()
