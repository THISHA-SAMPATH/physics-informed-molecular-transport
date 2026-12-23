"""Run one part of the frozen real-data tests, for example on Kaggle. Uses examples/real_run.py unchanged.

    --plan N   write chunks.json: the jobs without a finished shard, dealt into N parts of similar cost
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples import real_run as r  # noqa: E402

FREEZE = REPO_ROOT / "docs/real_data/code_freeze.json"


def cost(job: dict) -> float:
    """Rough seconds, from the timing on simulated data."""
    if job["test"] == "r1":
        return (job["range"][1] - job["range"][0]) * {15: 3, 45: 6, 90: 11}[job["n"]]
    return 200.0 if job["test"] == "r2" else 125.0


def check(out: Path) -> dict:
    cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    fr = json.loads(FREEZE.read_text(encoding="utf-8"))
    if cfg["experiment"] != "real_data" or fr["source_sha256"] != r.hashes() or fr["input_sha256"] != cfg["input_sha256"]:
        raise SystemExit("refused: code or inputs differ from the freeze")
    for f, h in fr["input_sha256"].items():
        if hashlib.sha256((out / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"refused: {f} changed")
    return cfg


def one(job: dict, out: str, seed: int, deadline: float) -> str:
    if time.time() > deadline and not (Path(out) / "shards" / f"{job['name']}.csv").exists():
        return f"deferred {job['name']}"
    return r.run_job(job, out, seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan", type=int)
    ap.add_argument("--chunks", type=Path)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--only", nargs="*", help="run only these jobs of the part (for checks)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=9.0)
    args = ap.parse_args()
    cfg = check(args.out)
    jobs = {j["name"]: j for j in r.jobs(args.out, cfg["control_tracks"])}
    if args.plan:
        todo = sorted((j for j in jobs.values() if not (args.out / "shards" / f"{j['name']}.csv").exists()), key=lambda j: (-cost(j), j["name"]))
        parts, load = [[] for _ in range(args.plan)], [0.0] * args.plan
        for j in todo:
            k = load.index(min(load))
            parts[k].append(j["name"])
            load[k] += cost(j)
        r.write_json_atomic(args.chunks, {str(k + 1): p for k, p in enumerate(parts)})
        print(len(todo), "jobs left; per part", [len(p) for p in parts], "estimated CPU-hours", [round(v / 3600, 1) for v in load])
        return
    names = json.loads(args.chunks.read_text(encoding="utf-8"))[str(args.chunk)]
    names = [n for n in names if not args.only or n in args.only]
    deadline, t0 = time.time() + 3600 * args.max_hours, time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for k, fut in enumerate(as_completed([ex.submit(one, jobs[n], str(args.out), cfg["root_seed"], deadline) for n in names]), 1):
            print(f"[{k}/{len(names)}] {fut.result()}", flush=True)
    with open(args.out / "provenance_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"chunk": args.chunk, "seconds": time.time() - t0, "provenance": r.collect_provenance([*r.SOURCES, "examples/real_chunk.py"])}) + "\n")
    print(f"part finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
