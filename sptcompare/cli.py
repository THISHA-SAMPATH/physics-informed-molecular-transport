"""Command line: sptcompare compare | plan | demo."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from . import __version__
from .core import compare, plan
from .reading import MAX_MB, InputError, load_folder, load_manifest
from .report import count, number, write


def demo(folder: Path) -> None:
    """Two simulated groups: 8 movies each, true ratio 1.6, movies vary as in real data."""
    rng = np.random.default_rng(7)
    if folder.exists() and any(folder.iterdir()):
        raise InputError(f"{folder}: not empty")
    for group, scale in (("control", 1.0), ("treated", 1.6)):
        (folder / group).mkdir(parents=True)
        for m in range(8):
            v = .05 * scale * np.exp(rng.normal(0, .25))
            xy = np.cumsum(rng.normal(0, np.sqrt(v / 2), (60, 12, 2)), axis=1) + rng.uniform(0, 20, (60, 1, 2))
            lines = [f"{t},{f},{x:.5f},{y:.5f}" for t in range(60) for f, (x, y) in enumerate(xy[t])]
            (folder / group / f"cell{m + 1:02d}.csv").write_text("track_id,frame,x,y\n" + "\n".join(lines) + "\n", encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sptcompare", description="Is the difference between two groups of particle tracks real? Counts movies (cells), not tracks.")
    p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--min-points", type=int, default=5, help="positions a track needs (default 5)")
    common.add_argument("--min-tracks", type=int, default=10, help="usable tracks a movie needs (default 10)")
    common.add_argument("--max-mb", type=float, default=MAX_MB, help=f"largest accepted file (default {MAX_MB})")
    c = s.add_parser("compare", parents=[common], help="compare two groups", description="Two folders with one file per movie, or a manifest (columns file, group, optional cell, replicate and frame_time).")
    c.add_argument("folders", nargs="*", type=Path, metavar="FOLDER", help="reference group, then the other group")
    c.add_argument("--manifest", type=Path)
    c.add_argument("--reference", help="reference group in a manifest (default: the first one listed)")
    c.add_argument("--out", type=Path, default=Path("sptcompare_report"), help="folder for the report")
    c.add_argument("--force", action="store_true", help="replace an earlier report")
    q = s.add_parser("plan", parents=[common], help="how many movies are needed", description="Uses the spread between pilot movies of one condition.")
    q.add_argument("folder", type=Path)
    q.add_argument("--change", type=float, action="append", help="true change to find, e.g. 1.5 (can be repeated)")
    q.add_argument("--power", type=float, default=.8)
    d = s.add_parser("demo", help="write simulated example data")
    d.add_argument("folder", type=Path)
    return p


def run(a: argparse.Namespace) -> None:
    if a.command == "demo":
        demo(a.folder)
        print(f"Example data written. Try:\n  sptcompare compare \"{a.folder / 'control'}\" \"{a.folder / 'treated'}\"")
        return
    if a.min_points < 2 or a.min_tracks < 2:
        raise InputError("--min-points and --min-tracks must be at least 2")
    opt = {"min_points": a.min_points, "min_tracks": a.min_tracks, "max_mb": a.max_mb}
    if a.command == "plan":
        changes = a.change or [1.25, 1.5, 2.0]
        if any(not c > 0 or c == 1 or not np.isfinite(c) for c in changes) or not 0 < a.power < 1:
            raise InputError("--change must be positive and not 1; --power must lie between 0 and 1")
        movies, notes = load_folder(a.folder, **opt)
        spread, need = plan([np.array([m.mean for m in movies])], changes, a.power)
        print("\n".join(notes + [f"{len(movies)} pilot movies, spread {spread:.2f} (standard deviation of ln)", "", "true change   movies per group: best guess   careful plan"]))
        for c, (n, m) in need.items():
            print(f"{c:<14g}{count(n):<32}{count(m)}")
        return
    if bool(a.manifest) == bool(a.folders) or (a.folders and len(a.folders) != 2):
        raise InputError("give either two folders or --manifest")
    if a.manifest:
        movies, notes = load_manifest(a.manifest, **opt)
        names = list(dict.fromkeys(m.group for m in movies))
        if a.reference and a.reference not in names:
            raise InputError(f"reference group {a.reference!r} has no usable movies; found: {', '.join(names)}")
        groups = tuple(sorted(names, key=lambda g: g != a.reference)) if a.reference else tuple(names)
    else:
        if a.folders[0].resolve() == a.folders[1].resolve():
            raise InputError("both folders are the same")
        groups = tuple(f.resolve().name for f in a.folders)
        if groups[0] == groups[1]:
            groups = tuple(f"{f.resolve().parent.name}/{f.resolve().name}" for f in a.folders)
        parts = [load_folder(f, g, **opt) for f, g in zip(a.folders, groups)]
        movies, notes = parts[0][0] + parts[1][0], parts[0][1] + parts[1][1]
    c = compare(movies, groups)
    paths = write(a.out, movies, c, notes, __version__, a.min_points, a.force)
    print(c.verdict + f"\np = {number(c.p)}, {c.n_movies[0]} and {c.n_movies[1]} movies")
    for w in c.warnings:
        print("Check: " + w)
    print("Report: " + str(paths[0].resolve()))


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        run(a)
    except (InputError, ValueError, OSError) as e:
        print(f"sptcompare: {e}", file=sys.stderr)
        return 2
    return 0
