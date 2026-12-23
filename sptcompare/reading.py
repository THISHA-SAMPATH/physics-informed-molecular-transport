"""Read tracks from CSV or TrackMate XML. Files are treated as untrusted: sizes are limited and XML with a document type (entities) is refused."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
import re
from xml.parsers import expat

import numpy as np
import pandas as pd

from .core import Movie, summarize

ALIASES = {
    "track": ("track_id", "trackid", "track", "trajectory", "trajectory_id", "traj", "particle"),
    "frame": ("frame", "frame_index", "frame_idx"),
    "x": ("x", "position_x"),
    "y": ("y", "position_y"),
}
MAX_MB = 1000
PIECE = re.compile(r"(?:^|[_\-\s.]+)(?:crop|roi|part|tile|dup)[_\-\s]*\d*(?=[_\-\s.]|$)", re.I)


UNITS = {"\u00b5m": "micron", "\u03bcm": "micron", "um": "micron", "micron": "micron", "microns": "micron", "micrometer": "micron", "nm": "nm", "nanometer": "nm", "px": "pixel", "pixel": "pixel", "pixels": "pixel"}


def _header(name: str) -> tuple[str, str | None]:
    """'X (um)' and 'x_um' give ('x', 'micron'); 'Track ID' gives ('track_id', None)."""
    n = name.strip().lower()
    m = re.fullmatch(r"(.+?)\s*[\[(]\s*([^\])]*?)\s*[\])]", n) or re.fullmatch(r"(x|y|position_x|position_y)_(um|nm|px)", n)
    base, unit = (m[1], UNITS.get(m[2])) if m else (n, None)
    return re.sub(r"[\s\-]+", "_", base.strip()), unit


class InputError(ValueError):
    """The input cannot be used; the message says what to change."""


def read_tracks(path: str | Path, max_mb: float = MAX_MB) -> tuple[pd.DataFrame, list[str]]:
    """Table with columns track, frame, x, y, and notes about anything that was left out."""
    d, notes, _ = _read(Path(path), max_mb)
    return d, notes


def _read(path: Path, max_mb: float) -> tuple[pd.DataFrame, list[str], dict]:
    if not path.is_file():
        raise InputError(f"{path}: file not found")
    if path.stat().st_size > max_mb * 1e6:
        raise InputError(f"{path.name}: larger than {max_mb:g} MB; raise the limit with --max-mb if this is intended")
    if path.suffix.lower() == ".csv":
        d, notes, info = _csv(path)
    elif path.suffix.lower() == ".xml":
        d, notes, info = _xml(path)
    else:
        raise InputError(f"{path.name}: only .csv and TrackMate .xml files can be read")
    if d.empty:
        raise InputError(f"{path.name}: no tracks found")
    if not np.isfinite(d[["frame", "x", "y"]].to_numpy(float)).all():
        raise InputError(f"{path.name}: infinite or missing positions or frames")
    if (d.frame % 1 != 0).any():
        raise InputError(f"{path.name}: frame numbers must be whole numbers (is the frame column a time?)")
    twice = d.duplicated(["track", "frame"], keep=False)
    if twice.any():
        bad = d.track[twice].unique()
        d = d[~d.track.isin(bad)]
        notes.append(f"{path.name}: {len(bad)} tracks with two positions in one frame (splits or merges) were left out")
        if d.empty:
            raise InputError(f"{path.name}: every track has two positions in one frame; are several movies in one file?")
    return d.sort_values(["track", "frame"], ignore_index=True), notes, info


def _csv(path: Path) -> tuple[pd.DataFrame, list[str], dict]:
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise InputError(f"{path.name}: not a UTF-8 text file") from e
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    head = text.split("\n", 1)[0]
    sep = max(",;\t", key=head.count)
    try:
        names = [h.strip() for h in next(csv.reader([head], delimiter=sep), [])]
    except csv.Error as e:
        raise InputError(f"{path.name}: the first line is not a table header ({e})") from e
    parsed, use = [_header(n) for n in names], {}
    low = [n for n, _ in parsed]
    for role, options in ALIASES.items():
        hits = [i for o in options for i, n in enumerate(low) if n == o]
        if not hits:
            raise InputError(f"{path.name}: no {role} column. Expected one of: {', '.join(options)}. Found: {', '.join(names)[:300]}")
        if len(hits) > 1:
            raise InputError(f"{path.name}: several columns could be the {role}: {', '.join(names[i] for i in hits)}. Keep one of them.")
        use[role] = hits[0]
    for i, line in enumerate(text.split("\n"), 1):  # pandas would cut a longer row silently and the columns would shift
        if line.count(sep) >= len(names) and len(next(csv.reader([line], delimiter=sep))) > len(names):
            raise InputError(f"{path.name}: line {i} has more fields than the header; is there a {sep!r} inside a name?")
    units = {parsed[use[c]][1] for c in "xy"}
    if len(units) > 1:
        raise InputError(f"{path.name}: x and y have different units")
    try:
        d = pd.read_csv(io.StringIO(text), sep=sep, header=None, names=range(len(names)), index_col=False, skiprows=1, dtype=str, usecols=sorted(use.values()), keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as e:
        raise InputError(f"{path.name}: not a regular table ({e})") from e
    d = pd.DataFrame({role: d[i].str.strip() for role, i in use.items()})
    num = d[["frame", "x", "y"]].apply(lambda c: pd.to_numeric(c.str.replace(",", ".", regex=False) if sep == ";" else c, errors="coerce"))
    bad = num.isna().any(axis=1)
    extra = 0  # TrackMate writes up to three more header rows
    while extra < min(3, len(d)) and num.iloc[extra].isna().all():
        extra += 1
    unlinked = d.track.str.lower().isin(("", "none", "nan")) | d.track.str.fullmatch(r"-\d+(\.0*)?")  # several programs mark spots without a track by -1
    wrong = bad & ~unlinked & (np.arange(len(d)) >= extra)
    if wrong.any():
        raise InputError(f"{path.name}: line {int(np.flatnonzero(wrong)[0]) + 2} has a frame or position that is not a number")
    ok = ~unlinked & (np.arange(len(d)) >= extra)
    notes = [f"{path.name}: {n} positions without a track were left out"] if (n := int((unlinked & (np.arange(len(d)) >= extra)).sum())) else []
    return pd.DataFrame({"track": d.track[ok], **{c: num[c][ok] for c in num}}), notes, {"unit": units.pop()}


def _xml(path: Path) -> tuple[pd.DataFrame, list[str], dict]:
    """TrackMate: the full file (Model with spots and edges) or 'Export tracks to XML' (particle, detection)."""
    spots, edges, kept, simple, state = {}, [], set(), [], {"track": None, "particle": -1, "filter": False}
    info = {}

    def start(tag, a):
        if tag == "Tracks":
            info.update(time=a.get("frameInterval"), time_unit=a.get("timeUnits"), unit=a.get("spaceUnits"))
        elif tag == "Model":
            info.update(unit=a.get("spatialunits"), time_unit=a.get("timeunits"))
        elif tag == "ImageData":
            info.update(time=a.get("timeinterval"))
        elif tag == "Spot":
            spots[a["ID"]] = (float(a["FRAME"]), float(a["POSITION_X"]), float(a["POSITION_Y"]))
        elif tag == "Track":
            state["track"] = a["TRACK_ID"]
        elif tag == "Edge":
            edges.append((state["track"], a["SPOT_SOURCE_ID"], a["SPOT_TARGET_ID"]))
        elif tag == "FilteredTracks":
            state["filter"] = True
        elif tag == "TrackID":
            kept.add(a["TRACK_ID"])
        elif tag == "particle":
            state["particle"] += 1
        elif tag == "detection":
            simple.append((str(state["particle"]), float(a["t"]), float(a["x"]), float(a["y"])))

    def refuse(*_):
        raise InputError(f"{path.name}: XML with a document type is refused for safety; TrackMate does not write one")

    p = expat.ParserCreate()
    p.StartElementHandler, p.StartDoctypeDeclHandler = start, refuse
    try:
        with open(path, "rb") as f:
            p.ParseFile(f)
    except (expat.ExpatError, KeyError, ValueError) as e:
        if isinstance(e, InputError):
            raise
        raise InputError(f"{path.name}: not a readable TrackMate file ({e})") from e
    if simple:
        return pd.DataFrame(simple, columns=["track", "frame", "x", "y"]), [], _settings(info)
    try:
        rows = sorted({(t, s) for t, a, b in edges if not state["filter"] or t in kept for s in (a, b)})
        return pd.DataFrame([(t, *spots[s]) for t, s in rows], columns=["track", "frame", "x", "y"]), [], _settings(info)
    except KeyError as e:
        raise InputError(f"{path.name}: a track uses spot {e} that is not in the file") from e


def _settings(info: dict) -> dict:
    """Frame time in seconds and length unit, only where the file states them in a known unit (TrackMate writes 'frame' for uncalibrated movies)."""
    unit = (info.get("unit") or "").strip().lower()
    unit = UNITS.get(unit, unit) or None
    factor = {"sec": 1, "s": 1, "second": 1, "seconds": 1, "ms": 1e-3, "msec": 1e-3, "min": 60}.get((info.get("time_unit") or "").strip().lower())
    try:
        t = float(info.get("time") or 0) * factor if factor else 0
    except ValueError:
        t = 0
    return {"unit": unit, "frame_time": t if 0 < t < float("inf") else None}


def _movies(rows: list[dict], min_points: int, min_tracks: int, max_mb: float) -> tuple[list[Movie], list[str]]:
    """rows: path, group, cell, replicate. Files with the same group, replicate and cell are pieces of one movie and are joined."""
    notes, seen, units = [], {}, {}
    for r in rows:
        d, n, info = _read(r["path"], max_mb)
        info = {"unit": info.get("unit"), "frame_time": r.get("frame_time") or info.get("frame_time")}
        notes += n
        key = hashlib.sha256(d[["frame", "x", "y"]].to_numpy(float).tobytes()).hexdigest()
        if key in seen:
            raise InputError(f"{r['path'].name} and {seen[key].name} hold the same tracks. Remove one of them.")
        seen[key] = r["path"]
        units.setdefault((r["group"], r["replicate"], r["cell"]), []).append((r["path"].name, d, info))
    movies = []
    for (g, rep, cell), parts in units.items():
        if len({(i["unit"], i["frame_time"]) for *_, i in parts}) > 1:
            raise InputError(f"{cell} ({g}): its pieces have different frame times or units, so they are not one movie")
        m = summarize([d for _, d, _ in parts], cell, g, rep, [n for n, *_ in parts], min_points)
        m.unit, m.frame_time = parts[0][2]["unit"], parts[0][2]["frame_time"]
        if len(m.values) < min_tracks:
            notes.append(f"{cell} ({g}): only {len(m.values)} usable tracks, left out (needs {min_tracks})")
        else:
            movies.append(m)
    return movies, notes


def load_folder(folder: str | Path, group: str | None = None, min_points: int = 5, min_tracks: int = 10, max_mb: float = MAX_MB) -> tuple[list[Movie], list[str]]:
    """One file per movie. Names that look like pieces of one movie stop the analysis, because pieces are not independent."""
    folder = Path(folder)
    if not folder.is_dir():
        raise InputError(f"{folder}: folder not found")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".csv", ".xml"))
    if not files:
        raise InputError(f"{folder}: no .csv or .xml files")
    group = group or folder.name
    base = {}
    for p in files:
        base.setdefault(PIECE.sub("", p.stem).lower(), []).append(p.name)
    pieces = [v for v in base.values() if len(v) > 1]
    if pieces:
        raise InputError(f"These files look like pieces of one movie: {', '.join(pieces[0][:4])}. Pieces are not independent. "
                         "Use a manifest (--manifest) and give them the same 'cell' name, or different names if they really are different movies.")
    return _movies([{"path": p, "group": group, "cell": p.stem, "replicate": ""} for p in files], min_points, min_tracks, max_mb)


def load_manifest(path: str | Path, min_points: int = 5, min_tracks: int = 10, max_mb: float = MAX_MB) -> tuple[list[Movie], list[str]]:
    """CSV with columns file, group and optionally cell, replicate (day or experiment) and frame_time (seconds). Paths are relative to the manifest."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"{path}: file not found")
    try:
        d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise InputError(f"{path.name}: not a readable table ({e})") from e
    d.columns = [c.strip().lower() for c in d.columns]
    if not {"file", "group"} <= set(d.columns):
        raise InputError(f"{path.name}: needs the columns file and group; optional are cell and replicate")
    if (d.group.str.strip() == "").any():
        raise InputError(f"{path.name}: every file needs a group")
    if "replicate" in d and (blank := d.replicate.str.strip() == "").any() and not blank.all():
        raise InputError(f"{path.name}: give a replicate for every file or for none")
    if "frame_time" in d:
        t = pd.to_numeric(d.frame_time.str.strip().replace("", "nan"), errors="coerce")
        if ((d.frame_time.str.strip() != "") & ~((t > 0) & np.isfinite(t))).any():
            raise InputError(f"{path.name}: frame_time must be a positive number of seconds")
        d["frame_time"] = t.astype(object).where(t.notna(), None)
    rows = [{"path": path.parent / r["file"].strip(), "group": r["group"].strip(), "cell": r.get("cell", "").strip() or Path(r["file"].strip()).stem,
             "replicate": r.get("replicate", "").strip(), "frame_time": r.get("frame_time")} for r in d.to_dict("records")]
    return _movies(rows, min_points, min_tracks, max_mb)
