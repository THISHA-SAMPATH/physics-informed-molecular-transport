"""Readers for the confirmation data (docs/group_comparison/specification.md). Command line: counts only; no step and no D is computed.

frames(name) yields (meta, table with columns track, frame, x, y); lengths stay in the unit of the file, which is the same within a condition.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.io import loadmat

RAW = Path(__file__).resolve().parents[1] / "data/raw"
ZIPS = {"mrna": RAW / "mrna_7417870/v1/Raw_Tracks_Data.zip", "dhodh": RAW / "dhodh_18490732/v1/tracking_data.zip", "pol2": RAW / "pol2_21185514/v1/Upload_To_Zenodo.zip"}
SASPT = RAW / "saspt_7063294/v1"


def files(name: str) -> list[str]:
    if name == "saspt":
        return sorted(str(p) for p in SASPT.glob("*region*.csv"))
    with zipfile.ZipFile(ZIPS[name]) as z:
        n = sorted(i for i in z.namelist() if "__MACOSX" not in i and i.lower().endswith((".csv", ".mat")))
        n = [i for i in n if i.endswith(".csv") or z.open(i).read(10) == b"MATLAB 5.0"]  # 19 of 43 RPB1 files are v7.3 and need h5py
    return [i for i in n if "/H2B/" not in i] if name == "dhodh" else n  # H2B files hold no positions


def read_mrna(b: bytes) -> pd.DataFrame:
    text = b.decode("utf-8", "replace")
    sep = ";" if text.split("\n", 1)[0].count(";") > 5 else ","
    d = pd.read_csv(io.StringIO(text), sep=sep, usecols=["TRACK_ID", "FRAME", "POSITION_X", "POSITION_Y", "POSITION_T"], dtype=str)
    d = d.apply(lambda c: pd.to_numeric(c.str.replace(",", ".", regex=False), errors="coerce"))
    return d.dropna(subset=["TRACK_ID", "FRAME"]).rename(columns={"TRACK_ID": "track", "FRAME": "frame", "POSITION_X": "x", "POSITION_Y": "y", "POSITION_T": "t"})


def read_mat(b: bytes) -> tuple[pd.DataFrame, float]:
    m = loadmat(io.BytesIO(b), squeeze_me=True, struct_as_record=False, variable_names=["trackedPar", "settings"])
    xy, fr, k = [], [], []
    for i, t in enumerate(np.atleast_1d(m["trackedPar"])):
        a = np.atleast_2d(t.xy)
        xy.append(a[:, :2]); fr.append(np.atleast_1d(t.Frame)); k.append(np.full(len(a), i))
    a = np.concatenate(xy)
    return pd.DataFrame({"track": np.concatenate(k), "frame": np.concatenate(fr), "x": a[:, 0], "y": a[:, 1]}), float(getattr(m["settings"], "Delay", np.nan))


def load(job: tuple[str, str]) -> tuple[dict, pd.DataFrame]:
    name, f = job
    parts, stem = f.split("/"), Path(f).stem
    if name == "saspt":
        d = pd.read_csv(f, usecols=["trajectory", "frame", "x", "y"]).rename(columns={"trajectory": "track"})
        d = d[d.track >= 0]
        c = re.sub(r"_region_\d+.*", "", stem)
        rep = re.search(r"_rep(\d)", c)
        meta = {"group": re.sub(r"_rep\d", "", c), "batch": rep[1] if rep else "1"}
    else:
        with zipfile.ZipFile(ZIPS[name]) as z:
            b = z.read(f)
        if name == "mrna":
            d = read_mrna(b)
            s = d.drop_duplicates("frame").sort_values("frame")
            meta = {"group": parts[1], "batch": parts[2], "dt_file": float((s.t.diff() / s.frame.diff()).median()) if len(s) > 1 else np.nan}
        else:
            d, dt = read_mat(b)
            meta = {"group": parts[2] if name == "dhodh" else parts[1], "batch": re.search(r"_R(\d+)_", stem)[1] if name == "dhodh" else "1", "dt_file": dt}
    key = hashlib.md5(np.round(d[["frame", "x", "y"]].to_numpy(float), 4).tobytes()).hexdigest()
    return {"data": name, "file": f, "key": key, **meta}, d[["track", "frame", "x", "y"]].reset_index(drop=True)


def keep(meta: dict) -> bool:
    """Rules fixed from readmes and recorded frame intervals, before any motion was read."""
    if meta["data"] != "mrna":
        return True
    if meta["group"] == "noAUGTsr-24xMS2":  # readme and files disagree about the frame interval
        return False
    return abs(meta["dt_file"] - (.15 if meta["group"] == "CFP-24xMS2" else .25)) < .01


def count(job: tuple[str, str]) -> dict:
    """Tracks with at least 4 one-frame steps; repeated frames within a track are counted as a check."""
    meta, d = load(job)
    s = d.sort_values(["track", "frame"])
    same, gap = s.track.diff() == 0, s.frame.diff()
    n = s.track[same & (gap == 1)].value_counts()
    return {**meta, "tracks": s.track.nunique(), "usable": int((n >= 4).sum()), "repeated_frames": int((same & (gap == 0)).sum()), "gaps": float((same & (gap > 1)).sum() / max(same.sum(), 1)), "missing": int(d[["x", "y"]].isna().any(axis=1).sum())}


def main() -> None:
    jobs = [(n, f) for n in sys.argv[2:] for f in files(n)]
    with ProcessPoolExecutor(3) as ex:
        d = pd.DataFrame(ex.map(count, jobs, chunksize=4))
    d["kept"] = [keep(r) for r in d.to_dict("records")]
    d.to_csv(sys.argv[1], index=False)
    d = d[d.kept]
    print("same content twice:", d[d.duplicated("key", keep=False)].sort_values("key")[["group", "batch", "file"]].values.tolist()[:20])
    print("repeated frames", d.repeated_frames.sum(), "missing", d.missing.sum())
    g = d.groupby(["data", "group"])
    print(pd.DataFrame({"movies": g.size(), "ok10": g.usable.agg(lambda x: (x >= 10).sum()), "ok5": g.usable.agg(lambda x: (x >= 5).sum()), "median_usable": g.usable.median(), "batches": g.batch.nunique(),
                        "gaps": g.gaps.mean().round(3), **({"dt": g.dt_file.agg(lambda x: x.round(3).value_counts().head(5).to_dict())} if "dt_file" in d else {})}).to_string())


if __name__ == "__main__":
    main()
