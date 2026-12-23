"""Structure of the confirmation data (docs/group_comparison/specification.md): names, time and length scales, number of tracks and points. No step, no D."""

from concurrent.futures import ProcessPoolExecutor
import csv
import io
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data/raw"
VES = RAW / "vesicles_7905013/v1/Archive.zip"
SASPT = RAW / "saspt_7063294/v1"
MIN_POINTS = 5


def vesicle(name: str) -> dict:
    out = {"condition": name.split("/")[2], "file": name.split("/")[-1], "bytes": 0}
    n = []
    with zipfile.ZipFile(VES) as z, z.open(name) as f:
        for line in io.TextIOWrapper(f, "utf-8", errors="replace"):
            if "<Track " in line:
                n.append(int(float(re.search(r'NUMBER_SPOTS="([\d.]+)"', line)[1])))
                out["splits"] = out.get("splits", 0) + int(float(re.search(r'NUMBER_SPLITS="([\d.]+)"', line)[1])) + int(float(re.search(r'NUMBER_MERGES="([\d.]+)"', line)[1]))
            elif "<Model " in line:
                out["units"] = "/".join(re.findall(r'units="([^"]*)"', line))
            elif "<ImageData " in line:
                a = dict(re.findall(r'(\w+)="([^"]*)"', line))
                out |= {k: a.get(k) for k in ("filename", "width", "height", "nframes", "pixelwidth", "timeinterval")}
    n = np.array(n)
    return out | {"tracks": len(n), "usable": int((n >= MIN_POINTS).sum()), "median_points": float(np.median(n)) if len(n) else 0}


def saspt(path: Path) -> dict:
    t = pd.read_csv(path, usecols=["trajectory"]).trajectory
    n = t[t >= 0].value_counts()
    return {"condition": re.sub(r"_region_\d+.*", "", path.stem), "file": path.name, "tracks": len(n), "usable": int((n >= MIN_POINTS).sum()), "median_points": float(n.median())}


def main() -> None:
    with ProcessPoolExecutor(3) as ex:
        if sys.argv[1] == "vesicles":
            with zipfile.ZipFile(VES) as z:
                names = [i for i in sorted(z.infolist(), key=lambda i: -i.file_size) if i.filename.startswith("AllData/Data/") and i.filename.endswith(".xml") and "__MACOSX" not in i.filename]
                for i in z.infolist():
                    if i.filename.startswith("AllData/Data/") and i.filename.endswith(".csv"):
                        print(i.filename, list(csv.reader(io.TextIOWrapper(z.open(i), "utf-8-sig"))))
            d = pd.DataFrame(ex.map(vesicle, [i.filename for i in names]))
        else:
            d = pd.DataFrame(ex.map(saspt, sorted(p for p in SASPT.glob("*region*.csv"))))
    d.sort_values(["condition", "file"]).to_csv(sys.argv[2], index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 95)
    print(d.sort_values(["condition", "file"]).drop(columns=[c for c in ("bytes", "filename") if c in d]).to_string(index=False))


if __name__ == "__main__":
    main()
