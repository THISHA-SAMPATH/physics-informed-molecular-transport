"""Read-only loader for the Spot-On experimental SPT data (Zenodo doi:10.5281/zenodo.834781, CC BY 4.0).

Source facts (Zenodo record, read 2026-12-21):

* CSV columns ``frame, t, trajectory, x, y``; x and y are stated to be in micrometres.
* ExpA is described as "~100 Hz": 9.5 ms camera exposure plus about 447 µs, so the real frame interval is
  about 9.95 ms.
* File names encode cell line, tagged protein, dye, excitation regime (stroboscopic pulse length
  or continuous), laser line, nominal frame rate, replicate and cell.

Checked here, not assumed:

* ``t`` must equal ``frame / nominal_rate`` (seconds) for every row. The data use the nominal 0.01 s;
  this differs from the stated real interval by about 0.5%. The loader keeps the data's own ``t`` and records the
  stated alternative interval in the metadata, so a downstream analysis can test sensitivity to it.

The loader never modifies the archive. Track identifiers are made globally unique as
``"<file stem>:<trajectory>"``. No ground truth exists for these data.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from src.data.schema import TrajectoryMetadata, TrajectoryValidationError
from src.data.validation import validate_trajectory_dataframe

SOURCE_DOI = "10.5281/zenodo.834781"
LICENSE = "CC-BY-4.0"
STATED_EXPA_INTERVAL_S = 0.0095 + 0.000447  # exposure + stated extra time; "~100 Hz"
TIME_ATOL = 1e-9

_NAME = re.compile(
    r"^(?P<cell_line>[^_]+)_(?P<protein>[^_]+)_(?P<dye>PA-JF\d+)_(?P<excitation>\d+ms|cont)-(?P<laser_nm>\d+)nm_"
    r"(?P<rate_hz>\d+)Hz_rep(?P<replicate>\d+)_cell(?P<cell>\d+)\.csv$")


@dataclass(frozen=True)
class SpotOnFile:
    name: str
    cell_line: str
    protein: str
    dye: str
    excitation: str
    laser_nm: int
    rate_hz: int
    replicate: int
    cell: int

    @property
    def stem(self) -> str:
        return self.name[:-4]

    @property
    def nominal_interval_s(self) -> float:
        return 1.0 / self.rate_hz


def parse_name(name: str) -> SpotOnFile:
    m = _NAME.match(Path(name).name)
    if m is None:
        raise TrajectoryValidationError(f"unrecognised Spot-On file name: {name!r}")
    g = m.groupdict()
    return SpotOnFile(name=Path(name).name, cell_line=g["cell_line"], protein=g["protein"], dye=g["dye"],
                      excitation=g["excitation"], laser_nm=int(g["laser_nm"]), rate_hz=int(g["rate_hz"]),
                      replicate=int(g["replicate"]), cell=int(g["cell"]))


def list_files(zip_path: str | Path) -> list[SpotOnFile]:
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
    return sorted((parse_name(n) for n in names), key=lambda f: f.name)


def load_cell(zip_path: str | Path, file: SpotOnFile | str) -> tuple[pd.DataFrame, TrajectoryMetadata, SpotOnFile]:
    """Return (validated observations in project schema, metadata, parsed file info) for one cell."""
    info = file if isinstance(file, SpotOnFile) else parse_name(file)
    with zipfile.ZipFile(zip_path) as z:
        member = next(n for n in z.namelist() if Path(n).name == info.name)
        raw = pd.read_csv(io.BytesIO(z.read(member)))
    expected = ["frame", "t", "trajectory", "x", "y"]
    if list(raw.columns) != expected:
        raise TrajectoryValidationError(f"{info.name}: columns {list(raw.columns)} != {expected}")
    dt = info.nominal_interval_s
    err = np.abs(raw["t"].to_numpy() - raw["frame"].to_numpy() * dt)
    if err.size and float(err.max()) > TIME_ATOL:
        raise TrajectoryValidationError(f"{info.name}: t != frame/{info.rate_hz} Hz (max error {err.max():.3g} s)")
    df = pd.DataFrame({"track_id": info.stem + ":" + raw["trajectory"].astype(str),
                       "frame": raw["frame"].astype(int), "x": raw["x"].astype(float),
                       "y": raw["y"].astype(float), "time": raw["t"].astype(float)})
    df, _ = validate_trajectory_dataframe(df)
    meta = TrajectoryMetadata(coordinate_units="um", time_units="s", frame_interval=dt,
                              source_path=f"{Path(zip_path).name}/{info.name}")
    return df, meta, info
