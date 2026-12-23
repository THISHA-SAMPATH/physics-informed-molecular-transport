"""Check required by docs/real_data/specification.md (R2): another length per pixel must give the same decisions. One track per call argument.

    python examples/real_rescale_check.py <run> <first movie> <step> <count>
"""

import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from examples import real_run as r  # noqa: E402
from examples.real_score import r2_pairs  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig  # noqa: E402

run, first, step, count = Path(sys.argv[1]), *map(int, sys.argv[2:5])
FACTOR = 3.0
d = pd.read_csv(run / "r2_tracks.csv")
movies = sorted(d.movie.unique())
r.PIXEL *= FACTOR
for k in range(count):
    movie = movies[(first + k * step) % len(movies)]
    g = d[d.movie == movie]
    ids = sorted(g.Trajectory.unique())
    tid = ids[(7 * k + first) % len(ids)]
    g = g[g.Trajectory == tid]
    key = {"group": g.group.iloc[0], "movie": movie, "track": tid, "n": len(g)}
    new = pd.DataFrame([{**key, **q} for q in r.r2_track(g.x.to_numpy(), g.y.to_numpy(), MechanisticFitConfig())])
    old = pd.read_csv(run / "shards" / f"r2_{movie}.csv")
    old = old[old.track == tid].reset_index(drop=True)
    shift = (new.log_d_hat - old.log_d_hat - 2 * math.log(FACTOR)).abs()
    same = r2_pairs(new).drop(columns="movie").equals(r2_pairs(old).drop(columns="movie"))
    print(movie, tid, "decisions same:", same, "| categories same:", (new.category == old.category).all(), "| largest shift error in log D: %.1e" % shift.max(), flush=True)
