"""Exploratory, after the confirmation run: does planning from a laboratory's own few movies work (`sptcompare plan`)?

Truth: movies needed with the spread of ALL movies of a condition. Pilot: k random movies of it. A plan is enough if the power at the planned number is at least 0.8 (or 0.7).
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.group_comparison_check import gem, spoton  # noqa: E402
from sptcompare.core import movies_needed, power  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(99990014)
    v = {}
    for m in gem() + spoton():
        v.setdefault(("practice", m["group"]), []).append(m["v"].mean())
    for s in ("proteins", "other_laboratories"):
        for g, q in pd.read_csv(ROOT / f"results/group_v1/{s}_movies.csv").groupby("group"):
            v[s, g] = q["mean"].tolist()
    v = {k: np.array(x) for k, x in v.items() if len(x) >= 15}
    rows = []
    for (s, g), x in v.items():
        sd = x.std(ddof=1)
        for k in (3, 5, 8):
            for _ in range(150):
                p = rng.permutation(x)[:k].std(ddof=1)
                up = p * np.sqrt((k - 1) / stats.chi2.ppf(.2, k - 1))
                a, b = movies_needed(p, 1.5), movies_needed(up, 1.5)
                rows.append((s, g, k, power(sd, a, 1.5), power(sd, b, 1.5), a, b, movies_needed(sd, 1.5)))
    d = pd.DataFrame(rows, columns=["set", "group", "pilot", "power_guess", "power_careful", "guess", "careful", "true"])
    d["guess_ok"], d["careful_ok"] = d.power_guess >= .8, d.power_careful >= .8
    print(len(v), "conditions with at least 15 movies; change of 1.5 times")
    print(d.groupby("pilot")[["guess_ok", "careful_ok"]].mean().round(2).to_string())
    print(d.groupby(["set", "pilot"])[["guess_ok", "careful_ok"]].mean().round(2).to_string())
    q = d.assign(r=d.careful / d.true).groupby("pilot").r.quantile([.1, .5, .9]).unstack().round(1)
    print("careful plan / truly needed\n", q.to_string())
    t = d.drop_duplicates(["set", "group"])
    print("truly needed for 1.5 times, per set\n", t.groupby("set").true.describe()[["min", "50%", "max"]].to_string())


if __name__ == "__main__":
    main()
