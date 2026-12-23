"""Comparison of two groups of movies.

Value of a track: ln of its mean squared one-frame step. Value of a movie: mean over its tracks. Groups are compared by Welch's t-test on movie
values, because tracks of one movie are not independent. exp(difference) is the ratio of (geometric mean) squared steps, group B over group A.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd
from scipy import stats

CHANGES = (1.25, 1.5, 2.0)


@dataclass
class Movie:
    name: str
    group: str
    replicate: str
    files: list[str]
    values: np.ndarray  # one per usable track
    frame_time: float | None = None  # seconds, if known
    unit: str | None = None  # length unit, if known

    @property
    def mean(self) -> float:
        return float(self.values.mean())


@dataclass
class Comparison:
    groups: tuple[str, str]
    n_movies: tuple[int, int]
    n_tracks: tuple[int, int]
    ratio: float
    low: float
    high: float
    p: float
    p_if_tracks_counted: float
    spread: float
    detectable: float
    needed: dict[float, tuple[int | None, int | None]]  # None: more than a million
    replicate_result: dict | None
    warnings: list[str] = field(default_factory=list)

    @property
    def different(self) -> bool:
        return self.p < .05

    @property
    def verdict(self) -> str:
        a, b = self.groups
        if self.different:
            return f"The groups differ. The mean squared step in {b} is {self.ratio:.3g} times that in {a} (95% range {self.low:.3g} to {self.high:.3g})."
        d = f"a change of about {self.detectable:.{1 if self.detectable >= 2 else 2}f} times or more" if self.detectable < 100 else "only extremely large changes"
        return (f"No clear difference was found (ratio {self.ratio:.3g}, 95% range {self.low:.3g} to {self.high:.3g}). This does not show that the groups are equal: "
                f"with these movies the test reliably finds {d}.")


def summarize(tables: list[pd.DataFrame], name: str, group: str = "", replicate: str = "", files: list[str] | None = None, min_points: int = 5) -> Movie:
    """tables: columns track, frame, x, y; several tables are pieces of the same movie. Only steps between neighbouring frames are used."""
    out = []
    for d in tables:
        d = d.sort_values(["track", "frame"])
        t, _ = pd.factorize(d["track"])
        f, x, y = (d[c].to_numpy(float) for c in ("frame", "x", "y"))
        ok = (np.diff(t) == 0) & (np.diff(f) == 1)
        s2, k = (np.diff(x) ** 2 + np.diff(y) ** 2)[ok], t[1:][ok]
        n = np.bincount(k, minlength=t.max() + 1)
        total = np.bincount(k, s2, minlength=t.max() + 1)
        use = (n >= min_points - 1) & (total > 0)
        out.append(np.log(total[use] / n[use]))
    return Movie(name, group, replicate, files or [], np.concatenate(out))


def power(spread: float, k: int, ratio: float) -> float:
    """Chance that a two-sided 5% t-test on k against k movies finds a true change; spread = standard deviation of movie values (ln)."""
    if not (k >= 2 and 0 < spread < math.inf and 0 < ratio < math.inf):
        raise ValueError("power needs at least two movies per group, a positive spread and a positive ratio")
    df, shift = 2 * k - 2, abs(math.log(ratio)) / (spread * math.sqrt(2 / k))
    c = stats.t.ppf(.975, df)
    s = np.sqrt(stats.chi2.ppf((np.arange(1000) + .5) / 1000, df) / df)
    return float(np.mean(stats.norm.sf(c * s - shift) + stats.norm.cdf(-c * s - shift)))


def movies_needed(spread: float, ratio: float, target: float = .8) -> int:
    """Smallest number of movies per group that reaches the target power."""
    if not (spread > 0 and math.isfinite(spread) and ratio > 0 and ratio != 1 and 0 < target < 1):
        raise ValueError("spread must be positive, ratio positive and not 1, target between 0 and 1")
    lo, hi = 1, 2
    while power(spread, hi, ratio) < target:
        lo, hi = hi, 2 * hi
        if hi > 1 << 20:
            raise OverflowError("more than a million movies per group would be needed")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power(spread, mid, ratio) >= target else (mid, hi)
    return hi


def plan(groups: list[np.ndarray], changes=CHANGES, target: float = .8) -> tuple[float, dict[float, tuple[int | None, int | None]]]:
    """Spread within groups of pilot movies, and per change (best guess, careful number). The careful number uses the 80% upper limit of the spread."""
    df = sum(len(g) - 1 for g in groups)
    if df < 1:
        raise ValueError("planning needs at least two movies in one group")
    var = sum(((g - g.mean()) ** 2).sum() for g in groups) / df
    if var <= 1e-20:
        raise ValueError("all movies have the same value; the spread cannot be estimated")
    s, upper = math.sqrt(var), math.sqrt(var * df / stats.chi2.ppf(.2, df))

    def need(sd: float, c: float) -> int | None:
        try:
            return movies_needed(sd, c, target)
        except OverflowError:
            return None

    return s, {c: (need(s, c), need(upper, c)) for c in changes}


def _welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    r = stats.ttest_ind(b, a, equal_var=False)
    ci = r.confidence_interval(.95)
    return float(b.mean() - a.mean()), float(ci.low), float(ci.high), float(r.pvalue)


def _exp(v: float) -> float:
    return math.exp(min(v, 700))


def compare(movies: list[Movie], groups: tuple[str, str] | None = None) -> Comparison:
    """Compare two groups; `groups` fixes the order (reference first)."""
    names = groups or tuple(dict.fromkeys(m.group for m in movies))
    if len(names) != 2 or names[0] == names[1]:
        raise ValueError(f"exactly two different groups are needed, found: {', '.join(map(str, names)) or 'none'}")
    sides = [[m for m in movies if m.group == g] for g in names]
    a, b = (np.array([m.mean for m in s]) for s in sides)
    if min(len(a), len(b)) < 2:
        raise ValueError(f"at least two usable movies per group are needed ({names[0]}: {len(a)}, {names[1]}: {len(b)}). One movie per group cannot show how much movies differ, "
                         "however many tracks it has.")
    w = _same_settings(sides[0] + sides[1])
    spread, needed = plan([a, b])
    d, lo, hi, p = _welch(a, b)
    k = 2 / (1 / len(a) + 1 / len(b))  # harmonic mean of the group sizes
    grid = np.exp(np.linspace(.02, 7, 350))
    found = [r for r in grid if power(spread, max(2, int(k)), r) >= .8]
    tracks = [np.concatenate([m.values for m in s]) for s in sides]
    if min(len(a), len(b)) < 4:
        w.append(f"Very few movies ({len(a)} and {len(b)}). The 95% range is wide and depends on the t-test's assumptions.")
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    if max(sa, sb) > 3 * min(sa, sb):
        w.append("The movies of one group vary much more than those of the other. Look at the plot before trusting one average.")
    for g, v, s in zip(names, (a, b), sides):
        if len(v) >= 5:
            r = np.abs(v - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))) or np.inf)
            w += [f"{s[i].name} ({g}) is far from the other movies of its group. Check it; do not remove it only because it is different." for i in np.flatnonzero(r > 5)]
    reps = _replicates(sides, names, w)
    return Comparison(names, (len(a), len(b)), (len(tracks[0]), len(tracks[1])), _exp(d), _exp(lo), _exp(hi), p, float(stats.ttest_ind(*tracks, equal_var=False).pvalue),
                      spread, float(found[0]) if found else math.inf, needed, reps, w)


def _same_settings(movies: list[Movie]) -> list[str]:
    """Squared steps can be compared only for the same time between frames and the same length unit."""
    units, times = {m.unit for m in movies if m.unit}, [m.frame_time for m in movies if m.frame_time]
    if len(units) > 1:
        raise ValueError(f"the movies use different length units ({', '.join(sorted(units))}); convert them to one unit first")
    if times and max(times) > 1.02 * min(times):
        raise ValueError(f"the movies have different frame times ({min(times):g} to {max(times):g} s). Slower movies show longer steps for the same motion, so they cannot be compared directly.")
    return [] if len(times) == len(movies) else ["The frame time is not known for every movie. Make sure that all movies have the same time between frames; a manifest can hold it in the column frame_time."]


def _replicates(sides, names, w: list[str]) -> dict | None:
    """Second look with one value per replicate (day or experiment); paired when every replicate holds both groups."""
    if not any(m.replicate for s in sides for m in s):
        w.append("No replicate (day or experiment) was given. Movies of one day can share a shift, so the result can still be too certain. Give replicates in a manifest.")
        return None
    r = [pd.Series([m.mean for m in s]).groupby([m.replicate for m in s]).mean() for s in sides]
    n, both = (len(r[0]), len(r[1])), r[0].index.intersection(r[1].index)
    if len(both) == 0 and max(n) >= 1:
        w.append("No replicate contains both groups. A difference between days cannot be told apart from a difference between groups.")
    if min(n) < 3:
        w.append(f"Only {n[0]} and {n[1]} replicates. At least 3 per group are needed to test the difference across days or experiments.")
        return {"n": n, "p": None, "paired": None, "ratio": _exp(float(r[1].mean() - r[0].mean()))}
    paired = len(both) == n[0] == n[1]
    if paired:
        p = float(stats.ttest_rel(r[1][both], r[0][both]).pvalue)
    else:
        p = float(stats.ttest_ind(r[1], r[0], equal_var=False).pvalue)
    return {"n": n, "p": p, "paired": paired, "ratio": _exp(float(r[1].mean() - r[0].mean()))}
