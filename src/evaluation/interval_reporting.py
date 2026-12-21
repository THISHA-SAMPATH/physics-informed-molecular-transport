"""Interval-category reporting for the Phase 3.3 interval-validation benchmark (report v2).

Coverage alone cannot compare interval methods: an interval open at a parameter
bound, or a finite interval wider than the whole admissible parameter range,
covers the truth almost automatically and carries no information. This module
assigns every (track, method) interval to exactly one category and reports coverage
*together with* the category counts, so no interval is silently dropped.

Categories (mutually exclusive, exhaustive):

``informative_closed``
    Finite interval that none of the rules below flag.
``uninformative_closed``
    Finite interval that must not be interpreted:
      * ``fisher_at_bound``: Wald interval whose D estimate is at a parameter bound.
        Pre-specified policy: ``src/reliability/identifiability.py`` states that the SE
        of a parameter at a bound is not interpreted (regularity conditions fail).
      * ``wider_than_parameter_space``: log-width >= log(D_max / D_min), the width of
        the admissible log D range of the fitter. Such an interval excludes nothing.
        This rule is defined by the parameter space, not by the observed results,
        but it was written down after the results were seen; it is reported as such.
``open_or_infinite``
    A confidence set open at a parameter bound (profile or bootstrap end at the D bound)
    or an infinite Wald interval (non-identifiable D). These are legitimate confidence
    sets; their coverage is reported, but always next to their frequency.
``not_computable``
    No interval was produced (profile root-finding failure, bootstrap below the minimum
    number of successful replicates, simulation failure).

Coverage denominators
    ``coverage_defined``: every interval except ``not_computable`` (the historical
    ``coverage_all_defined``). ``coverage_informative``: informative closed only.
    Width summaries use informative closed intervals only.

Width thresholds other than the parameter-space rule (e.g. a factor 10 or 100 in D)
were chosen after inspecting results and are reported only as a sensitivity analysis.

All quantities are in natural-log D units; D itself is in the simulator's arbitrary
length^2 / time units (no physical calibration is implied).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

CATEGORIES = ("informative_closed", "uninformative_closed", "open_or_infinite", "not_computable")
METHODS: dict[str, tuple[str, str]] = {
    "fisher_wald": ("fisher_lower", "fisher_upper"),
    "profile": ("profile_lower", "profile_upper"),
    "bootstrap_percentile": ("boot_lower", "boot_upper"),
    "bootstrap_basic": ("boot_basic_lower", "boot_basic_upper"),
}
Z95 = 1.959963984540054

_FISHER_STATUSES = {"closed", "infinite_non_identifiable", "not_computable"}
_PROFILE_STATUSES = {"ok", "failed", "exception"}
_PROFILE_SIDE_STATUSES = {"crossed", "open_at_bound", "failed"}
_BOOT_STATUSES = {"ok", "unreliable_failures", "not_computable", "simulation_failed"}


@dataclass(frozen=True)
class ReportingPolicy:
    """Fixed rules for classifying intervals. Defaults match MechanisticFitConfig().d_bounds
    and the 1e-3 log-space bound tolerance used by the Phase 3.3 runner and identifiability."""

    d_bounds: tuple[float, float] = (1e-6, 1e3)
    bound_tol_log: float = 1e-3

    @property
    def log_bounds(self) -> tuple[float, float]:
        return math.log(self.d_bounds[0]), math.log(self.d_bounds[1])

    @property
    def max_log_width(self) -> float:
        lb, ub = self.log_bounds
        return ub - lb


def _check_statuses(values: pd.Series, allowed: set[str], name: str) -> None:
    bad = set(values.dropna().unique()) - allowed
    if bad or values.isna().any():
        raise ValueError(f"unexpected {name} values: {sorted(map(str, bad))}, n_missing={int(values.isna().sum())}")


def classify(df: pd.DataFrame, method: str, policy: ReportingPolicy = ReportingPolicy()) -> pd.DataFrame:
    """Return a frame (index of ``df``) with columns ``category`` and ``reason`` for one method.

    Raises on unknown status values or on non-finite endpoints of an interval that is
    supposedly computed, so an unexpected input can never be absorbed into a category.
    """
    if method not in METHODS:
        raise KeyError(method)
    lo_c, hi_c = METHODS[method]
    lo, hi = df[lo_c].astype(float), df[hi_c].astype(float)
    lb, ub = policy.log_bounds
    cat = pd.Series("", index=df.index, dtype=object)
    reason = pd.Series("", index=df.index, dtype=object)

    if method == "fisher_wald":
        _check_statuses(df.fisher_status, _FISHER_STATUSES, "fisher_status")
        _check_statuses(df.saved_D_status, {"identified", "weakly_identified", "at_bound", "non_identifiable"},
                        "saved_D_status")
        nc = df.fisher_status == "not_computable"
        inf = df.fisher_status == "infinite_non_identifiable"
        closed = df.fisher_status == "closed"
        cat[nc], reason[nc] = "not_computable", "fisher_not_computable"
        cat[inf], reason[inf] = "open_or_infinite", "fisher_infinite_se"
        at_b = closed & (df.saved_D_status == "at_bound")
        cat[at_b], reason[at_b] = "uninformative_closed", "fisher_at_bound"
        rest = closed & ~at_b
    elif method == "profile":
        _check_statuses(df.profile_status, _PROFILE_STATUSES, "profile_status")
        ok = df.profile_status == "ok"
        _check_statuses(df.loc[ok, "profile_lower_status"], _PROFILE_SIDE_STATUSES - {"failed"}, "profile_lower_status")
        _check_statuses(df.loc[ok, "profile_upper_status"], _PROFILE_SIDE_STATUSES - {"failed"}, "profile_upper_status")
        cat[~ok], reason[~ok] = "not_computable", "profile_" + df.loc[~ok, "profile_status"].astype(str)
        open_ = ok & ((df.profile_lower_status == "open_at_bound") | (df.profile_upper_status == "open_at_bound"))
        cat[open_], reason[open_] = "open_or_infinite", "profile_open_at_bound"
        rest = ok & ~open_
    else:  # bootstrap_percentile / bootstrap_basic
        _check_statuses(df.boot_status, _BOOT_STATUSES, "boot_status")
        ok = df.boot_status.isin(["ok", "unreliable_failures"])
        cat[~ok], reason[~ok] = "not_computable", "boot_" + df.loc[~ok, "boot_status"].astype(str)
        # Same open-end rule as the historical runner: a percentile end at the D bound means
        # >= 2.5% of replicates hit the bound; the reflected basic end is then also unusable.
        open_end = (df.boot_lower <= lb + policy.bound_tol_log) | (df.boot_upper >= ub - policy.bound_tol_log)
        open_ = ok & open_end
        cat[open_], reason[open_] = "open_or_infinite", "boot_open_at_bound"
        rest = ok & ~open_

    finite = np.isfinite(lo) & np.isfinite(hi)
    if (rest & ~finite).any():
        raise ValueError(f"{method}: {int((rest & ~finite).sum())} computed closed intervals have non-finite endpoints")
    if (rest & (hi < lo)).any():
        raise ValueError(f"{method}: {int((rest & (hi < lo)).sum())} intervals with upper < lower")
    wide = rest & ((hi - lo) >= policy.max_log_width)
    cat[wide], reason[wide] = "uninformative_closed", "wider_than_parameter_space"
    good = rest & ~wide
    cat[good], reason[good] = "informative_closed", ""
    if (cat == "").any():  # defensive: every row must be assigned
        raise AssertionError(f"{method}: {int((cat == '').sum())} rows left unclassified")
    return pd.DataFrame({"category": cat, "reason": reason})


def covered(df: pd.DataFrame, method: str, category: pd.Series) -> pd.Series:
    """Truth inside the interval (endpoints inclusive). Not defined for ``not_computable`` rows (NaN)."""
    lo_c, hi_c = METHODS[method]
    lo, hi, t = df[lo_c].astype(float), df[hi_c].astype(float), df.log_D_true.astype(float)
    defined = category != "not_computable"
    if (defined & (lo.isna() | hi.isna() | t.isna())).any():
        raise ValueError(f"{method}: missing endpoint or truth on a computed interval")
    out = ((lo <= t) & (t <= hi)).astype(float)
    out[~defined] = np.nan
    return out


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion; (nan, nan) when n == 0."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid k={k}, n={n}")
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _rate(k: int, n: int) -> float:
    return k / n if n else math.nan


def summarize(df: pd.DataFrame, keys: list[str], policy: ReportingPolicy = ReportingPolicy(),
              methods: tuple[str, ...] = tuple(METHODS)) -> pd.DataFrame:
    """One row per (group, method): category counts, coverage with Wilson 95% CIs, misses, widths."""
    rows = []
    groups = df.groupby(keys, sort=True) if keys else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        for m in methods:
            lo_c, hi_c = METHODS[m]
            cl = classify(g, m, policy)
            cat = cl.category
            cov = covered(g, m, cat)
            counts = {c: int((cat == c).sum()) for c in CATEGORIES}
            if sum(counts.values()) != len(g):
                raise AssertionError("category counts do not sum to the number of tracks")
            defined = cat != "not_computable"
            info = cat == "informative_closed"
            k_d, n_d = int(cov[defined].sum()), int(defined.sum())
            k_i, n_i = int(cov[info].sum()), int(info.sum())
            n_o = counts["open_or_infinite"]
            k_o = int(cov[cat == "open_or_infinite"].sum())
            n_u = counts["uninformative_closed"]
            k_u = int(cov[cat == "uninformative_closed"].sum())
            t = g.log_D_true
            below = int((defined & (t < g[lo_c])).sum())
            above = int((defined & (t > g[hi_c])).sum())
            w = (g[hi_c] - g[lo_c])[info]
            cd, ci = wilson(k_d, n_d), wilson(k_i, n_i)
            row = {**dict(zip(keys, key)), "method": m, "n_tracks": len(g),
                   **{f"n_{c}": counts[c] for c in CATEGORIES},
                   "coverage_defined": _rate(k_d, n_d), "coverage_defined_ci_low": cd[0], "coverage_defined_ci_high": cd[1],
                   "coverage_informative": _rate(k_i, n_i), "coverage_informative_ci_low": ci[0],
                   "coverage_informative_ci_high": ci[1],
                   "coverage_open": _rate(k_o, n_o), "coverage_uninformative_closed": _rate(k_u, n_u),
                   "n_miss_below": below, "n_miss_above": above,
                   "miss_below_rate": _rate(below, n_d), "miss_above_rate": _rate(above, n_d),
                   "width_informative_median": float(w.median()) if len(w) else math.nan,
                   "width_informative_q25": float(w.quantile(0.25)) if len(w) else math.nan,
                   "width_informative_q75": float(w.quantile(0.75)) if len(w) else math.nan,
                   "width_informative_p90": float(w.quantile(0.9)) if len(w) else math.nan}
            if m.startswith("bootstrap"):
                row["n_closed_unreliable_failures"] = int((info & (g.boot_status == "unreliable_failures")).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def common_informative_mask(df: pd.DataFrame, policy: ReportingPolicy = ReportingPolicy(),
                            methods: tuple[str, ...] = tuple(METHODS)) -> pd.Series:
    """Tracks on which every listed method produced an informative closed interval."""
    mask = pd.Series(True, index=df.index)
    for m in methods:
        mask &= classify(df, m, policy).category == "informative_closed"
    return mask


def width_sensitivity(df: pd.DataFrame, keys: list[str], log_width_thresholds: dict[str, float],
                      policy: ReportingPolicy = ReportingPolicy(),
                      methods: tuple[str, ...] = tuple(METHODS)) -> pd.DataFrame:
    """POST-HOC sensitivity analysis: coverage among informative closed intervals whose log-width
    is at most each threshold, with the number of intervals excluded by the threshold."""
    rows = []
    groups = df.groupby(keys, sort=True) if keys else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        for m in methods:
            lo_c, hi_c = METHODS[m]
            cat = classify(g, m, policy).category
            info = cat == "informative_closed"
            cov = covered(g, m, cat)
            w = g[hi_c] - g[lo_c]
            for label, thr in log_width_thresholds.items():
                keep = info & (w <= thr)
                k, n = int(cov[keep].sum()), int(keep.sum())
                ci = wilson(k, n)
                rows.append({**dict(zip(keys, key)), "method": m, "threshold": label, "max_log_width": thr,
                             "n_informative_closed": int(info.sum()), "n_kept": n, "n_excluded_by_threshold": int(info.sum()) - n,
                             "coverage_kept": _rate(k, n), "ci_low": ci[0], "ci_high": ci[1]})
    return pd.DataFrame(rows)
