"""Profile-likelihood intervals for log D with path-consistent profile evaluations (Milestone 2).

Defect in the original ``profile_bootstrap.profile_interval`` (kept unchanged for provenance)
-------------------------------------------------------------------------------------------
The profile log-likelihood is l_p(psi) = max over nuisance theta of l(psi, theta), with psi = log D.
The original profiler computed it by L-BFGS-B from two starts: a warm start carried over from
the *previous evaluation* and the fitted nuisance. When the nuisance optimisation has more than
one local optimum, the value returned for a given psi therefore depends on the evaluation history.
The outward search finds psi_a with l_p(psi_a) above the cutoff and psi_b below it, and then calls
``brentq``. ``brentq`` evaluates both bracket ends again. By then the warm start comes from psi_b, so
psi_a can land in the worse optimum, below the cutoff. The sign change disappears and the end
is recorded as "failed". Replaying the Phase 3.3 failures reproduced this on 8 of the 11 numerical
failures (the other 3 did not fail in the local environment). In all 8, a memoryless multi-start
dense profile agreed with the first, higher value.

Correction
----------
Every evaluated psi is stored with the best (log-likelihood, nuisance) pair found for it. A
repeated evaluation returns the stored value. A new evaluation starts L-BFGS-B from the fitted
nuisance and from the stored nuisance optima of the nearest evaluated psi below and above it, and
keeps the best. Any achieved value is the log-likelihood of an admissible parameter vector, so it
is a valid lower bound on the true profile. Keeping the best value found is therefore never less
accurate than discarding it. Bracket ends keep the values that established the bracket, so the
sign change cannot disappear. No validity check is relaxed: an end is "crossed" only if an
evaluated profile value lies below the cutoff, and the root is found inside a bracket with an actual sign change.

Remaining limitation: the nuisance optimum is still local. If every start misses the global
optimum at some psi, the profile there is underestimated and the interval may be too narrow.
The diagnostics record how often the starts disagree (``n_multimodal``) so this can be checked.
"""

from __future__ import annotations

# SUPERSEDED (2026-12-22): the local inner optimisation can end an interval too early; see
# docs/milestone10_contribution/profiler_defect.md. Use src.uncertainty.global_profile. Kept to reproduce old outputs.

from bisect import bisect_left
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize

from src.evaluation.profile_bootstrap import CHI2_1_95, loglik, nuisance_bounds, nuisance_of
from src.physics.gaussian_models import MechanisticFitConfig, TrackIncrements

MULTIMODAL_TOL = 1e-3  # log-likelihood difference between starts that counts as distinct optima


@dataclass
class RobustProfileResult:
    status: str  # ok | failed
    lower: float = math.nan  # log D
    upper: float = math.nan
    lower_status: str = "failed"  # crossed | open_at_bound | failed
    upper_status: str = "failed"
    l_hat: float = math.nan
    l_at_fitted: float = math.nan
    fit_suboptimal: bool = False
    nonmonotone: bool = False
    n_evals: int = 0  # distinct psi values optimised
    n_cache_hits: int = 0
    n_multimodal: int = 0  # evaluations where the starts reached optima differing by > MULTIMODAL_TOL
    failure_reasons: list[str] = field(default_factory=list)


class CachedProfiler:
    """Profile log-likelihood with a per-psi store of the best optimum found."""

    def __init__(self, inc: TrackIncrements, model: str, nuis0: np.ndarray, cfg: MechanisticFitConfig):
        self.inc, self.model, self.cfg = inc, model, cfg
        self.bounds = nuisance_bounds(model, cfg)
        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])
        self.nuis0 = np.clip(np.asarray(nuis0, dtype=float), lo, hi)
        self._psis: list[float] = []  # sorted
        self._store: dict[float, tuple[float, np.ndarray]] = {}
        self.n_evals = 0
        self.n_cache_hits = 0
        self.n_multimodal = 0

    def _neighbour_starts(self, psi: float) -> list[np.ndarray]:
        i = bisect_left(self._psis, psi)
        out = []
        for j in (i - 1, i):
            if 0 <= j < len(self._psis):
                out.append(self._store[self._psis[j]][1])
        return out

    def evaluate(self, psi: float) -> tuple[float, np.ndarray | None]:
        psi = float(psi)
        if psi in self._store:
            self.n_cache_hits += 1
            return self._store[psi]

        def negll(th: np.ndarray) -> float:
            v = loglik(self.inc, self.model, psi, th)
            return -v if math.isfinite(v) else 1e300

        self.n_evals += 1
        found = []
        for x0 in [self.nuis0, *self._neighbour_starts(psi)]:
            r = minimize(negll, x0, method="L-BFGS-B", bounds=self.bounds, options={"maxiter": self.cfg.maxiter})
            if float(r.fun) < 1e299:
                found.append((-float(r.fun), np.array(r.x, dtype=float)))
        if not found:
            return -math.inf, None
        vals = [v for v, _ in found]
        if max(vals) - min(vals) > MULTIMODAL_TOL:
            self.n_multimodal += 1
        best = max(found, key=lambda t: t[0])
        self._store[psi] = best
        self._psis.insert(bisect_left(self._psis, psi), psi)
        return best

    def __call__(self, psi: float) -> float:
        return self.evaluate(psi)[0]


def profile_interval_robust(inc: TrackIncrements, model: str, params: dict[str, Any],
                            cfg: MechanisticFitConfig | None = None, level_chi2: float = CHI2_1_95,
                            step0: float = 0.05, growth: float = 1.5, max_steps: int = 60,
                            xtol: float = 1e-6) -> RobustProfileResult:
    """Same outward search and cutoff as the original ``profile_interval``; path-consistent evaluations."""
    cfg = cfg or MechanisticFitConfig()
    psi_hat = math.log(params["D"])
    prof = CachedProfiler(inc, model, nuisance_of(model, params), cfg)
    res = RobustProfileResult(status="failed")
    res.l_at_fitted = loglik(inc, model, psi_hat, nuisance_of(model, params))
    l0 = prof(psi_hat)
    if not math.isfinite(l0) and not math.isfinite(res.l_at_fitted):
        res.failure_reasons.append("non-finite likelihood at the estimate")
        res.n_evals = prof.n_evals
        return res
    res.l_hat = max(l0, res.l_at_fitted)
    res.fit_suboptimal = bool(l0 > res.l_at_fitted + 1e-6)
    lb, ub = (math.log(b) for b in cfg.d_bounds)
    target = res.l_hat - level_chi2 / 2.0

    def search(direction: int) -> tuple[float, str]:
        prev_psi, prev_l, step = psi_hat, res.l_hat, step0
        edge = lb if direction < 0 else ub
        for _ in range(max_steps):
            psi = prev_psi + direction * step
            if (direction < 0 and psi <= edge) or (direction > 0 and psi >= edge):
                psi = edge
            l = prof(psi)
            if not math.isfinite(l):
                res.failure_reasons.append(f"non-finite profile value at psi={psi:.6g}")
                return math.nan, "failed"
            if l > prev_l + 1e-6:
                res.nonmonotone = True
            if l <= target:
                a, b = min(prev_psi, psi), max(prev_psi, psi)
                fa, fb = prof(a) - target, prof(b) - target  # stored values: the bracket that was found
                if not (fa > 0 >= fb or fb > 0 >= fa):
                    res.failure_reasons.append(f"no sign change on [{a:.6g}, {b:.6g}]: {fa:.3g}, {fb:.3g}")
                    return psi, "failed"
                try:
                    return brentq(lambda p: prof(p) - target, a, b, xtol=xtol), "crossed"
                except (ValueError, RuntimeError) as exc:
                    res.failure_reasons.append(f"brentq: {exc!r}"[:160])
                    return psi, "failed"
            if psi == edge:
                return edge, "open_at_bound"
            prev_psi, prev_l, step = psi, l, step * growth
        res.failure_reasons.append("max_steps reached")
        return prev_psi, "failed"

    res.lower, res.lower_status = search(-1)
    res.upper, res.upper_status = search(+1)
    res.n_evals, res.n_cache_hits, res.n_multimodal = prof.n_evals, prof.n_cache_hits, prof.n_multimodal
    res.status = "ok" if "failed" not in (res.lower_status, res.upper_status) else "failed"
    return res
