"""Profile intervals for log D by global search over the nuisance parameters (no starting point).

Replaces the search in ``identifiable_intervals.profile_identifiable`` and ``evaluation.profile_robust``, whose inner
L-BFGS-B optimisation can stall on flat likelihoods and end an interval too early
(docs/milestone10_contribution/profiler_defect.md).

Fast likelihood. Every model has increment covariance  D * C(kappa) + s2 * B  (B: differenced white noise, positive
definite; C = diag(2 delta) for free diffusion; s2 = sigma^2 - 2 D R dt with motion blur R). With B = L L' and
L^-1 C L^-T = U diag(lam) U', the likelihood in the rotated data is a sum over independent terms with variances
D * lam + s2. One decomposition per kappa then serves every (D, sigma).

Search. log D, log kappa and log sigma are scanned on fixed grids over their full bounds, the best cells are refined, and
the interval is the hull of {profile >= max - chi2/2}: from the outermost lower to the outermost upper crossing. A
region narrower than the log D grid step (0.25) that is separated from the rest could still be missed.

End points. If an end point is only reached because kappa sits at its upper bound, the data do not bound D there (only
D / kappa is constrained as kappa grows). It gets status ``open_at_kappa_bound`` and is moved to the D bound.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq, minimize_scalar

from src.evaluation.profile_bootstrap import CHI2_1_95
from src.physics.gaussian_models import LOG_2PI, MechanisticFitConfig, TrackIncrements, noise_matrix, ou_increment_moments
from src.uncertainty.identifiable_intervals import IdentifiableInterval, IntervalSpec

PSI_STEP = 0.25
KAPPA_STEP = 0.23
SIGMA_STEP = 0.15
MARGIN = 2.0  # log-likelihood allowance for grid error when choosing cells to refine
KAPPA_BOUND_SLOPE_TOL = 1e-3
OPEN_STATUSES = ("open_at_bound", "open_at_kappa_bound")


def _grid(bounds: tuple[float, float], step: float) -> np.ndarray:
    lo, hi = (math.log(b) for b in bounds)
    if hi - lo < 1e-6:
        return np.array([0.5 * (lo + hi)])
    return np.linspace(lo, hi, int(math.ceil((hi - lo) / step)) + 1)


def categorise(lower_status: str, upper_status: str) -> str:
    if "failed" in (lower_status, upper_status):
        return "not_computable"
    n_open = (lower_status in OPEN_STATUSES) + (upper_status in OPEN_STATUSES)
    return ("identified", "bounded_one_side", "not_identified")[n_open]


class TrackSpectra:
    """Decompositions and coarse likelihood tables of one track; share it between methods to save time."""

    def __init__(self, inc: TrackIncrements, cfg: MechanisticFitConfig | None = None):
        self.inc = inc
        self.cfg = cfg or MechanisticFitConfig()
        self.chol = np.linalg.cholesky(noise_matrix(inc.m))
        self.logdet_b = 2.0 * float(np.sum(np.log(np.diag(self.chol))))
        self.y = solve_triangular(self.chol, np.column_stack([inc.dx, inc.dy]), lower=True)
        self.psi_grid = _grid(self.cfg.d_bounds, PSI_STEP)
        self.sigma_grid = _grid(self.cfg.sigma_bounds, SIGMA_STEP)
        self._parts: dict[bool, tuple] = {}
        self._tables: dict[tuple, dict[bool, np.ndarray]] = {}

    def decompose(self, c: np.ndarray, h: np.ndarray):
        """(lam, y1^2 + y2^2, h^2, h y1, h y2, h'h) in the rotated basis for unit-D covariance c and design h."""
        w = solve_triangular(self.chol, solve_triangular(self.chol, 0.5 * (c + c.T), lower=True).T, lower=True)
        lam, u = np.linalg.eigh(0.5 * (w + w.T))
        y = u.T @ self.y
        g = u.T @ solve_triangular(self.chol, h, lower=True)
        return np.maximum(lam, 0.0), np.sum(y * y, axis=1), g * g, g * y[:, 0], g * y[:, 1], float(h @ h)

    def at_kappa(self, log_kappa: float):
        c, h = ou_increment_moments(self.inc, 1.0, math.exp(log_kappa), 0.0)
        return self.decompose(c, h.ravel())

    def parts(self, confined: bool):
        """(log kappa grid, stacked decompositions)."""
        if confined not in self._parts:
            if confined:
                lk = _grid(self.cfg.kappa_bounds, KAPPA_STEP)
                items = [self.at_kappa(v) for v in lk]
            else:
                lk = np.array([math.nan])
                items = [self.decompose(np.diag(2.0 * self.inc.delta), self.inc.delta)]
            self._parts[confined] = (lk, tuple(np.array([it[j] for it in items]) for j in range(6)))
        return self._parts[confined]

    def loglik(self, parts, psi, log_sigma: np.ndarray, *, design: bool, blur: float) -> tuple[np.ndarray, np.ndarray]:
        """(ML, REML) log-likelihoods, shape (K, S), for K decompositions and log_sigma of shape (K, S) or (1, S)."""
        lam, y2, h2, hy1, hy2, hh = parts
        d = math.exp(psi)
        s2 = np.exp(2.0 * log_sigma) - 2.0 * d * blur
        var = d * lam[:, None, :] + s2[:, :, None]
        bad = var.min(axis=2) <= 0.0
        var = np.where(bad[:, :, None], 1.0, var)
        w = 1.0 / var
        ld = self.logdet_b + np.log(var).sum(axis=2)
        rss = np.einsum("ksm,km->ks", w, y2)
        ml_const = self.inc.m * LOG_2PI
        if not design:
            ml = -0.5 * (2.0 * (ml_const + ld) + rss)
            reml = ml
        else:
            shh = np.einsum("ksm,km->ks", w, h2)
            r = np.einsum("ksm,km->ks", w, hy1) ** 2 + np.einsum("ksm,km->ks", w, hy2) ** 2
            ml = -0.5 * (2.0 * (ml_const + ld) + rss - r / shh)
            reml = ml - np.log(shh) + np.log(hh)[:, None] + LOG_2PI
        return np.where(bad, -np.inf, ml), np.where(bad, -np.inf, reml)

    def table(self, confined: bool, design: bool, blur: float) -> dict[bool, np.ndarray]:
        """Coarse log-likelihoods on the full (psi, kappa, sigma) grid, for ML (False) and REML (True)."""
        key = (confined, design, blur)
        if key not in self._tables:
            _, parts = self.parts(confined)
            res = [self.loglik(parts, p, self.sigma_grid[None, :], design=design, blur=blur) for p in self.psi_grid]
            self._tables[key] = {False: np.array([r[0] for r in res]), True: np.array([r[1] for r in res])}
        return self._tables[key]


class GlobalProfile:
    """Profile log-likelihood of log D for one track and one ``IntervalSpec``."""

    def __init__(self, inc: TrackIncrements, spec: IntervalSpec, spectra: TrackSpectra | None = None):
        self.spec = spec
        self.sp = spectra or TrackSpectra(inc, spec.cfg)
        if self.sp.inc is not inc or self.sp.cfg != spec.cfg:
            raise ValueError("spectra belong to a different track or configuration")
        self.confined = spec.model == "confined"
        self.design = spec.model != "brownian"
        self.reml = bool(spec.reml and self.design)
        self.blur = spec.blur_r * spec.frame_interval if spec.blur_r > 0 else 0.0
        self.lk, self.parts = self.sp.parts(self.confined)
        self.known = spec.sigma_mode == "known"
        self.sig_lo, self.sig_hi = (math.log(b) for b in spec.cfg.sigma_bounds)
        self._cache: dict[float, tuple[float, float, float]] = {}

    def _ll(self, parts, psi: float, ls: np.ndarray) -> np.ndarray:
        v = self.sp.loglik(parts, psi, ls, design=self.design, blur=self.blur)[int(self.reml)]
        return v + self._penalty(ls)

    def _penalty(self, ls: np.ndarray):
        if self.spec.sigma_mode != "external":
            return 0.0
        return -0.5 * ((ls - math.log(self.spec.sigma_ext)) / self.spec.sigma_ext_log_sd) ** 2

    def coarse(self) -> np.ndarray:
        """Grid profile at every psi of the coarse grid (a lower bound on the true profile)."""
        if self.known:
            ls = np.array([[math.log(self.spec.sigma_ext)]])
            return np.array([self._ll(self.parts, p, ls).max() for p in self.sp.psi_grid])
        t = self.sp.table(self.confined, self.design, self.blur)[self.reml]
        return (t + self._penalty(self.sp.sigma_grid)).max(axis=(1, 2))

    def _best_sigma(self, parts, psi: float) -> tuple[np.ndarray, np.ndarray]:
        """Maximise over sigma for each decomposition: full scan, then the two best cells zoomed. Returns (value, log sigma)."""
        k = parts[0].shape[0]
        if self.known:
            ls = np.full((k, 1), math.log(self.spec.sigma_ext))
            return self._ll(parts, psi, ls)[:, 0], ls[:, 0]
        g = self.sp.sigma_grid
        v = self._ll(parts, psi, g[None, :])
        padded = np.pad(v, ((0, 0), (1, 1)), constant_values=-np.inf)
        peak = np.where((v >= padded[:, :-2]) & (v >= padded[:, 2:]), v, -np.inf)
        order = np.argsort(-peak, axis=1)[:, :2]
        centre, rows = g[order], np.arange(k)[:, None]  # (K, C)
        half, n_off = SIGMA_STEP, 17
        off = np.linspace(-1.0, 1.0, n_off)
        for _ in range(3):  # both candidates in one call; final spacing SIGMA_STEP / 8**3
            ls = np.clip(centre[:, :, None] + half * off, self.sig_lo, self.sig_hi).reshape(k, -1)
            vv = self._ll(parts, psi, ls).reshape(k, -1, n_off)
            j = np.argmax(vv, axis=2)
            centre = np.take_along_axis(ls.reshape(vv.shape), j[:, :, None], axis=2)[:, :, 0]
            top = np.take_along_axis(vv, j[:, :, None], axis=2)[:, :, 0]
            half /= n_off // 2
        c = np.argmax(top, axis=1)[:, None]
        return top[rows, c][:, 0], centre[rows, c][:, 0]

    def _at_kappa(self, psi: float, log_kappa: float) -> tuple[float, float]:
        parts = tuple(np.array([p]) for p in self.sp.at_kappa(log_kappa))
        v, s = self._best_sigma(parts, psi)
        return float(v[0]), float(s[0])

    def evaluate(self, psi: float) -> tuple[float, float, float]:
        """Refined profile at psi: (value, log kappa, log sigma)."""
        psi = float(psi)
        if psi in self._cache:
            return self._cache[psi]
        v, s = self._best_sigma(self.parts, psi)
        j = int(np.argmax(v))
        best = (float(v[j]), float(self.lk[j]), float(s[j]))
        if self.confined and self.lk.size > 1 and math.isfinite(best[0]):
            pad = np.concatenate([[-np.inf], v, [-np.inf]])
            peaks = [i for i in range(v.size) if v[i] >= pad[i] and v[i] >= pad[i + 2] and v[i] >= v[j] - MARGIN]
            for i in sorted(peaks, key=lambda q: -v[q])[:3]:
                a, b = self.lk[max(i - 1, 0)], self.lk[min(i + 1, v.size - 1)]
                r = minimize_scalar(lambda lk: -self._at_kappa(psi, lk)[0], bounds=(a, b), method="bounded",
                                    options={"xatol": 3e-3, "maxiter": 25})
                if -r.fun > best[0]:
                    best = (float(-r.fun), float(r.x), self._at_kappa(psi, float(r.x))[1])
        self._cache[psi] = best
        return best

    def __call__(self, psi: float) -> float:
        return self.evaluate(psi)[0]

    def maximum(self, coarse: np.ndarray) -> tuple[float, float]:
        """(psi_hat, l_hat): evaluate every grid point near the top, then refine around the best refined peaks."""
        g = self.sp.psi_grid
        near = np.flatnonzero(coarse >= coarse.max() - 0.5 * MARGIN)
        v = np.full(g.size + 2, -np.inf)
        v[near + 1] = [self(g[i]) for i in near]
        peaks = [i for i in near if v[i + 1] >= v[i] and v[i + 1] >= v[i + 2]]
        for i in sorted(peaks, key=lambda q: -v[q + 1])[:3]:
            minimize_scalar(lambda p: -self(p), bounds=(g[max(i - 1, 0)], g[min(i + 1, g.size - 1)]), method="bounded",
                            options={"xatol": 1e-4, "maxiter": 30})
        psi = max(self._cache, key=lambda p: self._cache[p][0])
        return psi, self._cache[psi][0]

    def held_by_kappa_bound(self, psi: float) -> bool:
        """True if the profile at psi is limited by the upper kappa bound rather than by the data."""
        if not self.confined or self.lk.size == 1:
            return False
        v, lk, _ = self.evaluate(psi)
        hi = float(self.lk[-1])
        return lk >= hi - 5e-3 and v - self._at_kappa(psi, hi - 0.05)[0] > KAPPA_BOUND_SLOPE_TOL


def profile_global(inc: TrackIncrements, spec: IntervalSpec, spectra: TrackSpectra | None = None,
                   level_chi2: float = CHI2_1_95, xtol: float = 1e-5, kappa_rule: bool = True) -> IdentifiableInterval:
    """Interval for log D. ``kappa_rule=False`` keeps end points set by the kappa bound as ordinary crossings."""
    prof = GlobalProfile(inc, spec, spectra)
    g = prof.sp.psi_grid
    coarse = prof.coarse()
    out = IdentifiableInterval(category="not_computable")
    if not np.isfinite(coarse).any():
        out.notes.append("non-finite likelihood on the whole grid")
        return out
    psi_hat, l_hat = prof.maximum(coarse)

    def outermost(order: np.ndarray) -> tuple[float, str]:
        """Walk inwards from one D bound; the first point inside the region brackets the outermost crossing."""
        target = l_hat - level_chi2 / 2.0
        previous = None
        for i in order:
            inside = coarse[i] >= target or (coarse[i] >= target - MARGIN and prof(g[i]) >= target)
            if inside:
                if previous is None:
                    return float(g[i]), "open_at_bound"
                a, b = float(g[previous]), float(g[i])
                break
            previous = i
        else:  # region lies between grid points, around psi_hat
            side = g[g < psi_hat] if order[0] == 0 else g[g > psi_hat]
            a, b = float(side[-1] if order[0] == 0 else side[0]), psi_hat
        f = lambda p: prof(p) - target  # noqa: E731
        lo, hi = min(a, b), max(a, b)
        return float(brentq(lambda p: max(f(p), -1e6), lo, hi, xtol=xtol)), "crossed"

    idx = np.arange(g.size)
    for _ in range(5):  # a better maximum found while searching moves the cutoff: repeat with it
        out.lower, out.lower_status = outermost(idx)
        out.upper, out.upper_status = outermost(idx[::-1])
        top = max(prof._cache, key=lambda p: prof._cache[p][0])
        if prof._cache[top][0] <= l_hat + 1e-6:
            break
        psi_hat, l_hat = top, prof._cache[top][0]
        out.notes.append("maximum improved during search")
    if out.lower_status == "crossed":
        out.lower_crossing = out.lower
    if out.upper_status == "crossed":
        out.upper_crossing = out.upper
    if kappa_rule:
        if out.upper_status == "crossed" and prof.held_by_kappa_bound(out.upper):
            out.upper, out.upper_status = float(g[-1]), "open_at_kappa_bound"
        if out.lower_status == "crossed" and prof.held_by_kappa_bound(out.lower):
            out.lower, out.lower_status = float(g[0]), "open_at_kappa_bound"
    out.log_d_hat, out.l_hat = psi_hat, l_hat
    _, out.log_kappa_hat, out.log_sigma_hat = prof.evaluate(psi_hat)
    out.n_evals = len(prof._cache)
    out.category = categorise(out.lower_status, out.upper_status)
    return out
