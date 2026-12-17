"""Shortcut-controlled synthetic benchmark, version 2 (separate from v1; v1 is unchanged).

Design principle: the *nuisance* quantities are drawn from the same distribution
for every class, and classes differ only through dimensionless physical
regimes:

* track length (frames)                  n ~ U{n_min..n_max}
* diffusion scale                        D ~ logU(D_range)              [coord^2 / time]
* localization noise, either
    - "reduced" mode:  x = s^2/(D dt) ~ logU(reduced_noise_range),  s = sqrt(x D dt)
    - "absolute" mode: s ~ logU(sigma_range)
* missing observations                   p_miss ~ U(p_missing_range); interior frames
                                         dropped i.i.d., first and last kept, >= 3 kept

Class-specific dimensionless regimes (T = (n - 1) dt):
* directed:  track Peclet number Pe = v sqrt(T) / (2 sqrt(D)) ~ logU  ->  v = 2 Pe sqrt(D/T)
* confined:  kappa T ~ logU                                    ->  kappa = (kappa T)/T
* CTRW:      alpha ~ U, tau0/dt ~ logU. The jump s.d. j is chosen so that the
             expected per-axis MSD at time T equals 2 D T, using the renewal
             asymptotic E[N(T)] ~ (T/tau0)^alpha / (Gamma(1-alpha) Gamma(1+alpha)).
             This is an **approximation** (asymptotic in T/tau0); the balance
             diagnostics check its consequences rather than assume them.
* switching: diffusive state D; directed state D and v from Pe as above;
             symmetric per-frame switching probability p = k/(n-1) with the
             expected number of switches k ~ U(switch_expected_range), p <= 0.5.

Each track records a nominal label (the generating model) and a *realised*
label (evaluation only). A switching track that never switches among its
observed increments is realised as its single state. A CTRW track with zero
jumps is realised as ``immobile_no_jump``.

Observable outputs contain only ``track_id, frame, x, y, time``. Ground truth is
returned in a separate table that must only be used for evaluation.

Realism effects (motion blur, photobleaching, linking errors) are **not
implemented**. The ``realism`` config field is reserved and must be empty.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.simulation import (
    BrownianParams,
    ConfinedParams,
    CTRWSubdiffusionParams,
    DirectedParams,
    SimulationConfig,
    SwitchingParams,
    SwitchingStateSpec,
    simulate_trajectory,
)

BENCHMARK_V2_VERSION = "2.0.0"
CLASSES: tuple[str, ...] = ("brownian", "confined", "directed", "subdiffusion_ctrw", "switching")
OBSERVABLE_COLUMNS: tuple[str, ...] = ("track_id", "frame", "x", "y", "time")


@dataclass(frozen=True)
class BenchmarkV2Config:
    tracks_per_class: int = 200
    base_seed: int = 20270201
    classes: tuple[str, ...] = CLASSES
    dt: float = 0.05
    n_frames_range: tuple[int, int] = (20, 120)
    D_range: tuple[float, float] = (0.05, 1.0)
    noise_mode: str = "reduced"
    reduced_noise_range: tuple[float, float] = (0.01, 1.0)
    sigma_range: tuple[float, float] = (0.01, 0.05)
    p_missing_range: tuple[float, float] = (0.0, 0.3)
    peclet_track_range: tuple[float, float] = (1.0, 8.0)
    kappa_T_range: tuple[float, float] = (3.0, 30.0)
    ctrw_alpha_range: tuple[float, float] = (0.3, 0.8)
    ctrw_tau0_over_dt_range: tuple[float, float] = (0.5, 2.0)
    switch_expected_range: tuple[float, float] = (1.5, 6.0)
    start_track_id: int = 1
    coordinate_units: str = "um"
    time_units: str = "s"
    realism: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.tracks_per_class < 1:
            raise ValueError("tracks_per_class must be >= 1")
        if not set(self.classes) <= set(CLASSES) or not self.classes:
            raise ValueError(f"classes must be a non-empty subset of {CLASSES}")
        if self.noise_mode not in ("reduced", "absolute"):
            raise ValueError("noise_mode must be 'reduced' or 'absolute'")
        if self.realism:
            raise NotImplementedError("realism effects are reserved for a later benchmark version")
        lo, hi = self.n_frames_range
        if not (3 <= lo <= hi):
            raise ValueError("n_frames_range must satisfy 3 <= low <= high")
        for name in ("D_range", "reduced_noise_range", "sigma_range", "peclet_track_range",
                     "kappa_T_range", "ctrw_tau0_over_dt_range", "switch_expected_range"):
            a, b = getattr(self, name)
            if not (0 < a <= b and math.isfinite(b)):
                raise ValueError(f"{name} must satisfy 0 < low <= high < inf")
        a, b = self.ctrw_alpha_range
        if not (0 < a <= b < 1):
            raise ValueError("ctrw_alpha_range must lie in (0, 1)")
        a, b = self.p_missing_range
        if not (0 <= a <= b < 1):
            raise ValueError("p_missing_range must lie in [0, 1)")
        if not self.dt > 0:
            raise ValueError("dt must be > 0")

    def to_json_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["benchmark_version"] = BENCHMARK_V2_VERSION
        return d


def _logu(rng: np.random.Generator, r: tuple[float, float]) -> float:
    return float(math.exp(rng.uniform(math.log(r[0]), math.log(r[1]))))


def sample_track_parameters(model: str, cfg: BenchmarkV2Config, rng: np.random.Generator) -> dict[str, Any]:
    """Nuisance parameters first (same draws and order for every class), then class regime."""
    n = int(rng.integers(cfg.n_frames_range[0], cfg.n_frames_range[1] + 1))
    d = _logu(rng, cfg.D_range)
    if cfg.noise_mode == "reduced":
        x = _logu(rng, cfg.reduced_noise_range)
        sigma = math.sqrt(x * d * cfg.dt)
    else:
        sigma = _logu(rng, cfg.sigma_range)
        x = sigma * sigma / (d * cfg.dt)
    p_miss = float(rng.uniform(*cfg.p_missing_range))
    t_total = (n - 1) * cfg.dt
    p: dict[str, Any] = {"n_frames": n, "D": d, "sigma": sigma, "reduced_noise": x,
                         "p_missing": p_miss, "nominal_duration": t_total}
    if model in ("directed", "switching"):
        pe = _logu(rng, cfg.peclet_track_range)
        p.update(peclet_track=pe, v=2.0 * pe * math.sqrt(d / t_total), angle=float(rng.uniform(-math.pi, math.pi)))
    if model == "confined":
        kt = _logu(rng, cfg.kappa_T_range)
        p.update(kappa_T=kt, kappa=kt / t_total)
    if model == "subdiffusion_ctrw":
        alpha = float(rng.uniform(*cfg.ctrw_alpha_range))
        tau0 = _logu(rng, cfg.ctrw_tau0_over_dt_range) * cfg.dt
        expected_jumps = (t_total / tau0) ** alpha / (math.gamma(1 - alpha) * math.gamma(1 + alpha))
        jump = math.sqrt(2.0 * d * t_total / max(expected_jumps, 1e-12))
        p.update(alpha=alpha, tau0=tau0, jump=jump, expected_jumps_asymptotic=expected_jumps)
    if model == "switching":
        k = float(rng.uniform(*cfg.switch_expected_range))
        p.update(expected_switches=k, p_switch=min(k / (n - 1), 0.5))
    return p


def _sim_config(model: str, p: dict[str, Any], cfg: BenchmarkV2Config, seed: int) -> SimulationConfig:
    if model == "brownian":
        params: Any = BrownianParams(p["D"])
    elif model == "directed":
        params = DirectedParams(p["D"], p["v"], p["angle"])
    elif model == "confined":
        params = ConfinedParams(p["D"], p["kappa"], (0.0, 0.0))
    elif model == "subdiffusion_ctrw":
        params = CTRWSubdiffusionParams(p["alpha"], p["tau0"], p["jump"])
    else:
        q = p["p_switch"]
        params = SwitchingParams(
            (SwitchingStateSpec("diffusive", "brownian", BrownianParams(p["D"])),
             SwitchingStateSpec("directed", "directed", DirectedParams(p["D"], p["v"], p["angle"]))),
            ((1.0 - q, q), (q, 1.0 - q)), None)
    return SimulationConfig(motion_model=model, params=params, num_observations=p["n_frames"], dt=cfg.dt,
                            localization_noise_std=p["sigma"], seed=seed,
                            coordinate_units=cfg.coordinate_units, time_units=cfg.time_units)


def _drop_mask(n: int, p_miss: float, rng: np.random.Generator) -> np.ndarray:
    keep = np.ones(n, dtype=bool)
    if n > 2 and p_miss > 0:
        keep[1:-1] = rng.random(n - 2) >= p_miss
        if keep.sum() < 3:
            keep[1] = True
    return keep


def _realised(model: str, kept_frames: np.ndarray, state_labels, num_jumps) -> dict[str, Any]:
    out: dict[str, Any] = {"realised_label": model}
    if model == "switching":
        steps = [state_labels[f] for f in kept_frames[:-1]]  # label of frame f governs f -> f+1
        # Switches visible within the observed window (between first and last kept frame).
        window = list(state_labels[kept_frames[0]:kept_frames[-1]])
        n_sw = int(sum(a != b for a, b in zip(window[:-1], window[1:])))
        frac = float(np.mean([s == "directed" for s in window])) if window else math.nan
        out.update(realised_n_switches=n_sw, realised_directed_fraction=frac)
        if n_sw == 0:
            out["realised_label"] = "directed" if steps and steps[0] == "directed" else "brownian"
    if model == "subdiffusion_ctrw":
        out["ctrw_num_jumps"] = int(num_jumps) if num_jumps is not None else None
        if num_jumps == 0:
            out["realised_label"] = "immobile_no_jump"
    return out


def generate_benchmark_v2(cfg: BenchmarkV2Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (observations, ground_truth). Deterministic given ``cfg``."""
    n_total = len(cfg.classes) * cfg.tracks_per_class
    children = np.random.SeedSequence(cfg.base_seed).spawn(n_total)
    obs_parts, gt_rows = [], []
    tid = cfg.start_track_id
    for c_idx, model in enumerate(cfg.classes):
        for j in range(cfg.tracks_per_class):
            param_ss, sim_ss, miss_ss = children[c_idx * cfg.tracks_per_class + j].spawn(3)
            p = sample_track_parameters(model, cfg, np.random.default_rng(param_ss))
            sim_seed = int(sim_ss.generate_state(1, dtype=np.uint64)[0] % (2**63))
            res = simulate_trajectory(_sim_config(model, p, cfg, sim_seed), track_id=tid)
            obs = res.observed_trajectories[list(OBSERVABLE_COLUMNS)]
            keep = _drop_mask(len(obs), p["p_missing"], np.random.default_rng(miss_ss))
            obs = obs.loc[keep].reset_index(drop=True)
            gt = res.ground_truth[0]
            row = {"track_id": tid, "nominal_label": model, "n_observed": int(keep.sum()), "sim_seed": sim_seed, **p}
            row.update(_realised(model, obs["frame"].to_numpy(), gt.state_labels, gt.realized_details.get("num_jumps")))
            obs_parts.append(obs)
            gt_rows.append(row)
            tid += 1
    return pd.concat(obs_parts, ignore_index=True), pd.DataFrame(gt_rows)


def export_benchmark_v2(cfg: BenchmarkV2Config, out_dir: str | Path) -> dict[str, Any]:
    """Generate and write a new benchmark directory (refuses to overwrite)."""
    from src.data.run_provenance import collect_provenance, sha256_file, write_json_atomic

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} already exists; refusing to overwrite")
    obs, gt = generate_benchmark_v2(cfg)
    out.mkdir(parents=True)
    obs.to_csv(out / "trajectories.csv", index=False, lineterminator="\n")
    gt.to_csv(out / "ground_truth_EVALUATION_ONLY.csv", index=False, lineterminator="\n")
    manifest = {
        "config": cfg.to_json_dict(),
        "files": {f: sha256_file(out / f) for f in ("trajectories.csv", "ground_truth_EVALUATION_ONLY.csv")},
        "n_tracks": int(gt.shape[0]),
        "provenance": collect_provenance(["src/simulation/benchmark_v2.py", "src/simulation/models.py",
                                          "src/simulation/simulator.py", "src/simulation/config.py"]),
    }
    write_json_atomic(out / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Balance diagnostics and shortcut probes (evaluation tools; never model inputs)
# ---------------------------------------------------------------------------

NUISANCE_GENERATION_COLUMNS: tuple[str, ...] = ("n_frames", "D", "sigma", "reduced_noise", "p_missing")
PROBE_GROUPS: dict[str, tuple[str, ...]] = {
    # Built from observed data only (see observable_probe_features).
    "length_only": ("n_observations", "frame_span", "duration"),
    "absolute_scale_only": ("log_step_rms_per_frame", "log_median_abs_step"),
    "noise_only": ("log_cve_sigma2_abs", "cve_ok"),
}


def nuisance_balance(gt: pd.DataFrame, columns: tuple[str, ...] = NUISANCE_GENERATION_COLUMNS,
                     label_col: str = "nominal_label") -> pd.DataFrame:
    """Per class versus the other classes: two-sample KS statistic and p-value, standardised
    mean difference (log scale for positive variables) and class quantiles.

    A large p-value is *not* evidence of identical distributions. Read the KS
    statistic D and the SMD as effect sizes, together with the quantiles.
    """
    from scipy.stats import ks_2samp

    rows = []
    for col in columns:
        vals = gt[col].astype(float)
        positive = bool((vals > 0).all())
        tv = np.log(vals) if positive else vals
        for cls in sorted(gt[label_col].unique()):
            a = tv[gt[label_col] == cls].to_numpy()
            b = tv[gt[label_col] != cls].to_numpy()
            ks = ks_2samp(a, b)
            pooled = math.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1))) if len(a) > 1 and len(b) > 1 else math.nan
            smd = (a.mean() - b.mean()) / pooled if pooled and pooled > 0 else math.nan
            q = np.quantile(vals[gt[label_col] == cls], [0.05, 0.5, 0.95])
            rows.append({"variable": col, "class": cls, "n": len(a), "ks_statistic": float(ks.statistic),
                         "ks_pvalue": float(ks.pvalue), "smd": float(smd), "scale": "log" if positive else "linear",
                         "q05": q[0], "q50": q[1], "q95": q[2]})
    return pd.DataFrame(rows)


def observable_probe_features(observations: pd.DataFrame) -> pd.DataFrame:
    """Shortcut-probe inputs, computed from observable columns only."""
    from src.reliability.quality import extract_quality

    q = extract_quality(observations).set_index("track_id")
    med = (observations.sort_values(["track_id", "frame"]).groupby("track_id")
           .apply(lambda g: float(np.median(np.hypot(np.diff(g["x"].to_numpy()), np.diff(g["y"].to_numpy())))),
                  include_groups=False))
    out = pd.DataFrame(index=q.index)
    out["n_observations"] = q["n_observations"]
    out["frame_span"] = q["frame_span"]
    out["duration"] = q["duration"]
    tiny = 1e-300
    out["log_step_rms_per_frame"] = np.log(q["step_rms_per_frame"].clip(lower=tiny))
    out["log_median_abs_step"] = np.log(med.reindex(q.index).clip(lower=tiny))
    out["log_cve_sigma2_abs"] = np.log(q["cve_sigma2"].abs().fillna(0.0).clip(lower=tiny))
    out["cve_ok"] = (q["cve_status"] == "ok").astype(float)
    return out


def shortcut_probes(observations: pd.DataFrame, labels: pd.Series, *, seed: int = 0, n_splits: int = 5,
                    gt_nuisance: pd.DataFrame | None = None) -> pd.DataFrame:
    """Stratified-CV accuracy of small classifiers restricted to one shortcut group.

    ``labels`` is indexed by track_id. Chance is the majority-class rate.
    ``gt_nuisance`` (optional, indexed by track_id) adds a *design-level* probe on
    the generation nuisance parameters, which must be at chance by construction.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = observable_probe_features(observations)
    y = labels.reindex(feats.index).to_numpy()
    groups = {k: feats[list(v)] for k, v in PROBE_GROUPS.items()}
    if gt_nuisance is not None:
        groups["design_nuisance_parameters"] = np.log(gt_nuisance.reindex(feats.index)[["n_frames", "D", "sigma"]]).join(
            gt_nuisance.reindex(feats.index)[["p_missing"]])
    chance = float(pd.Series(y).value_counts(normalize=True).max())
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for name, xg in groups.items():
        for mname, model in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                             ("random_forest", RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                                      random_state=seed, n_jobs=1))):
            acc = cross_val_score(model, xg.to_numpy(), y, cv=cv, scoring="accuracy")
            mean = float(acc.mean())
            # Binomial SE on pooled out-of-fold predictions (approximate, ignores fold dependence).
            se = math.sqrt(mean * (1 - mean) / len(y))
            rows.append({"probe": name, "classifier": model.__class__.__name__ if mname == "random_forest" else "logistic",
                         "accuracy": mean, "accuracy_se_approx": se, "chance": chance,
                         "excess_over_chance": mean - chance, "n_tracks": len(y)})
    return pd.DataFrame(rows)
