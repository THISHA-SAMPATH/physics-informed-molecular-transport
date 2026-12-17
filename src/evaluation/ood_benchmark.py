"""Documented generator for simulated evaluation sets (in-distribution control and shifts).

The original v1 sampling procedure is **unknown** (see docs/benchmark_provenance.md),
so this module does **not** reproduce or extend v1. It defines a new, explicit
procedure:

* Parameter ranges are the *empirical* per-class bounds observed in v1
  (``V1_EMPIRICAL_BOUNDS``, copied from ``provenance.json`` and tested against it).
* Scale parameters (D, v, kappa, tau0, jump scale) are sampled log-uniformly.
  Exponents, angles, noise, lengths and switching probabilities are sampled
  uniformly.
* Every track has its own seed, derived from ``SeedSequence(base_seed).spawn``.

Shift conditions reuse the **same per-track seeds and the same sampled base
parameters**, and multiply selected quantities by fixed factors. Each shifted
set is therefore paired track-by-track with the control. Under the pure spatial
rescaling (``spatial_scale``) the simulated positions are lambda times the
control positions, up to floating-point rounding.

Because the generator differs from the (lost) v1 procedure, results on the
control set ``sim_id`` must be compared with the shifted sets, not with v1.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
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

CLASSES: tuple[str, ...] = ("brownian", "confined", "directed", "subdiffusion_ctrw", "switching")

# Empirical bounds observed in v1 (provenance.json -> known_facts.observed_parameter_bounds).
V1_EMPIRICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "brownian.diffusion_coefficient": (0.1034, 0.5964),
    "directed.diffusion_coefficient": (0.0302, 0.249),
    "directed.velocity": (0.5095, 1.986),
    "confined.diffusion_coefficient": (0.1006, 0.4987),
    "confined.confinement_strength": (1.139, 5.992),
    "subdiffusion_ctrw.waiting_time_exponent": (0.4059, 0.8484),
    "subdiffusion_ctrw.min_waiting_time": (0.0258, 0.0996),
    "subdiffusion_ctrw.jump_scale": (0.0621, 0.2),
    "switching.diffusive.diffusion_coefficient": (0.1026, 0.4987),
    "switching.directed.diffusion_coefficient": (0.038, 0.1991),
    "switching.directed.velocity": (0.5002, 1.7941),
    "switching.off_diagonal_transition_probability": (0.0308, 0.1998),
    "all.num_observations": (35, 60),
    "all.localization_noise_std": (0.0101, 0.04),
}
DT_SECONDS = 0.05


@dataclass(frozen=True)
class ShiftSpec:
    """Multiplicative shift factors (1.0 = no change)."""

    name: str
    diffusion_factor: float = 1.0  # multiplies every diffusion coefficient
    velocity_factor: float = 1.0
    noise_factor: float = 1.0
    ctrw_jump_factor: float = 1.0

    @staticmethod
    def spatial_scale(lam: float) -> "ShiftSpec":
        """Exact rescaling of all lengths by lam (D x lam^2, v x lam, noise x lam, jump x lam)."""
        return ShiftSpec(f"spatial_scale_x{lam:g}", lam * lam, lam, lam, lam)


SHIFT_PRESETS: dict[str, ShiftSpec] = {
    "sim_id": ShiftSpec("sim_id"),
    "sim_spatial_scale_x2": ShiftSpec.spatial_scale(2.0),
    # Faster diffusion only: D x4 (CTRW jump scale x2, i.e. jump variance x4); v and noise unchanged.
    "sim_diffusion_x4": ShiftSpec("sim_diffusion_x4", diffusion_factor=4.0, ctrw_jump_factor=2.0),
}


def _log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def sample_base_parameters(motion_model: str, rng: np.random.Generator) -> dict[str, Any]:
    """Sample one track's base parameters (before any shift)."""
    b = V1_EMPIRICAL_BOUNDS
    n_lo, n_hi = b["all.num_observations"]
    out: dict[str, Any] = {
        "num_observations": int(rng.integers(n_lo, n_hi + 1)),
        "localization_noise_std": float(rng.uniform(*b["all.localization_noise_std"])),
    }
    if motion_model == "brownian":
        out["D"] = _log_uniform(rng, b["brownian.diffusion_coefficient"])
    elif motion_model == "directed":
        out["D"] = _log_uniform(rng, b["directed.diffusion_coefficient"])
        out["v"] = _log_uniform(rng, b["directed.velocity"])
        out["angle"] = float(rng.uniform(-math.pi, math.pi))
    elif motion_model == "confined":
        out["D"] = _log_uniform(rng, b["confined.diffusion_coefficient"])
        out["kappa"] = _log_uniform(rng, b["confined.confinement_strength"])
    elif motion_model == "subdiffusion_ctrw":
        out["alpha"] = float(rng.uniform(*b["subdiffusion_ctrw.waiting_time_exponent"]))
        out["tau0"] = _log_uniform(rng, b["subdiffusion_ctrw.min_waiting_time"])
        out["jump"] = _log_uniform(rng, b["subdiffusion_ctrw.jump_scale"])
    elif motion_model == "switching":
        out["D_diff"] = _log_uniform(rng, b["switching.diffusive.diffusion_coefficient"])
        out["D_dir"] = _log_uniform(rng, b["switching.directed.diffusion_coefficient"])
        out["v"] = _log_uniform(rng, b["switching.directed.velocity"])
        out["angle"] = float(rng.uniform(-math.pi, math.pi))
        out["p_switch"] = float(rng.uniform(*b["switching.off_diagonal_transition_probability"]))
    else:
        raise ValueError(f"unknown motion model {motion_model!r}")
    return out


def build_config(motion_model: str, base: dict[str, Any], shift: ShiftSpec, seed: int) -> SimulationConfig:
    df, vf = shift.diffusion_factor, shift.velocity_factor
    if motion_model == "brownian":
        params: Any = BrownianParams(base["D"] * df)
    elif motion_model == "directed":
        params = DirectedParams(base["D"] * df, base["v"] * vf, base["angle"])
    elif motion_model == "confined":
        params = ConfinedParams(base["D"] * df, base["kappa"], (0.0, 0.0))
    elif motion_model == "subdiffusion_ctrw":
        params = CTRWSubdiffusionParams(base["alpha"], base["tau0"], base["jump"] * shift.ctrw_jump_factor)
    else:
        p = base["p_switch"]
        params = SwitchingParams(
            (
                SwitchingStateSpec("diffusive", "brownian", BrownianParams(base["D_diff"] * df)),
                SwitchingStateSpec("directed", "directed", DirectedParams(base["D_dir"] * df, base["v"] * vf, base["angle"])),
            ),
            ((1.0 - p, p), (p, 1.0 - p)),
            None,
        )
    return SimulationConfig(
        motion_model=motion_model,
        params=params,
        num_observations=base["num_observations"],
        dt=DT_SECONDS,
        localization_noise_std=base["localization_noise_std"] * shift.noise_factor,
        seed=seed,
        coordinate_units="um",
        time_units="s",
    )


def generate_evaluation_set(
    shift: ShiftSpec,
    *,
    tracks_per_class: int = 100,
    base_seed: int = 20270101,
    start_track_id: int = 900001,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate (observations, labels) in memory.

    ``labels`` holds track_id, motion_model and, for switching tracks, the
    ``state_labels`` list (evaluation only, never a model input). Parameter
    sampling and seeds depend only on ``base_seed``, never on ``shift``.
    """
    if tracks_per_class < 1:
        raise ValueError("tracks_per_class must be >= 1")
    children = np.random.SeedSequence(base_seed).spawn(len(CLASSES) * tracks_per_class)
    frames, labels = [], []
    tid = start_track_id
    for c_idx, model in enumerate(CLASSES):
        for j in range(tracks_per_class):
            child = children[c_idx * tracks_per_class + j]
            param_rng = np.random.default_rng(child.spawn(1)[0])
            sim_seed = int(child.generate_state(1, dtype=np.uint64)[0] % (2**63))
            base = sample_base_parameters(model, param_rng)
            res = simulate_trajectory(build_config(model, base, shift, sim_seed), track_id=tid)
            frames.append(res.observed_trajectories[["track_id", "frame", "x", "y", "time"]])
            gt = res.ground_truth[0]
            labels.append(
                {
                    "track_id": tid,
                    "motion_model": model,
                    "state_labels": list(gt.state_labels) if gt.state_labels is not None else None,
                    "realized_num_jumps": gt.realized_details.get("num_jumps"),
                }
            )
            tid += 1
    return pd.concat(frames, ignore_index=True), pd.DataFrame(labels)
