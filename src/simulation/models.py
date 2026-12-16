"""Mathematical motion mechanism implementations and localization noise model."""

from __future__ import annotations

import math

import numpy as np

from src.simulation.config import (
    MOTION_BROWNIAN,
    MOTION_CONFINED,
    MOTION_DIRECTED,
    SwitchingParams,
)


def simulate_brownian(
    *,
    num_observations: int,
    dt: float,
    diffusion_coefficient: float,
    initial_position: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate 2D isotropic Brownian diffusion with Var(dx) = 2*D*dt."""
    positions = np.empty((num_observations, 2), dtype=np.float64)
    positions[0] = initial_position
    if num_observations == 1:
        return positions

    step_std = math.sqrt(2.0 * diffusion_coefficient * dt)
    increments = rng.normal(loc=0.0, scale=step_std, size=(num_observations - 1, 2))
    np.cumsum(increments, axis=0, out=positions[1:])
    positions[1:] += positions[0]
    return positions


def simulate_directed(
    *,
    num_observations: int,
    dt: float,
    diffusion_coefficient: float,
    velocity: float,
    direction_angle: float,
    initial_position: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate 2D Brownian motion combined with constant directional drift."""
    positions = np.empty((num_observations, 2), dtype=np.float64)
    positions[0] = initial_position
    if num_observations == 1:
        return positions

    drift_step = np.array(
        [
            velocity * math.cos(direction_angle) * dt,
            velocity * math.sin(direction_angle) * dt,
        ],
        dtype=np.float64,
    )
    if diffusion_coefficient > 0.0:
        step_std = math.sqrt(2.0 * diffusion_coefficient * dt)
        increments = rng.normal(loc=0.0, scale=step_std, size=(num_observations - 1, 2))
        increments += drift_step
    else:
        increments = np.broadcast_to(drift_step, (num_observations - 1, 2)).copy()

    np.cumsum(increments, axis=0, out=positions[1:])
    positions[1:] += positions[0]
    return positions


def simulate_confined_ou(
    *,
    num_observations: int,
    dt: float,
    diffusion_coefficient: float,
    confinement_strength: float,
    confinement_center: tuple[float, float],
    initial_position: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate a 2D Ornstein-Uhlenbeck process using exact discrete transitions."""
    positions = np.empty((num_observations, 2), dtype=np.float64)
    positions[0] = initial_position
    if num_observations == 1:
        return positions

    decay = math.exp(-confinement_strength * dt)
    step_var = (diffusion_coefficient / confinement_strength) * (
        -math.expm1(-2.0 * confinement_strength * dt)
    )
    step_std = math.sqrt(max(step_var, 0.0))
    center = np.asarray(confinement_center, dtype=np.float64)

    innovations = rng.normal(loc=0.0, scale=step_std, size=(num_observations - 1, 2))
    for step_idx in range(num_observations - 1):
        positions[step_idx + 1] = (
            center + decay * (positions[step_idx] - center) + innovations[step_idx]
        )
    return positions


def simulate_subdiffusion_ctrw(
    *,
    num_observations: int,
    dt: float,
    waiting_time_exponent: float,
    min_waiting_time: float,
    jump_scale: float,
    initial_position: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Simulate a 2D Continuous-Time Random Walk (CTRW) sampled at uniform frames.

    Waiting times are drawn from a Pareto power-law distribution with survival
    function ``P(tau > t) = (min_waiting_time / t) ** waiting_time_exponent``
    for ``t >= min_waiting_time`` and ``0 < waiting_time_exponent < 1``.
    Spatial jumps are isotropic 2D Gaussian displacements with per-axis standard
    deviation ``jump_scale``.

    Returns
    -------
    tuple[np.ndarray, int]
        Array of positions of shape ``(num_observations, 2)`` and the realized
        number of jumps occurring within ``[0, (num_observations - 1) * dt]``.
    """
    positions = np.empty((num_observations, 2), dtype=np.float64)
    current_pos = np.asarray(initial_position, dtype=np.float64).copy()
    frame_idx = 0
    jump_time = 0.0
    num_jumps = 0

    while frame_idx < num_observations:
        waiting_time = min_waiting_time * (
            1.0 + float(rng.pareto(waiting_time_exponent))
        )
        jump_time += waiting_time
        while frame_idx < num_observations and (frame_idx * dt) < jump_time:
            positions[frame_idx] = current_pos
            frame_idx += 1

        if frame_idx < num_observations:
            current_pos = current_pos + rng.normal(loc=0.0, scale=jump_scale, size=2)
            num_jumps += 1

    return positions, num_jumps


def _step_state_position(
    current_pos: np.ndarray,
    *,
    motion_type: str,
    params: object,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Advance one frame step according to the active switching state's physics."""
    if motion_type == MOTION_BROWNIAN:
        step_std = math.sqrt(2.0 * params.diffusion_coefficient * dt)
        return current_pos + rng.normal(loc=0.0, scale=step_std, size=2)

    if motion_type == MOTION_DIRECTED:
        drift = np.array(
            [
                params.velocity * math.cos(params.direction_angle) * dt,
                params.velocity * math.sin(params.direction_angle) * dt,
            ],
            dtype=np.float64,
        )
        if params.diffusion_coefficient > 0.0:
            step_std = math.sqrt(2.0 * params.diffusion_coefficient * dt)
            stochastic = rng.normal(loc=0.0, scale=step_std, size=2)
        else:
            stochastic = np.zeros(2, dtype=np.float64)
        return current_pos + drift + stochastic

    if motion_type == MOTION_CONFINED:
        kappa = params.confinement_strength
        decay = math.exp(-kappa * dt)
        step_var = (params.diffusion_coefficient / kappa) * (
            -math.expm1(-2.0 * kappa * dt)
        )
        step_std = math.sqrt(max(step_var, 0.0))
        center = np.asarray(params.confinement_center, dtype=np.float64)
        return center + decay * (current_pos - center) + rng.normal(
            loc=0.0, scale=step_std, size=2
        )

    raise ValueError(f"Unsupported switching state motion_type: {motion_type!r}")


def simulate_switching(
    *,
    num_observations: int,
    dt: float,
    switching_params: SwitchingParams,
    initial_position: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Simulate a 2D Markov state-switching trajectory across configured states."""
    states = switching_params.states
    n_states = len(states)
    transition_matrix = np.asarray(switching_params.transition_matrix, dtype=np.float64)

    if switching_params.initial_probabilities is not None:
        init_probs = np.asarray(
            switching_params.initial_probabilities, dtype=np.float64
        )
    else:
        init_probs = np.full(n_states, 1.0 / n_states, dtype=np.float64)

    positions = np.empty((num_observations, 2), dtype=np.float64)
    positions[0] = initial_position

    state_idx = int(rng.choice(n_states, p=init_probs))
    state_indices = [state_idx]

    for step_idx in range(num_observations - 1):
        active_state = states[state_idx]
        positions[step_idx + 1] = _step_state_position(
            positions[step_idx],
            motion_type=active_state.motion_type,
            params=active_state.params,
            dt=dt,
            rng=rng,
        )
        state_idx = int(rng.choice(n_states, p=transition_matrix[state_idx]))
        state_indices.append(state_idx)

    state_labels = tuple(states[idx].name for idx in state_indices)
    return positions, state_labels


def apply_localization_noise(
    true_positions: np.ndarray,
    localization_noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply additive i.i.d. 2D Gaussian localization error (measurement model).

    Localization noise models finite spatial measurement precision and is
    independent of the underlying particle transport mechanism.
    """
    if localization_noise_std <= 0.0:
        return np.asarray(true_positions, dtype=np.float64).copy()

    noise = rng.normal(
        loc=0.0,
        scale=localization_noise_std,
        size=true_positions.shape,
    )
    return np.asarray(true_positions, dtype=np.float64) + noise
