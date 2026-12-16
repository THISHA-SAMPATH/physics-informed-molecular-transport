"""Configuration dataclasses and parameter validation for synthetic SPT simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Sequence

import numpy as np
from scipy.linalg import expm

MOTION_BROWNIAN = "brownian"
MOTION_DIRECTED = "directed"
MOTION_CONFINED = "confined"
MOTION_SUBDIFFUSION_CTRW = "subdiffusion_ctrw"
MOTION_SWITCHING = "switching"

SUPPORTED_MOTION_MODELS: tuple[str, ...] = (
    MOTION_BROWNIAN,
    MOTION_DIRECTED,
    MOTION_CONFINED,
    MOTION_SUBDIFFUSION_CTRW,
    MOTION_SWITCHING,
)

MotionModelName = Literal[
    "brownian",
    "directed",
    "confined",
    "subdiffusion_ctrw",
    "switching",
]


class SimulationConfigError(ValueError):
    """Raised when simulation parameters or model configurations are invalid."""


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that a parameter is an integer >= 1 (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise SimulationConfigError(
            f"Parameter '{name}' must be an integer >= 1, got {type(value).__name__}."
        )
    ival = int(value)
    if ival < 1:
        raise SimulationConfigError(
            f"Parameter '{name}' must be >= 1, got {ival}."
        )
    return ival


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_greater_than: float | None = None,
    strictly_less_than: float | None = None,
) -> float:
    """Validate a finite numeric scalar against optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise SimulationConfigError(
            f"Parameter '{name}' must be a finite real number, got {type(value).__name__}."
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise SimulationConfigError(
            f"Parameter '{name}' must be finite, got {value!r}."
        )
    if min_value is not None and fval < min_value:
        raise SimulationConfigError(
            f"Parameter '{name}' must be >= {min_value}, got {fval}."
        )
    if strictly_greater_than is not None and fval <= strictly_greater_than:
        raise SimulationConfigError(
            f"Parameter '{name}' must be > {strictly_greater_than}, got {fval}."
        )
    if strictly_less_than is not None and fval >= strictly_less_than:
        raise SimulationConfigError(
            f"Parameter '{name}' must be < {strictly_less_than}, got {fval}."
        )
    return fval


def _validate_point_2d(point: Any, name: str) -> tuple[float, float]:
    """Validate a 2D coordinate tuple/sequence of two finite floats."""
    if isinstance(point, (str, bytes)) or not isinstance(point, (tuple, list, np.ndarray)):
        raise SimulationConfigError(
            f"Parameter '{name}' must be a 2-element (x, y) sequence."
        )
    if len(point) != 2:
        raise SimulationConfigError(
            f"Parameter '{name}' must have length 2, got length {len(point)}."
        )
    x0 = _validate_finite_float(point[0], f"{name}[0]")
    y0 = _validate_finite_float(point[1], f"{name}[1]")
    return (x0, y0)


@dataclass(frozen=True)
class BrownianParams:
    """Parameters for 2D isotropic Brownian diffusion (Var(dx) = 2*D*dt)."""

    diffusion_coefficient: float

    def __post_init__(self) -> None:
        val = _validate_finite_float(
            self.diffusion_coefficient,
            "diffusion_coefficient",
            strictly_greater_than=0.0,
        )
        object.__setattr__(self, "diffusion_coefficient", val)


@dataclass(frozen=True)
class DirectedParams:
    """Parameters for 2D Brownian motion with constant directional drift."""

    diffusion_coefficient: float
    velocity: float
    direction_angle: float = 0.0

    def __post_init__(self) -> None:
        d_val = _validate_finite_float(
            self.diffusion_coefficient, "diffusion_coefficient", min_value=0.0
        )
        v_val = _validate_finite_float(self.velocity, "velocity", min_value=0.0)
        angle = _validate_finite_float(self.direction_angle, "direction_angle")
        object.__setattr__(self, "diffusion_coefficient", d_val)
        object.__setattr__(self, "velocity", v_val)
        object.__setattr__(self, "direction_angle", angle)


@dataclass(frozen=True)
class ConfinedParams:
    """Parameters for a 2D Ornstein-Uhlenbeck confined diffusion process.

    The characteristic equilibrium spatial scale per coordinate is
    ``sqrt(diffusion_coefficient / confinement_strength)``.
    """

    diffusion_coefficient: float
    confinement_strength: float
    confinement_center: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        d_val = _validate_finite_float(
            self.diffusion_coefficient,
            "diffusion_coefficient",
            strictly_greater_than=0.0,
        )
        k_val = _validate_finite_float(
            self.confinement_strength,
            "confinement_strength",
            strictly_greater_than=0.0,
        )
        center = _validate_point_2d(self.confinement_center, "confinement_center")
        object.__setattr__(self, "diffusion_coefficient", d_val)
        object.__setattr__(self, "confinement_strength", k_val)
        object.__setattr__(self, "confinement_center", center)

    @property
    def characteristic_scale(self) -> float:
        """Equilibrium standard deviation per coordinate: sqrt(D / kappa)."""
        return math.sqrt(self.diffusion_coefficient / self.confinement_strength)


@dataclass(frozen=True)
class CTRWSubdiffusionParams:
    """Parameters for Continuous-Time Random Walk (CTRW) subdiffusion.

    Waiting times follow a power-law Pareto distribution
    ``P(tau > t) = (min_waiting_time / t) ** waiting_time_exponent`` for
    ``t >= min_waiting_time`` with ``0 < waiting_time_exponent < 1``.
    Jumps are drawn from an isotropic 2D Gaussian with per-axis standard
    deviation ``jump_scale``.
    """

    waiting_time_exponent: float
    min_waiting_time: float
    jump_scale: float

    def __post_init__(self) -> None:
        alpha = _validate_finite_float(
            self.waiting_time_exponent,
            "waiting_time_exponent",
            strictly_greater_than=0.0,
            strictly_less_than=1.0,
        )
        tau0 = _validate_finite_float(
            self.min_waiting_time,
            "min_waiting_time",
            strictly_greater_than=0.0,
        )
        scale = _validate_finite_float(
            self.jump_scale,
            "jump_scale",
            strictly_greater_than=0.0,
        )
        object.__setattr__(self, "waiting_time_exponent", alpha)
        object.__setattr__(self, "min_waiting_time", tau0)
        object.__setattr__(self, "jump_scale", scale)


@dataclass(frozen=True)
class SwitchingStateSpec:
    """Definition of a single motion state within a switching trajectory."""

    name: str
    motion_type: Literal["brownian", "directed", "confined"]
    params: BrownianParams | DirectedParams | ConfinedParams

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SimulationConfigError("SwitchingStateSpec 'name' must be a non-empty string.")
        expected_type = {
            MOTION_BROWNIAN: BrownianParams,
            MOTION_DIRECTED: DirectedParams,
            MOTION_CONFINED: ConfinedParams,
        }.get(self.motion_type)
        if expected_type is None:
            raise SimulationConfigError(
                f"Unsupported switching state motion_type {self.motion_type!r}. "
                "Supported state motion types: 'brownian', 'directed', 'confined'."
            )
        if not isinstance(self.params, expected_type):
            raise SimulationConfigError(
                f"State {self.name!r} with motion_type={self.motion_type!r} requires "
                f"{expected_type.__name__}, got {type(self.params).__name__}."
            )


def transition_matrix_from_rates(
    transition_rates: Sequence[Sequence[float]] | np.ndarray,
    dt: float,
) -> tuple[tuple[float, ...], ...]:
    """Convert a continuous-time transition rate matrix to step probabilities.

    Off-diagonal entries ``rate[i, j] >= 0`` denote the transition rate from
    state ``i`` to state ``j`` (in inverse time units). Diagonal entries are
    ignored/recomputed as ``-sum_{j != i} rate[i, j]`` so the generator rows sum
    to zero, and ``P(dt) = expm(Q * dt)`` is returned.
    """
    dt_val = _validate_finite_float(dt, "dt", strictly_greater_than=0.0)
    rates = np.asarray(transition_rates, dtype=np.float64)
    if rates.ndim != 2 or rates.shape[0] != rates.shape[1] or rates.shape[0] < 2:
        raise SimulationConfigError(
            "transition_rates must be a square 2D matrix of size at least 2x2."
        )
    if not np.all(np.isfinite(rates)):
        raise SimulationConfigError("transition_rates must contain only finite values.")

    n_states = rates.shape[0]
    generator = rates.copy()
    np.fill_diagonal(generator, 0.0)
    if np.any(generator < 0.0):
        raise SimulationConfigError(
            "Off-diagonal transition rates must be non-negative."
        )
    row_sums = generator.sum(axis=1)
    np.fill_diagonal(generator, -row_sums)

    prob_matrix = expm(generator * dt_val)
    # Clip minor floating-point roundoff and re-normalize rows.
    prob_matrix = np.clip(prob_matrix, 0.0, 1.0)
    prob_matrix /= prob_matrix.sum(axis=1, keepdims=True)
    return tuple(tuple(float(val) for val in row) for row in prob_matrix)


@dataclass(frozen=True)
class SwitchingParams:
    """Parameters for a discrete-time Markov state-switching trajectory."""

    states: tuple[SwitchingStateSpec, ...]
    transition_matrix: tuple[tuple[float, ...], ...]
    initial_probabilities: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        states_tuple = tuple(self.states)
        if len(states_tuple) < 2:
            raise SimulationConfigError(
                "SwitchingParams requires at least 2 motion states."
            )
        names = [state.name for state in states_tuple]
        if len(set(names)) != len(names):
            raise SimulationConfigError(
                f"Switching state names must be unique; got {names}."
            )

        matrix = np.asarray(self.transition_matrix, dtype=np.float64)
        n_states = len(states_tuple)
        if matrix.shape != (n_states, n_states):
            raise SimulationConfigError(
                f"transition_matrix must have shape ({n_states}, {n_states}), "
                f"got {matrix.shape}."
            )
        if not np.all(np.isfinite(matrix)):
            raise SimulationConfigError(
                "transition_matrix must contain only finite probabilities."
            )
        if np.any(matrix < 0.0) or np.any(matrix > 1.0):
            raise SimulationConfigError(
                "transition_matrix entries must lie in [0.0, 1.0]."
            )
        row_sums = matrix.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-7):
            raise SimulationConfigError(
                f"Each row of transition_matrix must sum to 1.0; got {row_sums.tolist()}."
            )
        normalized_matrix = tuple(
            tuple(float(v) for v in row) for row in (matrix / row_sums[:, None])
        )

        norm_init: tuple[float, ...] | None = None
        if self.initial_probabilities is not None:
            init_arr = np.asarray(self.initial_probabilities, dtype=np.float64)
            if init_arr.shape != (n_states,):
                raise SimulationConfigError(
                    f"initial_probabilities must have length {n_states}, "
                    f"got {init_arr.shape}."
                )
            if not np.all(np.isfinite(init_arr)) or np.any(init_arr < 0.0):
                raise SimulationConfigError(
                    "initial_probabilities must be finite and non-negative."
                )
            total = float(init_arr.sum())
            if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-7):
                raise SimulationConfigError(
                    f"initial_probabilities must sum to 1.0, got {total}."
                )
            norm_init = tuple(float(v / total) for v in init_arr)

        object.__setattr__(self, "states", states_tuple)
        object.__setattr__(self, "transition_matrix", normalized_matrix)
        object.__setattr__(self, "initial_probabilities", norm_init)


ModelParams = (
    BrownianParams
    | DirectedParams
    | ConfinedParams
    | CTRWSubdiffusionParams
    | SwitchingParams
)


@dataclass(frozen=True)
class SimulationConfig:
    """Validated configuration for generating one or more synthetic trajectories."""

    motion_model: MotionModelName
    params: ModelParams
    num_observations: int
    dt: float
    num_trajectories: int = 1
    initial_position: tuple[float, float] = (0.0, 0.0)
    initial_positions: tuple[tuple[float, float], ...] | None = None
    localization_noise_std: float = 0.0
    seed: int | None = None
    coordinate_units: str | None = None
    time_units: str | None = None
    start_track_id: int = 1
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.motion_model not in SUPPORTED_MOTION_MODELS:
            raise SimulationConfigError(
                f"Unknown motion_model {self.motion_model!r}. "
                f"Supported models: {', '.join(SUPPORTED_MOTION_MODELS)}."
            )

        expected_param_cls = {
            MOTION_BROWNIAN: BrownianParams,
            MOTION_DIRECTED: DirectedParams,
            MOTION_CONFINED: ConfinedParams,
            MOTION_SUBDIFFUSION_CTRW: CTRWSubdiffusionParams,
            MOTION_SWITCHING: SwitchingParams,
        }[self.motion_model]
        if not isinstance(self.params, expected_param_cls):
            raise SimulationConfigError(
                f"motion_model={self.motion_model!r} requires "
                f"{expected_param_cls.__name__}, got {type(self.params).__name__}."
            )

        n_obs = _validate_positive_int(self.num_observations, "num_observations")
        n_traj = _validate_positive_int(self.num_trajectories, "num_trajectories")
        dt_val = _validate_finite_float(self.dt, "dt", strictly_greater_than=0.0)
        noise_std = _validate_finite_float(
            self.localization_noise_std, "localization_noise_std", min_value=0.0
        )
        init_pos = _validate_point_2d(self.initial_position, "initial_position")

        resolved_init_positions: tuple[tuple[float, float], ...] | None = None
        if self.initial_positions is not None:
            if len(self.initial_positions) != n_traj:
                raise SimulationConfigError(
                    f"initial_positions length ({len(self.initial_positions)}) "
                    f"must match num_trajectories ({n_traj})."
                )
            resolved_init_positions = tuple(
                _validate_point_2d(pt, f"initial_positions[{idx}]")
                for idx, pt in enumerate(self.initial_positions)
            )

        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(
                self.seed, (int, np.integer)
            ):
                raise SimulationConfigError(
                    f"Parameter 'seed' must be an integer or None, got {type(self.seed).__name__}."
                )
            if int(self.seed) < 0:
                raise SimulationConfigError(
                    f"Parameter 'seed' must be non-negative, got {self.seed}."
                )
            object.__setattr__(self, "seed", int(self.seed))

        if isinstance(self.start_track_id, bool) or not isinstance(
            self.start_track_id, (int, np.integer)
        ):
            raise SimulationConfigError(
                "Parameter 'start_track_id' must be an integer."
            )

        object.__setattr__(self, "num_observations", n_obs)
        object.__setattr__(self, "num_trajectories", n_traj)
        object.__setattr__(self, "dt", dt_val)
        object.__setattr__(self, "localization_noise_std", noise_std)
        object.__setattr__(self, "initial_position", init_pos)
        object.__setattr__(self, "initial_positions", resolved_init_positions)
        object.__setattr__(self, "start_track_id", int(self.start_track_id))

    def get_initial_position(self, trajectory_index: int) -> tuple[float, float]:
        """Return the initial (x, y) position for the given trajectory index."""
        if self.initial_positions is not None:
            return self.initial_positions[trajectory_index]
        return self.initial_position
