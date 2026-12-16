"""Read-only replay verification of a stored synthetic SPT benchmark.

Each track recorded in ``ground_truth.json`` is regenerated *independently* with
the public simulator API (:func:`simulate_trajectory`) from its own recorded
seed and parameters, and the result is compared, in memory, with the stored
observations in ``trajectories.csv`` and with the stored ground-truth record.
Nothing is written to disk.

What replay agreement does and does not establish
-------------------------------------------------
Agreement shows that the stored synthetic data are *consistent with the current
simulator implementation* given the recorded per-track seeds and parameters. It
does not establish physical validity of the motion models, biological validity,
or any property of downstream methods. It also does not recover the original
generation procedure: the master-seed-to-track-seed derivation and the
parameter sampling distributions are not recorded and are not inferred here.

Comparison outcomes (per track)
-------------------------------
``bit_exact``         every discrete check matches and every stored coordinate
                      has the identical IEEE-754 bit pattern.
``within_tolerance``  every discrete check matches and the maximum absolute
                      coordinate error is ``<= atol`` (in the recorded
                      coordinate units), but at least one coordinate differs
                      bitwise. This is *consistent with* floating-point
                      variation; it does not prove it, and it is never reported
                      as bit-exact.
``mismatch``          any discrete check differs (row count, frame numbers,
                      timestamps, ground-truth metadata, state labels, realized
                      details) or the coordinate error exceeds ``atol``.
``error``             the record is malformed or incomplete, has no stored
                      observations, or the simulator rejected it.

ULP distances are reported for diagnosis only and are never a pass criterion.

Explicit replay assumptions
---------------------------
For switching tracks two inputs are not recorded in ``ground_truth.json``; they
are reported as assumptions in every applicable result, never as facts:

* the initial-state probabilities, replayed as an explicit uniform
  distribution ``1/n_states`` (the current simulator's default);
* the state index order, taken from the key order of ``state_definitions``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from src.simulation.config import (
    MOTION_BROWNIAN,
    MOTION_CONFINED,
    MOTION_DIRECTED,
    MOTION_SUBDIFFUSION_CTRW,
    MOTION_SWITCHING,
    SUPPORTED_MOTION_MODELS,
    BrownianParams,
    ConfinedParams,
    CTRWSubdiffusionParams,
    DirectedParams,
    SimulationConfig,
    SimulationConfigError,
    SwitchingParams,
    SwitchingStateSpec,
)
from src.simulation.simulator import simulate_trajectory

DEFAULT_ATOL: float = 1e-12
"""Default absolute coordinate tolerance, in the dataset's recorded coordinate units."""

TRAJECTORY_CSV_COLUMNS: tuple[str, ...] = ("track_id", "frame", "x", "y", "time")
STATUSES: tuple[str, ...] = ("bit_exact", "within_tolerance", "mismatch", "error")

# Exact key set of one ground-truth record (TrackGroundTruth.to_json_dict()).
GROUND_TRUTH_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "track_id", "motion_model", "num_observations", "dt", "seed",
        "initial_position", "localization_noise_std", "coordinate_units",
        "time_units", "diffusion_coefficient", "velocity", "direction_angle",
        "confinement_strength", "confinement_center",
        "characteristic_confinement_scale", "waiting_time_exponent",
        "min_waiting_time", "jump_scale", "subdiffusion_mechanism",
        "state_definitions", "transition_matrix", "state_labels",
        "realized_details",
    }
)
_MODEL_FIELDS: tuple[str, ...] = (
    "diffusion_coefficient", "velocity", "direction_angle", "confinement_strength",
    "confinement_center", "characteristic_confinement_scale", "waiting_time_exponent",
    "min_waiting_time", "jump_scale", "subdiffusion_mechanism", "state_definitions",
    "transition_matrix", "state_labels",
)
# Fields that may be non-null for each class (replay inputs plus derived outputs).
_ALLOWED_NON_NULL: dict[str, frozenset[str]] = {
    MOTION_BROWNIAN: frozenset({"diffusion_coefficient"}),
    MOTION_DIRECTED: frozenset({"diffusion_coefficient", "velocity", "direction_angle"}),
    MOTION_CONFINED: frozenset(
        {"diffusion_coefficient", "confinement_strength", "confinement_center",
         "characteristic_confinement_scale"}
    ),
    MOTION_SUBDIFFUSION_CTRW: frozenset(
        {"waiting_time_exponent", "min_waiting_time", "jump_scale", "subdiffusion_mechanism"}
    ),
    MOTION_SWITCHING: frozenset({"state_definitions", "transition_matrix", "state_labels"}),
}
# Replay inputs per switching-state motion type (derived keys allowed alongside).
_STATE_INPUTS: dict[str, tuple[str, ...]] = {
    MOTION_BROWNIAN: ("diffusion_coefficient",),
    MOTION_DIRECTED: ("diffusion_coefficient", "velocity", "direction_angle"),
    MOTION_CONFINED: ("diffusion_coefficient", "confinement_strength", "confinement_center"),
}
_STATE_DERIVED: dict[str, tuple[str, ...]] = {
    MOTION_BROWNIAN: (),
    MOTION_DIRECTED: (),
    MOTION_CONFINED: ("characteristic_confinement_scale",),
}
# Ground-truth fields describing the realized (discrete) outcome of the simulation.
_DISCRETE_FIELDS: frozenset[str] = frozenset({"state_labels", "realized_details"})

ASSUMPTION_SWITCHING_INITIAL = (
    "switching initial-state probabilities are not recorded in ground_truth.json; "
    "replayed with an explicitly ASSUMED uniform distribution 1/n_states "
    "(the current simulator default)"
)
ASSUMPTION_SWITCHING_ORDER = (
    "switching state index order is ASSUMED to follow the key order of "
    "state_definitions in ground_truth.json"
)


class ReplayInputError(ValueError):
    """Raised when ground truth or stored observations are malformed or incomplete."""


# ---------------------------------------------------------------------------
# Strict input parsing
# ---------------------------------------------------------------------------


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ReplayInputError(f"Duplicate JSON object key {key!r} in ground truth.")
        obj[key] = value
    return obj


def load_ground_truth_records(path: str | Path) -> list[dict[str, Any]]:
    """Strictly load ``ground_truth.json``: duplicate keys/track IDs and count errors fail."""
    gt_path = Path(path)
    try:
        text = gt_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReplayInputError(f"Ground-truth file not found: {gt_path}.") from None
    except UnicodeDecodeError as exc:
        raise ReplayInputError(f"Ground-truth file is not valid UTF-8: {exc}.") from None
    try:
        payload = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ReplayInputError(f"Ground-truth file is not valid JSON: {exc}.") from None
    if not isinstance(payload, dict) or set(payload) != {"num_tracks", "tracks"}:
        raise ReplayInputError("Ground truth must be an object with exactly 'num_tracks' and 'tracks'.")
    tracks = payload["tracks"]
    if not isinstance(tracks, list) or not tracks:
        raise ReplayInputError("Ground truth 'tracks' must be a non-empty list.")
    if not _is_int(payload["num_tracks"]) or payload["num_tracks"] != len(tracks):
        raise ReplayInputError(
            f"Ground truth 'num_tracks' ({payload['num_tracks']!r}) does not equal "
            f"the number of track records ({len(tracks)})."
        )
    seen: set[Any] = set()
    for idx, record in enumerate(tracks):
        if not isinstance(record, dict) or "track_id" not in record:
            raise ReplayInputError(f"Ground-truth record #{idx} is not an object with 'track_id'.")
        tid = record["track_id"]
        if not _is_int(tid):
            raise ReplayInputError(f"Ground-truth record #{idx} has non-integer track_id {tid!r}.")
        if tid in seen:
            raise ReplayInputError(f"Duplicate track_id {tid} in ground truth.")
        seen.add(tid)
    return tracks


@dataclass(frozen=True)
class StoredTrack:
    """Stored observations of one track, parsed with ``csv`` and ``float()``."""

    frames: tuple[int, ...]
    x: np.ndarray
    y: np.ndarray
    times: tuple[float, ...]


def load_stored_observations(path: str | Path) -> dict[int, StoredTrack]:
    """Parse ``trajectories.csv`` exactly (``csv`` + ``int()``/``float()``).

    ``float()`` on the stored decimal text returns the nearest double, which for
    round-trip (``repr``) output is the original stored value. Non-finite
    values, malformed numbers and wrong headers raise ``ReplayInputError``.
    """
    rows: dict[int, dict[str, list]] = {}
    csv_path = Path(path)
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None or tuple(header) != TRAJECTORY_CSV_COLUMNS:
                raise ReplayInputError(
                    f"{csv_path.name}: header {header!r} != expected {list(TRAJECTORY_CSV_COLUMNS)}."
                )
            for line_no, row in enumerate(reader, start=2):
                if len(row) != len(TRAJECTORY_CSV_COLUMNS):
                    raise ReplayInputError(f"{csv_path.name} line {line_no}: expected 5 fields.")
                try:
                    tid, frame = int(row[0]), int(row[1])
                    x, y, t = float(row[2]), float(row[3]), float(row[4])
                except ValueError as exc:
                    raise ReplayInputError(f"{csv_path.name} line {line_no}: {exc}.") from None
                if not all(math.isfinite(v) for v in (x, y, t)):
                    raise ReplayInputError(f"{csv_path.name} line {line_no}: non-finite value.")
                bucket = rows.setdefault(tid, {"frame": [], "x": [], "y": [], "time": []})
                bucket["frame"].append(frame)
                bucket["x"].append(x)
                bucket["y"].append(y)
                bucket["time"].append(t)
    except FileNotFoundError:
        raise ReplayInputError(f"Observation file not found: {csv_path}.") from None
    except UnicodeDecodeError as exc:
        raise ReplayInputError(f"{csv_path.name} is not valid UTF-8: {exc}.") from None
    return {
        tid: StoredTrack(
            frames=tuple(b["frame"]),
            x=np.asarray(b["x"], dtype=np.float64),
            y=np.asarray(b["y"], dtype=np.float64),
            times=tuple(b["time"]),
        )
        for tid, b in rows.items()
    }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_number(container: Mapping[str, Any], key: str, where: str) -> float:
    if key not in container or container[key] is None:
        raise ReplayInputError(f"{where}: required parameter {key!r} is missing or null.")
    value = container[key]
    if not _is_number(value):
        raise ReplayInputError(f"{where}: parameter {key!r} must be a finite number, got {value!r}.")
    return float(value)


def _require_point(container: Mapping[str, Any], key: str, where: str) -> tuple[float, float]:
    value = container.get(key)
    if not isinstance(value, list) or len(value) != 2 or not all(_is_number(v) for v in value):
        raise ReplayInputError(f"{where}: {key!r} must be a list of two finite numbers, got {value!r}.")
    return (float(value[0]), float(value[1]))


@dataclass(frozen=True)
class ReplayInput:
    """A validated replay configuration plus the assumptions it relies on."""

    config: SimulationConfig
    assumptions: tuple[str, ...] = ()


def config_from_ground_truth(record: Mapping[str, Any]) -> ReplayInput:
    """Build a replay ``SimulationConfig`` from one ground-truth record, strictly.

    Every replay input must be present with the correct type; nothing falls back
    to a simulator default (e.g. ``direction_angle`` or ``confinement_center``),
    except the switching initial-state distribution, which is not recorded and
    is returned as an explicit assumption.
    """
    if not isinstance(record, Mapping):
        raise ReplayInputError("Ground-truth record must be an object.")
    tid = record.get("track_id")
    where = f"track {tid!r}"
    keys = set(record)
    missing, extra = GROUND_TRUTH_RECORD_KEYS - keys, keys - GROUND_TRUTH_RECORD_KEYS
    if missing or extra:
        raise ReplayInputError(
            f"{where}: ground-truth keys differ from the v1 schema "
            f"(missing {sorted(missing)}, unexpected {sorted(extra)})."
        )
    if not _is_int(tid):
        raise ReplayInputError(f"{where}: track_id must be an integer.")
    model = record["motion_model"]
    if model not in SUPPORTED_MOTION_MODELS:
        raise ReplayInputError(f"{where}: unsupported motion_model {model!r}.")
    seed = record["seed"]
    if not _is_int(seed) or seed < 0:
        raise ReplayInputError(f"{where}: seed must be a non-negative integer, got {seed!r}.")
    n_obs = record["num_observations"]
    if not _is_int(n_obs) or n_obs < 1:
        raise ReplayInputError(f"{where}: num_observations must be a positive integer, got {n_obs!r}.")
    dt = _require_number(record, "dt", where)
    noise = _require_number(record, "localization_noise_std", where)
    initial = _require_point(record, "initial_position", where)
    for key in ("coordinate_units", "time_units"):
        if not isinstance(record[key], str) or not record[key]:
            raise ReplayInputError(f"{where}: {key!r} must be a non-empty string (units are never inferred).")
    unexpected = sorted(
        k for k in _MODEL_FIELDS if record[k] is not None and k not in _ALLOWED_NON_NULL[model]
    )
    if unexpected:
        raise ReplayInputError(f"{where}: fields {unexpected} must be null for motion_model {model!r}.")
    if not isinstance(record["realized_details"], dict):
        raise ReplayInputError(f"{where}: 'realized_details' must be an object.")

    assumptions: tuple[str, ...] = ()
    try:
        if model == MOTION_BROWNIAN:
            params: Any = BrownianParams(_require_number(record, "diffusion_coefficient", where))
        elif model == MOTION_DIRECTED:
            params = DirectedParams(
                _require_number(record, "diffusion_coefficient", where),
                _require_number(record, "velocity", where),
                _require_number(record, "direction_angle", where),
            )
        elif model == MOTION_CONFINED:
            params = ConfinedParams(
                _require_number(record, "diffusion_coefficient", where),
                _require_number(record, "confinement_strength", where),
                _require_point(record, "confinement_center", where),
            )
        elif model == MOTION_SUBDIFFUSION_CTRW:
            params = CTRWSubdiffusionParams(
                _require_number(record, "waiting_time_exponent", where),
                _require_number(record, "min_waiting_time", where),
                _require_number(record, "jump_scale", where),
            )
        else:
            params = _switching_params(record, where)
            assumptions = (ASSUMPTION_SWITCHING_INITIAL, ASSUMPTION_SWITCHING_ORDER)

        config = SimulationConfig(
            motion_model=model,
            params=params,
            num_observations=n_obs,
            dt=dt,
            num_trajectories=1,
            initial_position=initial,
            localization_noise_std=noise,
            seed=seed,
            coordinate_units=record["coordinate_units"],
            time_units=record["time_units"],
            start_track_id=tid,
        )
    except SimulationConfigError as exc:
        raise ReplayInputError(f"{where}: simulator rejected the recorded parameters: {exc}") from None
    return ReplayInput(config=config, assumptions=assumptions)


def _switching_params(record: Mapping[str, Any], where: str) -> SwitchingParams:
    definitions = record["state_definitions"]
    if not isinstance(definitions, dict) or len(definitions) < 2:
        raise ReplayInputError(f"{where}: 'state_definitions' must be an object with >= 2 states.")
    states: list[SwitchingStateSpec] = []
    for name, spec in definitions.items():
        swhere = f"{where} state {name!r}"
        if not isinstance(spec, dict):
            raise ReplayInputError(f"{swhere}: definition must be an object.")
        mtype = spec.get("motion_type")
        if mtype not in _STATE_INPUTS:
            raise ReplayInputError(f"{swhere}: unsupported motion_type {mtype!r}.")
        allowed = {"motion_type", *_STATE_INPUTS[mtype], *_STATE_DERIVED[mtype]}
        if set(spec) != allowed:
            raise ReplayInputError(
                f"{swhere}: keys {sorted(spec)} differ from the expected {sorted(allowed)}."
            )
        if mtype == MOTION_BROWNIAN:
            sp: Any = BrownianParams(_require_number(spec, "diffusion_coefficient", swhere))
        elif mtype == MOTION_DIRECTED:
            sp = DirectedParams(
                _require_number(spec, "diffusion_coefficient", swhere),
                _require_number(spec, "velocity", swhere),
                _require_number(spec, "direction_angle", swhere),
            )
        else:
            sp = ConfinedParams(
                _require_number(spec, "diffusion_coefficient", swhere),
                _require_number(spec, "confinement_strength", swhere),
                _require_point(spec, "confinement_center", swhere),
            )
        states.append(SwitchingStateSpec(name, mtype, sp))
    matrix = record["transition_matrix"]
    if (
        not isinstance(matrix, list)
        or not matrix
        or not all(isinstance(row, list) and all(_is_number(v) for v in row) for row in matrix)
    ):
        raise ReplayInputError(f"{where}: 'transition_matrix' must be a list of lists of finite numbers.")
    n_states = len(states)
    uniform = tuple(1.0 / n_states for _ in range(n_states))  # explicit replay ASSUMPTION
    try:
        return SwitchingParams(tuple(states), tuple(tuple(row) for row in matrix), uniform)
    except (SimulationConfigError, ValueError, TypeError) as exc:
        raise ReplayInputError(f"{where}: simulator rejected switching parameters: {exc}") from None


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number of representable doubles between ``a`` and ``b`` (diagnostic only).

    ``+0.0`` and ``-0.0`` are 0 ULP apart. Python integers avoid overflow for
    operands of opposite sign. Inputs must be finite.
    """
    ia = np.asarray(a, dtype=np.float64).view(np.int64).astype(object)
    ib = np.asarray(b, dtype=np.float64).view(np.int64).astype(object)
    lo = -(2**63)
    ia = np.array([lo - v if v < 0 else v for v in ia.ravel()], dtype=object)
    ib = np.array([lo - v if v < 0 else v for v in ib.ravel()], dtype=object)
    return np.array([abs(int(p) - int(q)) for p, q in zip(ia, ib)], dtype=object)


def _bit_identical(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(a, np.float64).view(np.int64) == np.asarray(b, np.float64).view(np.int64)


@dataclass(frozen=True)
class TrackReplayResult:
    track_id: int | Any
    motion_model: str | None
    status: str
    reasons: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    num_observations: int | None = None
    num_coordinate_values: int = 0
    num_bit_different_values: int = 0
    max_abs_error: float | None = None
    max_ulp: int | None = None
    localization_noise_std: float | None = None

    @property
    def error_over_noise_std(self) -> float | None:
        if self.max_abs_error is None or not self.localization_noise_std:
            return None
        return self.max_abs_error / self.localization_noise_std


def replay_track(
    record: Mapping[str, Any], stored: StoredTrack | None, *, atol: float = DEFAULT_ATOL
) -> TrackReplayResult:
    """Replay one recorded track and classify its agreement with the stored data."""
    tid = record.get("track_id") if isinstance(record, Mapping) else None
    model = record.get("motion_model") if isinstance(record, Mapping) else None
    try:
        replay_input = config_from_ground_truth(record)
    except ReplayInputError as exc:
        return TrackReplayResult(tid, model if isinstance(model, str) else None, "error", (str(exc),))
    cfg = replay_input.config
    base = dict(
        track_id=tid,
        motion_model=model,
        assumptions=replay_input.assumptions,
        num_observations=cfg.num_observations,
        localization_noise_std=cfg.localization_noise_std,
    )
    if stored is None:
        return TrackReplayResult(status="error", reasons=("no stored observations for this track_id",), **base)
    try:
        result = simulate_trajectory(cfg, track_id=tid)
    except Exception as exc:  # report, never hide, simulator failures
        return TrackReplayResult(status="error", reasons=(f"simulator raised {type(exc).__name__}: {exc}",), **base)

    observed = result.observed_trajectories
    ground_truth = result.ground_truth[0]
    reasons: list[str] = []

    rebuilt = json.loads(json.dumps(ground_truth.to_json_dict()))
    differing = sorted(k for k in GROUND_TRUTH_RECORD_KEYS if rebuilt.get(k) != record.get(k))
    discrete = [k for k in differing if k in _DISCRETE_FIELDS]
    metadata = [k for k in differing if k not in _DISCRETE_FIELDS]
    if discrete:
        reasons.append(f"discrete realization differs: {discrete}")
    if metadata:
        reasons.append(f"ground-truth metadata differs: {metadata}")
    if (
        model == MOTION_SWITCHING
        and [list(row) for row in cfg.params.transition_matrix] != record["transition_matrix"]
    ):
        reasons.append(
            "recorded transition_matrix is altered by SwitchingParams row re-normalization "
            "(its rows do not sum to exactly 1.0 in floating point), so the replay could not "
            "use the recorded matrix exactly"
        )

    n_stored = len(stored.frames)
    if n_stored != cfg.num_observations:
        reasons.append(f"stored row count {n_stored} != num_observations {cfg.num_observations}")
        return TrackReplayResult(status="mismatch", reasons=tuple(reasons), **base)

    if [int(v) for v in observed["frame"].tolist()] != list(stored.frames):
        reasons.append("frame numbers differ")
    if [float(v) for v in observed["time"].tolist()] != list(stored.times):
        reasons.append("timestamps differ (exact comparison)")

    rx = observed["x"].to_numpy(dtype=np.float64)
    ry = observed["y"].to_numpy(dtype=np.float64)
    replayed = np.concatenate([rx, ry])
    stored_xy = np.concatenate([stored.x, stored.y])
    same_bits = _bit_identical(replayed, stored_xy)
    max_err = float(np.max(np.abs(replayed - stored_xy)))
    max_ulp = int(max(ulp_distance(replayed, stored_xy)))
    n_diff = int(np.count_nonzero(~same_bits))
    if max_err > atol:
        reasons.append(f"max absolute coordinate error {max_err:.3e} exceeds atol {atol:.1e}")

    if reasons:
        status = "mismatch"
    elif n_diff == 0:
        status = "bit_exact"
    else:
        status = "within_tolerance"
    return TrackReplayResult(
        status=status,
        reasons=tuple(reasons),
        num_coordinate_values=int(replayed.size),
        num_bit_different_values=n_diff,
        max_abs_error=max_err,
        max_ulp=max_ulp,
        **base,
    )


# ---------------------------------------------------------------------------
# Dataset-level replay and environment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayReport:
    dataset_dir: str
    atol: float
    coordinate_units: tuple[str, ...]
    tracks: tuple[TrackReplayResult, ...]
    observation_only_track_ids: tuple[int, ...] = ()
    environment: Mapping[str, Any] = field(default_factory=dict)

    def count(self, status: str, motion_model: str | None = None) -> int:
        return sum(
            1 for t in self.tracks
            if t.status == status and (motion_model is None or t.motion_model == motion_model)
        )

    @property
    def assumptions(self) -> dict[str, int]:
        """Each assumption mapped to the number of tracks that rely on it."""
        out: dict[str, int] = {}
        for track in self.tracks:
            for assumption in track.assumptions:
                out[assumption] = out.get(assumption, 0) + 1
        return out

    @property
    def all_bit_exact(self) -> bool:
        return bool(self.tracks) and not self.observation_only_track_ids and all(
            t.status == "bit_exact" for t in self.tracks
        )

    def summary(self, motion_model: str | None = None) -> dict[str, Any]:
        """Counts and error statistics (over per-track maximum absolute errors)."""
        group = [t for t in self.tracks if motion_model is None or t.motion_model == motion_model]
        errs = np.asarray([t.max_abs_error for t in group if t.max_abs_error is not None], dtype=np.float64)
        ratios = [t.error_over_noise_std for t in group if t.error_over_noise_std is not None]
        ulps = [t.max_ulp for t in group if t.max_ulp is not None]
        return {
            "n": len(group),
            **{status: sum(t.status == status for t in group) for status in STATUSES},
            "max_abs_error": float(errs.max()) if errs.size else None,
            "median_abs_error": float(np.median(errs)) if errs.size else None,
            "p95_abs_error": float(np.percentile(errs, 95)) if errs.size else None,
            "max_ulp": max(ulps) if ulps else None,
            "max_error_over_noise_std": max(ratios) if ratios else None,
        }


def _git(args: Sequence[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=cwd, capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def replay_environment(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Describe the *current* replay environment (read-only).

    Simulator source hashes are SHA-256 over LF-normalized bytes, equal to the
    SHA-256 of the Git blob for text files. Git is queried with
    ``--no-optional-locks`` so the index is not refreshed. The original
    generation environment is not recorded in the dataset and is not inferred.
    """
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    sim_dir = root / "src" / "simulation"
    hashes = {}
    for path in sorted(sim_dir.glob("*.py")):
        hashes[path.name] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    status = _git(["status", "--porcelain", "--", "src/simulation"], root)
    commit = _git(["rev-parse", "HEAD"], root)
    try:
        import pandas
        pandas_version = pandas.__version__
    except ImportError:  # pragma: no cover
        pandas_version = None
    return {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "pandas": pandas_version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_commit": commit,
        "simulator_working_tree": (
            "unknown (git unavailable)" if status is None
            else "clean" if status == "" else "modified: " + "; ".join(status.splitlines())
        ),
        "simulator_source_sha256_lf": hashes,
        "generation_environment": "not recorded in the dataset; unknown",
    }


def replay_dataset(
    dataset_dir: str | Path,
    *,
    atol: float = DEFAULT_ATOL,
    repo_root: str | Path | None = None,
) -> ReplayReport:
    """Replay every recorded track of ``dataset_dir`` independently (read-only).

    Raises ``ReplayInputError`` for structural problems (missing/unparseable
    files, duplicate track IDs, bad CSV header, invalid ``atol``). Per-track
    problems are reported as ``error`` or ``mismatch`` results. Track IDs that
    appear only in the observations are reported in
    ``observation_only_track_ids``.
    """
    if isinstance(atol, bool) or not isinstance(atol, (int, float)) or not math.isfinite(atol) or atol < 0:
        raise ReplayInputError(f"atol must be a finite non-negative number, got {atol!r}.")
    root = Path(dataset_dir)
    records = load_ground_truth_records(root / "ground_truth.json")
    stored = load_stored_observations(root / "trajectories.csv")
    results = tuple(
        replay_track(record, stored.get(record["track_id"]), atol=float(atol)) for record in records
    )
    recorded_ids = {record["track_id"] for record in records}
    units = tuple(sorted({r.get("coordinate_units") for r in records if isinstance(r.get("coordinate_units"), str)}))
    return ReplayReport(
        dataset_dir=str(root),
        atol=float(atol),
        coordinate_units=units,
        tracks=results,
        observation_only_track_ids=tuple(sorted(set(stored) - recorded_ids)),
        environment=replay_environment(repo_root),
    )
