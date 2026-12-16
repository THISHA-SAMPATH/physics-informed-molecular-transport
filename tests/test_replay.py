"""Tests for read-only replay verification (src/simulation/replay.py).

All fixtures are small datasets generated into temporary directories. The v1
integration test reads the frozen benchmark and asserts it is left unchanged;
it does not hard-code the platform-dependent bit-exact count.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import dataclasses
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.provenance import PROVENANCE_FILENAME, PROVENANCE_SCHEMA_VERSION, hash_dataset_files
from src.simulation import (
    BrownianParams,
    ConfinedParams,
    CTRWSubdiffusionParams,
    DirectedParams,
    SimulationConfig,
    SwitchingParams,
    SwitchingStateSpec,
    simulate_mixed_dataset,
)
from src.simulation.replay import (
    ASSUMPTION_SWITCHING_INITIAL,
    ASSUMPTION_SWITCHING_ORDER,
    DEFAULT_ATOL,
    ReplayInputError,
    config_from_ground_truth,
    load_ground_truth_records,
    load_stored_observations,
    replay_dataset,
    replay_environment,
    replay_track,
    ulp_distance,
)

SCRIPT_PATH = REPO_ROOT / "scripts" / "randomized_benchmark.py"
V1_DIR = REPO_ROOT / "data" / "synthetic" / "randomized_reconstruction_20261216"


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("randomized_benchmark_cli_replay", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _snapshot(directory: Path) -> dict[str, tuple[str, int]]:
    return {
        p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(directory.iterdir())
    }


def _configs() -> list[SimulationConfig]:
    common = dict(dt=0.05, coordinate_units="um", time_units="s", num_trajectories=1)
    two_state = SwitchingParams(
        (
            SwitchingStateSpec("diffusive", "brownian", BrownianParams(0.3)),
            SwitchingStateSpec("directed", "directed", DirectedParams(0.05, 0.6, 1.2)),
        ),
        ((0.8, 0.2), (0.3, 0.7)),
        None,  # simulator default; replay must reproduce it with its explicit uniform assumption
    )
    three_state = SwitchingParams(
        (
            SwitchingStateSpec("free", "brownian", BrownianParams(0.2)),
            SwitchingStateSpec("transport", "directed", DirectedParams(0.02, 0.9, -0.4)),
            SwitchingStateSpec("trapped", "confined", ConfinedParams(0.1, 4.0, (0.05, -0.1))),
        ),
        # Rows sum to exactly 1.0 in binary floating point, so the simulator's row
        # re-normalization is idempotent (see test_non_idempotent_renormalization_reported).
        ((0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.125, 0.125, 0.75)),
        None,
    )
    return [
        SimulationConfig("brownian", BrownianParams(0.3), 20, localization_noise_std=0.02, seed=11, **common),
        SimulationConfig("directed", DirectedParams(0.05, 0.8, 1.1), 20, localization_noise_std=0.02, seed=12, **common),
        SimulationConfig("confined", ConfinedParams(0.2, 3.0, (0.1, -0.2)), 20, localization_noise_std=0.015, seed=13, **common),
        SimulationConfig("subdiffusion_ctrw", CTRWSubdiffusionParams(0.6, 0.05, 0.08), 25, localization_noise_std=0.01, seed=14, **common),
        SimulationConfig("switching", two_state, 30, localization_noise_std=0.02, seed=15, **common),
        SimulationConfig("switching", three_state, 30, localization_noise_std=0.02, seed=16, **common),
        SimulationConfig("brownian", BrownianParams(0.1), 10, localization_noise_std=0.0, seed=17, **common),
    ]


NOISELESS_TRACK_ID = 7  # last config above: first stored coordinate is exactly 0.0


def _write_provenance(ds: Path) -> None:
    files = hash_dataset_files(ds)
    for entry in files.values():
        entry.pop("sha256_raw_local")
        entry.pop("raw_bytes_local")
    record = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "dataset_id": "replay_fixture",
        "dataset_version": "v1",
        "files": files,
    }
    (ds / PROVENANCE_FILENAME).write_text(json.dumps(record, indent=2), encoding="utf-8")


def _make_dataset(root: Path) -> Path:
    ds = root / "dataset"
    simulate_mixed_dataset(_configs(), start_track_id=1).export(ds)
    (ds / "manifest.json").write_text(json.dumps({"experiment": "replay_fixture"}), encoding="utf-8")
    _write_provenance(ds)
    return ds


def _rewrite_csv(ds: Path, mutate) -> None:
    """Rewrite trajectories.csv after applying ``mutate(rows)``; floats written with repr."""
    path = ds / "trajectories.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    mutate(body)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(body)


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ds = _make_dataset(self.root)
        self.records = {r["track_id"]: r for r in load_ground_truth_records(self.ds / "ground_truth.json")}
        self.stored = load_stored_observations(self.ds / "trajectories.csv")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _replay(self, tid: int, *, record=None, stored=None, atol: float = DEFAULT_ATOL):
        return replay_track(
            record if record is not None else self.records[tid],
            stored if stored is not None else self.stored[tid],
            atol=atol,
        )


class TestRoundTrip(_Base):
    def test_all_classes_replay_bit_exact(self) -> None:
        before = _snapshot(self.ds)
        report = replay_dataset(self.ds)
        self.assertEqual(before, _snapshot(self.ds))
        self.assertEqual(len(report.tracks), 7)
        self.assertEqual({t.motion_model for t in report.tracks},
                         {"brownian", "directed", "confined", "subdiffusion_ctrw", "switching"})
        for track in report.tracks:
            self.assertEqual(track.status, "bit_exact", msg=(track.track_id, track.reasons))
            self.assertEqual(track.max_abs_error, 0.0)
            self.assertEqual(track.max_ulp, 0)
        self.assertTrue(report.all_bit_exact)
        self.assertEqual(report.observation_only_track_ids, ())
        self.assertEqual(report.coordinate_units, ("um",))

    def test_assumptions_reported_only_for_switching(self) -> None:
        report = replay_dataset(self.ds)
        for track in report.tracks:
            if track.motion_model == "switching":
                self.assertEqual(track.assumptions, (ASSUMPTION_SWITCHING_INITIAL, ASSUMPTION_SWITCHING_ORDER))
            else:
                self.assertEqual(track.assumptions, ())
        self.assertEqual(report.assumptions, {ASSUMPTION_SWITCHING_INITIAL: 2, ASSUMPTION_SWITCHING_ORDER: 2})
        self.assertIn("ASSUMED uniform", ASSUMPTION_SWITCHING_INITIAL)

    def test_switching_uses_explicit_uniform_initial_probabilities(self) -> None:
        cfg = config_from_ground_truth(self.records[6]).config  # 3-state track
        self.assertEqual(cfg.params.initial_probabilities, (1 / 3, 1 / 3, 1 / 3))

    def test_non_idempotent_renormalization_reported(self) -> None:
        matrix = [[0.7, 0.2, 0.1], [0.25, 0.6, 0.15], [0.1, 0.1, 0.8]]
        arr = np.asarray(matrix)
        # Precondition: the simulator's normalization (matrix / row sums) changes some entry.
        self.assertFalse(np.array_equal(arr / arr.sum(axis=1)[:, None], arr))
        record = copy.deepcopy(self.records[6])
        record["transition_matrix"] = matrix
        result = self._replay(6, record=record)
        self.assertEqual(result.status, "mismatch")
        self.assertTrue(any("re-normalization" in r for r in result.reasons), result.reasons)

    def test_each_track_replays_independently(self) -> None:
        reversed_results = [self._replay(tid) for tid in sorted(self.records, reverse=True)]
        self.assertTrue(all(r.status == "bit_exact" for r in reversed_results))

    def test_summary_statistics_and_environment(self) -> None:
        report = replay_dataset(self.ds)
        summary = report.summary()
        self.assertEqual((summary["n"], summary["bit_exact"], summary["within_tolerance"]), (7, 7, 0))
        self.assertEqual(summary["max_abs_error"], 0.0)
        env = report.environment
        for key in ("python", "numpy", "platform", "git_commit", "simulator_working_tree",
                    "simulator_source_sha256_lf"):
            self.assertIn(key, env)
        self.assertEqual(env["generation_environment"], "not recorded in the dataset; unknown")
        self.assertIn("models.py", env["simulator_source_sha256_lf"])


class TestCoordinateComparison(_Base):
    def _stored_with(self, tid: int, *, x=None, frames=None, times=None):
        s = self.stored[tid]
        return dataclasses.replace(
            s,
            x=s.x if x is None else x,
            frames=s.frames if frames is None else frames,
            times=s.times if times is None else times,
        )

    def test_nextafter_is_within_tolerance_not_bit_exact(self) -> None:
        x = self.stored[1].x.copy()
        x[5] = np.nextafter(x[5], np.inf)
        result = self._replay(1, stored=self._stored_with(1, x=x))
        self.assertEqual(result.status, "within_tolerance")
        self.assertEqual(result.num_bit_different_values, 1)
        self.assertEqual(result.max_ulp, 1)
        self.assertGreater(result.max_abs_error, 0.0)
        self.assertAlmostEqual(result.error_over_noise_std, result.max_abs_error / 0.02)

    def test_nextafter_fails_with_zero_tolerance(self) -> None:
        x = self.stored[1].x.copy()
        x[5] = np.nextafter(x[5], -np.inf)
        self.assertEqual(self._replay(1, stored=self._stored_with(1, x=x), atol=0.0).status, "mismatch")

    def test_signed_zero_is_never_bit_exact(self) -> None:
        x = self.stored[NOISELESS_TRACK_ID].x.copy()
        self.assertEqual(x[0], 0.0)
        x[0] = -0.0
        result = self._replay(NOISELESS_TRACK_ID, stored=self._stored_with(NOISELESS_TRACK_ID, x=x))
        self.assertEqual(result.status, "within_tolerance")
        self.assertEqual((result.max_abs_error, result.max_ulp), (0.0, 0))
        self.assertIsNone(result.error_over_noise_std)  # zero localization noise

    def test_larger_perturbation_is_mismatch_unless_atol_allows(self) -> None:
        x = self.stored[3].x.copy()
        x[10] += 1e-6
        stored = self._stored_with(3, x=x)
        result = self._replay(3, stored=stored)
        self.assertEqual(result.status, "mismatch")
        self.assertIn("exceeds atol", result.reasons[0])
        self.assertEqual(self._replay(3, stored=stored, atol=1e-5).status, "within_tolerance")

    def test_wrong_seed_is_mismatch(self) -> None:
        for tid in (1, 4, 5):
            record = copy.deepcopy(self.records[tid])
            record["seed"] += 1
            self.assertEqual(self._replay(tid, record=record).status, "mismatch", msg=tid)

    def test_perturbed_parameter_is_mismatch(self) -> None:
        record = copy.deepcopy(self.records[1])
        record["diffusion_coefficient"] *= 1.001
        self.assertEqual(self._replay(1, record=record).status, "mismatch")

    def test_changed_frames_times_and_row_count(self) -> None:
        s = self.stored[2]
        frames = (s.frames[0] + 1,) + s.frames[1:]
        result = self._replay(2, stored=self._stored_with(2, frames=frames))
        self.assertEqual(result.status, "mismatch")
        self.assertIn("frame numbers differ", result.reasons)
        times = s.times[:-1] + (math.nextafter(s.times[-1], math.inf),)
        result = self._replay(2, stored=self._stored_with(2, times=times))
        self.assertEqual(result.status, "mismatch")
        self.assertIn("timestamps differ (exact comparison)", result.reasons)
        short = dataclasses.replace(s, frames=s.frames[:-1], x=s.x[:-1], y=s.y[:-1], times=s.times[:-1])
        result = self._replay(2, stored=short)
        self.assertEqual(result.status, "mismatch")
        self.assertIn("row count", result.reasons[-1])

    def test_discrete_and_metadata_mismatches(self) -> None:
        cases = {
            5: lambda r: r["state_labels"].__setitem__(0, "directed" if r["state_labels"][0] == "diffusive" else "diffusive"),
            4: lambda r: r["realized_details"].__setitem__("num_jumps", r["realized_details"]["num_jumps"] + 1),
        }
        for tid, mutate in cases.items():
            record = copy.deepcopy(self.records[tid])
            mutate(record)
            result = self._replay(tid, record=record)
            self.assertEqual(result.status, "mismatch")
            self.assertTrue(any("discrete realization differs" in r for r in result.reasons), result.reasons)
        # Derived ground-truth fields (replay inputs such as units round-trip by construction).
        for tid, key, value in ((3, "characteristic_confinement_scale", 0.5),
                                (4, "subdiffusion_mechanism", "other")):
            record = copy.deepcopy(self.records[tid])
            record[key] = value
            result = self._replay(tid, record=record)
            self.assertEqual(result.status, "mismatch", msg=key)
            self.assertTrue(any(key in r and "metadata differs" in r for r in result.reasons), result.reasons)


class TestMalformedGroundTruth(_Base):
    def _expect_error(self, tid: int, mutate, fragment: str) -> None:
        record = copy.deepcopy(self.records[tid])
        mutate(record)
        with self.assertRaises(ReplayInputError) as ctx:
            config_from_ground_truth(record)
        self.assertIn(fragment, str(ctx.exception))
        result = self._replay(tid, record=record)
        self.assertEqual(result.status, "error")
        self.assertIn(fragment, result.reasons[0])

    def test_missing_and_invalid_parameters(self) -> None:
        cases = [
            (2, lambda r: r.__setitem__("direction_angle", None), "'direction_angle' is missing or null"),
            (3, lambda r: r.__setitem__("confinement_center", None), "confinement_center"),
            (4, lambda r: r.__setitem__("jump_scale", "0.08"), "'jump_scale' must be a finite number"),
            (1, lambda r: r.__setitem__("diffusion_coefficient", float("nan")), "finite number"),
            (1, lambda r: r.pop("velocity"), "missing ['velocity']"),
            (1, lambda r: r.__setitem__("true_positions", []), "unexpected ['true_positions']"),
            (1, lambda r: r.__setitem__("velocity", 0.5), "must be null for motion_model 'brownian'"),
            (1, lambda r: r.__setitem__("seed", True), "seed must be a non-negative integer"),
            (1, lambda r: r.__setitem__("seed", -1), "seed must be a non-negative integer"),
            (1, lambda r: r.__setitem__("seed", 11.0), "seed must be a non-negative integer"),
            (1, lambda r: r.__setitem__("seed", None), "seed must be a non-negative integer"),
            (1, lambda r: r.__setitem__("num_observations", 0), "num_observations"),
            (1, lambda r: r.__setitem__("motion_model", "levy_flight"), "unsupported motion_model"),
            (1, lambda r: r.__setitem__("coordinate_units", None), "units are never inferred"),
            (1, lambda r: r.__setitem__("initial_position", [0.0]), "initial_position"),
            (1, lambda r: r.__setitem__("diffusion_coefficient", -0.3), "simulator rejected"),
            (5, lambda r: r.__setitem__("state_definitions", {}), "'state_definitions' must be an object"),
            (5, lambda r: r["state_definitions"]["diffusive"].__setitem__("motion_type", "ctrw"), "unsupported motion_type"),
            (5, lambda r: r["state_definitions"]["directed"].pop("direction_angle"), "differ from the expected"),
            (5, lambda r: r.__setitem__("transition_matrix", [[0.9, 0.2], [0.3, 0.7]]), "simulator rejected switching"),
            (5, lambda r: r.__setitem__("transition_matrix", "identity"), "'transition_matrix' must be"),
        ]
        for tid, mutate, fragment in cases:
            with self.subTest(fragment=fragment):
                self._expect_error(tid, mutate, fragment)

    def test_missing_observations_is_error(self) -> None:
        result = replay_track(self.records[1], None)
        self.assertEqual(result.status, "error")
        self.assertIn("no stored observations", result.reasons[0])


class TestDatasetStructure(_Base):
    def _edit_gt(self, edit) -> None:
        path = self.ds / "ground_truth.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        edit(payload)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def test_duplicate_track_id_rejected(self) -> None:
        self._edit_gt(lambda p: (p["tracks"].append(copy.deepcopy(p["tracks"][0])),
                                 p.__setitem__("num_tracks", len(p["tracks"]))))
        with self.assertRaisesRegex(ReplayInputError, "Duplicate track_id 1"):
            replay_dataset(self.ds)

    def test_duplicate_json_key_and_count_rejected(self) -> None:
        path = self.ds / "ground_truth.json"
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace('"num_tracks": 7', '"num_tracks": 7, "num_tracks": 7', 1), encoding="utf-8")
        with self.assertRaisesRegex(ReplayInputError, "Duplicate JSON object key 'num_tracks'"):
            replay_dataset(self.ds)
        path.write_text(text.replace('"num_tracks": 7', '"num_tracks": 8', 1), encoding="utf-8")
        with self.assertRaisesRegex(ReplayInputError, "num_tracks"):
            replay_dataset(self.ds)

    def test_track_missing_from_observations_is_error(self) -> None:
        _rewrite_csv(self.ds, lambda body: body.__setitem__(slice(None), [r for r in body if r[0] != "2"]))
        report = replay_dataset(self.ds)
        statuses = {t.track_id: t.status for t in report.tracks}
        self.assertEqual(statuses[2], "error")
        self.assertEqual(report.count("bit_exact"), 6)

    def test_observation_only_track_reported(self) -> None:
        _rewrite_csv(self.ds, lambda body: body.append(["99", "0", "0.0", "0.0", "0.0"]))
        report = replay_dataset(self.ds)
        self.assertEqual(report.observation_only_track_ids, (99,))
        self.assertFalse(report.all_bit_exact)

    def test_malformed_observations_rejected(self) -> None:
        for mutate, fragment in (
            (lambda body: body[0].__setitem__(2, "abc"), "line 2"),
            (lambda body: body[0].__setitem__(3, "inf"), "non-finite"),
            (lambda body: body[0].append("extra"), "expected 5 fields"),
        ):
            ds = _make_dataset(Path(tempfile.mkdtemp(dir=self.root)))
            _rewrite_csv(ds, mutate)
            with self.subTest(fragment=fragment), self.assertRaisesRegex(ReplayInputError, fragment):
                replay_dataset(ds)
        path = self.ds / "trajectories.csv"
        path.write_text(path.read_text(encoding="utf-8").replace("track_id,", "id,", 1), encoding="utf-8")
        with self.assertRaisesRegex(ReplayInputError, "header"):
            replay_dataset(self.ds)

    def test_invalid_atol_rejected(self) -> None:
        for atol in (-1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ReplayInputError):
                replay_dataset(self.ds, atol=atol)


class TestUlpDistance(unittest.TestCase):
    def test_ulp_distance(self) -> None:
        tiny = np.nextafter(0.0, 1.0)
        a = np.array([1.0, 1.0, 0.0, tiny, -1.5])
        b = np.array([1.0, np.nextafter(1.0, 2.0), -0.0, -tiny, np.nextafter(np.nextafter(-1.5, 0), 0)])
        self.assertEqual(list(ulp_distance(a, b)), [0, 1, 0, 2, 2])
        self.assertEqual(int(ulp_distance(np.array([-1e300]), np.array([1e300]))[0]) > 2**62, True)


class TestCommandLine(_Base):
    def setUp(self) -> None:
        super().setUp()
        self.cli = _load_cli_module()

    def _run(self, *extra: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.cli.main(["replay", "--verify", "--dataset", str(self.ds), *extra])
        return code, out.getvalue(), err.getvalue()

    def _tolerance_only_dataset(self) -> None:
        def nudge(body):
            body[3][2] = repr(float(np.nextafter(float(body[3][2]), np.inf)))
        _rewrite_csv(self.ds, nudge)
        _write_provenance(self.ds)  # fixture only: re-record checksums for the nudged copy

    def test_replay_passes_and_is_read_only(self) -> None:
        before = _snapshot(self.ds)
        code, out, err = self._run()
        self.assertEqual(code, 0, msg=out + err)
        self.assertEqual(before, _snapshot(self.ds))
        self.assertIn("Provenance verification: PASSED", out)
        self.assertIn("Coordinates: bit-exact 7/7, within tolerance 0/7, mismatch 0/7, error 0/7.", out)
        self.assertIn("all tracks replayed bit-exactly in this environment", out)
        self.assertIn("ASSUMPTION [2 tracks]", out)
        self.assertIn("not recorded in the dataset; unknown", out)
        self.assertIn("not physical, biological or scientific validation", out)

    def test_verify_flag_required(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            self.cli.main(["replay", "--dataset", str(self.ds)])
        self.assertEqual(ctx.exception.code, 2)

    def test_tolerance_match_and_require_bit_exact(self) -> None:
        self._tolerance_only_dataset()
        code, out, _ = self._run()
        self.assertEqual(code, 0)
        self.assertIn("bit-exact 6/7, within tolerance 1/7", out)
        self.assertIn("consistent with floating-point variation", out)
        self.assertNotIn("replayed bit-exactly", out)
        code, out, _ = self._run("--require-bit-exact")
        self.assertEqual(code, 1)
        self.assertIn("--require-bit-exact", out)
        code, out, _ = self._run("--atol", "0")
        self.assertEqual(code, 1)
        self.assertIn("mismatch 1/7", out)

    def test_provenance_failure_blocks_replay(self) -> None:
        _rewrite_csv(self.ds, lambda body: body[0].__setitem__(2, "0.5"))
        code, out, _ = self._run()
        self.assertEqual(code, 1)
        self.assertIn("Replay not run", out)
        self.assertNotIn("Coordinates:", out)

    def test_malformed_ground_truth_exit_two(self) -> None:
        path = self.ds / "ground_truth.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["tracks"][1]["direction_angle"] = None
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _write_provenance(self.ds)
        code, out, _ = self._run()
        self.assertEqual(code, 2)
        self.assertIn("direction_angle", out)

    def test_invalid_atol_exit_two(self) -> None:
        for value in ("-1", "nan", "inf"):
            code, _, err = self._run("--atol", value)
            self.assertEqual(code, 2, msg=value)
            self.assertIn("--atol", err)


@unittest.skipUnless((V1_DIR / "ground_truth.json").is_file(), "frozen v1 dataset not present")
class TestFrozenV1Replay(unittest.TestCase):
    def test_v1_replays_without_mismatch_and_is_unchanged(self) -> None:
        before = _snapshot(V1_DIR)
        report = replay_dataset(V1_DIR)
        self.assertEqual(before, _snapshot(V1_DIR))
        self.assertEqual(len(report.tracks), 500)
        self.assertEqual(report.count("mismatch"), 0)
        self.assertEqual(report.count("error"), 0)
        self.assertEqual(report.count("bit_exact") + report.count("within_tolerance"), 500)
        self.assertEqual(report.observation_only_track_ids, ())
        for model in ("brownian", "directed", "confined", "subdiffusion_ctrw", "switching"):
            self.assertEqual(report.summary(model)["n"], 100)
        self.assertEqual(report.assumptions, {ASSUMPTION_SWITCHING_INITIAL: 100, ASSUMPTION_SWITCHING_ORDER: 100})
        for track in report.tracks:
            if track.status == "within_tolerance":
                self.assertLessEqual(track.max_abs_error, DEFAULT_ATOL)
                self.assertGreater(track.num_bit_different_values, 0)
        self.assertIn("models.py", replay_environment()["simulator_source_sha256_lf"])


if __name__ == "__main__":
    unittest.main()
