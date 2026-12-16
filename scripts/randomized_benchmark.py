"""Read-only provenance tools for the randomized synthetic SPT benchmark.

Commands (both strictly read-only; nothing is written, renamed, or deleted):

    hash    Print canonical (CRLF->LF) and raw SHA-256 checksums, sizes, CSV
            columns/row counts, and JSON record counts for every file in a
            dataset directory, as JSON on stdout.
    verify  Check a dataset directory against its ``provenance.json`` sidecar
            (existence, canonical SHA-256, canonical size, CSV schema and row
            counts, JSON record counts) and the expected v1 file schemas. The
            directory is treated as frozen: any unlisted file, subdirectory,
            symlink, or junction fails verification. ``provenance.json`` is
            excluded, and plain-file OS metadata such as ``Thumbs.db`` is
            reported, not failed. Symlinks and junctions are never followed.
    replay  ``replay --verify``: first runs ``verify``; if it passes, replays
            every recorded track independently from its recorded seed and
            parameters with the current simulator and compares, in memory,
            with the stored observations and ground truth. Reports bit-exact,
            within-tolerance, mismatch and error counts separately, the replay
            assumptions, and the current environment. Writes nothing.

Exit codes: 0 = success / verification passed, 1 = verification failed,
2 = invalid input (missing directory, malformed provenance record).
For ``replay``: 0 = no mismatch and no error (tolerance matches allowed unless
``--require-bit-exact``), 1 = provenance verification failed, any mismatch,
observation-only track IDs, or a tolerance match under ``--require-bit-exact``,
2 = invalid input (malformed ground truth or observations, invalid ``--atol``,
or any per-track error).

Examples (PowerShell, from the repository root):

    .\\.venv\\Scripts\\python.exe scripts\\randomized_benchmark.py hash `
        --dataset data\\synthetic\\randomized_reconstruction_20261216
    .\\.venv\\Scripts\\python.exe scripts\\randomized_benchmark.py verify `
        --dataset data\\synthetic\\randomized_reconstruction_20261216
    .\\.venv\\Scripts\\python.exe scripts\\randomized_benchmark.py replay --verify `
        --dataset data\\synthetic\\randomized_reconstruction_20261216
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.provenance import (  # noqa: E402
    GROUND_TRUTH_SUMMARY_COLUMNS,
    OS_METADATA_FILENAMES,
    PROVENANCE_FILENAME,
    TRAJECTORY_COLUMNS,
    ProvenanceError,
    hash_dataset_files,
    load_provenance,
    verify_dataset,
)
from src.simulation.replay import (  # noqa: E402
    DEFAULT_ATOL,
    STATUSES,
    ReplayInputError,
    replay_dataset,
)

V1_REQUIRED_FILES: tuple[str, ...] = (
    "trajectories.csv",
    "ground_truth.json",
    "ground_truth_summary.csv",
    "manifest.json",
)
V1_EXPECTED_COLUMNS: dict[str, tuple[str, ...]] = {
    "trajectories.csv": TRAJECTORY_COLUMNS,
    "ground_truth_summary.csv": GROUND_TRUTH_SUMMARY_COLUMNS,
}


def _cmd_hash(args: argparse.Namespace) -> int:
    try:
        records = hash_dataset_files(args.dataset)
    except (ProvenanceError, OSError, UnicodeDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    skipped_metadata = sorted(
        name for name in OS_METADATA_FILENAMES if (Path(args.dataset) / name).is_file()
    )
    if skipped_metadata:
        print(f"NOTE: OS metadata files not hashed: {skipped_metadata}", file=sys.stderr)
    print(json.dumps(records, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset)
    prov_path = Path(args.provenance) if args.provenance else dataset_dir / PROVENANCE_FILENAME
    if not dataset_dir.is_dir():
        print(f"ERROR: dataset directory not found: {dataset_dir}", file=sys.stderr)
        return 2
    try:
        record = load_provenance(prov_path)
        report = verify_dataset(
            dataset_dir,
            record,
            required_files=V1_REQUIRED_FILES,
            expected_columns=V1_EXPECTED_COLUMNS,
        )
    except (ProvenanceError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Dataset:    {report.dataset_id} ({report.dataset_version})")
    print(f"Directory:  {report.dataset_dir}")
    print(f"Provenance: {prov_path}")
    for check in report.checks:
        status = "PASS" if check.passed else "FAIL"
        suffix = f"  [{check.detail}]" if check.detail else ""
        print(f"  {status}  {check.file:<26} {check.check}{suffix}")
    if report.ignored_metadata_files:
        print(
            "  NOTE  OS metadata files present and not verified: "
            f"{list(report.ignored_metadata_files)}"
        )
    n_fail = len(report.failures)
    print(
        f"Result: {'PASSED' if report.passed else 'FAILED'} "
        f"({len(report.checks) - n_fail}/{len(report.checks)} checks passed)"
    )
    print(
        "Scope: integrity and schema only. This command does not replay or "
        "regenerate the simulation."
    )
    return 0 if report.passed else 1


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3e}"
    return str(value)


def _cmd_replay(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset)
    atol = args.atol
    if not math.isfinite(atol) or atol < 0:
        print(f"ERROR: --atol must be a finite non-negative number, got {atol!r}", file=sys.stderr)
        return 2
    if not dataset_dir.is_dir():
        print(f"ERROR: dataset directory not found: {dataset_dir}", file=sys.stderr)
        return 2
    try:
        prov = load_provenance(dataset_dir / PROVENANCE_FILENAME)
        integrity = verify_dataset(
            dataset_dir, prov, required_files=V1_REQUIRED_FILES, expected_columns=V1_EXPECTED_COLUMNS
        )
    except (ProvenanceError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Dataset:    {integrity.dataset_id} ({integrity.dataset_version})")
    print(f"Directory:  {dataset_dir}")
    n_fail = len(integrity.failures)
    print(
        f"Provenance verification: {'PASSED' if integrity.passed else 'FAILED'} "
        f"({len(integrity.checks) - n_fail}/{len(integrity.checks)} checks passed)"
    )
    if not integrity.passed:
        for check in integrity.failures:
            print(f"  FAIL  {check.file:<26} {check.check}  [{check.detail}]")
        print("Replay not run: the dataset does not match its provenance record.")
        return 1

    try:
        report = replay_dataset(dataset_dir, atol=atol)
    except (ReplayInputError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    units = ", ".join(report.coordinate_units) or "unknown"
    env = report.environment
    print("\nCurrent replay environment (the original generation environment is not recorded):")
    for key in ("python", "python_implementation", "numpy", "pandas", "platform", "machine",
                "git_commit", "simulator_working_tree", "generation_environment"):
        print(f"  {key:<24} {env.get(key)}")
    print("  simulator source SHA-256 (LF-normalized):")
    for name, digest in env.get("simulator_source_sha256_lf", {}).items():
        print(f"    {name:<22} {digest}")

    print("\nReplay assumptions (not recorded ground-truth facts):")
    if report.assumptions:
        for text, n in report.assumptions.items():
            print(f"  ASSUMPTION [{n} tracks]: {text}")
    else:
        print("  none")

    print(f"\nTolerance: absolute, atol = {report.atol:.1e} {units}. ULP distance is diagnostic only.")
    header = (f"  {'class':<18} {'n':>4} {'bit_exact':>9} {'within_tol':>10} {'mismatch':>8} {'error':>5}"
              f" {'max_abs_err':>11} {'median':>10} {'p95':>10} {'max_ulp':>7} {'max_err/sigma':>13}")
    print(header)
    models = sorted({t.motion_model for t in report.tracks if t.motion_model is not None})
    for label, model in [*((m, m) for m in models), ("ALL", None)]:
        s = report.summary(model)
        print(f"  {label:<18} {s['n']:>4} {s['bit_exact']:>9} {s['within_tolerance']:>10} "
              f"{s['mismatch']:>8} {s['error']:>5} {_fmt(s['max_abs_error']):>11} "
              f"{_fmt(s['median_abs_error']):>10} {_fmt(s['p95_abs_error']):>10} "
              f"{_fmt(s['max_ulp']):>7} {_fmt(s['max_error_over_noise_std']):>13}")
    print("  (error statistics are over per-track maximum absolute errors; p95 uses linear interpolation)")

    flagged = [t for t in report.tracks if t.status != "bit_exact"]
    if flagged:
        print("\nTracks that are not bit-exact:")
        for t in flagged:
            detail = "; ".join(t.reasons) if t.reasons else (
                f"{t.num_bit_different_values}/{t.num_coordinate_values} coordinate values differ bitwise"
            )
            print(f"  {t.status:<16} track {t.track_id} ({t.motion_model}) max_abs_err={_fmt(t.max_abs_error)}"
                  f" max_ulp={_fmt(t.max_ulp)} err/sigma={_fmt(t.error_over_noise_std)}  {detail}")
    if report.observation_only_track_ids:
        print(f"\nFAIL  track IDs present in trajectories.csv but not in ground truth: "
              f"{list(report.observation_only_track_ids)}")

    counts = {status: report.count(status) for status in STATUSES}
    total = len(report.tracks)
    print(
        f"\nCoordinates: bit-exact {counts['bit_exact']}/{total}, within tolerance "
        f"{counts['within_tolerance']}/{total}, mismatch {counts['mismatch']}/{total}, "
        f"error {counts['error']}/{total}."
    )
    if report.all_bit_exact:
        print("Result: all tracks replayed bit-exactly in this environment.")
    elif counts["mismatch"] == counts["error"] == 0 and not report.observation_only_track_ids:
        print(
            "Result: no mismatches. Tolerance matches are consistent with floating-point "
            "variation; this does not prove their cause and they are not bit-exact."
        )
    else:
        print("Result: replay FAILED for at least one track.")
    print(
        "Scope: replay agreement shows consistency between the stored synthetic data and the "
        "current simulator implementation only. It is not physical, biological or "
        "scientific validation, and it does not recover the master-seed derivation or the "
        "original parameter sampling distributions."
    )

    if counts["error"]:
        return 2
    if counts["mismatch"] or report.observation_only_track_ids:
        return 1
    if args.require_bit_exact and not report.all_bit_exact:
        print("FAILED: --require-bit-exact was given and not every track is bit-exact.")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only provenance tools for the randomized SPT benchmark."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_hash = sub.add_parser("hash", help="Print checksums and file summaries (read-only).")
    p_hash.add_argument("--dataset", required=True, help="Dataset directory.")
    p_hash.set_defaults(func=_cmd_hash)

    p_verify = sub.add_parser(
        "verify", help="Verify a dataset against its provenance.json (read-only)."
    )
    p_verify.add_argument("--dataset", required=True, help="Dataset directory.")
    p_verify.add_argument(
        "--provenance",
        default=None,
        help=f"Provenance JSON path (default: <dataset>/{PROVENANCE_FILENAME}).",
    )
    p_verify.set_defaults(func=_cmd_verify)

    p_replay = sub.add_parser(
        "replay",
        help="Replay every recorded track and compare with stored data (read-only).",
    )
    p_replay.add_argument(
        "--verify", action="store_true", required=True,
        help="Verify mode (required; the only replay mode; nothing is written).",
    )
    p_replay.add_argument("--dataset", required=True, help="Dataset directory.")
    p_replay.add_argument(
        "--atol", type=float, default=DEFAULT_ATOL,
        help=f"Absolute coordinate tolerance in the recorded coordinate units (default {DEFAULT_ATOL:g}).",
    )
    p_replay.add_argument(
        "--require-bit-exact", action="store_true",
        help="Fail (exit 1) unless every track is bit-exact.",
    )
    p_replay.set_defaults(func=_cmd_replay)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
