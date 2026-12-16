"""Read-only benchmark provenance utilities: canonical checksums and verification.

This module never writes, renames, or deletes files. It provides:

* Canonical SHA-256 hashing that is invariant to CRLF/LF line-ending
  conversion (for example Git ``core.autocrlf`` on Windows checkouts).
* Streaming CSV inspection (column names, data-row counts, distinct IDs).
* Strict loading/validation of a dataset ``provenance.json`` sidecar.
* Read-only verification of a dataset directory against its provenance record.

Canonical form
--------------
The canonical byte stream of a file is its raw bytes with every ``b"\\r\\n"``
pair replaced by ``b"\\n"``. Lone ``b"\\r"`` bytes are left unchanged. For text
files committed to Git with LF line endings, the canonical SHA-256 equals the
SHA-256 of the committed Git blob, regardless of the local checkout's
line-ending conversion. Binary files should not be hashed canonically.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_CHUNK_SIZE = 1 << 20  # 1 MiB streaming reads
PROVENANCE_FILENAME = "provenance.json"
PROVENANCE_SCHEMA_VERSION = "1.0"

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

# Operating-system metadata files that file browsers may create without user
# action. When present as plain regular files they are neither hashed nor
# treated as dataset content; verification reports them explicitly (never
# silently) instead of failing.
OS_METADATA_FILENAMES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})

# Windows reserved device names. They are reserved with any extension
# (e.g. "NUL.txt", "con .csv") and case-insensitively.
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in (*range(1, 10), "¹", "²", "³")}
    | {f"LPT{i}" for i in (*range(1, 10), "¹", "²", "³")}
)
# Characters invalid in Windows file names, plus path separators and ':'
# (which would also address NTFS alternate data streams).
_FORBIDDEN_NAME_CHARS: frozenset[str] = frozenset('<>:"/\\|?*')

# Columns expected in the v1 randomized benchmark files.
TRAJECTORY_COLUMNS: tuple[str, ...] = ("track_id", "frame", "x", "y", "time")
GROUND_TRUTH_SUMMARY_COLUMNS: tuple[str, ...] = (
    "track_id",
    "motion_model",
    "num_observations",
    "dt",
    "seed",
    "initial_x",
    "initial_y",
    "localization_noise_std",
    "coordinate_units",
    "time_units",
    "diffusion_coefficient",
    "velocity",
    "direction_angle",
    "confinement_strength",
    "confinement_center_x",
    "confinement_center_y",
    "characteristic_confinement_scale",
    "waiting_time_exponent",
    "min_waiting_time",
    "jump_scale",
    "subdiffusion_mechanism",
    "num_switching_states",
    "has_state_labels",
)


class ProvenanceError(ValueError):
    """Raised when a provenance record or dataset directory is invalid.

    Raised for: missing or unparseable provenance files; duplicate JSON object
    keys at any nesting level; missing or wrongly typed fields; malformed
    SHA-256 digests; unsafe file names; and, when hashing, dataset directories
    containing subdirectories, symlinks, or junctions.
    """


# ---------------------------------------------------------------------------
# File-name and directory-entry safety
# ---------------------------------------------------------------------------


def unsafe_name_reason(name: Any) -> str | None:
    """Return why ``name`` is not a safe plain dataset file name, or ``None``.

    The rules are platform-conscious: a name must be usable and unambiguous on
    both Windows and POSIX systems. Rejected are non-strings, empty names,
    ``.``/``..``, path separators, ``:`` and other Windows-invalid characters,
    control characters, leading/trailing whitespace, trailing dots (Windows
    strips trailing dots and spaces, creating aliases), and Windows reserved
    device names with or without an extension.
    """
    if not isinstance(name, str) or not name:
        return "name must be a non-empty string"
    if name in (".", ".."):
        return "name must not be '.' or '..'"
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        return "name contains control characters"
    if any(ch in _FORBIDDEN_NAME_CHARS for ch in name):
        return "name contains a path separator or a Windows-invalid character"
    if name != name.strip():
        return "name has leading or trailing whitespace"
    if name.endswith("."):
        return "name has a trailing dot"
    base = name.split(".", 1)[0].rstrip(" ").upper()
    if base in _WINDOWS_RESERVED_NAMES:
        return "name is a Windows reserved device name"
    return None


def _is_link_or_junction(entry: os.DirEntry) -> bool:
    if entry.is_symlink():
        return True
    is_junction = getattr(entry, "is_junction", None)  # Python >= 3.12
    return bool(is_junction()) if callable(is_junction) else False


def _scan_entries(root: Path) -> dict[str, os.DirEntry]:
    """Return the exact (case-preserving) directory listing of ``root``."""
    with os.scandir(root) as iterator:
        return {entry.name: entry for entry in iterator}


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def _validate_chunk_size(chunk_size: int) -> int:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    return chunk_size


def raw_sha256(path: str | Path, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> tuple[str, int]:
    """Return ``(hex_sha256, num_bytes)`` of the file's raw bytes (streamed)."""
    size = _validate_chunk_size(chunk_size)
    digest = hashlib.sha256()
    total = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(size)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def canonical_sha256(
    path: str | Path, *, chunk_size: int = DEFAULT_CHUNK_SIZE
) -> tuple[str, int]:
    """Return ``(hex_sha256, num_canonical_bytes)`` with CRLF normalized to LF.

    The file is streamed in ``chunk_size`` blocks. A ``b"\\r"`` at the end of a
    block is held back until the next block is read so that CRLF pairs split
    across block boundaries are normalized identically to unsplit pairs.
    """
    size = _validate_chunk_size(chunk_size)
    digest = hashlib.sha256()
    total = 0
    pending = b""
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(size)
            if not chunk:
                break
            data = pending + chunk
            if data.endswith(b"\r"):
                pending = b"\r"
                data = data[:-1]
            else:
                pending = b""
            data = data.replace(b"\r\n", b"\n")
            digest.update(data)
            total += len(data)
    if pending:
        digest.update(pending)
        total += len(pending)
    return digest.hexdigest(), total


def is_valid_sha256_hex(value: Any) -> bool:
    """Return True if ``value`` is a complete lowercase 64-character hex digest."""
    return isinstance(value, str) and bool(_SHA256_PATTERN.match(value))


# ---------------------------------------------------------------------------
# File inspection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CsvSummary:
    """Streaming summary of a UTF-8 CSV file with a header row."""

    columns: tuple[str, ...]
    num_rows: int
    num_distinct_ids: int | None = None


def summarize_csv(path: str | Path, *, id_column: str | None = None) -> CsvSummary:
    """Read a CSV in streaming mode and return header, data-row count, and IDs.

    Raises
    ------
    ProvenanceError
        If the file has no header row, ``id_column`` is absent, or a data row
        has a different number of fields than the header.
    """
    distinct: set[str] | None = set() if id_column is not None else None
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = tuple(next(reader))
        except StopIteration:
            raise ProvenanceError(f"CSV file {Path(path).name!r} is empty (no header).")
        id_idx: int | None = None
        if id_column is not None:
            if id_column not in header:
                raise ProvenanceError(
                    f"CSV file {Path(path).name!r} lacks ID column {id_column!r}."
                )
            id_idx = header.index(id_column)
        n_rows = 0
        for line_no, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(header):
                raise ProvenanceError(
                    f"CSV file {Path(path).name!r} line {line_no} has {len(row)} "
                    f"fields; header has {len(header)}."
                )
            n_rows += 1
            if distinct is not None and id_idx is not None:
                distinct.add(row[id_idx])
    return CsvSummary(
        columns=header,
        num_rows=n_rows,
        num_distinct_ids=len(distinct) if distinct is not None else None,
    )


def count_json_records(path: str | Path, records_key: str) -> int:
    """Parse a JSON object and return ``len(obj[records_key])``."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProvenanceError(f"JSON file {Path(path).name!r} is not valid JSON: {exc}.")
    if not isinstance(payload, dict) or not isinstance(payload.get(records_key), list):
        raise ProvenanceError(
            f"JSON file {Path(path).name!r} lacks a list under key {records_key!r}."
        )
    return len(payload[records_key])


def describe_file(
    path: str | Path,
    *,
    id_column: str | None = None,
    json_records_key: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Return a JSON-serializable description of one dataset file (read-only)."""
    file_path = Path(path)
    canon_hash, canon_bytes = canonical_sha256(file_path, chunk_size=chunk_size)
    raw_hash, raw_bytes = raw_sha256(file_path, chunk_size=chunk_size)
    record: dict[str, Any] = {
        "sha256_canonical": canon_hash,
        "canonical_bytes": canon_bytes,
        "sha256_raw_local": raw_hash,
        "raw_bytes_local": raw_bytes,
    }
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        summary = summarize_csv(file_path, id_column=id_column)
        record["format"] = "csv"
        record["columns"] = list(summary.columns)
        record["num_rows"] = summary.num_rows
        if id_column is not None:
            record["id_column"] = id_column
            record["num_distinct_ids"] = summary.num_distinct_ids
    elif suffix == ".json":
        record["format"] = "json"
        if json_records_key is not None:
            record["json_records_key"] = json_records_key
            record["num_records"] = count_json_records(file_path, json_records_key)
        else:
            try:
                json.loads(file_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ProvenanceError(
                    f"JSON file {file_path.name!r} is not valid JSON: {exc}."
                )
    else:
        record["format"] = "other"
    return record


def hash_dataset_files(
    dataset_dir: str | Path,
    *,
    exclude: Iterable[str] = (PROVENANCE_FILENAME,),
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, dict[str, Any]]:
    """Describe every regular file directly inside ``dataset_dir`` (read-only).

    ``exclude`` names and plain-file OS metadata (``OS_METADATA_FILENAMES``)
    are skipped. Raises ``ProvenanceError`` if the directory contains a
    subdirectory, symlink, junction, other non-regular entry, or a file with an
    unsafe name, so that nothing is ignored silently or followed outside the
    dataset directory.
    """
    root = Path(dataset_dir)
    if not root.is_dir():
        raise ProvenanceError(f"Dataset directory not found: {root}.")
    excluded = set(exclude)
    entries = _scan_entries(root)
    problems: list[str] = []
    for name, entry in sorted(entries.items()):
        if _is_link_or_junction(entry):
            problems.append(f"{name!r} is a symlink or junction")
        elif entry.is_dir(follow_symlinks=False):
            problems.append(f"{name!r} is a subdirectory")
        elif not entry.is_file(follow_symlinks=False):
            problems.append(f"{name!r} is not a regular file")
        elif name not in excluded and unsafe_name_reason(name) is not None:
            problems.append(f"{name!r}: {unsafe_name_reason(name)}")
    if problems:
        raise ProvenanceError(
            "Dataset directory contains entries that cannot be hashed safely: "
            + "; ".join(problems)
            + "."
        )
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(entries):
        if name in excluded or name in OS_METADATA_FILENAMES:
            continue
        child = root / name
        id_column = "track_id" if child.suffix.lower() == ".csv" else None
        records_key = "tracks" if child.name == "ground_truth.json" else None
        out[child.name] = describe_file(
            child, id_column=id_column, json_records_key=records_key, chunk_size=chunk_size
        )
    return out


# ---------------------------------------------------------------------------
# Provenance record loading and validation
# ---------------------------------------------------------------------------

_REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "schema_version",
    "dataset_id",
    "dataset_version",
    "files",
)
_REQUIRED_FILE_KEYS: tuple[str, ...] = ("sha256_canonical", "canonical_bytes")


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


_ALLOWED_FORMATS: frozenset[str] = frozenset({"csv", "json", "other"})


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_provenance_record(record: Any) -> dict[str, Any]:
    """Validate the structure of a parsed provenance record and return it.

    Checks required keys and their types, the schema version, safe plain file
    names (see :func:`unsafe_name_reason`), names that differ only by case
    (aliases on case-insensitive file systems), complete 64-character lowercase
    SHA-256 digests, non-negative integer sizes/counts, and the types of the
    optional ``format``, ``columns``, ``id_column`` and ``json_records_key``
    fields. Duplicate JSON keys must be rejected when parsing; see
    :func:`load_provenance`.
    """
    if not isinstance(record, dict):
        raise ProvenanceError("Provenance record must be a JSON object.")
    missing = [key for key in _REQUIRED_TOP_LEVEL_KEYS if key not in record]
    if missing:
        raise ProvenanceError(f"Provenance record is missing key(s): {missing}.")
    if record["schema_version"] != PROVENANCE_SCHEMA_VERSION:
        raise ProvenanceError(
            f"Unsupported provenance schema_version {record['schema_version']!r}; "
            f"expected {PROVENANCE_SCHEMA_VERSION!r}."
        )
    for key in ("dataset_id", "dataset_version"):
        if not _is_nonempty_str(record[key]):
            raise ProvenanceError(f"Provenance {key!r} must be a non-empty string.")
    files = record["files"]
    if not isinstance(files, dict) or not files:
        raise ProvenanceError("Provenance 'files' must be a non-empty object.")

    folded: dict[str, str] = {}
    for name, entry in files.items():
        reason = unsafe_name_reason(name)
        if reason is not None:
            raise ProvenanceError(f"Unsafe or invalid file name in provenance: {name!r} ({reason}).")
        if name.casefold() in folded:
            raise ProvenanceError(
                f"File names {folded[name.casefold()]!r} and {name!r} differ only by case."
            )
        folded[name.casefold()] = name
        if name == PROVENANCE_FILENAME:
            raise ProvenanceError("Provenance must not list itself under 'files'.")
        if not isinstance(entry, dict):
            raise ProvenanceError(f"Provenance entry for {name!r} must be an object.")
        missing_f = [key for key in _REQUIRED_FILE_KEYS if key not in entry]
        if missing_f:
            raise ProvenanceError(f"Provenance entry for {name!r} is missing {missing_f}.")
        if not is_valid_sha256_hex(entry["sha256_canonical"]):
            raise ProvenanceError(
                f"Provenance entry for {name!r} has an invalid sha256_canonical "
                "(expected 64 lowercase hexadecimal characters)."
            )
        for key in ("canonical_bytes", "num_rows", "num_records", "num_distinct_ids"):
            if key in entry and not _is_nonneg_int(entry[key]):
                raise ProvenanceError(
                    f"Provenance entry for {name!r} has invalid {key!r}: {entry[key]!r}."
                )
        if "columns" in entry:
            cols = entry["columns"]
            if (
                not isinstance(cols, list)
                or not cols
                or not all(_is_nonempty_str(col) for col in cols)
                or len(set(cols)) != len(cols)
            ):
                raise ProvenanceError(
                    f"Provenance entry for {name!r} has invalid 'columns' "
                    "(expected a non-empty list of unique non-empty strings)."
                )
        if "format" in entry and entry["format"] not in _ALLOWED_FORMATS:
            raise ProvenanceError(
                f"Provenance entry for {name!r} has invalid 'format' {entry['format']!r}; "
                f"expected one of {sorted(_ALLOWED_FORMATS)}."
            )
        for key in ("id_column", "json_records_key"):
            if key in entry and not _is_nonempty_str(entry[key]):
                raise ProvenanceError(
                    f"Provenance entry for {name!r} has invalid {key!r} (non-empty string required)."
                )
        if "num_distinct_ids" in entry and "id_column" not in entry:
            raise ProvenanceError(
                f"Provenance entry for {name!r} records 'num_distinct_ids' without 'id_column'."
            )
        if "num_records" in entry and "json_records_key" not in entry:
            raise ProvenanceError(
                f"Provenance entry for {name!r} records 'num_records' without 'json_records_key'."
            )
    return record


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``json`` object hook that rejects duplicate keys instead of keeping the last."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ProvenanceError(f"Duplicate JSON object key {key!r} in provenance record.")
        obj[key] = value
    return obj


def parse_provenance_json(text: str) -> dict[str, Any]:
    """Parse provenance JSON text strictly and validate the resulting record.

    Duplicate object keys at any nesting level raise ``ProvenanceError``
    (Python's ``json`` module would otherwise silently keep the last value).
    """
    try:
        record = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ProvenanceError(f"Provenance file is not valid JSON: {exc}.")
    return validate_provenance_record(record)


def load_provenance(path: str | Path) -> dict[str, Any]:
    """Load, strictly parse, and validate a provenance JSON file (read-only).

    Raises ``ProvenanceError`` if the file is missing, is not valid UTF-8 JSON,
    contains duplicate object keys at any nesting level, or fails
    :func:`validate_provenance_record`.
    """
    prov_path = Path(path)
    if not prov_path.is_file():
        raise ProvenanceError(f"Provenance file not found: {prov_path}.")
    try:
        text = prov_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ProvenanceError(f"Provenance file is not valid UTF-8: {exc}.")
    return parse_provenance_json(text)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationCheck:
    """Outcome of one verification check."""

    file: str
    check: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class VerificationReport:
    """Aggregated read-only verification outcome for a dataset directory."""

    dataset_dir: str
    dataset_id: str
    dataset_version: str
    checks: tuple[VerificationCheck, ...]
    unlisted_files: tuple[str, ...] = field(default_factory=tuple)
    ignored_metadata_files: tuple[str, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    @property
    def failures(self) -> tuple[VerificationCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)


def _compare(
    checks: list[VerificationCheck], name: str, label: str, expected: Any, observed: Any
) -> None:
    ok = expected == observed
    detail = "" if ok else f"expected {expected!r}, observed {observed!r}"
    checks.append(VerificationCheck(name, label, ok, detail))


def _entry_problem(
    root_resolved: Path, entries: Mapping[str, os.DirEntry], name: str
) -> str | None:
    """Return why ``name`` cannot be verified as a contained regular file, or None.

    ``name`` must appear verbatim in the directory listing (so case variants,
    8.3 short names and trailing-dot/space aliases do not resolve on Windows),
    must not be a symlink or junction, must be a regular file, and must resolve
    to a path directly inside the resolved dataset root.
    """
    entry = entries.get(name)
    if entry is None:
        return "file not found (exact name match required)"
    if _is_link_or_junction(entry):
        return "symlinks and junctions are not allowed"
    if not entry.is_file(follow_symlinks=False):
        return "not a regular file"
    try:
        resolved = (root_resolved / name).resolve(strict=True)
    except OSError as exc:
        return f"cannot resolve path: {exc}"
    if resolved.parent != root_resolved:
        return "resolves outside the dataset directory"
    return None


def verify_dataset(
    dataset_dir: str | Path,
    provenance: Mapping[str, Any],
    *,
    required_files: Sequence[str] = (),
    expected_columns: Mapping[str, Sequence[str]] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> VerificationReport:
    """Verify files in ``dataset_dir`` against a validated provenance record.

    Read-only: files are only opened for reading. For every file listed in
    ``provenance['files']`` this checks existence, canonical SHA-256, canonical
    byte size, and (where recorded) CSV columns, data-row counts, distinct ID
    counts, and JSON record counts. ``required_files`` must all be listed in the
    provenance record. ``expected_columns`` maps CSV file names to an
    independently specified schema (exact, ordered column names) that the file
    on disk must match, regardless of what the provenance record states.

    The directory is treated as frozen: every entry other than
    ``provenance.json`` and plain-file OS metadata (``OS_METADATA_FILENAMES``,
    reported in ``ignored_metadata_files``) must be listed. Any unlisted file,
    subdirectory, symlink, or junction is a failed ``unlisted_entry`` check and
    is also named in ``unlisted_files``. Listed files must match the directory
    listing exactly, must not be symlinks or junctions, and must resolve inside
    the dataset directory; links are never followed.
    """
    record = validate_provenance_record(dict(provenance))
    root = Path(dataset_dir)
    checks: list[VerificationCheck] = []

    if not root.is_dir():
        checks.append(
            VerificationCheck(str(root), "directory_exists", False, "directory not found")
        )
        return VerificationReport(
            dataset_dir=str(root),
            dataset_id=str(record["dataset_id"]),
            dataset_version=str(record["dataset_version"]),
            checks=tuple(checks),
        )

    root_resolved = root.resolve(strict=True)
    entries = _scan_entries(root)
    files: dict[str, dict[str, Any]] = record["files"]
    for req in required_files:
        checks.append(
            VerificationCheck(
                req,
                "listed_in_provenance",
                req in files,
                "" if req in files else "required file not listed in provenance",
            )
        )

    for name in sorted(files):
        entry = files[name]
        path = root_resolved / name
        problem = _entry_problem(root_resolved, entries, name)
        if problem is not None:
            checks.append(VerificationCheck(name, "exists", False, problem))
            continue
        checks.append(VerificationCheck(name, "exists", True))

        canon_hash, canon_bytes = canonical_sha256(path, chunk_size=chunk_size)
        _compare(checks, name, "sha256_canonical", entry["sha256_canonical"], canon_hash)
        _compare(checks, name, "canonical_bytes", entry["canonical_bytes"], canon_bytes)

        needs_csv = any(k in entry for k in ("columns", "num_rows", "num_distinct_ids"))
        if needs_csv:
            try:
                summary = summarize_csv(path, id_column=entry.get("id_column"))
            except (ProvenanceError, UnicodeDecodeError) as exc:
                checks.append(VerificationCheck(name, "csv_parse", False, str(exc)))
            else:
                if "columns" in entry:
                    _compare(checks, name, "columns", list(entry["columns"]), list(summary.columns))
                if "num_rows" in entry:
                    _compare(checks, name, "num_rows", entry["num_rows"], summary.num_rows)
                if "num_distinct_ids" in entry:
                    _compare(
                        checks,
                        name,
                        "num_distinct_ids",
                        entry["num_distinct_ids"],
                        summary.num_distinct_ids,
                    )

        if "num_records" in entry:
            key = entry.get("json_records_key")
            if not isinstance(key, str):
                checks.append(
                    VerificationCheck(name, "num_records", False, "json_records_key missing")
                )
            else:
                try:
                    observed = count_json_records(path, key)
                except (ProvenanceError, UnicodeDecodeError) as exc:
                    checks.append(VerificationCheck(name, "json_parse", False, str(exc)))
                else:
                    _compare(checks, name, "num_records", entry["num_records"], observed)

    for name, columns in (expected_columns or {}).items():
        problem = _entry_problem(root_resolved, entries, name)
        if problem is not None:
            checks.append(VerificationCheck(name, "expected_schema", False, problem))
            continue
        try:
            observed_cols = list(summarize_csv(root_resolved / name).columns)
        except (ProvenanceError, UnicodeDecodeError) as exc:
            checks.append(VerificationCheck(name, "expected_schema", False, str(exc)))
            continue
        _compare(checks, name, "expected_schema", list(columns), observed_cols)

    unlisted: list[str] = []
    ignored_metadata: list[str] = []
    for name in sorted(entries):
        if name in files or name == PROVENANCE_FILENAME:
            continue
        entry = entries[name]
        is_link = _is_link_or_junction(entry)
        if (
            name in OS_METADATA_FILENAMES
            and not is_link
            and entry.is_file(follow_symlinks=False)
        ):
            ignored_metadata.append(name)
            continue
        if is_link:
            kind = "unlisted symlink or junction"
        elif entry.is_dir(follow_symlinks=False):
            kind = "unlisted subdirectory"
        elif entry.is_file(follow_symlinks=False):
            kind = "unlisted file"
        else:
            kind = "unlisted non-regular entry"
        unlisted.append(name)
        checks.append(VerificationCheck(name, "unlisted_entry", False, kind))

    return VerificationReport(
        dataset_dir=str(root),
        dataset_id=str(record["dataset_id"]),
        dataset_version=str(record["dataset_version"]),
        checks=tuple(checks),
        unlisted_files=tuple(unlisted),
        ignored_metadata_files=tuple(ignored_metadata),
    )
