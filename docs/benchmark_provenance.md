# Benchmark Provenance: Randomized Synthetic SPT Benchmark v1

This document describes the provenance, integrity checks and reproducibility
status of `data/synthetic/randomized_reconstruction_20261216/` (version **v1**).
It is a synthetic benchmark; nothing here implies biological validation.

## 1. Files

| File | Content | Role |
| --- | --- | --- |
| `trajectories.csv` | `track_id, frame, x, y, time` (23,624 rows, 500 tracks) | Observable model input |
| `ground_truth.json` | Per-track mechanism, parameters, seed, switching states, realized CTRW jumps | Ground truth (never a model input) |
| `ground_truth_summary.csv` | Flat per-track ground-truth summary (500 rows) | Ground truth (never a model input) |
| `manifest.json` | Original minimal manifest (master seed, counts, ranges, units) | Original metadata, unmodified |
| `provenance.json` | Checksums, schema, known facts, missing information, reproducibility status | Provenance sidecar added in Stage A |

The four original files are preserved byte-for-byte. `provenance.json` is a
separate sidecar so that the original `manifest.json` and its checksum stay
unchanged.

## 2. Three levels of reproducibility

| Level | Meaning | Status for v1 |
| --- | --- | --- |
| Procedure reproducibility | Regenerate the dataset from `master_seed` and the documented sampling procedure | **Not reproducible.** The seed-derivation and parameter-sampling procedures are lost. |
| Track-level replay reproducibility | Re-simulate each track from its recorded per-track seed and parameters | **Established in the Stage A verification environment** for all discrete realizations and both ground-truth files |
| Bitwise coordinate reproducibility | Identical float64 `x`, `y` values | **Partial in the Stage A verification environment:** 475/500 tracks bit-identical; max difference ≈ 6.7e-16 µm |

Details (from the Stage A audit on Windows 11, Python 3.12.4, NumPy 2.5.5,
pandas 3.1.2; see `provenance.json` → `verification_environment`):

- The 25 non-identical tracks are 23 confined (OU) and 2 directed tracks. For
  23 of them, changing a single intermediate value by one unit in the last
  place reproduces the stored coordinates exactly: for confined tracks either
  the OU decay factor `exp(-κΔt)` or the derived innovation standard deviation
  `sqrt((D/κ)·(-expm1(-2κΔt)))`; for directed tracks the drift's `cos` or `sin`
  value. The `expm1` result itself was not perturbed in this test. This is
  consistent with a floating-point
  math-library difference between the unknown generation platform and the
  verification platform. It is an inference, not an established cause.
- These numbers describe one verification environment only and must not be
  generalized to other platforms or library versions.
- The Stage A replay used an ad-hoc in-memory audit script. Since Phase 5.5 the
  track-level and coordinate comparisons can be re-run with the repository
  command `replay --verify` (section 6). The one-ULP perturbation analysis above
  is not part of that command and remains an audit inference.

## 3. Missing information

The following cannot be recovered from the repository and must not be invented:

1. The original generator script.
2. How per-track seeds were derived from `master_seed` 20261216 (five common
   NumPy seeding schemes were tested; none reproduced any recorded seed).
3. The sampling distributions, exact bounds and draw order for every physical
   parameter, observation length and noise level. `provenance.json` lists only
   the *observed* minima and maxima of the realized tracks, explicitly labelled
   as empirical bounds.
4. Switching initial state probabilities. They are not recorded. The
   simulator default (uniform) reproduces all 100 recorded state paths, but
   this is consistency, not identification: in the Phase 5.4 investigation a
   non-uniform (0.6, 0.4) distribution also reproduced 89/100 paths. Replay
   therefore treats uniform as an explicit, reported assumption (section 6).
   The state index order is likewise not recorded separately; replay assumes
   the key order of `state_definitions`.
5. The original generation environment and time. The Git commit time of
   `d3d79fd` (2026-12-16T08:53:30+00:00) is a commit time, not a generation time.

## 4. Canonical checksums

Git is configured with `core.autocrlf=true` on the current Windows machine, so
the committed blobs contain LF line endings while working-tree files contain
CRLF. Raw-byte SHA-256 values are therefore machine-dependent.

The **canonical SHA-256** hashes the raw bytes after replacing every `CRLF`
pair with `LF` (lone `CR` bytes are kept). Files are streamed in 1 MiB blocks;
a `CR` at the end of a block is held back so CRLF pairs split across blocks are
handled identically. For these LF-committed text files the canonical SHA-256
equals the SHA-256 of the committed Git blob.

| File | Canonical SHA-256 | Canonical bytes |
| --- | --- | --- |
| `ground_truth.json` | `fbdee0ec5eb5f68e63a456a4e007be5c01abd986307af6fa56ea504ecd4e646b` | 561,774 |
| `ground_truth_summary.csv` | `6c88bc00380eab9c2393112fd39d34c175c7009ce12a8717f9987f6442dcefd7` | 63,552 |
| `manifest.json` | `844197358871fb8509feb6ef7d33973fcc871ae94eaa71d8c75f075a629720a1` | 433 |
| `trajectories.csv` | `db2ee858fe17d54d7524923dfc5f2c1435c5d1e8c0962b6f2a3c5bd9adb557db` | 1,382,861 |

## 5. Read-only tools

All commands only open files for reading and print to stdout/stderr. There is
no generate, output-file, force or overwrite option. `replay --verify` is
described in section 6.

```powershell
# Print canonical and raw (local) checksums, sizes, CSV columns/rows, JSON record counts.
.\.venv\Scripts\python.exe scripts\randomized_benchmark.py hash `
    --dataset data\synthetic\randomized_reconstruction_20261216

# Verify the dataset against provenance.json and the expected v1 schemas.
.\.venv\Scripts\python.exe scripts\randomized_benchmark.py verify `
    --dataset data\synthetic\randomized_reconstruction_20261216
```

`verify` checks, for each file listed in `provenance.json`: existence,
canonical SHA-256, canonical byte size, CSV columns, data-row counts and
distinct `track_id` counts, and JSON record counts. It also checks that the
four required v1 files are listed and that `trajectories.csv` and
`ground_truth_summary.csv` match the expected column schemas defined in
`src/data/provenance.py`. Exit codes: `0` passed, `1` verification failed,
`2` invalid input. Success looks like `Result: PASSED (N/N checks passed)`.

`verify` checks integrity and schema only. It does not replay or regenerate
the simulation.

### Strict behaviour

- **Frozen directory.** Every directory entry except `provenance.json` must be
  listed in `provenance.json`. Any unlisted file, subdirectory (empty or not),
  symlink, or junction is a failed `unlisted_entry` check. The only exception
  is plain-file OS metadata (`.DS_Store`, `Thumbs.db`, `desktop.ini`), which
  is reported as a `NOTE` and neither hashed nor failed; the same names as
  directories or links still fail.
- **Exact names.** A listed name must appear verbatim in the directory
  listing, so case variants, Windows 8.3 short names and trailing-space or
  trailing-dot aliases do not match.
- **Safe names.** `provenance.json` is rejected (exit code `2`) if a file name
  is empty, `.`/`..`, contains a path separator, `:`, another Windows-invalid
  character or a control character, has leading/trailing whitespace or a
  trailing dot, is a Windows reserved device name with or without an
  extension (e.g. `NUL`, `con .csv`, `COM1.json`), or differs from another
  listed name only by case.
- **No links.** Listed files must be regular files, not symlinks or junctions,
  and must resolve inside the dataset directory. Links are never followed.
- **Strict JSON.** Duplicate JSON object keys at any nesting level are
  rejected (exit code `2`); Python's `json` module would otherwise keep the
  last value silently. Field types (`dataset_id`, `dataset_version`, `format`,
  `columns`, `id_column`, `json_records_key`) are validated.
- **`hash` is strict too.** It refuses (exit code `2`) to describe a directory
  containing subdirectories, symlinks, junctions or unsafely named files, and
  reports skipped OS metadata files on stderr.

### Side effects outside the dataset

Both commands only open dataset files for reading. However, the script imports
`src.data`, which imports pandas and matplotlib; Python may therefore write
`__pycache__` bytecode under `src/` (git-ignored) and matplotlib may create its
font cache in the user profile. Set `PYTHONDONTWRITEBYTECODE=1` to suppress
bytecode files. `replay` additionally runs `git --no-optional-locks rev-parse`
and `git --no-optional-locks status` (read-only; the index is not refreshed).

## 6. Replay verification (`replay --verify`)

```powershell
.\.venv\Scripts\python.exe scripts\randomized_benchmark.py replay --verify `
    --dataset data\synthetic\randomized_reconstruction_20261216
# Options: --atol <float> (default 1e-12, recorded coordinate units)
#          --require-bit-exact (fail unless every track is bit-exact)
```

### Method

1. Run the strict `verify` checks (section 5). If they fail, replay is not run
   (exit `1`).
2. Load `ground_truth.json` strictly. Duplicate JSON keys, duplicate track
   IDs, a `num_tracks` count that differs from the records, or a record whose
   keys differ from the v1 schema are errors.
3. Parse `trajectories.csv` with the `csv` module and `int()`/`float()`, never
   pandas float parsing, so each stored decimal maps to its stored double.
   Non-finite values, malformed numbers and wrong headers are errors.
4. Rebuild each track's `SimulationConfig` from its own record only
   (`src/simulation/replay.py: config_from_ground_truth`). Every replay input
   must be present, finite and correctly typed. Fields that belong to another
   motion class must be null. Nothing falls back to a simulator default; for
   example a missing `direction_angle` or `confinement_center` is an error,
   not 0. Units must be recorded strings and are never inferred.
5. Regenerate each track independently with the public
   `simulate_trajectory(config, track_id=...)`, which uses the recorded
   per-track seed directly. The master seed is not used.
6. Compare in memory:
   - the full rebuilt ground-truth record with the stored record, with
     discrete realizations (`state_labels`, `realized_details`) reported
     separately from other metadata;
   - the row count against `num_observations`;
   - frame numbers and timestamps (exact);
   - `x`, `y` coordinates (bit patterns, absolute error, ULP distance).

### Per-track outcomes

| Outcome | Meaning |
| --- | --- |
| `bit_exact` | All discrete checks match and every coordinate has the identical IEEE-754 bit pattern. |
| `within_tolerance` | All discrete checks match and max absolute coordinate error ≤ `atol`, but at least one coordinate differs bitwise (including `+0.0` vs `-0.0`). Never reported as bit-exact. |
| `mismatch` | Any discrete or metadata difference, wrong row count, frames or timestamps differ, or error > `atol`. |
| `error` | Malformed or incomplete record, no stored observations, or parameters rejected by the simulator. |

Exit codes:
- `0`: no mismatch and no error. Tolerance matches are allowed unless
  `--require-bit-exact` is given.
- `1`: provenance verification failed, a mismatch, observation-only track IDs,
  or a tolerance match under `--require-bit-exact`.
- `2`: invalid input or any per-track error. The existing `hash` and `verify`
  exit codes are unchanged.

### Tolerance and reported metrics

The default `atol = 1e-12` (in the recorded coordinate units, µm for v1) is an
absolute tolerance. It was set after the Stage A replay observed differences
≤ 6.7e-16 µm, so it is justified by an error budget rather than by fitting:
- With at most 60 frames, an ulp-level difference in a per-track constant
  (drift component, OU decay or innovation scale) accumulates to roughly
  60 · |v·Δt| · 2.2e-16 ≲ 1e-15 µm, giving about 1000× headroom.
- 1e-12 µm is about 1e-10 of the smallest localization-noise standard
  deviation (0.0101 µm), far below any physically meaningful scale.

The report gives, per class and overall, the counts of each outcome and the
maximum, median and 95th percentile (linear interpolation) of the per-track
maximum absolute error. It also reports the maximum ULP distance and the
maximum error divided by that track's localization-noise standard deviation.
ULP distance is diagnostic only and never a pass criterion, because it depends
on scale and is inflated for coordinates near zero.

A tolerance match is *consistent with* floating-point variation between
platforms or maths libraries. Replay does not prove that cause.

### Assumptions (reported in every applicable result)

- Switching initial-state probabilities: not recorded; replayed with an
  explicit uniform `1/n_states`, the current simulator default (100 v1
  tracks).
- Switching state order: the key order of `state_definitions` (100 v1 tracks).

### Environment

The report prints the current replay environment:
- Python, NumPy and pandas versions, platform and machine;
- the Git commit;
- the Git working-tree status of `src/simulation`;
- LF-normalized SHA-256 hashes of every `src/simulation/*.py` file.

The original generation environment is not recorded and is reported as
unknown. The `verification_environment` in `provenance.json` describes the
Stage A audit machine, not the generation machine. `src/simulation/replay.py`
lives in `src/simulation`, so it appears in the hash list and in the
working-tree status. The generation-relevant files are `config.py`,
`models.py`, `simulator.py` and `ground_truth.py`.

### Phase 5.5 result (this machine only)

Environment: Windows-11-10.0.26300-SP0, Python 3.12.4, NumPy 2.5.5,
pandas 3.1.2, commit `23cd252`.
- Provenance verification passed 25/25.
- Coordinates: bit-exact 475/500, within tolerance 25/500 (23 confined,
  2 directed; max absolute error 6.661e-16 µm, max error/σ_loc 5.4e-14),
  mismatch 0/500, error 0/500.
- All discrete realizations and ground-truth records match.

The bit-exact count is platform-dependent and must not be generalized.

### What replay agreement does and does not establish

It establishes that the stored synthetic data are consistent with the
*current* simulator implementation given the recorded per-track seeds and
parameters. It does not establish:
- physical validity of the motion models;
- biological validity;
- any scientific advantage of a downstream method;
- that the simulator source has not changed in a way that happens to leave
  these tracks unchanged.

The master-seed-to-track-seed derivation and the original parameter sampling
distributions remain unrecoverable (section 3), so replay is track-level
reproducibility, not procedure reproducibility.

## 7. Limitations

- Bitwise results depend on platform math libraries and NumPy random-stream
  stability across versions. Only one replay environment has been checked.
- `SwitchingParams` always re-normalizes transition-matrix rows
  (`matrix / row_sums`). If a recorded matrix's rows do not sum to exactly
  1.0 in floating point, the public API cannot replay with the recorded matrix
  exactly. Replay reports such a track as a `mismatch` with an explicit reason
  rather than hiding it. This does not affect v1: re-normalizing its 2×2
  matrices changes no bits.
- Replay compares against the current `src/simulation` code. It cannot by
  itself show that this code equals the code used at generation. The source
  hashes in the report make later changes detectable.
- Link and alias checks cover symlinks, junctions, case variants and
  whitespace/dot aliases. Hard links and other NTFS reparse points (for
  example cloud-storage placeholders) are not detected; a hard-linked file is
  verified by its content like any regular file. Checks and reads are not
  atomic, so a concurrent modification during verification is not excluded.
- The benchmark contains no missing frames and only mild localization noise
  relative to step sizes; it does not by itself test those robustness axes.
- `data/synthetic/*` is listed in `.gitignore`; the dataset files were added
  with `git add -f`, and `provenance.json` would need the same.
