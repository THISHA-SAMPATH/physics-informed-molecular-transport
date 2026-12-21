# Milestone 7 — Ingestion of the Spot-On experimental data

Status: ingestion and descriptive summary complete. **No model has been fitted to real data.** No ground truth exists.

## 1. Data

* Source: Zenodo doi:10.5281/zenodo.834781 (CC BY 4.0), downloaded 2026-12-21 with user approval.
* Files:
  * `CSV_U2OS_NLS_ExpA_PAJF549.zip`: 59,384,396 bytes, md5 c8dd3b26… (matches the record).
  * `CSV_U2OS_H2B_ExpA_PAJF549.zip`: 63,423,799 bytes, md5 7f15af17… (matches the record).
* Location: `data/raw/spoton_834781/v1/` (git-ignored), together with the Zenodo API record `zenodo_record_834781.json`.
* Content: U2OS cells, PA-JF549, 561 nm excitation, nominal 100 Hz. Two proteins:
  * **Halo-3xNLS**, a free nuclear reporter: 83 cells.
  * **H2B-Halo-SNAP**, mostly chromatin-bound: 75 cells.
* Excitation regimes: stroboscopic 1, 2, 4 or 7 ms pulses per frame, or continuous; 12–20 cells each.

## 2. Loader (`src/data/spoton.py`)

* Reads directly from the zip; the archive is never modified.
* Parses the condition from each file name and maps rows to the project schema (track_id, frame, x, y, time).
* Validates with the existing `validate_trajectory_dataframe`.
* Units: x and y in µm (stated in the record); t in s. The rule **t = frame / 100 Hz** was checked on every row of all 158 files,
  with tolerance 1e-9 s, and it holds.
* **Frame-interval caveat:** the record gives the real ExpA interval as 9.5 ms + about 447 µs ≈ 9.95 ms. The CSV uses the nominal 10 ms.
  The loader keeps the data's t and exposes the stated value (`STATED_EXPA_INTERVAL_S`). The 0.5% difference changes
  D estimates by about 0.5%, which is negligible next to the effects below, but it must be stated in any result.
* Tests: `tests/test_spoton_loader.py` (4 tests, on a synthetic archive with the same layout).

## 3. Descriptive summary (`examples/m7_spoton_ingest_summary.py`)

Output: `results/m7_spoton_ingest_v1/` (`per_cell.csv`, `summary.csv`, `provenance.json`). Medians over cells:

| Protein | Excitation | Cells | Tracks | ≥ 10 pts | ≥ 20 pts | MSD(1 frame) µm² | σ²_lag1 µm² (σ nm) |
|---|---|---|---|---|---|---|---|
| H2B | 1 ms | 17 | 110,834 | 5,114 | 1,578 | 0.0338 | 0.0021 (46) |
| H2B | 2 ms | 15 | 143,468 | 9,830 | 3,824 | 0.0358 | 0.0027 (52) |
| H2B | 4 ms | 15 | 185,143 | 16,052 | 7,042 | 0.0335 | 0.0029 (53) |
| H2B | 7 ms | 16 | 175,682 | 14,514 | 6,854 | 0.0240 | 0.0020 (44) |
| H2B | cont | 12 | 100,192 | 9,740 | 4,963 | 0.0215 | 0.0018 (43) |
| NLS | 1 ms | 18 | 237,978 | 1,362 | 220 | 0.4121 | 0.0053 (73) |
| NLS | 2 ms | 20 | 274,623 | 2,307 | 441 | 0.3935 | 0.0031 (56) |
| NLS | 4 ms | 15 | 182,315 | 2,463 | 616 | 0.3226 | 0.0016 (41) |
| NLS | 7 ms | 15 | 390,110 | 6,427 | 1,906 | 0.2626 | 0.0012 (34) |
| NLS | cont | 15 | 261,033 | 4,118 | 1,302 | 0.2283 | **−0.0011** (—) |

σ²_lag1 = −⟨Δ_kΔ_{k+1}⟩/2 per axis, from consecutive increments only. It estimates σ² only for Brownian motion without blur.

Observations:

1. **Most "tracks" are single localisations** (median length 1). Usable lengths: about 55,000 H2B and about 17,000 NLS tracks with ≥ 10 points.
   Short tracks dominate, which is exactly the regime Milestones 3–4 identified as fragile.
2. The median fraction of gapped increments per cell is 0. MTT allowed a 1-frame blink; gaps exist but are rare.
3. **H2B:** σ_lag1 is stable at about 43–53 nm across excitation regimes, as expected if its lag-1 covariance is dominated by
   static localisation noise. MSD(1) is small but not 4σ²: H2B data are a bound/free mixture.
4. **NLS shows a systematic trend with excitation length.** MSD(1) falls from 0.41 to 0.23 µm², and the lag-1 covariance rises
   from −0.0053 to +0.0011 µm², changing sign under continuous excitation. Localisation noise alone predicts a negative,
   excitation-independent lag-1 covariance. **Motion blur** (position averaged over the exposure) predicts both effects
   for fast molecules: it lowers the apparent step variance and adds a positive lag-1 covariance that grows with
   exposure. H2B, which is slow, shows neither trend. This is consistent with blur, but not proven: other causes include
   photophysics and selection of slower molecules by out-of-focus loss.

## 4. Consequences

* **The project's likelihoods have no motion-blur term.** For fast molecules (NLS), the noise model σ²B is misspecified, and
  σ cannot be read from the lag-1 covariance. Fitting the current models to NLS data would mix the blur and noise artefacts
  studied in Milestones 3–4 with a third, unmodelled one.
* Blur-aware Gaussian likelihoods for Brownian motion exist (Berglund 2010, R2). From memory, the increment covariance then gains a
  blur coefficient R, which depends on the exposure profile. The exact form **must be verified against R2** before
  implementation.
* The excitation series (1 → 7 ms → continuous, same protein and camera) is a natural blur experiment, and an
  internal-consistency test is available without ground truth: a blur-aware estimator should give the same D for NLS across
  excitation regimes, and the current estimator should not. This is a candidate Milestone 8 analysis.
* H2B gives a **descriptive** static-noise scale of about 45–50 nm under the no-blur Brownian assumption. It is not a calibration,
  for two reasons: chromatin moves, and H2B includes free molecules.

## 5. Limitations

* Two proteins, one dye, one frame rate. ExpB (frame-rate series) was not downloaded.
* Track selection by the original MTT tracking (max D 20 µm²/s, blinking 1 frame) shapes the data. Fast or long jumps may be
  missing, and the selection is not reversible from these files.
* 2D projection of 3D nuclear motion; out-of-focus loss shortens tracks of fast molecules preferentially.
* Loading through the project validator is slow: about 8 min for 158 files. Acceptable for now.

## 6. Reproduction

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_spoton_loader.py
.\.venv\Scripts\python.exe examples\m7_spoton_ingest_summary.py --data-dir data\raw\spoton_834781\v1 --out results\m7_spoton_ingest_check
```
