# Milestone 11–12 — Development-grid runner: smoke run and cost estimate

Status: the infrastructure is tested. **The smoke run is a pipeline and timing check, not a result.** It used 2 tracks per cell,
so no coverage claim is possible from it.

## Code

* `src/simulation/blurred.py`: drift-diffusion with a rectangular-shutter blur (sub-frame averaging), the Berglund Eq. 6
  model. Tested against the gapped blur covariance and the drift mean (`tests/test_motion_blur.py`).
* `examples/m12_dev_grid.py`: 360 cells, matching spec §6:
  * brownian 80 = 5 n × 4 x × 2 gaps × 2 R;
  * directed 160 (adds 2 Pe);
  * confined 120 = 5 n × 4 x × 3 κΔt × 2 gaps, with R = 0 only.
* All 7 methods run on the same simulated track; truth is attached only for scoring.
  * Seeds: SeedSequence([20261225, cell, track]).
  * One shard per cell, written atomically, with a `.done.json` marker; completed cells are skipped on rerun.
  * D is drawn log-uniform in [0.05, 1] µm²/s, with Δt = 0.05 s and σ = √(x D Δt).
  * Directed speed: v = 2 Pe √(D/((n−1)Δt)).
  * Gapped tracks drop each interior frame with probability 0.2.
* `examples/m12_summarise.py`: per class × method and per cell.
  * Coverage of identified intervals with a Wilson CI, and misses split into below/above the truth.
  * Category rates.
  * **`coverage_reported`**, which also scores one-sided outputs, so that a method cannot gain coverage by abstaining.
* `tests/test_m12_dev_grid.py`, 4 tests: Wilson values, scoring of one-sided outputs, grid shape, seeding and noise.

## Smoke run (`results/m12_dev_grid_smoke_v1/`, 2 tracks/cell, 720 tracks, 3 workers, 1,908 s)

Checks that passed:

* No exceptions.
* For brownian tracks, full_known and abl_noreml give identical intervals: REML has no effect without a mean design.
* All one-sided outputs are open at the lower D bound.
* The plain profile's confined misses lie above the truth, and their rate rises with x and κΔt (0 → 0.90 at x = 3,
  κΔt = 1). This reproduces the Milestone 3 mechanism.

Indicative coverages (n = 80–320 tracks per class × method; per-cell n = 2): the plain profile is 0.61 on confined,
0.78 on directed and 0.88 on brownian; full_known is 0.94–0.96.
**These are not results.** They only show that the pipeline produces the expected qualitative pattern. The blur ablation
(0.69–0.71, all misses below the truth) shows that blur matters whenever R = 1/6.

Note on the oracle: `full_known` uses the true σ. It is an upper reference, not a deployable method. `full_ext` (σ_ext =
truth, log-sd 0.2) is closer to practice. Misspecified σ_ext must be added before any claim about deployability.

## Cost

* Measured: 7.8 CPU-s per track for all 7 methods together. Confined tracks take 85% of the time (about 22 CPU-s each).
* One track per cell across the grid costs about 0.78 CPU-h.

| Tracks per cell | CPU-h | Laptop, 3 workers | Colab free (2 vCPU) | Kaggle CPU (4 vCPU) |
|---|---|---|---|---|
| 50 | 39 | about 13 h | about 20 h | about 10 h |
| 100 | 78 | about 26 h | about 39 h | about 20 h |
| 200 | 156 | about 53 h | about 78 h | about 40 h |

* Cloud times assume the vCPU counts typically offered; they were not verified for this account.
* Sessions are capped at about 12 h, so cloud runs need the resume mechanism and shards saved to Drive or Kaggle output.
* At 100 tracks per cell, the per-cell Wilson half-width at 0.95 coverage is about ±0.045.

## Before the full development run

1. Add misspecified-σ_ext variants (×0.5, ×2) on a subset (spec §2/§5).
2. Add the percentile and basic bootstrap baselines (spec §4). At B = 200 they are about 200× the cost of one fit, so they
   run only on a subset of cells.
