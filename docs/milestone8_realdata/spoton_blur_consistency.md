# Milestone 8 — Real-data analysis: is the Spot-On excitation dependence motion blur?

Status: complete for the ExpA NLS/H2B subset. **Main result is negative:** motion blur does not explain the
excitation dependence. Selection effects dominate D estimates on these data. No ground truth; no biological claims.

## 1. Motion-blur model (verified source)

Berglund, *Phys. Rev. E* 82, 011917 (2010). The equations below were read from the NIST full-text copy
(tsapps.nist.gov, pub_id 905460); the text was extracted from the PDF streams, and glyphs were garbled but readable.

* Eq. 6: the observed position is the shutter-weighted average of the true position over the frame, plus Gaussian noise of variance σ².
* Eq. 8, regular frames, per axis:
  * ⟨Δ_k²⟩ = 2DΔt − 2(2DRΔt − σ²);
  * ⟨Δ_kΔ_{k±1}⟩ = 2DRΔt − σ²;
  * zero beyond lag 1.
* Eq. 10: R = (1/Δt)∫₀^Δt S(t)[1 − S(t)] dt, with S the cumulative illumination fraction. R = 1/6 for uniform illumination, and 0 ≤ R ≤ 1/4.

Derived here and tested:

* **A single rectangular pulse of length τ** gives R = τ/(6Δt), wherever the pulse sits in the frame.
* **Gapped tracks:** Cov = diag(2Dδ_k) + (σ² − 2DRΔt)B. This reduces to Eq. 8 for unit gaps.
* **Consequence:** blur enters only through c = σ² − 2DRΔt.
  * In the interior, the blur-aware and no-blur likelihoods give the same D̂.
  * They differ only when c < 0 (positive lag-1 covariance). There the no-blur model's σ ≥ 0 constraint binds and biases D̂ low.
  * The covariance-based estimator D_CVE = (m₂ + 2m₁₁)/(2Δt) (Vestergaard et al. 2014, R3) is blur-invariant.

Implementation: `src/physics/motion_blur.py`. Tests: `tests/test_motion_blur.py`, 4 tests against a simulation that
averages position within each frame (200 sub-steps). They check:

* Eq. 8 within 5 SE plus the discretisation error, for regular and gapped frames;
* that the CVE is unbiased;
* that the no-blur MLE is biased low (median D̂/D < 0.9) when blur dominates.

## 2. Test on real data

Script: `examples/m8_spoton_blur_consistency.py`. Output: `results/m8_spoton_blur_v1/`. Data: Milestone 7.

Prediction if blur explains the excitation dependence:

* the CVE D is the same across excitation regimes;
* the implied σ² = c + 2DRΔt is non-negative and does not grow with pulse length.

R values: R = τ/(6 × 0.01 s) for τ = 1, 2, 4 and 7 ms. For continuous excitation, τ is taken as the 9.5 ms exposure.

Method: the cell is the unit of analysis. Per cell, consecutive increments are pooled from tracks with ≥ 3 or ≥ 10 points.
Medians are taken over cells, with 95% bootstrap CIs over cells (2,000 resamples, seed 20261224), plus a Spearman trend test
against pulse length.

Halo-3xNLS (free nuclear reporter), D in µm²/s:

| Excitation | Cells | D_MSD1 (≥3) | **D_CVE (≥3)** | σ²_blur µm² (≥3) | D_CVE (≥10) |
|---|---|---|---|---|---|
| 1 ms | 18 | 9.24 [8.69, 9.97] | **8.60** [8.19, 9.52] | 0.0082 | 2.46 [1.81, 3.02] |
| 2 ms | 20 | 8.95 [8.77, 9.10] | **8.55** [8.34, 8.68] | 0.0091 | 2.53 [2.36, 3.00] |
| 4 ms | 15 | 7.12 [6.39, 7.62] | **6.86** [6.41, 7.46] | 0.0111 | 1.84 [1.40, 2.22] |
| 7 ms | 15 | 5.44 [5.11, 6.00] | **5.48** [5.14, 5.93] | 0.0145 | 1.27 [1.16, 1.59] |
| cont | 15 | 4.98 [4.53, 6.16] | **5.12** [4.54, 6.16] | 0.0154 | 1.34 [1.10, 1.51] |

Spearman ρ (cells) of D_CVE against pulse length: −0.81 (≥3 points, p < 1e-4), −0.56 (≥10 points, p < 1e-4).

H2B-Halo-SNAP (mostly bound), D_CVE (≥10 points): 0.16, 0.22, 0.22, 0.16, 0.16. ρ = −0.09, p = 0.45, no trend.
With ≥ 3 points: 0.45 → 0.32, ρ = −0.38, p = 0.0007; this subset includes more of the free H2B fraction.
σ²_blur for H2B is stable at about 0.002–0.004 µm² (about 45–60 nm).

## 3. Interpretation

1. **Blur is not the explanation (negative result).**
   * The blur-invariant D_CVE falls by about 40% from 1 ms to continuous excitation, almost as much as the naive D_MSD1.
   * Under the blur model, the implied static noise grows with pulse length (σ ≈ 90 → 124 nm). That is opposite to the
     photon-count expectation, so the model "free Brownian + blur + constant noise" is inconsistent with these data.
2. **Selection effects dominate.**
   * Requiring ≥ 10 instead of ≥ 3 points lowers the NLS D_CVE by about 3.5× in every regime.
   * Longer tracks are preferentially slow molecules: in 2D imaging of 3D motion, fast molecules leave the focal depth sooner.
     This selection is not reversible from per-track data alone.
   * A plausible, **untested** explanation for the excitation trend: longer exposure spreads a fast molecule's photons over
     more pixels, so fast molecules are less often detected or linked and the tracked population shifts to slower molecules.
     These data cannot separate this from photophysical differences.
3. **H2B behaves as expected for a mostly static species.** There is no excitation trend among its longer tracks, and the
   apparent noise is stable. Its lag-1 statistics are dominated by static noise.

## 4. Consequences for the project

* Per-track mechanistic inference — including any identifiability-aware interval (gap G5) — is valid **conditional on the
  selected track**. On these data, population-level D depends more on the selection rule (track length, excitation)
  than on the noise and blur corrections the project has been refining. A G5-type method must report this explicitly, and it
  cannot by itself deliver unbiased population estimates.
* Spot-On nuclear data (fast 3D diffusion, very short tracks) are a **poor match** to the project's 2D intracellular-transport
  question. D2 (vesicle transport, about 60 ms frames, longer tracks, directed segments) is the better real-data test.
* The blur model is still needed: for any fast species the no-blur model's σ ≥ 0 constraint biases D̂ (shown in simulation).

## 5. Limitations

* One dye, one nominal frame rate, two proteins. ExpB (frame-rate series) is not analysed.
* The CVE assumes free Brownian motion per axis. NLS may include transient binding (non-Brownian), which is not modelled.
* R for "cont" assumes illumination only during the 9.5 ms exposure.
* The MTT tracking settings (max D 20 µm²/s, 1-frame blinking) constrain which displacements exist.
* Cell-level bootstrap CIs treat cells as exchangeable within a regime. Replicate days are not modelled separately.
* Defocalisation and detection models (as in Spot-On) were not implemented; their published details were not verified here.

## 6. Reproduction

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_motion_blur.py
.\.venv\Scripts\python.exe examples\m8_spoton_blur_consistency.py --data-dir data\raw\spoton_834781\v1 --out results\m8_spoton_blur_check
```

Runtime about 9 min (544 s), dominated by loading.
