# Real-data tests R1 and R2: results

Run and scored once on 2026-12-23 under the frozen rules (`specification.md`, `code_freeze.json`). Scores: `scores/`. Ranges are 95% limits from resampling recordings (R1) or movies (R2).

## Summary

* **R1, real bead with known D:** at low noise (as recorded, and x = 0.3) all four methods pass. At high noise (x = 2) **none passes**. The verdicts are the same with the theoretical D (R1b holds).
* **R2, particles in cells:** in yeast the crossed halves agree as often as the criterion requires. In HeLa cells they disagree too often: the verdict is **too narrow** in both groups.
* In all four cell groups the two halves of a track differ more than the crossed control, so the apparent D changes along the track. A single D per track does not describe these data fully.

## R1. Trapped bead, every 300 us (main)

18 recordings, 360 tracks at each of 15, 45 and 90 points. "Informative" means D is known within a factor of 10. x = 0.3 and x = 2 contain **added simulated noise**; only "as recorded" is fully real.

| Noise x | Method | Coverage, all tracks | Informative | Coverage, informative | Pass | Pass with theoretical D |
|---|---|---|---|---|---|---|
| as recorded | Profile | 0.969 (0.960 to 0.978) | 715 of 1080 | 0.965 (0.951 to 0.979) | yes | yes |
| as recorded | Wald | 0.963 (0.956 to 0.970) | 864 of 1080 | 0.962 (0.950 to 0.974) | yes | yes |
| as recorded | Bayes | 0.965 (0.956 to 0.974) | 695 of 1080 | 0.958 (0.944 to 0.973) | yes | yes |
| as recorded | Union | 0.969 (0.960 to 0.978) | 663 of 1080 | 0.968 (0.955 to 0.982) | yes | yes |
| 0.3 | Profile | 0.947 (0.934 to 0.958) | 727 of 1080 | 0.955 (0.939 to 0.966) | yes | yes |
| 0.3 | Wald | 0.964 (0.951 to 0.974) | 838 of 1080 | 0.959 (0.948 to 0.969) | yes | yes |
| 0.3 | Bayes | 0.945 (0.935 to 0.955) | 613 of 1080 | 0.954 (0.937 to 0.970) | yes | yes |
| 0.3 | Union | 0.951 (0.938 to 0.961) | 682 of 1080 | 0.953 (0.937 to 0.966) | yes | yes |
| 2 | Profile | 0.930 (0.918 to 0.943) | 124 of 1080 | 0.798 (0.731 to 0.861) | **no** | no |
| 2 | Wald | 0.897 (0.879 to 0.915) | 216 of 1080 | 0.630 (0.571 to 0.688) | **no** | no |
| 2 | Bayes | 0.971 (0.962 to 0.980) | 33 of 1080 | - | **no** | no |
| 2 | Union | 0.949 (0.940 to 0.959) | 109 of 1080 | 0.771 (0.699 to 0.841) | **no** | no |

* At x = 2 the few confident answers are often wrong: 0.80 for the profile, 0.77 for the union, 0.63 for Wald. Intervals are mostly too high. This repeats, on real bead motion, the weakness found in E2.
* We expected the profile to do worst at x = 2. **Wald did worse.**
* Bayes fails at x = 2 because only 33 intervals were informative (100 required), not because of its coverage, which was 0.971 over all tracks. It rarely gives a confident answer there; whether those are reliable is not known.
* With low noise Wald gives the narrowest intervals (mean clipped width in ln D 1.92, against 3.80 for the profile, as recorded).

### Every 100 us (secondary, no criterion attached)

| Noise x | Method | Coverage, all tracks | Informative | Coverage, informative | Pass | Pass with theoretical D |
|---|---|---|---|---|---|---|
| as recorded | Profile | 0.900 (0.878 to 0.922) | 478 of 540 | 0.906 (0.881 to 0.931) | **no** | yes |
| as recorded | Wald | 0.907 (0.881 to 0.930) | 508 of 540 | 0.904 (0.875 to 0.927) | **no** | no |
| as recorded | Bayes | 0.885 (0.859 to 0.907) | 480 of 540 | 0.883 (0.854 to 0.909) | **no** | yes |
| as recorded | Union | 0.900 (0.878 to 0.922) | 455 of 540 | 0.901 (0.875 to 0.927) | **no** | yes |
| 0.3 | Profile | 0.959 (0.941 to 0.976) | 480 of 540 | 0.958 (0.937 to 0.977) | yes | yes |
| 0.3 | Wald | 0.961 (0.944 to 0.976) | 506 of 540 | 0.958 (0.940 to 0.975) | yes | yes |
| 0.3 | Bayes | 0.952 (0.930 to 0.970) | 461 of 540 | 0.950 (0.926 to 0.970) | yes | yes |
| 0.3 | Union | 0.963 (0.946 to 0.980) | 461 of 540 | 0.961 (0.940 to 0.980) | yes | yes |
| 2 | Profile | 0.959 (0.943 to 0.974) | 304 of 540 | 0.961 (0.936 to 0.981) | yes | yes |
| 2 | Wald | 0.920 (0.900 to 0.939) | 326 of 540 | 0.887 (0.852 to 0.917) | **no** | no |
| 2 | Bayes | 0.963 (0.944 to 0.980) | 281 of 540 | 0.968 (0.949 to 0.985) | yes | yes |
| 2 | Union | 0.970 (0.956 to 0.983) | 237 of 540 | 0.954 (0.929 to 0.976) | yes | yes |

As recorded, coverage is only 0.885 to 0.907, and all misses are intervals that are too low. Smoothing by the position detector would have this effect and was named as a risk in the specification, but **this cause was not tested**.
The as-recorded verdict here depends on which reference D is used, so it should not be quoted without that remark.

## R2. Split tracks in living cells

### Union (main)

| Group | Tracks | Normal halves disagree | Crossed halves disagree | Expected e | R2a | Normal minus crossed | D changes (R2b) | Empty, normal / crossed |
|---|---|---|---|---|---|---|---|---|
| HeLa, 40 nm | 1360 | 0.076 (0.060 to 0.090) | 0.054 (0.042 to 0.067) | 0.015 | too narrow | 0.021 (0.006 to 0.037) | yes | 0.116 / 0.092 |
| HeLa, 50 nm | 760 | 0.116 (0.089 to 0.143) | 0.074 (0.051 to 0.097) | 0.015 | too narrow | 0.042 (0.012 to 0.075) | yes | 0.050 / 0.043 |
| Yeast, 40 nm | 400 | 0.092 (0.060 to 0.128) | 0.043 (0.025 to 0.062) | 0.015 | consistent | 0.050 (0.022 to 0.080) | yes | 0.043 / 0.045 |
| Yeast, 50 nm | 400 | 0.098 (0.072 to 0.120) | 0.028 (0.010 to 0.048) | 0.015 | consistent | 0.070 (0.050 to 0.090) | yes | 0.060 / 0.058 |
| Simulated control | 1000 | 0.020 (0.012 to 0.029) | 0.015 (0.008 to 0.023) | 0.015 | - | 0.005 (-0.007 to 0.017) | - | 0.037 / 0.041 |

### Brownian profile

| Group | Tracks | Normal halves disagree | Crossed halves disagree | Expected e | R2a | Normal minus crossed | D changes (R2b) | Empty, normal / crossed |
|---|---|---|---|---|---|---|---|---|
| HeLa, 40 nm | 1360 | 0.184 (0.161 to 0.204) | 0.122 (0.104 to 0.140) | 0.065 | too narrow | 0.062 (0.040 to 0.083) | yes | 0.051 / 0.045 |
| HeLa, 50 nm | 760 | 0.212 (0.179 to 0.247) | 0.134 (0.105 to 0.163) | 0.065 | too narrow | 0.078 (0.053 to 0.101) | yes | 0.020 / 0.018 |
| Yeast, 40 nm | 400 | 0.150 (0.110 to 0.188) | 0.085 (0.070 to 0.102) | 0.065 | consistent | 0.065 (0.025 to 0.107) | yes | 0.018 / 0.018 |
| Yeast, 50 nm | 400 | 0.188 (0.125 to 0.253) | 0.080 (0.058 to 0.105) | 0.065 | consistent | 0.107 (0.052 to 0.165) | yes | 0.025 / 0.020 |
| Simulated control | 1000 | 0.060 (0.046 to 0.075) | 0.065 (0.050 to 0.080) | 0.065 | - | -0.005 (-0.025 to 0.015) | - | 0.025 / 0.024 |

### Confined profile

| Group | Tracks | Normal halves disagree | Crossed halves disagree | Expected e | R2a | Normal minus crossed | D changes (R2b) | Empty, normal / crossed |
|---|---|---|---|---|---|---|---|---|
| HeLa, 40 nm | 1360 | 0.109 (0.092 to 0.125) | 0.092 (0.076 to 0.107) | 0.027 | too narrow | 0.017 (-0.003 to 0.036) | no | 0.206 / 0.176 |
| HeLa, 50 nm | 760 | 0.155 (0.126 to 0.184) | 0.095 (0.068 to 0.122) | 0.027 | too narrow | 0.061 (0.028 to 0.095) | yes | 0.099 / 0.091 |
| Yeast, 40 nm | 400 | 0.130 (0.092 to 0.172) | 0.070 (0.045 to 0.095) | 0.027 | undecided | 0.060 (0.020 to 0.100) | yes | 0.077 / 0.068 |
| Yeast, 50 nm | 400 | 0.130 (0.098 to 0.163) | 0.055 (0.030 to 0.085) | 0.027 | undecided | 0.075 (0.050 to 0.102) | yes | 0.107 / 0.095 |
| Simulated control | 1000 | 0.037 (0.026 to 0.049) | 0.027 (0.017 to 0.038) | 0.027 | - | 0.010 (-0.005 to 0.025) | - | 0.103 / 0.111 |

### Reading R2

* "Too narrow" means: too narrow **for these tracks**. The test cannot tell a faulty interval from motion that none of the three models describes. The simulated control, where the models are right, behaves as it should. Subdiffusion was reported for part of these data, and a D that changes inside a track also makes both crossed parts harder to fit.
  Unmodelled motion is therefore a likely cause, **not a demonstrated one**.
* "Consistent" allows up to 0.05 above e. For the union e is only 0.015, so a rate of 0.06 would still count as consistent. In yeast the observed rates are 0.043 and 0.028. This is no proof of correct intervals.
* The union disagrees less often partly because it is wider and accepts agreement of any pair of classes.
* R2b shows a change in **apparent** D. Real change, drift, focus and tracking mistakes are not separated.

## Checks

* 320 of 320 pieces, 71,340 fits, none failed; row counts correct. Code and tracks match the freeze.
* 30 pieces ran on the laptop and 290 on Kaggle in six parts (split fixed before any result was seen, `kaggle_chunks.json`), with other library versions (numpy 2.1.3, scipy 1.16.3, pandas 2.3.3; laptop 2.5.5, 1.18.1, 3.1.2).
  Ten Kaggle tracks recomputed on the laptop: same categories, largest difference in ln D 1.6e-5. Six `__init__`-type files show another raw hash on Kaggle, only because of Windows line endings; the freeze ignores these.
* Rescaling check required by the specification (`examples/real_rescale_check.py`, lengths times 3, 16 tracks from 16 movies): all decisions and categories the same. Some point estimates did not scale. In the three tracks inspected these were estimates at the lower search limit (D could be zero) or fits marked not identified.
  Between 1% and 4% of the fits have an estimate at that limit, in the cells and in the control. Only 16 of 2,920 tracks were checked.

## Limits

* R1 is one bead type in water on one axis, moving in a trap: real motion, but not a cell, and not free or directed motion.
* The reference D comes from other seconds of the same recordings; the theoretical D is the independent check.
* R2 has no true D, so it gives no coverage. **No claim of biological validation follows from it.**
