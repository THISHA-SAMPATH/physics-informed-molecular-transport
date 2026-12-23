# Why the HeLa tracks fail R2: diagnosis results (2026-12-23)

**Exploratory**, done after the R2 scores were known (`plan.md`). No frozen file and no R2 verdict changes. Seed 99990008. Ranges are 95% limits from resampling movies.

## Finding

The HeLa particles do not move with the steady, direction-free Gaussian steps that the three models assume. When uneven step sizes **and** directional memory are both removed from the real tracks, the excess disappears.
**The interval calculation is not the main problem; the motion does not fit the models.** The exact mechanism is only partly identified: a simulation with the features we could name reproduces about one third of the excess.

## Signs in the tracks

| Sign (mean per track) | HeLa 40 nm | HeLa 50 nm | Yeast 40 nm | Yeast 50 nm | Simple motion |
|---|---|---|---|---|---|
| Large x and y steps in the same frame (0 = independent) | 0.69 | 0.78 | 0.33 | 0.50 | 0.00 |
| Fourth moment of scaled steps | 4.18 | 4.34 | 3.76 | 4.03 | 2.9 |
| Steps longer than 3 medians | 3.0% | 2.9% | 2.1% | 2.8% | 0.3% |

The step after a very large step is not directed back (mean cosine -0.16 to -0.03, like simple motion), so these are not mainly one-frame position errors. Linking mistakes are not excluded.

## Altered versions of the real tracks (frozen Brownian profile, all tracks)

| Version | HeLa, crossed halves disagree (n = 2,120) | Yeast (n = 800) |
|---|---|---|
| Real | **0.126 (0.110 to 0.142)** | 0.083 (0.069 to 0.098) |
| Random rotation | 0.115 (0.100 to 0.130) | 0.081 (0.062 to 0.101) |
| Steps shuffled in time | 0.083 (0.070 to 0.098) | 0.066 (0.051 to 0.080) |
| Step sizes evened | 0.087 (0.075 to 0.099) | 0.061 (0.046 to 0.076) |
| Directional memory removed | 0.087 (0.075 to 0.099) | 0.091 (0.076 to 0.107) |
| **Both removed** | **0.046 (0.037 to 0.055)** | 0.039 (0.025 to 0.052) |
| Simple motion with the track's own noise and D | 0.056 (0.046 to 0.066) | 0.051 (0.040 to 0.064) |

Paired difference in HeLa, real minus both removed: 0.081 (0.065 to 0.096). Both removed minus simple motion: -0.010 (-0.022 to 0.001).

**Union method**, 450 HeLa tracks: real 0.053 (0.033 to 0.076), sizes evened 0.031 (0.016 to 0.048), both removed 0.027 (0.012 to 0.044). Real minus both removed: 0.027 (0.002 to 0.051). Same direction, less certain.

## Simulated HeLa-like tracks (Brownian, 2,120 tracks each)

Strengths were matched to the signs, not to the rates.

| Mechanism | Crossed | Normal halves |
|---|---|---|
| Real HeLa tracks | 0.126 | 0.194 |
| Simple motion | 0.056 | 0.053 |
| Bursts | 0.068 (0.059 to 0.078) | 0.082 |
| Bursts and slow changes of D | 0.072 (0.064 to 0.081) | 0.206 |
| Subdiffusion (H = 0.42) | 0.055 (0.044 to 0.066) | 0.056 |
| Elongated motion | 0.045 (0.036 to 0.055) | 0.053 |
| All together | **0.082 (0.071 to 0.093)** | **0.192** |

* The combination reproduces the disagreement of normal halves (0.192 against 0.194), but only 0.026 of the 0.071 excess of the crossed halves.
* Normal halves are explained by D that changes along the track. This supports R2b.
* Subdiffusion alone or elongation alone, at the strength seen, does not produce the excess.

## Verdict on the suspects

| Suspect | Verdict |
|---|---|
| A. Unsuitable simulated control | Excluded as main cause |
| F. Camera axes | Excluded as main cause (rotation: difference 0.012, -0.003 to 0.026) |
| B, C. Bursts, changing D | **Contribute**; not sufficient alone |
| D. Directional memory | **Contributes** (removal); the simple form simulated here does not reproduce it |
| E. Noise or directional memory that changes along the track | **Not tested; the main open candidate.** The lag-1 correlation differs more between halves in real tracks (0.218) than in the simulation (0.187) |

By the rule in `plan.md` (sign, simulation and removal), no named mechanism is fully supported.

## Consequence

A warning for unusual motion should test the assumptions directly (even step sizes, no directional memory beyond the model) and need not name the mechanism. It must be developed on simulated data and tested on data not used here: **these GEM tracks have now been used for exploration** and cannot confirm it.

## Limits

* "Both removed" destroys most structure of the tracks except the order of the step sizes. It shows where the cause lies, not what it is.
* Agreement of halves is not coverage; the true D is unknown.
* The Brownian profile was used for most runs because it is fast.
* Strengths were set in three rounds by eye; the simulated bursts at one frame are slightly weaker than the real ones (0.66 against 0.72).
