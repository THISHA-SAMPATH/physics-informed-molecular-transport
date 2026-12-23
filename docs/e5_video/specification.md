# E5: do the intervals stay reliable when the tracks come from video? — specification

Status: **proposed 2026-12-23, awaiting approval. No E5 data exist except practice videos and a timing pilot with other seeds; interval coverage was not computed on any of them.**
Once approved and frozen, nothing in sections 2-5 may change.

## 1. Question

Every earlier test started from positions with ideal Gaussian noise. A microscope records images. Finding, fitting and linking spots adds errors that the likelihood does not contain:
missed frames, outliers from overlapping spots, identity swaps, lost large steps, and a noise level that must itself be estimated. E5 asks whether the frozen intervals survive this,
and which step does the damage.

This tests the frozen interval method with a **standard** tracking pipeline. The tracker is not a contribution.

## 2. Simulated videos (`examples/e5_video.py`)

128 x 128 pixels of 0.1 um; 100 frames at dt = 0.05 s; Gaussian PSF with SD 0.12 um, integrated over pixels; background 5 photons per pixel; Poisson photon noise; read noise SD 1.5.
Motion in 20 sub-steps per frame, averaged over the exposure, so moving spots are smeared as in a real camera. Bleaching (mean life 60 frames, then replaced elsewhere),
blinking (2% of frames), particles enter and leave.

| Factor | Values |
|---|---|
| Motion (same for all particles in a video) | Brownian; directed (drift 2 Pe sqrt(D/T), Pe = 2, T = 2 s, random directions); confined (kappa dt = 0.3, own centre each) |
| Particles in the field | 5 (sparse), 25 (crowded) |
| Photons per spot and frame | 200, 1000 |
| Exposure, share of the frame | 0.2, 1.0 (confined: only 0.2, because the frozen confined model has no blur term) |

20 cells, 60 videos each. **D is the same for all particles of a video**, log-uniform in [0.005, 0.5] um^2/s, so the true value is defined even for a track that mixes two particles.
Seed 20270301, used once.

## 3. Pipeline

Matched-filter detection (threshold 5 robust noise SDs), maximum-likelihood Gaussian fit, optimal frame-to-frame assignment (radius 0.9 um, gaps up to 3 frames), tracks of at least 10 detections.
Written with NumPy and SciPy following standard methods, to avoid new dependencies; it is not one of the published packages.
Settings were chosen on practice videos from detection and linking quality only (`examples/e5_tune_tracker.py`); results hardly changed over thresholds 5-6 and radii 0.7-1.1 um.

Noise information for the interval: the root mean square of the Cramer-Rao precision of the track's own spots, with log-sd 0.2. This is what an experimenter would have.
Up to 10 tracks per video, drawn at random. The motion class is given (E1 covers an unknown class). The exposure is given as R = exposure / 6 for Brownian and directed motion.

## 4. Variants

| Name | Meaning |
|---|---|
| `video` | Full pipeline, **primary** |
| `ideal_links` | Same detections, linked by true identity: removes linking errors only |
| `video_free` | Full pipeline, noise level unknown |
| `video_noblur` | Full pipeline, blur ignored (Brownian, directed) |

## 5. Criteria (fixed before the run)

Coverage and informative intervals are defined as in E2 section 4. Results are pooled over the two photon levels, giving 10 groups (motion x density x exposure).
Tracks of one video share D, so all intervals resample whole videos (4,000 bootstrap samples).

* **Acceptable:** the lower 95% limit of coverage is above 0.92, over all tracks and among informative intervals (at least 100 needed).
* **V1 (main):** `video` is acceptable for all three motions in sparse videos with short exposure.
* **V2:** `video` is acceptable for Brownian and directed motion in sparse videos with full exposure.
* **V3:** `video` is acceptable in the five crowded groups. **Failure is expected** in some, especially for fast molecules.
* **V4 (cause):** linking does damage in a group if coverage of `ideal_links` minus `video` has a 95% interval above 0.
  If `ideal_links` is not acceptable either, detection, fitting, blur or the noise estimate is to blame.
* **V5:** the estimated precision is adequate in a group if the median ratio of true to estimated error lies in [0.8, 1.25].

The paper may claim reliability from video only for groups that are acceptable. Also reported: results by cell, share of mixed tracks, side of the misses, the effect of ignoring blur, and failures.

## 6. Limits known in advance

* **Still simulation**, and the simulator's spot shape is the one the fit assumes. Real spots differ; no defocus, no 3-D motion, no uneven background, no drift of the stage.
* In these videos the noise is mostly small compared with the motion (median sigma^2/(D dt) about 0.05 in the pilot). E5 is not a test of the high-noise regime.
* One D per video. Mixed populations would make swapped tracks worse than here.
* One tracker with one setting. Other software may do better or worse.
* The next step, real bead videos, needs a separate specification and approval to download.

## 7. Checks and cost (2026-12-23)

9 tests: derivatives of the spot model; the fit is unbiased and its errors match the stated precision within 8%; displacement variance matches 2 D dt (1 - 2R) at both exposures; gap closing;
no tracks in an empty video; the bootstrap respects video clusters; the scorer detects an artificial linking failure.
Practice videos: about 97% of spots found; about 2% wrong links on average, but 18 to 49% of crowded tracks contain at least one mixed identity.
Pilot (`results/e5_smoke_v1/`): 20 cells, 1 video each, 709 rows, no failed computations. Full run: about 6 CPU-hours, so it can run on the laptop in roughly 1.5 to 2 hours with 4 workers.
