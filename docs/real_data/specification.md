# Real-data tests R1 and R2: specification

Status: **rules approved by the user 2026-12-23**; the 20 ms change in the last section was approved separately the same day. **Frozen 2026-12-23** (`code_freeze.json` in this folder), before any interval was computed on real tracks. One run, one scoring.
The frozen method is used unchanged. Data: `structure.md`.

## R1. Trapped bead: do the intervals contain a D that is known?

**Pieces.** Recordings with 80 to 200 detected jumps (leaves out `18nm_1` and `18nm_4`). Pieces lie between jumps, starting 20 ms after one jump (approved as 5 ms, see last section) and ending 1 ms before the next (relaxation time 0.5 ms).

**Reference D.** Per recording, from the **odd** seconds only: fit 2A(1 - exp(-kappa t)) + c to the displacement variance at lags 50 us to 5 ms; D = A kappa. Tracks come from the **even** seconds only.
Reported next to it: the theoretical value, which uses no fit.

**Tracks.** Two non-overlapping pieces of the same recording serve as x and y (the data have one axis). n = 15, 45, 90 points; every 300 us (kappa dt about 0.6, **main**) or 100 us (about 0.2, secondary, where detector smoothing matters more).
Three noise levels: as recorded (sigma free), and with Gaussian noise added to reach x = 0.3 and x = 2 (external sigma, displaced as in E2). 360 tracks per setting at 300 us (20 per recording) and 180 at 100 us.
Added noise makes those tracks **part real, part simulated**, and they are labelled so. Time is multiplied so that one step is 0.05 units, as in the simulations; D is converted back.

**Methods.** `profile`, `wald`, `bayes_et` with the confined model; `union` as the rule for an unknown motion type.

**Criteria (300 us).** Coverage and informative intervals as in E2 section 4; 95% limits from resampling recordings.
* **R1a:** a method passes if the lower limit is above 0.90, over all tracks and among informative intervals (at least 100), pooled over n, for each noise level. The mark is lower than in E2 because there are only 18 recordings.
* **R1b:** the verdict must not change when the theoretical D replaces the reference.
* From E2 the profile is **expected to do worst at x = 2**; that result is reported like any other.

## R2. Particles in living cells: do two halves of a track agree?

**Tracks.** At least 30 points; the first 60 at most; up to 40 per movie, drawn at random (about 2,900). Each is cut into two equal halves.

**Agreement.** Two halves disagree if the difference of their estimates is larger than sqrt(a^2 + b^2), where a and b are the distances from each estimate to the end of its interval that faces the other one. With correct 95% intervals and an
unchanged D this happens in about 5% of tracks. An open end counts as infinitely far. The share of tracks where the comparison is empty for this reason is reported.

**Crossed control.** The same track is also cut as (x of the first half with y of the second) against (y of the first half with x of the second). If D changes along the track, both crossed parts contain the same change.
So a bad interval shows in both comparisons, and a real change over time shows only in the normal one.

**Methods.** `union` (main), and `profile` with the Brownian and the confined model. Noise unknown (sigma free). Positions in pixels: only ratios of D are reported, and a rescaling check must give the same answer.

**Simulated control.** The same code runs on simulated tracks with constant D, with the same lengths. Its disagreement rate is the expected value e; the 5% above is only a guide.

**Criteria**, per group (4 groups), with limits from resampling movies:
* **R2a:** the intervals are *consistent* if the upper limit of the crossed disagreement rate is below e + 0.05, and *too narrow* if its lower limit is above e + 0.02. Otherwise undecided.
* **R2b:** D *changes along tracks* if the normal rate minus the crossed rate has a lower limit above 0.

## Limits known in advance

* R1 is one type of bead in water, one axis, one physical setting: a check on real recordings, not on cells.
* R2 has no true D. Agreement does not prove the intervals right, since both halves can share the same error (blur, tracking mistakes, a wrong noise model).
* The crossed control assumes equal motion and noise in x and y. Long tracks are a selected group: slow or confined particles stay in focus longer.
* Subdiffusion was reported for part of the GEM tracks; none of the three models describes it.

## Fixed after approval, before the freeze and before any interval on real tracks

1. **Waiting time after a jump: 20 ms instead of 5 ms.** In the five recordings with 280 nm jumps the displacement variance at 100 us was 39 to 40 nm^2 in the first 10 ms of a piece and 27 nm^2 later,
   the same as in all other recordings. The bead was still settling, and D would have come out about 12% too high (0.187 instead of 0.168). Found from variances only.
2. **Track numbers** (360 and 180 per setting; "up to 600" was approved), to keep the run near 15 processor-hours.
3. **Scaling.** Lengths and times are both multiplied, so that one step is 0.05 units and the numerical value of D does not change.
4. **Agreement for `union`.** The union has no single estimate. The two parts agree if any kept class of one agrees with any kept class of the other.
5. **Empty comparisons** (an open or failed end on the facing side) count as no disagreement, in the real data and in the simulated control alike.
6. **Simulated control:** 1,000 tracks, half Brownian and half confined (kappa dt 0.1 to 0.6), x from 0.03 to 1, lengths drawn from the real tracks. e is the disagreement rate of its crossed parts.
7. **Known small errors.** Two jumps within about 0.3 ms cannot be seen (about 1% of simulated pieces). The reference D carries an uncertainty of about 2 to 3%, small against the interval widths.
8. Seed 20270401; timing used simulated recordings only (seed 99990007).
