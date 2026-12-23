# E5 results: intervals for D from simulated microscope video

Run and scored once with the frozen scorer, 2026-12-23. **Simulated video only.** Specification and criteria: `specification.md`.

**Main result: the main criterion failed.** No group reaches the pass mark for the full pipeline. Sparse videos fall slightly short (coverage 0.904 to 0.930, target 0.95); crowded videos fall clearly short (0.796 to 0.858).

**Run check.** 20 of 20 cells, 1,200 videos, 41,063 intervals, no duplicates, none not computable. Cell 0 was finished with a separate script after a crash on a video without molecules
(change D1, `specification.md` section 8). 1,669 intervals from 8 cells were recomputed: all agree to 1e-9, except one internal counter of function evaluations (26 instead of 25).
The comparison part of the finishing script was corrected after cell 0 had run; the part that produced cell 0 did not change.

## Criteria

| Criterion | Result |
|---|---|
| V1 sparse, short exposure, all three motions (main) | **Failed**: 0 of 3 groups acceptable |
| V2 sparse, full exposure, Brownian and directed | **Failed**: 0 of 2 |
| V3 crowded | **Failed**: 0 of 5 (failure was expected in some) |
| V4 linking does damage | Shown in 3 of 10 groups: Brownian sparse full exposure, Brownian crowded short exposure, directed crowded full exposure |
| V5 localisation precision adequate | **Passed**: 10 of 10, ratio of true to stated error 1.03 to 1.12 |

## Coverage of `video` and its variants (95% intervals from resampling videos; pass needs a lower limit above 0.92)

| Motion | Density | Exposure | `video` | `ideal_links` | `video_free` | `video_noblur` |
|---|---|---|---|---|---|---|
| Brownian | 5 | 0.2 | 0.928 [0.910, 0.945] | 0.931 | 0.939 | 0.919 |
| Directed | 5 | 0.2 | 0.930 [0.914, 0.947] | 0.938 | 0.930 | 0.909 |
| Confined | 5 | 0.2 | 0.923 [0.903, 0.943] | 0.932 | 0.937 | - |
| Brownian | 5 | 1.0 | 0.904 [0.883, 0.924] | 0.921 | 0.929 | **0.540** |
| Directed | 5 | 1.0 | 0.923 [0.905, 0.941] | 0.931 | 0.928 | **0.514** |
| Brownian | 25 | 0.2 | 0.796 [0.765, 0.825] | 0.862 | 0.869 | 0.810 |
| Directed | 25 | 0.2 | 0.849 [0.825, 0.873] | 0.868 | 0.901 | 0.853 |
| Confined | 25 | 0.2 | 0.858 [0.837, 0.879] | 0.869 | 0.914 | - |
| Brownian | 25 | 1.0 | 0.838 [0.814, 0.861] | 0.853 | 0.910 | 0.581 |
| Directed | 25 | 1.0 | 0.797 [0.770, 0.823] | 0.842 | 0.869 | 0.587 |

Coverage among informative intervals is nearly the same (`criteria.json`). Two variant groups pass, `ideal_links` directed and `video_free` Brownian (both sparse, short exposure). They were not the
primary analysis and do not rescue V1.

## What this shows

1. **Sparse videos: a small but real shortfall.** The upper limits (0.924 to 0.947) are all below 0.95, so this is not only a matter of too few videos.
2. **Crowded videos: not reliable.** 14 to 20% of intervals miss the true D, mostly because the interval is too high.
3. **Wrong links explain only part of it.** With true links the crowded groups still reach only 0.842 to 0.869. By the rule fixed in advance, detection, fitting, blur or the noise estimate is also to blame.
4. **The typical error is well estimated, but that is not enough.** V5 compares medians, so it cannot see a minority of badly located spots.
5. **Blur must be corrected at full exposure.** Ignoring it drops coverage to 0.51 to 0.59.

## Seen after scoring (exploratory, not tested)

* Tracks that contain spots from more than one molecule are covered 54 to 68% of the time, against 91 to 95% for the rest. They are 6 to 9% of sparse and 20 to 28% of crowded tracks, by group. Real data do not reveal which tracks are mixed.
* In crowded videos the **slower** molecules do worse, the opposite of what the specification expected. More light does not help either: coverage is lower at 1000 than at 200 photons in 4 of 5 crowded groups.
* Both fit a possible cause: neighbouring spots that overlap are fitted as one, which adds position errors that the stated precision does not include. **This has not been checked.**
* Leaving the noise level free gives higher or equal coverage in all 10 groups, as expected if the stated noise is too small for some spots. The intervals are wider.

## What may be claimed

* Not allowed: "the intervals are reliable from video". Reliability is shown for tracks that follow the model (M13, E1), not after detection and linking.
* Allowed: in these simulated videos the pipeline lost 2 to 5 percentage points of coverage when sparse and 9 to 15 when crowded, although the typical localisation error was well estimated.
* One tracker, one setting, one spot shape, one D per video, and mostly low noise. Other software may do better or worse.

## Next

A fix (for example rejecting overlapping spots, or a noise model that allows occasional large errors) would be a **new version**: develop on practice videos, freeze, and test on new videos. These 1,200 videos must not be used for tuning and then for confirmation.
