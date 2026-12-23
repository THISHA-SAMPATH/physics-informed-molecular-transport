# Why intervals from video miss: overlapping spots

Exploratory, 2026-12-23. 300 new practice videos (seed 99990006), `results/e5_diagnosis_v1/`, plan and predictions in `plan.md`. The E5 test videos were not used and the E5 verdicts do not change.

**Cause: when two molecules are closer than about 0.5 um, their light is fitted as one spot. The position is then wrong by 50 to 120 nm, while the stated error is 4 to 18 nm.** The interval reads this as motion, so D comes out too high.

Coverage of the 95% interval (true links, so linking errors play no part):

| Videos | as fitted | all positions corrected | only overlapping spots corrected | only isolated spots corrected | overlapping spots removed | same number removed at random |
|---|---|---|---|---|---|---|
| Brownian, crowded, 1000 photons | 0.823 | 0.937 | **0.935** | 0.817 | **0.949** | 0.886 |
| Brownian, crowded, 200 photons | 0.905 | 0.945 | **0.958** | 0.890 | **0.952** | 0.941 |
| Directed, crowded, 1000 photons | 0.830 | 0.940 | **0.938** | 0.838 | **0.945** | 0.884 |
| Brownian, sparse, 1000 photons | 0.920 | 0.947 | 0.940 | 0.929 | 0.942 | 0.938 |
| Brownian, sparse, 1000 photons, full exposure | 0.930 | 0.954 | 0.954 | 0.931 | 0.956 | 0.940 |

* The predictions held in all three crowded settings: correcting only the overlapping spots restores coverage, correcting only the isolated ones does not. For 200 photons `drop_near` and `drop_random` are not clearly different.
* In sparse videos the same change helps by 2.0 and 2.4 points (95% intervals +0.6 to +3.7 and +1.3 to +3.7), so overlap also explains most of the small shortfall there.
* Beyond 0.7 um from a neighbour the stated error is right to within a few percent.
* It also explains why more light did not help: the stated error shrinks and the overlap error does not.

**Not tested:** confined motion (about 2 minutes per video), other density or spot shapes, and real images. "Corrected" uses the truth, so this shows the cause, not a usable fix.

**A usable check looks possible.** Merged spots are too wide. Rejecting spots whose fitted width is more than 20% off catches about 86 to 90% of the badly placed ones, and loses about 1% of good spots at 1000 photons
but 10% at 200 photons. Seen on these practice videos only; its effect on coverage has not been measured. It would need a new version, a freeze and new test videos.
