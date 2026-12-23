# E2 results: the profile interval against rivals with the same information

Run on Kaggle and scored once with the frozen scorer, 2026-12-23. Simulated tracks only. Specification: `specification.md`.

**Main result: the profile interval is not the best method overall, and neither is any rival.** With the noise level measured, a simple Wald interval is better for directed motion and the Bayesian
intervals are better for confined motion. The profile is better than the Bayesian intervals for directed motion.

**Run check.** 45 of 45 cells, 162,000 rows, no duplicates, none not computable. All 62 code files used on Kaggle match the bundle and the freeze. 12 tracks recomputed on the laptop
agree within 1.3e-8 in log D.

## Verdicts (external sigma, the only ones with criteria)

| Motion | against `wald` | against `bayes_et` | against `bayes_hpd` |
|---|---|---|---|
| Brownian | no clear difference | no clear difference | no clear difference |
| Directed | **rival better** | profile better | profile better |
| Confined | neither acceptable | **rival better** | **rival better** |

Three verdicts for a rival, two for the profile, three undecided, one with neither acceptable.

| Motion | Method | Coverage, all | Coverage, informative | Share informative | Mean clipped width | Acceptable |
|---|---|---|---|---|---|---|
| Brownian | profile | 0.945 | 0.949 | 0.934 | 1.18 | yes |
| | wald | 0.950 | 0.949 | 0.940 | 1.14 | yes |
| | bayes_et / hpd | 0.943 / 0.944 | 0.951 / 0.949 | 0.929 / 0.931 | 1.27 / 1.25 | no / no |
| Directed | profile | 0.948 | 0.949 | 0.899 | 1.44 | yes |
| | wald | 0.953 | 0.950 | 0.915 | 1.32 | yes |
| | bayes_et / hpd | 0.937 / 0.935 | 0.950 / 0.951 | 0.885 / 0.887 | 1.67 / 1.63 | no / no |
| Confined | profile | 0.942 | 0.945 | 0.707 | 3.10 | **no** |
| | wald | 0.936 | 0.928 | 0.763 | 2.34 | no |
| | bayes_et / hpd | 0.950 / 0.949 | 0.954 / 0.954 | 0.652 / 0.661 | 3.42 / 3.29 | yes / yes |

## What this shows

1. **Directed: Wald wins on width.** Both are acceptable, and Wald is 8% narrower on average. The gain comes from 15-frame tracks; at 45 and 90 frames the methods are nearly equal.
2. **Confined: Bayes wins on trust, not on width.** The profile passes the pooled test and fails because of one cell (90 frames, x = 2, kappa dt = 0.6), where its informative intervals cover too rarely.
   Bayes is 6 to 10% wider and gives fewer informative intervals.
3. **Bayes fails for short noisy directed tracks** (15 frames, x = 2: `bayes_et` coverage 0.840 and 0.873). Part of this is the wide prior: with the narrower D prior one of the two failing cells is repaired.
4. **Hard regime (confined, x = 2, kappa dt = 0.6): confident answers are rare and less trustworthy.** Informative intervals and their coverage: profile 15% and 0.844, Wald 22% and 0.615, `bayes_et` 7% and 0.952.
   **The profile's explicit "not identified" output does not fully protect against confident errors.**
5. **REML matters.** Without it the profile falls from 0.948 to 0.907 for directed motion.
6. **Cost.** The profile takes 1.8 s per confined track, `bayes_et` 0.03 s and Wald 0.006 s.

## Noise level unknown (secondary, no criteria)

The order changes. The profile is the only method acceptable for both Brownian and directed motion; no method is acceptable for confined motion.

| Motion | profile | wald | bayes_et | bayes_hpd |
|---|---|---|---|---|
| Brownian: all / informative | 0.950 / 0.963 | 0.949 / 0.952 | 0.929 / 0.928 | 0.918 / 0.916 |
| Directed | 0.953 / 0.958 | 0.946 / 0.937 | 0.932 / 0.926 | 0.916 / 0.909 |
| Confined | 0.962 / 0.951 | **0.820 / 0.774** | 0.942 / 0.908 | 0.926 / 0.884 |

This supports the profile when the noise is not measured, but it was fixed in advance as secondary. It may be reported as such, not as the main result.
For confined motion with x = 2 and kappa dt = 0.6 every method's informative intervals fail (profile 0.606 of 66, `bayes_et` 0.355 of 76, Wald 0.022 of 370).

## What may be claimed

* Allowed: with equal information and measured noise, the best interval depends on the motion type. The profile beats the Bayesian intervals for directed motion only, and beats Wald for none.
* Allowed: the profile was the most dependable of the four when the noise level was unknown (secondary analysis).
* Not allowed: "the profile interval is better than existing methods".
* As fixed before the run, the contribution is the coverage study and the explicit statement of when D is not determined, **not the profile interval itself**. Point 4 limits even the second part.
* The advantage over Wald in Milestone 13 was partly information: that Wald interval did not know the noise level.
* Default priors only; D between 0.05 and 1; class known; nine verdicts without multiple-testing correction.

A combined rule (for example Bayes for confined, Wald otherwise) is suggested by these data and would need new data to be tested.
