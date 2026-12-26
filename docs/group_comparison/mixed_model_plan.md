# Plan: mixed model, simulation and structure of the data

Written 2026-12-25, before any of these numbers were computed. **Exploratory:** the confirmation run is over and its results are known. G1 to G5 and their outcome do not change. Every result below is reported, whichever test it favours.

## 1. Mixed model on the same splits

Track j of movie i in group g: y = b_g + u_i + e, u_i ~ N(0, su2), e ~ N(0, se2). Fitted by REML. The number of tracks, the mean and the variance of each movie are sufficient, so `tables/*_movies.csv` is enough.

* Same 2,000 splits per condition as the confirmation run (seed 99990013). Check first: the saved rates of the Welch test on tracks and on movie means must come out exactly.
* Two p values: normal reference (**Wald z**, default of statsmodels) and t with Satterthwaite degrees of freedom (**Satterthwaite**, default of lmerTest).
* If a fit gives su2 = 0, the model treats tracks as independent and Satterthwaite uses N - 2 degrees of freedom, as lmerTest does. The share of such fits is reported.
* Reported: false-positive rate per dataset (mean over conditions, 95% limits from resampling conditions), worst condition, power at 1.25, 1.5 and 2.
* Expectation: Wald z too high with 6 to 10 movies; Satterthwaite close to the Student test on movie means.
* Checks of the code: equal track numbers and su2 > 0 must give the Student test on movie means (2k - 2 degrees of freedom); some fits must agree with statsmodels.

## 2. Simulation

Data drawn from the model above with no difference between the groups.

* Mean tracks per movie 10, 50, 100, 500, 1000; intraclass correlation 0, 0.01, 0.05, 0.1, 0.2, 0.4; movies per group 3, 5, 10, 20; equal track numbers, or log-normal with a coefficient of variation of 1 (real conditions: 0.2 to 1.5; at least 2 tracks). 5,000 experiments per setting, seed 20261225.
* Tests: Welch on tracks, Welch on movie means, mixed model with both p values.
* The rate of the track test is compared with P = 2 Phi(-1.96 / sqrt(D)), D = 1 + (n - 1) rho, and for unequal numbers D = 1 + (n (1 + c^2) - 1) rho, c = coefficient of variation.
* This tests the formula and the tests under the assumptions of the model. It is not biological evidence.

## 3. Structure of the data

For each dataset: what one file is, which levels above it are recorded (replicate, date, folder) and where this is stated. "Not stated" where nothing was found. For conditions with several recording sets, the share of the variance of movie means that lies between sets (one-way analysis of variance, sets nested in conditions).
