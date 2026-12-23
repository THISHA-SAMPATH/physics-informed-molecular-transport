# E1 results: motion type wrong or unknown

Run once on Kaggle and scored once with the frozen scorer, 2026-12-23. Simulated tracks only. Specification: `specification.md`.

**Run check.** 72 of 72 cells, 129,600 rows, no duplicates, 0 exceptions, 0 missing likelihoods. All 60 Python files used on Kaggle match the bundle and, after
line-ending normalisation, the freeze (6 files differ from it only by CRLF line endings). 12 tracks recomputed on the laptop agree to 2e-12.

## Criteria (external sigma)

| Criterion | Result |
|---|---|
| C0 correct class passes the coverage test | **Yes**: 9/9, 18/18, 17/17 eligible cells (Brownian, directed, confined) |
| C1 wrong class is harmful | **Supported for all three pairs**: coverage 0.607, 0.385, 0.444 |
| C2 BIC-selected class passes | **No**: 9/9, 13/18, 6/17 |
| C3 union passes | **Yes**: 9/9, 18/18, 16/16 |
| C4 union keeps at least half of the closed intervals | **Yes**: closed share 0.921 / 0.936 / 0.784 against 0.986 / 0.953 / 0.796 for `correct` |
| C5 switching drift | **No rule passes**: BIC 4/9, always confined 7/9, union 8/9 |
| Recommendation rule | **`union`** (the only candidate that passes for all three classes) |

## Coverage of closed intervals, pooled

| Truth | correct | always Brownian | always directed | BIC | AICc | always confined | union |
|---|---|---|---|---|---|---|---|
| Brownian | 0.958 | 0.958 | 0.956 | 0.956 | 0.951 | 0.953 | 0.969 |
| Directed, Pe 1 | 0.945 | 0.938 | 0.945 | 0.932 | 0.935 | 0.940 | 0.953 |
| Directed, Pe 3 | 0.950 | **0.607** | 0.950 | 0.933 | 0.943 | 0.944 | 0.950 |
| Confined, kappa dt 0.1 | 0.953 | 0.906 | 0.928 | 0.900 | 0.931 | 0.953 | 0.965 |
| Confined, kappa dt 0.6 | 0.949 | **0.385** | **0.444** | **0.758** | 0.886 | 0.949 | 0.948 |
| Switching drift | - | 0.820 | 0.934 | 0.915 | 0.932 | 0.934 | 0.941 |

Including one-sided intervals the union gives 0.965, 0.950, 0.946, 0.963, 0.933 and 0.940. With sigma free (secondary) the pattern is the same: BIC falls to 0.744 for
confined kappa dt 0.6, and the union stays between 0.948 and 0.977. Full tables: `by_truth.csv`.

## What this shows

1. **Choosing the class from the same track is not safe.** BIC picks Brownian for 1,192 of 2,700 strongly confined tracks. The worst cell (n = 45, x = 2, kappa dt = 0.6) has
   coverage 0.132 (136 closed intervals).
2. **The union repairs this at a small cost**: 1 to 7 percentage points fewer closed intervals than the correct class, and median log-widths 1 to 11% larger.
3. **Most of the repair comes from the confined model, not from the union.** `always_confined` has nearly the same coverage, and its category matches the union's on 97 to 99.8% of tracks.
   It misses the pass mark narrowly (8/9 and 16/18, needed 90%), with failing cells whose upper limits are 0.949, 0.948 and 0.943.
   The pass/fail difference between the two rules is not strong evidence that the union is better. The practical message is: include the confined model.

## Failures and limits

* **Confident answers without a true D.** The union gives a closed interval for 78% of CTRW tracks and 86% of tracks that switch between two D values, rising to 86-93% and 100% at n = 90.
  The method does not detect motion outside its models. (Coverage columns for these two types in the CSV files are 0 by construction and mean nothing.)
* **Switching drift**: the union passes 8 of 9 cells, below the 90% share. Pooled coverage is 0.941; the failing cell (n = 15, x = 0.3) has 0.921.
* **The rejection test is not calibrated.** It was set at 1% but rejects the true class for 7.8% of Brownian and 9.3% of directed tracks, as section 3 warned could happen.
  The bound of section 3 therefore gives no useful guarantee. Coverage holds because the confined interval, always kept, contains the simpler models.
* **The pass rule is coarse.** With 300 closed intervals, a cell with true coverage 0.95 fails 2.9% of the time, so a perfect rule passes all 9 Brownian cells only 77% of the time.
* Three rules were candidates. Each had its own pre-registered criterion, but no correction for multiple tests was made.
* The hard confined regime (n = 15, x = 2, kappa dt = 0.6) gives only 5 closed intervals in 300 tracks, so nothing can be concluded there.
* No missing frames, no motion blur, no real data.

## Consequence for the paper

The earlier limitation "the motion class must be known" can be replaced by: for Brownian, directed and harmonically confined motion, the class need not be known if the confined
model is included. The new main limitation is that motion outside these models is not detected. A goodness-of-fit check would be a new method version and needs new data.
