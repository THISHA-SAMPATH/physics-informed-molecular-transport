# Results: is the difference between two groups of tracks real?

Single run on 2026-12-23 after the freeze (`freeze.json`, SHA-256 `a835d272...`); 67 s; output `results/group_v1/`. Design and criteria: `specification.md`.
Tables behind the numbers: [`tables/`](tables/) (copy of `results/group_v1/`; only the local folder name was removed from the file paths).
Data: public tracks from four sets not used during development. 11 conditions (HaloTag proteins in U2OS cells) and 15 conditions (10 in *E. coli*, 5 in human cells of two other laboratories).

![False differences per condition](../figures/false_differences.png)

## Criteria

| Criterion | Proteins (11) | Other laboratories (15) |
|---|---|---|
| **G1** false differences when tracks are counted (Welch): lower limit above 0.20 | **0.75** (0.67 to 0.83), **pass** | **0.43** (0.33 to 0.53), **pass** |
| **G2** false differences when movies are counted (Welch): upper limit below 0.08, none above 0.12 | **0.040** (0.029 to 0.049), worst 0.062, **pass** | **0.041** (0.034 to 0.046), worst 0.057, **pass** |
| **G3** power predicted from the practice data within 0.10 | largest error 0.12, **fail** | largest error 0.37, **fail** |
| **G4** (secondary) moderated test | rate 0.057, worst 0.0995, gain 0.13, pass | rate 0.086, worst 0.124, **fail** |
| **G5** known real difference is found | 1.00, pass | 1.00, pass |

## Other tests, false differences at the main size (target 0.05)

| Test | Proteins | Other laboratories |
|---|---|---|
| Kolmogorov-Smirnov on pooled steps | 0.91 | 0.52 |
| Mann-Whitney on tracks | 0.76 | 0.44 |
| Bootstrap of movies | 0.13 | 0.12 |
| Student / permutation / weighted, on movies | 0.05 / 0.05 / 0.05 | 0.05 / 0.05 / 0.05 |
| Welch on movies, noise-free D | 0.04 | 0.04 |

Whole repeats against each other: 0 of 3 pairs (proteins) and 8 of 89 pairs (9%, other laboratories) with p < 0.05. The pairs overlap, so this is only a hint that days may differ slightly.

## Reading

* Counting tracks is badly misleading in every condition (0.15 to 0.97), in human cells and in bacteria. It is worse with many tracks per movie: 0.55 to 0.97 in human cells (about 150 to 13,000 tracks per movie), 0.15 to 0.46 in bacteria (11 to 24).
* One value per movie is safe in all 26 conditions.
* **The spread between movies cannot be carried over from other laboratories.** Tables of "cells needed" from our practice data would have promised far too much (0.57 instead of 0.24 for 4 movies and a 1.5-fold change). The numbers given in the design are therefore not a general guide.

## Exploratory, after the run: planning from one's own movies

`examples/group_own_pilot.py`: 26 conditions with at least 15 movies (practice and confirmation data together), 150 random pilots each, change of 1.5 times. A plan is enough if it reaches 80% power with the spread of all movies.

| Pilot movies | Usual best guess is enough | Careful plan (upper 80% limit of the spread) is enough | Careful plan / truly needed, median (10 to 90%) |
|---|---|---|---|
| 3 | 41% | **82%** | 2.7 (0.6 to 8.5) |
| 5 | 47% | **84%** | 1.9 (0.8 to 4.0) |
| 8 | 55% | **87%** | 1.6 (0.8 to 2.6) |

The upper limit of a variance is textbook statistics; that it works for this kind of data was checked here. It costs more movies than needed. Not a confirmed result, and pilots were drawn from the same movies that define the truth.

## Description: crops of one movie counted as movies

`examples/group_vesicles.py`, Zenodo 7905013, promised in the specification, no pass mark. Movies of one marker were split at random into two groups, so there is no true difference.

| Marker | Movies | Crops | Splits | Crops counted | Movies counted |
|---|---|---|---|---|---|
| Rab5 | 10 | 20 | 126 | 13.5% | 5.6% |
| Rab11 | 6 | 17 | 10 | 20% | 0% |

Only Rab5 has enough movies for a usable rate, and its splits overlap, so this is an illustration and not an estimate. Five more markers have 4 movies and 3 possible splits each; they are in `results/group_vesicles_v1/summary.csv` and support no conclusion.

## Practice check: classifiers and tracks of the same cell

`examples/leakage_pilot.py`, practice data only, not a result. A random forest had to tell two fake groups of one condition apart (true accuracy 50%; 5 against 5 cells, 5 repeats per condition).

| Data | Tracks split at random | Whole cells held out |
|---|---|---|
| GEM particles (4 conditions) | 55.1% (HeLa 40 nm: 63.3%; largest single run 79.6%) | 50.3% |
| Spot-On proteins (10 conditions) | 51.2% | 50.6% |

The effect is clear in one condition and small elsewhere. Keeping cells together is also known practice: a 2026 eLife study of chromatin tracks (10.7554/eLife.108797) keeps all loci of a nucleus in one fold for this reason. Not strong enough to be the main contribution.

## Mixed model, simulation and recording sets (2026-12-25, exploratory)

Plan written first: `mixed_model_plan.md`. Tables: `tables/mixed_model_rates.csv`, `simulation_rates.csv`, `recording_sets.csv`, `set_variance.csv`. Code: `examples/group_mixed_model.py`, `group_sets.py`, `group_mixed_figure.py`.

Same splits as the confirmation run (its saved rates come out exactly). False-positive rate, mean over conditions (95% limits):

| Test | First set | Second set | Worst condition |
|---|---|---|---|
| Welch on movie means | 4.0% (2.9 to 4.9) | 4.1% (3.4 to 4.6) | 6.2% |
| Mixed model, Satterthwaite | 4.5% (3.5 to 5.4) | 4.5% (3.7 to 5.2) | 6.6% |
| Mixed model, normal (Wald z) | 8.7% (7.4 to 9.6) | 7.9% (7.2 to 8.5) | 10.7% |

* Power of the Satterthwaite version equals the Student test on movie means (1.5-fold, 5 movies: 58.6 against 58.4%, and 30.1% for both). Using all tracks brought nothing here.
* Simulation (240 settings, 5,000 each): the design-effect formula is within 2.9 points for equal track numbers. **For unequal numbers it is too high, by up to 12 points with 3 movies per group.** Movie means and Satterthwaite stay at or below 6.1% everywhere; the normal version reaches 13%.
* **What a "movie" is in the bacteria:** one file is one cell, and several cells probably come from one recording. 15% of the variance of cell means lies between folders (p = 0.001). In the drug set it is also 15% (p = 0.08), in the first set 3% (p = 0.26), and there is none between the dates of the polymerase set (p = 0.91). Cells of one folder are not fully independent.
* **Correction:** the 8 of 89 pairs above are pairs of recording sets, not days. At least 23 pairs share a date and only 8 are known to be from different dates.

## Checks

* Separate recomputation with plain SciPy calls, another seed and the summary code of `sptcompare`: tracks 0.74 and 0.44, movies 0.038 and 0.045.
* Data complete and checksums verified; no file twice; freeze hashes checked by the run itself.

## Limits

* Random splits reuse few movies; with 11 movies, 5 against 5 uses nearly all of them, which makes rates per condition imprecise and can make them too low (`dCTD`: 0.001).
* The ten bacterial conditions come from one laboratory and are related. The first set comes from the same laboratory and cell line as part of the practice data.
* One measure of motion. Localization noise is part of it; the noise-free version behaves the same.
* Splitting at random spreads day effects over both groups. If all control cells are from one day and all treated cells from another, even counting movies can mislead.
* That tracks of one cell are not independent is known. New here, as far as the searches show, is the measurement over many public tracking conditions. **No claim of a new statistical method.**
