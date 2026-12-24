# Possible new direction: is the difference between two groups real? (2026-12-23)

Status: **chosen by the user as the main direction on 2026-12-23**, subject to the two checks below (prior work, more datasets). The evidence so far is exploratory.

## Need

* A user asked on image.sc how to test drug conditions after tracking (thread 68614, June 2022). One reply, which points to an untested suggestion for another package.
* Tools with comparison of conditions exist (TrackIt, SMTracker, TrackAnalyzer; read from search summaries only). Whether they treat the cell or movie as the unit is **not checked**.
* Tracks from one cell or movie are not independent. The problem (pseudoreplication) is well known in cell biology (Lord et al. 2020, PMC7265319) and single-cell genomics (s41467-021-21038-1). **The statistics are not new.**
* A high-throughput tracking study (eLife 93183) reports cell-to-cell variability as the largest source of assay variability, and models several levels. It must be read in full.
* Six searches found no paper that measures this error for ordinary tracking studies. That is not proof that none exists.

## Feasibility check on real tracks

Movies of one condition (GEM data, Zenodo 24546145) split at random into two fake groups, 1,000 times. A correct test finds a "difference" in 5%. Measure: ln of the mean squared step per track, tracks with at least 10 points. Code: `examples/group_comparison_check.py`.

| Group | Movies | Movies per side | t-test on tracks, all tracks | t-test on tracks, 30 per movie | t-test on movie means, all tracks |
|---|---|---|---|---|---|
| HeLa 40 nm | 34 | 5 | **0.92** | 0.52 | 0.05 |
| HeLa 50 nm | 19 | 5 | **0.89** | 0.38 | 0.04 |
| Yeast 40 nm | 10 | 5 | **0.65** | 0.18 | 0.04 |
| Yeast 50 nm | 10 | 5 | **0.92** | 0.46 | 0.04 |

Within single file-name batches of HeLa the track test gives 0.77 to 0.93 (all tracks); movie means give 0.02 to 0.11. Mann-Whitney on tracks is equally bad.

## Repeated on a second dataset, with a third kind of test

Spot-On ExpA (Zenodo 834781): 158 cells, 10 conditions (H2B or NLS, five excitation settings, 12 to 20 cells each, 4 repeats). 5 against 5 cells, 400 random splits, tracks with at least 5 points. The table above used 1,000 splits; the GEM row here was recomputed with 400.

| Data | Conditions | KS test on pooled steps | t-test on tracks | Mann-Whitney on tracks | t-test on cell or movie means |
|---|---|---|---|---|---|
| GEM | 4 | 0.92 to 1.00 | 0.60 to 0.92 | 0.55 to 0.93 | 0.03 to 0.07 |
| Spot-On | 10 | **0.76 to 0.98** | **0.51 to 0.85** | 0.66 to 0.86 | 0.02 to 0.07 |
| Independent simulated movies | 1 | 0.06 | 0.05 | 0.05 | 0.05 |

Cells were split at random, so differences between repeats are spread over both groups. Comparing whole repeats is a harder case and was not tested.

## Limits

* The splits reuse the same few movies, so the rates are not independent estimates.
* That all movies of a group share one condition is read from file names. Different wells or days may differ for real; the batch check reduces this doubt but does not remove it.
* Two datasets, one simple measure of motion. A movie is not always one cell. Movie means were not tested for power.

## What could be a contribution

1. Measure the false-difference rate over several public tracking datasets.
2. A tool that compares groups with the movie, cell or experiment as the unit, uses track uncertainty, says how many movies are needed, and shows the unusual-motion warning.
3. Test on data with a known answer: fake groups (no difference) and known differences (for example different particle sizes or simulated shifts).

## Before a decision

Read eLife 93183, the documentation of TrackIt, SMTracker, TrackAnalyzer and celltrackR; search Scopus for the same question; look at how recent tracking papers choose n.

## Prior work read on 2026-12-23 (relevant sections only)

| Source | Unit used when comparing groups |
|---|---|
| SMTracker (s41598-018-33842-9, 2018) | Two-sample Kolmogorov-Smirnov test on the displacement distributions |
| TrackAnalyzer (PMC10951927) | Example: Welch t-test on single trajectories, 741 from 18 cells against 1,209 from 14 cells |
| TrackIt (s41598-021-88802-7, 2021) | Compares conditions side by side; no group test found; bound fraction also as a mean over movies |
| TrackMateR (R package, comparison vignette) | One report per movie and one summary value per movie in the comparison plot. **Closest existing tool**; tests not checked in the code |
| High-throughput SMT (PMC11717362, eLife) | Subsampling shows cell-to-cell variability is the largest source; wells and biological replicates used. **Closest prior result**; no error rate of ordinary comparisons found |
| SPT guide 2025 (bioRxiv 2025.04.03.647105) | No advice on cells or replicates found in the text searched |
| QuantiTrack 2026 (bioRxiv 2026.02.19.706877) | Compares two treatments; unit of the comparison not found in the text searched |
| Simon, Weiss, van Teeffelen, Nature Reviews Methods Primers 4:66 (2024) | Keyword search of the full text, reproducibility and limitations sections read: documentation and data sharing; no advice on replicates or on tests between groups found |
| Garner et al., Biophys. J. 122, 767 (2023), PMC10027447 (search summary only) | GEMs in fission yeast: about 10-fold variation between cells, analysis of variance. **Must be cited and read** |

## Decision (2026-12-23)

**Go, provisionally.** The effect is large and repeats in two independent datasets. Open: a Scopus search (file not yet received), and a contribution beyond known statistics and beyond TrackMateR, which already reports one value per movie.

## Journal direction checked on 2026-12-24

**Candidate:** a survey of published tracking papers (what was counted in the main group comparison: tracks, cells, repeats, or not stated), combined with the measured false-difference rates.

* Surveys of this kind exist for other fields: Hurlbert 1984 (ecology), Lazic 2010 (neuroscience, 10.1186/1471-2202-11-5), Lazic et al. 2018 (cell culture and animal experiments, 10.1371/journal.pbio.2005282). None was found for particle tracking. The searches were web and Europe PMC only, so this is not proof that none exists.
* To read and cite: "Determining how many cells to average for statistical testing of microscopy experiments" (10.1083/jcb.202401074), close to the planning part.
* Feasible: Europe PMC lists 166 open research articles from 2023 to 2026 with single-particle or single-molecule tracking and cells in the title or abstract. Twelve were drawn at random (seed 99990017) to see whether the text can be read; full text came for all. Many do not compare groups, so more than 50 must be screened. These 12 must be left out of the survey.
* Rules (approved and frozen 2026-12-24): `docs/paper_survey/specification.md` (slightly wider search, 239 papers from 2022).
* Result (24 December 2026, preliminary, one AI reader, not checked by a person): 10 of 60 papers counted tracks (17%, 95% interval 9% to 28%); 22 were unclear. See `docs/paper_survey/results.md`.
* Rules (search, order, categories, second reader, handling of unclear papers) must be fixed before papers are scored. The survey describes the field; it must not accuse single papers.

**Not chosen:** leakage between training and test tracks of one cell. Effect small in practice data, and the safeguard is already used (10.7554/eLife.108797).
