# Study design: is the difference between two groups of tracks real?

Status: **design approved by the user 2026-12-23; freeze and single run approved the same day.** Hashes: `freeze.json`. The Scopus search should be read before the freeze.

## Question

When tracks from several cells or movies are compared between two conditions, how often do usual tests report a difference that is not there, which test can be trusted, and how many cells are needed to find a real difference?

## Data

| Role | Data | State |
|---|---|---|
| **Development** (seen) | GEM (4 conditions, 73 movies), Spot-On ExpA (10 conditions, 158 cells) | Used freely; never quoted as confirmation |
| **Confirmation** (unopened) | Zenodo 7063294 (CC0): proteins in U2OS cells, 5 to 15 regions per condition, some with two repeats | Only file names read |
| **Confirmation** (unopened) | Zenodo 7905013 (CC BY 4.0): vesicles in HeLa cells, about 12 markers | Only the record page read |

Before the freeze only file names, formats and the number of movies and tracks per condition may be read from the new data. No step size, no D, no test.
A condition is used if it has at least 6 movies with at least 10 usable tracks (3 against 3), or 10 movies for 5 against 5. Same marker and cell line are treated as one condition; two repeats of one protein are one condition with two batches.

### Change of data (2026-12-23, before the freeze; approved by the user the same day)

Reading names and track counts only (`examples/group_structure.py`) showed that the 161 vesicle files are crops of 54 movies. Only Rab5 (10 movies) and Rab11 (6) have enough independent movies. Treating crops as movies would be the mistake this study is about, so the vesicle set cannot carry the criteria.

Change: vesicles become a description only (Rab5, Rab11, and crops of one movie against crops of other movies). The second confirmation set becomes three sets from other laboratories, scored together, condition = construct or treatment:

| Set | Content (from file names) | Size, licence |
|---|---|---|
| Zenodo 7417870 | mRNA particles in *E. coli*, 12 constructs or treatments, about 26 to 138 cells each, several experiments per condition | 8 MB, CC BY 4.0 |
| Zenodo 18490732 | Human cells: control, two compounds, H2B; 22, 20, 18 and 6 cells | 15 MB, CC BY 4.0 |
| Zenodo 21185514 | DLD-1 cells: free Halo-NLS and RNA polymerase II; 33 and 43 cells | 86 MB, CC BY 4.0 |

### Rules fixed from names, readmes and counts (2026-12-23, no motion read)

* **Second set, 15 conditions:** 10 in bacteria (9 to 72 cells with at least 10 usable tracks), DMSO (22), ML (20), QC (18), free Halo-NLS (33), RNA polymerase II (24). A usable track has at least 4 one-frame steps.
* Bacteria: only cells recorded at 0.25 s (CFP construct: 0.15 s). `noAUGTsr` is excluded, because readme and files disagree about its frame interval. `24xMS2` has no cell with 10 tracks. The conditions share one organism and one laboratory, so they are less independent than their number suggests.
* H2B of 18490732 is excluded (no positions in the files). Of RNA polymerase II, the 24 of 43 files in the older MATLAB format are used; the others need a package that is not installed.
* **First set:** a condition is one construct (clones separate, two repeats merged) with at least 6 regions. A region is one movie of one cell (readme). Complete download, 170 of 170 checksums: **11 conditions** (H2B, HaloTag, HaloTag-NLS with 22 cells; NPM1 15; three RARA clones with 11 each; four RARA variants with 7 to 13); C88G and dDBD have 5 cells and are left out. One frame interval and one dye per condition (`SampleInfo.csv`).
* Main size: 5 against 5 where a condition has 10 movies, else 4 or 3.
* G5: H2B against free HaloTag (first set), RNA polymerase II against free Halo-NLS (second set).
* Bacterial cells hold few tracks (typically 10 to 25), so tests on tracks may mislead less there. G1 is not changed for this.
* Settings: 2,000 splits, seed 99990013, code `examples/group_run.py`.

The practice data was checked for the same problem: no GEM file shares a source movie, and Spot-On has one file per cell.

## Measure

Main: ln of the mean squared one-frame step per track (tracks with at least 5 points); group value = mean over movies of the movie means. It mixes D and localization noise, is simple, and is close to what labs use.
Secondary: ln of the covariance-based D per movie, which removes noise.

## Two kinds of truth

1. **No difference:** movies of one condition split at random into two groups (2,000 splits).
2. **Known difference:** the same splits with the squared steps of one group multiplied by 1.25, 1.5 or 2. This is real variation with an added, exactly known change.

Also: a positive control with a real difference (chromatin-bound H2B against free protein), and **whole repeats against each other**, where a "difference" may be real variation between days.

## Tests compared

Counting tracks or steps: Kolmogorov-Smirnov on pooled steps, Welch and Mann-Whitney on tracks. Counting movies: Welch on movie means (**reference**), Student, permutation, weighted random effects, bootstrap of movies, and a **moderated test** that borrows the spread between movies from the development data (idea from gene-expression analysis, Smyth 2004).

## What the practice run showed (development data)

Spread between movies (SD of ln) 0.12 to 0.48; error from the limited number of tracks 0.02 to 0.11. **More tracks per movie hardly help; more movies do.**

| Test | False differences at 3 / 4 / 5 movies per group | Worst condition at 5 | Finds a 1.5-fold change at 3 / 4 / 5 |
|---|---|---|---|
| Welch on movie means | 0.04 / 0.04 / 0.04 | 0.06 | 0.32 / 0.51 / 0.63 |
| Student on movie means | 0.05 / 0.05 / 0.05 | 0.06 | 0.40 / 0.56 / 0.66 |
| Weighted | 0.05 / 0.05 / 0.05 | 0.06 | 0.40 / 0.55 / 0.66 |
| Moderated, spread from the other dataset | 0.05 / 0.05 / 0.05 | **0.11** | 0.46 / 0.61 / 0.71 |
| Bootstrap of movies | **0.20 / 0.15 / 0.13** | 0.15 | (0.71 / 0.75 / 0.79, not valid) |

* The bootstrap gives too many false differences with few movies.
* The moderated test finds slightly more, but fails in conditions with unusually large spread (0.16 at 3 movies). **It will probably not pass the rule below.** It is kept as a secondary question.
* Weights by track number bring nothing here.

## Criteria (confirmation data, scored once, each new dataset separately)

Limits are 95% limits from resampling conditions. "Rate" is the mean over conditions at 5 against 5 movies, or 3 against 3 where fewer exist.

* **G1, problem is general:** the lower limit of the false-difference rate of Welch on tracks is above 0.20 in **both** new datasets.
* **G2, simple solution is safe:** Welch on movie means has an upper limit below 0.08 and no condition above 0.12, in both.
* **G3, planning works:** the share of found differences predicted from the development data (spread between movies only) is within 0.10 of the observed share, averaged over conditions, for changes of 1.25, 1.5 and 2 with 3, 4 and 5 movies.
* **G4, secondary, moderated test:** rate at most 0.06, no condition above 0.10, and at least 0.05 more differences found than Student at 3 movies. Expected to fail.
* **G5, sanity:** the positive control is found in at least 95% of splits at 5 against 5.

Repeats against each other and the noise-free D are reported without a criterion. If G1 fails, the claim is limited to the datasets where it holds.

**Rehearsal (practice data, each set scored with the other as development data, not a result):** G1 and G2 would pass in both. **G3 would fail in both** (largest error 0.20 for GEM, about 0.18 for Spot-On): the spread between movies differs a lot between laboratories. The final run uses both sets for planning, which may or may not suffice. The criterion is not loosened. G4 is on the edge (extra found differences 0.049 or 0.050 for Spot-On with different splits) and fails for GEM.

## How common is the mistake? (separate part)

From the Scopus list: a random sample of 50 research papers (2020 to 2026) that compare conditions by tracking. For each: unit counted in the test (steps, tracks, cells, repeats, not stated), number of cells, test. Rules written first; 15 papers coded twice. No paper is named as wrong; only shares are reported.

## Product

A small tool: tracks of two groups in; difference with a 95% range, counted per movie; number of movies needed for a chosen change; warning if a group moves in a way the models do not cover, or if the movies are too few. Built only after the freeze, tested on the confirmation run's outputs.

## Known limits

* Variation between cells in tracking data is known: Wieser et al., Soft Matter 2009, doi 10.1039/b902266j (about 350 cells, up to five times the uncertainty within a cell; abstract read); Garner et al. 2023. The Scopus list (27 records; titles and abstracts screened 2026-12-23) contains no study of false differences between groups or of the number of cells needed; the search covers titles, abstracts and keywords only.
* The statistics are known; the new parts would be the measurement across tracking data, the planning numbers, and the tool. **No novelty claim before the Scopus search.**
* Random splits reuse a few movies; rates within one condition are not independent, so conditions are the unit of the limits.
* A movie is not always a cell. Movies from one day can share a shift, so even movie means can be too optimistic; the repeats test shows how much.
* The first new dataset comes from the same cell line and technique as Spot-On, so it is not fully independent. The vesicles are.
* An added change multiplies noise and motion alike.

## Order

1. Approval of this design. 2. Scopus list read; changes, if any, approved. 3. Structure of the new data (names and counts only), code, tests. 4. Freeze. 5. One run, one scoring (minutes on the laptop). 6. Paper survey. 7. Tool.
