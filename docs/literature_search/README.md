# Structured literature search on intervals for D (2026-12-23)

Question: has anyone measured how often uncertainty intervals for the diffusion coefficient D of a **single short, noisy track** contain the true value, for
free, directed and confined motion, with an explicit output when D cannot be determined?

## Method

* Databases: PubMed, Europe PMC (title and abstract, includes bioRxiv) and arXiv, by `examples/literature_search.py`. Exact queries and counts are in
  `queries_2026-12-23.csv`; all 281 unique records are in `records_2026-12-23.csv` (abstracts left out).
* Recall check: 7 of 7 papers already known to be relevant were found. A first, narrower set of queries was discarded because it returned too few records.
* Screening: abstracts by keyword (interval, coverage, identifiability, REML, Bayesian, short tracks, noise), then titles by one reader. Extra: three full-text queries
  in Europe PMC and five web searches.
* Full text read in part: Ling 2022 (arXiv version), Mellnik 2015 (arXiv version), Relich 2016 (arXiv version), Han 2026, Boles 2026 (preprint, first third).

**Limits.** This is a structured search, not a full systematic review: one screener, no Scopus, Web of Science or Google Scholar, no citation chasing, and
keyword screening can miss papers. Ling 2022 was not among the abstracts flagged for coverage; it was found by a separate web search. **Others may have been
missed in the same way.**

## Closest prior work

| Paper | What it does | What it does not do (as far as read) |
|---|---|---|
| **Ling, Lysy et al., Ann. Appl. Stat. 16(3), 1747-1773 (2022)**, doi:10.1214/21-AOAS1565 | **Reports actual coverage of 95% intervals for log D and the subdiffusion exponent**, with noise and drift, in simulation (500 tracks) **and on real beads with D known from Stokes-Einstein**. Shows undercoverage caused by an identifiability problem | Tracks have 1,800 positions; intervals are Wald (estimate +/- 1.96 SE); no confined (OU) model; no "not identified" output |
| Calderon, Phys. Rev. E 93, 053303 (2016) | Exact likelihood for confined motion with noise **and motion blur**, single track; can use external noise estimates; Python code | Abstract only read; it mentions bias and consistency, not coverage |
| Calderon, Phys. Rev. E 88, 012707 (2013) | Small-sample bias of confinement parameters with noise | No interval coverage |
| Relich et al., Phys. Rev. E 93, 042401 (2016) | ML for D with missing frames, blur and per-point noise | No coverage found in the text |
| Mellnik et al. (2015), arXiv:1509.03261 | Joint ML of drift and D by profile likelihood | No intervals or coverage found; no localization noise |
| Boles et al., J. Chem. Phys. 165, 174108 (2026) | Bayesian intervals for D from short tracks; warns that they can be misleadingly narrow | Brownian only; no coverage test found in the part read |
| Han et al. (2026), arXiv:2610.19888 | States that D and noise are not separately identifiable for fBM as H approaches 0; advises calibrating the noise on immobile particles | Holds noise fixed; reports sampling spread, not interval coverage |
| Seckler, Metzler, Nat. Commun. 13 (2022) | Neural networks with calibrated uncertainty for the anomalous exponent | Not D intervals from a mechanistic model |

A user report from December 2026 (StochasticForceInference, GitHub issue 8) describes 95% error bars on D covering far too rarely on many 10-frame tracks. It was
seen only as a search summary and is not peer reviewed. If confirmed, it supports the practical need.

## What we may and may not claim

**Not allowed:** "first to measure coverage of D intervals in particle tracking". Ling et al. did that. Also not new: noise-aware likelihood, blur correction, drift by
profile likelihood, REML, confined motion with noise, and the advice to calibrate the noise.

**Supported, with the limits above:**

> Coverage of intervals for D has been reported for long tracks (1,800 positions). In a structured search we did not find a coverage study for short tracks
> (10 to 120 positions) that includes confined motion with localization noise, nor a method that states when D is not identified.

What is left as the contribution: (1) a coverage map for short tracks including confinement; (2) closed, one-sided and not-identified outputs; (3) how wrong
noise values break the intervals; (4) a pre-registered, frozen confirmation. This is **modest but defensible**.

## Citation details confirmed at Crossref (2026-12-23)

R23 (Raue et al. 2009, all seven authors), R24 (doi:10.1080/01621459.1987.10478472), R25 (82(397), 171-185), R30 (now J. Chem. Phys. 165(17), 174108, Boles et al.),
R32 (Michalet & Berglund, Phys. Rev. E 85, 061916, 2012). R31 is still unconfirmed.

## Possible real test with a known D

* Ling et al. used 1 um polystyrene beads in water and glycerol. No public download was found; the authors could be asked.
* Dryad doi:10.5061/dryad.db56v (CC0): **videos**, not tracks, of 20 to 500 nm beads, 21 to 244 MB each. The paper reports that classical Stokes-Einstein holds only above
  roughly 150 to 300 nm. Using it would need our own tracking, temperature and pixel size, which were not checked.
