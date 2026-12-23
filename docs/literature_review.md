# Literature review and research-gap matrix (Milestone 5)

**Update 2026-12-23:** a structured search found closer prior work and corrected several citations. Read `docs/literature_search/README.md` first; it replaces the novelty
assessment below.

Status: compiled 2026-12-21. **Targeted, not systematic.** This review extends
`docs/milestone2/01_literature_review_and_gap.md` (references R1–R19, compiled 2026-12-16), which stays the record for those entries.
New references R20–R32 cover the questions raised by Milestones 2–4:

* likelihood inference for confined motion with noise;
* small-sample bias;
* boundary and non-identified likelihood asymptotics;
* bootstrap interval theory;
* independent localisation-precision estimates.

## 0. Verification rules

* **V (verified):** title, authors, venue, year and DOI were confirmed on a publisher, PubMed/PMC, APS or
  arXiv record, found by web search on 2026-12-21.
* **P (partly verified):** the work exists, but one detail (usually the DOI, pages or authors) came only from an aggregator,
  a citing reference list, or an inferred pattern. It must be checked before it appears in a manuscript.
* **U:** not verified. Never cite.
* **Full texts were not read.** Descriptions come from abstracts or publisher summaries. No numerical results from
  these papers are used anywhere in the project. Statements that a paper does *not* do something are abstract-level.

## 1. New references

| # | Reference | Status | Relevance (abstract-level) |
|---|---|---|---|
| R20 | N. Hoze, D. Holcman, "Recovering a stochastic process from super-resolution noisy ensembles of single-particle trajectories", *Phys. Rev. E* 92, 052109 (2015). doi:10.1103/PhysRevE.92.052109; arXiv:1509.02312 | V | **Full text partly read (ar5iv, sections 1–3.5 verbatim; the rest only via a summary).** Moment (Feller-type) estimators of drift and diffusion pooled over *ensembles* of trajectories; OU case given. The noisy diffusion estimator has an upward offset σ²/Δt, corrected as D̃ = D_Δt − σ²/Δt. **No confidence intervals or coverage. No discussion of aliasing at large κΔt** (sections 4–5 checked only through the summary). |
| R21 | C. P. Calderon, "Correcting for bias of molecular confinement parameters induced by small-time-series sample sizes in single-molecule trajectories containing measurement noise", arXiv:1304.4196 (2013); published as *Phys. Rev. E* 88, 012707 (2013) | V (arXiv lists related DOI 10.1103/PhysRevE.88.012707; sole author C. P. Calderon) | **Full text read (arXiv v2 HTML, 2026-12-21).** 1D stationary OU plus reflected BM; noise ψᵢ = xᵢ + εᵢ. Joint MLE of κ, σ², R via the Kalman-filter likelihood. Bias correction for κ̂ (Tang–Chen expansion); corral radius from it. Reports point bias only: κ̂ biased upward; in one example D̂ 0.23 vs true 0.20. **No confidence-interval coverage. No discussion of a noise–κ/D trade-off.** The correction is stated not to be justified for σ and R when R > 0. |
| R22 | J. T. Bullerjahn, G. Hummer, "Maximum likelihood estimates of diffusion coefficients from single-particle tracking experiments", *J. Chem. Phys.* 154, 234105 (2021). doi:10.1063/5.0038174; arXiv:2011.09955 | V | MLE of D under static and dynamic noise, extended to mixtures. Established baseline for the noise-aware Brownian likelihood used here. |
| R23 | A. Raue, C. Kreutz, T. Maiwald, J. Bachmann, M. Schilling, U. Klingmüller, J. Timmer, "Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood", *Bioinformatics* 25(15), 1923–1929 (2009). doi:10.1093/bioinformatics/btp358 | V (author list from memory: **check**) | Profile likelihood to detect structural and practical non-identifiability. This is the standard framing for Milestone 3's σ/(D, κ) ridge and for the open intervals. |
| R24 | S. G. Self, K.-Y. Liang, "Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions", *J. Am. Stat. Assoc.* 82(398), 605–610 (1987). JSTOR 2289471 | P (DOI 10.2307/2289471 inferred, not confirmed) | The likelihood-ratio distribution changes when the true parameter lies on the boundary of the parameter space. Relevant to σ → 0 in Milestones 3–4. |
| R25 | B. Efron, "Better bootstrap confidence intervals", *J. Am. Stat. Assoc.* 82(397), 171– (1987) | P (DOI 10.1080/01621459.1987.10478410 and pages 171–200 from a citing list; pages conflict between sources) | The BCa interval. Relevant to the Milestone 4 remedies. |
| R26 | A. C. Davison, D. V. Hinkley, *Bootstrap Methods and their Application*, Cambridge University Press (1997). doi prefix 10.1017/CBO9780511802843 | P (book-level DOI not seen directly; chapter DOIs under this prefix confirmed) | Standard reference for percentile, basic, studentised and BCa intervals and their behaviour under bias (cited in the Milestone 4 report). |
| R27 | H. D. Patterson, R. Thompson, "Recovery of inter-block information when block sizes are unequal", *Biometrika* 58(3), 545–554 (1971). doi:10.1093/biomet/58.3.545 | V | Origin of REML: likelihood of error contrasts. Basis for removing the drift degree-of-freedom bias (Milestone 4). |
| R28 | K. I. Mortensen, L. S. Churchman, J. A. Spudich, H. Flyvbjerg, "Optimized localization analysis for single-molecule tracking and super-resolution microscopy", *Nat. Methods* 7, 377–381 (2010). doi:10.1038/nmeth.1447 | V | Localisation-precision formulas, a source of an *external* σ estimate (Milestone 3 remedy). |
| R29 | M. Lindén, V. Ćurić, E. Amselem, J. Elf, "Pointwise error estimates in localization microscopy", *Nat. Commun.* 8, 15115 (2017). doi:10.1038/ncomms15115 | V | Per-localisation uncertainty estimated from the image data. A realistic, imperfect external σ (Milestone 3 remedy and its sensitivity analysis). |
| R30 | "Anchored Brownian motion and Bayesian methods for the analysis of single particle tracking data", bioRxiv (2026). doi:10.64898/2026.04.20.719631 | P (preprint; authors not retrieved; not peer reviewed) | Reports that small-sample errors in D are "typically left unquantified" and that credible intervals can be misleadingly narrow. Directly relevant to the calibration question. |
| R31 | "Practical considerations for accurate estimation of diffusion parameters from single-particle tracking in living cells", bioRxiv (2025). doi:10.1101/2025.06.12.659344 | P (preprint; authors not retrieved) | Exposure and sampling effects on MSD-based fBM inference. Relevant to motion blur, which this project does not model. |
| R32 | X. Michalet, A. J. Berglund, "Optimal diffusion coefficient estimation in single-particle tracking", *Phys. Rev. E* 85, 061916 (2012) | U (volume and article number seen on a NIST PDF; title from memory) | Do not cite until verified. |

## 2. What Milestones 2–4 found, set against the literature

| Project finding | Status in the literature | Consequence |
|---|---|---|
| M2: profile-interval failures caused by path-dependent nuisance optimisation | Numerical artefact of our implementation. Profile likelihood as a method is established (R23). | Bug fix, not a contribution. |
| M3: σ/(D, κ) aliasing in noisy OU leads to an upward D bias and undercoverage | Small-sample bias of noisy confinement parameters (R21) and OU estimator bias with noise (R20) are established. The non-identifiability framing is standard (R23); the boundary-LR distortion is classical (R24). | Bias in kind is established. After reading R20 and R21 (2026-12-21): neither evaluates interval coverage or describes the σ²/(D/κ) aliasing ridge. A coverage map over (n, x, κΔt) and the explicit aliasing limit (B − e₁e₁ᵀ) were not found in these two papers. This is still not a novelty claim: no systematic search has been done. |
| M4: drift dof + σ boundary → low D bias; percentile bootstrap doubles it | The (m − 1)/m effect is elementary; REML is the classical remedy (R27); percentile failure under bias is textbook (R25, R26). | Not new. Use it as a design lesson: the percentile interval must not be primary. |
| Intervals for D are rarely evaluated for coverage in short, noisy SPT tracks | R30 states that small-sample errors are usually unquantified (abstract-level). The searches found no coverage study, which is **not** evidence that none exists. | Coverage-validated uncertainty is a plausible, modest gap. |

## 3. Research-gap matrix (updated)

G1–G4 are from the Milestone 2 review. G5 and G6 are new. Scores are judgements, not measurements.

| Gap | Question | Prior work | Novelty | Value | Feasibility (8 GB CPU) | Risk |
|---|---|---|---|---|---|---|
| G1 | Do noise-aware mechanistic likelihood statistics, as scale-free classifier inputs, improve robustness under controlled shifts? | Components established (R2, R7–R9, R19) | Low–moderate, unestablished | High | High | Classification gains may be small. Benchmark v2 (scale-free) already removed the D shortcut. |
| G2 | Per-step diffusive ↔ directed state inference | R7, R8, R17 | Low | Moderate | High | Component only |
| G3 | Calibrated uncertainty and OOD detection for classical/hybrid classifiers | R15, R16 (deep models) | Moderate | High | High | Needs a calibration protocol |
| G4 | CTRW identification with a noisy renewal likelihood | Unknown | Unknown | Moderate | Low | High |
| **G5 (new)** | **Identifiability-aware, coverage-validated intervals for D in noise-aware SPT likelihoods.** Profile + REML for drift + external σ with sensitivity, explicit "not identified" output, validated by coverage across (n, x, κΔt, Pe, gaps) and on held-out conditions | Bias corrections exist (R21); noise-aware MLE (R2, R22); identifiability via profiles (R23); BCa/REML (R25, R27) | **Low–moderate.** The combination and the systematic coverage validation were not found. Each part is established. | High for SPT practice: intervals that are honest about when D is not identified. Directly builds on M2–M4. | High: everything is closed-form Gaussian; Phase 3.3 infrastructure exists | Small effect if real data sit in the identified regime; it must be shown on real tracks (M6–M8) |
| G6 (new) | Physics-constrained classification that **abstains** when the mechanistic parameters are not identified | Abstention/selective prediction is general ML; not found for SPT in these searches | Moderate, unestablished | Moderate | High | Overlaps G3 |

### Assessment (input to Milestone 10; no decision taken here)

* **G5 has the strongest evidence base inside this project.** Three milestones measured the failure modes that it would
  correct, and the evaluation infrastructure (coverage, Wilson intervals, interval categories) already exists.
* It is a **statistics-methodology contribution with a physical model at its core**: mechanistic likelihoods with
  explicit units and noise models. It is not "physics-informed deep learning" and must not be described as such.
* R20 and R21 were read on 2026-12-21; R20 sections 4–5 only through a summary. Neither reports interval coverage, so G5
  survives this check. A systematic search is still required before any novelty statement.
* G1 stays a candidate for the classification side. G5 and G1 can share infrastructure.

## 4. Context for the application (kept separate from the scientific claims)

A search confirmed that Prof. Yasushi Okada (University of Tokyo) works in single-molecule biology and imaging,
including the motility of the single-headed kinesin KIF1A (Wikipedia and KAKEN summaries, abstract-level).
This project has no connection to that lab, and none may be implied. Any UTRIP text that mentions this research
area must be checked against the lab's own publication list first.

## 5. Next verification steps

1. Done for R21 (full) and R20 (partly): point bias only, no coverage. Read R20 sections 4–5 verbatim.
2. Confirm the DOIs and author lists for R23, R24, R25, R30 and R31 at doi.org.
3. Verify or drop R32.
4. A systematic search is still required before any novelty claim: databases, search strings, dates, inclusion criteria.

## Sources searched (2026-12-21)

[PubMed: Raue 2009](https://pubmed.ncbi.nlm.nih.gov/19505944) ·
[Self & Liang 1987 (PDF)](https://pages.stat.wisc.edu/~larget/Stat998/Fall2015/Self-Liang-1987.pdf) ·
[APS: Hoze & Holcman 2015](https://link.aps.org/doi/10.1103/PhysRevE.92.052109) ·
[arXiv:1509.02312](https://arxiv.org/pdf/1509.02312) ·
[arXiv:1304.4196 (Calderon)](https://arxiv.org/abs/1304.4196) · [arXiv HTML v2](https://arxiv.org/html/1304.4196v2) · [ar5iv 1509.02312](https://ar5iv.labs.arxiv.org/html/1509.02312) ·
[Peeref listing for PRE 88, 012707](https://www.peeref.com/works/14655901) ·
[Bullerjahn & Hummer (Frankfurt repository)](https://publikationen.ub.uni-frankfurt.de/opus4/frontdoor/index/index/docId/72312) ·
[arXiv:2011.09955](https://arxiv.org/abs/2011.09955) ·
[Cambridge Core: Davison & Hinkley](https://www.cambridge.org/core/books/bootstrap-methods-and-their-application/ED2FD043579F27952363566DC09CBD6A) ·
[Rothamsted repository: Patterson & Thompson](https://repository.rothamsted.ac.uk/item/98zyz/recovery-of-inter-block-information-when-clock-sizes-are-unequal) ·
[Scilit: Patterson & Thompson](https://scilit.com/publications/2de1302932f073d380a151668b879112) ·
[Nature Methods: Mortensen 2010](https://www.nature.com/articles/nmeth.1447) ·
[PMC: Lindén 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5418599) ·
[Sciety: anchored BM preprint](https://sciety.org/articles/activity/10.64898/2026.04.20.719631) ·
[Sciety: practical considerations preprint](https://sciety.org/articles/activity/10.1101/2025.06.12.659344) ·
[NIST PDF, PRE 85, 061916](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=909334) ·
[Wikipedia: Yasushi Okada](https://en.wikipedia.org/wiki/Yasushi_Okada) ·
[KAKEN project 25293046](https://kaken.nii.ac.jp/en/grant/KAKENHI-PROJECT-25293046/) ·
[Informa citing list for Efron 1987](https://informahealthcare.com/doi/ref/10.1080/01621459.2022.2093725?scroll=top)
