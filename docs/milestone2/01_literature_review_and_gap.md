# Milestone 2 — Literature review and research-gap assessment

Status: **preliminary**. Compiled 2026-12-16.

## 0. How the references were verified

All references below were located with web search on 2026-12-16. For each one
the title, authors, venue, year and DOI/identifier were checked against at
least one publisher, PubMed/PMC, arXiv or institutional-repository record, and
the problem/method description was taken from the abstract or the publisher's
summary.

**Full texts were not read.** Therefore:

- No performance numbers from these papers are quoted anywhere in this project.
- Statements about what a method does *not* do are based on abstracts. They
  are marked "(abstract-level)" and must be checked against the full text
  before they appear in a manuscript.
- This is not a systematic review. Two targeted searches for prior work that
  combines noise-aware mechanistic likelihood statistics with learned
  classifiers found no direct match. That is **not** evidence of novelty.

References that could **not** be fully verified are listed separately in §3.

## 1. Verified references

| # | Reference | Problem addressed | Method | Data | Limitation relevant to this project (abstract-level) |
|---|---|---|---|---|---|
| R1 | X. Michalet, "Mean square displacement analysis of single-particle trajectories with localization error: Brownian motion in an isotropic medium", *Phys. Rev. E* 82, 041914 (2010). doi:10.1103/PhysRevE.82.041914 | Reliability of MSD-based estimates of D under localization error | MSD analysis; identifies the reduced localization error σ²/(DΔt) as the controlling parameter | Theory + simulation | Brownian motion only; estimation, not classification |
| R2 | A. J. Berglund, "Statistics of camera-based single-particle tracking", *Phys. Rev. E* 82, 011917 (2010). doi:10.1103/PhysRevE.82.011917 | Effect of static localization noise and motion blur on diffusion estimates | Maximum-likelihood estimator of D and localization noise; Fisher information; motion-blur coefficient | Theory + simulation | Brownian motion only |
| R3 | C. L. Vestergaard, P. C. Blainey, H. Flyvbjerg, "Optimal estimation of diffusion coefficients from single-particle trajectories", *Phys. Rev. E* 89, 022726 (2014). doi:10.1103/PhysRevE.89.022726 | Optimal D estimation for short, noisy trajectories | Covariance-based estimator (CVE), compared against MSD fitting and MLE | Theory, simulation, experimental (hOGG1 on DNA) | Brownian estimation, not model classification |
| R4 | N. Monnier, S.-M. Guo, M. Mori, J. He, P. Lénárt, M. Bathe, "Bayesian approach to MSD-based analysis of particle motion in live cells", *Biophys. J.* 103(3), 616–626 (2012). doi:10.1016/j.bpj.2012.06.029 | Automatic classification of particle motion among competing models | Bayesian model comparison on MSD curves, accounting for MSD correlations | Simulated + experimental (chromosomes, kinetochores, receptors) | Works on MSD summaries rather than the full trajectory likelihood |
| R5 | S. Thapa, M. A. Lomholt, J. Krog, A. G. Cherstvy, R. Metzler, "Bayesian analysis of single-particle tracking data using the nested-sampling algorithm: maximum-likelihood model selection applied to stochastic-diffusivity data", *Phys. Chem. Chem. Phys.* 20, 29018–29037 (2018). doi:10.1039/C8CP04043E | Per-trajectory model ranking | Nested-sampling Bayesian model selection among BM, FBM and diffusing-diffusivity models | Synthetic + hydrogel tracer data | Model set differs from ours (no OU or directed/switching) |
| R6 | F. Persson, M. Lindén, C. Unoson, J. Elf, "Extracting intracellular diffusive states and transition rates from single-molecule tracking data", *Nat. Methods* 10, 265–269 (2013). doi:10.1038/nmeth.2367 (vbSPT) | Number of diffusive states and transition rates from short trajectories | Variational Bayesian HMM over diffusive states | Hfq in live *E. coli* | Diffusive states only (no directed or confined); a later study reports that it does not fully account for experimental noise sources (secondary claim, not checked) |
| R7 | N. Monnier, Z. Barry, H. Y. Park, K.-C. Su, Z. Katz, B. P. English, A. Dey, K. Pan, I. M. Cheeseman, R. H. Singer, M. Bathe, "Inferring transient particle transport dynamics in live cells", *Nat. Methods* 12(9), 838–840 (2015). doi:10.1038/nmeth.3483 (HMM-Bayes) | Stochastic switching between diffusive and directed states | HMM with Bayesian model selection over diffusive/directed state sets | mRNP complexes in neurons; kinetochores | Directly overlaps our switching class. Per-step state inference for diffusive↔directed switching is **established** |
| R8 | P. J. Slator, C. W. Cairo, N. J. Burroughs, "Detection of diffusion heterogeneity in single particle tracking trajectories using a hidden Markov model with measurement noise propagation", *PLoS ONE* 10(10), e0140759 (2015). doi:10.1371/journal.pone.0140759 | Diffusion heterogeneity within and between trajectories | Bayesian HMM including localization accuracy | LFA-1 receptor data | Reports that omitting localization accuracy causes false switching detection. Noise-aware HMMs are **established** |
| R9 | F. Simon, J.-Y. Tinevez, S. van Teeffelen, "ExTrack characterizes transition kinetics and diffusion in noisy single-particle tracks", *J. Cell Biol.* 222(5), e202208059 (2023). doi:10.1083/jcb.202208059 | Transitions between immobile and diffusive states with noisy localization | Maximum-likelihood multi-state Markov model with explicit localization error and a sliding-window approximation | Simulated + bacterial envelope proteins | Markovian diffusive/immobile states. Overlaps our CTRW surrogate (immobile/mobile), but does not model renewal-type heavy-tailed waiting times |
| R10 | P. Kowalek, H. Loch-Olszewska, J. Szwabiński, "Classification of diffusion modes in single-particle tracking data: Feature-based versus deep-learning approach", *Phys. Rev. E* 100, 032410 (2019); arXiv:1902.07942 | Diffusion-mode classification | Random forest / gradient boosting on hand-crafted features vs CNN | Simulated trajectories | Feature-based vs deep learning; features are not mechanistic likelihoods (abstract-level). Volume/article number confirmed only through a citing paper's reference list |
| R11 | N. Granik, L. E. Weiss, E. Nehme, M. Levin, M. Chein, E. Perlson, Y. Roichman, Y. Shechtman, "Single-particle diffusion characterization by deep learning", *Biophys. J.* 117(2), 185–192 (2019). doi:10.1016/j.bpj.2019.06.015 | BM / FBM / CTRW classification and parameter estimation | Convolutional neural network | Simulated + experimental | Purely learned; robustness to unseen parameter ranges not the focus (abstract-level) |
| R12 | G. Muñoz-Gil et al. (34 authors), "Objective comparison of methods to decode anomalous diffusion", *Nat. Commun.* 12, 6253 (2021). doi:10.1038/s41467-021-26320-w; arXiv:2105.06766 (AnDi 1) | Benchmark: anomalous exponent, model classification, change-point segmentation | Community challenge | AnDi simulated datasets | Model set (ATTM, CTRW, FBM, LW, SBM) differs from ours. Reports ML outperforming classical approaches on that benchmark |
| R13 | G. Muñoz-Gil et al., "Quantitative evaluation of methods to analyze motion changes in single-particle experiments", *Nat. Commun.* 16, 6749 (2025). doi:10.1038/s41467-025-61949-x; arXiv:2311.18100 (AnDi 2) | Benchmark for heterogeneity / motion changes | Community challenge with a simulation library | Simulated trajectories and videos | Focus is heterogeneity and changepoints. Relevant to switching |
| R14 | H. D. Pinholt, S. S.-R. Bohr, J. F. Iversen, W. Boomsma, N. S. Hatzakis, "Single-particle diffusional fingerprinting: A machine-learning framework for quantitative analysis of heterogeneous diffusion", *PNAS* 118(31), e2104624118 (2021). doi:10.1073/pnas.2104624118 | Interpretable classification of heterogeneous diffusion | 17 descriptive features, logistic regression, LDA ranking | Simulated + several experimental systems | Feature-based; whether any features are likelihood-derived must be checked in the full text |
| R15 | H. Seckler, R. Metzler, "Bayesian deep learning for error estimation in the analysis of anomalous diffusion", *Nat. Commun.* 13, 6717 (2022). doi:10.1038/s41467-022-34305-6 (an Author Correction to the reference list exists) | Calibrated uncertainty for classification/regression | SWAG Bayesian deep learning | AnDi-type simulations | Uncertainty for *deep* models. Calibration for classical or hybrid models not addressed (abstract-level) |
| R16 | X. Feng, H. Sha, Y. Zhang, Y. Su, S. Liu, Y. Jiang, "Reliable deep learning in anomalous diffusion against out-of-distribution dynamics", *Nat. Comput. Sci.* 4(10), 761–772 (2024) | Failure of deep models on out-of-distribution dynamics | Evaluation framework and an OOD-detection baseline | Simulated + experimental | Directly relevant to OOD. Targets OOD *model families* (unknown diffusion models) rather than parameter-range shifts (abstract-level). DOI not retrieved |
| R17 | J. Kæstel-Hansen et al. (incl. N. S. Hatzakis, T. Kirchhausen), "Deep learning-assisted analysis of single-particle tracking for automated correlation between diffusion and function", *Nat. Methods* (2025). doi:10.1038/s41592-025-02665-8; preprint bioRxiv doi:10.1101/2023.11.16.567393 (DeepSPT) | Temporal segmentation + diffusional fingerprinting + task classification | Ensemble of uncertainty-calibrated U-Nets plus feature fingerprinting | Simulated + experimental | Learned segmentation. Reports evaluation on a wider diffusion-parameter range than training (search summary of the preprint) |
| R18 | M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations", *J. Comput. Phys.* 378, 686–707 (2019). doi:10.1016/j.jcp.2018.10.045 | PDE-constrained learning | PDE residual losses | — | Cited only to define terminology. **The method proposed here is not a PINN** |
| R19 | C. P. Calderon, "Motion blur filtering: a statistical approach for extracting confinement forces and diffusivity from a single blurred trajectory", arXiv:1510.06062; published version *Phys. Rev. E* 93, 042401 (2016), per the APS accepted-manuscript link (doi:10.1103/PhysRevE.93.042401) | Likelihood inference for confined (OU) motion with noise and blur | Modified Kalman filter likelihood | Simulation | Shows that exact likelihood inference for noisy confined motion is **established** |

## 2. Capability comparison

Symbols: ✓ addressed (abstract-level); ~ partially or approximately; ✗ not addressed in the abstract; ? not verifiable without the full text.

| Method | Brownian | Directed | Confined | CTRW / immobile | Switching state inference | Localization-noise model | Missing frames | Calibrated uncertainty | Parameter OOD evaluated |
|---|---|---|---|---|---|---|---|---|---|
| MSD fitting (R1) | ✓ (D) | ? | ? | ✗ | ✗ | ✓ | ? | ✗ | ✗ |
| Berglund MLE / CVE (R2, R3) | ✓ (D) | ✗ | ✗ | ✗ | ✗ | ✓ | ? | ✓ (Fisher/CRB) | ✗ |
| MSD-Bayes (R4) | ✓ | ✓ | ✓ | ? | ✗ | ? | ? | ✓ (model probabilities) | ? |
| Nested-sampling selection (R5) | ✓ | ~ (drift in related work) | ✗ | ✗ | ✗ | ? | ? | ✓ | ? |
| vbSPT (R6) | ✓ | ✗ | ✗ | ~ | ✓ (diffusive) | ~ | ? | ✓ | ? |
| HMM-Bayes (R7) | ✓ | ✓ | ✗ | ✗ | ✓ | ? | ? | ✓ | ? |
| Slator HMM (R8) | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ? | ✓ | ? |
| ExTrack (R9) | ✓ | ✗ | ✗ | ✓ (immobile, Markov) | ✓ | ✓ | ? | ? | ? |
| Feature RF / CNN (R10, R11, R14) | ✓ | ✓ | ✓ | ✓ (CTRW in R11) | ✗ | implicit (training data) | ? | ✗ | ? |
| Bayesian DL (R15) | ✓ | ? | ? | ✓ | ✗ | implicit | ? | ✓ | ? |
| OOD-aware DL (R16) | ✓ | ? | ? | ✓ | ✗ | implicit | ? | ~ | ✓ (OOD dynamics) |
| DeepSPT (R17) | ✓ | ✓ | ✓ | ? | ✓ (segmentation) | implicit | ? | ✓ | ✓ (wider D range) |
| DeepTRACE (§3) | ? | ? | ? | ? | ✓ (segmentation) | ? | ? | ? | ? |

## 3. References that need manual verification

| Reference | Why not fully verified |
|---|---|
| DeepTRACE: "DeepTRACE: Flexible Machine Learning for Analysis and Discovery in Single Molecule Tracks", bioRxiv doi:10.1101/2025.05.15.654348 | The preprint record is verified. A *Communications Biology* version (doi:10.1038/s42003-026-09899-y, reportedly April 2026) appeared only in a search summary and a news item; the publisher page required authentication. Authors not retrieved |
| Schirripa Spagnolo & Luin (2024), "Trajectory Analysis in Single-Particle Tracking: From Mean Squared Displacement to Machine Learning Approaches", PMC11354962 | Journal not confirmed |
| "Review of Machine Learning for Single-Particle Tracking: Methods, Challenges, and Biophysical Insights", ACS, doi:10.1021/cbmi.5c00146 | Authors and year not retrieved |
| Hoze & Holcman (2015), MLE for noisy OU trajectories (*Phys. Rev. E*) | Mentioned in a search summary only; title and DOI not retrieved |

## 4. Research-gap assessment

| Gap | Description | Novelty | Usefulness | Feasibility (CPU only, 8 GB) | Data | Comparability | Undergraduate paper? |
|---|---|---|---|---|---|---|---|
| **G1** | Do noise-aware, mechanistic likelihood statistics (exact Gaussian likelihoods of drift-diffusion and OU models with a static localization-noise observation model, plus HMM switching/intermittency surrogates), used as **spatially scale-free inputs to a learned classifier**, reduce shortcut reliance and improve robustness under controlled single-factor shifts (noise, length, missing frames, parameter range) compared with feature-based ML and pure likelihood model selection? | **Low–moderate, unestablished.** Every component is established (R2, R7–R9, R19); the combination and the controlled robustness evaluation were not found in a limited search. Novelty cannot be claimed without a systematic review | High for this project: directly tests the scale/D shortcut found in the Stage A audit | High (closed-form Gaussian likelihoods, n ≤ 60) | Synthetic v1 + documented OOD simulations | Strong: identical splits, ablations isolating the noise model and the likelihood component | Yes, as a **controlled evaluation study**, not as a new algorithm |
| G2 | Per-step diffusive↔directed state inference in short noisy tracks | **Low** (R7, R8, R17) | Moderate | High | v1 has per-step labels | Good | Only as a component |
| G3 | Calibrated uncertainty and OOD detection for classical/hybrid SPT classifiers | Moderate (R15 and R16 address deep models) | High | High | Synthetic | Needs calibration protocol | Possible follow-up |
| G4 | CTRW identification in very short tracks using a renewal (non-Markov) likelihood with noise | Unknown; scientifically interesting | Moderate | **Low**: a noisy renewal likelihood is non-trivial; 12/100 v1 CTRW tracks have 0 jumps | Synthetic | Weak | Risky |

### Selection

**G1 is selected**, with G2 kept as a diagnostic component. It was chosen because it
directly tests a confound already measured in this repository (class-dependent
D ranges; RF accuracy drops when scale features are removed). It has
falsifiable predictions (§5 of `02_method_specification.md`) and a fair ablation
structure. It was **not** chosen because it is easy.

### What is claimed and what is not

- **Claimed (if the evidence supports it):** an empirical answer, on a
  documented synthetic benchmark, to whether mechanistic noise-aware likelihood
  statistics improve robustness relative to the specified baselines under the
  specified shifts.
- **Not claimed:**
  - a new inference algorithm;
  - biological validity;
  - novelty of any individual component;
  - superiority over HMM-Bayes, ExTrack, vbSPT or DeepSPT. None of these
    were run here; they are cited, not benchmarked.
