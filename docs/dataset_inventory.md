# Experimental SPT dataset inventory (Milestone 6)

Status: compiled 2026-12-21 from repository metadata, the linked preprint and the code README. **No data have been
downloaded.** Everything below is as stated by the sources. "Not stated" means the pages read did not give it; the
value may still be inside the data archives.

## 1. Candidates

### D1 — Spot-On experimental data (Hansen, Woringer, Grimm, Lavis, Tjian, Darzacq)

| Field | Value |
|---|---|
| Record | Zenodo, doi:10.5281/zenodo.834781 (v1, 2017-07-25; latest in its chain) |
| Licence | CC BY 4.0 |
| Linked paper | Not linked on the record. The title names Spot-On, and the authors match the Spot-On paper; the journal citation must be verified before use. |
| System | Live-cell photoactivation SPT (spaSPT) of nuclear proteins: U2OS Halo-CTCF, U2OS H2B-Halo-SNAP, U2OS Halo-3xNLS, mESC Halo-Sox2. Dyes PA-JF549 / PA-JF646. Andor iXon Ultra 897. |
| Experiments | ExpA: about 100 Hz (9.5 ms exposure + about 447 µs). ExpB: frame-rate series of about 201, 167, 134, 74 and 50 Hz. 1,064 experiments in total; 30,000 frames per cell. |
| Format | Per-condition zips, 12 CSV + 12 MATLAB, 40–107 MB each, 1.4 GB in total, with md5 checksums. CSV columns `frame`, `t`, `trajectory`, `x`, `y`; x and y in µm; **unit of `t` not stated**. |
| Tracking | Custom MTT (Matlab). The settings include max D 20 µm²/s and 1 frame of blinking (gap) allowed. |
| Calibration | Pixel size not stated (coordinates are already in µm). **Localisation precision not stated** (the MTT "localisation error" value is a tracking setting, not a measurement). |
| Labels | None. Conditions (protein, dye, frame rate) are known; motion states are not. |
| Track lengths | Not stated. spaSPT tracks are typically very short; to be measured after download. |

### D2 — Intracellular nanovesicle tracking (Sittewelle & Royle)

| Field | Value |
|---|---|
| Record | Zenodo, doi:10.5281/zenodo.7905013 (2023-05-11, latest) |
| Licence | CC BY 4.0 (data). Code: GPL-3.0 (github.com/quantixed/p063p036). |
| Linked paper | Preprint: "Passive diffusion accounts for the majority of intracellular vesicle transport", bioRxiv doi:10.1101/2023.05.10.540182. The README gives a journal version, *Life Sci. Alliance*, doi:10.26508/lsa.202302406. **Year and licence of the journal version are not verified.** |
| System | HeLa cells (GFP-TPD54 knock-in) and other vesicle markers (SCAMP3, ATG9A, Rab5/11/30/35, clathrin, LAMP1, EB3, …). Spinning disk (Nikon CSU-W1 SoRa), 100×/1.49 objective. |
| Timing | Frames about every 60 ms for vesicle tracking (100 ms and 200 ms for other experiments). Exposure and pixel size not stated in the text read. The record says calibration CSVs are included. |
| Format | One `Archive.zip`, **1.17 GB** (md5 50879fb8…), containing TrackMate XML files per marker plus analysis outputs. |
| Tracking | TrackMate 7.10.2; detector and linking settings not stated in the text read. |
| Labels | Algorithmic only. TraJClassifier labels some tracks "directed"; the preprint reports a directed fraction of 5–11% of tracks. Not ground truth, and it is not stated whether per-track labels are deposited. |
| Relevance | Intracellular vesicle **transport** with a mix of diffusion and directed motion, at 60 ms. Closest to the project's question and to motor-driven transport. |

### D3 — Peroxisome transport in *Drosophila* S2 cells (De Rossi et al.)

| Field | Value |
|---|---|
| Paper | "Mechanical coupling of microtubule-dependent motor teams during peroxisome transport in Drosophila S2 cells", *Biochim. Biophys. Acta Gen. Subj.* 1861(12), 3178–3189 (2017). doi:10.1016/j.bbagen.2017.09.009. PMID 28935608. Author manuscript PMC5796658 (Europe PMC metadata). |
| Licence | Not open access (Europe PMC flag "N"); publisher subscription. |
| System | Peroxisome SPT; kinesin-1, dynein, and a slow chimeric motor (abstract). |
| Data | **Availability not determined.** The PMC page is behind a bot check, and the Europe PMC full text timed out. No deposited trajectory repository has been found. |
| Status | Not usable unless the trajectories are found deposited or obtained from the authors. Do not contact the authors without the user's decision. |

## 2. Suitability for the project questions

| Question | D1 Spot-On | D2 Vesicles | D3 Peroxisomes |
|---|---|---|---|
| Calibrated units | x, y in µm; t unit to be checked | To be read from the calibration CSVs | — |
| Localisation precision available | No (could be estimated, see below) | No (could be estimated) | — |
| Regimes relevant to M3–M4 | Brownian/bound mixtures; frame-rate series (Δt varies at fixed biology) | Diffusion plus directed transport; possibly confinement | Motor-driven transport |
| Test of G5 (identifiability-aware intervals) | **Good.** The frame-rate series changes the reduced noise x = σ²/(DΔt) for the same molecule, a natural within-protein test of the noise–D trade-off. | Good for directed/diffusive regimes | — |
| External σ source | H2B (mostly chromatin-bound) and static-noise segments could give an empirical σ, *but chromatin motion is not zero*: this is an assumption to test, not a calibration | Not obvious | — |
| Ground truth | None | Algorithmic labels only | — |
| Download | 40–107 MB per condition | 1.17 GB, a single file | — |
| Licence | CC BY 4.0 | CC BY 4.0 | Subscription paper; data unknown |

Constraints for any real-data analysis (CLAUDE.md §7):

* No biological claims from classification alone.
* No claim that a motor mechanism was identified.
* Units are taken from the metadata, never assumed. The `t` unit in D1 must be checked against the stated frame rates before use.
* Real-data results are not "validation" in the absence of ground truth. They can test internal consistency, for example:
  * whether D estimates agree across the ExpB frame rates after noise correction;
  * whether "not identified" flags rise where the theory predicts.

## 3. Recommendation

1. **Start with D1 (Spot-On), two conditions, about 105 MB:**
   * `CSV_U2OS_NLS_ExpA_PAJF549.zip` (59.4 MB): a mostly freely diffusing nuclear reporter.
   * `CSV_U2OS_H2B_ExpA_PAJF549.zip` (63.4 MB): mostly bound; a candidate empirical-σ reference.
   Then the ExpB frame-rate series for one protein, if the first pass works.
2. **D2 second**, because of its 1.17 GB size. Its transport content is the most relevant to the research question.
3. **D3 parked** until data availability is established.

Downloads need the user's explicit approval (file names, sources and sizes above). Files go to a new directory
`data/raw/<dataset>/<version>/` (already git-ignored via `data/raw/*`), with their md5 checked against the Zenodo record, and are never committed.

## 4. Sources read (2026-12-21)

[Zenodo 834781](https://zenodo.org/records/834781) ([API](https://zenodo.org/api/records/834781)) ·
[Zenodo 7905013](https://zenodo.org/records/7905013) ([API](https://zenodo.org/api/records/7905013)) ·
[bioRxiv 2023.05.10.540182](https://www.biorxiv.org/content/10.1101/2023.05.10.540182v1.full) ·
[github.com/quantixed/p063p036](https://github.com/quantixed/p063p036) ·
[Europe PMC metadata for PMC5796658](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:PMC5796658&format=json&resultType=core)
