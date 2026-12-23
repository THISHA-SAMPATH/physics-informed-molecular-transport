# Real-data plan (2026-12-23; R1 and R2 data downloaded, see `structure.md`; rules drafted in `specification.md`)

User decision 2026-12-23: finish real-data tests before writing the paper; there is time. Each test gets its own specification, with criteria fixed before its intervals are computed.

## What a real dataset can show

Coverage needs a known D. Tracks from living cells have none, so they can only test **consistency**. The two kinds of evidence must not be mixed in the paper.

| Test | Data | Size, licence | What it can show | Weak points |
|---|---|---|---|---|
| **R1 known answer** | `SwitchingTrap.zip`, Zenodo 10705766 (Di Terlizzi et al., Science 2024): 3 um bead in an optical trap; time, position, force | 285 MB, CC0 | Real **confined** motion. Cut the long recording into short tracks and check against D from the bead's calibration and the whole recording. This is the model where our method was weakest in E2 | Single bead and one axis; the trap jumps between two positions, so only pieces between jumps can be used; the reference comes partly from the same recording; low noise |
| **R2 living cells** | GEM particles in yeast and HeLa cytoplasm, Zenodo 24546145 (Hernandez et al.), 73 CSV files | 307 MB, CC BY 4.0 | Split each track in two: do both halves agree as often as they should? Repeated by cell type and particle size | No known D; pixel size and exposure not found yet (the split test does not need absolute units); the preprint reports subdiffusion in part of the tracks |
| **R3 transport in cells** | Vesicles in HeLa cells, Zenodo 7905013 (Sittewelle and Royle) | 1,166 MB, CC BY 4.0 | Same split test on diffusion mixed with directed transport, the project's original topic | No known D; large single file; labels are algorithmic |
| **R4 short nuclear tracks** | Spot-On, already on disk | 0 | Same split test on very short tracks | Tracks very short, 3-D motion |

A disagreement between halves can mean a bad interval **or** a molecule that really changed. The test can therefore reveal a problem but cannot prove the intervals right.

## Considered and not chosen

* Dryad db56v (bead videos, CC0, 21 to 244 MB each): the pixel size is not stated, at least six particles per condition, tracks of about 10 s at 28 frames/s, and images are caustics, not the spots our tracker expects. D cannot be compared with theory without assuming a pixel size.
* Zenodo 6756213 (nanobeads): the record describes confocal and FLIM-DLS data, not bead tracks. Zenodo 11191581: 3-D feedback tracking in the detector frame, 1.2 GB.
* Zenodo 8335310: ultracentrifugation and simulation, no tracks described.
* Still missing: **real videos of freely diffusing beads with known D and stated calibration.** Options: ask Ling et al. for their bead tracks, or ask a lab to record some.

## Order

1. R1 and R2: download, check units, time steps and gaps, then write the specifications without computing intervals.
2. R4 (no download), then R3.
3. Video fix (overlap check) as a new version, tested on new simulated videos; real videos if a suitable set is found.

Sources: repository records above; bioRxiv 10.1101/2024.07.05.602291 (100 Hz, 400 frames in yeast); Europe PMC full text of PMC5749985; arXiv 2302.08565 (trap values read from a partial copy and still to be checked).
