# What the downloaded real data contain (2026-12-23)

Only structure and basic physics were checked. **No interval for D was computed on any real track.** Code: `examples/real_data_structure.py`; tables in `results/real_data_structure_v1/`.
Files are in `data/raw/` (git-ignored); every file matches the checksum in its Zenodo record.

## Trapped bead (Zenodo 10705766, `SwitchingTrap.zip`)

* 20 recordings of 15 s, one point every 10 us, no irregular steps. Position in nm, force in pN (README). The trap centre jumps between two places about 8 times per second.
* `Results_18nm_10Hz_1` and `_4` have 863 and 376 detected jumps against 106 to 181 in the others, so jumps cannot be located reliably there.
* The variance of displacements follows a trapped Brownian bead. From the ten 18 nm files: kT/k = 79 to 82 nm^2, kappa = 1970 to 2090 /s, **D = 0.160 to 0.166 um^2/s**.
  Theory for a 3 um bead in water at 25 C (0.89 mPa s, assumed) gives 0.163; the mobility in the paper, 4.0e4 nm/(pN s), gives 0.164. The paper values were read from a partial copy.
* Very short lags show about 2.3 nm^2 less variance than the model, probably smoothing in the detector. This is 8% of the displacement variance at 100 us and 3% at 300 us.
* **kappa is above the frozen upper bound (1000 /s).** Time must be expressed in other units before the method is used.

## GEM particles (Zenodo 24546145)

* 73 movies of 400 frames, 684,621 tracks, no gaps, no missing or repeated positions. Most tracks have 2 to 5 points; 20,603 have at least 30.

| Group | Movies | Tracks with 30 or more points |
|---|---|---|
| 40 nm, HeLa or not labelled | 34 | 9,551 |
| 50 nm, HeLa or not labelled | 19 | 8,793 |
| 40 nm, yeast | 10 | 871 |
| 50 nm, yeast | 10 | 1,388 |

* Positions appear to be in pixels; **the pixel size is not given**, so no absolute D can be reported. The preprint states 100 Hz for yeast; the rate for HeLa was not found.
* Files without "HeLa" in the name are assumed to be HeLa from the record's description. To be confirmed.
