# Why do the HeLa tracks fail R2? Diagnosis plan (2026-12-23)

**Exploratory.** Written after the R2 scores were seen. It changes no frozen file and no R2 verdict. It looks for a cause; it is not a new test of the method.

Question: the crossed halves (x of half 1 with y of half 2, against y of half 1 with x of half 2) disagree too often in HeLa (union 5 to 7% against 1.5%; Brownian 12 to 13% against 6.5%), hardly in yeast.

| Suspect | Expected sign in the tracks |
|---|---|
| A. The simulated control did not match HeLa (other noise level, lengths, D) | Tracks simulated from each real track's own fit disagree as often as the real ones |
| B. A few large jumps (linking mistakes or real hops) | Heavy tails; removing the largest steps removes the excess |
| C. D changes inside a track | Step sizes in x and y are large at the same time; squared steps correlated over time |
| D. Subdiffusion with correlated steps | Negative correlation of steps beyond lag 1 |
| E. Noise that changes along the track (focus) | Lag-1 correlation changes along the track |
| F. x and y behave differently (drift, elongated space) | Ratio of x to y variance further from 1 than chance, the same in both halves |

Step 1 compares these signs in the four groups with tracks simulated from each track's own fit. Step 2 simulates the suspects that show signs and asks whether each gives the observed rates. Step 3 removes the suspected cause from the real tracks where possible.
A cause is called **supported** only if it shows its sign in HeLa, reproduces the excess in simulation at the strength seen in the data, and, where it can be removed, the excess goes with it. Otherwise it stays a possibility.

## Added after step 1 (signs), before any altered track was analysed

Sign found: heavy tails, with large x and y steps in the same frame (suspects B and C). Altered versions of the real tracks, analysed with the frozen Brownian profile on all 2,920 tracks and with the union on a subset:

| Version | Keeps | Removes | If this suspect is the cause, crossed rate |
|---|---|---|---|
| matched | track's own noise and D | everything else (simulated from its own fit) | stays high: suspect A |
| shuffled | set of 2-D steps | their order in time | stays high: bursts matter, not lasting changes of D |
| rotated | everything inside the track | link to the camera axes (one random angle per track) | falls: suspect F |
| evened | order and directions | size of bursts (each 2-D step rescaled so that its length follows the Gaussian law, ranks kept) | falls to e: suspects B/C |
| directions | step lengths and their order | all directional memory | falls: suspects D/F |

## Added after the altered tracks (Brownian), before the runs below

Evening the bursts and removing directional memory each remove a bit more than half of the HeLa excess. Suspects A and F are excluded. Next:

* **evened + directions** together, on all tracks (Brownian) and, with `evened` alone, on 450 HeLa tracks with the union. If these two features are the cause, the crossed rate falls to that of the matched tracks.
* **Simulated HeLa-like tracks** with bursts, bursts plus slow changes of D, subdiffusion (fractional Brownian motion), and all three. Their strength is set from the signs of step 1 only (`examples/real_diagnose_mechanisms.py --signs`), never from the disagreement rate.

Strengths were set in three rounds from the signs alone and then fixed (FAST 0.6, SLOW_SD 0.6, SLOW_PHI 0.9, HURST 0.42, ELONGATION 0.42). A fifth mechanism was added in round two, before any rate was computed: **elongated** motion along the track's own axis, because the ratio of x to y variance keeps its sign in both halves.
