# Warning for unusual motion: practice run (2026-12-23, seed 99990009, exploratory)

Code: `examples/motion_warning.py`, `examples/motion_warning_pilot.py`; output `results/motion_warning_pilot_v1/`. Residual checks for fitted motion models are known (PMC3865222; StochasticForceInference diagnostics), so the check itself is not new.
150 simulated tracks per setting and length; union coverage on 100 tracks of 60 points, noise unknown, D = time average.

| Question | Result |
|---|---|
| False alarms, motion that fits the models (target 5%) | 1 to 7% in 16 settings |
| Real trapped bead (should not be flagged) | 5.3% of 360 tracks |
| Real GEM tracks flagged, 30 / 60 points | HeLa 30 to 32% / 43 to 45%; yeast 26 to 28% / 44 to 51% |
| Detection at 60 points | CTRW 68%, HeLa-like 49%, switching D 39%, bursts 27%, slow change of D 25%, subdiffusion and stop-go 4% |
| Coverage of tracks **not** flagged | HeLa-like 0.85 (52 tracks), CTRW 0.68 (34), others 0.94 to 0.97 |

**Reading.** False alarms are under control and the bead behaves as hoped. But for HeLa-like and CTRW motion the tracks without a warning are still not reliable, so **the warning cannot be used to declare a single track safe**. One short track holds too little evidence.
The share of flagged tracks in a whole movie or group is far above 5% for all cell groups, so a warning **per movie or per group** is the promising use. It also shows that yeast tracks break the assumptions, although they passed R2a.

Small samples; no design has been fixed. The GEM tracks were already used for exploration.
