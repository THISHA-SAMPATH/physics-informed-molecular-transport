# Why do intervals from video miss? Diagnosis plan

Written 2026-12-23 after E5 was scored and before the diagnosis was run. **Exploratory work on practice videos** (seed 99990006). The 1,200 E5 test videos are not used, and nothing here changes the E5 verdicts.

Tracks are linked by true identity, so linking errors (measured in E5 already) play no part. Every arm uses the same tracks and the frozen interval; only the positions change.

| Arm | Positions | If this arm is well covered |
|---|---|---|
| `base` | as fitted (same as `ideal_links` in E5) | - |
| `exact_all` | true position plus noise of the stated size, all spots | localisation is the cause; if it is still low, look at track selection, blur or the interval itself |
| `exact_near` | the same, only for spots with another emitting molecule within 0.7 um | overlap is the cause |
| `exact_far` | the same, only for the other spots | the error is in isolated spots |
| `drop_near` | overlapping spots removed (needs the truth) | rejecting overlaps could be a fix |
| `drop_random` | as many random spots removed | control for `drop_near`: must stay low |

0.7 um: half the fit window (0.45 um) plus about two spot widths (0.24 um).

**Prediction if overlap is the cause:** `exact_near` and `drop_near` recover to about 0.95, `exact_far` and `drop_random` stay near `base`, and the position error relative to its stated size grows as the neighbour gets closer.
