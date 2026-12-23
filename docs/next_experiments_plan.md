# Plan for the next experiments (proposed 2026-12-23, not started)

The frozen method and the Milestone 13 scores stay as they are. Each experiment gets its own specification, with success criteria written before it runs.

| # | Experiment | Question | Why |
|---|---|---|---|
| E1 | Wrong or unknown motion type | How often do the intervals contain D when the model class is chosen from the data, or chosen wrongly? | Largest gap: every result so far is told the class |
| E2 | Equal-information competitors | Does the profile interval beat (a) Wald intervals with the same likelihood and noise information, as in Ling et al., and (b) a Bayesian posterior with the same likelihood? | Our Wald baseline had less information than the full method |
| E3 | Real data | (a) Do intervals from the two halves of a real track agree as often as they should? (b) Beads with known D, if usable data are found | Everything so far is simulated |
| E5 | Tracks from video (added 2026-12-23 at the user's request) | Do the intervals stay reliable when tracks come from simulated microscope videos? Then real bead videos (E3b) | Tracking errors have not been tested. Specification: `docs/e5_video/specification.md` |
| E4 | User guide | For a given noise level and track length, what is the chance of a closed interval, and how wide is it? | From existing results, no new runs |

Order: E1, E2, E3, E4, then the paper. E1 can use Kaggle; the cost will be estimated from a small pilot first.

## E1 outline

Now specified in full in `docs/e1_motion_type/specification.md`, which replaces this outline.

* Truth: Brownian, directed and confined tracks, plus CTRW and switching as motion outside all three models.
* Analyses: correct class; each wrong class; class chosen by an information criterion; and a cautious rule that reports the union of intervals over all classes the data do not reject.
* For CTRW and switching there is no single true D, so only the share of confident answers is reported, not coverage.
* To fix before running: selection rule, cells, number of tracks, seeds, criteria.
