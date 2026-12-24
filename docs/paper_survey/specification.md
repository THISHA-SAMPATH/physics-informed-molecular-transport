# Survey of published tracking papers: rules

Status: **approved by the author on 2026-12-24.** No survey paper has been scored. The paper list is locked now (`list_lock.json`). This file is frozen (`freeze.json`) after the practice round of reader 2, before the first survey paper is scored.

## Question

When published papers compare particle or molecule motion between groups of cells and report a statistical result, what do they count as independent: tracks, cells, or repeats of the experiment?

The survey is descriptive. It estimates how common each choice is. It does **not** show that a paper's conclusion is wrong, and it must not be multiplied with our false-difference rates to give "x% of published findings are false".

## Which papers

Europe PMC, one search, result saved with date and query:

```text
TITLE_ABS:("single particle tracking" OR "single-particle tracking" OR "single molecule tracking" OR "single-molecule tracking")
AND TITLE_ABS:(cell OR cells OR cellular OR bacteria OR bacterial OR neuron OR neurons OR yeast)
AND OPEN_ACCESS:y AND IN_EPMC:y AND PUB_TYPE:"research-article"
AND FIRST_PDATE:[2022-01-01 TO 2026-12-01]
```

On 2026-12-24 this gives 239 papers (without the open-access limit the field is about three times larger).

1. The 12 practice papers (seed 99990017, listed at the end) are removed.
2. The rest is put in random order once, seed 99990018.
3. Papers are screened in that order until **60 papers with a tested comparison** (categories A to E) are scored or the list ends. Stopping depends only on this number, never on the result.
4. **One paper per research group:** if the last author already has a scored paper, the later one is skipped, because papers of one group share habits. Counting them separately would be the mistake studied here.
5. Papers that supplied data for our own study are skipped.

**Included** if all are true:
* original experiments with tracking in living cells or living organisms;
* a motion quantity from the tracks (diffusion, step size, speed, exponent, bound or immobile fraction, residence time, confinement) is compared between two or more groups;
* the groups are **different cells** (treatment, mutation, protein, cell type). Two kinds of tracks within the same cells, or the same cells before and after, are recorded as excluded, because there the right unit differs.

**Excluded:** reviews, pure methods or simulation papers, work only in solution or on artificial membranes, tracking of whole cells or animals. Every exclusion gets one reason; all numbers go into a flow chart.

## Which comparison in a paper

Exactly one per paper: the **first** comparison in reading order of the main text's results that meets the rules above and has a statistical result. If none has a statistical result, the first that meets the rules is used and gets category N. This prevents picking the worst example.

A statistical result is a p value, a significance mark or the word "significant" used for this comparison, or a confidence interval or standard error used to claim a difference.

## Categories

Where to look, in this order: figure legend, methods, main text, supplement and reporting summary.

| | The sample behind the statistical result is | Examples |
|---|---|---|
| **A** | tracks, molecules, steps or binding events | test on all diffusion coefficients; KS test on pooled tracks; error of a fit to pooled tracks |
| **B** | cells, movies or fields of view | one mean per cell, then a t-test |
| **C** | repeats: days, cultures, animals | one mean per repeat |
| **D** | a model that includes the grouping | mixed model, bootstrap that draws whole cells |
| **E** | **not clear** after all four places were read | "n = 3 cells, 917 tracks" and p < 0.05, with no word on which was tested |
| **N** | no statistical result, only a described difference | two curves shown |

Rules for difficult cases:
* Both numbers given but the tested one is not named: E. Exceptions: the paper states degrees of freedom, or says that each tested or plotted point is a track (A) or a cell (B).
* No guessing from very small p values.
* A standard deviation alone, or an error bar whose meaning is not stated, is not a statistical result. If nothing else is given: N. *(practice round)*
* An error of a fitted value (for example a residence time) counts as a result only if a difference is claimed from it. The sample is then what went into the fit. *(practice round)*
* Tested at more than one level: the level that carries the stars or p value in the figure decides; the second level is noted.
* B is not automatically right: if cells come from few repeats, C or D may be needed. B is reported as "cells", not as "correct".

Also recorded: numbers of tracks, cells and repeats per group (or "not given"), name of the test, whether cell numbers are stated, whether several repeats are stated, year, journal, kind of organism, and where in the paper the evidence stands (figure or section, no long quotes).

## Readers

**Change on 2026-12-24, after approval and before any scoring:** the author has no time to read papers now. Reader 2 (the AI) therefore scores all papers first. The part of reader 1 below stays open and can be done later by the author or another person, without seeing the answers.

* Until a person has done that part, every result is called **"preliminary, scored by one AI reader, not checked by a person"**, also in talks and on GitHub.
* If it is never done, the paper must say so in the methods and in the limits.
* The answers of reader 2 are stored with their hash, so that later changes can be seen.
* Reader 2 reads the open full text (Europe PMC). Supplements and reporting summaries are often not included there. Papers with E for this reason are marked "supplement not read" and are the first to be checked by a person.

* **Reader 1 (open):** the author (Thisha Sampath) or another person. **Reader 2:** an AI assistant (Claude). The paper must say this openly.
* Both score **without seeing the other's answers**. Reader 1 saves answers first; the file's hash is noted before they are compared.
* Each reader practises on the 12 practice papers first. Rules could be changed only in the first practice round, which reader 2 did on 2026-12-24.
* Reader 2 screens the list first and finds the 60 papers, without telling reader 1 the categories. Reader 1 checks a random 20 of the excluded papers (seed 99990020). If more than 2 were wrongly excluded, reader 1 checks all exclusions. *(Added after approval, before any scoring: the approved text did not say who checks exclusions.)*
* Reader 1 scores a random 30 of the 60 (seed 99990019) independently. If Cohen's kappa on A to E is below 0.70, reader 1 also scores the other 30.
* Reader 1 checks **every** A among the rest against the paper, plus as many randomly chosen papers from the other categories, so errors in both directions can be seen.
* Disagreements: both reread. If still open, a third person (ideally a faculty member) decides; without one the paper becomes E.
* Agreement before discussion is reported.

AI help is a real limit: the AI knows the hypothesis, and so does the author. The fixed order, the "first comparison" rule and the published table are the protection.

## Results to report

* **Main number:** share of A among A to E, with 95% Wilson interval. E stays in the denominator.
* **Range:** lowest share if no E is A, highest if every E is A.
* Shares of B, C, D, E; share of N among all included papers; share that states cell numbers; share that states repeats.
* Descriptive only: by year and by organism. No tests between journals.

Precision: with 60 papers a share of 50% has an interval of about 38% to 62%, a share of 20% about 12% to 32%.

Wording fixed in advance (the limits are our choice):

| 95% interval of A | Wording |
|---|---|
| lower end above 25% | common |
| upper end below 10% | rare |
| otherwise | occurs; how often remains uncertain |

If fewer than 40 papers can be scored, only counts and the interval are given, without this wording. **Every outcome is published, also if counting tracks is rare.** In that case the paper says that the field mostly avoids the mistake.

## Fairness

* The table with all codes and DOIs is published so that others can correct it. Text and figures speak about the field and name no single paper as bad.
* Category A means "tracks were counted", not misconduct and not a wrong finding.

## Limits known in advance

* Only open-access papers with "tracking" in title or abstract; habits elsewhere may differ.
* One comparison per paper; other comparisons of the same paper may be done differently.
* What is written is scored, not what was done.
* The wish to find A cannot be excluded fully.

## Files

`examples/survey_list.py` (search, order, saved list, scoring page `score_practice.html`), `docs/paper_survey/papers.csv` (order and DOIs), `reader1.csv`, `reader2.csv`, `agreed.csv`, `results.md`. Nothing is overwritten; downloaded full texts stay outside Git.

## Practice papers (never counted)

PMC12963976, PMC11984983, PMC12727127, PMC12595501, PMC12939413, PMC13746270, PMC10198881, PMC12260545, PMC11109639, PMC12684252, PMC12327448, PMC11647921. Selected passages were read before these rules were written and shaped the rules for difficult cases.
