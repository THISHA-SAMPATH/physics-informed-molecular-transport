# Paper survey: result

**Preliminary, scored by one AI reader, not checked by a person.**

## Question

When a tracking paper says that motion differs between two groups of cells, what was counted in the test: tracks, cells, or repeats of the experiment?

## Answer

Of 60 papers with a statistical result, 10 (17%, 95% interval 9% to 28%) counted tracks or molecules. In 22 more (37%) the main text did not make clear what was counted.

By the wording fixed before scoring: **counting tracks occurs; how often remains uncertain.** The data do not support calling it common.

![Result](survey_result.png)

| What was counted | Papers | Share | 95% interval |
|---|---|---|---|
| A: tracks, molecules or steps | 10 | 17% | 9% to 28% |
| B: cells, movies or fields | 19 | 32% | 21% to 44% |
| C: repeats of the experiment | 8 | 13% | 7% to 24% |
| D: model or resampling that keeps the groups | 1 | 2% | 0% to 9% |
| E: not clear | 22 | 37% | 26% to 49% |

If none of the unclear papers counted tracks, the share is 17%. If all did, it is 53%.

Not planned: among the 38 papers with a clear answer, 10 (26%) counted tracks.

## How the papers were reached

138 papers were screened in the locked order. 59 were left out:

| Reason | Papers |
|---|---|
| Method or simulation only | 16 |
| No comparison of motion between groups | 12 |
| Not in living cells | 10 |
| Group already scored | 9 |
| Groups are within the same cells | 8 |
| Other | 3 |
| Text not available | 1 |

79 were included. 19 of these gave no statistical result for motion (N) and are not in the shares above.

## Limits

* One AI reader scored everything. The planned human checks have not been done.
* Papers were not read word for word. The reader used figure captions, the statistics section and searches for statistical words and motion words. A test described elsewhere can have been missed.
* Supplements were not read. Several unclear papers may state the counted unit there, so 37% is not the share of papers that hide it.
* Only the first tested comparison was scored. Some papers scored B test tracks in a later panel, and one scored E does too.
* Only open papers from one search are covered.
* A paper scored A is not necessarily wrong. The survey does not check any paper's conclusion.
* Low confidence, marked in the file: papers scored A (1), B (3) and C (2).

## Departures and choices

* The rules and paper list were frozen in a local file, but scoring started before they were pushed to GitHub. The public history therefore cannot prove the order.
* The second reading was done by the same reader, who knew the first answers. It is not an independent check. It covered part of the papers, not all.
* It changed some first answers. One paper moved from excluded to A, one from excluded to E, one from N to E, and one from A to E. Several undecided papers were settled at the same time. All this was before any share was calculated.
* "Significant" was taken literally, also in "not significant", when no test was named. Such papers are mostly E.
* Any included paper, also one scored N, counts as that group's paper.
* The columns `cells` and `repeats` in the answer file come from an automatic text search. They show that a number appears somewhere in the paper, not that it belongs to the scored comparison. The planned shares for stated cell numbers and repeats are therefore not reported.
* The planned split by organism was not done, because organism was not recorded. The split by year is printed by the script; the groups are too small to compare.

## What it adds to the main study

The main study showed that counting tracks gives far too many false differences. This survey suggests that the practice is present in recent papers and that many papers do not say clearly what they counted. Both points need the human check before they go into a paper as findings.

## Still needed

A person should check, using the seeds in the rules: every paper scored A (10), 30 random scored papers, and 20 random excluded papers.

## Repeat the calculation

```
python examples/survey_result.py docs/paper_survey/reader2.csv docs/paper_survey/survey_result.png
```

Answer file: `reader2.csv`, SHA-256 `866b621d5d56736dc41ad04a2d2abe792ae6f057919c4783090168ee56f0a105`.

The person who scores the 30 papers should do so before opening `reader2.csv`, so that the answers stay independent.
