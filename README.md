# Is the difference real? Reliable group comparison for particle tracking

[![tests](https://github.com/THISHA-SAMPATH/physics-informed-molecular-transport/actions/workflows/tests.yml/badge.svg)](https://github.com/THISHA-SAMPATH/physics-informed-molecular-transport/actions/workflows/tests.yml)

**In one sentence:** when scientists compare how molecules move in two groups of cells, one way of counting often finds differences that do not exist. This project measures how often that happens and offers a tool that avoids it.

![Rotating 3D view of real molecule tracks: free proteins wander, DNA-bound proteins stay in place](https://raw.githubusercontent.com/THISHA-SAMPATH/physics-informed-molecular-transport/main/docs/figures/real_tracks_3d.gif)

*Real data, not an animation of an idea. Left: a free protein wanders. Right: a protein held by DNA stays almost in place, so its lines go straight up. The longest tracks of a fixed square are shown ([code](examples/readme_3d.py), data: [Zenodo 7063294](https://zenodo.org/records/7063294)).*

## The problem, without jargon

Imagine asking whether students in school A are taller than in school B. You visit **one** class in each and measure every student 100 times. You now have thousands of numbers, but still only two classes. The numbers look like strong evidence and are not.

The same happens under the microscope. One cell gives hundreds of tracks, but they share that cell: its age, its health, its temperature. **The cells are the evidence, not the tracks.**

```mermaid
flowchart LR
    A[Film of one cell] --> B[Hundreds of tracks]
    B -->|count every track| C[Looks like huge evidence]
    C --> D[False differences: 43 to 75%]
    B -->|one average per cell| E[Honest amount of evidence]
    E --> F[False differences: 4%]
```

**Why it matters:** such comparisons are used to decide whether a drug or a mutation changes how a protein behaves. A false difference can send a laboratory after an effect that is not there.

## What was tested

Cells of the **same** kind were split at random into two groups, thousands of times. There is no true difference, so a sound test should report one in only 5% of cases.

![False differences in 26 conditions](https://raw.githubusercontent.com/THISHA-SAMPATH/physics-informed-molecular-transport/main/docs/figures/false_differences.png)

| What is counted | Human cells, one laboratory (11 conditions) | Other laboratories, human cells and bacteria (15 conditions) |
|---|---|---|
| every track | **75%** false differences | **43%** false differences |
| one average per cell | 4% | 4% |

The rules and pass marks were fixed before these data were analysed, and the test was run once. **Not everything worked:** the number of cells a laboratory needs could not be predicted from other laboratories' data. [Full results](docs/group_comparison/results.md) · [design and pass marks](docs/group_comparison/specification.md)

## Does this happen in published papers?

In a first survey of 60 recent papers, 10 (17%, 95% interval 9% to 28%) counted tracks or molecules in the first comparison they tested. In 22 more, the main text did not make clear what was counted. *Preliminary: scored by an AI reader, not yet checked by a person.* [Survey and limits](docs/paper_survey/results.md)

## The tool

Needs Python 3.10 or newer.

```bash
git clone https://github.com/THISHA-SAMPATH/physics-informed-molecular-transport.git
cd physics-informed-molecular-transport
pip install .

sptcompare demo demo                                  # simulated example data
sptcompare compare demo/control demo/treated          # report.html and movies.csv
sptcompare plan demo/control --change 1.5             # how many movies are needed?
```

The answer comes in plain words:

```text
The groups differ. The mean squared step in treated is 1.34 times that in control (95% range 1.01 to 1.77).
p = 0.044, 8 and 8 movies
```

The full report also shows every movie, lists what to check, and estimates how many movies are needed:

![Example report of sptcompare: verdict, one dot per movie, points to check and a planning table](https://raw.githubusercontent.com/THISHA-SAMPATH/physics-informed-molecular-transport/main/docs/figures/example_report.png)

*Made with the simulated example data of `sptcompare demo`, not with real cells.*

**Input:** two folders with one file per movie, CSV (columns `track_id, frame, x, y`; common other names are recognised) or TrackMate XML. For days, pieces of one movie or frame times, use a table:

```bash
sptcompare compare --manifest movies.csv              # columns: file, group, and optionally cell, replicate, frame_time
```

**It stops or warns when** files are pieces or copies of one movie, frame times or units differ, a group has only one movie, there are too few days, or one movie is far from the rest. If nothing is found, it says how large a change could have been missed.

**It does not** track particles, name the type of motion, or correct for localization noise. Use movies with the same frame time, pixel size and brightness.

Files are treated as untrusted: sizes are limited, tables with shifted columns and XML with entities are refused, names are escaped in the report, and nothing is sent anywhere.

## How it works, for specialists

Track value: logarithm of the mean squared step between neighbouring frames. Movie value: mean over its tracks. The two groups are compared with Welch's t-test on movie values. If days are given, a stricter test with one value per day is added. The planning number uses the upper 80% limit of the spread between your own movies; in an exploratory check this was enough in 82 to 87% of cases, the usual best guess in only 41 to 55%.

That tracks of one cell are not independent is well known in statistics ([Lord et al. 2020](https://doi.org/10.1083/jcb.202001064)), and variation between cells has been measured in tracking before ([Wieser et al. 2009](https://doi.org/10.1039/b902266j)). This project adds a measurement across many public tracking conditions and a tool. It does not claim a new statistical method.

## Earlier work in this repository

| Study | Outcome |
|---|---|
| Honest ranges for the diffusion coefficient of one short track | Works in many settings, fails for strong noise and for motion outside the models. [Confirmation](docs/milestone13_confirmation/confirmation_results.md) · [real data](docs/real_data/results.md) |
| Why ranges fail in HeLa cells | Partly explained. [Diagnosis](docs/real_diagnosis/results.md) |
| Warning for unusual motion | Not reliable for one track. [Practice run](docs/motion_warning/pilot.md) |

All experiments, including failed ones: [registry](docs/experiment_registry.md).

## Repository

`sptcompare/` tool · `src/` motion models and inference · `examples/` experiments · `tests/` · `docs/` designs and results. Raw data are not included; Zenodo records are named in the design documents.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests                  # about 10 minutes
python -m unittest tests.test_sptcompare              # tool only, seconds
```

## Data

Data: Zenodo [24546145](https://zenodo.org/records/24546145), [834781](https://zenodo.org/records/834781), [7063294](https://zenodo.org/records/7063294), [7417870](https://zenodo.org/records/7417870), [18490732](https://zenodo.org/records/18490732), [21185514](https://zenodo.org/records/21185514), [7905013](https://zenodo.org/records/7905013) and [10705766](https://zenodo.org/records/10705766). Thanks to the authors for sharing them; they are not involved in this project.

MIT licence.
