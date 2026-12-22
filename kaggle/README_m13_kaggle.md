# Running the Milestone 13 confirmation grid on Kaggle (CPU)

**Run each chunk once.** The code is frozen (`docs/milestone13_confirmation/code_freeze.json`). Do not rerun a finished chunk, and change nothing
in the notebook except `CHUNK`. Looking at results, changing the method and running again would make the confirmation worthless.

1. Datasets > New Dataset, name `m13-bundle`, Private. Upload `dist\m13_kaggle_bundle_v1\m13_bundle.zip`.
2. Code > New Notebook > File > Import Notebook: `kaggle\m13_confirmation_kaggle.ipynb`.
3. Add Input: only `m13-bundle`. Accelerator None, internet off.
4. For `CHUNK` = `1/6` to `6/6`: Save Version > Save & Run All (Commit).
5. The log must show `61 code files | fingerprint 2ff448c8...`. The last cell prints `CHUNK COMPLETE`, `CHUNK INCOMPLETE` or `RUNNER FAILED`.
   For an incomplete chunk, attach that version's output as an input and run the same chunk again; finished cells are skipped.
6. Download the six outputs.

Design: 124 cells (108 confirmation, 16 extrapolation), 300 tracks each. At most about 104 CPU-h in total, 3.5 to 6 h per chunk on 4 CPUs.

Tested locally on 2026-12-22 with the smoke seed and 1 track per cell (not confirmation data): a full chunk, an interrupted and resumed chunk, refusal of
changed code, and refusal of a freeze file that does not match.
