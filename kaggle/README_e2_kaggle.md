# Running E2 (competitors with equal information) on Kaggle (CPU)

**Run each chunk once.** The code is frozen (`docs/e2_competitors/code_freeze.json`). Change nothing in the notebook except `CHUNK`.

1. Datasets > New Dataset, name `e2-bundle`, Private. Upload `dist\e2_kaggle_bundle_v1\e2_bundle.zip`.
2. Code > New Notebook > File > Import Notebook: `kaggle\e2_competitors_kaggle.ipynb`.
3. Add Input: only `e2-bundle`. Accelerator None, internet off.
4. For `CHUNK` = `1/6` to `6/6`: Save Version > Save & Run All (Commit).
5. The log must show `fingerprint 8d479810...`. The last cell prints `CHUNK COMPLETE`, `CHUNK INCOMPLETE` or `RUNNER FAILED`.
   For an incomplete chunk, attach that version's output as an input and run the same chunk again; finished cells are skipped.
6. Download the six outputs.

Design: 45 cells, 300 tracks each, 7 or 8 cells per chunk. Rough estimate 1 to 3 h per chunk on 4 CPUs.
