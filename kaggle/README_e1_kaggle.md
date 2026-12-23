# Running E1 (wrong or unknown motion type) on Kaggle (CPU)

**Run each chunk once.** The code is frozen (`docs/e1_motion_type/code_freeze.json`). Change nothing in the notebook except `CHUNK`.

1. Datasets > New Dataset, name `e1-bundle`, Private. Upload `dist\e1_kaggle_bundle_v1\e1_bundle.zip`.
2. Code > New Notebook > File > Import Notebook: `kaggle\e1_motion_type_kaggle.ipynb`.
3. Add Input: only `e1-bundle`. Accelerator None, internet off.
4. For `CHUNK` = `1/6` to `6/6`: Save Version > Save & Run All (Commit).
5. The log must show `fingerprint cdeb9782...`. The last cell prints `CHUNK COMPLETE`, `CHUNK INCOMPLETE` or `RUNNER FAILED`.
   For an incomplete chunk, attach that version's output as an input and run the same chunk again; finished cells are skipped.
6. Download the six outputs.

Design: 72 cells, 300 tracks each, 12 cells per chunk. Rough estimate 1.5 to 3.5 h per chunk on 4 CPUs.
