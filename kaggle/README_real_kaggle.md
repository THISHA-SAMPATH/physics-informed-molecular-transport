# Running the rest of the real-data tests on Kaggle (CPU)

**Run each part once.** Code and tracks are frozen (`docs/real_data/code_freeze.json`). Change nothing in the notebook except `PART`.

1. Datasets > New Dataset, name `real-bundle`, Private. Upload `dist\real_kaggle_bundle_v1\real_bundle.zip`.
2. Code > New Notebook > File > Import Notebook: `kaggle\real_data_kaggle.ipynb`.
3. Add Input: only `real-bundle`. Accelerator None, internet off.
4. For `PART` = 1 to 6: Save Version > Save & Run All (Commit).
5. The log must show `fingerprint f1374b4a...`. The last line must be `PART COMPLETE`.
6. Download the six outputs.

30 of the 320 pieces were finished on the laptop; the parts hold the other 290 (`docs/real_data/kaggle_chunks.json`). Rough estimate: about 1 h per part on 4 CPUs.
The package holds prepared tracks from Zenodo 10705766 (CC0) and 24546145 (CC BY 4.0, Hernandez et al.).
