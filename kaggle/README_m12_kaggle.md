# Running the Milestone 12 development grid on Kaggle (CPU)

Run design: 360 cells × 100 tracks × 9 methods, about 104 CPU-h in total, split into 6 cost-balanced chunks of about 17.4 CPU-h each.
At laptop per-core speed each chunk takes about 4.4 h on 4 vCPUs. Each chunk is one Kaggle "Save & Run All" version, and needs no GPU.

## 1. Build the code bundle (local)

```powershell
.\.venv\Scripts\python.exe examples\m12_make_kaggle_bundle.py --out dist\m12_kaggle_bundle_v1
```

Success: `58 files -> dist\m12_kaggle_bundle_v1\m12_bundle.zip`. The zip contains only `src/**/*.py` and the two m12 scripts.
`bundle_manifest.json` records the SHA-256 of every file.

## 2. Upload (Kaggle website, your account)

1. Kaggle → Datasets → New Dataset. Upload `dist\m12_kaggle_bundle_v1\m12_bundle.zip`. Keep it **Private**.
   Kaggle may unpack zips on upload. If it does, compress it once more (zip the zip), or upload `m12_bundle.zip` inside a folder.
   The notebook only needs one file named `m12_bundle.zip` somewhere under `/kaggle/input`.
2. Kaggle → Code → New Notebook → File → Import Notebook → `kaggle/m12_dev_grid_kaggle.ipynb`.
3. In the notebook: Add Input → your bundle dataset. Settings: Accelerator **None**, Internet **Off** (not needed).

## 3. Run each chunk

For each of `1/6` … `6/6`:

1. Set `CHUNK = "k/6"` in the second cell. Leave `TRACKS_PER_CELL = 100` unchanged in every chunk.
2. Save Version → **Save & Run All (Commit)**. The run continues after you close the browser.
3. When it finishes, the last cell prints `CHUNK COMPLETE` or `CHUNK INCOMPLETE`.
   * If it is incomplete (the 10 h budget was reached), add that version's output as an input and run the same chunk again.
     Finished cells are copied in and skipped.

Each version's output folder `m12_dev_grid_v1/` holds:

* `shards/`;
* `run_config.json`;
* `provenance_runs.jsonl`, which records the CPU count, package versions and source hashes;
* `run_kof6.log`.

Download each output (Output tab → Download), then unzip all of them into one local folder:
`results\m12_dev_grid_v1\` (the shard file names are distinct). Then:

```powershell
.\.venv\Scripts\python.exe examples\m12_summarise.py --run results\m12_dev_grid_v1
```

Success: `360 cells, 300000 method-track rows`. That is 100 tracks × (360 cells × 8 methods + 120 R > 0 cells × abl_noblur).

## Notes

* Numerical results can differ slightly from a local run if Kaggle's numpy and scipy versions differ. Versions are recorded
  per chunk. Seeds depend only on (root seed, cell, track), not on the machine or the chunking.
* Locally verified 2026-12-21:
  * the notebook runs end to end against a mock `/kaggle` layout;
  * the time budget defers cells and reports `CHUNK INCOMPLETE`;
  * a rerun with the earlier output attached completes exactly the 60 cells of chunk 1/6;
  * the bundled code reproduces the repository code exactly on a test cell.
* This is the **development** grid. The confirmation grid (spec §6) must run only after the code is frozen, with new seeds.
