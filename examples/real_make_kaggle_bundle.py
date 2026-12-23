"""Build the Kaggle package for the rest of the real-data run: frozen code, prepared tracks and the list of jobs per part. Never overwrites."""

import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/real_data_v1"
INPUTS = {"r1_tracks.npz": "r1_tracks.npz.bin", "r1_recordings.json": "", "r2_tracks.csv": "", "control_lengths.json": "", "run_config.json": ""}  # .bin: Kaggle might unpack .npz

out = Path(sys.argv[1])
out.mkdir(parents=True)
code = list(json.loads((ROOT / "docs/real_data/code_freeze.json").read_text(encoding="utf-8"))["source_sha256"])
files = {f: ROOT / f for f in [*code, "examples/real_chunk.py", "docs/real_data/code_freeze.json", "docs/real_data/kaggle_chunks.json"]}
files |= {f"inputs/{b or a}": RUN / a for a, b in INPUTS.items()}
z = out / "real_bundle.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as fh:
    for rel, p in sorted(files.items()):
        info = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        fh.writestr(info, p.read_bytes())
sha = {rel: hashlib.sha256(p.read_bytes()).hexdigest() for rel, p in sorted(files.items())}
fp = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sha.items()).encode()).hexdigest()
(out / "bundle_manifest.json").write_text(json.dumps({"files": sha, "fingerprint": fp}, indent=1), encoding="utf-8")
print(len(files), "files", round(z.stat().st_size / 1e6, 1), "MB", fp)
