"""Build the code bundle for running the Milestone 12 development grid on Kaggle (CPU).

Writes ``<out>/m12_bundle.zip`` (all of ``src/**/*.py`` plus the grid runner and summariser) and
``<out>/bundle_manifest.json`` (SHA-256 of every bundled file and of the zip). The zip contains code only:
no data, no results, no credentials. Refuses to overwrite an existing bundle directory.

    .\\.venv\\Scripts\\python.exe examples\\m12_make_kaggle_bundle.py --out dist\\m12_kaggle_bundle_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTRA = ["examples/m12_dev_grid.py", "examples/m12_summarise.py"]


def bundle_files() -> list[str]:
    files = sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "src").rglob("*.py")
                   if "__pycache__" not in p.parts)
    return files + EXTRA


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new directory")
    args.out.mkdir(parents=True)
    files = bundle_files()
    zpath = args.out / "m12_bundle.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            info = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))  # fixed timestamps: reproducible zip
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (REPO_ROOT / rel).read_bytes())
    manifest = {"files": {rel: sha256(REPO_ROOT / rel) for rel in files}, "zip_sha256": sha256(zpath),
                "n_files": len(files)}
    (args.out / "bundle_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(files)} files -> {zpath} ({zpath.stat().st_size} bytes), sha256 {manifest['zip_sha256'][:16]}...")


if __name__ == "__main__":
    main()
