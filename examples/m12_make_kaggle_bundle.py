"""Build the code bundle for running the Milestone 12 development grid on Kaggle (CPU).

Writes ``<out>/m12_bundle.zip`` (all of ``src/**/*.py`` plus the grid runner and summariser) and
``<out>/bundle_manifest.json`` (SHA-256 of every bundled file and of the zip). The zip contains code only:
no data, no results, no credentials. Refuses to overwrite an existing bundle directory.
With ``--confirmation`` the zip is ``m13_bundle.zip`` and also holds the confirmation runner, the scoring script and the code-freeze file.
With ``--e1`` or ``--e2`` the zip is ``e1_bundle.zip`` or ``e2_bundle.zip``: ``src``, that experiment's runner and scorer, and its freeze file.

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
CONFIRMATION = ["examples/m12_confirmation_grid.py", "examples/m13_evaluate_criteria.py", "docs/milestone13_confirmation/code_freeze.json"]
E1 = ["examples/e1_motion_type.py", "examples/e1_score.py", "examples/m12_summarise.py", "docs/e1_motion_type/code_freeze.json"]
E2 = ["examples/e2_run.py", "examples/e2_competitors.py", "examples/e2_score.py", "examples/e1_motion_type.py", "examples/m12_summarise.py",
      "docs/e2_competitors/code_freeze.json"]


def bundle_files(confirmation: bool = False, e1: bool = False, e2: bool = False) -> list[str]:
    files = sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "src").rglob("*.py")
                   if "__pycache__" not in p.parts)
    if e1:
        return files + E1
    if e2:
        return files + E2
    return files + EXTRA + (CONFIRMATION if confirmation else [])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    kind = ap.add_mutually_exclusive_group()
    kind.add_argument("--confirmation", action="store_true")
    kind.add_argument("--e1", action="store_true")
    kind.add_argument("--e2", action="store_true")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new directory")
    args.out.mkdir(parents=True)
    files = bundle_files(args.confirmation, args.e1, args.e2)
    zpath = args.out / ("e1_bundle.zip" if args.e1 else "e2_bundle.zip" if args.e2 else "m13_bundle.zip" if args.confirmation else "m12_bundle.zip")
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            info = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))  # fixed timestamps: reproducible zip
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (REPO_ROOT / rel).read_bytes())
    manifest = {"files": {rel: sha256(REPO_ROOT / rel) for rel in files}, "zip_sha256": sha256(zpath),
                "n_files": len(files)}
    # What the notebook recomputes: sha256 over sorted "path:sha256" lines of the .py files
    lines = "".join(f"{r}:{h}\n" for r, h in sorted(manifest["files"].items()) if r.endswith(".py"))
    manifest["fingerprint"] = hashlib.sha256(lines.encode()).hexdigest()
    (args.out / "bundle_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(files)} files -> {zpath} ({zpath.stat().st_size} bytes), fingerprint {manifest['fingerprint']}")


if __name__ == "__main__":
    main()
