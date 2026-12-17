"""Small, reusable run provenance and resumable shard bookkeeping.

* ``collect_provenance``: git HEAD and dirty state, SHA-256 of named source files,
  Python, dependency versions and platform.
* ``ShardStore``: each shard is written to ``<root>/shards/<name>.csv`` by an
  atomic rename, followed by a ``<name>.done.json`` marker that records the row
  count and file hash. A shard counts as complete only if its marker exists
  *and* the hash matches. Partial files (left by a crash before the rename) are
  never mistaken for complete work. A completed shard is never rewritten.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Iterable

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: str | Path, payload: Any) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
    os.replace(tmp, path)


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def collect_provenance(source_files: Iterable[str] = (), packages: Iterable[str] = DEFAULT_PACKAGES) -> dict[str, Any]:
    from importlib import metadata

    versions: dict[str, str | None] = {}
    for p in packages:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    hashes = {}
    for rel in source_files:
        fp = REPO_ROOT / rel
        hashes[rel] = sha256_file(fp) if fp.is_file() else None
    status = _git("status", "--porcelain")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git("rev-parse", "HEAD"),
        "git_dirty_paths": status.splitlines() if status else ([] if status is not None else None),
        "source_sha256": hashes,
        "python": sys.version,
        "packages": versions,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }


class ShardStore:
    """Resumable, append-only shard directory."""

    def __init__(self, root: str | Path, run_config: dict[str, Any]):
        self.root = Path(root)
        self.shard_dir = self.root / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.root / "run_config.json"
        canonical = json.loads(json.dumps(run_config, sort_keys=True, default=str))
        if cfg_path.exists():
            stored = json.loads(cfg_path.read_text(encoding="utf-8"))
            if stored != canonical:
                raise ValueError(f"{cfg_path} differs from the requested config; use a new output directory")
        else:
            write_json_atomic(cfg_path, canonical)

    def _paths(self, name: str) -> tuple[Path, Path]:
        if not name or any(c in name for c in "/\\:") or name.startswith("."):
            raise ValueError(f"invalid shard name {name!r}")
        return self.shard_dir / f"{name}.csv", self.shard_dir / f"{name}.done.json"

    def is_complete(self, name: str) -> bool:
        csv, done = self._paths(name)
        if not (csv.exists() and done.exists()):
            return False
        meta = json.loads(done.read_text(encoding="utf-8"))
        return meta.get("sha256") == sha256_file(csv)

    def write(self, name: str, frame: pd.DataFrame, extra: dict[str, Any] | None = None) -> None:
        csv, done = self._paths(name)
        if self.is_complete(name):
            raise FileExistsError(f"shard {name} is already complete; refusing to overwrite")
        tmp = csv.with_name(csv.name + ".partial")
        frame.to_csv(tmp, index=False, lineterminator="\n")
        os.replace(tmp, csv)
        write_json_atomic(done, {"rows": int(len(frame)), "sha256": sha256_file(csv),
                                 "completed_utc": datetime.now(timezone.utc).isoformat(), **(extra or {})})

    def completed(self) -> list[str]:
        return sorted(p.name[: -len(".done.json")] for p in self.shard_dir.glob("*.done.json")
                      if self.is_complete(p.name[: -len(".done.json")]))

    def read_all(self, usecols: list[str] | None = None) -> pd.DataFrame:
        parts = [pd.read_csv(self.shard_dir / f"{n}.csv", usecols=usecols) for n in self.completed()]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
