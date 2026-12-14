"""Generate and verify SHA256 manifest for read-only locked eval_locked/ files."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = EVAL_DIR / "manifest.sha256.json"

LOCKED_FILES = [
    "__init__.py",
    "metrics.py",
    "metrics_schema.json",
    "user_simulator.py",
    "train_simulator.py",
    "verify_harness.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_manifest(eval_dir: Path = EVAL_DIR, files: List[str] | None = None) -> Dict[str, str]:
    target_files = files if files is not None else LOCKED_FILES
    manifest: Dict[str, str] = {}
    for rel in sorted(target_files):
        fp = eval_dir / rel
        if not fp.exists():
            raise FileNotFoundError(f"Locked eval file missing: {fp}")
        manifest[rel] = sha256_file(fp)
    return manifest


def write_manifest(
    eval_dir: Path = EVAL_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    files: List[str] | None = None,
) -> Dict[str, str]:
    manifest = compute_manifest(eval_dir=eval_dir, files=files)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"files": manifest}, f, indent=2, sort_keys=True)
    return manifest


def verify_manifest(
    eval_dir: Path = EVAL_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> Tuple[bool, List[str]]:
    """Verify current files in eval_dir against manifest_path. Returns (ok, diffs)."""
    if not manifest_path.exists():
        return False, [f"Manifest not found: {manifest_path}"]
    with open(manifest_path, "r", encoding="utf-8") as f:
        expected = json.load(f).get("files", {})

    diffs: List[str] = []
    for rel, exp_hash in sorted(expected.items()):
        fp = eval_dir / rel
        if not fp.exists():
            diffs.append(f"MISSING: {rel}")
            continue
        actual_hash = sha256_file(fp)
        if actual_hash != exp_hash:
            diffs.append(f"MODIFIED: {rel} (expected {exp_hash[:12]}, got {actual_hash[:12]})")

    # Guard against unregistered/injected files inside eval_locked/
    manifest_resolved = manifest_path.resolve()
    expected_set = set(expected.keys())
    for fp in sorted(eval_dir.rglob("*")):
        if fp.is_dir():
            continue
        if "__pycache__" in fp.parts or fp.suffix in (".pyc", ".pyo"):
            continue
        if fp.resolve() == manifest_resolved:
            continue
        rel = fp.relative_to(eval_dir).as_posix()
        if rel not in expected_set:
            diffs.append(f"UNEXPECTED: {rel}")

    return len(diffs) == 0, diffs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify eval_locked SHA256 manifest.")
    parser.add_argument("--generate", action="store_true", help="Generate/update manifest.")
    parser.add_argument("--verify", action="store_true", help="Verify against manifest.")
    parser.add_argument("--eval-dir", type=str, default=str(EVAL_DIR))
    parser.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    manifest_path = Path(args.manifest)

    if args.generate:
        m = write_manifest(eval_dir=eval_dir, manifest_path=manifest_path)
        print(f"[verify_harness] Generated manifest at {manifest_path} ({len(m)} files).")
        return

    ok, diffs = verify_manifest(eval_dir=eval_dir, manifest_path=manifest_path)
    if ok:
        print(f"[verify_harness] PASS: eval_locked integrity verified ({manifest_path}).")
        sys.exit(0)
    else:
        print("[verify_harness] FAIL: tamper or drift detected:")
        for d in diffs:
            print(f"  - {d}")
        sys.exit(1)


if __name__ == "__main__":
    main()
