"""Tests for eval_locked SHA256 tamper detection."""

from pathlib import Path

from eval_locked.verify_harness import verify_manifest, write_manifest


def test_real_eval_locked_manifest_passes() -> None:
    ok, diffs = verify_manifest()
    assert ok, f"Expected eval_locked manifest to pass, got diffs: {diffs}"


def test_tamper_detection_catches_modification(tmp_path: Path) -> None:
    f1 = tmp_path / "metrics.py"
    f2 = tmp_path / "user_simulator.py"
    f1.write_text("print('v1')\n", encoding="utf-8")
    f2.write_text("print('sim')\n", encoding="utf-8")
    manifest = tmp_path / "manifest.sha256.json"

    write_manifest(eval_dir=tmp_path, manifest_path=manifest, files=["metrics.py", "user_simulator.py"])
    ok, diffs = verify_manifest(eval_dir=tmp_path, manifest_path=manifest)
    assert ok and diffs == []

    # Simulate tampering
    f1.write_text("print('hacked')\n", encoding="utf-8")
    ok2, diffs2 = verify_manifest(eval_dir=tmp_path, manifest_path=manifest)
    assert not ok2
    assert any("MODIFIED: metrics.py" in d for d in diffs2)


def test_tamper_detection_catches_unexpected_new_file(tmp_path: Path) -> None:
    f1 = tmp_path / "metrics.py"
    f1.write_text("print('v1')\n", encoding="utf-8")
    manifest = tmp_path / "manifest.sha256.json"
    write_manifest(eval_dir=tmp_path, manifest_path=manifest, files=["metrics.py"])

    # Inject an unregistered file into eval_locked/
    (tmp_path / "injected_hook.py").write_text("evil = True\n", encoding="utf-8")
    ok, diffs = verify_manifest(eval_dir=tmp_path, manifest_path=manifest)
    assert not ok
    assert any("UNEXPECTED: injected_hook.py" in d for d in diffs)
