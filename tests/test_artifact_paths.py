from pathlib import Path

from packages.training.artifact_paths import (
    iter_stage_run_dirs,
    logical_run_id,
    resolve_run_dir,
)


def test_nested_layout_preferred(tmp_path: Path):
    name = "temporal-baseline-v01"
    nested = tmp_path / "experiments" / name / "dynamics"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}", encoding="utf-8")
    legacy = tmp_path / f"mwm-d-{name}"
    legacy.mkdir()
    (legacy / "config.json").write_text("{}", encoding="utf-8")

    run_id = logical_run_id("dynamics", name)
    resolved = resolve_run_dir(tmp_path, run_id)
    assert resolved == nested.resolve()

    ids = [rid for rid, _ in iter_stage_run_dirs(tmp_path, "dynamics")]
    assert ids == [run_id]


def test_legacy_flat_fallback(tmp_path: Path):
    run_id = "mwm-o-demo-v01"
    legacy = tmp_path / run_id
    legacy.mkdir()
    assert resolve_run_dir(tmp_path, run_id) == legacy.resolve()
