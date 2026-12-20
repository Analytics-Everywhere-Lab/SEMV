from __future__ import annotations

from src.experiments.run_registry import (
    STATUS_COMPLETED,
    STATUS_NOT_RUN,
    RunRegistry,
    RunUnit,
)


def _unit(**overrides):
    base = dict(
        experiment_id="exp", model_alias="m", dataset="mv2026", split="validation",
        protocol="main_eval", variant="full_semv", seed=0, condition="main",
        resolved_config={"k": 1},
    )
    base.update(overrides)
    return RunUnit(**base)


def test_run_id_is_stable_and_config_sensitive():
    a = _unit()
    b = _unit()
    assert a.run_id == b.run_id
    c = _unit(resolved_config={"k": 2})
    assert c.run_id != a.run_id


def test_output_dirs_are_collision_proof(tmp_path):
    registry = RunRegistry(tmp_path)
    d1 = registry.unit_dir(_unit(model_alias="m1"))
    d2 = registry.unit_dir(_unit(model_alias="m2"))
    d3 = registry.unit_dir(_unit(variant="direct_baseline"))
    assert len({d1, d2, d3}) == 3


def test_lifecycle_and_valid_completed(tmp_path):
    registry = RunRegistry(tmp_path)
    unit = _unit()
    assert registry.status(unit)["status"] == STATUS_NOT_RUN
    unit_dir = registry.mark_running(unit)
    (unit_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    registry.mark_completed(unit, summary={"ok": True})
    assert registry.status(unit)["status"] == STATUS_COMPLETED
    assert registry.is_valid_completed(unit) is True


def test_tampered_artifact_invalidates_completion(tmp_path):
    registry = RunRegistry(tmp_path)
    unit = _unit()
    unit_dir = registry.mark_running(unit)
    (unit_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    registry.mark_completed(unit)
    (unit_dir / "predictions.jsonl").write_text("tampered\n", encoding="utf-8")
    assert registry.is_valid_completed(unit) is False


def test_units_to_run_respects_resume_and_retry(tmp_path):
    registry = RunRegistry(tmp_path)
    done = _unit(model_alias="done")
    failed = _unit(model_alias="failed")
    fresh = _unit(model_alias="fresh")
    unit_dir = registry.mark_running(done)
    (unit_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    registry.mark_completed(done)
    registry.mark_failed(failed, "boom")

    to_run, completed, skipped_failed = registry.units_to_run(
        [done, failed, fresh], resume=True, retry_failed=False,
    )
    assert done in completed
    assert failed in skipped_failed
    assert fresh in to_run

    to_run2, _, _ = registry.units_to_run(
        [done, failed, fresh], resume=True, retry_failed=True,
    )
    assert failed in to_run2
    assert done not in to_run2
