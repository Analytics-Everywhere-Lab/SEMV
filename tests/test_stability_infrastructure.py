from __future__ import annotations

import json

import pytest

from src.evaluation.mv2026_evaluator import macro_url_f1
from src.experiments.clients import build_model_client
from src.experiments.config import ExperimentConfig, ModelEndpointConfig, load_models_registry
from src.experiments.orchestrator import Orchestrator
from src.experiments.stability import (
    StabilityValidationError,
    assert_case_ids_equal_across_seeds,
    export_stability_table,
    payload_sha256,
    summarize_stability_runs,
    validate_cosmos_manifest,
)
from src.experiments.statistics import stdev
from src.memory.memory_service import MemoryFrozenError, MemoryService


class _Response:
    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": "ok"}}], "usage": {}}


def test_run_seed_reaches_model_request(monkeypatch):
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update(json)
        return _Response()

    monkeypatch.setattr("src.utils.llm_client.requests.post", fake_post)
    config = ModelEndpointConfig(
        alias="test", display_name="test", served_model_name="served",
        base_url="http://local.invalid/v1", seed=17,
    )
    client = build_model_client(config)
    client.generate("hello")
    assert captured["seed"] == 17
    assert client.last_request_seed == 17


def test_three_run_units_have_distinct_request_seeds(tmp_path):
    config = ExperimentConfig(
        experiment_id="seed_test", output_root=str(tmp_path), models=("fake_smoke",),
        datasets=({"dataset": "cosmos", "split": "test"},),
        variants=("full_semv",), seeds=(7, 8, 9), offline=True,
    )
    orchestrator = Orchestrator(config, load_models_registry(config.models_file))
    units = orchestrator.build_units()
    clients = [orchestrator._client_for_unit(unit)[0] for unit in units]
    assert [client.effective_request_seed for client in clients] == [7, 8, 9]
    assert len({id(client) for client in clients}) == 3


def _runs(family="backbones", metric="accuracy", values=(0.80, 0.81, 0.82)):
    runs = []
    for seed, value in enumerate(values):
        aggregate = {metric: value}
        if family == "mv2026":
            aggregate = {"correct_count": 8 + (seed % 2), "evidence_url_f1_macro": value}
        runs.append({
            "family": family,
            "condition": "mv2026_stability" if family == "mv2026" else "backbone_stability",
            "model": "qwen3_6_35b", "seed": seed,
            "evaluated_case_ids": ["a", "b"], "aggregate_metrics": aggregate,
        })
    return runs


def test_stability_uses_sample_sd():
    assert stdev([1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_accuracy_sd_converts_to_percentage_points():
    rows, _ = summarize_stability_runs(_runs())
    assert rows[0]["sample_sd_accuracy_pp"] == pytest.approx(1.0)


def test_cosmos_manifest_requires_500_unique_cases(tmp_path):
    manifest = {
        "dataset": "cosmos", "source_split": "validation", "n": 500,
        "selection_method": "fixed_stratified", "selection_seed": 0,
        "case_ids": [f"c{i}" for i in range(499)] + ["c0"], "class_counts": {},
    }
    manifest["sha256"] = payload_sha256(manifest)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(StabilityValidationError, match="unique"):
        validate_cosmos_manifest(path)


def test_case_ids_are_checked_across_seeds():
    runs = _runs()
    runs[2]["evaluated_case_ids"] = ["a", "c"]
    with pytest.raises(StabilityValidationError, match="differ"):
        assert_case_ids_equal_across_seeds(runs)


def test_frozen_memory_rejects_updates(tmp_path):
    service = MemoryService.from_config_path(memory_dir=tmp_path / "memory", frozen=True)
    with pytest.raises(MemoryFrozenError):
        service.stage_candidates([])


def test_memory_snapshot_hash_validation(tmp_path):
    writable = MemoryService.from_config_path(memory_dir=tmp_path / "source", frozen=False)
    snapshot = writable.snapshot("frozen")
    frozen = MemoryService.from_config_path(memory_dir=snapshot, frozen=True)
    before = frozen.state_hash(include_short_term=True)
    after = frozen.state_hash(include_short_term=True)
    assert before == after


def test_mv2026_correct_count_range():
    rows, _ = summarize_stability_runs(_runs(family="mv2026"))
    assert rows[0]["correct_count_min"] == 8
    assert rows[0]["correct_count_max"] == 9


def test_mv2026_macro_url_f1():
    assert macro_url_f1([
        {"evidence_url_f1": 0.25}, {"evidence_url_f1": 0.75},
    ]) == pytest.approx(0.5)


def test_mv2026_url_f1_sample_sd():
    rows, compact = summarize_stability_runs(
        _runs(family="mv2026", values=(0.40, 0.50, 0.60))
    )
    assert rows[0]["sample_sd_url_f1_points"] == pytest.approx(10.0)
    assert compact["minimum_backbone_url_f1_sd"] == pytest.approx(10.0)
    assert compact["maximum_backbone_url_f1_sd"] == pytest.approx(10.0)


def test_stability_table_uses_computed_values(tmp_path):
    summary = {
        "rows": [
            {"family": "backbones", "condition": "backbone_stability",
             "model": "nemotron3_30b", "sample_sd_accuracy_pp": 1.23},
            {"family": "memory", "condition": "memory_off",
             "model": "qwen3_6_35b", "sample_sd_accuracy_pp": 2.34},
            {"family": "mv2026", "condition": "mv2026_stability",
             "model": "gemma4_31b", "correct_count_min": 7, "correct_count_max": 9},
        ],
        "minimum_backbone_url_f1_sd": 0.45,
        "maximum_backbone_url_f1_sd": 0.67,
    }
    source = tmp_path / "summary.json"
    source.write_text(json.dumps(summary), encoding="utf-8")
    target = export_stability_table(source, tmp_path / "table.tex")
    text = target.read_text(encoding="utf-8")
    assert "Nemotron3 1.23" in text
    assert "$\\varnothing$ 2.34" in text
    assert "Gemma4 7--9" in text
    assert "0.45--0.67" in text
