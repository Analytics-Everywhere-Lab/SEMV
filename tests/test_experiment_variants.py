from __future__ import annotations

import pytest

from src.argumentation.clash_resolver import ClashResolver
from src.config.runtime import RuntimeFeatures
from src.experiments.variants import (
    VARIANTS,
    assert_variant_trace,
    deduplicate_variants,
)
from src.utils.io import write_json


def test_variants_are_exactly_those_the_configs_use():
    from pathlib import Path

    from src.utils.io import read_yaml

    used = {
        name
        for path in Path("configs/experiments").glob("*.yaml")
        if path.name != "models.yaml"
        for name in read_yaml(path)["experiment"].get("variants", [])
    }
    assert used == set(VARIANTS)


def test_duplicate_variant_names_execute_once():
    executed, groups = deduplicate_variants(["full_semv", "full_semv"])
    assert executed == ["full_semv"]
    assert groups["full_semv"] == ["full_semv"]


def test_direct_baseline_has_no_qbaf_or_memory():
    variant = VARIANTS["direct_baseline"]
    assert variant.features.use_qbaf is False
    assert variant.features.use_memory is False


def _write_case(case_dir, report, arguments=None, qbaf=None, retrieved=None, raw_evidence=None):
    case_dir.mkdir(parents=True, exist_ok=True)
    write_json(case_dir / "report.json", report)
    write_json(case_dir / "arguments.json", arguments or [])
    write_json(case_dir / "qbaf_graphs.json", qbaf or [])
    write_json(case_dir / "retrieved_memory.json", retrieved or {})
    write_json(case_dir / "raw_evidence.json", raw_evidence or [])


def test_trace_assertion_flags_memory_when_disabled(tmp_path):
    features = RuntimeFeatures(use_memory=False, memory_types=())
    report = {
        "case_id": "c1",
        "metadata": {"runtime_configuration": {"features": features.model_dump(mode="json")}},
        "memory_retrieved": [{"memory_id": "m1", "memory_type": "episodic"}],
    }
    _write_case(tmp_path / "c1", report, retrieved={"claim": [{"memory_id": "m1"}]})
    with pytest.raises(AssertionError, match="memory disabled"):
        assert_variant_trace(tmp_path / "c1", features)


def test_trace_assertion_flags_verifier_when_disabled(tmp_path):
    features = RuntimeFeatures(argument_verifier=False)
    report = {
        "case_id": "c1",
        "metadata": {"runtime_configuration": {"features": features.model_dump(mode="json")}},
    }
    arguments = [{"argument_id": "a1", "metadata": {"verifier_invoked": True}}]
    _write_case(tmp_path / "c1", report, arguments=arguments)
    with pytest.raises(AssertionError, match="verifier"):
        assert_variant_trace(tmp_path / "c1", features)


def test_verifier_trace_distinguishes_clash_only_notes(tmp_path):
    features = RuntimeFeatures(argument_verifier=False)
    arg = {"metadata": {"verifier_invoked": False}, "uncertainty_flags": ["major_factual_clash"],
           "verification_notes": ClashResolver.NOTE}
    _write_case(tmp_path, {}, arguments=[arg])
    assert "verifier_not_called" in assert_variant_trace(tmp_path, features)
    arg["verification_notes"] = "Verified. " + ClashResolver.NOTE
    _write_case(tmp_path, {}, arguments=[arg])
    with pytest.raises(AssertionError, match="verifier"):
        assert_variant_trace(tmp_path, features)


def test_trace_assertion_passes_for_valid_disabled_case(tmp_path):
    features = RuntimeFeatures(use_memory=False, memory_types=(), use_qbaf=False)
    report = {
        "case_id": "c1",
        "metadata": {"runtime_configuration": {"features": features.model_dump(mode="json")}},
        "memory_retrieved": [],
    }
    qbaf = [{"metadata": {"aggregation": "non_qbaf_laplace_weighted_mean"}}]
    _write_case(tmp_path / "c1", report, qbaf=qbaf)
    checks = assert_variant_trace(tmp_path / "c1", features)
    assert "no_memory_retrieved" in checks
    assert "non_qbaf_aggregation" in checks
