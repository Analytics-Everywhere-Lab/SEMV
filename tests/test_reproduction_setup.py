from __future__ import annotations

import json

import pytest

from src.evaluation import protocol_runner
from src.experiments.stability import prepare_memory_learning_manifest
from src.utils.io import read_yaml
from tests.memory_test_utils import make_candidate, make_service


def _train_rows(path, per_label=6):
    with path.open("w", encoding="utf-8") as handle:
        for label in (0, 1):
            for i in range(per_label):
                source = "a.com" if i % 2 else "b.org"
                handle.write(json.dumps({
                    "case_id": f"train_{label}_{i}", "split": "train", "label": label,
                    "image_path": f"train/{i}.jpg", "caption1": "c1", "caption2": "c2",
                    "article_urls": [f"https://{source}/story/{i}"],
                }) + "\n")


def test_memory_learning_manifest_is_class_balanced_and_reused(tmp_path):
    rows = tmp_path / "train_paired.jsonl"
    _train_rows(rows)
    out = tmp_path / "memory_learning.json"
    manifest = prepare_memory_learning_manifest(rows, out, n=8, selection_seed=0)
    assert manifest["n"] == 8
    assert manifest["source_split"] == "train"
    labels = [cid.split("_")[1] for cid in manifest["case_ids"]]
    assert labels.count("0") == labels.count("1") == 4
    again = prepare_memory_learning_manifest(rows, out, n=8, selection_seed=1)
    assert again["case_ids"] == manifest["case_ids"]


def test_memory_policy_sets_lifecycle_switches(tmp_path):
    config = read_yaml("configs/protocols/cosmos_memory.yaml")["evaluation"]["protocol"]
    service = make_service(tmp_path)
    policy = protocol_runner._apply_memory_policy(
        service, {**config, "memory_policy": "episodic_plus_mu_vc"},
    )
    assert policy["name"] == "episodic_plus_mu_vc"
    lifecycle = service.config.lifecycle
    assert lifecycle.update is True
    assert lifecycle.verified_consolidation is True
    assert lifecycle.conflict_retention is False
    with pytest.raises(ValueError, match="Unknown memory policy"):
        protocol_runner._apply_memory_policy(service, {**config, "memory_policy": "nope"})


def test_phase_manifest_accepts_plain_case_lists(tmp_path):
    path = tmp_path / "heldout.json"
    path.write_text(json.dumps({"case_ids": ["ID1", "ID2"]}), encoding="utf-8")
    manifest = protocol_runner._phase_manifest({"dataset": "mv2026", "case_manifest": str(path)})
    assert manifest["case_ids"] == ["ID1", "ID2"]
    assert manifest["n"] == 2 and manifest["sha256"]
    path.write_text(json.dumps({"case_ids": ["ID1", "ID1"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        protocol_runner._phase_manifest({"dataset": "mv2026", "case_manifest": str(path)})


def test_memory_policy_applies_memory_overrides(tmp_path):
    config = read_yaml("configs/protocols/cosmos_sensitivity.yaml")["evaluation"]["protocol"]
    service = make_service(tmp_path)
    policy = protocol_runner._apply_memory_policy(service, {**config, "memory_policy": "theta_v_0.50"})
    assert service.config.verification.min_confidence == 0.50
    assert policy["memory_overrides"] == {"verification": {"min_confidence": 0.50}}
    service = make_service(tmp_path / "plus")
    protocol_runner._apply_memory_policy(service, {**config, "memory_policy": "promotion_plus_0.05"})
    thresholds = service.config.consolidation
    assert (thresholds.episodic.min_confidence, thresholds.failure.min_confidence,
            thresholds.semantic_rule.min_confidence) == (0.90, 0.75, 0.80)
    assert thresholds.failure.min_distinct_cases == 2


def test_strength_weights_and_decision_bands_are_configurable():
    from src.argumentation.argument_scorer import ArgumentScorer
    from src.config.runtime import StrengthWeights
    from src.qbaf.decision_mapper import DecisionMapper
    from src.schemas.argument_schema import Argument
    from src.schemas.evidence_schema import EvidenceGraph, EvidenceItem

    evidence = [EvidenceItem(evidence_id="e1", content="x", source="s", reliability=1.0, relevance=0.0)]
    argument = Argument(argument_id="a1", claim_id="c1", stance="support", text="t" * 280,
                        evidence_ids=["e1"], verifier_valid=True)
    graph = EvidenceGraph()
    default = ArgumentScorer(None).score(None, argument, evidence, graph).score
    no_relevance = ArgumentScorer(None, StrengthWeights(relevance=0.0)).score(None, argument, evidence, graph).score
    # relevance is 0 here, so dropping it and rescaling the rest raises w_a.
    assert no_relevance == pytest.approx(default / 0.75)
    assert StrengthWeights(**{k: 1 for k in StrengthWeights.model_fields}).normalized()["specificity"] \
        == pytest.approx(1 / 6)

    assert DecisionMapper().map(0.72)[0] == "supported"
    assert DecisionMapper((0.35, 0.50, 0.60, 0.75)).map(0.72)[0] == "weakly_supported"
    assert DecisionMapper((0.25, 0.40, 0.50, 0.65)).map(0.45)[1] == pytest.approx(1.0)


def test_sensitivity_sweep_plans_one_run_per_perturbation():
    from src.experiments.config import load_experiment_config, load_models_registry
    from src.experiments.orchestrator import Orchestrator

    config = load_experiment_config("configs/experiments/sensitivity.yaml")
    orchestrator = Orchestrator(config, load_models_registry(config.models_file))
    units = orchestrator.build_units()
    assert [unit.condition for unit in units][:3] == ["reference", "bands_minus_0.05", "bands_plus_0.05"]
    assert len(units) == 10
    by_name = {unit.condition: orchestrator._runtime_for(unit) for unit in units}
    assert by_name["reference"].strength_weights.relevance == 0.25
    assert by_name["remove_relevance"].strength_weights.relevance == 0.0
    assert by_name["remove_relevance"].strength_weights.reliability == 0.20
    assert by_name["bands_plus_0.05"].decision_bands == (0.35, 0.50, 0.60, 0.75)
    assert len({unit.run_id for unit in units}) == 10


def test_aggregate_reports_sensitivity_deltas(tmp_path):
    from src.experiments.aggregate import aggregate_experiment
    from src.utils.io import write_json

    for condition, accuracy in (("reference", 0.918), ("remove_relevance", 0.910)):
        unit = tmp_path / "runs" / condition
        write_json(unit / "status.json", {
            "status": "COMPLETED", "run_id": condition, "model": "qwen3_6_35b",
            "dataset": "cosmos", "split": "validation", "protocol": "main_eval",
            "variant": "full_semv", "seed": 0, "condition": condition,
        })
        write_json(unit / "run_result.json", {"aggregate_metrics": {"accuracy": accuracy}})
        (unit / "per_case_metrics.jsonl").write_text("", encoding="utf-8")
    result = aggregate_experiment(tmp_path, bootstrap_resamples=100)
    rows = result["sensitivity"]["qwen3_6_35b/cosmos/validation/full_semv/seed_0"]
    assert rows["remove_relevance"]["delta_pp"] == pytest.approx(-0.8)
    assert rows["reference"]["delta_pp"] == 0.0


def test_ctr_uses_the_official_validation_cases_and_memory_the_other_40(tmp_path):
    ctr = json.loads(open("configs/splits/mv2026_ctr.json").read())["case_ids"]
    assert ctr == [f"ID{i:02d}" for i in range(1, 11)]
    demo = json.loads(open("configs/splits/mv2026_ctr_demo.json").read())["case_ids"]
    assert len(demo) == len(set(demo)) == 10 and "ID408" in demo

    heldout = tmp_path / "heldout.json"
    heldout.write_text(json.dumps({"case_ids": ["ID111", "ID408"]}))
    assert protocol_runner._excluded_case_ids({"exclude_case_manifest": str(heldout)}) == {"ID111", "ID408"}

    protocol = read_yaml("configs/protocols/mv2026_memory.yaml")["evaluation"]
    assert protocol["protocol"]["train"]["exclude_case_manifest"] == "data/splits/mv2026_heldout.json"
    phases = protocol_runner._eval_phase_configs(protocol["datasets"], protocol["protocol"])
    assert [(p["name"], p["raw_root"]) for p in phases] == [
        ("mv2026_heldout", "data/raw/mv2026/training"),
        ("mv2026_ctr", "data/raw/mv2026/val"),
    ]


def _policy_service(tmp_path, name):
    config = read_yaml("configs/protocols/cosmos_memory.yaml")["evaluation"]["protocol"]
    service = make_service(tmp_path / name)
    protocol_runner._apply_memory_policy(service, {**config, "memory_policy": name})
    return service


def test_episodic_memory_writes_each_observation_and_never_updates(tmp_path):
    service = _policy_service(tmp_path, "episodic_only")
    episodic = make_candidate("c1", "A post time bounds the event time.", memory_type="episodic")
    failure = make_candidate("c1", "An earlier upload refutes the date.", memory_type="failure")
    assert service.stage_candidates([episodic, failure]) == []
    assert [r.memory_type for r in service.write_unverified([episodic, failure])] == ["episodic"]
    service.write_unverified([make_candidate("c2", episodic.text, memory_type="episodic")])
    records = service.store.load_long_term()
    assert len(records) == 2 and {r.origin for r in records} == {"unverified"}


def test_memory_update_writes_every_type_and_overwrites_matches(tmp_path):
    service = _policy_service(tmp_path, "episodic_plus_mu")
    episodic = make_candidate("c1", "A post time bounds the event time.", memory_type="episodic")
    failure = make_candidate("c1", "An earlier upload refutes the date.", memory_type="failure")
    [_, first] = service.write_unverified([episodic, failure])
    # No verification gate: an unverified candidate is written at once.
    assert first.memory_type == "failure" and failure.verification_status != "verified"
    newer = make_candidate("c2", "A later upload supports the date.", memory_type="failure",
                           canonical_key=first.canonical_key)
    [updated] = service.write_unverified([newer])
    assert updated.memory_id == first.memory_id and updated.version == 2
    assert updated.text == newer.text and updated.source_case_ids == ["c1", "c2"]
    assert len(service.store.load_long_term()) == 2


def test_verified_consolidation_keeps_the_gate(tmp_path):
    service = _policy_service(tmp_path, "episodic_plus_mu_vc")
    candidate = make_candidate("c1", "A post time bounds the event time.", memory_type="episodic",
                               verified=True)
    assert service.write_unverified([candidate]) == []
    assert len(service.stage_candidates([candidate])) == 1
    assert service.store.load_long_term() == []


@pytest.mark.parametrize("policy", ["episodic_plus_mu_vc", "episodic_plus_mu_vc_cr"])
def test_contradicting_lesson_overwrites_only_without_conflict_retention(tmp_path, policy):
    from tests.memory_test_utils import make_record

    service = _policy_service(tmp_path, policy)
    stored = make_record(text="Trust reverse image search results when locating an event.",
                         source_case_ids=["c0"], source_fingerprints=["fp_c0"])
    service.store.append(stored)
    lesson = make_candidate(
        "c1", "Do not trust reverse image search results when locating an event.",
        verified=True, semantic_relation="contradicts", related_memory_id=stored.memory_id,
    )
    assert len(service.stage_candidates([lesson])) == 1
    result = service.consolidator.consolidate()
    [record] = service.store.load_long_term(statuses=None)
    [row] = service.store.load_short_term()
    if policy == "episodic_plus_mu_vc":
        assert result.overwritten == [row.stm_id] and not result.conflicted
        assert record.text == lesson.text and record.version == stored.version + 1
        assert record.source_case_ids == ["c1"] and record.conflict_count == 0
        assert row.status == "promoted"
    else:
        assert result.conflicted == [row.stm_id] and not result.overwritten
        assert record.text == stored.text and record.conflict_count == 1
        assert row.status == "under_review"


def test_repeatability_runs_retrieve_each_policys_record_types():
    from src.experiments.config import load_experiment_config, load_models_registry
    from src.experiments.orchestrator import Orchestrator

    config = load_experiment_config("configs/experiments/stability.yaml")
    orchestrator = Orchestrator(config, load_models_registry(config.models_file))
    types = {
        unit.memory_policy: orchestrator._runtime_for(unit).features.memory_types
        for unit in orchestrator.build_units() if unit.family == "memory"
    }
    all_types = ("episodic", "failure", "semantic_rule")
    assert types == {
        "memory_off": (), "episodic_only": ("episodic",), "episodic_plus_mu": all_types,
        "episodic_plus_mu_vc": all_types, "episodic_plus_mu_vc_cr": all_types,
    }
