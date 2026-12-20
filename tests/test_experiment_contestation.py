from __future__ import annotations

import pytest

from src.experiments.contestation_eval import (
    OracleContaminationError,
    compute_contestation_metrics,
    validate_review_import,
)
from src.utils.io import write_json


def _write_reviews(path, reviews):
    write_json(path, {"reviews": reviews})


def test_oracle_feedback_blocked_from_human_study(tmp_path):
    path = tmp_path / "reviews.json"
    _write_reviews(path, [{
        "case_id": "c1", "reviewer_id": "oracle",
        "reviewer_metadata": {"source": "oracle"},
        "contestations": [],
    }])
    with pytest.raises(OracleContaminationError):
        validate_review_import(path, allow_oracle=False)
    # The oracle diagnostic namespace may load it explicitly.
    reviews = validate_review_import(path, allow_oracle=True)
    assert len(reviews) == 1


def test_human_review_requires_reviewer_id(tmp_path):
    path = tmp_path / "reviews.json"
    _write_reviews(path, [{
        "case_id": "c1", "reviewer_metadata": {"source": "human"},
        "contestations": [],
    }])
    with pytest.raises(ValueError, match="reviewer_id"):
        validate_review_import(path, allow_oracle=False)


def test_valid_human_review_imports(tmp_path):
    path = tmp_path / "reviews.json"
    _write_reviews(path, [{
        "case_id": "c1", "reviewer_id": "rev_1",
        "reviewer_metadata": {"source": "human"},
        "contestations": [
            {"contestation_id": "r1", "case_id": "c1", "action": "reject",
             "target_argument_id": "a1"}
        ],
    }])
    reviews = validate_review_import(path, allow_oracle=False)
    assert reviews[0]["reviewer_id"] == "rev_1"


def _replay(before, after, recomputed, global_transitions=27, seconds=1.0):
    return {
        "final_status": after,
        "contestation_summary": {"original_final_status": before},
        "metadata": {"revision_seconds": seconds, "recomputed_transitions": recomputed,
                     "global_transitions": global_transitions},
    }


def test_contestation_metrics_follow_table8_definitions():
    gold = {"e1": "false_context", "e2": "verified", "e3": "false_context"}
    source_case = {"e1": "case_a", "e2": "case_a", "e3": "case_b"}
    replays = {
        "U": {
            "e1": _replay("verified", "false_context", 27, seconds=4.0),   # corrected
            "e2": _replay("verified", "false_context", 27, seconds=4.0),   # induced error
            "e3": _replay("verified", "verified", 27, seconds=4.0),        # not corrected
        },
        "C+S": {
            "e1": _replay("verified", "false_context", 9, seconds=2.0),
            "e2": _replay("verified", "verified", 9, seconds=2.0),
            "e3": _replay("verified", "false_context", 9, seconds=2.0),
        },
    }
    metrics = compute_contestation_metrics(replays, gold, source_case, resamples=200)
    u, cs = metrics["conditions"]["U"], metrics["conditions"]["C+S"]
    assert u["correction"] == 0.5 and u["induced_error"] == 1.0 and u["dcp"] == 0.5
    assert cs["correction"] == 1.0 and cs["induced_error"] == 0.0 and cs["dcp"] == 1.0
    assert u["recomputation_avoided_median"] == 0.0
    assert abs(cs["recomputation_avoided_median"] - (1 - 9 / 27)) < 1e-9
    assert cs["revision_time_median_s"] == 2.0
    assert cs["n_source_cases"] == 2
    assert cs["correction_ci95"]["n_clusters"] == 2


def test_ctr_episode_sample_is_a_valid_review_with_consistent_gold():
    import re

    from src.main import _load_human_review_batch
    from src.utils.io import read_json

    path = "examples/ctr/ID408_episode.json"
    [episode] = validate_review_import(path, allow_oracle=False)
    batch = _load_human_review_batch(path, None)
    assert batch.case_id == "ID408"
    assert [c.action for c in batch.contestations] == ["reject", "add", "edit", "add"]

    schema = read_json("examples/ctr/ctr_episode.schema.json")
    assert set(schema["required"]) <= set(episode) <= set(schema["properties"])
    assert re.match(schema["properties"]["episode_id"]["pattern"], episode["episode_id"])

    closure = set(episode["gold_dependency_closure"])
    assert not closure & set(episode["out_of_scope_object_ids"])
    assert len(episode["gold_mutation"]) == len(episode["intervention"])
    assert {m["target_object_id"] for m in episode["gold_mutation"]} <= closure
    target = episode["gold_target_state"]
    assert set(target["target_state_in_scope"]["after_object"]) <= closure
    assert target["expected_report_fields"]["label"] == target["expected_final_label"] == "verified"


def test_ctr_interventions_on_any_state_object_route_to_their_stage():
    from src.contestation.ctr_episode import as_review_batch
    from src.contestation.revision_router import route_revision

    def routed(**intervention):
        episode = {"episode_id": "CTR_X_T", "source_case_id": "X", "intervention": intervention}
        return route_revision(as_review_batch(episode)).rerun_from_step

    assert routed(action="edit", target_object_type="evidence_validation", target_object_id="V1") == "evidence_validation"
    assert routed(action="edit", target_object_type="final_decision", target_object_id="F") == "final_aggregation"
    assert routed(action="edit", target_object_type="report_field", target_object_id="R") == "report_generation"
    assert routed(action="accept", target_object_type="argument", target_object_id="a1") == "qbaf_reasoning"
    assert routed(action="reject", target_object_type="argument", target_object_id="a1",
                  rationale="does not support", explicit_revision_target="argument_construction") == "argument_construction"


def test_ctr_episode_sample_replays_under_u_c_and_cs(tmp_path):
    from src.experiments.contestation_eval import replay_contestation
    from src.schemas.argument_schema import Argument
    from src.schemas.case_bundle_schema import CaseBundle, DatasetInfo, InputMetadata, RunConfig, TaskInfo
    from src.schemas.case_trace_schema import CaseTrace
    from src.schemas.claim_schema import SubClaim
    from src.contestation.ctr_episode import as_review_batch, gold_label
    from src.schemas.evidence_schema import EvidenceItem
    from src.utils.io import read_json
    from tests.conftest import FakeLLMClient

    episode = read_json("examples/ctr/ID408_episode.json")
    bundle = CaseBundle(
        case_id="ID408", dataset=DatasetInfo(dataset_name="mv2026"),
        task=TaskInfo(task_type="multimedia_verification", media_type="multi_video"),
        input=InputMetadata(caption="Fire at a building in central Rafah"),
        run_config=RunConfig(allow_web_search=False, allow_reverse_search=False,
                             allow_memory_retrieval=False),
    )
    claims = [SubClaim(claim_id=f"ID408_{t}", claim_type=t, statement=t) for t in ("what", "where", "when", "who", "why")]
    trace = CaseTrace(
        case_id="ID408", input_bundle=bundle.model_dump(mode="json"), subclaims=claims,
        validated_evidence_items=[
            EvidenceItem(evidence_id=e, content=e, reliability=0.8, relevance=0.8) for e in ("E1", "E2", "E3", "E4")
        ],
        arguments=[
            Argument(argument_id="a_t0", claim_id="ID408_when", stance="support", text="posted May 10", evidence_ids=["E1"], score=0.8),
            Argument(argument_id="a_g_plus", claim_id="ID408_where", stance="support", text="coordinates", evidence_ids=["E3"], score=0.8),
            Argument(argument_id="a_w", claim_id="ID408_who", stance="support", text="photographer", evidence_ids=["E1"], score=0.8),
        ],
        final_decision={"final_status": "partially_verified", "final_confidence": 0.5},
    )
    batch = as_review_batch(episode)
    reports = {c: replay_contestation(trace, batch, c, tmp_path, llm_client=FakeLLMClient()) for c in ("U", "C", "C+S")}
    cost = {c: r["metadata"]["recomputed_transitions"] for c, r in reports.items()}
    assert cost["U"] >= cost["C"] > cost["C+S"]
    assert len(reports["C+S"]["metadata"]["recomputed_subclaim_ids"]) < len(trace.subclaims)
    metrics = compute_contestation_metrics(
        {c: {"CTR_ID408_CONTROL": r} for c, r in reports.items()},
        {"CTR_ID408_CONTROL": gold_label(episode)}, resamples=50,
    )
    assert set(metrics["conditions"]) == {"U", "C", "C+S"}
