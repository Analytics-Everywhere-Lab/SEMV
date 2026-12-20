from __future__ import annotations

from src.main import run_from_step
from src.qbaf.graph_builder import QBAFGraphBuilder
from src.qbaf.propagator import QBAFPropagator
from src.reporting.markdown_renderer import MarkdownRenderer
from src.retrieval.deep_researcher import DeepResearcher
from src.schemas.argument_schema import Argument
from src.schemas.case_bundle_schema import CaseBundle, Claim, DatasetInfo, InputMetadata, RunConfig, TaskInfo
from src.schemas.case_trace_schema import CaseTrace
from src.schemas.claim_schema import SubClaim
from src.schemas.contestation_schema import HumanArgumentContestation, HumanReviewBatch, RevisionPlan
from src.schemas.evidence_schema import EvidenceItem
from src.schemas.report_schema import VerificationReport

from tests.conftest import FakeLLMClient


def _bundle() -> CaseBundle:
    return CaseBundle(
        case_id="case_1",
        dataset=DatasetInfo(dataset_name="unit"),
        task=TaskInfo(task_type="multimedia_verification", media_type="image"),
        input=InputMetadata(caption="claim"),
        claims=[Claim(claim_id="subclaim_1", claim_type="what", statement="Scene happened")],
        run_config=RunConfig(allow_web_search=False, allow_reverse_search=False, allow_memory_retrieval=False),
    )


def test_qbaf_excludes_rejected_argument():
    claim = SubClaim(claim_id="subclaim_1", claim_type="what", statement="Scene happened")
    args = [
        Argument(argument_id="arg_support", claim_id="subclaim_1", stance="support", text="strong", score=0.9, human_status="rejected"),
        Argument(argument_id="arg_attack", claim_id="subclaim_1", stance="attack", text="weak", score=0.1),
    ]
    graph = QBAFPropagator().propagate(QBAFGraphBuilder().build(claim, args))
    assert "arg_support" not in graph.nodes
    assert graph.claim_score < 0.5


def test_adaptive_rerun_from_qbaf_applies_human_review():
    trace = CaseTrace(
        case_id="case_1",
        subclaims=[SubClaim(claim_id="subclaim_1", claim_type="what", statement="Scene happened")],
        validated_evidence_items=[EvidenceItem(evidence_id="ev_1", content="known", reliability=0.9, relevance=0.9)],
        arguments=[Argument(argument_id="arg_support", claim_id="subclaim_1", stance="support", text="strong", evidence_ids=["ev_1"], score=0.9)],
    )
    batch = HumanReviewBatch(case_id="case_1", contestations=[HumanArgumentContestation(contestation_id="c1", case_id="case_1", action="reject", target_argument_id="arg_support", reason="argument is weak")])

    report = run_from_step(_bundle(), "qbaf_reasoning", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    assert report.revision_plan.rerun_from_step in {"argument_construction", "qbaf_reasoning"}
    assert all(arg.argument_id != "arg_support" for arg in report.subclaim_reports[0].top_support_arguments)


def test_claim_decomposition_rerun_regenerates_subclaims_and_arguments():
    trace = CaseTrace(
        case_id="case_1",
        subclaims=[SubClaim(claim_id="subclaim_1", claim_type="what", statement="Scene happened")],
        validated_evidence_items=[EvidenceItem(evidence_id="ev_1", content="known", reliability=0.9, relevance=0.9)],
        arguments=[Argument(argument_id="arg_support", claim_id="subclaim_1", stance="support", text="strong", evidence_ids=["ev_1"], score=0.9)],
    )
    batch = HumanReviewBatch(
        case_id="case_1",
        contestations=[
            HumanArgumentContestation(
                contestation_id="c1",
                case_id="case_1",
                action="reject",
                target_argument_id="arg_support",
                reason="The subclaim decomposition is wrong.",
                metadata={"revision_target": "claim_decomposition"},
            )
        ],
    )

    report = run_from_step(_bundle(), "claim_decomposition", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    assert report.revision_plan.rerun_from_step == "claim_decomposition"
    claim_types = {r.claim_type for r in report.subclaim_reports}
    assert claim_types == {"what", "where", "when", "who", "why", "authenticity"}

    all_arg_ids = {
        arg.argument_id
        for r in report.subclaim_reports
        for arg in [*r.top_support_arguments, *r.top_attack_arguments]
    }
    assert "arg_support" not in all_arg_ids


def test_evidence_validation_rejection_excludes_evidence_from_regenerated_arguments():
    trace = _two_claim_trace()
    batch = HumanReviewBatch(
        case_id="case_1",
        contestations=[
            HumanArgumentContestation(
                contestation_id="c1",
                case_id="case_1",
                action="reject",
                target_argument_id="arg_1",
                reason="The evidence does not support this claim.",
            )
        ],
    )

    report = run_from_step(_two_claim_bundle(), "evidence_validation", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    evidence_by_id = {item.evidence_id: item for item in report.evidence}
    assert evidence_by_id["ev_1"].excluded_by_human is True
    assert evidence_by_id["ev_1"].human_status == "rejected"

    subclaim_1_report = next(r for r in report.subclaim_reports if r.claim_id == "subclaim_1")
    regenerated_args = [*subclaim_1_report.top_support_arguments, *subclaim_1_report.top_attack_arguments]
    assert all("ev_1" not in arg.evidence_ids for arg in regenerated_args if arg.human_status == "unreviewed")


def test_edited_evidence_ids_are_applied_to_argument():
    trace = _two_claim_trace()
    batch = HumanReviewBatch(
        case_id="case_1",
        contestations=[
            HumanArgumentContestation(
                contestation_id="c1",
                case_id="case_1",
                action="edit",
                target_argument_id="arg_1",
                edited_text="corrected wording",
                edited_evidence_ids=["ev_2"],
            )
        ],
    )

    report = run_from_step(_two_claim_bundle(), "argument_construction", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    subclaim_1_report = next(r for r in report.subclaim_reports if r.claim_id == "subclaim_1")
    all_args = [*subclaim_1_report.top_support_arguments, *subclaim_1_report.top_attack_arguments]
    edited = next(arg for arg in all_args if arg.human_status == "edited" and arg.human_original_argument_id)
    assert edited.evidence_ids == ["ev_2"]
    assert edited.metadata.get("pre_contestation_evidence_ids") == ["ev_1"]


def test_report_renders_human_contestation():
    batch = HumanReviewBatch(case_id="case_1", contestations=[HumanArgumentContestation(contestation_id="c1", case_id="case_1", action="reject", target_argument_id="arg_1", reason="bad evidence")])
    plan = RevisionPlan(case_id="case_1", revision_target="evidence_validation", rerun_from_step="evidence_validation", affected_argument_ids=["arg_1"], rationale="bad evidence")
    report = VerificationReport(
        case_id="case_1",
        final_status="uncertain",
        final_confidence=0.5,
        human_review_applied=True,
        human_review_batch=batch,
        revision_plan=plan,
        contestation_summary={"original_final_status": "verified", "revised_final_status": "uncertain", "original_confidence": 0.8, "revised_confidence": 0.5},
    )

    markdown = MarkdownRenderer().render(report)

    assert "Human Contestation and Adaptive Revision" in markdown
    assert "Human review applied: yes" in markdown
    assert "Revision Plan" in markdown


def _two_claim_bundle() -> CaseBundle:
    return CaseBundle(
        case_id="case_1",
        dataset=DatasetInfo(dataset_name="unit"),
        task=TaskInfo(task_type="multimedia_verification", media_type="image"),
        input=InputMetadata(caption="claim"),
        claims=[
            Claim(claim_id="subclaim_1", claim_type="what", statement="Scene happened"),
            Claim(claim_id="subclaim_2", claim_type="where", statement="Scene location"),
        ],
        run_config=RunConfig(allow_web_search=False, allow_reverse_search=False, allow_memory_retrieval=False),
    )


def _two_claim_trace() -> CaseTrace:
    return CaseTrace(
        case_id="case_1",
        subclaims=[
            SubClaim(claim_id="subclaim_1", claim_type="what", statement="Scene happened"),
            SubClaim(claim_id="subclaim_2", claim_type="where", statement="Scene location"),
        ],
        validated_evidence_items=[
            EvidenceItem(evidence_id="ev_1", content="known evidence one", reliability=0.9, relevance=0.9),
            EvidenceItem(evidence_id="ev_2", content="known evidence two", reliability=0.9, relevance=0.9),
        ],
        arguments=[
            Argument(argument_id="arg_1", claim_id="subclaim_1", stance="support", text="strong", evidence_ids=["ev_1"], score=0.9),
            Argument(argument_id="arg_2", claim_id="subclaim_2", stance="support", text="strong", evidence_ids=["ev_2"], score=0.9),
        ],
    )


def test_qbaf_only_contestation_does_not_call_retrieval(monkeypatch):
    def _raise_if_called(self, claim, plan, existing_evidence):
        raise AssertionError("DeepResearcher.research must not be called for a qbaf-only contestation")

    monkeypatch.setattr(DeepResearcher, "research", _raise_if_called)

    trace = _two_claim_trace()
    batch = HumanReviewBatch(
        case_id="case_1",
        contestations=[
            HumanArgumentContestation(
                contestation_id="c1",
                case_id="case_1",
                action="reject",
                target_argument_id="arg_1",
                reason="argument is weak",
            )
        ],
    )

    report = run_from_step(_two_claim_bundle(), "qbaf_reasoning", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    assert report.revision_plan.rerun_from_step in {"argument_construction", "qbaf_reasoning"}
    assert report.human_review_applied is True


def test_unsupported_evidence_reruns_validation_not_retrieval(monkeypatch):
    def _raise_if_called(self, claim, plan, existing_evidence):
        raise AssertionError("DeepResearcher.research must not be called for evidence_validation")

    monkeypatch.setattr(DeepResearcher, "research", _raise_if_called)

    trace = _two_claim_trace()
    batch = HumanReviewBatch(
        case_id="case_1",
        contestations=[
            HumanArgumentContestation(
                contestation_id="c1",
                case_id="case_1",
                action="reject",
                target_argument_id="arg_1",
                reason="The evidence does not support this claim.",
            )
        ],
    )

    report = run_from_step(_two_claim_bundle(), "evidence_validation", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    assert report.revision_plan.rerun_from_step == "evidence_validation"
    assert report.human_review_applied is True
    assert report.subclaim_reports


def test_wrong_source_reruns_retrieval_only_for_affected_claim(monkeypatch):
    calls: list[str] = []

    def _tracking_research(self, claim, plan, existing_evidence):
        calls.append(claim.claim_id)
        return [EvidenceItem(evidence_id="ev_new", content="freshly retrieved", reliability=0.8, relevance=0.8)]

    monkeypatch.setattr(DeepResearcher, "research", _tracking_research)

    trace = _two_claim_trace()
    batch = HumanReviewBatch(
        case_id="case_1",
        contestations=[
            HumanArgumentContestation(
                contestation_id="c1",
                case_id="case_1",
                action="reject",
                target_argument_id="arg_1",
                reason="retrieval error returned the wrong source",
            )
        ],
    )

    report = run_from_step(_two_claim_bundle(), "evidence_retrieval", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    assert report.revision_plan.rerun_from_step == "evidence_retrieval"
    assert calls == ["subclaim_1"]

    evidence_ids = {item.evidence_id for item in report.evidence}
    assert "ev_new" in evidence_ids

    subclaim_2_report = next(r for r in report.subclaim_reports if r.claim_id == "subclaim_2")
    subclaim_2_arg_ids = {arg.argument_id for arg in [*subclaim_2_report.top_support_arguments, *subclaim_2_report.top_attack_arguments]}
    assert "arg_2" in subclaim_2_arg_ids or subclaim_2_arg_ids == set()


def test_selective_rerun_leaves_unaffected_claim_untouched(monkeypatch):
    def _no_research(self, claim, plan, existing_evidence):
        return []

    monkeypatch.setattr(DeepResearcher, "research", _no_research)

    trace = _two_claim_trace()
    batch = HumanReviewBatch(
        case_id="case_1",
        contestations=[
            HumanArgumentContestation(
                contestation_id="c1",
                case_id="case_1",
                action="edit",
                target_argument_id="arg_1",
                edited_text="clearer wording",
            )
        ],
    )

    report = run_from_step(_two_claim_bundle(), "argument_construction", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    assert report.revision_plan.affected_subclaim_ids == ["subclaim_1"]
    claim_ids = {subclaim.claim_id for subclaim in report.subclaim_reports}
    assert {"subclaim_1", "subclaim_2"}.issubset(claim_ids)

    subclaim_2_report = next(r for r in report.subclaim_reports if r.claim_id == "subclaim_2")
    subclaim_2_arg_ids = {arg.argument_id for arg in [*subclaim_2_report.top_support_arguments, *subclaim_2_report.top_attack_arguments]}
    assert subclaim_2_arg_ids == {"arg_2"}


def test_human_added_argument_is_verified_and_scored():
    trace = _two_claim_trace()
    batch = HumanReviewBatch(
        case_id="case_1",
        contestations=[
            HumanArgumentContestation(
                contestation_id="c1",
                case_id="case_1",
                action="add",
                added_subclaim_id="subclaim_1",
                added_text="A newly observed corroborating detail.",
                added_stance="support",
                added_evidence_ids=["ev_1"],
            )
        ],
    )

    report = run_from_step(_two_claim_bundle(), "argument_construction", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    subclaim_1_report = next(r for r in report.subclaim_reports if r.claim_id == "subclaim_1")
    all_args = [*subclaim_1_report.top_support_arguments, *subclaim_1_report.top_attack_arguments]
    added = [arg for arg in all_args if arg.human_status == "added"]
    assert added, "human-added argument should remain present in the final arguments"
    assert added[0].score is not None
    assert added[0].verification_notes is not None
    assert added[0].case_id == "case_1"
    assert added[0].strength_components
    assert added[0].metadata.get("human_added") is True


def test_human_edited_argument_is_verified_and_rescored(monkeypatch):
    def _no_research(self, claim, plan, existing_evidence):
        return []

    monkeypatch.setattr(DeepResearcher, "research", _no_research)

    trace = _two_claim_trace()
    batch = HumanReviewBatch(
        case_id="case_1",
        contestations=[
            HumanArgumentContestation(
                contestation_id="c1",
                case_id="case_1",
                action="edit",
                target_argument_id="arg_1",
                edited_text="A more precise and carefully worded version of the argument.",
            )
        ],
    )

    report = run_from_step(_two_claim_bundle(), "argument_construction", previous_state=trace, human_review_batch=batch, llm_client=FakeLLMClient())

    subclaim_1_report = next(r for r in report.subclaim_reports if r.claim_id == "subclaim_1")
    all_args = [*subclaim_1_report.top_support_arguments, *subclaim_1_report.top_attack_arguments]
    edited = [arg for arg in all_args if arg.human_status == "edited" and arg.human_original_argument_id]
    assert edited, "human-edited replacement argument should remain present in the final arguments"
    assert edited[0].verification_notes is not None
    assert edited[0].strength_components


def _reject_arg_1() -> HumanReviewBatch:
    return HumanReviewBatch(
        case_id="case_1",
        contestations=[HumanArgumentContestation(
            contestation_id="c1", case_id="case_1", action="reject",
            target_argument_id="arg_1", reason="The argument overstates the scene.",
        )],
    )


def test_contestation_modes_differ_in_scope_and_cost():
    reports = {
        mode: run_from_step(
            _two_claim_bundle(), "argument_construction", previous_state=_two_claim_trace(),
            human_review_batch=_reject_arg_1(), llm_client=FakeLLMClient(), contestation_mode=mode,
        )
        for mode in ("global", "causal", "scoped")
    }
    scoped, causal, unstructured = reports["scoped"], reports["causal"], reports["global"]

    # C+S and C route the reject to argument construction; C+S keeps subclaim_2.
    assert scoped.revision_plan.rerun_from_step == "argument_construction"
    assert scoped.metadata["recomputed_subclaim_ids"] == ["subclaim_1"]
    assert causal.revision_plan.rerun_from_step == "argument_construction"
    assert causal.metadata["recomputed_subclaim_ids"] == ["subclaim_1", "subclaim_2"]

    # U does not route: free-form feedback and a global rerun.
    assert unstructured.revision_plan.rerun_from_step == "claim_decomposition"
    assert unstructured.revision_plan.metadata["unstructured"] is True
    assert unstructured.revision_plan.human_actions == []
    assert "overstates the scene" in unstructured.revision_plan.metadata["free_form_feedback"]

    cost = {mode: report.metadata["recomputed_transitions"] for mode, report in reports.items()}
    assert cost["global"] > cost["causal"] > cost["scoped"]
    assert all(report.metadata["revision_seconds"] >= 0 for report in reports.values())


def test_transition_count_and_free_form_feedback():
    from src.contestation.revision_router import count_transitions, free_form_feedback

    # decomposition + 3 per-subclaim stages + A-QBAF over all + aggregation + report
    assert count_transitions("claim_decomposition", 6, 6) == 1 + 3 * 6 + 6 + 2
    assert count_transitions("argument_construction", 1, 6) == 1 + 6 + 2
    assert count_transitions("report_generation", 0, 6) == 6 + 2
    batch = _reject_arg_1().model_copy(update={"global_comment": "Check the date."})
    assert free_form_feedback(batch) == "Check the date. The argument overstates the scene."
