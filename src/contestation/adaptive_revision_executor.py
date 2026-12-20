from __future__ import annotations

import logging
import time

from src.argumentation.argument_generator import ArgumentGenerator
from src.argumentation.argument_scorer import ArgumentScorer
from src.argumentation.argument_verifier import ArgumentVerifier
from src.argumentation.clash_resolver import ClashResolver
from src.config.runtime import PipelineRuntimeConfig
from src.contestation.contestation_applier import apply_human_contestations
from src.contestation.revision_router import (
    count_transitions,
    free_form_feedback,
    global_revision_plan,
    route_revision,
)
from src.evidence.evidence_graph import EvidenceGraphBuilder
from src.evidence.evidence_normalizer import EvidenceNormalizer
from src.memory.memory_retriever import MemoryRetriever
from src.planning.claim_decomposer import ClaimDecomposer
from src.qbaf.decision_mapper import DecisionMapper
from src.qbaf.graph_builder import QBAFGraphBuilder
from src.qbaf.propagator import QBAFPropagator
from src.retrieval.deep_researcher import DeepResearcher
from src.retrieval.evidence_ranker import EvidenceRanker
from src.schemas.argument_schema import Argument
from src.schemas.case_bundle_schema import CaseBundle
from src.schemas.case_trace_schema import CaseTrace
from src.schemas.case_schema import MultimediaCase
from src.schemas.claim_schema import ResearchPlan, SubClaim
from src.schemas.contestation_schema import ArgumentProvenance, HumanReviewBatch, RevisionPlan
from src.schemas.evidence_schema import EvidenceGraph, EvidenceItem
from src.schemas.memory_schema import MemoryRecord
from src.schemas.qbaf_schema import QBAFGraph
from src.schemas.report_schema import VerificationReport
from src.utils.llm_client import LLMClient


logger = logging.getLogger("run_case")

# Contestation configurations of Sec. 6.4 (Fig. contestation_paths):
#   global = U, unstructured feedback and a global rerun;
#   causal = C, typed action routed to the earliest affected stage u*, all
#            subclaims recomputed downstream of u*;
#   scoped = C+S, routing plus recomputation restricted to the affected scope.
CONTESTATION_MODES = ("global", "causal", "scoped")


def affected_claim_ids_from_plan(
    revision_plan: RevisionPlan,
    arguments: list[Argument],
    all_claim_ids: list[str] | None = None,
) -> set[str]:
    affected: set[str] = set(revision_plan.affected_subclaim_ids)

    arguments_by_id = {argument.argument_id: argument for argument in arguments}
    for argument_id in revision_plan.affected_argument_ids:
        argument = arguments_by_id.get(argument_id)
        if argument:
            affected.add(argument.claim_id)

    if revision_plan.affected_evidence_ids:
        affected_evidence_ids = set(revision_plan.affected_evidence_ids)
        for argument in arguments:
            if affected_evidence_ids.intersection(argument.evidence_ids):
                affected.add(argument.claim_id)

    if not affected and all_claim_ids:
        affected = set(all_claim_ids)

    return affected


def merge_arguments_after_rerun(
    *,
    old_arguments: list[Argument],
    reviewed_arguments: list[Argument],
    regenerated_arguments: list[Argument],
    affected_claim_ids: set[str],
) -> list[Argument]:
    del old_arguments

    merged: list[Argument] = []
    existing_ids: set[str] = set()

    for argument in reviewed_arguments:
        if argument.claim_id not in affected_claim_ids:
            merged.append(argument)
            existing_ids.add(argument.argument_id)
            continue

        # For affected claims, keep human-reviewed arguments (accepted / edited /
        # added / rejected) for traceability. Machine-generated, unreviewed
        # arguments for affected claims are dropped in favor of regenerated ones.
        if argument.human_status != "unreviewed":
            merged.append(argument)
            existing_ids.add(argument.argument_id)

    for index, argument in enumerate(regenerated_arguments, start=1):
        argument_id = argument.argument_id
        if argument_id in existing_ids:
            suffix = 1
            candidate = f"{argument_id}_rerun_{suffix}"
            while candidate in existing_ids:
                suffix += 1
                candidate = f"{argument_id}_rerun_{suffix}"
            argument = argument.model_copy(update={"argument_id": candidate})
            argument_id = candidate
        merged.append(argument)
        existing_ids.add(argument_id)

    return merged


def rerun_argument_stage_for_claims(
    *,
    affected_claims: list[SubClaim],
    normalized_evidence: list[EvidenceItem],
    evidence_graph: EvidenceGraph,
    memory_by_claim: dict[str, list[MemoryRecord]],
    bundle: CaseBundle,
    llm_client: LLMClient,
    exclude_rejected_arguments: bool,
    revision_plan: RevisionPlan | None = None,
    runtime_config: PipelineRuntimeConfig | None = None,
) -> list[Argument]:
    from src.main import _process_claim

    runtime = runtime_config or PipelineRuntimeConfig()
    evidence_ranker = EvidenceRanker()
    argument_generator = ArgumentGenerator(llm_client=llm_client)
    argument_verifier = ArgumentVerifier(llm_client=llm_client)
    argument_scorer = ArgumentScorer(llm_client=llm_client, weights=runtime.strength_weights)
    graph_builder = QBAFGraphBuilder()
    propagator = QBAFPropagator()
    clash_resolver = ClashResolver(llm_client=llm_client)
    decision_mapper = DecisionMapper(bands=runtime.decision_bands)

    regenerated: list[Argument] = []
    for claim in affected_claims:
        scored_arguments, _graph, _subclaim_report = _process_claim(
            claim=claim,
            normalized_evidence=normalized_evidence,
            evidence_graph=evidence_graph,
            memory_by_claim=memory_by_claim,
            bundle=bundle,
            evidence_ranker=evidence_ranker,
            argument_generator=argument_generator,
            argument_verifier=argument_verifier,
            argument_scorer=argument_scorer,
            graph_builder=graph_builder,
            propagator=propagator,
            clash_resolver=clash_resolver,
            decision_mapper=decision_mapper,
            exclude_rejected_arguments=exclude_rejected_arguments,
            runtime_config=runtime,
        )
        for argument in scored_arguments:
            argument = _attach_argument_provenance(argument, claim, revision_plan)
            regenerated.append(argument)
    return regenerated


def verify_and_score_human_reviewed_arguments(
    *,
    reviewed_arguments: list[Argument],
    affected_claims: list[SubClaim],
    normalized_evidence: list[EvidenceItem],
    evidence_graph: EvidenceGraph,
    bundle: CaseBundle,
    llm_client: LLMClient,
    runtime_config: PipelineRuntimeConfig | None = None,
) -> list[Argument]:
    affected_claim_ids = {claim.claim_id for claim in affected_claims}
    claims_by_id = {claim.claim_id: claim for claim in affected_claims}

    runtime = runtime_config or PipelineRuntimeConfig()
    argument_verifier = ArgumentVerifier(llm_client=llm_client)
    argument_scorer = ArgumentScorer(llm_client=llm_client, weights=runtime.strength_weights)

    to_revalidate_by_claim: dict[str, list[Argument]] = {}
    passthrough: list[Argument] = []
    for argument in reviewed_arguments:
        if (
            argument.claim_id in affected_claim_ids
            and argument.human_status in {"accepted", "edited", "added"}
        ):
            to_revalidate_by_claim.setdefault(argument.claim_id, []).append(argument)
        else:
            passthrough.append(argument)

    revalidated: list[Argument] = []
    for claim_id, arguments in to_revalidate_by_claim.items():
        claim = claims_by_id[claim_id]
        verified = argument_verifier.verify_all(
            claim=claim,
            arguments=arguments,
            evidence=normalized_evidence,
            bundle=bundle,
        )
        scored = argument_scorer.score_all(
            claim=claim,
            arguments=verified,
            evidence=normalized_evidence,
            evidence_graph=evidence_graph,
            bundle=bundle,
        )
        revalidated.extend(scored)

    return [*passthrough, *revalidated]


def _attach_argument_provenance(
    argument: Argument,
    claim: SubClaim,
    revision_plan: RevisionPlan | None,
) -> Argument:
    if argument.provenance is not None:
        return argument
    provenance = ArgumentProvenance(
        source_step="argument_construction",
        subclaim_id=claim.claim_id,
        evidence_ids=argument.evidence_ids,
        upstream_steps=["evidence_retrieval", "evidence_validation"],
        metadata={
            "adaptive_revision": revision_plan is not None,
            "rerun_from_step": revision_plan.rerun_from_step if revision_plan else None,
        },
    )
    return argument.model_copy(update={"provenance": provenance})


def _evidence_ids_rejected_by_human(
    review_batch: HumanReviewBatch,
    arguments_by_id: dict[str, Argument],
) -> set[str]:
    from src.contestation.revision_router import target_for_contestation

    rejected: set[str] = set()
    for contestation in review_batch.contestations:
        if contestation.action != "reject":
            continue
        target = target_for_contestation(contestation, arguments_by_id, set())
        if target != "evidence_validation":
            continue
        argument = arguments_by_id.get(contestation.target_argument_id)
        if argument:
            rejected.update(argument.evidence_ids)
    return rejected


def _mark_evidence_excluded(
    evidence: list[EvidenceItem],
    excluded_ids: set[str],
) -> list[EvidenceItem]:
    if not excluded_ids:
        return evidence
    return [
        item.model_copy(update={"human_status": "rejected", "excluded_by_human": True})
        if item.evidence_id in excluded_ids
        else item
        for item in evidence
    ]


def _tag_evidence_for_retrieval_rerun(
    evidence: list[EvidenceItem],
    claim_id: str,
    revision_plan: RevisionPlan,
) -> list[EvidenceItem]:
    tagged = []
    for item in evidence:
        tagged.append(
            item.model_copy(
                update={
                    "metadata": {
                        **item.metadata,
                        "claim_id": claim_id,
                        "retrieval_rerun": True,
                        "revision_plan_rationale": revision_plan.rationale,
                    }
                }
            )
        )
    return tagged


def _rerun_qbaf_and_report_all_claims(
    *,
    legacy_case: MultimediaCase,
    bundle: CaseBundle,
    claims: list[SubClaim],
    arguments: list[Argument],
    evidence: list[EvidenceItem],
    evidence_graph: EvidenceGraph,
    memory_used: list[MemoryRecord],
    llm_client: LLMClient,
    exclude_rejected_arguments: bool,
    runtime_config: PipelineRuntimeConfig | None = None,
) -> tuple[VerificationReport, list[QBAFGraph], list[Argument]]:
    from src.main import _rerun_qbaf_and_report

    return _rerun_qbaf_and_report(
        legacy_case=legacy_case,
        bundle=bundle,
        claims=claims,
        arguments=arguments,
        evidence=evidence,
        evidence_graph=evidence_graph,
        memory_used=memory_used,
        llm_client=llm_client,
        exclude_rejected_arguments=exclude_rejected_arguments,
        runtime_config=runtime_config,
    )


def execute_adaptive_revision(
    *,
    bundle: CaseBundle,
    legacy_case: MultimediaCase,
    claims: list[SubClaim],
    raw_evidence: list[EvidenceItem],
    all_evidence: list[EvidenceItem],
    normalized_evidence: list[EvidenceItem],
    evidence_graph: EvidenceGraph,
    memory_by_claim: dict[str, list[MemoryRecord]],
    original_arguments: list[Argument],
    review_batch: HumanReviewBatch,
    revision_plan: RevisionPlan,
    research_plans: dict[str, ResearchPlan],
    llm_client: LLMClient,
    exclude_rejected_arguments: bool = True,
    memory_retriever: MemoryRetriever | None = None,
    memory_top_k: int = 5,
    memory_types: list[str] | None = None,
    scoped: bool = True,
    runtime_config: PipelineRuntimeConfig | None = None,
) -> tuple[VerificationReport, list[QBAFGraph], list[Argument], list[EvidenceItem], EvidenceGraph]:
    """Recompute from ``revision_plan.rerun_from_step`` downstream.

    With ``scoped`` (C+S) only the affected subclaims are recomputed and the
    others are reused; without it (C) every subclaim is recomputed downstream
    of the routed stage. The recomputed subclaims are recorded in
    ``revision_plan.metadata["recomputed_subclaim_ids"]``.
    """
    from src.main import _research_claims_parallel, _merge_dedup_evidence

    memory_used = _flatten_memory(memory_by_claim.values())
    claims_by_id = {claim.claim_id: claim for claim in claims}
    all_claim_ids = [claim.claim_id for claim in claims]

    def scope(arguments: list[Argument]) -> set[str]:
        affected = (affected_claim_ids_from_plan(revision_plan, arguments, all_claim_ids)
                    if scoped else set(all_claim_ids))
        revision_plan.metadata["recomputed_subclaim_ids"] = sorted(affected)
        return affected

    reviewed_arguments = apply_human_contestations(original_arguments, review_batch)

    original_arguments_by_id = {argument.argument_id: argument for argument in original_arguments}
    rejected_evidence_ids = _evidence_ids_rejected_by_human(review_batch, original_arguments_by_id)
    if rejected_evidence_ids:
        all_evidence = _mark_evidence_excluded(all_evidence, rejected_evidence_ids)
        normalized_evidence = _mark_evidence_excluded(normalized_evidence, rejected_evidence_ids)

    step = revision_plan.rerun_from_step
    revision_plan.metadata["recomputed_subclaim_ids"] = []

    if step == "claim_decomposition":
        logger.info("Human contestation routed to claim_decomposition")
        return _rerun_from_claim_decomposition(
            bundle=bundle,
            legacy_case=legacy_case,
            claims=claims,
            raw_evidence=raw_evidence,
            all_evidence=all_evidence,
            memory_by_claim=memory_by_claim,
            reviewed_arguments=reviewed_arguments,
            research_plans=research_plans,
            memory_retriever=memory_retriever,
            memory_top_k=memory_top_k,
            memory_types=memory_types,
            revision_plan=revision_plan,
            llm_client=llm_client,
            exclude_rejected_arguments=exclude_rejected_arguments,
            scoped=scoped,
            runtime_config=runtime_config,
        )

    if step == "qbaf_reasoning":
        logger.info("Human contestation routed to qbaf_reasoning")
        report, qbaf_graphs, final_arguments = _rerun_qbaf_and_report_all_claims(
            legacy_case=legacy_case,
            bundle=bundle,
            claims=claims,
            arguments=reviewed_arguments,
            evidence=normalized_evidence,
            evidence_graph=evidence_graph,
            memory_used=memory_used,
            llm_client=llm_client,
            exclude_rejected_arguments=exclude_rejected_arguments,
            runtime_config=runtime_config,
        )
        return report, qbaf_graphs, final_arguments, normalized_evidence, evidence_graph

    if step == "argument_construction":
        logger.info("Human contestation routed to argument_construction")
        affected_claim_ids = scope(reviewed_arguments)
        affected_claims = [claims_by_id[claim_id] for claim_id in affected_claim_ids if claim_id in claims_by_id]

        revalidated_reviewed_arguments = verify_and_score_human_reviewed_arguments(
            reviewed_arguments=reviewed_arguments,
            affected_claims=affected_claims,
            normalized_evidence=normalized_evidence,
            evidence_graph=evidence_graph,
            bundle=bundle,
            llm_client=llm_client,
            runtime_config=runtime_config,
        )

        logger.info("Regenerating arguments for affected subclaims only")
        regenerated = rerun_argument_stage_for_claims(
            affected_claims=affected_claims,
            normalized_evidence=normalized_evidence,
            evidence_graph=evidence_graph,
            memory_by_claim=memory_by_claim,
            bundle=bundle,
            llm_client=llm_client,
            exclude_rejected_arguments=exclude_rejected_arguments,
            revision_plan=revision_plan,
            runtime_config=runtime_config,
        )
        merged_arguments = merge_arguments_after_rerun(
            old_arguments=original_arguments,
            reviewed_arguments=revalidated_reviewed_arguments,
            regenerated_arguments=regenerated,
            affected_claim_ids=affected_claim_ids,
        )

        logger.info("Rerunning QBAF and final report")
        report, qbaf_graphs, final_arguments = _rerun_qbaf_and_report_all_claims(
            legacy_case=legacy_case,
            bundle=bundle,
            claims=claims,
            arguments=merged_arguments,
            evidence=normalized_evidence,
            evidence_graph=evidence_graph,
            memory_used=memory_used,
            llm_client=llm_client,
            exclude_rejected_arguments=exclude_rejected_arguments,
            runtime_config=runtime_config,
        )
        return report, qbaf_graphs, final_arguments, normalized_evidence, evidence_graph

    if step == "evidence_validation":
        logger.info("Human contestation routed to evidence_validation")
        affected_claim_ids = scope(reviewed_arguments)
        affected_claims = [claims_by_id[claim_id] for claim_id in affected_claim_ids if claim_id in claims_by_id]

        re_normalized_evidence = EvidenceNormalizer().normalize(all_evidence)
        re_evidence_graph = EvidenceGraphBuilder().build(re_normalized_evidence, claims)

        revalidated_reviewed_arguments = verify_and_score_human_reviewed_arguments(
            reviewed_arguments=reviewed_arguments,
            affected_claims=affected_claims,
            normalized_evidence=re_normalized_evidence,
            evidence_graph=re_evidence_graph,
            bundle=bundle,
            llm_client=llm_client,
            runtime_config=runtime_config,
        )

        logger.info("Regenerating arguments for affected subclaims only")
        regenerated = rerun_argument_stage_for_claims(
            affected_claims=affected_claims,
            normalized_evidence=re_normalized_evidence,
            evidence_graph=re_evidence_graph,
            memory_by_claim=memory_by_claim,
            bundle=bundle,
            llm_client=llm_client,
            exclude_rejected_arguments=exclude_rejected_arguments,
            revision_plan=revision_plan,
            runtime_config=runtime_config,
        )
        merged_arguments = merge_arguments_after_rerun(
            old_arguments=original_arguments,
            reviewed_arguments=revalidated_reviewed_arguments,
            regenerated_arguments=regenerated,
            affected_claim_ids=affected_claim_ids,
        )

        logger.info("Rerunning QBAF and final report")
        report, qbaf_graphs, final_arguments = _rerun_qbaf_and_report_all_claims(
            legacy_case=legacy_case,
            bundle=bundle,
            claims=claims,
            arguments=merged_arguments,
            evidence=re_normalized_evidence,
            evidence_graph=re_evidence_graph,
            memory_used=memory_used,
            llm_client=llm_client,
            exclude_rejected_arguments=exclude_rejected_arguments,
            runtime_config=runtime_config,
        )
        return report, qbaf_graphs, final_arguments, re_normalized_evidence, re_evidence_graph

    if step == "evidence_retrieval":
        logger.info("Human contestation routed to evidence_retrieval")
        affected_claim_ids = scope(reviewed_arguments)
        affected_claims = [claims_by_id[claim_id] for claim_id in affected_claim_ids if claim_id in claims_by_id]

        logger.info("Rerunning retrieval for affected subclaims only")
        researcher = DeepResearcher(llm_client=llm_client)
        safe_research_plans = _ensure_research_plans(research_plans, affected_claims, legacy_case, llm_client)
        new_evidence: list[EvidenceItem] = []
        for claim in affected_claims:
            claim_new_evidence = _research_claims_parallel(
                researcher=researcher,
                claims=[claim],
                research_plans=safe_research_plans,
                existing_evidence=all_evidence,
            )
            new_evidence.extend(
                _tag_evidence_for_retrieval_rerun(claim_new_evidence, claim.claim_id, revision_plan)
            )
        merged_evidence = _merge_dedup_evidence(all_evidence, new_evidence)

        re_normalized_evidence = EvidenceNormalizer().normalize(merged_evidence)
        re_evidence_graph = EvidenceGraphBuilder().build(re_normalized_evidence, claims)

        revalidated_reviewed_arguments = verify_and_score_human_reviewed_arguments(
            reviewed_arguments=reviewed_arguments,
            affected_claims=affected_claims,
            normalized_evidence=re_normalized_evidence,
            evidence_graph=re_evidence_graph,
            bundle=bundle,
            llm_client=llm_client,
            runtime_config=runtime_config,
        )

        logger.info("Regenerating arguments for affected subclaims only")
        regenerated = rerun_argument_stage_for_claims(
            affected_claims=affected_claims,
            normalized_evidence=re_normalized_evidence,
            evidence_graph=re_evidence_graph,
            memory_by_claim=memory_by_claim,
            bundle=bundle,
            llm_client=llm_client,
            exclude_rejected_arguments=exclude_rejected_arguments,
            revision_plan=revision_plan,
            runtime_config=runtime_config,
        )
        merged_arguments = merge_arguments_after_rerun(
            old_arguments=original_arguments,
            reviewed_arguments=revalidated_reviewed_arguments,
            regenerated_arguments=regenerated,
            affected_claim_ids=affected_claim_ids,
        )

        logger.info("Rerunning QBAF and final report")
        report, qbaf_graphs, final_arguments = _rerun_qbaf_and_report_all_claims(
            legacy_case=legacy_case,
            bundle=bundle,
            claims=claims,
            arguments=merged_arguments,
            evidence=re_normalized_evidence,
            evidence_graph=re_evidence_graph,
            memory_used=memory_used,
            llm_client=llm_client,
            exclude_rejected_arguments=exclude_rejected_arguments,
            runtime_config=runtime_config,
        )
        return report, qbaf_graphs, final_arguments, re_normalized_evidence, re_evidence_graph

    # Fallback: unknown / downstream-only step (final_aggregation, report_generation)
    # -- treat like qbaf_reasoning since arguments are unaffected.
    logger.info("Human contestation routed to %s; falling back to qbaf_reasoning rerun", step)
    report, qbaf_graphs, final_arguments = _rerun_qbaf_and_report_all_claims(
        legacy_case=legacy_case,
        bundle=bundle,
        claims=claims,
        arguments=reviewed_arguments,
        evidence=normalized_evidence,
        evidence_graph=evidence_graph,
        memory_used=memory_used,
        llm_client=llm_client,
        exclude_rejected_arguments=exclude_rejected_arguments,
        runtime_config=runtime_config,
    )
    return report, qbaf_graphs, final_arguments, normalized_evidence, evidence_graph


def _rerun_from_claim_decomposition(
    *,
    bundle: CaseBundle,
    legacy_case: MultimediaCase,
    claims: list[SubClaim],
    raw_evidence: list[EvidenceItem],
    all_evidence: list[EvidenceItem],
    memory_by_claim: dict[str, list[MemoryRecord]],
    reviewed_arguments: list[Argument],
    research_plans: dict[str, ResearchPlan],
    revision_plan: RevisionPlan,
    llm_client: LLMClient,
    exclude_rejected_arguments: bool,
    memory_retriever: MemoryRetriever | None = None,
    memory_top_k: int = 5,
    memory_types: list[str] | None = None,
    scoped: bool = True,
    runtime_config: PipelineRuntimeConfig | None = None,
) -> tuple[VerificationReport, list[QBAFGraph], list[Argument], list[EvidenceItem], EvidenceGraph]:
    from src.main import _merge_dedup_evidence, _research_claims_parallel

    new_claims = ClaimDecomposer(llm_client=llm_client).decompose(
        case=legacy_case,
        evidence=raw_evidence,
    )
    old_claims_by_id = {claim.claim_id: claim for claim in claims}
    new_claim_ids = {claim.claim_id for claim in new_claims}

    changed_or_new_claims = [
        claim
        for claim in new_claims
        if not scoped
        or claim.claim_id not in old_claims_by_id
        or claim.statement != old_claims_by_id[claim.claim_id].statement
    ]
    revision_plan.metadata["recomputed_subclaim_ids"] = sorted(
        claim.claim_id for claim in changed_or_new_claims
    )

    memory_retriever = memory_retriever or MemoryRetriever()
    new_memory_by_claim = dict(memory_by_claim)
    for claim in changed_or_new_claims:
        if scoped and claim.claim_id in new_memory_by_claim:
            continue
        new_memory_by_claim[claim.claim_id] = (
            memory_retriever.retrieve(
                case=legacy_case, claim=claim, evidence=raw_evidence,
                top_k=memory_top_k, memory_types=memory_types,
            )
            if bundle.run_config.allow_memory_retrieval
            else []
        )

    new_evidence: list[EvidenceItem] = []
    if bundle.run_config.allow_web_search or bundle.run_config.allow_reverse_search:
        researcher = DeepResearcher(llm_client=llm_client)
        safe_research_plans = _ensure_research_plans(research_plans, changed_or_new_claims, legacy_case, llm_client)
        for claim in changed_or_new_claims:
            claim_new_evidence = _research_claims_parallel(
                researcher=researcher,
                claims=[claim],
                research_plans=safe_research_plans,
                existing_evidence=all_evidence,
            )
            new_evidence.extend(
                _tag_evidence_for_retrieval_rerun(claim_new_evidence, claim.claim_id, revision_plan)
            )

    merged_evidence = _merge_dedup_evidence(all_evidence, new_evidence)
    re_normalized_evidence = EvidenceNormalizer().normalize(merged_evidence)
    re_evidence_graph = EvidenceGraphBuilder().build(re_normalized_evidence, new_claims)

    logger.info("Regenerating arguments for %d new/changed subclaim(s)", len(changed_or_new_claims))
    regenerated = rerun_argument_stage_for_claims(
        affected_claims=changed_or_new_claims,
        normalized_evidence=re_normalized_evidence,
        evidence_graph=re_evidence_graph,
        memory_by_claim=new_memory_by_claim,
        bundle=bundle,
        llm_client=llm_client,
        exclude_rejected_arguments=exclude_rejected_arguments,
        revision_plan=revision_plan,
        runtime_config=runtime_config,
    )

    changed_or_new_claim_ids = {claim.claim_id for claim in changed_or_new_claims}
    retained_arguments = [
        argument
        for argument in reviewed_arguments
        if argument.claim_id in new_claim_ids and argument.claim_id not in changed_or_new_claim_ids
    ]
    merged_arguments = [*retained_arguments, *regenerated]

    logger.info("Rerunning QBAF and final report over regenerated subclaims")
    memory_used = _flatten_memory(new_memory_by_claim.values())
    report, qbaf_graphs, final_arguments = _rerun_qbaf_and_report_all_claims(
        legacy_case=legacy_case,
        bundle=bundle,
        claims=new_claims,
        arguments=merged_arguments,
        evidence=re_normalized_evidence,
        evidence_graph=re_evidence_graph,
        memory_used=memory_used,
        llm_client=llm_client,
        exclude_rejected_arguments=exclude_rejected_arguments,
        runtime_config=runtime_config,
    )
    return report, qbaf_graphs, final_arguments, re_normalized_evidence, re_evidence_graph


def revise_with_feedback(
    *,
    mode: str,
    bundle: CaseBundle,
    legacy_case: MultimediaCase,
    claims: list[SubClaim],
    raw_evidence: list[EvidenceItem],
    all_evidence: list[EvidenceItem],
    normalized_evidence: list[EvidenceItem],
    evidence_graph: EvidenceGraph,
    memory_by_claim: dict[str, list[MemoryRecord]],
    original_arguments: list[Argument],
    review_batch: HumanReviewBatch,
    research_plans: dict[str, ResearchPlan],
    llm_client: LLMClient,
    case_trace: CaseTrace | None = None,
    exclude_rejected_arguments: bool = True,
    memory_retriever: MemoryRetriever | None = None,
    memory_top_k: int = 5,
    memory_types: list[str] | None = None,
    runtime_config: PipelineRuntimeConfig | None = None,
) -> tuple[VerificationReport, list[QBAFGraph], list[Argument], list[EvidenceItem],
           EvidenceGraph, RevisionPlan]:
    """Apply one review under U (``global``), C (``causal``) or C+S (``scoped``).

    U does not type or route the review: its text becomes free-form reviewer
    feedback in the case context and every stage is recomputed for every
    subclaim. C and C+S route the typed actions to the earliest affected stage.
    The returned plan records the mode, the revision time and the number of
    recomputed state transitions.
    """
    if mode not in CONTESTATION_MODES:
        raise ValueError(f"Unknown contestation mode {mode!r}; expected one of {CONTESTATION_MODES}")
    started = time.perf_counter()
    claim_ids = [claim.claim_id for claim in claims]
    if mode == "global":
        feedback = free_form_feedback(review_batch)
        revision_plan = global_revision_plan(review_batch, claim_ids)
        revision_plan.metadata["free_form_feedback"] = feedback
        legacy_case = legacy_case.model_copy(update={"context": "\n".join(
            part for part in (legacy_case.context, f"Reviewer feedback: {feedback}") if part
        )})
        review_batch = HumanReviewBatch(
            case_id=review_batch.case_id, reviewer_id=review_batch.reviewer_id,
            global_comment=feedback, metadata=review_batch.metadata,
        )
    else:
        revision_plan = route_revision(
            review_batch=review_batch, current_arguments=original_arguments, case_trace=case_trace,
        )
    report, qbaf_graphs, arguments, normalized_evidence, evidence_graph = execute_adaptive_revision(
        bundle=bundle,
        legacy_case=legacy_case,
        claims=claims,
        raw_evidence=raw_evidence,
        all_evidence=all_evidence,
        normalized_evidence=normalized_evidence,
        evidence_graph=evidence_graph,
        memory_by_claim=memory_by_claim,
        original_arguments=original_arguments,
        review_batch=review_batch,
        revision_plan=revision_plan,
        research_plans=research_plans,
        llm_client=llm_client,
        exclude_rejected_arguments=exclude_rejected_arguments,
        memory_retriever=memory_retriever,
        memory_top_k=memory_top_k,
        memory_types=memory_types,
        scoped=mode == "scoped",
        runtime_config=runtime_config,
    )
    n_after = len({graph.claim_id for graph in qbaf_graphs}) or len(claim_ids)
    revision_plan.metadata.update({
        "contestation_mode": mode,
        "revision_seconds": time.perf_counter() - started,
        "recomputed_transitions": count_transitions(
            revision_plan.rerun_from_step,
            len(revision_plan.metadata.get("recomputed_subclaim_ids", [])),
            n_after,
        ),
        "global_transitions": count_transitions("claim_decomposition", len(claim_ids), len(claim_ids)),
    })
    return report, qbaf_graphs, arguments, normalized_evidence, evidence_graph, revision_plan


def _ensure_research_plans(
    research_plans: dict[str, ResearchPlan],
    affected_claims: list[SubClaim],
    legacy_case: MultimediaCase,
    llm_client: LLMClient,
) -> dict[str, ResearchPlan]:
    missing = [claim for claim in affected_claims if claim.claim_id not in research_plans]
    if not missing:
        return research_plans

    from src.planning.research_planner import ResearchPlanner

    rebuilt = ResearchPlanner(llm_client=llm_client).plan(
        case=legacy_case,
        subclaims=missing,
        evidence=[],
        memory_by_claim={claim.claim_id: [] for claim in missing},
    )
    merged = dict(research_plans)
    merged.update(rebuilt)
    return merged


def _flatten_memory(groups) -> list[MemoryRecord]:
    flattened: dict[str, MemoryRecord] = {}
    for group in groups:
        for item in group:
            flattened[item.memory_id] = item
    return list(flattened.values())
