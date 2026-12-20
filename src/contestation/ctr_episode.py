"""CTR episodes (Sec. 5.1) as pipeline review batches.

An episode follows ``examples/ctr/ctr_episode.schema.json``. Its
``intervention`` (one object, or a list when the reviewer acts several times
on the same trace) becomes a ``HumanReviewBatch``. The gold fields
(``gold_mutation``, ``gold_dependency_closure``, ``out_of_scope_object_ids``,
``gold_target_state``) and ``corruption`` never reach the pipeline.
"""

from __future__ import annotations

from typing import Any

from src.schemas.contestation_schema import HumanArgumentContestation, HumanReviewBatch

# Default stage of a correction to a non-argument object (stage model C R V A Q F O).
_STAGE_FOR_TYPE = {
    "subclaim": "claim_decomposition",
    "evidence": "evidence_retrieval",
    "evidence_validation": "evidence_validation",
    "qbaf_score": "qbaf_reasoning",
    "subclaim_decision": "qbaf_reasoning",
    "final_decision": "final_aggregation",
    "report_field": "report_generation",
}


def is_ctr_episode(payload: dict[str, Any]) -> bool:
    return "intervention" in payload


def interventions(episode: dict[str, Any]) -> list[dict[str, Any]]:
    value = episode.get("intervention") or []
    return value if isinstance(value, list) else [value]


def gold_label(episode: dict[str, Any]) -> str | None:
    """Adjudicated target label y* of the episode."""
    return (episode.get("gold_target_state") or {}).get("expected_final_label")


def review_batch_from_episode(episode: dict[str, Any]) -> HumanReviewBatch:
    case_id = episode["source_case_id"]
    episode_id = episode.get("episode_id") or case_id
    contestations = []
    for index, item in enumerate(interventions(episode), start=1):
        object_id = item["target_object_id"]
        object_type = item["target_object_type"]
        adds_argument = object_type == "subclaim" and item["action"] == "add"
        # A new argument is routed like any add; other objects start at their stage.
        stage = item.get("explicit_revision_target") or (
            None if adds_argument else _STAGE_FOR_TYPE.get(object_type)
        )
        edited = list(item.get("edited_evidence_ids") or [])
        if object_type == "evidence" and object_id not in edited:
            edited.append(object_id)
        fields: dict[str, Any] = {
            "contestation_id": f"{episode_id}#{index}",
            "case_id": case_id,
            "action": item["action"],
            "reason": item.get("rationale"),
            "metadata": {
                "target_object_id": object_id,
                "target_object_type": object_type,
                **({"revision_target": stage} if stage else {}),
            },
        }
        if object_type == "argument":
            fields["target_argument_id"] = object_id
            if item["action"] == "edit":
                fields.update(edited_text=item.get("revised_text"),
                              edited_stance=item.get("revised_stance"),
                              edited_evidence_ids=edited or None)
        elif adds_argument:
            fields.update(added_subclaim_id=object_id,
                          added_text=item.get("revised_text"),
                          added_stance=item.get("revised_stance"),
                          added_evidence_ids=list(item.get("added_evidence_ids") or []))
        else:
            if object_type == "subclaim":
                fields["added_subclaim_id"] = object_id  # keeps the subclaim in scope
            fields.update(edited_evidence_ids=edited or None,
                          added_evidence_ids=list(item.get("added_evidence_ids") or []))
        contestations.append(HumanArgumentContestation(**fields))
    provenance = episode.get("provenance") or {}
    return HumanReviewBatch(
        case_id=case_id,
        reviewer_id=provenance.get("reviewer_id"),
        contestations=contestations,
        metadata={"episode_id": episode_id, "source": provenance.get("source")},
    )


def as_review_batch(payload: dict[str, Any]) -> HumanReviewBatch:
    """A CTR episode or a plain ``HumanReviewBatch`` payload."""
    if is_ctr_episode(payload):
        return review_batch_from_episode(payload)
    return HumanReviewBatch.model_validate({
        "case_id": payload["case_id"],
        "reviewer_id": payload.get("reviewer_id"),
        "contestations": payload.get("contestations", []),
        "global_comment": payload.get("global_comment"),
        "metadata": payload.get("reviewer_metadata") or payload.get("metadata") or {},
    })
