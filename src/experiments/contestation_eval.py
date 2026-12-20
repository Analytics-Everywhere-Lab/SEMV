from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from typing import Any

from src.contestation.ctr_episode import as_review_batch, is_ctr_episode
from src.experiments.statistics import cluster_bootstrap_ci
from src.main import run_from_step
from src.schemas.case_bundle_schema import CaseBundle
from src.schemas.case_trace_schema import CaseTrace
from src.schemas.contestation_schema import HumanReviewBatch
from src.utils.io import read_json, write_json


REVIEWER_PACK_SCHEMA = {
    "type": "object",
    "required": ["case_id", "claim", "arguments", "allowed_actions"],
    "properties": {
        "case_id": {"type": "string"},
        "claim": {"type": "string"},
        "media_references": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "array"},
        "arguments": {"type": "array"},
        "aqbaf_state": {"type": "object"},
        "uncertainty": {"type": "object"},
        "allowed_actions": {"type": "array", "items": {"type": "string"}},
    },
}

ALLOWED_ACTIONS = ["accept", "reject", "edit", "add"]

# Reviews imported for the human study must carry reviewer provenance so that
# oracle/gold-derived interventions can never masquerade as human feedback.
ORACLE_SOURCE_MARKERS = {"oracle", "gold", "gold_derived", "automated_oracle"}


class OracleContaminationError(ValueError):
    """A human-study import contained oracle/gold-derived feedback."""


# ------------------------------------------------------- Stage A: export


def _prediction_time_strata(report: dict) -> dict[str, Any]:
    """Escalation selection uses only prediction-time information."""
    escalation = report.get("escalation") or report.get("metadata", {}).get("escalation") or []
    escalated = bool(escalation)
    confidence = report.get("final_confidence")
    band = "low" if (confidence or 0) < 0.5 else "high"
    return {"escalated": escalated, "confidence_band": band,
            "predicted_label": report.get("final_status")}


def select_reviewer_cases(
    case_dirs: list[Path], max_cases: int, seed: int, stratify_by: tuple[str, ...],
) -> list[Path]:
    """Reproducible stratified selection using prediction-time info only."""
    scored: list[tuple[str, Path]] = []
    for case_dir in case_dirs:
        report_path = case_dir / "report.json"
        if not report_path.exists():
            continue
        report = read_json(report_path)
        strata = _prediction_time_strata(report)
        stratum_key = "|".join(str(strata.get(key)) for key in stratify_by)
        # Deterministic hash-based ordering within strata for reproducibility.
        digest = hashlib.sha256(f"{seed}:{case_dir.name}".encode()).hexdigest()
        scored.append((f"{stratum_key}:{digest}", case_dir))
    scored.sort(key=lambda item: item[0])
    return [case_dir for _, case_dir in scored[:max_cases]]


def build_reviewer_pack(case_dir: Path) -> dict[str, Any]:
    report = read_json(case_dir / "report.json")
    arguments = _read_optional(case_dir / "arguments.json") or []
    evidence = report.get("evidence", [])
    qbaf = _read_optional(case_dir / "qbaf_graphs.json") or []
    return {
        "case_id": report["case_id"],
        "claim": report.get("metadata", {}).get("input", {}).get("caption")
        or report.get("metadata", {}).get("input", {}).get("title")
        or report.get("case_id"),
        "media_references": [
            asset.get("local_path")
            for asset in report.get("metadata", {}).get("input", {}).get("media_assets", [])
            if isinstance(asset, dict)
        ],
        "evidence": [
            {"evidence_id": item.get("evidence_id"), "content": item.get("content"),
             "url": item.get("url"), "source_type": item.get("source_type")}
            for item in evidence
        ],
        "arguments": [
            {"argument_id": arg.get("argument_id"), "claim_id": arg.get("claim_id"),
             "stance": arg.get("stance"), "text": arg.get("text"),
             "score": arg.get("score"), "evidence_ids": arg.get("evidence_ids", [])}
            for arg in arguments
        ],
        "aqbaf_state": {"graphs": qbaf},
        "uncertainty": {"escalation": report.get("escalation", []),
                        "final_confidence": report.get("final_confidence")},
        "allowed_actions": ALLOWED_ACTIONS,
        # Gold is never exposed to reviewers.
    }


def export_reviewer_pack(
    cases_root: Path, output_dir: Path, max_cases: int, seed: int,
    stratify_by: tuple[str, ...] = ("escalated", "predicted_label"),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    case_dirs = [p for p in cases_root.iterdir() if p.is_dir() and p.name != "_media"]
    selected = select_reviewer_cases(case_dirs, max_cases, seed, stratify_by)
    packs = [build_reviewer_pack(case_dir) for case_dir in selected]
    write_json(output_dir / "reviewer_pack.json", {
        "schema": REVIEWER_PACK_SCHEMA,
        "selection": {"seed": seed, "stratify_by": list(stratify_by),
                      "n_selected": len(packs), "n_available": len(case_dirs)},
        "cases": packs,
    })
    _write_reviewer_csv(output_dir / "reviewer_pack.csv", packs)
    _write_reviewer_html(output_dir / "reviewer_pack.html", packs)
    write_json(output_dir / "review_template.json", {
        "case_id": "<case_id>", "reviewer_id": "<reviewer or pseudonym>",
        "reviewer_metadata": {"expertise": "", "source": "human"},
        "contestations": [
            {"contestation_id": "r1", "case_id": "<case_id>",
             "action": "accept|reject|edit|add", "target_argument_id": "<argument_id>",
             "reason": "", "timestamp_start": "", "timestamp_end": "",
             "confidence": None, "expected_revision_target": None}
        ],
    })
    return {"n_selected": len(packs), "output_dir": str(output_dir)}


def _write_reviewer_csv(path: Path, packs: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "claim", "n_evidence", "n_arguments", "final_confidence"])
        for pack in packs:
            writer.writerow([
                pack["case_id"], pack["claim"], len(pack["evidence"]),
                len(pack["arguments"]), pack["uncertainty"].get("final_confidence"),
            ])


def _write_reviewer_html(path: Path, packs: list[dict]) -> None:
    rows = "".join(
        f"<tr><td>{pack['case_id']}</td><td>{_escape(pack['claim'])}</td>"
        f"<td>{len(pack['arguments'])}</td></tr>"
        for pack in packs
    )
    path.write_text(
        "<html><body><h1>Reviewer pack</h1>"
        "<table border=1><tr><th>case_id</th><th>claim</th><th>#args</th></tr>"
        f"{rows}</table></body></html>",
        encoding="utf-8",
    )


def _escape(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ------------------------------------------------ Stage B: import + replay


def validate_review_import(path: Path, allow_oracle: bool = False) -> list[dict[str, Any]]:
    """Load and validate reviewer feedback: CTR episodes (``intervention``)
    or ``HumanReviewBatch`` payloads. Rejects oracle-sourced feedback unless
    explicitly loading the separate oracle diagnostic namespace."""
    raw = read_json(path)
    reviews = raw if isinstance(raw, list) else raw.get("reviews", [raw])
    validated: list[dict[str, Any]] = []
    for review in reviews:
        batch = as_review_batch(review)  # structural validation
        if is_ctr_episode(review):
            provenance = review.get("provenance") or {}
            source, reviewer_id = provenance.get("source"), provenance.get("reviewer_id")
        else:
            source = (review.get("reviewer_metadata") or {}).get("source")
            reviewer_id = review.get("reviewer_id")
        if not allow_oracle:
            markers = {str(source).lower(), str(reviewer_id).lower()}
            if markers & ORACLE_SOURCE_MARKERS:
                raise OracleContaminationError(
                    f"Review for case {batch.case_id} is oracle-sourced; "
                    "human-study tables cannot use oracle feedback."
                )
            if not is_ctr_episode(review) and not reviewer_id:
                raise ValueError(f"Human review for case {batch.case_id} missing 'reviewer_id'")
        validated.append(review)
    return validated


# Contestation configurations of Sec. 6.4 and the pipeline mode that runs each.
CONDITIONS = {
    "U": "global",     # unstructured feedback, global rerun
    "C": "causal",     # typed action routed to u*, rerun downstream for all subclaims
    "C+S": "scoped",   # routing plus recomputation of the affected scope only
}


def replay_contestation(
    case_trace: CaseTrace,
    review_batch: HumanReviewBatch,
    condition: str,
    output_dir: Path,
    llm_client=None,
) -> dict[str, Any]:
    """Replay one CTR episode under U, C or C+S.

    Every condition resumes from the same first-pass ``case_trace.json``, so
    the initial state, evidence pool and memory view are shared."""
    if condition not in CONDITIONS:
        raise KeyError(f"Unknown condition {condition!r}; expected one of {sorted(CONDITIONS)}")
    bundle = CaseBundle.model_validate(case_trace.input_bundle)
    bundle = bundle.model_copy(update={
        "run_config": bundle.run_config.model_copy(update={"allow_human_contestation": True}),
    })
    report = run_from_step(
        bundle, "claim_decomposition", previous_state=case_trace,
        human_review_batch=review_batch, llm_client=llm_client,
        contestation_mode=CONDITIONS[condition],
    )
    payload = report.model_dump(mode="json")
    write_json(output_dir / condition / "report.json", payload)
    return payload


def _episode_outcome(report: dict, gold_label: str) -> dict[str, Any]:
    from src.evaluation.label_normalizer import normalize_mv2026_label

    summary = report.get("contestation_summary") or {}
    metadata = report.get("metadata") or {}
    gold = normalize_mv2026_label(gold_label)
    before = normalize_mv2026_label(summary.get("original_final_status") or "unknown")
    after = normalize_mv2026_label(report.get("final_status") or "unknown")
    return {
        "initially_wrong": before != gold,
        "corrected": before != gold and after == gold,
        "induced_error": before == gold and after != gold,
        "changed": before != after,
        "revision_seconds": metadata.get("revision_seconds"),
        "recomputed_transitions": metadata.get("recomputed_transitions"),
        "global_transitions": metadata.get("global_transitions"),
    }


def _correction(rows: list[dict]) -> float | None:
    wrong = [row for row in rows if row["initially_wrong"]]
    return sum(row["corrected"] for row in wrong) / len(wrong) if wrong else None


def _induced_error(rows: list[dict]) -> float | None:
    correct = [row for row in rows if not row["initially_wrong"]]
    return sum(row["induced_error"] for row in correct) / len(correct) if correct else None


def _dcp(rows: list[dict]) -> float | None:
    changed = [row for row in rows if row["changed"]]
    return sum(row["corrected"] for row in changed) / len(changed) if changed else None


def compute_contestation_metrics(
    replays: dict[str, dict[str, dict]],
    gold_by_episode: dict[str, str],
    source_case_by_episode: dict[str, str] | None = None,
    resamples: int = 10_000,
    seed: int = 20260101,
) -> dict[str, Any]:
    """Decision and cost metrics of Table 8 for each condition.

    ``replays`` maps condition -> episode_id -> replayed report. Correction,
    Induced Error and DCP compare the decision before and after contestation
    with the adjudicated label. 95% intervals come from a cluster bootstrap
    over source cases. Recomputation Avoided is relative to U on the same
    episode (to the global transition count when U was not replayed).
    """
    source_case_by_episode = source_case_by_episode or {}
    global_reports = replays.get("U", {})
    metrics: dict[str, Any] = {"conditions": {}}
    for condition, reports in replays.items():
        episodes = sorted(set(reports) & set(gold_by_episode))
        if not episodes:
            metrics["conditions"][condition] = {"status": "N/A", "reason": "no episodes with gold labels"}
            continue
        rows = []
        for episode in episodes:
            row = _episode_outcome(reports[episode], gold_by_episode[episode])
            row["cluster"] = source_case_by_episode.get(episode, episode)
            reference = global_reports.get(episode)
            denominator = ((reference or {}).get("metadata") or {}).get("recomputed_transitions") \
                or row["global_transitions"]
            if row["recomputed_transitions"] is not None and denominator:
                row["recomputation_avoided"] = max(0.0, 1.0 - row["recomputed_transitions"] / denominator)
            rows.append(row)
        times = [row["revision_seconds"] for row in rows if row["revision_seconds"] is not None]
        avoided = [row["recomputation_avoided"] for row in rows if "recomputation_avoided" in row]
        result = {
            "n_episodes": len(rows),
            "n_source_cases": len({row["cluster"] for row in rows}),
            "n_initially_wrong": sum(row["initially_wrong"] for row in rows),
            "n_initially_correct": sum(not row["initially_wrong"] for row in rows),
            "n_decision_changes": sum(row["changed"] for row in rows),
            "revision_time_median_s": median(times) if times else None,
            "recomputation_avoided_median": median(avoided) if avoided else None,
        }
        for name, fn in (("correction", _correction), ("induced_error", _induced_error), ("dcp", _dcp)):
            result[name] = fn(rows)
            result[f"{name}_ci95"] = cluster_bootstrap_ci(
                rows, fn, cluster_key="cluster", resamples=resamples, seed=seed,
            )
        metrics["conditions"][condition] = result
    return metrics


def _read_optional(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
