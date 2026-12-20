from __future__ import annotations

import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from src.evaluation.label_normalizer import normalize_cosmos_label
from src.experiments.config import ExperimentConfig, canonical_json
from src.experiments.statistics import mean, stdev
from src.ingestion.cosmos_adapter import load_cosmos_rows
from src.utils.io import read_json, read_jsonl, resolve_project_path, write_json


RAW_COLUMNS = [
    "dataset", "split", "case_id", "family", "condition", "model", "seed",
    "effective_request_seed", "memory_policy", "prediction", "gold", "correct",
    "abstained", "evidence_url_precision", "evidence_url_recall", "evidence_url_f1",
    "evidence_hash", "memory_snapshot_hash", "subset_manifest_hash", "run_id",
]

SUMMARY_COLUMNS = [
    "condition", "model", "n_cases", "n_seeds",
    "accuracy_seed_0", "accuracy_seed_1", "accuracy_seed_2", "mean_accuracy",
    "sample_sd_accuracy_pp", "correct_count_seed_0", "correct_count_seed_1",
    "correct_count_seed_2", "correct_count_min", "correct_count_max",
    "url_f1_seed_0", "url_f1_seed_1", "url_f1_seed_2",
    "sample_sd_url_f1_points",
]

ABSTENTION_LABELS = {"abstain", "uncertain", "insufficient_evidence", "not_applicable"}


class StabilityValidationError(ValueError):
    pass


def payload_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _manifest_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in manifest.items() if key != "sha256"}


def validate_cosmos_manifest(path: str | Path, expected_n: int = 500) -> dict[str, Any]:
    target = resolve_project_path(path)
    if not target.exists():
        raise StabilityValidationError(f"COSMOS stability manifest missing: {target}")
    manifest = read_json(target)
    case_ids = [str(case_id) for case_id in manifest.get("case_ids", [])]
    if manifest.get("dataset") != "cosmos":
        raise StabilityValidationError("COSMOS stability manifest dataset must be 'cosmos'")
    if manifest.get("source_split") != "validation":
        raise StabilityValidationError("COSMOS stability manifest source_split must be 'validation'")
    if manifest.get("n") != expected_n or len(case_ids) != expected_n:
        raise StabilityValidationError(
            f"COSMOS stability manifest must contain exactly {expected_n} case IDs"
        )
    if len(set(case_ids)) != expected_n:
        raise StabilityValidationError(
            f"COSMOS stability manifest must contain {expected_n} unique case IDs"
        )
    observed_hash = payload_sha256(_manifest_payload(manifest))
    if manifest.get("sha256") != observed_hash:
        raise StabilityValidationError(
            f"COSMOS stability manifest sha256 mismatch: expected {observed_hash}"
        )
    return manifest


def validate_fixed_case_manifest(
    path: str | Path, *, expected_n: int, description: str,
) -> dict[str, Any]:
    target = resolve_project_path(path)
    if not target.exists():
        raise StabilityValidationError(f"{description} manifest missing: {target}")
    manifest = read_json(target)
    case_ids = [str(case_id) for case_id in manifest.get("case_ids", [])]
    if manifest.get("n") != expected_n or len(case_ids) != expected_n:
        raise StabilityValidationError(
            f"{description} manifest must contain exactly {expected_n} case IDs"
        )
    if len(set(case_ids)) != expected_n:
        raise StabilityValidationError(
            f"{description} manifest must contain {expected_n} unique case IDs"
        )
    expected_hash = payload_sha256(_manifest_payload(manifest))
    if manifest.get("sha256") != expected_hash:
        raise StabilityValidationError(f"{description} manifest sha256 mismatch")
    return manifest


def prepare_cosmos_stability_manifest(
    metadata_path: str | Path,
    output_path: str | Path,
    *,
    n: int = 500,
    selection_seed: int = 0,
    source_split: str = "validation",
) -> dict[str, Any]:
    """Select one deterministic, label-stratified subset and persist it once.

    Existing manifests are validated and reused. Missing/unknown labels fail;
    this function never derives or fabricates COSMOS labels.
    """
    output = resolve_project_path(output_path)
    if output.exists():
        return validate_cosmos_manifest(output, expected_n=n)
    if source_split != "validation":
        raise StabilityValidationError("The stability subset must use source_split='validation'")
    rows = load_cosmos_rows(resolve_project_path(metadata_path))
    by_label: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for row in rows:
        case_id = str(
            row.get("case_id") or row.get("id") or row.get("uid") or row.get("image_id") or ""
        )
        if not case_id:
            raise StabilityValidationError("COSMOS validation row is missing a case ID")
        if case_id in seen:
            raise StabilityValidationError(f"Duplicate COSMOS case ID in source data: {case_id}")
        seen.add(case_id)
        label = _explicit_cosmos_label(row)
        if label is None:
            raise StabilityValidationError(
                "COSMOS validation rows must contain explicit labels; build them with "
                "scripts/prepare_cosmos.py --split val --pairing-rule. "
                "The stability subset generator does not infer labels itself"
            )
        normalized = normalize_cosmos_label(label)
        if normalized == "uncertain":
            raise StabilityValidationError(f"Unsupported COSMOS label for case {case_id}: {label!r}")
        by_label[normalized].append(case_id)
    if len(seen) < n:
        raise StabilityValidationError(f"Need at least {n} labeled COSMOS cases; found {len(seen)}")

    allocation = _stratified_allocation({key: len(value) for key, value in by_label.items()}, n)
    rng = random.Random(selection_seed)
    selected: list[str] = []
    selected_labels: list[str] = []
    for label in sorted(by_label):
        members = sorted(by_label[label])
        chosen = rng.sample(members, allocation[label])
        selected.extend(chosen)
        selected_labels.extend([label] * len(chosen))
    selected.sort()
    class_counts = Counter(selected_labels)
    manifest: dict[str, Any] = {
        "dataset": "cosmos",
        "source_split": source_split,
        "n": n,
        "selection_method": "fixed_stratified",
        "selection_seed": selection_seed,
        "case_ids": selected,
        "class_counts": dict(sorted(class_counts.items())),
    }
    manifest["sha256"] = payload_sha256(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, manifest)
    return validate_cosmos_manifest(output, expected_n=n)


def prepare_memory_learning_manifest(
    metadata_path: str | Path,
    output_path: str | Path,
    *,
    n: int = 1200,
    selection_seed: int = 0,
) -> dict[str, Any]:
    """Select the fixed memory-learning partition from pairing-labelled train rows.

    The subset is class-balanced (n/2 per label) and, within each label,
    stratified by news source (domain of the first article URL). Existing
    manifests are validated and reused.
    """
    output = resolve_project_path(output_path)
    if output.exists():
        return validate_fixed_case_manifest(output, expected_n=n, description="Memory-learning")
    if n % 2:
        raise StabilityValidationError("A class-balanced memory-learning partition needs an even n")
    strata: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in load_cosmos_rows(resolve_project_path(metadata_path)):
        if row.get("split") != "train":
            raise StabilityValidationError("The memory-learning partition must come from the train split")
        label = _explicit_cosmos_label(row)
        if label is None:
            raise StabilityValidationError(
                "Train rows need pairing-rule labels; build them with "
                "scripts/prepare_cosmos.py --split train --pairing-rule"
            )
        urls = row.get("article_urls") or []
        source = urlparse(str(urls[0])).netloc.lower() if urls else "unknown"
        strata[normalize_cosmos_label(label)][source].append(str(row["case_id"]))
    if len(strata) != 2:
        raise StabilityValidationError(f"Expected two COSMOS labels in train rows; found {sorted(strata)}")
    rng = random.Random(selection_seed)
    selected: list[str] = []
    class_counts: dict[str, int] = {}
    for label in sorted(strata):
        by_source = strata[label]
        allocation = _stratified_allocation({key: len(ids) for key, ids in by_source.items()}, n // 2)
        for source in sorted(by_source):
            selected.extend(rng.sample(sorted(by_source[source]), allocation[source]))
        class_counts[label] = n // 2
    manifest: dict[str, Any] = {
        "dataset": "cosmos",
        "source_split": "train",
        "n": n,
        "selection_method": "class_balanced_source_stratified",
        "selection_seed": selection_seed,
        "case_ids": sorted(selected),
        "class_counts": class_counts,
    }
    manifest["sha256"] = payload_sha256(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, manifest)
    return validate_fixed_case_manifest(output, expected_n=n, description="Memory-learning")


def mv2026_phase_case_ids(phase: Any) -> list[str]:
    """Case IDs of an MV2026 phase: its case_manifest, else every case under raw_root."""
    from src.evaluation.mv2026_evaluator import _discover_case_dirs

    if getattr(phase, "case_manifest", None):
        case_ids = [str(case_id) for case_id in read_json(resolve_project_path(phase.case_manifest))["case_ids"]]
        if len(set(case_ids)) != len(case_ids):
            raise StabilityValidationError(f"Duplicate case IDs in {phase.case_manifest}")
        return case_ids
    root = resolve_project_path(phase.raw_root or "data/raw/mv2026")
    return [path.name for path in _discover_case_dirs(root)] if root.exists() else []


def _explicit_cosmos_label(row: dict[str, Any]) -> Any | None:
    for key in ("label", "gold", "target"):
        if row.get(key) not in (None, ""):
            return row[key]
    annotation = row.get("original_annotation")
    if isinstance(annotation, dict) and annotation.get("context_label") not in (None, ""):
        return annotation["context_label"]
    return None


def _stratified_allocation(counts: dict[str, int], n: int) -> dict[str, int]:
    total = sum(counts.values())
    exact = {key: n * count / total for key, count in counts.items()}
    allocation = {key: int(value) for key, value in exact.items()}
    remaining = n - sum(allocation.values())
    order = sorted(counts, key=lambda key: (-(exact[key] - allocation[key]), key))
    for key in order[:remaining]:
        allocation[key] += 1
    if any(allocation[key] > counts[key] for key in counts):
        raise StabilityValidationError("A COSMOS stratum is too small for the requested allocation")
    return allocation


def directory_sha256(path: str | Path) -> str:
    root = resolve_project_path(path)
    if not root.is_dir():
        raise StabilityValidationError(f"Directory missing: {root}")
    digest = hashlib.sha256()
    files = [
        item for item in sorted(root.rglob("*"))
        if item.is_file() and not item.name.endswith((".lock", ".tmp"))
    ]
    for item in files:
        digest.update(item.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def validate_evidence_snapshot(
    root: str | Path, required_case_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    target = resolve_project_path(root)
    manifest_path = target / "manifest.json"
    if not manifest_path.exists():
        raise StabilityValidationError(f"Frozen evidence manifest missing: {manifest_path}")
    manifest = read_json(manifest_path)
    if manifest.get("sha256") != payload_sha256(_manifest_payload(manifest)):
        raise StabilityValidationError(f"Frozen evidence manifest sha256 mismatch: {manifest_path}")
    manifest_ids = {str(value) for value in manifest.get("case_ids", [])}
    required = set(required_case_ids or [])
    missing = sorted(required - manifest_ids)
    if missing:
        raise StabilityValidationError(
            f"Frozen evidence snapshot is missing {len(missing)} required cases: {missing[:10]}"
        )
    for case_id in sorted(required or manifest_ids):
        case_dir = target / case_id
        for filename in ("raw_evidence.json", "all_evidence.json"):
            if not (case_dir / filename).exists():
                raise StabilityValidationError(
                    f"Frozen evidence input missing for {case_id}: {case_dir / filename}"
                )
        declared = (manifest.get("cases") or {}).get(case_id)
        if declared:
            observed = _case_evidence_hash(case_dir)
            if declared.get("sha256") != observed:
                raise StabilityValidationError(f"Frozen evidence hash mismatch for case {case_id}")
    return {"path": str(target), "case_ids": sorted(manifest_ids), "sha256": manifest["sha256"]}


def write_evidence_manifest(root: str | Path, case_ids: Iterable[str]) -> dict[str, Any]:
    """Seal already-prepared evidence files; performs no media/tool/retrieval work."""
    target = resolve_project_path(root)
    unique_ids = sorted({str(case_id) for case_id in case_ids})
    cases: dict[str, Any] = {}
    for case_id in unique_ids:
        case_dir = target / case_id
        for filename in ("raw_evidence.json", "all_evidence.json"):
            if not (case_dir / filename).exists():
                raise StabilityValidationError(
                    f"Cannot seal evidence snapshot; missing {case_dir / filename}"
                )
        cases[case_id] = {"sha256": _case_evidence_hash(case_dir)}
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "case_ids": unique_ids,
        "n": len(unique_ids),
        "cases": cases,
    }
    manifest["sha256"] = payload_sha256(manifest)
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / "manifest.json", manifest)
    return manifest


def _case_evidence_hash(case_dir: Path) -> str:
    payload = {
        name: read_json(case_dir / name)
        for name in ("raw_evidence.json", "all_evidence.json")
    }
    return payload_sha256(payload)


def assert_case_ids_equal_across_seeds(runs: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    by_seed = {
        str(run["seed"]): sorted(
            str(case_id)
            for case_id in run.get("evaluated_case_ids", run.get("case_ids", []))
        )
        for run in runs
    }
    populations = {tuple(case_ids) for case_ids in by_seed.values()}
    if len(populations) > 1:
        raise StabilityValidationError("Evaluated case IDs differ across request seeds")
    return by_seed


def aggregate_stability(experiment_root: str | Path, config: ExperimentConfig) -> dict[str, Any]:
    root = resolve_project_path(experiment_root)
    runs = _load_completed_runs(root)
    raw_rows = [row for run in runs for row in _raw_rows_for_run(run)]
    summary_rows, compact = summarize_stability_runs(runs)
    audit = _build_audit(runs, config)

    root.mkdir(parents=True, exist_ok=True)
    _write_csv(root / "stability_raw.csv", RAW_COLUMNS, raw_rows)
    _write_csv(
        root / "stability_summary.csv", stability_summary_columns(config.seeds), summary_rows,
    )
    payload = {
        "experiment_id": config.experiment_id,
        "seeds": list(config.seeds),
        "rows": summary_rows,
        **compact,
    }
    write_json(root / "stability_summary.json", payload)
    write_json(root / "stability_audit.json", audit)
    export_stability_table(root / "stability_summary.json", root / "stability_table.tex")
    return {
        "raw_rows": len(raw_rows), "summary_rows": len(summary_rows),
        "audit_ok": audit["ok"], **compact,
    }


def stability_summary_columns(seeds: Iterable[int]) -> list[str]:
    seed_values = list(seeds)
    return [
        "condition", "model", "n_cases", "n_seeds",
        *(f"accuracy_seed_{seed}" for seed in seed_values),
        "mean_accuracy", "sample_sd_accuracy_pp",
        *(f"correct_count_seed_{seed}" for seed in seed_values),
        "correct_count_min", "correct_count_max",
        *(f"url_f1_seed_{seed}" for seed in seed_values),
        "sample_sd_url_f1_points",
    ]


def _load_completed_runs(root: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for status_path in sorted((root / "runs").rglob("status.json")) if (root / "runs").exists() else []:
        status = read_json(status_path)
        if status.get("status") != "COMPLETED":
            continue
        unit_dir = status_path.parent
        result = read_json(unit_dir / "run_result.json")
        manifest = read_json(unit_dir / "manifest.json")
        runs.append({**status, **result, "manifest": manifest, "unit_dir": str(unit_dir)})
    return runs


def _raw_rows_for_run(run: dict[str, Any]) -> list[dict[str, Any]]:
    unit_dir = Path(run["unit_dir"])
    predictions = {row["case_id"]: row for row in read_jsonl(unit_dir / "predictions.jsonl")}
    gold = {row["case_id"]: row for row in read_jsonl(unit_dir / "gold.jsonl")}
    metrics = {row["case_id"]: row for row in read_jsonl(unit_dir / "per_case_metrics.jsonl")}
    case_ids = sorted(set(predictions) | set(gold) | set(metrics))
    rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        prediction = predictions.get(case_id, {})
        gold_row = gold.get(case_id, {})
        metric = metrics.get(case_id, {})
        predicted_label = prediction.get("final_label")
        rows.append({
            "dataset": run.get("dataset"), "split": run.get("split"), "case_id": case_id,
            "family": run.get("family"), "condition": run.get("condition"),
            "model": run.get("model"), "seed": run.get("seed"),
            "effective_request_seed": run.get("effective_request_seed"),
            "memory_policy": run.get("memory_policy"), "prediction": predicted_label,
            "gold": gold_row.get("gold_final_label") or gold_row.get("gold_status_text"),
            "correct": metric.get("final_label_correct"),
            "abstained": predicted_label in ABSTENTION_LABELS,
            "evidence_url_precision": metric.get("evidence_url_precision"),
            "evidence_url_recall": metric.get("evidence_url_recall"),
            "evidence_url_f1": metric.get("evidence_url_f1"),
            "evidence_hash": run.get("evidence_hash"),
            "memory_snapshot_hash": run.get("memory_snapshot_hash_before"),
            "subset_manifest_hash": run.get("subset_manifest_hash"),
            "run_id": run.get("run_id"),
        })
    return rows


def summarize_stability_runs(runs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[(run.get("family"), run.get("condition"), run.get("model"))].append(run)
    rows: list[dict[str, Any]] = []
    mv_sds: list[float] = []
    for (family, condition, model), group in sorted(groups.items(), key=lambda item: str(item[0])):
        assert_case_ids_equal_across_seeds(group)
        by_seed = {int(run["seed"]): run for run in group}
        row: dict[str, Any] = {
            "family": family, "condition": condition, "model": model,
            "n_cases": len(group[0].get("evaluated_case_ids", [])), "n_seeds": len(by_seed),
        }
        if family in {"backbones", "memory"}:
            values = {seed: float(run["aggregate_metrics"]["accuracy"]) for seed, run in by_seed.items()}
            for seed, value in values.items():
                row[f"accuracy_seed_{seed}"] = value
            row["mean_accuracy"] = mean(list(values.values()))
            row["sample_sd_accuracy_pp"] = 100.0 * (stdev(list(values.values())) or 0.0)
        if family == "mv2026":
            correct_counts = {
                seed: int(run["aggregate_metrics"].get("correct_count", 0))
                for seed, run in by_seed.items()
            }
            macro_f1 = {
                seed: float(run["aggregate_metrics"]["evidence_url_f1_macro"])
                for seed, run in by_seed.items()
            }
            for seed, value in correct_counts.items():
                row[f"correct_count_seed_{seed}"] = value
            for seed, value in macro_f1.items():
                row[f"url_f1_seed_{seed}"] = value
            row["correct_count_min"] = min(correct_counts.values())
            row["correct_count_max"] = max(correct_counts.values())
            row["sample_sd_url_f1_points"] = 100.0 * (stdev(list(macro_f1.values())) or 0.0)
            mv_sds.append(row["sample_sd_url_f1_points"])
        rows.append(row)
    compact = {
        "minimum_backbone_url_f1_sd": min(mv_sds) if mv_sds else None,
        "maximum_backbone_url_f1_sd": max(mv_sds) if mv_sds else None,
    }
    return rows, compact


def _build_audit(runs: list[dict[str, Any]], config: ExperimentConfig) -> dict[str, Any]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    errors: list[str] = []
    if config.stability:
        expected_groups: set[tuple[str, str, str]] = set()
        if "backbones" in config.stability.families:
            expected_groups.update(
                ("backbones", "backbone_stability", model)
                for model in config.stability.backbones
            )
        if "memory" in config.stability.families:
            expected_groups.update(
                ("memory", policy.name, config.stability.memory_model)
                for policy in config.stability.memory_policies
            )
        if "mv2026" in config.stability.families:
            expected_groups.update(
                ("mv2026", "mv2026_stability", model)
                for model in config.stability.backbones
            )
    else:
        expected_groups = set()
    for run in runs:
        groups[(run.get("family"), run.get("condition"), run.get("model"))].append(run)
        if run.get("requested_seed") != run.get("effective_request_seed"):
            errors.append(f"Seed mismatch in run {run.get('run_id')}")
        before, after = run.get("memory_snapshot_hash_before"), run.get("memory_snapshot_hash_after")
        if before is not None and before != after:
            errors.append(f"Frozen memory changed in run {run.get('run_id')}")
        expected = None
        if config.stability:
            expected = (
                config.stability.expected_cosmos_cases
                if run.get("dataset") == "cosmos"
                else config.stability.expected_mv2026_cases
            )
        if expected is not None and len(run.get("evaluated_case_ids", [])) != expected:
            errors.append(
                f"Run {run.get('run_id')} evaluated {len(run.get('evaluated_case_ids', []))} "
                f"cases; expected {expected}"
            )
    missing_groups = sorted(expected_groups - set(groups), key=str)
    if missing_groups:
        errors.append(f"Missing completed stability groups: {missing_groups}")
    group_checks = {}
    for key, group in groups.items():
        observed_seeds = {int(run["seed"]) for run in group}
        if observed_seeds != set(config.seeds):
            errors.append(
                f"{key}: completed seeds {sorted(observed_seeds)} do not match "
                f"requested seeds {sorted(config.seeds)}"
            )
        try:
            case_ids = assert_case_ids_equal_across_seeds(group)
        except StabilityValidationError as exc:
            errors.append(f"{key}: {exc}")
            case_ids = {}
        evidence_hashes = sorted(
            {run.get("evidence_hash") for run in group}, key=lambda value: str(value)
        )
        snapshot_hashes = sorted(
            {run.get("memory_snapshot_hash_before") for run in group}, key=lambda value: str(value)
        )
        if len(evidence_hashes) > 1:
            errors.append(f"{key}: frozen evidence hashes differ across seeds")
        if key[0] == "memory" and key[1] != "memory_off" and len(snapshot_hashes) > 1:
            errors.append(f"{key}: memory snapshot hashes differ across seeds")
        group_checks["/".join(str(value) for value in key)] = {
            "case_ids_by_seed": case_ids,
            "evidence_hashes": evidence_hashes,
            "memory_snapshot_hashes": snapshot_hashes,
        }
    cosmos_populations = {
        tuple(sorted(run.get("evaluated_case_ids", [])))
        for run in runs if run.get("dataset") == "cosmos"
    }
    if len(cosmos_populations) > 1:
        errors.append("COSMOS case IDs differ between stability families/backbones")
    global_evidence_hashes = {run.get("evidence_hash") for run in runs}
    if len(global_evidence_hashes) > 1:
        errors.append("Frozen evidence manifest hash differs between stability runs")
    return {
        "experiment_id": config.experiment_id,
        "n_completed_runs": len(runs),
        "requested_seeds": list(config.seeds),
        "groups": group_checks,
        "errors": errors,
        "ok": not errors,
    }


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_stability_table(summary_path: str | Path, output_path: str | Path) -> Path:
    summary = read_json(resolve_project_path(summary_path))
    rows = summary.get("rows", [])
    backbone_rows = {row["model"]: row for row in rows if row.get("family") == "backbones"}
    memory_rows = {row["condition"]: row for row in rows if row.get("family") == "memory"}
    mv_rows = {row["model"]: row for row in rows if row.get("family") == "mv2026"}
    display = {
        "nemotron3_30b": "Nemotron3", "gemma4_31b": "Gemma4",
        "internvl3_5_38b": "InternVL3.5", "qwen3_6_35b": "Qwen3.6",
    }
    model_order = ["nemotron3_30b", "gemma4_31b", "internvl3_5_38b", "qwen3_6_35b"]
    backbone_text = "; ".join(
        f"{display.get(model, model)} {_fmt(backbone_rows[model].get('sample_sd_accuracy_pp'))}"
        for model in model_order if model in backbone_rows
    ) or "not computed"
    memory_labels = {
        "memory_off": "$\\varnothing$", "episodic_only": "episodic",
        "episodic_plus_mu": "$+\\mathsf{MU}$", "episodic_plus_mu_vc": "$+\\mathsf{VC}$",
        "episodic_plus_mu_vc_cr": "$+\\mathsf{CR}$",
    }
    memory_text = "; ".join(
        f"{memory_labels.get(condition, condition)} {_fmt(memory_rows[condition].get('sample_sd_accuracy_pp'))}"
        for condition in memory_labels if condition in memory_rows
    ) or "not computed"
    correct_text = ", ".join(
        f"{display.get(model, model)} {mv_rows[model].get('correct_count_min')}--"
        f"{mv_rows[model].get('correct_count_max')}"
        for model in model_order if model in mv_rows
    ) or "not computed"
    lo = summary.get("minimum_backbone_url_f1_sd")
    hi = summary.get("maximum_backbone_url_f1_sd")
    sd_range = f"{_fmt(lo)}--{_fmt(hi)}" if lo is not None and hi is not None else "not computed"
    latex = (
        "\\begin{tabularx}{\\textwidth}{p{2.3cm}X}\n"
        "\\toprule\n"
        "\\textbf{Family} & \\textbf{Observed seed variation} \\\\\n"
        "\\midrule\n"
        f"Backbones & {backbone_text} pp \\\\\n"
        f"Memory & {memory_text} pp \\\\\n"
        f"MV2026 & correct-count ranges: {correct_text}; Evidence-URL F1 SD {sd_range} points \\\\\n"
        "\\bottomrule\n"
        "\\end{tabularx}\n"
    )
    target = resolve_project_path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(latex, encoding="utf-8")
    return target


def _fmt(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):.2f}"
