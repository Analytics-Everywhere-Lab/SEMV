from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from src.config.runtime import PipelineRuntimeConfig, load_runtime_config
from src.evaluation.cosmos_evaluator import evaluate_cosmos
from src.evaluation.mv2026_evaluator import evaluate_mv2026
from src.experiments.stability import payload_sha256, validate_fixed_case_manifest
from src.memory.memory_config import MemoryConfig, _deep_merge
from src.memory.memory_service import MemoryService
from src.utils.io import project_root, read_yaml, write_json
from src.utils.llm_client import build_memory_builder_client


logger = logging.getLogger("run_case")

MEMORY_BUILDING_PROTOCOLS = {"train_memory_freeze_test"}


def run_protocol(
    config_path: str | Path = "configs/protocols/cosmos_memory.yaml",
    protocol: str | None = None,
    output_dir: str | Path | None = None,
    llm_client=None,
    resume: bool | None = None,
    memory_builder_client=None,
    memory_policy: str | None = None,
) -> dict:
    """Run one evaluation protocol.

    ``static`` evaluates a frozen snapshot. ``train_memory_freeze_test`` runs
    the memory-learning pass and consolidation with the memory builder
    (``builder`` in the memory config, GLM-4.6V-Flash by default), freezes the
    snapshot, and evaluates it with ``llm_client``. ``memory_policy`` names one
    lifecycle policy of the memory ablation (``memory_policies`` in the
    protocol config) used while the snapshot is built.
    """
    config = read_yaml(config_path)
    evaluation = config.get("evaluation", {})
    datasets = evaluation.get("datasets", {})
    protocol_cfg = dict(evaluation.get("protocol", {}))
    protocol_cfg["_evaluation_run_id"] = evaluation.get("run_id")
    if memory_policy is not None:
        protocol_cfg["memory_policy"] = memory_policy
    selected = protocol or protocol_cfg.get("name", "static")
    out = _resolve(output_dir or "data/outputs/evaluation/joint_mv_cosmos")
    out.mkdir(parents=True, exist_ok=True)
    resume_run = protocol_cfg.get("resume", False) if resume is None else resume
    _ensure_clean_memory_dir(out / "memory", resume=bool(resume_run))
    gold_stage = protocol_cfg.get("gold_reading_stage")
    if gold_stage not in {None, "post_prediction", "after_prediction_only"}:
        raise ValueError("gold_reading_stage must be post_prediction when configured.")
    if protocol_cfg.get("allow_memory_update_test", False):
        raise ValueError("allow_memory_update_test=true is forbidden for validation/test phases.")

    memory_config_path = evaluation.get("memory_config", "configs/memory.yaml")
    runtime = load_runtime_config(evaluation.get("pipeline_config", "configs/default.yaml"))

    builder = None
    if selected in MEMORY_BUILDING_PROTOCOLS:
        builder = _memory_builder(memory_builder_client, memory_config_path, llm_client)

    if selected == "static":
        results = _run_static(datasets, protocol_cfg, out, llm_client, memory_config_path, runtime)
    elif selected == "train_memory_freeze_test":
        results = _run_train_memory_freeze_test(
            datasets, protocol_cfg, out, llm_client, memory_config_path, runtime,
            builder_client=builder,
        )
    else:
        raise ValueError(f"Unsupported protocol: {selected}")

    if selected in MEMORY_BUILDING_PROTOCOLS:
        results["memory_builder"] = _llm_reproducibility(builder)["model_configuration"]
    write_json(out / "protocol_results.json", results)
    return results


# ------------------------------------------------------------------ protocols


def _run_static(
    datasets, protocol_cfg, out: Path, llm_client, memory_config_path,
    runtime: PipelineRuntimeConfig,
) -> dict:
    """Evaluate against an explicit, verified, read-only memory snapshot."""
    allow_retrieval = bool(protocol_cfg.get("allow_memory_retrieval", True))
    source = _open_frozen_source(
        protocol_cfg, memory_config_path, llm_client,
        usage_log_path=out / "memory_usage_events.jsonl",
        required=allow_retrieval,
    )
    service = source["service"] if source else None
    run_runtime = runtime.model_copy(update={
        "features": runtime.features.model_copy(update={"use_memory": allow_retrieval})
    })
    results = {
        "protocol": "static", "runs": {},
        "resolved_configuration": run_runtime.model_dump(mode="json"),
    }
    if source:
        results["frozen_memory"] = {key: value for key, value in source.items() if key != "service"}
    _evaluate_datasets(
        datasets, out, llm_client, memory_service=service,
        allow_memory_retrieval=allow_retrieval, update_memory=False, results=results,
        runtime_config=run_runtime, condition="memory_on" if allow_retrieval else "memory_off",
    )
    if source:
        post_hash = service.state_hash(include_short_term=True)
        post_manifest_hash = _sha256_file(source["manifest_path"])
        results["frozen_memory"]["post_run_hash"] = post_hash
        results["frozen_memory"]["post_manifest_hash"] = post_manifest_hash
        results["frozen_memory"]["unchanged"] = (
            post_hash == source["pre_run_hash"]
            and post_manifest_hash == source["manifest_hash"]
        )
        if not results["frozen_memory"]["unchanged"]:
            raise RuntimeError("Frozen memory snapshot changed during static evaluation")
    return results


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _open_frozen_source(
    protocol_cfg: dict, memory_config_path, llm_client, usage_log_path: Path,
    required: bool,
) -> dict | None:
    configured = (protocol_cfg.get("frozen_memory_snapshot")
                  or protocol_cfg.get("memory_source_dir"))
    if not configured:
        if required:
            raise ValueError(
                "Memory retrieval is enabled but evaluation.protocol.frozen_memory_snapshot "
                "(or memory_source_dir) is not configured."
            )
        return None
    source = _resolve(configured)
    if not source.is_dir():
        raise FileNotFoundError(f"Frozen memory snapshot directory not found: {source}")
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Frozen memory snapshot has no manifest.json: {source}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid frozen memory manifest {manifest_path}: {exc}") from exc
    expected = manifest.get("state_hash") or manifest.get("full_state_hash")
    if not isinstance(expected, str) or not expected:
        raise ValueError(f"Frozen memory manifest has no valid state_hash: {manifest_path}")
    service = MemoryService.from_config_path(
        memory_config_path, memory_dir=source, llm_client=llm_client, frozen=True,
        usage_log_path=usage_log_path,
    )
    actual = service.state_hash(include_short_term=True)
    if actual != expected:
        raise ValueError(
            f"Frozen memory snapshot state hash mismatch: manifest={expected}, actual={actual}"
        )
    active_count = len(service.store.load_long_term(statuses=["active"]))
    if required and active_count == 0 and not protocol_cfg.get("allow_empty_memory", False):
        raise ValueError(
            "Frozen memory snapshot contains no active long-term memory; set "
            "allow_empty_memory=true only for an intentional empty-memory evaluation."
        )
    return {
        "service": service, "source_path": str(source),
        "manifest_path": manifest_path, "manifest_hash": _sha256_file(manifest_path),
        "manifest_state_hash": expected, "pre_run_hash": actual,
        "active_memory_count": active_count,
    }


def _run_train_memory_freeze_test(
    datasets, protocol_cfg, out: Path, llm_client, memory_config_path, runtime,
    builder_client=None,
) -> dict:
    """1) empty run-specific memory dir, 2) deterministic training pass over
    the memory-learning cases with retrieval and updates, 3) consolidate every N
    cases, 4) final consolidation, 5) frozen snapshot with manifest and state
    hash, 6) frozen validation/test, 7) assert the state hash is unchanged.

    Steps 2-4 run on ``builder_client`` (the memory builder); step 6 runs on
    ``llm_client`` (the evaluation backbone). Memory starts empty, so every
    record comes from the training cases."""
    memory_dir = out / "memory"
    train_service = MemoryService.from_config_path(
        memory_config_path,
        memory_dir=memory_dir,
        llm_client=builder_client,
    )
    _apply_schedule_override(train_service, protocol_cfg)
    policy = _apply_memory_policy(train_service, protocol_cfg)

    results: dict = {"protocol": "train_memory_freeze_test", "runs": {}, "memory_dir": str(memory_dir),
                     "resolved_configuration": runtime.model_dump(mode="json")}

    train_cfg = _train_phase_config(datasets, protocol_cfg)
    results["runs"]["train_{}_{}".format(train_cfg["dataset"], train_cfg.get("split") or "default")] = _evaluate_phase(
        train_cfg,
        out / "train",
        builder_client,
        memory_service=train_service,
        update_memory=protocol_cfg.get("allow_memory_update_train", True),
        runtime_config=runtime, condition="training",
    )

    if train_service.config.lifecycle.verified_consolidation:
        final = train_service.consolidate()
        results["final_consolidation"] = {
            "promoted": final.promoted,
            "merged": final.merged,
            "conflicted": final.conflicted,
            "under_review": final.under_review,
        }

    train_cfg_manifest = _phase_manifest(train_cfg)
    stability_meta = {
        "policy": policy["name"] if policy else None,
        "lifecycle": train_service.config.lifecycle.model_dump(mode="json"),
        "learning_manifest_hash": train_cfg_manifest["sha256"] if train_cfg_manifest else None,
        "n_learning_cases": train_cfg_manifest["n"] if train_cfg_manifest else None,
    }
    snapshot_path = train_service.snapshot(
        (policy or {}).get("name", "frozen"), metadata=stability_meta,
    )
    frozen_hash = train_service.state_hash()
    results["memory_policy"] = stability_meta
    results["snapshot_path"] = str(snapshot_path)
    results["state_hash"] = frozen_hash

    frozen_service = MemoryService.from_config_path(
        memory_config_path,
        memory_dir=snapshot_path,
        llm_client=llm_client,
        frozen=True,
        usage_log_path=out / "eval" / "memory_usage_events.jsonl",
    )

    paired_enabled = bool(
        protocol_cfg.get("run_paired_memory_off_baseline", False)
    )
    evaluation_run_id = (
        protocol_cfg.get("_evaluation_run_id") or "semv_evaluation"
    )
    decoding = _llm_reproducibility(llm_client)
    if paired_enabled and decoding["deterministic_decoding"] is False:
        logger.warning(
            "Paired memory evaluation uses stochastic decoding; transfer "
            "estimates may include decoding variance and are not strictly causal."
        )
    results["evaluation_run_id"] = evaluation_run_id
    results["paired_evaluation"] = {
        "enabled": paired_enabled,
        "snapshot_hash_before": frozen_hash,
        "deterministic_decoding": decoding["deterministic_decoding"],
        "model_configuration": decoding["model_configuration"],
        "phases": {},
    }

    paired_baselines = {}
    memory_off_runtime = runtime.model_copy(update={
        "features": runtime.features.model_copy(update={"use_memory": False})
    })
    for phase in _eval_phase_configs(datasets, protocol_cfg):
        phase_key = phase.get("name") or f"{phase['dataset']}_{phase.get('split') or 'default'}"
        phase_out = out / "eval" / phase_key
        baseline_case_metrics = None
        baseline_run_id = f"{evaluation_run_id}:{phase_key}:memory_off"
        memory_on_run_id = f"{evaluation_run_id}:{phase_key}:memory_on"
        if paired_enabled:
            baseline_phase = {**phase, "allow_memory_retrieval": False}
            baseline_result = _evaluate_phase(
                baseline_phase,
                out / "eval_memory_off" / phase_key,
                llm_client,
                memory_service=frozen_service,
                update_memory=False,
                include_case_metrics=True,
                runtime_config=memory_off_runtime, condition="memory_off",
            )
            baseline_case_metrics = baseline_result.pop("_case_metrics", None)
            baseline_result["evaluation_run_id"] = baseline_run_id
            baseline_result["deterministic_decoding"] = decoding[
                "deterministic_decoding"
            ]
            paired_baselines[phase_key] = baseline_result

        memory_on_result = _evaluate_phase(
            phase,
            phase_out,
            llm_client,
            memory_service=frozen_service,
            update_memory=False,
            paired_baseline_case_metrics=baseline_case_metrics,
            runtime_config=runtime, condition="memory_on",
        )
        memory_on_result["evaluation_run_id"] = memory_on_run_id
        memory_on_result["deterministic_decoding"] = decoding[
            "deterministic_decoding"
        ]
        results["runs"][f"eval_{phase_key}"] = memory_on_result
        if paired_enabled:
            results["paired_evaluation"]["phases"][phase_key] = {
                "memory_on_run_id": memory_on_run_id,
                "memory_off_run_id": baseline_run_id,
                "case_ids": memory_on_result.get("paired_case_ids", []),
                "paired_case_count": memory_on_result.get(
                    "paired_case_count", 0
                ),
            }
    if paired_baselines:
        results["paired_memory_off_baselines"] = paired_baselines




    post_hash = frozen_service.state_hash()
    results["state_hash_after_eval"] = post_hash
    results["paired_evaluation"]["snapshot_hash_after"] = post_hash
    results["paired_evaluation"]["snapshot_unchanged"] = post_hash == frozen_hash
    if post_hash != frozen_hash:
        raise RuntimeError(
            "Frozen memory snapshot changed during validation/test: "
            f"{frozen_hash} -> {post_hash}"
        )
    results["memory_state_unchanged"] = True
    return results


# ------------------------------------------------------------------- helpers


def _memory_builder(memory_builder_client, memory_config_path, llm_client):
    """Explicit builder client, else the configured builder model, else the
    evaluation client when the memory config disables a separate builder."""
    if memory_builder_client is not None:
        return memory_builder_client
    builder = build_memory_builder_client(memory_config_path)
    if builder is None:
        logger.warning("memory.builder.enabled is false; memory is built with the evaluation model.")
        return llm_client
    logger.info("Memory builder model: %s", getattr(builder, "model", None))
    return builder


def _apply_memory_policy(service: MemoryService, protocol_cfg: dict) -> dict | None:
    """Set the lifecycle switches of one memory-ablation policy (Table 7 rows)."""
    name = protocol_cfg.get("memory_policy")
    if not name:
        return None
    policies = {row["name"]: row for row in protocol_cfg.get("memory_policies") or []}
    if name not in policies:
        raise ValueError(f"Unknown memory policy {name!r}; configured: {sorted(policies)}")
    policy = policies[name]
    if not policy.get("enabled", True):
        raise ValueError(f"Memory policy {name!r} disables memory; evaluate it with memory off instead")
    lifecycle = {
        key: policy[key]
        for key in ("enabled", "episodic", "update", "verified_consolidation", "conflict_retention")
        if key in policy
    }
    if "allowed_memory_types" in policy:
        lifecycle["allowed_memory_types"] = list(policy["allowed_memory_types"])
    elif policy.get("episodic") and not policy.get("update", True):
        lifecycle["allowed_memory_types"] = ["episodic"]
    config = service.config.model_copy(
        update={"lifecycle": service.config.lifecycle.model_copy(update=lifecycle)}
    )
    overrides = policy.get("memory_overrides") or {}
    if overrides:
        # Memory-policy sensitivity (Fig. S1): e.g. the verification threshold
        # theta_v or the promotion thresholds, deep-merged into configs/memory.yaml.
        config = MemoryConfig.model_validate(_deep_merge(config.model_dump(), overrides))
    service.config = config
    service.consolidator.config = service.config
    service.store.config = service.config
    service.retriever.config = service.config
    return {"name": name, **lifecycle, **({"memory_overrides": overrides} if overrides else {})}


def _phase_manifest(phase: dict, key: str = "case_manifest") -> dict | None:
    """Case-ID manifest of a phase, e.g. the 1,200-case COSMOS memory-learning
    partition or the 10 held-out MV2026 cases. A manifest is JSON with
    ``case_ids``; ``n`` and ``sha256`` are checked when present."""
    path = phase.get(key)
    if not path:
        return None
    resolved = _resolve(path)
    manifest = json.loads(resolved.read_text(encoding="utf-8"))
    if "sha256" in manifest:
        return validate_fixed_case_manifest(
            resolved, expected_n=int(manifest.get("n", 0)), description=f"{phase.get('dataset')} case",
        )
    case_ids = [str(case_id) for case_id in manifest.get("case_ids", [])]
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError(f"Case manifest {resolved} needs unique, non-empty case_ids")
    payload = {"case_ids": case_ids, "n": len(case_ids)}
    return {**payload, "sha256": payload_sha256(payload)}


def _excluded_case_ids(phase: dict) -> set[str]:
    """Union of the ``exclude_case_manifest`` lists (one path or several),
    e.g. the MV2026 held-out cases kept out of memory learning."""
    paths = phase.get("exclude_case_manifest") or []
    excluded: set[str] = set()
    for path in [paths] if isinstance(paths, str) else paths:
        excluded.update(_phase_manifest({"case_manifest": path})["case_ids"])
    return excluded


def _apply_schedule_override(service: MemoryService, protocol_cfg: dict) -> None:
    every_n = protocol_cfg.get("consolidate_every_n_cases")
    if every_n:
        service.config = service.config.model_copy(
            update={
                "consolidation": service.config.consolidation.model_copy(
                    update={"every_n_cases": int(every_n)}
                )
            }
        )
        service.consolidator.config = service.config
        service.store.config = service.config


def _train_phase_config(datasets: dict, protocol_cfg: dict) -> dict:
    phase = dict(protocol_cfg.get("train") or {})
    phase.setdefault("dataset", "mv2026")
    dataset_cfg = datasets.get(phase["dataset"], {})
    phase.setdefault("split", dataset_cfg.get("train_split", "train"))
    phase.setdefault("raw_root", dataset_cfg.get("raw_root", f"data/raw/{phase['dataset']}"))
    phase.setdefault("metadata", dataset_cfg.get("train_metadata", dataset_cfg.get("metadata")))
    phase.setdefault("image_root", dataset_cfg.get("image_root"))
    phase.setdefault("allow_memory_retrieval", protocol_cfg.get("allow_memory_retrieval", True))
    return phase


def _eval_phase_configs(datasets: dict, protocol_cfg: dict) -> list[dict]:
    phases = protocol_cfg.get("eval")
    if phases:
        resolved = []
        for phase in phases:
            if not phase.get("enabled", True):
                continue
            phase = dict(phase)
            dataset_cfg = datasets.get(phase.get("dataset", ""), {})
            phase.setdefault("raw_root", dataset_cfg.get("raw_root"))
            phase.setdefault("split", dataset_cfg.get("split"))
            phase.setdefault("metadata", dataset_cfg.get("metadata"))
            phase.setdefault("image_root", dataset_cfg.get("image_root"))
            phase.setdefault("allow_memory_retrieval", protocol_cfg.get("allow_memory_retrieval", True))
            resolved.append(phase)
        return resolved
    resolved = []
    for name, dataset_cfg in datasets.items():
        if not dataset_cfg.get("enabled", True):
            continue
        resolved.append(
            {
                "dataset": name,
                "split": dataset_cfg.get("split"),
                "raw_root": dataset_cfg.get("raw_root"),
                "metadata": dataset_cfg.get("metadata"),
                "image_root": dataset_cfg.get("image_root"),
                "allow_memory_retrieval": protocol_cfg.get("allow_memory_retrieval", True),
            }
        )
    return resolved


def _evaluate_phase(
    phase: dict,
    output_dir: Path,
    llm_client,
    memory_service: MemoryService | None,
    update_memory: bool,
    paired_baseline_case_metrics: list[dict] | None = None,
    include_case_metrics: bool = False,
    runtime_config: PipelineRuntimeConfig | None = None,
    condition: str | None = None,
) -> dict:
    allow_memory_retrieval = phase.get("allow_memory_retrieval", True)
    dataset = phase.get("dataset")
    if dataset == "mv2026":
        manifest = _phase_manifest(phase)
        return evaluate_mv2026(
            case_ids=set(manifest["case_ids"]) if manifest else None,
            exclude_case_ids=_excluded_case_ids(phase) or None,
            frozen_evidence_dir=_resolve(phase["frozen_evidence_dir"]) if phase.get("frozen_evidence_dir") else None,
            raw_root=phase.get("raw_root") or "data/raw/mv2026",
            output_dir=output_dir,
            protocol="train" if update_memory else "frozen_eval",
            split=phase.get("split"),
            llm_client=llm_client,
            limit=phase.get("limit"),
            memory_service=memory_service,
            update_memory=update_memory,
            allow_memory_retrieval=allow_memory_retrieval,
            paired_baseline_case_metrics=paired_baseline_case_metrics,
            include_case_metrics=include_case_metrics,
            runtime_config=runtime_config,
            artifact_root=output_dir / "cases",
        )
    if dataset == "cosmos":
        manifest = _phase_manifest(phase)
        return evaluate_cosmos(
            cosmos_metadata=phase.get("metadata") or "data/raw/cosmos/test.jsonl",
            image_root=phase.get("image_root") or "data/raw/cosmos",
            output_dir=output_dir,
            mode=phase.get("mode", "retrieval"),
            case_ids=set(manifest["case_ids"]) if manifest else None,
            frozen_evidence_dir=_resolve(phase["frozen_evidence_dir"]) if phase.get("frozen_evidence_dir") else None,
            split=phase.get("split"),
            llm_client=llm_client,
            memory_service=memory_service,
            update_memory=update_memory,
            allow_memory_retrieval=allow_memory_retrieval,
            limit=phase.get("limit"),
            paired_baseline_case_metrics=paired_baseline_case_metrics,
            include_case_metrics=include_case_metrics,
            runtime_config=runtime_config,
            artifact_root=output_dir / "cases",
        )
    raise ValueError(f"Unknown dataset in protocol phase: {dataset!r}")


def _evaluate_datasets(
    datasets: dict,
    out: Path,
    llm_client,
    memory_service: MemoryService | None,
    update_memory: bool,
    results: dict,
    allow_memory_retrieval: bool = True,
    runtime_config: PipelineRuntimeConfig | None = None,
    condition: str = "memory_on",
) -> None:
    mv_cfg = datasets.get("mv2026", {})
    cosmos_cfg = datasets.get("cosmos", {})
    if mv_cfg and mv_cfg.get("enabled", True):
        results["runs"]["mv2026_{}".format(mv_cfg.get("split", "validation"))] = evaluate_mv2026(
            raw_root=mv_cfg.get("raw_root", "data/raw/mv2026"),
            output_dir=out / "mv2026",
            protocol="static",
            split=mv_cfg.get("split", "validation"),
            llm_client=llm_client,
            memory_service=memory_service,
            update_memory=update_memory,
            allow_memory_retrieval=allow_memory_retrieval,
            runtime_config=runtime_config,
            artifact_root=out / "mv2026" / condition / "cases",
        )
    if cosmos_cfg and cosmos_cfg.get("enabled", True):
        results["runs"]["cosmos_{}".format(cosmos_cfg.get("split", "test"))] = evaluate_cosmos(
            cosmos_metadata=cosmos_cfg.get("metadata", "data/raw/cosmos/test.jsonl"),
            image_root=cosmos_cfg.get("image_root", "data/raw/cosmos"),
            output_dir=out / "cosmos",
            mode=cosmos_cfg.get("mode", "retrieval"),
            split=cosmos_cfg.get("split", "test"),
            llm_client=llm_client,
            memory_service=memory_service,
            update_memory=update_memory,
            allow_memory_retrieval=allow_memory_retrieval,
            runtime_config=runtime_config,
            artifact_root=out / "cosmos" / condition / "cases",
        )


def _ensure_clean_memory_dir(memory_dir: Path, resume: bool) -> None:
    if resume or not memory_dir.exists():
        return
    state_names = {
        "short_term_memory.jsonl", "episodic_memory.jsonl", "failure_memory.jsonl",
        "semantic_rules.jsonl", "consolidation_events.jsonl", "manifest.json",
    }
    contaminated = [path for path in memory_dir.rglob("*") if path.is_file() and (path.name in state_names or path.suffix == ".jsonl") and path.stat().st_size > 0]
    if contaminated:
        raise FileExistsError(
            f"Protocol memory directory already contains state: {memory_dir}. "
            "Use a clean output directory or set resume=true explicitly."
        )


def _llm_reproducibility(llm_client) -> dict:
    client = getattr(llm_client, "wrapped", llm_client)
    model_configuration = {}
    for name in ("model", "temperature", "top_p", "top_k", "max_tokens"):
        value = getattr(client, name, None)
        if value is not None:
            model_configuration[name] = value
    temperature = model_configuration.get("temperature")
    deterministic = None if temperature is None else float(temperature) == 0.0
    return {
        "deterministic_decoding": deterministic,
        "model_configuration": model_configuration,
    }



def _resolve(path: str | Path) -> Path:
    target = Path(path)
    return target if target.is_absolute() else project_root() / target
