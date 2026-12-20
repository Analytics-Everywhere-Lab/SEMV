from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any, Callable

from src.config.runtime import (
    PipelineRuntimeConfig,
    RuntimeFeatures,
    load_runtime_config,
)
from src.evaluation.cosmos_evaluator import evaluate_cosmos
from src.evaluation.mv2026_evaluator import evaluate_mv2026
from src.experiments.clients import (
    build_model_client,
    deterministic_generation_warning,
    preflight_model,
)
from src.experiments.config import (
    DatasetPhaseConfig,
    ExperimentConfig,
    ModelsRegistry,
    config_hash,
)
from src.experiments.run_registry import (
    STATUS_COMPLETED,
    RunRegistry,
    RunUnit,
)
from src.experiments.stability import (
    StabilityValidationError,
    directory_sha256,
    mv2026_phase_case_ids,
    validate_cosmos_manifest,
    validate_evidence_snapshot,
    validate_fixed_case_manifest,
)
from src.experiments.telemetry import (
    TelemetryLLMClient,
    environment_snapshot,
    peak_gpu_memory_mb,
)
from src.experiments.variants import (
    VARIANTS,
    VariantDefinition,
    assert_variant_trace,
    deduplicate_variants,
    resolve_variant,
)
from src.memory.memory_service import MemoryService
from src.utils.io import project_root, read_json, read_jsonl, resolve_project_path, write_json


logger = logging.getLogger("run_case")


class Orchestrator:
    def __init__(
        self,
        config: ExperimentConfig,
        models: ModelsRegistry,
        llm_client_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        self.config = config
        self.models = models
        self.experiment_root = self._resolve(config.output_root) / config.experiment_id
        self.registry = RunRegistry(self.experiment_root)
        # Injectable for tests; defaults to the real per-model client builder.
        self._llm_client_factory = llm_client_factory

    # ---------------------------------------------------------------- plan

    def build_units(self) -> list[RunUnit]:
        if self.config.stability and self.config.stability.enabled:
            return self._build_stability_units()
        executed_variants, alias_groups = deduplicate_variants(list(self.config.variants))
        primary = self.config.resolved_primary_model()
        units: list[RunUnit] = []
        for model_alias in self.config.models:
            for variant_name in executed_variants:
                variant = VARIANTS[variant_name]
                # Confirmatory-only policy: non-full variants that are not
                # declared confirmatory run on the primary model only.
                if (
                    model_alias != primary
                    and variant_name != "full_semv"
                    and variant_name not in self.config.confirmatory_variants
                ):
                    continue
                for dataset_phase in self.config.datasets:
                    for protocol in self.config.protocols:
                        for seed in self.config.seeds:
                            units.extend(
                                self._units_for(
                                    model_alias, variant, dataset_phase, protocol, seed
                                )
                            )
        return units

    def _build_stability_units(self) -> list[RunUnit]:
        stability = self.config.stability
        assert stability is not None
        phases = {phase.dataset: phase for phase in self.config.datasets}
        missing = {"cosmos", "mv2026"} - set(phases)
        if missing:
            raise ValueError(f"Stability configuration is missing dataset phases: {sorted(missing)}")
        units: list[RunUnit] = []
        variant = VARIANTS["full_semv"]
        if "backbones" in stability.families:
            for alias in stability.backbones:
                for seed in self.config.seeds:
                    units.append(self._stability_unit(
                        alias, variant, phases["cosmos"], seed,
                        family="backbones", condition="backbone_stability",
                    ))
        if "memory" in stability.families:
            for policy in stability.memory_policies:
                for seed in self.config.seeds:
                    units.append(self._stability_unit(
                        stability.memory_model, variant, phases["cosmos"], seed,
                        family="memory", condition=policy.name, memory_policy=policy.name,
                    ))
        if "mv2026" in stability.families:
            for alias in stability.backbones:
                for seed in self.config.seeds:
                    units.append(self._stability_unit(
                        alias, variant, phases["mv2026"], seed,
                        family="mv2026", condition="mv2026_stability",
                    ))
        return units

    def _stability_unit(
        self, model_alias: str, variant: VariantDefinition, phase: DatasetPhaseConfig,
        seed: int, *, family: str, condition: str, memory_policy: str | None = None,
    ) -> RunUnit:
        resolved = self._resolved_config(model_alias, variant, phase, "main_eval", seed)
        stability = self.config.stability
        assert stability is not None
        snapshot = None
        lifecycle = None
        if memory_policy:
            policy = next(row for row in stability.memory_policies if row.name == memory_policy)
            snapshot = policy.snapshot_path
            lifecycle = policy.model_dump(mode="json")
        resolved.update({
            "family": family,
            "condition": condition,
            "memory_policy": memory_policy,
            "memory_lifecycle": lifecycle,
            "frozen_memory_snapshot": snapshot,
            "cosmos_subset_manifest": stability.cosmos_subset_manifest,
            "frozen_evidence_root": stability.frozen_evidence_root,
        })
        return RunUnit(
            experiment_id=self.config.experiment_id,
            model_alias=model_alias,
            dataset=phase.dataset,
            split=phase.split,
            protocol="main_eval",
            variant=variant.name,
            seed=seed,
            condition=condition,
            family=family,
            memory_policy=memory_policy,
            resolved_config=resolved,
        )

    def _units_for(
        self,
        model_alias: str,
        variant: VariantDefinition,
        dataset_phase: DatasetPhaseConfig,
        protocol: str,
        seed: int,
    ) -> list[RunUnit]:
        resolved = self._resolved_config(model_alias, variant, dataset_phase, protocol, seed)
        conditions = {"main": None}
        if protocol == "paired_memory":
            conditions = {"memory_on": None, "memory_off": None}
        elif self.config.perturbations:
            conditions = {row.name: row.model_dump(mode="json") for row in self.config.perturbations}
        units = []
        for condition, perturbation in conditions.items():
            extra = {"perturbation": perturbation} if perturbation else {}
            units.append(
                RunUnit(
                    experiment_id=self.config.experiment_id,
                    model_alias=model_alias,
                    dataset=dataset_phase.dataset,
                    split=dataset_phase.split,
                    protocol=protocol,
                    variant=variant.name,
                    seed=seed,
                    condition=condition,
                    resolved_config={**resolved, "condition": condition, **extra},
                )
            )
        return units

    def _resolved_config(
        self,
        model_alias: str,
        variant: VariantDefinition,
        dataset_phase: DatasetPhaseConfig,
        protocol: str,
        seed: int,
    ) -> dict[str, Any]:
        model = self.models.require(model_alias)
        return {
            "experiment_id": self.config.experiment_id,
            "model": {
                "alias": model_alias,
                "temperature": model.temperature,
                "top_p": model.top_p,
                "top_k": model.top_k,
                "max_tokens": model.max_tokens,
                "seed": seed,
                "enable_thinking": model.enable_thinking,
                "provider": model.provider,
            },
            "variant": {
                "name": variant.name,
                "features": variant.features.model_dump(mode="json"),
            },
            "dataset": dataset_phase.model_dump(mode="json"),
            "protocol": protocol,
            "seed": seed,
            "requested_seed": seed,
            "effective_request_seed": seed,
            "pipeline_config": self.config.pipeline_config,
            "memory_config": self.config.memory_config,
            "frozen_memory_snapshot": self.config.frozen_memory_snapshot,
            "vary_perception_with_backbone": self.config.vary_perception_with_backbone,
        }

    def plan(self) -> dict[str, Any]:
        units = self.build_units()
        executed_variants, alias_groups = deduplicate_variants(list(self.config.variants))
        plan = {
            "experiment_id": self.config.experiment_id,
            "profile": self.config.profile,
            "n_units": len(units),
            "models": list(self.config.models),
            "primary_model": self.config.resolved_primary_model(),
            "protocols": list(self.config.protocols),
            "executed_variants": executed_variants,
            "variant_alias_groups": alias_groups,
            "seeds": list(self.config.seeds),
            "units": [
                {**unit.as_dict(), "resolved_config_hash": config_hash(unit.resolved_config)}
                for unit in units
            ],
        }
        self.experiment_root.mkdir(parents=True, exist_ok=True)
        write_json(self.experiment_root / "plan.json", plan)
        return plan

    # ------------------------------------------------------------ preflight

    def preflight(self) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []
        model_results = {}
        required_aliases = (
            {unit.model_alias for unit in self.build_units()}
            if self.config.stability else set(self.config.models)
        )
        for alias in self.config.models:
            if alias not in required_aliases:
                continue
            model = self.models.require(alias)
            if self.config.offline and model.provider != "fake":
                errors.append(
                    f"model {alias}: offline run requires provider=fake, got {model.provider!r}"
                )
                continue
            result = preflight_model(model)
            model_results[alias] = result
            errors.extend(result.get("errors", []))
            warning = deterministic_generation_warning(model)
            if warning:
                warnings.append(f"model {alias}: {warning}")
            if self.config.stability and not model.capabilities.supports_request_seed:
                errors.append(f"model {alias}: endpoint does not declare request-seed support")
            # Capability check: image support required unless perception varies.
            if not self.config.offline and self.config.vary_perception_with_backbone:
                if not model.capabilities.supports_images:
                    errors.append(f"model {alias}: image capability required for end-to-end setting")

        if self.config.stability and self.config.stability.enabled:
            dataset_results, snapshot_result, stability_result = self._preflight_stability(
                errors, warnings
            )
        else:
            dataset_results = self._preflight_datasets(errors)
            snapshot_result = self._preflight_snapshot(errors)
            stability_result = None

        report = {
            "experiment_id": self.config.experiment_id,
            "ok": not errors,
            "models": model_results,
            "datasets": dataset_results,
            "frozen_memory_snapshot": snapshot_result,
            "errors": errors,
            "warnings": warnings,
            "stability": stability_result,
        }
        self.experiment_root.mkdir(parents=True, exist_ok=True)
        write_json(self.experiment_root / "preflight.json", report)
        return report

    def _preflight_stability(
        self, errors: list[str], warnings: list[str],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        from scripts.validate_datasets import validate_mv2026

        stability = self.config.stability
        assert stability is not None
        if len(self.config.seeds) != 3 or len(set(self.config.seeds)) != 3:
            errors.append("Stability audit requires exactly three unique request seeds")
        seed_path = []
        for unit in self.build_units():
            run_model = self.models.require(unit.model_alias).model_copy(update={"seed": unit.seed})
            reachable = run_model.seed == unit.seed
            if not reachable:
                errors.append(f"RunUnit seed cannot reach model config for {unit.key}")
            seed_path.append({"run_id": unit.run_id, "requested_seed": unit.seed,
                              "model_config_seed": run_model.seed, "ok": reachable})

        phases = {phase.dataset: phase for phase in self.config.datasets}
        datasets: dict[str, Any] = {}
        manifest = None
        cosmos_phase = phases.get("cosmos")
        if cosmos_phase is None:
            errors.append("Stability audit requires a COSMOS dataset phase")
        else:
            metadata = resolve_project_path(cosmos_phase.metadata or "")
            if cosmos_phase.fixed_evaluation_manifest != stability.cosmos_subset_manifest:
                errors.append(
                    "COSMOS dataset fixed_evaluation_manifest must match "
                    "stability.cosmos_subset_manifest"
                )
            if not metadata.exists():
                errors.append(f"COSMOS validation metadata missing: {metadata}")
            try:
                manifest = validate_cosmos_manifest(
                    stability.cosmos_subset_manifest, stability.expected_cosmos_cases,
                )
                if metadata.exists():
                    available = {
                        str(row.get("case_id") or row.get("id") or row.get("uid") or row.get("image_id") or "")
                        for row in read_jsonl(metadata)
                    }
                    missing = sorted(set(manifest["case_ids"]) - available)
                    if missing:
                        errors.append(
                            f"COSMOS manifest contains IDs absent from validation metadata: {missing[:10]}"
                        )
                datasets["cosmos_validation"] = {
                    "metadata": str(metadata), "manifest": stability.cosmos_subset_manifest,
                    "n_cases": len(manifest["case_ids"]), "sha256": manifest["sha256"],
                }
            except (StabilityValidationError, ValueError) as exc:
                errors.append(str(exc))

        mv_phase = phases.get("mv2026")
        if mv_phase is None:
            errors.append("Stability audit requires an MV2026 dataset phase")
        else:
            entry = validate_mv2026(resolve_project_path(mv_phase.raw_root or "data/raw/mv2026"), mv_phase.split)
            if not entry.get("ok"):
                errors.extend(entry.get("errors", []))
            n_mv = len(mv2026_phase_case_ids(mv_phase))
            if n_mv != stability.expected_mv2026_cases:
                errors.append(
                    f"MV2026 held-out set must contain exactly {stability.expected_mv2026_cases} cases; "
                    f"found {n_mv}"
                )
            datasets["mv2026_validation"] = entry

        required_evidence_ids = set(manifest.get("case_ids", [])) if manifest else set()
        if mv_phase is not None:
            required_evidence_ids.update(mv2026_phase_case_ids(mv_phase))
        evidence_result: dict[str, Any] = {"configured": stability.frozen_evidence_root}
        try:
            evidence_result.update(validate_evidence_snapshot(
                stability.frozen_evidence_root, required_evidence_ids,
            ))
        except StabilityValidationError as exc:
            errors.append(str(exc))

        snapshots: dict[str, Any] = {}
        learning_manifest = None
        try:
            learning_manifest = validate_fixed_case_manifest(
                stability.memory_learning_manifest,
                expected_n=stability.expected_memory_learning_cases,
                description="Memory stability learning partition",
            )
        except StabilityValidationError as exc:
            errors.append(str(exc))
        if self.config.frozen_memory_snapshot:
            full_snapshot = resolve_project_path(self.config.frozen_memory_snapshot)
            valid = (full_snapshot / "manifest.json").exists()
            if not valid:
                errors.append(f"Full-system frozen memory manifest missing: {full_snapshot}")
            snapshots["full_system"] = {
                "required": True, "path": str(full_snapshot), "valid": valid,
                "sha256": directory_sha256(full_snapshot) if valid else None,
            }
        for policy in stability.memory_policies:
            if not policy.enabled:
                snapshots[policy.name] = {"required": False}
                continue
            snapshot = resolve_project_path(policy.snapshot_path or "")
            valid = (snapshot / "manifest.json").exists()
            if not valid:
                errors.append(f"Memory policy {policy.name!r} snapshot manifest missing: {snapshot}")
            elif learning_manifest is not None:
                snapshot_manifest = read_json(snapshot / "manifest.json")
                stability_meta = snapshot_manifest.get("stability") or {}
                if stability_meta.get("policy") != policy.name:
                    errors.append(
                        f"Memory snapshot {snapshot} was not tagged for policy {policy.name!r}"
                    )
                if stability_meta.get("learning_manifest_hash") != learning_manifest.get("sha256"):
                    errors.append(
                        f"Memory snapshot {snapshot} does not match the fixed 1,200-case learning partition"
                    )
            snapshots[policy.name] = {
                "required": True, "path": str(snapshot), "valid": valid,
                "sha256": directory_sha256(snapshot) if valid else None,
            }

        try:
            self.experiment_root.mkdir(parents=True, exist_ok=True)
            probe = self.experiment_root / ".stability_write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            output_writable = True
        except OSError as exc:
            output_writable = False
            errors.append(f"Stability output directory is not writable: {exc}")
        result = {
            "three_unique_seeds": len(self.config.seeds) == 3 and len(set(self.config.seeds)) == 3,
            "seed_propagation": seed_path,
            "frozen_evidence": evidence_result,
            "output_writable": output_writable,
        }
        return datasets, snapshots, result

    def _preflight_datasets(self, errors: list[str]) -> dict[str, Any]:
        from scripts.validate_datasets import validate_cosmos, validate_mv2026

        results: dict[str, Any] = {}
        for phase in self.config.datasets:
            key = f"{phase.dataset}_{phase.split}"
            if phase.dataset == "mv2026":
                entry = validate_mv2026(
                    resolve_project_path(phase.raw_root or "data/raw/mv2026"), phase.split,
                )
            else:
                entry = validate_cosmos(
                    resolve_project_path(phase.metadata or "data/raw/cosmos/test.jsonl"),
                    resolve_project_path(phase.image_root or "data/raw/cosmos"),
                    phase.split,
                )
            if not entry.get("ok"):
                errors.extend(entry.get("errors", []))
            results[key] = entry
        return results

    def _preflight_snapshot(self, errors: list[str]) -> dict[str, Any]:
        needs_memory = any(
            VARIANTS[v].features.use_memory
            for v in deduplicate_variants(list(self.config.variants))[0]
        )
        if not needs_memory or not self.config.frozen_memory_snapshot:
            return {"required": needs_memory, "configured": bool(self.config.frozen_memory_snapshot)}
        snapshot = resolve_project_path(self.config.frozen_memory_snapshot)
        exists = (snapshot / "manifest.json").exists()
        if not exists:
            errors.append(f"frozen_memory_snapshot manifest missing: {snapshot}")
        return {"required": True, "configured": True, "path": str(snapshot), "valid": exists}

    # --------------------------------------------------------------- run

    def run(self, resume: bool = False, retry_failed: bool = False,
            dry_run: bool = False) -> dict[str, Any]:
        units = self.build_units()
        to_run, completed, skipped_failed = self.registry.units_to_run(
            units, resume=resume, retry_failed=retry_failed
        )
        summary = {
            "experiment_id": self.config.experiment_id,
            "total_units": len(units),
            "to_run": len(to_run),
            "skipped_completed": len(completed),
            "skipped_failed": len(skipped_failed),
            "dry_run": dry_run,
            "results": [],
        }
        if dry_run:
            summary["planned_run_ids"] = [unit.run_id for unit in to_run]
            return summary

        environment = environment_snapshot(seeds={"experiment": list(self.config.seeds)[0]})
        # Each run gets a fresh client so a seed-configured client is never
        # reused for a different RunUnit.
        for model_alias in self.config.models:
            model_units = [unit for unit in to_run if unit.model_alias == model_alias]
            if not model_units:
                continue
            for unit in model_units:
                try:
                    client, run_model = self._client_for_unit(unit)
                    unit_summary = self._run_unit(unit, client, run_model, environment)
                    summary["results"].append(
                        {"run_id": unit.run_id, "key": unit.key, "status": STATUS_COMPLETED,
                         **unit_summary}
                    )
                except Exception as exc:  # noqa: BLE001 - record and continue
                    error = f"{exc}\n{traceback.format_exc()}"
                    self.registry.mark_failed(unit, error)
                    summary["results"].append(
                        {"run_id": unit.run_id, "key": unit.key, "status": "FAILED",
                         "error": str(exc)}
                    )
                    logger.error("Run %s failed: %s", unit.run_id, exc)
        write_json(self.experiment_root / "run_summary.json", summary)
        return summary

    def _run_unit(
        self, unit: RunUnit, base_client: Any, run_model: Any, environment: dict,
    ) -> dict[str, Any]:
        requested_seed = unit.seed
        effective_request_seed = getattr(
            base_client, "effective_request_seed", getattr(base_client, "seed", None)
        )
        assert requested_seed == effective_request_seed, (
            f"Requested seed {requested_seed} does not match effective request seed "
            f"{effective_request_seed}"
        )
        unit_dir = self.registry.mark_running(unit, environment=environment)
        telemetry = TelemetryLLMClient(
            wrapped=base_client,
            log_path=unit_dir / "telemetry.jsonl",
            run_id=unit.run_id,
            model_alias=unit.model_alias,
            pricing=run_model.pricing.model_dump(),
        )
        runtime = self._runtime_for(unit)
        result = self._execute(unit, unit_dir, telemetry, runtime)
        gpu = peak_gpu_memory_mb()
        run_summary = {
            **telemetry.summary(),
            "peak_gpu_memory_mb": gpu,
            "aggregate_metrics": result.get("aggregate_metrics") or {
                key: result.get(key) for key in ("accuracy", "macro_f1", "balanced_accuracy")
            },
            "requested_seed": requested_seed,
            "effective_request_seed": effective_request_seed,
        }
        write_json(unit_dir / "run_result.json", result)
        # Trace-level verification that the variant intervention occurred.
        self._verify_variant_traces(unit, unit_dir, runtime.features, run_summary)
        self.registry.mark_completed(unit, summary=run_summary)
        return run_summary

    def _runtime_for(self, unit: RunUnit) -> PipelineRuntimeConfig:
        base = load_runtime_config(self.config.pipeline_config)
        variant = resolve_variant(unit.variant)
        features = variant.features
        if unit.family == "memory" and unit.memory_policy:
            stability = self.config.stability
            assert stability is not None
            policy = next(row for row in stability.memory_policies if row.name == unit.memory_policy)
            # The episodic-only policy holds episodic records; the others hold
            # all three types and retrieve them all.
            features = features.model_copy(update={
                "use_memory": policy.enabled,
                "memory_types": (
                    () if not policy.enabled
                    else ("episodic",) if not policy.update
                    else ("episodic", "failure", "semantic_rule")
                ),
            })
        update: dict[str, Any] = {"features": features}
        perturbation = next(
            (row for row in self.config.perturbations if row.name == unit.condition), None,
        )
        if perturbation is not None:
            update["strength_weights"] = {
                **base.strength_weights.model_dump(), **perturbation.strength_weights,
            }
            if perturbation.decision_bands is not None:
                update["decision_bands"] = perturbation.decision_bands
        return PipelineRuntimeConfig.model_validate({**base.model_dump(), **update})

    def _execute(
        self, unit: RunUnit, unit_dir: Path, client: Any, runtime: PipelineRuntimeConfig,
    ) -> dict[str, Any]:
        phase = next(
            p for p in self.config.datasets
            if p.dataset == unit.dataset and p.split == unit.split
        )
        allow_memory = runtime.features.use_memory and unit.condition != "memory_off"
        memory_service = self._memory_service(unit, unit_dir, allow_memory, client)
        memory_hash_before = (
            memory_service.state_hash(include_short_term=True)
            if memory_service is not None else None
        )
        artifact_root = unit_dir / "cases"
        limit = phase.limit if phase.limit is not None else self.config.limit
        common = dict(
            output_dir=unit_dir,
            split=unit.split,
            llm_client=client,
            memory_service=memory_service,
            update_memory=False,
            allow_memory_retrieval=allow_memory,
            limit=limit,
            include_case_metrics=bool(self.config.stability),
            runtime_config=runtime,
            artifact_root=artifact_root,
        )
        subset_manifest = None
        subset_manifest_hash = None
        frozen_evidence_dir = None
        evidence_hash = None
        if self.config.stability and self.config.stability.enabled:
            stability = self.config.stability
            frozen_evidence_dir = resolve_project_path(stability.frozen_evidence_root)
            evidence_hash = validate_evidence_snapshot(frozen_evidence_dir)["sha256"]
            if unit.dataset == "cosmos":
                subset_manifest = validate_cosmos_manifest(
                    stability.cosmos_subset_manifest, stability.expected_cosmos_cases,
                )
                subset_manifest_hash = subset_manifest["sha256"]
        else:
            if self.config.frozen_evidence_root:
                frozen_evidence_dir = resolve_project_path(self.config.frozen_evidence_root)
                evidence_hash = validate_evidence_snapshot(frozen_evidence_dir)["sha256"]
            if unit.dataset == "cosmos" and phase.fixed_evaluation_manifest:
                n_expected = len(read_json(resolve_project_path(phase.fixed_evaluation_manifest))["case_ids"])
                subset_manifest = validate_cosmos_manifest(phase.fixed_evaluation_manifest, n_expected)
                subset_manifest_hash = subset_manifest["sha256"]
        if unit.dataset == "mv2026":
            result = evaluate_mv2026(
                raw_root=phase.raw_root or "data/raw/mv2026",
                case_ids=set(mv2026_phase_case_ids(phase)) if phase.case_manifest else None,
                protocol="frozen_eval",
                frozen_evidence_dir=frozen_evidence_dir,
                **common,
            )
        else:
            result = evaluate_cosmos(
                cosmos_metadata=phase.metadata or "data/raw/cosmos/test.jsonl",
                image_root=phase.image_root or "data/raw/cosmos",
                mode=phase.mode,
                case_ids=set(subset_manifest["case_ids"]) if subset_manifest else None,
                frozen_evidence_dir=frozen_evidence_dir,
                **common,
            )
            if subset_manifest and len(result.get("evaluated_case_ids", [])) != subset_manifest["n"]:
                raise AssertionError(
                    f"COSMOS run evaluated {len(result.get('evaluated_case_ids', []))} "
                    f"cases; expected {subset_manifest['n']}"
                )
        result.update({
            "family": unit.family,
            "condition": unit.condition,
            "memory_policy": unit.memory_policy,
            "requested_seed": unit.seed,
            "effective_request_seed": getattr(
                client, "effective_request_seed", getattr(client, "seed", None)
            ),
            "subset_manifest_hash": subset_manifest_hash,
            "evidence_hash": evidence_hash,
            "memory_snapshot_hash_before": memory_hash_before,
        })
        if memory_service is not None:
            post_hash = memory_service.state_hash(include_short_term=True)
            result["frozen_memory_state_hash_after"] = post_hash
            result["memory_snapshot_hash_after"] = post_hash
            if memory_hash_before != post_hash:
                raise AssertionError("Frozen memory snapshot changed during evaluation")
        return result

    def _memory_service(
        self, unit: RunUnit, unit_dir: Path, allow_memory: bool, client: Any,
    ) -> MemoryService | None:
        snapshot_path = self.config.frozen_memory_snapshot
        if unit.family == "memory" and unit.memory_policy:
            stability = self.config.stability
            assert stability is not None
            policy = next(row for row in stability.memory_policies if row.name == unit.memory_policy)
            snapshot_path = policy.snapshot_path
        if not allow_memory or not snapshot_path:
            return None
        snapshot = resolve_project_path(snapshot_path)
        return MemoryService.from_config_path(
            self.config.memory_config,
            memory_dir=snapshot,
            llm_client=client,
            frozen=True,
            usage_log_path=unit_dir / "memory_usage_events.jsonl",
        )

    def _verify_variant_traces(
        self, unit: RunUnit, unit_dir: Path, features: RuntimeFeatures,
        run_summary: dict,
    ) -> None:
        cases_root = unit_dir / "cases"
        if not cases_root.is_dir():
            return
        case_dirs = [p for p in cases_root.iterdir() if p.is_dir() and p.name != "_media"]
        checks: dict[str, list[str]] = {}
        for case_dir in case_dirs:
            checks[case_dir.name] = assert_variant_trace(case_dir, features)
        write_json(unit_dir / "trace_assertions.json", {
            "variant": unit.variant,
            "features": features.model_dump(mode="json"),
            "n_cases_verified": len(checks),
            "checks_per_case": checks,
        })
        run_summary["trace_assertions_passed"] = len(checks)

    def _client_for_unit(self, unit: RunUnit) -> tuple[Any, Any]:
        run_model = self.models.require(unit.model_alias).model_copy(update={"seed": unit.seed})
        assert run_model.seed == unit.seed
        client = (
            self._llm_client_factory(run_model)
            if self._llm_client_factory is not None
            else build_model_client(run_model)
        )
        # Mock factories use a fresh client per unit but may omit seed fields.
        if getattr(client, "effective_request_seed", None) is None:
            setattr(client, "effective_request_seed", run_model.seed)
        if getattr(client, "seed", None) is None:
            setattr(client, "seed", run_model.seed)
        return client, run_model

    def _resolve(self, path: str | Path) -> Path:
        target = Path(path)
        return target if target.is_absolute() else project_root() / target
