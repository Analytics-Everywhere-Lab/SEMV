from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.utils.io import read_yaml, resolve_project_path


PAPER_MODEL_ALIASES = (
    "qwen_3_6_27b",
    "deepseek_v4_flash",
    "kimi_k2_6_thinking",
    "gpt_oss_120b",
)


class RetryPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_retries: int = Field(default=2, ge=0)
    backoff_seconds: float = Field(default=2.0, ge=0.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0)


class ModelPricing(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_per_million_tokens_usd: float | None = None
    output_per_million_tokens_usd: float | None = None


class ModelCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    supports_images: bool = False
    supports_thinking: bool = False
    supports_request_seed: bool = True
    supports_json_response_format: bool = True


class ModelEndpointConfig(BaseModel):
    """One configured OpenAI-compatible model endpoint.

    ``served_model_name`` and ``base_url`` are deliberately never invented:
    they must be provided in YAML or through the named environment variables.
    Credentials are only ever referenced through ``api_key_env``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    alias: str
    display_name: str
    role: Literal["reasoning", "perception"] = "reasoning"
    served_model_name: str | None = None
    served_model_name_env: str | None = None
    base_url: str | None = None
    base_url_env: str | None = None
    api_key_env: str = "VLLM_API_KEY"
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    max_tokens: int = 4096
    seed: int | None = None
    enable_thinking: bool = False
    timeout_seconds: float = 180.0
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    pricing: ModelPricing = Field(default_factory=ModelPricing)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    launch_command: str | None = None
    health_check_seconds: float = 300.0
    provider: Literal["vllm", "openai_compatible", "fake"] = "openai_compatible"

    @model_validator(mode="after")
    def _no_inline_credentials(self) -> "ModelEndpointConfig":
        for field in ("served_model_name", "base_url", "launch_command"):
            value = getattr(self, field)
            if value and ("sk-" in value or "Bearer " in value):
                raise ValueError(f"{field} must not embed credentials; use api_key_env")
        return self

    def resolved_served_model_name(self) -> str | None:
        if self.served_model_name:
            return self.served_model_name
        if self.served_model_name_env:
            return os.getenv(self.served_model_name_env) or None
        return None

    def resolved_base_url(self) -> str | None:
        if self.base_url:
            return self.base_url.rstrip("/")
        if self.base_url_env:
            value = os.getenv(self.base_url_env)
            return value.rstrip("/") if value else None
        return None

    def missing_requirements(self) -> list[str]:
        missing: list[str] = []
        if self.provider == "fake":
            return missing
        if not self.resolved_served_model_name():
            missing.append(
                f"model {self.alias}: served_model_name is not set"
                + (f" (env {self.served_model_name_env} empty)" if self.served_model_name_env else "")
            )
        if not self.resolved_base_url():
            missing.append(
                f"Model {self.alias!r} has no configured endpoint. Configure it in "
                "configs/experiments/models.yaml or the corresponding environment "
                "variable before running the stability audit"
                + (f" ({self.base_url_env})" if self.base_url_env else "")
            )
        return missing


class ModelsRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    models: dict[str, ModelEndpointConfig]
    # Fixed perception/VLM stack for the primary backbone comparison.
    fixed_perception_model: str | None = None

    @model_validator(mode="after")
    def _aliases_match(self) -> "ModelsRegistry":
        for alias, model in self.models.items():
            if model.alias != alias:
                raise ValueError(f"Model alias mismatch: key {alias!r} vs alias {model.alias!r}")
        if self.fixed_perception_model and self.fixed_perception_model not in self.models:
            raise ValueError(
                f"fixed_perception_model {self.fixed_perception_model!r} is not a configured model"
            )
        return self

    def require(self, alias: str) -> ModelEndpointConfig:
        if alias not in self.models:
            raise KeyError(
                f"Unknown model alias {alias!r}; configured: {sorted(self.models)}"
            )
        return self.models[alias]


class DatasetPhaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: Literal["mv2026", "cosmos"]
    split: str
    raw_root: str | None = None
    metadata: str | None = None
    image_root: str | None = None
    limit: int | None = Field(default=None, ge=1)
    # COSMOS only: "retrieval" runs (or replays) external retrieval, "closed_world" uses case inputs only.
    mode: Literal["retrieval", "closed_world"] = "retrieval"
    labeled: bool = True
    # Only ever true for explicitly declared unlabeled/self-supervised use.
    unlabeled_auxiliary: bool = False
    # A labeled COSMOS validation evaluation is permitted only when its exact
    # cases are locked by an audited manifest (used by the stability audit).
    fixed_evaluation_manifest: str | None = None
    # MV2026 only: JSON {"case_ids": [...]} selecting cases under raw_root
    # (the 10 held-out validation cases).
    case_manifest: str | None = None

    @model_validator(mode="after")
    def _cosmos_label_policy(self) -> "DatasetPhaseConfig":
        if self.dataset == "cosmos" and self.split in {"train", "val", "validation"}:
            if self.labeled and not self.unlabeled_auxiliary:
                if self.split == "train" or not self.fixed_evaluation_manifest:
                    raise ValueError(
                        "COSMOS train/validation must not be used as labeled OOC data "
                        "without an explicit fixed_evaluation_manifest; use "
                        "labeled=false and unlabeled_auxiliary=true only for declared "
                        "self-supervised preprocessing."
                    )
        return self


class ContestationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    max_cases: int = Field(default=50, ge=1)
    stratify_by: tuple[str, ...] = ("escalated", "predicted_label")
    conditions: tuple[Literal["U", "C", "C+S"], ...] = ("U", "C", "C+S")
    selection_seed: int = 20260101


class StatisticsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    bootstrap_resamples: int = Field(default=10_000, ge=100)
    bootstrap_seed: int = 20260101
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
    holm_families: dict[str, list[str]] = Field(default_factory=dict)


class MemoryPolicyConfig(BaseModel):
    """One incremental memory lifecycle policy used by the stability audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal[
        "memory_off",
        "episodic_only",
        "episodic_plus_mu",
        "episodic_plus_mu_vc",
        "episodic_plus_mu_vc_cr",
    ]
    enabled: bool
    episodic: bool
    update: bool
    verified_consolidation: bool
    conflict_retention: bool
    snapshot_path: str | None = None

    @model_validator(mode="after")
    def _incremental_policy(self) -> "MemoryPolicyConfig":
        expected = {
            "memory_off": (False, False, False, False, False),
            "episodic_only": (True, True, False, False, False),
            "episodic_plus_mu": (True, True, True, False, False),
            "episodic_plus_mu_vc": (True, True, True, True, False),
            "episodic_plus_mu_vc_cr": (True, True, True, True, True),
        }[self.name]
        observed = (
            self.enabled,
            self.episodic,
            self.update,
            self.verified_consolidation,
            self.conflict_retention,
        )
        if observed != expected:
            raise ValueError(
                f"Memory policy {self.name!r} must use lifecycle switches {expected}; "
                f"got {observed}"
            )
        if self.enabled and not self.snapshot_path:
            raise ValueError(f"Memory policy {self.name!r} requires snapshot_path")
        return self


class PerturbationConfig(BaseModel):
    """One decision-time perturbation of the sensitivity sweep (Fig. S1).

    ``strength_weights`` overrides components of the argument-strength weights
    (the rest keep their defaults; weights are rescaled to sum to 1), and
    ``decision_bands`` replaces the four subclaim decision thresholds.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    strength_weights: dict[str, float] = Field(default_factory=dict)
    decision_bands: tuple[float, float, float, float] | None = None


class StabilityConfig(BaseModel):
    """Execution controls specific to the three-seed camera-ready audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    families: tuple[Literal["backbones", "memory", "mv2026"], ...] = (
        "backbones", "memory", "mv2026",
    )
    backbones: tuple[str, ...]
    memory_model: str
    cosmos_subset_manifest: str = "data/splits/cosmos_stability_500.json"
    subset_selection_seed: int = 0
    frozen_evidence_root: str = "data/evidence/stability"
    expected_cosmos_cases: int = Field(default=500, ge=1)
    expected_mv2026_cases: int = Field(default=10, ge=1)
    memory_learning_manifest: str = "data/splits/memory_stability_1200.json"
    # Pairing-labelled COSMOS train rows (scripts/prepare_cosmos.py --split train --pairing-rule).
    memory_learning_metadata: str = "data/raw/cosmos/train_paired.jsonl"
    expected_memory_learning_cases: int = Field(default=1200, ge=1)
    memory_policies: tuple[MemoryPolicyConfig, ...]

    @model_validator(mode="after")
    def _complete_matrix(self) -> "StabilityConfig":
        if not self.backbones:
            raise ValueError("stability.backbones must not be empty")
        names = [policy.name for policy in self.memory_policies]
        expected_names = [
            "memory_off",
            "episodic_only",
            "episodic_plus_mu",
            "episodic_plus_mu_vc",
            "episodic_plus_mu_vc_cr",
        ]
        if names != expected_names:
            raise ValueError(
                "stability.memory_policies must contain the five incremental policies "
                f"in order: {expected_names}"
            )
        return self


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str
    profile: Literal["smoke", "core", "paper", "custom"] = "custom"
    description: str = ""
    output_root: str = "data/outputs/experiments"
    models_file: str = "configs/experiments/models.yaml"
    models: tuple[str, ...]
    primary_model: str | None = None
    datasets: tuple[DatasetPhaseConfig, ...]
    train_phase: DatasetPhaseConfig | None = None
    protocols: tuple[Literal["main_eval", "paired_memory"], ...] = ("main_eval",)
    variants: tuple[str, ...] = ("full_semv",)
    # Variants confirmed on every backbone (rest run on primary_model only).
    confirmatory_variants: tuple[str, ...] = ()
    seeds: tuple[int, ...] = (0,)
    pipeline_config: str = "configs/default.yaml"
    memory_config: str = "configs/memory.yaml"
    frozen_memory_snapshot: str | None = None
    # Sealed evidence (retrieval cache) replayed by every run; the stability
    # block has its own frozen_evidence_root.
    frozen_evidence_root: str | None = None
    allow_empty_memory: bool = False
    offline: bool = False
    workers: int = Field(default=1, ge=1)
    limit: int | None = Field(default=None, ge=1)
    contestation: ContestationConfig = Field(default_factory=ContestationConfig)
    statistics: StatisticsConfig = Field(default_factory=StatisticsConfig)
    # End-to-end setting where the model-specific VLM varies with the backbone.
    vary_perception_with_backbone: bool = False
    stability: StabilityConfig | None = None
    # Decision-time sensitivity sweep: one main_eval condition per perturbation.
    perturbations: tuple[PerturbationConfig, ...] = ()

    @field_validator("models")
    @classmethod
    def _at_least_one_model(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("experiment must configure at least one model alias")
        return value

    @model_validator(mode="after")
    def _primary_model_listed(self) -> "ExperimentConfig":
        if self.primary_model and self.primary_model not in self.models:
            raise ValueError("primary_model must be one of the configured models")
        return self

    @model_validator(mode="after")
    def _stability_models_listed(self) -> "ExperimentConfig":
        if self.stability is None or not self.stability.enabled:
            return self
        required = set(self.stability.backbones) | {self.stability.memory_model}
        missing = sorted(required - set(self.models))
        if missing:
            raise ValueError(f"Stability model aliases missing from experiment.models: {missing}")
        return self

    @model_validator(mode="after")
    def _unique_perturbations(self) -> "ExperimentConfig":
        names = [row.name for row in self.perturbations]
        if len(names) != len(set(names)):
            raise ValueError(f"Perturbation names must be unique: {names}")
        return self

    def resolved_primary_model(self) -> str:
        return self.primary_model or self.models[0]


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def load_models_registry(path: str | Path) -> ModelsRegistry:
    data = read_yaml(path)
    if not data:
        raise FileNotFoundError(f"Models registry not found or empty: {path}")
    models = {}
    for alias, raw in (data.get("models") or {}).items():
        models[alias] = ModelEndpointConfig.model_validate({"alias": alias, **(raw or {})})
    return ModelsRegistry(
        models=models,
        fixed_perception_model=data.get("fixed_perception_model"),
    )


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    resolved = resolve_project_path(path)
    data = read_yaml(resolved)
    if not data:
        raise FileNotFoundError(f"Experiment config not found or empty: {resolved}")
    experiment = data.get("experiment", data)
    return ExperimentConfig.model_validate(experiment)
