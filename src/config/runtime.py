from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.utils.io import read_yaml


class RuntimeFeatures(BaseModel):
    """Immutable switches for one pipeline execution or ablation condition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    use_memory: bool = True
    memory_types: tuple[Literal["episodic", "failure", "semantic_rule"], ...] = (
        "episodic", "failure", "semantic_rule"
    )
    use_qbaf: bool = True
    argument_verifier: bool = True
    clash_resolution: bool = True
    adaptive_revision: bool = True
    uncertainty_escalation: bool = True
    reflection: bool = True


class StrengthWeights(BaseModel):
    """Component weights of the argument strength w_a (Eq. argument_strength).

    The weights are rescaled to sum to 1, so a removed component (weight 0)
    leaves the remaining ones in proportion (Supplementary Fig. S1).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    reliability: float = Field(default=0.20, ge=0.0)
    relevance: float = Field(default=0.25, ge=0.0)
    source_diversity: float = Field(default=0.15, ge=0.0)
    modality_diversity: float = Field(default=0.15, ge=0.0)
    provenance: float = Field(default=0.20, ge=0.0)
    specificity: float = Field(default=0.05, ge=0.0)

    def normalized(self) -> dict[str, float]:
        weights = self.model_dump()
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("At least one argument-strength weight must be positive")
        if abs(total - 1.0) < 1e-9:
            return weights
        return {name: value / total for name, value in weights.items()}


class PipelineRuntimeConfig(BaseModel):
    """Resolved, injectable configuration for behavior that affects a run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_top_k: int = Field(default=10, ge=1)
    memory_top_k: int = Field(default=5, ge=1)
    features: RuntimeFeatures = Field(default_factory=RuntimeFeatures)
    strength_weights: StrengthWeights = Field(default_factory=StrengthWeights)
    # Subclaim decision bands: refuted < b0 <= weakly refuted < b1 <=
    # uncertain <= b2 < weakly supported <= b3 < supported.
    decision_bands: tuple[float, float, float, float] = (0.30, 0.45, 0.55, 0.70)

    @field_validator("decision_bands")
    @classmethod
    def _increasing_bands(cls, bands: tuple[float, float, float, float]):
        if not all(0.0 < b < 1.0 for b in bands) or list(bands) != sorted(set(bands)):
            raise ValueError(f"decision_bands must be strictly increasing in (0, 1): {bands}")
        return bands


def load_runtime_config(path: str | Path = "configs/default.yaml") -> PipelineRuntimeConfig:
    data = read_yaml(path)
    pipeline = data.get("pipeline") or {}
    allowed = {"evidence_top_k", "memory_top_k", "features", "strength_weights", "decision_bands"}
    important_unknown = set(pipeline) - allowed - {"default_mode"}
    if important_unknown:
        raise ValueError(
            "Unknown pipeline configuration field(s): "
            + ", ".join(sorted(important_unknown))
        )
    return PipelineRuntimeConfig.model_validate(
        {key: value for key, value in pipeline.items() if key in allowed}
    )
