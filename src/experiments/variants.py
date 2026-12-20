from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.argumentation.clash_resolver import ClashResolver
from src.config.runtime import RuntimeFeatures
from src.experiments.config import config_hash


@dataclass(frozen=True)
class VariantDefinition:
    name: str
    description: str
    features: RuntimeFeatures

    def resolved_hash(self) -> str:
        return config_hash({"features": self.features.model_dump(mode="json")})


def _features(**overrides) -> RuntimeFeatures:
    return RuntimeFeatures.model_validate(overrides)


# The variants of the reasoning ablation (Supplementary Fig. S2) and the
# memory-off pass that seals the retrieval cache.
VARIANTS: dict[str, VariantDefinition] = {
    variant.name: variant
    for variant in [
        VariantDefinition(
            name="full_semv",
            description="Full SEMV system (all components enabled).",
            features=_features(),
        ),
        VariantDefinition(
            name="direct_baseline",
            description=(
                "Direct evidence-to-label baseline: no memory, no A-QBAF, same "
                "frozen evidence as SEMV."
            ),
            features=_features(
                use_memory=False, memory_types=(), use_qbaf=False,
                argument_verifier=False, clash_resolution=False,
                adaptive_revision=False, uncertainty_escalation=False,
                reflection=False,
            ),
        ),
        VariantDefinition(
            name="qbaf_no_memory",
            description="A-QBAF reasoning without any memory.",
            features=_features(use_memory=False, memory_types=()),
        ),
        VariantDefinition(
            name="no_argument_verifier",
            description="Full memory without argument verification.",
            features=_features(argument_verifier=False),
        ),
        VariantDefinition(
            name="no_clash_resolution",
            description="Full system without clash resolution.",
            features=_features(clash_resolution=False),
        ),
    ]
}


def resolve_variant(name: str) -> VariantDefinition:
    if name not in VARIANTS:
        raise KeyError(f"Unknown variant {name!r}; known: {sorted(VARIANTS)}")
    return VARIANTS[name]


def deduplicate_variants(names: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Return canonical execution list plus alias groups keyed by config hash.

    Semantically duplicate variants (same resolved configuration) execute once;
    all requested names are recorded as aliases of the executed variant.
    """
    by_hash: dict[str, list[str]] = {}
    executed: list[str] = []
    hash_to_canonical: dict[str, str] = {}
    for name in names:
        variant = resolve_variant(name)
        digest = variant.resolved_hash()
        if digest not in by_hash:
            by_hash[digest] = []
            hash_to_canonical[digest] = variant.name
            executed.append(variant.name)
        if name not in by_hash[digest]:
            by_hash[digest].append(name)
    alias_groups = {
        hash_to_canonical[digest]: aliases for digest, aliases in by_hash.items()
    }
    return executed, alias_groups


# --------------------------------------------------------------- assertions


class VariantTraceError(AssertionError):
    """The intended intervention of a variant did not occur in the trace."""


def assert_variant_trace(case_dir: Path, features: RuntimeFeatures) -> list[str]:
    """Verify from persisted case artifacts that each disabled component was
    actually disabled. Returns the list of checks performed; raises
    VariantTraceError when the intervention provably did not happen."""
    checks: list[str] = []
    report = _read_json(case_dir / "report.json")
    arguments = _read_json(case_dir / "arguments.json") or []
    qbaf_graphs = _read_json(case_dir / "qbaf_graphs.json") or []
    retrieved_memory = _read_json(case_dir / "retrieved_memory.json") or {}

    if report is None:
        raise VariantTraceError(f"Missing report.json in {case_dir}")

    metadata = report.get("metadata", {})
    runtime_meta = metadata.get("runtime_configuration", {}).get("features", {})
    expected = features.model_dump(mode="json")
    for key, value in expected.items():
        recorded = runtime_meta.get(key)
        if isinstance(recorded, list):
            recorded = tuple(recorded)
        if isinstance(value, list):
            value = tuple(value)
        if recorded is not None and tuple_or_scalar(recorded) != tuple_or_scalar(value):
            raise VariantTraceError(
                f"{case_dir}: runtime metadata records {key}={recorded!r}, "
                f"variant requires {value!r}"
            )
    checks.append("runtime_configuration_recorded")

    if not features.use_memory:
        if report.get("memory_retrieved") or report.get("memory_used"):
            raise VariantTraceError(f"{case_dir}: memory disabled but memories retrieved/used")
        if any(items for items in retrieved_memory.values()):
            raise VariantTraceError(f"{case_dir}: memory disabled but retrieved_memory.json non-empty")
        checks.append("no_memory_retrieved")
    elif features.memory_types:
        allowed = set(features.memory_types)
        for record in report.get("memory_retrieved", []):
            memory_type = record.get("memory_type")
            if memory_type and memory_type not in allowed:
                raise VariantTraceError(
                    f"{case_dir}: retrieved {memory_type} memory but variant allows {sorted(allowed)}"
                )
        checks.append("memory_types_restricted")

    if not features.argument_verifier:
        invoked = [
            row for row in arguments
            if (row.get("metadata") or {}).get("verifier_invoked") is True
            or (row.get("verification_notes") and not (
                # Clash resolution also writes to verification_notes.
                features.clash_resolution
                and (row.get("metadata") or {}).get("verifier_invoked") is False
                and "major_factual_clash" in (row.get("uncertainty_flags") or [])
                and row["verification_notes"] == ClashResolver.NOTE
            ))
        ]
        if invoked:
            raise VariantTraceError(
                f"{case_dir}: verifier disabled but {len(invoked)} arguments show verifier invocation"
            )
        checks.append("verifier_not_called")

    if not features.use_qbaf:
        for graph in qbaf_graphs:
            aggregation = (graph.get("metadata") or {}).get("aggregation")
            if aggregation != "non_qbaf_laplace_weighted_mean":
                raise VariantTraceError(
                    f"{case_dir}: QBAF disabled but graph aggregation={aggregation!r}"
                )
        checks.append("non_qbaf_aggregation")

    if not features.clash_resolution:
        clash_flagged = [
            row for row in arguments
            if "major_factual_clash" in (row.get("uncertainty_flags") or [])
        ]
        if clash_flagged:
            raise VariantTraceError(
                f"{case_dir}: clash resolution disabled but clash-resolution flags present"
            )
        checks.append("no_clash_resolution_events")

    if not features.uncertainty_escalation:
        if report.get("escalation"):
            raise VariantTraceError(f"{case_dir}: escalation disabled but escalation entries exist")
        checks.append("no_escalation")

    if not features.reflection:
        if report.get("reflection_logs") or report.get("memory_update_candidates"):
            raise VariantTraceError(f"{case_dir}: reflection disabled but reflection artifacts exist")
        checks.append("no_reflection")

    return checks


def tuple_or_scalar(value):
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def _read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
