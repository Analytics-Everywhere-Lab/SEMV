from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.experiments.config import config_hash
from src.utils.io import read_json, write_json


STATUS_NOT_RUN = "NOT_RUN"
STATUS_RUNNING = "RUNNING"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"

REQUIRED_ARTIFACTS = ("manifest.json", "status.json")


@dataclass(frozen=True)
class RunUnit:
    """One executable cell of the experiment matrix."""

    experiment_id: str
    model_alias: str
    dataset: str
    split: str
    protocol: str
    variant: str
    seed: int
    condition: str = "main"
    family: str = "standard"
    memory_policy: str | None = None
    resolved_config: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    @property
    def run_id(self) -> str:
        payload = {
            "experiment_id": self.experiment_id,
            "model": self.model_alias,
            "dataset": self.dataset,
            "split": self.split,
            "protocol": self.protocol,
            "variant": self.variant,
            "seed": self.seed,
            "condition": self.condition,
            "resolved_config": self.resolved_config,
        }
        if self.family != "standard":
            payload["family"] = self.family
            payload["memory_policy"] = self.memory_policy
        return config_hash(payload)[:16]

    @property
    def key(self) -> str:
        parts = [
            self.model_alias, self.dataset, self.split, self.protocol,
            self.variant, str(self.seed), self.condition,
        ]
        if self.family != "standard":
            parts.append(self.family)
        return "/".join(parts)

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment_id": self.experiment_id,
            "model": self.model_alias,
            "dataset": self.dataset,
            "split": self.split,
            "protocol": self.protocol,
            "variant": self.variant,
            "seed": self.seed,
            "condition": self.condition,
            "family": self.family,
            "memory_policy": self.memory_policy,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RunRegistry:
    """Run-scoped, collision-proof output directories with atomic resume."""

    def __init__(self, experiment_root: Path) -> None:
        self.experiment_root = Path(experiment_root)

    def unit_dir(self, unit: RunUnit) -> Path:
        parts = [
            "runs", unit.model_alias, unit.dataset, unit.split, unit.variant,
            f"seed_{unit.seed}",
        ]
        if unit.family != "standard":
            parts.insert(1, unit.family)
        if unit.protocol != "main_eval":
            parts.insert(1, unit.protocol)
        if unit.condition != "main":
            parts.append(unit.condition)
        return self.experiment_root.joinpath(*parts)

    # ------------------------------------------------------------ lifecycle

    def status(self, unit: RunUnit) -> dict[str, Any]:
        path = self.unit_dir(unit) / "status.json"
        if not path.exists():
            return {"status": STATUS_NOT_RUN, "run_id": unit.run_id}
        try:
            return read_json(path)
        except (OSError, json.JSONDecodeError):
            return {"status": STATUS_FAILED, "run_id": unit.run_id,
                    "error": "unreadable status.json"}

    def is_valid_completed(self, unit: RunUnit) -> bool:
        status = self.status(unit)
        if status.get("status") != STATUS_COMPLETED:
            return False
        if status.get("run_id") != unit.run_id:
            return False
        unit_dir = self.unit_dir(unit)
        for name, expected in (status.get("artifact_checksums") or {}).items():
            path = unit_dir / name
            if not path.exists() or sha256_file(path) != expected:
                return False
        return bool(status.get("artifact_checksums"))

    def mark_running(self, unit: RunUnit, environment: dict[str, Any] | None = None) -> Path:
        unit_dir = self.unit_dir(unit)
        unit_dir.mkdir(parents=True, exist_ok=True)
        write_json(unit_dir / "status.json", {
            **unit.as_dict(),
            "status": STATUS_RUNNING,
            "started_at": _now(),
        })
        manifest = {
            **unit.as_dict(),
            "requested_seed": unit.seed,
            "effective_request_seed": (unit.resolved_config.get("model") or {}).get("seed"),
            "resolved_config": unit.resolved_config,
            "resolved_config_hash": config_hash(unit.resolved_config),
            "environment": environment or {},
            "created_at": _now(),
        }
        write_json(unit_dir / "manifest.json", manifest)
        return unit_dir

    def mark_completed(self, unit: RunUnit, summary: dict[str, Any] | None = None) -> None:
        unit_dir = self.unit_dir(unit)
        checksums: dict[str, str] = {}
        for path in sorted(unit_dir.rglob("*")):
            if not path.is_file() or path.name == "status.json":
                continue
            relative = path.relative_to(unit_dir).as_posix()
            if relative.endswith(".tmp"):
                continue
            checksums[relative] = sha256_file(path)
        write_json(unit_dir / "status.json", {
            **unit.as_dict(),
            "status": STATUS_COMPLETED,
            "completed_at": _now(),
            "artifact_checksums": checksums,
            "summary": summary or {},
        })

    def mark_failed(self, unit: RunUnit, error: str) -> None:
        unit_dir = self.unit_dir(unit)
        unit_dir.mkdir(parents=True, exist_ok=True)
        write_json(unit_dir / "status.json", {
            **unit.as_dict(),
            "status": STATUS_FAILED,
            "failed_at": _now(),
            "error": error[:8000],
        })

    # ------------------------------------------------------------ selection

    def units_to_run(
        self, units: list[RunUnit], resume: bool, retry_failed: bool,
    ) -> tuple[list[RunUnit], list[RunUnit], list[RunUnit]]:
        """Split units into (to_run, skipped_completed, skipped_failed)."""
        to_run: list[RunUnit] = []
        completed: list[RunUnit] = []
        failed: list[RunUnit] = []
        for unit in units:
            status = self.status(unit).get("status", STATUS_NOT_RUN)
            if resume and self.is_valid_completed(unit):
                completed.append(unit)
                continue
            if status == STATUS_FAILED and not retry_failed and resume:
                failed.append(unit)
                continue
            to_run.append(unit)
        return to_run, completed, failed


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
