from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from src.utils.diagnostics import current_case_id, current_stage
from src.utils.io import append_jsonl, project_root


class TelemetryLLMClient:
    """Wraps any LLMClient and records request-level telemetry to JSONL.

    Preserves the string-returning ``LLMClient`` protocol. By default only
    hashes and lengths of prompts/responses are stored; set
    ``debug_log_content=True`` to persist full text (explicit debug opt-in).
    """

    def __init__(
        self,
        wrapped,
        log_path: Path | None = None,
        run_id: str | None = None,
        model_alias: str | None = None,
        pricing: dict[str, float | None] | None = None,
        debug_log_content: bool = False,
    ) -> None:
        self.wrapped = wrapped
        self.log_path = Path(log_path) if log_path else None
        self.run_id = run_id
        self.model_alias = model_alias
        self.pricing = pricing or {}
        self.debug_log_content = debug_log_content
        self.call_count = 0
        self.error_count = 0
        self.malformed_json_count = 0
        self.total_latency_seconds = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()
        self.seed = getattr(wrapped, "seed", None)
        self.effective_request_seed = getattr(wrapped, "effective_request_seed", self.seed)

    # ----------------------------------------------------------- protocol

    def generate(self, prompt: str, system: str | None = None, **kwargs: Any) -> str:
        return self._call("generate", prompt, system=system, **kwargs)

    def generate_text(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        return self._call("generate_text", user_prompt, system=system_prompt, **kwargs)

    def generate_with_images(self, prompt: str, image_paths: list[Path],
                             system: str | None = None, format: str | dict = "json",
                             **kwargs: Any) -> str:
        return self._call(
            "generate_with_images", prompt, system=system,
            _image_count=len(image_paths), _images=image_paths, _format=format,
            **kwargs,
        )

    def generate_json(self, prompt: str, system: str | None = None,
                      schema: dict | None = None, **kwargs: Any) -> Any:
        started = time.monotonic()
        call_id = self._next_call_id()
        try:
            result = self.wrapped.generate_json(prompt, system=system, schema=schema, **kwargs)
            self._record(call_id, "generate_json", prompt, system,
                         json.dumps(result, default=str), started, error=None)
            return result
        except (json.JSONDecodeError, ValueError) as exc:
            with self._lock:
                self.malformed_json_count += 1
            self._record(call_id, "generate_json", prompt, system, None, started, error=str(exc))
            raise
        except Exception as exc:
            with self._lock:
                self.error_count += 1
            self._record(call_id, "generate_json", prompt, system, None, started, error=str(exc))
            raise

    # ----------------------------------------------------------- internals

    def _call(self, method: str, prompt: str, system: str | None = None, **kwargs: Any) -> str:
        images = kwargs.pop("_images", None)
        image_count = kwargs.pop("_image_count", 0)
        response_format = kwargs.pop("_format", None)
        started = time.monotonic()
        call_id = self._next_call_id()
        try:
            if method == "generate_with_images":
                response = self.wrapped.generate_with_images(
                    prompt, images, system=system, format=response_format or "json", **kwargs
                )
            elif method == "generate_text":
                response = self.wrapped.generate_text(system or "", prompt, **kwargs)
            else:
                response = self.wrapped.generate(prompt, system=system, **kwargs)
            self._record(call_id, method, prompt, system, response, started,
                         error=None, image_count=image_count)
            return response
        except Exception as exc:
            with self._lock:
                self.error_count += 1
            self._record(call_id, method, prompt, system, None, started,
                         error=str(exc), image_count=image_count)
            raise

    def _next_call_id(self) -> str:
        with self._lock:
            self.call_count += 1
            return f"call_{self.call_count:06d}_{uuid.uuid4().hex[:8]}"

    def _record(self, call_id: str, method: str, prompt: str, system: str | None,
                response: str | None, started: float, error: str | None,
                image_count: int = 0) -> None:
        latency = time.monotonic() - started
        usage = getattr(self.wrapped, "last_usage", None) or {}
        with self._lock:
            self.total_latency_seconds += latency
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
        if self.log_path is None:
            return
        event = {
            "run_id": self.run_id,
            "case_id": current_case_id(),
            "stage": current_stage(),
            "call_id": call_id,
            "model_alias": self.model_alias,
            "method": method,
            "latency_seconds": round(latency, 4),
            "prompt_sha256": _sha256_text(prompt),
            "prompt_chars": len(prompt),
            "system_chars": len(system or ""),
            "response_sha256": _sha256_text(response) if response is not None else None,
            "response_chars": len(response) if response is not None else None,
            "image_count": image_count,
            "usage": usage or None,
            "error": error,
            "timestamp": time.time(),
        }
        if self.debug_log_content:
            event["prompt"] = prompt
            event["system"] = system
            event["response"] = response
        append_jsonl(self.log_path, event)

    def summary(self) -> dict[str, Any]:
        cost = None
        input_price = self.pricing.get("input_per_million_tokens_usd")
        output_price = self.pricing.get("output_per_million_tokens_usd")
        if input_price is not None and output_price is not None and (
            self.prompt_tokens or self.completion_tokens
        ):
            cost = (self.prompt_tokens * input_price
                    + self.completion_tokens * output_price) / 1_000_000
        return {
            "llm_calls": self.call_count,
            "llm_errors": self.error_count,
            "malformed_json_responses": self.malformed_json_count,
            "total_llm_latency_seconds": round(self.total_latency_seconds, 3),
            "prompt_tokens": self.prompt_tokens or None,
            "completion_tokens": self.completion_tokens or None,
            "estimated_cost_usd": cost,
        }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------- environment


def environment_snapshot(seeds: dict[str, int] | None = None) -> dict[str, Any]:
    """Reproducibility metadata for run manifests. Never includes secrets."""
    root = project_root()
    snapshot: dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": _git(["rev-parse", "HEAD"], root),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], root),
        "git_dirty": bool(_git(["status", "--porcelain"], root)),
        "seeds": seeds or {},
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
    }
    dirty = _git(["diff", "HEAD"], root)
    snapshot["git_dirty_diff_sha256"] = _sha256_text(dirty) if dirty else None
    try:
        from importlib import metadata

        snapshot["package_versions"] = {
            name: _safe_version(metadata, name)
            for name in ("pydantic", "PyYAML", "requests", "Pillow", "numpy")
        }
    except Exception:
        snapshot["package_versions"] = {}
    return snapshot


def _safe_version(metadata, name: str) -> str | None:
    try:
        return metadata.version(name)
    except Exception:
        return None


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10,
        )
        if completed.returncode != 0:
            return None
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def peak_gpu_memory_mb() -> float | None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if completed.returncode != 0:
            return None
        values = [float(line) for line in completed.stdout.split() if line.strip()]
        return max(values) if values else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
