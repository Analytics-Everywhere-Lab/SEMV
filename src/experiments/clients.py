from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests

from src.experiments.config import ModelEndpointConfig
from src.utils.llm_client import LLMClient, VLLMOpenAIClient


class DeterministicFakeLLMClient:
    """Offline deterministic fake for smoke runs and CI.

    Mirrors the prompts the real pipeline issues; every unknown prompt raises
    so the pipeline exercises its fail-closed fallbacks, exactly as the unit
    tests do.
    """

    model = "fake-smoke-model"
    temperature = 0.0
    top_p = 1.0
    max_tokens = 512

    def __init__(self, seed: int | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.last_usage: dict[str, Any] = {}
        self.seed = seed
        self.effective_request_seed = seed

    def generate(self, prompt: str, system: str | None = None, **kwargs: Any) -> str:
        self.calls.append(("generate", prompt))
        self.last_usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": 2}
        return "{}"

    def generate_text(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        self.calls.append(("generate_text", user_prompt))
        self.last_usage = {"prompt_tokens": len(user_prompt) // 4, "completion_tokens": 2}
        return "{}"

    def generate_with_images(self, prompt: str, image_paths: list[Path],
                             system: str | None = None, format: str | dict = "json",
                             **kwargs: Any) -> str:
        self.calls.append(("generate_with_images", prompt))
        self.last_usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": 2}
        return json.dumps({"description": "fake visual description", "flags": []})

    def generate_json(self, prompt: str, system: str | None = None,
                      schema: dict | None = None, **kwargs: Any) -> Any:
        self.calls.append(("generate_json", prompt))
        self.last_usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": 16}
        if "Decompose this multimedia verification claim" in prompt:
            return {
                "subclaims": [
                    {"claim_type": "what", "statement": "The media depicts the claimed event.", "search_queries": ["event"]},
                    {"claim_type": "where", "statement": "The media was captured in the claimed location.", "search_queries": ["location"]},
                    {"claim_type": "when", "statement": "The media was captured at the claimed time.", "search_queries": ["time"]},
                    {"claim_type": "authenticity", "statement": "The media is authentic and in context.", "search_queries": ["authenticity"]},
                ]
            }
        if "Create a concise research plan" in prompt:
            return {
                "questions": ["What supports this?", "What attacks this?"],
                "search_queries": ["cached evidence"],
                "preferred_sources": ["cached fact checks"],
                "uncertainty_checks": ["Check provenance"],
            }
        if "Verify whether each argument is grounded" in prompt:
            return {"results": []}
        if "Check whether the argument is grounded" in prompt:
            return {"valid": True, "notes": "Grounded in linked evidence."}
        if "Verify whether this memory lesson" in prompt:
            return {"verified": True, "reason": "Safe lesson."}
        raise ValueError("DeterministicFakeLLMClient falls back for this prompt")


def build_model_client(config: ModelEndpointConfig) -> LLMClient:
    """Construct the LLM client for one configured model endpoint."""
    if config.provider == "fake":
        return DeterministicFakeLLMClient(seed=config.seed)
    served_name = config.resolved_served_model_name()
    base_url = config.resolved_base_url()
    missing = config.missing_requirements()
    if missing:
        raise ValueError("; ".join(missing))
    client = VLLMOpenAIClient(settings={
        "base_url": base_url,
        "model": served_name,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "max_tokens": config.max_tokens,
        "timeout": config.timeout_seconds,
        "enable_thinking": config.enable_thinking,
        "seed": config.seed,
    })
    client.api_key = os.getenv(config.api_key_env, "EMPTY")
    client.effective_request_seed = config.seed
    return client


def deterministic_generation_warning(config: ModelEndpointConfig) -> str | None:
    """Return a non-blocking diagnostic without changing decoding settings."""
    if config.temperature == 0.0:
        return (
            "Generation appears deterministic under the current decoding configuration. "
            "Different request seeds may produce identical outputs."
        )
    return None


def preflight_model(config: ModelEndpointConfig) -> dict[str, Any]:
    """Verify the endpoint serves the configured model before expensive work."""
    result: dict[str, Any] = {"alias": config.alias, "ok": False}
    if config.provider == "fake":
        result.update({"ok": True, "note": "fake offline client"})
        return result
    missing = config.missing_requirements()
    if missing:
        result["errors"] = missing
        return result
    base_url = config.resolved_base_url()
    served = config.resolved_served_model_name()
    headers = {}
    api_key = os.getenv(config.api_key_env)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        response = requests.get(f"{base_url}/models", headers=headers, timeout=30)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        result["errors"] = [f"/models query failed for {base_url}: {exc}"]
        return result
    available = [row.get("id") for row in payload.get("data", []) if isinstance(row, dict)]
    result["available_models"] = available
    if served not in available:
        result["errors"] = [
            f"served model {served!r} not in endpoint model list {available}"
        ]
        return result
    result["ok"] = True
    result["endpoint_model_metadata"] = next(
        (row for row in payload.get("data", []) if row.get("id") == served), None
    )
    return result
