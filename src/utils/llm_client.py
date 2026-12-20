from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import requests

from src.utils.diagnostics import record_blocked_request
from src.utils.env_loader import load_env_file
from src.utils.io import read_yaml


class LLMClient(Protocol):
    def generate(self, prompt: str, system: str | None = None, **kwargs: Any) -> str:
        ...

    def generate_with_images(
        self,
        prompt: str,
        image_paths: list[Path],
        system: str | None = None,
        format: str | dict = "json",
        **kwargs: Any,
    ) -> str:
        ...

    def generate_text(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        ...

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict | None = None,
        **kwargs: Any,
    ) -> Any:
        ...


logger = logging.getLogger("run_case")


class VLLMOpenAIClient:
    """Shared vLLM OpenAI-compatible client used by all SEMV agent components."""

    def __init__(self, env_path: str | None = None, settings: dict | None = None) -> None:
        load_env_file(env_path)
        settings = settings or {}
        self.base_url = str(settings.get("base_url") or os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.api_key = settings.get("api_key") or os.getenv("VLLM_API_KEY", "EMPTY")
        self.model = settings.get("model") or os.getenv("VLLM_MODEL")
        # A pinned client sends every call to self.model, ignoring per-call
        # model overrides such as the SEMV_VLM_MODEL used for visual analysis.
        self.pin_model = bool(settings.get("pin_model", False))

        if not self.model or self.model == "your_model_name_here":
            raise ValueError(
                "VLLM_MODEL must be set in .env, e.g. VLLM_MODEL=Qwen/Qwen3.5-9B."
            )

        self.temperature = float(settings.get("temperature", os.getenv("VLLM_TEMPERATURE", "0.0")))
        self.top_p = float(settings.get("top_p", os.getenv("VLLM_TOP_P", "1.0")))
        top_k = settings.get("top_k", os.getenv("VLLM_TOP_K", "20"))
        self.top_k = int(top_k) if top_k is not None and str(top_k) != "" else None
        self.max_tokens = int(settings.get("max_tokens", os.getenv("VLLM_MAX_TOKENS", "4096")))
        self.timeout = float(settings.get("timeout", os.getenv("VLLM_TIMEOUT", "120")))
        self.enable_thinking = bool(settings.get("enable_thinking", _env_bool("VLLM_ENABLE_THINKING", False)))
        seed = settings.get("seed", os.getenv("VLLM_SEED"))
        self.seed = int(seed) if seed is not None and str(seed) != "" else None
        self.effective_request_seed = self.seed
        self.last_request_seed: int | None = None
        # Populated from the OpenAI-compatible response after every call.
        self.last_usage: dict[str, Any] = {}

    def generate(self, prompt: str, system: str | None = None, **kwargs: Any) -> str:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response_format = kwargs.pop("format", None)
        return self._chat(messages, response_format=response_format, **kwargs)

    def generate_with_images(
        self,
        prompt: str,
        image_paths: list[Path],
        system: str | None = None,
        format: str | dict = "json",
        **kwargs: Any,
    ) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for path in image_paths:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _image_data_url(path)},
                }
            )

        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})

        return self._chat(messages, response_format=format, **kwargs)

    def generate_text(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        return self.generate(user_prompt, system=system_prompt, **kwargs)

    def generate_json(
        self,
        prompt: str,
        system: str | None = None,
        schema: dict | None = None,
        **kwargs: Any,
    ) -> Any:
        if schema:
            kwargs.setdefault("format", {"type": "json_object"})
        else:
            kwargs.setdefault("format", {"type": "json_object"})

        response_text = self.generate(prompt, system=system, **kwargs)
        return _parse_json_response(response_text)

    def _chat(
        self,
        messages: list[dict[str, Any]],
        response_format: str | dict | None = None,
        **kwargs: Any,
    ) -> str:
        model = kwargs.pop("model", self.model)
        if self.pin_model:
            model = self.model
        timeout = kwargs.pop("timeout", self.timeout)

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": kwargs.pop("temperature", self.temperature),
            "top_p": kwargs.pop("top_p", self.top_p),
        }
        if "max_completion_tokens" not in kwargs:
            payload["max_tokens"] = kwargs.pop("max_tokens", self.max_tokens)

        top_k = kwargs.pop("top_k", self.top_k)
        if top_k is not None:
            payload["top_k"] = top_k

        seed = kwargs.pop("seed", self.seed)
        if self.seed is not None and seed != self.seed:
            raise ValueError(
                f"Per-call seed {seed} does not match configured run seed {self.seed}"
            )
        if seed is not None:
            payload["seed"] = seed
        self.effective_request_seed = seed
        self.last_request_seed = payload.get("seed")

        if response_format is not None:
            if response_format == "json":
                payload["response_format"] = {"type": "json_object"}
            elif isinstance(response_format, dict):
                payload["response_format"] = response_format

        payload["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}

        extra_body = kwargs.pop("extra_body", None)
        if isinstance(extra_body, dict):
            payload.update(extra_body)

        payload.update(kwargs)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        logger.info("Calling vLLM model=%s timeout=%s", model, timeout)
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=timeout,
            )
        except requests.exceptions.Timeout as exc:
            raise RuntimeError(
                f"vLLM call timed out after {timeout}s. "
                "Check that the vLLM server is running and reachable."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                f"Could not connect to vLLM at {self.base_url}. "
                "Check that the vLLM server is running and VLLM_BASE_URL is correct."
            ) from exc
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            record_blocked_request(
                "llm_gateway",
                exception=exc,
                target=urlparse(self.base_url).netloc or None,
                outcome="llm_call_failed",
            )
            raise
        logger.info("vLLM response received")

        data = response.json()
        self._record_usage(data)
        message = data["choices"][0]["message"]
        content = message.get("content", "")

        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            ).strip()

        return str(content).strip()

    def _record_usage(self, data: dict[str, Any]) -> None:
        self.last_usage = data.get("usage") or {}


def build_llm_client(
    env_path: str | None = None, config_path: str | Path | None = None,
) -> LLMClient:
    config = read_yaml(config_path) if config_path else {}
    llm = dict(config.get("llm") or {})
    provider = os.getenv("SEMV_LLM_PROVIDER", str(llm.get("provider", "vllm"))).strip().lower()
    if provider != "vllm":
        raise ValueError(f"Unsupported LLM provider {provider!r}. Use 'vllm'.")
    use_env_model = bool(llm.pop("use_env_model_name", True))
    llm.pop("provider", None)
    if use_env_model:
        llm.pop("model", None)
    return VLLMOpenAIClient(env_path=env_path, settings=llm)


def build_memory_builder_client(
    memory_config_path: str | Path | None = "configs/memory.yaml",
    env_path: str | None = None,
) -> LLMClient | None:
    """Client for the model that builds the memory bank (GLM-4.6V-Flash by default).

    The client is pinned to the builder model, so the visual analysis of the
    memory-learning cases also runs on it. Returns None when
    ``builder.enabled`` is false in the memory config.
    """
    from src.memory.memory_config import load_memory_config

    load_env_file(env_path)
    builder = load_memory_config(memory_config_path).builder
    if not builder.enabled:
        return None
    settings = builder.model_dump(exclude={"enabled"})
    settings["model"] = os.getenv("SEMV_MEMORY_BUILDER_MODEL") or builder.model
    settings["base_url"] = os.getenv("SEMV_MEMORY_BUILDER_BASE_URL") or builder.base_url
    settings["api_key"] = os.getenv("SEMV_MEMORY_BUILDER_API_KEY")
    settings["pin_model"] = True
    return VLLMOpenAIClient(env_path=env_path, settings=settings)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _image_data_url(path: Path) -> str:
    import mimetypes

    path = Path(path)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    image_b64 = _encode_image(path)
    return f"data:{mime_type};base64,{image_b64}"


def _encode_image(path: Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _parse_json_response(response_text: str) -> Any:
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        start = response_text.find("{")
        end = response_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(response_text[start : end + 1])
        raise
