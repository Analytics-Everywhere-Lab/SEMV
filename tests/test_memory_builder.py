from __future__ import annotations

import pytest

from src.memory.memory_config import load_memory_config
from src.utils.llm_client import VLLMOpenAIClient, build_memory_builder_client


@pytest.fixture(autouse=True)
def _clear_builder_env(monkeypatch):
    for name in (
        "SEMV_MEMORY_BUILDER_MODEL",
        "SEMV_MEMORY_BUILDER_BASE_URL",
        "SEMV_MEMORY_BUILDER_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_memory_config_names_glm_4_6v_flash_as_builder():
    builder = load_memory_config("configs/memory.yaml").builder
    assert builder.enabled is True
    assert builder.model == "zai-org/GLM-4.6V-Flash"
    assert load_memory_config(None).builder.model == "zai-org/GLM-4.6V-Flash"


def test_builder_client_is_pinned_to_glm_4_6v_flash(monkeypatch):
    monkeypatch.setenv("VLLM_MODEL", "evaluation-backbone")
    monkeypatch.setenv("VLLM_BASE_URL", "http://backbone:8000/v1")
    client = build_memory_builder_client("configs/memory.yaml")

    assert isinstance(client, VLLMOpenAIClient)
    assert client.model == "zai-org/GLM-4.6V-Flash"
    assert client.pin_model is True
    assert client.temperature == 0.0
    assert client.base_url == "http://backbone:8000/v1"


def test_builder_env_overrides_endpoint_model_and_key(monkeypatch):
    monkeypatch.setenv("SEMV_MEMORY_BUILDER_MODEL", "glm-4.6v-flash")
    monkeypatch.setenv("SEMV_MEMORY_BUILDER_BASE_URL", "http://builder:9000/v1/")
    monkeypatch.setenv("SEMV_MEMORY_BUILDER_API_KEY", "builder-key")
    client = build_memory_builder_client("configs/memory.yaml")

    assert client.model == "glm-4.6v-flash"
    assert client.base_url == "http://builder:9000/v1"
    assert client.api_key == "builder-key"


def test_disabled_builder_returns_none(tmp_path):
    config = tmp_path / "memory.yaml"
    config.write_text("builder:\n  enabled: false\n", encoding="utf-8")
    assert build_memory_builder_client(config) is None


def test_pinned_client_ignores_per_call_model_override(monkeypatch):
    sent = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "{}"}}], "usage": {}}

    def fake_post(url, headers, json, timeout):
        sent.update(json)
        return Response()

    monkeypatch.setattr("src.utils.llm_client.requests.post", fake_post)
    client = build_memory_builder_client("configs/memory.yaml")
    # The visual analyzer asks for SEMV_VLM_MODEL per call.
    client.generate("describe", model="Qwen/Qwen3.6-35B-A3B")
    assert sent["model"] == "zai-org/GLM-4.6V-Flash"


def test_protocol_builds_memory_with_builder_and_evaluates_with_backbone(tmp_path, monkeypatch):
    import src.evaluation.protocol_runner as protocol_runner

    class Named:
        temperature = 0.0
        top_p = 1.0

        def __init__(self, model):
            self.model = model

    builder, backbone = Named("zai-org/GLM-4.6V-Flash"), Named("evaluation-backbone")
    seen = []

    def fake_evaluate(**kwargs):
        seen.append((kwargs["update_memory"], kwargs["llm_client"], kwargs["memory_service"]))
        return {"dataset": "mv2026"}

    monkeypatch.setattr(protocol_runner, "evaluate_mv2026", fake_evaluate)
    monkeypatch.setattr(protocol_runner, "build_memory_builder_client", lambda *a, **k: builder)

    config_path = tmp_path / "evaluation.yaml"
    config_path.write_text(
        """
evaluation:
  run_id: "builder_test"
  memory_config: "configs/memory.yaml"
  datasets:
    mv2026:
      enabled: true
      raw_root: "unused"
  protocol:
    name: "train_memory_freeze_test"
    train:
      dataset: "mv2026"
      split: "train"
    eval:
      - dataset: "mv2026"
        split: "validation"
""",
        encoding="utf-8",
    )
    results = protocol_runner.run_protocol(
        config_path=config_path, output_dir=tmp_path / "out", llm_client=backbone,
    )

    (train_update, train_client, train_service), (eval_update, eval_client, eval_service) = seen
    assert train_update is True and train_client is builder
    assert train_service.llm_client is builder
    assert eval_update is False and eval_client is backbone
    assert eval_service.frozen
    assert results["memory_builder"]["model"] == "zai-org/GLM-4.6V-Flash"
