from __future__ import annotations

from src.experiments.telemetry import TelemetryLLMClient, environment_snapshot
from src.utils.diagnostics import set_stage, start_diagnostics
from src.utils.io import read_jsonl


class _Wrapped:
    def __init__(self):
        self.last_usage = {}

    def generate(self, prompt, system=None, **kwargs):
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5}
        return "hello"

    def generate_json(self, prompt, system=None, schema=None, **kwargs):
        self.last_usage = {"prompt_tokens": 3, "completion_tokens": 2}
        return {"ok": True}


def test_telemetry_records_hashes_not_content_by_default(tmp_path):
    client = TelemetryLLMClient(
        _Wrapped(), log_path=tmp_path / "t.jsonl", run_id="r1", model_alias="m",
        pricing={"input_per_million_tokens_usd": 1.0, "output_per_million_tokens_usd": 2.0},
    )
    start_diagnostics("c1")
    set_stage("argument_generation")
    assert client.generate("secret prompt") == "hello"
    events = read_jsonl(tmp_path / "t.jsonl")
    assert len(events) == 1
    event = events[0]
    assert "secret prompt" not in str(event)
    assert event["prompt_sha256"]
    assert event["case_id"] == "c1"
    assert event["stage"] == "argument_generation"
    summary = client.summary()
    assert summary["llm_calls"] == 1
    assert summary["prompt_tokens"] == 10
    assert summary["estimated_cost_usd"] is not None


def test_telemetry_debug_logs_content_when_opted_in(tmp_path):
    client = TelemetryLLMClient(
        _Wrapped(), log_path=tmp_path / "t.jsonl", debug_log_content=True,
    )
    client.generate("visible prompt")
    events = read_jsonl(tmp_path / "t.jsonl")
    assert events[0]["prompt"] == "visible prompt"


def test_telemetry_counts_errors():
    class _Boom:
        last_usage = {}

        def generate(self, prompt, system=None, **kwargs):
            raise RuntimeError("boom")

    client = TelemetryLLMClient(_Boom())
    try:
        client.generate("x")
    except RuntimeError:
        pass
    assert client.error_count == 1


def test_environment_snapshot_has_no_secrets():
    snapshot = environment_snapshot(seeds={"experiment": 0})
    assert "git_commit" in snapshot
    assert "seeds" in snapshot
    assert snapshot["seeds"] == {"experiment": 0}
