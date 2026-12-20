from __future__ import annotations

import pytest

from src.experiments.aggregate import aggregate_experiment
from src.experiments.clients import DeterministicFakeLLMClient
from src.experiments.config import ExperimentConfig, load_models_registry
from src.experiments.orchestrator import Orchestrator

from src.utils.io import project_root

COSMOS_METADATA = project_root() / "data" / "raw" / "cosmos" / "test.jsonl"
requires_cosmos = pytest.mark.skipif(
    not COSMOS_METADATA.exists(), reason="COSMOS test data not present"
)


def _config(tmp_path, variants):
    return ExperimentConfig(
        experiment_id="orch_smoke",
        profile="smoke",
        output_root=str(tmp_path / "out"),
        models_file="configs/experiments/models.yaml",
        models=("fake_smoke",),
        primary_model="fake_smoke",
        offline=True,
        limit=1,
        datasets=(
            {"dataset": "cosmos", "split": "test",
             "metadata": str(COSMOS_METADATA),
             "image_root": str(project_root() / "data" / "raw" / "cosmos"),
             "limit": 1},
        ),
        protocols=("main_eval",),
        variants=variants,
        seeds=(0,),
        statistics={"bootstrap_resamples": 100},
    )


@requires_cosmos
def test_end_to_end_offline_run_and_aggregate(tmp_path):
    config = _config(tmp_path, ("full_semv", "direct_baseline", "no_argument_verifier"))
    models = load_models_registry(config.models_file)
    orchestrator = Orchestrator(
        config, models, llm_client_factory=lambda alias: DeterministicFakeLLMClient()
    )

    # plan
    plan = orchestrator.plan()
    assert plan["n_units"] == 3

    # run
    summary = orchestrator.run()
    assert summary["to_run"] == 3
    statuses = {r["status"] for r in summary["results"]}
    assert statuses == {"COMPLETED"}

    # each run produced artifacts and trace assertions
    root = orchestrator.experiment_root
    for status_path in (root / "runs").rglob("status.json"):
        data = status_path.read_text(encoding="utf-8")
        assert "COMPLETED" in data
    trace_files = list((root / "runs").rglob("trace_assertions.json"))
    assert len(trace_files) == 3

    # resume skips everything
    resumed = orchestrator.run(resume=True)
    assert resumed["to_run"] == 0
    assert resumed["skipped_completed"] == 3

    # aggregate
    stats = aggregate_experiment(root, bootstrap_resamples=100)
    assert stats["n_completed_runs"] == 3



@requires_cosmos
def test_forced_interruption_then_resume(tmp_path):
    config = _config(tmp_path, ("full_semv", "direct_baseline"))
    models = load_models_registry(config.models_file)
    orchestrator = Orchestrator(
        config, models, llm_client_factory=lambda alias: DeterministicFakeLLMClient()
    )
    units = orchestrator.build_units()
    # Simulate a completed first unit and an interrupted (RUNNING) second unit.
    first_dir = orchestrator.registry.mark_running(units[0])
    (first_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    orchestrator.registry.mark_completed(units[0])
    orchestrator.registry.mark_running(units[1])  # left RUNNING (interrupted)

    summary = orchestrator.run(resume=True)
    # Only the interrupted unit reruns; the completed one is skipped.
    assert summary["skipped_completed"] == 1
    assert summary["to_run"] == 1
