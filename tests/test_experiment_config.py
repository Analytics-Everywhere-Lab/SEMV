from __future__ import annotations

import pytest

from src.experiments.config import (
    DatasetPhaseConfig,
    ModelEndpointConfig,
    config_hash,
    load_experiment_config,
    load_models_registry,
)


def test_models_registry_loads_paper_backbones():
    registry = load_models_registry("configs/experiments/models.yaml")
    for alias in ("gemma4_31b", "internvl3_5_38b", "qwen3_6_35b", "nemotron3_30b"):
        assert alias in registry.models
        assert registry.models[alias].alias == alias
        assert registry.models[alias].capabilities.supports_images is True
    # served names are NOT hardcoded; they come from env.
    assert registry.models["qwen3_6_35b"].served_model_name is None


def test_model_endpoint_rejects_inline_credentials():
    with pytest.raises(ValueError, match="credentials"):
        ModelEndpointConfig(
            alias="x", display_name="x", base_url="http://h/v1",
            served_model_name="Bearer sk-secret",
        )


def test_cosmos_train_cannot_be_labeled_ooc():
    with pytest.raises(ValueError, match="train/validation must not be used as labeled"):
        DatasetPhaseConfig(dataset="cosmos", split="train", labeled=True)
    # Declared unlabeled auxiliary is allowed.
    phase = DatasetPhaseConfig(
        dataset="cosmos", split="train", labeled=False, unlabeled_auxiliary=True,
    )
    assert phase.labeled is False


def test_config_hash_is_order_independent():
    a = config_hash({"a": 1, "b": 2})
    b = config_hash({"b": 2, "a": 1})
    assert a == b


def test_load_paper_experiment_configs():
    stability = load_experiment_config("configs/experiments/stability.yaml")
    assert stability.seeds == (0, 1, 2)
    assert stability.models == ("nemotron3_30b", "gemma4_31b", "internvl3_5_38b", "qwen3_6_35b")
    ablation = load_experiment_config("configs/experiments/reasoning_ablation.yaml")
    assert ablation.models == ("qwen3_6_35b",)
    assert "direct_baseline" in ablation.variants
