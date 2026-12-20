from __future__ import annotations

from src.experiments.statistics import (
    bootstrap_ci,
    holm_correction,
    mcnemar_test,
    paired_bootstrap_test,
    seed_summary,
)


def test_bootstrap_ci_is_reproducible():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    a = bootstrap_ci(values, resamples=1000, seed=42)
    b = bootstrap_ci(values, resamples=1000, seed=42)
    assert a == b
    assert a["ci_low"] <= a["value"] <= a["ci_high"]
    assert a["n_eligible"] == len(values)


def test_bootstrap_ci_empty_is_not_applicable():
    result = bootstrap_ci([])
    assert result["status"] == "N/A"


def test_paired_bootstrap_reproducible_and_signed():
    off = [0.0, 0.0, 1.0, 0.0, 0.0]
    on = [1.0, 1.0, 1.0, 1.0, 0.0]
    a = paired_bootstrap_test(off, on, resamples=1000, seed=7)
    b = paired_bootstrap_test(off, on, resamples=1000, seed=7)
    assert a == b
    assert a["delta"] > 0


def test_mcnemar_counts_discordant_pairs():
    a = [True, True, False, False]
    b = [True, False, True, True]
    result = mcnemar_test(a, b)
    assert result["b_only_a_correct"] == 1
    assert result["c_only_b_correct"] == 2
    assert 0.0 <= result["p_value"] <= 1.0


def test_holm_correction_is_monotone():
    adjusted = holm_correction({"x": 0.01, "y": 0.04, "z": 0.2})
    ranks = sorted(adjusted.values(), key=lambda v: v["rank"])
    holm_values = [v["p_value_holm"] for v in ranks]
    assert holm_values == sorted(holm_values)


def test_seed_summary_reports_stdev():
    summary = seed_summary([0.8, 0.82, 0.79])
    assert summary["n_seeds"] == 3
    assert summary["stdev"] is not None


