from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from src.experiments.statistics import (
    bootstrap_ci,
    mcnemar_test,
    paired_bootstrap_test,
    seed_summary,
)
from src.utils.io import read_json, read_jsonl, write_json


def collect_runs(experiment_root: Path) -> list[dict[str, Any]]:
    """Gather all completed runs with their aggregate metrics + audit paths."""
    registry_root = experiment_root / "runs"
    runs: list[dict[str, Any]] = []
    if not registry_root.exists():
        return runs
    for status_path in sorted(registry_root.rglob("status.json")):
        status = read_json(status_path)
        if status.get("status") != "COMPLETED":
            continue
        unit_dir = status_path.parent
        result_path = unit_dir / "run_result.json"
        aggregate = {}
        if result_path.exists():
            result = read_json(result_path)
            aggregate = result.get("aggregate_metrics") or {
                k: result.get(k) for k in ("accuracy", "macro_f1", "balanced_accuracy", "ece")
            }
        runs.append({
            "run_id": status.get("run_id"),
            "model": status.get("model"),
            "dataset": status.get("dataset"),
            "split": status.get("split"),
            "protocol": status.get("protocol"),
            "variant": status.get("variant"),
            "seed": status.get("seed"),
            "condition": status.get("condition"),
            "aggregate_metrics": aggregate,
            "per_case_path": str(unit_dir / "per_case_metrics.jsonl"),
            "unit_dir": str(unit_dir),
        })
    return runs


def _case_correct(per_case_path: str) -> dict[str, float]:
    """Map case_id -> 1.0/0.0 correctness from a per_case_metrics.jsonl file."""
    result: dict[str, float] = {}
    for row in read_jsonl(Path(per_case_path)):
        case_id = row.get("case_id")
        if case_id is None:
            continue
        result[case_id] = float(row.get("final_label_score") or 0.0)
    return result


def aggregate_experiment(
    experiment_root: Path,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 20260101,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    runs = collect_runs(experiment_root)
    output: dict[str, Any] = {
        "experiment_root": str(experiment_root),
        "n_completed_runs": len(runs),
        "per_run": [],
        "across_seed": {},
        "paired_memory": {},
        "sensitivity": {},
    }

    # Per-run case-bootstrap CI on accuracy.
    for run in runs:
        correct = _case_correct(run["per_case_path"])
        if correct:
            ci = bootstrap_ci(
                list(correct.values()), resamples=bootstrap_resamples,
                seed=bootstrap_seed, confidence_level=confidence_level,
            )
        else:
            ci = {"status": "N/A", "reason": "no per-case records"}
        output["per_run"].append({
            "run_id": run["run_id"], "model": run["model"], "dataset": run["dataset"],
            "split": run["split"], "variant": run["variant"], "seed": run["seed"],
            "condition": run["condition"],
            "accuracy_bootstrap_ci": ci,
            "aggregate_metrics": run["aggregate_metrics"],
        })

    # Across genuine seeds (group by everything except seed).
    seed_groups: dict[tuple, list[dict]] = defaultdict(list)
    for run in runs:
        key = (run["model"], run["dataset"], run["split"], run["variant"], run["condition"])
        seed_groups[key].append(run)
    for key, group in seed_groups.items():
        seeds = {run["seed"] for run in group}
        if len(seeds) < 2:
            continue
        accuracies = [run["aggregate_metrics"].get("accuracy") for run in group]
        accuracies = [a for a in accuracies if isinstance(a, (int, float))]
        model, dataset, split, variant, condition = key
        output["across_seed"][f"{model}/{dataset}/{split}/{variant}/{condition}"] = {
            "accuracy": seed_summary(accuracies),
            "n_seeds": len(seeds),
            "note": "across-seed distribution; not independent of paired case bootstrap",
        }

    # Paired memory-on vs memory-off.
    pair_index: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for run in runs:
        if run["condition"] not in {"memory_on", "memory_off"}:
            continue
        key = (run["model"], run["dataset"], run["split"], run["variant"], run["seed"])
        pair_index[key][run["condition"]] = run
    for key, pair in pair_index.items():
        if "memory_on" not in pair or "memory_off" not in pair:
            continue
        on = _case_correct(pair["memory_on"]["per_case_path"])
        off = _case_correct(pair["memory_off"]["per_case_path"])
        shared = sorted(set(on) & set(off))
        if not shared:
            continue
        on_correct = [on[c] for c in shared]
        off_correct = [off[c] for c in shared]
        model, dataset, split, variant, seed = key
        positive = sum(1 for c in shared if off[c] < on[c])
        negative = sum(1 for c in shared if off[c] > on[c])
        output["paired_memory"][f"{model}/{dataset}/{split}/{variant}/seed_{seed}"] = {
            "n_paired": len(shared),
            "positive_transfer_rate": positive / len(shared),
            "negative_transfer_rate": negative / len(shared),
            "accuracy_delta": paired_bootstrap_test(
                off_correct, on_correct, resamples=bootstrap_resamples, seed=bootstrap_seed,
            ),
            "mcnemar": mcnemar_test(
                [c > 0 for c in off_correct], [c > 0 for c in on_correct],
            ),
        }

    # Sensitivity sweep (Fig. S1): accuracy change of each perturbation
    # against the "reference" condition of the same model, data and seed.
    sweep: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for run in runs:
        key = (run["model"], run["dataset"], run["split"], run["variant"], run["seed"])
        sweep[key][run["condition"]] = run
    for key, by_condition in sweep.items():
        reference = by_condition.get("reference")
        ref_acc = (reference or {}).get("aggregate_metrics", {}).get("accuracy")
        if not isinstance(ref_acc, (int, float)):
            continue
        model, dataset, split, variant, seed = key
        rows = {}
        for condition, run in by_condition.items():
            acc = run["aggregate_metrics"].get("accuracy")
            if isinstance(acc, (int, float)):
                rows[condition] = {"accuracy": acc, "delta_pp": 100.0 * (acc - ref_acc)}
        output["sensitivity"][f"{model}/{dataset}/{split}/{variant}/seed_{seed}"] = rows

    write_json(experiment_root / "aggregate_statistics.json", output)
    return output
