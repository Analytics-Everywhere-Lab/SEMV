#!/usr/bin/env python3
"""Single entry point for reproducible SEMV experiment automation.

Subcommands:
    preflight              Validate data/capabilities/snapshots before work.
    plan                   Print and save the deduplicated run matrix.
    run                    Execute runs (offline with fakes, or live).
    resume                 Resume, skipping valid completed units.
    retry-failed           Rerun only FAILED units.
    aggregate              Compute cross-run statistics.
    prepare-stability-subset  Create/reuse the 500-case analysis subset and the
                              1,200-case memory-learning partition.
    seal-stability-evidence   Hash already-prepared frozen evidence inputs.
    contestation-export    Stage A: reviewer-pack export.
    contestation-import    Stage B: validate imported reviews.
    contestation-run       Stage B: replay U, C and C+S + Table 8 metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.contestation.ctr_episode import as_review_batch
from src.contestation.ctr_episode import gold_label as ctr_gold_label
from src.experiments.aggregate import aggregate_experiment
from src.experiments.config import load_experiment_config, load_models_registry
from src.experiments.contestation_eval import (
    CONDITIONS,
    compute_contestation_metrics,
    export_reviewer_pack,
    replay_contestation,
    validate_review_import,
)
from src.experiments.orchestrator import Orchestrator
from src.experiments.stability import (
    aggregate_stability,
    prepare_cosmos_stability_manifest,
    prepare_memory_learning_manifest,
    mv2026_phase_case_ids,
    validate_cosmos_manifest,
    write_evidence_manifest,
)
from src.schemas.case_trace_schema import CaseTrace
from src.utils.io import read_json, resolve_project_path, write_json


def _apply_overrides(config, args):
    updates = {}
    if getattr(args, "models", None):
        updates["models"] = tuple(args.models)
    if getattr(args, "seeds", None):
        updates["seeds"] = tuple(args.seeds)
    if getattr(args, "variants", None):
        updates["variants"] = tuple(args.variants)
    if getattr(args, "limit", None) is not None:
        updates["limit"] = args.limit
    if getattr(args, "workers", None) is not None:
        updates["workers"] = args.workers
    if getattr(args, "offline", False):
        updates["offline"] = True
    if getattr(args, "family", None):
        if config.stability is None:
            raise ValueError("--family is only valid for a stability configuration")
        updates["stability"] = config.stability.model_copy(
            update={"families": (args.family,)}
        )
    return config.model_copy(update=updates) if updates else config


def _orchestrator(args) -> Orchestrator:
    config = _apply_overrides(load_experiment_config(args.config), args)
    models = load_models_registry(config.models_file)
    return Orchestrator(config, models)


def cmd_preflight(args) -> int:
    report = _orchestrator(args).preflight()
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 2


def cmd_plan(args) -> int:
    plan = _orchestrator(args).plan()
    if plan["experiment_id"] == "stability":
        seeds = ",".join(str(seed) for seed in plan["seeds"])
        units = plan["units"]
        families = {unit.get("family") for unit in units}
        if "backbones" in families:
            print("BACKBONE STABILITY")
            for model in plan["models"]:
                if any(u.get("family") == "backbones" and u["model"] == model for u in units):
                    print(f"{model} × seeds [{seeds}]")
        if "memory" in families:
            policies = {u.get("memory_policy") for u in units if u.get("family") == "memory"}
            models = {u["model"] for u in units if u.get("family") == "memory"}
            print("\nMEMORY STABILITY")
            print(f"{next(iter(models))} × {len(policies)} policies × seeds [{seeds}]")
        if "mv2026" in families:
            models = {u["model"] for u in units if u.get("family") == "mv2026"}
            print("\nMV2026 STABILITY")
            print(f"{len(models)} backbones × seeds [{seeds}]")
        print()
    print(json.dumps({k: v for k, v in plan.items() if k != "units"}, indent=2))
    print(f"n_units={plan['n_units']} (details in plan.json)")
    return 0


def cmd_run(args) -> int:
    summary = _orchestrator(args).run(
        resume=args.resume, retry_failed=False, dry_run=args.dry_run,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    failed = [r for r in summary["results"] if r.get("status") == "FAILED"]
    return 1 if failed else 0


def cmd_resume(args) -> int:
    args.resume = True
    args.dry_run = getattr(args, "dry_run", False)
    return cmd_run(args)


def cmd_retry_failed(args) -> int:
    summary = _orchestrator(args).run(resume=True, retry_failed=True, dry_run=args.dry_run)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0


def cmd_aggregate(args) -> int:
    config = load_experiment_config(args.config)
    root = resolve_project_path(config.output_root) / config.experiment_id
    if config.stability and config.stability.enabled:
        result = aggregate_stability(root, config)
        print(json.dumps(result, indent=2))
        return 0 if result["audit_ok"] else 2
    result = aggregate_experiment(
        root, bootstrap_resamples=config.statistics.bootstrap_resamples,
        bootstrap_seed=config.statistics.bootstrap_seed,
        confidence_level=config.statistics.confidence_level,
    )
    print(json.dumps({
        "n_completed_runs": result["n_completed_runs"],
        "paired_memory_keys": list(result["paired_memory"]),
    }, indent=2))
    return 0


def cmd_prepare_stability_subset(args) -> int:
    config = _apply_overrides(load_experiment_config(args.config), args)
    if config.stability is None or not config.stability.enabled:
        raise ValueError("prepare-stability-subset requires a stability configuration")
    phase = next((phase for phase in config.datasets if phase.dataset == "cosmos"), None)
    if phase is None or not phase.metadata:
        raise ValueError("Stability configuration has no COSMOS metadata path")
    reused = resolve_project_path(config.stability.cosmos_subset_manifest).exists()
    manifest = prepare_cosmos_stability_manifest(
        phase.metadata,
        config.stability.cosmos_subset_manifest,
        n=config.stability.expected_cosmos_cases,
        selection_seed=config.stability.subset_selection_seed,
        source_split="validation",
    )
    learning = prepare_memory_learning_manifest(
        config.stability.memory_learning_metadata,
        config.stability.memory_learning_manifest,
        n=config.stability.expected_memory_learning_cases,
        selection_seed=config.stability.subset_selection_seed,
    )
    print(json.dumps({
        "analysis_subset": {
            "path": config.stability.cosmos_subset_manifest,
            "n": manifest["n"],
            "class_counts": manifest["class_counts"],
            "sha256": manifest["sha256"],
            "reused": reused,
        },
        "memory_learning_partition": {
            "path": config.stability.memory_learning_manifest,
            "n": learning["n"],
            "class_counts": learning.get("class_counts"),
            "sha256": learning["sha256"],
        },
    }, indent=2))
    return 0


def _copy_case_evidence(sources: list[Path], target: Path, case_ids: list[str]) -> None:
    """Copy raw_evidence.json and all_evidence.json of each case from earlier run outputs."""
    import shutil

    for case_id in case_ids:
        for source in sources:
            case_dir = source / case_id
            if (case_dir / "raw_evidence.json").exists() and (case_dir / "all_evidence.json").exists():
                (target / case_id).mkdir(parents=True, exist_ok=True)
                for name in ("raw_evidence.json", "all_evidence.json"):
                    shutil.copy2(case_dir / name, target / case_id / name)
                break


def cmd_seal_stability_evidence(args) -> int:
    config = _apply_overrides(load_experiment_config(args.config), args)
    if config.stability is None or not config.stability.enabled:
        raise ValueError("seal-stability-evidence requires a stability configuration")
    cosmos = validate_cosmos_manifest(
        config.stability.cosmos_subset_manifest,
        expected_n=config.stability.expected_cosmos_cases,
    )
    mv_phase = next((phase for phase in config.datasets if phase.dataset == "mv2026"), None)
    if mv_phase is None:
        raise ValueError("Stability configuration has no MV2026 phase")
    mv_ids = mv2026_phase_case_ids(mv_phase)
    if args.from_cases:
        _copy_case_evidence(
            [resolve_project_path(path) for path in args.from_cases],
            resolve_project_path(config.stability.frozen_evidence_root),
            [*cosmos["case_ids"], *mv_ids],
        )
    manifest = write_evidence_manifest(
        config.stability.frozen_evidence_root,
        [*cosmos["case_ids"], *mv_ids],
    )
    print(json.dumps({
        "path": str(Path(config.stability.frozen_evidence_root) / "manifest.json"),
        "n": manifest["n"], "sha256": manifest["sha256"],
    }, indent=2))
    return 0


def cmd_contestation_export(args) -> int:
    summary = export_reviewer_pack(
        cases_root=resolve_project_path(args.cases_root),
        output_dir=resolve_project_path(args.output),
        max_cases=args.max_cases,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_contestation_import(args) -> int:
    reviews = validate_review_import(
        resolve_project_path(args.reviews), allow_oracle=args.allow_oracle,
    )
    print(json.dumps({"n_reviews": len(reviews), "valid": True,
                      "allow_oracle": args.allow_oracle}, indent=2))
    return 0


def cmd_contestation_run(args) -> int:
    reviews = validate_review_import(
        resolve_project_path(args.reviews), allow_oracle=args.allow_oracle,
    )
    cases_root = resolve_project_path(args.cases_root)
    output_dir = resolve_project_path(args.output)
    # Gold labels from --gold, else each episode's gold_target_state.expected_final_label.
    gold = read_json(resolve_project_path(args.gold)) if args.gold else {
        review.get("episode_id") or as_review_batch(review).case_id: ctr_gold_label(review)
        for review in reviews if ctr_gold_label(review)
    }
    replays: dict[str, dict[str, dict]] = {}
    source_case: dict[str, str] = {}
    conditions = args.conditions or list(CONDITIONS)
    for review in reviews:
        batch = as_review_batch(review)
        case_id = batch.case_id
        # A source case can carry several CTR episodes.
        episode_id = review.get("episode_id") or case_id
        trace_path = cases_root / case_id / "case_trace.json"
        if not trace_path.exists():
            print(f"skip {episode_id}: no first-pass trace at {trace_path}", file=sys.stderr)
            continue
        trace = CaseTrace.model_validate(read_json(trace_path))
        source_case[episode_id] = case_id
        for condition in conditions:
            report = replay_contestation(
                trace, batch, condition, output_dir / episode_id, llm_client=None,
            )
            replays.setdefault(condition, {})[episode_id] = report
    metrics = compute_contestation_metrics(replays, gold, source_case_by_episode=source_case)
    write_json(output_dir / "contestation_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--config", required=True)
        p.add_argument("--models", nargs="*", default=None)
        p.add_argument("--seeds", nargs="*", type=int, default=None)
        p.add_argument("--variants", nargs="*", default=None)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--workers", type=int, default=None)
        p.add_argument("--offline", action="store_true")
        p.add_argument("--family", choices=("backbones", "memory", "mv2026"), default=None)

    p = sub.add_parser("preflight")
    add_common(p)
    p.set_defaults(func=cmd_preflight)
    p = sub.add_parser("plan")
    add_common(p)
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("run")
    add_common(p)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("resume")
    add_common(p)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_resume)
    p = sub.add_parser("retry-failed")
    add_common(p)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_retry_failed)
    p = sub.add_parser("aggregate")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_aggregate)
    p = sub.add_parser("prepare-stability-subset")
    add_common(p)
    p.set_defaults(func=cmd_prepare_stability_subset)
    p = sub.add_parser("seal-stability-evidence")
    add_common(p)
    p.add_argument("--from", dest="from_cases", nargs="*", default=None,
                   help="Case output directories (<run>/cases) to copy evidence from before sealing.")
    p.set_defaults(func=cmd_seal_stability_evidence)

    p = sub.add_parser("contestation-export")
    p.add_argument("--cases-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-cases", type=int, default=50)
    p.add_argument("--seed", type=int, default=20260101)
    p.set_defaults(func=cmd_contestation_export)

    p = sub.add_parser("contestation-import")
    p.add_argument("--reviews", required=True)
    p.add_argument("--allow-oracle", action="store_true")
    p.set_defaults(func=cmd_contestation_import)

    p = sub.add_parser("contestation-run")
    p.add_argument("--reviews", required=True,
                   help="CTR episodes (examples/ctr), a JSON list or {\"reviews\": [...]}")
    p.add_argument("--cases-root", required=True,
                   help="First-pass case folders holding <case_id>/case_trace.json")
    p.add_argument("--output", required=True)
    p.add_argument("--gold", default=None,
                   help="JSON {episode_id: label}; default: gold_target_state.expected_final_label")
    p.add_argument("--conditions", nargs="*", default=None, choices=sorted(CONDITIONS))
    p.add_argument("--allow-oracle", action="store_true")
    p.set_defaults(func=cmd_contestation_run)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
