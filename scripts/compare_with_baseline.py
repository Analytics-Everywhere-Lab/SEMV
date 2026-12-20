"""Table 3 tests of each backbone against the strongest COSMOS baseline.

Per-record predictions of Tran et al. are unavailable, so each backbone is
compared with its reported accuracy (89.10% of 1,700, i.e. 1,515 correct):

- Wilson 95% interval of the accuracy,
- unpaired two-proportion z-test (pooled variance),
- McNemar under the least favourable pairing (disjoint errors), an upper
  bound on the paired p-value,
- Holm adjustment of both over the compared backbones.

Each --run is NAME=PATH, where PATH is a COSMOS test evaluation folder (the
one holding per_case_metrics.jsonl, e.g. <output-dir>/eval/cosmos_test of
run_protocol.py), or NAME=CORRECT/N.

    python scripts/compare_with_baseline.py \\
        --run Qwen3.6=data/outputs/memory/episodic_plus_mu_vc_cr/eval/cosmos_test \\
        --run Nemotron3=1560/1700
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.statistics import (  # noqa: E402
    holm_correction,
    two_proportion_z_test,
    wilson_interval,
    worst_case_mcnemar_bound,
)
from src.utils.io import read_jsonl, resolve_project_path, write_json  # noqa: E402


def load_counts(spec: str) -> tuple[str, int, int]:
    name, _, value = spec.partition("=")
    if not name or not value:
        raise ValueError(f"--run must be NAME=PATH or NAME=CORRECT/N, got {spec!r}")
    if "/" in value and all(part.isdigit() for part in value.split("/", 1)):
        correct, n = (int(part) for part in value.split("/", 1))
        return name, correct, n
    path = resolve_project_path(value)
    if path.is_dir():
        path = path / "per_case_metrics.jsonl"
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError(f"No per-case records in {path}")
    return name, sum(1 for row in rows if row.get("final_label_correct")), len(rows)


def compare(runs: list[tuple[str, int, int]], baseline_correct: int, baseline_n: int) -> dict:
    lo, hi = wilson_interval(baseline_correct, baseline_n)
    result = {
        "baseline": {"correct": baseline_correct, "n": baseline_n,
                     "accuracy": baseline_correct / baseline_n, "ci95": [lo, hi]},
        "runs": {},
    }
    z_p, mcnemar_p = {}, {}
    for name, correct, n in runs:
        lo, hi = wilson_interval(correct, n)
        z = two_proportion_z_test(correct, n, baseline_correct, baseline_n)
        bound = worst_case_mcnemar_bound(n - correct, baseline_n - baseline_correct) \
            if n == baseline_n else None
        result["runs"][name] = {
            "correct": correct, "n": n, "accuracy": correct / n, "ci95": [lo, hi],
            "z": z["z"], "p_z": z["p_value"],
            "p_mcnemar_worst_case": bound["p_value"] if bound else None,
        }
        z_p[name] = z["p_value"]
        if bound:
            mcnemar_p[name] = bound["p_value"]
    for name, row in holm_correction(z_p).items():
        result["runs"][name]["p_z_holm"] = row["p_value_holm"]
    for name, row in holm_correction(mcnemar_p).items():
        result["runs"][name]["p_mcnemar_worst_case_holm"] = row["p_value_holm"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="NAME=PATH or NAME=CORRECT/N")
    parser.add_argument("--baseline-correct", type=int, default=1515, help="Tran et al.: 89.10%% of 1,700")
    parser.add_argument("--baseline-n", type=int, default=1700)
    parser.add_argument("--output", default="data/outputs/table3_tests.json")
    args = parser.parse_args()

    result = compare([load_counts(spec) for spec in args.run], args.baseline_correct, args.baseline_n)
    write_json(resolve_project_path(args.output), result)
    base = result["baseline"]
    print(f"{'Run':<14}{'Acc.':>7}{'95% CI':>16}{'p':>8}{'p_Holm':>8}{'p_McN<=':>9}{'Holm':>7}")
    base_ci = "[{:.1f}, {:.1f}]".format(100 * base["ci95"][0], 100 * base["ci95"][1])
    print(f"{'Baseline':<14}{100 * base['accuracy']:>7.2f}{base_ci:>16}")
    for name, row in result["runs"].items():
        ci = f"[{100 * row['ci95'][0]:.1f}, {100 * row['ci95'][1]:.1f}]"
        mcn = row["p_mcnemar_worst_case"]
        mcn_holm = row.get("p_mcnemar_worst_case_holm")
        print(f"{name:<14}{100 * row['accuracy']:>7.2f}{ci:>16}{row['p_z']:>8.3f}{row['p_z_holm']:>8.3f}"
              f"{(f'{mcn:.3f}' if mcn is not None else 'n/a'):>9}"
              f"{(f'{mcn_holm:.3f}' if mcn_holm is not None else 'n/a'):>7}")
    print(f"\nWritten to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
