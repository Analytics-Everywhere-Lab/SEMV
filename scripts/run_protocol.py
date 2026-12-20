"""Build a frozen memory snapshot and evaluate it (train_memory_freeze_test),
or evaluate an existing snapshot (static)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.protocol_runner import run_protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/protocols/cosmos_memory.yaml")
    parser.add_argument("--protocol", choices=["train_memory_freeze_test", "static"], default=None,
                        help="Defaults to evaluation.protocol.name in the config.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--memory-policy", default=None,
                        help="Lifecycle policy of the memory ablation, e.g. episodic_plus_mu_vc_cr.")
    args = parser.parse_args()
    result = run_protocol(
        args.config, args.protocol, args.output_dir, memory_policy=args.memory_policy,
    )
    summary = {
        "protocol": result.get("protocol"),
        "snapshot_path": result.get("snapshot_path"),
        "state_hash": result.get("state_hash"),
        "runs": {
            name: {key: run.get(key) for key in ("accuracy", "macro_f1", "ece", "n_cases") if key in run}
            for name, run in (result.get("runs") or {}).items()
            if isinstance(run, dict)
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
