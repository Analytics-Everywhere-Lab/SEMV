#!/usr/bin/env python3
"""Required preflight validation for MV2026 and COSMOS datasets.

Validates case discovery, ID uniqueness, media/label integrity, and official
COSMOS test pair structure. Reports observed counts and fails on unexplained
loss rather than hardcoding expected counts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.cosmos_pairing import pairing_label_error
from src.utils.io import read_json_lenient, read_jsonl, resolve_project_path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_mv2026(raw_root: Path, split: str | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {"dataset": "mv2026", "split": split, "errors": [], "warnings": []}
    if not raw_root.exists():
        report["errors"].append(f"MV2026 raw root missing: {raw_root}")
        report["ok"] = False
        return report

    case_dirs = _discover_mv2026_cases(raw_root)
    report["n_cases"] = len(case_dirs)
    if not case_dirs:
        report["errors"].append(f"No MV2026 cases discovered under {raw_root}")

    case_ids: Counter[str] = Counter()
    media_hashes: dict[str, str] = {}
    gold_available = 0
    label_distribution: Counter[str] = Counter()
    for case_dir in case_dirs:
        case_id = case_dir.name
        case_ids[case_id] += 1
        input_dir = case_dir / "input"
        input_jsons = list(input_dir.glob("*.json")) if input_dir.exists() else []
        if not input_jsons:
            report["errors"].append(f"Case {case_id} has no input JSON")
            continue
        try:
            read_json_lenient(input_jsons[0])
        except (OSError, json.JSONDecodeError) as exc:
            report["errors"].append(f"Case {case_id} input JSON unreadable: {exc}")
        gold_report = case_dir / "output" / "report.md"
        if gold_report.exists():
            gold_available += 1
        media_dir = input_dir / "media"
        if media_dir.exists():
            for media in media_dir.rglob("*"):
                if media.is_file():
                    digest = _sha256_file(media)
                    if digest in media_hashes and media_hashes[digest] != case_id:
                        report["warnings"].append(
                            f"Duplicate media hash across cases {media_hashes[digest]} and {case_id}"
                        )
                    media_hashes.setdefault(digest, case_id)

    duplicates = [cid for cid, count in case_ids.items() if count > 1]
    if duplicates:
        report["errors"].append(f"Duplicate MV2026 case IDs: {duplicates}")

    report["n_gold_available"] = gold_available
    report["label_distribution"] = dict(label_distribution)
    report["hidden_test"] = split == "test"
    if split == "test":
        report["warnings"].append(
            "Hidden test split: submission predictions only, no local metrics."
        )
    report["ok"] = not report["errors"]
    return report


def _discover_mv2026_cases(root: Path) -> list[Path]:
    if (root / "input").is_dir() and any((root / "input").glob("*.json")):
        return [root]
    return sorted(
        {
            input_dir.parent
            for input_dir in root.rglob("input")
            if input_dir.is_dir() and any(input_dir.glob("*.json"))
        }
    )


def validate_cosmos(metadata: Path, image_root: Path, split: str) -> dict[str, Any]:
    report: dict[str, Any] = {"dataset": "cosmos", "split": split, "errors": [], "warnings": []}
    if not metadata.exists():
        report["errors"].append(f"COSMOS metadata missing: {metadata}")
        report["ok"] = False
        return report
    rows = read_jsonl(metadata)
    report["n_rows"] = len(rows)
    if not rows:
        report["errors"].append(f"No COSMOS rows in {metadata}")

    case_ids: Counter[str] = Counter()
    missing_images = 0
    label_distribution: Counter[str] = Counter()
    two_caption = 0
    for row in rows:
        case_id = str(row.get("case_id") or "")
        case_ids[case_id] += 1
        image_path = row.get("image_path")
        if image_path:
            resolved = image_root / image_path
            if not resolved.exists():
                missing_images += 1
        if row.get("caption2") is not None:
            two_caption += 1
        if split == "test":
            label = row.get("label")
            if label is None and isinstance(row.get("original_annotation"), dict):
                label = row["original_annotation"].get("context_label")
            if label is None:
                report["errors"].append(
                    f"Test case {case_id} has no official OOC label"
                )
            else:
                label_distribution[str(label)] += 1
        elif "label" in row:
            # Train/val have no official labels; only pairing-rule labels are allowed.
            problem = pairing_label_error(row)
            if problem:
                report["errors"].append(f"{split} case {case_id} {problem}")
            else:
                label_distribution[str(row["label"])] += 1

    duplicates = [cid for cid, count in case_ids.items() if count > 1]
    if duplicates:
        report["errors"].append(f"Duplicate COSMOS case IDs: {duplicates[:10]}")

    report["n_two_caption_cases"] = two_caption
    report["n_missing_images"] = missing_images
    report["label_distribution"] = dict(label_distribution)
    if split == "test" and two_caption != len(rows):
        report["errors"].append(
            f"Official test requires two captions per case: {two_caption}/{len(rows)}"
        )
    if missing_images:
        report["warnings"].append(f"{missing_images} COSMOS images not found under {image_root}")
    report["ok"] = not report["errors"]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mv2026-root", default="data/raw/mv2026")
    parser.add_argument("--mv2026-split", default="validation")
    parser.add_argument("--cosmos-metadata", default="data/raw/cosmos/test.jsonl")
    parser.add_argument("--cosmos-image-root", default="data/raw/cosmos")
    parser.add_argument("--cosmos-split", default="test")
    parser.add_argument("--skip-mv2026", action="store_true")
    parser.add_argument("--skip-cosmos", action="store_true")
    args = parser.parse_args()

    reports = []
    if not args.skip_mv2026:
        reports.append(validate_mv2026(
            resolve_project_path(args.mv2026_root), args.mv2026_split,
        ))
    if not args.skip_cosmos:
        reports.append(validate_cosmos(
            resolve_project_path(args.cosmos_metadata),
            resolve_project_path(args.cosmos_image_root),
            args.cosmos_split,
        ))
    print(json.dumps(reports, indent=2))
    return 0 if all(r.get("ok") for r in reports) else 2


if __name__ == "__main__":
    raise SystemExit(main())
