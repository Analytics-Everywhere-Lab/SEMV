"""Duplicate audit of Sec. 5.2 (Leakage Control): compare every COSMOS test record with the
memory-learning partition and the local retrieval index.

Images are compared by SHA-256 and perceptual hash (Hamming distance), captions
by a normalized fingerprint (NFKC, lower case, punctuation and extra spaces
removed). Writes counts and flagged test case IDs as JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import read_json, read_jsonl, write_json


def caption_fingerprint(text: str | None) -> str | None:
    text = unicodedata.normalize("NFKC", (text or "").lower())
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("P"))
    text = " ".join(text.split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None


def cosmos_item(row: dict, image_root: Path) -> dict:
    import imagehash
    from PIL import Image

    path = image_root / row["image_path"]
    with Image.open(path) as image:
        phash = int(str(imagehash.phash(image)), 16)
    captions = {caption_fingerprint(row.get(key)) for key in ("caption1", "caption2")}
    return {
        "case_id": str(row["case_id"]),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "phash": phash,
        "captions": captions - {None},
    }


def index_item(row: dict) -> dict:
    return {
        "case_id": str(row.get("case_id")),
        "sha256": row.get("sha256"),
        "phash": int(row["phash"], 16) if row.get("phash") else None,
        "captions": set(),
    }


def compare(queries: list[dict], references: list[dict], thresholds: tuple[int, ...]) -> dict:
    flagged: dict[str, set[str]] = {"sha256": set(), "caption": set()}
    flagged.update({f"phash<={t}": set() for t in thresholds})
    ref_sha = {ref["sha256"] for ref in references if ref["sha256"]}
    ref_captions = set().union(*(ref["captions"] for ref in references)) if references else set()
    ref_phash = [ref["phash"] for ref in references if ref["phash"] is not None]
    for query in queries:
        if query["sha256"] in ref_sha:
            flagged["sha256"].add(query["case_id"])
        if query["captions"] & ref_captions:
            flagged["caption"].add(query["case_id"])
        if ref_phash:
            nearest = min((query["phash"] ^ phash).bit_count() for phash in ref_phash)
            for t in thresholds:
                if nearest <= t:
                    flagged[f"phash<={t}"].add(query["case_id"])
    union = set().union(*flagged.values())
    return {
        "queries": len(queries),
        "references": len(references),
        "counts": {key: len(ids) for key, ids in flagged.items()},
        "flagged_case_ids": {key: sorted(ids) for key, ids in flagged.items()},
        "n_flagged": len(union),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", default="data/raw/cosmos/test.jsonl")
    parser.add_argument("--learning", default="data/raw/cosmos/train_paired.jsonl")
    parser.add_argument("--learning-manifest", default="data/splits/memory_stability_1200.json")
    parser.add_argument("--image-root", default="data/raw/cosmos")
    parser.add_argument("--index", default="data/visual_index/assets.jsonl",
                        help="Local retrieval index (skipped when missing).")
    parser.add_argument("--phash-thresholds", type=int, nargs="+", default=[4, 10])
    parser.add_argument("--output", default="data/outputs/audit/leakage_audit.json")
    args = parser.parse_args()

    image_root = Path(args.image_root)
    thresholds = tuple(args.phash_thresholds)
    test = [cosmos_item(row, image_root) for row in read_jsonl(args.test)]
    learning_ids = set(read_json(args.learning_manifest)["case_ids"])
    learning = [
        cosmos_item(row, image_root) for row in read_jsonl(args.learning)
        if str(row["case_id"]) in learning_ids
    ]
    if len(learning) != len(learning_ids):
        raise SystemExit(f"Found {len(learning)} of {len(learning_ids)} memory-learning cases in {args.learning}")
    results = {"test_vs_memory_learning": compare(test, learning, thresholds)}
    if Path(args.index).exists():
        index = [index_item(row) for row in read_jsonl(args.index)]
        results["test_vs_retrieval_index"] = compare(test, index, thresholds)
    write_json(args.output, results)
    print(json.dumps({name: {k: v for k, v in r.items() if k != "flagged_case_ids"}
                      for name, r in results.items()}, indent=2))


if __name__ == "__main__":
    main()
