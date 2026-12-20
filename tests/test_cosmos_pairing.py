from __future__ import annotations

import pytest

from scripts.prepare_cosmos import ConversionError, convert_records, load_records
from scripts.validate_datasets import validate_cosmos
from src.ingestion.cosmos_adapter import build_cosmos_case
from src.ingestion.cosmos_pairing import (
    PAIRING_LABEL_SOURCE,
    build_pairing_records,
    own_captions,
    pairing_label_error,
)
from src.utils.io import append_jsonl


def _rows(n, split="train", captions_per_image=2):
    return [
        {
            "case_id": f"cosmos_{split}_{i:03d}",
            "image_path": f"{split}/{i}.jpg",
            "split": split,
            "caption1": f"image {i} caption 0",
            "caption2": f"image {i} caption 1" if captions_per_image > 1 else None,
            "labeled": False,
        }
        for i in range(n)
    ]


def _captions_by_case(rows):
    return {row["case_id"]: set(own_captions(row)) for row in rows}


def test_labels_follow_the_pairing_rule():
    rows = _rows(20)
    records, summary = build_pairing_records(rows, seed=0)
    captions = _captions_by_case(rows)
    assert summary["records"] == 20
    assert summary["label_counts"] == {"0": 10, "1": 10}
    for record in records:
        own = captions[record["case_id"]]
        pair = {record["caption1"], record["caption2"]}
        assert record["label_source"] == PAIRING_LABEL_SOURCE
        assert "labeled" not in record
        if record["label"] == 0:
            # Two distinct captions of the same image.
            assert pair <= own and len(pair) == 2
            assert record["pairing"]["kind"] == "own_captions"
        else:
            # One own caption and one caption from a different image of the same split.
            donor = record["pairing"]["donor_case_id"]
            foreign = record[record["pairing"]["foreign_slot"]]
            assert donor != record["case_id"]
            assert foreign in captions[donor] and foreign not in own
            assert len(pair & own) == 1
        assert pairing_label_error(record) is None


def test_pairing_is_deterministic_for_a_seed():
    rows = _rows(30)
    first, _ = build_pairing_records(rows, seed=7)
    again, _ = build_pairing_records(list(reversed(rows)), seed=7)
    other, _ = build_pairing_records(rows, seed=8)
    assert first == again
    assert first != other


def test_images_with_fewer_than_two_distinct_captions_are_skipped():
    rows = _rows(4)
    rows[0]["caption2"] = None
    rows[1]["caption2"] = "  IMAGE 1   caption 0 "  # same text as caption1 up to case and spacing
    records, summary = build_pairing_records(rows, seed=0)
    assert summary["skipped_fewer_than_two_captions"] == 2
    assert {record["case_id"] for record in records} == {"cosmos_train_002", "cosmos_train_003"}


def test_foreign_caption_never_repeats_an_own_caption():
    rows = _rows(6)
    for row in rows:
        row["caption2"] = "shared caption"  # every image shares one caption
    records, _ = build_pairing_records(rows, seed=0, ooc_fraction=1.0)
    for record in records:
        assert record["caption1"] != record["caption2"]
        assert "shared caption" not in record[record["pairing"]["foreign_slot"]]


def test_test_split_is_never_paired(tmp_path):
    with pytest.raises(ValueError, match="test keeps official labels"):
        build_pairing_records(_rows(4, split="test"))
    with pytest.raises(ConversionError) as excinfo:
        convert_records([], "test", tmp_path, tmp_path / "out.jsonl", pairing_seed=0)
    assert excinfo.value.reason == "pairing_on_test"


def test_prepare_cosmos_writes_paired_records(tmp_path):
    rows = []
    for i in range(4):
        image = tmp_path / "val" / f"{i}.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"image")
        rows.append({
            "img_local_path": f"val/{i}.jpg",
            "articles": [{"caption": f"image {i} first"}, {"caption": f"image {i} second"}],
        })
    output = tmp_path / "val_paired.jsonl"
    summary = convert_records(rows, "val", tmp_path, output, pairing_seed=0)
    written = load_records(output)
    assert summary["pairing"]["label_counts"] == {"0": 2, "1": 2}
    assert sorted(row["label"] for row in written) == [0, 0, 1, 1]
    report = validate_cosmos(output, tmp_path, "val")
    assert report["ok"] is True
    assert report["label_distribution"] == {"0": 2, "1": 2}


def test_validation_rejects_labels_without_matching_provenance(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "0.jpg").write_bytes(b"img")
    record, _ = build_pairing_records(_rows(1), seed=0, ooc_fraction=0.0)
    tampered = {**record[0], "label": 1}  # label no longer matches the pairing kind
    metadata = tmp_path / "train.jsonl"
    append_jsonl(metadata, {**tampered, "image_path": "train/0.jpg"})
    report = validate_cosmos(metadata, tmp_path, "train")
    assert report["ok"] is False
    assert any("does not match its label" in error for error in report["errors"])


def test_pairing_provenance_is_not_model_input():
    records, _ = build_pairing_records(_rows(4), seed=0)
    bundle = build_cosmos_case(records[0], split="train")
    assert bundle.gold.gold_final_label is not None
    assert not {"label", "label_source", "pairing"} & set(bundle.input.extra)
