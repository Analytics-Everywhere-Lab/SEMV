from __future__ import annotations

from scripts.validate_datasets import validate_cosmos, validate_mv2026
from src.utils.io import append_jsonl, write_json


def _make_mv2026_case(root, case_id, gold=True, malformed=False):
    case_dir = root / case_id
    (case_dir / "input").mkdir(parents=True, exist_ok=True)
    text = '{"title": "t", "caption": "c"' + ("," if malformed else "") + "}"
    (case_dir / "input" / f"{case_id}.json").write_text(text, encoding="utf-8")
    if gold:
        (case_dir / "output").mkdir(parents=True, exist_ok=True)
        (case_dir / "output" / "report.md").write_text("# gold", encoding="utf-8")


def test_mv2026_validation_reports_counts(tmp_path):
    _make_mv2026_case(tmp_path, "ID1")
    _make_mv2026_case(tmp_path, "ID2", gold=False)
    report = validate_mv2026(tmp_path, split="validation")
    assert report["ok"] is True
    assert report["n_cases"] == 2
    assert report["n_gold_available"] == 1


def test_mv2026_tolerates_trailing_comma(tmp_path):
    _make_mv2026_case(tmp_path, "ID1", malformed=True)
    report = validate_mv2026(tmp_path, split="validation")
    assert report["ok"] is True


def test_cosmos_test_requires_two_captions_and_label(tmp_path):
    image_root = tmp_path
    (image_root / "test").mkdir(parents=True, exist_ok=True)
    (image_root / "test" / "0.jpg").write_bytes(b"img")
    metadata = tmp_path / "test.jsonl"
    write_json(metadata.with_suffix(".tmp"), {})  # noop to ensure dir
    append_jsonl(metadata, {
        "case_id": "cosmos_test_0", "image_path": "test/0.jpg",
        "caption1": "a", "caption2": "b", "split": "test",
        "original_annotation": {"context_label": 1},
    })
    report = validate_cosmos(metadata, image_root, "test")
    assert report["ok"] is True
    assert report["n_two_caption_cases"] == 1
    assert report["label_distribution"] == {"1": 1}


def test_cosmos_train_must_not_carry_label(tmp_path):
    image_root = tmp_path
    (image_root / "train").mkdir(parents=True, exist_ok=True)
    (image_root / "train" / "0.jpg").write_bytes(b"img")
    metadata = tmp_path / "train.jsonl"
    append_jsonl(metadata, {
        "case_id": "cosmos_train_0", "image_path": "train/0.jpg",
        "caption1": "a", "split": "train", "label": 1,
    })
    report = validate_cosmos(metadata, image_root, "train")
    assert report["ok"] is False
    assert any("not built by the pairing rule" in e for e in report["errors"])
