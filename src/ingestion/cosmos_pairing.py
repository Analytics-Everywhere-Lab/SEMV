"""Pairing rule that labels COSMOS train and validation records.

The official COSMOS release labels only the test split. For the train and
validation splits, each image with at least two distinct captions becomes one
two-caption record whose label follows from how the record is built:

* not out of context (label 0): the image with two of its own captions;
* out of context (label 1): the image with one of its own captions and one
  caption taken from a different image of the same split.

Foreign captions come only from the same split, so no caption crosses between
the memory-learning partition and the validation data. The rule is
deterministic for a given input and seed. Test records keep their official
labels and are never paired.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Any, Iterable

PAIRING_RULE = "cosmos_pairing_v1"
PAIRING_LABEL_SOURCE = "pairing_rule"
NOT_OUT_OF_CONTEXT = 0
OUT_OF_CONTEXT = 1
KIND_BY_LABEL = {NOT_OUT_OF_CONTEXT: "own_captions", OUT_OF_CONTEXT: "foreign_caption"}
MAX_DONOR_DRAWS = 100

# Converter fields replaced by the paired caption fields.
_DROPPED_FIELDS = ("caption1", "caption2", "article_captions", "labeled")


def _normalize(text: str) -> str:
    return " ".join(text.split())


def own_captions(row: dict[str, Any]) -> list[str]:
    """Distinct captions of one image, in source order.

    Captions that differ only in whitespace or case count once, so a
    not-out-of-context record never repeats the same caption.
    """
    candidates = row.get("article_captions") or [row.get("caption1"), row.get("caption2")]
    captions: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        text = _normalize(candidate)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            captions.append(text)
    return captions


def build_pairing_records(
    rows: Iterable[dict[str, Any]],
    *,
    seed: int = 0,
    ooc_fraction: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply the pairing rule to converted train or validation rows.

    ``rows`` are records written by ``scripts/prepare_cosmos.py`` for one
    split. Returns the labeled records, sorted by case ID, and a summary.
    """
    if not 0.0 <= ooc_fraction <= 1.0:
        raise ValueError("ooc_fraction must be between 0 and 1")
    rows = list(rows)
    splits = {str(row.get("split")) for row in rows}
    if "test" in splits:
        raise ValueError("The pairing rule applies to train and validation only; test keeps official labels")
    if len(splits) > 1:
        raise ValueError(f"The pairing rule takes one split at a time; found {sorted(splits)}")

    pool = [(row, own_captions(row)) for row in rows]
    eligible = sorted(
        ((row, captions) for row, captions in pool if len(captions) >= 2),
        key=lambda item: str(item[0]["case_id"]),
    )
    rng = random.Random(seed)
    order = list(range(len(eligible)))
    rng.shuffle(order)
    ooc_positions = set(order[:round(len(eligible) * ooc_fraction)])
    if ooc_positions and len(eligible) < 2:
        raise ValueError("An out-of-context record needs at least two eligible images")

    records: list[dict[str, Any]] = []
    no_donor: list[str] = []
    for index, (row, captions) in enumerate(eligible):
        if index in ooc_positions:
            record = _out_of_context_record(row, captions, eligible, index, rng, seed)
            if record is None:
                no_donor.append(str(row["case_id"]))
                continue
        else:
            record = _not_out_of_context_record(row, captions, rng, seed)
        records.append(record)

    label_counts = Counter(record["label"] for record in records)
    summary = {
        "rule": PAIRING_RULE,
        "seed": seed,
        "ooc_fraction": ooc_fraction,
        "input_records": len(rows),
        "eligible_images": len(eligible),
        "skipped_fewer_than_two_captions": len(rows) - len(eligible),
        "skipped_no_donor": len(no_donor),
        "records": len(records),
        "label_counts": {str(label): label_counts[label] for label in sorted(label_counts)},
    }
    return records, summary


def _base_record(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in _DROPPED_FIELDS}


def _not_out_of_context_record(
    row: dict[str, Any], captions: list[str], rng: random.Random, seed: int,
) -> dict[str, Any]:
    caption_1, caption_2 = rng.sample(captions, 2)
    return {
        **_base_record(row),
        "caption1": caption_1,
        "caption2": caption_2,
        "label": NOT_OUT_OF_CONTEXT,
        "label_source": PAIRING_LABEL_SOURCE,
        "pairing": {
            "rule": PAIRING_RULE,
            "seed": seed,
            "kind": KIND_BY_LABEL[NOT_OUT_OF_CONTEXT],
            "foreign_slot": None,
            "donor_case_id": None,
        },
    }


def _out_of_context_record(
    row: dict[str, Any],
    captions: list[str],
    eligible: list[tuple[dict[str, Any], list[str]]],
    index: int,
    rng: random.Random,
    seed: int,
) -> dict[str, Any] | None:
    own = rng.choice(captions)
    own_keys = {caption.casefold() for caption in captions}
    for _ in range(MAX_DONOR_DRAWS):
        donor_index = rng.randrange(len(eligible) - 1)
        if donor_index >= index:
            donor_index += 1
        donor, donor_captions = eligible[donor_index]
        if donor.get("image_path") == row.get("image_path"):
            continue
        foreign = rng.choice(donor_captions)
        if foreign.casefold() in own_keys:
            continue
        foreign_slot = rng.choice(("caption1", "caption2"))
        caption_1, caption_2 = (foreign, own) if foreign_slot == "caption1" else (own, foreign)
        return {
            **_base_record(row),
            "caption1": caption_1,
            "caption2": caption_2,
            "label": OUT_OF_CONTEXT,
            "label_source": PAIRING_LABEL_SOURCE,
            "pairing": {
                "rule": PAIRING_RULE,
                "seed": seed,
                "kind": KIND_BY_LABEL[OUT_OF_CONTEXT],
                "foreign_slot": foreign_slot,
                "donor_case_id": str(donor["case_id"]),
            },
        }
    return None


def pairing_label_error(row: dict[str, Any]) -> str | None:
    """Return why a labeled train or validation row breaks the rule, or None."""
    if row.get("label_source") != PAIRING_LABEL_SOURCE:
        return "carries a label that was not built by the pairing rule"
    label = row.get("label")
    if label not in KIND_BY_LABEL or isinstance(label, bool):
        return f"has pairing label {label!r}; expected 0 or 1"
    pairing = row.get("pairing")
    if not isinstance(pairing, dict) or pairing.get("kind") != KIND_BY_LABEL[label]:
        return "has pairing provenance that does not match its label"
    if row.get("caption2") is None:
        return "has a pairing label but no second caption"
    return None
