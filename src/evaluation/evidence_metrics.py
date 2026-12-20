from __future__ import annotations



def url_f1(pred_urls: set[str], gold_urls: set[str]) -> dict:
    if not pred_urls and not gold_urls:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = len(pred_urls & gold_urls)
    precision = tp / len(pred_urls) if pred_urls else 0.0
    recall = tp / len(gold_urls) if gold_urls else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


