from __future__ import annotations

import math
import random
from typing import Any, Callable, Sequence


def _not_applicable(reason: str, **extra: Any) -> dict[str, Any]:
    return {"value": None, "status": "N/A", "reason": reason, **extra}


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def stdev(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def seed_summary(values: Sequence[float]) -> dict[str, Any]:
    """Across genuine repeated seeds. Deterministic duplicates are not
    independent evidence; callers must not pass them here."""
    if not values:
        return _not_applicable("no seed values")
    return {
        "mean": mean(values),
        "stdev": stdev(values),
        "n_seeds": len(values),
        "values": list(values),
    }


def bootstrap_ci(
    per_case_values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = mean,
    resamples: int = 10_000,
    seed: int = 20260101,
    confidence_level: float = 0.95,
    strata: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Case bootstrap CI, optionally stratified (resampling within strata)."""
    n = len(per_case_values)
    if n == 0:
        return _not_applicable("no cases", n_eligible=0)
    if strata is not None and len(strata) != n:
        raise ValueError("strata must align with per_case_values")
    rng = random.Random(seed)
    groups: dict[Any, list[float]] = {}
    if strata is None:
        groups[None] = list(per_case_values)
    else:
        for value, stratum in zip(per_case_values, strata):
            groups.setdefault(stratum, []).append(value)
    point = statistic(per_case_values)
    samples = []
    for _ in range(resamples):
        resample: list[float] = []
        for members in groups.values():
            resample.extend(rng.choice(members) for _ in members)
        samples.append(statistic(resample))
    samples.sort()
    alpha = (1.0 - confidence_level) / 2.0
    lo = samples[max(0, int(math.floor(alpha * resamples)))]
    hi = samples[min(resamples - 1, int(math.ceil((1.0 - alpha) * resamples)) - 1)]
    return {
        "value": point,
        "ci_low": lo,
        "ci_high": hi,
        "confidence_level": confidence_level,
        "resamples": resamples,
        "n_eligible": n,
        "stratified": strata is not None,
        "status": "OK",
    }


def cluster_bootstrap_ci(
    rows: Sequence[dict[str, Any]],
    statistic: Callable[[list[dict[str, Any]]], float | None],
    cluster_key: str,
    resamples: int = 10_000,
    seed: int = 20260101,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Percentile CI from resampling whole clusters (e.g. CTR source cases)
    with replacement, keeping every row of a drawn cluster."""
    clusters: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        clusters.setdefault(row[cluster_key], []).append(row)
    point = statistic(list(rows))
    if point is None:
        return _not_applicable("statistic undefined on the observed rows")
    rng = random.Random(seed)
    keys = sorted(clusters, key=str)
    samples = []
    for _ in range(resamples):
        drawn = [row for key in rng.choices(keys, k=len(keys)) for row in clusters[key]]
        value = statistic(drawn)
        if value is not None:
            samples.append(value)
    samples.sort()
    alpha = (1.0 - confidence_level) / 2.0
    n = len(samples)
    return {
        "value": point,
        "ci_low": samples[max(0, int(math.floor(alpha * n)))],
        "ci_high": samples[min(n - 1, int(math.ceil((1.0 - alpha) * n)) - 1)],
        "confidence_level": confidence_level,
        "resamples": resamples,
        "n_defined_resamples": n,
        "n_clusters": len(keys),
        "status": "OK",
    }


def wilson_interval(successes: int, n: int, confidence_level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    z = _z_quantile(1.0 - (1.0 - confidence_level) / 2.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def two_proportion_z_test(successes_a: int, n_a: int, successes_b: int, n_b: int) -> dict[str, float]:
    """Unpaired two-sided z-test of two proportions with the pooled variance."""
    p_a, p_b = successes_a / n_a, successes_b / n_b
    pooled = (successes_a + successes_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_a - p_b) / se if se else 0.0
    return {"z": z, "p_value": math.erfc(abs(z) / math.sqrt(2.0))}


def worst_case_mcnemar_bound(errors_a: int, errors_b: int) -> dict[str, float]:
    """McNemar test (continuity-corrected) under the least favourable pairing
    of two systems evaluated on the same cases: their errors are disjoint, so
    every error of one system is a case the other gets right. Any actual
    pairing gives a p-value no larger than this bound."""
    b, c = errors_b, errors_a
    if b + c == 0:
        return {"chi2": 0.0, "p_value": 1.0, "n_discordant": 0}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c) if abs(b - c) > 1 else 0.0
    return {"chi2": chi2, "p_value": math.erfc(math.sqrt(chi2 / 2.0)), "n_discordant": b + c}


def _z_quantile(q: float) -> float:
    """Standard normal quantile by bisection on the CDF."""
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _phi(mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def paired_bootstrap_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = mean,
    resamples: int = 10_000,
    seed: int = 20260101,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Paired case-bootstrap for the delta statistic(b) - statistic(a)."""
    if len(values_a) != len(values_b):
        return _not_applicable(
            "paired samples misaligned",
            n_a=len(values_a), n_b=len(values_b),
        )
    n = len(values_a)
    if n == 0:
        return _not_applicable("no paired cases", n_eligible=0)
    rng = random.Random(seed)
    pairs = list(zip(values_a, values_b))
    observed = statistic(values_b) - statistic(values_a)
    deltas = []
    at_least_as_extreme = 0
    for _ in range(resamples):
        resample = [rng.choice(pairs) for _ in range(n)]
        delta = statistic([b for _, b in resample]) - statistic([a for a, _ in resample])
        deltas.append(delta)
        # Sign-flip evidence: proportion of resampled deltas crossing zero.
        if (observed >= 0 and delta <= 0) or (observed < 0 and delta >= 0):
            at_least_as_extreme += 1
    deltas.sort()
    alpha = (1.0 - confidence_level) / 2.0
    lo = deltas[max(0, int(math.floor(alpha * resamples)))]
    hi = deltas[min(resamples - 1, int(math.ceil((1.0 - alpha) * resamples)) - 1)]
    p_value = min(1.0, 2.0 * at_least_as_extreme / resamples)
    return {
        "delta": observed,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_value,
        "resamples": resamples,
        "n_pairs": n,
        "status": "OK",
    }


def mcnemar_test(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, Any]:
    """Exact binomial McNemar test on paired correctness."""
    if len(correct_a) != len(correct_b):
        return _not_applicable("paired samples misaligned")
    if not correct_a:
        return _not_applicable("no paired cases", n_eligible=0)
    b = sum(1 for a, bb in zip(correct_a, correct_b) if a and not bb)
    c = sum(1 for a, bb in zip(correct_a, correct_b) if not a and bb)
    n = b + c
    if n == 0:
        return {
            "p_value": 1.0, "b_only_a_correct": 0, "c_only_b_correct": 0,
            "n_discordant": 0, "n_pairs": len(correct_a), "status": "OK",
            "note": "no discordant pairs",
        }
    k = min(b, c)
    tail = sum(_binom_pmf(n, i) for i in range(0, k + 1))
    p_value = min(1.0, 2.0 * tail)
    return {
        "p_value": p_value,
        "b_only_a_correct": b,
        "c_only_b_correct": c,
        "n_discordant": n,
        "n_pairs": len(correct_a),
        "status": "OK",
    }


def _binom_pmf(n: int, k: int, p: float = 0.5) -> float:
    return math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))


def holm_correction(p_values: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Holm step-down correction within one declared comparison family."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    m = len(ordered)
    adjusted: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(ordered):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[name] = {
            "p_value": p,
            "p_value_holm": running_max,
            "rank": rank + 1,
            "family_size": m,
        }
    return adjusted


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ------------------------------------------------------- agreement metrics


