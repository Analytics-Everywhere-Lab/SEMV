from __future__ import annotations


DEFAULT_DECISION_BANDS = (0.30, 0.45, 0.55, 0.70)


class DecisionMapper:
    def __init__(self, bands: tuple[float, float, float, float] | None = None) -> None:
        self.bands = tuple(bands or DEFAULT_DECISION_BANDS)

    def map(self, score: float) -> tuple[str, float]:
        refuted, weakly_refuted, uncertain, weakly_supported = self.bands
        if score < refuted:
            decision = "refuted"
        elif score < weakly_refuted:
            decision = "weakly_refuted"
        elif score <= uncertain:
            decision = "uncertain"
        elif score <= weakly_supported:
            decision = "weakly_supported"
        else:
            decision = "supported"
        confidence = abs(score - 0.5) * 2.0
        if decision == "uncertain":
            centre = (weakly_refuted + uncertain) / 2.0
            half_width = (uncertain - weakly_refuted) / 2.0
            confidence = 1.0 - min(abs(score - centre) / half_width, 1.0)
        return decision, round(confidence, 4)

    def to_subclaim_report(self, claim, graph, arguments):
        from src.main import _top_arguments, _uncertainty_reason
        from src.schemas.report_schema import SubClaimReport

        decision, confidence = self.map(graph.claim_score)
        return SubClaimReport(
            claim_id=claim.claim_id,
            claim_type=claim.claim_type,
            statement=claim.statement,
            score=graph.claim_score,
            decision=decision,
            confidence=confidence,
            top_support_arguments=_top_arguments(arguments, "support"),
            top_attack_arguments=_top_arguments(arguments, "attack"),
            uncertainty_reason=_uncertainty_reason(arguments, graph.uncertainty_flags),
        )
