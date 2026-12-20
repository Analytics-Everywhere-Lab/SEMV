from __future__ import annotations

import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import requests

from src.reporting.markdown_renderer import MarkdownRenderer
from src.retrieval.free_web_search import FreeWebSearch
from src.retrieval.gdelt_search import GDELTSearch
from src.retrieval.geolocation_candidate_extractor import GeolocationCandidateExtractor
from src.schemas.claim_schema import ResearchPlan, SubClaim
from src.schemas.evidence_schema import EvidenceGraph
from src.schemas.report_schema import VerificationReport
from src.utils.diagnostics import (
    blocked_request_events,
    diagnostic_events,
    record_blocked_request,
    record_fallback,
    start_diagnostics,
    submit_in_context,
)
from src.utils.llm_client import VLLMOpenAIClient


def _response(status: int, url: str = "https://site.test/page") -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.url = url
    return response


def _http_error(status: int) -> requests.HTTPError:
    return requests.HTTPError(f"{status} error", response=_response(status))


def _claim() -> SubClaim:
    return SubClaim(claim_id="c1", claim_type="what", statement="What happened in this video?")


def test_worker_threads_record_into_the_case_diagnostics():
    start_diagnostics("case-1")
    with ThreadPoolExecutor(max_workers=2) as executor:
        lost = executor.submit(record_fallback, "plain_submit", RuntimeError("x"), "fallback")
        kept = [
            submit_in_context(executor, record_fallback, "in_context", RuntimeError("x"), "fallback")
            for _ in range(3)
        ]
        blocked = submit_in_context(executor, record_blocked_request, "svc", exception=_http_error(429))
        for future in [lost, *kept, blocked]:
            future.result()

    components = [event["component"] for event in diagnostic_events()]
    assert components == ["in_context"] * 3
    assert [(event["service"], event["case_id"]) for event in blocked_request_events()] == [("svc", "case-1")]


def test_only_refusals_count_as_blocked():
    start_diagnostics("case-1")

    class RatelimitException(Exception):
        pass

    assert record_blocked_request("svc", exception=_http_error(404)) is None
    assert record_blocked_request("svc", exception=json.JSONDecodeError("x", "", 0)) is None
    assert record_blocked_request("svc", exception=TimeoutError("slow")) is None
    assert record_blocked_request("svc", exception=_http_error(403))["reason"] == "http_403"
    assert record_blocked_request("svc", exception=RatelimitException())["reason"] == "rate_limited"
    assert record_blocked_request("svc", status=451)["http_status"] == 451
    assert [event["reason"] for event in blocked_request_events()] == ["http_403", "rate_limited", "http_451"]


def test_fallback_events_keep_the_http_status():
    start_diagnostics("case-1")
    record_fallback("svc", _http_error(403), "fallback")
    record_fallback("svc", RuntimeError("x"), "fallback")
    assert [event.get("http_status") for event in diagnostic_events()] == [403, None]


def test_gdelt_records_rate_limits_and_skipped_claims():
    start_diagnostics("case-1")
    search = GDELTSearch(
        config={
            "retrieval": {
                "gdelt_search_enabled": True,
                "gdelt_cache_enabled": False,
                "gdelt_fetch_full_articles": False,
                "gdelt_min_interval_sec": 0,
                "gdelt_max_retries": 1,
                "gdelt_backoff_base_sec": 0,
            }
        }
    )
    rate_limited = MagicMock()
    rate_limited.status_code = 429
    rate_limited.headers = {}

    with patch("requests.get", return_value=rate_limited), patch("random.uniform", return_value=0.0):
        search.search(_claim(), ResearchPlan(claim_id="c1"), queries=["protest in Dhaka July 2024"])
    search.search(_claim(), ResearchPlan(claim_id="c1"), queries=["protest in Dhaka July 2024"])

    events = blocked_request_events()
    assert [(event["reason"], event["outcome"]) for event in events] == [
        ("http_429", "retried"),
        ("http_429", "gave_up"),
        ("skipped_after_rate_limit", "claim_skipped"),
    ]
    assert {event["claim_id"] for event in events} == {"c1"}
    assert "protest in Dhaka July 2024" in events[0]["query"]


def test_free_web_search_records_refused_page_fetch(monkeypatch):
    start_diagnostics("case-1")

    class FakeDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def text(self, query, max_results):
            return [{"href": "https://blocked.test/article", "title": "Title", "body": "Snippet text"}]

    monkeypatch.setitem(sys.modules, "duckduckgo_search", types.SimpleNamespace(DDGS=FakeDDGS))
    search = FreeWebSearch(config={"retrieval": {"free_web_search_enabled": True, "web_image_compare_enabled": False}})

    def refuse(url, timeout=10.0):
        raise _http_error(403)

    monkeypatch.setattr(search.extractor, "extract", refuse)
    items = search.search(_claim(), ResearchPlan(claim_id="c1"), queries=["some query"])

    assert items[0].content == "Snippet text"
    [event] = blocked_request_events()
    assert event["service"] == "web_page_fetch"
    assert event["reason"] == "http_403"
    assert event["target"] == "https://blocked.test/article"
    assert event["outcome"] == "kept_search_snippet"
    assert event["claim_id"] == "c1"


def test_refused_geocoding_is_recorded_and_not_cached(monkeypatch, tmp_path):
    start_diagnostics("case-1")
    cache_path = tmp_path / "geo.json"
    extractor = GeolocationCandidateExtractor(
        {"retrieval": {"geocoding_cache_path": str(cache_path), "geocoding_rate_limit_sec": 0}}
    )
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: _response(429))

    assert extractor._geocode("Gaza") is None
    assert not cache_path.exists() or "Gaza" not in json.loads(cache_path.read_text())
    [event] = blocked_request_events()
    assert (event["service"], event["reason"], event["target"]) == ("nominatim_geocoding", "http_429", "Gaza")


def test_llm_gateway_refusal_is_recorded_without_credentials(monkeypatch, tmp_path):
    start_diagnostics("case-1")
    client = VLLMOpenAIClient(
        env_path=str(tmp_path / "missing.env"),
        settings={"base_url": "https://gateway.test/v1", "model": "test-model"},
    )
    monkeypatch.setattr("requests.post", lambda *args, **kwargs: _response(401, "https://gateway.test/v1/chat/completions"))

    try:
        client.generate("hello")
    except requests.HTTPError:
        pass
    else:
        raise AssertionError("expected the 401 to propagate")

    [event] = blocked_request_events()
    assert (event["service"], event["http_status"], event["target"]) == ("llm_gateway", 401, "gateway.test")
    assert "Bearer" not in json.dumps(event)


def _report(**metadata) -> VerificationReport:
    return VerificationReport(
        case_id="c1",
        final_status="uncertain",
        final_confidence=0.5,
        evidence=[],
        evidence_graph=EvidenceGraph(),
        metadata=metadata,
    )


def test_report_lists_blocked_requests():
    events = [
        {"service": "gdelt", "reason": "http_429", "claim_id": "c1_main", "query": "(SNN event)", "outcome": "retried"},
        {"service": "gdelt", "reason": "http_429", "claim_id": "c1_main", "query": "(SNN event)", "outcome": "gave_up"},
        {"service": "gdelt", "reason": "skipped_after_rate_limit", "claim_id": "c1_where", "outcome": "claim_skipped"},
        {
            "service": "web_page_fetch",
            "reason": "http_403",
            "claim_id": "c1_main",
            "target": "https://www.bestrecipes.com.au/recipes/x",
            "outcome": "kept_search_snippet",
        },
    ]
    markdown = MarkdownRenderer().render(_report(blocked_requests=events))

    assert "## External Request Disclaimer" in markdown
    assert markdown.index("## External Request Disclaimer") < markdown.index("## Subclaim Verification Table")
    assert "refused 3 request(s)" in markdown
    assert "1 further request(s) were skipped" in markdown
    assert "| gdelt | 2 | http_429 | c1_main | retried, gave_up | (SNN event) |" in markdown
    assert "| web_page_fetch | 1 | http_403 | c1_main | kept_search_snippet | www.bestrecipes.com.au |" in markdown


def test_report_says_when_nothing_was_blocked():
    assert "No external service refused a request" in MarkdownRenderer().render(_report(blocked_requests=[]))
    assert "## External Request Disclaimer" not in MarkdownRenderer().render(_report())
