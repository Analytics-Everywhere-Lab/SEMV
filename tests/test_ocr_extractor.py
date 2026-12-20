from __future__ import annotations

from PIL import Image

from src.processing.ocr_extractor import OCRExtractor, _OCRRegion, _OCRRoute, _PaddleOCRRouter


def test_ocr_extractor_with_mock_reader(tmp_path, monkeypatch):
    image = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64)).save(image)
    class Reader:
        def readtext(self, path):
            return [([[0,0],[10,0],[10,10],[0,10]], "Halifax", 0.9)]
    extractor = OCRExtractor({"media": {"enable_ocr_adapter": True, "ocr_engine": "paddleocr"}})
    monkeypatch.setattr(extractor, "_get_reader", lambda: Reader())
    items = extractor.extract(image_paths=[image], case_id="c")
    assert items[0].source_type == "ocr"
    assert "Halifax" in items[0].content
    assert items[0].bbox == [0.0, 0.0, 10.0, 10.0]
    assert items[0].provenance.retrieval_method == "paddleocr_ppocrv5"


def test_ocr_extractor_returns_empty_evidence_for_no_text(tmp_path, monkeypatch):
    image = tmp_path / "empty.jpg"
    Image.new("RGB", (64, 64)).save(image)

    class Reader:
        def readtext(self, path):
            return []

    extractor = OCRExtractor({"media": {"enable_ocr_adapter": True, "ocr_engine": "paddleocr"}})
    monkeypatch.setattr(extractor, "_get_reader", lambda: Reader())
    assert extractor.extract(image_paths=[image], case_id="c") == []


def test_ocr_extractor_filters_low_confidence_regions(tmp_path, monkeypatch):
    image = tmp_path / "low-confidence.jpg"
    Image.new("RGB", (64, 64)).save(image)

    class Reader:
        def readtext(self, path):
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "guess", 0.29)]

    extractor = OCRExtractor(
        {"media": {"enable_ocr_adapter": True, "ocr_engine": "paddleocr", "ocr_min_confidence": 0.30}}
    )
    monkeypatch.setattr(extractor, "_get_reader", lambda: Reader())
    assert extractor.extract(image_paths=[image], case_id="c") == []


def test_ocr_extractor_runtime_failure_is_uncertainty(tmp_path, monkeypatch):
    image = tmp_path / "failure.jpg"
    Image.new("RGB", (64, 64)).save(image)

    class Reader:
        def readtext(self, path):
            raise RuntimeError("backend failed")

    extractor = OCRExtractor({"media": {"enable_ocr_adapter": True, "ocr_engine": "paddleocr"}})
    monkeypatch.setattr(extractor, "_get_reader", lambda: Reader())
    items = extractor.extract(image_paths=[image], case_id="c")
    assert items[0].source_type == "synthetic_uncertainty"
    assert items[0].uncertainty_flags == ["ocr_failed:RuntimeError"]


def test_ppocrv5_routes_cover_required_language_families():
    expected_routes = {
        "en": "english",
        "fr": "latin",
        "de": "latin",
        "es": "latin",
        "pt": "latin",
        "it": "latin",
        "vi": "latin",
        "id": "latin",
        "ms": "latin",
        "ch": "cjk",
        "japan": "cjk",
        "korean": "korean",
        "ar": "arabic",
        "ru": "cyrillic",
    }
    for language, route_name in expected_routes.items():
        routes = _PaddleOCRRouter._select_routes(language)
        assert len(routes) == 1
        assert routes[0].name == route_name
        assert "PP-OCRv5" in routes[0].recognition_model


def test_ppocrv5_current_result_shape_is_parsed():
    router = object.__new__(_PaddleOCRRouter)
    router.min_confidence = 0.30
    route = _OCRRoute("cyrillic", "ru", "cyrillic_PP-OCRv5_mobile_rec")
    results = [
        {
            "res": {
                "rec_texts": ["Москва", "discard"],
                "rec_scores": [0.91, 0.10],
                "rec_polys": [
                    [[1, 2], [11, 2], [11, 12], [1, 12]],
                    [[20, 2], [30, 2], [30, 12], [20, 12]],
                ],
            }
        }
    ]
    regions = router._parse_results(results, route)
    assert regions == [
        _OCRRegion(
            bbox=[[1.0, 2.0], [11.0, 2.0], [11.0, 12.0], [1.0, 12.0]],
            text="Москва",
            confidence=0.91,
            route="cyrillic",
            language="ru",
            recognition_model="cyrillic_PP-OCRv5_mobile_rec",
        )
    ]
