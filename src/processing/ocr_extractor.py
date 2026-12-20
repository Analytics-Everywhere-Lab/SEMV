from __future__ import annotations

import logging
import re
import string
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.schemas.case_schema import MediaItem
from src.schemas.evidence_schema import EvidenceItem, Provenance
from src.utils.diagnostics import record_fallback
from src.utils.hashing import stable_hash_text
from src.utils.tool_config import media_config

logger = logging.getLogger("run_case")


@dataclass(frozen=True)
class _OCRRoute:
    name: str
    language: str | None
    recognition_model: str


@dataclass(frozen=True)
class _OCRRegion:
    bbox: list[list[float]]
    text: str
    confidence: float
    route: str
    language: str
    recognition_model: str


@dataclass
class _CachedPipeline:
    pipeline: Any
    lock: threading.Lock


_AUTO_ROUTES = (
    _OCRRoute("english", "en", "en_PP-OCRv5_mobile_rec"),
    _OCRRoute("latin", "fr", "latin_PP-OCRv5_mobile_rec"),
    _OCRRoute("cjk", "ch", "PP-OCRv5_mobile_rec"),
    _OCRRoute("korean", "korean", "korean_PP-OCRv5_mobile_rec"),
    _OCRRoute("cyrillic", "bg", "cyrillic_PP-OCRv5_mobile_rec"),
    _OCRRoute("arabic", "ar", "arabic_PP-OCRv5_mobile_rec"),
)

_LATIN_LANGUAGES = {
    "af", "az", "bs", "ca", "cs", "cy", "da", "de", "en", "es", "et", "eu", "fi", "fr", "ga",
    "gl", "hr", "hu", "id", "is", "it", "la", "lb", "lt", "lv", "mi", "ms", "mt", "nl", "no",
    "oc", "pl", "pt", "qu", "rm", "ro", "rs_latin", "sk", "sl", "sq", "sv", "sw", "tl", "tr",
    "uz", "vi",
}
_CYRILLIC_LANGUAGES = {
    "ab", "ady", "av", "ba", "be", "bg", "bua", "ce", "cv", "dar", "inh", "kaa", "kbd", "kk",
    "kv", "ky", "lez", "lki", "mhr", "mk", "mn", "mo", "os", "rs_cyrillic", "ru", "sah", "tab",
    "tg", "tt", "tyv", "udm", "uk", "xal",
}
_ARABIC_LANGUAGES = {"ar", "bal", "fa", "ku", "ps", "sd", "ug", "ur"}


class _PaddleOCRRouter:
    """PaddleOCR 3.x adapter with bounded script routing and process-wide model reuse."""

    _model_cache: dict[tuple[str, str, str, str, float], _CachedPipeline] = {}
    _model_failures: dict[tuple[str, str, str, str, float], Exception] = {}
    _cache_lock = threading.Lock()

    def __init__(self, config: dict[str, Any]) -> None:
        from paddleocr import PaddleOCR

        self._pipeline_factory = PaddleOCR
        self.model_version = str(config.get("ocr_model") or "PP-OCRv5")
        if self.model_version != "PP-OCRv5":
            raise ValueError(f"unsupported OCR model version: {self.model_version}")
        self.language = self._configured_language(config)
        self.min_confidence = min(1.0, max(0.0, float(config.get("ocr_min_confidence", 0.30))))
        self.device = self._resolve_device(bool(config.get("ocr_use_gpu", True)))
        self.routes = self._select_routes(self.language)
        logger.debug(
            "OCR backend=paddleocr model=%s language=%s routes=%s device=%s",
            self.model_version,
            self.language,
            ",".join(route.name for route in self.routes),
            self.device,
        )

    def readtext(self, path: str) -> list[_OCRRegion]:
        candidates: list[_OCRRegion] = []
        successes = 0
        failures: list[Exception] = []
        for route in self.routes:
            try:
                cached = self._get_pipeline(route)
                with cached.lock:
                    results = cached.pipeline.predict(path)
                candidates.extend(self._parse_results(results, route))
                successes += 1
            except Exception as exc:  # pragma: no cover - backend/model dependent
                failures.append(exc)
                logger.warning(
                    "OCR runtime failure backend=paddleocr model=%s route=%s error=%s",
                    self.model_version,
                    route.name,
                    exc.__class__.__name__,
                )
                if self.language != "auto":
                    raise
        if not successes and failures:
            raise RuntimeError("all PaddleOCR script models failed") from failures[0]

        regions = self._merge_auto_candidates(candidates) if self.language == "auto" else candidates
        logger.debug(
            "OCR backend=paddleocr model=%s language=%s path=%s regions=%d",
            self.model_version,
            self.language,
            path,
            len(regions),
        )
        return regions

    def _get_pipeline(self, route: _OCRRoute) -> _CachedPipeline:
        key = (
            self.model_version,
            route.language,
            route.recognition_model,
            self.device,
            self.min_confidence,
        )
        failure = self._model_failures.get(key)
        if failure is not None:
            raise RuntimeError("cached PaddleOCR model initialization failure") from failure
        cached = self._model_cache.get(key)
        if cached is not None:
            return cached
        with self._cache_lock:
            failure = self._model_failures.get(key)
            if failure is not None:
                raise RuntimeError("cached PaddleOCR model initialization failure") from failure
            cached = self._model_cache.get(key)
            if cached is not None:
                return cached
            logger.debug(
                "Initializing OCR backend=paddleocr model=%s route=%s recognition_model=%s device=%s",
                self.model_version,
                route.name,
                route.recognition_model,
                self.device,
            )
            try:
                pipeline = self._pipeline_factory(
                    ocr_version=self.model_version,
                    lang=route.language,
                    device=self.device,
                    text_detection_model_name="PP-OCRv5_mobile_det",
                    text_recognition_model_name=route.recognition_model,
                    text_rec_score_thresh=self.min_confidence,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                )
            except Exception as exc:
                logger.warning(
                    "OCR initialization failure backend=paddleocr model=%s route=%s error=%s",
                    self.model_version,
                    route.name,
                    exc.__class__.__name__,
                )
                self._model_failures[key] = exc
                raise
            cached = _CachedPipeline(pipeline=pipeline, lock=threading.Lock())
            self._model_cache[key] = cached
            return cached

    @staticmethod
    def _configured_language(config: dict[str, Any]) -> str:
        language = config.get("ocr_language")
        if language:
            return str(language).strip().lower()
        # A single pre-PaddleOCR language remains meaningful. Multiple legacy
        # languages select automatic script routing.
        legacy = config.get("ocr_languages")
        if isinstance(legacy, Sequence) and not isinstance(legacy, (str, bytes)):
            values = [str(value).strip().lower() for value in legacy if str(value).strip()]
            if len(values) == 1:
                return values[0]
        return "auto"

    @staticmethod
    def _select_routes(language: str) -> tuple[_OCRRoute, ...]:
        aliases = {
            "english": _AUTO_ROUTES[0],
            "latin": _AUTO_ROUTES[1],
            "chinese": _AUTO_ROUTES[2],
            "ch": _AUTO_ROUTES[2],
            "zh": _AUTO_ROUTES[2],
            "cjk": _AUTO_ROUTES[2],
            "japanese": _OCRRoute("cjk", "japan", "PP-OCRv5_mobile_rec"),
            "japan": _OCRRoute("cjk", "japan", "PP-OCRv5_mobile_rec"),
            "ja": _OCRRoute("cjk", "japan", "PP-OCRv5_mobile_rec"),
            "korean": _AUTO_ROUTES[3],
            "ko": _AUTO_ROUTES[3],
            "cyrillic": _AUTO_ROUTES[4],
            "arabic": _AUTO_ROUTES[5],
        }
        if language == "auto":
            return _AUTO_ROUTES
        if language in aliases:
            return (aliases[language],)
        if language == "en":
            return (_AUTO_ROUTES[0],)
        if language in _LATIN_LANGUAGES:
            return (_OCRRoute("latin", language, "latin_PP-OCRv5_mobile_rec"),)
        if language in _CYRILLIC_LANGUAGES:
            return (_OCRRoute("cyrillic", language, "cyrillic_PP-OCRv5_mobile_rec"),)
        if language in _ARABIC_LANGUAGES:
            return (_OCRRoute("arabic", language, "arabic_PP-OCRv5_mobile_rec"),)
        # PaddleOCR validates any less common PP-OCRv5 language code.
        return (_OCRRoute(language, language, "PP-OCRv5_mobile_rec"),)

    @staticmethod
    def _resolve_device(use_gpu: bool) -> str:
        if not use_gpu:
            return "cpu"
        try:
            import paddle

            if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
                return "gpu:0"
        except Exception as exc:  # pragma: no cover - installation dependent
            logger.debug("OCR GPU capability check failed error=%s", exc.__class__.__name__)
        logger.warning("OCR GPU requested but unavailable; falling back to CPU")
        return "cpu"

    def _parse_results(self, results: Iterable[Any], route: _OCRRoute) -> list[_OCRRegion]:
        regions: list[_OCRRegion] = []
        for result in results or []:
            data = self._result_mapping(result)
            texts = self._as_list(data.get("rec_texts"))
            scores = self._as_list(data.get("rec_scores"))
            polygons = self._as_list(data.get("rec_polys"))
            boxes = self._as_list(data.get("rec_boxes"))
            for index, raw_text in enumerate(texts):
                text = str(raw_text).strip()
                confidence = float(scores[index]) if index < len(scores) else 0.0
                if not text or confidence < self.min_confidence:
                    continue
                raw_box = polygons[index] if index < len(polygons) else None
                if raw_box is None and index < len(boxes):
                    raw_box = self._xyxy_to_polygon(boxes[index])
                polygon = self._polygon(raw_box)
                if polygon:
                    regions.append(
                        _OCRRegion(
                            bbox=polygon,
                            text=text,
                            confidence=confidence,
                            route=route.name,
                            language=None if getattr(self, "language", None) == "auto" else route.language,
                            recognition_model=route.recognition_model,
                        )
                    )
        return regions

    @staticmethod
    def _result_mapping(result: Any) -> Mapping[str, Any]:
        data = result
        if not isinstance(data, Mapping) and hasattr(data, "json"):
            data = data.json() if callable(data.json) else data.json
        if not isinstance(data, Mapping) and hasattr(data, "get"):
            data = result
        if not isinstance(data, Mapping):
            raise TypeError("unsupported PaddleOCR result type")
        nested = data.get("res")
        return nested if isinstance(nested, Mapping) else data

    @staticmethod
    def _as_list(value: Any) -> list[Any]:
        if value is None:
            return []
        if hasattr(value, "tolist"):
            value = value.tolist()
        return list(value)

    @staticmethod
    def _polygon(value: Any) -> list[list[float]]:
        if value is None:
            return []
        if hasattr(value, "tolist"):
            value = value.tolist()
        try:
            return [[float(point[0]), float(point[1])] for point in value]
        except (TypeError, ValueError, IndexError):
            return []

    @staticmethod
    def _xyxy_to_polygon(value: Any) -> list[list[float]]:
        if hasattr(value, "tolist"):
            value = value.tolist()
        try:
            x1, y1, x2, y2 = (float(item) for item in value)
            return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        except (TypeError, ValueError):
            return []

    @classmethod
    def _merge_auto_candidates(cls, regions: list[_OCRRegion]) -> list[_OCRRegion]:
        ranked = sorted(regions, key=cls._routing_score, reverse=True)
        selected: list[_OCRRegion] = []
        for candidate in ranked:
            duplicate = any(
                cls._iou(candidate.bbox, current.bbox) >= 0.50
                or (
                    OCRExtractor._normalize(candidate.text) == OCRExtractor._normalize(current.text)
                    and cls._iou(candidate.bbox, current.bbox) >= 0.20
                )
                for current in selected
            )
            if not duplicate:
                selected.append(candidate)
        return sorted(selected, key=lambda region: (cls._bounds(region.bbox)[1], cls._bounds(region.bbox)[0]))

    @classmethod
    def _routing_score(cls, region: _OCRRegion) -> float:
        letters = [char for char in region.text if unicodedata.category(char).startswith("L")]
        if not letters:
            compatibility = 0.5
        else:
            compatibility = sum(cls._character_matches_route(char, region.route) for char in letters) / len(letters)
        return region.confidence * (0.55 + 0.45 * compatibility)

    @staticmethod
    def _character_matches_route(character: str, route: str) -> bool:
        name = unicodedata.name(character, "")
        if route in {"english", "latin"}:
            return "LATIN" in name
        if route == "cjk":
            return any(token in name for token in ("CJK", "IDEOGRAPH", "HIRAGANA", "KATAKANA", "BOPOMOFO"))
        if route == "korean":
            return "HANGUL" in name
        if route == "cyrillic":
            return "CYRILLIC" in name
        if route == "arabic":
            return "ARABIC" in name
        return True

    @classmethod
    def _iou(cls, left: list[list[float]], right: list[list[float]]) -> float:
        lx1, ly1, lx2, ly2 = cls._bounds(left)
        rx1, ry1, rx2, ry2 = cls._bounds(right)
        width = max(0.0, min(lx2, rx2) - max(lx1, rx1))
        height = max(0.0, min(ly2, ry2) - max(ly1, ry1))
        intersection = width * height
        union = (
            max(0.0, (lx2 - lx1) * (ly2 - ly1))
            + max(0.0, (rx2 - rx1) * (ry2 - ry1))
            - intersection
        )
        return intersection / union if union else 0.0

    @staticmethod
    def _bounds(polygon: list[list[float]]) -> tuple[float, float, float, float]:
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        return min(xs), min(ys), max(xs), max(ys)


class OCRExtractor:
    def __init__(self, config: dict | None = None) -> None:
        self.config = media_config(config)
        self._reader = None

    def extract(
        self,
        media_or_frame_paths: MediaItem | Iterable[str | Path] | None = None,
        case_id: str = "",
        image_paths: Iterable[str | Path] | None = None,
    ) -> list[EvidenceItem]:
        paths = self._coerce_paths(image_paths if image_paths is not None else media_or_frame_paths)
        if not paths:
            return []
        if not self.config.get("enable_ocr_adapter", True):
            return [self._uncertainty_item(path, "ocr_adapter_disabled") for path in paths]
        engine = str(self.config.get("ocr_engine", "paddleocr")).lower()
        if engine == "disabled":
            return [self._uncertainty_item(path, "ocr_adapter_disabled") for path in paths]
        if engine != "paddleocr":
            return [self._uncertainty_item(path, f"ocr_backend_unsupported:{engine}") for path in paths]

        try:
            reader = self._get_reader()
        except Exception as exc:
            logger.warning("OCR initialization failed backend=paddleocr error=%s", exc.__class__.__name__)
            record_fallback("ocr_adapter", exc, "synthetic_uncertainty_evidence", case_id=case_id)
            flag = f"ocr_adapter_unavailable:{exc.__class__.__name__}"
            return [self._uncertainty_item(path, flag) for path in paths]

        threshold = min(1.0, max(0.0, float(self.config.get("ocr_min_confidence", 0.30))))
        groups: dict[str, dict[str, Any]] = {}
        for path in paths:
            if not path.exists():
                groups[f"missing:{path}"] = {
                    "text": "",
                    "paths": [path],
                    "confidence": 0.0,
                    "bbox": None,
                    "flag": "ocr_media_missing",
                    "raw": [],
                }
                continue
            try:
                results = reader.readtext(str(path))
            except Exception as exc:  # pragma: no cover - engine/runtime dependent
                logger.warning("OCR runtime failed backend=paddleocr path=%s error=%s", path, exc.__class__.__name__)
                record_fallback("ocr_adapter", exc, "synthetic_uncertainty_evidence", case_id=case_id)
                groups[f"failed:{path}"] = {
                    "text": "",
                    "paths": [path],
                    "confidence": 0.0,
                    "bbox": None,
                    "flag": f"ocr_failed:{exc.__class__.__name__}",
                    "raw": [],
                }
                continue

            region_count = 0
            for result in results:
                bbox, text, confidence, route, language, recognition_model = self._unpack_result(result)
                confidence = float(confidence or 0.0)
                normalized = self._normalize(text)
                if confidence < threshold or not normalized:
                    continue
                region_count += 1
                box = self._bbox_to_xyxy(bbox)
                item = groups.setdefault(
                    normalized,
                    {
                        "text": text.strip(),
                        "paths": [],
                        "confidence": 0.0,
                        "bbox": box,
                        "raw": [],
                        "language": language,
                        "models": set(),
                    },
                )
                item["paths"].append(path)
                if confidence > item["confidence"]:
                    item["confidence"] = confidence
                    item["text"] = text.strip()
                    item["bbox"] = box
                    item["language"] = language
                item["models"].add(recognition_model)
                item["raw"].append(
                    {
                        "path": str(path),
                        "bbox": bbox,
                        "text": text,
                        "confidence": confidence,
                        "script_route": route,
                        "language": language,
                        "recognition_model": recognition_model,
                    }
                )
            logger.debug("OCR backend=paddleocr path=%s detected_regions=%d", path, region_count)

        evidence: list[EvidenceItem] = []
        for key, group in groups.items():
            if group.get("flag"):
                evidence.append(self._uncertainty_item(group["paths"][0], group["flag"]))
                continue
            paths_for_text = group.get("paths") or []
            if not group.get("text") or not paths_for_text:
                continue
            confidence = float(group.get("confidence") or 0.0)
            first_path = paths_for_text[0]
            evidence_id = f"ocr_{stable_hash_text(case_id + key + str(first_path))}"
            models = sorted(group.get("models") or [])
            evidence.append(
                EvidenceItem(
                    evidence_id=evidence_id,
                    source_type="ocr",
                    source=str(first_path),
                    title="OCR text detected",
                    content=f"Visible text: {group['text']}",
                    confidence=confidence,
                    bbox=group.get("bbox"),
                    language=group.get("language"),
                    media_path=str(first_path),
                    frame_path=str(first_path) if "keyframe" in str(first_path) or "scene" in str(first_path) else None,
                    reliability=min(0.85, 0.45 + confidence * 0.4),
                    relevance=0.70,
                    raw_output={"occurrences": group.get("raw", [])},
                    metadata={
                        "occurrence_count": len(paths_for_text),
                        "paths": [str(path) for path in paths_for_text],
                        "ocr_backend": "paddleocr",
                        "ocr_model": str(self.config.get("ocr_model") or "PP-OCRv5"),
                        "recognition_models": models,
                    },
                    supports_claim_types=["where", "when", "who", "what", "authenticity"],
                    provenance=Provenance(
                        source_id=evidence_id,
                        source_type="ocr",
                        source=str(first_path),
                        retrieval_method="paddleocr_ppocrv5",
                        metadata={"case_id": case_id},
                    ),
                )
            )
        return evidence

    def _get_reader(self):
        if self._reader is None:
            self._reader = _PaddleOCRRouter(self.config)
        return self._reader

    @staticmethod
    def _unpack_result(result: Any) -> tuple[Any, str, float, str, str | None, str]:
        if isinstance(result, _OCRRegion):
            return (
                result.bbox,
                result.text,
                result.confidence,
                result.route,
                result.language,
                result.recognition_model,
            )
        bbox, text, confidence = result
        return bbox, str(text), float(confidence), "unknown", None, "unknown"

    @staticmethod
    def _coerce_paths(media_or_frame_paths: MediaItem | Iterable[str | Path] | None) -> list[Path]:
        if media_or_frame_paths is None:
            return []
        if isinstance(media_or_frame_paths, MediaItem):
            return [Path(media_or_frame_paths.path)]
        return [Path(path) for path in media_or_frame_paths]

    @staticmethod
    def _normalize(text: str) -> str:
        lowered = text.lower().strip()
        cleaned = lowered.translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\s+", " ", cleaned).strip()

    @staticmethod
    def _bbox_to_xyxy(bbox: Any) -> list[float] | None:
        try:
            xs = [float(point[0]) for point in bbox]
            ys = [float(point[1]) for point in bbox]
            return [min(xs), min(ys), max(xs), max(ys)]
        except (TypeError, ValueError, IndexError):
            return None

    @staticmethod
    def _uncertainty_item(path: Path, flag: str) -> EvidenceItem:
        evidence_id = f"uncertainty_{stable_hash_text(str(path) + flag)}"
        return EvidenceItem(
            evidence_id=evidence_id,
            source_type="synthetic_uncertainty",
            source=str(path),
            title="OCR unavailable",
            content=f"OCR was not run for {path} ({flag}).",
            reliability=0.2,
            relevance=0.35,
            media_path=str(path),
            uncertainty_flags=[flag],
            supports_claim_types=["where", "when", "who", "what", "authenticity"],
            provenance=Provenance(
                source_id=evidence_id,
                source_type="synthetic_uncertainty",
                source=str(path),
                retrieval_method="local_capability_check",
                metadata={"adapter": "ocr", "flag": flag},
            ),
        )
