"""Run Bengali country detection using a shared interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from .config import DEFAULT_LOCATION_LABELS
from .types import DetectionResult, EntityPrediction, SentenceSample


@dataclass(slots=True)
class EvaluationSummary:
    """Aggregated statistics for a detection run."""

    total_sentences: int
    successful_sentences: int
    failed_sentences: int
    unique_countries_seen: int

    @property
    def success_rate(self) -> float:
        if self.total_sentences == 0:
            return 0.0
        return self.successful_sentences / self.total_sentences

    def to_dict(self) -> dict:
        return {
            "total_sentences": self.total_sentences,
            "successful_sentences": self.successful_sentences,
            "failed_sentences": self.failed_sentences,
            "success_rate": self.success_rate,
            "unique_countries_seen": self.unique_countries_seen,
        }


class CountryDetector:
    """Wrap a Hugging Face NER pipeline with convenience helpers."""

    def __init__(
        self,
        ner_pipeline,
        *,
        location_labels: Sequence[str] | None = None,
    ) -> None:
        self._ner_pipeline = ner_pipeline
        self._location_labels = {label.upper() for label in (location_labels or DEFAULT_LOCATION_LABELS)}

    def evaluate(self, samples: Sequence[SentenceSample]) -> Tuple[List[DetectionResult], EvaluationSummary]:
        """Run detection against a batch of samples, returning detailed results."""
        results = [self._run_single(sample) for sample in samples]
        summary = self._build_summary(samples, results)
        return results, summary

    def successful(self, results: Sequence[DetectionResult]) -> List[DetectionResult]:
        """Filter results that contain at least one location entity."""
        return [result for result in results if result.has_match(self._is_location)]

    def failures(self, results: Sequence[DetectionResult]) -> List[DetectionResult]:
        """Filter results that contain no location entities."""
        return [result for result in results if not result.has_match(self._is_location)]

    def is_location(self, entity: EntityPrediction) -> bool:
        """Check whether a prediction should be treated as a location."""
        return self._is_location(entity)

    def _run_single(self, sample: SentenceSample) -> DetectionResult:
        raw_entities = self._ner_pipeline(sample.text)
        entities = [self._convert_entity(payload) for payload in raw_entities]
        return DetectionResult(sample=sample, entities=entities)

    def _convert_entity(self, payload: dict) -> EntityPrediction:
        label = payload.get("entity_group") or payload.get("entity") or ""
        metadata = {
            key: value
            for key, value in payload.items()
            if key not in {"word", "entity", "entity_group", "score", "start", "end"}
        }
        return EntityPrediction(
            text=payload.get("word", ""),
            label=label,
            score=float(payload.get("score", 0.0)),
            start=payload.get("start"),
            end=payload.get("end"),
            metadata=metadata,
        )

    def _build_summary(
        self,
        samples: Sequence[SentenceSample],
        results: Sequence[DetectionResult],
    ) -> EvaluationSummary:
        successes = sum(1 for result in results if result.has_match(self._is_location))
        total = len(results)
        unique_countries = len({sample.country for sample in samples})
        return EvaluationSummary(
            total_sentences=total,
            successful_sentences=successes,
            failed_sentences=total - successes,
            unique_countries_seen=unique_countries,
        )

    def _is_location(self, entity: EntityPrediction) -> bool:
        label = (entity.label or "").upper()
        if label in self._location_labels:
            return True

        metadata_label = (entity.metadata.get("entity_group") or entity.metadata.get("entity") or "").upper()
        if metadata_label and metadata_label in self._location_labels:
            return True

        return any(candidate in label for candidate in self._location_labels)
