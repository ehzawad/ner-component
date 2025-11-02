"""Typed containers for the Bengali country detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Sequence


Predicate = Callable[["EntityPrediction"], bool]


@dataclass(slots=True)
class SentenceSample:
    """Synthetic sentence with its expected country label."""

    text: str
    country: str


@dataclass(slots=True)
class EntityPrediction:
    """Structured representation of a model prediction."""

    text: str
    label: str
    score: float
    start: int | None = None
    end: int | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DetectionResult:
    """Model outputs for a sentence sample."""

    sample: SentenceSample
    entities: List[EntityPrediction] = field(default_factory=list)

    def matching_entities(self, predicate: Predicate) -> List[EntityPrediction]:
        """Return entities that satisfy the supplied predicate."""
        return [entity for entity in self.entities if predicate(entity)]

    def has_match(self, predicate: Predicate) -> bool:
        """True when any entity satisfies the predicate."""
        return any(predicate(entity) for entity in self.entities)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the result into a JSON-friendly dictionary."""
        return {
            "sentence": self.sample.text,
            "expected_country": self.sample.country,
            "entities": [
                {
                    "text": entity.text,
                    "label": entity.label,
                    "score": entity.score,
                    "start": entity.start,
                    "end": entity.end,
                    **entity.metadata,
                }
                for entity in self.entities
            ],
        }
