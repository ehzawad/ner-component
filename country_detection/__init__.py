"""Common interface for Bengali country NER evaluation utilities."""

from .config import DEFAULT_MODEL_NAME, DEFAULT_RANDOM_SEED
from .catalog import load_countries
from .detector import CountryDetector, EvaluationSummary
from .generator import SentenceGenerator
from .model import create_bengali_ner_pipeline
from .templates import DEFAULT_TEMPLATES
from .types import DetectionResult, EntityPrediction, SentenceSample

__all__ = [
    "CountryDetector",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_RANDOM_SEED",
    "DEFAULT_TEMPLATES",
    "DetectionResult",
    "EntityPrediction",
    "EvaluationSummary",
    "SentenceGenerator",
    "SentenceSample",
    "create_bengali_ner_pipeline",
    "load_countries",
]
