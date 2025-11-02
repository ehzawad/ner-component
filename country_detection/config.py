"""Configuration utilities for the Bengali country detection pipeline."""

from pathlib import Path

DEFAULT_MODEL_NAME = "sagorsarker/mbert-bengali-ner"
DEFAULT_RANDOM_SEED = 42
DEFAULT_LOCATION_LABELS = {"LABEL_5", "LOC", "LOCATION"}

PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_COUNTRY_PATH = PACKAGE_ROOT / "data" / "countries_bengali.json"
