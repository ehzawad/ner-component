"""Helpers to instantiate the Hugging Face NER pipeline."""

from __future__ import annotations

from typing import Any, Dict

from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

from .config import DEFAULT_MODEL_NAME


def create_bengali_ner_pipeline(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    grouped_entities: bool = True,
    device: int | str | None = None,
    pipeline_kwargs: Dict[str, Any] | None = None,
):
    """Build a Hugging Face pipeline suited for Bengali NER experiments."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)

    kwargs = dict(pipeline_kwargs or {})
    if device is not None:
        kwargs["device"] = device

    return pipeline(
        task="ner",
        model=model,
        tokenizer=tokenizer,
        grouped_entities=grouped_entities,
        **kwargs,
    )
