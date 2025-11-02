"""Sentence generation utilities for Bengali country NER experiments."""

from __future__ import annotations

import random
from typing import Iterable, List, Sequence

from .config import DEFAULT_RANDOM_SEED
from .templates import DEFAULT_TEMPLATES
from .types import SentenceSample


class SentenceGenerator:
    """Generate synthetic Bengali sentences that mention countries."""

    def __init__(
        self,
        countries: Sequence[str],
        templates: Sequence[str] | None = None,
        random_seed: int = DEFAULT_RANDOM_SEED,
    ) -> None:
        if not countries:
            raise ValueError("countries list cannot be empty")

        self.countries = list(countries)
        self.templates = list(templates) if templates is not None else list(DEFAULT_TEMPLATES)
        self.random_seed = random_seed
        self._rng = random.Random(random_seed)

    def reset_rng(self, seed: int | None = None) -> None:
        """Reset the internal RNG, optionally with a new seed."""
        self._rng.seed(seed if seed is not None else self.random_seed)

    def generate(self, count: int) -> List[SentenceSample]:
        """Generate a fixed number of sentence samples."""
        return [self._generate_single() for _ in range(count)]

    def stream(self) -> Iterable[SentenceSample]:
        """Yield an infinite stream of samples."""
        while True:
            yield self._generate_single()

    def _generate_single(self) -> SentenceSample:
        country = self._rng.choice(self.countries)
        template = self._rng.choice(self.templates)
        return SentenceSample(text=template.format(country), country=country)
