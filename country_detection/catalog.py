"""Data loaders used by the Bengali country detection utilities."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List

from .config import DEFAULT_COUNTRY_PATH


@lru_cache(maxsize=1)
def load_countries(path: str | Path | None = None) -> List[str]:
    """Load the Bengali country catalog from disk."""
    resolved_path = Path(path) if path else DEFAULT_COUNTRY_PATH
    with resolved_path.open(encoding="utf-8") as handle:
        countries = json.load(handle)

    if not isinstance(countries, list):
        raise ValueError(f"Invalid country payload: expected list, got {type(countries)!r}")

    for entry in countries:
        if not isinstance(entry, str):
            raise ValueError(f"Country names must be strings, found {entry!r}")

    return countries
