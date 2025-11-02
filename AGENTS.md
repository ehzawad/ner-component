# Repository Guidelines

## Project Structure & Module Organization
- `failed_detections.py`: generates Bengali sentences, runs the HuggingFace NER pipeline, and prints cases where countries go undetected. Tweak this script when probing recall gaps.
- `list_correct_detections.py`: mirrors the workflow but captures successful detections so you can compare entity scores.
- `test_country_detection.py`: bulk evaluation script that summarizes detection rates and prints exemplar successes and misses.
- Model artifacts are pulled lazily from HuggingFace; cache lives under `~/.cache/huggingface`. Avoid committing cached weights.

## Environment Setup
- Use Python 3.10+ with a dedicated virtual environment: `python3 -m venv .venv && source .venv/bin/activate`.
- Install runtime dependencies explicitly: `pip install transformers torch`.
- The first run downloads `sagorsarker/mbert-bengali-ner`; keep an active network connection and expect a ~500 MB cache hit.

## Build, Test, and Development Commands
- `python3 list_correct_detections.py` — regenerate the 200-sentence benchmark and inspect precision examples.
- `python3 failed_detections.py` — surface problematic sentences and entities for manual review.
- `python3 test_country_detection.py` — end-to-end evaluation; treat it as the regression baseline before publishing changes.

## Coding Style & Naming Conventions
- Follow PEP 8, 4-space indentation, and `snake_case` for functions and variables.
- Keep random seeds configurable at the top of each script so experiments remain reproducible.
- Prefer explicit lists or `.json` fixtures over inlined literals when expanding the country catalog.

## Testing Guidelines
- Maintain deterministic runs by seeding `random` and documenting any stochastic behavior.
- When adding evaluation paths, emit both success and failure counts plus representative samples, matching the existing scripts’ print structure.
- If you introduce unit tests, place them under a `tests/` directory and invoke with `pytest`; mirror sentence templates in fixtures to prevent drift.

## Commit & Pull Request Guidelines
- Commit messages should be concise (≤72 characters) and imperative, e.g., `Improve LOCATION entity grouping`.
- Each PR should summarize the evaluation delta (e.g., “detection rate increased from 78% → 82%”) and mention new dependencies.
- Link related issues when available and attach console excerpts (`test_country_detection.py` output) for reviewers.
