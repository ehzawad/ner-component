from __future__ import annotations

import argparse
from typing import Sequence

from country_detection import (
    CountryDetector,
    DEFAULT_MODEL_NAME,
    DEFAULT_RANDOM_SEED,
    SentenceGenerator,
    create_bengali_ner_pipeline,
    load_countries,
)
from country_detection.types import DetectionResult, SentenceSample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Bengali sentences and print all successful country detections.",
    )
    parser.add_argument(
        "--num-sentences",
        type=int,
        default=200,
        help="Number of synthetic sentences to evaluate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed used for reproducible sampling.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Hugging Face model identifier.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit the number of successful sentences shown (0 means show all).",
    )
    return parser.parse_args()


def ensure_positive(value: int, *, name: str) -> int:
    if value <= 0:
        raise ValueError(f"{name} must be positive, received {value}")
    return value


def build_samples(num_sentences: int, seed: int) -> Sequence[SentenceSample]:
    countries = load_countries()
    generator = SentenceGenerator(countries=countries, random_seed=seed)
    return generator.generate(num_sentences)


def main() -> None:
    args = parse_args()
    num_sentences = ensure_positive(args.num_sentences, name="num_sentences")

    print("Loading model...")
    ner_pipeline = create_bengali_ner_pipeline(model_name=args.model_name)
    detector = CountryDetector(ner_pipeline)

    samples = build_samples(num_sentences=num_sentences, seed=args.seed)
    results, summary = detector.evaluate(samples)
    successes = detector.successful(results)

    print(f"Generated {num_sentences} sentences with {summary.unique_countries_seen} unique countries")
    print("\nTesting NER model...\n")

    print("=" * 100)
    print(f"SENTENCES WITH CORRECTLY DETECTED LOCATIONS ({len(successes)}/{summary.total_sentences})")
    print("=" * 100)

    display_successes = successes if args.limit <= 0 else successes[: args.limit]
    for index, result in enumerate(display_successes, start=1):
        print_success(detector, index, result)

    print("\n" + "=" * 100)
    print(f"Total: {len(successes)} sentences with location entities detected ({summary.success_rate * 100:.0f}% success rate)")
    print("=" * 100)


def print_success(detector: CountryDetector, index: int, result: DetectionResult) -> None:
    print(f"\n{index}. {result.sample.text}")
    print(f"   Expected: {result.sample.country}")
    for entity in result.entities:
        label = entity.label
        qualifier = "LOCATION" if detector.is_location(entity) else "OTHER"
        print(f"   Detected: {entity.text} (Label: {label}, Score: {entity.score:.4f}, Type: {qualifier})")


if __name__ == "__main__":
    main()
