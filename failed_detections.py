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
        description="Generate Bengali sentences and list cases where the NER model misses countries.",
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
        help="Limit the number of failed sentences shown (0 means show all).",
    )
    return parser.parse_args()


def ensure_positive(value: int, *, name: str) -> int:
    if value <= 0:
        raise ValueError(f"{name} must be positive, received {value}")
    return value


def build_samples(num_sentences: int, seed: int) -> Sequence[SentenceSample]:
    countries = load_countries()
    generator = SentenceGenerator(countries=countries, random_seed=seed)
    samples = generator.generate(num_sentences)
    return samples


def main() -> None:
    args = parse_args()
    num_sentences = ensure_positive(args.num_sentences, name="num_sentences")

    print("Loading model...")
    ner_pipeline = create_bengali_ner_pipeline(model_name=args.model_name)
    detector = CountryDetector(ner_pipeline)

    samples = build_samples(num_sentences=num_sentences, seed=args.seed)
    results, summary = detector.evaluate(samples)
    failures = detector.failures(results)

    print(f"Generated {num_sentences} sentences with {summary.unique_countries_seen} unique countries")
    print("\nTesting NER model...\n")

    print("=" * 100)
    print(f"FAILED DETECTIONS ({len(failures)}/{summary.total_sentences})")
    print("=" * 100)

    display_failures = failures if args.limit <= 0 else failures[: args.limit]
    for index, result in enumerate(display_failures, start=1):
        print_failure(index, detector, result)

    print("\n" + "=" * 100)
    print("DETAILED FAILED DETECTIONS:")
    print("=" * 100)
    for index, result in enumerate(display_failures, start=1):
        print_detailed_failure(index, detector, result)

    failed_countries = {result.sample.country for result in failures}
    print("\n" + "=" * 100)
    print(f"Summary: {len(failures)} sentences failed to detect location")
    print(f"Unique countries failed: {len(failed_countries)}")
    print("=" * 100)


def print_failure(index: int, detector: CountryDetector, result: DetectionResult) -> None:
    print(f"\n{index}. {result.sample.text}")
    print(f"   Expected Country: {result.sample.country}")
    detected = [
        entity
        for entity in result.entities
        if detector.is_location(entity)
    ]
    if detected:
        formatted = ", ".join(f"{entity.text} ({entity.label}, {entity.score:.4f})" for entity in detected)
        print(f"   Detected Entities: {formatted}")
    else:
        print("   Detected Entities: None")


def print_detailed_failure(index: int, detector: CountryDetector, result: DetectionResult) -> None:
    print(f"\n{index}. {result.sample.text}")
    print(f"   Expected Country: {result.sample.country}")
    non_location_entities = [
        entity
        for entity in result.entities
        if not detector.is_location(entity)
    ]
    if non_location_entities:
        entity_str = ", ".join(
            f"{entity.text} ({entity.label}, {entity.score:.4f})"
            for entity in non_location_entities
        )
        print(f"   Detected Entities: {entity_str}")
    else:
        print("   Detected Entities: None")


if __name__ == "__main__":
    main()
