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
        description="Evaluate Bengali country detections and print summary statistics.",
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
        "--sample-successes",
        type=int,
        default=20,
        help="Number of successful examples to display.",
    )
    parser.add_argument(
        "--sample-failures",
        type=int,
        default=10,
        help="Number of failed examples to display.",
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
    failures = detector.failures(results)

    print(f"Generated {num_sentences} sentences with {summary.unique_countries_seen} unique countries")
    print(f"Summary: The model detected location entities in {summary.successful_sentences}/{summary.total_sentences} sentences ({summary.success_rate * 100:.2f}%)")

    print("\n" + "=" * 80)
    print("SAMPLE DETECTIONS")
    print("=" * 80)
    print_sample_results(detector, successes, args.sample_successes)

    print("\n" + "=" * 80)
    print("SAMPLE NON-DETECTIONS")
    print("=" * 80)
    print_failures(detector, failures, args.sample_failures)


def print_sample_results(detector: CountryDetector, results: Sequence[DetectionResult], limit: int) -> None:
    display = results[:limit] if limit > 0 else results
    if not display:
        print("No successful detections available.")
        return

    for index, result in enumerate(display, start=1):
        print(f"\n{index}. Sentence: {result.sample.text}")
        print(f"   Expected Country: {result.sample.country}")
        for entity in result.entities:
            qualifier = "LOCATION" if detector.is_location(entity) else "OTHER"
            print(
                f"   Detected Entity: {entity.text} "
                f"(Label: {entity.label}, Score: {entity.score:.4f}, Type: {qualifier})"
            )


def print_failures(detector: CountryDetector, failures: Sequence[DetectionResult], limit: int) -> None:
    display = failures[:limit] if limit > 0 else failures
    if not display:
        print("No failures detected.")
        return

    for index, result in enumerate(display, start=1):
        print(f"\n{index}. Sentence: {result.sample.text}")
        print(f"   Expected Country: {result.sample.country}")
        if result.entities:
            formatted = ", ".join(
                f"{entity.text} ({entity.label}, {entity.score:.4f})"
                for entity in result.entities
            )
            print(f"   Detected Entities: {formatted}")
        else:
            print("   Detected Entities: None")


if __name__ == "__main__":
    main()
