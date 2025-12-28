"""Text classification of Wikipedia articles."""

from collections import Counter

from src.data_loader import load_wikipedia_300
from src.classifier import train_and_evaluate, cross_validate


def main():
    """Run text classification on Wikipedia 300 dataset."""
    print("=== Wikipedia 300 Text Classification ===\n")

    # Load dataset
    X, y = load_wikipedia_300()

    print(f"Total articles: {len(X)}")

    # Count per category
    counts = Counter(y)
    for category, count in sorted(counts.items()):
        print(f"  {category}: {count}")

    # Train and evaluate classifiers
    print("\n--- Training Accuracy (Bag-of-Words) ---")
    results = train_and_evaluate(X, y)

    for name, accuracy in results.items():
        print(f"{name}: {accuracy:.2%}")

    # Cross-validation
    print("\n--- 10-Fold Cross-Validation (Bag-of-Words) ---")
    cv_results = cross_validate(X, y, folds=10)

    for name, (mean, std) in cv_results.items():
        print(f"{name}: {mean:.2%} (+/- {std:.2%})")


if __name__ == "__main__":
    main()
