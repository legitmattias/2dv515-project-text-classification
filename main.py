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

    # Training accuracy (just for reference - overfitted)
    print("\n--- Training Accuracy (Bag-of-Words) ---")
    results = train_and_evaluate(X, y)
    for name, accuracy in results.items():
        print(f"{name}: {accuracy:.2%}")

    # Cross-validation comparison: Bag-of-Words vs TF-IDF
    print("\n--- 10-Fold Cross-Validation ---")

    bow_results = cross_validate(X, y, folds=10, use_tfidf=False)
    tfidf_results = cross_validate(X, y, folds=10, use_tfidf=True)

    print(f"{'Classifier':<15} {'Bag-of-Words':<20} {'TF-IDF':<20}")
    print("-" * 55)

    for name, (bow_mean, bow_std) in bow_results.items():
        tfidf_mean, tfidf_std = tfidf_results[name]
        print(f"{name:<15} {bow_mean:.2%} (+/- {bow_std:.2%})   "
              f"{tfidf_mean:.2%} (+/- {tfidf_std:.2%})")


if __name__ == "__main__":
    main()
