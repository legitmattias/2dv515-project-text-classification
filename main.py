"""Text classification of Wikipedia articles."""

from collections import Counter

from src.data_loader import load_wikipedia_300
from src.classifier import train_and_evaluate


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


if __name__ == "__main__":
    main()
