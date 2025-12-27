"""Text classification of Wikipedia articles."""

from collections import Counter

from src.data_loader import load_wikipedia_300


def main():
    """Load and display dataset info."""
    print("=== Wikipedia 300 Text Classification ===\n")

    # Load dataset
    X, y = load_wikipedia_300()

    print(f"Total articles: {len(X)}")

    # Count per category
    counts = Counter(y)
    for category, count in sorted(counts.items()):
        print(f"  {category}: {count}")

    # Show sample from each category
    print("\n--- Sample Articles ---")
    for category in sorted(set(y)):
        idx = y.index(category)
        preview = X[idx][:150].replace('\n', ' ')
        print(f"\n{category}:")
        print(f"  {preview}...")


if __name__ == "__main__":
    main()
