"""Load Wikipedia 300 dataset for text classification."""

import csv
from pathlib import Path


def load_wikipedia_300() -> tuple[list[str], list[str]]:
    """
    Load the Wikipedia 300 dataset.

    Returns:
        X: List of article texts (300 articles)
        y: List of category labels ('Games' or 'Programming')
    """
    data_dir = Path(__file__).parent.parent / "data" / "wikipedia_300"
    filepath = data_dir / "wikipedia_300.csv"

    texts = []
    labels = []

    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row['Text'])
            labels.append(row['Category'])

    return texts, labels


if __name__ == "__main__":
    # Test loading
    X, y = load_wikipedia_300()

    print(f"Loaded {len(X)} articles")
    print(f"Categories: {set(y)}")

    # Count per category
    from collections import Counter
    counts = Counter(y)
    for category, count in counts.items():
        print(f"  {category}: {count}")

    # Show sample
    print(f"\nSample article ({y[0]}):")
    print(f"  {X[0][:200]}...")
