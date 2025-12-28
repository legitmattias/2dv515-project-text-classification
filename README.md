# Text Classification of Wikipedia Articles

Text classification using Python and scikit-learn. Classifies Wikipedia articles into two categories: Games and Programming.

## Results

```
--- Training Accuracy (Bag-of-Words) ---
MultinomialNB: 99.33%
LinearSVC: 100.00%

--- 10-Fold Cross-Validation ---
Classifier      Bag-of-Words         TF-IDF
-------------------------------------------------------
MultinomialNB   95.00% (+/- 4.01%)   95.67% (+/- 3.35%)
LinearSVC       92.33% (+/- 3.67%)   95.33% (+/- 4.00%)
```

TF-IDF improves accuracy for both classifiers. LinearSVC benefits the most, going from 92.33% to 95.33%. With TF-IDF, both classifiers perform similarly at ~95%.

## Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Architecture

```
src/
├── data_loader.py   # Loads Wikipedia 300 dataset from CSV
├── classifier.py    # Vectorization + classification + cross-validation
main.py              # Runs classification and prints results
```

### Data Flow

```
Articles (text) -> Vectorizer -> Feature Matrix -> Classifier -> Predictions
                       |
    CountVectorizer (bag-of-words) or TfidfVectorizer (TF-IDF)
```

## Key Components

### Vectorizers
CountVectorizer: Converts text to word count vectors (bag-of-words)
TfidfVectorizer: Converts text to TF-IDF weighted vectors, reducing impact of common words

### Classifiers
MultinomialNB: Naive Bayes for text/count data
LinearSVC: Support Vector Machine with linear kernel

### Evaluation
Training accuracy: Evaluate on same data used for training (overfitted)
Cross-validation: 10-fold CV to test on data the model hasn't seen

## Design Decisions

### Pipeline for Cross-Validation
Used sklearn Pipeline to bundle vectorizer + classifier. This makes sure the vectorizer is fitted only on training data for each fold, preventing data leakage.

```python
Pipeline([
    ('vectorizer', CountVectorizer()),
    ('classifier', MultinomialNB())
])
```

### Parameter: use_tfidf
Added a `use_tfidf` parameter to `train_and_evaluate()` and `cross_validate()` instead of duplicating functions. Keeps code simple (DRY) and makes comparison easier.

### LinearSVC max_iter
Increased `max_iter` to 20000 because the default wasn't enough iterations for LinearSVC to find a solution on some folds.

## Dataset

Wikipedia 300: 300 articles (150 Games, 150 Programming) with 53,247 unique words.
