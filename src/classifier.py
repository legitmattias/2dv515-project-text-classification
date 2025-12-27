"""Text classification using bag-of-words and ML classifiers."""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score


def train_and_evaluate(X, y):
    """
    Train classifiers and evaluate on training data.

    Args:
        X: List of article texts
        y: List of category labels

    Returns:
        Dictionary with classifier names and their accuracies
    """
    # Convert text to bag-of-words vectors
    vectorizer = CountVectorizer()
    X_vec = vectorizer.fit_transform(X)

    results = {}

    # Train and evaluate MultinomialNB
    nb = MultinomialNB()
    nb.fit(X_vec, y)
    nb_preds = nb.predict(X_vec)
    results['MultinomialNB'] = accuracy_score(y, nb_preds)

    # Train and evaluate LinearSVC
    svc = LinearSVC(max_iter=10000)
    svc.fit(X_vec, y)
    svc_preds = svc.predict(X_vec)
    results['LinearSVC'] = accuracy_score(y, svc_preds)

    # Print vocabulary info
    vocab_size = len(vectorizer.get_feature_names_out())
    print(f"Vocabulary size: {vocab_size} unique words")

    return results
