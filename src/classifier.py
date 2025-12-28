"""Text classification using bag-of-words and ML classifiers."""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline


def train_and_evaluate(X, y, use_tfidf=False):
    """
    Train classifiers and evaluate on training data.

    Args:
        X: List of article texts
        y: List of category labels
        use_tfidf: Use TF-IDF instead of bag-of-words (default False)

    Returns:
        Dictionary with classifier names and their accuracies
    """
    # Convert text to vectors
    vectorizer = TfidfVectorizer() if use_tfidf else CountVectorizer()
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


def cross_validate(X, y, folds=10, use_tfidf=False):
    """
    Run cross-validation on both classifiers.

    Args:
        X: List of article texts
        y: List of category labels
        folds: Number of folds (default 10)
        use_tfidf: Use TF-IDF instead of bag-of-words (default False)

    Returns:
        Dictionary with classifier names and (mean, std) tuples
    """
    # Pipeline keeps vectorizer + classifier together
    vectorizer = TfidfVectorizer() if use_tfidf else CountVectorizer()

    nb_pipeline = Pipeline([
        ('vectorizer', vectorizer),
        ('classifier', MultinomialNB())
    ])

    svc_pipeline = Pipeline([
        ('vectorizer', TfidfVectorizer() if use_tfidf else CountVectorizer()),
        ('classifier', LinearSVC(max_iter=20000))
    ])

    results = {}

    # Run cross-validation
    nb_scores = cross_val_score(nb_pipeline, X, y, cv=folds)
    results['MultinomialNB'] = (nb_scores.mean(), nb_scores.std())

    svc_scores = cross_val_score(svc_pipeline, X, y, cv=folds)
    results['LinearSVC'] = (svc_scores.mean(), svc_scores.std())

    return results
