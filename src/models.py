"""Model builders. Each returns a fresh, *unfitted* sklearn Pipeline.

Returning an unfitted pipeline matters: the CV loop fits a new copy inside each
training fold, so the vectorizer's vocabulary and IDF weights never see the test fold.
"""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.clean import word_vectorizer_kwargs

SEED = 42


def tfidf_features(steps=()):
    """Word 1-2-gram TF-IDF + char_wb 3-5-gram TF-IDF, side by side.

    Word n-grams capture vocabulary ("cvv", "fullz"); character n-grams survive
    misspellings and obfuscation ("c.v.v", "fu11z") that word tokens would miss.
    sublinear_tf uses 1 + log(tf), so a word repeated 50 times in a spam post
    doesn't dominate. min_df=2 drops terms seen in only one training thread.

    `steps` are Phase 2 cleaning options that change the vectorizers
    (keep_case, stopwords, stem, lemma); none were kept, so normally empty.
    """
    lowercase = "keep_case" not in steps
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                 sublinear_tf=True, min_df=2,
                                 **word_vectorizer_kwargs(steps))),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 sublinear_tf=True, min_df=2, lowercase=lowercase)),
    ])


def _logreg():
    return LogisticRegression(C=10, class_weight="balanced", max_iter=2000,
                              random_state=SEED)


def baseline(steps=()):
    """One text per thread -> TF-IDF -> logistic regression."""
    return Pipeline([("features", tfidf_features(steps)), ("clf", _logreg())])


def blocks(title_weight=1.0, reply_weight=0.5):
    """Separate TF-IDF blocks for title, first post and replies (Phase 3).

    Each block has its own vocabulary, so "cvv" in a title and "cvv" in a reply
    become different features with different coefficients. The weight scales
    a block's feature values: a lower reply weight makes the model rely on
    replies less, because small-valued features need bigger (more penalized)
    coefficients to have the same effect. reply_weight=0 drops replies entirely.
    Input is the DataFrame from represent.build_blocks.
    """
    parts = [("title", tfidf_features(), "title"), ("first", tfidf_features(), "first")]
    weights = {"title": title_weight, "first": 1.0}
    if reply_weight > 0:
        parts.append(("replies", tfidf_features(), "replies"))
        weights["replies"] = reply_weight
    features = ColumnTransformer(parts, transformer_weights=weights)
    return Pipeline([("features", features), ("clf", _logreg())])


def tfidf_custom(word_ngrams=(1, 2), char_ngrams=(3, 5), min_df=2):
    """Same two TF-IDF blocks, with the n-gram ranges and min_df exposed for tuning."""
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=word_ngrams,
                                 sublinear_tf=True, min_df=min_df)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=char_ngrams,
                                 sublinear_tf=True, min_df=min_df)),
    ])


def tuned_logreg(C=10.0, **feature_kwargs):
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED)
    return Pipeline([("features", tfidf_custom(**feature_kwargs)), ("clf", clf)])


def calibrated_svm(C=0.3, **feature_kwargs):
    """Linear SVM + calibration. An SVM gives a distance from the boundary,
    not a probability, so CalibratedClassifierCV learns a mapping from distance
    to probability (Platt / sigmoid scaling). Its own 3-fold split runs inside
    the training fold, so calibration never sees the test fold."""
    svm = LinearSVC(C=C, class_weight="balanced", random_state=SEED)
    clf = CalibratedClassifierCV(svm, method="sigmoid", cv=3)
    return Pipeline([("features", tfidf_custom(**feature_kwargs)), ("clf", clf)])


def complement_nb(alpha=0.3, **feature_kwargs):
    """Complement Naive Bayes: a fast, classic text classifier. Its probabilities
    tend to be over-confident, which the Brier score will show."""
    return Pipeline([("features", tfidf_custom(**feature_kwargs)),
                     ("clf", ComplementNB(alpha=alpha))])


MODELS = {"baseline": baseline}
