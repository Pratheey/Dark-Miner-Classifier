"""Model builders. Each returns a fresh, *unfitted* sklearn Pipeline.

Returning an unfitted pipeline matters: the CV loop fits a new copy inside each
training fold, so the vectorizer's vocabulary and IDF weights never see the test fold.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

SEED = 42


def baseline():
    """Word 1-2-gram TF-IDF + char_wb 3-5-gram TF-IDF -> logistic regression.

    Word n-grams capture vocabulary ("cvv", "fullz"); character n-grams survive
    misspellings and obfuscation ("c.v.v", "fu11z") that word tokens would miss.
    sublinear_tf uses 1 + log(tf), so a word repeated 50 times in a spam post
    doesn't dominate. min_df=2 drops terms seen in only one training thread.
    """
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                 sublinear_tf=True, min_df=2)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 sublinear_tf=True, min_df=2)),
    ])
    clf = LogisticRegression(C=10, class_weight="balanced", max_iter=2000,
                             random_state=SEED)
    return Pipeline([("features", features), ("clf", clf)])


MODELS = {"baseline": baseline}
