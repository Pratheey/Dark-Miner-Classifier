"""Model builders. Each returns a fresh, *unfitted* sklearn Pipeline.

Returning an unfitted pipeline matters: the CV loop fits a new copy inside each
training fold, so the vectorizer's vocabulary and IDF weights never see the test fold.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.clean import word_vectorizer_kwargs

SEED = 42


def baseline(steps=()):
    """Word 1-2-gram TF-IDF + char_wb 3-5-gram TF-IDF -> logistic regression.

    Word n-grams capture vocabulary ("cvv", "fullz"); character n-grams survive
    misspellings and obfuscation ("c.v.v", "fu11z") that word tokens would miss.
    sublinear_tf uses 1 + log(tf), so a word repeated 50 times in a spam post
    doesn't dominate. min_df=2 drops terms seen in only one training thread.

    `steps` are Phase 2 cleaning options that change the vectorizers
    (keep_case, stopwords, stem, lemma); text-rewriting steps happen earlier.
    """
    lowercase = "keep_case" not in steps
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                 sublinear_tf=True, min_df=2,
                                 **word_vectorizer_kwargs(steps))),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 sublinear_tf=True, min_df=2, lowercase=lowercase)),
    ])
    clf = LogisticRegression(C=10, class_weight="balanced", max_iter=2000,
                             random_state=SEED)
    return Pipeline([("features", features), ("clf", clf)])


MODELS = {"baseline": baseline}
