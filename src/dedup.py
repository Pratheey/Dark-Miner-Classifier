"""Near-duplicate threads and duplicate-aware ("grouped") CV folds.

Why: spammers repost the same ad as separate threads. If one copy is in the
training folds and another in the test fold, the model is partly graded on
text it has already seen, which inflates F1. Grouped CV keeps every cluster
of near-duplicates inside ONE fold, so that can't happen.

How duplicates are found: character 3-5-gram TF-IDF of title + first post,
cosine similarity > 0.9 (the brief's suggestion), then clusters = connected
groups of such pairs (if A~B and B~C, then A, B and C form one cluster).

Leakage note: this vectorizer is fit on ALL threads, but it never sees labels
and is not part of any model. It only decides which threads must stay
together when the folds are drawn, i.e. it shapes the evaluation, not the
classifier.
"""
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from src.load import PROJECT_ROOT
from src.represent import build_texts

DUP_THRESHOLD = 0.9
GROUPED_FOLDS_CSV = PROJECT_ROOT / "data" / "folds_grouped.csv"


def similarity_matrix(threads):
    texts = build_texts(threads, "title_first")
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(texts)
    S = (X @ X.T).tocsr()  # rows are L2-normalized, so this is cosine similarity
    S.setdiag(0)
    S.eliminate_zeros()
    return S


def duplicate_clusters(threads, threshold=DUP_THRESHOLD):
    """Cluster id per thread; threads with no near-duplicate get their own id."""
    _, cluster = connected_components(similarity_matrix(threads) > threshold, directed=False)
    return cluster


def make_grouped_folds(threads, seed=42, n_splits=5):
    """Stratified by label (as close as the clusters allow), clusters never split."""
    groups = duplicate_clusters(threads)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.empty(len(threads), dtype=int)
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(threads)), threads["label"], groups)):
        fold[test_idx] = k
    return pd.DataFrame({"topic_id": threads["topic_id"].values, "fold": fold, "dup_cluster": groups})


def report(threads, fold, threshold=DUP_THRESHOLD):
    """How many near-duplicate pairs exist, and how many cross the given folds."""
    S = similarity_matrix(threads)
    A = (S > threshold).tocoo()
    pairs = [(i, j) for i, j in zip(A.row, A.col) if i < j]
    y = threads["label"].to_numpy()
    sizes = np.bincount(duplicate_clusters(threads, threshold))
    return {"threshold": threshold, "pairs": len(pairs),
            "pairs_crossing_folds": sum(fold[i] != fold[j] for i, j in pairs),
            "pairs_with_conflicting_labels": sum(y[i] != y[j] for i, j in pairs),
            "clusters": int((sizes > 1).sum()), "threads_in_clusters": int(sizes[sizes > 1].sum()),
            "largest_cluster": int(sizes.max())}
