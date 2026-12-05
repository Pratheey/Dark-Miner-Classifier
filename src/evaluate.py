"""Fixed CV folds, the per-fold training loop, and metrics."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from src.load import PROJECT_ROOT

FOLDS_CSV = PROJECT_ROOT / "data" / "folds.csv"
THRESHOLD = 0.5  # fixed by the task spec; never tune this


def make_folds(threads, seed=42, n_splits=5):
    """Assign each thread a fold number 0..4, stratified by label."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.empty(len(threads), dtype=int)
    for k, (_, test_idx) in enumerate(skf.split(np.zeros(len(threads)), threads["label"])):
        fold[test_idx] = k
    return pd.DataFrame({"topic_id": threads["topic_id"].values, "fold": fold})


def load_or_create_folds(threads, path=FOLDS_CSV, seed=42):
    """The seed-42 folds are saved once and reused by every experiment."""
    if path.exists():
        folds = pd.read_csv(path)
    else:
        folds = make_folds(threads, seed=seed)
        folds.to_csv(path, index=False)
    # Align to the thread order and make sure every thread has a fold.
    fold = threads[["topic_id"]].merge(folds, on="topic_id", how="left")["fold"]
    assert fold.notna().all(), "some threads are missing from folds.csv"
    return fold.to_numpy()


def fold_metrics(y_true, prob):
    pred = (prob >= THRESHOLD).astype(int)
    return {
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "brier": brier_score_loss(y_true, prob),
    }


def cross_validate(build_model, texts, y, fold):
    """Train a fresh model on 4 folds, predict the 5th, five times.

    Returns (per-fold metrics DataFrame, out-of-fold probabilities, seconds).
    Every thread gets exactly one out-of-fold probability, from the one model
    that never saw it during training.
    """
    # Text input is either a list of strings or a DataFrame of text columns
    # (Phase 3 blocks); select rows the right way for each.
    if isinstance(texts, pd.DataFrame):
        take = lambda mask: texts[mask]  # noqa: E731 - boolean row mask
    elif isinstance(texts, np.ndarray) and texts.dtype != object:
        take = lambda mask: texts[mask]  # noqa: E731 - numeric features (embeddings)
    else:
        arr = np.asarray(texts, dtype=object)
        take = lambda mask: arr[mask]  # noqa: E731
    y = np.asarray(y)
    oof = np.full(len(y), np.nan)
    rows = []
    start = time.time()
    for k in sorted(np.unique(fold)):
        train, test = fold != k, fold == k
        model = build_model()                       # unfitted
        model.fit(take(train), y[train])            # fit on training fold only
        oof[test] = model.predict_proba(take(test))[:, 1]
        rows.append({"fold": k, **fold_metrics(y[test], oof[test])})
    return pd.DataFrame(rows), oof, time.time() - start


def repeated_cross_validate(build_model, texts, threads, seeds):
    """Run 5-fold CV once per seed (fresh folds each time) and stack the
    per-fold results, tagged with the seed. 3 seeds -> 15 fold scores."""
    frames, seconds = [], 0.0
    for seed in seeds:
        fold = make_folds(threads, seed=seed)["fold"].to_numpy()
        per_fold, _, s = cross_validate(build_model, texts, threads["label"], fold)
        frames.append(per_fold.assign(seed=seed))
        seconds += s
    return pd.concat(frames, ignore_index=True), seconds


def log_experiment(row, path=None):
    """Append one row to results/experiments.csv. Reads and rewrites the file
    so that rows with new columns (added in later phases) still line up."""
    path = path or PROJECT_ROOT / "results" / "experiments.csv"
    path.parent.mkdir(exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def summarize(per_fold):
    """Mean and std across folds for each metric (std with ddof=1, i.e. sample std)."""
    out = {}
    for col in per_fold.columns.drop(["fold", "seed"], errors="ignore"):
        out[f"{col}_mean"] = per_fold[col].mean()
        out[f"{col}_std"] = per_fold[col].std()
    return out
