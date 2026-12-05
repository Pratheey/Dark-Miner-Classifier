"""One place to get fold assignments, so every script uses the same ones.

    "42"       the official folds, data/folds.csv (StratifiedKFold, seed 42)
    "grouped"  duplicate-aware folds, data/folds_grouped.csv (see src/dedup.py)
    any other integer: fresh StratifiedKFold with that seed (robustness checks)
"""
import pandas as pd

from src.evaluate import load_or_create_folds, make_folds


def get_folds(threads, cv="42"):
    cv = str(cv)
    if cv == "42":
        return load_or_create_folds(threads)
    if cv == "grouped":
        from src.dedup import GROUPED_FOLDS_CSV, make_grouped_folds
        if not GROUPED_FOLDS_CSV.exists():
            make_grouped_folds(threads).to_csv(GROUPED_FOLDS_CSV, index=False)
        folds = pd.read_csv(GROUPED_FOLDS_CSV)
        fold = threads[["topic_id"]].merge(folds, on="topic_id", how="left")["fold"]
        assert fold.notna().all(), "some threads are missing from folds_grouped.csv"
        return fold.to_numpy()
    return make_folds(threads, seed=int(cv))["fold"].to_numpy()
