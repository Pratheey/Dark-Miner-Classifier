"""Leakage check: near-duplicate threads across folds.  python -m scripts.dedup_check

Reports how many near-duplicate pairs exist and how many cross the official
folds, then builds the duplicate-aware folds (data/folds_grouped.csv) used to
rerun the final model in Phase 5. Uses no model and no labels to build groups,
so it adds no look at any score.
"""
import numpy as np

from src.dedup import GROUPED_FOLDS_CSV, make_grouped_folds, report
from src.folds import get_folds
from src.load import load_threads


def main():
    threads = load_threads()
    official = get_folds(threads, "42")
    for thr in (0.8, 0.9, 0.95):
        print("official folds:", report(threads, official, thr))

    grouped = make_grouped_folds(threads)
    grouped.to_csv(GROUPED_FOLDS_CSV, index=False)
    g = grouped["fold"].to_numpy()
    print("grouped folds: ", report(threads, g))
    y = threads["label"].to_numpy()
    print("grouped fold sizes:", np.bincount(g).tolist(),
          " positives per fold:", [int(y[g == k].sum()) for k in range(5)])
    print(f"saved {GROUPED_FOLDS_CSV}")


if __name__ == "__main__":
    main()
