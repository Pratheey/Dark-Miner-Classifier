"""Plan A member 1: TF-IDF + logistic regression, rerun on the corrected thread text.
    python -m scripts.planA_classical            (official folds)
    python -m scripts.planA_classical --cv 100   (Phase 5 robustness seeds / 'grouped')

Settings were chosen in Phase 4 on the dev seeds (C=30, min_df=1) and are
NOT re-tuned: the only change is the first-post fix in src/load.py.
"""
import argparse
import datetime as dt

import pandas as pd

from src.evaluate import cross_validate, log_experiment, summarize
from src.folds import get_folds
from src.load import PROJECT_ROOT, load_threads
from src.models import tuned_logreg
from src.represent import build_texts

RESULTS = PROJECT_ROOT / "results"
NAME = "pA_logreg_C30_mindf1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", default="42")
    args = ap.parse_args()
    run(args.cv)


def run(cv="42"):
    args = argparse.Namespace(cv=str(cv))

    threads = load_threads()
    texts = build_texts(threads, "title_first")
    fold = get_folds(threads, args.cv)
    per_fold, oof, seconds = cross_validate(lambda: tuned_logreg(C=30, min_df=1), texts,
                                            threads["label"], fold)
    s = summarize(per_fold)
    print(f"RESULT {NAME}, folds={args.cv}: F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}  "
          f"(P {s['precision_mean']:.3f}, R {s['recall_mean']:.3f}, AUC {s['roc_auc_mean']:.3f}, "
          f"Brier {s['brier_mean']:.3f})")
    pd.DataFrame({"topic_id": threads.topic_id, "label": threads.label, "fold": fold,
                  "prob": oof}).to_csv(RESULTS / f"oof_{NAME}__cv{args.cv}.csv", index=False)
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"{NAME}__cv{args.cv}", "model": "logreg", "text": "title_first",
                    "clean": "none", "cv_seed": args.cv, "n_folds": 5, **s,
                    "train_seconds": round(seconds, 1),
                    "note": "planA member; first post = lowest post_id (fixed)"})


if __name__ == "__main__":
    main()
