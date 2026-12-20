"""Plan B step 1: the DMDb paper's baseline on our official folds (reference row).
    python -m scripts.planB_paper_baseline

Settings are fixed in docs/planB_preregistration.md (step 1): char 2-6 TF-IDF
with sklearn defaults + LinearSVC() defaults (random_state=42), positive if
decision_function >= 0. Nothing here is tuned.
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.evaluate import cross_validate, log_experiment, summarize
from src.folds import get_folds
from src.load import PROJECT_ROOT, load_threads
from src.relabel import LABEL_SETS, SUFFIX, get_labels
from src.represent import build_texts

RESULTS = PROJECT_ROOT / "results"
NAME = "pB_paper_char26_linsvc"


class SigmoidSVC(BaseEstimator, ClassifierMixin):
    """LinearSVC whose predict_proba is sigmoid(decision), so P >= 0.5 <=> decision >= 0.
    Not a calibrated probability: use it for F1 and AUC only, never Brier."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        self.svc_ = LinearSVC(random_state=self.random_state).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])


def paper_baseline():
    return Pipeline([("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 6))),
                     ("clf", SigmoidSVC(random_state=42))])


def run(cv="42", labels="original"):
    name = NAME + SUFFIX[labels]
    note = "" if labels == "original" else f"labels={labels} (planB step 2)"
    threads = load_threads()
    y = get_labels(threads, labels)
    texts = build_texts(threads, "title_first")
    fold = get_folds(threads, cv)
    per_fold, oof, seconds = cross_validate(paper_baseline, texts, y, fold)
    s = summarize(per_fold)
    s["brier_mean"] = s["brier_std"] = np.nan        # sigmoid(decision) is not calibrated
    print(f"RESULT {name}, folds={cv}: F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}  "
          f"(P {s['precision_mean']:.3f}, R {s['recall_mean']:.3f}, AUC {s['roc_auc_mean']:.3f})")
    print("per-fold F1:", " ".join(f"{v:.3f}" for v in per_fold.f1))
    pd.DataFrame({"topic_id": threads.topic_id, "label": y, "fold": fold,
                  "prob": oof}).to_csv(RESULTS / f"oof_{name}__cv{cv}.csv", index=False)
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"{name}__cv{cv}", "model": "char26_linearsvc",
                    "text": "title_first", "clean": "none", "cv_seed": cv, "n_folds": 5, **s,
                    "train_seconds": round(seconds, 1),
                    "note": "planB step 1 paper baseline (DMDb Sec 4.4), pre-registered; "
                            "decision>=0; Mac" + (f"; {note}" if note else "")})
    return per_fold, oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", default="42")
    ap.add_argument("--labels", choices=LABEL_SETS, default="original")
    a = ap.parse_args()
    run(a.cv, a.labels)


if __name__ == "__main__":
    main()
