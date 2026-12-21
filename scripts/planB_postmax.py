"""Plan B step 3: per-post max scoring (docs/planB_preregistration.md, step 3).
    python -m scripts.planB_postmax

Training is unchanged (title + first post per thread). At test time each
scored post (first post + replies of 20+ chars among the first 20 posts)
becomes title + post; the thread's score is the max over its posts.
Models: paper baseline and the Plan A LogReg member; original labels;
official seed-42 folds. Prints numbers only, never text.
"""
import datetime as dt

import numpy as np
import pandas as pd

from scripts.planB_paper_baseline import paper_baseline
from src.evaluate import fold_metrics, log_experiment, summarize
from src.folds import get_folds
from src.load import PROJECT_ROOT, load_threads
from src.models import tuned_logreg
from src.represent import _join, build_texts

RESULTS = PROJECT_ROOT / "results"
MIN_CHARS, FIRST_N = 20, 20
MODELS = {
    "pB_paper_char26_linsvc": (paper_baseline, "paper baseline"),
    "pA_logreg_C30_mindf1": (lambda: tuned_logreg(C=30, min_df=1), "LogReg member"),
}


def scored_posts(thread):
    """First post always; then replies among the first FIRST_N posts with MIN_CHARS+ chars."""
    posts = thread["posts"]
    keep = [posts[0]] + [r for r in posts[1:FIRST_N] if len(r.strip()) >= MIN_CHARS]
    return [_join([thread["title"], p]) for p in keep]


def run_model(stem, build, threads, fold):
    y = threads["label"].to_numpy()
    first_texts = np.asarray(build_texts(threads, "title_first"), dtype=object)
    per_thread = [scored_posts(t) for _, t in threads.iterrows()]
    first, pmax = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for k in sorted(np.unique(fold)):
        train, test = fold != k, fold == k
        model = build().fit(first_texts[train], y[train])
        first[test] = model.predict_proba(first_texts[test])[:, 1]
        idx = np.flatnonzero(test)
        flat = [p for i in idx for p in per_thread[i]]
        owner = np.repeat(idx, [len(per_thread[i]) for i in idx])
        probs = model.predict_proba(np.asarray(flat, dtype=object))[:, 1]
        pmax[idx] = pd.Series(probs).groupby(owner).max().reindex(idx).to_numpy()
    assert not np.isnan(pmax).any() and (pmax >= first - 1e-12).all()
    return y, first, pmax, sum(len(p) for p in per_thread)


def per_fold(y, prob, fold):
    return pd.DataFrame([{"fold": k, **fold_metrics(y[fold == k], prob[fold == k])}
                         for k in sorted(np.unique(fold))])


def main():
    threads = load_threads()
    fold = get_folds(threads, "42")
    for stem, (build, disp) in MODELS.items():
        y, first, pmax, n_posts = run_model(stem, build, threads, fold)
        print(f"\n{disp}  ({n_posts} posts scored for 1,000 threads)")
        for label, prob in (("title + first post", first), ("per-post max", pmax)):
            pf = per_fold(y, prob, fold)
            s = summarize(pf)
            print(f"  {label:20s} F1 {s['f1_mean']:.3f} +/- {s['f1_std']:.3f} | per-fold "
                  + " ".join(f"{v:.3f}" for v in pf.f1)
                  + f" | P {s['precision_mean']:.3f} R {s['recall_mean']:.3f} AUC {s['roc_auc_mean']:.3f}")
        flip = (first < 0.5) & (pmax >= 0.5)
        print(f"  flips neg -> pos: {flip.sum()}  (labeled 1, fixed misses: {(flip & (y == 1)).sum()}; "
              f"labeled 0, new false alarms: {(flip & (y == 0)).sum()})")

        name = f"{stem}_postmax"
        pd.DataFrame({"topic_id": threads.topic_id, "label": y, "fold": fold, "prob": pmax}).to_csv(
            RESULTS / f"oof_{name}__cv42.csv", index=False)
        s = summarize(per_fold(y, pmax, fold))
        if stem.startswith("pB_"):
            s["brier_mean"] = s["brier_std"] = np.nan
        log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                        "experiment": f"{name}__cv42", "model": stem, "text": "postmax_first20_min20",
                        "clean": "none", "cv_seed": "42", "n_folds": 5, **s, "train_seconds": 0.0,
                        "note": "planB step 3 per-post max (pre-registered); trained on title+first "
                                f"post; flips neg->pos {int(flip.sum())}; Mac"})


if __name__ == "__main__":
    main()
