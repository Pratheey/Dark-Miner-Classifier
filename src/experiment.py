"""Shared helpers for the 'choose on dev seeds, report once on official folds' protocol."""
import datetime as dt

import pandas as pd

from src.evaluate import (cross_validate, load_or_create_folds, log_experiment,
                          repeated_cross_validate, summarize)
from src.load import PROJECT_ROOT

DEV_SEEDS = [1, 2, 3]
RESULTS = PROJECT_ROOT / "results"


def _log(name, model, text, summary, seeds, n_folds, seconds, note):
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"{name}__seed{seeds}", "model": model, "text": text,
                    "clean": "none", "cv_seed": seeds, "n_folds": n_folds, **summary,
                    "train_seconds": round(seconds, 1), "note": note})


def dev_eval(name, inputs, build, threads, model="", text="title_first", note=""):
    """15-fold dev score (seeds 1-3). Never touches the official folds."""
    per_fold, seconds = repeated_cross_validate(build, inputs, threads, DEV_SEEDS)
    s = summarize(per_fold)
    print(f"  {name:34} F1 {s['f1_mean']:.4f} +/- {s['f1_std']:.4f}  "
          f"Brier {s['brier_mean']:.3f}  ({seconds:.0f}s)", flush=True)
    _log(name, model, text, s, "1,2,3", len(per_fold), seconds, note or "phase4 dev")
    return per_fold.assign(config=name), seconds


def official_eval(name, inputs, build, threads, model="", text="title_first", note=""):
    """Score on the official seed-42 folds; saves out-of-fold probabilities."""
    fold = load_or_create_folds(threads)
    per_fold, oof, seconds = cross_validate(build, inputs, threads["label"], fold)
    s = summarize(per_fold)
    print(f"  OFFICIAL {name}: F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}  "
          f"(P {s['precision_mean']:.3f}, R {s['recall_mean']:.3f}, "
          f"AUC {s['roc_auc_mean']:.3f}, Brier {s['brier_mean']:.3f})", flush=True)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame({"topic_id": threads.topic_id, "label": threads.label, "fold": fold,
                  "prob": oof}).to_csv(RESULTS / f"oof_{name}__seed42.csv", index=False)
    _log(name, model, text, s, 42, 5, seconds, note or "phase4 official")
    return s, oof
