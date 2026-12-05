"""Phase 4, rung 3: fine-tuned transformers on the official folds.
    python -m scripts.phase4_finetune --model distilroberta

Settings are fixed in src/finetune.py (decided before any run, never tuned),
so there is no dev-split stage: each model is run once on the official folds.
"""
import argparse
import datetime as dt
import json

import pandas as pd

from src.evaluate import load_or_create_folds, log_experiment, summarize
from src.finetune import FINETUNE_MODELS, HPARAMS, cross_validate_finetune
from src.load import PROJECT_ROOT, load_threads
from src.represent import build_texts

RESULTS = PROJECT_ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=FINETUNE_MODELS, default="distilroberta")
    args = ap.parse_args()

    threads = load_threads()
    texts = build_texts(threads, "title_first")
    fold = load_or_create_folds(threads)

    print(f"Fine-tuning {FINETUNE_MODELS[args.model]} on the official folds; {HPARAMS}")
    per_fold, oof, seconds = cross_validate_finetune(
        FINETUNE_MODELS[args.model], texts, threads["label"].to_numpy(), fold,
        run_name=args.model)
    s = summarize(per_fold)
    name = f"p4_ft_{args.model}"
    print(f"\n  OFFICIAL {name}: F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}  "
          f"(P {s['precision_mean']:.3f}, R {s['recall_mean']:.3f}, "
          f"AUC {s['roc_auc_mean']:.3f}, Brier {s['brier_mean']:.3f})  {seconds / 60:.1f} min")

    pd.DataFrame({"topic_id": threads.topic_id, "label": threads.label, "fold": fold,
                  "prob": oof}).to_csv(RESULTS / f"oof_{name}__seed42.csv", index=False)
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"{name}__seed42", "model": name, "text": "title_first",
                    "clean": "none", "cv_seed": 42, "n_folds": 5, **s,
                    "train_seconds": round(seconds, 1),
                    "note": "phase4 fine-tune, fixed hparams " + json.dumps(HPARAMS)})


if __name__ == "__main__":
    main()
