"""Plan A: fine-tune a transformer with several training seeds and average them.
    python -m scripts.planA_finetune --model deberta_base --max-length 512 --trunc head_tail --seeds 42,43,44
    python -m scripts.planA_finetune --model deberta --seeds 42            (rerun on fixed text)
    python -m scripts.planA_finetune --model deberta_base ... --cv 100     (Phase 5: another CV seed)
    python -m scripts.planA_finetune --model deberta_base ... --cv grouped (Phase 5: duplicate-aware folds)

Every setting is fixed in docs/planA_preregistration.md BEFORE the run.
Seed averaging: each training seed gives a slightly different model (random
classification-layer start, batch order). Averaging their probabilities
cancels part of that luck, so the result depends less on one lucky/unlucky run.

Outputs (results/, git-ignored):
  oof_<name>_s<seed>__cv<cv>.csv   one file per training seed
  oof_<name>__cv<cv>.csv           the seed average (the model's official output)
"""
import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from src.evaluate import fold_metrics, log_experiment, summarize
from src.finetune import FINETUNE_MODELS, HPARAMS, cross_validate_finetune
from src.folds import get_folds
from src.load import PROJECT_ROOT, load_threads
from src.relabel import LABEL_SETS, SUFFIX, get_labels
from src.represent import build_texts

RESULTS = PROJECT_ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=FINETUNE_MODELS, required=True)
    ap.add_argument("--max-length", type=int, default=HPARAMS["max_length"])
    ap.add_argument("--trunc", choices=["head", "head_tail"], default="head")
    ap.add_argument("--seeds", default="42", help="comma-separated training seeds")
    ap.add_argument("--cv", default="42", help="'42' (official), another integer seed, or 'grouped'")
    ap.add_argument("--tag", default="pA")
    ap.add_argument("--labels", choices=LABEL_SETS, default="original")
    args = ap.parse_args()
    run(args.model, args.max_length, args.trunc, [int(s) for s in args.seeds.split(",")],
        args.cv, args.tag, labels=args.labels)


def run(model, max_length, trunc, seeds, cv="42", tag="pA", require_cached=False,
        labels="original"):
    """Fine-tune `model` with each training seed on the given folds; save and log the seed average."""
    args = argparse.Namespace(model=model, max_length=max_length, trunc=trunc, cv=str(cv), tag=tag)
    hp = {**HPARAMS, "max_length": args.max_length, "truncation": args.trunc}
    threads = load_threads()
    texts = build_texts(threads, "title_first")
    fold = get_folds(threads, args.cv)
    y = get_labels(threads, labels)
    name = f"{args.tag}_ft_{args.model}_{args.max_length}{'ht' if args.trunc == 'head_tail' else ''}" + SUFFIX[labels]

    print(f"Fine-tuning {FINETUNE_MODELS[args.model]}, folds={args.cv}, seeds={seeds}; {hp}")
    per_seed, all_seconds = [], 0.0
    for seed in seeds:
        print(f"\n  == training seed {seed}")
        per_fold, oof, seconds = cross_validate_finetune(
            FINETUNE_MODELS[args.model], texts, y, fold, seed=seed,
            run_name=f"{name}_s{seed}_cv{args.cv}", hp=hp, require_cached=require_cached)
        all_seconds += seconds
        per_seed.append(oof)
        s = summarize(per_fold.drop(columns=["last_loss", "retried"]))
        print(f"  seed {seed}: F1 {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}; "
              f"retried folds: {int(per_fold.retried.sum())}")
        pd.DataFrame({"topic_id": threads.topic_id, "label": y, "fold": fold, "prob": oof}).to_csv(
            RESULTS / f"oof_{name}_s{seed}__cv{args.cv}.csv", index=False)

    # The model's official output = average of the seeds' probabilities.
    avg = np.mean(per_seed, axis=0)
    pf = pd.DataFrame([{"fold": k, **fold_metrics(y[fold == k], avg[fold == k])}
                       for k in sorted(np.unique(fold))])
    s = summarize(pf)
    print(f"\n  RESULT {name} (avg of {len(seeds)} seeds), folds={args.cv}: "
          f"F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}  (P {s['precision_mean']:.3f}, "
          f"R {s['recall_mean']:.3f}, AUC {s['roc_auc_mean']:.3f}, Brier {s['brier_mean']:.3f})  "
          f"{all_seconds / 60:.1f} min")
    print("  per-fold F1:", " ".join(f"{v:.3f}" for v in pf.f1))
    pd.DataFrame({"topic_id": threads.topic_id, "label": y, "fold": fold, "prob": avg}).to_csv(
        RESULTS / f"oof_{name}__cv{args.cv}.csv", index=False)
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"{name}__cv{args.cv}", "model": name, "text": "title_first",
                    "clean": "none", "cv_seed": args.cv, "n_folds": len(pf), **s,
                    "train_seconds": round(all_seconds, 1),
                    "note": f"planA fine-tune, avg of seeds {seeds}, fixed hparams {json.dumps(hp)}"
                            + ("" if labels == "original" else f"; labels={labels} (planB step 2)")})


if __name__ == "__main__":
    main()
