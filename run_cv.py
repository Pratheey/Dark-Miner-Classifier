"""Run one cross-validation experiment and log it.

Examples:
    python run_cv.py --model baseline --text title_first
    python run_cv.py --model baseline --text title_first --clean nfkc,tags
    python run_cv.py --model baseline --text title --cv-seed 0

With --cv-seed 42 (the default) the saved folds in data/folds.csv are used.
Any other seed builds fresh folds in memory (for seed-robustness checks).
"""
import argparse
import datetime as dt

import pandas as pd

from src.clean import apply_text_steps, parse_steps
from src.evaluate import (cross_validate, load_or_create_folds, log_experiment,
                          make_folds, summarize)
from src.load import PROJECT_ROOT, load_threads
from src.models import MODELS
from src.represent import STRATEGIES, build_texts

RESULTS = PROJECT_ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="baseline")
    ap.add_argument("--text", choices=STRATEGIES, default="title_first")
    ap.add_argument("--clean", default="none", help="comma-separated cleaning steps")
    ap.add_argument("--cv-seed", type=int, default=42)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    steps = parse_steps(args.clean)
    threads = load_threads()
    if args.cv_seed == 42:
        fold = load_or_create_folds(threads)
    else:
        fold = make_folds(threads, seed=args.cv_seed)["fold"].to_numpy()

    texts = [apply_text_steps(t, steps) for t in build_texts(threads, args.text)]
    build = lambda: MODELS[args.model](steps)  # noqa: E731 - fresh model per fold
    per_fold, oof, seconds = cross_validate(build, texts, threads["label"], fold)
    summary = summarize(per_fold)

    clean_name = "+".join(steps) or "none"
    name = f"{args.model}__{args.text}__{clean_name}__seed{args.cv_seed}"
    print(per_fold.round(3).to_string(index=False))
    print(f"\n{name}: F1 = {summary['f1_mean']:.3f} +/- {summary['f1_std']:.3f}  ({seconds:.1f}s)")

    # Out-of-fold probabilities for every thread
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame({"topic_id": threads["topic_id"], "label": threads["label"],
                  "fold": fold, "prob": oof}).to_csv(RESULTS / f"oof_{name}.csv", index=False)

    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": name, "model": args.model, "text": args.text,
                    "clean": clean_name, "cv_seed": args.cv_seed, "n_folds": len(per_fold),
                    **summary, "train_seconds": round(seconds, 1), "note": args.note})


if __name__ == "__main__":
    main()
