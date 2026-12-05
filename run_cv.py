"""Run one cross-validation experiment and log it.

Examples:
    python run_cv.py --model baseline --text title_first
    python run_cv.py --model baseline --text title_first --clean nfkc,tags
    python run_cv.py --model baseline --text title --cv-seed 0
    python run_cv.py --model final                 # the pre-registered Plan A model
    python run_cv.py --model final --cv-seed 100   # robustness seed ('grouped' also works)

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
    ap.add_argument("--model", choices=[*MODELS, "final"], default="baseline")
    ap.add_argument("--text", choices=STRATEGIES, default="title_first")
    ap.add_argument("--clean", default="none", help="comma-separated cleaning steps")
    ap.add_argument("--cv-seed", default="42", help="integer seed, or 'grouped' (final only)")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    if args.model == "final":
        return run_final(args.cv_seed)
    args.cv_seed = int(args.cv_seed)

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


def run_final(cv):
    """5-fold CV of the final model (docs/planA_preregistration.md), member by member.

    Fine-tuned members need a GPU, unless their per-fold predictions are already
    in results/ft_partial/ (e.g. copied back from Colab): those are reused only
    when their fingerprint (model, settings, seed, exact data) matches, so this
    reproduces the reported number in seconds on a laptop.
    """
    import torch

    from scripts import planA_classical, planA_ensemble, planA_finetune
    from src.final_model import RECIPE
    assert [m["stem"] for m in RECIPE] == list(planA_ensemble.MEMBERS.values()),         "final_model.RECIPE and planA_ensemble.MEMBERS disagree"
    for member in RECIPE:
        if member["kind"] == "logreg":
            planA_classical.run(cv)
        else:
            planA_finetune.run(member["model"], member["max_length"], member["trunc"],
                               member["seeds"], cv, require_cached=not torch.cuda.is_available())
    planA_ensemble.run(cv)


if __name__ == "__main__":
    main()
