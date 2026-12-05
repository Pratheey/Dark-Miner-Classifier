"""Phase 2: which cleaning steps help? Run with:  python -m scripts.phase2_cleaning

Protocol (decided before running, so the result can't be steered):
  1. SELECT on dev splits only: 5-fold CV repeated with seeds 1, 2, 3 = 15 fold
     scores per config. The official seed-42 folds are not looked at here.
  2. Each step is compared with the baseline on the SAME 15 folds (paired).
     Keep rule: mean F1 gain >= 0.005 AND better on >= 10 of 15 folds.
  3. Alternatives (emoji_strip vs emoji_text, stem vs lemma): if both pass,
     keep the one with the larger gain.
  4. Combine all kept steps, check the combination with the same rule.
  5. REPORT once on the official seed-42 folds: baseline and chosen config.
Model and thread text stay fixed: baseline TF-IDF + LR on title + first post.
"""
import datetime as dt

import pandas as pd

from src.clean import TEXT_STEP_ORDER, apply_text_steps
from src.evaluate import (cross_validate, load_or_create_folds, log_experiment,
                          repeated_cross_validate, summarize)
from src.load import PROJECT_ROOT, load_threads
from src.models import baseline
from src.represent import build_texts

DEV_SEEDS = [1, 2, 3]
MIN_GAIN = 0.005
MIN_WINS = 10
ALTERNATIVES = [("emoji_strip", "emoji_text"), ("stem", "lemma")]
SINGLE_STEPS = ["nfkc", "emoji_strip", "emoji_text", "tags", "deobf",
                "keep_case", "stopwords", "stem", "lemma"]
RESULTS = PROJECT_ROOT / "results"


def name_of(steps):
    return "+".join(steps) or "none"


def run_dev(threads, raw_texts, steps):
    texts = [apply_text_steps(t, steps) for t in raw_texts]
    per_fold, seconds = repeated_cross_validate(lambda: baseline(steps), texts, threads, DEV_SEEDS)
    summary = summarize(per_fold)
    print(f"  {name_of(steps):35} F1 {summary['f1_mean']:.4f} +/- {summary['f1_std']:.4f}  ({seconds:.0f}s)")
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"phase2_dev__{name_of(steps)}", "model": "baseline",
                    "text": "title_first", "clean": name_of(steps),
                    "cv_seed": "1,2,3", "n_folds": len(per_fold), **summary,
                    "train_seconds": round(seconds, 1), "note": "phase2 selection (dev seeds)"})
    return per_fold.assign(config=name_of(steps))


def compare(per_fold, base):
    """Paired comparison on identical (seed, fold) pairs."""
    merged = per_fold.merge(base, on=["seed", "fold"], suffixes=("", "_base"))
    delta = merged["f1"] - merged["f1_base"]
    gain, wins = delta.mean(), int((delta > 0).sum())
    return {"gain": gain, "wins": wins, "losses": int((delta < 0).sum()),
            "passes": gain >= MIN_GAIN and wins >= MIN_WINS}


def main():
    threads = load_threads()
    raw = build_texts(threads, "title_first")

    print("Stage 1: each step alone vs baseline (dev seeds 1,2,3)")
    base = run_dev(threads, raw, [])
    all_folds, rows = [base], []
    base_cols = base[["seed", "fold", "f1"]]
    for step in SINGLE_STEPS:
        pf = run_dev(threads, raw, [step])
        all_folds.append(pf)
        rows.append({"config": step, "f1_mean": pf.f1.mean(), "f1_std": pf.f1.std(),
                     **compare(pf, base_cols)})
    table = pd.DataFrame(rows)

    kept = set(table.loc[table.passes, "config"])
    for a, b in ALTERNATIVES:  # only one of each pair may stay
        if a in kept and b in kept:
            gains = table.set_index("config")["gain"]
            kept.discard(a if gains[a] < gains[b] else b)
    word_order = ["keep_case", "stopwords", "stem", "lemma"]
    chosen = [s for s in TEXT_STEP_ORDER + word_order if s in kept]
    print(f"\nKept by the rule: {chosen or 'nothing'}")

    if len(chosen) >= 2:
        print("\nStage 2: combination of kept steps vs baseline")
        pf = run_dev(threads, raw, chosen)
        all_folds.append(pf)
        result = compare(pf, base_cols)
        table = pd.concat([table, pd.DataFrame([{"config": name_of(chosen), "f1_mean": pf.f1.mean(),
                                                 "f1_std": pf.f1.std(), **result}])],
                          ignore_index=True)
        if not result["passes"]:
            # Fall back to the single best step that passed on its own.
            best = table[table.config.isin(chosen)].sort_values("gain").iloc[-1]["config"]
            print(f"  Combination failed the rule; falling back to best single step: {best}")
            chosen = [best]

    table.insert(1, "f1_base", base.f1.mean())
    print("\n" + table.round(4).to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "phase2_dev_summary.csv", index=False)
    pd.concat(all_folds).to_csv(RESULTS / "phase2_dev_folds.csv", index=False)

    print("\nStage 3: report on the official seed-42 folds (looked at once)")
    fold = load_or_create_folds(threads)
    for steps in ([], chosen) if chosen else ([],):
        texts = [apply_text_steps(t, steps) for t in raw]
        per_fold, oof, seconds = cross_validate(lambda: baseline(steps), texts, threads["label"], fold)
        s = summarize(per_fold)
        name = f"baseline__title_first__{name_of(steps)}__seed42"
        print(f"  {name}: F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}")
        pd.DataFrame({"topic_id": threads.topic_id, "label": threads.label, "fold": fold,
                      "prob": oof}).to_csv(RESULTS / f"oof_{name}.csv", index=False)
        log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                        "experiment": name, "model": "baseline", "text": "title_first",
                        "clean": name_of(steps), "cv_seed": 42, "n_folds": 5, **s,
                        "train_seconds": round(seconds, 1), "note": "phase2 official report"})


if __name__ == "__main__":
    main()
