"""Phase 3: which text should represent a thread?  python -m scripts.phase3_representation

Protocol (fixed before running, same as Phase 2):
  1. SELECT on dev splits only: 5-fold CV with seeds 1, 2, 3 = 15 fold scores.
  2. Reference = title + first post (the current best). Every candidate is
     compared with it on the same 15 folds.
  3. The candidate with the best dev mean replaces the reference only if it
     passes the keep rule: mean F1 gain >= 0.005 AND wins >= 10 of 15 folds.
  4. REPORT once on the official seed-42 folds: reference and the winner.
Model held fixed: baseline TF-IDF + LR (C=10), raw text (Phase 2 kept no cleaning).
The block weights are a small grid searched on dev only.
"""
import datetime as dt
from functools import partial

import pandas as pd

from src.evaluate import (cross_validate, load_or_create_folds, log_experiment,
                          repeated_cross_validate, summarize)
from src.load import PROJECT_ROOT, load_threads
from src.models import baseline, blocks
from src.represent import build_blocks, build_texts

DEV_SEEDS = [1, 2, 3]
MIN_GAIN, MIN_WINS = 0.005, 10
REFERENCE = "title_first"
RESULTS = PROJECT_ROOT / "results"


def candidates(threads):
    """name -> (model input, model builder). Inputs are built once and reused."""
    out = {}
    for strat in ["title_first", "title_first3", "title_first5", "title_first10",
                  "title_first_subst20", "title_first_subst50", "title_first_last3"]:
        out[strat] = (build_texts(threads, strat), baseline)
    block_input = build_blocks(threads, reply_min_chars=20)
    for tw in [1.0, 2.0]:
        for rw in [0.0, 0.25, 0.5, 1.0]:
            out[f"blocks_t{tw:g}_r{rw:g}"] = (block_input, partial(blocks, tw, rw))
    return out


def log(name, summary, seeds, n_folds, seconds, note):
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"{name}__seed{seeds}", "model": "baseline", "text": name,
                    "clean": "none", "cv_seed": seeds, "n_folds": n_folds, **summary,
                    "train_seconds": round(seconds, 1), "note": note})


def main():
    threads = load_threads()
    cands = candidates(threads)

    print("Stage 1: every candidate on dev seeds 1,2,3")
    folds_by_name = {}
    for name, (inputs, build) in cands.items():
        per_fold, seconds = repeated_cross_validate(build, inputs, threads, DEV_SEEDS)
        s = summarize(per_fold)
        print(f"  {name:24} F1 {s['f1_mean']:.4f} +/- {s['f1_std']:.4f}  ({seconds:.0f}s)")
        log(name, s, "1,2,3", len(per_fold), seconds, "phase3 selection (dev seeds)")
        folds_by_name[name] = per_fold.assign(config=name)

    ref = folds_by_name[REFERENCE][["seed", "fold", "f1"]]
    rows = []
    for name, pf in folds_by_name.items():
        delta = pf.merge(ref, on=["seed", "fold"], suffixes=("", "_ref")).eval("f1 - f1_ref")
        rows.append({"config": name, "f1_mean": pf.f1.mean(), "f1_std": pf.f1.std(),
                     "gain": delta.mean(), "wins": int((delta > 0).sum()),
                     "losses": int((delta < 0).sum())})
    table = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    table["passes"] = (table.gain >= MIN_GAIN) & (table.wins >= MIN_WINS)
    print("\n" + table.round(4).to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "phase3_dev_summary.csv", index=False)
    pd.concat(folds_by_name.values()).to_csv(RESULTS / "phase3_dev_folds.csv", index=False)

    best = table.iloc[0]
    winner = best.config if (best.config != REFERENCE and best.passes) else REFERENCE
    print(f"\nBest on dev: {best.config} (gain {best.gain:+.4f}, wins {best.wins}/15) "
          f"-> {'SWITCH to ' + winner if winner != REFERENCE else 'keep ' + REFERENCE}")

    print("\nStage 2: report on the official seed-42 folds (looked at once)")
    fold = load_or_create_folds(threads)
    for name in dict.fromkeys([REFERENCE, winner]):
        inputs, build = cands[name]
        per_fold, oof, seconds = cross_validate(build, inputs, threads["label"], fold)
        s = summarize(per_fold)
        print(f"  {name}: F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}")
        pd.DataFrame({"topic_id": threads.topic_id, "label": threads.label, "fold": fold,
                      "prob": oof}).to_csv(RESULTS / f"oof_baseline__{name}__seed42.csv", index=False)
        log(name, s, 42, 5, seconds, "phase3 official report")


if __name__ == "__main__":
    main()
