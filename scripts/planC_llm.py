"""Plan C: LLM members (zero-shot and per-fold QLoRA).  NOT RUN until Dr. Marin approves.
    python -m scripts.planC_llm --mode zeroshot --llm qwen7b --approved
    python -m scripts.planC_llm --mode qlora    --llm qwen7b --approved [--cv 42] [--seeds 42]
    python -m scripts.planC_llm --mode qlora    --llm qwen05b --smoke      (code test on fake text)
    python -m scripts.planC_llm --mode qlora    --llm qwen7b  --timing     (speed test, fake text)

Runs on Colab (GPU). Without --approved the script refuses to read the lab
data: sending more lab text through new models on Google's machines needs
Dr. Marin's OK first. --smoke uses a few made-up sentences instead.

Outputs: results/oof_pC_<mode>_<llm>__cv<cv>.csv, same format as every other
member, so the ensemble and Phase 5 scripts can read them unchanged.
"""
import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from src.evaluate import fold_metrics, log_experiment, summarize
from src.finetune import cross_validate_finetune
from src.folds import get_folds
from src.llm import LLM_MODELS, QLORA_HP, ZS_HP, qlora_train_and_predict, zero_shot_probs
from src.load import PROJECT_ROOT, load_threads
from src.represent import build_texts

RESULTS = PROJECT_ROOT / "results"

SMOKE_TEXTS = ["Selling fresh CVV and fullz, escrow accepted", "Best sourdough recipe, any tips?",
               "New ransomware builder with crypter, PM for price", "Looking for a used bike in Berlin",
               "DDoS service, 100 Gbps, cheap monthly plans", "Which VPN do you use for streaming?",
               "Phishing kit for a bank login page, updated", "Recommend a good sci-fi novel"] * 2
SMOKE_LABELS = np.array([1, 0] * 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zeroshot", "qlora"], required=True)
    ap.add_argument("--llm", choices=LLM_MODELS, default="qwen7b")
    ap.add_argument("--cv", default="42")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--approved", action="store_true",
                    help="confirm Dr. Marin approved running LLMs on the lab data on Colab")
    ap.add_argument("--smoke", action="store_true", help="test the code on made-up text")
    ap.add_argument("--timing", action="store_true",
                    help="estimate minutes per QLoRA fold on made-up 512-token text (no lab data)")
    args = ap.parse_args()
    model_name = LLM_MODELS[args.llm]

    if args.timing:
        return timing(model_name)

    if args.smoke:
        texts, y = SMOKE_TEXTS, SMOKE_LABELS
        fold = (np.arange(len(y)) // 2) % 2  # pairs (pos, neg) alternate folds: both classes in each
        threads = None
    else:
        if not args.approved:
            raise SystemExit("Refusing to run on the lab data without --approved "
                             "(needs Dr. Marin's OK: see docs/planC_preregistration_DRAFT.md).")
        threads = load_threads()
        texts = build_texts(threads, "title_first")
        y = threads["label"].to_numpy()
        fold = get_folds(threads, args.cv)

    name = f"pC_{args.mode}_{args.llm}"
    print(f"{name}: {model_name}, folds={args.cv}", flush=True)
    if args.mode == "zeroshot":
        # No training, so the same probabilities serve every fold set; cache them once.
        cache = RESULTS / "llm_cache" / f"{name}.npy"
        if not args.smoke and cache.exists():
            prob = np.load(cache)
        else:
            prob = zero_shot_probs(model_name, texts)
            if not args.smoke:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, prob)
        hp, seconds, seeds = ZS_HP, 0.0, []
    else:
        seeds = [int(s) for s in args.seeds.split(",")]
        per_seed, seconds = [], 0.0
        for seed in seeds:
            _, oof, sec = cross_validate_finetune(
                model_name, texts, y, fold, seed=seed,
                run_name=f"{name}_s{seed}_cv{args.cv}{'_SMOKE' if args.smoke else ''}",
                hp=QLORA_HP, train_fn=qlora_train_and_predict)
            per_seed.append(oof)
            seconds += sec
        prob, hp = np.mean(per_seed, axis=0), QLORA_HP

    if args.smoke:
        print("smoke test OK; probabilities:", np.round(prob, 3).tolist())
        return

    pf = pd.DataFrame([{"fold": k, **fold_metrics(y[fold == k], prob[fold == k])}
                       for k in sorted(np.unique(fold))])
    s = summarize(pf)
    print(f"RESULT {name}, folds={args.cv}: F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}  "
          f"(P {s['precision_mean']:.3f}, R {s['recall_mean']:.3f}, AUC {s['roc_auc_mean']:.3f}, "
          f"Brier {s['brier_mean']:.3f})")
    pd.DataFrame({"topic_id": threads.topic_id, "label": y, "fold": fold, "prob": prob}).to_csv(
        RESULTS / f"oof_{name}__cv{args.cv}.csv", index=False)
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"{name}__cv{args.cv}", "model": name, "text": "title_first",
                    "clean": "none", "cv_seed": args.cv, "n_folds": len(pf), **s,
                    "train_seconds": round(seconds, 1),
                    "note": f"planC {args.mode}, {model_name}, seeds {seeds}, hp {json.dumps(hp)}"})


def timing(model_name, n=40):
    """Train 1 epoch on n made-up threads of ~512 tokens and extrapolate to a real fold
    (800 training threads x QLORA_HP epochs + 200 test threads). Uses no lab data and
    prints no score, so the 7B-vs-3B decision is made on speed alone."""
    import time
    from src.llm import qlora_train_and_predict
    long_texts = [(t + ". ") * 60 for t in SMOKE_TEXTS[:8]] * (n // 8)
    labels = np.array([1, 0] * (n // 2))
    t0 = time.time()
    qlora_train_and_predict(model_name, long_texts, labels, long_texts[:8], 42,
                            {**QLORA_HP, "epochs": 1})
    sec = time.time() - t0
    per_fold = sec * (800 / n) * QLORA_HP["epochs"] / 60
    print(f"TIMING {model_name}: {sec:.0f}s for {n} threads x 1 epoch "
          f"-> about {per_fold:.0f} min per fold, {5 * per_fold:.0f} min per 5-fold run")


if __name__ == "__main__":
    main()
