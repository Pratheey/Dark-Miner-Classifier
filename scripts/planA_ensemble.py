"""Plan A final model: the pre-registered ensemble.  python -m scripts.planA_ensemble [--cv 42]

The rule below was written in docs/planA_preregistration.md BEFORE any Plan A
member was scored, and is the ONLY combination computed: an equal-weight
average of the four members' probabilities. No alternatives, no weights.

Each member's probabilities are out-of-fold on the same folds (checked
below), so the average is still a fair out-of-fold prediction.
"""
import argparse
import datetime as dt

import pandas as pd

from src.evaluate import fold_metrics, log_experiment, summarize
from src.load import PROJECT_ROOT
from src.relabel import LABEL_SETS, SUFFIX

RESULTS = PROJECT_ROOT / "results"
MEMBERS = {
    "logreg": "pA_logreg_C30_mindf1",
    "distilroberta": "pA_ft_distilroberta_256",
    "deberta_small": "pA_ft_deberta_256",
    "deberta_base": "pA_ft_deberta_base_512ht",   # itself the average of 3 training seeds
}
NAME = "pA_final_ensemble"


def load_members(cv, labels="original"):
    merged = None
    for key, stem in MEMBERS.items():
        df = pd.read_csv(RESULTS / f"oof_{stem}{SUFFIX[labels]}__cv{cv}.csv").rename(columns={"prob": key})
        if merged is None:
            merged = df
            continue
        merged = merged.merge(df, on="topic_id", suffixes=("", "_dup"), validate="one_to_one")
        for col in ("label", "fold"):
            assert (merged[col] == merged[f"{col}_dup"]).all(), f"{key} disagrees on {col}"
            merged = merged.drop(columns=f"{col}_dup")
    assert len(merged) == 1000 and merged[list(MEMBERS)].notna().all().all()
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", default="42")
    ap.add_argument("--labels", choices=LABEL_SETS, default="original")
    args = ap.parse_args()
    run(args.cv, args.labels)


def run(cv="42", labels="original"):
    args = argparse.Namespace(cv=str(cv))
    name = NAME + SUFFIX[labels]

    df = load_members(args.cv, labels)
    df["prob"] = df[list(MEMBERS)].mean(axis=1)
    pf = pd.DataFrame([{"fold": k, **fold_metrics(g["label"], g["prob"])}
                       for k, g in df.groupby("fold")])
    s = summarize(pf)
    print(f"RESULT {name}, folds={args.cv}: F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}  "
          f"(P {s['precision_mean']:.3f}, R {s['recall_mean']:.3f}, AUC {s['roc_auc_mean']:.3f}, "
          f"Brier {s['brier_mean']:.3f})")
    print("per-fold F1:", " ".join(f"{v:.3f}" for v in pf.f1))
    df[["topic_id", "label", "fold", "prob"]].to_csv(RESULTS / f"oof_{name}__cv{args.cv}.csv",
                                                       index=False)
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"{name}__cv{args.cv}", "model": "ensemble_avg",
                    "text": "title_first", "clean": "none", "cv_seed": args.cv, "n_folds": 5,
                    **s, "train_seconds": 0.0,
                    "note": "planA pre-registered equal average of " + "+".join(MEMBERS)
                            + ("" if labels == "original" else f"; labels={labels} (planB step 2)")})


if __name__ == "__main__":
    main()
