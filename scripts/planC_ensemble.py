"""Plan C final model: the pre-registered 3-vote average.  Run on the student's Mac.
    python -m scripts.planC_ensemble [--cv 42] [--qlora qwen7b|qwen3b]

Rule (docs/planC_preregistration_DRAFT.md, decided 2026-12-23 before any Plan C
result): equal average of three votes, the Plan A final ensemble (one unit),
qlora, and zs_cal. Only this combination is computed.

zs_cal = zero-shot P(Yes) recalibrated inside each training fold (Platt
scaling): for test fold k, fit a 1-feature logistic regression (no penalty)
on logit(P_zs) of the other folds vs their labels, and apply it to fold k.

On fold sets where the Plan A ensemble file does not exist (Phase 5), only
zs_cal is computed and the final model is skipped.
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from src.evaluate import fold_metrics, log_experiment, summarize
from src.load import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results"
EPS = 1e-6


def calibrate_zero_shot(prob, y, fold):
    """Out-of-fold Platt scaling of zero-shot probabilities."""
    x = logit(np.clip(prob, EPS, 1 - EPS)).reshape(-1, 1)
    out = np.empty(len(prob))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        lr = LogisticRegression(C=np.inf).fit(x[tr], y[tr])
        out[te] = lr.predict_proba(x[te])[:, 1]
    return out


def read_oof(stem, cv, col):
    return pd.read_csv(RESULTS / f"oof_{stem}__cv{cv}.csv").rename(columns={"prob": col})


def merge(frames):
    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on="topic_id", suffixes=("", "_dup"), validate="one_to_one")
        for c in ("label", "fold"):
            assert (merged[c] == merged[f"{c}_dup"]).all(), f"members disagree on {c}"
            merged = merged.drop(columns=f"{c}_dup")
    assert len(merged) == 1000
    return merged


def report(name, df, prob_col, cv, note):
    pf = pd.DataFrame([{"fold": k, **fold_metrics(g["label"], g[prob_col])}
                       for k, g in df.groupby("fold")])
    s = summarize(pf)
    print(f"RESULT {name}, folds={cv}: F1 = {s['f1_mean']:.3f} +/- {s['f1_std']:.3f}  "
          f"(P {s['precision_mean']:.3f}, R {s['recall_mean']:.3f}, AUC {s['roc_auc_mean']:.3f}, "
          f"Brier {s['brier_mean']:.3f})")
    print("per-fold F1:", " ".join(f"{v:.3f}" for v in pf.f1))
    out = df[["topic_id", "label", "fold", prob_col]].rename(columns={prob_col: "prob"})
    out.to_csv(RESULTS / f"oof_{name}__cv{cv}.csv", index=False)
    log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "experiment": f"{name}__cv{cv}", "model": name, "text": "title_first",
                    "clean": "none", "cv_seed": cv, "n_folds": len(pf), **s,
                    "train_seconds": 0.0, "note": note})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", default="42")
    ap.add_argument("--qlora", choices=["qwen7b", "qwen3b"], default="qwen7b",
                    help="which qlora run the size rule picked")
    args = ap.parse_args()

    zs = read_oof("pC_zeroshot_qwen7b", args.cv, "zs")
    ql = read_oof(f"pC_qlora_{args.qlora}", args.cv, "qlora")
    df = merge([zs, ql])
    df["zs_cal"] = calibrate_zero_shot(df["zs"].to_numpy(), df["label"].to_numpy(),
                                       df["fold"].to_numpy())
    report("pC_zs_cal_qwen7b", df, "zs_cal", args.cv,
           "planC zs_cal: zero-shot qwen7b, Platt scaling fit inside training folds")

    planA = RESULTS / f"oof_pA_final_ensemble__cv{args.cv}.csv"
    if not planA.exists():
        print(f"no Plan A ensemble on folds {args.cv}: final 3-vote model skipped (Phase 5)")
        return
    df = merge([df, read_oof("pA_final_ensemble", args.cv, "planA")])
    df["final"] = df[["planA", "qlora", "zs_cal"]].mean(axis=1)
    report("pC_final_3vote", df, "final", args.cv,
           f"planC pre-registered equal average of planA ensemble + qlora {args.qlora} + zs_cal")


if __name__ == "__main__":
    main()
