"""Phase 4, rung 4: simple ensemble (average of probabilities).
    python -m scripts.phase4_ensemble

Each combination is an equal-weight average (no weights to tune), and each
member list was written before THAT ensemble was scored. But be precise about
the order (audit, 2026-12-05): logreg+distilroberta was scored first (0.826);
the other two ensembles were added after the official scores of distilroberta,
deberta and that first ensemble had been seen. The planned rule ("best
classical + best transformer") is logreg+deberta = 0.819. The 3-model average
(0.837) is the best of three ensembles chosen after seeing official scores, so
it is slightly optimistic and must be reported that way.

Both members' out-of-fold probabilities come from the same official seed-42
folds, and each probability was made by a model that never saw that thread,
so averaging them is still a fair out-of-fold prediction.
"""
import datetime as dt

import pandas as pd

from src.evaluate import fold_metrics, log_experiment, summarize
from src.experiment import RESULTS

OOF_FILES = {
    "logreg": "oof_p4_logreg_C30_mindf1__seed42.csv",
    "distilroberta": "oof_p4_ft_distilroberta__seed42.csv",
    "deberta": "oof_p4_ft_deberta__seed42.csv",
}
# Each ensemble is an equal-weight average; the member lists were written
# down before computing the ensemble score.
ENSEMBLES = {
    "p4_ens_logreg_distilroberta_avg": ["logreg", "distilroberta"],
    "p4_ens_logreg_deberta_avg": ["logreg", "deberta"],          # main rule, best transformer
    "p4_ens_logreg_distilroberta_deberta_avg": ["logreg", "distilroberta", "deberta"],
}


def load_members():
    """Join the members' OOF files on topic_id and check they agree on labels/folds."""
    merged = None
    for key, fname in OOF_FILES.items():
        df = pd.read_csv(RESULTS / fname).rename(columns={"prob": key})
        if merged is None:
            merged = df
            continue
        merged = merged.merge(df, on="topic_id", suffixes=("", "_dup"), validate="one_to_one")
        for col in ("label", "fold"):
            assert (merged[col] == merged[f"{col}_dup"]).all(), f"{key} disagrees on {col}"
            merged = merged.drop(columns=f"{col}_dup")
    assert len(merged) == 1000 and merged[list(OOF_FILES)].notna().all().all()
    return merged


def per_fold_scores(df, prob_col):
    rows = [{"fold": k, **fold_metrics(g["label"], g[prob_col])}
            for k, g in df.groupby("fold")]
    return pd.DataFrame(rows)


def main():
    df = load_members()
    for name, members in ENSEMBLES.items():
        df[name] = df[members].mean(axis=1)

    table = []
    for col in [*OOF_FILES, *ENSEMBLES]:
        pf = per_fold_scores(df, col)
        s = summarize(pf)
        table.append({"model": col, **{k: s[k] for k in (
            "f1_mean", "f1_std", "precision_mean", "recall_mean", "roc_auc_mean", "brier_mean")}})
        if col in ENSEMBLES:
            print(f"{col} per-fold F1:", " ".join(f"{v:.3f}" for v in pf.f1))
            df[["topic_id", "label", "fold", col]].rename(columns={col: "prob"}).to_csv(
                RESULTS / f"oof_{col}__seed42.csv", index=False)
            log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                            "experiment": f"{col}__seed42", "model": "ensemble_avg",
                            "text": "title_first", "clean": "none", "cv_seed": 42,
                            "n_folds": 5, **s, "train_seconds": 0.0,
                            "note": "phase4 official; equal average of "
                                    + "+".join(ENSEMBLES[col]) + ", fixed in advance"})
    print("\nOfficial seed-42 folds:")
    print(pd.DataFrame(table).round(3).to_string(index=False))

    # How often do the two members of the main ensemble disagree about which
    # side of 0.5 a thread is on, and who wins those arguments?
    a, b = (df[m] >= 0.5 for m in ("logreg", "deberta"))
    disagree = a != b
    right = ((df["p4_ens_logreg_deberta_avg"] >= 0.5) == df.label)[disagree].sum()
    print(f"\nlogreg and deberta disagree on {disagree.sum()} threads; "
          f"the average gets {right} of them right.")


if __name__ == "__main__":
    main()
