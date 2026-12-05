"""Phase 5: does the result hold up on other CV seeds and on duplicate-aware folds?
    python -m scripts.phase5_seeds

Reads the out-of-fold files written by the Plan A scripts for every fold set
(official 42, robustness seeds 100/101/102, grouped) and prints one table.
Missing runs are shown as "-", so this can be run at any point. It computes
no new model: it only summarizes predictions that already exist.

How to read it:
  * "100-102 (15 folds)" pools the 15 fold scores of the three robustness
    seeds: the honest "is it luck?" number the brief asks for.
  * "grouped" minus "42" estimates how much near-duplicate threads crossing
    folds inflated the official score.
"""
import numpy as np
import pandas as pd

from src.evaluate import fold_metrics
from src.load import PROJECT_ROOT
from scripts.planA_ensemble import MEMBERS, NAME as FINAL

RESULTS = PROJECT_ROOT / "results"
FOLD_SETS = ["42", "100", "101", "102", "grouped"]
ROBUSTNESS = ["100", "101", "102"]


def per_fold(stem, cv):
    path = RESULTS / f"oof_{stem}__cv{cv}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return pd.DataFrame([{"fold": k, **fold_metrics(g["label"], g["prob"])}
                         for k, g in df.groupby("fold")])


def fmt(pf, col="f1"):
    return "-" if pf is None else f"{pf[col].mean():.3f} +/- {pf[col].std():.3f}"


def main():
    rows = []
    for label, stem in [("FINAL ensemble", FINAL), *MEMBERS.items()]:
        folds = {cv: per_fold(stem, cv) for cv in FOLD_SETS}
        robust = [folds[cv] for cv in ROBUSTNESS]
        pooled = pd.concat(robust) if all(r is not None for r in robust) else None
        rows.append({"model": label, **{f"F1 cv{cv}": fmt(folds[cv]) for cv in FOLD_SETS},
                     "F1 100-102 (15 folds)": fmt(pooled),
                     "AUC cv42": fmt(folds["42"], "roc_auc")})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))
    table.to_csv(RESULTS / "phase5_seeds_summary.csv", index=False)

    final = {cv: per_fold(FINAL, cv) for cv in FOLD_SETS}
    if final["42"] is not None and final["grouped"] is not None:
        gap = final["42"].f1.mean() - final["grouped"].f1.mean()
        print(f"\nDuplicate effect on the final model: official minus grouped F1 = {gap:+.3f}")
    if all(final[cv] is not None for cv in ROBUSTNESS):
        means = [final[cv].f1.mean() for cv in ROBUSTNESS]
        print(f"Final model, per robustness seed: {', '.join(f'{m:.3f}' for m in means)}; "
              f"folds above 0.87: {int(sum((final[cv].f1 > 0.87).sum() for cv in ROBUSTNESS))}/15")
    print(f"\nsaved {RESULTS / 'phase5_seeds_summary.csv'}")


if __name__ == "__main__":
    main()
