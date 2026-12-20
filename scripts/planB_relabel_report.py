"""Plan B step 2: side-by-side table, original vs relabeled labels (official seed-42 folds).
    python -m scripts.planB_relabel_report          (prints; logs arm C once per model)

Arms (docs/planB_preregistration.md):
  A  trained on original,  scored on original   (existing OOF files)
  B  trained on relabeled, scored on relabeled  (*_rl1 OOF files)
  C  trained on original,  scored on relabeled  (arm A's predictions, no training)
Rows whose files don't exist yet (e.g. the Colab fine-tunes) print as 'pending'.
"""
import datetime as dt

import numpy as np
import pandas as pd

from src.evaluate import fold_metrics, log_experiment, summarize
from src.load import PROJECT_ROOT, load_threads
from src.relabel import get_labels

RESULTS = PROJECT_ROOT / "results"
MODELS = {   # display name -> OOF stem;  paper baseline has no calibrated probability (no Brier)
    "paper baseline (char 2-6 + LinearSVC)": "pB_paper_char26_linsvc",
    "LogReg member": "pA_logreg_C30_mindf1",
    "distilroberta member": "pA_ft_distilroberta_256",
    "deberta-small member": "pA_ft_deberta_256",
    "deberta-base member (3 seeds)": "pA_ft_deberta_base_512ht",
    "FINAL ENSEMBLE": "pA_final_ensemble",
}
LOG_C = {"pB_paper_char26_linsvc", "pA_final_ensemble"}   # arm C rows counted as looks


def score(stem, labels):
    """Per-fold metrics of an OOF file against `labels` (dict topic_id -> label)."""
    path = RESULTS / f"{stem}__cv42.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["y"] = df.topic_id.map(labels)
    assert df.y.notna().all() and len(df) == 1000
    return pd.DataFrame([{"fold": k, **fold_metrics(g.y, g.prob)} for k, g in df.groupby("fold")])


def main():
    threads = load_threads()
    orig = dict(zip(threads.topic_id, get_labels(threads, "original")))
    rel = dict(zip(threads.topic_id, get_labels(threads, "relabeled_v1")))
    logged = pd.read_csv(RESULTS / "experiments.csv").experiment.tolist()

    print(f"{'model':40s} {'A orig/orig':>16s} {'C orig/relab':>16s} {'B relab/relab':>16s}")
    for disp, stem in MODELS.items():
        arms = {"A": score(f"oof_{stem}", orig), "C": score(f"oof_{stem}", rel),
                "B": score(f"oof_{stem}_rl1", rel)}
        cell = {k: "pending" if v is None else f"{v.f1.mean():.3f} +/- {v.f1.std():.3f}"
                for k, v in arms.items()}
        print(f"{disp:40s} {cell['A']:>16s} {cell['C']:>16s} {cell['B']:>16s}")
        for k in "ACB":
            if arms[k] is not None:
                s = summarize(arms[k])
                print(f"    {k}: per-fold " + " ".join(f"{v:.3f}" for v in arms[k].f1)
                      + f" | P {s['precision_mean']:.3f} R {s['recall_mean']:.3f} "
                      f"AUC {s['roc_auc_mean']:.3f}")
        name = f"{stem}_origtrain_rl1test__cv42"
        if stem in LOG_C and arms["C"] is not None and name not in logged:
            s = summarize(arms["C"])
            if stem.startswith("pB_"):
                s["brier_mean"] = s["brier_std"] = np.nan
            log_experiment({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                            "experiment": name, "model": stem, "text": "title_first",
                            "clean": "none", "cv_seed": "42", "n_folds": 5, **s,
                            "train_seconds": 0.0,
                            "note": "planB step 2 arm C: original-label OOF scored against "
                                    "labels=relabeled_v1 (no training)"})
    n_changed = sum(orig[t] != rel[t] for t in orig)
    print(f"\nthreads relabeled 0->1: {n_changed}; positives {sum(orig.values())} -> {sum(rel.values())}")


if __name__ == "__main__":
    main()
