"""Phase 5: error analysis of the final model.  python -m scripts.phase5_errors [--cv 42] [--stem NAME]

Writes (all into git-ignored results/, because they contain lab thread text):
  results/phase5_confident_errors_<stem>.csv   the 20 most confident wrong predictions,
      with title, a text snippet, probability, label and an EMPTY "bucket"
      column for a human to fill in: label_noise / borderline_definition /
      too_little_text / model_mistake. (Don't relabel anything: just sort.)
  results/figures/reliability_<stem>.png        reliability (calibration) curve
and prints the confusion matrix and accuracy on duplicate vs unique threads.

Reliability curve, in one paragraph: group threads by predicted probability
(0-0.1, 0.1-0.2, ...) and plot, for each group, the fraction that are really
positive. A perfectly calibrated model lies on the diagonal: of all threads
given ~0.7, about 70% are positive. Because our cut-off is fixed at 0.5, what
matters most is the curve near 0.5: if it sits below the diagonal there, the
model calls too many threads positive (low precision).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from src.dedup import duplicate_clusters  # noqa: E402
from src.load import PROJECT_ROOT, load_threads  # noqa: E402
from scripts.planA_ensemble import MEMBERS, NAME as FINAL  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
N_ERRORS = 20
SNIPPET_CHARS = 300


def one_line(text, n):
    return " ".join(str(text).split())[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", default="42")
    ap.add_argument("--stem", default=FINAL, help="which OOF file to analyse")
    args = ap.parse_args()

    threads = load_threads()
    df = pd.read_csv(RESULTS / f"oof_{args.stem}__cv{args.cv}.csv")
    df = df.merge(threads[["topic_id", "title", "posts", "n_posts"]], on="topic_id")
    y, p = df["label"].to_numpy(), df["prob"].to_numpy()
    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f"Confusion matrix ({args.stem}, folds {args.cv}), pooled over all 1000 threads:")
    print(f"                 predicted 0   predicted 1\n  true 0 (neg)   {tn:9d}   {fp:11d}\n"
          f"  true 1 (pos)   {fn:9d}   {tp:11d}")
    print(f"  -> {fp} false positives, {fn} false negatives")

    # Most confident mistakes: wrong side of 0.5 and furthest from it.
    wrong = df[pred != y].assign(confidence=lambda d: (d["prob"] - 0.5).abs())
    top = wrong.sort_values("confidence", ascending=False).head(N_ERRORS)
    out = pd.DataFrame({
        "topic_id": top.topic_id, "label": top.label, "prob": top.prob.round(3),
        "error": np.where(top.label == 1, "false_negative", "false_positive"),
        "n_posts": top.n_posts, "title": top.title.map(lambda t: one_line(t, 150)),
        "first_post_snippet": top.posts.map(lambda ps: one_line(ps[0], SNIPPET_CHARS)),
        "first_post_chars": top.posts.map(lambda ps: len(ps[0])),
        "bucket": "",  # fill in by hand: label_noise / borderline_definition / too_little_text / model_mistake
    })
    err_path = RESULTS / f"phase5_confident_errors_{args.stem}.csv"
    out.to_csv(err_path, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows emoji/accents
    print(f"\nTop {N_ERRORS} confident errors -> {err_path}")

    # Duplicates: are near-duplicate threads easier (a sign they inflated the score)?
    cluster = duplicate_clusters(threads)
    size = pd.Series(np.bincount(cluster)[cluster], index=threads.topic_id)
    in_dup = df.topic_id.map(size).to_numpy() > 1
    correct = pred == y
    print(f"\nAccuracy on threads with a near-duplicate: {correct[in_dup].mean():.3f} "
          f"(n={in_dup.sum()}); on unique threads: {correct[~in_dup].mean():.3f}")

    # Reliability curve for the final model and each member that exists.
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1, label="perfectly calibrated")
    curves = {"final ensemble" if args.stem == FINAL else args.stem: df}
    if args.stem == FINAL:
        for key, stem in MEMBERS.items():
            path = RESULTS / f"oof_{stem}__cv{args.cv}.csv"
            if path.exists():
                curves[key] = pd.read_csv(path)
    for i, (label, d) in enumerate(curves.items()):
        frac_pos, mean_pred = calibration_curve(d["label"], d["prob"], n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o", markersize=3,
                linewidth=2.5 if i == 0 else 1.2, label=label)
    ax.axvline(0.5, color="0.8", linewidth=1)
    ax.set_xlabel("predicted probability (bin average)")
    ax.set_ylabel("fraction actually positive")
    ax.set_title(f"Reliability curve, folds {args.cv}")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / f"reliability_{args.stem}__cv{args.cv}.png"
    fig.savefig(fig_path, dpi=150)
    print(f"Reliability curve -> {fig_path}")


if __name__ == "__main__":
    main()
