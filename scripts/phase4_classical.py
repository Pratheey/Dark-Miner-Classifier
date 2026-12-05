"""Phase 4, rung 1: tuned classical models.  python -m scripts.phase4_classical

Each model family gets a small grid on the dev seeds (1-3). The best config
per family is then reported once on the official folds, and the overall best
classical model is kept for the Phase 4 ensemble.
Input: raw title + first post (Phases 2-3 kept no cleaning and no replies).
"""
from functools import partial

import pandas as pd

from src.experiment import RESULTS, dev_eval, official_eval
from src.load import load_threads
from src.models import calibrated_svm, complement_nb, tuned_logreg
from src.represent import build_texts

GRID = {
    "logreg": [(f"logreg_C{C:g}", partial(tuned_logreg, C=C)) for C in [1, 3, 10, 30, 100]],
    "svm": [(f"svm_C{C:g}", partial(calibrated_svm, C=C)) for C in [0.1, 0.3, 1]],
    "cnb": [(f"cnb_a{a:g}", partial(complement_nb, alpha=a)) for a in [0.1, 0.3, 1]],
}
# Feature variants, tried with logistic regression at its best C (chosen above).
FEATURE_VARIANTS = {
    "char2-6": dict(char_ngrams=(2, 6)),
    "word1-3": dict(word_ngrams=(1, 3)),
    "mindf1": dict(min_df=1),
}


def main():
    threads = load_threads()
    texts = build_texts(threads, "title_first")
    rows, best_per_family = [], {}

    print("Dev grid (seeds 1,2,3):")
    for family, configs in GRID.items():
        for name, build in configs:
            pf, sec = dev_eval(name, texts, build, threads, model=family)
            rows.append({"family": family, "config": name, "f1_mean": pf.f1.mean(),
                         "f1_std": pf.f1.std(), "brier": pf.brier.mean(), "seconds": sec})
            if family not in best_per_family or pf.f1.mean() > best_per_family[family][2]:
                best_per_family[family] = (name, build, pf.f1.mean())

    lr_name, lr_build, _ = best_per_family["logreg"]
    best_C = lr_build.keywords["C"]
    for vname, kw in FEATURE_VARIANTS.items():
        name = f"{lr_name}_{vname}"
        build = partial(tuned_logreg, C=best_C, **kw)
        pf, sec = dev_eval(name, texts, build, threads, model="logreg")
        rows.append({"family": "logreg", "config": name, "f1_mean": pf.f1.mean(),
                     "f1_std": pf.f1.std(), "brier": pf.brier.mean(), "seconds": sec})
        if pf.f1.mean() > best_per_family["logreg"][2]:
            best_per_family["logreg"] = (name, build, pf.f1.mean())

    table = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    print("\n" + table.round(4).to_string(index=False))
    table.to_csv(RESULTS / "phase4_classical_dev.csv", index=False)

    print("\nOfficial seed-42 report, best config per family:")
    for family, (name, build, _) in best_per_family.items():
        official_eval(f"p4_{name}", texts, build, threads, model=family)


if __name__ == "__main__":
    main()
