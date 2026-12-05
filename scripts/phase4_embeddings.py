"""Phase 4, rung 2: sentence embeddings + logistic regression.
    python -m scripts.phase4_embeddings

For each encoder: embed title + first post (and, for the best encoder, the
per-post average), then pick the logistic-regression C on the dev seeds.
The best embedding setup is reported once on the official folds.
"""
from functools import partial

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.embed import EMBED_MODELS, embed_post_average, embed_texts
from src.experiment import RESULTS, dev_eval, official_eval
from src.load import load_threads
from src.represent import build_texts

C_GRID = [0.3, 1, 3, 10]


def emb_logreg(C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=42)


def main():
    threads = load_threads()
    texts = build_texts(threads, "title_first")
    rows, best = [], None

    print("Dev grid (seeds 1,2,3):")
    for key in EMBED_MODELS:
        X = embed_texts(key, texts, "title_first")
        for C in C_GRID:
            name = f"emb_{key}_C{C:g}"
            pf, sec = dev_eval(name, X, partial(emb_logreg, C), threads, model=f"emb_{key}")
            rows.append({"config": name, "f1_mean": pf.f1.mean(), "f1_std": pf.f1.std(),
                         "brier": pf.brier.mean()})
            if best is None or pf.f1.mean() > best[2]:
                best = (name, (key, "title_first", C), pf.f1.mean())

    # Post-averaging (deferred from Phase 3), with the best encoder.
    key = best[1][0]
    X_avg = embed_post_average(key, threads)
    for C in C_GRID:
        name = f"emb_{key}_postavg_C{C:g}"
        pf, sec = dev_eval(name, X_avg, partial(emb_logreg, C), threads,
                           model=f"emb_{key}", text="post_avg20")
        rows.append({"config": name, "f1_mean": pf.f1.mean(), "f1_std": pf.f1.std(),
                     "brier": pf.brier.mean()})
        if pf.f1.mean() > best[2]:
            best = (name, (key, "post_avg20", C), pf.f1.mean())

    table = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    print("\n" + table.round(4).to_string(index=False))
    table.to_csv(RESULTS / "phase4_embeddings_dev.csv", index=False)

    name, (key, text, C), _ = best
    X = X_avg if text == "post_avg20" else embed_texts(key, texts, "title_first")
    print(f"\nOfficial seed-42 report for the best embedding setup ({name}):")
    official_eval(f"p4_{name}", X, partial(emb_logreg, C), threads, model=f"emb_{key}", text=text)


if __name__ == "__main__":
    main()
