"""Score new forum threads with the final model.
    python predict.py --input new_threads.csv --output predictions.csv

Input: a CSV in the same schema as the labeled data (one row per post:
topic_id, title_topic, post_id, dateinserted_post, content_post; a label
column is not needed). Output: one row per thread with
topic_id, probability = P(criminal hacking), label = 1 if probability >= 0.5.

Needs the trained final model in models/final/ (made by scripts/train_final.py).
Runs on CPU; deberta-v3-base at 512 tokens is the slow part (a few minutes
per 1,000 threads on a laptop). The input is treated as untrusted text: it is
only read as strings, never opened, fetched or executed.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

import src  # noqa: F401  (Hugging Face cache on D:)
from src.evaluate import THRESHOLD
from src.final_model import MODELS_DIR, RECIPE, TEXT_STRATEGY, hparams, member_dir
from src.load import collapse_to_threads
from src.represent import build_texts


def load_threads_unlabeled(path):
    posts = pd.read_csv(path, dtype={"title_topic": str, "content_post": str})
    posts["content_post"] = posts["content_post"].fillna("")
    posts["title_topic"] = posts["title_topic"].fillna("")
    if "label" not in posts:
        posts["label"] = 0  # placeholder so the shared collapsing code can run; never used
    posts["date"] = pd.to_datetime(posts["dateinserted_post"], utc=True)
    return collapse_to_threads(posts)


def member_probs(member, texts):
    if member["kind"] == "logreg":
        return joblib.load(MODELS_DIR / "logreg.joblib").predict_proba(texts)[:, 1]
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from src.finetune import predict_probs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    per_seed = []
    for seed in member["seeds"]:
        path = member_dir(member, seed)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run scripts/train_final.py on a GPU first")
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.float32).to(device)
        per_seed.append(predict_probs(model, tok, texts, hparams(member)))
        del model
    return np.mean(per_seed, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="predictions.csv")
    args = ap.parse_args()

    threads = load_threads_unlabeled(args.input)
    texts = np.asarray(build_texts(threads, TEXT_STRATEGY), dtype=object)
    probs = []
    for member in RECIPE:
        print(f"scoring with {member['key']} ...", flush=True)
        probs.append(member_probs(member, texts))
    prob = np.mean(probs, axis=0)  # equal-weight average, as pre-registered
    out = pd.DataFrame({"topic_id": threads["topic_id"], "probability": prob.round(4),
                        "label": (prob >= THRESHOLD).astype(int)})
    out.to_csv(args.output, index=False)
    print(f"wrote {len(out)} threads to {args.output} ({int(out.label.sum())} predicted positive)")


if __name__ == "__main__":
    main()
