"""Fit the final model on ALL 1,000 labeled threads (for predict.py).  GPU (Colab) only.
    python -m scripts.train_final

Cross-validation tells us how well the recipe works; it does not give us one
model to use. The deployable model is the same recipe trained once on every
labeled thread. Its quality is the CV estimate: there is no held-out data
left to score it on, and we must not report anything else for it.

Saves to models/final/ (git-ignored): logreg.joblib and one folder per
fine-tuned model and seed. Transformer weights are stored in 16-bit to halve
the download (~1.6 GB in total); predict.py loads them back in 32-bit.
"""
import json
import time

import joblib
import numpy as np
import torch

from src.final_model import LOGREG, MODELS_DIR, RECIPE, TEXT_STRATEGY, hparams, member_dir
from src.finetune import (COLLAPSE_LOSS, FINETUNE_MODELS, RETRY_SEED_OFFSET, train_model)
from src.load import load_threads
from src.models import tuned_logreg
from src.represent import build_texts


def main():
    assert torch.cuda.is_available(), "train the final transformers on a GPU (Colab)"
    threads = load_threads()
    texts = np.asarray(build_texts(threads, TEXT_STRATEGY), dtype=object)
    y = threads["label"].to_numpy()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    log = {}

    for member in RECIPE:
        if member["kind"] == "logreg":
            model = tuned_logreg(**LOGREG).fit(texts, y)
            joblib.dump(model, MODELS_DIR / "logreg.joblib")
            print("logreg: saved", flush=True)
            continue
        hp = hparams(member)
        for seed in member["seeds"]:
            out = member_dir(member, seed)
            if (out / "config.json").exists():
                print(f"{out.name}: already trained, skipping", flush=True)
                continue
            t0 = time.time()
            print(f"{out.name}: training on all {len(y)} threads", flush=True)
            name = FINETUNE_MODELS[member["model"]]
            model, tok, loss = train_model(name, texts, y, seed, hp)
            used_seed = seed
            if loss > COLLAPSE_LOSS:  # same pre-registered collapse rule as in CV
                print(f"  collapsed (loss {loss:.3f}); retrying with seed {seed + RETRY_SEED_OFFSET}")
                del model
                used_seed = seed + RETRY_SEED_OFFSET
                model, tok, loss = train_model(name, texts, y, used_seed, hp)
            model.half().save_pretrained(out)
            tok.save_pretrained(out)
            (out / "planA_member.json").write_text(json.dumps(
                {"member": member["key"], "hf_model": name, "seed": used_seed, "hparams": hp,
                 "last_epoch_loss": loss}, indent=2))
            log[out.name] = {"last_loss": loss, "seconds": round(time.time() - t0)}
            del model
            torch.cuda.empty_cache()
            print(f"  saved {out} ({time.time() - t0:.0f}s)", flush=True)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
