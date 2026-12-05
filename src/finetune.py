"""Fine-tuning a transformer classifier inside each CV fold (Phase 4, rung 3).

What fine-tuning changes: a pretrained model (e.g. distilroberta) already
"knows" English from reading huge amounts of text. We add a small
classification layer on top and keep training the WHOLE network on our
labeled threads for a few epochs, so its internal representation shifts
toward what separates hacking threads from the rest.

Leakage rule: fine-tuning learns from labels, so a FRESH copy of the
pretrained model is trained for every fold, on that fold's training threads
only. There is no early stopping on the test fold: the settings below were
fixed before any run (standard values for small text-classification sets).
"""
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import src  # noqa: F401  (sets HF_HOME to the project folder on D:)

HPARAMS = {
    "max_length": 256,      # tokens; title + first post median is ~120 tokens
    "batch_size": 8,        # fits a 4 GB GPU in half precision
    "lr": 2e-5,
    "epochs": 4,
    "warmup_frac": 0.10,    # learning rate ramps up over the first 10% of steps
    "weight_decay": 0.01,
}

FINETUNE_MODELS = {
    "distilroberta": "distilroberta-base",
    "securebert": "ehsanaghaei/SecureBERT",
    # Stronger encoder than distilroberta at a similar size; its tokenizer
    # needs the sentencepiece package. Too slow on a laptop CPU: run on a GPU.
    "deberta": "microsoft/deberta-v3-small",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _batches(tokenizer, texts, labels, batch_size, shuffle, seed):
    enc = tokenizer(list(texts), truncation=True, max_length=HPARAMS["max_length"])
    items = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
              "labels": int(labels[i])} for i in range(len(texts))]

    def collate(batch):
        # Pad each batch only to its longest member (saves GPU memory and time).
        padded = tokenizer.pad([{k: b[k] for k in ("input_ids", "attention_mask")} for b in batch],
                               return_tensors="pt")
        padded["labels"] = torch.tensor([b["labels"] for b in batch])
        return padded

    gen = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=gen)


def train_and_predict(model_name, train_texts, train_labels, test_texts, seed=42):
    """Fine-tune a fresh pretrained model on the training fold, return
    P(positive) for each test text."""
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Always keep the real weights in 32-bit. Some checkpoints (deberta-v3-small)
    # are saved in 16-bit; mixed precision only computes in 16-bit temporarily
    # (autocast below), and the gradient scaler refuses 16-bit weights.
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, dtype=torch.float32).to(device)

    train_dl = _batches(tokenizer, train_texts, train_labels, HPARAMS["batch_size"], True, seed)
    steps = len(train_dl) * HPARAMS["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=HPARAMS["lr"],
                            weight_decay=HPARAMS["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(HPARAMS["warmup_frac"] * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")  # half precision on GPU

    model.train()
    for epoch in range(HPARAMS["epochs"]):
        total = 0.0
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = model(**batch).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f"      epoch {epoch + 1}: train loss {total / len(train_dl):.4f}", flush=True)

    model.eval()
    test_dl = _batches(tokenizer, test_texts, np.zeros(len(test_texts)), 32, False, seed)
    probs = []
    with torch.no_grad():
        for batch in test_dl:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())

    del model, opt
    torch.cuda.empty_cache()
    return np.concatenate(probs)


def cross_validate_finetune(model_name, texts, labels, fold, seed=42, run_name=None):
    """Same contract as evaluate.cross_validate: per-fold metrics + OOF probs.

    Each finished fold's test probabilities are saved to
    results/ft_partial/<run_name>_fold<k>.npy, so if a run is interrupted
    (e.g. the laptop runs low on memory) a restart skips the finished folds.
    Safe because each fold's result depends only on the fixed seed and settings.
    """
    import pandas as pd

    from src.evaluate import fold_metrics
    from src.load import PROJECT_ROOT
    partial_dir = PROJECT_ROOT / "results" / "ft_partial"
    partial_dir.mkdir(parents=True, exist_ok=True)
    run_name = run_name or model_name.replace("/", "_")

    texts, labels = np.asarray(texts, dtype=object), np.asarray(labels)
    oof = np.full(len(labels), np.nan)
    rows, start = [], time.time()
    for k in sorted(np.unique(fold)):
        t0 = time.time()
        train, test = fold != k, fold == k
        saved = partial_dir / f"{run_name}_fold{k}.npy"
        if saved.exists():
            oof[test] = np.load(saved)
            print(f"    fold {k}: loaded saved predictions", flush=True)
        else:
            print(f"    fold {k}: training on {train.sum()} threads", flush=True)
            oof[test] = train_and_predict(model_name, texts[train], labels[train], texts[test], seed)
            np.save(saved, oof[test])
        m = fold_metrics(labels[test], oof[test])
        rows.append({"fold": k, **m})
        print(f"    fold {k}: F1 {m['f1']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), oof, time.time() - start
