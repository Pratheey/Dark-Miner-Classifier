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
import hashlib
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import src  # noqa: F401  (sets HF_HOME to the project folder on D:)

HPARAMS = {
    "max_length": 256,      # tokens; title + first post median is ~150 tokens
    "batch_size": 8,        # fits a 4 GB GPU in half precision
    "lr": 2e-5,
    "epochs": 4,
    "warmup_frac": 0.10,    # learning rate ramps up over the first 10% of steps
    "weight_decay": 0.01,
    "truncation": "head",   # "head": keep the start; "head_tail": start + end (see _truncate)
}
HEAD_TOKENS = 128  # for head_tail: tokens kept from the start (title + opening of the post)

FINETUNE_MODELS = {
    "distilroberta": "distilroberta-base",
    "securebert": "ehsanaghaei/SecureBERT",
    # Stronger encoder than distilroberta at a similar size; its tokenizer
    # needs the sentencepiece + protobuf packages. Too slow on a laptop CPU: run on a GPU.
    "deberta": "microsoft/deberta-v3-small",
    # Plan A: same family, 12 layers instead of 6 (~2x the encoder). GPU only.
    "deberta_base": "microsoft/deberta-v3-base",
}

# Collapse rule (fixed before any Plan A run): a fine-tune whose mean training
# loss in the LAST epoch is still above this has not learned (chance level is
# ln 2 = 0.693). That fold is retrained ONCE with seed + 1000, and the retry is
# logged. The test fold is never used to decide this.
COLLAPSE_LOSS = 0.60
RETRY_SEED_OFFSET = 1000


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _truncate(ids, max_length, mode):
    """Cut a token list (which starts with [CLS] and ends with [SEP]) to max_length.

    "head" keeps the first tokens, identical to the tokenizer's own truncation.
    "head_tail" keeps the first HEAD_TOKENS tokens (title + start of the post)
    AND the last ones, dropping the middle. Long sales posts often end with the
    price list / contact / "what you get" part, which head-only cutting throws away.
    """
    if len(ids) <= max_length:
        return ids
    if mode == "head":
        return ids[:max_length - 1] + ids[-1:]
    if mode == "head_tail":
        keep_head = 1 + HEAD_TOKENS            # [CLS] + head
        return ids[:keep_head] + ids[-(max_length - keep_head):]  # tail includes [SEP]
    raise ValueError(f"unknown truncation mode {mode!r}")


def _batches(tokenizer, texts, labels, hp, batch_size, shuffle, seed):
    enc = tokenizer(list(texts), truncation=False)["input_ids"]
    ids = [_truncate(x, hp["max_length"], hp["truncation"]) for x in enc]
    items = [{"input_ids": ids[i], "attention_mask": [1] * len(ids[i]),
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


def train_and_predict(model_name, train_texts, train_labels, test_texts, seed=42, hp=None):
    """Fine-tune a fresh pretrained model on the training fold.
    Returns (P(positive) for each test text, mean training loss of the last epoch)."""
    hp = hp or HPARAMS
    model, tokenizer, last_loss = train_model(model_name, train_texts, train_labels, seed, hp)
    probs = predict_probs(model, tokenizer, test_texts, hp, seed)
    del model
    torch.cuda.empty_cache()
    return probs, last_loss


def train_model(model_name, train_texts, train_labels, seed=42, hp=None):
    """Fine-tune a fresh copy of the pretrained model. Returns (model, tokenizer, last-epoch loss)."""
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    hp = hp or HPARAMS
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Always keep the real weights in 32-bit. Some checkpoints (deberta-v3-small)
    # are saved in 16-bit; mixed precision only computes in 16-bit temporarily
    # (autocast below), and the gradient scaler refuses 16-bit weights.
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, dtype=torch.float32).to(device)

    train_dl = _batches(tokenizer, train_texts, train_labels, hp, hp["batch_size"], True, seed)
    steps = len(train_dl) * hp["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(hp["warmup_frac"] * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")  # half precision on GPU

    model.train()
    for epoch in range(hp["epochs"]):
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
        last_loss = total / len(train_dl)
        print(f"      epoch {epoch + 1}: train loss {last_loss:.4f}", flush=True)
    del opt
    return model, tokenizer, last_loss


def predict_probs(model, tokenizer, texts, hp=None, seed=42):
    """P(positive) for each text, with the same truncation the model was trained with."""
    hp = hp or HPARAMS
    device = next(model.parameters()).device.type
    model.eval()
    test_dl = _batches(tokenizer, texts, np.zeros(len(texts)), hp, 32, False, seed)
    probs = []
    with torch.no_grad():
        for batch in test_dl:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def _run_key(model_name, hp, seed, train_texts, train_labels, test_texts):
    """Fingerprint of EVERYTHING that determines a fold's predictions: model,
    settings, seed and the exact training/test data. Saved predictions are only
    reused when the fingerprint matches, so changing max_length, the text, the
    seed or the folds can never silently load stale results."""
    h = hashlib.sha1(json.dumps({"model": model_name, "hp": hp, "seed": seed},
                                sort_keys=True).encode())
    for part in (train_texts, test_texts):
        h.update("\x00".join(part).encode("utf-8", "replace"))
        h.update(b"\x01")
    h.update(np.asarray(train_labels, dtype=np.int8).tobytes())
    return h.hexdigest()[:12]


def cross_validate_finetune(model_name, texts, labels, fold, seed=42, run_name=None, hp=None,
                            require_cached=False, train_fn=None):
    """Same contract as evaluate.cross_validate: per-fold metrics + OOF probs.

    Each finished fold's test probabilities (and its last-epoch training loss)
    are saved to results/ft_partial/<run_name>_fold<k>_<fingerprint>.npz, so an
    interrupted run (laptop memory, Colab disconnect) skips finished folds on restart.
    require_cached=True raises instead of training (used on CPU-only machines,
    where one fine-tune would take hours).
    train_fn: the per-fold trainer (default: train_and_predict; Plan C passes the QLoRA one).
    """
    train_fn = train_fn or train_and_predict
    import pandas as pd

    from src.evaluate import fold_metrics
    from src.load import PROJECT_ROOT
    hp = hp or HPARAMS
    partial_dir = PROJECT_ROOT / "results" / "ft_partial"
    partial_dir.mkdir(parents=True, exist_ok=True)
    run_name = run_name or model_name.replace("/", "_")

    texts, labels = np.asarray(texts, dtype=object), np.asarray(labels)
    oof = np.full(len(labels), np.nan)
    rows, start = [], time.time()
    for k in sorted(np.unique(fold)):
        t0 = time.time()
        train, test = fold != k, fold == k
        key = _run_key(model_name, hp, seed, list(texts[train]), labels[train], list(texts[test]))
        saved = partial_dir / f"{run_name}_fold{k}_{key}.npz"
        retried = False
        if saved.exists():
            z = np.load(saved)
            oof[test], last_loss, retried = z["probs"], float(z["last_loss"]), bool(z["retried"])
            print(f"    fold {k}: loaded saved predictions ({saved.name})", flush=True)
        elif require_cached:
            raise FileNotFoundError(
                f"{saved.name} not found and no GPU: run this on Colab, or copy results/ft_partial "
                "back from the Colab run")
        else:
            print(f"    fold {k}: training on {train.sum()} threads (seed {seed})", flush=True)
            probs, last_loss = train_fn(model_name, texts[train], labels[train],
                                        texts[test], seed, hp)
            if last_loss > COLLAPSE_LOSS:
                retried = True
                print(f"    fold {k}: last-epoch loss {last_loss:.3f} > {COLLAPSE_LOSS} -> "
                      f"collapsed; retrying once with seed {seed + RETRY_SEED_OFFSET}", flush=True)
                probs, last_loss = train_fn(model_name, texts[train], labels[train],
                                            texts[test], seed + RETRY_SEED_OFFSET, hp)
            oof[test] = probs
            np.savez(saved, probs=probs, last_loss=last_loss, retried=retried)
        m = fold_metrics(labels[test], oof[test])
        rows.append({"fold": k, **m, "last_loss": last_loss, "retried": retried})
        print(f"    fold {k}: F1 {m['f1']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), oof, time.time() - start
