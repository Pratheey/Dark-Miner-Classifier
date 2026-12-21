"""Plan C (approved by Dr. Marin's answer 03; NOT RUN until the pre-registration is
committed): open-weights LLMs as extra members.

Two ways to use a large language model, both running on our own Colab GPU
(the model is downloaded; no text is sent to any hosted API). Every text these
functions receive has already been through src.mask.mask_text (emails, URLs,
Telegram handles and phone numbers replaced on the student's own machine), so
the prompts below see tokens like [URL] and [TG] instead of the real values.

1. ZERO-SHOT. The model reads the task's definition of criminal hacking and a
   thread, and we read off how likely its next word is "Yes" vs "No". It never
   sees our labels, so it cannot leak them, and it needs no training: one
   pass over the 1,000 threads. Its strength is that it applies the written
   definition instead of patterns learned from 800 examples. Its weakness:
   where the annotators drew the line differently from the written
   definition, it will disagree with the labels.
   The prompt contains ONLY the spec's own wording (Definition 1 and its
   example list), nothing learned from looking at our data or our errors:
   writing it after reading the official-fold mistakes would leak them in.

2. QLoRA FINE-TUNE, inside each fold like every other model. The 7-8B model
   is loaded in 4-bit ("Q", ~5 GB instead of ~15 GB, so it fits a free T4),
   frozen, and only small add-on matrices (LoRA, ~0.5% of the weights) plus
   the new classification layer are trained. Same idea as our deberta
   fine-tunes, but the base model has read far more text, including
   security and fraud discussion.
"""
import numpy as np
import torch

import src  # noqa: F401  (Hugging Face cache on D:)
from src.finetune import _batches, set_seed

# The spec's definition, verbatim (brief section 1, "Definition 1").
DEFINITION = ("Criminal hacking is the subset of cybercrime used to compromise data, "
              "reputation or financial security, or to disrupt online services. Examples: "
              "phishing, carding, keylogging, scams, exploits, ransomware, DDoS.")
QUESTION = "Is this forum thread related to criminal hacking as defined above? Answer Yes or No."

LLM_MODELS = {
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",    # Apache-2.0; 4-bit fits a T4
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",    # fallback if 7B is too slow on Colab
    "qwen05b": "Qwen/Qwen2.5-0.5B-Instruct",  # only for testing the code on a laptop
}

ZS_HP = {"max_thread_tokens": 512, "truncation": "head_tail"}
QLORA_HP = {
    "max_length": 512, "truncation": "head_tail",
    "batch_size": 4, "grad_accum": 2,          # 8 threads per update, like the deberta runs
    "lr": 1e-4, "epochs": 2, "warmup_frac": 0.10, "weight_decay": 0.0,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
}


def _load(model_name, for_classification):
    from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,
                              AutoTokenizer, BitsAndBytesConfig)
    gpu = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {}
    if gpu:  # 4-bit weights, 16-bit arithmetic (T4 has no bfloat16)
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = torch.float32
    if for_classification:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2, pad_token_id=tok.pad_token_id, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    return model, tok


# --------------------------------------------------------------------- zero-shot
def _thread_snippet(tok, text, max_tokens):
    """Head+tail cut of the thread text to max_tokens (same idea as for deberta-base)."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > max_tokens:
        head = max_tokens // 4
        ids = ids[:head] + ids[-(max_tokens - head):]
    return tok.decode(ids)


def zero_shot_probs(model_name, texts, hp=None, batch_size=4):
    """P(Yes) for each text, from the model's next-token scores for "Yes" vs "No"."""
    hp = hp or ZS_HP
    model, tok = _load(model_name, for_classification=False)
    model.eval()
    tok.padding_side = "left"  # so the answer position is the last column for every row
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    prompts = []
    for t in texts:
        msg = (f"Definition: {DEFINITION}\n\nForum thread (title, then first post):\n"
               f"\"\"\"\n{_thread_snippet(tok, t, hp['max_thread_tokens'])}\n\"\"\"\n\n{QUESTION}")
        prompts.append(tok.apply_chat_template(
            [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True))
    probs = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(device)
            logits = model(**enc).logits[:, -1, :].float()
            pair = torch.stack([logits[:, yes_id], logits[:, no_id]], dim=1)
            probs.append(torch.softmax(pair, dim=1)[:, 0].cpu().numpy())
            if (i // batch_size) % 25 == 0:
                print(f"    zero-shot {i + len(prompts[i:i + batch_size])}/{len(prompts)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return np.concatenate(probs)


# --------------------------------------------------------------------- QLoRA
def qlora_train_and_predict(model_name, train_texts, train_labels, test_texts, seed=42, hp=None):
    """Same contract as finetune.train_and_predict: (test probabilities, last-epoch loss)."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import get_linear_schedule_with_warmup
    hp = hp or QLORA_HP
    set_seed(seed)
    gpu = torch.cuda.is_available()
    model, tok = _load(model_name, for_classification=True)
    # Start the new classification layer at zero, so every thread begins at
    # P = 0.5. LLM hidden vectors are large (norm ~300 for Qwen), so the usual
    # small random start already gives logits of +/-10: near-certain, wrong
    # predictions and a loss of 10+ on the first steps (seen in the smoke test).
    torch.nn.init.zeros_(model.score.weight)
    if gpu:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        task_type="SEQ_CLS", r=hp["lora_r"], lora_alpha=hp["lora_alpha"],
        lora_dropout=hp["lora_dropout"], target_modules="all-linear"))
    # The new classification layer ("score") is trained in full; keep it in 32-bit.
    for name, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()

    train_dl = _batches(tok, train_texts, train_labels, hp, hp["batch_size"], True, seed)
    steps = (len(train_dl) // hp["grad_accum"]) * hp["epochs"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(hp["warmup_frac"] * steps), steps)
    scaler = torch.amp.GradScaler(enabled=gpu)
    device = next(model.parameters()).device.type

    model.train()
    for epoch in range(hp["epochs"]):
        total, n = 0.0, 0
        opt.zero_grad()
        for step, batch in enumerate(train_dl):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=gpu):
                loss = model(**batch).loss
            scaler.scale(loss / hp["grad_accum"]).backward()
            total, n = total + loss.item(), n + 1
            if (step + 1) % hp["grad_accum"] == 0 or step + 1 == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
        last_loss = total / n
        print(f"      epoch {epoch + 1}: train loss {last_loss:.4f}", flush=True)

    model.eval()
    test_dl = _batches(tok, test_texts, np.zeros(len(test_texts)), hp, 8, False, seed)
    probs = []
    with torch.no_grad():
        for batch in test_dl:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=gpu):
                logits = model(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    del model, opt
    torch.cuda.empty_cache()
    return np.concatenate(probs), last_loss
