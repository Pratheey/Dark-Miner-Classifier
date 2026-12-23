# Plan C pre-registration: final, approved, nothing run

**Status:** approved by Dr. Marin's answer 03 (2026-12-20): "you can try
uncensored LLMs, but be careful with illegal or PII data being shared
online." The model, final-model and Phase 5 choices were made by the student on
2026-12-23; every decision is now settled. This document is committed before
any Plan C run (the file keeps its old name so the code's references stay valid). Like
Plan A, this must be committed BEFORE any Plan C result exists. The
Plan A result will already be known when this is finalized, which is fine:
what matters is that nothing about Plan C's design is chosen after seeing
Plan C's own scores.

## Why
Plan A's members are similar models (small encoders + bag-of-words) whose
errors overlap a lot (error correlation 0.44-0.60 in Phase 4). An LLM is a
different kind of model: it has read far more text, and in zero-shot mode it
applies the written definition rather than patterns from 800 examples.

## Data handling
Dr. Marin asked us to be careful with illegal or PII data. So:
- **Masking first, on the student's own machine.** Before any text goes to
  Colab, `python -m src.mask <raw.csv> <masked.csv>` replaces, in this order,
  emails with `[EMAIL]`, URLs and domains (http/https/ftp, www., .onion,
  t.me links, bare domains) with `[URL]`, Telegram handles (@name) with `[TG]`,
  card numbers (13-19 digits that pass the Luhn checksum) with `[CARD]`, and
  phone numbers with `[PHONE]`, in both the thread titles and the posts.
  It writes the masked CSV and a sidecar `<masked.csv>.mask.json` with the
  number of replacements per type and the sha256 of the masked file. It
  prints counts only, never text.
- **Only the masked file is uploaded.** The masked CSV and its sidecar are the
  only lab data that go to Colab. The raw CSV stays on the student's machine.
- **The script checks this.** `scripts/planC_llm.py` refuses to read lab data
  unless (1) `--approved` is given and (2) `--data` points at a file whose
  sidecar exists and whose sha256 matches it. It always refuses the raw CSV.
- **Open-weights models only, run on Colab.** The model weights are
  downloaded to the Colab machine and run there. No text is ever sent to a
  hosted API (OpenAI, Anthropic, Google AI, Hugging Face Inference endpoints
  or any similar service).
- **Clean up after each run.** The student deletes the masked data from Colab
  and Drive after each run. Only the OOF prediction files (topic IDs, labels,
  folds, probabilities) are brought back.
- Masking is done for privacy, not to hide the task: prices and the wording
  of posts are left as they are. Card numbers are masked as `[CARD]`
  (added 2026-12-21 by the student's decision, because fullz and carding
  threads can hold real card data); a card-like number that fails the Luhn
  check may still become `[PHONE]`. Over-masking is the safe direction.

**Masking is part of the recipe.** The masked tokens (`[URL]`, `[TG]`,
`[EMAIL]`, `[CARD]`, `[PHONE]`) change what the models read, and they interact with the
zero-shot prompt: the model sees "contact [TG]" instead of a real handle. So
masking is applied identically to every text any Plan C member sees:
zero-shot prompts, QLoRA training and QLoRA test folds. The script also runs
`mask_text` on every text it reads (this changes nothing on an already-masked
file), so the `--smoke` and `--timing` paths use the same recipe. Plan A
members were trained on unmasked text; this is a difference between Plan A
and Plan C, and the write-up says so. The masking code (mask version 2,
`src/mask.py`, tests in `tests/test_mask.py`) is frozen with this document.

## Members
| key | what | settings (fixed now) |
|---|---|---|
| zs | zero-shot Qwen/Qwen2.5-7B-Instruct, 4-bit | prompt = the spec's Definition 1 verbatim + "Is this forum thread related to criminal hacking as defined above? Answer Yes or No."; P = softmax(logit Yes, logit No); thread text head+tail cut to 512 tokens |
| zs_cal | zs, recalibrated | inside each training fold, fit a 1-feature logistic regression on logit(P_zs) vs the training labels; apply to the test fold (Platt scaling). Needed because a zero-shot P(Yes) has no reason to be centred on 0.5, and our cut-off is fixed. |
| qlora | Qwen/Qwen2.5-7B-Instruct, QLoRA, inside each fold | 4-bit NF4, LoRA r=16, alpha=32, dropout 0.05 on all linear layers; classification layer starts at zero; lr 1e-4, 2 epochs, batch 4 x 2 accumulation, 10% warmup, 512 tokens head+tail; training seed 42; same collapse rule as Plan A (last-epoch loss > 0.60 -> one retry) |

**Model choice (decided 2026-12-23 by the student): (a) Qwen/Qwen2.5-7B-Instruct.**
The 3B fallback (size rule) is Qwen/Qwen2.5-3B-Instruct. The options as they
were weighed:

The student's plan says "open-weights uncensored
LLMs", and Dr. Marin's answer allows uncensored models. Two options for zs and
qlora:
- (a) keep **Qwen/Qwen2.5-7B-Instruct** (the official instruct model, as in
  the table above). Pros: widely used and vetted, Apache-2.0, known
  behaviour. Cons: it may refuse or hedge on dark-web text. For zs that
  matters: a refusal pushes the "Yes"/"No" scores in a way that has nothing to
  do with the definition, which can bias P(Yes) on exactly the criminal
  threads.
- (b) an **uncensored / abliterated fine-tune of the same base**
  (Qwen2.5-7B-Instruct with its refusal behaviour removed). Pros: fewer
  refusals, so zs P(Yes) reflects the definition more directly. Cons: less
  vetted, made by third parties, and possibly worse calibration (zs_cal
  partly corrects this).
Recommended: decide on the zero-shot member first, since refusals mostly
affect zs; qlora trains a new classification layer and reads no answer
token. If (b) is chosen, the exact Hugging Face repo and its commit hash are
written here by name before any run, and the licence is checked. The 3B and
0.5B fallbacks follow the same choice where such a version exists; if not,
that is stated here.

**Prompt rule:** the prompt contains only the spec's own words. It was
written without using any thread we have seen misclassified, because those
come from the official folds.

**Size rule (speed only):** run `--timing` (made-up text, no lab data,
no score). If 7B needs more than 45 min per fold on the T4, use
Qwen2.5-3B-Instruct for qlora instead. zs stays 7B (inference only).

## Final model
**Decided 2026-12-23 by the student: equal average of three "votes"**:
Plan A final ensemble (as one unit), qlora, zs_cal. Each kind of model gets
one vote: small fine-tuned encoders + bag-of-words, a fine-tuned LLM, and a
definition-reading LLM. Alternative: a six-way equal average of all members,
where the LLMs get 2/6 of the weight; not chosen. Only the chosen rule is
computed.
- The Plan A vote is `results/oof_pA_final_ensemble__cv42.csv` as it is on the
  student's Mac (the Apple Silicon rerun, 0.847; official 0.845). Plan C's
  final model is compared with that same file, and the write-up states both
  numbers.
- zs_cal is computed by `scripts/planC_ensemble.py` from the cached zero-shot
  probabilities, inside each training fold as described under Members.
- The qlora vote is the 7B run, or the 3B run if the size rule picked 3B.

## Look budget
Prints: zs_cal alone, qlora alone, Plan C final (1 new candidate). Together
with Plan A that makes 2 candidates on the official folds. Both are reported
as they are; if C is better, the write-up says C was tried after A.

## Cost
- zs: ~15-20 min on a T4 (1,000 prompts), run once for all fold sets.
- qlora: by the timing test; expect ~20-40 min per fold, so about 2-3 h per
  5-fold run, over 2+ Colab sessions (each fold is saved as it finishes).
- Phase 5 (seeds 100-102 + grouped): 4 more qlora runs, ~10 h of Colab. This is
  the real price of Plan C. **Decided 2026-12-23 by the student:** Phase 5
  for Plan C uses only the grouped folds + 1 seed (2 qlora runs, ~5 h).
  **Decided 2026-12-23 by the student:** seed 100 (the first of Plan A's
  100-102) and the grouped folds. Reason for what is reported: Plan A's member predictions on the
  grouped and seed-100 folds are not on this machine (only their summary
  numbers are in the README), so the 3-vote cannot be computed on those folds
  without retraining every Plan A member. So on those two fold sets only
  qlora alone and zs_cal alone are reported, next to Plan A's README Phase 5
  numbers (`python -m scripts.planC_ensemble --cv 100` / `--cv grouped`).

## Order (after this document is committed)
On the student's own machine:
1. `.venv/bin/python -m tests.test_mask` (masking tests, made-up text)
2. `.venv/bin/python -m src.mask data/raw/forums_labeled_data.csv data/raw/forums_labeled_data.masked.csv`
3. Upload only the masked CSV and its `.mask.json` sidecar (plus the code
   and `data/folds.csv`) to Colab.

On Colab:
4. `!pip install -q -U bitsandbytes peft` (plus the usual setup)
5. `python -m scripts.planC_llm --mode qlora --llm qwen05b --smoke` (code test on GPU)
6. `python -m scripts.planC_llm --mode qlora --llm qwen7b --timing` (size rule)
7. `python -m scripts.planC_llm --mode zeroshot --llm qwen7b --approved --data data/raw/forums_labeled_data.masked.csv`
8. `python -m scripts.planC_llm --mode qlora --llm qwen7b --approved --data data/raw/forums_labeled_data.masked.csv`
9. Download the OOF files, then delete the masked data from Colab and Drive.
10. `python -m scripts.planC_ensemble` on the student's Mac (zs_cal, then the
    3-vote final model).

## Result (2026-12-23, official folds; added after the run)
- Size rule: 7B timing about 185 min per fold, so qlora used Qwen2.5-3B-Instruct.
- zs (raw, diagnostic): 0.738 +/- 0.035, AUC 0.799.
- zs_cal: 0.723 +/- 0.046 (per-fold 0.779 0.740 0.697 0.740 0.660), AUC 0.791.
- qlora (3B): 0.851 +/- 0.035 (per-fold 0.898 0.854 0.816 0.816 0.869), AUC 0.923.
- **Plan C final (3 votes): 0.863 +/- 0.028** (per-fold 0.898 0.877 0.837 0.832
  0.873), P 0.839, R 0.890, AUC 0.941, Brier 0.101. Plan A on the same machine:
  0.847 (official 0.845).
- Reported as is; nothing was changed after seeing it.
- Phase 5, grouped folds: qlora 0.845 +/- 0.036 (AUC 0.919), zs_cal
  0.724 +/- 0.034 (AUC 0.791).
- **Deviation:** the seed-100 run was dropped by the student's decision
  (2026-12-23, after the grouped result, because of Colab time). No seed-100
  number was seen; any folds of it saved in Drive were deleted unread.
