# Plan C pre-registration: DRAFT, not approved, nothing run

**Status:** waiting for (1) Dr. Marin's OK to run open-weights LLMs on the lab
data on Google Colab, and (2) the student's decisions marked **[DECIDE]**.
Like Plan A, this must be committed BEFORE any Plan C result exists. The
Plan A result will already be known when this is finalized, which is fine:
what matters is that nothing about Plan C's design is chosen after seeing
Plan C's own scores.

## Why
Plan A's members are similar models (small encoders + bag-of-words) whose
errors overlap a lot (error correlation 0.44-0.60 in Phase 4). An LLM is a
different kind of model: it has read far more text, and in zero-shot mode it
applies the written definition rather than patterns from 800 examples.

## Data handling
- Models are downloaded and run on Colab: no thread text goes to any API.
- The script refuses to read the lab data without `--approved`.

## Members
| key | what | settings (fixed now) |
|---|---|---|
| zs | zero-shot Qwen/Qwen2.5-7B-Instruct, 4-bit | prompt = the spec's Definition 1 verbatim + "Is this forum thread related to criminal hacking as defined above? Answer Yes or No."; P = softmax(logit Yes, logit No); thread text head+tail cut to 512 tokens |
| zs_cal | zs, recalibrated | inside each training fold, fit a 1-feature logistic regression on logit(P_zs) vs the training labels; apply to the test fold (Platt scaling). Needed because a zero-shot P(Yes) has no reason to be centred on 0.5, and our cut-off is fixed. |
| qlora | Qwen/Qwen2.5-7B-Instruct, QLoRA, inside each fold | 4-bit NF4, LoRA r=16, alpha=32, dropout 0.05 on all linear layers; classification layer starts at zero; lr 1e-4, 2 epochs, batch 4 x 2 accumulation, 10% warmup, 512 tokens head+tail; training seed 42; same collapse rule as Plan A (last-epoch loss > 0.60 -> one retry) |

**Prompt rule:** the prompt contains only the spec's own words. It was
written without using any thread we have seen misclassified, because those
come from the official folds.

**Size rule (speed only):** run `--timing` (made-up text, no lab data,
no score). If 7B needs more than 45 min per fold on the T4, use
Qwen2.5-3B-Instruct for qlora instead. zs stays 7B (inference only).

## Final model
**[DECIDE]** Recommended: **equal average of three "votes"**:
Plan A final ensemble (as one unit), qlora, zs_cal. Each kind of model gets
one vote: small fine-tuned encoders + bag-of-words, a fine-tuned LLM, and a
definition-reading LLM. Alternative: a six-way equal average of all members,
where the LLMs get 2/6 of the weight. Only the chosen rule is computed.

## Look budget
Prints: zs_cal alone, qlora alone, Plan C final (1 new candidate). Together
with Plan A that makes 2 candidates on the official folds. Both are reported
as they are; if C is better, the write-up says C was tried after A.

## Cost
- zs: ~15-20 min on a T4 (1,000 prompts), run once for all fold sets.
- qlora: by the timing test; expect ~20-40 min per fold, so about 2-3 h per
  5-fold run, over 2+ Colab sessions (each fold is saved as it finishes).
- Phase 5 (seeds 100-102 + grouped): 4 more qlora runs, ~10 h of Colab. This is
  the real price of Plan C. **[DECIDE]** whether Phase 5 for Plan C uses all 4
  fold sets or only the grouped folds + 1 seed (state which BEFORE running).

## Colab order (after approval)
1. `!pip install -q -U bitsandbytes peft` (plus the usual setup)
2. `python -m scripts.planC_llm --mode qlora --llm qwen05b --smoke` (code test on GPU)
3. `python -m scripts.planC_llm --mode qlora --llm qwen7b --timing` (size rule)
4. `python -m scripts.planC_llm --mode zeroshot --llm qwen7b --approved`
5. `python -m scripts.planC_llm --mode qlora --llm qwen7b --approved`
6. ensemble script (to be written once the [DECIDE] items are settled)
