# Plan A pre-registration (written 2026-12-05, before any Plan A result was seen)

Pre-registration means writing down exactly what we will run and how we will
judge it *before* we see any result, so the choice can't be steered by the
numbers. Everything below is fixed. If a result disappoints, we report it; we do
not change the recipe and rerun on the official folds.

## Why this plan (evidence from the audit)
- Calibration is not the bottleneck: with the best possible cut-off (a cheating
  diagnostic), the Phase 4 3-model average stays at F1 0.837. Ranking quality
  (AUC ~0.89 per model, 0.907 ensemble) is what limits us.
- Single-seed fine-tunes are noisy (per-fold F1 std 0.025-0.035).
- 31.6% of title + first posts are longer than 256 tokens and 15.9% longer than
  512; the transformers never saw the end of those posts.
- Bug fixed: in 28 threads, sorting posts by date made a *reply* the "first
  post" (the opening post carries a later date). Posts are now ordered by
  post_id (src/load.py). All members are rerun on the corrected text.

## Text (all members)
Title + first post, first post = lowest post_id. No cleaning (Phase 2 kept none).

## Members (settings fixed; nothing tuned on the official folds)
| key | model | settings |
|---|---|---|
| logreg | TF-IDF word 1-2 + char_wb 3-5, LogisticRegression | C=30, min_df=1 (chosen on dev seeds in Phase 4) |
| distilroberta | distilroberta-base fine-tune | max_length 256, head truncation, training seed 42 |
| deberta_small | microsoft/deberta-v3-small fine-tune | max_length 256, head truncation, training seed 42 |
| deberta_base | microsoft/deberta-v3-base fine-tune | max_length 512, head+tail truncation (first 128 tokens + last 382), training seeds 42, 43, 44, probabilities averaged |

Fine-tuning settings for all transformers (unchanged from Phase 4): batch 8,
lr 2e-5, 4 epochs, 10% warmup, weight decay 0.01, fp16 mixed precision on GPU.

**Collapse rule:** if a fold's mean training loss in its last epoch is above
0.60 (chance is 0.693; healthy Phase 4 runs ended at 0.17-0.36), that fold is
retrained once with seed + 1000. Decided by the training loss only, never by
the test fold. Every retry is logged.

## Final model (the only combination computed)
Equal-weight average of the four members' probabilities; positive if >= 0.5.
No weights, no alternatives, no member selection after scoring.
(Plain probability averaging, not log-odds averaging: log-odds are unbounded,
so an over-confident model would dominate even more.)

## Official-fold look budget
Phase 4 used 13 distinct official evaluations (+ 4 SecureBERT folds).
Plan A adds 5 printed numbers (4 members + final), but only ONE is a
candidate: the final ensemble. Member scores are reported, not chosen among.

## Phase 5 confirmation (same recipe, unchanged)
- CV seeds **100, 101, 102** (fresh; seeds 1-3 were used for tuning), mean +/- std
  over all 15 folds, and each seed separately.
- Duplicate-aware folds (data/folds_grouped.csv: StratifiedGroupKFold, seed 42,
  near-duplicate clusters at char TF-IDF cosine > 0.9 kept together).
- Estimated cost: ~1.2 Colab GPU hours per fold set (about 5 hours in total).

## What counts as success, and what happens next
- Success = final ensemble F1 > 0.87 on the official folds AND mean F1 over
  seeds 100-102 reported alongside it (the target must hold up, not just appear once).
- If Plan A lands below 0.87: we report it as is. The next step (Plan C:
  a zero-shot open-weights LLM as an extra member) needs Dr. Marin's OK
  first and would get its own pre-registration and count as a new look.
