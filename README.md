# DarkMiner forum classifier

> Nothing here contains thread text: the data is lab-owned dark-web text
> and stays out of this repository.

## Problem
Estimate P(a dark-web forum thread is about **criminal hacking**), defined as
the subset of cybercrime used to compromise data, reputation or financial
security, or to disrupt online services (phishing, carding, keylogging,
scams, exploits, ransomware, DDoS). A thread is positive when P >= 0.5; that
cut-off is fixed by the task, so all work goes into better probabilities.

Target: positive-class F1 > 0.87, 5-fold cross-validation, mean +/- std.

## Data
1,000 labeled threads (474 positive / 526 negative) from 10 forums, 10,665
posts. Text only: thread title and posts. Most threads have a single post
(median 1). There is no forum column, so cross-forum evaluation isn't possible.

## Evaluation protocol
- **Official folds:** `StratifiedKFold(5, shuffle=True, random_state=42)`,
  saved in `data/folds.csv` and used for every reported number.
- **Everything learned is fit inside the training folds:** vectorizers,
  classifiers, calibration, fine-tuning.
- **Settings were never chosen on the official folds.** Classical and
  embedding settings were chosen on repeated CV with other seeds (1, 2, 3)
  and then reported once on seed 42. Honest caveat: those dev seeds reshuffle
  the same 1,000 threads, so this is weaker than nested CV and the official
  numbers are slightly optimistic. Fine-tuning settings were fixed in advance
  (no tuning at all).
- **Every look at the official folds is counted** in `results/experiments.csv`
  (results/ is not published).
- **The final model was pre-registered:** `docs/planA_preregistration.md`
  was committed before any of its results existed.

## Results (official seed-42 folds)

### Phases 1-4 (before the audit; first post chosen by date, see below)
| Model (title + first post) | F1 | AUC | Brier |
|---|---|---|---|
| TF-IDF word+char + LogReg (C=30) | 0.794 +/- 0.027 | 0.884 | 0.138 |
| TF-IDF + calibrated linear SVM | 0.794 +/- 0.023 | | 0.141 |
| Complement Naive Bayes | 0.756 +/- 0.047 | | 0.185 |
| bge-small embeddings + LogReg | 0.786 +/- 0.013 | | 0.139 |
| fine-tuned distilroberta-base | 0.812 +/- 0.035 | 0.892 | 0.151 |
| fine-tuned deberta-v3-small | 0.820 +/- 0.025 | 0.890 | 0.158 |
| average(LogReg, deberta-small): the planned ensemble | 0.819 +/- 0.026 | 0.903 | 0.125 |
| average(LogReg, distilroberta, deberta-small): chosen after seeing scores | 0.837 +/- 0.019 | 0.907 | 0.122 |

The 0.837 is the best of three ensembles, two of which were added after
member scores on the official folds had been seen, so it is slightly
optimistic. The ensemble planned in advance scored 0.819.

### Plan A: the final model (pre-registered)
Equal-weight average of four members, all on title + first post:
| Member | F1 | AUC |
|---|---|---|
| TF-IDF + LogReg (C=30, min_df=1) | 0.789 +/- 0.020 | 0.886 |
| distilroberta-base, 256 tokens | 0.823 +/- 0.026 | 0.894 |
| deberta-v3-small, 256 tokens | 0.830 +/- 0.032 | 0.896 |
| deberta-v3-base, 512 tokens head+tail, average of 3 training seeds | 0.842 +/- 0.032 | 0.905 |
| **Final ensemble** | **0.845 +/- 0.029** | **0.917** |

Per-fold F1 of the final ensemble: 0.816 0.845 0.844 0.829 0.893 (P 0.816, R 0.880,
Brier 0.114). The fine-tunes were run twice on Colab (run 1's files were lost to a
runtime reset; its printed numbers are in `results/planA_colab_run1_LOST.md`):
deberta-base 3-seed average 0.839 in run 1 vs 0.842 in run 2, the small models identical.
The final uses run 2, as decided before run 2 started.
Platform note: rerunning the LogReg member on Apple Silicon (same package versions) gives
0.790 and moves one borderline fold-2 thread across 0.5, so the ensemble reads 0.847 there;
the transformer predictions are byte-identical. 0.845 stays the official number, and every
later comparison runs all its arms on one machine.

Robustness (Phase 5): the identical recipe, rerun from scratch on other fold splits
(`python -m scripts.phase5_seeds`):

| Folds | Final ensemble F1 | AUC |
|---|---|---|
| seed 42 (official) | 0.845 +/- 0.029 | 0.917 |
| seed 100 | 0.851 +/- 0.024 | 0.924 |
| seed 101 | 0.850 +/- 0.014 | 0.926 |
| seed 102 | 0.851 +/- 0.020 | 0.925 |
| **seeds 100-102 pooled (15 folds)** | **0.851 +/- 0.018** | |
| duplicate-grouped folds | 0.841 +/- 0.015 | 0.916 |

The official number is not a lucky split. 2 of the 15 robustness folds are above 0.87.

## What the data taught us
- **Cleaning didn't help** a character n-gram model (Phase 2): it already
  copes with obfuscation, and lowercasing, stemming and stop-word removal
  hurt slightly.
- **Replies didn't help** bag-of-words (Phase 3): most replies are short
  ("thanks", "+1"), and the opening post carries the topic.
- **Calibration is not the bottleneck.** Even an (illegal) best-possible
  cut-off barely changes the ensemble's F1. The limit is ranking quality
  (AUC ~0.89-0.91).
- **Label boundaries.** About 8% of threads are misclassified by every model,
  many of them with high confidence. Several are near-identical topics labeled
  both ways (e.g. "fullz" sales, carding beginner questions, account-checker
  tools). This is a likely ceiling on any model trained on these labels.
  See the error analysis (`python -m scripts.phase5_errors`).

### Error analysis (final model, official folds)
96 false positives, 57 false negatives: the model over-flags. Accuracy is 96%
on threads with a near-duplicate and 84% on unique threads. The 20 most
confident errors (probability > 0.95 or < 0.05), sorted by hand:

| Kind of thread | Count | Direction |
|---|---|---|
| Proxy / scraper / dork tools | 6 | labeled 0, predicted 1 |
| Account checkers, combo tools, OpenBullet configs | 5 | labeled 0, predicted 1 |
| Carding questions / offers | 2 | labeled 1, predicted 0 |
| Other (game cheat, hacking news, promo spam, gift-card generator, 0-day question, social-engineering job, card dumps sale) | 7 | mixed |

14 of the 20 sit on a label boundary: tools and posts that are labeled both
ways elsewhere in the data. 5 are plain model errors: hacking news, a game
cheat, and three very short posts. 1 looks like a label error: a card-dumps
sale labeled 0. Nothing was relabeled; these are noted for the lab.

## Audit (2026-12-05)
- **Fixed: wrong "first post" in 28 threads.** Sorting posts by date put a
  reply first where the opening post carries a later date (probably an edit
  date). Posts are now ordered by `post_id`. Plan A uses the corrected text.
- **Fixed: stale fine-tuning cache.** Saved fold predictions are now keyed
  by a fingerprint of model, settings, seed and data.
- **Leakage check (near-duplicates).** Using character TF-IDF cosine > 0.9 on
  title + first post: 33 near-duplicate pairs (50 threads in 22 clusters),
  25 pairs crossing the official folds, none with conflicting labels. Models
  are far more accurate on duplicated threads (~96% vs ~79-83%), but
  keeping each cluster inside one fold (`StratifiedGroupKFold`) barely
  changes LogReg's F1 (0.789 official vs 0.788 grouped). The duplicates are
  easy spam, not leaked answers. Final model, grouped: 0.841 vs 0.845 official (a 0.004 gap).

## Limitations
- 1,000 threads and one annotation pass: label noise and borderline
  categories (carding vs. counterfeit/documents, credential-stuffing tools)
  limit how far any model can go.
- No forum column, so we can't test generalization to an unseen forum.
- Model choices were made with repeated CV on the same 1,000 threads (see protocol).

## How to run
```
pip install -r requirements.txt        # Python 3.12; torch CUDA build for GPU training
python run_cv.py --model baseline       # TF-IDF + LogReg baseline, official folds
python run_cv.py --model final          # the final model's 5-fold F1 (GPU, or cached predictions)
python -m scripts.dedup_check           # near-duplicate leakage report + grouped folds
python -m scripts.phase5_seeds          # robustness table
python -m scripts.phase5_errors         # confusion matrix, confident errors, reliability curve
python -m scripts.train_final           # fit the final model on all 1,000 threads (GPU)
python predict.py --input threads.csv --output predictions.csv
```
Fine-tuning runs on a GPU (we used a free Colab T4). The raw data goes in
`data/raw/forums_labeled_data.csv` and is never committed.
