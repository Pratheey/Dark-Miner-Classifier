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
- **Same protocol as the lab:** Dr. Marin pointed to the DMDb paper (HICSS
  2025) and believes the lab's number was 5-fold cross-validation, F1 of the
  positive (hacking) class, as the paper reports. Ours is the same: 5-fold
  stratified CV, positive-class F1.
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
  was committed before any of its results existed. Plan C (LLMs) was
  pre-registered the same way in `docs/planC_preregistration_DRAFT.md`, after
  Plan A's result was known, and is reported as a second candidate.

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

### Plan C: adding open-weights LLMs (pre-registered, tried after Plan A)
Pre-registered in `docs/planC_preregistration_DRAFT.md` and committed before any
Plan C run. Approved by Dr. Marin's answer 03. Text was PII-masked on the
student's machine before it went to Colab, and no hosted API was used. Members
on the official folds:

| Member | F1 | AUC |
|---|---|---|
| Qwen2.5-7B-Instruct zero-shot, raw P(Yes) (diagnostic) | 0.738 +/- 0.035 | 0.799 |
| zs_cal: the same, Platt-calibrated inside training folds | 0.723 +/- 0.046 | 0.791 |
| qlora: Qwen2.5-3B-Instruct, QLoRA fine-tune | 0.851 +/- 0.035 | 0.923 |
| **Plan C final: equal average of Plan A ensemble, qlora, zs_cal** | **0.863 +/- 0.028** | **0.941** |

The pre-registered size rule picked 3B for qlora: the 7B timing test came out
at about 185 min per fold, over the 45 min limit. Per-fold F1 of the Plan C
final: 0.898 0.877 0.837 0.832 0.873 (P 0.839, R 0.890, Brier 0.101).

Against Plan A on the same machine (0.847; official 0.845), Plan C is 0.016
higher. It is higher in 3 of 5 folds and lower in 2 (fold 2: 0.850 -> 0.837;
fold 4: 0.893 -> 0.873). Its AUC is higher or equal in every fold, and it makes
134 errors instead of 152 (52 fixed, 34 new). A paired bootstrap of the pooled F1
difference (exploratory, not pre-registered) gives +0.016, 95% interval
-0.001 to +0.036. So the gain is consistent in ranking quality but small in
F1, and not clearly outside the noise. Plan C was the second candidate on
the official folds; it was tried after Plan A's result was known, and both
are reported. The zero-shot member on its own is weak (it applies the
written definition, which differs from where the annotators drew the line),
but it gets a full vote by the pre-registered rule.
Robustness (qlora and zs_cal only; Plan A's member predictions for other
fold splits are not on this machine, so the 3-vote can't be recomputed there):
on the duplicate-grouped folds, qlora scores 0.845 +/- 0.036 (official 0.851)
and zs_cal 0.724 +/- 0.034 (official 0.723). The small drop matches Plan A's
(0.845 -> 0.841), so near-duplicates don't inflate the LLM either. The
pre-registered seed-100 run was not finished (Colab time), a deviation from
the pre-registration.

## Comparison with the DMDb paper
The DMDb paper (HICSS 2025, Sec. 4.4) used title + first post, TF-IDF
character n-grams (2-6) + linear SVM (sklearn), 5-fold CV and positive-class
F1. It scored 0.84 on forums and on marketplaces. After error analysis, the
authors relabeled many "account", "card" and "cashout" samples from negative
to positive and retrained: 0.87 (forums), 0.88 (marketplaces). Our data
appears to be the pre-relabel version.

We reproduced the paper's baseline on our official seed-42 folds (Plan B
step 1, pre-registered in `docs/planB_preregistration.md`; sklearn defaults,
positive if decision >= 0): F1 0.771 +/- 0.025 (P 0.776, R 0.768, AUC 0.878).

**Our reproduction does not reach the paper's number: 0.771 vs. their
reported 0.84.** Likely reasons, none of which we can check from the paper
alone:
- **Data version:** their forum set may be larger or sampled differently
  than our 1,000 threads from 10 forums, and possibly partly cleaned or
  deduplicated before training.
- **Preprocessing:** unknown cleaning (HTML, lowercasing, URLs), how title and
  first post were joined, and how the first post was picked (our audit found
  28 threads where date order and post_id order disagree).
- **Hyperparameters:** the paper does not report C, min_df, sublinear_tf,
  max_features, class weights or `char` vs `char_wb`; we used sklearn defaults
  and tuned nothing.
- **Splits:** a different random 5-fold split moves F1 by a few points (our
  fold std is 0.025), but probably not by 0.07 on its own.

So the like-for-like comparison is on our folds: with the same folds,
labels and text, our final ensemble (0.845) is 0.074 above our
reproduction of the paper's method (0.771). We do not claim to beat the
paper's reported 0.84: our 0.845 and their 0.84 come from different data and
setups, and our reproduction of their method falls 0.07 short of it.

**Relabeled analysis (Plan B step 2).** A pre-registered relabel rule
(0 -> 1 only; triggers fullz, carding, account checker and cashout in title +
first post; threads mentioning OpenBullet left alone) changed 69 of 1,000
threads (positives 474 -> 543; cashout 37, fullz 21, carding 20, account
checker 5). F1 on the official folds (A = trained and scored on the
original labels; C = trained on original, scored on relabeled; B = trained
and scored on relabeled):

| model | A orig/orig | C orig/relab | B relab/relab |
|---|---|---|---|
| paper baseline (char 2-6 + LinearSVC) | 0.771 +/- 0.025 | 0.752 +/- 0.030 | 0.831 +/- 0.026 |
| LogReg member | 0.790 +/- 0.019 | 0.766 +/- 0.024 | 0.835 +/- 0.034 |
| distilroberta member | 0.823 +/- 0.026 | 0.815 +/- 0.031 | 0.846 +/- 0.025 |
| deberta-small member | 0.830 +/- 0.032 | 0.822 +/- 0.029 | 0.843 +/- 0.042 |
| deberta-base member (3 seeds) | 0.842 +/- 0.032 | 0.835 +/- 0.038 | 0.876 +/- 0.033 |
| **final ensemble** | 0.847 +/- 0.029 | 0.833 +/- 0.030 | **0.868 +/- 0.036** |

Column A for LogReg and the ensemble is the Apple Silicon rerun (0.847; the
official number stays 0.845). What it shows:
- **Changing only the test labels lowers every score (C < A).** The 69 new
  positives are threads the original-trained models call negative.
- **Training on the relabeled labels raises every score (B > A),** in the same
  direction as the paper's 0.84 -> 0.87: our ensemble 0.847 -> 0.868, our
  reproduction of the paper's method 0.771 -> 0.831.
- **Part of that gain is built in.** The new labels are defined by keywords
  in the very text the models read, so the gain is largest for the
  character n-gram models (paper method +0.060, LogReg +0.045) and smaller for
  the ensemble (+0.021).
- In arm B, deberta-base alone (0.876) is slightly above the ensemble
  (0.868). The gap is well inside the fold spread (std 0.033), and the
  pre-registered final model stays the ensemble.

These are secondary numbers on a label set we wrote, never the official
score. The official labels are never overwritten: the relabeled labels are a
separate file, and the official result stays on the original labels.

**Per-post max scoring (Plan B step 3).** Dr. Marin said the labels used the
thread plus "either the first post or the highest classification of
individual posts". Our pre-registered test of the second half: train as
usual on title + first post, then score each post (first post plus replies
of 20+ characters among the first 20 posts) and keep the thread's highest
score. Paper method 0.771 -> 0.783 +/- 0.010; LogReg 0.790 -> 0.796 +/- 0.015.
Both changes are within the fold spread: recall goes up and precision goes
down, and the threads that flip to positive split about evenly between
right and wrong (paper method 28 right / 29 wrong; LogReg 25 / 31). 636 of
1,000 threads have a single post, so nothing can change for them. The
transformers were not run this way.

## What the data taught us
- **Cleaning didn't help** a character n-gram model (Phase 2): it already
  copes with obfuscation, and lowercasing, stemming and stop-word removal
  hurt slightly.
- **Replies didn't help** bag-of-words (Phase 3): most replies are short
  ("thanks", "+1"), and the opening post carries the topic.
- **Calibration is not the bottleneck.** Even an (illegal) best-possible
  cut-off barely changes the ensemble's F1. The limit is ranking quality
  (AUC ~0.89-0.91).
- **Borderline cases.** About 8% of threads are misclassified by every model,
  many of them with high confidence. Many fall in borderline categories where
  annotators could reasonably go either way, and similar threads appear with
  both labels (e.g. "fullz" sales, carding beginner questions, account-checker
  tools, OpenBullet configs). Dr. Marin notes the labels used the thread plus
  either the first post or the highest-classified individual post, and that
  inconsistencies should be minimal. These borderline cases are hard for any
  model and set a practical ceiling on F1.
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

14 of the 20 are borderline cases: tools and posts that appear with both
labels elsewhere in the data. 5 are plain model errors: hacking news, a game
cheat, and three very short posts. 1 is a likely borderline or annotation
case: a card-dumps sale labeled 0. No official label was changed; these are
noted for the lab.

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
- 1,000 threads and one annotation pass: borderline categories where
  annotators could reasonably go either way (carding vs.
  counterfeit/documents, credential-stuffing tools, OpenBullet configs)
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
