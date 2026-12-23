# Plan B pre-registration (after Dr. Marin's reply, 2026-12-20)

Same rules as Plan A: each section is committed before its results exist,
official seed-42 folds only, the official labels are never overwritten, and
every run is logged in `results/experiments.csv`. All arms of every
comparison run on the same machine (Apple Silicon Mac; see the README's
platform note: Plan A's official 0.845 reruns as 0.847 here).

Context: the DMDb paper (HICSS 2025, Sec. 4.4) used title + first post,
TF-IDF char n-grams (2-6) + linear SVM (sklearn), 5-fold CV, positive-class
F1: 0.84 on forums. After relabeling "account", "card" and "cashout" samples
it reached 0.87 (forums). Our data looks like the pre-relabel version.

## Step 1: paper baseline (reference row, not a candidate)
Written 2026-12-20, before any result of this model on our data.

- **Text:** title + first post (first post = lowest post_id), no cleaning:
  `build_texts(threads, "title_first")`, the same text as Plan A.
- **Features:** `TfidfVectorizer(analyzer="char", ngram_range=(2, 6))`, all
  other arguments sklearn defaults (lowercase=True, min_df=1,
  sublinear_tf=False, no max_features).
- **Classifier:** `LinearSVC()` with sklearn defaults (C=1.0, no
  class_weight, max_iter=1000), except `random_state=42`: the default
  solver shuffles randomly, and this keeps reruns identical.
- **Cut-off:** positive if decision_function >= 0, the SVM's own boundary,
  as the paper's sklearn classifier would do. In code the decision value d
  goes through sigmoid(d), so our fixed P >= 0.5 rule is exactly d >= 0.
  That pseudo-probability is not calibrated, so **no Brier score** is
  reported. AUC comes from the decision scores (sigmoid keeps the order).
- **Folds:** official seed-42 (`data/folds.csv`). Fit inside each training fold.
- **Reported:** F1 mean +/- std (ddof=1), per-fold F1, precision, recall, AUC.
- **Role:** a reference row so our numbers can be compared with the paper's
  method on our folds. It is not a candidate final model, nothing is tuned,
  and no other settings are tried. One counted look at the official folds.
- **Later use:** steps 2 and 3 rerun this exact baseline. Nothing about it
  changes after its score is seen.

**Result (logged 2026-12-20, after this section was committed):** F1 0.771 +/- 0.025
(per fold 0.761 0.783 0.739 0.806 0.764; P 0.776, R 0.768, AUC 0.878).

## Step 2: relabeled analysis
Written 2026-12-20, before the rule was applied to the data and before any
relabeled result. Code: `src/relabel.py`.

**Where the rule comes from.** Dr. Marin's answer 01 (account checkers, fullz
sales and carding are criminal hacking; unsure about OpenBullet configs) and
the DMDb paper's relabeling of "account", "card" and "cashout" samples.
Honest caveat: we had already seen the Phase 5 error analysis, which named
the same kinds of thread. The rule takes its categories from his answer and
the paper, not from a list of misclassified threads, and no keyword was
added or removed by looking at errors or match counts.

**Rule (frozen).**
- Text searched: title + first post, the text the models read
  (`build_texts(threads, "title_first")`), case-insensitive.
- Triggers (regex): fullz `\bfullz\b`; carding `\bcard(?:ing|ers?)\b`;
  account checker `\b(?:account|acc)s?[\s_-]*checkers?\b`;
  cashout `\bcash[\s_-]?outs?\b`.
- Block: if the text mentions OpenBullet (`open[\s_-]?bullet`), the label is
  left alone ("leave OpenBullet alone").
- Direction: only 0 -> 1. A thread labeled 0 becomes 1 if at least one trigger
  fires and no block applies. No label is ever set to 0.
- The official labels are never overwritten: the relabeled copy is
  `data/labels_relabeled_v1.csv` (topic_id, original label, new label,
  triggers, block flag), git-ignored like the folds. If the count looks
  surprising, it is reported, not edited.

**Reported about the relabeling:** threads changed (total and per trigger),
threads blocked by OpenBullet, and the new positive count. Numbers only: no
thread text is printed or sent anywhere.

**Arms** (official seed-42 folds, every model fit inside training folds,
settings exactly as in Plan A and step 1, nothing tuned):

| | trained on | scored against | how |
|---|---|---|---|
| A. original | original | original | Plan A members (Colab predictions) + LogReg/ensemble rerun on the Mac (0.847 here; 0.845 official); paper baseline 0.771 |
| B. relabeled | relabeled | relabeled | full retrain: LogReg + paper baseline on the Mac; distilroberta, deberta-small, deberta-base x 3 seeds on a Colab T4 (same hardware as A), same seeds and collapse rule; equal-average ensemble |
| C. test-only | original | relabeled | arm A's existing out-of-fold predictions scored against the relabeled labels (no training) |

C vs A shows how much comes from easier test labels; B vs C shows how much
comes from cleaner training labels. All three are reported side by side for
the final ensemble and the paper baseline, with per-fold F1, P, R and AUC
(no Brier for the paper baseline).

**What it does not change.** The official result stays Plan A on the
original labels. The relabeled numbers are a secondary analysis on a
label set we wrote, so they are never presented as the official score.
The paper's 0.87 came from their own relabeling of their data, so comparing
with it is indicative only.

**Colab run log.** Run 1 of the arm-B fine-tunes (2026-12-20) finished, but the
runtime disconnected before its results were downloaded. No files or numbers
were kept. Decided before run 2 started: run 2 (identical recipe, results
saved to Drive fold by fold) is the reported arm B, whatever it shows.
Run 2 trained all 30 folds on 2026-12-21 (00:32-01:31 Colab time) and saved
each fold to Drive. The notebook kept showing "runtime disconnected", so its
output was not seen then. On 2026-12-23 the same cells reloaded the 30 saved
folds (no retraining) and wrote the results zip, with identical numbers. The
reload rows in `results/experiments.csv` are tagged as reloads, not new
looks. Environment check: distilroberta retrained on the original labels on
Colab gives 0.822 (Plan A: 0.823).

**Result (2026-12-23).** F1 mean +/- std on the official folds:

| model | A orig/orig | C orig/relab | B relab/relab |
|---|---|---|---|
| paper baseline | 0.771 +/- 0.025 | 0.752 +/- 0.030 | 0.831 +/- 0.026 |
| LogReg | 0.790 +/- 0.019 | 0.766 +/- 0.024 | 0.835 +/- 0.034 |
| distilroberta | 0.823 +/- 0.026 | 0.815 +/- 0.031 | 0.846 +/- 0.025 |
| deberta-small | 0.830 +/- 0.032 | 0.822 +/- 0.029 | 0.843 +/- 0.042 |
| deberta-base (3 seeds) | 0.842 +/- 0.032 | 0.835 +/- 0.038 | 0.876 +/- 0.033 |
| final ensemble | 0.847 +/- 0.029 | 0.833 +/- 0.030 | 0.868 +/- 0.036 |

Ensemble per-fold F1: A 0.816 0.845 0.850 0.829 0.893 (P 0.816, R 0.882,
AUC 0.917); C 0.804 0.840 0.835 0.807 0.879 (P 0.860, R 0.810, AUC 0.888);
B 0.857 0.894 0.879 0.812 0.900 (P 0.844, R 0.897, AUC 0.923). Column A for
LogReg and the ensemble is the Apple Silicon rerun (official 0.845).
Reported as is; nothing was changed after seeing it.

**Looks:** arm B adds 2 relabeled candidates' worth of prints (ensemble,
paper baseline) plus member rows; arm C adds 2. None replaces the official
number.

## Step 3: per-post max scoring
Written 2026-12-21, before any step-3 code or result. Choices made by the
student on 2026-12-21.

**Why.** Dr. Marin: the labels used "the forum thread plus either the first
post or the highest classification of individual posts of the thread".
Scoring each post and keeping the thread's highest score mirrors the second
half of that.

**Facts (post counts only).** 636 of 1,000 threads have a single post, so
nothing changes for them. 364 have replies (172 labeled 0, 192 labeled 1);
327 have at least one reply of 20+ characters. Posts per thread go up to
2,254. A max over many posts gives many chances to cross 0.5, so long
threads drift toward positive. That is why the scored posts need a rule.

**Recipe (frozen).**
- **Training: unchanged.** In each training fold the model is fit exactly as
  in step 1 / Plan A: one example per thread, title + first post, thread label.
- **Scored posts:** for each test thread, the first post (always) plus the
  replies among the first 20 posts (`posts[1:20]`, ordered by post_id) whose
  stripped text has 20+ characters. Empty and short replies are skipped.
- **Unit:** each scored post becomes title + post, joined as in `build_texts`
  (`src.represent._join`).
- **Thread score** = max of the model's scores over its scored posts;
  positive if >= 0.5 (for the paper baseline: sigmoid(decision) >= 0.5, i.e.
  max decision >= 0). Single-post threads keep their title + first post score.
- **Models:** paper baseline (step 1 recipe) and the Plan A LogReg member
  (C=30, min_df=1), on the Mac. The transformers and the ensemble are not
  run in step 3.
- **Labels:** original only. **Folds:** official seed-42.

**Reported.** For each model, side by side on the same folds: title + first
post score (must equal the step-1 / Mac LogReg numbers, as a check) vs
per-post max. F1 mean +/- std, per-fold F1, P, R, AUC (no Brier for the paper
baseline). Plus flips: threads that move from negative to positive, and how
many of those are labeled 1 (fixed misses) vs 0 (new false alarms). A thread
can't flip the other way, since the max includes the first post. Counts only.

**Looks:** 2 new official-fold prints (per-post max for each model). Neither
is a candidate final model; the official result stays Plan A.

**Result (logged 2026-12-21, after this section and the script were committed).**
2,424 posts scored for 1,000 threads. Title + first post reproduces step 1 and
the Mac LogReg fold for fold.

| Model | title + first post | per-post max | flips neg -> pos (labeled 1 / labeled 0) |
|---|---|---|---|
| paper baseline | 0.771 +/- 0.025 (P 0.776, R 0.768, AUC 0.878) | 0.783 +/- 0.010 (P 0.745, R 0.827, AUC 0.876) | 57 (28 / 29) |
| LogReg member | 0.790 +/- 0.019 (P 0.792, R 0.789, AUC 0.886) | 0.796 +/- 0.015 (P 0.755, R 0.842, AUC 0.881) | 56 (25 / 31) |

Per-post max trades precision for recall: about as many new false alarms as
fixed misses, AUC slightly lower. The F1 gain (+0.012, +0.006) is within the
fold spread, so per-post max is not a clear improvement for these models.
