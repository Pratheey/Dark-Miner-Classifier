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

**Looks:** arm B adds 2 relabeled candidates' worth of prints (ensemble,
paper baseline) plus member rows; arm C adds 2. None replaces the official
number.

## Step 3: per-post max scoring
To be written and committed before it is run.
