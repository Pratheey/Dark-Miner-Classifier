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

## Step 2: relabeled analysis
To be written and committed before any relabeling is applied.

## Step 3: per-post max scoring
To be written and committed before it is run.
