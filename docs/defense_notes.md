# Defense notes: questions Dr. Marin may ask, and answers I can give

Learn the ideas, not the wording. Every number here is from our logs.

## Evaluation
**Why F1 and not accuracy?**
F1 for the positive class only rewards finding hacking threads correctly: it
combines precision (of the threads we flag, how many are really hacking) and
recall (of the real hacking threads, how many we flag). Accuracy also counts
correct "not hacking" answers, which can look good while the model misses the
class we care about.

**What does one CV fold do?**
It trains a brand-new model on 800 threads and scores it on the 200 it never
saw. Five folds means every thread is tested exactly once, and the spread
across folds (the +/-) shows how much the score depends on which threads
happen to be in the test set.

**Why must the vectorizer be fit inside each fold?**
TF-IDF learns a vocabulary and word weights from the text it sees. If it sees
the test threads, the test set has already shaped the features: a small but
real leak. The same holds for anything learned: calibration, fine-tuning,
stacking.

**How did you choose settings without touching the test folds?**
Classical models: a small grid scored on CV with other seeds (1, 2, 3), then
reported once on the official seed-42 folds. Transformers: settings fixed in
advance, never tuned. Caveat I should say myself: seeds 1-3 reshuffle the
same 1,000 threads, so this is weaker than nested CV, and the official
numbers are slightly optimistic.

**Is your number luck?**
That's what Phase 5 checks: the identical recipe on three fresh CV seeds
(100, 101, 102), 15 fold scores in total. If the mean stays close to the
seed-42 number, it isn't luck.

## Leakage
**Could near-duplicate threads inflate F1?**
We checked. 33 near-duplicate pairs (character TF-IDF cosine > 0.9), and 25 of
them split across folds. The model is much more accurate on duplicated
threads (~96% vs ~80%). But when every duplicate cluster is kept inside one
fold (StratifiedGroupKFold), F1 barely moves (LogReg 0.789 -> 0.788). So the
duplicates are easy spam ads, not leaked answers.

**Is the 0.837 from Phase 4 honest?**
Partly. The ensemble we planned in advance scored 0.819. The 0.837 was the
best of three ensembles, two of which were added after seeing scores on the
official folds. That's mild selection on the test folds, so we fixed the
process: Plan A was written down and committed before it was run.

**What is pre-registration and why do it?**
Writing down exactly what you'll run and how you'll judge it before seeing
any result. With 1,000 threads, trying many variants and keeping the best
inflates the score; a commit dated before the runs shows we didn't.

## Modelling
**Why is the 0.5 threshold fixed, and what is calibration?**
The task fixes the cut-off, so we may only improve the probabilities.
Calibration means a predicted 0.7 really is right about 70% of the time.
`class_weight` and calibration change the probabilities, not the cut-off,
which is why they're allowed.

**Why not just recalibrate to fix errors?**
We tested the limit: even the best possible cut-off (cheating, just as a
diagnostic) barely changes the ensemble's F1 (0.837 -> 0.837). So
calibration isn't the bottleneck; ranking quality (AUC ~0.89-0.91) is.

**What does fine-tuning change?**
The pretrained model already knows English. Fine-tuning adds a small
classification layer and keeps training the whole network on our labeled
threads, so its internal representation shifts toward what separates
hacking threads from the rest. A fresh copy is trained in every fold.

**Why can an ensemble beat its members?**
Different models make different mistakes. Averaging their probabilities lets
confident correct votes outweigh wrong ones, as long as the errors aren't
the same. Ours overlap 44-60%, which is why the gain is a few points, not more.

**Why deberta-v3-base at 512 tokens with head+tail?**
32% of title + first posts are longer than 256 tokens, so the earlier models
never saw the end of a third of the posts. Head+tail keeps the title and
opening plus the end, where sales posts often list what they sell.

**Why average 3 training seeds?**
One fine-tune's result depends partly on luck (random start of the new
layer, batch order). Averaging three cancels some of that, so the score
depends less on one lucky or unlucky run.

**Why didn't cleaning or replies help?**
Character n-grams already handle obfuscation and odd spelling. Most replies
are "thanks" or "+1": they add words that appear in every kind of thread.

**What bug did you find?**
In 28 threads, sorting posts by date put a reply first, because the opening
post carries a later date (probably when it was edited). The model was
reading replies like "good job" as the thread's first post. Fix: order by
post_id. Found by checking that the "first post" really was the first.

## Limits
**What's limiting the model?**
Mostly borderline cases. About 8% of threads are wrong in every model, often
with high confidence, and many fall in categories where annotators could
reasonably go either way (fullz ads, carding beginner questions,
account-checker tools, OpenBullet configs), so similar threads appear with
both labels. Dr. Marin explained the labels used the thread plus either the
first post or the highest-classified individual post, and that
inconsistencies should be minimal. A model that learns one side of such a
category will miss the threads that went the other way.

**How do you compare with the DMDb paper?**
The paper's baseline (char 2-6 TF-IDF + linear SVM) scores 0.771 on our
folds; our final ensemble scores 0.845 on the same folds, labels and text.
The paper's own 0.84 came from different data or splits, so 0.845 vs 0.84
is only indicative. Their 0.87 came after they relabeled their data.
With the same relabeling idea on our data (69 threads, pre-registered rule),
our ensemble goes 0.847 -> 0.868, but that is on labels we wrote, so it is a
secondary result.

**Did the LLMs help? (Plan C)**
A little, and consistently in ranking. The pre-registered 3-vote model (Plan
A ensemble + QLoRA Qwen2.5-3B + calibrated zero-shot Qwen2.5-7B) scores
0.863 +/- 0.028 vs 0.847 for Plan A on the same machine: 134 errors instead of
152, AUC 0.941 vs 0.917 (higher or equal in every fold), but F1 higher in only
3 of 5 folds. An exploratory paired bootstrap puts the F1 gain at +0.016
(95% interval -0.001 to +0.036). Plan C was tried after Plan A's result was
known and is reported as the second candidate. The text was PII-masked on my
machine first, and no hosted API was used.

**Did you reach the 0.87 target?**
No, not on the official labels: Plan A 0.845, Plan C 0.863. Only the
relabeled analysis (0.868 ensemble, 0.876 deberta-base alone) gets close, and
that is not an official number.

## Answered by Dr. Marin
1. **Annotation boundaries:** are fullz sales, carding beginner questions and
   credential-stuffing tools (account checkers, OpenBullet configs) meant to
   count as criminal hacking?
   *Answer:* account checkers, fullz sales and carding are criminal hacking.
   He is not sure about OpenBullet configs.
2. **Comparison:** how was the lab's ~0.87 measured?
   *Answer:* see the DMDb paper (HICSS 2025): 5-fold CV, F1 of the positive
   (hacking) class. Our protocol is the same (5-fold stratified CV,
   positive-class F1).
3. **Compute and data:** may we run open-weights LLMs on this data?
   *Answer:* uncensored / open-weights LLMs are OK to try, being careful with
   illegal or PII data being shared online. We will mask phone numbers,
   emails, Telegram handles and URLs, and never send data to hosted APIs.
