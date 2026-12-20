"""Plan B step 2: the pre-registered relabel rule (docs/planB_preregistration.md).

Only 0 -> 1. A thread labeled 0 becomes 1 if its title + first post
(build_texts "title_first", the text the models read) matches one of the four
triggers below, case-insensitive, and does NOT mention OpenBullet anywhere in
that text. Labels are never set to 0. The rule was fixed from Dr. Marin's
answer 01 and the DMDb paper (Sec. 4.4), not from model errors.

The official labels in data/raw/ are never touched: the relabeled copy is
written to data/labels_relabeled_v1.csv (git-ignored, like data/folds.csv).
"""
import re

import numpy as np
import pandas as pd

from src.load import PROJECT_ROOT
from src.represent import build_texts

RELABELED_CSV = PROJECT_ROOT / "data" / "labels_relabeled_v1.csv"
LABEL_SETS = ("original", "relabeled_v1")
SUFFIX = {"original": "", "relabeled_v1": "_rl1"}   # output names: never overwrite originals

TRIGGERS = {
    "fullz": re.compile(r"\bfullz\b", re.I),
    "carding": re.compile(r"\bcard(?:ing|ers?)\b", re.I),
    "account_checker": re.compile(r"\b(?:account|acc)s?[\s_-]*checkers?\b", re.I),
    "cashout": re.compile(r"\bcash[\s_-]?outs?\b", re.I),
}
BLOCK = re.compile(r"open[\s_-]?bullet", re.I)


def triggers_in(text):
    return [k for k, rx in TRIGGERS.items() if rx.search(text)]


def make_relabeled(threads):
    """One row per thread: original label, new label, which triggers fired, blocked flag."""
    texts = build_texts(threads, "title_first")
    fired = [triggers_in(t) for t in texts]
    blocked = np.array([bool(BLOCK.search(t)) for t in texts])
    orig = threads["label"].to_numpy()
    change = (orig == 0) & np.array([bool(f) for f in fired]) & ~blocked
    return pd.DataFrame({
        "topic_id": threads["topic_id"].to_numpy(),
        "label_original": orig,
        "label": np.where(change, 1, orig),
        "changed": change.astype(int),
        "triggers": ["|".join(f) for f in fired],
        "openbullet_block": blocked.astype(int),
    })


def get_labels(threads, which="original"):
    """Labels aligned to `threads`. 'relabeled_v1' reads the saved copy and checks it."""
    if which == "original":
        return threads["label"].to_numpy()
    assert which == "relabeled_v1", which
    df = threads[["topic_id", "label"]].merge(pd.read_csv(RELABELED_CSV), on="topic_id",
                                              how="left", suffixes=("_now", ""))
    assert df["label"].notna().all(), "threads missing from labels_relabeled_v1.csv"
    assert (df["label_now"] == df["label_original"]).all(), "official labels changed since relabeling"
    assert (df["label"] >= df["label_original"]).all(), "relabel rule only allows 0 -> 1"
    return df["label"].astype(int).to_numpy()
