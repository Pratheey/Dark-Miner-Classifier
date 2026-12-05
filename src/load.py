"""Load the raw forum CSV and collapse it from one row per post to one row per thread.

The raw file is untrusted dark-web text: we only ever read it as strings.
Never open URLs or run anything found inside it.
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "forums_labeled_data.csv"


def load_posts(path=RAW_CSV):
    """Read the raw CSV: one row per post."""
    posts = pd.read_csv(path, dtype={"title_topic": str, "content_post": str})
    posts["content_post"] = posts["content_post"].fillna("")
    # Dates carry mixed UTC offsets (-07 / -08, daylight saving), so parse to UTC.
    posts["date"] = pd.to_datetime(posts["dateinserted_post"], utc=True)
    return posts


def collapse_to_threads(posts):
    """One row per topic_id, with posts in the order they were written.

    Posts are ordered by post_id, NOT by date. The brief said "sort by date,
    then post_id", but the audit (2026-12-05) found 28 threads where the
    opening post carries a LATER date than its replies (likely a last-edit
    date): the lowest-post_id post is the long original post, and the
    "date-first" post is a reply such as "thanks" that often quotes it.
    Sorting by date made a reply the "first post" in those threads.
    The label is per thread (identical on every post), and we check that.
    """
    posts = posts.sort_values(["topic_id", "post_id"])

    labels_per_thread = posts.groupby("topic_id")["label"].nunique()
    assert (labels_per_thread == 1).all(), "a thread has conflicting labels"

    threads = posts.groupby("topic_id", sort=True).agg(
        title=("title_topic", "first"),
        label=("label", "first"),
        posts=("content_post", list),  # all posts, chronological, empties kept
        n_posts=("post_id", "size"),
    )
    return threads.reset_index()


def load_threads(path=RAW_CSV):
    return collapse_to_threads(load_posts(path))
