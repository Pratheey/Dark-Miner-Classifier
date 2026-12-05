"""Strategies for turning a thread (title + list of posts) into model input.

Single-string strategies return one text per thread. The "blocks" strategy
returns a DataFrame with separate title / first / replies columns, so each
part can get its own TF-IDF block and weight (see models.blocks).
"""
import pandas as pd

MAX_REPLIES = 20  # cap for very long threads (one has 2,254 posts)


def _join(parts):
    # Skip empty posts so they don't add blank lines.
    return "\n".join(p for p in parts if p and p.strip())


def substantive(replies, min_chars):
    """Replies with at least `min_chars` characters: drops "thanks", "+1", etc."""
    return [r for r in replies if len(r.strip()) >= min_chars][:MAX_REPLIES]


def title_only(thread):
    return thread["title"]


def title_first_n(thread, n):
    return _join([thread["title"], *thread["posts"][:n]])


def title_first_substantive(thread, min_chars):
    first, replies = thread["posts"][0], thread["posts"][1:]
    return _join([thread["title"], first, *substantive(replies, min_chars)])


def title_first_last(thread, n_last):
    """First post plus the last n posts; short threads just use all posts."""
    posts = thread["posts"]
    if len(posts) <= n_last + 1:
        return _join([thread["title"], *posts])
    return _join([thread["title"], posts[0], *posts[-n_last:]])


STRATEGIES = {
    "title": title_only,
    "title_first": lambda t: title_first_n(t, 1),
    "title_first3": lambda t: title_first_n(t, 3),
    "title_first5": lambda t: title_first_n(t, 5),
    "title_first10": lambda t: title_first_n(t, 10),
    "title_first20": lambda t: title_first_n(t, 20),
    "title_first_subst20": lambda t: title_first_substantive(t, 20),
    "title_first_subst50": lambda t: title_first_substantive(t, 50),
    "title_first_last3": lambda t: title_first_last(t, 3),
}


def build_texts(threads, strategy):
    """Return a list of strings, one per thread, in the same order as `threads`."""
    fn = STRATEGIES[strategy]
    return [fn(row) for _, row in threads.iterrows()]


def build_blocks(threads, reply_min_chars=20):
    """Title, first post and substantive replies as three separate columns."""
    return pd.DataFrame({
        "title": threads["title"].values,
        "first": [p[0] for p in threads["posts"]],
        "replies": [_join(substantive(p[1:], reply_min_chars)) for p in threads["posts"]],
    })
