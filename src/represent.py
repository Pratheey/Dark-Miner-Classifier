"""Strategies for turning a thread (title + list of posts) into one text string.

Phase 1 only needs the three baseline strategies; Phase 3 adds more here.
"""


def _join(parts):
    # Skip empty posts so they don't add blank lines.
    return "\n".join(p for p in parts if p and p.strip())


def title_only(thread):
    return thread["title"]


def title_first_n(thread, n):
    return _join([thread["title"], *thread["posts"][:n]])


STRATEGIES = {
    "title": title_only,
    "title_first": lambda t: title_first_n(t, 1),
    "title_first20": lambda t: title_first_n(t, 20),
}


def build_texts(threads, strategy):
    """Return a list of strings, one per thread, in the same order as `threads`."""
    fn = STRATEGIES[strategy]
    return [fn(row) for _, row in threads.iterrows()]
