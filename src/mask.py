"""Plan C: mask personal data in the thread text BEFORE any of it leaves this machine.

Run on the student's own computer, never on Colab:
    .venv/bin/python -m src.mask data/raw/forums_labeled_data.csv data/raw/forums_labeled_data.masked.csv

Only the masked file is uploaded to Colab. Next to it we write a sidecar
`<out>.mask.json` with the number of replacements per type and the sha256 of
the masked file; scripts/planC_llm.py refuses to read lab data unless that
sidecar exists and its sha256 matches. The script prints counts only, never text.

Replacements, in this order (each later pattern sees the earlier tokens):
    emails          -> [EMAIL]
    URLs / domains  -> [URL]    (http/https/ftp, www., .onion, t.me, bare domains)
    Telegram @names -> [TG]
    card numbers    -> [CARD]   (13-19 digits, spaces/dashes allowed, Luhn checksum valid)
    phone numbers   -> [PHONE]
Plain regular expressions, no extra dependencies. The masking is part of the
Plan C recipe: every text any Plan C model sees goes through mask_text, so
training, evaluation and zero-shot prompts all see the same tokens.

Known limits (on purpose, kept simple): a list of 4-5 numbers written with
spaces (e.g. "150 200 300 400") can be taken for a phone number, and a card-like
number that fails the Luhn check may still become [PHONE]. Over-masking is the
safe direction. (v2, 2026-12-21: [CARD] added on the student's decision.)
"""
import hashlib
import json
import re
import sys
from pathlib import Path

MASK_VERSION = 2
TOKENS = {"email": "[EMAIL]", "url": "[URL]", "tg": "[TG]", "card": "[CARD]",
          "phone": "[PHONE]"}

# ------------------------------------------------------------------ emails
EMAIL_RE = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}\b")

# ------------------------------------------------------------------ URLs
# Characters a URL can run over; stops at whitespace, quotes, brackets.
_TAIL = r"[^\s<>\"'\[\]{}|\\^`]*"
# TLDs common on these forums. Left out on purpose because they collide with
# normal words or file names: .to .in .is .sh .js .py .li .at .it .so .do
_TLDS = ("com|net|org|info|biz|io|co|cc|ru|su|ws|me|xyz|top|pw|tk|ml|ga|cf|gq|cn|uk|de|fr|nl|"
         "pl|ua|us|ca|eu|ly|gg|tv|vip|site|online|shop|store|club|live|pro|link|onion")
URL_RE = re.compile(
    r"(?:\b(?:https?|ftp)://" + _TAIL + r")"                       # scheme
    r"|(?:\bwww\." + _TAIL + r")"                                  # www.
    r"|(?:\b(?:t|telegram)\.(?:me|dog)/" + _TAIL + r")"            # Telegram links
    r"|(?:\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.onion\b(?:/" + _TAIL + r")?)"  # .onion
    r"|(?:(?<![\w@.-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+(?:" + _TLDS + r")"
    r"(?![A-Za-z0-9-])(?::\d{2,5})?(?:/" + _TAIL + r")?)",         # bare domain
    re.IGNORECASE)
_TRAILING = ".,;:!?)'\""

# ------------------------------------------------------------------ Telegram handles
# @name, 5-32 of [A-Za-z0-9_], not part of a word (emails are already masked).
TG_RE = re.compile(r"(?<![\w@.])@[A-Za-z0-9_]{5,32}(?![A-Za-z0-9_@])")

# ------------------------------------------------------------------ card numbers
# 13-19 digits, optionally split by single spaces or dashes ("4111 1111 1111 1111"),
# not glued to other digits; kept only if the Luhn checksum holds.
CARD_RE = re.compile(r"(?<![\d])(?:\d[ -]?){12,18}\d(?![\d])")


def _luhn_ok(digits):
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _sub_card(m, counts):
    s = m.group(0)
    digits = re.sub(r"\D", "", s)
    if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
        return s
    counts["card"] += 1
    return TOKENS["card"]


# ------------------------------------------------------------------ phone numbers
# Candidate: optional +CC, optional (area), then digits with space/dot/dash
# separators. Checked afterwards in _phone_ok (digit count, groups, years, IPs).
PHONE_RE = re.compile(
    r"(?<![\w$€£#.,+/-])"
    r"(?:\+\d{1,3}[ .-]?)?"
    r"(?:\(\d{1,4}\)[ .-]?)?"
    r"\d[\d .-]{6,20}\d"
    r"(?![\w$€£%]|[.,]\d)")
_IPV4 = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_DATE = re.compile(r"^\d{4}[.-]\d{1,2}[.-]\d{1,2}$|^\d{1,2}[.-]\d{1,2}[.-]\d{4}$")


def _phone_ok(s):
    digits = re.sub(r"\D", "", s)
    intl = s.startswith("+")
    if not (8 if intl else 10) <= len(digits) <= 15:
        return False
    if _IPV4.match(s) or _DATE.match(s):
        return False
    groups = [g for g in re.split(r"[ .()-]+", s.lstrip("+")) if g]
    if len(groups) > 1:
        # every group after the first has at least 2 digits (rules out "10.5 20.5 ...")
        if any(len(g) < 2 for g in groups[1:]):
            return False
        # a run of years ("2019 2020 2021") is not a phone number
        if all(len(g) == 4 and 1900 <= int(g) <= 2099 for g in groups):
            return False
    return True


def _sub_url(m, counts):
    s = m.group(0)
    end = len(s)
    while end and s[end - 1] in _TRAILING:
        end -= 1
    if end == 0:
        return s
    counts["url"] += 1
    return TOKENS["url"] + s[end:]


def _sub_phone(m, counts):
    s = m.group(0)
    # The candidate can end in a separator if a space follows; keep it outside.
    core = s.rstrip(" .-")
    if not _phone_ok(core):
        return s
    counts["phone"] += 1
    return TOKENS["phone"] + s[len(core):]


def mask_text(s, counts=None):
    """Return s with emails, URLs, Telegram handles, card numbers and phone numbers replaced.
    If counts (a dict) is given, the number of replacements per type is added to it."""
    if not isinstance(s, str) or not s:
        return s
    c = {k: 0 for k in TOKENS}
    s, c["email"] = EMAIL_RE.subn(TOKENS["email"], s)
    s = URL_RE.sub(lambda m: _sub_url(m, c), s)
    s, c["tg"] = TG_RE.subn(TOKENS["tg"], s)
    s = CARD_RE.sub(lambda m: _sub_card(m, c), s)
    s = PHONE_RE.sub(lambda m: _sub_phone(m, c), s)
    if counts is not None:
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
    return s


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sidecar_path(path):
    return Path(str(path) + ".mask.json")


def mask_threads_csv(in_path, out_path, columns=("title_topic", "content_post")):
    """Mask the text columns of the raw posts CSV and write out_path plus its sidecar.
    Every column is read as a string and written back unchanged except `columns`,
    so src.load.load_threads(out_path) works on the masked file as on the raw one.
    Returns the sidecar dict (counts only, no text)."""
    import pandas as pd
    posts = pd.read_csv(in_path, dtype=str, keep_default_na=False)
    missing = [c for c in columns if c not in posts.columns]
    if missing:
        raise ValueError(f"columns not found in the input: {missing}")
    counts = {k: 0 for k in TOKENS}
    for col in columns:
        posts[col] = [mask_text(v, counts) for v in posts[col]]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    posts.to_csv(out_path, index=False)
    info = {"mask_version": MASK_VERSION, "masked_file": out_path.name,
            "masked_sha256": sha256_file(out_path), "source_sha256": sha256_file(in_path),
            "n_rows": int(len(posts)), "columns": list(columns), "counts": counts}
    sidecar_path(out_path).write_text(json.dumps(info, indent=2) + "\n")
    return info


def verify_masked(path):
    """Raise SystemExit unless `path` has a sidecar whose sha256 and version match.
    Used by scripts/planC_llm.py before it reads any lab data."""
    path = Path(path)
    side = sidecar_path(path)
    if not path.exists():
        raise SystemExit(f"Refusing: {path} does not exist.")
    if not side.exists():
        raise SystemExit(f"Refusing: {path} has no mask sidecar ({side.name}). Run "
                         "`python -m src.mask <raw.csv> <masked.csv>` on your own machine first, "
                         "and upload only the masked file and its sidecar.")
    info = json.loads(side.read_text())
    if info.get("mask_version") != MASK_VERSION:
        raise SystemExit(f"Refusing: {side.name} was made by mask version "
                         f"{info.get('mask_version')}, this code is version {MASK_VERSION}. Re-mask.")
    if info.get("masked_sha256") != sha256_file(path):
        raise SystemExit(f"Refusing: {path.name} does not match the sha256 in {side.name} "
                         "(the file changed after masking). Re-mask on your own machine.")
    return info


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m src.mask <raw_posts.csv> <masked_out.csv>")
    result = mask_threads_csv(sys.argv[1], sys.argv[2])
    print(f"masked {result['n_rows']} rows -> {sys.argv[2]}")
    print("replacements:", json.dumps(result["counts"]))
    print("sha256:", result["masked_sha256"])
