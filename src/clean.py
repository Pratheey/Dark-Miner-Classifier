"""Text cleaning steps, each switchable on its own (Phase 2).

Two kinds of steps:
  * TEXT steps rewrite the raw string before it reaches either vectorizer
    (Unicode normalization, emoji, contact-detail tags, de-obfuscation).
  * WORD steps change only the word-n-gram vectorizer (stop words, stemming,
    lemmatization, keeping capitals). The character n-grams are left alone,
    because stemming a string and then cutting it into 3-5 letter chunks
    would just throw information away.

None of these steps learn anything from the data (no vocabulary, no counts),
so applying them before the CV split cannot leak test information.
"""
import re
import unicodedata

import emoji
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer

# ---------------------------------------------------------------------------
# Placeholder tokens. Plain letters only: TF-IDF's tokenizer would turn "<URL>"
# into "url", which would collide with the real word "url" in posts.
URL_TOK, ONION_TOK, TG_TOK, EMAIL_TOK, PHONE_TOK = (
    " tokurl ", " tokonion ", " toktg ", " tokemail ", " tokphone ")

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_TG_LINK = re.compile(r"(?:https?://)?(?:t\.me|telegram\.me)/\S+", re.I)
_ONION = re.compile(r"(?:https?://)?[\w.-]*\.onion\S*", re.I)
_URL = re.compile(r"https?://\S+|www\.\S+|\b[\w-]+\.(?:com|net|org|io|ru|me|cc|to|co|biz|info)\b\S*",
                  re.I)
_HANDLE = re.compile(r"(?<![\w.])@[A-Za-z0-9_]{3,}")
# Phones are matched conservatively (a leading "+" or a "(123)" area code) so
# that card numbers, prices and quantities are NOT swallowed: those digits may
# be real signal for carding threads.
_PHONE = re.compile(r"(?<![\w+])\+\d[\d\s().-]{7,}\d|\(\d{3}\)\s*\d{3}[\s.-]?\d{4}")

# Letters split by one repeated symbol: C*L*O*N*E, w.e.e.d, T-E-L-E
_OBFUSCATED = re.compile(r"\b[A-Za-z](?:[*._\-][A-Za-z]){2,}\b")


def nfkc(text):
    """Unicode NFKC: fancy look-alike letters (bold/italic math letters,
    full-width characters, ligatures) become their plain versions."""
    return unicodedata.normalize("NFKC", text)


def emoji_strip(text):
    return emoji.replace_emoji(text, replace=" ")


def emoji_text(text):
    """Turn each emoji into its name as words: a fire emoji becomes ' fire '."""
    # Only the emoji's own name gets underscores turned into spaces, so a
    # handle like @seller_99 elsewhere in the text is left intact.
    return emoji.replace_emoji(
        text, replace=lambda chars, data: " " + data["en"].strip(":").replace("_", " ") + " ")


def contact_tags(text):
    """Replace contact details with placeholder tokens. Order matters: emails
    contain '@', and Telegram/onion links look like URLs, so the more specific
    patterns go first."""
    text = _EMAIL.sub(EMAIL_TOK, text)
    text = _TG_LINK.sub(TG_TOK, text)
    text = _ONION.sub(ONION_TOK, text)
    text = _URL.sub(URL_TOK, text)
    text = _HANDLE.sub(TG_TOK, text)  # @handles in this data are mostly Telegram
    text = _PHONE.sub(PHONE_TOK, text)
    return text


def deobfuscate(text):
    """C*L*O*N*E -> CLONE. Only fires on 3+ single letters joined by * . _ or -."""
    return _OBFUSCATED.sub(lambda m: re.sub(r"[*._\-]", "", m.group()), text)


TEXT_STEPS = {
    "nfkc": nfkc,
    "emoji_strip": emoji_strip,
    "emoji_text": emoji_text,
    "tags": contact_tags,
    "deobf": deobfuscate,
}
# Fixed order when several steps are combined: normalize first so the later
# regexes see plain characters; tag contacts before de-obfuscating so that
# dotted domains aren't glued together.
TEXT_STEP_ORDER = ["nfkc", "emoji_strip", "emoji_text", "tags", "deobf"]

WORD_STEPS = {"keep_case", "stopwords", "stem", "lemma"}
ALL_STEPS = set(TEXT_STEPS) | WORD_STEPS

# Light cleaning for transformers later (Phase 4): they cope with raw text,
# so we only normalize Unicode and hide contact details.
LIGHT_CLEAN = ["nfkc", "tags"]


def apply_text_steps(text, steps):
    for name in TEXT_STEP_ORDER:
        if name in steps:
            text = TEXT_STEPS[name](text)
    return text


# ---------------------------------------------------------------------------
# Word-vectorizer options. Tokenizers are classes (not lambdas) so that a
# fitted pipeline can be pickled later by predict.py.
_TOKEN = re.compile(r"(?u)\b\w\w+\b")  # sklearn's default token pattern


class StemTokenizer:
    def __init__(self):
        self.stemmer = SnowballStemmer("english")

    def __call__(self, text):
        return [self.stemmer.stem(t) for t in _TOKEN.findall(text)]


class LemmaTokenizer:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()

    def __call__(self, text):
        return [self.lemmatizer.lemmatize(t) for t in _TOKEN.findall(text)]


def word_vectorizer_kwargs(steps):
    """Extra TfidfVectorizer arguments for the word block."""
    kwargs = {}
    if "keep_case" in steps:
        kwargs["lowercase"] = False
    if "stopwords" in steps:
        kwargs["stop_words"] = stopwords.words("english")
    if "stem" in steps and "lemma" in steps:
        raise ValueError("choose stem or lemma, not both")
    if "stem" in steps:
        kwargs["tokenizer"] = StemTokenizer()
        kwargs["token_pattern"] = None
    if "lemma" in steps:
        kwargs["tokenizer"] = LemmaTokenizer()
        kwargs["token_pattern"] = None
    return kwargs


def parse_steps(spec):
    """'nfkc,tags' -> ['nfkc', 'tags']; '' or 'none' -> []."""
    if not spec or spec == "none":
        return []
    steps = [s.strip() for s in spec.split(",")]
    unknown = set(steps) - ALL_STEPS
    if unknown:
        raise ValueError(f"unknown cleaning steps: {sorted(unknown)}")
    return steps
