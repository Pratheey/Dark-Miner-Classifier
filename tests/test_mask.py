"""Tests for src/mask.py on made-up strings only (no lab data).
    .venv/bin/python -m tests.test_mask
"""
import json
import tempfile
from pathlib import Path

from src.mask import mask_text, mask_threads_csv, sidecar_path, verify_masked

# (input, expected output). All strings are invented for the test.
POSITIVES = [
    # emails
    ("mail me at john.doe+shop@example.com now", "mail me at [EMAIL] now"),
    ("contact: Seller_99@mail.example.co.uk.", "contact: [EMAIL]."),
    # URLs
    ("see https://example.com/page?id=3 for more", "see [URL] for more"),
    ("old mirror http://test.example.org.", "old mirror [URL]."),
    ("files at ftp://files.example.net/pub", "files at [URL]"),
    ("go to www.example-shop.com/item", "go to [URL]"),
    ("(link: www.example.com)", "(link: [URL])"),
    ("mirror abcdefghij234567.onion/market", "mirror [URL]"),
    ("join t.me/example_channel today", "join [URL] today"),
    ("join telegram.me/examplechat", "join [URL]"),
    ("visit example.com/path and shop.example.ru", "visit [URL] and [URL]"),
    ("panel at login.example.cc:8080/admin", "panel at [URL]"),
    ("Example.COM is down", "[URL] is down"),
    # Telegram handles
    ("PM @example_seller on tg", "PM [TG] on tg"),
    ("handles: @abcde, @Shop_Bot_2024.", "handles: [TG], [TG]."),
    # phone numbers
    ("call +1 555 123 4567 after 6", "call [PHONE] after 6"),
    ("call +44 20 7946 0958.", "call [PHONE]."),
    ("whatsapp +7(912)345-67-89", "whatsapp [PHONE]"),
    ("phone (555) 123-4567 ok", "phone [PHONE] ok"),
    ("phone 555-123-4567", "phone [PHONE]"),
    ("phone 555.123.4567, thanks", "phone [PHONE], thanks"),
    ("number 5551234567 here", "number [PHONE] here"),
    ("intl +491711234567", "intl [PHONE]"),
    ("tel:+15551234567", "tel:[PHONE]"),
    # card numbers (standard public test numbers, Luhn-valid)
    ("cc 4111 1111 1111 1111 exp 12/27", "cc [CARD] exp 12/27"),
    ("4111111111111111|12|27|123|John", "[CARD]|12|27|123|John"),
    ("mc 5555-5555-5555-4444.", "mc [CARD]."),
    ("amex 378282246310005 ok", "amex [CARD] ok"),
    ("disc:6011111111111117", "disc:[CARD]"),
    # mixed
    ("email a.b@example.com or @tg_seller or +1 555 123 4567 or example.net",
     "email [EMAIL] or [TG] or [PHONE] or [URL]"),
]

NEGATIVES = [
    "price $150 or 200 USD",
    "price $1,500.00 per pack",
    "since 2024, and in 2019 2020 2021",
    "rate is 3.5 and 0.75 percent",
    "update to v2.0 or version 1.2.3 now",
    "python 3.12.1 and node 18.17.0",
    "the user@ field is empty",
    "write to user @ the desk",
    "short @abc and @ab_c handle",
    "order 12345 shipped, code 4821",
    "pin 1234 5678",
    "date 2024-01-15 and 15.01.2024",
    "local ip 192.168.100.100",
    "e.g. this, i.e. that, etc.",
    "file setup.exe and script.sh and app.js",
    "end of sentence.Next one",
    "scores 10.5 20.5 30.5 40.5",
    "50% off, 3x faster, 100k users",
    "id 1234567890123456 not a card (fails Luhn)",
    "ref 4111111111111112 off by one digit",
    "",
]


def test_positives():
    for raw, want in POSITIVES:
        got = mask_text(raw)
        assert got == want, f"\n  in:   {raw!r}\n  want: {want!r}\n  got:  {got!r}"


def test_negatives():
    for raw in NEGATIVES:
        got = mask_text(raw)
        assert got == raw, f"\n  should be unchanged: {raw!r}\n  got: {got!r}"


def test_idempotent_and_non_strings():
    for raw, _ in POSITIVES:
        once = mask_text(raw)
        assert mask_text(once) == once, f"masking twice changed {once!r}"
    assert mask_text(None) is None
    assert mask_text(float("nan")) != mask_text(float("nan"))  # NaN passes through untouched


def test_counts():
    counts = {}
    mask_text("a@example.com b@example.com https://x.example.org @someone +1 555 123 4567", counts)
    assert counts == {"email": 2, "url": 1, "tg": 1, "card": 0, "phone": 1}, counts


def test_csv_and_sidecar():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        raw = d / "posts.csv"
        raw.write_text(
            "topic_id,post_id,title_topic,content_post,label,dateinserted_post\n"
            "1,10,Shop at example.com,mail x.y@example.com,1,2024-01-01 10:00:00-08\n"
            "1,11,Shop at example.com,,1,2024-01-02 10:00:00-08\n"
            "2,20,Cake recipe,call +1 555 123 4567 or @baker_bob,0,2024-01-03 10:00:00-08\n")
        out = d / "posts.masked.csv"
        info = mask_threads_csv(raw, out)
        assert info["counts"] == {"email": 1, "url": 2, "tg": 1, "card": 0, "phone": 1}, info["counts"]
        assert info["n_rows"] == 3
        text = out.read_text()
        for leaked in ("example.com", "x.y@", "555", "baker_bob"):
            assert leaked not in text, leaked
        assert "2024-01-01 10:00:00-08" in text  # other columns unchanged
        assert json.loads(sidecar_path(out).read_text())["masked_sha256"] == info["masked_sha256"]
        assert verify_masked(out)["n_rows"] == 3
        # the loader used by the scripts reads the masked file like the raw one
        from src.load import load_threads
        threads = load_threads(out)
        assert list(threads.title) == ["Shop at [URL]", "Cake recipe"]
        assert threads.posts[0] == ["mail [EMAIL]", ""]
        # tampering, a raw file, or a missing sidecar are all refused
        out.write_text(text + "3,30,new,unmasked,0,2024-01-04 10:00:00-08\n")
        for bad in (out, raw, d / "nope.csv"):
            try:
                verify_masked(bad)
            except SystemExit:
                pass
            else:
                raise AssertionError(f"verify_masked accepted {bad.name}")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"test_mask: all {len(tests)} tests passed "
          f"({len(POSITIVES)} positive and {len(NEGATIVES)} negative strings)")
