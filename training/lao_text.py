"""One written form for Lao spellings that look the same (Phase 17 item 138).

The same word is often typed in two ways that a reader does not tell apart but a model sees as
different text: the older two-letter forms ຫລ / ຫນ / ຫມ against the single letters ຫຼ / ໜ / ໝ, and
the vowel ຳ typed as ໍ + າ. ຫ is never a final consonant in Lao, so ຫ followed by ລ, ນ or ມ is always
one of these. Zero-width spaces (used by some editors as word breaks) are removed. Pure Python: the
training scripts and the app both use it.
"""

import unicodedata

REPLACE = (
    ("ຫລ", "ຫຼ"),  # ຫລ -> ຫຼ
    ("ຫນ", "ໜ"),  # ຫນ -> ໜ
    ("ຫມ", "ໝ"),  # ຫມ -> ໝ
    ("ໍາ", "ຳ"),  # ໍ + າ -> ຳ
)
INVISIBLE = ("​", "‌", "﻿")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for ch in INVISIBLE:
        text = text.replace(ch, "")
    for old, new in REPLACE:
        text = text.replace(old, new)
    return text


def changes(text: str) -> int:
    """How many spots normalize() changes (for the dataset card)."""
    text = unicodedata.normalize("NFC", text)
    return sum(text.count(ch) for ch in INVISIBLE) + sum(text.count(old) for old, _ in REPLACE)
