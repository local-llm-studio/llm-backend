"""Numbers as Lao words, for the Lao voice (MMS-TTS has no digits in its vocabulary and skips them).

Place values: ສິບ 10, ຮ້ອຍ 100, ພັນ 1,000, ໝື່ນ 10,000, ແສນ 100,000, ລ້ານ 1,000,000; 20 is ຊາວ and a
final 1 after a higher place is ເອັດ (21 ຊາວເອັດ). Decimals: ຈຸດ, then each digit.
An AI draft: a person who reads Lao must check these readings before they are relied on.
"""

import re

DIGITS = ["ສູນ", "ໜຶ່ງ", "ສອງ", "ສາມ", "ສີ່", "ຫ້າ", "ຫົກ", "ເຈັດ", "ແປດ", "ເກົ້າ"]
PLACES = [(100_000, "ແສນ"), (10_000, "ໝື່ນ"), (1_000, "ພັນ"), (100, "ຮ້ອຍ")]
MILLION = 1_000_000
MAX = 10**15  # longer digit runs are read digit by digit (phone numbers, IDs)

LAO_DIGITS = str.maketrans("໐໑໒໓໔໕໖໗໘໙", "0123456789")
# a number: digits with optional thousands commas, then an optional decimal part
NUMBER = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])|(?<![\d.])\d+(?:\.\d+)?(?!\d)")


def _below_million(n: int) -> str:
    out = []
    for value, word in PLACES:
        d = n // value % 10
        if d:
            out.append(DIGITS[d] + word)
    tens, units = n // 10 % 10, n % 10
    if tens == 1:
        out.append("ສິບ")
    elif tens == 2:
        out.append("ຊາວ")
    elif tens:
        out.append(DIGITS[tens] + "ສິບ")
    if units:
        out.append("ເອັດ" if units == 1 and n >= 10 else DIGITS[units])
    return "".join(out)


def integer_words(n: int) -> str:
    if n == 0:
        return DIGITS[0]
    if n >= MAX:
        return " ".join(DIGITS[int(c)] for c in str(n))
    millions, rest = divmod(n, MILLION)
    head = integer_words(millions) + "ລ້ານ" if millions else ""
    return head + (_below_million(rest) if rest else "")


def number_words(text: str) -> str:
    """One number as written ("2,024", "3.5") in Lao words."""
    whole, _, frac = text.replace(",", "").partition(".")
    words = integer_words(int(whole))
    if frac:
        words += " ຈຸດ " + " ".join(DIGITS[int(c)] for c in frac)
    return words


def numbers_to_words(text: str) -> str:
    """Every number in the text (Lao or Arabic digits) as Lao words, with spaces around it."""
    text = text.translate(LAO_DIGITS)
    return NUMBER.sub(lambda m: f" {number_words(m.group())} ", text)
