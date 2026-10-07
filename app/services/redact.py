"""Best-effort hiding of emails, phone numbers and 13-digit Thai ID numbers.

Not guaranteed: unusual formats will be missed and some numbers may be hidden by mistake.
The UI says so and asks the user to check the file before sending it.
"""

import re

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Thai ID: 13 digits, optionally grouped 1-2345-67890-12-3 (spaces or dashes)
THAI_ID = re.compile(r"(?<!\d)\d[ -]?\d{4}[ -]?\d{5}[ -]?\d{2}[ -]?\d(?!\d)")
# Phones: Thai (0X..., +66), Lao (020..., 030..., +856), or any +country number of 8-15 digits.
PHONE = re.compile(
    r"(?<![\w+])(?:"
    r"\+?856[ -]?(?:20|30)[ -]?\d{2,4}[ -]?\d{3,4}[ -]?\d{0,4}"
    r"|\+?66[ -]?\d{1,2}[ -]?\d{3}[ -]?\d{3,4}"
    r"|0(?:20|30)[ -]?\d{2,4}[ -]?\d{3,4}[ -]?\d{0,4}"
    r"|0\d{1,2}[ -]?\d{3}[ -]?\d{3,4}"
    r"|\+\d{1,3}[ -]?\d{2,4}[ -]?\d{3,4}[ -]?\d{2,4}"
    r")(?!\d)"
)

EMAIL_MARK = "[email hidden]"
ID_MARK = "[ID hidden]"
PHONE_MARK = "[phone hidden]"


def redact(text: str) -> str:
    text = EMAIL.sub(EMAIL_MARK, text)
    text = THAI_ID.sub(ID_MARK, text)  # before phones, so a 13-digit ID is not taken for a phone
    return PHONE.sub(PHONE_MARK, text)
