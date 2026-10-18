"""Think first only when the question needs it (Phase 14, asked 2026-10-19).

A chat's Think setting is "off", "on" (no `think` param: the model's own way) or "auto". In "auto"
the app decides for each question, before the reply, with a quick rule on the question itself (no
extra model call, so nothing is slower): greetings and small talk are answered at once; arithmetic,
planning, comparing, code, "why" questions and long questions get thinking. A turn that starts from
voice thinks only on the clearest signs, since a spoken reply should come quickly.
"""

import re

LONG_QUESTION = 280  # characters: a long question usually asks for more than a quick reply

# words that ask for reasoning, in English, Thai and Lao
_REASONING = re.compile(
    r"\b(calculat\w*|comput\w*|solve|prove|derive|estimate|why|explain|compare|analy[sz]\w*|plan|"
    r"step[- ]by[- ]step|pros and cons|which is better|debug|refactor|algorithm|optimi[sz]\w*|"
    r"budget|schedule|strategy)\b"
    r"|คำนวณ|คิดเลข|วิเคราะห์|เปรียบเทียบ|วางแผน|ทำไม|อธิบาย|ขั้นตอน|ข้อดีข้อเสีย|อันไหนดีกว่า|"
    r"แก้บั๊ก|แก้โค้ด|เขียนโค้ด|สูตร|งบประมาณ|พิสูจน์|"
    r"ຄິດໄລ່|ວິເຄາະ|ປຽບທຽບ|ວາງແຜນ|ເປັນຫຍັງ|ອະທິບາຍ|ຂັ້ນຕອນ|ຂໍ້ດີຂໍ້ເສຍ|ອັນໃດດີກວ່າ|ຂຽນໂຄດ|ແກ້ໂຄດ|ສູດ|ງົບປະມານ",
    re.IGNORECASE,
)
_STRONG = re.compile(
    r"\d+(?:[.,]\d+)?\s*[-+*/×÷^%xX]\s*\d|```|\bdef |\bfunction\b|\bclass |=>|\bSELECT\b",
    re.IGNORECASE,
)


def needs_thinking(question: str, voice: bool = False) -> bool:
    """Whether this question should get thinking first (used when the chat's Think is "auto")."""
    text = question.strip()
    if not text:
        return False
    if _STRONG.search(text):  # arithmetic, code
        return True
    if voice:
        return False  # a spoken turn answers quickly unless it is clearly arithmetic or code
    return len(text) >= LONG_QUESTION or bool(_REASONING.search(text))


def resolve(mode: str | None, question: str, voice: bool = False) -> str | None:
    """The `think` param for the provider: "off", or None (think the model's own way)."""
    if mode == "off":
        return "off"
    if mode == "auto":
        return None if needs_thinking(question, voice) else "off"
    return None
