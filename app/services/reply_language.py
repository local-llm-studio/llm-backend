"""Answer in the language of the question (Phase 13).

Small models (gemma-4-e2b and the like) drift to English when the system prompt is long and in
English, even when the user writes Thai or Lao. The script of the newest user message is easy to
tell apart (Thai U+0E00-0E7F, Lao U+0E80-0EFF), so for those a short rule naming the language goes
last in the system message, where small models follow it best. Latin text gets no rule: the
model already answers it in its own language.
"""

THAI = range(0x0E00, 0x0E80)
LAO = range(0x0E80, 0x0F00)

RULE = "Always answer in {lang}, the language the user wrote in, even if earlier answers were in another language."


def detect(text: str) -> str | None:
    """Return "th" or "lo" when that script makes up a good part of the letters, else None."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return None
    thai = sum(1 for c in letters if ord(c) in THAI)
    lao = sum(1 for c in letters if ord(c) in LAO)
    best, count = ("lo", lao) if lao > thai else ("th", thai)
    return best if count / len(letters) >= 0.3 else None


def with_language(history: list[dict], question: str) -> list[dict]:
    """Add the rule for a Thai or Lao question to the single system message (or make one)."""
    lang = {"th": "Thai", "lo": "Lao"}.get(detect(question) or "")
    if not lang:
        return history
    rule = RULE.format(lang=lang)
    if history and history[0]["role"] == "system":
        return [{"role": "system", "content": f"{history[0]['content']}\n\n{rule}"}, *history[1:]]
    return [{"role": "system", "content": rule}, *history]
