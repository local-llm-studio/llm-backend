"""Split text into overlapping chunks by characters, preferring paragraph, line and sentence
boundaries. Character-based, so it works for Lao and Thai, which have no spaces between words."""

import re

SIZE = 1000
OVERLAP = 150
# Places to cut, best first: blank line, line break, end of a sentence, any space (Thai and Lao
# put a space between sentences, not between words).
BREAKS = (re.compile(r"\n\s*\n"), re.compile(r"\n"), re.compile(r"[.!?。]\s"), re.compile(r"\s"))


def split(text: str, size: int = SIZE, overlap: int = OVERLAP) -> list[str]:
    text = re.sub(r"[ \t]+\n", "\n", text.replace("\r\n", "\n")).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Cut at the last good boundary in the second half of the window.
            window = text[start + size // 2 : end]
            for pattern in BREAKS:
                hits = list(pattern.finditer(window))
                if hits:
                    end = start + size // 2 + hits[-1].end()
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
