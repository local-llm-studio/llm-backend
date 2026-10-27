"""A reply stuck in a loop: the same piece of text again and again at its end (a small or badly
trained model that never ends its turn). The stream stops there instead of filling the screen
and keeping the GPU busy."""

REPEATS = 4  # the same piece this many times in a row
MIN_PERIOD = 4  # characters: shorter pieces (e.g. "ha", "!!") are left alone
MAX_PERIOD = 400
MIN_SPAN = 200  # characters of repetition before it counts


def repeating_tail(text: str) -> int | None:
    """The length of the repeated piece when the text ends with it REPEATS times in a row (at
    least MIN_SPAN characters together), else None."""
    tail = text[-MAX_PERIOD * REPEATS :]
    n = len(tail)
    for period in range(MIN_PERIOD, MAX_PERIOD + 1):
        if period * REPEATS > n:
            break
        if period * REPEATS < MIN_SPAN:
            continue
        block = tail[n - period :]
        if not block.strip():
            continue  # blank lines or spaces
        if all(tail[n - (i + 1) * period : n - i * period] == block for i in range(1, REPEATS)):
            # the smallest piece the block is made of (a short piece repeated within it)
            return next(d for d in range(1, period + 1) if period % d == 0 and block == block[:d] * (period // d))
    return None


def trimmed(text: str, period: int) -> str:
    """The text with the repetition cut back to one copy of the piece."""
    while len(text) >= 2 * period and text[-period:] == text[-2 * period : -period]:
        text = text[:-period]
    return text
