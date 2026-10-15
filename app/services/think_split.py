"""Separate a <think>…</think> block that a model writes into the answer text itself.

Some models (or chat templates) do not use the provider's reasoning field and put their thinking
at the start of the answer between <think> tags. Pieces arrive in any size, so a tag can be split
across pieces. Only a block at the very start of the answer counts: a "<think>" later in the
answer (in code, say) stays answer text.
"""

OPEN, CLOSE = "<think>", "</think>"


class ThinkSplitter:
    def __init__(self, answer_started: bool = False) -> None:
        # answer_started: the answer already has text (Continue), so no block can start it
        self._state = "answer" if answer_started else "start"  # start | inside | answer
        self._buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Pieces of ("reasoning" | "text", str), in order. Empty pieces are left out."""
        out: list[tuple[str, str]] = []
        self._buf += text
        while True:
            if self._state == "answer":
                if self._buf:
                    out.append(("text", self._buf))
                self._buf = ""
                return out
            if self._state == "start":
                lead = self._buf.lstrip()
                if lead.lower().startswith(OPEN):
                    self._buf = lead[len(OPEN) :]
                    self._state = "inside"
                    continue
                if OPEN.startswith(lead.lower()):  # "", "<", "<thi": wait for more
                    return out
                self._state = "answer"
                continue
            # inside: everything up to </think> is reasoning
            end = self._buf.lower().find(CLOSE)
            if end >= 0:
                if end:
                    out.append(("reasoning", self._buf[:end]))
                self._buf = self._buf[end + len(CLOSE) :].lstrip("\r\n")
                self._state = "answer"
                continue
            # keep a tail that could be the start of </think>
            longest = min(len(CLOSE) - 1, len(self._buf))
            keep = next((n for n in range(longest, 0, -1) if CLOSE.startswith(self._buf[-n:].lower())), 0)
            ready = self._buf[: len(self._buf) - keep]
            if ready:
                out.append(("reasoning", ready))
            self._buf = self._buf[len(self._buf) - keep :]
            return out

    def finish(self) -> list[tuple[str, str]]:
        """What is left when the reply ends (an unclosed block stays reasoning)."""
        rest, self._buf = self._buf, ""
        if not rest:
            return []
        return [("reasoning" if self._state == "inside" else "text", rest)]
