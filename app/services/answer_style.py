"""How answers are laid out (Settings > General > Answer style; "rich" by default).

Like other AI chats, the model gets short layout rules and picks the form that fits each
question itself: a table to compare, steps as a numbered list, headings for long answers, and
plain short sentences for small talk. "plain" adds nothing.
"""

STYLES = {"rich", "plain"}

RICH = (
    "Layout of your answers (use Markdown; write in the user's language):\n"
    "- Start with the direct answer in one or two sentences, with the key point in **bold**.\n"
    "- Comparing two or more things (products, options, plans, prices, specs): use a Markdown table "
    "with one row per property, then say what the differences mean in practice.\n"
    "- Steps or instructions: a numbered list. Several points or options: a bullet list.\n"
    "- A longer answer: short ### headings for its parts, and end with a short summary or "
    "recommendation that fits the user's situation.\n"
    "- Code in fenced code blocks with the language; formulas in $...$.\n"
    "- Greetings, small talk and simple questions: answer in a few plain sentences, without "
    "headings or tables. Never add structure that does not help."
)


def with_style(history: list[dict], style: str) -> list[dict]:
    """Add the layout rules to the single system message (or make one)."""
    if style != "rich":
        return history
    if history and history[0]["role"] == "system":
        return [{"role": "system", "content": f"{history[0]['content']}\n\n{RICH}"}, *history[1:]]
    return [{"role": "system", "content": RICH}, *history]
