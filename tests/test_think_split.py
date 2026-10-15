from app.services.think_split import ThinkSplitter


def run(*chunks, answer_started=False):
    s = ThinkSplitter(answer_started=answer_started)
    out = [p for c in chunks for p in s.feed(c)] + s.finish()
    joined = {"reasoning": "", "text": ""}
    for kind, piece in out:
        joined[kind] += piece
    return joined


def test_a_block_at_the_start_is_thinking():
    assert run("<think>plan</think>\n\nAnswer") == {"reasoning": "plan", "text": "Answer"}


def test_tags_split_across_pieces():
    assert run("  <th", "ink>pl", "an</thi", "nk>", "Ans", "wer") == {"reasoning": "plan", "text": "Answer"}
    assert run("<THINK>a</Think>b") == {"reasoning": "a", "text": "b"}


def test_no_block_or_one_later_in_the_answer_stays_answer_text():
    assert run("Hello") == {"reasoning": "", "text": "Hello"}
    assert run("Use ", "<think> in XML") == {"reasoning": "", "text": "Use <think> in XML"}
    assert run("<") == {"reasoning": "", "text": "<"}  # a lone "<" at the end is still the answer


def test_an_unclosed_block_stays_thinking_and_pieces_stream_early():
    s = ThinkSplitter()
    assert s.feed("<think>step one ") == [("reasoning", "step one ")]
    assert s.feed("two </th") == [("reasoning", "two ")]  # the possible tag is held back
    assert s.finish() == [("reasoning", "</th")]


def test_continuing_an_answer_never_starts_a_block():
    assert run("<think>x</think>y", answer_started=True) == {"reasoning": "", "text": "<think>x</think>y"}
