"""Risks before training (PHASE9 item 56). The thresholds are heuristics; these tests pin the
rules, not a claim that the numbers are right for every dataset."""

from app.services import training_risks as tr


def codes(result):
    return {r["code"]: r["level"] for r in result["risks"]}


def assess(records, **kw):
    args = {"max_steps": -1, "epochs": 1.0, "base_model": "unsloth/gemma-3-1b-it", "min_records": 50, "max_passes": 10}
    return tr.assess(records, **{**args, **kw})


def test_the_run_that_memorized_two_conversations_is_high_risk():
    # pm-ee407478 run-006: 2 conversations, 1,200 steps of 4 examples, a Thinking base, from run-005
    result = assess(
        2, max_steps=1200, base_model="GnLOLot/MiniCPM5-1B-Claude-Opus-Fable5-Thinking", from_run_loss=0.002
    )
    assert (result["train"], result["val"], result["test"]) == (2, 0, 0)
    assert result["passes"] == 2400.0
    assert codes(result) == {
        "FEW_RECORDS": "high",
        "MANY_PASSES": "high",
        "NO_VALIDATION": "warn",
        "THINKING_BASE": "warn",
        "FROM_MEMORIZED": "high",
    }


def test_enough_data_for_one_epoch_has_no_risk():
    result = assess(200)
    assert (result["train"], result["val"], result["test"]) == (160, 20, 20)
    assert result["steps"] == 40 and result["passes"] == 1.0
    assert result["risks"] == []


def test_passes_warn_then_high():
    assert codes(assess(200, epochs=5))["MANY_PASSES"] == "warn"
    assert codes(assess(200, epochs=12))["MANY_PASSES"] == "high"


def test_markers_match_the_app_list():
    from app.services.training_catalog import TEMPLATES
    from training.common import RESPONSE_MARKERS, detect_response_markers

    assert RESPONSE_MARKERS == TEMPLATES
    assert detect_response_markers("<s><|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\na")[0] == "chatml"
    assert detect_response_markers("plain text") is None
