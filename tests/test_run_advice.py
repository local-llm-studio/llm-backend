from app.services.run_advice import advice


def run(**kw):
    base = {"status": "finished", "metrics": {}, "data": {"train": 400}, "quick_test": None, "exported": True}
    return base | kw


def codes(r, evals=None):
    return [t["code"] for t in advice(r, evals or {})]


def test_a_run_that_learned_its_data_by_heart_and_got_worse_after_a_step():
    r = run(metrics={"train_loss": 0.01, "eval_loss": 2.4})
    tips = advice(r, {10: 1.2, 20: 0.9, 30: 1.5})
    assert [t["code"] for t in tips] == ["memorized", "eval_rose"]
    assert tips[1]["params"] == {"step": 20, "best": 0.9, "last": 1.5}


def test_a_gap_between_losses_too_little_data_and_a_run_that_hardly_learned():
    assert codes(run(metrics={"train_loss": 0.5, "eval_loss": 1.6})) == ["gap"]
    assert codes(run(metrics={"train_loss": 2.1, "eval_loss": 2.5}, data={"train": 40})) == ["underfit", "few_data"]


def test_the_quick_test_says_what_the_losses_cannot():
    weak = {"total": 6, "good": 2, "lao": 1, "repeating": 1}
    assert codes(run(quick_test=weak)) == ["not_lao", "repeating", "weak"]
    assert codes(run(quick_test={"total": 6, "good": 6, "lao": 6, "repeating": 0})) == ["looks_good"]
    assert codes(run()) == ["quick_test"]  # nothing wrong in the numbers: test it next


def test_no_advice_for_a_run_that_did_not_finish():
    assert codes(run(status="stopped", metrics={"train_loss": 0.01})) == []
