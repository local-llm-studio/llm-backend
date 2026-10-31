"""What to try in the next run, read from a finished run: its losses, how they moved, the amount
of data and the quick test. Each tip is {"code", "params"}; the frontend explains the code.

The limits are rules of thumb for small LoRA runs, not measured truths.
"""

from typing import Any

from .training_risks import MEMORIZED_LOSS

EVAL_ROSE = 1.1  # the last validation loss this much above the lowest: it got worse after that step
GAP = 0.8  # validation loss this far above training loss: learned the training rows, not the task
HIGH_EVAL, HIGH_TRAIN = 2.0, 1.5  # both still this high: it has hardly learned yet
FEW_TRAIN = 100  # training conversations


def advice(run: dict[str, Any], evals: dict[int, float]) -> list[dict[str, Any]]:
    """`evals`: validation loss per step, from the run's history."""
    if run.get("status") != "finished":
        return []
    tips: list[dict[str, Any]] = []
    metrics = run.get("metrics") or {}
    train_loss, eval_loss = metrics.get("train_loss"), metrics.get("eval_loss")
    memorized = isinstance(train_loss, (int, float)) and train_loss < MEMORIZED_LOSS
    if memorized:
        tips.append({"code": "memorized", "params": {"loss": round(train_loss, 4)}})
    if len(evals) >= 2:
        best_step = min(evals, key=lambda s: evals[s])
        last_step = max(evals)
        if best_step < last_step and evals[last_step] > evals[best_step] * EVAL_ROSE:
            params = {"step": best_step, "best": round(evals[best_step], 3), "last": round(evals[last_step], 3)}
            tips.append({"code": "eval_rose", "params": params})
    numbers = isinstance(train_loss, (int, float)) and isinstance(eval_loss, (int, float))
    if numbers and not memorized and eval_loss - train_loss > GAP:
        tips.append({"code": "gap", "params": {"train": round(train_loss, 3), "eval": round(eval_loss, 3)}})
    if numbers and eval_loss > HIGH_EVAL and train_loss > HIGH_TRAIN:
        tips.append({"code": "underfit", "params": {"train": round(train_loss, 3), "eval": round(eval_loss, 3)}})
    train = (run.get("data") or {}).get("train")
    if isinstance(train, int) and train < FEW_TRAIN:
        tips.append({"code": "few_data", "params": {"train": train, "min": FEW_TRAIN}})
    quick = run.get("quick_test")
    if quick and quick.get("total"):
        total = quick["total"]
        if (quick.get("lao") or 0) * 2 < total:
            tips.append({"code": "not_lao", "params": {"lao": quick.get("lao") or 0, "total": total}})
        if quick.get("repeating"):
            tips.append({"code": "repeating", "params": {"count": quick["repeating"]}})
        if (quick.get("good") or 0) * 2 < total:
            tips.append({"code": "weak", "params": {"good": quick.get("good") or 0, "total": total}})
        if not tips:
            tips.append({"code": "looks_good", "params": {}})
    elif run.get("exported") and not tips:
        tips.append({"code": "quick_test", "params": {}})
    return tips
