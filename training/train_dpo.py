"""Preference training (DPO) with QLoRA: the model learns which of two answers is better.
The pairs come from the Review page: the user's corrected answer is "chosen", the model's original
answer is "rejected". It usually starts from a finished supervised run's adapter (same base model),
so it refines what that run learned.

  python -m training.train_dpo --config <AI folder>/training/<run>/config.json [--resume]

config.json: like train_sft's, plus "method": "dpo" and "beta" (how far the model may move away
from the reference; 0.1 is the common default), and a lower learning rate (5e-6 is common).
The data is <AI folder>/datasets/dpo.jsonl, one pair per line:
  {"prompt": [{"role": "user", "content": ...}],
   "chosen": [{"role": "assistant", "content": ...}],
   "rejected": [{"role": "assistant", "content": ...}]}

The reference model is the same LoRA model with its adapter switched off (TRL does this for a
LoRA model when no reference is given): the base model, not the supervised run. That keeps the
model close to the base; it is the usual setup on one GPU, where a second model does not fit.
Progress, STOP, checkpoints and result.json work as in train_sft.
"""

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .common import Watchdog, emit, fail, inside, load_ai, native_bf16, write_json
from .doctor import versions
from .train_sft import TARGET_MODULES, last_checkpoint, log_fields, mixed_precision


@dataclass
class DPOConfigFile:
    ai_folder: str
    run: str
    base_model: str
    method: str = "dpo"
    beta: float = 0.1
    max_seq_length: int = 1024
    load_in_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 16
    learning_rate: float = 5e-6
    epochs: float = 1.0
    max_steps: int = -1
    batch_size: int = 1
    grad_accum: int = 4
    warmup_steps: int = 3
    eval_steps: int = 25
    save_steps: int = 25
    save_total_limit: int = 2
    seed: int = 3407
    init_adapter: str | None = None
    from_run: str | None = None
    from_step: int | None = None  # init_adapter is this checkpoint of from_run
    target_modules: list[str] = field(default_factory=lambda: list(TARGET_MODULES))
    # written by the app for every run (used by train_sft or the export step)
    responses_only: dict[str, str] | None = None
    quant: str = "q4_k_m"
    general_mix: float = 0.0
    # the data files this run trains on (name -> sha256, rows), written by the app
    data_snapshot: dict[str, Any] | None = None

    @classmethod
    def load(cls, path: Path) -> "DPOConfigFile":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            fail("BAD_CONFIG", path=str(path))
        unknown = sorted(set(raw) - {f.name for f in fields(cls)})
        if unknown:
            fail("BAD_CONFIG", unknown=unknown)
        try:
            cfg = cls(**raw)
        except TypeError as e:
            fail("BAD_CONFIG", detail=str(e))
        cfg.check()
        return cfg

    def check(self) -> None:
        if self.method != "dpo":
            fail("BAD_CONFIG", field="method")
        if not self.run or not all(c.isalnum() or c in "-_" for c in self.run):
            fail("BAD_CONFIG", field="run")
        rules = [
            (0 < self.beta <= 1, "beta"),
            (128 <= self.max_seq_length <= 32768, "max_seq_length"),
            (0 < self.learning_rate < 1, "learning_rate"),
            (self.epochs > 0 or self.max_steps > 0, "epochs"),
            (self.save_steps >= 1 and self.eval_steps >= 1, "save_steps"),
        ]
        for ok, name in rules:
            if not ok:
                fail("BAD_CONFIG", field=name)
        if self.init_adapter is not None and not re.fullmatch(
            r"training/[A-Za-z0-9_-]+/(adapter|checkpoints/checkpoint-\d+)", self.init_adapter
        ):
            fail("BAD_CONFIG", field="init_adapter")


def check_pairs(path: Path) -> int:
    """Count the pairs and refuse a file in the wrong shape (before the GPU is touched)."""
    count = 0
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                fail("DPO_BAD_PAIR", line=n)
            ok = (
                isinstance(row, dict)
                and all(isinstance(row.get(k), list) and row[k] for k in ("prompt", "chosen", "rejected"))
                and row["chosen"] != row["rejected"]
            )
            if not ok:
                fail("DPO_BAD_PAIR", line=n)
            count += 1
    return count


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a CUDA GPU and the training libraries
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    cfg = DPOConfigFile.load(args.config)
    folder = Path(cfg.ai_folder)
    ai = load_ai(folder)
    pairs_path = inside(folder, "datasets/dpo.jsonl")
    val_path = inside(folder, "datasets/dpo_val.jsonl")
    if not pairs_path.is_file():
        fail("DATASET_MISSING", path=str(pairs_path))
    n_pairs = check_pairs(pairs_path)
    if n_pairs == 0:
        fail("DATASET_MISSING", path=str(pairs_path))
    run_dir = inside(folder, f"training/{cfg.run}")
    checkpoints, adapter_dir, stop = run_dir / "checkpoints", run_dir / "adapter", run_dir / "STOP"
    run_dir.mkdir(parents=True, exist_ok=True)
    stop.unlink(missing_ok=True)
    (run_dir / "STOP_AT_SAVE").unlink(missing_ok=True)
    resume_from = last_checkpoint(checkpoints) if args.resume else None
    if args.resume and resume_from is None:
        fail("NO_CHECKPOINT", run=cfg.run)
    init_adapter = inside(folder, cfg.init_adapter) if cfg.init_adapter else None

    # isort: off
    from unsloth import FastLanguageModel
    import torch
    from datasets import load_dataset
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer
    # isort: on

    if not torch.cuda.is_available():
        fail("NO_CUDA")
    bf16 = native_bf16(torch.cuda.get_device_capability(0))
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    emit("start", run=cfg.run, ai_id=ai["id"], base_model=cfg.base_model, method="dpo", pairs=n_pairs,
         gpu=torch.cuda.get_device_name(0), from_run=cfg.from_run)  # fmt: skip
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(init_adapter) if init_adapter else cfg.base_model,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=cfg.load_in_4bit,
            dtype=None,
        )
    except ValueError as e:
        # the 4-bit model does not fit the card: transformers would put parts on the CPU
        if "cpu_offload" in str(e) or "dispatched on the CPU" in str(e):
            vram = torch.cuda.get_device_properties(0).total_memory
            fail("MODEL_TOO_BIG_FOR_GPU", base_model=cfg.base_model, vram_bytes=vram)
        raise
    fp16, bf16, precision = mixed_precision(str(getattr(model, "dtype", "")), bf16)
    if init_adapter is None:
        model = FastLanguageModel.get_peft_model(
            model, r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, target_modules=cfg.target_modules,
            bias="none", use_gradient_checkpointing="unsloth", random_state=cfg.seed,
        )  # fmt: skip
    else:
        FastLanguageModel.for_training(model)

    files = {"train": str(pairs_path)}
    if val_path.is_file() and val_path.stat().st_size:
        files["validation"] = str(val_path)
    data = load_dataset("json", data_files=files)
    has_val = "validation" in data

    watch = Watchdog()

    class Progress(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):  # noqa: ANN001
            emit("log", **log_fields(state, logs, torch.cuda.max_memory_reserved(), time.time() - started))
            problem = watch.check(logs)
            if problem:  # stop as the app's Stop does: save, then end (on_step_end sees the file)
                stop.write_text(problem[0], encoding="utf-8")
                emit("auto_stop", reason=problem[0], value=problem[1], step=state.global_step)
                control.should_save = True
                control.should_training_stop = True

        def on_save(self, args, state, control, **kw):  # noqa: ANN001
            from .train_sft import best_checkpoint

            best = best_checkpoint(state.best_model_checkpoint, state.best_metric) if best_on else None
            emit("checkpoint", step=state.global_step, best=best)
            if (run_dir / "STOP_AT_SAVE").exists():  # "stop at the next checkpoint": just saved
                stop.write_text("at_save", encoding="utf-8")
                control.should_training_stop = True
                emit("stopping", step=state.global_step)

        def on_step_end(self, args, state, control, **kw):  # noqa: ANN001
            if stop.exists():
                control.should_save = True
                control.should_training_stop = True
                emit("stopping", step=state.global_step)

    best_on = has_val and cfg.save_steps == cfg.eval_steps
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # a LoRA model: the reference is the model with its adapter switched off
        processing_class=tokenizer,
        train_dataset=data["train"],
        eval_dataset=data["validation"] if has_val else None,
        args=DPOConfig(
            output_dir=str(checkpoints),
            beta=cfg.beta,
            max_length=cfg.max_seq_length,
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.grad_accum,
            warmup_steps=cfg.warmup_steps,
            num_train_epochs=cfg.epochs,
            max_steps=cfg.max_steps,
            learning_rate=cfg.learning_rate,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            fp16=fp16,
            bf16=bf16,
            logging_steps=1,
            logging_nan_inf_filter=False,  # a NaN loss is logged as it is: the watchdog sees it
            eval_strategy="steps" if has_val else "no",
            eval_steps=cfg.eval_steps,
            save_strategy="steps",
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            load_best_model_at_end=best_on,
            metric_for_best_model="eval_loss" if best_on else None,
            greater_is_better=False if best_on else None,
            seed=cfg.seed,
            report_to="none",
        ),
        callbacks=[Progress()],
    )
    try:
        stats = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    except torch.cuda.OutOfMemoryError:
        fail("OUT_OF_MEMORY", vram_peak_bytes=torch.cuda.max_memory_reserved(),
             hint="lower max_seq_length, keep batch_size 1, unload chat models")  # fmt: skip
    stopped = stop.exists()
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    metrics: dict[str, Any] = dict(stats.metrics)
    if has_val and not stopped:
        metrics.update(trainer.evaluate())
    from .train_sft import best_checkpoint

    best = best_checkpoint(trainer.state.best_model_checkpoint, trainer.state.best_metric) if best_on else None
    elapsed = time.time() - started
    result = {
        "ai_id": ai["id"],
        "run": cfg.run,
        "status": "stopped" if stopped else "finished",
        "method": "dpo",
        "config": asdict(cfg),
        "dataset_card": {"counts": {"train": n_pairs, "val": len(data["validation"]) if has_val else 0, "test": 0}},
        "gpu": torch.cuda.get_device_name(0),
        "precision": precision,
        "from_run": cfg.from_run,
        "measured": {
            "seconds": round(elapsed, 1),
            "vram_peak_bytes": torch.cuda.max_memory_reserved(),
            "steps": trainer.state.global_step,
        },
        "metrics": metrics,
        "versions": versions(),
        "adapter": str(adapter_dir.relative_to(folder)),
        "best": best,
    }
    write_json(run_dir / "result.json", result)
    emit("done", **{k: result[k] for k in ("run", "status", "measured", "metrics")})


if __name__ == "__main__":
    main()
