"""Supervised fine-tuning with QLoRA, the common practice on one consumer GPU: Unsloth loads the
base model in 4-bit and adds LoRA adapters; TRL's SFTTrainer trains only the adapters on the
prepared conversations. Progress is printed as JSON lines; checkpoints allow resume; a STOP
file stops cleanly. Measured VRAM / time / speed and the exact library versions are recorded.

  python -m training.train_sft --config <AI folder>/training/<run>/config.json [--resume]

config.json (written by hand or by the app later; see docs/TRAINING_EXPERIMENT.md):
  {"ai_folder": "...", "run": "run-001", "base_model": "unsloth/Qwen2.5-0.5B-Instruct",
   "max_seq_length": 512, "load_in_4bit": true, "lora_r": 16, "lora_alpha": 16,
   "learning_rate": 2e-4, "epochs": 1, "max_steps": -1, "batch_size": 1, "grad_accum": 8,
   "warmup_steps": 5, "eval_steps": 25, "save_steps": 25, "seed": 3407,
   "responses_only": null | {"instruction_part": "...", "response_part": "..."},
   "init_adapter": null | "training/run-001/adapter", "from_run": null | "run-001"}

With init_adapter the run starts from that finished run's LoRA adapter (same base model) and
trains it further, instead of new adapters on the base model. The optimizer starts fresh.

Best checkpoint: with a validation split, the trainer keeps the checkpoint with the
lowest eval_loss and loads it at the end, so the saved adapter is the best one, not simply the
last (later steps can be worse when the model starts to learn its data by heart). result.json
records which step that was.

Run it only with chat models unloaded: training needs the GPU memory they hold.
"""

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .common import Watchdog, detect_response_markers, emit, fail, inside, load_ai, native_bf16, write_json
from .doctor import versions

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


MAX_SAMPLES = 5  # questions asked at each checkpoint
SAMPLE_TOKENS = 96  # the start of each answer: enough to see its language and whether it loops


def sample_answers(model: Any, tokenizer: Any, prompts: list[str], max_seq_length: int) -> list[dict[str, str]]:
    """The model's answer to each prompt as it is at this checkpoint (greedy, short), then back to
    training. A failure here never stops the training: the answer says what went wrong."""
    import torch
    from unsloth import FastLanguageModel

    out = []
    FastLanguageModel.for_inference(model)
    try:
        for prompt in prompts:
            try:
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt"
                ).to(model.device)
                with torch.no_grad():
                    new = model.generate(
                        input_ids=ids[:, -max_seq_length:], max_new_tokens=SAMPLE_TOKENS, do_sample=False
                    )
                answer = tokenizer.decode(new[0, ids.shape[1] :], skip_special_tokens=True).strip()
            except Exception as e:  # noqa: BLE001 - a sample is a look, not part of the run
                answer = f"[{type(e).__name__}: {str(e)[:120]}]"
            out.append({"prompt": prompt, "answer": answer})
    finally:
        FastLanguageModel.for_training(model)
    return out


@dataclass
class Config:
    ai_folder: str
    run: str
    base_model: str
    max_seq_length: int = 512
    load_in_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    learning_rate: float = 2e-4
    epochs: float = 1.0
    max_steps: int = -1  # > 0 overrides epochs (for a short first run)
    batch_size: int = 1
    grad_accum: int = 8
    warmup_steps: int = 5
    weight_decay: float = 0.01
    eval_steps: int = 25
    save_steps: int = 25
    save_total_limit: int = 2
    logging_steps: int = 1
    seed: int = 3407
    responses_only: dict[str, str] | None = None
    quant: str = "q4_k_m"  # read by the export step
    general_mix: float = 0.0  # share of general "replay" data mixed in by prepare
    # the data files this run trains on (name -> sha256, rows), written by the app
    data_snapshot: dict[str, Any] | None = None
    init_adapter: str | None = None  # "training/<run>/adapter" of a finished run of this AI
    from_run: str | None = None
    from_step: int | None = None  # init_adapter is this checkpoint of from_run
    # asked at every checkpoint (answers in training/<run>/samples.jsonl); empty: none (faster)
    sample_prompts: list[str] = field(default_factory=list)
    target_modules: list[str] = field(default_factory=lambda: list(TARGET_MODULES))
    # stop when the validation loss has not improved for this many evaluations in a row (0: off);
    # needs validation data, and keeps the best checkpoint as before
    early_stop_patience: int = 0

    @classmethod
    def load(cls, path: Path) -> "Config":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            fail("BAD_CONFIG", path=str(path))
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            fail("BAD_CONFIG", unknown=unknown)
        try:
            cfg = cls(**raw)
        except TypeError as e:
            fail("BAD_CONFIG", detail=str(e))
        cfg.check()
        return cfg

    def check(self) -> None:
        if not self.run or not all(c.isalnum() or c in "-_" for c in self.run):
            fail("BAD_CONFIG", field="run")
        rules = [
            (64 <= self.max_seq_length <= 32768, "max_seq_length"),
            (1 <= self.lora_r <= 256, "lora_r"),
            (0 < self.learning_rate < 1, "learning_rate"),
            (self.batch_size >= 1 and self.grad_accum >= 1, "batch_size"),
            (self.epochs > 0 or self.max_steps > 0, "epochs"),
            (self.save_steps >= 1 and self.eval_steps >= 1, "save_steps"),
            (0 <= self.early_stop_patience <= 20, "early_stop_patience"),
            (
                len(self.sample_prompts) <= MAX_SAMPLES
                and all(isinstance(p, str) and 0 < len(p) <= 500 for p in self.sample_prompts),
                "sample_prompts",
            ),
        ]
        for ok, name in rules:
            if not ok:
                fail("BAD_CONFIG", field=name)
        if self.responses_only is not None and set(self.responses_only) != {"instruction_part", "response_part"}:
            fail("BAD_CONFIG", field="responses_only")
        if self.init_adapter is not None and not re.fullmatch(
            r"training/[A-Za-z0-9_-]+/(adapter|checkpoints/checkpoint-\d+)", self.init_adapter
        ):
            fail("BAD_CONFIG", field="init_adapter")


def run_paths(cfg: Config) -> dict[str, Path]:
    folder = Path(cfg.ai_folder)
    run_dir = inside(folder, f"training/{cfg.run}")
    return {
        "folder": folder,
        "train": inside(folder, "datasets/train.jsonl"),
        "val": inside(folder, "datasets/val.jsonl"),
        "card": inside(folder, "datasets/card.json"),
        "run": run_dir,
        "checkpoints": run_dir / "checkpoints",
        "adapter": run_dir / "adapter",
        "stop": run_dir / "STOP",
        "result": run_dir / "result.json",
    }


def mixed_precision(model_dtype: str, native_bf16: bool) -> tuple[bool, bool, str]:
    """(fp16, bf16, name) for the trainer, matching how the model was loaded. Unsloth loads some
    models in float32 on a GPU without bf16 (Gemma 3: "float16 won't work"); asking the trainer
    for fp16 then fails, so float32 models train without mixed precision."""
    if "float32" in model_dtype:
        return False, False, "fp32"
    return (False, True, "bf16") if native_bf16 else (True, False, "fp16")


def log_fields(state: Any, logs: dict[str, Any] | None, vram_peak: int, elapsed: float) -> dict[str, Any]:
    """One progress line. The trainer's own logs already hold keys such as epoch / loss; they are
    merged into one dict (passing a key twice as a keyword is an error)."""
    fields = {"step": state.global_step, "max_steps": state.max_steps, "epoch": state.epoch}
    fields.update(logs or {})
    fields.update(vram_peak_bytes=vram_peak, elapsed=round(elapsed, 1))
    fields.pop("type", None)
    fields.pop("time", None)
    return fields


def best_checkpoint(path: str | None, metric: float | None) -> dict[str, Any] | None:
    """{"step", "eval_loss"} of the trainer's best checkpoint ("…/checkpoint-75" → 75), or None."""
    if not path:
        return None
    tail = Path(path).name.rsplit("-", 1)[-1]
    if not tail.isdigit():
        return None
    return {"step": int(tail), "eval_loss": round(float(metric), 4) if metric is not None else None}


def last_checkpoint(folder: Path) -> Path | None:
    found = sorted(
        folder.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1
    )
    return found[-1] if found else None


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a CUDA GPU and the training libraries
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint of this run")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    paths = run_paths(cfg)
    ai = load_ai(paths["folder"])
    for key in ("train", "card"):
        if not paths[key].is_file():
            fail("DATASET_MISSING", path=str(paths[key]))
    paths["run"].mkdir(parents=True, exist_ok=True)
    paths["stop"].unlink(missing_ok=True)
    (paths["stop"].parent / "STOP_AT_SAVE").unlink(missing_ok=True)
    resume_from = last_checkpoint(paths["checkpoints"]) if args.resume else None
    if args.resume and resume_from is None:
        fail("NO_CHECKPOINT", run=cfg.run)
    init_adapter = inside(paths["folder"], cfg.init_adapter) if cfg.init_adapter else None
    if init_adapter is not None and not (init_adapter / "adapter_config.json").is_file():
        fail("ADAPTER_MISSING", path=cfg.init_adapter)

    # Unsloth must be imported before transformers / trl so its patches apply. The isort markers
    # stop ruff from sorting it below them.
    # isort: off
    from unsloth import FastLanguageModel
    import torch
    from datasets import load_dataset
    from transformers import EarlyStoppingCallback, TrainerCallback
    from trl import SFTConfig, SFTTrainer
    # isort: on

    if not torch.cuda.is_available():
        fail("NO_CUDA")
    bf16 = native_bf16(torch.cuda.get_device_capability(0))  # Turing (7.5): fp16
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    emit(
        "start",
        run=cfg.run,
        ai_id=ai["id"],
        base_model=cfg.base_model,
        gpu=torch.cuda.get_device_name(0),
        precision="bf16" if bf16 else "fp16",
        resume_from=str(resume_from) if resume_from else None,
        from_run=cfg.from_run,
    )

    # Unsloth loads the base model and the saved LoRA adapter when given the adapter's folder
    # (its "continue training from LoRA weights" path)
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
    # as the model was loaded (e.g. Gemma 3 in float32 on Turing): the trainer must agree
    fp16, bf16, precision = mixed_precision(str(getattr(model, "dtype", "")), bf16)
    emit("precision", model_dtype=str(getattr(model, "dtype", "")), precision=precision)
    if init_adapter is None:
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=cfg.seed,
        )
    else:
        FastLanguageModel.for_training(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emit("adapters", trainable_params=trainable, from_run=cfg.from_run)
    if trainable == 0:
        fail("ADAPTER_NOT_TRAINABLE", path=cfg.init_adapter)

    def to_text(batch: dict[str, Any]) -> dict[str, list[str]]:
        # the model's own chat template turns each conversation into the exact training text
        return {"text": [tokenizer.apply_chat_template(m, tokenize=False) for m in batch["messages"]]}

    files = {"train": str(paths["train"])}
    if paths["val"].is_file() and paths["val"].stat().st_size:
        files["validation"] = str(paths["val"])
    data = load_dataset("json", data_files=files).map(to_text, batched=True)
    has_val = "validation" in data
    best_on = has_val and cfg.save_steps == cfg.eval_steps

    watch = Watchdog()

    class Progress(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):  # noqa: ANN001
            emit("log", **log_fields(state, logs, torch.cuda.max_memory_reserved(), time.time() - started))
            problem = watch.check(logs)
            if problem:  # stop as the app's Stop does: save, then end (on_step_end sees the file)
                paths["stop"].write_text(problem[0], encoding="utf-8")
                emit("auto_stop", reason=problem[0], value=problem[1], step=state.global_step)
                control.should_save = True
                control.should_training_stop = True

        def on_save(self, args, state, control, **kw):  # noqa: ANN001
            best = best_checkpoint(state.best_model_checkpoint, state.best_metric) if best_on else None
            emit("checkpoint", step=state.global_step, best=best)
            if cfg.sample_prompts:
                answers = sample_answers(kw.get("model") or model, tokenizer, cfg.sample_prompts, cfg.max_seq_length)
                line = json.dumps({"step": state.global_step, "answers": answers}, ensure_ascii=False)
                with (paths["run"] / "samples.jsonl").open("a", encoding="utf-8", newline="\n") as f:
                    f.write(line + "\n")
                emit("samples", step=state.global_step)
            if (paths["stop"].parent / "STOP_AT_SAVE").exists():  # "stop at the next checkpoint": just saved
                paths["stop"].write_text("at_save", encoding="utf-8")
                control.should_training_stop = True
                emit("stopping", step=state.global_step)

        def on_step_end(self, args, state, control, **kw):  # noqa: ANN001
            if paths["stop"].exists():  # the app (or you) asked to stop: save, then end
                control.should_save = True
                control.should_training_stop = True
                emit("stopping", step=state.global_step)

    # validation loss worse N evaluations in a row: the run stops (it would only learn by heart)
    early_stop = (
        EarlyStoppingCallback(early_stopping_patience=cfg.early_stop_patience)
        if best_on and cfg.early_stop_patience
        else None
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=data["train"],
        eval_dataset=data["validation"] if has_val else None,
        args=SFTConfig(
            output_dir=str(paths["checkpoints"]),
            dataset_text_field="text",
            max_length=cfg.max_seq_length,
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.grad_accum,
            warmup_steps=cfg.warmup_steps,
            num_train_epochs=cfg.epochs,
            max_steps=cfg.max_steps,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            fp16=fp16,
            bf16=bf16,
            logging_steps=cfg.logging_steps,
            # a NaN loss is logged as it is (the trainer would put an average in its place), so the
            # watchdog sees it; the tokens trained on are counted for the tokens/second chart
            logging_nan_inf_filter=False,
            include_num_input_tokens_seen="non_padding",
            eval_strategy="steps" if has_val else "no",
            eval_steps=cfg.eval_steps,
            save_strategy="steps",
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            seed=cfg.seed,
            report_to="none",
            # keep and load the checkpoint with the lowest validation loss (needs eval = save steps)
            load_best_model_at_end=best_on,
            metric_for_best_model="eval_loss" if best_on else None,
            greater_is_better=False if best_on else None,
        ),
        callbacks=[Progress(), *([early_stop] if early_stop else [])],
    )
    responses_only = cfg.responses_only
    if responses_only is None:
        # a model the app's list does not know: find the markers in its own chat template
        sample = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        found = detect_response_markers(tokenizer.apply_chat_template(sample, tokenize=False))
        if found:
            responses_only = found[1]
            emit("log", responses_only=found[0])
    if responses_only:
        # learn only the answers, not the questions (needs the template's markers)
        from unsloth.chat_templates import train_on_responses_only

        trainer = train_on_responses_only(trainer, **responses_only)

    try:
        stats = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    except torch.cuda.OutOfMemoryError:
        fail(
            "OUT_OF_MEMORY",
            vram_peak_bytes=torch.cuda.max_memory_reserved(),
            hint="lower max_seq_length or lora_r, keep batch_size 1, unload chat models",
        )
    stopped = paths["stop"].exists()
    early_stopped = bool(
        early_stop and not stopped and early_stop.early_stopping_patience_counter >= cfg.early_stop_patience
    )
    if early_stopped:
        emit("early_stopped", step=trainer.state.global_step, patience=cfg.early_stop_patience)
    model.save_pretrained(str(paths["adapter"]))
    tokenizer.save_pretrained(str(paths["adapter"]))
    metrics = dict(stats.metrics)
    if has_val and not stopped:
        metrics.update(trainer.evaluate())
    elapsed = time.time() - started
    best = best_checkpoint(trainer.state.best_model_checkpoint, trainer.state.best_metric) if best_on else None
    if best:
        emit("best", **best)
    result = {
        "ai_id": ai["id"],
        "run": cfg.run,
        "status": "stopped" if stopped else "finished",
        "config": asdict(cfg),
        "dataset_card": json.loads(paths["card"].read_text(encoding="utf-8")),
        "gpu": torch.cuda.get_device_name(0),
        "precision": precision,
        "from_run": cfg.from_run,
        "trainable_params": trainable,
        "measured": {
            "seconds": round(elapsed, 1),
            "vram_peak_bytes": torch.cuda.max_memory_reserved(),
            "steps": trainer.state.global_step,
            "train_samples_per_second": metrics.get("train_samples_per_second"),
        },
        "metrics": metrics,
        "versions": versions(),
        "adapter": str(paths["adapter"].relative_to(paths["folder"])),
        "best": best,  # {"step", "eval_loss"}: the checkpoint the adapter came from
        "early_stopped": early_stopped,  # the validation loss stopped improving before the planned end
    }
    write_json(paths["result"], result)
    emit("done", **{k: result[k] for k in ("run", "status", "measured", "metrics")})


if __name__ == "__main__":
    main()
