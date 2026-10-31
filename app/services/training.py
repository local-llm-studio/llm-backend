"""In-app training: a launcher and monitor over the proven scripts in
llm-backend/training, not a new training engine.

One job at a time, as child processes of the training environment's Python (.venv-train, or the
setting training.python): doctor → prepare → train_sft → export → register. Every script prints
JSON lines; the job keeps the latest progress and a short log tail for the UI. Stopping a
training step writes the run's STOP file (it saves a checkpoint and ends); other steps are
killed. After a restart the run folder shows what happened: a run with checkpoints and no
result.json was interrupted and can be resumed.

Nothing here downloads by itself except what the scripts do on purpose (the base model on the
first training of it, llama.cpp for the GGUF step when it is not set up locally).
"""

import asyncio
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..errors import AppError
from ..models import AIProfile, now
from . import run_advice

log = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[2]  # llm-backend
RUN = re.compile(r"^run-(\d{3,})$")
# A Hugging Face repository id, the only thing the user types that reaches the training script
HF_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
LOG_TAIL = 200  # lines of the scripts' own output kept (warnings, tracebacks): the log can be filtered
REGISTER_RETRY_SECONDS = 5  # LM Studio lists a new model file after a moment: wait between tries
HISTORY_MAX = 600  # loss points kept for the chart; older train points are thinned past this
EARLY_STOP_PATIENCE = 3  # evaluations in a row without a lower validation loss
GPU_SAMPLE_SECONDS = 5.0  # the graphics card is read with a training point at most this often
STAGES = ("doctor", "prepare", "train", "export", "register")
QUANTS = ("q4_k_m", "q5_k_m", "q8_0", "f16")  # as training/export.py offers them


def tools_root() -> Path:
    """Where the training environment and llama.cpp live: DATA_DIR, for the web version
    (start.bat) and the desktop app alike, so they are set up once and survive app updates."""
    from ..config import settings

    return settings.data_dir


def _python_in(venv: Path) -> Path:
    return (
        venv
        / ("Scripts" if sys.platform == "win32" else "bin")
        / ("python.exe" if sys.platform == "win32" else "python")
    )


def venv_dir() -> Path:
    return tools_root() / ".venv-train"


def train_python(values: dict[str, Any]) -> Path:
    """The setting training.python, else DATA_DIR/.venv-train."""
    custom = values.get("training.python") or ""
    if custom:
        return Path(custom)
    return _python_in(venv_dir())


def llama_cpp_folder() -> Path:
    return tools_root() / ".llama.cpp"


def _llama_cpp_ok(folder: Path) -> bool:
    return (folder / "convert_hf_to_gguf.py").is_file() and any(
        (folder / sub / name).is_file()
        for sub in ("bin", "build/bin/Release", "build/bin")
        for name in ("llama-quantize.exe", "llama-quantize")
    )


def llama_cpp_dir() -> Path | None:
    """A local llama.cpp (source + llama-quantize) for the GGUF step, if set up in DATA_DIR."""
    folder = llama_cpp_folder()
    return folder if _llama_cpp_ok(folder) else None


def next_run(folder: Path) -> str:
    numbers = [int(m.group(1)) for p in (folder / "training").glob("run-*") if (m := RUN.match(p.name))]
    return f"run-{max(numbers, default=0) + 1:03d}"


def runs(folder: Path) -> list[dict[str, Any]]:
    """What each run folder holds, newest first. No result.json but checkpoints = interrupted."""
    out = []
    for run_dir in sorted((folder / "training").glob("run-*"), reverse=True):
        if not RUN.match(run_dir.name) or not run_dir.is_dir():
            continue
        result = _read_json(run_dir / "result.json")
        job = _read_json(run_dir / "job.json")
        config = _read_json(run_dir / "config.json") or {}
        checkpoints = [p for p in (run_dir / "checkpoints").glob("checkpoint-*") if p.is_dir()]
        exported = (folder / "versions" / run_dir.name / "version.json").is_file()
        adapter = (run_dir / "adapter" / "adapter_config.json").is_file()
        if result:
            status = result.get("status", "finished")
        elif job and job.get("status") in ("failed", "stopped"):
            status = job["status"]
        else:
            status = "interrupted" if checkpoints else "empty"
        out.append(
            {
                "run": run_dir.name,
                "status": status,
                "base_model": config.get("base_model"),
                "checkpoints": len(checkpoints),
                "measured": (result or {}).get("measured"),
                "metrics": {
                    k: v for k, v in ((result or {}).get("metrics") or {}).items() if k in ("train_loss", "eval_loss")
                },
                "exported": exported,
                "adapter": adapter,
                "from_run": config.get("from_run"),
                "error": (job or {}).get("error"),
                # experiment log: what to compare between runs, and the user's note
                "best": (result or {}).get("best"),
                "early_stopped": bool((result or {}).get("early_stopped")),
                "auto_stop": (job or {}).get("auto_stop"),
                "method": config.get("method", "sft"),
                "config": {k: config.get(k) for k in COMPARE_KEYS if k in config},
                "data": _data_counts((result or {}).get("dataset_card")),
                "note": _read_note(run_dir),
                "quick_test": quick_summary(run_dir),
                "compare_group": config.get("compare_group"),
                "snapshot": config.get("data_snapshot"),
                "near_duplicates": ((result or {}).get("dataset_card") or {}).get("near_duplicates"),
                "lao_normalized": ((result or {}).get("dataset_card") or {}).get("lao_normalized"),
                "finished_at": (job or {}).get("finished_at"),
            }
        )
        out[-1]["advice"] = run_advice.advice(out[-1], _evals(job))  # what to try in the next run
    _quick_changes(out)
    return out


def _quick_changes(runs_: list[dict[str, Any]]) -> None:
    """Each run's quick test against the run before it asked the same questions (newest first):
    answers without a problem, answers in Lao and the teacher's grade, up or down."""
    for i, r in enumerate(runs_):
        q = r.get("quick_test")
        if not q:
            continue
        before = next(
            (o for o in runs_[i + 1 :] if o.get("quick_test") and o["quick_test"]["questions"] == q["questions"]), None
        )
        if before is None:
            continue
        b = before["quick_test"]
        change: dict[str, Any] = {"vs": before["run"], "good": q["good"] - b["good"], "lao": q["lao"] - b["lao"]}
        if q.get("grade") is not None and b.get("grade") is not None:
            change["grade"] = round(q["grade"] - b["grade"], 2)
        q["change"] = change


def quick_summary(run_dir: Path) -> dict[str, Any] | None:
    """The last quick test of a run (quick_test.py): answers without a problem, loops, Lao answers."""
    result = _read_json(run_dir / "quick-test.json")
    if not result or not isinstance(result.get("answers"), list):
        return None
    keys = ("good", "repeating", "lao", "at", "grade", "trained_on")
    asked = sorted(str(a.get("question", "")) for a in result["answers"] if isinstance(a, dict))
    return {k: result.get(k) for k in keys} | {"total": len(result["answers"]), "questions": asked}


def samples(folder: Path, run: str) -> list[dict[str, Any]]:
    """The answers a run gave at each checkpoint (train_sft.sample_answers), oldest first."""
    path = folder / "training" / run / "samples.jsonl"
    out = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("step"), int) and isinstance(row.get("answers"), list):
                out.append({"step": row["step"], "answers": row["answers"]})
    return out


def _evals(job: dict[str, Any] | None) -> dict[int, float]:
    """Validation loss per step, from a run's history."""
    evals: dict[int, float] = {}
    for p in (job or {}).get("history") or []:
        if isinstance(p, dict) and isinstance(p.get("step"), int) and isinstance(p.get("eval_loss"), (int, float)):
            evals.setdefault(p["step"], float(p["eval_loss"]))  # the first one: the final repeat is the best's
    return evals


def checkpoints(folder: Path, run: str) -> list[dict[str, Any]]:
    """The checkpoints a run kept (training keeps the newest and the best): step, size on disk,
    validation loss at that step (from the run's history) and whether it is the best."""
    run_dir = folder / "training" / run
    job = _read_json(run_dir / "job.json") or {}
    result = _read_json(run_dir / "result.json") or {}
    evals = _evals(job)
    best = (result.get("best") or {}).get("step") or job.get("best_step")
    out = []
    for path in (run_dir / "checkpoints").glob("checkpoint-*"):
        tail = path.name.rsplit("-", 1)[-1]
        if not path.is_dir() or not tail.isdigit():
            continue
        step = int(tail)
        out.append(
            {
                "step": step,
                "bytes": sum(f.stat().st_size for f in path.rglob("*") if f.is_file()),
                "eval_loss": evals.get(step),
                "best": step == best,
                "adapter": (path / "adapter_config.json").is_file(),
            }
        )
    return sorted(out, key=lambda c: c["step"])


def data_snapshot(folder: Path, method: str) -> dict[str, dict[str, Any]]:
    """SHA-256 and row count of each data file a run trains and validates on, as they are now."""
    import hashlib

    names = ("dpo.jsonl", "dpo_val.jsonl") if method == "dpo" else ("train.jsonl", "val.jsonl", "test.jsonl")
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        path = folder / "datasets" / name
        if path.is_file():
            data = path.read_bytes()
            out[name] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "rows": sum(1 for line in data.splitlines() if line.strip()),
            }
    return out


# the settings shown side by side when two runs are compared (experiment log)
COMPARE_KEYS = ("base_model", "method", "epochs", "max_steps", "max_seq_length", "lora_r", "learning_rate",
                "from_run", "beta", "quant", "general_mix", "seed", "batch_size", "grad_accum")  # fmt: skip
NOTE_MAX = 4000


def _data_counts(card: Any) -> dict[str, Any] | None:
    if not isinstance(card, dict):
        return None
    counts = card.get("counts") if isinstance(card.get("counts"), dict) else card
    return {k: counts.get(k) for k in ("train", "val", "test") if isinstance(counts.get(k), int)} or None


def _read_note(run_dir: Path) -> str:
    data = _read_json(run_dir / "note.json") or {}
    return str(data.get("note", ""))[:NOTE_MAX]


def write_note(folder: Path, run: str, note: str) -> None:
    """The user's own words about a run: what changed, what was expected, what happened."""
    if not RUN.fullmatch(run) or not (folder / "training" / run).is_dir():
        raise AppError("TRAINING_INVALID", field="run")
    if len(note) > NOTE_MAX:
        raise AppError("TRAINING_INVALID", field="note")
    path = folder / "training" / run / "note.json"
    path.write_text(json.dumps({"note": note, "updated_at": now().isoformat()}, ensure_ascii=False), encoding="utf-8")


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else 0


def run_parts(folder: Path, run: str) -> dict[str, Any]:
    """What a run left on disk: its training folder (checkpoints, adapter), its version record,
    and the GGUF (which LM Studio lists). Every path is checked to be inside the AI's folder."""
    if not RUN.fullmatch(run):
        raise AppError("TRAINING_INVALID", field="run")
    base = folder.resolve()

    def inside(rel: str) -> Path:
        path = (folder / rel).resolve()
        if base not in path.parents:
            raise AppError("MYAI_PATH_OUTSIDE", path=rel)
        return path

    version_dir = inside(f"versions/{run}")
    record = _read_json(version_dir / "version.json") or {}
    gguf_name = str(record.get("file") or "")
    gguf = inside(gguf_name) if gguf_name.lower().endswith(".gguf") else None
    parts = {
        "training": inside(f"training/{run}"),
        "version": version_dir,
        "gguf": gguf if gguf and gguf.is_file() else None,
    }
    return {
        "paths": parts,
        "sha256": record.get("sha256"),
        "bytes": sum(_size(p) for p in parts.values() if p),
    }


def delete_run_files(parts: dict[str, Any]) -> int:
    """Delete the run's files; the GGUF first (it may be in use by LM Studio)."""
    import shutil

    freed = 0
    gguf = parts["paths"]["gguf"]
    if gguf:
        size = gguf.stat().st_size
        try:
            gguf.unlink()
        except PermissionError as e:
            raise AppError("MYAI_FILE_IN_USE", 409, path=gguf.name) from e
        freed += size
    for key in ("version", "training"):
        path = parts["paths"][key]
        if path.is_dir():
            freed += _size(path)
            shutil.rmtree(path)
    return freed


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@dataclass
class TrainParams:
    base_model: str
    max_steps: int = -1
    epochs: float = 1.0
    max_seq_length: int = 512
    lora_r: int = 16
    learning_rate: float = 2e-4
    unload_models: bool = True
    resume_run: str | None = None  # continue this run from its last checkpoint
    # a new run that starts from this finished run's adapter (trains it further) instead of the base
    from_run: str | None = None
    # with from_run: start from this saved checkpoint of it instead of its final adapter
    from_step: int | None = None
    # learn only the answers: chat markers of the model family (training_catalog), or None
    responses_only: dict[str, str] | None = None
    # "sft" (questions and answers) or "dpo" (which of two answers is better)
    method: str = "sft"
    beta: float = 0.1
    # the GGUF the run is exported to (training/export.py QUANTS)
    quant: str = "q4_k_m"
    # share of general "replay" rows added to the train split (SFT only; services/general_mix)
    general_mix: float = 0.0
    # one written form for Lao spellings when the data is prepared (a setting)
    lao_normalize: bool = True
    # stop when the validation loss has not improved for 3 evaluations in a row (SFT only)
    early_stop: bool = True
    # SFT: keep the validation and test questions of the AI's locked split (made by the first run)
    lock_split: bool = False
    # runs started together on several base models (the same data and settings), to compare
    compare_group: str | None = None
    # SFT: ask a few questions at every checkpoint (training/<run>/samples.jsonl); slower, off by default
    samples: bool = False
    # only export (and register) this finished run again: its training ended but the export failed
    export_run: str | None = None

    def check(self) -> None:
        if not HF_REPO.fullmatch(self.base_model):
            raise AppError("TRAINING_INVALID", field="base_model")
        if self.method not in ("sft", "dpo") or not 0 < self.beta <= 1:
            raise AppError("TRAINING_INVALID", field="method")
        if self.quant not in QUANTS:
            raise AppError("TRAINING_INVALID", field="quant")
        if self.general_mix not in (0.0, 0.1, 0.2):
            raise AppError("TRAINING_INVALID", field="general_mix")
        if self.resume_run is not None and not RUN.fullmatch(self.resume_run):
            raise AppError("TRAINING_INVALID", field="resume_run")
        if self.from_run is not None and (not RUN.fullmatch(self.from_run) or self.resume_run):
            raise AppError("TRAINING_INVALID", field="from_run")
        if self.from_step is not None and (not self.from_run or self.from_step < 1):
            raise AppError("TRAINING_INVALID", field="from_step")
        if self.export_run is not None and (not RUN.fullmatch(self.export_run) or self.resume_run or self.from_run):
            raise AppError("TRAINING_INVALID", field="export_run")


def can_export_again(folder: Path, run: str) -> bool:
    """A run whose training finished (adapter saved) but which has no exported version: its
    export failed or was cut off."""
    run_dir = folder / "training" / run
    return (
        (_read_json(run_dir / "result.json") or {}).get("status") == "finished"
        and (run_dir / "adapter" / "adapter_config.json").is_file()
        and not (folder / "versions" / run / "version.json").is_file()
    )


def checkpoint_dir(folder: Path, run: str, step: int) -> Path:
    return folder / "training" / run / "checkpoints" / f"checkpoint-{step}"


def from_run_adapter(folder: Path, run: str, base_model: str, step: int | None = None) -> dict[str, Any]:
    """The run a new run starts from: its final adapter (a finished run), or one of its saved
    checkpoints (`step`). It must have been trained from the same base model. Returns its LoRA
    rank (the new run keeps it)."""
    run_dir = folder / "training" / run
    config = _read_json(run_dir / "config.json") or {}
    if step is not None:
        adapter = _read_json(checkpoint_dir(folder, run, step) / "adapter_config.json")
        if adapter is None:
            raise AppError("TRAINING_FROM_RUN_INVALID", 409, run=run, reason="no_checkpoint")
    else:
        adapter = _read_json(run_dir / "adapter" / "adapter_config.json")
        result = _read_json(run_dir / "result.json") or {}
        if adapter is None or result.get("status") != "finished":
            raise AppError("TRAINING_FROM_RUN_INVALID", 409, run=run, reason="no_adapter")
    if config.get("base_model") != base_model:
        raise AppError(
            "TRAINING_FROM_RUN_INVALID", 409, run=run, reason="other_base", base=str(config.get("base_model"))
        )
    return {
        "lora_r": int(adapter.get("r") or config.get("lora_r") or 16),
        "lora_alpha": int(adapter.get("lora_alpha") or config.get("lora_alpha") or 16),
    }


@dataclass
class TrainJob:
    ai_id: str
    ai_name: str
    run: str
    stage: str = "doctor"
    status: str = "running"  # running | stopping | finished | failed | stopped
    step: int | None = None
    max_steps: int | None = None
    loss: float | None = None
    eval_loss: float | None = None
    vram_peak_bytes: int | None = None
    elapsed: float | None = None
    epoch: float | None = None  # passes over the training data so far
    checkpoints: list[int] = field(default_factory=list)  # steps saved (a stop keeps the last)
    best_step: int | None = None  # the checkpoint with the lowest validation loss so far
    registered: bool = False
    warning: str | None = None  # e.g. exported but not registered yet
    warning_params: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    log: list[str] = field(default_factory=list)
    # the validation loss stopped improving and the run ended early (EARLY_STOP_PATIENCE)
    early_stopped: bool = False
    # base models still to train after this run (a comparison of base models)
    queued: list[str] = field(default_factory=list)
    # asked to end at its next checkpoint ("Stop at the next checkpoint")
    stop_at_checkpoint: bool = False
    # stopped by the run's watchdog: {"reason": nan_loss | grad_spike | gpu_hot | vram_full, "value", "step"}
    auto_stop: dict[str, Any] | None = None
    history: list[dict[str, float]] = field(default_factory=list)  # {step, loss?, eval_loss?} for the chart
    started_at: str = field(default_factory=lambda: now().isoformat())
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JobFailed(Exception):
    def __init__(self, code: str, **params: Any):
        super().__init__(code)
        self.code, self.params = code, params


class TrainingManager:
    """Owns the one training job. `register` is given by the app (it needs a database session)."""

    def __init__(self) -> None:
        self.job: TrainJob | None = None
        self._task: asyncio.Task | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._stop_file: Path | None = None
        self._folder: Path | None = None
        # runs waiting for this one (base models compared): each starts the next job when called
        self.queue: list[Any] = []
        # the graphics card limits a run is stopped at (Settings; 0 = off): °C held for HOT_SECONDS,
        # and the share of its memory in use
        self.limits = {"gpu_temp": 85, "vram_pct": 97}
        self._hot_since: float | None = None
        self._full_reads = 0

    def busy(self) -> bool:
        return self.job is not None and self.job.status in ("running", "stopping")

    def start(
        self,
        profile: AIProfile,
        python: Path,
        params: TrainParams,
        inputs: list[Path],
        exclude: Path | None,
        unload,
        register,
        after=None,
    ) -> TrainJob:  # noqa: ANN001
        if self.busy():
            raise AppError("TRAINING_BUSY", 409)
        params.check()
        if not python.is_file():
            raise AppError("TRAINING_ENV_MISSING", 409, path=str(python))
        folder = Path(profile.folder)
        if params.export_run:
            run = params.export_run
            if not can_export_again(folder, run):
                raise AppError("TRAINING_EXPORT_NOT_NEEDED", 409, run=run)
            earlier = (_read_json(folder / "training" / run / "job.json") or {}).get("history")
        elif params.resume_run:
            if not (folder / "training" / params.resume_run / "config.json").is_file():
                raise AppError("TRAINING_INVALID", field="resume_run")
            run = params.resume_run
            earlier = (_read_json(folder / "training" / run / "job.json") or {}).get("history")
        else:
            if not inputs and params.method == "sft":
                raise AppError("DATASET_EMPTY", 409)
            if params.method == "dpo" and not (folder / "datasets" / "dpo.jsonl").is_file():
                raise AppError("DPO_NO_PAIRS", 409)
            if params.from_run:
                from_run_adapter(folder, params.from_run, params.base_model, params.from_step)
            if params.general_mix and params.method == "sft":
                from .general_mix import mix_path

                if not mix_path(folder).is_file():
                    raise AppError("GENERAL_MIX_MISSING", 409)
            run = next_run(folder)
            earlier = None
        self.job = TrainJob(ai_id=profile.id, ai_name=profile.name, run=run)
        self._hot_since, self._full_reads = None, 0
        if isinstance(earlier, list):
            self.job.history = [p for p in earlier if isinstance(p, dict)][-HISTORY_MAX:]
        if params.resume_run:  # the checkpoints the stopped run had saved
            saved = (_read_json(folder / "training" / run / "job.json") or {}).get("checkpoints")
            self.job.checkpoints = [s for s in saved if isinstance(s, int)] if isinstance(saved, list) else []
        self._task = asyncio.create_task(
            self._run(self.job, folder, python, params, inputs, exclude, unload, register, after)
        )
        return self.job

    def _watch_gpu(self, job: TrainJob, gpu: dict[str, float]) -> None:
        """Stop the run (save, then end, like Stop) when the card stays too hot or its memory is
        all but full: it would slow down hard, or crash and lose everything since the last save."""
        reason = value = None
        temp, limit = gpu.get("gpu_temp"), self.limits.get("gpu_temp") or 0
        if limit and temp is not None and temp >= limit:
            self._hot_since = self._hot_since or time.monotonic()
            if time.monotonic() - self._hot_since >= HOT_SECONDS:
                reason, value = "gpu_hot", temp
        else:
            self._hot_since = None
        used, pct = gpu.get("vram_used"), self.limits.get("vram_pct") or 0
        total = _vram_total()
        if pct and used is not None and total:
            self._full_reads = self._full_reads + 1 if used / total * 100 >= pct else 0
            if self._full_reads >= FULL_READS:
                reason, value = "vram_full", round(used / total * 100, 1)
        if reason and job.status == "running" and self._stop_file:
            self._stop_file.write_text(reason, encoding="utf-8")
            job.auto_stop = {"reason": reason, "value": value, "step": job.step}
            job.status = "stopping"

    def stop_at_checkpoint(self) -> TrainJob | None:
        """Let the run go on to its next checkpoint, then end there (nothing since is lost)."""
        job = self.job
        if job and job.status == "running" and job.stage == "train" and self._stop_file:
            (self._stop_file.parent / "STOP_AT_SAVE").write_text("stop", encoding="utf-8")
            job.stop_at_checkpoint = True
        return job

    def stop(self) -> TrainJob | None:
        job = self.job
        if not job or job.status != "running":
            return job
        job.status = "stopping"
        if job.stage == "train" and self._stop_file and job.step:
            self._stop_file.write_text("stop", encoding="utf-8")  # the script saves and ends
        elif self._proc and self._proc.returncode is None:
            # before the first step (still loading the model) there is nothing to save: the
            # script would only notice the stop file after a whole step, so it ends now
            self._kill()
        return job

    def shutdown(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._kill()
        if self._task:
            self._task.cancel()

    def _kill(self) -> None:
        from ..agent.command import kill_tree

        if self._proc:
            try:
                kill_tree(self._proc.pid)
            except Exception:  # noqa: BLE001 - already gone
                pass

    # --- the steps ------------------------------------------------------------------------

    async def _run(
        self,
        job: TrainJob,
        folder: Path,
        python: Path,
        p: TrainParams,
        inputs: list[Path],
        exclude: Path | None,
        unload,
        register,
        after=None,
    ) -> None:  # noqa: ANN001
        run_dir = folder / "training" / job.run
        self._folder = folder  # the drive whose free space the charts follow
        from .training_machine import keep_awake

        keep_awake(True)  # no sleep in the middle of a run
        try:
            job.stage = "doctor"
            report = await self._script(job, python, ["training.doctor", "--out", str(folder)], want="doctor")
            if not report or not report.get("ready"):
                fails = [i for i in (report or {}).get("issues", []) if i.get("level") == "fail"]
                raise JobFailed("TRAINING_PREFLIGHT_FAILED", issues=fails)
            if not p.export_run:  # export again: the run is already trained
                if not p.resume_run:
                    if p.method == "sft":  # DPO pairs were written by the app before the job
                        job.stage = "prepare"
                        args = ["training.prepare", "--ai", str(folder)]
                        for path in inputs:
                            args += ["--input", str(path)]
                        if exclude:
                            args += ["--exclude", str(exclude)]
                        for name, times in read_weights(folder).items():
                            if times > 1 and any(path.name == name for path in inputs):
                                args += ["--weight", f"{name}={times}"]
                        if p.lock_split:
                            args += ["--keep", str(folder / LOCKED_SPLIT)]
                        if not p.lao_normalize:
                            args.append("--no-lao-normalize")
                        if p.general_mix:
                            from .general_mix import mix_path

                            args += ["--mix", str(mix_path(folder)), "--mix-share", str(p.general_mix)]
                        await self._script(job, python, args, want="prepared")
                    run_dir.mkdir(parents=True, exist_ok=True)
                    config = {
                        "ai_folder": str(folder),
                        "run": job.run,
                        "base_model": p.base_model,
                        "max_seq_length": p.max_seq_length,
                        "load_in_4bit": True,
                        "lora_r": p.lora_r,
                        "lora_alpha": p.lora_r,
                        "learning_rate": p.learning_rate,
                        "epochs": p.epochs,
                        "max_steps": p.max_steps,
                        "batch_size": 1,
                        "grad_accum": 4,
                        "warmup_steps": 3,
                        "eval_steps": 25,
                        "save_steps": 25,
                        "seed": 3407,
                        "responses_only": p.responses_only,
                    }
                    if p.method == "dpo":
                        config.update(method="dpo", beta=p.beta)
                    config["quant"] = p.quant
                    config["general_mix"] = p.general_mix if p.method == "sft" else 0.0
                    if p.method == "sft" and p.early_stop:
                        config["early_stop_patience"] = EARLY_STOP_PATIENCE
                    if p.compare_group:
                        config["compare_group"] = p.compare_group
                    if p.method == "sft" and p.samples:
                        from .quick_test import GENERAL, questions

                        # two held-out questions of the data and a general one, the same at each checkpoint
                        config["sample_prompts"] = [*questions(folder)[:2], GENERAL[0]][:3]
                    # exactly which data this run trains on (files, rows, SHA-256)
                    config["data_snapshot"] = data_snapshot(folder, p.method)
                    if p.method == "sft":
                        from .dataset_import import write_seen

                        write_seen(folder, run_dir)  # "continue training" counts what is new since
                    if p.from_run:
                        # train further from that run's adapter (same base model, same LoRA rank)
                        config.update(from_run_adapter(folder, p.from_run, p.base_model, p.from_step))
                        config["init_adapter"] = (
                            f"training/{p.from_run}/checkpoints/checkpoint-{p.from_step}"
                            if p.from_step
                            else f"training/{p.from_run}/adapter"
                        )
                        config["from_run"] = p.from_run
                        if p.from_step:
                            config["from_step"] = p.from_step
                    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
                if p.unload_models:
                    await unload()  # training needs the VRAM the chat models hold
                job.stage = "train"
                self._stop_file = run_dir / "STOP"
                script = (
                    "training.train_dpo"
                    if (_read_json(run_dir / "config.json") or {}).get("method") == "dpo"
                    else "training.train_sft"
                )
                args = [script, "--config", str(run_dir / "config.json")]
                if p.resume_run:
                    args.append("--resume")
                done = await self._script(job, python, args, want="done")
                self._stop_file = None
                if job.status == "stopping" or (done or {}).get("status") == "stopped":
                    job.status = "stopped"
                    return
            job.stage = "export"
            if p.unload_models:
                # merging needs the whole 16-bit model on the GPU: free what was loaded while it trained
                await unload()
            # the quantization chosen for this run (a resumed run keeps the one it was started with)
            quant = (_read_json(run_dir / "config.json") or {}).get("quant") or "q4_k_m"
            args = ["training.export", "--ai", str(folder), "--run", job.run, "--quant", quant]
            local = llama_cpp_dir()
            if local:
                args += ["--method", "llamacpp", "--llama-cpp", str(local)]
            await self._script(job, python, args, want="exported")
            job.stage = "register"
            # LM Studio notices a new file in its folder after a moment: try a few times
            for attempt in range(6):
                try:
                    await register(job.run)
                    job.registered = True
                    break
                except AppError as e:
                    if e.code != "AI_DEPLOY_MISSING" or attempt == 5:
                        job.warning = e.code
                        job.warning_params = e.params
                        break
                    await asyncio.sleep(REGISTER_RETRY_SECONDS)
            if job.registered and after is not None:
                # the quick test, here so a queued run cannot take the card first; a failure only warns
                job.stage = "test"
                try:
                    await after(job.run)
                except Exception as e:  # noqa: BLE001 - the run itself is done
                    log.warning("Quick test after training failed: %s", e)
                    job.warning = job.warning or "QUICK_TEST_FAILED"
            job.status = "finished"
        except JobFailed as e:
            job.status = "stopped" if job.status == "stopping" else "failed"
            job.error = {"code": e.code, "params": e.params}
        except asyncio.CancelledError:
            job.status = "stopped"
            raise
        except Exception as e:  # noqa: BLE001 - shown to the user, logged in full
            log.exception("training job failed")
            job.status = "failed"
            job.error = {"code": "TRAINING_FAILED", "params": {"detail": str(e)[:300]}}
        finally:
            keep_awake(False)
            job.finished_at = now().isoformat()
            self._proc = None
            if run_dir.is_dir():
                try:
                    (run_dir / "job.json").write_text(
                        json.dumps(job.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                except OSError:
                    pass
            self._next(job)

    def _next(self, job: TrainJob) -> None:
        """The next queued run (base models compared); stopping by hand drops the rest."""
        if job.status == "stopped" and not job.auto_stop:
            self.queue.clear()
            return
        if self.queue:
            begin = self.queue.pop(0)
            try:
                begin()
            except AppError as e:
                log.warning("The next queued run could not start: %s", e.code)
                self.queue.clear()

    async def _script(self, job: TrainJob, python: Path, args: list[str], want: str) -> dict[str, Any] | None:
        """Run `python -m <args>` from llm-backend and follow its JSON lines. Returns the event of
        type `want`; an "error" event or a non-zero exit fails the job."""
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_TELEMETRY": "1"}
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._proc = await asyncio.create_subprocess_exec(
            str(python),
            "-m",
            *args,
            cwd=str(BACKEND_ROOT),
            env=env,
            creationflags=flags,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        wanted: dict[str, Any] | None = None
        error: dict[str, Any] | None = None
        gpu_read = 0.0
        assert self._proc.stdout is not None
        async for raw in self._proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            if not line:
                continue
            event = _event(line)
            if event is None:
                job.log = [*job.log, line[-300:]][-LOG_TAIL:]  # tqdm bars, warnings, tracebacks
                continue
            kind = event.get("type")
            if kind == "log":
                for key in ("step", "max_steps", "elapsed"):
                    if event.get(key) is not None:
                        setattr(job, key, event[key])
                job.vram_peak_bytes = event.get("vram_peak_bytes", job.vram_peak_bytes)
                if isinstance(event.get("epoch"), (int, float)):
                    job.epoch = round(float(event["epoch"]), 3)
                if "loss" in event:
                    job.loss = event["loss"]
                if "eval_loss" in event:
                    job.eval_loss = event["eval_loss"]
                gpu = None
                if "loss" in event and time.monotonic() - gpu_read >= GPU_SAMPLE_SECONDS:
                    gpu_read = time.monotonic()
                    gpu = await asyncio.to_thread(machine_sample, self._folder)  # a few ms, off the event loop
                    if gpu and job.stage == "train":
                        self._watch_gpu(job, gpu)
                job.history = add_point(job.history, event, gpu)
            elif kind == "checkpoint" and isinstance(event.get("step"), int):
                job.checkpoints = sorted({*job.checkpoints, event["step"]})
                best = event.get("best")
                if isinstance(best, dict) and isinstance(best.get("step"), int):
                    job.best_step = best["step"]
            elif kind == "early_stopped":
                job.early_stopped = True
            elif kind == "auto_stop":
                job.auto_stop = {k: event.get(k) for k in ("reason", "value", "step")}
                job.status = "stopping"
            elif kind == "error":
                error = event
            if kind == want:
                wanted = event
        code = await self._proc.wait()
        if job.status == "stopping" and job.stage != "train":
            raise JobFailed("TRAINING_STOPPED")
        if error:
            raise JobFailed(
                str(error.get("code", "TRAINING_FAILED")),
                **{k: v for k, v in error.items() if k not in ("type", "time", "code")},
            )
        if code != 0:
            raise JobFailed("TRAINING_STEP_FAILED", step=job.stage, exit_code=code)
        return wanted


def add_point(
    history: list[dict[str, float]], event: dict[str, Any], gpu: dict[str, float] | None = None
) -> list[dict[str, float]]:
    """Add a log event's measured numbers to the chart history: losses, and with a training loss
    its learning rate, gradient norm, epoch, seconds since the start (t) and, when the graphics
    card was read, its memory in use, load and temperature. Only measured numbers are kept (no
    smoothing, no guesses). Past HISTORY_MAX points every other train point is dropped;
    evaluation points are rare and always kept."""
    step = event.get("step")
    point: dict[str, float] = {}

    def number(key: str) -> float | None:
        value = event.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
        return None

    for key in ("loss", "eval_loss"):
        if (value := number(key)) is not None:
            point[key] = value
    if not isinstance(step, int) or isinstance(step, bool) or not point:
        return history
    if "loss" in point:
        for key in ("learning_rate", "grad_norm", "epoch"):
            if (value := number(key)) is not None:
                point[key] = value
        if (value := number("elapsed")) is not None:
            point["t"] = value
        if (value := number("num_input_tokens_seen")) is not None:
            point["tokens"] = value  # trained on so far (not padding): tokens/second between points
        for key, value in (gpu or {}).items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                point[key] = float(value)
    if "loss" in point:  # a run resumed from a checkpoint repeats steps: its new numbers replace the old
        history = [p for p in history if p.get("step", 0) < step]
    out = [*history, {"step": step, **point}]
    if len(out) > HISTORY_MAX:
        out = [p for i, p in enumerate(out) if i % 2 == 0 or "eval_loss" in p or i == len(out) - 1]
    return out


WEIGHTS = "datasets/weights.json"  # how many times each source file's rows are trained on (1-3)
LOCKED_SPLIT = "datasets/locked_split.json"  # the validation and test questions kept between runs
HOT_SECONDS = 60  # the card above the temperature limit this long stops a run
FULL_READS = 2  # readings in a row with the memory above its limit


def _vram_total() -> float | None:
    from .. import system

    info = system.gpu_info()
    total = info.get("vram_total_bytes") if info.get("status") == "ok" else None
    return float(total) if isinstance(total, (int, float)) and total > 0 else None


def read_weights(folder: Path) -> dict[str, int]:
    """The AI's file weights ({"manual.jsonl": 2}); 1 for a file not named."""
    data = _read_json(folder / WEIGHTS) or {}
    return {str(k): int(v) for k, v in data.items() if isinstance(v, int) and 1 <= v <= 3}


def machine_sample(folder: Path | None) -> dict[str, float]:
    """The graphics card (gpu_sample), the computer's memory in use and the free space on the
    drive of the AI's folder (checkpoints fill it fast), for the charts."""
    import shutil

    import psutil

    out: dict[str, float] = dict(gpu_sample() or {})
    try:
        vm = psutil.virtual_memory()
        out["ram_used"] = float(vm.total - vm.available)
    except Exception:  # noqa: BLE001 - a reading only
        pass
    if folder is not None:
        try:
            out["disk_free"] = float(shutil.disk_usage(folder).free)
        except OSError:
            pass
    return out


def gpu_sample() -> dict[str, float] | None:
    """The NVIDIA card's memory in use (bytes), load (%) and temperature (°C), for the chart;
    None without NVML (other GPUs, or the reading failed)."""
    from .. import system

    info = system.gpu_info()
    if info.get("status") != "ok":
        return None
    keys = {"vram_used_bytes": "vram_used", "utilization_percent": "gpu_util", "temperature_c": "gpu_temp"}
    return {short: info[key] for key, short in keys.items() if isinstance(info.get(key), (int, float))}


def _event(line: str) -> dict[str, Any] | None:
    """A JSON event in a line. tqdm's progress bar has no newline, so an event can come after
    it on the same line ("30%|███ | 18/60 [...]{"type": "log", ...}")."""
    start = line.find('{"type"')
    if start < 0:
        return None
    try:
        event = json.loads(line[start:])
    except ValueError:
        return None
    return event if isinstance(event, dict) and "type" in event else None
