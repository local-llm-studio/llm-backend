"""In-app training: start, follow and stop the one training job, check the
training environment, and list an AI's runs. The work is done by services/training.py."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from .. import system
from ..db import get_engine
from ..errors import AppError
from ..models import AIProfile, AIVersion, Chat, now
from ..providers import get_provider
from ..services import dpo_data, setup_tasks, teacher_data, training_catalog, training_machine, training_risks
from ..services import myai as myai_service
from ..services import training as service
from . import settings as settings_router
from .deps import SessionDep

router = APIRouter()


class TrainBody(BaseModel):
    base_model: str = Field(max_length=200)  # Hugging Face repository, e.g. unsloth/Qwen2.5-0.5B-Instruct
    max_steps: int = Field(default=-1, ge=-1, le=100_000)
    epochs: float = Field(default=1.0, gt=0, le=20)
    max_seq_length: int = Field(default=512, ge=128, le=8192)
    lora_r: int = Field(default=16, ge=4, le=128)
    learning_rate: float = Field(default=2e-4, gt=0, le=0.01)
    unload_models: bool = True
    resume_run: str | None = None
    from_run: str | None = None  # start from this finished run's adapter (train it further)
    from_step: int | None = Field(default=None, ge=1)  # with from_run: one of its saved checkpoints
    samples: bool = False  # SFT: ask a few questions at every checkpoint (slower)
    lock_split: bool = False  # SFT: keep the same validation and test questions as the data grows
    # the risks shown before training were read and accepted ("start anyway")
    confirm_risks: bool = False
    # "dpo" learns from the Review page's corrected answers (which answer is better)
    method: str = Field(default="sft", pattern="^(sft|dpo)$")
    beta: float = Field(default=0.1, gt=0, le=1)
    # The GGUF quantization of the exported model
    quant: str = Field(default="q4_k_m", pattern="^(q4_k_m|q5_k_m|q8_0|f16)$")
    # Share of general "replay" rows in the train split (0, 10% or 20%; SFT only)
    general_mix: float = Field(default=0.0, ge=0, le=0.2)
    # stop when the validation loss stops improving (3 evaluations in a row)
    early_stop: bool = True


def _manager(request: Request) -> service.TrainingManager:
    return request.app.state.training


def _profile(session: Session, ai_id: str) -> AIProfile:
    profile = session.get(AIProfile, ai_id)
    if profile is None:
        raise AppError("AI_NOT_FOUND", 404, ai_id=ai_id)
    return profile


@router.get("/api/training")
def status(request: Request, session: SessionDep) -> dict:
    python = service.train_python(settings_router.read_all(session))
    job = _manager(request).job
    return {
        "job": job.to_dict() if job else None,
        "python": str(python),
        "python_found": python.is_file(),
        "llama_cpp": service.llama_cpp_dir() is not None,
        # below this final training loss a run has most likely learned its data by heart
        "memorized_loss": training_risks.MEMORIZED_LOSS,
    }


class TokensBody(BaseModel):
    base_model: str = Field(max_length=200)
    max_seq_length: int = Field(default=512, ge=64, le=32768)


@router.post("/api/myai/{ai_id}/dataset/tokens")
async def count_tokens(ai_id: str, body: TokensBody, session: SessionDep) -> dict:
    """Token lengths of the AI's data with the base model's own tokenizer (from the download
    cache, run in the training environment): which rows training would cut off."""
    profile = _profile(session, ai_id)
    if not service.HF_REPO.fullmatch(body.base_model):
        raise AppError("TRAINING_INVALID", field="base_model")
    python = service.train_python(settings_router.read_all(session))
    if not python.is_file():
        raise AppError("TRAINING_ENV_MISSING", 409, path=str(python))
    args = ["-m", "training.count_tokens", "--ai", profile.folder, "--base", body.base_model]
    args += ["--max-length", str(body.max_seq_length)]

    def run() -> str:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
        out = subprocess.run(
            [str(python), *args],
            cwd=str(service.BACKEND_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            creationflags=flags,
        )
        return out.stdout

    try:
        output = await asyncio.to_thread(run)
    except subprocess.TimeoutExpired as e:
        raise AppError("TOKENS_FAILED", 504, detail="timeout") from e
    for line in reversed(output.splitlines()):
        event = service._event(line)
        if event and event.get("type") == "tokens":
            return {k: v for k, v in event.items() if k not in ("type", "time")}
        if event and event.get("type") == "error":
            raise AppError(str(event.get("code") or "TOKENS_FAILED"), 409, base=body.base_model)
    raise AppError("TOKENS_FAILED", 500, detail=output[-300:])


@router.post("/api/training/doctor")
async def doctor(session: SessionDep) -> dict:
    """The training environment's own check (GPU, CUDA, bf16, VRAM, disk, libraries). Before that
    environment exists, the app's own Python runs it: the GPU part still tells a first-time user
    whether this PC can train."""
    python = service.train_python(settings_router.read_all(session))
    if not python.is_file():
        python = Path(sys.executable)

    def run() -> str:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        out = subprocess.run(
            [str(python), "-m", "training.doctor"],
            cwd=str(service.BACKEND_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            creationflags=flags,
        )
        return out.stdout

    for line in (await asyncio.to_thread(run)).splitlines():
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "doctor":
                return event
    raise AppError("TRAINING_ENV_MISSING", 409, path=str(python))


def _risks(session: Session, profile: AIProfile, body: TrainBody) -> dict[str, Any]:
    """The run's risks, from the AI's data and the form (a resumed run continues: none)."""
    folder = Path(profile.folder)
    machine = training_machine.machine_risks(folder)  # disk, power, GPU users
    if body.resume_run:
        return {"risks": machine}
    values = settings_router.read_all(session)
    from_loss = None
    if body.from_run:
        run = next((r for r in service.runs(folder) if r["run"] == body.from_run), None)
        from_loss = (run or {}).get("metrics", {}).get("train_loss")
    records = myai_service.dataset_summary(profile)["records"]
    if body.method == "dpo":
        exclude = myai_service.write_eval_exclude(session, profile)
        records = len(dpo_data.pairs(session, exclude))
    out = training_risks.assess(
        records,
        max_steps=body.max_steps,
        epochs=body.epochs,
        base_model=body.base_model,
        min_records=int(values["training.min_records"]),
        max_passes=float(values["training.max_passes"]),
        from_run_loss=from_loss,
    )
    # Settings that usually suit this data on this card (the form can take them)
    gpu = system.gpu_info()
    vram = gpu["vram_total_bytes"] / 1024**3 if gpu.get("status") == "ok" else None
    base = training_catalog.find(body.base_model)
    size = base["params_b"] if base else training_machine.params_from_name(body.base_model)
    too_big = training_machine.model_too_big(size, vram)
    out["risks"] = [*out["risks"], *machine, *([too_big] if too_big else [])]
    chars = training_machine.conversation_chars(folder / myai_service.SOURCE_DIR)
    out["suggested"] = training_machine.suggest(records, chars, vram)
    return out


@router.post("/api/myai/{ai_id}/train/check")
def check(ai_id: str, body: TrainBody, session: SessionDep) -> dict:
    """What this run would do to the data, and its risks, before it starts."""
    return _risks(session, _profile(session, ai_id), body)


@router.post("/api/myai/{ai_id}/train")
async def start(ai_id: str, body: TrainBody, request: Request, session: SessionDep) -> dict:
    return _begin(ai_id, body, request, session).to_dict()


class CompareBody(BaseModel):
    train: TrainBody
    # the other base models, trained one after another on the same data with the same settings
    others: list[str] = Field(min_length=1, max_length=2)


class SweepBody(BaseModel):
    train: TrainBody
    # one setting tried at other values, one run after another (the form's own value runs first)
    setting: Literal["epochs", "learning_rate", "lora_r"]
    values: list[float] = Field(min_length=1, max_length=3)


@router.post("/api/myai/{ai_id}/train/compare")
async def start_compare(ai_id: str, body: CompareBody, request: Request, session: SessionDep) -> dict:
    """The same data and settings on two or three base models, one run after another (each with
    its quick test), to see which base suits this AI. Stopping a run by hand drops the rest."""
    for base in body.others:
        if not service.HF_REPO.fullmatch(base) or base == body.train.base_model:
            raise AppError("TRAINING_INVALID", field="others")
    rest = [body.train.model_copy(update={"base_model": b, "confirm_risks": True}) for b in body.others]
    return _start_group(ai_id, body.train, rest, request, session, lambda t: t.base_model)


@router.post("/api/myai/{ai_id}/train/sweep")
async def start_sweep(ai_id: str, body: SweepBody, request: Request, session: SessionDep) -> dict:
    """The same data on the same base model, one setting tried at a few values (epochs, learning
    rate or LoRA rank), one run after another, each with its quick test: which value suits it."""
    limits = {"epochs": (0.1, 20), "learning_rate": (1e-6, 0.01), "lora_r": (4, 128)}
    low, high = limits[body.setting]
    if any(not low <= v <= high for v in body.values):
        raise AppError("TRAINING_INVALID", field="values")
    if body.setting == "epochs" and body.train.max_steps > 0:
        raise AppError("TRAINING_INVALID", field="max_steps")  # steps would override the passes
    cast = int if body.setting == "lora_r" else float
    rest = [body.train.model_copy(update={body.setting: cast(v), "confirm_risks": True}) for v in body.values]
    return _start_group(
        ai_id, body.train, rest, request, session, lambda t: f"{body.setting}={getattr(t, body.setting)}"
    )


def _start_group(
    ai_id: str, first: TrainBody, rest: list[TrainBody], request: Request, session: Session, label
) -> dict:  # noqa: ANN001
    """Start `first` now and queue `rest` (runs of one comparison: they share a group); each
    starts when the one before it ends."""
    from ..models import new_id

    if first.resume_run or first.from_run or first.method != "sft":
        raise AppError("TRAINING_INVALID", field="compare")
    group = new_id()

    def queued(train: TrainBody):  # noqa: ANN202
        def begin() -> service.TrainJob:
            from ..db import get_engine

            with Session(get_engine()) as s:
                job = _begin(ai_id, train, request, s, compare_group=group)
            job.queued = [label(t) for t in rest[rest.index(train) + 1 :]]
            return job

        return begin

    job = _begin(ai_id, first, request, session, compare_group=group)
    _manager(request).queue = [queued(t) for t in rest]
    job.queued = [label(t) for t in rest]
    return job.to_dict()


def check_risks(session: Session, profile: AIProfile, body: TrainBody) -> None:
    """Refuse a run that must not start, or whose risks were not accepted ("start anyway")."""
    risks = _risks(session, profile, body)["risks"]
    low = next((r for r in risks if r["code"] == "LOW_DISK" and r["level"] == "high"), None)
    if low:
        raise AppError("TRAINING_DISK_LOW", 409, **low["params"])  # never "start anyway"
    blind = next((r for r in risks if r["code"] == "NO_VALIDATION"), None)
    if blind and blind["params"].get("records") and body.method == "sft" and not body.resume_run:
        # a run with no validation part cannot show whether it learns or only memorizes
        raise AppError("TRAINING_NO_VALIDATION", 409, **blind["params"])
    if risks and not body.confirm_risks:
        raise AppError("TRAINING_RISKS_UNCONFIRMED", 409, codes=[r["code"] for r in risks])


def _begin(
    ai_id: str, body: TrainBody, request: Request, session: Session, compare_group: str | None = None
) -> service.TrainJob:
    """Check the run's risks and start it (with the quick test at its end)."""
    profile = _profile(session, ai_id)
    check_risks(session, profile, body)
    values = settings_router.read_all(session)
    folder = Path(profile.folder)
    inputs = sorted((folder / myai_service.SOURCE_DIR).glob("*.jsonl")) if folder.is_dir() else []
    exclude = myai_service.write_eval_exclude(session, profile)
    if body.method == "dpo" and not body.resume_run:
        rows = dpo_data.pairs(session, exclude)
        if not rows:
            raise AppError("DPO_NO_PAIRS", 409)
        dpo_data.write(folder, rows)
    unload, register = _hooks(request, session, ai_id)
    params = service.TrainParams(
        **body.model_dump(exclude={"confirm_risks"}),
        responses_only=training_catalog.responses_only(body.base_model),
        lao_normalize=bool(values["training.lao_normalize"]),
        compare_group=compare_group,
    )

    async def after(run: str) -> None:
        # the quick test of the version just made: five questions, kept in the run's folder
        from ..db import get_engine
        from ..services import quick_test as quick

        with Session(get_engine()) as s:
            result = await quick.run(s, _profile(s, ai_id), run, request.app.state.llama)
        result["at"] = now().isoformat()
        (Path(profile.folder) / "training" / run / "quick-test.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return _manager(request).start(
        profile, service.train_python(values), params, inputs, exclude, unload, register, after
    )


@router.post("/api/myai/{ai_id}/runs/{run}/export")
async def export_again(ai_id: str, run: str, request: Request, session: SessionDep) -> dict:
    """Export (GGUF) and register a run again, without training: for a run whose training
    finished but whose export failed, e.g. the GPU was too small to merge it."""
    profile = _profile(session, ai_id)
    if not service.RUN.fullmatch(run):
        raise AppError("TRAINING_INVALID", field="export_run")
    config = service._read_json(Path(profile.folder) / "training" / run / "config.json") or {}
    base = str(config.get("base_model") or "")
    if not service.HF_REPO.fullmatch(base):
        raise AppError("TRAINING_EXPORT_NOT_NEEDED", 409, run=run)
    params = service.TrainParams(
        base_model=base,
        method=str(config.get("method") or "sft"),
        quant=str(config.get("quant") or "q4_k_m"),
        export_run=run,
    )
    unload, register = _hooks(request, session, ai_id)
    values = settings_router.read_all(session)
    job = _manager(request).start(profile, service.train_python(values), params, [], None, unload, register)
    return job.to_dict()


def _hooks(request: Request, session: Session, ai_id: str):  # noqa: ANN202
    """What a job calls: free the GPU before training and exporting, and register a run. Also
    sets the graphics card limits the job stops at (Settings)."""
    values = settings_router.read_all(session)
    _manager(request).limits = {
        "gpu_temp": int(values["training.stop_gpu_temp"]),
        "vram_pct": int(values["training.stop_vram_pct"]),
    }
    providers = [get_provider(name, session) for name in ("lmstudio", "ollama")]

    async def unload() -> None:
        # the app's own GPU users too: a voice engine (Voices) and Whisper; they start again when used
        request.app.state.voice_engines.shutdown()
        request.app.state.llama.stop()  # the built-in engine for My AI (llama-server)
        await asyncio.to_thread(request.app.state.whisper.unload)
        await asyncio.to_thread(request.app.state.wake_whisper.unload)
        for provider in providers:
            try:
                for model in await provider.list_loaded():
                    await provider.unload(model)
            except AppError:
                pass  # not running, or cannot list: nothing of it holds VRAM we can free

    async def register(run: str) -> dict[str, Any]:
        from .myai import register_run

        with Session(get_engine()) as s:
            return await register_run(s, _profile(s, ai_id), run)

    return unload, register


@router.get("/api/myai/{ai_id}/runs/{run}/checkpoints")
def run_checkpoints(ai_id: str, run: str, session: SessionDep) -> list[dict]:
    """The checkpoints a run kept, with their validation loss: a new run can start from one."""
    if not service.RUN.fullmatch(run):
        raise AppError("TRAINING_INVALID", field="run")
    return service.checkpoints(Path(_profile(session, ai_id).folder), run)


class GradeBody(BaseModel):
    provider: Literal["lmstudio", "ollama"]
    model: str = Field(min_length=1, max_length=300)


@router.post("/api/myai/{ai_id}/runs/{run}/grade")
async def grade_quick_test(ai_id: str, run: str, body: GradeBody, request: Request, session: SessionDep) -> dict:
    """A bigger model (the teacher) scores the run's quick test answers against the data's own
    answers, 1 to 5: whether it answers correctly, not only in the right language."""
    from ..services import quick_test as quick

    if not service.RUN.fullmatch(run):
        raise AppError("TRAINING_INVALID", field="run")
    path = Path(_profile(session, ai_id).folder) / "training" / run / "quick-test.json"
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AppError("QUICK_TEST_MISSING", 409, run=run) from e
    if not any(a.get("reference") for a in result.get("answers") or []):
        raise AppError("QUICK_TEST_NO_REFERENCE", 409, run=run)
    result = await quick.grade(result, get_provider(body.provider, session), body.model)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


@router.get("/api/myai/{ai_id}/runs/{run}/samples")
def run_samples(ai_id: str, run: str, session: SessionDep) -> list[dict]:
    """The answers a run gave at each checkpoint to the same few questions."""
    if not service.RUN.fullmatch(run):
        raise AppError("TRAINING_INVALID", field="run")
    return service.samples(Path(_profile(session, ai_id).folder), run)


@router.post("/api/myai/{ai_id}/runs/{run}/quick-test")
async def quick_test(ai_id: str, run: str, request: Request, session: SessionDep) -> dict:
    """Five questions to a trained run's model, each answer checked (no answer, a loop, the
    language); kept in the run's folder as quick-test.json."""
    from ..services import quick_test as service_quick

    if not service.RUN.fullmatch(run):
        raise AppError("TRAINING_INVALID", field="run")
    if _manager(request).busy():
        raise AppError("TRAINING_BUSY", 409)  # the GPU is training
    profile = _profile(session, ai_id)
    result = await service_quick.run(session, profile, run, request.app.state.llama)
    result["at"] = now().isoformat()
    path = Path(profile.folder) / "training" / run
    if path.is_dir():
        (path / "quick-test.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


@router.get("/api/myai/{ai_id}/quick-questions")
def quick_questions(ai_id: str, session: SessionDep) -> dict:
    """The questions every run's quick test asks (none yet: chosen at the first quick test)."""
    from ..services import quick_test

    path = Path(_profile(session, ai_id).folder) / quick_test.FIXED
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"questions": []}
    return {"questions": data.get("questions") or []}


@router.delete("/api/myai/{ai_id}/quick-questions")
def reset_quick_questions(ai_id: str, session: SessionDep) -> dict:
    """Choose new quick-test questions at the next quick test (e.g. after the data changed a lot)."""
    from ..services import quick_test

    (Path(_profile(session, ai_id).folder) / quick_test.FIXED).unlink(missing_ok=True)
    return {"questions": []}


class ForgetBody(BaseModel):
    provider: str = Field(max_length=20)
    model: str = Field(min_length=1, max_length=300)


@router.post("/api/myai/{ai_id}/runs/{run}/forgetting")
async def forgetting_check(ai_id: str, run: str, body: ForgetBody, request: Request, session: SessionDep) -> dict:
    """The general set on what this run made and on what it is compared with."""
    from ..models import EvalRun
    from ..providers import PROVIDERS
    from ..services import forgetting
    from ..services.quick_test import run_target

    _profile(session, ai_id)
    trained = run_target(session, ai_id, run)
    if trained is None:
        raise AppError("FORGET_NOT_DEPLOYED", 409, run=run)
    if body.provider not in PROVIDERS and body.provider != "llamacpp":
        raise AppError("UNKNOWN_PROVIDER", provider=body.provider)
    general = forgetting.ensure_set(session)
    eval_run = EvalRun(set_id=general.id, models_json=json.dumps([body.model_dump(), trained]))
    session.add(eval_run)
    session.commit()
    session.refresh(eval_run)
    request.app.state.evals.start(eval_run.id)
    return {"eval_run_id": eval_run.id, "set_id": general.id, "targets": [body.model_dump(), trained]}


@router.get("/api/evals/runs/{run_id}/forgetting")
def forgetting_report(run_id: str, session: SessionDep) -> dict:
    from ..services import forgetting

    warn = float(settings_router.read_all(session)["training.forget_warn_points"])
    return forgetting.report(session, run_id, warn)


@router.get("/api/myai/{ai_id}/dpo")
def dpo_status(ai_id: str, session: SessionDep) -> dict:
    """How many preference pairs the Review page gives this AI (corrections with both answers)."""
    profile = _profile(session, ai_id)
    exclude = myai_service.write_eval_exclude(session, profile)
    return {"pairs": len(dpo_data.pairs(session, exclude)), "min_for_validation": dpo_data.MIN_FOR_VALIDATION}


@router.post("/api/training/stop")
def stop(request: Request, at_checkpoint: bool = False) -> dict:
    """Stop now (saved at once), or at the run's next checkpoint (at_checkpoint)."""
    manager = _manager(request)
    job = manager.stop_at_checkpoint() if at_checkpoint else manager.stop()
    return {"job": job.to_dict() if job else None}


def _estimate_b(weights_bytes: Any) -> float | None:
    """Billions of parameters, guessed from the weights' size at 2 bytes each (bf16 / fp16, how
    most models are published); a rough guide, shown as an estimate."""
    return round(weights_bytes / 2e9, 1) if isinstance(weights_bytes, int) and weights_bytes > 0 else None


@router.get("/api/training/base-models")
async def base_models(request: Request) -> list[dict]:
    """Base models to train from, checked on Hugging Face (license tag, size), each with its size
    on disk if already downloaded; then other chat models found in the Hugging Face cache."""
    have = await asyncio.to_thread(training_catalog.downloaded)
    listed = [
        {k: v for k, v in m.items() if k != "template"}
        | {"answers_only": bool(m["template"]), "downloaded_bytes": have.get(m["repo"])}
        for m in training_catalog.BASE_MODELS
    ]
    known = {m["repo"] for m in training_catalog.BASE_MODELS}
    # originals of the GGUF models downloaded for chat (found earlier on the user's request)
    found = training_catalog.load_originals(request.app.state.cfg.data_dir).get("items", [])
    originals = []
    for o in found:
        repo = o.get("original")
        if o.get("status") != "trainable" or not repo or repo in known or repo in {x["repo"] for x in originals}:
            continue
        originals.append(
            {
                "repo": repo,
                "params_b": _estimate_b(o.get("weights_bytes")),
                "params_estimated": True,
                "license": o.get("license"),
                "note": "original",
                "answers_only": False,
                "downloaded_bytes": have.get(repo),
                "from_gguf": o.get("gguf"),
                "weights_bytes": o.get("weights_bytes"),
                "gated": bool(o.get("gated")),
            }
        )
    known |= {x["repo"] for x in originals}
    extra = [
        {
            "repo": repo,
            "params_b": None,
            "license": None,
            "note": "downloaded",
            "answers_only": False,
            "downloaded_bytes": size,
        }
        for repo, size in sorted(have.items())
        if repo not in known
    ]
    return listed + originals + extra


@router.get("/api/training/originals")
def originals(request: Request) -> dict:
    """What the last lookup found (kept on this PC; no network)."""
    return training_catalog.load_originals(request.app.state.cfg.data_dir)


@router.post("/api/training/originals")
async def find_originals(request: Request) -> dict:
    """Look up on Hugging Face the original of each GGUF model in LM Studio's folder (the model it
    was made from, which can be trained when it has safetensors weights). Only on request."""
    from ..models import now
    from ..system import _lmstudio_folder

    ggufs = training_catalog.lmstudio_ggufs(_lmstudio_folder())
    items = await asyncio.to_thread(training_catalog.find_originals, ggufs, training_catalog.hf_fetch)
    return training_catalog.save_originals(request.app.state.cfg.data_dir, items, now().isoformat())


@router.get("/api/training/setup")
def setup_status(request: Request, session: SessionDep) -> dict:
    """What a first-time user still needs before training, and the setup task being run."""
    python = service.train_python(settings_router.read_all(session))
    task = request.app.state.setup.current
    return {
        "python": str(python),
        "python_found": python.is_file(),
        "llama_cpp": service.llama_cpp_dir() is not None,
        "visual_cpp": setup_tasks.visual_cpp(),
        "base_python": setup_tasks.python_spec(),
        "tools_folder": str(service.tools_root()),
        "git": shutil.which("git") is not None,
        # The CUDA build that suits this card (the newest cards need cu128)
        "cuda_suggested": setup_tasks.suggest_cuda(system.gpu_capability()),
        "task": task.to_dict() if task else None,
    }


class SetupBody(BaseModel):
    cuda: str = Field(default="cu126", max_length=10)


@router.post("/api/training/setup/{task}")
async def run_setup(task: str, body: SetupBody, request: Request) -> dict:
    """Run one prepared setup step (the training environment, or llama.cpp for GGUF export)."""
    if task not in setup_tasks.TASKS:
        raise AppError("TRAINING_INVALID", 404, field="task")
    if request.app.state.training.busy():
        raise AppError("TRAINING_BUSY", 409)
    return request.app.state.setup.start(task, body.cuda).to_dict()


@router.post("/api/training/setup-stop")
def stop_setup(request: Request) -> dict:
    task = request.app.state.setup.stop()
    return {"task": task.to_dict() if task else None}


class NoteBody(BaseModel):
    note: str = Field(default="", max_length=service.NOTE_MAX)


@router.put("/api/myai/{ai_id}/runs/{run}/note")
def put_note(ai_id: str, run: str, body: NoteBody, session: SessionDep) -> dict:
    """Experiment log: the user's note on a run (what changed, expected, happened)."""
    profile = _profile(session, ai_id)
    service.write_note(Path(profile.folder), run, body.note)
    return {"run": run, "note": body.note}


@router.get("/api/myai/{ai_id}/runs")
def list_runs(ai_id: str, session: SessionDep) -> list[dict]:
    """Each run, with: memorized (its final training loss is near zero: it most likely learned
    its data by heart) and evaluated (its trained version was in a finished run of the AI's
    evaluation set)."""
    from ..models import EvalRun

    profile = _profile(session, ai_id)
    tested: set[str] = set()
    if profile.eval_set_id:
        for e in session.exec(select(EvalRun).where(EvalRun.set_id == profile.eval_set_id)):
            if e.status == "done":  # an evaluation run that finished (its status is "done")
                tested |= {m.get("model") for m in json.loads(e.models_json or "[]") if isinstance(m, dict)}
    deployed = {}
    for v in session.exec(select(AIVersion).where(AIVersion.ai_id == ai_id)):
        cfg = json.loads(v.config_json or "{}")
        if cfg.get("run") and cfg.get("deploy_model"):
            deployed[cfg["run"]] = cfg["deploy_model"]
    out = []
    for r in service.runs(Path(profile.folder)):
        loss = r["metrics"].get("train_loss")
        model = deployed.get(r["run"])
        memorized = loss is not None and loss < training_risks.MEMORIZED_LOSS
        out.append({**r, "memorized": memorized, "evaluated": bool(model and model in tested) if model else None})
    return out


def _run_versions(session: Session, ai_id: str, sha: str | None, run: str) -> list[AIVersion]:
    """The trained version registered from this run (not one from another run that happens to
    have the very same file)."""
    if not sha:
        return []
    rows = session.exec(select(AIVersion).where(AIVersion.ai_id == ai_id, AIVersion.sha256 == sha))
    return [v for v in rows if json.loads(v.config_json or "{}").get("run") == run]


@router.get("/api/myai/{ai_id}/runs/{run}/delete-preview")
def delete_run_preview(ai_id: str, run: str, session: SessionDep) -> dict:
    profile = _profile(session, ai_id)
    parts = service.run_parts(Path(profile.folder), run)
    ids = [v.id for v in _run_versions(session, ai_id, parts["sha256"], run)]
    chats = session.exec(select(Chat.id).where(Chat.ai_version_id.in_(ids))).all() if ids else []  # type: ignore[union-attr]
    return {
        "bytes": parts["bytes"],
        "gguf": parts["paths"]["gguf"].name if parts["paths"]["gguf"] else None,
        "registered": bool(ids),
        "chats": len(chats),
    }


@router.delete("/api/myai/{ai_id}/runs/{run}")
async def delete_run(ai_id: str, run: str, request: Request, session: SessionDep) -> dict:
    """Delete one training run: its GGUF (so LM Studio no longer lists it), its training folder
    and its version record, and its trained version in the app. Chats that used that version
    move to the newest trained version left, or back to a plain chat if none is left."""
    profile = _profile(session, ai_id)
    job = _manager(request).job
    if _manager(request).busy() and job and job.ai_id == ai_id and job.run == run:
        raise AppError("TRAINING_BUSY", 409)
    parts = service.run_parts(Path(profile.folder), run)
    # LM Studio keeps a loaded model's file open: unload this AI's models first
    try:
        lmstudio = get_provider("lmstudio", session)
        slug = Path(profile.folder).name
        for key in await lmstudio.list_loaded():
            if slug in key:
                await lmstudio.unload(key)
    except AppError:
        pass  # not running: nothing holds the file
    freed = await asyncio.to_thread(service.delete_run_files, parts)
    gone = _run_versions(session, ai_id, parts["sha256"], run)
    for v in gone:
        session.delete(v)
    session.flush()
    moved = 0
    if gone:
        replacement = myai_service.latest_trained(session, ai_id)
        target = json.loads(replacement.config_json) if replacement else None
        for chat in session.exec(select(Chat).where(Chat.ai_version_id.in_([v.id for v in gone]))):  # type: ignore[union-attr]
            if replacement and target and target.get("deploy_model"):
                chat.ai_version_id = replacement.id
                chat.provider, chat.model = target["deploy_provider"], target["deploy_model"]
            else:
                chat.ai_id = chat.ai_version_id = None
                chat.model = None  # its model is gone: the user picks one
            session.add(chat)
            moved += 1
    session.commit()
    from .myai import refresh_deploys

    await refresh_deploys(session, profile)  # the files left may now have other names in LM Studio
    myai_service.write_manifest(session, profile)
    return {"deleted": run, "bytes": freed, "chats_moved": moved}


# --- Training data written by a bigger model (drafts the user accepts one by one) ------------


class GenerateBody(BaseModel):
    provider: str = Field(max_length=20)
    model: str = Field(min_length=1, max_length=300)
    # empty: questions like the AI's own data (some of its questions are given as examples)
    topic: str = Field(default="", max_length=teacher_data.MAX_TOPIC)
    count: int = Field(default=20, ge=1, le=teacher_data.MAX_COUNT)
    language: str = "lo"


class ReworkBody(BaseModel):
    provider: str = Field(max_length=20)
    model: str = Field(min_length=1, max_length=300)
    mode: Literal["translate", "rephrase"]
    file: str = Field(min_length=1, max_length=100)  # a source file of the AI
    target: Literal["lo", "th", "en"] = "lo"  # translate: into this language
    limit: int = Field(default=20, ge=1, le=50)


class AcceptBody(BaseModel):
    question: str | None = Field(default=None, max_length=4000)
    answer: str | None = Field(default=None, max_length=20000)


def _teacher(request: Request) -> teacher_data.TeacherData:
    return request.app.state.teacher_data


@router.get("/api/myai/{ai_id}/drafts")
def list_drafts(ai_id: str, request: Request, session: SessionDep) -> dict:
    profile = _profile(session, ai_id)
    job = _teacher(request).job
    return {
        "drafts": teacher_data.read_drafts(Path(profile.folder)),
        "job": job.to_dict() if job and job.ai_id == ai_id else None,
    }


@router.post("/api/myai/{ai_id}/drafts/generate")
async def generate_drafts(ai_id: str, body: GenerateBody, request: Request, session: SessionDep) -> dict:
    """The teacher (one of the user's own chat models) writes question-answer drafts."""
    profile = _profile(session, ai_id)
    provider = get_provider(body.provider, session)
    exclude = myai_service.write_eval_exclude(session, profile)
    job = _teacher(request).start(
        ai_id, Path(profile.folder), exclude, provider, body.model, body.topic, body.count, body.language
    )
    return {"drafts": teacher_data.read_drafts(Path(profile.folder)), "job": job.to_dict()}


class FromDocumentBody(BaseModel):
    provider: str = Field(max_length=20)
    model: str = Field(min_length=1, max_length=300)
    document_id: str = Field(min_length=1, max_length=64)
    count: int = Field(default=20, ge=1, le=teacher_data.MAX_COUNT)
    language: str = "lo"


@router.post("/api/myai/{ai_id}/drafts/from-document")
async def drafts_from_document(ai_id: str, body: FromDocumentBody, request: Request, session: SessionDep) -> dict:
    """The teacher writes question-answer drafts from a document of the Documents page (its text,
    passage by passage), answered only from what it says."""
    from ..models import Chunk, Document

    profile = _profile(session, ai_id)
    doc = session.get(Document, body.document_id)
    if doc is None:
        raise AppError("DOCUMENT_NOT_FOUND", 404, document_id=body.document_id)
    chunks = session.exec(select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.ordinal)).all()
    provider = get_provider(body.provider, session)
    exclude = myai_service.write_eval_exclude(session, profile)
    job = _teacher(request).start_document(
        ai_id, Path(profile.folder), exclude, provider, body.model, doc.name,
        teacher_data.passages([c.text for c in chunks]), body.count, body.language,
    )  # fmt: skip
    return {"drafts": teacher_data.read_drafts(Path(profile.folder)), "job": job.to_dict()}


@router.post("/api/myai/{ai_id}/drafts/rework")
async def rework_drafts(ai_id: str, body: ReworkBody, request: Request, session: SessionDep) -> dict:
    """The teacher translates rows of a source file (answers in another language) or rephrases
    their questions, as drafts to read before they count."""
    profile = _profile(session, ai_id)
    provider = get_provider(body.provider, session)
    exclude = myai_service.write_eval_exclude(session, profile)
    job = _teacher(request).start_rework(
        ai_id, Path(profile.folder), exclude, provider, body.model, body.mode, body.file, body.target, body.limit
    )
    return {"drafts": teacher_data.read_drafts(Path(profile.folder)), "job": job.to_dict()}


@router.post("/api/myai/{ai_id}/drafts/cancel")
async def cancel_drafts(ai_id: str, request: Request, session: SessionDep) -> dict:
    _teacher(request).cancel()
    return list_drafts(ai_id, request, session)


@router.post("/api/myai/{ai_id}/drafts/accept-all")
def accept_all_drafts(ai_id: str, request: Request, session: SessionDep) -> dict:
    profile = _profile(session, ai_id)
    if _teacher(request).busy():
        raise AppError("GENERATE_BUSY", 409)  # drafts are still being written
    from ..services import data_backups

    if teacher_data.read_drafts(Path(profile.folder)):
        data_backups.take(Path(profile.folder), "accept_all")  # a translation replaces its row
    teacher_data.accept_all(Path(profile.folder))
    return list_drafts(ai_id, request, session)


@router.post("/api/myai/{ai_id}/drafts/reject-all")
def reject_all_drafts(ai_id: str, request: Request, session: SessionDep) -> dict:
    profile = _profile(session, ai_id)
    if _teacher(request).busy():
        raise AppError("GENERATE_BUSY", 409)
    teacher_data.reject_all(Path(profile.folder))
    return list_drafts(ai_id, request, session)


@router.post("/api/myai/{ai_id}/drafts/{draft_id}/accept")
def accept_draft(ai_id: str, draft_id: str, body: AcceptBody, request: Request, session: SessionDep) -> dict:
    profile = _profile(session, ai_id)
    teacher_data.accept(Path(profile.folder), draft_id, body.question, body.answer)
    return list_drafts(ai_id, request, session)


@router.delete("/api/myai/{ai_id}/drafts/{draft_id}")
def reject_draft(ai_id: str, draft_id: str, request: Request, session: SessionDep) -> dict:
    profile = _profile(session, ai_id)
    teacher_data.reject(Path(profile.folder), draft_id)
    return list_drafts(ai_id, request, session)


# --- General data mix ("replay") ---------------------------------------------------------------


def _mix(request: Request):
    return request.app.state.general_mix


def _mix_status(request: Request, profile: AIProfile) -> dict:
    from ..services import general_mix

    job = _mix(request).job
    return {
        **general_mix.status(Path(profile.folder)),
        "job": job.to_dict() if job and job.ai_id == profile.id else None,
    }


@router.get("/api/myai/{ai_id}/general-mix")
def general_mix_status(ai_id: str, request: Request, session: SessionDep) -> dict:
    return _mix_status(request, _profile(session, ai_id))


@router.post("/api/myai/{ai_id}/general-mix")
async def general_mix_build(ai_id: str, body: ForgetBody, request: Request, session: SessionDep) -> dict:
    """The chosen chat model (normally the base model as installed) answers the general prompts."""
    profile = _profile(session, ai_id)
    provider = get_provider(body.provider, session)
    _mix(request).start(ai_id, Path(profile.folder), provider, body.model)
    return _mix_status(request, profile)


@router.post("/api/myai/{ai_id}/general-mix/cancel")
async def general_mix_cancel(ai_id: str, request: Request, session: SessionDep) -> dict:
    _mix(request).cancel()
    return _mix_status(request, _profile(session, ai_id))
