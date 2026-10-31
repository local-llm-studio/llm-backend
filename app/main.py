"""FastAPI app factory and the `python -m app.main` entry point."""

import asyncio
import faulthandler
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .agent import browser as agent_browser
from .agent import builtin, command, files, plan  # noqa: F401 — registers the agent tools
from .agent.approvals import Approvals
from .agent.paths import protected_folders
from .config import Settings, settings
from .data_location import apply_pending_move
from .db import get_engine, init_engine, migrate, recover_interrupted
from .errors import AppError, app_error_handler
from .extras import Installer
from .rag.indexer import Indexer, mark_interrupted
from .rag.store import VectorStore
from .routers import (
    agent,
    attachments,
    backup,
    blind,
    board,
    canvas,
    catalog,
    cer,
    chats,
    compare,
    evals,
    extras,
    folders,
    health,
    images,
    io,
    knowledge,
    llama,
    memories,
    myai,
    prompts,
    providers,
    review,
    sandbox,
    schedules,
    skills,
    stats,
    tasks,
    training,
    training_schedule,
    translate,
    updates,
    voice,
    voices,
)
from .routers import ocr as ocr_router
from .routers import remote as remote_router
from .routers import settings as settings_router
from .routers import system as system_router
from .routers import video as video_router
from .security import OriginGuard, SecurityHeaders
from .services import evals as eval_service
from .services.evals import EvalRunner
from .services.pulls import PullManager
from .services.pyodide import PyodideSetup
from .services.setup_tasks import SetupRunner
from .services.training import TrainingManager
from .services.updates import Updater
from .system import SystemCache, free_vram_bytes
from .translate.service import Translator
from .voice.engines import Engines
from .voice.models import Downloads
from .voice.stt import WhisperService
from .voice.tts import LaoTTS

log = logging.getLogger("llm_studio")

# Model downloads are explicit; never send usage telemetry to Hugging Face.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


async def unload_idle_voice(app: FastAPI, every: float = 60.0) -> None:
    """Free Whisper and TTS memory (and VRAM) after the idle time set in Settings."""
    while True:
        await asyncio.sleep(every)
        try:
            # In a worker thread: nothing here may block the event loop (it serves every request).
            await asyncio.to_thread(_unload_idle_once, app)
        except Exception:
            log.exception("Idle unload check failed")


def _unload_idle_once(app: FastAPI) -> None:
    app.state.llama.unload_if_idle()  # the built-in engine for My AI: its own fixed idle time
    minutes = _setting("voice.idle_unload_minutes")
    if minutes:
        services = (app.state.whisper, app.state.wake_whisper, app.state.tts, app.state.translator,
                    app.state.voice_engines)  # fmt: skip
        for service in services:
            if service.unload_if_idle(minutes * 60):
                _free_cuda_memory()


def _free_cuda_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _setting(key: str):
    from sqlmodel import Session

    from .db import get_engine
    from .routers.settings import read_all

    with Session(get_engine()) as s:
        return read_all(s)[key]


def create_app(cfg: Settings = settings, port: int | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        apply_pending_move(cfg.location_file, cfg.data_dir)
        cfg.ensure_dirs()
        migrate(cfg.db_path, cfg.backups_dir)
        engine = init_engine(cfg.db_path)
        recovered = recover_interrupted(engine)
        mark_interrupted(engine)
        attachments.cleanup(engine, cfg.data_dir)
        from sqlmodel import Session as _Session

        from .routers.chats import delete_temporary

        with _Session(engine) as s:
            delete_temporary(s)  # temporary chats never outlive the app
        eval_service.mark_interrupted(engine)
        from .agent import bench as agent_bench

        agent_bench.mark_interrupted(engine)
        from .agent import tasks as agent_tasks

        agent_tasks.mark_interrupted(engine)
        from .services import video as video_service

        video_service.mark_interrupted(engine)
        if recovered:
            log.info("Marked %d unfinished replies as interrupted", recovered)
        idle_task = asyncio.create_task(unload_idle_voice(app))
        backup_task = asyncio.create_task(backup.scheduled_backups(app))
        from .services import schedules as schedule_service

        app.state.schedule_runs = set()  # Run now tasks, kept so they are not collected early
        schedule_task = asyncio.create_task(schedule_service.scheduled_prompts(app))
        # a training run the user scheduled for later (e.g. at night)
        train_task = asyncio.create_task(training_schedule.scheduled_training(app))
        # T-21: phone access, when it was left on
        app.state.remote.port = int(_setting("remote.port"))
        if _setting("remote.enabled"):
            try:
                await app.state.remote.start()
            except AppError as e:
                log.warning("Phone access did not start: %s", e.code)
        yield
        # armed first: a step below that hangs or fails (e.g. a second Ctrl+C) must not keep the
        # process (and app.lock) alive; only the real server arms it (run()), never a test app
        if getattr(app.state, "exit_watchdog", False):
            start_exit_watchdog(cfg.data_dir, app)
        for t in (idle_task, backup_task, schedule_task, train_task, *app.state.schedule_runs):
            t.cancel()
        # each step on its own: one that fails does not skip the others
        for step in (app.state.remote.stop, agent_browser.POOL.shutdown, app.state.videos.shutdown):
            try:
                await step()
            except Exception:
                log.exception("Shutdown step failed")
        state = app.state
        stops = (state.approvals.cancel, state.pulls.shutdown, state.training.shutdown, state.setup.shutdown,
                 state.indexer.shutdown, state.evals.shutdown, state.bench.shutdown, state.tasks.shutdown,
                 state.voice_engines.shutdown, state.llama.shutdown, state.quantize.shutdown)  # fmt: skip
        for stop in stops:
            try:
                stop()
            except Exception:
                log.exception("Shutdown step failed")
        engine.dispose()

    app = FastAPI(title="Local LLM Studio", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.port = port or cfg.port
    app.state.cfg = cfg
    app.state.system_cache = SystemCache()
    app.state.pulls = PullManager()
    app.state.training = TrainingManager()
    app.state.setup = SetupRunner()
    app.state.approvals = Approvals()
    app.state.evals = EvalRunner(get_engine, lambda: app.state.translator, lambda: app.state.llama)
    app.state.agent_protected = protected_folders(cfg.data_dir)
    from .agent.bench import BenchRunner

    app.state.bench = BenchRunner(get_engine, cfg.data_dir, app.state.agent_protected)
    from .agent.tasks import TaskRunner

    app.state.pyodide = PyodideSetup(cfg.data_dir)
    from .services.images import ImageSetup

    app.state.images = ImageSetup(cfg.data_dir)
    from .services.llama_server import LlamaEngine

    app.state.llama = LlamaEngine(cfg.data_dir)
    from .services.quantize import QuantizeJobs

    app.state.quantize = QuantizeJobs(cfg.data_dir)
    from .agent import builtin as agent_builtin
    from .agent.client_exec import ClientExec
    from .services import pyodide as pyodide_service

    agent_builtin.python_ready = lambda: pyodide_service.installed(cfg.data_dir)
    app.state.client_exec = ClientExec()
    app.state.tasks = TaskRunner(get_engine, cfg.data_dir, app.state.agent_protected, app.state.approvals)
    app.state.indexer = Indexer(get_engine, VectorStore(cfg.data_dir / "knowledge" / "vectors.db"))
    models_root = cfg.data_dir / "models"
    app.state.downloads = Downloads(models_root)
    app.state.whisper = WhisperService(
        models_root,
        size=lambda: _setting("voice.whisper_model"),
        free_vram_bytes=free_vram_bytes,
        device=lambda: _setting("voice.device"),
    )
    # its own model for the wake phrase, so listening for it never unloads the one you talk with
    from .voice.models import wake_size

    app.state.wake_whisper = WhisperService(
        models_root,
        size=lambda: wake_size(models_root, _setting("voice.whisper_model")),
        free_vram_bytes=free_vram_bytes,
        device=lambda: _setting("voice.device"),
    )
    app.state.tts = LaoTTS(models_root)
    from .services.cer import CerRunner

    app.state.cer = CerRunner(get_engine, app.state.whisper)  # CER on Voice Studio's takes
    app.state.translator = Translator(models_root)
    # Voice Studio: engines in their own environments
    app.state.voice_engines = Engines(cfg.data_dir, device=lambda: _setting("voice.device"))
    app.state.installer = Installer()
    from .services import ocr as ocr_service

    app.state.ocr_path = lambda: _setting("ocr.tesseract_path")
    ocr_service.configure(cfg.data_dir, app.state.ocr_path)
    app.state.ocr_setup = ocr_service.OcrSetup(cfg.data_dir)
    agent_browser.configure(cfg.data_dir)  # T-22
    app.state.chromium = agent_browser.ChromiumSetup(cfg.data_dir)
    from .services import video as video_service

    app.state.video_setup = video_service.VideoSetup(cfg.data_dir)
    from .services.teacher_data import TeacherData

    app.state.teacher_data = TeacherData()  # drafts written by a bigger model
    from .services.general_mix import GeneralMix

    app.state.general_mix = GeneralMix()  # general "replay" rows against forgetting
    app.state.videos = video_service.VideoJobs(cfg.data_dir, get_engine)
    app.state.updater = Updater(cfg.data_dir / "updates")
    app.state.update_release = None
    app.state.voice_status = app.state.whisper.status
    app.add_exception_handler(AppError, app_error_handler)
    app.add_middleware(OriginGuard, get_port=lambda: app.state.port, dev_origin=cfg.dev_origin)
    app.add_middleware(SecurityHeaders)
    # outermost: marks and checks requests on the phone listener before anything else (T-21)
    from .remote_guard import RemoteGuard
    from .services.remote import RemoteServer

    app.state.remote = RemoteServer(app, cfg.data_dir, 8766)
    app.add_middleware(RemoteGuard, get_remote=lambda: app.state.remote)
    app.include_router(health.router)
    app.include_router(settings_router.router)
    app.include_router(providers.router)
    app.include_router(chats.router)
    app.include_router(folders.router)
    app.include_router(tasks.router)
    app.include_router(io.router)
    app.include_router(review.router)
    app.include_router(compare.router)
    app.include_router(knowledge.router)
    app.include_router(agent.router)
    app.include_router(canvas.router)
    app.include_router(images.router)
    app.include_router(llama.router)
    app.include_router(board.router)
    app.include_router(prompts.router)
    app.include_router(skills.router)
    app.include_router(sandbox.router)
    app.include_router(schedules.router)
    app.include_router(stats.router)
    app.include_router(backup.router)
    app.include_router(memories.router)
    app.include_router(myai.router)
    app.include_router(training.router)
    app.include_router(training_schedule.router)
    app.include_router(attachments.router)
    app.include_router(evals.router)
    app.include_router(blind.router)
    app.include_router(cer.router)
    app.include_router(translate.router)
    app.include_router(extras.router)
    app.include_router(ocr_router.router)
    app.include_router(remote_router.router)
    app.include_router(video_router.router)
    app.include_router(updates.router)
    app.include_router(catalog.router)
    app.include_router(system_router.router)
    app.include_router(voice.router)
    app.include_router(voices.router)

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    def api_not_found(rest: str):
        return JSONResponse(AppError("NOT_FOUND", 404).body(), status_code=404)

    _mount_frontend(app, cfg.frontend_dist)
    return app


def _mount_frontend(app: FastAPI, dist: Path) -> None:
    """In production FastAPI serves the built frontend; unknown paths fall back to index.html."""
    index = dist / "index.html"
    if not index.exists():
        return
    if (dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    # the page is asked for again each time (a new install brings new asset names); the assets
    # themselves have a hash in their names
    fresh = {"Cache-Control": "no-cache"}

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        file = (dist / path).resolve()
        if path and file.is_file() and file.is_relative_to(dist.resolve()) and file != index.resolve():
            return FileResponse(file)
        return FileResponse(index, headers=fresh)


SHUTDOWN_SECONDS = 5  # longest wait for open connections when the app stops
RESTART_EXIT_CODE = 75  # "start me again": the desktop shell restarts the backend on this code


EXIT_WATCHDOG_SECONDS = 15  # after shutdown starts, the process ends within this, whatever still runs
HANG_LOG = "shutdown-hang.log"


def start_exit_watchdog(data_dir: Path, app: FastAPI, seconds: float = EXIT_WATCHDOG_SECONDS) -> threading.Timer:
    """Python waits at exit for every worker thread; one that hangs (a blocked call) kept the
    backend running after Ctrl+C and kept app.lock. If the process is still alive `seconds` after
    shutdown began, write every thread's stack to DATA_DIR/shutdown-hang.log (to find the cause)
    and end the process; Windows releases app.lock with it."""
    existing = getattr(app.state, "exit_timer", None)
    if existing is not None:  # armed once (shutdown and the end of run() both ask)
        return existing

    def fire() -> None:
        try:
            with (data_dir / HANG_LOG).open("a", encoding="utf-8") as f:
                stamp = time.strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"\n--- {stamp}: still running {seconds:g} s after shutdown began\n")
                f.flush()
                faulthandler.dump_traceback(file=f, all_threads=True)
        except OSError:
            pass
        restart = bool(getattr(app.state, "restart", False))
        if restart:
            _spawn_replacement()
        os._exit(RESTART_EXIT_CODE if restart else 0)

    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    app.state.exit_timer = timer
    return timer


def _spawn_replacement() -> None:
    """Started by start.bat / start-hidden.vbs: start a new backend (same Python, same folder; a
    new console window when it had one). The desktop shell restarts the backend itself."""
    import subprocess

    if os.environ.get("LLS_DESKTOP") != "1":
        flags = 0
        if sys.platform == "win32":
            console = sys.stdout is not None and getattr(sys.stdout, "isatty", lambda: False)()
            flags = (
                subprocess.CREATE_NEW_CONSOLE if console else subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
            )
        subprocess.Popen(
            [sys.executable, "-m", "app.main"], cwd=str(Path(__file__).resolve().parents[1]), creationflags=flags
        )


def restart_after_exit() -> None:
    """Called after the server stopped and app.lock was released."""
    _spawn_replacement()
    raise SystemExit(RESTART_EXIT_CODE)


def run() -> None:
    import uvicorn

    from .instance import AlreadyRunning, InstanceLock, choose_port, write_runtime_file

    apply_pending_move(settings.location_file, settings.data_dir)
    settings.ensure_dirs()
    if sys.stdout is None or sys.stderr is None:
        # pythonw (hidden window) has no console; write output to DATA_DIR/app.log instead.
        log_file = open(settings.data_dir / "app.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = sys.stderr = log_file
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    lock = InstanceLock(settings.data_dir)
    try:
        lock.acquire()
    except AlreadyRunning:
        log.error("Local LLM Studio is already running (lock: %s)", lock.path)
        raise SystemExit(1) from None
    application = None
    try:
        port = choose_port(settings.port)
        if port != settings.port:
            log.warning("Port %d is busy, using %d instead", settings.port, port)
        write_runtime_file(settings.data_dir, port)
        log.info("Data folder: %s", settings.data_dir)
        log.info("Open http://127.0.0.1:%d", port)
        # Without a limit, shutting down waits forever for open connections (a browser tab polling
        # or reading a stream), the process never exits and keeps app.lock: start.bat then fails.
        application = create_app(settings, port)
        server = uvicorn.Server(
            uvicorn.Config(
                application,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                timeout_graceful_shutdown=SHUTDOWN_SECONDS,
            )
        )
        application.state.server = server  # Settings > Restart backend stops it (routers/system.py)
        application.state.exit_watchdog = True
        server.run()
    finally:
        lock.release()
        # also here: a second Ctrl+C (force exit) skips the app's shutdown, where it is armed too
        if application is not None:
            start_exit_watchdog(settings.data_dir, application)
    if application is not None and getattr(application.state, "restart", False):
        restart_after_exit()


if __name__ == "__main__":
    run()
