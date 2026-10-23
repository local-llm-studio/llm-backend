"""Voice model files under DATA_DIR/models, downloaded only when the user asks.

A model counts as present only after a download finished (a `.complete` marker), so a partial
download is never loaded. Loading never contacts the network.
"""

import json
import logging
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from ..errors import AppError
from . import deps

log = logging.getLogger(__name__)

# tiny and base were dropped (2026-10-23): far too weak for Lao; small is the smallest offered
WHISPER_SIZES = ("small", "medium", "large-v3", "lao-buzzasr")
# Phase 17 item 136: Whisper large-v3 fine-tuned for Lao only (MIT, about 3.1 GB, Transformers
# format, so it runs through transformers instead of faster-whisper), pinned to the checked revision
LAO_ASR_REPO = "BuzzASR/lao"
LAO_ASR_REVISION = "14f66e21cb0b75424281ffc22ae418b220d540bc"
HF_WHISPER = {"lao-buzzasr": LAO_ASR_REPO}
# models fast enough to listen for the wake phrase all the time, smallest first
WAKE_SIZES = ("small", "medium")


def wake_size(models_root: Path, chosen: str) -> str:
    """The model that listens for the wake phrase: the chosen one, unless it is the Lao-only
    BuzzASR (slow, and it writes "Hello" in Lao letters): then a downloaded multilingual one."""
    if chosen not in HF_WHISPER:
        return chosen
    return next((s for s in WAKE_SIZES if is_downloaded(model_dir(models_root, "whisper", s))), chosen)


TTS_REPO = "facebook/mms-tts-lao"
# Lao pivot translation (Phase 7 item 37): MADLAD-400-3B-MT, Apache-2.0, int8 CTranslate2
# conversion by Nextcloud, pinned to the revision that was checked (about 3.0 GB).
TRANSLATE_REPO = "Nextcloud-AI/madlad400-3b-mt-ct2-int8"
TRANSLATE_REVISION = "aa32bbdeba7880eff2096ec044cb155a340a9400"
REVISIONS = {TRANSLATE_REPO: TRANSLATE_REVISION, LAO_ASR_REPO: LAO_ASR_REVISION}
MARKER = ".complete"
# Keep this much free after the download (bytes), so the disk is not filled to the brim.
DISK_HEADROOM = 1024**3


def repo_for(kind: str, size: str | None = None) -> str:
    if kind == "whisper":
        if size not in WHISPER_SIZES:
            raise AppError("INVALID_SETTING", key="voice.whisper_model")
        if size in HF_WHISPER:
            return HF_WHISPER[size]
        # CTranslate2 conversions used by faster-whisper's own model download.
        return f"Systran/faster-whisper-{size}"
    if kind == "tts":
        return TTS_REPO
    if kind == "translate":
        return TRANSLATE_REPO
    raise AppError("INVALID_SETTING", key="kind")


def model_dir(models_root: Path, kind: str, size: str | None = None) -> Path:
    if kind == "translate":
        return models_root / "translate" / "madlad400-3b-mt-ct2-int8"
    return models_root / "whisper" / size if kind == "whisper" else models_root / "tts" / "mms-tts-lao"  # type: ignore[operator]


def is_downloaded(path: Path) -> bool:
    return (path / MARKER).exists()


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


@dataclass
class Job:
    kind: str
    size: str | None
    state: str = "running"  # running | done | error | cancelled
    total_bytes: int | None = None
    path: Path = field(default_factory=Path)
    error_code: str | None = None
    proc: object = field(default=None, repr=False)  # the download process (Cancel stops it)

    def as_dict(self) -> dict:
        done = _dir_bytes(self.path) if self.state == "running" else (self.total_bytes or 0)
        return {
            "kind": self.kind,
            "size": self.size,
            "state": self.state,
            "total_bytes": self.total_bytes,
            "done_bytes": min(done, self.total_bytes) if self.total_bytes else done,
            "error_code": self.error_code,
        }


class Downloads:
    """One download at a time per model, in a background thread."""

    def __init__(self, models_root: Path, fetch=None):
        self.root = models_root
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._fetch = fetch or self._fetch_in_process

    @staticmethod
    def key(kind: str, size: str | None) -> str:
        return f"{kind}:{size or ''}"

    def repo_size(self, repo: str) -> int:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo, revision=REVISIONS.get(repo), files_metadata=True)
        return sum((s.size or 0) for s in info.siblings or [])

    def start(self, kind: str, size: str | None) -> Job:
        deps.require(*deps.DOWNLOAD_MODULES)
        repo = repo_for(kind, size)
        path = model_dir(self.root, kind, size)
        key = self.key(kind, size)
        with self._lock:
            job = self.jobs.get(key)
            if job and job.state == "running":
                return job
            if job and job.state == "cancelled" and job.proc is not None:
                raise AppError("DOWNLOAD_BUSY", 409)  # the cancelled one is still cleaning up
            if is_downloaded(path):
                job = Job(kind, size, "done", _dir_bytes(path), path)
                self.jobs[key] = job
                return job
            try:
                total = self.repo_size(repo)
            except Exception as e:
                log.warning("Could not read size of %s: %s", repo, e)
                raise AppError("DOWNLOAD_FAILED", 502, repo=repo) from e
            path.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(path).free
            if free < total + DISK_HEADROOM:
                raise AppError("DISK_SPACE_LOW", 507, needed=total, free=free, path=str(path))
            job = Job(kind, size, "running", total, path)
            self.jobs[key] = job
        threading.Thread(target=self._run, args=(job, repo), daemon=True).start()
        return job

    def _fetch_in_process(self, job: Job, repo: str, pinned: dict) -> None:
        """snapshot_download in its own process, so Cancel can stop it (a thread cannot be stopped).
        Only fixed arguments: the repo, its pinned revision and the folder, as JSON."""
        code = (
            "import json, sys; from huggingface_hub import snapshot_download; "
            "snapshot_download(**json.loads(sys.argv[1]))"
        )
        args = json.dumps({"repo_id": repo, "local_dir": str(job.path), **pinned})
        proc = subprocess.Popen(
            [sys.executable, "-c", code, args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        job.proc = proc
        _, err = proc.communicate()
        if proc.returncode != 0 and job.state != "cancelled":
            raise RuntimeError((err or b"").decode("utf-8", "replace")[-500:])

    def _run(self, job: Job, repo: str) -> None:
        try:
            log.info("Downloading %s into %s", repo, job.path)
            pinned = {"revision": REVISIONS[repo]} if repo in REVISIONS else {}
            self._fetch(job, repo, pinned)
            if job.state == "cancelled":
                shutil.rmtree(job.path, ignore_errors=True)  # nothing half-downloaded is kept
                return
            (job.path / MARKER).write_text("ok", encoding="utf-8")
            job.state = "done"
            log.info("Downloaded %s", repo)
        except Exception as e:
            log.exception("Download of %s failed", repo)
            job.state, job.error_code = "error", "DOWNLOAD_FAILED"
            del e
        finally:
            job.proc = None

    def cancel(self, kind: str, size: str | None) -> Job | None:
        job = self.jobs.get(self.key(kind, size))
        if job and job.state == "running":
            job.state = "cancelled"
            if job.proc is not None:
                job.proc.kill()
        return job

    def status(self, kind: str, size: str | None) -> dict:
        path = model_dir(self.root, kind, size)
        job = self.jobs.get(self.key(kind, size))
        if job and job.state != "cancelled":
            return job.as_dict()
        return {
            "kind": kind,
            "size": size,
            "state": "done" if is_downloaded(path) else "missing",
            "total_bytes": None,
            "done_bytes": _dir_bytes(path) if is_downloaded(path) else 0,
            "error_code": None,
        }
