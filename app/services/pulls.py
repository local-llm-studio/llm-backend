"""Model downloads through the providers (Models page).

Each download runs as an asyncio task and keeps its latest progress here; the page polls
GET /api/pulls. Nothing is downloaded by this app itself: the provider (Ollama or LM Studio)
fetches the model into its own folder.
"""

import asyncio
import logging
import re
from dataclasses import asdict, dataclass, field

from ..errors import AppError
from ..models import new_id, now
from ..providers.base import Provider

log = logging.getLogger(__name__)

# Ollama names (library/name:tag, host/namespace/name) and LM Studio keys or Hugging Face URLs.
MODEL_NAME = re.compile(r"^[^\s\x00-\x1f\x7f]{1,300}$")


def check_model_name(model: str) -> str:
    model = model.strip()
    if not MODEL_NAME.match(model):
        raise AppError("INVALID_MODEL_NAME")
    return model


@dataclass
class PullJob:
    provider: str
    model: str
    can_cancel: bool
    quantization: str | None = None  # LM Studio, with a Hugging Face link (Models page catalog)
    id: str = field(default_factory=new_id)
    status: str = "running"  # running | done | error | cancelled
    completed: int | None = None
    total: int | None = None
    error: dict | None = None
    started_at: str = field(default_factory=lambda: now().isoformat())

    def to_dict(self) -> dict:
        return asdict(self)


class PullManager:
    def __init__(self) -> None:
        self.jobs: dict[str, PullJob] = {}
        self._tasks: dict[str, asyncio.Task] = {}

    def start(self, provider: Provider, model: str, quantization: str | None = None) -> PullJob:
        for job in self.jobs.values():
            if job.provider == provider.name and job.model == model and job.status == "running":
                return job  # already downloading
        job = PullJob(
            provider.name, model, can_cancel=provider.capabilities().can_cancel_pull, quantization=quantization
        )
        self.jobs[job.id] = job
        self._tasks[job.id] = asyncio.create_task(self._run(provider, job))
        return job

    async def _run(self, provider: Provider, job: PullJob) -> None:
        try:
            stream = (
                provider.pull(job.model, quantization=job.quantization)
                if job.quantization
                else provider.pull(job.model)
            )
            async for p in stream:
                job.completed, job.total = p.completed, p.total or job.total
                if p.done:
                    job.status = "done"
            if job.status == "running":
                job.status = "done"
        except asyncio.CancelledError:
            job.status = "cancelled"
            raise
        except AppError as e:
            job.status, job.error = "error", {"code": e.code, "params": e.params}
        except Exception as e:  # never leave a job "running" forever
            log.exception("Model download failed")
            job.status, job.error = "error", {"code": "PULL_FAILED", "params": {"detail": str(e)[:300]}}
        finally:
            self._tasks.pop(job.id, None)

    def list(self) -> list[dict]:
        return [j.to_dict() for j in sorted(self.jobs.values(), key=lambda j: j.started_at, reverse=True)]

    def remove(self, job_id: str) -> dict:
        """Cancel a running download (when the provider allows it) or clear a finished one."""
        job = self.jobs.get(job_id)
        if job is None:
            raise AppError("NOT_FOUND", 404)
        if job.status == "running":
            if not job.can_cancel:
                raise AppError("NOT_SUPPORTED", provider=job.provider, action="cancel")
            task = self._tasks.get(job_id)
            if task:
                task.cancel()
            job.status = "cancelled"
            return job.to_dict()
        del self.jobs[job_id]
        return job.to_dict()

    def shutdown(self) -> None:
        for task in self._tasks.values():
            task.cancel()
