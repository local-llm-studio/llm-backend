"""Video (Phase 14 item 118): setup into its own folder, one video at a time, progress, the file."""

import asyncio
import json
import time
from pathlib import Path

from app.routers import video as video_router
from app.services import remote
from app.services import video as service


def test_frames_and_choices():
    assert service.frames_for(5) == 121 and service.frames_for(2) == 49
    assert all((service.frames_for(s) - 1) % 4 == 0 for s in service.SECONDS)
    assert service.SIZES["landscape"] == (1280, 704) and service.STEPS["standard"] == 30
    assert service.MODEL["license"] == "Apache-2.0" and len(service.MODEL["revision"]) == 40


def test_setup_installs_into_its_own_folder_then_downloads_the_pinned_model(tmp_path):
    calls: list[tuple[list[str], str | None]] = []

    def runner(args, env, stdin, timeout):
        calls.append((args, stdin))
        if "pip" in args:
            site = Path(args[args.index("--target") + 1])
            (site / "torch").mkdir(parents=True)
            (site / "diffusers").mkdir()
        return 0

    setup = service.VideoSetup(tmp_path, runner=runner)
    setup.start()
    for _ in range(300):
        if setup.state == "idle":
            break
        time.sleep(0.01)
    assert setup.state == "idle" and setup.status()["libraries"] and setup.status()["model"]
    pip_args, _ = calls[0]
    assert pip_args[pip_args.index("--target") + 1] == str(service.site_dir(tmp_path))
    assert service.TORCH_INDEX in pip_args and "diffusers>=0.35" in pip_args
    download_args, stdin = calls[1]
    assert download_args[-2:] == ["app.video_worker", "download"]
    job = json.loads(stdin)
    assert job["repo"] == service.MODEL["repo"] and job["revision"] == service.MODEL["revision"]


def test_a_failed_install_is_reported(tmp_path):
    setup = service.VideoSetup(tmp_path, runner=lambda *a: 1)
    setup.start()
    for _ in range(300):
        if setup.state == "error":
            break
        time.sleep(0.01)
    assert setup.state == "error" and setup.error == "libraries"


class FakeProcess:
    """What asyncio.create_subprocess_exec gives back, for a worker that writes the video."""

    def __init__(self, job_out: dict, code=0, lines=(b"PROGRESS 1 2\n", b"PROGRESS 2 2\n"), err=b""):
        self._job_out, self._code = job_out, code
        self.stdout = self._lines(lines)
        self.stderr = self._lines([err] if err else [])
        self.stdin = self
        self.killed = False

    @staticmethod
    async def _lines(lines):
        for line in lines:
            await asyncio.sleep(0.01)
            yield line

    def write(self, data: bytes) -> None:
        self._job_out.update(json.loads(data))

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        if self._code == 0:
            Path(self._job_out["out"]).write_bytes(b"\x00\x00\x00\x18ftypmp42")

    async def wait(self) -> int:
        return self._code

    def kill(self) -> None:
        self.killed = True


def _installed(data_dir: Path) -> None:
    site = service.site_dir(data_dir)
    (site / "torch").mkdir(parents=True)
    (site / "diffusers").mkdir()
    (site / ".lls-complete").write_text("ok")
    service.model_dir(data_dir).mkdir(parents=True)
    (service.model_dir(data_dir) / ".lls-complete").write_text("rev")


def _wait(client, video_id, status, seconds=5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        row = next(v for v in client.get("/api/videos").json() if v["id"] == video_id)
        if row["status"] == status:
            return row
        time.sleep(0.05)
    raise AssertionError(row)


def test_a_video_is_made_with_progress_and_can_be_downloaded(client, cfg, monkeypatch):
    assert client.post("/api/videos", json={"prompt": "a cat"}).json()["error"]["code"] == "VIDEO_NOT_INSTALLED"
    _installed(cfg.data_dir)
    jobs: list[dict] = []

    async def fake_start(job):
        jobs.append({})
        return FakeProcess(jobs[-1])

    async def no_unload():
        return None

    client.app.state.videos._start = fake_start
    monkeypatch.setattr(video_router, "_unload_chat_models", no_unload)
    assert client.post("/api/videos", json={"prompt": "a cat", "shape": "square"}).status_code == 400
    body = {"prompt": "a cat walking in rice fields", "seconds": 2, "quality": "fast"}
    v = client.post("/api/videos", json=body).json()
    assert v["status"] == "queued" and v["width"] == 1280 and v["steps"] == 20
    done = _wait(client, v["id"], "done")
    assert done["has_file"] and done["step"] == 20
    job = jobs[0]
    assert job["frames"] == 49 and job["prompt"] == "a cat walking in rice fields" and job["image"] is None
    r = client.get(f"/api/videos/{v['id']}/file")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    assert client.delete(f"/api/videos/{v['id']}").json() == {"deleted": v["id"]}
    assert not (cfg.data_dir / "videos" / f"{v['id']}.mp4").exists()


def test_a_failing_worker_is_shown_with_what_it_said(client, cfg, monkeypatch):
    _installed(cfg.data_dir)

    async def fake_start(job):
        return FakeProcess({}, code=1, lines=(b"PROGRESS 1 30\n",), err=b"CUDA out of memory\n")

    async def no_unload():
        return None

    client.app.state.videos._start = fake_start
    monkeypatch.setattr(video_router, "_unload_chat_models", no_unload)
    v = client.post("/api/videos", json={"prompt": "a dog"}).json()
    failed = _wait(client, v["id"], "failed")
    assert failed["error_code"] == "VIDEO_FAILED" and "out of memory" in failed["error_detail"]


def test_phones_cannot_make_videos():
    assert not remote.allowed("POST", "/api/videos") and not remote.allowed("GET", "/api/video/status")


def test_the_pc_is_checked_before_the_download_is_suggested(client, monkeypatch, tmp_path):
    from app import system

    GB = 1024**3

    def pc(vram, ram, free):
        gpu = (
            {"status": "ok", "name": "NVIDIA RTX", "vram_total_bytes": vram * GB} if vram else {"status": "unavailable"}
        )
        monkeypatch.setattr(system, "gpu_info", lambda: gpu)
        monkeypatch.setattr(system, "ram_info", lambda: {"status": "ok", "total_bytes": int(ram * GB)})
        monkeypatch.setattr(service.shutil, "disk_usage", lambda p: type("U", (), {"free": free * GB})())
        return service.machine_check(tmp_path)

    rtx_5070_ti = pc(16, 31.8, 500)
    assert rtx_5070_ti["verdict"] == "ok" and rtx_5070_ti["reasons"] == []
    assert pc(12, 31.8, 500)["reasons"] == ["tight_vram"] and pc(12, 31.8, 500)["verdict"] == "maybe"
    assert pc(16, 15.4, 500)["reasons"] == ["tight_ram"]  # a 16 GB PC reports a little less
    laptop = pc(4, 15.4, 569)
    assert laptop["verdict"] == "no" and laptop["reasons"] == ["low_vram", "tight_ram"]
    assert pc(None, 32, 500)["reasons"] == ["no_gpu"]
    assert pc(24, 64, 20)["reasons"] == ["low_disk"] and pc(24, 64, 20)["verdict"] == "no"
    # shown before setup only
    assert client.get("/api/video/status").json()["machine"]["need"]["vram_gb"] == 16
