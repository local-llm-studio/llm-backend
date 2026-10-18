"""Reading scanned pages and photos of pages (Phase 14 item 114) with Tesseract, on this PC.

- Tesseract is the UB Mannheim build for Windows. The app downloads its installer (pinned URL and
  SHA-256) and opens it when the user asks; the installer asks Windows for permission itself.
  An installed copy is also found in the usual folders or on PATH, or at a path set in Settings.
- The language files (Lao, Thai, English; tessdata_best, Apache-2.0) are downloaded into
  DATA_DIR/ocr/tessdata, each checked against its SHA-256.
- Tesseract runs with an argument list (no shell), reads the image on stdin and has a time limit.
- PDF pages without text are rendered with pypdfium2 (the `ocr` extra), at most MAX_PDF_PAGES.
"""

import hashlib
import io
import logging
import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

import httpx

from ..errors import AppError

log = logging.getLogger(__name__)

TESSDATA_COMMIT = "e12c65a915945e4c28e237a9b52bc4a8f39a0cec"  # tesseract-ocr/tessdata_best, 2024-03-09
LANGUAGES: dict[str, tuple[str, int]] = {
    # name: (sha256, bytes), checked 2026-10-19
    "lao": ("12680f24af571909d69f0dd0151ecdf657a98f000c0ca011c11f8f9dc2bf69b7", 13_532_551),
    "tha": ("ee8adab6dc69eb8df3d3c8307ae8295471b7bd7d86a06d9267aa8f479b064eac", 7_614_571),
    "eng": ("8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba", 15_400_601),
}
INSTALLER = {
    "url": "https://github.com/UB-Mannheim/tesseract/releases/download/v5.4.0.20240606/"
    "tesseract-ocr-w64-setup-5.4.0.20240606.exe",
    "sha256": "c885fff6998e0608ba4bb8ab51436e1c6775c2bafc2559a19b423e18678b60c9",
    "bytes": 50_175_248,
}
LANG_ARG = "lao+tha+eng"
TIMEOUT_S = 120
MAX_PDF_PAGES = 50
PDF_SCALE = 3.0  # 216 dpi: small Lao and Thai marks stay readable
MIN_TEXT_PER_PAGE = 25  # a PDF page with less text than this is treated as a scan
DOWNLOAD_HOSTS = ("github.com", "raw.githubusercontent.com", "objects.githubusercontent.com",
                  "release-assets.githubusercontent.com")  # fmt: skip

_data_dir: Path | None = None
_path_setting: Callable[[], str] = lambda: ""  # noqa: E731 - replaced by configure()


def configure(data_dir: Path, path_setting: Callable[[], str]) -> None:
    """Called at startup: where the language files live and how to read the Settings path."""
    global _data_dir, _path_setting
    _data_dir, _path_setting = data_dir, path_setting


def tessdata_dir(data_dir: Path) -> Path:
    return data_dir / "ocr" / "tessdata"


def languages_ready(data_dir: Path) -> list[str]:
    folder = tessdata_dir(data_dir)
    return [name for name, (_, size) in LANGUAGES.items() if (folder / f"{name}.traineddata").is_file()
            and (folder / f"{name}.traineddata").stat().st_size == size]  # fmt: skip


def find_tesseract(setting: str = "") -> Path | None:
    """The Settings path, then the usual install folders, then PATH."""
    candidates = [Path(setting)] if setting else []
    for env in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        base = os.environ.get(env)
        if base:
            sub = Path(base) / ("Programs" if env == "LOCALAPPDATA" else "") / "Tesseract-OCR" / "tesseract.exe"
            candidates.append(sub)
    found = shutil.which("tesseract")
    if found:
        candidates.append(Path(found))
    return next((c for c in candidates if c.is_file() and c.name.lower().startswith("tesseract")), None)


def pdf_extra_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("pypdfium2") is not None


def ready() -> bool:
    """Tesseract found and all language files present."""
    return (
        _data_dir is not None
        and find_tesseract(_path_setting()) is not None
        and len(languages_ready(_data_dir)) == len(LANGUAGES)
    )


def image_text(image: bytes) -> str:
    """The text in one image (PNG, JPEG, GIF, WebP, BMP, TIFF), or OCR_NOT_READY / OCR_FAILED."""
    exe = find_tesseract(_path_setting())
    if _data_dir is None or exe is None or len(languages_ready(_data_dir)) < len(LANGUAGES):
        raise AppError("OCR_NOT_READY", 409)
    args = [str(exe), "stdin", "stdout", "-l", LANG_ARG, "--tessdata-dir", str(tessdata_dir(_data_dir)), "--psm", "3"]
    try:
        done = subprocess.run(
            args,
            input=image,
            capture_output=True,
            timeout=TIMEOUT_S,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as e:
        raise AppError("OCR_FAILED", reason="timeout") from e
    except OSError as e:
        raise AppError("OCR_FAILED", reason=str(e)[:200]) from e
    if done.returncode != 0:
        raise AppError("OCR_FAILED", reason=done.stderr.decode("utf-8", "replace")[-300:])
    return done.stdout.decode("utf-8", "replace").replace("\x0c", "").strip()


def pdf_pages_text(data: bytes, page_texts: list[str]) -> list[str]:
    """Pages of a PDF with little or no text read by OCR (others kept). Needs the `ocr` extra."""
    import pypdfium2 as pdfium

    out = list(page_texts)
    pdf = pdfium.PdfDocument(data)
    try:
        done = 0
        for i in range(min(len(pdf), len(out))):
            if len(out[i].strip()) >= MIN_TEXT_PER_PAGE:
                continue
            if done >= MAX_PDF_PAGES:
                break
            bitmap = pdf[i].render(scale=PDF_SCALE, grayscale=True)
            buf = io.BytesIO()
            bitmap.to_pil().save(buf, format="PNG")
            out[i] = image_text(buf.getvalue())
            done += 1
    finally:
        pdf.close()
    return out


def wants_ocr(page_texts: list[str]) -> bool:
    """A PDF that is mostly scans: most pages have (almost) no text."""
    if not page_texts:
        return False
    empty = sum(1 for t in page_texts if len(t.strip()) < MIN_TEXT_PER_PAGE)
    return empty * 2 >= len(page_texts)


# --- setup: language files and the installer ----------------------------------------------


class Cancelled(Exception):
    """The user pressed Cancel: the download stops and its part file is deleted."""


def _download(url: str, target: Path, sha256: str, size: int, stop: threading.Event | None = None) -> None:
    """Stream a pinned file to `target`, checking host, size and SHA-256 (else nothing is kept)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    digest = hashlib.sha256()
    got = 0
    with httpx.Client(timeout=60, follow_redirects=True) as client, client.stream("GET", url) as r:
        if r.url.host not in DOWNLOAD_HOSTS:
            raise AppError("OCR_DOWNLOAD_FAILED", reason=f"unexpected host {r.url.host}")
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                if stop is not None and stop.is_set():
                    break
                got += len(chunk)
                if got > size:
                    break
                digest.update(chunk)
                f.write(chunk)
    if stop is not None and stop.is_set():
        tmp.unlink(missing_ok=True)
        raise Cancelled
    if got != size or digest.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise AppError("OCR_DOWNLOAD_FAILED", reason="checksum")
    tmp.replace(target)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OcrSetup:
    """One download at a time in a background thread: the language files or the installer."""

    def __init__(self, data_dir: Path, downloader: Callable[[str, Path, str, int], None] | None = None,
                 opener: Callable[[Path], None] | None = None):  # fmt: skip
        self.data_dir = data_dir
        self.state = "idle"  # idle | languages | installer | error
        self.error: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._download = downloader or (lambda url, target, sha, size: _download(url, target, sha, size, self._stop))
        self._open = opener or (lambda p: os.startfile(str(p)))  # noqa: S606 - the pinned installer

    def as_dict(self) -> dict:
        return {"state": self.state, "error": self.error}

    def _start(self, state: str, work: Callable[[], None]) -> None:
        with self._lock:
            if self.state in ("languages", "installer"):
                raise AppError("OCR_BUSY", 409)
            self.state, self.error = state, None
            self._stop.clear()

        def run() -> None:
            try:
                work()
                self.state = "idle"
            except Cancelled:
                self.state = "idle"
            except AppError as e:
                self.state, self.error = "error", e.code
            except Exception as e:  # noqa: BLE001 - network or disk: say so in the UI
                log.warning("OCR setup failed: %s", e)
                self.state, self.error = "error", "OCR_DOWNLOAD_FAILED"

        threading.Thread(target=run, daemon=True).start()

    def cancel(self) -> None:
        """Stop the running download (its part file is deleted; finished files are kept)."""
        if self.state in ("languages", "installer"):
            self._stop.set()

    def download_languages(self) -> None:
        def work() -> None:
            folder = tessdata_dir(self.data_dir)
            for name, (sha, size) in LANGUAGES.items():
                target = folder / f"{name}.traineddata"
                if target.is_file() and target.stat().st_size == size:
                    continue
                url = f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/{TESSDATA_COMMIT}/{name}.traineddata"
                if self._stop.is_set():
                    raise Cancelled
                self._download(url, target, sha, size)

        self._start("languages", work)

    def install_tesseract(self) -> None:
        def work() -> None:
            target = self.data_dir / "downloads" / Path(INSTALLER["url"]).name
            if not (target.is_file() and _sha256(target) == INSTALLER["sha256"]):
                self._download(INSTALLER["url"], target, INSTALLER["sha256"], INSTALLER["bytes"])
            if self._stop.is_set():
                raise Cancelled
            self._open(target)  # the installer's own window; Windows asks for permission

        self._start("installer", work)
