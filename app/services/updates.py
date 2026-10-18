"""Update check (Phase 7, after item 33). Off by default.

When the user turns it on, the app asks one release feed (GitHub Releases API by default) for the
latest version. The request carries only the app version (in the User-Agent); no cookies, no IDs.
A download is started only by the user, goes to DATA_DIR/updates/<version>/, and is accepted only
if its SHA-256 matches the release's SHA256SUMS file. The installer is not code-signed, so the app
never installs silently: it backs up the data first and then opens the installer for the user.
The newest two downloaded installers are kept, so an earlier version can be reinstalled.
"""

import hashlib
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .. import __version__
from ..errors import AppError

DEFAULT_FEED = "https://api.github.com/repos/Tompmk/local-llm-studio-download/releases/latest"
INSTALLER = "LocalLLMStudio-Setup.exe"
SUMS = "SHA256SUMS"
# Release files are served from GitHub and its download host only.
DOWNLOAD_HOSTS = {"github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"}
FEED_TIMEOUT = httpx.Timeout(10.0)
DOWNLOAD_TIMEOUT = httpx.Timeout(30.0, read=120.0)
KEEP = 2


def headers() -> dict:
    return {"User-Agent": f"LocalLLMStudio/{__version__}", "Accept": "application/vnd.github+json"}


def version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:4])


def check_feed_url(url: str) -> str:
    parts = urlsplit(url.strip())
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise AppError("INVALID_SETTING", key="updates.feed_url")
    return url.strip()


def _allowed_download(url: str) -> bool:
    p = urlsplit(url)
    return p.scheme == "https" and (p.hostname or "") in DOWNLOAD_HOSTS


def parse_release(data: dict) -> dict:
    assets = {a.get("name"): a for a in data.get("assets") or [] if isinstance(a, dict)}
    installer = assets.get(INSTALLER)
    sums = assets.get(SUMS)
    latest = str(data.get("tag_name") or data.get("name") or "")
    return {
        "version": latest.lstrip("v"),
        "current": __version__,
        "newer": bool(latest) and version_tuple(latest) > version_tuple(__version__),
        "notes": str(data.get("body") or "")[:20_000],
        "page": data.get("html_url") if str(data.get("html_url", "")).startswith("https://") else None,
        "installer": {"url": installer["browser_download_url"], "size": installer.get("size")} if installer else None,
        "checksums": sums["browser_download_url"] if sums else None,
    }


def fetch_latest(feed: str, transport: httpx.BaseTransport | None = None) -> dict:
    try:
        with httpx.Client(timeout=FEED_TIMEOUT, transport=transport, follow_redirects=False) as c:
            r = c.get(check_feed_url(feed), headers=headers())
    except httpx.HTTPError as e:
        raise AppError("UPDATE_CHECK_FAILED", 502, detail=str(e)[:200]) from e
    if r.status_code != 200:
        raise AppError("UPDATE_CHECK_FAILED", 502, detail=f"HTTP {r.status_code}")
    try:
        return parse_release(r.json())
    except (ValueError, KeyError, TypeError) as e:
        raise AppError("UPDATE_CHECK_FAILED", 502, detail="bad feed") from e


def expected_hash(sums_text: str, name: str = INSTALLER) -> str | None:
    """The hash for `name` from a `sha256sum`-style file ("<hex>  <name>" or "<hex> *<name>")."""
    for line in sums_text.splitlines():
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", line)
        if m and m.group(2) == name:
            return m.group(1).lower()
    return None


@dataclass
class Download:
    version: str
    state: str = "running"  # running | verified | error | cancelled
    done_bytes: int = 0
    total_bytes: int | None = None
    path: str | None = None
    error_code: str | None = None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class Updater:
    def __init__(self, updates_dir: Path, transport: httpx.BaseTransport | None = None):
        self.dir = updates_dir
        self.transport = transport
        self.download: Download | None = None
        self._lock = threading.Lock()

    def start(self, release: dict) -> Download:
        if not release.get("newer"):
            raise AppError("UPDATE_NOT_NEWER")
        if not release.get("installer") or not release.get("checksums"):
            raise AppError("UPDATE_NO_CHECKSUM")  # no hash to check against: offer the page instead
        for url in (release["installer"]["url"], release["checksums"]):
            if not _allowed_download(url):
                raise AppError("UPDATE_BAD_SOURCE", url=url[:200])
        with self._lock:
            if self.download and self.download.state == "running":
                return self.download
            self.download = Download(release["version"], total_bytes=release["installer"].get("size"))
        threading.Thread(target=self._run, args=(self.download, release), daemon=True).start()
        return self.download

    def _get(self, client: httpx.Client, url: str):
        """GET that follows redirects only to the allowed GitHub download hosts."""
        for _ in range(5):
            r = client.send(client.build_request("GET", url, headers=headers()), stream=True)
            if r.status_code in (301, 302, 303, 307, 308):
                url = r.headers.get("location", "")
                r.close()
                if not _allowed_download(url):
                    raise AppError("UPDATE_BAD_SOURCE", url=url[:200])
                continue
            return r
        raise AppError("UPDATE_DOWNLOAD_FAILED", detail="too many redirects")

    def _run(self, job: Download, release: dict) -> None:
        target = self.dir / job.version
        target.mkdir(parents=True, exist_ok=True)
        part = target / (INSTALLER + ".partial")
        try:
            with httpx.Client(timeout=DOWNLOAD_TIMEOUT, transport=self.transport) as c:
                r = self._get(c, release["checksums"])
                sums = r.read().decode("utf-8", "replace")
                r.close()
                want = expected_hash(sums)
                if not want:
                    raise AppError("UPDATE_NO_CHECKSUM")
                h = hashlib.sha256()
                r = self._get(c, release["installer"]["url"])
                if r.status_code != 200:
                    raise AppError("UPDATE_DOWNLOAD_FAILED", detail=f"HTTP {r.status_code}")
                with open(part, "wb") as out:
                    for chunk in r.iter_bytes(1024 * 256):
                        if job.state == "cancelled":
                            break
                        out.write(chunk)
                        h.update(chunk)
                        job.done_bytes += len(chunk)
                r.close()
            if job.state == "cancelled":
                part.unlink(missing_ok=True)  # Cancel: the half download is deleted
                return
            if h.hexdigest() != want:
                part.unlink(missing_ok=True)
                raise AppError("UPDATE_CHECKSUM_MISMATCH")
            final = target / INSTALLER
            part.replace(final)
            job.path, job.state = str(final), "verified"
            self._prune()
        except AppError as e:
            part.unlink(missing_ok=True)
            job.state, job.error_code = "error", e.code
        except Exception:
            part.unlink(missing_ok=True)
            job.state, job.error_code = "error", "UPDATE_DOWNLOAD_FAILED"

    def cancel(self) -> Download | None:
        if self.download and self.download.state == "running":
            self.download.state = "cancelled"
        return self.download

    def _prune(self) -> None:
        versions = sorted(
            (d for d in self.dir.iterdir() if d.is_dir()), key=lambda d: version_tuple(d.name), reverse=True
        )
        for old in versions[KEEP:]:
            shutil.rmtree(old, ignore_errors=True)

    def verified_installer(self) -> Path | None:
        """The verified installer of the finished download, if any (what the shell may open)."""
        if self.download and self.download.state == "verified" and self.download.path:
            p = Path(self.download.path)
            if p.is_file() and p.parent.parent == self.dir:
                return p
        return None
