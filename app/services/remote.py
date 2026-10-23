"""Phone over home Wi-Fi (Phase 14 item 115, threat model T-21).

- Off by default (setting `remote.enabled`). When on, a second uvicorn server runs in the same
  event loop on the PC's home-network address (a private IPv4 address only), with HTTPS.
- Certificates are made on this PC (the `remote` extra: cryptography): a small certificate
  authority, which a phone may install so the page is trusted, and the server's certificate
  signed by it for the network address. Keys stay in DATA_DIR/remote.
- A phone pairs once: the PC makes a single-use code (5 minutes) shown as a QR code; opening it on
  the phone gives a random device key in an HttpOnly, Secure cookie. Only the key's SHA-256 is
  stored. Wrong codes are rate-limited.
- What a phone may do is decided by `allowed()` (remote_guard.py checks every request).
"""

import asyncio
import contextlib
import hashlib
import ipaddress
import logging
import secrets
import socket
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlmodel import Session, select

from ..errors import AppError
from ..models import RemoteDevice, now

log = logging.getLogger(__name__)

COOKIE = "lls_device"
CODE_TTL_S = 300
MAX_BAD_CODES = 10  # per BAD_CODE_WINDOW_S, then pairing pauses for that long
BAD_CODE_WINDOW_S = 300
SEEN_EVERY_S = 300  # how often last_seen is written

# What a phone may do (T-21): reading most things, and chatting. Everything that changes the app,
# reaches outside services, runs the agent or touches files on the PC stays on the PC.
PC_ONLY_PREFIXES = (
    "/api/agent", "/api/remote", "/api/backup", "/api/system", "/api/updates", "/api/extras",
    "/api/ocr", "/api/connectors", "/api/myai", "/api/training", "/api/voices", "/api/tasks",
    "/api/sandbox", "/api/io", "/api/schedules", "/api/skills", "/api/plugins", "/api/video", "/api/videos",
)  # fmt: skip
PHONE_WRITE_PREFIXES = ("/api/chats", "/api/messages", "/api/attachments", "/api/voice/transcribe", "/api/voice/tts")


def allowed(method: str, path: str) -> bool:
    """Whether a paired phone may make this request."""
    if path.startswith(PC_ONLY_PREFIXES):
        return False
    if method in ("GET", "HEAD"):
        return True
    return path.startswith(PHONE_WRITE_PREFIXES)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def lan_address() -> str | None:
    """The PC's private IPv4 address on the home network (the route a packet would take; nothing
    is sent), or None when it is not a private address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # TEST-NET-1: never routed, no packet leaves for a UDP connect
            ip = s.getsockname()[0]
    except OSError:
        return None
    addr = ipaddress.ip_address(ip)
    return ip if addr.is_private and not addr.is_loopback and not addr.is_link_local else None


# --- certificates ---------------------------------------------------------------------------


def _folder(data_dir: Path) -> Path:
    return data_dir / "remote"


def ca_path(data_dir: Path) -> Path:
    return _folder(data_dir) / "ca.crt"


def ensure_certificates(data_dir: Path, ip: str) -> tuple[Path, Path]:
    """The server certificate and key for `ip` (made again when the address changed)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    folder = _folder(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    ca_key_file, ca_file = folder / "ca.key", folder / "ca.crt"
    key_file, cert_file, ip_file = folder / "server.key", folder / "server.crt", folder / "server.ip"
    pem = serialization.Encoding.PEM
    no_password = serialization.NoEncryption()
    start = datetime.now(UTC) - timedelta(minutes=5)
    if not (ca_key_file.is_file() and ca_file.is_file()):
        ca_key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"Local LLM Studio on {socket.gethostname()}")])
        ca = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(ca_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(start)
            .not_valid_after(start + timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), critical=True)
            .sign(ca_key, hashes.SHA256())
        )
        ca_key_file.write_bytes(ca_key.private_bytes(pem, serialization.PrivateFormat.PKCS8, no_password))
        ca_file.write_bytes(ca.public_bytes(pem))
        for old in (key_file, cert_file, ip_file):
            old.unlink(missing_ok=True)
    if cert_file.is_file() and key_file.is_file() and ip_file.is_file() and ip_file.read_text() == ip:
        return cert_file, key_file
    ca_key = serialization.load_pem_private_key(ca_key_file.read_bytes(), password=None)
    ca = x509.load_pem_x509_certificate(ca_file.read_bytes())
    key = ec.generate_private_key(ec.SECP256R1())
    cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, ip)]))
        .issuer_name(ca.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(start)
        .not_valid_after(start + timedelta(days=397))  # phones refuse longer server certificates
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(ip))]), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    key_file.write_bytes(key.private_bytes(pem, serialization.PrivateFormat.PKCS8, no_password))
    cert_file.write_bytes(cert.public_bytes(pem))
    ip_file.write_text(ip)
    return cert_file, key_file


def ca_fingerprint(data_dir: Path) -> str | None:
    """SHA-256 of the certificate authority (shown in Settings, to compare on the phone)."""
    f = ca_path(data_dir)
    if not f.is_file():
        return None
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes
    except ImportError:  # the remote extra is not installed in this Python (e.g. the desktop app's)
        return None

    digest = x509.load_pem_x509_certificate(f.read_bytes()).fingerprint(hashes.SHA256()).hex().upper()
    return ":".join(digest[i : i + 2] for i in range(0, len(digest), 2))


# --- pairing and devices --------------------------------------------------------------------


@dataclass
class Pairing:
    codes: dict[str, float] = field(default_factory=dict)  # code -> expires (monotonic)
    bad: list[float] = field(default_factory=list)  # when wrong codes were tried

    def new_code(self) -> tuple[str, float]:
        self.codes = {c: t for c, t in self.codes.items() if t > time.monotonic()}
        code = secrets.token_urlsafe(16)
        self.codes[code] = time.monotonic() + CODE_TTL_S
        return code, CODE_TTL_S

    def use(self, code: str) -> bool:
        """True once for a valid code; wrong codes count towards the pause."""
        t = time.monotonic()
        self.bad = [b for b in self.bad if t - b < BAD_CODE_WINDOW_S]
        if len(self.bad) >= MAX_BAD_CODES:
            raise AppError("REMOTE_PAIRING_PAUSED", 429)
        expires = self.codes.pop(code, None)
        if expires is None or expires < t:
            self.bad.append(t)
            return False
        return True


def add_device(session: Session, user_agent: str) -> tuple[RemoteDevice, str]:
    """A new paired device and its key (the key is returned once, never stored)."""
    key = secrets.token_urlsafe(32)
    device = RemoteDevice(name=device_name(user_agent), key_hash=hash_key(key))
    session.add(device)
    session.commit()
    session.refresh(device)
    return device, key


def device_name(user_agent: str) -> str:
    ua = user_agent.lower()
    for word, name in (("iphone", "iPhone"), ("ipad", "iPad"), ("android", "Android"), ("mac os", "Mac"),
                       ("windows", "Windows"), ("linux", "Linux")):  # fmt: skip
        if word in ua:
            return name
    return "Device"


class Devices:
    """Device key check with a small cache (keys are looked up by hash; removal is immediate)."""

    def __init__(self, engine_getter):
        self._engine = engine_getter
        self._seen: dict[str, float] = {}

    def check(self, key: str | None) -> RemoteDevice | None:
        if not key:
            return None
        with Session(self._engine()) as s:
            device = s.exec(select(RemoteDevice).where(RemoteDevice.key_hash == hash_key(key))).first()
            if device and time.monotonic() - self._seen.get(device.id, 0) > SEEN_EVERY_S:
                device.last_seen = now()
                s.add(device)
                s.commit()
                s.refresh(device)
                self._seen[device.id] = time.monotonic()
            return device


# --- the second server ----------------------------------------------------------------------


def _quiet_server(config):
    """uvicorn.Server that leaves signal handling to the main server (same process and loop)."""
    import uvicorn

    class Quiet(uvicorn.Server):
        @contextlib.contextmanager
        def capture_signals(self):
            yield

    return Quiet(config)


class RemoteServer:
    def __init__(self, app, data_dir: Path, port: int):
        self.app = app
        self.data_dir = data_dir
        self.port = port
        self.ip: str | None = None
        self.error: str | None = None
        self._server = None
        self._task: asyncio.Task | None = None
        self.pairing = Pairing()
        from ..db import get_engine

        self.devices = Devices(get_engine)

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def url(self) -> str | None:
        return f"https://{self.ip}:{self.port}" if self.ip else None

    async def start(self) -> None:
        import uvicorn

        if self.running:
            return
        self.error = None
        ip = lan_address()
        if ip is None:
            self.error = "REMOTE_NO_NETWORK"
            raise AppError("REMOTE_NO_NETWORK", 409)
        try:
            cert, key = await asyncio.to_thread(ensure_certificates, self.data_dir, ip)
        except ImportError as e:
            self.error = "REMOTE_EXTRA_MISSING"
            raise AppError("REMOTE_EXTRA_MISSING", 409) from e
        config = uvicorn.Config(
            self.app,
            host=ip,
            port=self.port,
            ssl_certfile=str(cert),
            ssl_keyfile=str(key),
            log_level="warning",
            lifespan="off",
            timeout_graceful_shutdown=3,
        )
        self.ip = ip
        self._server = _quiet_server(config)
        self._task = asyncio.create_task(self._server.serve())
        await asyncio.sleep(0.2)
        if self._task.done():  # the port is taken, or the address went away
            exc = self._task.exception()
            self.error = "REMOTE_START_FAILED"
            self._task = None
            raise AppError("REMOTE_START_FAILED", 409, reason=str(exc)[:200] if exc else "")
        log.info("Phone access on %s", self.url())

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._task, timeout=5)
        self._server = self._task = None
