"""Single-instance lock and port selection, so a future Electron shell can find the backend."""

import json
import os
import socket
from pathlib import Path


class AlreadyRunning(RuntimeError):
    pass


class InstanceLock:
    """Holds an exclusive lock on DATA_DIR/app.lock for the life of the process."""

    def __init__(self, data_dir: Path):
        self.path = data_dir / "app.lock"
        self._fh = None

    def acquire(self) -> None:
        self._fh = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self._fh.close()
            self._fh = None
            raise AlreadyRunning(str(self.path)) from e

    def release(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def choose_port(preferred: int) -> int:
    """Use the preferred port if free, otherwise let the OS pick a free one."""
    if port_is_free(preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_runtime_file(data_dir: Path, port: int) -> Path:
    path = data_dir / "runtime.json"
    path.write_text(json.dumps({"port": port, "pid": os.getpid()}), encoding="utf-8")
    return path
