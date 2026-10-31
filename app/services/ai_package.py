"""One AI as one .zip, to move it to another PC.

The package holds the AI's settings (manifest.json) and the files of its folder: training data,
evaluation set, notes, the trained versions (version records and GGUF files) and, if asked,
the training runs (adapters and checkpoints, to train further). The other PC imports the .zip
as a new AI: a new id and folder, the version records rewritten to it, and each version
registered the usual way (the GGUF's SHA-256 must match its record).

An imported package is untrusted: names must stay inside the folder, sizes are capped, nothing
in it runs, and Agent mode starts off.
"""

import json
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from .. import __version__
from ..errors import AppError

FORMAT = "local-llm-studio.ai-package/1"
PREFIX = "files/"
MAX_ENTRIES = 20_000
MAX_TOTAL = 200 * 1024**3  # 200 GB unpacked, and never more than the free disk space
MAX_RATIO = 200  # a deflated entry may not grow more than this (zip bombs)
SKIP = {"ai.json"}  # written again for the new AI
SKIP_NAMES = {"STOP"}  # a training run's stop request

PROFILE_FIELDS = (
    "name",
    "method",
    "base_provider",
    "base_model",
    "teacher_provider",
    "teacher_model",
    "system_prompt",
    "use_knowledge",
    "use_memory",
    "pivot_lang",
    "license_note",
)


def package_files(folder: Path, training: bool) -> list[tuple[Path, str]]:
    """(file, name in the zip) for the AI's folder; training runs only when asked."""
    out = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(folder).as_posix()
        top = rel.split("/", 1)[0]
        if rel in SKIP or p.name in SKIP_NAMES or (top == "training" and not training):
            continue
        if rel.startswith("datasets/backups/"):  # undo copies of this PC's edits: not moved
            continue
        out.append((p, PREFIX + rel))
    return out


def write_package(out: Path, profile: dict[str, Any], folder: Path, training: bool) -> Path:
    """The .zip at `out`. GGUF and other large files are stored (they do not compress)."""
    manifest = {
        "format": FORMAT,
        "app_version": __version__,
        "created_at": datetime.now(UTC).isoformat(),
        "profile": profile,
        "training": training,
    }
    with zipfile.ZipFile(out, "w", allowZip64=True) as z:
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for path, name in package_files(folder, training):
            small = path.stat().st_size < 64 * 1024**2 and path.suffix.lower() not in {".gguf", ".safetensors", ".bin"}
            z.write(path, name, compress_type=zipfile.ZIP_DEFLATED if small else zipfile.ZIP_STORED)
    return out


def read_manifest(z: zipfile.ZipFile) -> dict[str, Any]:
    try:
        manifest = json.loads(z.read("manifest.json"))
    except (KeyError, ValueError) as e:
        raise AppError("AI_PACKAGE_INVALID", 400, reason="manifest") from e
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != FORMAT
        or not isinstance(manifest.get("profile"), dict)
    ):
        raise AppError("AI_PACKAGE_INVALID", 400, reason="manifest")
    return manifest


def check_entries(z: zipfile.ZipFile, free_bytes: int) -> list[tuple[zipfile.ZipInfo, PurePosixPath]]:
    """The files to unpack (relative to the AI's folder), after the safety checks."""
    infos = z.infolist()
    if len(infos) > MAX_ENTRIES:
        raise AppError("AI_PACKAGE_INVALID", 400, reason="entries")
    total, out = 0, []
    for info in infos:
        if info.is_dir() or info.filename == "manifest.json":
            continue
        name = info.filename.replace("\\", "/")
        if not name.startswith(PREFIX):
            raise AppError("AI_PACKAGE_INVALID", 400, reason="package_path")
        rel = PurePosixPath(name[len(PREFIX) :])
        if not rel.parts or rel.is_absolute() or ".." in rel.parts or ":" in rel.parts[0] or rel.as_posix() in SKIP:
            raise AppError("AI_PACKAGE_INVALID", 400, reason="package_path")
        if (
            info.compress_type == zipfile.ZIP_DEFLATED
            and info.compress_size
            and info.file_size / info.compress_size > MAX_RATIO
        ):
            raise AppError("AI_PACKAGE_INVALID", 400, reason="ratio")
        total += info.file_size
        out.append((info, rel))
    if total > MAX_TOTAL or total > free_bytes:
        raise AppError(
            "AI_PACKAGE_TOO_LARGE", 413, need_gb=round(total / 1024**3, 1), free_gb=round(free_bytes / 1024**3, 1)
        )
    return out


def unpack(z: zipfile.ZipFile, entries: list[tuple[zipfile.ZipInfo, PurePosixPath]], folder: Path) -> None:
    """Copy each file into the folder, never more bytes than the entry says."""
    root = folder.resolve()
    for info, rel in entries:
        target = (folder / Path(*rel.parts)).resolve()
        if not target.is_relative_to(root):
            raise AppError("AI_PACKAGE_INVALID", 400, reason="package_path")
        target.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as src, target.open("wb") as dst:
            copied = 0
            while chunk := src.read(1024 * 1024):
                copied += len(chunk)
                if copied > info.file_size:
                    raise AppError("AI_PACKAGE_INVALID", 400, reason="package_size")
                dst.write(chunk)


def relink_versions(folder: Path, ai_id: str) -> list[str]:
    """Point each version record at the new AI and folder; the runs that have a GGUF."""
    runs = []
    for record_path in sorted((folder / "versions").glob("*/version.json")):
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict) or not isinstance(record.get("file"), str):
            continue
        record["ai_id"] = ai_id
        if isinstance(record.get("dataset_card"), dict):
            record["dataset_card"]["ai_id"] = ai_id
        deploy = record.get("deploy") if isinstance(record.get("deploy"), dict) else {}
        deploy["lmstudio_path"] = f"my-ai/{folder.name}/{record['file']}"
        record["deploy"] = deploy
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        if (folder / record["file"]).is_file():
            runs.append(str(record.get("run") or record_path.parent.name))
    return runs


def free_space(path: Path) -> int:
    return shutil.disk_usage(path).free
