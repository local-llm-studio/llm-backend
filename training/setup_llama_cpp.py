"""Set up llama.cpp for the GGUF export step (training/export.py --method llamacpp):

1. the source (for convert_hf_to_gguf.py): `git clone --depth 1` of the pinned release tag
2. llama-quantize with its DLLs in <folder>/bin: copied from the built-in engine of Settings ›
   My AI when it is downloaded (the same release), else the pinned release zip, checked by SHA-256.

Both come from app/llama_release.py, so the export step and the engine use one llama.cpp version.

  python -m training.setup_llama_cpp [--folder .llama.cpp] [--engine-dir <data>/llama/engine/<tag>]

Runs only when started (My AI setup button or by hand). Prints plain progress lines.
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from app.llama_release import ENGINE, REPO

TIMEOUT = 60
QUANTIZE = ("llama-quantize.exe", "llama-quantize")


def say(text: str) -> None:
    print(text, flush=True)


def has_quantize(folder: Path) -> bool:
    return any((folder / "bin" / name).is_file() for name in QUANTIZE)


def clone(folder: Path) -> None:
    if (folder / "convert_hf_to_gguf.py").is_file():
        say("llama.cpp source: already there")
        return
    git = shutil.which("git")
    if not git:
        say("ERROR: git is not installed (https://git-scm.com/download/win)")
        sys.exit(2)
    say(f"Cloning {REPO} at {ENGINE['tag']} ...")
    subprocess.run([git, "clone", "--depth", "1", "--branch", ENGINE["tag"], REPO, str(folder)], check=True)


def from_engine(engine_dir: Path | None, bin_dir: Path) -> bool:
    """Copy the program files of the built-in engine (already checked when it was downloaded)."""
    if engine_dir is None or not any((engine_dir / name).is_file() for name in QUANTIZE):
        return False
    say(f"Copying llama.cpp {ENGINE['tag']} from the built-in engine ({engine_dir})")
    bin_dir.mkdir(parents=True, exist_ok=True)
    for f in engine_dir.iterdir():
        if f.is_file():
            shutil.copy2(f, bin_dir / f.name)
    return True


def safe_extract(archive: zipfile.ZipFile, target: Path) -> None:
    """Flat: only files, by their base name, inside `target` (no paths from the zip are trusted)."""
    target.mkdir(parents=True, exist_ok=True)
    for info in archive.infolist():
        name = Path(info.filename).name
        if info.is_dir() or not name or name.startswith("."):
            continue
        with archive.open(info) as src, (target / name).open("wb") as dst:
            shutil.copyfileobj(src, dst)


def from_release(bin_dir: Path) -> None:
    say(f"Downloading llama.cpp {ENGINE['tag']} ({ENGINE['bytes'] // 2**20} MB) ...")
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "llama.zip"
        digest = hashlib.sha256()
        with urllib.request.urlopen(ENGINE["url"], timeout=TIMEOUT) as r, zip_path.open("wb") as f:  # noqa: S310
            while chunk := r.read(1 << 20):
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != ENGINE["sha256"]:
            say("ERROR: the download is not the published file (SHA-256 differs); nothing was kept")
            sys.exit(2)
        with zipfile.ZipFile(zip_path) as archive:
            safe_extract(archive, bin_dir)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, default=Path(__file__).resolve().parents[1] / ".llama.cpp")
    ap.add_argument("--engine-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    folder = args.folder
    clone(folder)
    if has_quantize(folder):
        say("llama-quantize: already there")
    elif not from_engine(args.engine_dir, folder / "bin"):
        from_release(folder / "bin")
    if not has_quantize(folder):
        say("ERROR: llama-quantize was not found after setup")
        sys.exit(2)
    say(f"Done: {folder}")


if __name__ == "__main__":
    main()
