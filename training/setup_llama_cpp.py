"""Set up llama.cpp for the GGUF export step (training/export.py --method llamacpp):

1. the source (for convert_hf_to_gguf.py): `git clone --depth 1` into llm-backend/.llama.cpp
2. llama-quantize with its DLLs in .llama.cpp/bin: copied from Unsloth's prebuilt files if a
   training run already unpacked them, else the Windows CPU build from llama.cpp's latest
   GitHub release.

  python -m training.setup_llama_cpp [--folder .llama.cpp]

Runs only when started (My AI setup button or by hand). Prints plain progress lines.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REPO = "https://github.com/ggml-org/llama.cpp"
RELEASE_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
ASSET_HINT = "bin-win-cpu-x64"  # the Windows build without GPU libraries (quantizing needs no GPU)
QUANTIZE = ("llama-quantize.exe", "llama-quantize")
TIMEOUT = 60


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
    say(f"Cloning {REPO} ...")
    subprocess.run([git, "clone", "--depth", "1", REPO, str(folder)], check=True)


def from_unsloth(bin_dir: Path) -> bool:
    for exe in sorted(Path.home().glob(".unsloth/*/extracted/llama-quantize.exe")):
        say(f"Copying the prebuilt llama.cpp files from {exe.parent}")
        bin_dir.mkdir(parents=True, exist_ok=True)
        for f in exe.parent.iterdir():
            if f.is_file():
                shutil.copy2(f, bin_dir / f.name)
        return True
    return False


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
    say(f"Looking up the latest llama.cpp release ({RELEASE_API}) ...")
    request = urllib.request.Request(
        RELEASE_API, headers={"Accept": "application/vnd.github+json", "User-Agent": "local-llm-studio"}
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as r:  # noqa: S310 - fixed https URL
        release = json.load(r)
    assets = [a for a in release.get("assets", []) if ASSET_HINT in a.get("name", "") and a["name"].endswith(".zip")]
    if not assets:
        say(f"ERROR: no {ASSET_HINT} zip in release {release.get('tag_name')}")
        sys.exit(2)
    asset = assets[0]
    url = asset["browser_download_url"]
    if not url.startswith("https://github.com/ggml-org/llama.cpp/releases/download/"):
        say("ERROR: unexpected download address")
        sys.exit(2)
    say(f"Downloading {asset['name']} ({asset.get('size', 0) // 2**20} MB) ...")
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "llama.zip"
        with urllib.request.urlopen(url, timeout=TIMEOUT) as r, zip_path.open("wb") as f:  # noqa: S310
            shutil.copyfileobj(r, f)
        with zipfile.ZipFile(zip_path) as archive:
            safe_extract(archive, bin_dir)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, default=Path(__file__).resolve().parents[1] / ".llama.cpp")
    args = ap.parse_args(argv)
    folder = args.folder
    clone(folder)
    if has_quantize(folder):
        say("llama-quantize: already there")
    elif not from_unsloth(folder / "bin"):
        from_release(folder / "bin")
    if not has_quantize(folder):
        say("ERROR: llama-quantize was not found after setup")
        sys.exit(2)
    say(f"Done: {folder}")


if __name__ == "__main__":
    main()
