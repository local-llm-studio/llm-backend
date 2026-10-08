"""Move a training environment and llama.cpp that were set up next to the code
(llm-backend/.venv-train, llm-backend/.llama.cpp) into the data folder, where the web version and
the desktop app both use them. Nothing is downloaded; a folder that already exists at the
destination is left as it is.

The copy goes to "<name>.partial" first and is renamed only when it is complete, and the source
is removed only after that: if the move is cut off (the app closed, the PC slept), the source is
still whole and the next move starts again instead of leaving a half folder that looks installed.

  python -m training.move_tools --to <DATA_DIR>
"""

import argparse
import shutil
import sys
from pathlib import Path

NAMES = (".venv-train", ".llama.cpp")


def move(src: Path, dst: Path) -> bool:
    partial = dst.with_name(dst.name + ".partial")
    if partial.exists():
        print(f"Removing an unfinished earlier copy: {partial}", flush=True)
        shutil.rmtree(partial)
    print(f"Copying {src} -> {dst} (on another drive this can take minutes) ...", flush=True)
    shutil.copytree(src, partial, symlinks=True)
    partial.rename(dst)
    shutil.rmtree(src)
    print(f"Done: {dst}", flush=True)
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", required=True, type=Path)
    ap.add_argument("--from", dest="source", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args(argv)
    if not args.to.is_dir():
        print(f"ERROR: {args.to} is not a folder", flush=True)
        sys.exit(2)
    moved = 0
    for name in NAMES:
        src, dst = args.source / name, args.to / name
        if not src.is_dir():
            continue
        if dst.exists():
            print(f"{dst} already exists: left {src} where it is", flush=True)
            continue
        moved += move(src, dst)
    print(f"Moved {moved} folder(s).", flush=True)


if __name__ == "__main__":
    main()
