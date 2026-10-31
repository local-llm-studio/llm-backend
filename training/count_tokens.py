"""Token lengths of an AI's training data with the base model's own tokenizer and chat template:
which conversations are longer than the training length (their end is cut off when training).
The tokenizer is read from the local download cache only; nothing is downloaded.

    python -m training.count_tokens --ai <AI folder> --base unsloth/Qwen3-1.7B --max-length 512

Prints one JSON line: {"type": "tokens", "rows", "over", "p50", "p95", "max", "files", "examples"}.
"""

import argparse
import json
import os
from pathlib import Path

from .common import emit, fail, inside, load_ai

EXAMPLES = 5


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ai", required=True, type=Path)
    ap.add_argument("--base", required=True)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args(argv)
    load_ai(args.ai)  # refuses a folder that is not an AI
    os.environ["HF_HUB_OFFLINE"] = "1"  # the cache only: no download, nothing leaves this PC
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    except Exception as e:  # noqa: BLE001 - not downloaded yet, or not a model
        fail("TOKENIZER_MISSING", base=args.base, detail=str(e)[:200])
    lengths: list[int] = []
    files: dict[str, dict[str, int]] = {}
    examples = []
    for path in sorted(inside(args.ai, "datasets/source").glob("*.jsonl")):
        stats = files.setdefault(path.name, {"rows": 0, "over": 0})
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                messages = json.loads(line)["messages"]
                n = len(tokenizer.apply_chat_template(messages, tokenize=True))
            except Exception:  # noqa: BLE001,S112 - a row prepare would drop anyway
                continue
            lengths.append(n)
            stats["rows"] += 1
            if n > args.max_length:
                stats["over"] += 1
                if len(examples) < EXAMPLES:
                    question = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
                    examples.append({"file": path.name, "tokens": n, "question": str(question)[:120]})
    ordered = sorted(lengths)

    def at(share: float) -> int:
        return ordered[min(len(ordered) - 1, int(share * len(ordered)))] if ordered else 0

    emit(
        "tokens",
        base=args.base,
        max_length=args.max_length,
        rows=len(lengths),
        over=sum(1 for n in lengths if n > args.max_length),
        p50=at(0.5),
        p95=at(0.95),
        max=ordered[-1] if ordered else 0,
        files=files,
        examples=examples,
    )


if __name__ == "__main__":
    main()
