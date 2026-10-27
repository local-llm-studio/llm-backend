"""Export a trained run the usual way: merge the LoRA adapter into the base model, write one
GGUF file (quantized, default Q4_K_M), and make it usable locally:

- LM Studio: the GGUF is written to the AI's folder itself, <models>/my-ai/<slug>/, which is
  LM Studio's publisher/model layout, so LM Studio lists it.
- Ollama: a Modelfile next to the version's record; with --ollama, `ollama create` imports it.

Then the app registers the run as a trained version (My AI > the AI > Register training), which
checks the file's SHA-256 before the AI can answer in chat.

  python -m training.export --ai <AI folder> --run run-001 [--quant q4_k_m] [--ollama]
         [--method unsloth | llamacpp --llama-cpp <llama.cpp folder>]

--method unsloth (default) uses Unsloth's save_pretrained_gguf, which builds / uses llama.cpp.
--method llamacpp writes the merged 16-bit model and runs llama.cpp's convert_hf_to_gguf.py and
llama-quantize from a llama.cpp folder you already have (use it if the first one fails on Windows).
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .common import emit, fail, inside, load_ai, sha256_file, write_json

QUANTS = ("q4_k_m", "q5_k_m", "q8_0", "f16")


def ollama_name(slug: str, run: str) -> str:
    """Ollama model names: lowercase letters, digits, '-', '_' and '.'; the run is the tag."""
    return f"my-ai-{slug}:{run.lower()}"


def gguf_name(slug: str, run: str, quant: str) -> str:
    return f"{slug}-{run}-{quant.upper()}.gguf"


def modelfile(gguf: str) -> str:
    # The chat template comes from the GGUF's own metadata; nothing else is set here.
    return f"FROM ../../{gguf}\n"


def version_record(
    ai: dict[str, Any], run: str, gguf: Path, folder: Path, quant: str, sha: str, result: dict[str, Any]
) -> dict[str, Any]:
    return {
        "format": "local-llm-studio.ai-version/1",
        "ai_id": ai["id"],
        "run": run,
        "kind": "merged",
        "file": gguf.name,
        "sha256": sha,
        "bytes": gguf.stat().st_size,
        "quantization": quant,
        "base_model": result.get("config", {}).get("base_model"),
        "dataset_card": result.get("dataset_card"),
        "measured": result.get("measured"),
        "metrics": result.get("metrics"),
        "versions": result.get("versions"),
        "deploy": {"ollama": ollama_name(folder.name, run), "lmstudio_path": f"my-ai/{folder.name}/{gguf.name}"},
    }


QUANTIZE_NAMES = ("llama-quantize.exe", "llama-quantize")


def find_quantize(llama_cpp: Path) -> Path | None:
    """The llama-quantize program itself: exact names only (llama-quantize-impl.dll is a library
    next to it), the usual build / release folders first."""
    for folder in ("bin", "build/bin/Release", "build/bin"):
        for name in QUANTIZE_NAMES:
            if (llama_cpp / folder / name).is_file():
                return llama_cpp / folder / name
    return next((p for p in llama_cpp.rglob("*") if p.name in QUANTIZE_NAMES and p.is_file()), None)


def _unsloth_gguf(adapter: Path, work: Path, quant: str) -> Path:  # pragma: no cover - needs the GPU libraries
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(model_name=str(adapter), load_in_4bit=False)
    model.save_pretrained_gguf(str(work), tokenizer, quantization_method=quant)
    found = sorted(work.rglob("*.gguf"), key=lambda p: p.stat().st_mtime)
    if not found:
        fail("EXPORT_FAILED", step="gguf")
    return found[-1]


def memory_short(error: BaseException) -> bool:
    """The GPU could not hold the 16-bit model: out of memory, or accelerate wanting to offload
    layers it was given no folder for ("offload_dir", "offloaded")."""
    text = f"{type(error).__name__} {error}".lower()
    return "out of memory" in text or "outofmemory" in text or "offload" in text


def _merge_on_cpu(adapter: Path, base_model: str, merged: Path) -> None:  # pragma: no cover - big download
    """The adapter merged into the 16-bit base model on the CPU (slower, needs about 2 bytes of RAM
    per parameter): for a GPU too small to hold the whole model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float16, device_map={"": "cpu"}, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(model, str(adapter), device_map={"": "cpu"}).merge_and_unload()
    model.save_pretrained(str(merged), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(str(merged))


def _llamacpp_gguf(
    adapter: Path, work: Path, quant: str, llama_cpp: Path, base_model: str | None
) -> Path:  # pragma: no cover
    merged = work / "merged"
    try:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(model_name=str(adapter), load_in_4bit=False)
        model.save_pretrained_merged(str(merged), tokenizer, save_method="merged_16bit")
    except Exception as e:  # noqa: BLE001 - only a GPU that is too small is retried
        if not (memory_short(e) and base_model):
            raise
        emit("log", merge="cpu", reason=str(e)[:200])
        shutil.rmtree(merged, ignore_errors=True)
        import gc

        gc.collect()
        _merge_on_cpu(adapter, base_model, merged)
    f16 = work / "model-f16.gguf"
    convert = llama_cpp / "convert_hf_to_gguf.py"
    if not convert.is_file():
        fail("LLAMA_CPP_MISSING", path=str(convert))
    subprocess.run([sys.executable, str(convert), str(merged), "--outfile", str(f16), "--outtype", "f16"], check=True)
    if quant == "f16":
        return f16
    quantize = find_quantize(llama_cpp)
    if quantize is None:
        fail("LLAMA_CPP_MISSING", path="llama-quantize")
    out = work / f"model-{quant}.gguf"
    subprocess.run([str(quantize), str(f16), str(out), quant.upper()], check=True)
    return out


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a trained run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ai", required=True, type=Path)
    ap.add_argument("--run", required=True)
    ap.add_argument("--quant", default="q4_k_m", choices=QUANTS)
    ap.add_argument("--method", default="unsloth", choices=("unsloth", "llamacpp"))
    ap.add_argument("--llama-cpp", type=Path)
    ap.add_argument("--ollama", action="store_true", help="also run `ollama create` with the Modelfile")
    args = ap.parse_args(argv)
    ai = load_ai(args.ai)
    run_dir = inside(args.ai, f"training/{args.run}")
    adapter = run_dir / "adapter"
    result_file = run_dir / "result.json"
    if not adapter.is_dir() or not result_file.is_file():
        fail("RUN_NOT_FINISHED", run=args.run)
    result = json.loads(result_file.read_text(encoding="utf-8"))
    if result.get("status") != "finished":
        fail("RUN_NOT_FINISHED", run=args.run, status=result.get("status"))
    work = run_dir / "export"
    work.mkdir(exist_ok=True)
    emit("export_start", run=args.run, method=args.method, quant=args.quant)
    if args.method == "llamacpp":
        if not args.llama_cpp:
            fail("LLAMA_CPP_MISSING", path="--llama-cpp")
        base_model = (result.get("config") or {}).get("base_model")
        produced = _llamacpp_gguf(adapter, work, args.quant, args.llama_cpp, base_model)
    else:
        produced = _unsloth_gguf(adapter, work, args.quant)
    gguf = inside(args.ai, gguf_name(args.ai.name, args.run, args.quant))
    shutil.move(str(produced), gguf)
    sha = sha256_file(gguf)
    version_dir = inside(args.ai, f"versions/{args.run}")
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / "Modelfile").write_text(modelfile(gguf.name), encoding="utf-8")
    record = version_record(ai, args.run, gguf, args.ai, args.quant, sha, result)
    write_json(version_dir / "version.json", record)
    shutil.rmtree(work, ignore_errors=True)  # merged copies are large; the GGUF is kept
    emit("exported", file=str(gguf), sha256=sha, bytes=record["bytes"])
    if args.ollama:
        exe = shutil.which("ollama")
        if not exe:
            fail("OLLAMA_MISSING")
        name = record["deploy"]["ollama"]
        subprocess.run([exe, "create", name, "-f", str(version_dir / "Modelfile")], check=True, cwd=str(version_dir))
        emit("ollama_created", model=name)


if __name__ == "__main__":
    main()
