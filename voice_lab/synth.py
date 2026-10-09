"""Speak a list of test sentences with one engine and measure it (VoiceStudio_1.md, V1).

  python -m voice_lab.synth --engine mms --model <folder of facebook/mms-tts-lao> \
      --sentences test_lo.txt --out <lab>/runs/mms
  python -m voice_lab.synth --engine sebridge --cosyvoice-repo <CosyVoice checkout> \
      --model <CosyVoice2-0.5B folder> --checkpoint <lao_tts.pt> --ref ref_mid.wav \
      --sentences test_lo.txt --out <lab>/runs/sebridge-mid
  python -m voice_lab.synth --engine omnivoice --model <OmniVoice folder> --ref ref_short.wav \
      --ref-text ref_short.txt --sentences test_lo.txt --out <lab>/runs/omnivoice-short

Writes <out>/NNN.wav (16-bit mono) and <out>/measured.json: load time, time per sentence (the
first one is marked as warm-up), audio length, real-time factor, peak GPU memory (torch and
nvidia-smi), library versions and the reference clip's hash. Every number is measured here.

Offline by default: models load from local folders only. --allow-download lets the engine's own
library fetch from Hugging Face; use it only after the download was agreed. The output folder
must be new or empty, so earlier results are never overwritten.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from app.voice.wavinfo import read_lines, write_wav16
from training.common import sha256_file, write_json

# Checked on the model pages on 2026-10-10. A note, not legal advice.
LICENSE = {
    "mms": "facebook/mms-tts-lao: CC-BY-NC 4.0 (non-commercial)",
    "sebridge": "isabeth/SE-Bridge-TTS: license 'other', terms not published; CosyVoice2-0.5B: Apache-2.0",
    "omnivoice": "k2-fsa/OmniVoice: code Apache-2.0, pre-trained model CC-BY-NC",
}
# sha256 of lao_tts.pt as listed by Hugging Face (LFS) on 2026-10-10.
SEBRIDGE_LAO_SHA256 = "f88d0b245f212166b3c15129f505d5501c8928fdc6d6f2ded969fc33e0ed5f97"
LIBS = ("torch", "torchaudio", "transformers", "numpy", "omnivoice", "uroman", "onnxruntime", "onnxruntime-gpu")


def fail(code: str, **detail: Any) -> None:
    print(json.dumps({"type": "error", "code": code, **detail}, ensure_ascii=False), flush=True)
    sys.exit(2)


def versions() -> dict[str, str]:
    out = {}
    for name in LIBS:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def check_out_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        fail("OUT_NOT_EMPTY", out=str(path), hint="choose a new folder; earlier results are never overwritten")
    path.mkdir(parents=True, exist_ok=True)


class GpuSampler:
    """Polls nvidia-smi for the GPU's used memory. On Windows the driver often cannot say how
    much one process uses, so this is the whole GPU: close other GPU programs (LM Studio) first,
    and read it as "used during the run" minus "used before"."""

    def __init__(self, every: float = 0.25):
        self.exe = shutil.which("nvidia-smi")
        self.every = every
        self.before: int | None = None
        self.peak: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def read(self) -> int | None:
        if not self.exe:
            return None
        try:
            out = subprocess.run(
                [self.exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--id=0"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
            return int(out.splitlines()[0]) * 1024 * 1024  # MiB
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = self.read()
            if v is not None:
                self.peak = max(self.peak or 0, v)
            self._stop.wait(self.every)

    def start(self) -> None:
        self.before = self.read()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        return {
            "source": "nvidia-smi, whole GPU" if self.exe else None,
            "used_before_bytes": self.before,
            "used_peak_bytes": self.peak,
            "added_peak_bytes": (self.peak - self.before)
            if self.peak is not None and self.before is not None
            else None,
        }


# --- engines: load() once, then speak(text) -> (float samples, sample rate) ---------------------


class MMS:
    """The voice the app uses now (app/voice/tts.py): MMS-TTS Lao with transformers' VitsModel."""

    def __init__(self, args: argparse.Namespace):
        self.args = args

    def load(self) -> None:
        import torch
        from transformers import AutoTokenizer, VitsModel

        src, local = self.args.model or "facebook/mms-tts-lao", not self.args.allow_download
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(src, local_files_only=local)
        self.model = VitsModel.from_pretrained(src, local_files_only=local).to(self.args.device).eval()
        self.rate = int(self.model.config.sampling_rate)
        self.romanize = None
        if getattr(self.tok, "is_uroman", False):
            import uroman

            self.romanize = uroman.Uroman().romanize_string

    def speak(self, text: str):
        from app.voice.tts import PAUSE_SECONDS, chunk_text  # the same chunking as in the app

        out: list[float] = []
        for i, chunk in enumerate(chunk_text(text)):
            if i:
                out.extend([0.0] * int(self.rate * PAUSE_SECONDS))
            inputs = self.tok(self.romanize(chunk) if self.romanize else chunk, return_tensors="pt").to(
                self.args.device
            )
            with self.torch.no_grad():
                out.extend(self.model(**inputs).waveform[0].float().cpu().numpy().tolist())
        return out, self.rate


class SEBridge:
    """SE-Bridge-TTS Lao: a CosyVoice2 LLM checkpoint on the CosyVoice2-0.5B base. The model card
    says Lao should use cross-lingual inference, which takes the reference audio without its
    transcript."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        if not (args.cosyvoice_repo and args.model and args.checkpoint and args.ref):
            fail("MISSING_ARGS", need="--cosyvoice-repo, --model (CosyVoice2-0.5B), --checkpoint, --ref")

    def load(self) -> None:
        ckpt = Path(self.args.checkpoint)
        digest = sha256_file(ckpt)
        if digest != SEBRIDGE_LAO_SHA256 and not self.args.trust_checkpoint:
            fail("CHECKPOINT_HASH_MISMATCH", got=digest, expected=SEBRIDGE_LAO_SHA256)
        repo = Path(self.args.cosyvoice_repo).resolve()
        sys.path[:0] = [str(repo), str(repo / "third_party" / "Matcha-TTS")]
        import torch
        from cosyvoice.cli.cosyvoice import CosyVoice2
        from cosyvoice.utils.file_utils import load_wav

        self.torch = torch
        self.cv = CosyVoice2(str(self.args.model), load_jit=False, load_trt=False, load_vllm=False, fp16=self.args.fp16)
        # weights_only: a .pt file can carry code that runs on load; tensors only
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        missing, unexpected = self.cv.model.llm.load_state_dict(state, strict=False)
        self.load_report = {
            "checkpoint_sha256": digest,
            "missing_keys": len(missing),
            "unexpected_keys": len(unexpected),
        }
        self.prompt = load_wav(str(self.args.ref), 16000)
        self.rate = int(self.cv.sample_rate)

    def speak(self, text: str):
        parts = [o["tts_speech"] for o in self.cv.inference_cross_lingual(text, self.prompt, stream=False)]
        return self.torch.cat(parts, dim=1)[0].float().cpu().numpy(), self.rate


class OmniVoiceEngine:
    """OmniVoice zero-shot cloning. Its README asks for a 3-10 s reference in the same language and
    its transcript; without the transcript it would download and run Whisper, so --ref-text is
    required here."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        if not (args.ref and args.ref_text):
            fail("MISSING_ARGS", need="--ref and --ref-text")

    def load(self) -> None:
        import inspect

        import torch
        from omnivoice import OmniVoice

        cuda = self.args.device.startswith("cuda")
        self.model = OmniVoice.from_pretrained(
            self.args.model or "k2-fsa/OmniVoice",
            device_map=self.args.device,
            dtype=torch.float16 if cuda else torch.float32,
        )
        ref_text = Path(self.args.ref_text).read_text(encoding="utf-8-sig").strip()
        self.prompt = self.model.create_voice_clone_prompt(ref_audio=str(self.args.ref), ref_text=ref_text)
        self.extra = {}
        params = inspect.signature(self.model.generate).parameters
        for name in ("language_id", "language"):  # the README shows language_id only in the batch format
            if name in params:
                self.extra[name] = self.args.language
                break
        self.load_report = {"language_param": next(iter(self.extra), None)}

    def speak(self, text: str):
        audio = self.model.generate(text=text, voice_clone_prompt=self.prompt, **self.extra)
        return audio[0], 24000  # the README: a list of arrays at 24 kHz


ENGINES = {"mms": MMS, "sebridge": SEBridge, "omnivoice": OmniVoiceEngine}


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs the engines
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, choices=sorted(ENGINES))
    ap.add_argument("--sentences", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", help="name shown in the blind-test key (default: the out folder name)")
    ap.add_argument("--model", help="local model folder (or a Hugging Face id with --allow-download)")
    ap.add_argument("--ref", type=Path, help="reference clip of the speaker (WAV)")
    ap.add_argument("--ref-text", type=Path, help="exact transcript of the reference clip (UTF-8)")
    ap.add_argument("--cosyvoice-repo", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--trust-checkpoint", action="store_true", help="load a checkpoint whose hash differs")
    ap.add_argument("--language", default="lo")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    ap.add_argument("--fp16", action="store_true", help="CosyVoice2 in half precision (less memory)")
    ap.add_argument("--allow-download", action="store_true")
    args = ap.parse_args(argv)

    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sentences = read_lines(args.sentences)
    if not sentences:
        fail("NO_SENTENCES", file=str(args.sentences))
    check_out_dir(args.out)
    engine = ENGINES[args.engine](args)

    gpu = GpuSampler()
    gpu.start()
    torch_mod = None
    try:
        import torch as torch_mod

        if torch_mod.cuda.is_available():
            torch_mod.cuda.reset_peak_memory_stats()
    except ImportError:
        pass
    started = time.time()
    t0 = time.perf_counter()
    try:
        engine.load()
    except Exception as e:  # noqa: BLE001 - report any engine failure as data
        gpu.stop()
        fail("LOAD_FAILED", engine=args.engine, detail=f"{type(e).__name__}: {e}"[:2000])
    load_s = time.perf_counter() - t0
    print(json.dumps({"type": "loaded", "engine": args.engine, "seconds": round(load_s, 2)}), flush=True)

    items = []
    for i, text in enumerate(sentences, 1):
        t0 = time.perf_counter()
        try:
            samples, rate = engine.speak(text)
        except Exception as e:  # noqa: BLE001
            oom = "OutOfMemory" in type(e).__name__ or "out of memory" in str(e).lower()
            items.append({"index": i, "text": text, "error": f"{type(e).__name__}: {e}"[:1000]})
            print(json.dumps({"type": "item_failed", "index": i, "oom": oom}), flush=True)
            if oom:
                break
            continue
        took = time.perf_counter() - t0
        name = f"{i:03d}.wav"
        write_wav16(args.out / name, samples, rate)
        audio_s = len(samples) / rate if rate else 0
        item = {
            "index": i,
            "text": text,
            "file": name,
            "sample_rate": rate,
            "seconds": round(took, 3),
            "audio_seconds": round(audio_s, 3),
            "rtf": round(took / audio_s, 3) if audio_s else None,
            "warmup": i == 1,
        }
        items.append(item)
        print(
            json.dumps({"type": "item", **{k: item[k] for k in ("index", "seconds", "audio_seconds", "rtf")}}),
            flush=True,
        )

    vram: dict[str, Any] = {"nvidia_smi": gpu.stop()}
    gpu_name = None
    if torch_mod is not None and torch_mod.cuda.is_available():
        vram["torch_max_allocated_bytes"] = torch_mod.cuda.max_memory_allocated()
        vram["torch_max_reserved_bytes"] = torch_mod.cuda.max_memory_reserved()
        gpu_name = torch_mod.cuda.get_device_name(0)
    done = [x for x in items if "file" in x]
    timed = [x for x in done if not x["warmup"]] or done
    summary = {
        "items_ok": len(done),
        "items_failed": len(items) - len(done),
        "mean_seconds_after_warmup": round(sum(x["seconds"] for x in timed) / len(timed), 3) if timed else None,
        "mean_rtf_after_warmup": round(sum(x["rtf"] or 0 for x in timed) / len(timed), 3) if timed else None,
    }
    measured = {
        "format": "local-llm-studio.voice-lab/1",
        "ai_generated": True,
        "engine": args.engine,
        "label": args.label or args.out.name,
        "license_note": LICENSE[args.engine],
        "model": args.model,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "language": args.language,
        "device": args.device,
        "gpu": gpu_name,
        "reference": {
            "file": str(args.ref),
            "sha256": sha256_file(args.ref),
            "transcript_file": str(args.ref_text) if args.ref_text else None,
        }
        if args.ref
        else None,
        "load_seconds": round(load_s, 2),
        "load_report": getattr(engine, "load_report", None),
        "vram": vram,
        "summary": summary,
        "items": items,
        "started": started,
        "ended": time.time(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": versions(),
        "sentences_file": str(args.sentences),
        "sentences_sha256": sha256_file(args.sentences),
    }
    write_json(args.out / "measured.json", measured)
    print(json.dumps({"type": "done", "out": str(args.out), **summary}), flush=True)


if __name__ == "__main__":
    main()
