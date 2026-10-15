"""A long-running speech engine for the app (Voice Studio V5/V7). The app starts it with the
engine's own Python (its own virtual environment) and talks to it over stdin/stdout, one JSON
object per line, so the engine's libraries never load into the app.

  python -m voice_lab.worker --engine omnivoice --model <OmniVoice folder> [--device cuda:0]
  python -m voice_lab.worker --engine sebridge --model <CosyVoice2-0.5B> --checkpoint <lao_tts.pt>
         --cosyvoice-repo <CosyVoice checkout>

Request:  {"id": "1", "text": "...", "ref": "<reference.wav>", "ref_text": "...", "language": "lo",
           "out": "<file.wav>"}
Answer:   {"id": "1", "ok": true, "seconds": 1.2, "audio_seconds": 2.5, "sample_rate": 24000}
          {"id": "1", "ok": false, "error": "..."}

Offline: models load from local folders only. Paths come from the app, which keeps them inside
DATA_DIR; nothing from a voice folder is executed (reference clips are read as audio only).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from app.voice.wavinfo import write_wav16

from .synth import SEBRIDGE_LAO_SHA256


def _say(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


# OmniVoice plans the length of its speech from the reference: (weight of the reference text) /
# (clip length). So the reference set the speed: a one-word reference in 3.22 s (2.8 weight/s) made
# it plan ~4x the natural length (81.7 s for 200 Lao characters, ~19 s natural), and long texts
# failed. The length now comes from a standard rate times the user's speed setting, whatever the
# reference's pace. Heuristic: MMS-TTS read a Lao sentence at 11.9 weight/s (OmniVoice's weights).
NATURAL_RATE = 11.9  # weight units per second at speed 1.0
SHORT_S = 2.0  # below this, lengthen like OmniVoice does (a very short clip sounds cut off)


def planned_duration(weight: float, speed: float) -> float | None:
    """Seconds of speech for a text of this weight at this speed (1.0 = normal), or None (empty)."""
    if weight <= 0 or speed <= 0:
        return None
    seconds = weight / (NATURAL_RATE * speed)
    if seconds < SHORT_S:  # OmniVoice's own curve for short texts (power 1/3)
        seconds = SHORT_S * (seconds / SHORT_S) ** (1 / 3)
    return round(seconds, 2)


class OmniVoiceWorker:
    rate = 24000  # its README: arrays at 24 kHz

    def __init__(self, args: argparse.Namespace):
        import inspect

        import torch
        from omnivoice import OmniVoice

        cuda = args.device.startswith("cuda")
        self.model = OmniVoice.from_pretrained(
            args.model, device_map=args.device, dtype=torch.float16 if cuda else torch.float32
        )
        params = inspect.signature(self.model.generate).parameters
        self.lang_param = next((n for n in ("language_id", "language") if n in params), None)
        self.has_duration = "duration" in params
        self.prompts: dict[tuple[str, float, str], Any] = {}
        from omnivoice.utils.duration import RuleDurationEstimator

        self.estimator = RuleDurationEstimator()

    def speak(self, text: str, ref: str, ref_text: str, language: str, speed: float = 1.0):
        key = (ref, os.path.getmtime(ref), ref_text)
        if key not in self.prompts:  # encoding a reference takes time: once per clip
            self.prompts[key] = self.model.create_voice_clone_prompt(ref_audio=ref, ref_text=ref_text)
        extra = {self.lang_param: language} if self.lang_param else {}
        seconds = planned_duration(self.estimator.calculate_total_weight(text), speed)
        if self.has_duration and seconds:
            extra["duration"] = seconds
        audio = self.model.generate(text=text, voice_clone_prompt=self.prompts[key], **extra)
        return audio[0], self.rate


class SEBridgeWorker:
    def __init__(self, args: argparse.Namespace):
        from training.common import sha256_file

        if sha256_file(Path(args.checkpoint)) != SEBRIDGE_LAO_SHA256:
            raise SystemExit("checkpoint hash mismatch")
        repo = Path(args.cosyvoice_repo).resolve()
        sys.path[:0] = [str(repo), str(repo / "third_party" / "Matcha-TTS")]
        import torch
        from cosyvoice.cli.cosyvoice import CosyVoice2
        from cosyvoice.utils.file_utils import load_wav

        self.torch, self.load_wav = torch, load_wav
        self.cv = CosyVoice2(str(args.model), load_jit=False, load_trt=False, load_vllm=False, fp16=False)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        self.cv.model.llm.load_state_dict(state, strict=False)
        self.rate = int(self.cv.sample_rate)
        self.prompts: dict[tuple[str, float], Any] = {}

    def speak(self, text: str, ref: str, ref_text: str, language: str, speed: float = 1.0):
        key = (ref, os.path.getmtime(ref))
        if key not in self.prompts:
            self.prompts[key] = self.load_wav(ref, 16000)
        # the model card: Lao uses cross-lingual inference (the reference without its transcript)
        out = self.cv.inference_cross_lingual(text, self.prompts[key], stream=False, speed=speed)
        parts = [o["tts_speech"] for o in out]
        return self.torch.cat(parts, dim=1)[0].float().cpu().numpy(), self.rate


WORKERS = {"omnivoice": OmniVoiceWorker, "sebridge": SEBridgeWorker}


def serve(engine: Any, lines) -> None:  # noqa: ANN001
    for line in lines:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except ValueError:
            _say({"ok": False, "error": "bad request"})
            continue
        rid = req.get("id")
        try:
            t0 = time.perf_counter()
            speed = float(req.get("speed") or 1.0)
            samples, rate = engine.speak(
                req["text"], req["ref"], req.get("ref_text", ""), req.get("language", "lo"), speed
            )
            write_wav16(Path(req["out"]), samples, rate)
            took = time.perf_counter() - t0
            _say(
                {
                    "id": rid,
                    "ok": True,
                    "seconds": round(took, 3),
                    "audio_seconds": round(len(samples) / rate, 3),
                    "sample_rate": rate,
                }
            )
        except Exception as e:  # noqa: BLE001 - every failure is an answer, the worker keeps running
            _say({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}"[:1000]})


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs an engine
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, choices=sorted(WORKERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--cosyvoice-repo")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    # The app sends UTF-8 (Lao, Thai). On Windows a piped stdin is read in the system code page
    # by default, which garbles those texts before they reach the engine.
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    try:
        engine = WORKERS[args.engine](args)
    except Exception as e:  # noqa: BLE001
        _say({"ready": False, "error": f"{type(e).__name__}: {e}"[:2000]})
        raise SystemExit(2) from e
    _say({"ready": True, "engine": args.engine, "load_seconds": round(time.perf_counter() - t0, 2)})
    serve(engine, sys.stdin)


if __name__ == "__main__":
    main()
