"""Check a reference clip before any engine uses it. Reads the file only; never changes it.

  python -m voice_lab.check_clip --wav ref_short.wav [--text ref_short.txt] [--engine omnivoice]

Prints one JSON report: format, length, peak, clipping, noise floor from the silence at the edges,
leading / trailing silence, and warnings. With --engine, the clip length is checked against what
that engine's documentation asks for (only where it says something).
"""

import argparse
import json
from pathlib import Path

from app.voice.wavinfo import Limits, WavError, analyse, read_wav, script_counts
from training.common import sha256_file

# Reference length per engine, only as written in the engine's own documentation (checked
# 2026-10-10). None: the documentation gives no length.
ENGINE_REF = {
    "omnivoice": {"min_s": 3.0, "max_s": 10.0, "source": "github.com/k2-fsa/OmniVoice README, Tips"},
    "sebridge": {"min_s": None, "max_s": None, "source": "huggingface.co/isabeth/SE-Bridge-TTS (not stated)"},
    "mms": {"min_s": None, "max_s": None, "source": "MMS-TTS has one fixed voice; no reference is used"},
}


def report(wav_path: Path, text_path: Path | None, engine: str | None, limits: Limits) -> dict:
    if engine:
        rule = ENGINE_REF[engine]
        limits.min_s, limits.max_s = rule["min_s"], rule["max_s"]
    try:
        out = analyse(read_wav(wav_path), limits)
    except WavError as e:
        return {"file": str(wav_path), "error": e.code, "detail": str(e)}
    out = {"file": str(wav_path), "sha256": sha256_file(wav_path), **out}
    if engine:
        out["engine_reference_rule"] = {"engine": engine, **ENGINE_REF[engine]}
    if text_path:
        text = text_path.read_text(encoding="utf-8-sig").strip()
        out["transcript"] = {"chars": len(text), "scripts": script_counts(text)}
        if not text:
            out["warnings"].append("EMPTY_TRANSCRIPT")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", required=True, type=Path, nargs="+")
    ap.add_argument("--text", type=Path, help="the exact transcript of the clip (UTF-8)")
    ap.add_argument("--engine", choices=sorted(ENGINE_REF))
    d = Limits()
    ap.add_argument("--speech-dbfs", type=float, default=d.speech_dbfs)
    ap.add_argument("--quiet-peak-dbfs", type=float, default=d.quiet_peak_dbfs)
    ap.add_argument("--noisy-floor-dbfs", type=float, default=d.noisy_floor_dbfs)
    args = ap.parse_args(argv)
    if args.text and len(args.wav) > 1:
        ap.error("--text goes with a single --wav")
    worst = 0
    for wav in args.wav:
        lim = Limits(
            speech_dbfs=args.speech_dbfs, quiet_peak_dbfs=args.quiet_peak_dbfs, noisy_floor_dbfs=args.noisy_floor_dbfs
        )
        out = report(wav, args.text, args.engine, lim)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        worst = max(worst, 2 if "error" in out else 1 if out["warnings"] else 0)
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
