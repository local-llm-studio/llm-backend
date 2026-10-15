"""Voice Studio V1 scripts: clip checks, output safety and the blind listening test (no engines)."""

import csv
import json
import math
import struct
from pathlib import Path

import pytest

from app.voice.wavinfo import Limits, WavError, analyse, read_lines, read_wav, script_counts, write_wav16
from voice_lab import blind, check_clip, synth

RATE = 16000


def tone(seconds: float, amp: float = 0.3, freq: float = 220.0) -> list[float]:
    return [amp * math.sin(2 * math.pi * freq * i / RATE) for i in range(int(seconds * RATE))]


def hiss(seconds: float, amp: float) -> list[float]:
    # deterministic "noise": alternating small values
    return [amp * (1 if i % 2 else -1) for i in range(int(seconds * RATE))]


def clean_clip() -> list[float]:
    return hiss(0.5, 0.0005) + tone(3.0) + hiss(0.5, 0.0005)


def test_a_clean_clip_has_no_warnings(tmp_path):
    path = tmp_path / "ref.wav"
    write_wav16(path, clean_clip(), RATE)
    r = analyse(read_wav(path))
    assert r["warnings"] == []
    assert r["sample_rate"] == RATE and r["channels"] == 1 and r["bits"] == 16
    assert 3.9 < r["duration_s"] < 4.1
    assert r["leading_silence_s"] == pytest.approx(0.5, abs=0.05)
    assert r["noise_floor_dbfs"] < -60 and r["speech_minus_noise_db"] > 40


def test_problems_are_reported():
    from app.voice.wavinfo import Wav

    clipped = Wav(RATE, 1, 16, "pcm", hiss(0.3, 0.0005) + [1.0] * 100 + tone(1, 0.9) + hiss(0.3, 0.0005))
    assert "CLIPPED" in analyse(clipped)["warnings"]
    quiet = Wav(RATE, 1, 16, "pcm", hiss(0.3, 0.0002) + tone(1, 0.05) + hiss(0.3, 0.0002))
    assert "TOO_QUIET" in analyse(quiet)["warnings"]
    noisy = Wav(RATE, 1, 16, "pcm", hiss(0.5, 0.008) + tone(1) + hiss(0.5, 0.008))
    assert "NOISY" in analyse(noisy)["warnings"]
    no_edges = Wav(RATE, 1, 16, "pcm", tone(2))
    assert "NO_EDGE_SILENCE" in analyse(no_edges)["warnings"]
    long_lead = Wav(RATE, 1, 16, "pcm", hiss(3, 0.0005) + tone(1) + hiss(0.3, 0.0005))
    assert "LONG_SILENCE" in analyse(long_lead)["warnings"]
    silent = Wav(RATE, 1, 16, "pcm", [0.0] * RATE)
    assert "NO_SPEECH" in analyse(silent)["warnings"]
    burst = tone(1, 0.05) + tone(0.02, 0.9) + tone(1, 0.05)
    click = Wav(RATE, 1, 16, "pcm", hiss(0.3, 0.0005) + burst + hiss(0.3, 0.0005))
    report = analyse(click)
    assert "SUDDEN_NOISE" in report["warnings"] and report["sudden_noises_at_s"]
    assert "SUDDEN_NOISE" not in analyse(Wav(RATE, 1, 16, "pcm", clean_clip()))["warnings"]
    short = analyse(Wav(RATE, 1, 16, "pcm", clean_clip()), Limits(min_s=5.0))
    assert "TOO_SHORT" in short["warnings"]


def _raw_wav(path: Path, tag: int, channels: int, bits: int, payload: bytes, extensible_sub: int | None = None):
    rate = RATE
    block = channels * bits // 8
    if extensible_sub is None:
        fmt = struct.pack("<HHIIHH", tag, channels, rate, rate * block, block, bits)
    else:
        fmt = struct.pack("<HHIIHHHHI", 0xFFFE, channels, rate, rate * block, block, bits, 22, bits, 0)
        fmt += struct.pack("<H", extensible_sub) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(payload)) + payload
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def test_float_24bit_stereo_and_extensible_files_are_read(tmp_path):
    f32 = tmp_path / "f.wav"
    _raw_wav(f32, 3, 1, 32, struct.pack("<3f", 0.5, -0.25, 0.0))
    w = read_wav(f32)
    assert w.fmt == "float" and w.samples == [0.5, -0.25, 0.0]
    assert "NOT_PCM_16_OR_24" in analyse(w)["warnings"]

    b24 = tmp_path / "b24.wav"
    _raw_wav(
        b24, 1, 1, 24, (4194304).to_bytes(3, "little", signed=True) + (-8388608).to_bytes(3, "little", signed=True)
    )
    assert read_wav(b24).samples == [0.5, -1.0]

    stereo = tmp_path / "s.wav"
    _raw_wav(stereo, 1, 2, 16, struct.pack("<4h", 16384, 0, 16384, 0))
    s = read_wav(stereo)
    assert s.samples == [0.25, 0.25] and "NOT_MONO" in analyse(s)["warnings"]

    ext = tmp_path / "e.wav"
    _raw_wav(ext, 0, 1, 16, struct.pack("<2h", 16384, -16384), extensible_sub=1)
    assert read_wav(ext).samples == [0.5, -0.5]


def test_compressed_or_foreign_files_are_refused(tmp_path):
    (tmp_path / "x.wav").write_bytes(b"ID3\x04not a wav at all")
    with pytest.raises(WavError) as e:
        read_wav(tmp_path / "x.wav")
    assert e.value.code == "NOT_WAV"
    mp3_in_wav = tmp_path / "m.wav"
    _raw_wav(mp3_in_wav, 0x55, 1, 16, b"\x00" * 10)
    with pytest.raises(WavError) as e:
        read_wav(mp3_in_wav)
    assert e.value.code == "UNSUPPORTED_FORMAT"


def test_check_clip_reads_only_and_applies_the_engine_rule(tmp_path, capsys):
    path = tmp_path / "ref.wav"
    write_wav16(path, clean_clip(), RATE)
    before = path.read_bytes()
    text = tmp_path / "ref.txt"
    text.write_text("ສະບາຍດີ ທຸກຄົນ\n", encoding="utf-8")
    assert check_clip.main(["--wav", str(path), "--text", str(text), "--engine", "omnivoice"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["engine_reference_rule"]["min_s"] == 3.0 and out["transcript"]["scripts"]["lo"] > 0
    assert path.read_bytes() == before
    (tmp_path / "bad.wav").write_bytes(b"nope")
    assert check_clip.main(["--wav", str(tmp_path / "bad.wav")]) == 2


def test_scripts_are_counted_and_sentence_files_parsed(tmp_path):
    assert script_counts("ສະບາຍດີ สวัสดี Hi 12!") == {"lo": 7, "th": 6, "latin": 2, "other": 0}
    f = tmp_path / "s.txt"
    f.write_text("﻿# comment\nປະໂຫຍກໜຶ່ງ\n\n  ປະໂຫຍກສອງ  \n", encoding="utf-8")
    assert read_lines(f) == ["ປະໂຫຍກໜຶ່ງ", "ປະໂຫຍກສອງ"]


def test_synth_never_writes_into_a_folder_with_results(tmp_path):
    out = tmp_path / "run"
    synth.check_out_dir(out)  # new: created
    assert out.is_dir()
    (out / "001.wav").write_bytes(b"x")
    with pytest.raises(SystemExit):
        synth.check_out_dir(out)


def _run(tmp_path: Path, label: str, engine: str, texts: list[str], fail_index: int | None = None) -> Path:
    run = tmp_path / "runs" / label
    run.mkdir(parents=True)
    items = []
    for i, t in enumerate(texts, 1):
        if i == fail_index:
            items.append({"index": i, "text": t, "error": "boom"})
            continue
        write_wav16(run / f"{i:03d}.wav", tone(0.2, freq=200 + i), RATE)
        items.append({"index": i, "text": t, "file": f"{i:03d}.wav"})
    measured = {"format": "local-llm-studio.voice-lab/1", "engine": engine, "label": label, "items": items}
    (run / "measured.json").write_text(json.dumps(measured), encoding="utf-8")
    return run


def test_blind_pack_hides_labels_is_reproducible_and_keeps_the_key_apart(tmp_path):
    texts = ["ໜຶ່ງ", "ສອງ", "ສາມ"]
    a = _run(tmp_path, "mms", "mms", texts)
    b = _run(tmp_path, "sebridge-mid", "sebridge", texts, fail_index=2)
    out1, key1 = tmp_path / "s1", tmp_path / "keys" / "s1.json"
    r = blind.pack([a, b], out1, key1, seed=7)
    assert r["sentences"] == 2 and r["items"] == 4  # sentence 2 failed in one run: left out
    names = sorted(p.name for p in (out1 / "audio").iterdir())
    assert names == ["A001.wav", "A002.wav", "A003.wav", "A004.wav"]
    sheet = (out1 / "ratings.csv").read_text(encoding="utf-8-sig")
    assert "mms" not in sheet and "sebridge" not in sheet
    assert not any("key" in p.name for p in out1.rglob("*"))
    key = json.loads(key1.read_text(encoding="utf-8"))
    order1 = [(i["label"], i["text"]) for i in key["items"]]
    blind.pack([a, b], tmp_path / "s2", tmp_path / "keys" / "s2.json", seed=7)
    order2 = [(i["label"], i["text"]) for i in json.loads((tmp_path / "keys" / "s2.json").read_text("utf-8"))["items"]]
    assert order1 == order2  # same seed, same order
    with pytest.raises(blind.BlindError):
        blind.pack([a, b], tmp_path / "s3", tmp_path / "s3" / "key.json", seed=1)  # key inside the folder
    with pytest.raises(blind.BlindError):
        blind.pack([a, b], tmp_path / "s4", key1, seed=1)  # never overwrite a key
    with pytest.raises(blind.BlindError):
        blind.pack([a], tmp_path / "s5", tmp_path / "keys" / "s5.json", seed=1)


def _sheet(path: Path, rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(blind.COLUMNS)
        w.writerows(rows)
    return path


def test_scores_per_engine_with_agreement_and_validation(tmp_path):
    key = {
        "runs": [{"label": "mms"}, {"label": "mine"}],
        "items": [{"item": "A001", "label": "mms"}, {"item": "A002", "label": "mine"}],
    }
    codes = {"A001", "A002"}
    r1 = _sheet(
        tmp_path / "r1.csv",
        [
            ["A001", "t", "Noy", "4", "2", "1", "3", "", "", ""],
            ["A002", "t", "Noy", "4", "4", "5", "4", "ຄຳຫາຍ", "", ""],
        ],
    )
    r2 = _sheet(
        tmp_path / "r2.csv",
        [["A001", "t", "Kham", "4", "3", "1", "3", "", "ສຽງ", ""], ["A002", "t", "Kham", "", "", "", "", "", "", ""]],
    )  # not rated
    result = blind.score(key, blind.read_ratings([r1, r2], codes))
    assert result["engines"]["mms"]["scores"]["naturalness"] == {"mean": 2.5, "n": 2}
    assert result["engines"]["mine"]["with_dropped_or_added_words"] == 1
    assert result["engines"]["mms"]["with_tone_errors"] == 1
    assert result["agreement"]["intelligibility"] == {"exact_percent": 100.0, "pairs": 1}
    assert result["agreement"]["naturalness"] == {"exact_percent": 0.0, "pairs": 1}
    assert "prove little" in result["note"]
    bad = _sheet(tmp_path / "bad.csv", [["A001", "t", "Noy", "7", "", "", "", "", "", ""]])
    with pytest.raises(blind.BlindError):
        blind.read_ratings([bad], codes)
    twice = _sheet(tmp_path / "twice.csv", [["A001", "t", "Noy", "3", "", "", "", "", "", ""]] * 2)
    with pytest.raises(blind.BlindError):
        blind.read_ratings([twice], codes)
    nobody = _sheet(tmp_path / "nobody.csv", [["A001", "t", "", "3", "", "", "", "", "", ""]])
    with pytest.raises(blind.BlindError):
        blind.read_ratings([nobody], codes)


def test_omnivoice_plan_is_capped_at_a_natural_speaking_rate():
    from voice_lab.worker import MIN_RATE, capped_duration

    def weight(text):  # stand-in for OmniVoice's weights: 1.5 per character
        return 1.5 * len(text)

    text = "x" * 200  # weight 300
    # its own plan from a one-word reference: 81.7 s; capped at weight / MIN_RATE
    assert capped_duration(weight, text, "ref", 3.22, planned=81.7) == round(300 / MIN_RATE, 2)
    # a plan already at a natural pace is kept
    assert capped_duration(weight, text, "ref", 3.22, planned=20.0) is None
    assert capped_duration(weight, "", "ref", 3.22, planned=5.0) is None
