"""The training toolkit's pure parts (no GPU or training libraries needed)."""

import json
from pathlib import Path

import pytest

from training import doctor, export, prepare
from training.train_sft import Config, last_checkpoint


def _jsonl(path: Path, rows: list) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _ai(tmp_path: Path) -> Path:
    folder = tmp_path / "ai-12345678"
    (folder / "datasets").mkdir(parents=True)
    (folder / "ai.json").write_text(json.dumps({"format": "local-llm-studio.ai/1", "id": "a1"}), encoding="utf-8")
    return folder


def test_accepted_shapes_become_chat_messages():
    assert prepare.to_messages({"instruction": "Translate", "input": "ສະບາຍດີ", "output": "สวัสดี"}) == [
        {"role": "user", "content": "Translate\n\nສະບາຍດີ"},
        {"role": "assistant", "content": "สวัสดี"},
    ]
    assert prepare.to_messages({"prompt": "q", "response": "a"})[1] == {"role": "assistant", "content": "a"}
    assert prepare.to_messages({"question": "q", "answer": "a"})[0]["role"] == "user"
    assert prepare.to_messages({"other": 1}) is None


def test_problems_are_found():
    ok = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert prepare.problem(ok, 100) is None
    assert prepare.problem([], 100) == "empty"
    assert prepare.problem([{"role": "user", "content": "q"}], 100) == "no_final_answer"
    assert prepare.problem([{"role": "bot", "content": "q"}], 100) == "bad_message"
    assert (
        prepare.problem([{"role": "user", "content": " "}, {"role": "assistant", "content": "a"}], 100)
        == "empty_message"
    )
    assert prepare.problem(ok, 1) == "too_long"


def test_prepare_dedupes_excludes_eval_items_and_splits_without_overlap(tmp_path):
    rows = [{"prompt": f"question {i}", "response": f"answer {i}"} for i in range(40)]
    rows += [{"prompt": "question 1", "response": "answer 1"}]  # duplicate
    rows += [{"prompt": "question 1", "response": "another answer"}]  # same question: same split
    rows += [{"prompt": "", "response": "x"}, "not a dict"]
    data = _jsonl(tmp_path / "data.jsonl", rows)
    evals = _jsonl(
        tmp_path / "eval.jsonl", [{"prompt": "question 7", "reference": "answer 7"}, {"prompt": "question 8"}]
    )
    out = prepare.prepare([data], [evals], 0.1, 0.1, 3407, 8000)
    assert out["problems"] == {"duplicate": 1, "in_excluded_set": 2, "empty_message": 1, "unrecognised": 1}
    parts = out["parts"]
    assert sum(len(p) for p in parts.values()) == 39
    test_q = {r["question_hash"] for r in parts["test"]}
    assert not test_q & {r["question_hash"] for r in parts["train"]} and parts["test"] and parts["val"]
    same_q = [name for name, rs in parts.items() for r in rs if r["messages"][0]["content"] == "question 1"]
    assert len(same_q) == 2 and len(set(same_q)) == 1
    # the same input and seed give the same split
    again = prepare.prepare([data], [evals], 0.1, 0.1, 3407, 8000)["parts"]
    assert [r["hash"] for r in again["test"]] == [r["hash"] for r in parts["test"]]


def test_prepare_cli_writes_the_splits_and_a_card(tmp_path, capsys):
    folder = _ai(tmp_path)
    data = _jsonl(
        tmp_path / "d.jsonl",
        [
            {"messages": [{"role": "user", "content": f"ສະບາຍດີ {i}"}, {"role": "assistant", "content": f"สวัสดี {i}"}]}
            for i in range(20)
        ],
    )
    prepare.main(["--ai", str(folder), "--input", str(data)])
    card = json.loads((folder / "datasets" / "card.json").read_text(encoding="utf-8"))
    assert sum(card["counts"].values()) == 20 and card["languages_by_script"] == {"lo": 20, "th": 20}
    assert (folder / "datasets" / "train.jsonl").read_text(encoding="utf-8").count("\n") == card["counts"]["train"]
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["type"] == "prepared"


def test_a_locked_split_keeps_its_questions_as_the_data_grows(tmp_path, capsys):
    folder = _ai(tmp_path)
    row = lambda i: {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}  # noqa: E731
    lock = folder / "datasets" / "locked_split.json"
    prepare.main(["--ai", str(folder), "--input", str(_jsonl(tmp_path / "d1.jsonl", [row(i) for i in range(20)])),
                  "--keep", str(lock)])  # fmt: skip
    lines = lambda n: sorted((folder / "datasets" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines())  # noqa: E731
    first = {n: lines(n) for n in ("val", "test")}
    held = json.loads(lock.read_text(encoding="utf-8"))
    assert len(held["val"]) == 2 and len(held["test"]) == 2
    # twice the data: validation and test are the same questions, every new one is trained on
    prepare.main(["--ai", str(folder), "--input", str(_jsonl(tmp_path / "d2.jsonl", [row(i) for i in range(40)])),
                  "--keep", str(lock)])  # fmt: skip
    card = json.loads((folder / "datasets" / "card.json").read_text(encoding="utf-8"))
    assert card["counts"] == {"train": 36, "val": 2, "test": 2} and card["locked"] == {"val": 2, "test": 2}
    assert {n: lines(n) for n in ("val", "test")} == first


def test_a_weighted_file_is_trained_on_more_times(tmp_path, capsys):
    folder = _ai(tmp_path)
    row = lambda i: {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}  # noqa: E731
    mine = _jsonl(tmp_path / "manual.jsonl", [row(i) for i in range(10)])
    other = _jsonl(tmp_path / "generated.jsonl", [row(i) for i in range(10, 20)])
    prepare.main(["--ai", str(folder), "--input", str(mine), "--input", str(other), "--val", "0", "--test", "0",
                  "--weight", "manual.jsonl=2"])  # fmt: skip
    card = json.loads((folder / "datasets" / "card.json").read_text(encoding="utf-8"))
    assert card["counts"]["train"] == 30 and card["weights"] == {"manual.jsonl": 2}
    with pytest.raises(SystemExit):
        prepare.main(["--ai", str(folder), "--input", str(mine), "--weight", "nonsense"])


def test_scripts_refuse_a_folder_that_is_not_an_ai(tmp_path):
    data = _jsonl(tmp_path / "d.jsonl", [{"prompt": "q", "response": "a"}])
    with pytest.raises(SystemExit):
        prepare.main(["--ai", str(tmp_path), "--input", str(data)])


def test_doctor_verdict():
    base = {
        "python": {"version": [3, 11, 2]},
        "disk_free_bytes": 200 * 2**30,
        "libraries": dict.fromkeys(doctor.LIBS, "1.0"),
    }
    ready = {
        **base,
        "torch_gpu": {"cuda_available": True, "capability": [7, 5], "bf16": False, "vram_total_bytes": 4 * 2**30},
        "nvidia_smi": None,
    }
    assert [i["code"] for i in doctor.verdict(ready)] == ["NO_BF16", "LOW_VRAM"]  # warnings only
    cpu = {
        **base,
        "torch_gpu": {"cuda_available": False},
        "nvidia_smi": {"capability": [7, 5], "vram_total_bytes": 4 * 2**30},
    }
    assert {"level": "fail", "code": "TORCH_CPU_ONLY"} in doctor.verdict(cpu)
    old = {**base, "python": {"version": [3, 13, 0]}, "torch_gpu": None, "nvidia_smi": {"capability": [6, 1]}}
    codes = {i["code"] for i in doctor.verdict(old)}
    assert {"PYTHON_VERSION", "GPU_TOO_OLD"} <= codes


def test_training_config_is_checked(tmp_path):
    good = {"ai_folder": str(tmp_path), "run": "run-001", "base_model": "unsloth/Qwen2.5-0.5B-Instruct"}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    cfg = Config.load(path)
    assert cfg.load_in_4bit and cfg.batch_size == 1 and cfg.max_seq_length == 512
    path.write_text(
        json.dumps({**good, "init_adapter": "training/run-001/adapter", "from_run": "run-001"}), encoding="utf-8"
    )
    assert Config.load(path).init_adapter == "training/run-001/adapter"
    path.write_text(json.dumps({**good, "early_stop_patience": 3}), encoding="utf-8")
    assert Config.load(path).early_stop_patience == 3
    for bad in (
        {"run": "../x"},
        {"lora_r": 0},
        {"surprise": 1},
        {"responses_only": {"a": "b"}},
        {"init_adapter": "../other-ai/training/run-001/adapter"},
        {"init_adapter": "C:/x/adapter"},
        {"early_stop_patience": -1},
    ):
        path.write_text(json.dumps({**good, **bad}), encoding="utf-8")
        with pytest.raises(SystemExit):
            Config.load(path)


def test_last_checkpoint_is_the_highest_step(tmp_path):
    for step in (5, 50, 25):
        (tmp_path / f"checkpoint-{step}").mkdir()
    assert last_checkpoint(tmp_path).name == "checkpoint-50"
    assert last_checkpoint(tmp_path / "none") is None


def test_export_names_follow_lmstudio_and_ollama_layouts():
    assert export.ollama_name("lao-helper-a1b2c3d4", "Run-001") == "my-ai-lao-helper-a1b2c3d4:run-001"
    assert export.gguf_name("lao-a1", "run-001", "q4_k_m") == "lao-a1-run-001-Q4_K_M.gguf"
    assert export.modelfile("lao-a1-run-001-Q4_K_M.gguf") == "FROM ../../lao-a1-run-001-Q4_K_M.gguf\n"


def test_unsloth_is_imported_before_transformers_and_trl():
    # Unsloth patches transformers / trl when it is imported; a sorter must not move it below them.
    src = (Path(__file__).parents[1] / "training" / "train_sft.py").read_text(encoding="utf-8")
    first = src.index("from unsloth import")
    assert first < src.index("from transformers import") and first < src.index("from trl import")


def test_bf16_only_where_it_is_native():
    from training.common import native_bf16

    assert native_bf16((7, 5)) is False  # compute capability 7.5: torch may say True (emulation); train in fp16
    assert native_bf16([8, 6]) is True and native_bf16(None) is False


def test_progress_line_merges_the_trainers_own_logs():
    from types import SimpleNamespace

    from training.train_sft import log_fields

    state = SimpleNamespace(global_step=3, max_steps=30, epoch=0.1)
    fields = log_fields(state, {"loss": 1.5, "epoch": 0.11, "type": "x"}, 2**30, 12.34)
    assert fields == {"step": 3, "max_steps": 30, "epoch": 0.11, "loss": 1.5, "vram_peak_bytes": 2**30, "elapsed": 12.3}


def test_find_quantize_takes_the_program_not_its_dll(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "llama-quantize-impl.dll").write_bytes(b"x")
    assert export.find_quantize(tmp_path) is None
    (tmp_path / "bin" / "llama-quantize.exe").write_bytes(b"x")
    assert export.find_quantize(tmp_path).name == "llama-quantize.exe"


def test_mixed_precision_follows_how_the_model_was_loaded():
    from training.train_sft import mixed_precision

    assert mixed_precision("torch.float32", False) == (False, False, "fp32")  # Gemma 3 on a compute capability 7.5 card
    assert mixed_precision("torch.float16", False) == (True, False, "fp16")  # Qwen on a compute capability 7.5 card
    assert mixed_precision("torch.bfloat16", True) == (False, True, "bf16")  # compute capability 8.0 or newer


def test_downloaded_chat_models_are_found_in_the_hugging_face_cache(tmp_path):
    from app.services.training_catalog import downloaded

    def model(name, archs, weights=True, blob=1000):
        d = tmp_path / f"models--{name.replace('/', '--')}"
        snap = d / "snapshots" / "abc"
        snap.mkdir(parents=True)
        (snap / "config.json").write_text(json.dumps({"architectures": archs}), encoding="utf-8")
        if weights:
            (snap / "model.safetensors").write_bytes(b"x")
        (d / "blobs").mkdir()
        (d / "blobs" / "b1").write_bytes(b"x" * blob)

    model("unsloth/gemma-3-1b-it", ["Gemma3ForCausalLM"], blob=2000)
    model("unsloth/gemma-3-1b-it-unsloth-bnb-4bit", ["Gemma3ForCausalLM"], blob=500)
    model("someone/my-model", ["LlamaForCausalLM"])
    model("openai/whisper-small", ["WhisperForConditionalGeneration"])  # speech, not chat
    model("facebook/mms-tts-lao", ["VitsModel"])
    model("x/tokenizer-only", ["Qwen2ForCausalLM"], weights=False)
    assert downloaded(tmp_path) == {"unsloth/gemma-3-1b-it": 2500, "someone/my-model": 1000}
    assert downloaded(tmp_path / "missing") == {}


FAKE_HF = {
    "GnLOLot/MiniCPM5-1B-Thinking-GGUF": {
        "id": "GnLOLot/MiniCPM5-1B-Thinking-GGUF",
        "cardData": {"base_model": "GnLOLot/MiniCPM5-1B-Thinking"},
    },
    "GnLOLot/MiniCPM5-1B-Thinking": {
        "id": "GnLOLot/MiniCPM5-1B-Thinking",
        "cardData": {"license": "apache-2.0"},
        "config": {"architectures": ["LlamaForCausalLM"]},
        "siblings": [{"rfilename": "model.safetensors", "size": 2161290944}, {"rfilename": "config.json", "size": 748}],
    },
    "lmstudio-community/gemma-4-E2B-it-GGUF": {"id": "x", "cardData": {"base_model": ["google/gemma-4-E2B-it"]}},
    "google/gemma-4-E2B-it": {
        "id": "google/gemma-4-E2B-it",
        "gated": "manual",
        "config": {"architectures": ["Gemma4ForConditionalGeneration"]},
        "siblings": [{"rfilename": "model.safetensors", "size": 10}],
    },
    "someone/only-gguf-GGUF": {"id": "y", "cardData": {"base_model": "someone/only-gguf"}},
    "someone/only-gguf": {
        "id": "someone/only-gguf",
        "config": {"architectures": ["LlamaForCausalLM"]},
        "siblings": [{"rfilename": "a.gguf"}],
    },
    "nobody/no-card-GGUF": {"id": "z", "cardData": {}},
}


def _lmstudio(tmp_path):
    root = tmp_path / "lmstudio"
    for repo in [*FAKE_HF, "missing/offline-GGUF"]:
        if repo.endswith("-GGUF"):
            (root / repo).mkdir(parents=True)
            (root / repo / "m.gguf").write_bytes(b"x")
    (root / "my-ai" / "lao-1").mkdir(parents=True)
    (root / "my-ai" / "lao-1" / "x.gguf").write_bytes(b"x")  # the user's own models: not looked up
    (root / "Qwen" / "no-gguf-here").mkdir(parents=True)
    return root


def test_the_original_of_each_downloaded_gguf_is_found(tmp_path):
    from app.services import training_catalog as tc

    root = _lmstudio(tmp_path)
    ggufs = tc.lmstudio_ggufs(root)
    assert "my-ai/lao-1" not in ggufs and "Qwen/no-gguf-here" not in ggufs and len(ggufs) == 5
    found = {o["gguf"]: o for o in tc.find_originals(ggufs, FAKE_HF.get)}
    mini = found["GnLOLot/MiniCPM5-1B-Thinking-GGUF"]
    assert mini["status"] == "trainable" and mini["original"] == "GnLOLot/MiniCPM5-1B-Thinking"
    assert mini["weights_bytes"] == 2161290944 and mini["license"] == "apache-2.0"
    gemma = found["lmstudio-community/gemma-4-E2B-it-GGUF"]
    assert gemma["status"] == "trainable" and gemma["gated"] is True  # needs a Hugging Face login
    assert found["someone/only-gguf-GGUF"]["status"] == "no_weights"
    assert found["nobody/no-card-GGUF"]["status"] == "no_base_model"
    assert found["missing/offline-GGUF"]["status"] == "lookup_failed"


def test_originals_are_looked_up_only_on_request_and_then_offered(client, tmp_path, monkeypatch):
    from app import system
    from app.services import training_catalog as tc

    root = _lmstudio(tmp_path)
    calls = []
    monkeypatch.setattr(system, "_lmstudio_folder", lambda: root)
    monkeypatch.setattr(tc, "hf_fetch", lambda repo: calls.append(repo) or FAKE_HF.get(repo))
    monkeypatch.setattr(tc, "downloaded", lambda hub=None: {})
    before = client.get("/api/training/base-models").json()
    assert calls == [] and not any(m["note"] == "original" for m in before)  # no network until asked
    assert client.get("/api/training/originals").json()["items"] == []
    found = client.post("/api/training/originals").json()
    assert found["checked_at"] and len(found["items"]) == 5
    calls.clear()
    after = {m["repo"]: m for m in client.get("/api/training/base-models").json()}
    assert calls == []  # the list uses the saved answer
    mini = after["GnLOLot/MiniCPM5-1B-Thinking"]
    assert mini["note"] == "original" and mini["from_gguf"] == "GnLOLot/MiniCPM5-1B-Thinking-GGUF"
    assert mini["weights_bytes"] == 2161290944 and mini["answers_only"] is False
    assert mini["params_b"] == 1.1 and mini["params_estimated"] is True  # from 2.16 GB at 2 bytes each
    assert after["google/gemma-4-E2B-it"]["gated"] is True
    assert "someone/only-gguf" not in after


def test_export_retries_on_the_cpu_only_when_the_gpu_is_too_small():
    from training.export import memory_short

    offload = ValueError(
        "We need an `offload_dir` to dispatch this model according to this `device_map`, the following "
        "submodules need to be offloaded: base_model.model.model.layers.21"
    )
    assert memory_short(offload)
    assert memory_short(RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"))
    assert not memory_short(ValueError("Unrecognized model in unsloth/x"))


def test_count_tokens_uses_the_tokenizer_and_reports_rows_over_the_length(tmp_path, capsys, monkeypatch):
    import sys
    import types

    from training import count_tokens

    class Tok:
        def apply_chat_template(self, messages, tokenize=True):
            return list(" ".join(m["content"] for m in messages))  # one token per character

    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name, local_files_only: Tok())
    monkeypatch.setitem(sys.modules, "transformers", fake)
    folder = _ai(tmp_path)
    pair = lambda n: [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a" * n}]  # noqa: E731
    rows = [{"messages": pair(n)} for n in (10, 100)]
    (folder / "datasets" / "source").mkdir(parents=True, exist_ok=True)
    _jsonl(folder / "datasets" / "source" / "manual.jsonl", rows)
    count_tokens.main(["--ai", str(folder), "--base", "x/y", "--max-length", "50"])
    out = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (out["rows"], out["over"], out["max"]) == (2, 1, 102)
    assert out["files"] == {"manual.jsonl": {"rows": 2, "over": 1}} and out["examples"][0]["tokens"] == 102
