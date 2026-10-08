# Training experiment (PHASE9.md item 55)

> Since this experiment, the same steps run inside the app: **My AI > Train** (data, Check this
> PC, Start training with live progress, Stop / Resume, Register, Compare versions). This guide
> stays for running them by hand and for what was measured.

Goal: one real, small fine-tune on this PC, outside the app, to get **measured** numbers
(VRAM, time, speed, quality change) and the exact library versions. The in-app training jobs
(items 56-57) are built only on top of what this run proves.

The method is the common one on a single consumer GPU: **QLoRA supervised fine-tuning** with
[Unsloth](https://unsloth.ai/docs) + [TRL](https://huggingface.co/docs/trl), export to **GGUF**,
then import into **Ollama** (`ollama create`) and **LM Studio** (the publisher/model folder).

```
Review answers / your files ──► prepare ──► datasets/{train,val,test}.jsonl + card.json
                                          │
base model (Hugging Face) ──► train_sft (QLoRA, 4-bit base + LoRA adapter) ──► training/<run>/adapter + result.json
                                          │
                                export ──► <slug>-<run>-Q4_K_M.gguf  (LM Studio sees it)
                                          └► versions/<run>/{version.json, Modelfile} ──► ollama create
                                          │
          My AI > the AI > Register  ──► trained version (SHA-256 checked) ──► usable in chat
```

The base model is only the starting point; the trained model answers. A teacher model (if any)
only helps make data, which a person reviews.

## 0. What this PC has

Run the doctor in any Python (it reads, installs nothing):

```
cd llm-backend
.venv\Scripts\python -m training.doctor
```

Measured on 2026-10-08 on the 4 GB laptop: GTX 1650 Ti, 4 GB VRAM, compute capability 7.5
(Unsloth needs 7.0+), driver 610.88, no bf16 (Turing: fp16 is used). The app's `.venv` has a
CPU-only torch, so training needs its own environment. Free VRAM was about 1 GB while LM Studio
held a model: **unload chat models before training.**

### Measured: first run (pipeline test), 2026-10-08

| | |
|---|---|
| PC | GTX 1650 Ti 4 GB, compute 7.5, driver 610.88, Windows 11, Python 3.11.2 |
| Libraries | torch 2.14.1+cu126, unsloth 2026.10.3, trl 1.13.0, peft 0.21.2, transformers 5.17.0, bitsandbytes 0.50.2 |
| Base model | `unsloth/Qwen2.5-0.5B-Instruct`, 4-bit, LoRA r 16, max_seq_length 512, fp16 |
| Data | 44 English test records (36 train / 4 val / 4 test), written only to test the pipeline |
| Steps | 30 (batch 1 x grad_accum 4), about 3.1 s per step after the first |
| Time | 119 s in total (94 s training) |
| Peak VRAM | 1.03 GB (0.96 GiB) |
| Loss | train 0.68, eval 1.00 |
| Adapter | 45 MB |

This proves the pipeline runs on 4 GB; it says nothing about quality (tiny test data). The
first run's step 1 was slow (about 36 s) while Unsloth compiled.

## 1. Training environment (downloads several GB; run it yourself)

Install first: the NVIDIA driver, and Visual Studio Build Tools with *Desktop development with
C++* (Unsloth's Windows notes). Python 3.10-3.12.

```
cd llm-backend
powershell -ExecutionPolicy Bypass -File training\setup_env.ps1 -Python "py -3.11" -Cuda cu126
```

It creates `.venv-train`, installs PyTorch (CUDA) then Unsloth, runs the doctor and saves
`installed-versions.txt` in it. **Since 2026-10-09 the app keeps it in the data folder**
(`<DATA_DIR>\.venv-train`, shared by the web version and the desktop app): pass
`-Venv "<DATA_DIR>\.venv-train"`, or use Create & Train > Overview > Get ready to train. Below,
`.venv-train\Scripts\python` stands for that Python. Check the CUDA tag on <https://pytorch.org/get-started/locally/>.

If the install fails on Windows (Triton, bitsandbytes, compiler errors), the usual way out is
**WSL2** (Ubuntu) with the same steps on Linux; the AI folder can be reached from WSL as
`/mnt/<drive>/...`.

## 2. Data

- Create the AI in the app (Create & Train > My AI). Its folder is shown there.
- Get conversations: **Review answers > Export dataset** (JSONL, `{"messages": [...]}`), or your
  own JSONL (`messages`, `instruction/input/output`, `prompt/response`, `question/answer`).
- Read every Lao and Thai record yourself (or have a Lao reader do it). Do not train on text a
  model wrote unless a person checked it, and note the license of where it came from.
- Keep an evaluation set apart (Evaluate models > export, or a JSONL of `prompt` / `reference`):

```
.venv-train\Scripts\python -m training.prepare --ai "<AI folder>" --input export.jsonl --exclude eval.jsonl
```

This writes `datasets\train.jsonl`, `val.jsonl`, `test.jsonl` and `card.json` (counts, problems
found: duplicates, empty, too long, unrecognised; languages by script; seed). The same input and
seed give the same split, and test never shares a question with train.

A first useful run needs at least a few hundred reviewed examples; a few dozen only proves the
pipeline works.

## 3. Train

Create `<AI folder>\training\run-001\config.json`. A starting point for 4 GB VRAM:

```json
{
  "ai_folder": "E:/Models/my-ai/lao-helper-a1b2c3d4",
  "run": "run-001",
  "base_model": "unsloth/Qwen2.5-0.5B-Instruct",
  "max_seq_length": 512,
  "load_in_4bit": true,
  "lora_r": 16,
  "lora_alpha": 16,
  "learning_rate": 0.0002,
  "epochs": 1,
  "max_steps": 60,
  "batch_size": 1,
  "grad_accum": 8,
  "eval_steps": 20,
  "save_steps": 20,
  "seed": 3407,
  "responses_only": {"instruction_part": "<|im_start|>user\n", "response_part": "<|im_start|>assistant\n"}
}
```

- `base_model`: check the repository exists on Hugging Face and **read its license** first; the
  first run downloads it. On 4 GB, stay at 0.5B-1B; a 16 GB GPU can try 3B-8B.
- `max_steps: 60` is a short first run; remove it (or set -1) to train full epochs.
- `responses_only` makes the model learn only the answers. The markers above are Qwen's chat
  template; other model families use other markers (or set it to `null`).

Unload chat models in LM Studio / Ollama, then:

```
.venv-train\Scripts\python -m training.train_sft --config "<AI folder>\training\run-001\config.json"
```

Each line it prints is JSON (`start`, `log` with loss / step / VRAM peak, `checkpoint`, `done`).
To stop cleanly, create an empty file `STOP` in the run folder; continue later with `--resume`.
`result.json` records the measured seconds, peak VRAM, steps, losses and library versions.

Out of memory: lower `max_seq_length` (384, 256) or `lora_r` (8), keep `batch_size` 1, close
other GPU programs.

## 4. Export and import

```
.venv-train\Scripts\python -m training.export --ai "<AI folder>" --run run-001 --quant q4_k_m [--ollama]
```

- Writes `<slug>-run-001-Q4_K_M.gguf` in the AI folder (LM Studio lists it under `my-ai/<slug>`),
  and `versions\run-001\version.json` + `Modelfile`; `--ollama` runs `ollama create
  my-ai-<slug>:run-001`.
- If Unsloth's GGUF step fails or hangs on Windows (on the 4 GB PC its download of llama.cpp's
  `source.tar.gz` stayed at 0 bytes), use `--method llamacpp --llama-cpp .llama.cpp`
  (merged 16-bit model → `convert_hf_to_gguf.py` → `llama-quantize`). Set the folder up once:
  ```
  git clone --depth 1 https://github.com/ggml-org/llama.cpp .llama.cpp
  ```
  and put `llama-quantize.exe` (with its DLLs) in `.llama.cppin`: from a llama.cpp Windows
  release zip, or from the prebuilt files Unsloth already unpacked under
  `%USERPROFILE%\.unsloth\.llama_cpp_prebuilt_*\extracted`.

Then in the app: **My AI > the AI > Train > Register**. The app checks that the record belongs
to the AI and the file is inside its folder with the recorded SHA-256, then looks for the model in
**LM Studio** first (LM Studio does not report paths: an entry with publisher `my-ai` and the
file's size or the AI's name; open LM Studio's My Models once so it picks the file up), then in
Ollama (if `--ollama` was used). From then on, chats with provider *My AI* answer with this model.

## 5. Measure and record

1. Evaluate the base model and the trained model on the **test** split / your evaluation set in
   *Evaluate models* (manual ratings are the main score).
2. Write down, from `result.json` and the evaluation: base model, data counts, seconds, peak
   VRAM, samples/s, final train / eval loss, the rating change, and `installed-versions.txt`.
3. Only if the trained model is clearly better is it worth building in-app training jobs on top.

## Rules that do not change

- Nothing leaves the PC; the only downloads are the libraries and the base model you choose.
- The evaluation set is never trained on (`--exclude`).
- Scripts never run code from an AI folder; paths cannot leave it.
- The app does not decide what a license allows: keep your notes in the AI's license notes.
