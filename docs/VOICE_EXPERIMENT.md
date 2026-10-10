# Voice Studio V1: engine experiment

Item V1 of `VoiceStudio_1.md`. The goal is to find out, outside the app, whether any engine can speak Lao in your own voice well enough. These scripts have no UI and the app does not import them. V4–V6 depend on the results.

## Rules for this experiment

- Use only your own voice. Never use audio from the internet, videos or other people.
- Everything stays on this PC. Recordings, outputs and keys live in the lab folder, outside the repository.
- A model is downloaded only after you agree to that download. Every `synth` run is offline unless `--allow-download` is passed.
- Lao sentences are written or approved by a Lao reader, never by a model.
- Every number in the report is measured on this PC. The scripts write it to `measured.json`.

## Lab folder

```text
E:\LLM\LocalLLMStudio\voice-lab\
  refs\        your reference clips (WAV) and their exact transcripts (.txt, UTF-8)
  sentences\   test_lo.txt: held-out test sentences, one per line, never used as a reference
  runs\        one folder per engine run (NNN.wav + measured.json)
  listening\   blind sessions handed to listeners (no key inside)
  keys\        the keys of the blind sessions: keep them away from listeners
  envs\        one virtual environment per engine
  models\      downloaded engine files
```

## 1. Record the reference clips

1. **Room.** Use a quiet room with soft things around (curtains, bed, sofa) to cut echo. Turn off fans and air conditioning while recording.
2. **Microphone.** Use the microphone you will keep using later (V3), at a fixed distance from your mouth. Write the distance down.
3. **Windows sound processing.** This is something you must do yourself; the browser and the scripts cannot control it.
   - Go to Settings › System › Sound › your microphone › **Audio enhancements: Off**.
   - Turn off *Voice clarity* / *Voice focus* if present.
   - Turn off noise suppression in the sound-card software (Realtek, Nahimic, ...).
4. **Recorder.** Use Audacity.
   - Set the project rate to the microphone's rate and record in mono.
   - Use **File › Export › WAV, Signed 16-bit PCM**.
   - Do not apply any effect: no noise reduction, no normalize.
   - Do not use Windows Sound Recorder: it saves compressed m4a.
5. **Level.** Never clip.
   - Peaks around -6 to -3 dBFS are a common recording practice. This is a heuristic, not a measured target.
   - Keep about 1 s of silence at the start and the end; the noise floor is measured from it.
6. **Clips.** Each clip has a `.txt` with exactly what you said.

| File | Length | Why |
|---|---|---|
| `ref_short.wav` | about 5–6 s, one sentence | OmniVoice's README asks for 3–10 s |
| `ref_mid.wav` | about 10–15 s | SE-Bridge-TTS gives no length; compare |
| `ref_long.wav` | about 30–60 s | to see whether a longer clip helps or hurts |

Speak naturally, in the tone you want the app to use. Write the sentences yourself, in everyday Lao.

**Or record in the app:** Create & Train › Voices › your voice › start a session, record, and **Accept** the good take. Then use **ref_short / ref_mid / ref_long** under it, which copies the WAV and its transcript into `voice-labefs\`. The app records uncompressed WAV with the browser's processing off; the Windows checklist still applies.

## 2. Check the clips

The check reads the file only and never changes it:

```powershell
cd D:\local-llm-studio\llm-backend
.venv\Scripts\python -m voice_lab.check_clip --wav E:\LLM\LocalLLMStudio\voice-lab\refs\ref_short.wav --text E:\LLM\LocalLLMStudio\voice-lab\refs\ref_short.txt --engine omnivoice
```

The report gives:
- format, length and peak;
- clipped samples;
- noise floor and speech minus noise;
- leading and trailing silence;
- warnings (`CLIPPED`, `TOO_QUIET`, `NOISY`, `NO_EDGE_SILENCE`, `LONG_SILENCE`, `NOT_MONO`, `NOT_PCM_16_OR_24`, `TOO_SHORT` / `TOO_LONG` for the engine).

The thresholds are heuristics and can be changed with options. Record again rather than editing the clip.

## 3. Test sentences

Put 10–20 Lao sentences in `sentences\test_lo.txt`, one per line (lines starting with `#` are skipped).
- Have a Lao reader check them.
- Include numbers, names, and a mix of tones.
- Never use them as a reference clip.
- Every engine speaks the same file.

## 4. Engines

Close LM Studio (or unload its models) before every GPU run. On Windows, nvidia-smi reports the whole GPU, so other programs change the numbers.

### 4a. Baseline: MMS-TTS Lao, the current voice

No download is needed: it uses the model the app already has and the backend's own environment.

```powershell
.venv\Scripts\python -m voice_lab.synth --engine mms --model E:\LLM\LocalLLMStudio\models\tts\mms-tts-lao --device cpu --sentences E:\LLM\LocalLLMStudio\voice-lab\sentences\test_lo.txt --out E:\LLM\LocalLLMStudio\voice-lab\runs\mms
```

`--device cpu` matches the app. MMS-TTS Lao is licensed CC-BY-NC 4.0 (non-commercial).

### 4b. SE-Bridge-TTS (Lao checkpoint on CosyVoice2-0.5B)

This engine needs downloads; ask before running them.

**Source facts, checked 2026-10-10:**
- The model card says Lao should use **cross-lingual** inference: the reference clip without its transcript.
- `lao_tts.pt` is 2,023,311,908 bytes. Its sha256 (`f88d0b24…`) is checked before loading, and it is loaded with `weights_only=True`.
- The CosyVoice2-0.5B repository is 4,856,505,002 bytes in total.
- License: SE-Bridge-TTS says only "other" (terms not published). CosyVoice2-0.5B is Apache-2.0. **Not cleared for anything beyond this private test.**
- CosyVoice's README uses Python 3.10 with conda. Its `requirements.txt` has Windows markers and pins torch 2.3.1 (cu121). This PC has Python 3.11 only, so 3.11 is tried first; if it fails, the options are to install Python 3.10 or to use WSL2 (ask first).

```powershell
cd E:\LLM\LocalLLMStudio\voice-lab
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git envs\CosyVoice
py -3.11 -m venv envs\.venv-cosyvoice
envs\.venv-cosyvoice\Scripts\python -m pip install "setuptools<70" wheel
envs\.venv-cosyvoice\Scripts\python -m pip install --no-build-isolation openai-whisper==20231117
envs\.venv-cosyvoice\Scripts\python -m pip install -r envs\CosyVoice\requirements.txt
envs\.venv-cosyvoice\Scripts\python -m pip install huggingface_hub
envs\.venv-cosyvoice\Scripts\hf download FunAudioLLM/CosyVoice2-0.5B --local-dir models\CosyVoice2-0.5B
envs\.venv-cosyvoice\Scripts\hf download isabeth/SE-Bridge-TTS lao_tts.pt --local-dir models\SE-Bridge-TTS

cd D:\local-llm-studio\llm-backend
E:\LLM\LocalLLMStudio\voice-lab\envs\.venv-cosyvoice\Scripts\python -m voice_lab.synth --engine sebridge --cosyvoice-repo E:\LLM\LocalLLMStudio\voice-lab\envs\CosyVoice --model E:\LLM\LocalLLMStudio\voice-lab\models\CosyVoice2-0.5B --checkpoint E:\LLM\LocalLLMStudio\voice-lab\models\SE-Bridge-TTS\lao_tts.pt --ref E:\LLM\LocalLLMStudio\voice-lab\refs\ref_mid.wav --sentences E:\LLM\LocalLLMStudio\voice-lab\sentences\test_lo.txt --out E:\LLM\LocalLLMStudio\voice-lab\runs\sebridge-mid
```

- If the GPU runs out of memory, try `--fp16`, then `--device cpu`. Each attempt goes to its own `--out` folder.
- Repeat with `ref_short` and `ref_long`, each into its own `--out` folder.

### 4c. OmniVoice

This engine needs downloads; ask before running them.

**Source facts, checked 2026-10-10:**
- Lao (`lo`) is in its language list, with **7.63 hours** of training data (Thai has 10,499.77 h), so Lao quality is the open question.
- The model is 2,450,344,112 bytes, plus an 805,665,628-byte audio tokenizer.
- License: code Apache-2.0, **pre-trained model CC-BY-NC**.
- Its README asks for a 3–10 s reference **in the same language** with its transcript. Without the transcript it would download Whisper, so `--ref-text` is required here.
- It installs torch 2.8.0 (cu128). Whether that build runs on this GTX 1650 Ti (compute 7.5) is checked with `torch.cuda.is_available()` right after the install.

```powershell
cd E:\LLM\LocalLLMStudio\voice-lab
py -3.11 -m venv envs\.venv-omnivoice
envs\.venv-omnivoice\Scripts\python -m pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
envs\.venv-omnivoice\Scripts\python -m pip install omnivoice
envs\.venv-omnivoice\Scripts\hf download k2-fsa/OmniVoice --local-dir models\OmniVoice

cd D:\local-llm-studio\llm-backend
E:\LLM\LocalLLMStudio\voice-lab\envs\.venv-omnivoice\Scripts\python -m voice_lab.synth --engine omnivoice --model E:\LLM\LocalLLMStudio\voice-lab\models\OmniVoice --ref E:\LLM\LocalLLMStudio\voice-lab\refs\ref_short.wav --ref-text E:\LLM\LocalLLMStudio\voice-lab\refs\ref_short.txt --sentences E:\LLM\LocalLLMStudio\voice-lab\sentences\test_lo.txt --out E:\LLM\LocalLLMStudio\voice-lab\runs\omnivoice-short
```

### 4d. Fine-tuning MMS-TTS Lao (feasibility only)

`finetune-hf-vits` (github.com/ylacombe/finetune-hf-vits) needs:
- 80–150 transcribed samples, per its README;
- a one-time discriminator conversion for a new language.

In V1 we only check that the conversion and a few training steps run on this PC. Real fine-tuning waits for the recordings from V3. A fine-tuned model inherits CC-BY-NC 4.0.

### XTTS-v2: not tested

Its 17 languages do not include Lao (huggingface.co/coqui/XTTS-v2).

### Scripts used on this PC

`voice-lab\envs\setup_omnivoice.sh` and `setup_sebridge.sh` (Git Bash) run the commands above with the pip and Hugging Face caches on E: (drive C: was nearly full). Their logs are next to them.

Notes from the installs on 2026-10-10:
- torch 2.8.0+cu128 reports CUDA on the GTX 1650 Ti.
- `openai-whisper==20231117` (pinned by CosyVoice) does not build with current setuptools (`pkg_resources` is missing). It is built first against `setuptools<70` without build isolation.

In the app, Create & Train › Voices › *Voice made from recordings* uses these environments directly (`voice_lab.worker`).

## 5. Blind listening test

```powershell
.venv\Scripts\python -m voice_lab.blind pack --run E:\LLM\LocalLLMStudio\voice-lab\runs\mms --run E:\LLM\LocalLLMStudio\voice-lab\runs\sebridge-mid --run E:\LLM\LocalLLMStudio\voice-lab\runs\omnivoice-short --out E:\LLM\LocalLLMStudio\voice-lab\listening\session-1 --key E:\LLM\LocalLLMStudio\voice-lab\keys\session-1.json --seed 20261010 --reference E:\LLM\LocalLLMStudio\voice-lab\refs\ref_mid.wav
```

**What `pack` produces:**
- `listening\session-1\` holds `audio\A001.wav …`, `ratings.csv`, `README.txt` and `reference_voice.wav`. It contains no key.
- Only sentences that every run spoke are included.
- The same seed always gives the same order.
- The key must be outside the listening folder, and an existing key is never overwritten.

**What each listener does:**
- Fills a copy of `ratings.csv`, rating each item 1–5 on four points: intelligibility, naturalness, similarity to `reference_voice.wav`, and pronunciation including tones.
- Notes dropped or added words and tone errors in their own columns.

```powershell
.venv\Scripts\python -m voice_lab.blind score --key E:\LLM\LocalLLMStudio\voice-lab\keys\session-1.json --ratings ratings-noy.csv ratings-kham.csv
```

**What `score` reports per engine:**
- items, raters and mean scores;
- the number of items with dropped or added words and with tone errors;
- the exact-agreement percentage between raters.

Few items and few raters prove little; the output says so.

### Finding Lao listeners

- Ask 2–3 people whose first language is Lao, such as colleagues, friends or family, who do not know which file comes from which engine.
- You can rate *similarity* yourself. You know your voice best, but you are not blind to the rest.
- Plan about 20–30 minutes per person, with headphones, in the shuffled order, one sheet each.
- Tell them that some recordings are generated by AI from your voice.

## 6. What the V1 report contains

For each engine:
- languages, cloning mode and reference length, from its documentation;
- license;
- whether it installed on Windows with this GPU;
- measured VRAM, load time, time per sentence and RTF, from `measured.json`;
- the listeners' results.

The baseline is the current MMS voice. Then stop and decide on V2–V6.
