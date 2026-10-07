"""Optional voice features (the `voice` extra): speech recognition and Lao text-to-speech.

Nothing here imports faster-whisper, transformers or torch at module load, so the core app runs
without the extra; routes return VOICE_EXTRA_MISSING instead.
"""
