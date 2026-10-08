"""Training toolkit for My AI (PHASE9.md item 55): prepare a dataset, fine-tune with QLoRA
(Unsloth + TRL), export to GGUF, and register the result as a trained version of the AI.

These scripts run in their own virtual environment (.venv-train, CUDA PyTorch), never inside
the app: the app's .venv keeps a CPU-only torch for speech. The heavy libraries are imported
only inside the functions that need them, so prepare / doctor / the tests run without them.
"""
