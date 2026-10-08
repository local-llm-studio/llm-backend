# Creates the training environment .venv-train next to the app (separate from the app's .venv,
# which keeps a CPU-only torch for speech). Downloads several GB: PyTorch with CUDA, Unsloth,
# TRL, PEFT, bitsandbytes, transformers, datasets. Run it yourself; nothing runs it for you.
#
#   powershell -ExecutionPolicy Bypass -File training\setup_env.ps1 [-Python "py -3.11"] [-Cuda cu126]
#
# Before: an up-to-date NVIDIA driver; Visual Studio Build Tools with "Desktop development with
# C++" (Unsloth's Windows notes). Python 3.10-3.12 (3.13 is not supported by Unsloth).
# -Cuda picks the PyTorch wheel (cu126, cu128, ...): check https://pytorch.org/get-started/locally/
# for the tags PyTorch currently publishes; a newer driver runs older CUDA wheels.

param(
    [string]$Python = "py -3.11",
    [string]$Cuda = "cu126",
    [string]$Venv = ""   # default: llm-backend\.venv-train (the desktop app passes one in its data folder)
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot          # llm-backend
$venv = if ($Venv) { $Venv } else { Join-Path $root ".venv-train" }
if ($Cuda -notmatch '^cu\d{3}$') { throw "Cuda must look like cu126" }

Write-Host "Training environment: $venv"
if (-not (Test-Path $venv)) {
    if (Test-Path $Python) { & $Python -m venv $venv }       # a full path (may contain spaces)
    else {
        $exe, $rest = $Python -split ' ', 2                  # e.g. "py -3.11"
        if ($rest) { & $exe $rest -m venv $venv } else { & $exe -m venv $venv }
    }
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment with '$Python'" }
}
$py = Join-Path $venv "Scripts\python.exe"

& $py -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
# PyTorch with CUDA first (the default PyPI wheel on Windows is CPU-only)
& $py -m pip install torch --index-url "https://download.pytorch.org/whl/$Cuda"
if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed" }
# Unsloth brings trl, peft, transformers, accelerate, datasets and bitsandbytes
& $py -m pip install unsloth
if ($LASTEXITCODE -ne 0) { throw "Unsloth install failed (see docs/TRAINING_EXPERIMENT.md: Windows problems)" }

Write-Host "Checking the environment..."
Push-Location $root
try { & $py -m training.doctor --out $root } finally { Pop-Location }
$versions = Join-Path $venv "installed-versions.txt"
& $py -m pip freeze | Out-File -Encoding utf8 $versions
Write-Host "Exact versions saved to $versions"
