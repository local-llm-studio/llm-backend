"""Check this computer before training: Python, GPU, CUDA PyTorch, bf16, VRAM, disk and the
training libraries. Prints one JSON report; nothing is installed or downloaded.

  python -m training.doctor [--out <folder for checkpoints>]

Every number comes from this machine (PyTorch / nvidia-smi / the disk); nothing is assumed.
"""

import argparse
import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .common import emit, native_bf16

LIBS = (
    "torch",
    "unsloth",
    "trl",
    "peft",
    "transformers",
    "accelerate",
    "datasets",
    "bitsandbytes",
    "xformers",
    "triton",
    "triton-windows",
)
# Python versions Unsloth supports (its README: 3.13 is not supported)
PYTHON_OK = ((3, 10), (3, 11), (3, 12))
MIN_CAPABILITY = (7, 0)  # Unsloth's documented minimum CUDA compute capability


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in LIBS:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def gpu_from_torch() -> dict[str, Any] | None:
    try:
        import torch
    except ImportError:
        return None
    info: dict[str, Any] = {"torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    try:  # the GPU architectures this PyTorch build has kernels for, e.g. ["sm_86", "sm_90"]
        info["arch_list"] = list(torch.cuda.get_arch_list())
    except Exception:  # noqa: BLE001 - a CPU build or an old version: not known
        info["arch_list"] = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        info.update(
            name=torch.cuda.get_device_name(0),
            capability=list(torch.cuda.get_device_capability(0)),
            bf16=native_bf16(torch.cuda.get_device_capability(0)),  # not emulation
            vram_total_bytes=total,
            vram_free_bytes=free,
        )
    return info


def gpu_from_smi() -> dict[str, Any] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = (
            subprocess.run(
                [
                    exe,
                    "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            .stdout.strip()
            .splitlines()[0]
        )
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 5:
        return None
    try:
        cap = [int(x) for x in parts[4].split(".")]
    except ValueError:
        cap = None
    return {
        "name": parts[0],
        "vram_total_bytes": int(float(parts[1])) * 2**20,
        "vram_free_bytes": int(float(parts[2])) * 2**20,
        "driver": parts[3],
        "capability": cap,
    }


def arch_supported(cap: list[int], arch_list: list[str] | None) -> bool:
    """Whether PyTorch has kernels for this card: its own sm_XY, or an older one of the same major
    version (CUDA runs those). Unknown lists count as supported."""
    if not arch_list:
        return True
    major, minor = cap[0], cap[1]
    for arch in arch_list:
        digits = arch.removeprefix("sm_").removeprefix("compute_").rstrip("af")
        if not digits.isdigit() or len(digits) < 2:
            continue
        a_major, a_minor = int(digits[:-1]), int(digits[-1])
        if a_major == major and a_minor <= minor:
            return True
    return False


def verdict(report: dict[str, Any]) -> list[dict[str, str]]:
    """Problems as codes with a level: 'fail' blocks training, 'warn' does not."""
    issues = []
    py = tuple(report["python"]["version"][:2])
    if py not in PYTHON_OK:
        issues.append({"level": "fail", "code": "PYTHON_VERSION"})
    smi, tor = report.get("nvidia_smi"), report.get("torch_gpu")
    if not smi and not (tor and tor.get("cuda_available")):
        issues.append({"level": "fail", "code": "NO_NVIDIA_GPU"})
    cap = (tor or {}).get("capability") or (smi or {}).get("capability")
    if cap and tuple(cap) < MIN_CAPABILITY:
        issues.append({"level": "fail", "code": "GPU_TOO_OLD"})
    elif cap and tor and tor.get("cuda_available") and not arch_supported(cap, tor.get("arch_list")):
        # e.g. an RTX 50 card (sm_120) with a PyTorch built before CUDA 12.8: fails at the first step
        issues.append({"level": "fail", "code": "CUDA_ARCH_UNSUPPORTED"})
    libs = report["libraries"]
    if not libs.get("torch"):
        issues.append({"level": "fail", "code": "TORCH_MISSING"})
    elif tor is not None and not tor.get("cuda_available"):
        issues.append({"level": "fail", "code": "TORCH_CPU_ONLY"})  # e.g. the app's .venv: CPU wheel
    for name in ("unsloth", "trl", "peft", "transformers", "datasets", "bitsandbytes"):
        if not libs.get(name):
            issues.append({"level": "fail", "code": "LIBRARY_MISSING", "library": name})
    if tor and tor.get("cuda_available") and not tor.get("bf16"):
        issues.append({"level": "warn", "code": "NO_BF16"})  # fp16 is used instead
    vram = (tor or smi or {}).get("vram_total_bytes")
    if vram and vram < 6 * 2**30:
        issues.append({"level": "warn", "code": "LOW_VRAM"})  # small models only; measure
    disk = report.get("disk_free_bytes")
    if disk is not None and disk < 20 * 2**30:
        issues.append({"level": "warn", "code": "LOW_DISK"})
    return issues


def collect(out: Path) -> dict[str, Any]:
    probe = out
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    report: dict[str, Any] = {
        "python": {"version": list(sys.version_info[:3]), "executable": sys.executable},
        "platform": platform.platform(),
        "libraries": versions(),
        "torch_gpu": gpu_from_torch(),
        "nvidia_smi": gpu_from_smi(),
        "disk_free_bytes": shutil.disk_usage(probe).free if probe.exists() else None,
    }
    report["issues"] = verdict(report)
    report["ready"] = not any(i["level"] == "fail" for i in report["issues"])
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path.cwd())
    args = ap.parse_args(argv)
    emit("doctor", **collect(args.out))


if __name__ == "__main__":
    main()
