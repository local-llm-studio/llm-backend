"""Phase 17 item 134: the CUDA build suits the card, and a PyTorch without its kernels is caught."""

from app.services import setup_tasks
from training import doctor


def test_rtx_50_gets_cu128_and_older_cards_cu126():
    assert setup_tasks.suggest_cuda((12, 0)) == "cu128"
    assert setup_tasks.suggest_cuda((8, 9)) == "cu126"
    assert setup_tasks.suggest_cuda((7, 5)) == "cu126"
    assert setup_tasks.suggest_cuda(None) == "cu126"


def test_the_card_must_be_in_the_pytorch_build():
    old = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
    assert doctor.arch_supported([7, 5], old)
    assert doctor.arch_supported([8, 9], old)  # sm_86 kernels run on 8.9
    assert not doctor.arch_supported([12, 0], old)
    assert doctor.arch_supported([12, 0], [*old, "sm_100", "sm_120"])
    assert doctor.arch_supported([12, 0], None)  # not known: not blocked


LIBRARIES = ("torch", "unsloth", "trl", "peft", "transformers", "datasets", "bitsandbytes")


def test_the_verdict_fails_clearly_for_a_card_the_build_lacks():
    report = {
        "python": {"version": [3, 11, 9]},
        "nvidia_smi": {"capability": [12, 0], "vram_total_bytes": 16 * 2**30},
        "torch_gpu": {"cuda_available": True, "capability": [12, 0], "bf16": True, "arch_list": ["sm_86", "sm_90"]},
        "libraries": dict.fromkeys(LIBRARIES, "x"),
        "disk_free_bytes": 100 * 2**30,
    }
    codes = [i["code"] for i in doctor.verdict(report)]
    assert codes == ["CUDA_ARCH_UNSUPPORTED"]
    report["torch_gpu"]["arch_list"].append("sm_120")
    assert doctor.verdict(report) == []


def test_the_setup_status_says_which_build_suits(client, monkeypatch):
    from app import system

    monkeypatch.setattr(system, "gpu_capability", lambda: (12, 0))
    assert client.get("/api/training/setup").json()["cuda_suggested"] == "cu128"
