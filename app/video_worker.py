"""Video worker (Phase 14 item 118): runs in its own process with DATA_DIR/video/site first on the
path (PyTorch with CUDA, diffusers), so the app's own Python stays small and its CPU PyTorch (voice)
is not touched. The app starts it with a fixed argument list; the job comes as JSON on stdin.

    python -m app.video_worker check                 -> {"cuda": bool, "gpu": str, "vram_gb": float}
    python -m app.video_worker download              (stdin: {"repo", "revision", "dir", "patterns"})
    python -m app.video_worker generate              (stdin: the job; prints PROGRESS step total)

Only this file imports torch/diffusers; nothing here reads the network except `download`.
"""

import json
import sys


def _out(obj: dict) -> None:
    print(json.dumps(obj), flush=True)


def check() -> None:
    import torch

    ok = torch.cuda.is_available()
    props = torch.cuda.get_device_properties(0) if ok else None
    _out(
        {
            "cuda": ok,
            "gpu": props.name if props else "",
            "vram_gb": round(props.total_memory / 1024**3, 1) if props else 0,
        }
    )


def download(job: dict) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(job["repo"], revision=job["revision"], local_dir=job["dir"], allow_patterns=job["patterns"])
    _out({"done": True})


def generate(job: dict) -> None:
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
    from diffusers.utils import export_to_video, load_image

    if not torch.cuda.is_available():
        _out({"error": "VIDEO_NO_GPU"})
        sys.exit(3)
    model = job["model_dir"]
    # the VAE in float32 and the rest in bfloat16, as the model card suggests
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
    image = load_image(job["image"]) if job.get("image") else None
    cls = WanImageToVideoPipeline if image is not None else WanPipeline
    pipe = cls.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16)
    # a 16 GB card cannot hold everything at once: parts move to the GPU only while they work
    pipe.enable_model_cpu_offload()
    try:
        pipe.vae.enable_tiling()
    except AttributeError:
        pass
    steps = int(job["steps"])

    def on_step(_pipe, i, _t, kwargs):
        print(f"PROGRESS {i + 1} {steps}", flush=True)
        return kwargs

    args = {
        "prompt": job["prompt"],
        "negative_prompt": job.get("negative") or None,
        "height": int(job["height"]),
        "width": int(job["width"]),
        "num_frames": int(job["frames"]),
        "num_inference_steps": steps,
        "guidance_scale": float(job.get("guidance", 5.0)),
        "generator": torch.Generator(device="cpu").manual_seed(int(job["seed"])),
        "callback_on_step_end": on_step,
    }
    if image is not None:
        args["image"] = image
    frames = pipe(**args).frames[0]
    export_to_video(frames, job["out"], fps=int(job.get("fps", 24)))
    _out({"done": True})


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "check":
        check()
    elif command == "download":
        download(json.loads(sys.stdin.read()))
    elif command == "generate":
        generate(json.loads(sys.stdin.read()))
    else:
        _out({"error": "unknown command"})
        sys.exit(2)


if __name__ == "__main__":
    main()
