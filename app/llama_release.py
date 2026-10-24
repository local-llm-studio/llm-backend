"""The one llama.cpp release the app uses: the built-in engine for My AI (llama-server) and the
GGUF export step (llama-quantize, and convert_hf_to_gguf.py from the source at the same tag).
Pinned with its SHA-256; no dependencies, so training/setup_llama_cpp.py can import it too."""

ENGINE = {
    "tag": "b11518",
    "url": "https://github.com/ggml-org/llama.cpp/releases/download/b11518/llama-b11518-bin-win-vulkan-x64.zip",
    "sha256": "376ce96c4dc99407b6518757b26c7a734f1482ffc47e5d29a5bfcacb4197d186",
    "bytes": 33_445_979,
    "exe": "llama-server.exe",
}
REPO = "https://github.com/ggml-org/llama.cpp"
