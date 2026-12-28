#!/usr/bin/env bash
# Run inside WSL2 Ubuntu, from ~/inference-lab-repo/inference-lab (must live on ext4, not /mnt/c).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$LAB"/{logs,results} "$MODELS_DIR"

sudo apt-get update
sudo apt-get install -y build-essential cmake git curl ccache python3-venv python3-pip \
  libcurl4-openssl-dev sysstat

# CUDA *toolkit* only. In WSL2 the GPU driver comes from Windows; never install a Linux NVIDIA driver here.
command -v nvcc >/dev/null || { echo "nvcc missing: install the CUDA toolkit for WSL-Ubuntu from NVIDIA's CUDA downloads page, then re-run."; exit 1; }
nvidia-smi

python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/pip" install -U pip aiohttp numpy matplotlib gguf "huggingface_hub[cli]"

[ -d "$LLAMA_DIR" ] || git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
cd "$LLAMA_DIR"
git pull --ff-only
# RTX 4050 laptop = Ada Lovelace = compute capability 8.9
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ls build/bin | grep -E 'llama-(server|bench|perplexity|cli)' || echo "WARNING: expected binaries not found, check build/bin"
echo "llama.cpp commit: $(git rev-parse HEAD)" | tee "$LAB/logs/llama_cpp_commit.txt"
