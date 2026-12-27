#!/usr/bin/env bash
# Run inside WSL2 before benchmarking. Prints PASS/WARN lines; fix every WARN first.
chk() { if eval "$2"; then echo "PASS  $1"; else echo "WARN  $1  -> $3"; fi; }
chk "12 vCPUs visible"            '[ "$(nproc)" -ge 12 ]'                         "set processors=12 in .wslconfig, wsl --shutdown"
chk "WSL RAM >= 10 GiB"           '[ "$(free -g | awk "/Mem:/{print \$2}")" -ge 10 ]' "set memory=11GB in .wslconfig"
chk "lab is on ext4, not /mnt/c"  '[[ "$PWD" != /mnt/* ]]'                         "move the lab to ~/inference-lab-repo/inference-lab"
chk "nvidia-smi sees the GPU"     'nvidia-smi -L >/dev/null 2>&1'                  "update the Windows NVIDIA driver; wsl --update"
chk "GPU idle VRAM < 300 MiB"     '[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d " ")" -lt 300 ]' "close GPU apps (browsers, games)"
chk "nvcc (CUDA toolkit) present" 'command -v nvcc >/dev/null'                      "install the CUDA toolkit for WSL-Ubuntu"
chk "cmake + git present"         'command -v cmake >/dev/null && command -v git >/dev/null' "run scripts/00_setup.sh"
echo; lscpu | grep -E "Model name|Thread\(s\) per core|Core\(s\) per socket|L3 cache"
free -h | head -2
df -h "$HOME" | tail -1
echo "Windows-side reminder: Task Manager should show < ~4 GB used before you start (Docker Desktop and browsers closed)."
