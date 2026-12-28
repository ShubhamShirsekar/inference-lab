# Source me:  source scripts/env.sh
# LAB always resolves to this repo's inference-lab/ directory so all generated logs/results/reports land here.
# Heavy untracked runtime assets (.venv, llama.cpp, models) default to RUNTIME_DIR ($HOME/inference-lab)
# unless present directly inside $LAB.
export LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RUNTIME_DIR="${RUNTIME_DIR:-$HOME/inference-lab}"
export LLAMA_DIR="${LLAMA_DIR:-$([ -d "$LAB/llama.cpp" ] && echo "$LAB/llama.cpp" || echo "$RUNTIME_DIR/llama.cpp")}"
export MODELS_DIR="${MODELS_DIR:-$([ -d "$LAB/models" ] && echo "$LAB/models" || echo "$RUNTIME_DIR/models")}"
export VENV_DIR="${VENV_DIR:-$([ -d "$LAB/.venv" ] && echo "$LAB/.venv" || echo "$RUNTIME_DIR/.venv")}"
export LOGS_DIR="$LAB/logs"
export RESULTS_DIR="$LAB/results"

pick() { ls "$MODELS_DIR"/flint/*"$1"*.gguf 2>/dev/null | sort | head -n1; }
export MODEL_Q2="$(pick UD-Q2_K_XL)"
export MODEL_IQ3="$(pick UD-IQ3_XXS)"
export MODEL_Q3="$(pick UD-Q3_K_XL)"
export MODEL_Q4="$(pick UD-Q4_K_XL)"
export MODEL="${MODEL:-$MODEL_Q2}"
export PATH="$LLAMA_DIR/build/bin:$PATH"
