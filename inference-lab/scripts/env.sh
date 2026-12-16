# Source me:  source scripts/env.sh
export LAB="${LAB:-$HOME/inference-lab}"
pick() { ls "$LAB"/models/flint/*"$1"*.gguf 2>/dev/null | sort | head -n1; }
export MODEL_Q2="$(pick UD-Q2_K_XL)"
export MODEL_IQ3="$(pick UD-IQ3_XXS)"
export MODEL_Q3="$(pick UD-Q3_K_XL)"
export MODEL_Q4="$(pick UD-Q4_K_XL)"
export MODEL="${MODEL:-$MODEL_IQ3}"
export PATH="$LAB/llama.cpp/build/bin:$PATH"
