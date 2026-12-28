#!/usr/bin/env bash
# Downloads the Flint v1.1 quant ladder (~58 GB; add ~13.6 GB with INCLUDE_Q2=1). Needs the venv from 00_setup.sh.
# Disk is tight on C: (122 GB free)? Download only what you need: QUANTS="UD-IQ3_XXS" bash scripts/01_download.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
source "$VENV_DIR/bin/activate"
mkdir -p "$MODELS_DIR/flint"
QUANTS="${QUANTS:-UD-IQ3_XXS UD-Q3_K_XL UD-Q4_K_XL}"
[ "${INCLUDE_Q2:-0}" = 1 ] && QUANTS="UD-Q2_K_XL $QUANTS"
for q in $QUANTS; do
  hf download unsloth/flint-v1.1-GGUF --include "*${q}*" --local-dir "$MODELS_DIR/flint"
done
ls -lh "$MODELS_DIR"/flint
