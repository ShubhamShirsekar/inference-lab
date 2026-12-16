#!/usr/bin/env bash
# usage: scripts/serve.sh configs/tuned.env
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
source "${1:?usage: serve.sh <profile.env>}"
mkdir -p "$LAB/logs"
args=( -m "$MODEL" --alias "${ALIAS:-flint}" --host 127.0.0.1 --port "${PORT:-8080}"
       -c "$CTX" --parallel "$PARALLEL" -ngl "$NGL" -t "$THREADS"
       -b "$BATCH" -ub "$UBATCH" -fa "$FA" -ctk "$CTK" -ctv "$CTV" --metrics )
if [ -n "${N_CPU_MOE:-}" ]; then args+=( --n-cpu-moe "$N_CPU_MOE" ); fi
if [ -n "${EXTRA:-}" ]; then args+=( $EXTRA ); fi
echo "$(date -Is) llama-server ${args[*]}" | tee -a "$LAB/logs/serve_cmds.log"
exec llama-server "${args[@]}"
