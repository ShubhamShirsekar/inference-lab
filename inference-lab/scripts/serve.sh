#!/usr/bin/env bash
# usage: scripts/serve.sh configs/tuned.env
# Env overrides: LOAD_MODE=none (enforced unless ALLOW_MMAP=1), CPU_AFFINITY=0-7 (or "none"),
#                LOG_VERBOSITY=4, LOG_FILE=/path/to/serve.log
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
source "${1:?usage: serve.sh <profile.env>}"

LOAD_MODE="${LOAD_MODE:-none}"
if [ "$LOAD_MODE" != "none" ] && [ "${ALLOW_MMAP:-0}" != "1" ]; then
  echo "ERROR: refusing LOAD_MODE=$LOAD_MODE (mmap double-buffers weights in WSL2 RAM)." >&2
  echo "       Keep LOAD_MODE=none, or pass ALLOW_MMAP=1 to override intentionally." >&2
  exit 1
fi

LOG_VERBOSITY="${LOG_VERBOSITY:-4}"
CPU_AFFINITY="${CPU_AFFINITY:-0-7}"
CACHE_RAM="${CACHE_RAM:-512}"
mkdir -p "$LAB/logs"
LOG_FILE="${LOG_FILE:-$LAB/logs/serve_$(date +%Y%m%d-%H%M%S).log}"

args=( -m "$MODEL" --alias "${ALIAS:-flint}" --host 127.0.0.1 --port "${PORT:-8080}"
       --load-mode "$LOAD_MODE" -fit off --cache-ram "$CACHE_RAM" -lv "$LOG_VERBOSITY" --log-file "$LOG_FILE"
       -c "$CTX" --parallel "$PARALLEL" -ngl "$NGL" -t "$THREADS"
       -b "$BATCH" -ub "$UBATCH" -fa "$FA" -ctk "$CTK" -ctv "$CTV" --metrics )
if [ -n "${N_CPU_MOE:-}" ]; then args+=( --n-cpu-moe "$N_CPU_MOE" ); fi
if [ -n "${EXTRA:-}" ]; then
  # shellcheck disable=SC2206
  extra_arr=( $EXTRA )
  args+=( "${extra_arr[@]}" )
fi

prefix=()
if [ -n "$CPU_AFFINITY" ] && [ "$CPU_AFFINITY" != "none" ] && [ "$CPU_AFFINITY" != "off" ]; then
  if command -v taskset >/dev/null 2>&1; then
    prefix=( taskset -c "$CPU_AFFINITY" )
  else
    echo "WARN: taskset not found; launching without CPU affinity pinning" >&2
  fi
fi

echo "$(date -Is) ${prefix[*]} llama-server ${args[*]}" | tee -a "$LAB/logs/serve_cmds.log"
echo "Log file: $LOG_FILE  (inspect with: python bench/telemetry.py \"$LOG_FILE\")"
exec "${prefix[@]}" llama-server "${args[@]}"
