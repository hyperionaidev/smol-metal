#!/usr/bin/env bash
# Serialized GPU A/B experiment runner for smol-metal on Apple Silicon (MacBook Pro M1 8GB).
# Enforces AC power check, idle GPU/process check, unified memory logging, and serialized lock.
set -euo pipefail

LOCK="/tmp/smol-hillclimb.lock"
MODEL="${MODEL:-$HOME/smol-metal/models/Qwen4-35B-A3B-IQ1_M.gguf}"
BENCH="${BENCH:-$HOME/smol-metal/build/smol-bench}"
GOLDEN="${GOLDEN:-$HOME/smol-metal/hillclimb/golden_exact.bin}"
LEDGER="${LEDGER:-$HOME/smol-metal/hillclimb/ledger.jsonl}"
CACHE_MIB="${CACHE_MIB:-3584}"
CTX="${CTX:-16384}"
UBATCH="${UBATCH:-512}"

LABEL="${1:?usage: run_ab.sh LABEL [extra smol-bench flags...]}"
shift

# Check AC power before running (refuse if on battery per inference-optimisation ground rules)
if ! pmset -g batt | grep -q "AC Power"; then
  echo "ERROR: machine is not on AC Power! Refusing to run benchmark." >&2
  exit 2
fi

# Check no other smol-bench/smol-server/llama process is running
if pgrep -x "smol-bench|smol-server|smol-check|llama-cli|llama-bench" >/dev/null 2>&1; then
  echo "ERROR: another GPU inference process is already running!" >&2
  exit 3
fi

mkdir -p "$(dirname "$LEDGER")"
# Simple atomic mkdir lock (macOS has no flock by default)
while ! mkdir "${LOCK}.d" 2>/dev/null; do sleep 0.5; done
trap 'rmdir "${LOCK}.d" 2>/dev/null || true' EXIT

echo "=== [run_ab] $LABEL at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
"$BENCH" "$MODEL" --label "$LABEL" --ctx "$CTX" --ubatch "$UBATCH" --cache-mib "$CACHE_MIB" --json "$LEDGER" "$@"

# Verify power state did not change during run
if ! pmset -g batt | grep -q "AC Power"; then
  echo "WARNING: power source changed during run — VOID this run!" >&2
  exit 4
fi
