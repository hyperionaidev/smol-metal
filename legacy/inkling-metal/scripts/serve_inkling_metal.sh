#!/usr/bin/env bash
# serve_inkling_metal.sh: Launch ink-server on the 8 GB Apple M1 with proven high-quality P11+ flags.
# Exposes an OpenAI-compatible API at http://0.0.0.0:8080/v1 (model: inkling-2-mini) for LibreChat.
#
# Optional overrides:
#   HOST=0.0.0.0 PORT=8080 ALIAS=inkling-2-mini MAX_CTX=4096 MODEL=/path/to/model.gguf
#   INK_USE_DSPARK=1       # auto-attach dspark-Inkling-2-Mini-Q8_0.gguf if present
#   INK_REBUILD=1          # force CMake rebuild of ink-server before launching
set -euo pipefail

export PATH="/opt/homebrew/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LLAMA_DIR="${LLAMA_DIR:-$HOME/inference-hillclimb/src/llama.cpp}"
MODELS="${MODELS:-$HOME/inference-hillclimb/inkling-2-mini/models}"
MODEL="${MODEL:-$MODELS/Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf}"
DSPARK_DEFAULT="$MODELS/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
ALIAS="${ALIAS:-inkling-2-mini}"
MAX_CTX="${MAX_CTX:-16384}"

if [ ! -x "$ROOT/build/ink-server" ] || [ "${INK_REBUILD:-0}" = "1" ]; then
  echo "[serve_inkling_metal] building ink-server..."
  cmake -S "$ROOT" -B "$ROOT/build" -DLLAMA_DIR="$LLAMA_DIR"
  cmake --build "$ROOT/build" -j4 --target ink-server
fi

# Proven high-quality P11–P13 hybrid RAM+SSD+CPU+Metal flags for 8 GB Apple M1
# - Zero-copy fused QKV+gate+rel (INK_FUSE_QGR=1) + Q8_0 router (INK_ROUTER_Q8=1, -6.3 MiB RAM, 100% top-8 overlap)
# - Balanced visit-weighted calibration pre-warm (INK_WARM_CALIB) -> 129.6 tok/s 1280-prefill (-71% SSD I/O)
# - 0-ms lossless suffix speculative decoding (INK_SUFFIX_SPEC=1, 0 MiB extra RAM)
export INK_CACHE_MIB="${INK_CACHE_MIB:-3584}"
export INK_ATTN_Q4K="${INK_ATTN_Q4K:-1}"
export INK_CTRL_Q8="${INK_CTRL_Q8:-1}"
export INK_ROUTER_Q8="${INK_ROUTER_Q8:-1}"
export INK_FUSE_QGR="${INK_FUSE_QGR:-1}"
export INK_LM_Q3="${INK_LM_Q3:-1}"
export INK_GPU_ROUTE="${INK_GPU_ROUTE:-1}"
export INK_CACHE_PRIOR="${INK_CACHE_PRIOR:-0.05}"
export INK_CACHE_ALG="${INK_CACHE_ALG:-1}"
export INK_COACT_PF="${INK_COACT_PF:-4}"
export INK_MISS_SUB_RATIO="${INK_MISS_SUB_RATIO:-0.7}"
export INK_CORE_TAU="${INK_CORE_TAU:-1}"
export INK_PROB_TAU="${INK_PROB_TAU:-0.08}"
export INK_MIN_K="${INK_MIN_K:-5}"
export INK_CPU_LM_PCT="${INK_CPU_LM_PCT:-50}"
export INK_CPU_EXPERTS="${INK_CPU_EXPERTS:-2}"
export INK_CPU_GROUP_MASK="${INK_CPU_GROUP_MASK:-15}"
export INK_PREFILL_CAP="${INK_PREFILL_CAP:-48}"
export INK_SUFFIX_SPEC="${INK_SUFFIX_SPEC:-1}"

WARM_CALIB_DEFAULT="$ROOT/work/calib_4096.bin"
if [ -z "${INK_WARM_CALIB:-}" ] && [ -f "$WARM_CALIB_DEFAULT" ]; then
  export INK_WARM_CALIB="$WARM_CALIB_DEFAULT"
fi

if [ "${INK_USE_DSPARK:-0}" = "1" ] && [ -z "${INK_DSPARK_MODEL:-}" ] && [ -f "$DSPARK_DEFAULT" ]; then
  export INK_DSPARK_MODEL="$DSPARK_DEFAULT"
fi

echo "[serve_inkling_metal] launching ink-server on http://${HOST}:${PORT}/v1 (alias=${ALIAS}, max_ctx=${MAX_CTX})"
echo "[serve_inkling_metal] model: ${MODEL}"
if [ -n "${INK_DSPARK_MODEL:-}" ]; then
  echo "[serve_inkling_metal] dspark: ${INK_DSPARK_MODEL}"
fi

exec "$ROOT/build/ink-server" \
  --host "$HOST" \
  --port "$PORT" \
  -m "$MODEL" \
  --alias "$ALIAS" \
  --max-ctx "$MAX_CTX" \
  "$@"
