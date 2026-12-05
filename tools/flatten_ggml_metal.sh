#!/usr/bin/env bash
# flatten_ggml_metal.sh LLAMA_DIR OUT - one Metal source with ggml's mat-vec kernels, flattened like
# ggml-metal/CMakeLists.txt does for GGML_METAL_EMBED_LIBRARY (MIT, llama.cpp). Used by the inkling-metal engine.
set -euo pipefail
L=$1/ggml/src; K=$L/ggml-metal/kernels; OUT=$2
cat "$K/common.h" "$K/dequantize.h" "$K/mul_mv.metal" "$K/mul_mm.metal" \
  | sed -e '/#include "common.h"/d' -e '/#include "dequantize.h"/d' -e '/#pragma once/d' \
  | sed -e "/__embed_ggml-common.h__/r $L/ggml-common.h" -e '/__embed_ggml-common.h__/d' \
  | sed -e "/#include \"ggml-metal-impl.h\"/r $L/ggml-metal/ggml-metal-impl.h" -e '/#include "ggml-metal-impl.h"/d' \
  | sed -e '/#pragma once/d' > "$OUT"
