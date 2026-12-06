#!/usr/bin/env bash
# run_m1_all.sh (Round 2): Single-shot end-to-end M1 build, balanced 4096-tok calibration,
# .inkpack v2 repack (fixed dense/LM quant + balanced calib), VCFG presets, FP32 SHRT,
# v2 BN=64 half8x8 prefill + 8B-coalesced NSG=4 decode, vbench, and RAM-resident DSpark sweep.
set -euo pipefail

export PATH="/opt/homebrew/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LLAMA="${LLAMA_DIR:-$HOME/inference-hillclimb/src/llama.cpp}"
MODELS="$HOME/inference-hillclimb/inkling-2-mini/models"
MODEL="$MODELS/Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf"
DSPARK="$MODELS/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf"
GOLDEN="$ROOT/golden/logits_heldout.bin"
ACT_RAW="$ROOT/golden/act_raw"
PACK="$MODELS/inkling-v2-1480.inkpack"
SHRT_PCA="$MODELS/shrt_pca.bin"
SHRT_WSVD="$MODELS/shrt_wsvd.bin"
WORK="/tmp/inkpack_m1_run"
mkdir -p "$WORK"

# Clean non-heldout balanced prose+code calibration corpus (100% separate from golden/heldout.txt!)
# Skips README.md markdown tables so equal-quota sampling gets rich prose + technical docs + code.
CAL_FILES=(
  "$ROOT/PLAN.md"
  "$HOME/inference-hillclimb/inkling-2-mini/THEORY.md"
  "$LLAMA/README.md"
  "$LLAMA/src/llama-graph.cpp"
  "$ROOT/src/engine.mm"
)
for rf in "$ROOT"/reports/*.md; do
  [ -f "$rf" ] && CAL_FILES+=("$rf")
done

echo "=================================================================="
echo "STAGE 0: Disk Cleanup/Check, Build All 5 Targets, & DSpark Tap Audit"
echo "=================================================================="
# Remove superseded Round-1 pack to keep >= 6 GiB free disk on M1!
rm -f "$MODELS/inkling-v1-1400.inkpack"
df -h "$HOME" /tmp
cmake -B build -DLLAMA_DIR="$LLAMA"
cmake --build build -j4 --target ink-check ink-repack ink-tok ink-spec-fit ink-vcfg-gen

echo "--- inkling model DSpark tap audit ---"
ls "$LLAMA/src/models/"*ink* 2>/dev/null || true
for mf in "$LLAMA/src/models/"*ink*; do
  [ -f "$mf" ] && grep -n -C 4 "extract\|output_layer\|target_layer\|dflash\|cb(" "$mf" | head -n 45 || true
done

echo "=================================================================="
echo "STAGE 1: Balanced 4096-tok Calib, Inspect, & .inkpack v2 Pack (1480 exp)"
echo "=================================================================="
CALIB="$WORK/calib_4096.bin"
if [ "${SKIP_CALIB:-0}" != "1" ] || [ ! -f "$CALIB" ]; then
  ./build/ink-repack calib "$MODEL" "$CALIB" --max-tokens 4096 --ctx 512 --ub 256 "${CAL_FILES[@]}"
fi
./build/ink-repack inspect "$CALIB" --budget-experts 1480 --min-ne 52 --pre-boost 1.25 --coda-boost 1.25

if [ "${SKIP_PACK:-0}" != "1" ] || [ ! -f "$PACK" ]; then
  ./build/ink-repack pack "$MODEL" "$CALIB" "$PACK" \
    --budget-experts 1480 --min-ne 52 --pre-boost 1.25 --coda-boost 1.25 \
    --gu-dtype q2l128 --dn-dtype q2l64 --awq-alpha auto \
    --awq-dense 0 --dense-imatrix 0 --awq-lm 0 --lm-imatrix 0 \
    --attn-dtype q4_k --core-attn-dtype q4_k --router-dtype q8_0 --lm-dtype q3_k --threads 4
fi
ls -lh "$PACK"
df -h "$HOME" /tmp

echo "=================================================================="
echo "STAGE 1B: Fast Activation Gate (ink-check act -> Qcur-0/Kcur-0 < 1.5%)"
echo "=================================================================="
if [ -d "$ACT_RAW" ]; then
  INK_CTX=2048 INK_UB=256 ./build/ink-check act "$PACK" "$ACT_RAW" || true
else
  echo "golden/act_raw not found at $ACT_RAW; skipping act gate."
fi

echo "=================================================================="
echo "STAGE 2: Tokenize, SHRT PCA/WSVD Reuse/Fit, & VCFG Preset Generation"
echo "=================================================================="
./build/ink-tok "$MODEL" "$WORK/bench_1280.bin" 1280 "${CAL_FILES[@]}"
./build/ink-vcfg-gen "$WORK"
ls -lh "$WORK/vcfg_mild.bin" "$WORK/vcfg_fast.bin"

# Reuse shrt_pca.bin from Round 1 $WORK if present, else fit once
if [ ! -f "$SHRT_PCA" ] && [ -f "$WORK/shrt_pca.bin" ]; then
  cp -f "$WORK/shrt_pca.bin" "$SHRT_PCA"
fi
if [ "${SKIP_SHRT_FIT:-0}" != "1" ] && [ ! -f "$SHRT_PCA" ]; then
  ./build/ink-tok "$MODEL" "$WORK/cal_toks_2048.bin" 2048 "${CAL_FILES[@]}"
  INK_CACHE_MIB=3584 INK_UB=256 INK_CTX=2048 INK_CAL_N=2048 \
    ./build/ink-check cal_dump "$MODEL" "$WORK/cal_toks_2048.bin" "$WORK/cal_states.bin"
  ./build/ink-spec-fit "$MODEL" "$WORK/cal_states.bin" "$WORK"
  rm -f "$WORK/cal_states.bin"
  [ -f "$WORK/shrt_pca.bin" ]  && cp -f "$WORK/shrt_pca.bin"  "$SHRT_PCA"
  [ -f "$WORK/shrt_wsvd.bin" ] && cp -f "$WORK/shrt_wsvd.bin" "$SHRT_WSVD"
fi
ls -lh "$SHRT_PCA" "$SHRT_WSVD" 2>/dev/null || true

echo "=================================================================="
echo "STAGE 3A: .inkpack v2 Microkernel Selftest (Q2L v2 + NEON + FP32 SHRT)"
echo "=================================================================="
INK_CTX=2048 INK_UB=1280 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 \
  ./build/ink-check selftest "$PACK" "$GOLDEN"

echo "=================================================================="
echo "STAGE 3B: Golden pqual on .inkpack v2 (vs unmodified logits_heldout.bin)"
echo "=================================================================="
echo "--- (1) .inkpack v2 full Q3_K LM-head (SHRT off) ---"
INK_CTX=2048 INK_UB=256 INK_SHRT=0 \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

echo "--- (2) .inkpack v2 + SHRT PCA K=1024 ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

echo "--- (3) .inkpack v2 + SHRT PCA K=512 ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=512 \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

if [ -f "$SHRT_WSVD" ]; then
  echo "--- (4) .inkpack v2 + SHRT WSVD K=2048 (FP32 overflow fix check) ---"
  INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT_WSVD" INK_SHRT_K=2048 \
    ./build/ink-check pqual "$PACK" "$GOLDEN"
fi

echo "--- (5) .inkpack v2 + SHRT PCA K=1024 + CPU_EXPERTS=2 (4-P-core hybrid) ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 INK_CPU_EXPERTS=2 \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

echo "--- (6) .inkpack v2 + SHRT PCA K=1024 + vcfg_mild.bin ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 INK_VCFG_PATH="$WORK/vcfg_mild.bin" \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

echo "--- (7) .inkpack v2 + SHRT PCA K=1024 + vcfg_fast.bin ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 INK_VCFG_PATH="$WORK/vcfg_fast.bin" \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

echo "=================================================================="
echo "STAGE 3C: 1280-tok Prefill & 447-tok Decode Bench (+ INK_PROF=1)"
echo "=================================================================="
echo "--- (1) UB=1280 full k=8, SHRT PCA K=1024, CPU_EXPERTS=0 (GPU-only enc-split check) ---"
INK_CTX=2048 INK_UB=1280 INK_DECODE=447 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 INK_CPU_EXPERTS=0 \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "--- (2) UB=512 full k=8, SHRT PCA K=1024, CPU_EXPERTS=2 (4-P-core hybrid) ---"
INK_CTX=2048 INK_UB=512 INK_DECODE=447 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 INK_CPU_EXPERTS=2 \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "--- (3) UB=512 + vcfg_mild.bin, SHRT PCA K=1024, CPU_EXPERTS=2 ---"
INK_CTX=2048 INK_UB=512 INK_DECODE=447 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 INK_CPU_EXPERTS=2 \
  INK_VCFG_PATH="$WORK/vcfg_mild.bin" \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "--- (4) UB=512 + vcfg_fast.bin, SHRT PCA K=512, CPU_EXPERTS=2 ---"
INK_CTX=2048 INK_UB=512 INK_DECODE=447 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=512 INK_CPU_EXPERTS=2 \
  INK_VCFG_PATH="$WORK/vcfg_fast.bin" \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "--- (5) UB=512 + vcfg_fast.bin, SHRT PCA K=512, CPU_EXPERTS=0 ---"
INK_CTX=2048 INK_UB=512 INK_DECODE=447 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=512 INK_CPU_EXPERTS=0 \
  INK_VCFG_PATH="$WORK/vcfg_fast.bin" \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "--- (6) INK_PROF=1 breakdown: UB=512 full k=8 (1280-tok prefill + 32-tok decode) ---"
INK_PROF=1 INK_CTX=2048 INK_UB=512 INK_DECODE=32 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "--- (7) INK_PROF=1 breakdown: UB=512 + vcfg_fast.bin (1280-tok prefill + 32-tok decode) ---"
INK_PROF=1 INK_CTX=2048 INK_UB=512 INK_DECODE=32 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=512 \
  INK_VCFG_PATH="$WORK/vcfg_fast.bin" \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "=================================================================="
echo "STAGE 3D: Batched Verify Scaling (vbench T=1..8) on .inkpack v2 + SHRT"
echo "=================================================================="
echo "--- (1) vbench default k=8 ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 \
  ./build/ink-check vbench "$PACK" "$GOLDEN"

echo "--- (2) vbench + vcfg_mild.bin ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=1024 INK_VCFG_PATH="$WORK/vcfg_mild.bin" \
  ./build/ink-check vbench "$PACK" "$GOLDEN"

echo "=================================================================="
echo "STAGE 3E: RAM-Resident DSpark + Suffix Speculative Decode (K=3)"
echo "=================================================================="
if [ -f "$DSPARK" ]; then
  echo "--- (1) 100%-lossless proof (32 tok, INK_SPEC_VERIFY=1, K=3) ---"
  INK_CTX=2048 INK_UB=256 INK_DECODE=32 INK_DRAFT_K=3 INK_SPEC_VERIFY=1 \
    INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=512 INK_DSPARK_MODEL="$DSPARK" \
    ./build/ink-check spec "$PACK" "$GOLDEN"

  echo "--- (2) Combined Suffix + DSpark throughput (256 tok, K=3, vcfg_mild) ---"
  INK_CTX=2048 INK_UB=256 INK_DECODE=256 INK_DRAFT_K=3 \
    INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=512 INK_VCFG_PATH="$WORK/vcfg_mild.bin" INK_DSPARK_MODEL="$DSPARK" \
    ./build/ink-check spec "$PACK" "$GOLDEN"

  echo "--- (3) DSpark tap/neox/no-markov sweep (64 tok, K=3, INK_DSPARK_ONLY=1) ---"
  for cfg in \
    "taps=4,22,40,47 neox=1 nomarkov=0" \
    "taps=5,23,41,47 neox=1 nomarkov=0" \
    "taps=5,23,41,48 neox=1 nomarkov=0" \
    "taps=5,23,41,49 neox=1 nomarkov=0" \
    "taps=5,23,41,47 neox=0 nomarkov=0" \
    "taps=4,22,40,47 neox=1 nomarkov=1"
  do
    TAPS=$(echo "$cfg" | awk '{print $1}' | cut -d= -f2)
    NEOX=$(echo "$cfg" | awk '{print $2}' | cut -d= -f2)
    NOMK=$(echo "$cfg" | awk '{print $3}' | cut -d= -f2)
    echo ">>> DSpark sweep: $cfg <<<"
    INK_CTX=2048 INK_UB=256 INK_DECODE=64 INK_DRAFT_K=3 INK_DSPARK_ONLY=1 \
      INK_DSPARK_TAPS="$TAPS" INK_DSPARK_ROPE_NEOX="$NEOX" INK_DSPARK_NO_MARKOV="$NOMK" \
      INK_SHRT_PATH="$SHRT_PCA" INK_SHRT_K=512 INK_DSPARK_MODEL="$DSPARK" \
      ./build/ink-check spec "$PACK" "$GOLDEN"
  done
else
  echo "DSpark model not found at $DSPARK; skipping Stage 3E."
fi

echo "=================================================================="
echo "ALL ROUND-2 STAGES COMPLETE! Final disk check:"
echo "=================================================================="
df -h "$HOME" /tmp
