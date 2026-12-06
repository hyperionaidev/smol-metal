#!/usr/bin/env bash
# run_golden.sh - capture llama.cpp reference outputs for the inkling-metal engine (patched fast config)
cd "$(dirname "$0")"
export LLAMA_MOE_STREAM=1 LLAMA_MOE_CACHE_DEDUP=1 LLAMA_NO_GPU_MMAP_BUFFER=1 LLAMA_METAL_MLOCK=1
G=../build/golden
M=$HOME/inference-hillclimb/inkling-2-mini/models/Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf
COMMON=(-m "$M" -c 2048 -np 1 -cmoe --moe-cache-mib 2048 -fa on -b 512 -ub 32 --no-op-offload)
set -x
mkdir -p act_raw act_chat
GOLDEN_MODE=act    GOLDEN_OUT=act_raw  $G "${COMMON[@]}" -p "The capital of France is Paris. The capital of Germany is" > act_raw.log 2>&1
GOLDEN_MODE=act    GOLDEN_OUT=act_chat GOLDEN_CHAT=1 $G "${COMMON[@]}" -p "What is 17 times 23?" > act_chat.log 2>&1
GOLDEN_MODE=greedy GOLDEN_OUT=greedy_haiku.json GOLDEN_CHAT=1 GOLDEN_N=128 $G "${COMMON[@]}" -p "Write a haiku about the sea." > greedy_haiku.log 2>&1
GOLDEN_MODE=greedy GOLDEN_OUT=greedy_hash.json  GOLDEN_CHAT=1 GOLDEN_N=128 $G "${COMMON[@]}" -p "Explain what a hash table is in two sentences." > greedy_hash.log 2>&1
GOLDEN_MODE=greedy GOLDEN_OUT=greedy_raw.json   GOLDEN_N=128 $G "${COMMON[@]}" -p "Once upon a time, in a small village by the sea," > greedy_raw.log 2>&1
GOLDEN_MODE=logits GOLDEN_OUT=logits_text128.bin $G "${COMMON[@]}" -f text128.txt > logits_text128.log 2>&1
GOLDEN_MODE=logits GOLDEN_OUT=logits_heldout.bin $G "${COMMON[@]}" -f heldout.txt > logits_heldout.log 2>&1
echo GOLDEN_DONE
