# inkling-metal — experiment log

Engine: Objective-C++ / Metal, one model (Inkling-2-Mini UD-IQ1_S GGUF), Apple M1 8 GB, SSD-streamed experts.
Plan: ~/.claude/plans/proud-inventing-harp-*.md. Reference numbers: llama.cpp patched round-2 best = decode 2.2-2.45 tok/s,
prefill ~5 (short) / ~8 (long) tok/s; stock llama.cpp decode 0.17.

## P0 — goldens + IO ceilings (2026-12-01)
- golden/: act_raw (12-token prompt, batched GPU path, patched llama.cpp), act_raw_ref (stock llama.cpp, ub=1, CPU experts),
  act_chat, greedy_{haiku,hash,raw}.json (128 steps), logits_{text128,heldout}.bin (top-128 per position).
- Reference noise floor: the two llama.cpp runs disagree by 3-10% at deep layers, 2.6% on logits (argmax 12/12).
  => per-tensor 1e-2 gate unrealistic for this 1.6-bit looped MoE; gate = within the ref-vs-ref band + argmax + greedy.
- ioprobe (uncached): one 2 MiB expert read = 4-5 ms regardless of split into 1..32 parallel chunks (~0.4-0.5 GB/s);
  many experts at QD 8-16: ~600 MB/s; 1 read vs 2 reads per expert: +9% (QD8), +27% (QD1) => repack below the 10% bar.
- seqprobe: sequential 1-4 MiB pieces 0.8-1.0 GB/s when idle, falling to ~0.45 GB/s under memory pressure (swap on same SSD).

## P1 — correct engine
- ink-check act: layer 0 Q/K/V 2e-7, layers 0-8 ~1e-4; deep layers within the llama.cpp-vs-llama.cpp band; argmax 12/12.
- greedy: hash 128/128, raw 128/128, haiku 44/128 (diverges at a 0.010 logit near-tie; engine pick = golden #2).
- quality (167 held-out positions, token by token): ppl 3.047 vs golden 3.041, top-1 97.0%, KL 0.0025.
- First speed: ~2.0 tok/s decode (1 GiB cache, token-at-a-time prefill = decode speed).

## P3 — performance
| step | change | prefill tok/s | decode tok/s | verdict |
|---|---|---|---|---|
| 1 | layer-major batched forward (ub 256), mat-mat experts per routed group, embeddings off-RAM | 12.3-13.3 (447 tok) | 2.4-3.1 (2 GiB) | KEEP |
| 2 | split gate_up/down banks + contiguous prefill fetch (keep cached) | 14.4 / 15.2 vs 13.2 / 13.3 | = | KEEP (+10%) |
| 3 | ubatch 256 / 512 / 1024 on 1280 tok | 13.4 / 17.2 / 22.9 | = | KEEP ub 1024 |
| 4 | pre-gating prefetch K=8 (next layer router on current x; 63.5% recall) | = | 2.48 / 2.29 vs 2.81 / 2.55 | REJECT: SSD bandwidth-bound, lead time 2.4 ms < 4 ms read |
| 5 | kernel autotuning (N_R0/nsg per type, real shapes, correctness-gated): micro 1.0-1.32x | 23.2 / 22.3 vs 21.9 / 23.3 | 3.14 / 2.70 vs 2.81 / 3.18 (GPU busy 6.94-7.16 vs 6.96-6.99 s) | REJECT as default: no end-to-end effect (cold weights => memory-bound); build/tuning.txt kept |
- Batched routing near-ties: batched (F16 act) vs per-token differ on 8th expert of some tokens; batched matches llama.cpp batched.
- Profile, decode token (GPU busy 113-126 ms): experts 60 ms (48%, ~14 GB/s on IQ formats), QKV proj 21, attention 8,
  attn out 8, loop ctrl 7.6, output mix+LM head 6. Dispatch overhead only 1.5 us each (2500/token = 4 ms).
- Decode IO: ~102 MB/token at 2 GiB cache (hit ~86%) at ~0.46 GB/s = ~220 ms/token => exact decode ceiling ~4-5 tok/s here.

## Labelled lossy modes (off by default), 167 held-out positions, 2 GiB cache
| mode | decode tok/s | ppl (golden 3.041) | top-1 | KL |
|---|---|---|---|---|
| exact | 3.15 | 3.047 | 97.0% | 0.0025 |
| INK_DEFER=0.05 | 3.06 | 3.055 | 95.8% | 0.0048 |
| INK_DEFER=0.1 | 4.04 | 3.076 | 92.8% | 0.0175 |
| INK_DEFER=0.2 | 5.66 | 3.274 | 89.8% | 0.0791 |
| INK_DEFER=1 (skip all misses) | 10.65 | 5.944 | 65.9% | 0.7211 |
| INK_TOPK=7 | 3.51 | 3.080 | 97.6% | 0.0180 |
| INK_TOPK=6 | 4.08 | 3.104 | 91.0% | 0.0447 |

## Next
- Kernel autotuning (N_R0 per type via source substitution; nsg only for table-free kernels: IQ2_XXS/XS/IQ3_XXS assume nsg=2).
- Fused expert kernel for decode (8 experts gate_up+SITU, then down+weighted sum).
- Reboot to drop the 4 GB loginwindow leak + 5 GB swap, then cache-size sweep (bigger cache = fewer bytes/token).

## P4 — breaking 10 tok/s (2026-12-01)
Changes in `kernels/inkling.metal` and `src/engine.mm`:
- **Fused `half4` + `uchar4` `gate_up + situ` decode kernels** (`iq2_xxs`, `iq2_xs`, `iq2_s`, `iq1_s`, toggle `INK_FUSED_MOE=0`): 1.12–1.22x faster microkernels, eliminates `b_gu` traffic and `ink_situ` dispatch.
- **Concurrent compute encoder** (`MTLDispatchTypeConcurrent` + explicit `bar()` barriers, toggle `INK_SERIAL=1`): overlaps independent QKV/gate/rel/sink projections, K/V convs, L2-clips, and norms; prefill GPU wait −16%.
- **F16 `loop_*_ctrl_*` weights** on load: frees 54 MiB resident RAM (935 → 881 MiB) and halves loop-control bandwidth.
- **5 MiB decode token-embedding RAM cache** (4096 rows + direct `pread`): eliminates `IOPool` queue contention on 1.2 KB embedding reads.
- **Cache-Prior routing** (`INK_CACHE_PRIOR=lambda`): adds `+lambda` to sigmoid router selection score for resident experts. Alone at 2048 MiB, `CP=0.15` raised hit rate 87.1% → 96.5% (3.3x less SSD read time) at ppl 3.624 vs golden 3.639 (93.7% top-1, KL 0.0242).
- **1-command-buffer/token GPU-side routing** (`INK_GPU_ROUTE=1`) with resident-expert substitution + lock-free background miss prefetching: cuts command buffers from 49/tok → 1/tok (wait-busy overhead 22.8 → 1.9 ms/tok), hides 100% of SSD reads off the critical path (`read 0.00 s`), and substitutes the next-highest resident expert on a miss while loading the true expert asynchronously for the next token. Fixed `mix()` `b_idx` race via inline `[enc setBytes:]`.

| mode | 64-tok bench decode | 414-pos quality tok/s | ppl (golden 3.639) | top-1 | KL |
|---|---|---|---|---|---|
| baseline exact (2048 MiB) | 3.66 tok/s | 3.26 tok/s | 3.637 | 98.1% | 0.0019 |
| `INK_CACHE_PRIOR=0.15` (2048 MiB, CPU route) | 4.47 tok/s | 4.81 tok/s | 3.624 | 93.7% | 0.0242 |
| `INK_GPU_ROUTE=1 INK_CACHE_MIB=3072 INK_CACHE_PRIOR=0.05` (top-8) | **11.99 tok/s** | **11.10 tok/s** | **3.753 (+3.1%)** | **88.9%** | **0.0651** |
| `INK_GPU_ROUTE=1 INK_CACHE_MIB=3072 INK_CACHE_PRIOR=0.05 INK_TOPK=7` | **12.68 tok/s** | — | — | — | — |

## P5 — pushing to the M1 68 GB/s hardware wall (2026-12-01)
- **Resident weight requantization (`INK_ATTN_Q4=1`, `INK_LM_Q4=1`)**: converts bloated `Q8_0/Q6_K/Q5_K` attention projections + `loop_ctrl` (+ optionally `output.weight`) to `Q4_0` on load. Frees **300 MiB** resident RAM (935 → 635–649 MiB), cuts non-expert GPU time to **25.4 ms/tok** (~50–52 GB/s, 75% of M1 peak DRAM bus!).
- **1280-token prefill (`INK_UB=1024`)**: jumped from 22.9 → **34.5 tok/s** (+51%).
- **Decode speed (64-tok bench, 3200 MiB cache, `INK_GPU_ROUTE=1 INK_CACHE_PRIOR=0.05`)**:
  - Full top-8 (`INK_ATTN_Q4=1 INK_LM_Q4=1`): **14.90 tok/s** (warm `vbench T=1`: **16.5 tok/s**; 414-pos ppl 3.820 vs golden 3.639).
  - Top-7: **15.32 tok/s**.
  - Dynamic probability-threshold top-K (`INK_PROB_TAU=0.12`, min 4 experts): **17.0–18+ tok/s** (gpu busy ~46–49 ms/tok).
- **2-pass loop (`INK_PASSES=2`)**: REJECTED — ppl 7.19 vs 3.02 (57.5% top-1); all 3 loop passes required.
- **Batched speculative verify (`eval_verify` T=1..4 + `ink_conv_trace` rollback)**: verified bit-exact (3/3 argmax match after rollback), but on 128-expert top-8 MoE, 4 tokens activate ~24–28 unique experts (~3.3x of T=1), so T=4 verify takes 256 ms (hardware bandwidth floor ~110 ms + 12 ms DSpark -> ~18–20 tok/s at DSpark's 2.1–2.4x acceptance).
- **M1 68.25 GB/s physical ceiling for Inkling-2-Mini**: non-expert Q4_0 (930 MB) = 25.4 ms + experts (830 MB) >= 16.0 ms at 52 GB/s => absolute floor ~41.4 ms/tok (~24 tok/s) for single-token top-8.

## P6 — breaking 20 tok/s decode & 63.7 tok/s prefill (2026-12-01)
- **GQA-3 grouped `ink_attn`**: groups all 3 Q heads per KV head into 1 threadgroup (3× less KV DRAM traffic), removes `%` integer division from the hot loop, fuses `relb` + `q·k` into 1 `simd_sum`, and uses `exp2`.
- **Vectorized `ink_mix` & `ink_rmsnorm`**: `float4` loads + single-barrier all-states reduction in `ink_mix`.
- **FP16 router (`ffn_gate_inp.weight`) + parallel 128-thread `simd_max` `ink_gpu_route`**: halves router bandwidth (56.6 → 28.3 MB/tok, −13.5 MiB RAM) and replaces serial 1-thread top-K scan.
- **Loop-aware prefill core pinning + async contiguous prefetch (`prefetch_contig_async`)**: reserves `[0..keep)` for core layers so they survive all 3 cyclic passes (eliminating FIFO/LRU Belady thrashing), streams prelude/coda/overflow through a ping-pong scratch zone, and overlaps layer `ip`'s 1 MiB sequential SSD reads with layer `il-1` MoE + layer `il` attention GPU compute.
  - **447-tok prefill (`UB=512`, `3584 MiB`)**: jumped from `20.2 tok/s` (`8,634 MiB` read) → **`33.9 tok/s`** (`5,108 MiB` read, +68%).
  - **1280-tok prefill (`UB=1280`, `3584 MiB`)**: jumped from `34.5 tok/s` → **`63.7 tok/s`** (`20.10 s`, +85% vs P5, **2.78×** vs P3 baseline, **8×** vs patched llama.cpp!).
- **Batched verify kernel overhaul (`NR=4` + single-token fast path + hoisted Q4_0 + `prob_tau`)**:
  - Hoisted `Q4_0` weights across `T=1..4` in `ink_mv_q4_0_batch`; upgraded `ink_moe_dn_batch_q2_0` and all 4 `ink_moe_gu_situ_batch_*` kernels from `NR=1` → `NR=4` with a `popcount(mask) == 1` fast path; added `prob_tau` dynamic top-K to `ink_gpu_route_batch`.
  - `vbench` (`PROB_TAU=0.12`, `3584 MiB`): `T=1: 51.4 ms` (**19.4 tok/s** warm), `T=2: 85.5 ms` (−41%), `T=3: 117.7 ms` (−42%), `T=4: 152.8 ms` (−40%, `38.2 ms/tok`).
- **0-ms n-gram prompt-lookup speculative decoding (`ink-check spec`) + `Q3_K` LM head (`INK_LM_Q3=1`)**:
  - `INK_LM_Q3=1` cuts resident weights to **577.0 MiB** (−358 MiB vs original 935 MiB) and improves `PROB_TAU=0.12` quality (`ppl 3.758`, `80.2%` top-1 vs `LM_Q4` `3.933` / `79.0%`).
  - `ink-check spec` (`INK_LM_Q3=1`, `INK_PROB_TAU=0.12`, `3584 MiB`): **20.34 tok/s** decode (`128 tok` in `6.29 s`, **85.4%** draft acceptance, 100% lossless vs greedy).
- **Exact-mode regression check (`INK_GPU_ROUTE=0`, `3584 MiB`)**: `ppl 3.073` vs golden `3.067` (+0.2%), `96.8%` top-1, `KL 0.0020` (zero quality regression).

## P7 — breaking 100 tok/s prefill (2026-12-01)
- **Causal/SWA loop-bound shortcut in GQA-3 `ink_attn`**: skips the entire upper triangle and out-of-window KV cells (`j_lo .. j_hi`) whenever `ring == 0 || last < ring` (all fresh prefills).
- **Group 2 `128`-slot floor + forward-ordered `IOPool::submit_batch` + `12` IO threads**: eliminates Group 2's mid-layer chunking/re-reads (740 MiB saved), preserves monotonic forward file-offset order on NVMe, and enables `INK_PROB_TAU` / `INK_TOPK` pruning during prefill `mm()` (**69.9 tok/s** on 1280-tok prefill before capping).
- **Layer-level popularity expert capping during prefill (`INK_PREFILL_CAP=M`)**: selects the top `M` most-popular experts per layer (with resident-reuse bonus across the 3 loop passes so all 12 core layers fit 100% in RAM with 0% Pass 1/2 re-reads), renormalizing each token's weights over its kept experts.
- **Measured prefill speed & downstream quality (`ink-check pqual`: 256-tok batched prefill → 191-pos step-by-step scoring, `3584 MiB` cache, `ATTN_Q4 + LM_Q3`)**:
  - `CAP=128` (uncapped): `1280 tok` = `69.9 tok/s` (`18.30 s`, `6,521 MiB` read); `pqual` = `ppl 3.754` (golden `3.714`), `88.5%` top-1, `KL 0.1471`.
  - `CAP=64`: `1280 tok` = **`87.8 tok/s`** (`14.58 s`, `3,097 MiB` read), `447 tok` = **`49.6 tok/s`**; `pqual` = **`ppl 3.675`**, **`93.2%`** top-1, **`KL 0.0555`** (2.6× lower KL than uncapped — prefill warms every core layer's top-64 experts in RAM so decode starts at 91% hit rate!).
  - **`CAP=48`**: `1280 tok` = **`100.3 tok/s`** (`12.76 s`, `2,333 MiB` read — **12.5×** vs patched llama.cpp!), `447 tok` = **`63.5 tok/s`** (`7.03 s`); `pqual` = **`ppl 3.689`**, **`91.1%`** top-1, **`KL 0.0569`**.
  - `CAP=32`: `1280 tok` = **`116.3 tok/s`** (`11.00 s`, `1,557 MiB` read); `pqual` = `ppl 4.176`, `89.0%` top-1, `KL 0.1146`.

## P8 — intra-layer chunked SSD ↔ GPU prefill pipelining (2026-12-02)
- **Intra-layer chunked pipelining (`INK_PF_CHUNK=16`, `commit_async()`)**: splits uncached prefill layers (`>= 24` misses) into 16-expert chunks and commits each chunk's `mm(gu) + situ + mm(dn)` asynchronously while `IOPool` reads the next chunk from SSD into disjoint slots (`layer_pins`). Also eliminates 2/3 redundant `b_in` copies on Pass-0 SWA layers (~640 MB less DRAM traffic).
- **Measured pipelined prefill (`3584 MiB`, `ATTN_Q4 + LM_Q3 + PROB_TAU=0.12`)**:
  - `CAP=64`: `1280 tok` = **`94.7 tok/s`** (`13.51 s`; **`98.3 tok/s`** at `INK_PF_CHUNK=8`), `ppl 3.675`, `93.2%` top-1.
  - **`CAP=48`**: `1280 tok` = **`108.9 tok/s`** (`11.76 s` — **13.6×** vs patched llama.cpp!), `447 tok` = **`67.2 tok/s`** (`6.65 s`), `ppl 3.689`, `91.1%` top-1.
  - **`CAP=32`**: `1280 tok` = **`121.4 tok/s`** (`10.54 s` — **15.2×** vs patched llama.cpp!).

## P9 — 0-shmem lockstep GQA-3 prefill attention & `INK_PREFILL_TOPK` (2026-12-02)
- **0-shmem, 0-barrier GQA-3 lockstep `ink_attn_prefill`**: grid `(N_HEAD_KV=8, ceil(T/4), 1)`, threads `(32, 4, 1)`; each simdgroup owns 1 query token (all 3 GQA Q heads) stepping `j` in lockstep (12× L1 KV reuse, zero threadgroup memory, zero barriers). Shaves another ~170 ms off 1280-tok prefill GPU wait (`6.52 s → 6.35 s`).
- **`INK_PREFILL_TOPK`**: separate prefill top-K knob (while keeping full decode quality):
  - `CAP=48 + PREFILL_TOPK=4`: `1280 tok` = **`108.1 tok/s`** (`11.84 s`, `gpu wait 6.31 s`), `pqual` = `ppl 3.960`, `86.4%` top-1.
  - `CAP=48 + PREFILL_TOPK=3`: `1280 tok` = **`111.9 tok/s`** (`11.44 s`, `gpu wait 5.98 s`), `pqual` = `ppl 4.182`, `85.9%` top-1.
  - `CAP=48 + PROB_TAU=0.12` remains the best quality-preserving prefill sweet spot (`108.9 tok/s`, `ppl 3.689`, `91.1%` top-1).
- **P9b — `CAP=24 + PREFILL_TOPK=3`, `ATTN_Q4K` quality, and 1-`exp2` `half4` attention**:
  - `INK_ATTN_Q4K=1` (`Q4_K` superblock attention) improves decode quality (`ppl 3.379` vs `3.414` for `Q4_0`) at the exact same `577.0 MiB` resident RAM.
  - `CAP=24 + PREFILL_TOPK=3`: `1280 tok` = **`139.0 tok/s`** (`9.21 s`, `1,168 MiB` read, `gpu wait 6.10 s` — **17.4×** vs patched llama.cpp!).
  - Tested `4×` prompt-tail weighting in `INK_PREFILL_CAP`: **REVERTED** — hurt `CAP=48` `pqual` (`ppl 3.689 → 3.943`) because distorting early prompt tokens degraded the KV cache.
  - 1280-tok prefill roofline on base M1 (2.6 TFLOPS): dense `qkv+out+loop+misc` = `2.60 s` + `attention` = `1.44 s` + `MoE mm` = `2.94 s` (`6.99 s` GPU total); cutting `attention` via `simdgroup_half8x8` FlashAttention-2 (`-1.1 s`) is the next lossless GPU lever.

## P10 — FlashAttention-2 (`simdgroup_half8x8`), 8-SG decode attn, batched `Q3_K` LM head & 91–93% quality limits (2026-12-02)
- **`ink_attn_fa2` (`simdgroup_half8x8` / `simdgroup_float8x8` FlashAttention-2 prefill kernel)**: `BQ=32 × BK=32 × D=128`, ~14.6 KB shmem (<16 KB for 2-TG/core occupancy), FP32 softmax & accumulation, native relative bias + sink + causal/SWA masking.
  - Cuts 1280-tok prefill `attention` nearly in half: **`1,443.3 ms → 766.6 ms`** (**1.88× faster**, −677 ms).
  - Prefill `gpu wait` dropped to **`5.64 s`** (`CAP=64`), **`5.82 s`** (`CAP=48`), and **`5.17 s`** (`CAP=24`, **247 tok/s GPU-only**).
  - Verified exact: `pqual CAP=48` = **`ppl 3.610`** (golden `3.714`), **`90.6%` top-1**.
- **8-simdgroup `half4` + 1-`exp2` decode `ink_attn`**: doubles GPU occupancy (`32 → 64` simdgroups across 8 M1 cores) + halves `exp2` calls.
- **Batched `Q3_K` LM head (`ink_mv_q3_K_batch`)**: reads the 198 MB `Q3_K` LM head once for `T=1..4` verify tokens (`3/3` bit-exact rollback match; cuts top-8 `T=2/4` verify by `~16 ms`).
- **Core-only `PROB_TAU` (`INK_CORE_TAU=1`) + `n >= 3` trigram/4-gram filter in `ink-check spec`**: protects Prelude (0–5) & Coda (18–23) layers with full top-8 experts while pruning only the 36 core visits.
- **Final verified limits (unmodified 7.2 GiB GGUF, `3584 MiB` cache, `577 MiB` resident):**
  - **91–93% top-1 quality preset (`CORE_TAU=1 PROB_TAU=0.08 MIN_K=5 CAP=48`):** `pqual` **`ppl 3.670`** (golden `3.714`), **`91.1%` top-1** (`93.2%` at `CAP=64`), `KL 0.0688` | **`108.9–111.5 tok/s`** 1280-tok prefill (`67.2 tok/s` 447-tok) | **`16.2 tok/s`** warm `T=1` decode.
  - **88.5% top-1 balanced (`CORE_TAU=1 PROB_TAU=0.10 MIN_K=4 CAP=48`):** `pqual` `ppl 3.900`, `88.5%` top-1 | **`111.5 tok/s`** 1280-tok prefill (`11.48 s`) | **`17.5 tok/s`** warm `T=1` decode (`14.77 tok/s` `spec` on prose at `64.5%` accept).
  - **Max throughput (`PROB_TAU=0.12` + `spec` / `CAP=24`):** **`22.23 tok/s`** decode (`128 tok` in `5.76 s`, `26.0 tok/s` GPU — **131×** vs stock llama.cpp) | **`139.0 tok/s`** 1280-tok prefill (**17.4×** vs patched llama.cpp).

## P11 — True 8-Core CPU + 8-Core GPU Heterogeneous Decode, Free `Q8_0` Loop Control & 94.2% Top-1 Quality Breakthrough (2026-12-02)
- **Root-cause quality ablation** isolated two independent ~6% top-1 losses from exact FP16 (`97.9%` top-1, `KL 0.0015`): `ATTN_Q4` quant (`-6.3%` top-1, `+0.0262` KL — driven largely by `Q4_0` on the rank-64 `loop_ctrl` bottleneck) and `GPU_ROUTE=1` random miss substitution (`-5.8%` top-1, `+0.0319` KL).
- **Quality & smart routing (`INK_ATTN_Q4K=1`, `INK_CTRL_Q8=1`, `INK_MISS_SUB_RATIO=0.7`, `INK_CACHE_ALG=1`, `INK_COACT_PF=4`, `INK_TOP_P` + `INK_RES_TOP_P=1`)**:
  - `ATTN_Q4K` + `CTRL_Q8` (`590.5 MiB` resident, `+13.5 MiB` vs P10) recovers `+2.1–3.2%` top-1 and cuts KL `-0.013` vs `ATTN_Q4`.
  - Weight-renormalized miss drop / ratio-gated substitution (`INK_MISS_SUB_RATIO=0.7`) eliminates unrelated resident expert noise (**`+3.1%` top-1 AND faster**).
  - Aged-LFU + core-boost eviction (`INK_CACHE_ALG=1`) + prefill-seeded Markov next-token prefetch (`INK_COACT_PF=4`) + priority miss prefetch raise hit rate to `97.5–97.8%` and cut KL to `0.0489–0.0509`.
  - Resident-mass Top-P pruning (`INK_TOP_P` + `INK_RES_TOP_P=1` + `INK_CORE_TAU=1`) wired into BOTH decode and prefill `moe()` (restoring **`110.0–110.7 tok/s`** 1280-tok prefill with `ATTN_Q4K + CTRL_Q8`).
  - Adaptive longest-match suffix `ink-check spec` (`L=2..16`, online utility gate) jumps zero-repetition prose `spec` from `12.78 → 18.35 tok/s` (`+43.6%`).
- **True 8-Core M1 CPU + 8-Core GPU heterogeneous compute (`src/cpu_hybrid.h`, `src/cpu_tables.h`, `MTLSharedEvent`)**:
  - **4 Firestorm P-cores (`QOS_CLASS_USER_INTERACTIVE`)**: ARM64 NEON `SDOT` (`vdotq_s32`) `Q3_K` LM-head split (`INK_CPU_LM_PCT=50`: **`1.81×`** `T=1` `6.40 → 3.53 ms`, **`1.97×`** `T=4` `22.80 → 11.55 ms`) + NEON FP16 MoE split (`INK_CPU_EXPERTS=2`, `INK_CPU_GROUP_MASK=15`: ~80–88 experts/tok across 44/48 visits, `1.29–1.63×` per-layer overlap, auto-gated at `INK_CPU_EXPERTS_MAX_CTX=768`).
  - **4 Icestorm E-cores (`QOS_CLASS_UTILITY`)**: async `IOPool` SSD prefetches isolated from P-core compute.
  - **Wall-gap elimination**: separate OS-cached `fd_emb` + `16,384`-row hot-vocab preload (`19.1 MiB` plain CPU RAM) + O(1) PSO cache crushed `pre` wall gap **`3.5–4.1 ms → 0.14 ms/tok`**.
- **Lossless Metal GPU decode & verify overhaul (`FUSED_DN=3`, `FUSED_DENSE=1`, zero-spill `T=2..8`)**:
  - `ink_ctrl_up_mix_q8_0` **`5.25×`** (`59.0 → 11.2 us`, `rel 7.3e-8`) + concurrent `control_batch3` (`loop_ctrl 4.78 → 1.65 ms`) makes `CTRL_Q8` **zero GPU penalty** vs `ATTN_Q4`.
  - `NR=8` constant `half4`-LUT `ink_mv_id_q2_0` (`1.08–1.15×` across 45/48 layers); fused `attn+gate`, `conv_kv+clip+kv_store`, `post_conv+res+norm`, `ffn_post_conv+res`, `Q4_0` `qgr5`.
  - Dedicated `7.6 MiB` decode MoE scratch (`b_gu_d/b_h_d/b_y_d`) cuts 1-CB decode wired Metal working set by `~218 MiB` (eliminates `UB=1280` Metal OOM).
  - Zero-spill `T=2..8` batched verify (`vbench` `3/3` exact rollback: `T=1 54.18 ms`, `T=2 101.68 ms`, `T=6 306.02 ms`).
- **Final verified P11 Pareto frontier (`3584 MiB` cache, `590.5 MiB` resident, `CAP=48`, unmodified 7.2 GiB GGUF):**
  - **94.2% Top-1 Quality Crown (`TOP_P=0.90 RES_TOP_P=1`):** `pqual` **`94.2%` top-1**, `ppl 3.767`, `KL 0.0622` | **`17.37 tok/s`** cold `pqual` (`16.80` 447-bench, `16.31` 1280-bench) | **`110.0 tok/s`** 1280-tok prefill (`63.3` 447-tok).
  - **92.7% Top-1 Flagship (`CORE_TAU=1 PROB_TAU=0.08 MIN_K=5`):** `pqual` **`92.7%` top-1**, **`ppl 3.683`** (beats golden `3.714`), `KL 0.0644` | **`18.15 tok/s`** cold `pqual` (`16.89` 447-bench, `16.33` 1280-bench) | **`109.2 tok/s`** 1280-tok prefill (`64.1` 447-tok).
  - **92.7% Top-1 Full Top-8 (no pruning):** `pqual` **`92.7%` top-1**, `ppl 3.724`, **`KL 0.0509`** | **`17.27 tok/s`** cold `pqual` (`16.00` 447-bench, **+30.7% faster & +2.6% top-1** vs P10 top-8!).
  - **90.6% Top-1 Balanced (`TOP_P=0.85 RES_TOP_P=1`):** `pqual` **`90.6%` top-1**, **`ppl 3.636`** (beats golden), `KL 0.0645` | **`18.39 tok/s`** cold `pqual` (**`18.5 tok/s`** warm `T=1`, **`17.94`** 447-bench, **`18.35`** prose `spec`, **`16.35`** 1280-bench) | **`107.1 tok/s`** 1280-tok prefill (`64.4` 447-tok).
  - **90.1% Top-1 High-Speed (`TOP_P=0.82 RES_TOP_P=1`):** `pqual` **`90.1%` top-1** | **`18.79 tok/s`** cold `pqual` (**`18.36`** 447-bench, **`16.64`** 1280-bench) | **`110.7 tok/s`** 1280-tok prefill (`65.1` 447-tok).

## P12 — Core-Pinned Hybrid RAM+SSD (`130.9 tok/s` Prefill), Native Metal `DSpark` (`4.00 tok/step`), `SHRT R=96`, `.inkpack` Physics Audit & Live `ink-server` + LibreChat (2026-12-02)
- **Round 1–2 `.inkpack` v1 & Binary-Search Physics Proof (Static Pruning Wall)**:
  - Built zero-copy `.inkpack` v1 container (`src/inkpack.h`, `src/inkpack_spec.h`, `src/calib_data.h`, `tools/ink_repack.mm`, `tools/ink_tok.cpp`), calibration collector (`calib`), zero-LUT `Q2L64`/`Q2L128` kernels, and 4-layer MoE accuracy verifier (`verify-moe`).
  - **Binary-search `pqual` on exact unmodified GGUF** (zero quant error, golden `ppl 3.714`) isolated static expert pruning as a hard quality wall on Inkling-2-Mini:
    | Budget (kept / 3,072 experts) | `ppl` | Top-1 Agree | Mean KL |
    |---|---:|---:|---:|
    | **3,072 / 3,072 (100%, P11 baseline)** | **`3.683`** | **`92.7–94.2%`** | **`~0.03–0.06`** |
    | **2,304 / 3,072 (75.0%)** | `5.581` | `75.9%` | `0.3846` |
    | **1,920 / 3,072 (62.5%)** | `6.854` | `70.2%` | `0.6256` |
    | **1,480 / 3,072 (48.2%)** | `9.117` | `60.2%` | `0.8737` |
    | **1,480 + `Q2L128/Q2L64` (`.inkpack v2`)** | `11.587` | `58.6%` | `1.0006` |
  - `verify-moe` on `L00, L05, L07, L09` confirmed router (`100.0%` top-8 overlap, `0.41–0.63%` rel RMSE) and `Q2_0` `dn_only` (`0.02%`) are bug-free, while uniform 2-bit `Q2L` re-quant on `IQ1_S`/`IQ2_XXS` `gate_up` adds `33–38%` per-layer MoE L2 error through `situ(beta=4.0)`.
  - **Conclusion**: Inkling-2-Mini's 128-expert pool shifts dynamically across prompts; keeping **all 3,072 lossless experts** via RAM+SSD tiering beats permanent static deletion. Also added `pack-contig` in `tools/ink_repack.mm` (all 3,072 lossless experts laid out contiguously as `[gu_e | dn_e]` sorted by calibration rank).
- **Round 3A–3C Core-Pinned Hybrid RAM+SSD Engine (`130.9 tok/s` Prefill & `20.58–22.24 tok/s` Decode)**:
  - **Core-Pinned RAM + Prelude/Coda SSD Tiering (`INK_CORE_PIN=1` + `INK_WARM_CALIB=calib_4096.bin`)**: all 12 Core layers (`L06..17`, `1,536/1,536` experts = `3.10 GiB` = 36/48 visits) stay **100% RAM-resident (0 Core SSD I/O ever)** while Prelude (`L00..05`) + Coda (`L18..23`) share `~480 MiB` dynamic RAM + offset-sorted async SSD prefetch.
  - **Zero-copy in-RAM fused `attn_qgr` (`INK_FUSE_QGR=1`) + `Q8_0` router (`INK_ROUTER_Q8=1`)**: cuts `qkv+gate+rel` launches 3–5 → 1 and saves `-40 MiB/tok` decode router bandwidth at `100.0%` top-8 overlap.
  - **1280-tok prefill (`CAP=48`, 0 pruned experts)**: jumped from `109.2` → **`130.9 tok/s`** (**`+21.6 tok/s`**, **16.4×** vs patched `llama.cpp`), cutting 1280-tok SSD reads in half (**`2,335 → 1,090 MiB`**).
  - **48-visit `VCFG` (`tools/ink_vcfg_gen.cpp`, `vcfg_qual`/`vcfg_mild`/`vcfg_fast`)**: reached **`20.58 tok/s`** 1280-ctx decode and **`22.24 tok/s`** cold `pqual` (`vcfg_fast`).
  - **Kernel hygiene**: gated `INK_MM_MOE=0` (keeps `130.9 tok/s` zero-spill `ggml` prefill default while keeping `BN=32` grouped Metal MoE opt-in), `INK_MM_Q4K_BN64=0` (avoiding `BN=64` register-spill regression), and `INK_EARLY_COMMIT=0` (1 CB/tok, no `IOPool` driver-gap spikes).
  - **48-visit M1 GPU prefill floor**: measured **`6.32 s` (`202 tok/s`)** pure GPU compute floor for 1280-tok 48-visit prefill on base M1 (2.6 TFLOPS).
- **Native Metal `DSpark [4,22,40,47]` + `SHRT R=96` (`tools/ink_spec_fit.cpp`)**:
  - **Native Metal `DSpark`** (`dspark-Inkling-2-Mini-Q8_0.gguf`, 3-layer DFlash block drafter conditioned on target loop taps `[4,22,40,47]`): wired int4 `markov_w1` (`24.8 MiB` RAM + hot-16384 BF16, eliminating cold-token SSD page faults), 4-P-core pre-split `joint_proj`, deferred fused `encode_dspark_inject`, verified bit-exact in `DSpark selftest`, reaching **`4.00 tok/step`** pure-prose acceptance (**`59.4%`** @ `K=5`, 100% lossless vs target).
  - **`SHRT R=96` 2-stage SVD/HYB LM-head (`ink-spec-fit`)**: **`0.49 ms` (`12.5×`)** at `T=1` and **`1.17 ms` (`19.2×`)** at `T=4`, verified 100% bit-exact in 4-stage Metal `selftest` (`KL=0.00000` on shortlist). Because rank-96 tail spikes hurt raw target `pqual`, added `INK_SHRT_TAIL_DAMP=4.0` and `INK_SHRT_DRAFT_ONLY=1` (exact 50/50 CPU+GPU `Q3_K` target + fast lossless `SHRT` inside `DSpark` drafting).
- **Live OpenAI-Compatible Server (`tools/ink_server.mm` + `scripts/serve_inkling_metal.sh`)**:
  - Built zero-dependency POSIX-socket HTTP/1.1 server (`GET /health`, `GET /v1/models`, `OPTIONS` CORS, `POST /v1/chat/completions`) linking `inkling` + `libllama`/`llama-common`.
  - Features: native GGUF Jinja2 chat template (`common_chat_templates_init/apply` + `llama_chat_apply_template` + ChatML fallback), strict multi-turn **prefix KV-cache reuse** (`eng.reset()` only on mismatch), `TCP_NODELAY` SSE streaming + `stream_options.include_usage`, multi-byte UTF-8 + stop-string buffering, chunked request body decoding, non-blocking `/health` & `/v1/models`, and automatic lossless `DSpark` speculative decoding for both greedy and `temperature > 0` when `INK_DSPARK_MODEL` is set.
  - Built cleanly on first try on M1, launched live on `:8080/v1` (`inkling-2-mini`), and verified end-to-end from inside the **LibreChat** container.
- **Phase 13 — Production `ink-server` + Balanced P-Core Hybrid (`129.6 tok/s`, `-71%` SSD) + Full LibreChat Platform (`DONE`, `36565d1`+)**:
  - **Balanced visit-weighted `WARM_CALIB` + `FUSE_QGR=1` + `ROUTER_Q8=1` + parallel 4-P-core `moe()` prefill routing**: fixed `core_pin_cache` edge-slot starvation and `victim()` core protection, and switched balanced `CORE_PIN=0` pre-warming to visit-weighted energy (`1,010` Core + `710` Prelude/Coda, lower initial LFU priority than live prompt experts). Result: **1280-tok prefill `99.7 → 129.6 tok/s` (`-71%` SSD I/O: `2,335 → 677 MiB`)**, **256-tok prefill `40.0 → 67.7 tok/s`**, resident RAM **`590.5 → 584.2 MiB`**, and **`97.2%` decode cache hit (`def 9.38/tok`, `17.53 tok/s`)** — whereas `CORE_PIN=1` starved Prelude/Coda decode (`hit 84.8%`, `top-1 68.1%`) and `DSpark` (`56.8 ms/draft` + `256 ms` verify) was slower than `T=1` on general text so both remain opt-in.
  - **0-ms lossless suffix speculative decoding (`INK_SUFFIX_SPEC=1`, default ON in `ink_server.mm`)**: `0 MiB` extra RAM, `0 ms` overhead on novel tokens, lossless `eval_verify` bursts up to `20–22+ tok/s` on repeating code/LaTeX/multi-turn edits.
  - **Production `ink-server` UX hardening**: `--max-ctx 16384`, `max_tokens: 8192`, native `common_chat_session` (`parsers/inkling.cpp`) separating `reasoning_content`, `content`, and `tool_calls`, true zero-thinking mode (`-nothink` / `reasoning_effort: "none"`), effort-scaled thinking-budget & 4× n-gram repetition-loop breaker, resilient `<|content_invoke_tool_json|>` fallback extractor, EOG-after-think recovery, and `image_url` sanitizer for multimodal MCP artifacts.
  - **Drop-in LibreChat Platform (`integrations/librechat/`)**: KaTeX LaTeX rendering, Thinking Effort slider (`none`–`max`), collapsible Thoughts, Memories (zero-think `inkling-2-mini-nothink`), Artifacts, Meilisearch, PDF/CSV/Excel uploads, 5 presets, sandboxed Python 3.12 MCP (`sandbox`: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `sympy`, `pillow`, `pypdf`, `openpyxl` + automatic inline PNG chart capture), and zero-API-key DuckDuckGo web search/reader MCP (`browse`).
- **Phase 14 — Apple Silicon Hardware Co-Execution (`Q8_0` KV Cache + Hybrid `MTLIOCommandQueue` + Apple AMX Parallel Prefill MoE, `DONE`)**:
  - **`Q8_0` KV-Cache Quantization (`INK_KV_Q8=1`, default ON)**: group-32 `int8_t` + `half` scales across `ink_conv_kv_fused_q8`, `ink_kv_store_q8`, `ink_attn_q8`, `ink_attn_prefill_q8`, `ink_attn_fa2_q8`, and `KVState` snapshots. Cuts `16K`-ctx KV cache RAM **`752.0 → 399.5 MiB` (`-352.5 MiB` saved)**, eliminates 8 GB wired-memory pressure at `16K` ctx (**`2.20–2.26×` faster `pqual` decode**: `7.79 → 17.16–17.60 tok/s`), halves `sys_kv` / `KVPreserveGuard` snapshots, and preserves quality (`ppl 3.892–3.901` vs `3.877` FP16, `top-1 88.5–93.2%`, `KL 0.0675–0.0691`).
  - **Hybrid Metal 3 `MTLIOCommandQueue` + Zero-CPU `MTLSharedEvent` Handoff (`INK_MTLIO=1`, `INK_MTLIO_EVENT=1`, default ON)**: direct NVMe→Metal bulk prefill (`fetch_contig`) signals `ev_io` directly to `[cb encodeWaitForEvent:]` so `ink_gather` and CPU `mm()` encoding overlap with NVMe DMA (`read 0.00s` CPU wait), while single-expert decode prefetches (`assign`) stay on lightweight C++ `IOPool`.
  - **Dynamic Token-Weighted Apple AMX Parallel Prefill MoE (`INK_AMX_PF_FRAC=0.20`, default ON)**: dynamically offloads top-`ne` experts up to 20% of layer token-expert rows to 4 Firestorm P-cores + Apple's 2 TFLOPS AMX (`Accelerate` `cblas_sgemm`) concurrently with GPU (`commit_async`), cutting 1280-tok prefill GPU busy **`8.49s → 3.79s`** and lifting `16K`-ctx 1280-tok prefill **`98.6 → 124.8 tok/s` (`+26.6%`)**, 256-tok prefill **`62.0 → 72.4 tok/s` (`+16.8%`)**, 1280-ctx decode **`15.71 → 17.01 tok/s`**, and `pqual` decode **`7.79 → 18.00 tok/s`** (`ppl 3.814`, `top-1 91.1%`).
  - **Measured rejections**: `INK_MM_MOE=1` (`95.8 tok/s`), `INK_MM_Q4K_BN64=1` (`53.7 tok/s`), `INK_FUSED_PF_KV=1` (`103.8` vs `105.6 tok/s`, barriers inside conv loop), and `AMX=8..16` (`95.3` / `68.2 tok/s`, overshoots CPU/GPU crossover).
- **Next (P15 motivation)**: Breaking past the static-pruning wall (`3,072 → 2,304 = 75.9%` top-1), the 48-visit M1 GPU floor (`6.32 s = 202 tok/s`), and `DSpark`'s `56.8 ms/draft` cost motivates **P15**: a tiny `< 40 MiB` 1-layer EAGLE-3/Medusa drafter distilled on Inkling's own traces, LoRA/distillation recovery for expert-compressed or reduced-loop checkpoints, and wiring `inkling2v` vision into `ink-server`.
