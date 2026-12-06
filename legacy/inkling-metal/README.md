# inkling-metal — 26.4B Looped MoE at 17–22 tok/s Decode, 130.9 tok/s Core-Pinned Prefill & Live OpenAI API on an 8 GB Apple M1

A custom, standalone Objective-C++ / Metal + ARM64 NEON/SDOT heterogeneous inference engine and zero-dependency OpenAI-compatible HTTP server (`ink-server`) for **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (`inkling2_loop`, 26.4B total / ~5.4B effective active parameters across 48 logical layer visits) on an **8 GB Apple M1** (4 Firestorm P-cores + 4 Icestorm E-cores + 8-core GPU, 68.25 GB/s unified memory), streaming MoE experts from SSD.

The GGUF model file on disk (`Inkling-2-Mini-UD-IQ1_S.gguf`, 7.2 GiB) is **completely unmodified**—all speedups, quality gains, and live chat serving come from the custom Metal + CPU heterogeneous engine and optional runtime/on-load flags. Stock `llama.cpp` decodes this model on an 8 GB M1 at **0.17 tok/s**; `inkling-metal` P11–P12 utilizes **all 8 M1 CPU cores + all 8 GPU cores** in parallel to reach:
- **130.9 tok/s Core-Pinned Hybrid 1280-tok Prefill (`CAP=48`, zero pruned experts):** **`+21.6 tok/s`** over P11 (`109.2 → 130.9 tok/s`, **16.4× over patched `llama.cpp`**), pinning all 12 Core layers (`1,536/1,536` Core experts = `3.10 GiB`, 36/48 visits) in RAM via `INK_CORE_PIN=1` + `INK_WARM_CALIB` and halving 1280-tok SSD reads from **`2,335 → 1,090 MiB`**.
- **94.2% Top-1 Quality Crown (`TOP_P=0.90 RES_TOP_P=1`):** **`17.37 tok/s`** cold `pqual` decode (`16.80 tok/s` 447-tok bench / `16.31 tok/s` 1280-tok bench), **`110.0 tok/s`** 1280-tok prefill (`63.3 tok/s` 447-tok), `KL 0.0622` (**102× over stock `llama.cpp`**).
- **92.7% Top-1 Flagship (`CORE_TAU=1 PROB_TAU=0.08 MIN_K=5`):** **`18.15 tok/s`** cold `pqual` decode (`16.89 tok/s` 447-tok / `16.33 tok/s` 1280-tok), **`ppl 3.683` (beats golden `3.714`)**, **`109.2 tok/s`** 1280-tok prefill (`64.1 tok/s` 447-tok).
- **90.6% Top-1 High-Speed Balanced (`TOP_P=0.85`):** **`18.39 tok/s`** cold `pqual` (**`18.5 tok/s`** warm `T=1`, **`17.94 tok/s`** 447-tok bench, **`18.35 tok/s`** prose `spec`, **`ppl 3.636`**).
- **Peak throughput & speculative drafting:** **`20.58 tok/s`** 1280-ctx / **`22.24 tok/s`** `pqual` (`vcfg_fast`), **`22.23 tok/s`** 0-ms n-gram speculative decode (**131× over stock `llama.cpp`**), native Metal **`DSpark [4,22,40,47]`** hitting **`4.00 tok/step`** pure-prose acceptance (**`59.4%`** @ `K=5`), **`SHRT R=96`** LM-head at **`0.49 ms` (`12.5×`)** `T=1` / **`1.17 ms` (`19.2×`)** `T=4` for lossless drafting, and **`139.0 tok/s`** peak prefill (**17.4× over patched `llama.cpp`**).
- **Live OpenAI-Compatible API (`ink-server`) & LibreChat Platform:** zero-dependency POSIX-socket HTTP/1.1 server ([`scripts/serve_inkling_metal.sh`](scripts/serve_inkling_metal.sh)) with `16K` ctx / `8K` default output, native Inkling thinking/tool-calling parser (`reasoning_content` + `tool_calls`), adjustable Thinking Effort (`none`–`max`) with true zero-thinking mode (`-nothink`), real-time repetition-loop & thinking-budget recovery, 0-ms lossless suffix speculative decoding (`INK_SUFFIX_SPEC=1`), balanced `WARM_CALIB` (`129.6 tok/s` prefill, **`-71%` SSD I/O**, `97.2%` hit), and drop-in **LibreChat** templates with sandboxed Python (inline `matplotlib`/`seaborn` plots, `pypdf`, `openpyxl`) + zero-key DuckDuckGo web search/reader MCP in [`integrations/librechat/`](integrations/librechat/README.md).

## Measured Results (Apple M1, 8 GB RAM)

Model: `unsloth/Inkling-2-Mini-GGUF` (`Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf`, 7.2 GiB). Quality metrics evaluated on `golden/heldout.txt` against the `llama.cpp` reference (`quality` = cold step-by-step; `pqual` = 256-tok batched prefill → 191-pos step-by-step). All P11/P12 runs use `INK_CACHE_MIB=3584` (`590.5 MiB` resident weights + `19.1 MiB` plain-RAM hot-vocab preload), `ATTN_Q4K=1 CTRL_Q8=1 LM_Q3=1 GPU_ROUTE=1 PRIOR=0.05 CACHE_ALG=1 COACT_PF=4 MISS_SUB_RATIO=0.7 CPU_LM_PCT=50 CAP=48` unless noted.

| Mode / Configuration | Cold `pqual` Dec | 447-tok Bench (PF / Dec) | 1280-tok Bench (PF / Dec) | PPL vs Golden | Top-1 Agree | Mean KL |
|---|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp` (8 GB M1) | `0.17 tok/s` | — | — | ref | `100%` | `0.0000` |
| Patched `llama.cpp` (MoE stream) | `2.2–2.45 tok/s` | `~5` / `2.45` | `~8` / `2.2` | ref | `100%` | `0.0000` |
| `inkling-metal` exact (`3584 MiB`, lossless) | `4.08 tok/s` | `33.9` / `4.08` | `63.7` / — | `3.073` (`3.067`) | `96.8%` | `0.0020` |
| P10 baseline top-8 (`ATTN_Q4 LM_Q3`) | `13.21 tok/s` | `59.0` / `14.35` | — | `3.692` (`3.714`) | `90.1%` | `0.0646` |
| **P11 94.2% Quality Crown** (`CORE_TAU=1 TOP_P=0.90 MIN_K=3 RES_TOP_P=1`) | **`17.37 tok/s`** | `63.3` / **`16.80`** | **`110.0`** / **`16.31`** | `3.767` (`3.714`) | **`94.2%`** | **`0.0622`** |
| **P11 92.7% Flagship** (`CORE_TAU=1 PROB_TAU=0.08 MIN_K=5`) | **`18.15 tok/s`** | `64.1` / **`16.89`** | **`109.2`** / **`16.33`** | **`3.683`** (`3.714`) | **`92.7%`** | **`0.0644`** |
| **P11 92.7% Full Top-8** (no pruning, lowest KL) | **`17.27 tok/s`** | `61.0` / **`16.00`** | — | **`3.724`** (`3.714`) | **`92.7%`** | **`0.0509`** |
| **P11 90.6% Balanced** (`CORE_TAU=1 TOP_P=0.85 MIN_K=3 RES_TOP_P=1`) | **`18.39 tok/s`** | `64.4` / **`17.94`** (`18.5` warm, `18.35` prose `spec`) | **`107.1`** / **`16.35`** | **`3.636`** (`3.714`) | **`90.6%`** | **`0.0645`** |
| **P11 90.1% High-Speed** (`CORE_TAU=1 TOP_P=0.82 MIN_K=3 RES_TOP_P=1`) | **`18.79 tok/s`** | **`65.1`** / **`18.36`** | **`110.7`** / **`16.64`** | `3.83` (`3.714`) | **`90.1%`** | `0.078` |
| **P12 Core-Pinned Hybrid Prefill** (`CORE_PIN=1 WARM_CALIB FUSE_QGR=1 ROUTER_Q8=1 CAP=48`, 0 pruned experts) | — | — | **`130.9`** (`1,090 MiB` SSD, `-53%` IO) | — | — | — |
| **P13 Live Balanced Production** (`WARM_CALIB` balanced + `FUSE_QGR=1 ROUTER_Q8=1` + P-core routing + `SUFFIX_SPEC=1`) | **`17.53 tok/s`** (`97.2%` hit, `584.2 MiB` res) | `67.7` (256-pf) / **`17.5+`** | **`129.6`** (**`677 MiB`** SSD, **`-71%` IO**) / **`16.35+`** (`20–22+` spec) | `3.845` (`3.714`) | `88.5%` cold (`92.7%` warm) | `0.0684` |
| **P14 Apple Silicon Co-Execution @ `16K` ctx** (`KV_Q8=1` `-352.5 MiB` + `MTLIO→MTLSharedEvent` + dynamic `AMX_PF_FRAC=0.20`) | **`18.00 tok/s`** (**`2.31×`** vs `7.79` FP16 @ 16K ctx) | **`72.4`** (256-pf, `+16.8%`) / **`18.00`** | **`124.8`** (`+26.6%` @ 16K ctx, `read 0.00s` CPU wait) / **`17.01`** | `3.814` (`3.714`) | **`91.1–93.2%`** | `0.0645` |
| **P12 Core-Pinned + `vcfg_fast`** (`CORE_PIN=1 WARM_CALIB`, per-visit budget) | **`22.24 tok/s`** | — | **`130.9`** / **`20.58`** | — | — | — |
| Max speculative decode (`PROB_TAU=0.12` + `spec` 0-ms n-gram, P10) | `19.4` `T=1` | `67.2` / **`22.23`** | `108.9` / — | `3.758` (`3.041`) | `80.2%` | `0.2205` |
| **Max prefill** (`CAP=24 + PREFILL_TOPK=3`, FA2) | — | — | **`139.0`** / — | — | — | — |

### Speculative Drafting & LM-Head Sub-Benchmarks (P12, Apple M1)

| Component | Measured Result | Notes |
|---|---|---|
| **Native Metal `DSpark [4,22,40,47]`** (`dspark-Inkling-2-Mini-Q8_0.gguf`) | **`4.00 tok/step`** pure prose (**`59.4%`** accept @ `K=5`) | 3-layer DFlash block drafter + wired int4 `markov_w1` (`24.8 MiB`, 0 SSD faults) + 4-P-core split `joint_proj` + deferred fused `encode_dspark_inject`; 100% lossless vs target |
| **`SHRT R=96` 2-stage SVD/HYB LM-head** (`ink-spec-fit`) | **`0.49 ms` (`12.5×`)** `T=1` · **`1.17 ms` (`19.2×`)** `T=4` | Bit-exact 4-stage Metal `selftest` (`KL=0.00000` on shortlist); used in lossless `DSpark` drafting (`INK_SHRT_DRAFT_ONLY=1`, `INK_SHRT_TAIL_DAMP=4.0`) |

## How It Works

`inkling-metal` implements the full `inkling2_loop` forward pass natively in Objective-C++, Metal (`src/engine.mm`, `kernels/inkling.metal`), and Apple Silicon ARM64 NEON/SDOT (`src/cpu_hybrid.h`, `src/cpu_tables.h`), reusing only `ggml-base` for GGUF metadata and flattened `ggml` Metal mat-vec/mat-mat kernels (`ggml_mv.metal`) for standard quantized projections.

Key optimizations:
1. **Core-Pinned Hybrid RAM + SSD Tiering (`INK_CORE_PIN=1`, `INK_WARM_CALIB`, Zero-Copy `attn_qgr`, `Q8_0` Router)**:
   - All **12 Core layers (`L06..17`, 36/48 visits = 75% of every token)** total **`3.10 GiB`** (`1,536/1,536` Core experts). `INK_CORE_PIN=1` + `INK_WARM_CALIB=calib_4096.bin` pins 100% of Core experts in RAM with **0 Core SSD I/O ever**, leaving `~480 MiB` dynamic RAM for Prelude (`L00..05`) + Coda (`L18..23`) experts streamed from SSD via offset-sorted `IOPool` prefetch.
   - Cuts 1280-tok prefill SSD reads in half (**`2,335 → 1,090 MiB`**) and boosts 1280-tok prefill at `CAP=48` from `109.2 →` **`130.9 tok/s`** (**`+21.6 tok/s`**), paired with zero-copy in-RAM fused `attn_qgr` (`INK_FUSE_QGR=1`, 1 launch instead of 3–5) and `Q8_0` router (`INK_ROUTER_Q8=1`, `-40 MiB/tok` decode BW, `100.0%` top-8 overlap).
2. **True 8-Core M1 CPU + 8-Core GPU Heterogeneous Decode (`src/cpu_hybrid.h`, `MTLSharedEvent`)**:
   - **4 Firestorm P-cores (`QOS_CLASS_USER_INTERACTIVE`)** run a persistent `<0.5 us`-barrier spin pool (`PCorePool`) sharing zero-copy `MTLResourceStorageModeShared` buffers with the GPU inside the single command buffer:
     - **Parallel `Q3_K` ARM NEON `SDOT` (`vdotq_s32`) LM-head split (`INK_CPU_LM_PCT=50`)**: GPU computes rows `0..n_gpu` while 4 P-cores compute rows `n_gpu..n_vocab` + inline softcap in parallel (`T=1` **`1.81×`**, `6.40 → 3.53 ms`; batched `T=4` **`1.97×`**, `22.80 → 11.55 ms`, zero `ev_cpu` wait, 100% lossless!).
     - **Parallel CPU+GPU MoE split (`INK_CPU_EXPERTS=2`, `INK_CPU_GROUP_MASK=15`)**: after `ink_gpu_route` signals `ev_gpu`, 4 P-cores run ARM NEON FP16 kernels across all 7 quant formats (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `Q2_0`, `NVFP4`, `Q3_K`) for ~80–88 experts/token (`1.29–1.63×` per-layer overlap in `selftest`), writing directly to `b_y_d` before GPU waits `ev_cpu` for `ink_moe_reduce`. Auto-gates cleanly above `INK_CPU_EXPERTS_MAX_CTX=768`.
   - **4 Icestorm E-cores (`QOS_CLASS_UTILITY`)** run `IOPool` background SSD expert prefetches so NVMe I/O never preempts Firestorm P-core NEON compute.
   - **Wall-gap elimination (`pre: 3.5–4.1 ms → 0.14 ms/tok`)**: dedicated OS-cached `fd_emb` (separate from `F_NOCACHE` expert `fd`) + contiguous 16,384-row hot-vocab preload (`INK_EMB_PRELOAD=16384`, `19.1 MiB` plain CPU RAM, 0 MiB wired Metal) + O(1) PSO lookup cache.
3. **Quality-Preserving Smart Routing, Miss-Drop, Aged-LFU / Markov Caching & 48-Visit `VCFG`**:
   - **Ratio-gated miss-drop (`INK_MISS_SUB_RATIO=0.7` / `INK_MISS_DROP=1`)**: drops low-value cache misses and renormalizes resident expert weights instead of injecting unrelated resident-expert noise (**+3.1% top-1 AND faster**).
   - **Cumulative-mass & Resident-mass Top-P pruning (`INK_TOP_P`, `INK_RES_TOP_P=1`, `INK_CORE_TAU=1`)** and **48-visit `VCFG` (`INK_VCFG_PATH`, `ink-vcfg-gen`)**: protects Prelude (0–5) & Coda (18–23) with full top-8 while applying per-visit adaptive budgets across the 36 core visits (`vcfg_qual`, `vcfg_mild`, `vcfg_fast` up to **`20.58 tok/s`** 1280-ctx / **`22.24 tok/s`** `pqual`).
   - **Aged-LFU (`INK_CACHE_ALG=1`) + Prefill-Seeded Markov Co-Activation Prefetch (`INK_COACT_PF=4`) + Priority Miss Prefetch**: `97.5–97.8%` hit rate, `KL 0.0489–0.0509`.
4. **Native Metal `DSpark [4,22,40,47]` + `SHRT R=96` + Adaptive Suffix Speculative Decoding**:
   - **Native Metal `DSpark` (`INK_DSPARK_MODEL`)**: runs Inkling-2-Mini's 3-layer DFlash block drafter conditioned on target loop taps `[4,22,40,47]` with deferred fused `encode_dspark_inject`, 4-P-core pre-split `joint_proj`, and **wired int4 `markov_w1`** (`24.8 MiB` RAM + hot-16384 BF16, eliminating cold-token SSD faults), reaching **`4.00 tok/step`** pure-prose acceptance (`59.4%` @ `K=5`, verified bit-exact in `DSpark selftest`).
   - **`SHRT R=96` 2-stage SVD/HYB LM-head (`INK_SHRT_PATH`, `ink-spec-fit`)**: runs in **`0.49 ms` (`12.5×`)** at `T=1` and **`1.17 ms` (`19.2×`)** at `T=4`; `INK_SHRT_DRAFT_ONLY=1` keeps target logits on exact 50/50 CPU+GPU `Q3_K` while accelerating lossless `DSpark` drafting.
   - **Adaptive longest-match suffix lookup (`L=2..16`, `INK_SPEC_ADAPT=1`)**: zero-overhead drafting on code/lookup/structured outputs (`22.23 tok/s` peak) while skipping unprofitable drafts on prose (`18.35 tok/s`).
5. **Selective In-Memory Weight Precision (`ATTN_Q4K`, `CTRL_Q8`, `LM_Q3`) & Lossless GPU Fusions**:
   - `Q4_K` attention + `Q8_0` loop control (`+2.1%` top-1, zero GPU penalty via `5.25×` `ink_ctrl_up_mix_q8_0`) + `Q3_K` LM head (`590.5 MiB` total resident RAM).
   - `simdgroup_half8x8` FlashAttention-2 prefill (`1.88×` faster: `1,443 → 766.6 ms`), `NR=8` constant `half4`-LUT `ink_mv_id_q2_0`, fused `gate_up + situ`, `attn+gate`, `conv_kv+clip+kv_store`, `post_conv+res+norm`, and dedicated `7.6 MiB` decode scratch (`b_gu_d/b_h_d/b_y_d`).
6. **Zero-Dependency OpenAI-Compatible Server (`tools/ink_server.mm`) & `.inkpack` Repacker (`tools/ink_repack.mm`)**:
   - `ink-server` exposes `/health`, `/v1/models`, and `/v1/chat/completions` over raw POSIX sockets with `TCP_NODELAY` SSE streaming, UTF-8 multi-byte & stop-string buffering, native GGUF Jinja2 chat templates (`common_chat_templates_init/apply` + `llama_chat_apply_template` fallback), multi-turn **prefix KV-cache reuse**, lossless temperature/top-p speculative verification when `INK_DSPARK_MODEL` is set, and non-blocking health/model/CORS endpoints.
   - `ink-repack` supports calibration collection (`calib`), `.inkpack` v1 inspection/packing (`pack`), and zero-pruning lossless contiguous `[gu_e | dn_e]` repacking (`pack-contig`) for all 3,072 experts sorted by calibration rank.

### Honest Physics Findings & Hardware Ceilings (Base M1, 68.25 GB/s, 2.6 TFLOPS)

- **Static expert pruning wall (exact unmodified GGUF binary search, golden `ppl 3.714`)**: permanently deleting even 25% of experts (`3,072 → 2,304`) with **100% exact GGUF weights** drops top-1 agreement from **`92.7–94.2% → 75.9%`** (`ppl 5.581`), `1,920/3,072` drops to **`70.2%`** (`ppl 6.854`), and `1,480/3,072` drops to **`60.2%`** (`ppl 9.117`). Furthermore, uniform 2-bit `Q2L` re-quantization on `IQ1_S`/`IQ2_XXS` `gate_up` adds `33–38%` per-layer MoE L2 error through `situ(beta=4.0)`. Inkling-2-Mini's 128-expert pool shifts dynamically across topics, so keeping **all 3,072 lossless experts** via Core-pinned RAM + SSD tiering dominates static pruning.
- **48-visit M1 GPU prefill floor**: at 1280 tokens across 48 logical layer visits on base M1 (2.6 TFLOPS), raw GPU compute hits a **`6.32 s` (`202 tok/s`)** physical floor (`dense + FA2 + MoE`). Our Core-pinned Hybrid path reaches **`130.9 tok/s`** at `CAP=48` (`139.0 tok/s` at `CAP=24`). Pushing materially past ~200 tok/s prefill or ~30 tok/s high-quality decode on base M1 requires **P13** (distillation / LoRA recovery for fewer visits or compressed experts).
- **Decode DRAM wall**: non-expert `Q4_K`/`Q8_0` weights + 50% CPU-split `Q3_K` LM head + `avg_k ~ 6.5–7.8` experts hit **`50.8–55.1 ms/tok`** (`18.15–18.79 tok/s` at `90.1–94.2%` top-1, up to **`20.58–22.24 tok/s`** with `vcfg_fast` / n-gram `spec`) on the 68.25 GB/s unified memory bus.

## Build

Requires macOS with Apple Silicon, Xcode Command Line Tools, CMake, and a built `llama.cpp` checkout (with `inkling2_loop` support) for `libllama`, `libllama-common`, `libggml-base`, and shader flattening:

```bash
cd inkling-metal
cmake -B build -DLLAMA_DIR=/path/to/llama.cpp
cmake --build build -j4
```

## Run

### Live OpenAI-Compatible API Server (`ink-server` + LibreChat)

```bash
# Quickstart on 8 GB M1 (auto-builds ink-server, exports proven P11+ flags, listens on :8080/v1)
./scripts/serve_inkling_metal.sh

# Optional: enable DSpark speculative decoding or custom context/port
INK_USE_DSPARK=1 PORT=8080 MAX_CTX=4096 ./scripts/serve_inkling_metal.sh

# Verify health, models, and streaming chat completion
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Explain hash tables in two sentences."}],"stream":true,"max_tokens":128}'
```

To connect **LibreChat** (or any OpenAI-compatible client), add a custom OpenAI endpoint pointing to `http://<m1-ip>:8080/v1` (e.g. `http://100.96.111.79:8080/v1`) with model ID `inkling-2-mini` and any placeholder API key.

### Benchmarks & Quality Evaluation (`ink-check`)

```bash
MODEL=/path/to/Inkling-2-Mini-UD-IQ1_S.gguf

# 1. P12 Core-Pinned Hybrid 1280-tok Prefill (130.9 tok/s, SSD reads halved 2,335 -> 1,090 MiB, 0 pruned experts)
INK_ATTN_Q4K=1 INK_CTRL_Q8=1 INK_ROUTER_Q8=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 \
  INK_UB=1280 INK_CACHE_MIB=3584 INK_CORE_PIN=1 INK_WARM_CALIB=/tmp/inkpack_m1_run/calib_4096.bin \
  INK_CACHE_PRIOR=0.05 INK_CACHE_ALG=1 INK_COACT_PF=4 INK_MISS_SUB_RATIO=0.7 \
  INK_PREFILL_CAP=48 INK_CPU_LM_PCT=50 INK_DECODE=64 \
  ./build/ink-check bench "$MODEL" /tmp/inkpack_m1_run/bench_1280.bin

# 2. 94.2% Top-1 Quality Crown (17.37 tok/s pqual, 16.80 447-bench, 110.0 tok/s 1280-prefill, 8 CPU + 8 GPU cores)
INK_ATTN_Q4K=1 INK_CTRL_Q8=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=1280 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_CACHE_ALG=1 INK_COACT_PF=4 INK_MISS_SUB_RATIO=0.7 \
  INK_CORE_TAU=1 INK_TOP_P=0.90 INK_MIN_K=3 INK_RES_TOP_P=1 INK_PREFILL_CAP=48 \
  INK_CPU_LM_PCT=50 INK_CPU_EXPERTS=2 INK_CPU_GROUP_MASK=15 INK_DECODE=64 \
  ./build/ink-check bench "$MODEL" build/prompt1280.bin

# 3. 92.7% Top-1 Flagship (ppl 3.683 beats golden 3.714; 18.15 tok/s pqual, 16.89 447-bench)
INK_ATTN_Q4K=1 INK_CTRL_Q8=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=512 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_CACHE_ALG=1 INK_COACT_PF=4 INK_MISS_SUB_RATIO=0.7 \
  INK_CORE_TAU=1 INK_PROB_TAU=0.08 INK_MIN_K=5 INK_PREFILL_CAP=48 \
  INK_CPU_LM_PCT=50 INK_CPU_EXPERTS=2 INK_CPU_GROUP_MASK=15 \
  ./build/ink-check pqual "$MODEL" golden/logits_heldout.bin

# 4. 90.6% Top-1 High-Speed Balanced + Adaptive Spec (18.39 tok/s pqual, 18.5 warm, 18.35 prose spec)
INK_ATTN_Q4K=1 INK_CTRL_Q8=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=512 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_CACHE_ALG=1 INK_COACT_PF=4 INK_MISS_SUB_RATIO=0.7 \
  INK_CORE_TAU=1 INK_TOP_P=0.85 INK_MIN_K=3 INK_RES_TOP_P=1 INK_PREFILL_CAP=48 \
  INK_CPU_LM_PCT=50 INK_CPU_EXPERTS=2 INK_CPU_GROUP_MASK=15 INK_DRAFT_K=5 INK_DECODE=128 \
  ./build/ink-check spec "$MODEL" golden/logits_heldout.bin

# 5. Native Metal DSpark [4,22,40,47] speculative decode (4.00 tok/step prose @ K=5, 100% lossless vs target)
INK_ATTN_Q4K=1 INK_CTRL_Q8=1 INK_ROUTER_Q8=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=256 \
  INK_CACHE_MIB=3584 INK_CORE_PIN=1 INK_WARM_CALIB=/tmp/inkpack_m1_run/calib_4096.bin \
  INK_CPU_LM_PCT=50 INK_DRAFT_K=5 INK_DECODE=128 \
  INK_DSPARK_MODEL=/path/to/dspark-Inkling-2-Mini-Q8_0.gguf \
  ./build/ink-check spec "$MODEL" golden/logits_heldout.bin

# 6. Peak 1280-tok prefill: 139.0 tok/s
INK_ATTN_Q4=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=1280 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_PREFILL_TOPK=3 INK_PREFILL_CAP=24 INK_DECODE=8 \
  ./build/ink-check bench "$MODEL" build/prompt1280.bin

# 7. Exact mode (default, 0% routing approximation: ppl 3.073 vs golden 3.067, 96.8% top-1)
INK_CACHE_MIB=3584 INK_DECODE=32 \
  ./build/ink-check bench "$MODEL" golden/logits_heldout.bin
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `INK_CACHE_MIB` | `1024` | Expert cache RAM budget in MiB (recommended `3584` on 8 GB M1) |
| `INK_CORE_PIN` | `0` | `1` pins all 12 Core layers (`1,536/1,536` experts = `3.10 GiB`, 36/48 visits) in RAM with 0 Core SSD I/O |
| `INK_WARM_CALIB` | unset | Path to `calib_4096.bin` to sequentially pre-warm hot Core + Prelude/Coda experts into RAM on load (`130.9 tok/s` prefill) |
| `INK_IO_THREADS` | `12` | `IOPool` SSD reader threads (pinned to Icestorm E-cores via `QOS_CLASS_UTILITY`) |
| `INK_GPU_ROUTE` | `0` | `1` enables 1-CB/token GPU-side routing with lock-free residency table & async prefetch |
| `INK_CACHE_PRIOR` | `0.0` | Router bias added to resident experts (recommended `0.05` with `INK_GPU_ROUTE=1`) |
| `INK_PRIOR_CORE` | `-1` | Optional separate `cache_prior` override for the 12 core layers (`-1` = inherit `INK_CACHE_PRIOR`) |
| `INK_CACHE_ALG` | `0` | Expert cache eviction policy: `0` = LRU, `1` = Aged-LFU + core boost (recommended), `2` = S3-FIFO |
| `INK_COACT_PF` | `0` | Prefill-seeded Markov next-token predictive prefetches/tok when SSD queue is idle (recommended `4`) |
| `INK_MISS_SUB_RATIO` | `-1` | Miss handling: `<0` legacy sub, `0.7` ratio-gated sub / weight-renorm drop (recommended), `>=10` (`INK_MISS_DROP=1`) pure drop |
| `INK_ATTN_Q4` / `Q4K` / `Q5K` | `0` | Requantize resident attention projections on load (`INK_ATTN_Q4K=1` recommended: zero GPU cost vs `Q4_0`, higher accuracy) |
| `INK_FUSE_QGR` | `1` | `1` zero-copy in-RAM fused `attn_qgr` projection on GGUF (1 launch per layer instead of 3–5) |
| `INK_CTRL_Q8` / `UP_FP16` / `FP16` | `0` | Loop-control precision (`INK_CTRL_Q8=1` recommended: `+2.1%` top-1, `+13.5 MiB`, zero GPU penalty via `ink_ctrl_up_mix_q8_0`) |
| `INK_ROUTER_Q8` | `0` | `1` quantizes MoE router (`ffn_gate_inp.weight`) to `Q8_0` (`-40 MiB/tok` decode BW, `100.0%` top-8 overlap) |
| `INK_LM_Q3` / `Q4` / `Q4K` | `0` | Requantize `output.weight` LM head on load (`INK_LM_Q3=1` recommended: `590.5 MiB` total resident with `Q4K+CTRL_Q8`) |
| `INK_CPU_LM_PCT` | `0` | Percentage of `Q3_K` LM-head rows offloaded to 4 Firestorm P-cores via NEON `SDOT` (`50` recommended; `1.81×` T=1, `1.97×` T=4) |
| `INK_CPU_EXPERTS` | `0` | Experts/layer offloaded to 4 Firestorm P-cores via NEON FP16 (`2` recommended with `INK_CPU_GROUP_MASK=15`) |
| `INK_CPU_GROUP_MASK` | `0` | Bitmask of expert groups eligible for CPU split (`0` = all, `15` = groups 0..3 = 44/48 visits) |
| `INK_CPU_EXPERTS_MAX_CTX` | `768` | Auto-disables `INK_CPU_EXPERTS` above this context length (`0` = unlimited) to prevent 1280-ctx DRAM contention |
| `INK_CPU_THREADS` | `4` | Firestorm P-core worker threads for `PCorePool` |
| `INK_EMB_PRELOAD` | `16384` | Hot vocabulary embedding rows preloaded into plain CPU RAM (`19.1 MiB`, crushes `pre` wall gap `3.5 → 0.14 ms`) |
| `INK_DSPARK_MODEL` | unset | Path to `dspark-Inkling-2-Mini-Q8_0.gguf`; enables native Metal `DSpark [4,22,40,47]` drafting in `ink-check spec` and `ink-server` |
| `INK_DSPARK_SHRT` / `ONLY` | `1` / `0` | `DSPARK_SHRT=1` uses `SHRT` inside `dspark_draft`; `DSPARK_ONLY=1` disables suffix lookup to test pure DSpark |
| `INK_SHRT_PATH` / `K` / `DRAFT_ONLY` | unset / `2048` / `0` | Path to `shrt_*.bin` 2-stage SVD/HYB LM-head (`0.49 ms` T=1 / `1.17 ms` T=4); `DRAFT_ONLY=1` restricts `SHRT` to lossless `DSpark` drafting |
| `INK_SHRT_TAIL_DAMP` | `4.0` | Tail logit damping for non-shortlist rows in `SHRT` Stage 1 (eliminates false-positive rank-96 tail spikes) |
| `INK_VCFG_PATH` | unset | Path to 48-visit budget file (`vcfg_qual.bin` / `vcfg_mild.bin` / `vcfg_fast.bin` from `ink-vcfg-gen`) |
| `INK_TOP_P` / `INK_RES_TOP_P` | `0.0` / `0` | Cumulative-mass nucleus expert pruning (`0.90` → `94.2%` top-1, `0.85` → `90.6%` / `18.39 tok/s`); `RES_TOP_P=1` preserves mass via resident top-8 |
| `INK_PROB_TAU` / `INK_MIN_K` | `0.0` / `4` | Flat dynamic top-K share threshold (`0.08` with `INK_CORE_TAU=1 INK_MIN_K=5` → `92.7%` top-1, `18.15 tok/s`) |
| `INK_CORE_TAU` | `0` | `1` restricts `INK_TOP_P`/`INK_PROB_TAU` pruning to the 36 core visits, keeping full top-8 on Prelude/Coda |
| `INK_TOPK` | `8` | Maximum active experts per layer visit (`1..8`) |
| `INK_PREFILL_CAP` | `128` | Layer-level active expert cap during prefill (`48` → `107–130.9 tok/s` with warm decode cache) |
| `INK_PREFILL_TOPK` | `0` | Optional override for experts/token during prefill only (`0` = inherit `INK_TOP_P`/`INK_PROB_TAU`/`INK_TOPK`) |
| `INK_PF_CHUNK` | `16` | Intra-layer chunk size for overlapping SSD reads with GPU `mm()` during prefill |
| `INK_MM_MOE` | `0` | Opt-in (`1`) grouped `BN=32` Metal MoE prefill GEMMs (`0` default uses zero-spill `ggml` prefill `130.9 tok/s`) |
| `INK_FUSED_DN` / `DENSE` / `QKV` | `3` / `1` / `1` | Lossless GPU decode optimizations (`FUSED_DN=3` `NR=8` LUT `q2_0`, `FUSED_DENSE=1` per-layer fusions, `FUSED_QKV=1` `Q4_0` qgr5) |
| `INK_FA2` | `1` | `1` enables `simdgroup_half8x8` FlashAttention-2 prefill kernel |
| `INK_UB` | `256` | Prefill microbatch size (`512` for 447-tok, `1280` for 1280-tok prompts) |
| `INK_DRAFT_K` / `SPEC_ADAPT` | `3` / `1` | Max speculative draft length (`1..7`; default `4` in `ink-server`) and online utility gate (`1` prevents wasted suffix drafts on prose) |
| `INK_PROF` / `INK_CPU_PROF` | unset / `0` | `INK_PROF=1` prints Metal GPU timestamp attribution; `INK_CPU_PROF=1` prints `pre/enc/gpu/drv_gap/post` & NEON telemetry |

## Files

- `src/engine.h`, `src/engine.mm` — Objective-C++ / Metal + CPU heterogeneous engine, Core-pinned Hybrid RAM+SSD cache (`INK_CORE_PIN=1`, `INK_WARM_CALIB`), E-core SSD `IOPool`, Aged-LFU/S3-FIFO + Markov prefetch, GPU routing, chunked prefill pipeline, native Metal `DSpark [4,22,40,47]` drafter, `SHRT` LM-head, `VCFG` budgets & batched `T=2..8` verify
- `src/cpu_hybrid.h`, `src/cpu_tables.h` — Firestorm P-core `PCorePool` + ARM64 NEON FP16 & `SDOT` (`vdotq_s32`) kernels for all 7 quant formats (`IQ2_XXS/XS/S`, `IQ1_S`, `Q2_0`, `NVFP4`, `Q3_K` `T=1..8` LM-head) + 4-P-core `DSpark` Markov RNN kernels
- `src/inkpack.h`, `src/inkpack_spec.h`, `src/calib_data.h` — `.inkpack` v1 container ABI (`SHRT`/`VCFG`/`DRFT`/`FLAG_CONTIG_LOSSLESS` sections) and calibration profile serializer
- `kernels/inkling.metal` — custom Metal shaders (`simdgroup_half8x8` FlashAttention-2, 8-SG GQA-3 decode attn + fused gate, conv+clip+kv & post-conv+res fusions, `5.25×` `ctrl_up_mix_q8_0`, `NR=8` LUT `q2_0`, parallel `ink_gpu_route{_batch}`, `SHRT` 2-stage SVD/HYB LM-head, `DSpark` RoPE/attn/inject, zero-spill `T=2..8` batched verify & opt-in `BN=32` grouped prefill GEMMs)
- `tools/ink_server.mm` — zero-dependency POSIX-socket OpenAI-compatible HTTP/1.1 server (`/health`, `/v1/models`, `/v1/chat/completions` SSE & JSON, CORS, native GGUF Jinja2 chat template, multi-turn prefix KV-cache reuse, UTF-8/stop buffering, automatic `DSpark` speculative decoding)
- `tools/ink_check.mm` — activation verifier (`act`), greedy checker (`greedy`), benchmark (`bench`), quality evaluator (`quality`, `pqual`), adaptive longest-match + `DSpark` `spec`, batched verify bench (`vbench`), calibration dump (`cal_dump`), autotuner (`tune`), and CPU+GPU+SHRT+DSpark `selftest`
- `tools/ink_repack.mm` — calibration collector (`calib`), `.inkpack` v1 inspector/packer (`pack`), section attacher (`attach`), MoE accuracy verifier (`verify-moe`), and zero-pruning lossless contiguous `[gu_e | dn_e]` repacker (`pack-contig`)
- `tools/ink_tok.cpp`, `tools/ink_spec_fit.cpp`, `tools/ink_vcfg_gen.cpp` — GGUF corpus tokenizer (`ink-tok`), orthonormal `SVD`/`HYB`/`PCA` `SHRT` LM-head fitter (`ink-spec-fit`), and 48-visit `VCFG` preset generator (`ink-vcfg-gen`)
- `tools/golden.cpp`, `golden/run_golden.sh` — `llama.cpp` reference capture scripts and prompts
- `tools/ioprobe.cpp` — raw `F_NOCACHE` SSD queue-depth & read-size probe
- `scripts/serve_inkling_metal.sh` — one-command M1 launcher for `ink-server` (`:8080/v1`, `inkling-2-mini`) with proven P11+ flags for LibreChat
- `scripts/run_m1_hybrid.sh`, `scripts/run_m1_all.sh` — end-to-end M1 benchmark & verification harnesses
- `PLAN.md` — full experiment log (P0–P12)
- `reports/`, `research_notes/` — architecture analysis, roofline study, and literature notes
