# smol-metal

**Generalized Apple Silicon Metal + ARM64 NEON/SDOT + Apple AMX SSD-streaming MoE inference engine.**

`smol-metal` runs massive Mixture-of-Experts language models on constrained Apple Silicon Macs (starting at **8 GB unified RAM**) by combining:
- **Pluggable `ArchBackend` architecture registry** (`general.architecture` auto-detection from GGUF)
- **Zero-CPU `MTLIOCommandQueue → MTLSharedEvent → GPU`** NVMe-to-Metal expert streaming
- **Contiguous popularity-sorted `.q4pack` expert packs** (`smol-repack`, auto-discovered beside GGUF) for **1.5–1.7 GB/s** sequential cold-start warming and 1-read live misses
- **Aged-LFU RAM+SSD `ExpertCache`** supporting arbitrary layer counts, expert counts (128 / 256+), and mixed quant groups
- **Async E-core lazy SSD lookup tables** (`0 MiB` wired RAM) for `token_embd` and **Qwen4's 20.5B Engram/PLE n-gram table** overlapped behind Layers 0–1
- **Apple M1-specialized `half4` Metal kernels**: fused Hyper-Connections, 1-pass 256-thread FP16 Gated DeltaNet recurrence + RMSNorm + gate, paired 32-lane `IQ1_M` MoE, shared-KV GQA-8 prefill attention, and batched `T=2..8` verify + native Metal DFlash2 drafter
- **Group-32 `Q8_0` KV cache** + fixed-size recurrent state snapshots (`StateSnapshot`)
- **Heterogeneous Apple Silicon execution**: Metal GPU + 4 Firestorm P-cores (NEON/SDOT 45/55 LM-head split) + 4-thread pre-allocated Apple AMX (`Accelerate` + `MTLSharedEvent` single-CB prefill) + 4 Icestorm E-cores (`IOPool`)

---

## Supported Architectures

| Model Family | GGUF `general.architecture` | Key Architecture Components | Status (8 GB Apple M1) |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** (`IQ1_M`, 20.29 GiB) | `qwen4exp` / `qwen4_moe` | 40 layers (`30 × Gated DeltaNet` + `10 × QSA`), 4-stream Hyper-Connections (`hc_*`), 256 routed experts (top-8 softmax) + 1 gated shared expert, 20.5B Layer-2 Engram/PLE lazy SSD table, `Q8_0` KV cache | **`27.05 tok/s` decode median** (`27.19–28.43` peak, `0` loops, **2.29×** vs baseline), **`196.9 tok/s` `pf512`** (**`208.6–215.2 tok/s`** cached-prefill mode), **`ppl 5.85`** (beats baseline `6.66`), **`3/3` on 4K & 16K Needle**, `5,009 MiB` phys RAM (0 swap) |
| **Inkling-2-Mini (26.4B)** | `inkling2_loop` | 24 physical / 48 looped layers, 128 experts (top-8), `Q8_0` KV cache, hybrid `MTLIO → MTLSharedEvent`, dynamic Apple AMX parallel prefill | `124.8 tok/s` prefill, `18.0 tok/s` @ 16K ctx on 8 GB M1 |

### Qwen4-35B-A3B (`IQ1_M`) Qualification Summary — 8 GB Apple M1

Interleaved A/B results on `MacBookPro17,1` (Apple M1, 8 GB unified RAM, AC power, `smol-bench`, 6 prompts × 64 tokens, 192 held-out PPL positions vs exact raw-weight golden `ppl=5.3119`):

| Metric | Baseline Default (`B0`) | **Optimized Default (Zero Env Vars + `.q4pack`)** | Speedup | Max-Prefill Override (`SMOL_PF_CAP=-1` / `FORCE_REQUANT=1`) |
| :--- | ---: | ---: | ---: | ---: |
| **Decode Median (`64 tok × 6`)** | `11.79 tok/s` | **`27.05 tok/s`** (`27.19` peak, `0` loops) | **2.29×** | `26.90–27.64 tok/s` (`28.43` peak) |
| **Prefill `T=512`** | `127.4 tok/s` | **`196.9 tok/s`** | **1.55×** | **`208.6–215.2 tok/s`** (**1.69×**) |
| **Prefill `T=128`** | `72.9 tok/s` | **`118.6 tok/s`** | **1.63×** | **`141.7 tok/s`** (**1.94×**) |
| **Cold Init (3,782-exp warm)** | `5.33 s` (cold) | **`4.52 s`** (`1.54 s` @ **1.73 GB/s** seq NVMe) | **−0.81 s** | `4.30 s` |
| **Held-Out Quality (`192 pos`)** | `ppl=6.6590`, `top1=75.5%` | **`ppl=5.8509`, `top1=76.0%`** | **−0.81 PPL** | `ppl=6.37–6.68`, `top1=75.5–79.2%` |
| **4K Needle (`2,601` tok)** | `3/3` (`98.9 pf / 10.92 dec`) | **`3/3` (`142.1 pf / 25.02 dec`)** | **2.29× dec** | — |
| **16K Needle (`7,480` tok)** | — | **`3/3` (`115.1 pf / 22.60 dec`)** | **100% recall** | **`3/3` (`123.9 pf / 22.14 dec`)** |
| **Peak Physical RAM (`phys`)** | `5,166 MiB` | **`5,009 MiB`** | **−157 MiB** | `4,989–5,089 MiB` |

### Why Qwen4-35B-A3B Fits `smol-metal` So Well
- **Tiny experts**: `hidden_size = 2048`, `moe_intermediate_size = 512` → each `IQ1_M` expert is only `~672 KB` (`~0.61–0.81 MB`), streaming effortlessly from Apple Silicon NVMe (and packed contiguously in `.q4pack` for 1-read misses and 1.7 GB/s warm-up).
- **Flat recurrent memory**: 30 of 40 layers are **Gated DeltaNet** (`32 × 128 × 128` fixed FP16 state = **`~30 MiB`** total regardless of context length up to 1M tokens).
- **Ultra-lean KV cache**: only 10 layers use **QSA** with **2 KV heads** (`KV_W = 512`), taking just **`~170 MiB`** in `Q8_0` at `16K` context, accelerated 8× during prefill by shared-KV GQA-8 attention.
- **Zero-RAM Engram/PLE**: the **20.5B** `per_layer_token_embd.weight` table stays 100% on SSD (`0 MiB` wired RAM), overlapped asynchronously on an E-core behind Layers 0–1 via `MTLSharedEvent`.

---

## Repository Layout

```text
smol-metal/
├── include/smol/
│   ├── engine.h                  # Model-agnostic Engine, Options, Stats, StateSnapshot & draft API
│   ├── arch.h                    # Pluggable ArchBackend interface (eval, eval_verify, rollback, draft)
│   ├── q4pack.h                  # Contiguous popularity-sorted .q4pack binary format
│   └── registry.h                # GGUF general.architecture detector & factory
├── src/
│   ├── core/
│   │   ├── metal_runtime.h       # Metal device, concurrent encoder, fast PSO cache, MTLIO + MTLSharedEvent
│   │   ├── expert_cache.h        # Generalized RAM+SSD Aged-LFU ExpertCache + .q4pack sequential reader
│   │   ├── gguf_utils.h          # GGUF metadata parser & lazy SSD row reader (token_embd + Engram/PLE)
│   │   ├── cpu_hybrid.h          # Apple Silicon 4-P-core ARM64 NEON/SDOT spin pool
│   │   ├── qwen4_cpu_neon.h      # ARM64 NEON/SDOT Q4_0 & IQ1_M helper kernels
│   │   └── engine.mm             # Unified Engine dispatcher
│   └── archs/
│       ├── qwen4exp/             # Qwen4-35B-A3B backend + native Metal DFlash2 drafter (qwen4_dflash2.h)
│       └── inkling2/             # Inkling-2-Mini (inkling2_loop) backend
├── kernels/
│   ├── smol_common.metal         # Shared RMSNorm, SwiGLU, MoE reduce
│   ├── qwen4exp.metal            # Fused HC, 1-pass FP16 GDN, half4 IQ1_M v2, GQA-8 QSA, Engram/PLE, DFlash2
│   └── inkling2.metal            # Inkling-2-Mini Metal kernels
├── tools/
│   ├── smol_inspect.cpp          # Inspects any GGUF: resident RAM vs MoE SSD vs Engram/PLE budget
│   ├── smol_scan.mm              # Weight-norm, router-similarity, SVD & pruning scanner
│   ├── smol_repack.mm            # Packs top-K popularity-sorted experts into contiguous .q4pack
│   ├── smol_bench.mm             # Quality (PPL/top1/KL), 6-prompt bench, 4K/16K Needle, calib & verify harness
│   ├── smol_check.mm             # Unified prefill/decode benchmark harness
│   └── smol_server.mm            # OpenAI-compatible HTTP server (Qwen4 + Inkling, LibreChat-ready)
├── hillclimb/                    # Optimization theory, experiment ledger, pruning report & qualification JSONs
├── hf_release/                   # Staged Hugging Face companion model card & metadata
└── legacy/
    └── inkling-metal/            # Archived original Inkling-2-Mini engine, tools, scripts & LibreChat MCP configs
```

---

## Build

Requires macOS on Apple Silicon (M1/M2/M3/M4), Xcode Command Line Tools, CMake ≥ 3.20, and a built `llama.cpp` checkout (for `libggml-base` and flattened `ggml` Metal kernels):

```bash
cmake -B build -DLLAMA_DIR=/path/to/llama.cpp
cmake --build build -j4
```

## Quickstart

```bash
# 1. Inspect any Qwen4-35B-A3B or Inkling-2-Mini GGUF (prints exact RAM vs SSD breakdown)
./build/smol-inspect models/Qwen4-35B-A3B-IQ1_M.gguf

# 2. (Optional, one-time) Repack top-128 popularity-sorted experts into contiguous .q4pack (~16s)
#    Auto-discovered at runtime when placed beside the GGUF (cuts cold-warm time to ~1.5s @ 1.7 GB/s!)
./build/smol-repack models/Qwen4-35B-A3B-IQ1_M.gguf \
  --calib hillclimb/calib_disjoint.bin --top-k 128 \
  --out models/Qwen4-35B-A3B-IQ1_M-hot128.q4pack

# 3. Benchmark prefill & 6-prompt decode on 8 GB Apple Silicon (zero env vars!)
./build/smol-bench models/Qwen4-35B-A3B-IQ1_M.gguf --cache-mib 3264 --decode 64 --mode bench

#    Max-prefill mode (208.6–215.2 tok/s pf512, 141.7 tok/s pf128):
SMOL_PF_CAP=-1 ./build/smol-bench models/Qwen4-35B-A3B-IQ1_M.gguf --cache-mib 3264 --decode 64 --mode bench

# 4. Run 4K / 16K Needle-in-a-Haystack stability verification
./build/smol-bench models/Qwen4-35B-A3B-IQ1_M.gguf --cache-mib 3264 --ctx 16384 --needle-ctx 12000 --mode needle

# 5. Launch the OpenAI-compatible server & Kiwi-styled terminal chat TUI
./build/smol-server models/Qwen4-35B-A3B-IQ1_M.gguf --ctx 16384 --cache-mib 3264 --port 8080
./smol-chat --url http://127.0.0.1:8080/v1 --pick
```

## License

MIT — see [LICENSE](LICENSE).
