# smol-metal

**Generalized Apple Silicon Metal + ARM64 NEON/SDOT + Apple AMX SSD-streaming MoE inference engine.**

`smol-metal` runs massive Mixture-of-Experts language models on constrained Apple Silicon Macs (starting at **8 GB unified RAM**) by combining:
- **Pluggable `ArchBackend` architecture registry** (`general.architecture` auto-detection from GGUF)
- **Zero-CPU `MTLIOCommandQueue → MTLSharedEvent → GPU`** NVMe-to-Metal expert streaming
- **Aged-LFU RAM+SSD `ExpertCache`** supporting arbitrary layer counts, expert counts (128 / 256+), and mixed quant groups
- **Lazy SSD lookup tables** (`0 MiB` wired RAM) for `token_embd` and **Qwen4's 20.5B Engram/PLE n-gram table**
- **Group-32 `Q8_0` KV cache** + fixed-size recurrent state snapshots (`StateSnapshot`)
- **Heterogeneous Apple Silicon execution**: Metal GPU + 4 Firestorm P-cores (NEON/SDOT) + 2 TFLOPS Apple AMX (`Accelerate`) + 4 Icestorm E-cores (`IOPool`)

---

## Supported Architectures

| Model Family | GGUF `general.architecture` | Key Architecture Components | Status |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** | `qwen4exp` / `qwen4_moe` | 40 layers (`30 × Gated DeltaNet` + `10 × QSA`), 4-stream Hyper-Connections (`hc_*`), 256 routed experts (top-8 softmax) + 1 gated shared expert, 20.5B Layer-2 Engram/PLE lazy SSD table, `Q8_0` KV cache | **`75.9 tok/s` prefill** (2-wave GPU/SSD overlap + IQ1_M MM + weight-mass cap), **`12.4 tok/s` live high-quality decode** (chunked speculative exact-dominant 1-CB, `19.2–21.1 tok/s` peak, 4-P-core SDOT LM-head, `1,208 MiB` resident) on 8 GB M1 |
| **Inkling-2-Mini (26.4B)** | `inkling2_loop` | 24 physical / 48 looped layers, 128 experts (top-8), `Q8_0` KV cache, hybrid `MTLIO → MTLSharedEvent`, dynamic Apple AMX parallel prefill | `124.8 tok/s` prefill, `18.0 tok/s` @ 16K ctx on 8 GB M1 |

### Why Qwen4-35B-A3B Fits `smol-metal` So Well
- **Tiny experts**: `hidden_size = 2048`, `moe_intermediate_size = 512` → each expert is only `~0.61 MB` (`IQ1_S`) to `~0.81 MB` (`IQ2_XXS`), streaming effortlessly from Apple Silicon NVMe.
- **Flat recurrent memory**: 30 of 40 layers are **Gated DeltaNet** (`32 × 128 × 128` fixed state = `~60 MiB` total regardless of context length up to 1M tokens).
- **Ultra-lean KV cache**: only 10 layers use **QSA** with **2 KV heads** (`KV_W = 512`), taking just **`~170 MiB`** in `Q8_0` at `16K` context.
- **Zero-RAM Engram/PLE**: the **20.5B** `per_layer_token_embd.weight` table stays 100% on SSD (`0 MiB` wired RAM), performing only `16` sparse row reads per token via `pread`.

---

## Repository Layout

```text
smol-metal/
├── include/smol/
│   ├── engine.h                  # Model-agnostic Engine, Options, Stats, StateSnapshot API
│   ├── arch.h                    # Pluggable ArchBackend interface
│   └── registry.h                # GGUF general.architecture detector & factory
├── src/
│   ├── core/
│   │   ├── metal_runtime.h       # Metal device, concurrent encoder, MTLIOCommandQueue + MTLSharedEvent, IOPool
│   │   ├── expert_cache.h        # Generalized RAM+SSD Aged-LFU ExpertCache
│   │   ├── gguf_utils.h          # GGUF metadata parser & lazy SSD row reader (token_embd + Engram/PLE)
│   │   ├── cpu_hybrid.h          # Apple Silicon 4-P-core ARM64 NEON/SDOT spin pool
│   │   └── engine.mm             # Unified Engine dispatcher
│   └── archs/
│       ├── qwen4exp/             # Qwen4-35B-A3B (qwen4exp) Metal + SSD-streaming backend
│       └── inkling2/             # Inkling-2-Mini (inkling2_loop) backend
├── kernels/
│   ├── smol_common.metal         # Shared RMSNorm, SwiGLU, MoE reduce
│   ├── qwen4exp.metal            # Hyper-Connections, Gated DeltaNet, QSA + Q8_0 KV, Engram/PLE
│   └── inkling2.metal            # Inkling-2-Mini Metal kernels
├── tools/
│   ├── smol_inspect.cpp          # Inspects any GGUF: resident RAM vs MoE SSD vs Engram/PLE budget
│   ├── smol_check.mm             # Unified prefill/decode benchmark harness
│   └── smol_server.mm            # OpenAI-compatible HTTP server (Qwen4 + Inkling, LibreChat-ready)
└── legacy/
    └── inkling-metal/            # Archived original Inkling-2-Mini engine, tools, scripts & LibreChat MCP configs moved from smolmaxxing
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
# Inspect any Qwen4-35B-A3B or Inkling-2-Mini GGUF (prints exact RAM vs SSD breakdown)
./build/smol-inspect /path/to/Qwen4-35B-A3B-IQ2_XXS.gguf

# Benchmark prefill & decode on 8 GB / 16 GB / 24 GB Apple Silicon
./build/smol-check /path/to/Qwen4-35B-A3B-IQ2_XXS.gguf --ctx 16384 --ubatch 512 --cache-mib 3584

# Launch the Kiwi-styled terminal chat TUI against a running smol-server
./smol-chat --url http://100.96.111.79:8080/v1 --pick
```

## License

MIT — see [LICENSE](LICENSE).
