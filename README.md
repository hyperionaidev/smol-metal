# smol-metal

**Run massive Mixture-of-Experts models like Qwen4-35B-A3B on an 8 GB Mac — fast, local, and swap-free.**

`smol-metal` is a lightweight Apple Silicon inference engine built in Metal, Objective-C++, ARM64 NEON, and Accelerate/AMX. It streams cold MoE experts and large lookup tables straight from Apple NVMe while keeping active weights and KV cache tightly packed in unified memory.

### Headline Numbers (8 GB Apple M1 MacBook Pro)

| Model | RAM Used | Decode | Prefill (`512 tok`) | Long Context |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen4-35B-A3B** (`IQ1_M`, 20.3 GiB) | **5.0 GB** | **27.1 tok/s** *(2.29× vs baseline)* | **197–215 tok/s** | **3/3** on 4K & 16K Needle |
| **Inkling-2-Mini** (`26.4B`) | **~5.0 GB** | **18.0 tok/s** *(16K ctx)* | **124.8 tok/s** | 16K context |

---

## Quickstart

### 1. Build
Requires macOS on Apple Silicon (M1–M4), Xcode Command Line Tools, CMake ≥ 3.20, and a built [`llama.cpp`](https://github.com/ggml-org/llama.cpp) checkout:

```bash
cmake -B build -DLLAMA_DIR=/path/to/llama.cpp
cmake --build build -j4
```

### 2. Run a Benchmark
Download a supported GGUF (for example, [`Qwen4-35B-A3B-IQ1_M.gguf`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)) and run:

```bash
# Inspect exact RAM vs SSD breakdown before running
./build/smol-inspect models/Qwen4-35B-A3B-IQ1_M.gguf

# Run prefill + decode benchmark (zero env vars needed)
./build/smol-bench models/Qwen4-35B-A3B-IQ1_M.gguf --cache-mib 3264 --decode 64 --mode bench
```

### 3. Chat Locally (OpenAI-Compatible Server + TUI)
```bash
# Start the local server
./build/smol-server models/Qwen4-35B-A3B-IQ1_M.gguf --ctx 16384 --cache-mib 3264 --port 8080

# Launch the built-in terminal chat client
./smol-chat --url http://127.0.0.1:8080/v1 --pick
```

### Optional: Faster Cold Start with `.q4pack`
Standard GGUF files store each expert's `gate`, `up`, and `down` projections in three separate places on disk. `smol-repack` packs the hottest experts contiguously into a single `.q4pack` sidecar that `smol-metal` auto-discovers at startup (~1.5 s warm-up at 1.7 GB/s NVMe):

```bash
./build/smol-repack models/Qwen4-35B-A3B-IQ1_M.gguf \
  --calib hillclimb/calib_disjoint.bin --top-k 128 \
  --out models/Qwen4-35B-A3B-IQ1_M-hot128.q4pack
```

---

## How It Works

- **Smart RAM + SSD Expert Cache** — Keeps hot experts in Metal buffers using Aged-LFU and streams misses directly from NVMe via `MTLIOCommandQueue → MTLSharedEvent` (or contiguous `.q4pack` bursts).
- **Zero-RAM Lookup Tables** — Token embeddings and Qwen4's 20.5B Engram/PLE table stay on SSD (`0 MiB` wired RAM) and are prefetched asynchronously on an E-core behind Layers 0–1.
- **Custom Apple Silicon Metal Kernels** — Fused `half4` Hyper-Connections, 1-pass FP16 Gated DeltaNet recurrence, paired 32-lane `IQ1_M` MoE kernels, and shared-KV GQA-8 prefill attention.
- **All Chips Working Together** — Combines Metal GPU, 4 Firestorm P-cores (ARM64 NEON/SDOT LM-head split), Apple AMX (`Accelerate` prefill offload), and Icestorm E-cores (`IOPool`).
- **Tiny Long-Context Memory** — Group-32 `Q8_0` KV cache (`~170 MiB` at 16K context on Qwen4) plus flat `30 MiB` FP16 DeltaNet state.

---

<details>
<summary><b>Full Qualification Benchmarks (8 GB M1)</b></summary>

Interleaved A/B results on `MacBookPro17,1` (Apple M1, 8 GB unified RAM, AC power, 6 prompts × 64 tokens, 192 held-out PPL positions vs exact raw golden `ppl=5.31`):

| Metric | Baseline (`B0`) | **Default (`.q4pack`, 0 env vars)** | Speedup | Max-Prefill (`SMOL_PF_CAP=-1`) |
| :--- | ---: | ---: | ---: | ---: |
| **Decode Median (`64 tok × 6`)** | `11.79 tok/s` | **`27.05 tok/s`** (`0` loops) | **2.29×** | `26.90 tok/s` (`28.43` peak) |
| **Prefill `T=512`** | `127.4 tok/s` | **`196.9 tok/s`** | **1.55×** | **`208.6–215.2 tok/s`** |
| **Prefill `T=128`** | `72.9 tok/s` | **`118.6 tok/s`** | **1.63×** | **`141.7 tok/s`** |
| **Cold Init (incl. warm-up)** | `5.33 s` | **`4.52 s`** | **−0.81 s** | `4.30 s` |
| **Held-Out Quality (`192 pos`)** | `ppl 6.66`, `75.5%` top-1 | **`ppl 5.85`, `76.0%` top-1** | **−0.81 PPL** | `ppl 6.37–6.68` |
| **4K / 16K Needle Recall** | `3/3` (4K @ `10.9` dec) | **`3/3` (4K @ `25.0`, 16K @ `22.6` dec)** | **2.29×** | **`3/3` (16K @ `123.9` pf)** |
| **Peak Physical RAM** | `5,166 MiB` | **`5,009 MiB`** | **−157 MiB** | `4,989 MiB` |

See [`hillclimb/PLAN.md`](hillclimb/PLAN.md) and [`hillclimb/best-config.json`](hillclimb/best-config.json) for the full optimization log and pruning audit.

</details>

<details>
<summary><b>Project Structure</b></summary>

```text
smol-metal/
├── include/smol/       # Public Engine, ArchBackend, Registry & .q4pack headers
├── src/
│   ├── core/           # Metal runtime, ExpertCache, GGUF reader, NEON/SDOT pool
│   └── archs/          # qwen4exp (incl. DFlash2 drafter) & inkling2 backends
├── kernels/            # Custom Metal shaders (qwen4exp, inkling2, common)
├── tools/              # smol-server, smol-bench, smol-repack, smol-scan, smol-inspect, smol-check
├── hillclimb/          # Benchmarks, theory notes, experiment ledger & pruning report
└── hf_release/         # Hugging Face companion release card & metadata
```

</details>

---

## License

MIT — see [LICENSE](LICENSE).
