---
license: apache-2.0
base_model: bartowski/Qwen4-35B-A3B-GGUF
tags:
  - apple-silicon
  - metal
  - mlx
  - gguf
  - moe
  - qwen4
  - smol-metal
  - q4pack
  - ssd-streaming
library_name: smol-metal
---

# Qwen4-35B-A3B-IQ1_M — Apple Silicon `smol-metal` Optimization Pack (`.q4pack` + Disjoint Calibration)

Contiguous, popularity-sorted MoE expert pack (`.q4pack`), disjoint routing calibration table, and full Apple Silicon optimization audit for running **Qwen4-35B-A3B** (20.29 GiB `IQ1_M` GGUF) on **8 GB Apple Silicon Macs** (Apple M1) at **27+ tok/s decode** and **197–215 tok/s prefill** with **zero swap** and **3/3 recall on 4K & 16K Needle-in-a-Haystack**.

> **Upstream Base Model:** Pair these companion files with [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) (`Qwen4-35B-A3B-IQ1_M.gguf`, 20.29 GiB). We intentionally do **not** duplicate the upstream 20.29 GiB GGUF here.

---

## Included Files

| File | Size | Description |
|---|---:|---|
| `Qwen4-35B-A3B-IQ1_M-hot128.q4pack` | `3.53 GiB` | Contiguous, 4096-byte NVMe-aligned top-128/256 MoE experts per layer (`[gate \| up \| down]` packed together in descending disjoint-popularity order). Auto-discovered by `smol-metal` when placed beside `Qwen4-35B-A3B-IQ1_M.gguf`. |
| `calib_disjoint.bin` | `80 KB` | Universal `40 × 256` float32 expert routing frequency table collected on a 100% disjoint corpus (zero overlap with eval/benchmark prompts). Works with **any** `Qwen4-35B-A3B` GGUF quant via `SMOL_WARM_CALIB` or `smol-repack`. |
| `scan_report.json` | `899 B` | Full weight-norm & Block-Influence pruning audit across all 40 layers / 10,240 experts. |
| `best-config.json` | `2.8 KB` | Verified 8 GB Apple M1 configuration, interleaved A/B results, and qualification metrics. |
| `ledger.jsonl` | `10 KB` | Complete hill-climbing experiment ledger (kept and rejected levers). |

---

## Benchmarks (8 GB Apple M1 MacBook Pro, AC Power, Zero Swap)

Measured via interleaved A/B qualification (`smol-bench`, 6 diverse prompts × 64 tokens, 192-position held-out PPL vs exact raw-weight golden `ppl=5.3119`, plus 4K and 16K Needle-in-a-Haystack):

| Metric | Baseline `smol-metal` (`B0`) | **Optimized Default (Zero Env Vars + `.q4pack`)** | Speedup | Max-Prefill Mode (`SMOL_PF_CAP=-1` / `FORCE_REQUANT=1`) |
|---|---:|---:|---:|---:|
| **Decode Median (`64 tok × 6`)** | `11.79 tok/s` | **`27.05 tok/s`** (`27.19` peak, `0` loops) | **2.29×** | `26.90–27.64 tok/s` (`28.43` peak on 16-tok) |
| **Prefill `T=512`** | `127.4 tok/s` | **`196.9 tok/s`** | **1.55×** | **`208.6–215.2 tok/s`** (**1.69×**) |
| **Prefill `T=128`** | `72.9 tok/s` | **`118.6 tok/s`** | **1.63×** | **`141.7 tok/s`** (**1.94×**) |
| **Cold Init (incl. 3,782-exp warm)** | `5.33 s` (cold) | **`4.52 s`** (`1.54 s` @ **1.73 GB/s** seq NVMe) | **−0.81 s** | `4.30 s` |
| **Held-Out Quality (`192 pos`)** | `ppl=6.6590`, `top1=75.5%` | **`ppl=5.8509`, `top1=76.0%`** | **−0.81 PPL** | `ppl=6.37–6.68`, `top1=75.5–79.2%` |
| **4K Needle (`2,601` tok)** | `3/3` (`98.9 pf / 10.92 dec`) | **`3/3` (`142.1 pf / 25.02 dec`)** | **2.29× dec** | — |
| **16K Needle (`7,480` tok)** | — | **`3/3` (`115.1 pf / 22.60 dec`)** | **100% recall** | **`3/3` (`123.9 pf / 22.14 dec`)** |
| **Peak Physical RAM (`phys`)** | `5,166 MiB` | **`5,009 MiB`** | **−157 MiB** | `4,989–5,089 MiB` |

---

## Quickstart (`smol-metal`)

1. Download `Qwen4-35B-A3B-IQ1_M.gguf` from `bartowski/Qwen4-35B-A3B-GGUF` into `models/`.
2. Place `Qwen4-35B-A3B-IQ1_M-hot128.q4pack` in the same `models/` directory.
3. Run `smol-metal` with **zero environment variables** (auto-discovers `.q4pack`):

```bash
# Benchmark (auto-loads models/Qwen4-35B-A3B-IQ1_M-hot128.q4pack):
./build/smol-bench models/Qwen4-35B-A3B-IQ1_M.gguf --cache-mib 3264 --decode 64 --mode bench

# Optional max-prefill override (208.6–215.2 tok/s pf512):
SMOL_PF_CAP=-1 ./build/smol-bench models/Qwen4-35B-A3B-IQ1_M.gguf --cache-mib 3264 --decode 64 --mode bench

# Or repack any other Qwen4-35B-A3B quant yourself using calib_disjoint.bin:
./build/smol-repack models/YOUR_QUANT.gguf --calib calib_disjoint.bin --top-k 128 --out models/YOUR_QUANT-hot128.q4pack
```

---

## What `.q4pack` + `smol-metal` Optimizes on Apple Silicon

- **Contiguous NVMe Expert Layout (`.q4pack`)**: Standard GGUF stores `gate`, `up`, and `down` as 3 separate tensors ~57–114 MB apart. `.q4pack` packs `[gate_e | up_e | down_e]` contiguously in popularity order on 4096-byte page boundaries — turning 11,568 random warm reads into 40 sequential multi-MB bursts (**1.5–1.7 GB/s** on Apple NVMe) and 3 scattered reads/miss into 1 contiguous read.
- **Apple M1 `half4` Metal Kernels**: Fused Hyper-Connections (`q4_hc_down_inject_silu_q4_0` + `q4_hc_up_pre_mix_q4_0`), 1-pass 256-thread FP16 Gated DeltaNet recurrence + RMSNorm + gate (`q4_gdn_rec_norm_gate_fp16_256`), paired `half4` 32-lane `IQ1_M` MoE (`q4_moe_gu_pair_ind_iq1_m_v2` + `q4_moe_dn_ind_iq1_m_v2`), shared-KV GQA-8 prefill attention (`q4_qsa_attn_q8_gqa8`), and `sh_w[4]` fused MoE reduce + HC combine.
- **Heterogeneous CPU + GPU + AMX**: 4-P-core Firestorm NEON SDOT 45/55 LM-head split, 4-P-core pre-allocated Apple AMX (`cblas_sgemm`) MoE prefill offload with `MTLSharedEvent` single-CB chaining, and async E-core Engram/PLE SSD prefetching overlapped behind Layers 0–1.

---

## Weight Pruning Audit Summary

We scanned all **10,240 routed experts** (`40 × 256`), all 40 decoder layers (Block Influence), and the 10.73 GiB Engram/PLE table (`scan_report.json`):
- **0 dead/weak experts** (`weak < 0.75 × median = 0`, `zero = 0.0%`).
- **PLE is essential** (skipping PLE raises PPL from `6.79` → `34.59`).
- **Static layer / MoE pruning and aggressive top-K reduction hurt PPL** (`7.07–80.1` vs `5.85`).
- **Conclusion:** Keep 100% of layers, PLE, and 8/8 active experts; gain speed through lossless Apple Silicon Metal/AMX/NEON fusions and `.q4pack` SSD layout instead.
