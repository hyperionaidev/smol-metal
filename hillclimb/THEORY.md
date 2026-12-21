# Theoretical Performance Ceilings — Qwen4-35B-A3B on Apple M1 (8 GB)

## 1. Measured Hardware Ceilings (`Mohameds-MBP`, `MacBookPro17,1`)
All numbers directly measured on AC power (`pmset -g batt`: AC attached, 79%, idle host):

| Subsystem | Measurement | Spec | Notes |
|---|---:|---:|---|
| Unified Memory | 8,192 MiB total / 5,461 MiB Metal working set | 8 GB LPDDR4X | Keep `phys_footprint <= 5,200 MiB` to avoid NVMe swap |
| Metal GPU Copy BW (256+256 MiB) | **58.20 GB/s** | 68.25 GB/s | 85.3% of theoretical bus |
| Metal GPU Read-Only BW (256 MiB) | **50.98 GB/s** | 68.25 GB/s | Single-client GPU ceiling |
| 4 Firestorm P-Core NEON Read BW | **60.08 GB/s** | 68.25 GB/s | Faster than GPU alone! |
| **Simultaneous GPU + 4 P-Core Read BW** | **63.36 GB/s** | 68.25 GB/s | **+24.3% bandwidth over GPU-only** |
| MPS GPU FP16 GEMM (2048³ / 4096³) | **1.88 / 1.87 TFLOPS** | ~5.2 TFLOPS peak | Sustained, zero thermal drop |
| MPS GPU FP32 GEMM (2048³) | **1.61 TFLOPS** | ~2.6 TFLOPS peak | — |
| Apple AMX `cblas_sgemm` (2048³) | **0.93 TFLOPS** | ~2.0 TFLOPS | 2-thread 1024³: **0.76 TFLOPS** |
| NVMe Sequential `F_NOCACHE` (4 MiB) | **1.52 GB/s** | — | Single-thread sequential |
| NVMe Random 650 KB (`F_NOCACHE`, 8–12 thr) | **1.60 GB/s** | — | `0.42 ms / expert` |
| NVMe Split 3×220 KB (current GGUF layout) | **1.35 GB/s** | — | `32.06 ms` / 64 experts |
| **NVMe Contiguous 1×660 KB (repacked)** | **1.75 GB/s** | — | **`24.69 ms` / 64 experts (+29.6%)** |
| NVMe 16×256 B PLE Lookup (`fd_cached`) | **0.59 ms/tok** | — | `0.72 ms/tok` with `F_NOCACHE` |

## 2. Model Breakdown (`Qwen4-35B-A3B-IQ1_M.gguf`, 20.29 GiB, 912 tensors)
Scanned via `smol-scan` (`n_layer=40`, `30 GDN + 10 QSA`, `256 experts`, `top-8`, `n_vocab=248,320`, `hc=4`, `hc_low_rank=256`):

| Component | Raw GGUF MiB | Current Default `smol-metal` MiB | Optimized Target MiB |
|---|---:|---:|---:|
| GDN Dense (`30 layers`: `wqkv_z`, `ssm_out`, `beta_alpha`) | 480.2 | ~460 | ~445 (`beta_alpha` F32→F16) |
| QSA Dense (`10 layers`: `wq`, `wk`, `wv`, `wo`) | 151.2 | ~140 | ~140 |
| Hyper-Connections (`hc_*`, `Q5_K`) | 239.1 | 239.1 | ~180 (`Q4_K` if quality-safe) |
| MoE Routers (`ffn_gate_inp`, **raw F32!**) | 80.0 | **80.0** | **21.3** (`Q8_0`, -58.7 MiB!) |
| Shared Experts (`shexp`, `Q6_K/Q5_K`) | 95.6 | ~75 | ~75 |
| PLE Dense (`ple_key`, `ple_value`) | 10.9 | 10.9 | 10.9 |
| LM Head (`output.weight`, `248,320 × 2048`) | 515.3 (`Q8_0`) | 208.1 (`Q3_K`) | 208.1 (`Q3_K` 50/50 CPU+GPU) or ~140 (`IQ2_S`) |
| **Total Resident Weights** | **1,549.1** | **1,242.2** | **~1,080 MiB** (+162 MiB more ExpertCache!) |
| Routed MoE Experts on Disk (`40 × 256`) | 7,236.0 | 7,236.0 | 7,236.0 (226.1 MiB active @ top-8) |
| GDN Recurrent State Traffic (R+W / tok) | 120.0 (2×FP32) | **180.0** (double-read!) | **60.0** (FP16 single-pass) |
| QSA `Q8_0` KV Cache (`10,880 B/tok`) | 41.5 @ 4K / 166 @ 16K | 170.0 @ 16K | 170.0 @ 16K |
| Engram/PLE Table (`160M × 128`, `Q4_0`) | 10,986.6 (SSD) | 0 MiB RAM | 0 MiB RAM (+ optional hot-row cache) |

## 3. Theoretical Ceilings (Short Context, Cache-Warm)

| Mode | Bytes / Emitted Token | Ceiling @ 51.0 GB/s (GPU-only) | Ceiling @ 63.4 GB/s (GPU+CPU) |
|---|---:|---:|---:|
| Baseline layout (`Q3_K` LM + `Q4_K` dense + double-read FP32 GDN) | 1.728 GB | **29.5 tok/s** | **36.7 tok/s** |
| Lossless optimized (Router `Q8_0`, single-pass FP16 GDN, fused HC/MoE) | 1.525 GB | **33.4 tok/s** | **41.6 tok/s** |
| + HC `Q4_K` + Dynamic Top-P (avg 5.5 experts) | 1.385 GB | **36.8 tok/s** | **45.8 tok/s** |
| + Speculative Verify (`T=4`, DFlash2 229 MiB draft, `a=3.0` accepted) | 0.810 GB | **63.0 tok/s** | **78.3 tok/s** |

### Prefill Ceiling (512–1024 tokens)
- **Compute floor**: `~3.0B` active params → `6.0 GFLOP/tok`. At `0.5 × (1.88 + 0.93) = 1.40 TFLOPS` combined GPU+AMX → **~233 tok/s**.
- **NVMe streaming floor** (cold experts): at `1.75 GB/s` contiguous (`~0.70 MiB/exp`), fetching 48 misses/layer (`1.34 GB`) takes `0.77 s` → **~665 tok/s** on 512 tokens (compute-bound once NVMe is overlapped with GPU + AMX!).
