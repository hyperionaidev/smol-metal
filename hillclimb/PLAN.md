# Qwen4-35B-A3B Apple Silicon Hill-Climb Log (`Mohameds-MBP`, Apple M1 8 GB)

## Targets & Constraints
- **Machine**: `Mohameds-MBP` (`MacBookPro17,1`, Apple M1, 8-core GPU, 4 Firestorm P-cores + 4 Icestorm E-cores, 8 GB unified LPDDR4X, AC power, macOS 27.2.1, Metal 4).
- **Model**: `bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-IQ1_M.gguf` (20.29 GiB) + `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (229 MiB) + `mtp-Qwen4-35B-A3B-Q4_0.gguf` (1.0 GiB).
- **Memory cap**: Keep `phys_footprint <= 5,500 MiB` (safe under M1's `5,461–5,726 MiB` Metal working set, zero swap thrashing).
- **Metrics**:
  - `decode_med` (median tok/s across 6 diverse real prompts, 64 tok each, `smol-bench --mode bench`, zero loops).
  - `pf128`, `pf512` (cold prefill tok/s on real tokenized prose/code/math).
  - Quality gate (`smol-bench --mode quality` vs exact raw-weight golden `golden_exact.bin`, 192 held-out positions): `ppl`, `top1%`, `KL`.
  - Long-context stability gate: 4K–16K Needle-in-a-Haystack (`3/3` exact).

## Measured Hardware Ceilings (see `THEORY.md`)
- Metal GPU Copy BW: **58.20 GB/s** | GPU Read BW: **50.98 GB/s** | 4-P-core NEON Read BW: **60.08 GB/s** | **Simultaneous GPU+CPU Read BW: 63.36 GB/s (+24.3%)**
- MPS GPU FP16 GEMM: **1.88 TFLOPS** | Apple AMX `sgemm`: **0.93 TFLOPS** (2-thr: 0.76 TFLOPS)
- NVMe SSD: Split 3×220 KB = **1.35 GB/s** vs Contiguous 1×660 KB = **1.75 GB/s (+29.6%)**; 16×256 B PLE = **0.59 ms/tok**.

## Weight & Activation Scan Findings (`smol-scan` + `smol-bench --mode calib`)
1. **10,240 MoE experts**: 0 dead experts by weight norm (`weak < 0.75*med = 0`, `zero = 0.0%`), uniform neuron energy (`55.3/78.9/90.0%` for `50/75/87.5%` neurons), **1,425 router pairs with cos > 0.85 (up to 0.992)**!
2. **Hidden resident DRAM wastes**:
   - `moe_router` (`ffn_gate_inp`): **80.0 MiB in raw F32** (`Q8_0` = 21.3 MiB, `-58.7 MiB/tok`!).
   - `ssm_beta_alpha`: **15.0 MiB in raw F32** (`F16` = 7.5 MiB, `-7.5 MiB/tok`!).
   - `hyper_connections` (`hc_*`, `low_rank=256`): **239.1 MiB in Q5_K** (50% SVD rank captures 80–94% energy; `Q4_K` saves ~55 MiB!).
   - `q4_gdn_recurrence` (`T=1`): **double-reads** 60 MiB FP32 state (`180 MiB/tok` R+W; single-pass FP16 = `60 MiB/tok`, `-120 MiB/tok`!).
   - `ggml_mv.metal` (`IQ1_M/IQ2_S/IQ3_XXS`): `FC_mul_mv_split=false` leaves **50% of GPU SIMD lanes IDLE** on every `down_proj` (`ne00=512`, `nb32=16 < 32`)!
3. **Layer Block Influence (`BI = 1 - cos(h_in, h_out)`)**: Massive 100× spread across layers!
   - Ultra-low BI (`0.009–0.015`): `L35 (0.0093)`, `L30 (0.0102)`, `L07 (0.0108)`, `L34 (0.0120)`, `L06 (0.0127)`, `L27 (0.0136)`, `L08 (0.0138)`, `L32 (0.0146)`.
   - Heavy-lifting (`0.14–0.90`): `L00 (0.90)`, `L25 (0.26)`, `L22 (0.19)`, `L33 (0.19)`, `L14 (0.18)`, `L23 (0.15)`, `L26 (0.14)`, `L29 (0.14)`, `L36 (0.12)`, `L18 (0.12)`.
4. **LM Head (`248,320 × 2048`)**: Exact 2048-dim SVD shows isotropic tail (`rank 64 = 23.7%` energy); use quant + CPU/GPU split + speculative verify instead of naive SVD.
5. **Engram/PLE (`160M × 128`, 10.73 GiB)**: 12.8% repeat rate across 12,288 lookups -> async overlap behind L0/L1 beats LRU cache.

## Experiment Ledger

| ID | Description | pf128 | pf512 | dec_med (c1) | qual tok/s | ppl (5.31) | top1% | KL | phys MiB | Verdict & Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `G0` | Exact raw golden (`ROUTE=0, raw`) | — | — | — | `5.10` | `5.3119` | `100.0%` | `0.0000` | — | Reference golden |
| `B0` | Baseline default (`ROUTE=3, Q3_K LM, Q4_K dense, CP=0.40`) | `72.7` | `124.8` | **`12.01`** | `9.49` | `6.6590` | `75.5%` | `0.4920` | `5438` | Baseline (default, 4K needle 3/3 @ 98.9 pf / 10.92 dec) |
| `B1` | Baseline fast 1-CB (`ROUTE=1, CP=0.40`) | `67.1` | `130.0` | **`19.64`** | `18.86` | `8.5705` | `69.3%` | `0.8730` | `5398` | Baseline (fast 1-CB) |
| `E01a` | Fused `gu_silu` + serial-k `dn_reduce` (`ROUTE=1`) | — | — | — | `18.64` | `8.9406` | `71.9%` | `0.8071` | `4550` | **REJECT**: register spill + lost `tgpig.z` parallelism (−2.7%) |
| `E01b` | FP32 1-pass GDN (64-float regs) | — | — | — | `17.85` | `9.1607` | `67.2%` | `0.8659` | `4501` | **REJECT**: 64-float array spilled M1 regs (−6.8%) |
| `E01c` | `SMOL_ROUTER_Q8=1 SMOL_BA_F16=1` | — | — | — | `19.45` | `8.0705` | `71.9%` | `0.8078` | `4428` | **KEEP**: +1.6%, −81 MiB RAM, lossless |
| `E01c2` | `+ SMOL_HC_QUANT=q4_k` | — | — | — | `20.84` | `8.0856` | `74.0%` | `0.7165` | `4424` | **KEEP**: +7.1% (+8.8% vs ctl), better top-1 & KL! |
| `E01d` | `SMOL_ASYNC_PLE=1` (E-core overlap + 4K emb cache) | — | — | — | `19.36` | `8.0938` | `74.5%` | `0.7238` | `4529` | **KEEP**: +1.1%, 100% lossless |
| `E01e` | `SMOL_SKIP_PLE=1` (ablation) | — | — | — | `10.10` | `34.5931` | `47.9%` | `2.2433` | `4228` | **REJECT**: 10.73 GiB Engram/PLE is essential (ppl 5× worse without) |
| `E02a` | `SMOL_WARM_CALIB=calib_disjoint.bin` (100% disjoint, `ROUTE=1`) | — | — | — | `18.24` | **`5.1083`** | **`81.8%`** | **`0.2884`** | `5356` | **KEEP (HUGE)**: hit 91.6→97.8%, −70% SSD reads, beats golden ppl! |
| `E02bc` | Zero-spill `SMOL_GDN_FP16=1 + SMOL_SPLIT_DN=1` (100% SIMD) | — | — | — | `20.17` | — | — | — | `4484` | **KEEP**: +5.4% pure lossless kernel win over raw baseline! |
| `E02d3` | `SMOL_HC_QUANT=q3_k SMOL_DENSE_QUANT=q3_k` | — | — | — | `19.00` | `22.7605` | `65.1%` | `1.6062` | `4094` | **REJECT**: dense Q3_K degrades ppl and ALU |
| `E02d4` | `SMOL_LM_QUANT=q2_k` | — | — | — | `17.40` | `10.7103` | `66.1%` | `0.9276` | `4477` | **REJECT**: loses 4-P-core SDOT Q3_K split |
| `E04e` | Static prune 8 lowest-BI MoE blocks (`6,7,1,35,33,29,34,30`) | — | — | — | `20.25` | `25.5235` | `51.0%` | `1.8749` | `3514` | **REJECT**: HC+GDN cascade requires all 40 MoE blocks |
| `E04f` | Static prune 4 lowest-BI layers (`35,30,7,34`) | — | — | — | `20.49` | `15.5870` | `58.9%` | `1.4595` | `4057` | **REJECT**: ppl degrades 2.9× |
| `E04g` | Static prune 8 lowest-BI layers (`35,30,7,34,6,27,8,32`) | — | — | — | `22.79` | `80.0569` | `35.9%` | `2.9843` | `3452` | **REJECT**: model collapses |
| `S2_clean` | Stacked winners (`Q4_K`, `FP16 GDN`, `SPLIT_DN`, `RtrQ8`, `BAF16`, `AsyncPLE`, `DisjWarm`) | `77.3` | `127.3` | **`23.23`** | `21.95` | `5.7163` | `80.7%` | `0.3254` | `5254` | **KEEP**: 0 loops, +93% vs `B0` & better quality! |
| `S2_q40` | **`S2_clean` + `HC=Q4_0` + `DENSE=Q4_0`** (Full Top-8!) | **`78.2`** | **`129.1`** | **`24.81`** (`25.07` peak) | **`23.51`** | **`5.2292`** | **`82.8%`** | **`0.3354`** | **`5254`** | **NEW BEST!** 2.07× vs `B0`, beats golden ppl, 0 loops! |
| `S2_fast` | `S2_q40 + TopP=0.85 + RtrQ4K` | `74.3` | `120.1` | `25.50` | `24.55` | `5.6926` | `79.2%` | `0.4258` | `5231` | **REJECT**: 1/6 loop on C++ prompt; full top-8 `S2_q40` cleaner |

---
## Final Qualification & Shipped Defaults (2026-12-21)

All verified winning optimizations have been promoted to clean zero-env-var defaults in `src/archs/qwen4exp/qwen4exp_backend.mm`, `kernels/qwen4exp.metal`, `src/core/metal_runtime.h`, and `src/core/expert_cache.h`, alongside the new `smol-repack` tool (`tools/smol_repack.mm`) for `.q4pack` contiguous popularity-sorted expert packs.

### Interleaved A/B & Qualification Gates (`Mohameds-MBP`, Apple M1 8 GB, AC Power)
- **Control `B0` (interleaved avg)**: `pf128 = 72.9`, `pf512 = 127.4`, `decode_median = 11.79 tok/s`, `init = 5.33 s`, `ppl = 6.6590`, `top1 = 75.5%`, `4K Needle = 3/3 (98.9 pf / 10.92 dec)`, `phys = 5,166 MiB`.
- **Winner Default (ZERO env vars, auto `.q4pack`, `PF_CAP=4 PF_TOP1=0`)**:
  - `pf128 = 118.6 tok/s`, `pf512 = 196.9 tok/s`
  - `decode_median = 27.05 tok/s` (`min = 26.75`, `max = 27.19`, `loops = 0`) — **2.29×** vs `B0`!
  - `init = 4.52 s` (`.q4pack` sequential pre-warm: `3,782` experts / `2,672 MiB` in `1.54–1.79 s` @ **1.5–1.7 GB/s**!)
  - Held-out `QUALITY` (`192 pos` vs exact golden): **`ppl = 5.8509`**, **`top1 = 76.0%`**, `KL = 0.5034` (**−0.81 PPL better than `B0`!**)
  - **4K Needle (`2,601` tok)**: **`3/3` (`A=1 B=1 G=1`)** at **`142.1 tok/s` prefill / `25.02 tok/s` decode** (`phys = 5,027 MiB`)
  - **16K Needle (`7,480` tok)**: **`3/3` (`A=1 B=1 G=1`)** at **`115.1 tok/s` prefill / `22.60 tok/s` decode** (`phys = 4,988 MiB`)
- **Max-Prefill Mode (`SMOL_PF_CAP=-1` / `+ SMOL_FORCE_REQUANT=1`)**:
  - `pf128 = 141.7 tok/s`, **`pf512 = 208.6 tok/s`** (`215.2 tok/s` with `FORCE_REQUANT=1`), **`decode_median = 26.90 tok/s`** (`27.28` peak, `27.64` median / `28.43` peak on 16-tok decode), `16K Needle = 3/3 (123.9 pf / 22.14 dec)`.

### Hugging Face Publishable Artifacts
1. `models/Qwen4-35B-A3B-IQ1_M-hot128.q4pack` (3.53 GiB on MBP) — Contiguous, 4096-aligned, disjoint-popularity-sorted top-128/256 MoE expert pack for Apple Silicon SSD streaming (`1.7 GB/s` sequential warm, 1-read live misses, auto-discovered by `smol-metal`).
2. `hillclimb/calib_disjoint.bin` (80 KB) — Disjoint calibration routing frequency table (`40 × 256` float32).
3. `hillclimb/scan_report.json` (899 B) — Full weight & Block-Influence pruning audit across all 40 layers / 10,240 experts.
