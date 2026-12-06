# Flash/SSD weight streaming and MoE expert offloading: techniques that reduce bytes read per token

Context for the "Inferences" bullets (from the assignment, not from external sources): Inkling-2-Mini, 26.4B MoE, 5.4B active, 48 layer visits/token, 128 experts/layer, top-8 sigmoid routing, experts ~1.5-2.4 MB at 1.6-2.5 bits, ~6.3 GB of experts in total. Apple M1, 8 GB unified memory, custom Metal engine. Random 2 MB uncached reads take 4-5 ms (~0.4-0.6 GB/s); sequential reads ~0.8-1 GB/s. A 2 GiB expert cache hits ~86% of the time (Belady optimum 91.7%). Expert reads are ~100 MB/token, giving ~3 tok/s exact; GPU compute is ~110 ms/token. Back-of-envelope: 48 x 8 = 384 expert visits/token; at 14% misses that is ~54 misses x ~1.9 MB ≈ 100 MB. At 0.5 GB/s, that is ~200 ms of I/O per token on top of ~110 ms of compute.

---

## Q1. Apple "LLM in a Flash": what it does, its numbers and hardware, and which ideas transfer to MoE experts

### Takeaway
LLM in a Flash gets its 4-5x (CPU) and 20-25x (GPU) speedups by not reading most FFN neurons: low-rank predictors exploit ReLU sparsity of 90-97%, and a sliding window keeps recently used neurons resident. Raising the read chunk size with row-column bundling gives a smaller gain (1.25 → 2.25 GB/s). For an MoE engine that already reads whole experts, the transferable parts are the I/O engineering: large chunks, many parallel reads, F_NOCACHE, and preallocated slot memory. The "windowing" idea is the same as an LRU expert cache. Neuron-level sparsity prediction inside experts would need ReLU-style sparsity that SwiGLU experts do not have.

### Cited Findings
- **Setup.** Hardware: M1 Max with a 1 TB SSD, M2 Ultra with a 2 TB SSD, and a Linux box with a 24 GB RTX 4090 (bf16). About 50% of model size was kept in DRAM for OPT, Falcon, Persimmon and Llama 2, and ~65% for Phi-2. — [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Flash throughput (M1 Max).** A 1 GiB sequential read exceeds 6 GiB/s. Sparse random reads drop to ~1.25 GiB/s. Random reads of ≥32 KiB across multiple threads sustain usable throughput, and the implementation uses 32 threads. — [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Row-column bundling.** Each up-projection column is stored next to its matching down-projection row, which doubles the chunk size (32 KiB for fp32 OPT, 35.5 KiB for Falcon). Throughput rises from 1.25 to 2.25 GB/s, and OPT-6.7B I/O latency falls from 164 to 87 ms. — [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Negative result.** Bundling by co-activation ("closest friends") made things worse, because highly active neurons were loaded redundantly. — [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Ablation, OPT-6.7B fp16 on M1 Max (Table 2, flash→DRAM bytes / I/O latency):**
  - Naive: 13.4 GB / 2196 ms
  - + predictor: 6.7 GB / 1090 ms
  - + windowing: 0.9 GB / 738 ms
  - + windowing, hybrid: 0.2 GB / 164 ms
  - + bundling: 0.2 GB / 87 ms
  - Source: [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Windowing.** The window is the last 4-5 tokens. It cuts per-token new-neuron loads from ~10% to 2.4% of FFN neurons. — [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Low-rank predictors.**
  - OPT: rank 128 for most layers and 1024 for the last 4; average rank ~240, under 2.4% of non-embedding weights.
  - Error rates: ~5% false negatives and ~7% false positives. Predictors activate 2-3x more neurons than actually fire.
  - Sparsity exploited: OPT FFN ~97%, relufied Falcon ~95%, FATReLU Llama 2 ~90%.
  - Source: [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Quality cost.**
  - OPT: ArcEasy 66.1→66.2, HellaSwag 50.3→49.8.
  - Falcon-7B (relufied): ArcEasy 72.52→71.51, HellaSwag 54.17→52.28.
  - Llama 2 7B MMLU: 41.8 base, 38.96 after sparsification, 38.63 with predictors.
  - Phi-2 MMLU: ~57 → 54.3 after relufication → ~52 with predictors.
  - Source: [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **End-to-end per-token latency (Table 3, naive → all techniques).**
  - OPT-6.7B: CPU 3182 → 669 ms (~4.8x); Metal on M1 Max 2389 → 565 ms (~4.2x); Metal on M2 Ultra 2270 → 305 ms (~7.4x); RTX 4090 2218 → 84 ms (~26x), or 60 ms with speculative decoding.
  - Llama 2 7B, CPU: 3095 → 994 ms (~3.1x).
  - Phi-2, CPU: 1287 → 546 ms (~2.4x).
  - The abstract says "up to 4x CPU / 20x GPU"; the discussion says "4-5x / 20-25x".
  - Source: [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Memory management is a real cost.** OPT fp32 on M1 Max spends ~105 ms on flash loads plus ~57 ms on memory management per token. Their fixes:
  - Preallocate per-layer matrices.
  - Delete a neuron by overwriting it with the last row.
  - Insert new neurons by appending.
  - Source: [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Page cache.** Benchmarks bypass the OS cache with `F_NOCACHE` via `fcntl()` plus `purge` on macOS, or DirectIO on Linux. The rationale: with a rolling access pattern the OS cache hit rate is near zero and the cache adds DRAM pressure. — [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)
- **Speculative decoding** combined with the flash method gave ~1.4x, versus 1.58x for plain speculative decoding (λ=4). — [arXiv 2312.11514v3](https://arxiv.org/html/2312.11514v3)

### Inferences
- **Our random-read figure is far below Apple's measurement.** Our 0.4-0.6 GB/s for 2 MB random reads is well under the paper's 1.25 GiB/s for *32 KiB* random reads on M1 Max (32 threads). That gap suggests we may be queue-depth limited rather than at the SSD ceiling.
  - Base M1 8 GB machines usually have 256 GB SSDs with fewer NAND channels, so the absolute ceiling is lower than M1 Max.
  - Even so, issuing 8+ concurrent preads per expert batch (each 2 MB expert split into ~256 KB-1 MB page-aligned pieces) is worth benchmarking before any algorithmic change. Flash-MoE's `--cache-io-split` (see Q4) does exactly this.
  - We have not measured our ceiling at QD8-32. This is the cheapest possible win.
- **Bundling is already done.** A whole expert is one contiguous ~2 MB chunk, which is far above the 32 KiB knee. Keep each expert's gate, up and down tensors contiguous in one file region.
- **Windowing is our LRU cache.** The paper's insight that the window should cover the last k tokens matches the expert-reuse data in the cache-conditional routing paper (Q3): average expert lifetime is 5-76 tokens.
- **Neuron-level predictors do not transfer to SwiGLU experts at 1.6-2.5 bits.** They depend on ReLU sparsity, and the Llama 2 / Phi-2 rows show a 3-5 point MMLU cost just from making non-ReLU models sparse. Low-bit packed rows are also too small to read individually.
- **Memory-management overhead is worth checking.** It cost 35-57 ms/token in their implementation, so our slot allocation and copy path is worth auditing too.

### Gaps
- The paper has no MoE experiments.
- There are no numbers for base-M1 (non-Max) SSDs.
- No published chunk-size-vs-throughput curve for 256 GB M1 SSDs was found.

---

## Q2. MoE offloading systems: reported tok/s, speedups, hardware, quality impact, and whether they help when the storage link is bandwidth-bound

### Takeaway
Most of these systems are GPU-HBM ↔ host-DRAM over PCIe (16-32 GB/s), not flash. Their wins come from overlapping transfers with compute or computing on the CPU where the weights already sit. Those wins largely vanish when every miss must come off a ~0.5 GB/s SSD and CPU and GPU share one DRAM.

The techniques that actually cut bytes are:
- Mixed-precision loading on a miss (HOBBIT, SliceMoE)
- Skipping or substituting low-weight experts (HOBBIT, AdapMoE, BuddyMoE, cache-conditional routing)
- Better cache policy (HOBBIT's multidimensional policy gives single-digit-% miss-penalty gains)

Prefetching helps only when there is idle bandwidth. That matches our measured result: pre-gating made us slower.

### Cited Findings

**HOBBIT** (Nov 2024, arXiv 2411.01433), the closest match to our situation.
- **Hardware.** RTX 4090 (PCIe 4.0, 256 GB host RAM) and Jetson AGX Orin (32 GB unified). A Samsung 980 PRO NVMe at ~3 GB/s is mentioned. The paper is inconsistent about whether experts are loaded from SSD or from CPU RAM. — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- **Mechanism.** On a miss, a low-precision copy of a less important expert is loaded instead of the full one: fp16→int4 on the 4090, int8→int2 on the Jetson. Up to 4x loading speedup. The high- and low-precision caches are separate GPU caches, and all precisions are stored. — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- **Selection rule.** The score is the sum of gating weights of the experts ranked above this one. The top-1 expert is always high precision.
  - Mixtral thresholds: T1=0.6 (above it → low precision) and T2=0.9 (above it → skip).
  - Resulting split: 67% high precision, 30% low precision, 3% skipped.
  - Source: [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- **Quality.**
  - Mixtral GSM8K 0.52→0.51; Phi-MoE GSM8K 0.83→0.82 (fp16+int4) and 0.83 unchanged (int8+int2). The paper claims ≤1% accuracy loss.
  - Motivation data: skipping 10% of experts raises perplexity by more than 1%, while quantizing under 20% of experts keeps the drop under 1%.
  - Source: [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- **Speedups (batch 1 decode).**
  - Jetson vs llama.cpp: 13.0x (Mixtral) and 18.9x (Phi-MoE).
  - Jetson vs MoE-Infinity: 3.64x and 9.93x.
  - 4090 vs MoE-Offloading: 3.21x and 3.29x.
  - 4090 vs MoE-Infinity: 2.30x and 3.92x.
  - 4090+CPU vs Fiddler: 0.99x and 1.46x.
  - Dynamic precision loading alone: 1.19-1.57x.
  - Absolute tok/s appear only in figures.
  - Source: [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- **Prefetch.** Next-layer top-1 prediction is ~96% accurate (~90% at 2-3 layers ahead), yet decode gain was only ~1.05x with int4 and prefill gain ~10%. — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- **Cache policy.** LRU + LFU + LHU (least high-precision-frequently-used) + FLD (farthest layer distance). It cuts miss penalty by 4.69-8.68% vs LRU and 2.13-4.19% vs LFU; sequence-level LFU adds +4.5% hit ratio. — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- **Not open source.** A 2026 paper (MatMoE) had to simulate HOBBIT because no code was released. — [arXiv 2611.01704](https://arxiv.org/pdf/2611.01704)

**Fiddler** (CPU computes missing experts)
- A survey lists an 8.20x tok/s speedup vs Mixtral-Offloading. — [MoE inference survey](https://arxiv.org/html/2412.14219v2)
- A later paper reports Fiddler at ~2.4 tok/s in one configuration. — [search summary of arXiv 2512.16473](https://arxiv.org/pdf/2512.16473)
- HOBBIT is roughly tied with it on Mixtral (0.99x) and 1.46x faster on Phi-MoE. — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- Hardware: discrete GPU + CPU with experts in host DRAM.

**DAOP** (Jan 2025, data-aware offloading plus predictive pre-calculation on CPU): reports an average 35.4% improvement over Fiddler. — [arXiv 2501.10375](https://arxiv.org/html/2501.10375)

**MoE-Infinity** (activation-aware caching and prefetch)
- The survey lists 1.96x and 4.53x latency improvements in different tables. — [MoE inference survey](https://arxiv.org/html/2412.14219v2)
- An independent head-to-head measured it at only 0.69 tok/s decode, vs AdapMoE at 3.13 tok/s, on the same setup. — [search summary of arXiv 2512.16473 / related](https://arxiv.org/pdf/2512.16473)
- HOBBIT beats it by 2.3-9.9x. — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)

**AdapMoE** (Aug 2024; adaptive sensitivity-based gating that activates fewer experts when safe, plus prefetch and cache management): the combined techniques give 1.36x. — [arXiv 2408.10284](https://arxiv.org/pdf/2408.10284)

**ProMoE** (trained predictor for prefetching): the survey lists 1.16x over LRU caching. — [MoE inference survey](https://arxiv.org/html/2412.14219v2)

**PowerInfer-2** (June 2024; neuron-cluster level, phones)
- TurboSparse-Mixtral-47B at 11.68 tok/s on a OnePlus 12 (UFS 4.0, 24 GB RAM).
- Up to 29.2x vs state-of-the-art frameworks (the project page says "up to 22x").
- It relies on a ReLU-sparsified ("TurboSparse") model, i.e. retraining. — [arXiv 2406.06282](https://arxiv.org/abs/2406.06282v2); [powerinfer.ai/v2](https://powerinfer.ai/v2/)

**SliceMoE** (Dec 2025; flash-tier, simulated mobile NPU)
- Each expert is split into MSB and LSB bit slices that are cached independently. Critical experts use MSB+LSB; non-critical experts run on MSB only.
- MSB slices are kept under LRU; LSB slices are evicted soon after use.
- The miss-rate target is <5% for DRAM–flash deployment, where existing methods sit above 10%.
- Hardware model: LPDDR4 (~104 Gbps, ~8 GB) and UFS 3.1 flash at ~10 Gbps (~1.25 GB/s, i.e. similar order to our SSD). Expert-only cache budgets of 1.8, 2.4 and 3.6 GB.
- Results: up to 1.81x decode speedup and 2.37x energy reduction on DeepSeek-V2-Lite; 1.64x and 2.85x on Qwen1.5-MoE-A2.7B, both vs a Cache-Prior high-bit baseline.
- Accuracy is reported only as "near high-bit / Pareto front". The 2-bit low-precision perplexity rows are mixed (DeepSeek 10.18 vs 9.46 baseline; Qwen 10.85 vs 11.51).
- Source: [arXiv 2512.12990](https://arxiv.org/html/2512.12990v3)

**OD-MoE** (Dec 2025): on-demand expert loading for cacheless edge-distributed inference. Found in search; numbers not extracted. — [arXiv 2512.03927](https://arxiv.org/html/2512.03927)

**Cross-system caveat.** Headline multipliers are each measured against that paper's own baseline, so they are not comparable across rows. A survey notes that expert loading can be >80% of inference time in offloading setups. — [MoE inference survey](https://arxiv.org/pdf/2412.14219); [HOBBIT search summary](https://www.arxiv.org/abs/2411.01433)

### Inferences
- **What helps when the link is bandwidth-bound:**
  - Mixed-precision on miss (HOBBIT, SliceMoE)
  - Skipping (HOBBIT's T2, AdapMoE)
  - Cache-aware routing (Q3)
  - Cache policy tuning, but only a few %. Our 86% vs Belady 91.7% gap means a perfect policy would cut misses from 14% to 8.3%, ≈ -41% bytes. HOBBIT-class policies recover only ~5-9% of miss penalty.
- **What does not help:** prefetching (MoE-Infinity, ProMoE, Pre-gated) in a link-saturated regime. HOBBIT itself saw ~1.05x decode gain from 96%-accurate prefetch. Prefetch only shifts *when* bytes are read, and our SSD is busy all the time.
- **Fiddler/DAOP's win comes from not moving weights over PCIe.** On unified memory the weights must come off SSD whichever processor computes, so the CPU path saves no bytes (see Q3d).
- **The HOBBIT split implies a large byte cut.** Mapped to our case, ~30% low precision at ¼ the bytes plus ~3% skipped would cut miss bytes by ~25-30%, if the same importance distribution holds for top-8 sigmoid routing.
  - Our routing is finer-grained: with 8 experts, many carry <10% share. A larger fraction would likely qualify, consistent with our own data (skip <10% share costs only +1.2% ppl).
- **SliceMoE is the most hardware-similar paper** (UFS ~1.25 GB/s, ~8 GB DRAM, 1.8-3.6 GB expert cache). Its MSB/LSB design avoids HOBBIT's duplicate storage, which matters at 8 GB RAM.

### Gaps
- **Systems not verified in this session's sources:** Pre-gated MoE (ISCA 2024), EdgeMoE (arXiv 2308.14352), MoE-Lightning, Klotski, SwapMoE, ExpertFlow and MoE-Gen.
  - My background knowledge (not verified here, do not cite without checking): Pre-gated MoE requires fine-tuning the router to select next-layer experts. MoE-Lightning and MoE-Gen target high-throughput batched offline inference, which is irrelevant to batch-1 decode. EdgeMoE stores experts at per-expert bit widths chosen by sensitivity and preloads predicted experts on phones.
- Absolute tok/s for HOBBIT, and Fiddler's own paper numbers, were not extracted.
- No system paper reports results on Apple-silicon SSD/unified memory.

---

## Q3. Byte-reducing techniques: (a) low-bit resident copies, (b) substitution with a cached expert, (c) adaptive top-k / skipping, (d) CPU compute of missing experts

### Takeaway
For our case, the strongest published evidence is for **cache-aware routing / substitution**: re-rank toward cached experts, training-free. It roughly halves miss rate at ~0.1-3% perplexity cost, and with a 1% perplexity budget it beats the Belady bound on most models tested. Next is **mixed precision on miss** (HOBBIT, SliceMoE): ≤1% accuracy loss on Mixtral/Phi-MoE. Dynamic skipping alone costs more quality for the same saving.

The CPU-compute option (d) saves no bytes on unified memory.

### Cited Findings

**(b) Substitution / cache-conditional routing**

*Cache-Conditional Experts* (Skliar et al., Qualcomm, Nov 2024 / v2 June 2025, TMLR):
- **Methods** (all training-free):
  - Max-Rank: promote cached experts within the top-M ranks, always keeping the top-J.
  - Cumsum-threshold.
  - Cache-Prior: add λ·Δavg to cached experts' router logits, re-rank, and take output weights from the *unmodified* logits.
  - Source: [arXiv 2412.00099](https://arxiv.org/html/2412.00099v2)
- **Results.** Cache-Prior Pareto-dominates pruning, Max-Rank and Cumsum on WikiText. With a 1% perplexity budget it beats the optimal (Belady) cache bound for all models except Phi-3.5-MoE; with 5% it beats the bound on every model. — [arXiv 2412.00099](https://arxiv.org/html/2412.00099v2)
- **Miss rates** (λ=0.5, cache holding half the experts, original → Cache-Prior):
  - Qwen1.5-MoE: 35% → 16%
  - DeepSeek-V2-Lite: 28% → 7%
  - Phi-3.5-MoE: 22% → 9%
  - Mixtral: 40% → 21%
  - Expert lifetime rises 19→76 tokens on DeepSeek.
  - Source: [arXiv 2412.00099](https://arxiv.org/html/2412.00099v2)
- **Cost of halving the miss rate:** ~0.5% perplexity (Qwen), ~2.9% (Mixtral, coarse top-2), ~0.1% (DeepSeek, fine-grained top-6). MMLU/GSM8K change <0.1%. Fine-grained models with more active experts tolerate swaps better. — [arXiv 2412.00099](https://arxiv.org/html/2412.00099v2)
- **Device results:** >2x vs LRU on Snapdragon Android phones (12 GB and 16 GB) running Qwen1.5-MoE 4-bit/8-bit on CPU llama.cpp with mlock. Throughput is near-linear in hit rate because flash reads dominate. Softmax routers only; top-8 and sigmoid routers were not tested. — [arXiv 2412.00099](https://arxiv.org/html/2412.00099v2)

*BuddyMoE* (Nov 2025):
- Offline co-activation profiling picks "buddy" experts, and a CPU-resident expert is replaced by a GPU-resident buddy.
- Gates: a token-entropy gate forbids replacement when routing is peaked; a batch-level gate skips replacement when too many experts are CPU-resident.
- Results (DeepSeek-V2-Lite, A100 + llama.cpp CUDA, ARC-E/C average):
  - Cache rate 0.75: 0.735 → 0.695 accuracy (-5.4%) for +7.4% tok/s.
  - Cache rate 0.375: 0.645 accuracy for +10.3% tok/s.
  - Random replacement collapses to 0.55, or 0.16 at low cache rates.
- Sensitive to hyperparameters: ρ=4 drops accuracy to 0.54. The abstract's "negligible loss" conflicts with its own tables.
- Source: [arXiv 2511.10054](https://arxiv.org/html/2511.10054v1)

*SliceMoE's assessment of these routing methods:* Cache-Prior's accuracy "collapses" when pushed to the <5% miss-rate regime, and Cumsum is too expensive. — [arXiv 2512.12990](https://arxiv.org/html/2512.12990v3)

*Other substitution approaches found in search, numbers not extracted:*
- SMoE (Aug 2025): substitutes low-importance experts with similar resident ones on edge devices. A third-party summary claims ~48% decode latency cut, unverified. — [arXiv 2508.18983](https://arxiv.org/html/2508.18983v3)
- SPICE (2026): substitutes shared expert + low-rank expert surrogate (LoRE) for low-confidence misses. — [arXiv 2608.21240](https://arxiv.org/pdf/2608.21240)

**(a) Low-bit resident or low-bit-on-miss copies**
- HOBBIT: fp16→int4 or int8→int2 copies, loaded for experts beyond cumulative gate 0.6; ≤1% accuracy loss and 1.19-1.57x from this mechanism alone (details in Q2). — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- SliceMoE: an MSB-only execution path for non-critical experts, with no duplicate storage; up to 1.81x decode on a UFS-flash model. — [arXiv 2512.12990](https://arxiv.org/html/2512.12990v3)
- HOBBIT's duplicate storage is cited as a memory-duplication drawback. — [arXiv 2512.12990](https://arxiv.org/html/2512.12990v3)
- MatMoE (2026): "Matryoshka MoE with dynamic mixed-precision quantization" claims lower latency than HOBBIT (simulated). Numbers not extracted. — [arXiv 2611.01704](https://arxiv.org/pdf/2611.01704)

**(c) Adaptive top-k / skipping**
- *Not All Experts are Equal* (Lu et al., ACL 2024, Mixtral): skip the 2nd expert when its weight is below β × the top expert's weight.
  - 1.20x speedup at 6 experts and 1.27x at 4; up to 1.33x combined with pruning.
  - "Negligible" average drop, with more degradation on math (GSM8K).
  - Source: [arXiv 2402.14800](https://arxiv.org/html/2402.14800v2)
- *AdaMoE* (null experts) and *top-p routing* require training/fine-tuning. Top-p's threshold cannot be set directly from a compute budget. — [arXiv 2406.13233](https://arxiv.org/pdf/2406.13233); [search summary](https://arxiv.org/html/2611.36514)
- *RScale* (2026): a training-free output correction applied on top of dynamic skipping (including top-p), reaching 1.59x throughput at concurrency 32. — [arXiv 2611.36514](https://arxiv.org/html/2611.36514)
- *"Post-Trained MoE Can Skip Half Experts via Self-Distillation"* (2026) found in search, numbers not extracted. — [arXiv 2605.18643](https://arxiv.org/pdf/2605.18643)
- HOBBIT's own motivation data: skipping 10% of experts gives >1% perplexity increase, vs <1% for quantizing <20% of experts. So at equal bytes saved, quantize-on-miss beats skip. — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- AdapMoE (sensitivity-based adaptive gating + prefetch + cache): 1.36x combined. — [arXiv 2408.10284](https://arxiv.org/pdf/2408.10284)

**(d) CPU computes missing experts**
- Fiddler: 8.2x vs Mixtral-Offloading on a PCIe GPU system. The win is avoiding weight transfer over PCIe. — [MoE inference survey](https://arxiv.org/html/2412.14219v2)
- DAOP: +35.4% over Fiddler. — [arXiv 2501.10375](https://arxiv.org/html/2501.10375)
- Flash-MoE on Apple silicon found mmap'd expert files **5x slower** than explicit pread, because of per-page fault overhead on cold data. — [Anemll/flash-moe](https://github.com/Anemll/flash-moe)

### Inferences
- **Rank of approaches for our case, by expected bytes saved per unit quality:**
  1. Cache-Prior-style re-ranking toward resident experts.
  2. Low-bit/MSB-only execution for misses with low routing share.
  3. Plain skip with renormalization (our current method).
  - Our measured skip curve (+1.2% ppl for 4 tok/s) is consistent with HOBBIT's ">1% ppl for skipping 10%".
- **Cache-Prior differs from our skip in one way:** a missed low-share expert is *replaced by the next-ranked resident expert*, rather than dropped and renormalized. Output weights come from the original logits. With 128 experts and top-8, there are usually several resident experts just below the cutoff.
  - The paper's finding that fine-grained models tolerate this best (DeepSeek ~0.1% ppl for 28%→7% misses) is the best evidence that our top-8-of-128 model should tolerate it well.
  - Untested on sigmoid routers. Apply the bias to the sigmoid scores before top-k, and keep the weights from the unbiased scores.
- **Rough byte math.** If re-ranking cut our miss rate from 14% to ~6-7%, as on DeepSeek, expert bytes would fall from ~100 MB to ~45-50 MB per token, ≈ 6-7 tok/s at current I/O speed. Adding skip/low-bit for the remaining low-share misses could plausibly approach the 10.7 tok/s "skip all misses" ceiling at much lower perplexity than +95%.
  - The 10 tok/s target also requires compute below ~100 ms/token. Measured compute is 110 ms, so compute work is also needed unless I/O fully overlaps.
- **A "tiny resident low-bit copy" (option a) is not tiny for us.** Our experts are already 1.6-2.5 bits. A 1-bit copy of all ~6.3 GB of experts would be ~2.5-4 GB, which does not fit alongside the 2 GiB cache on 8 GB.
  - More viable: SliceMoE-style bit-slicing, i.e. re-quantize so the first slice is a usable ~1-bit expert and the remainder is a residual. A miss on a low-share expert then reads only the MSB slice (~½ the bytes).
  - Alternative: SPICE-style low-rank surrogates, small rank-r factors kept resident for all experts. A rank-16 surrogate would be on the order of tens of KB per expert. That size is an estimate; it depends on Inkling's d_model and d_ff.
- **CPU compute (d) is pointless for bytes.** On unified memory both CPU and GPU must first get the bytes off the SSD. At best it adds compute parallelism, and the mmap path is measured 5x slower than pread on Apple silicon.

### Gaps
- No paper tests cache-aware routing or mixed-precision-on-miss on **sigmoid top-8** routers (DeepSeek-V3-style) or at sub-2-bit base precision.
- No perplexity-vs-miss-rate numbers for Cache-Prior at specific λ were extracted; they are only in the paper's figures.
- I did not find Pre-gated MoE or EdgeMoE quality numbers in this session.

---

## Q4. Apple-silicon / Metal / MLX work on MoE offloading and flash streaming, and measured numbers

### Takeaway
There is an active 2025-2026 ecosystem of SSD expert-streaming engines on Macs. Flash-MoE, a pure C/Metal engine, is the most rigorous about what works and what fails on unified memory. Its key lessons:
- pread with parallel page-aligned splits beats mmap by 5x.
- A custom Metal LRU cache was *slower* than relying on the OS page cache (+38% when removed).
- Prefetch (F_RDADVISE) and temporal expert prediction were net zero or negative, because SSD DMA slowed the GPU by 73% on unified memory.

All published numbers are on 32-128 GB Macs with fast SSDs (≈3-17 GB/s). Nothing comparable exists for 8 GB M1.

### Cited Findings

**Flash-MoE** (original by danveloper on M3 Max 48 GB, 1 TB SSD at 17.5 GB/s measured; ANEMLL fork on M5 Max 128 GB)
- **Model:** Qwen3.5-397B-A17B, 512 experts, K=4 + shared expert.
- **Results by expert format (M5 Max):**

  | Expert format | Expert size | Decode | PPL | Expert I/O |
  |---|---|---|---|---|
  | Q3 GGUF | 5.44 MB | 12.9 tok/s | 3.81 | 27 ms/tok |
  | 4-bit MLX | 6.75 MB | 9.5 tok/s | 3.64 | 45 ms/tok |
  | 2-bit MLX | 3.75 MB | 14.5 tok/s | 5.71 (+57%) | 21 ms/tok |

- **Original M3 Max results:** 4-bit 3.90-4.36 tok/s; 2-bit 5.74, peaking at 7.05 with a warm cache.
- **Quality note:** 2-bit experts "break JSON/tool calling".
- Source: [Anemll/flash-moe](https://github.com/Anemll/flash-moe)
- **I/O engineering:**
  - Parallel pread via GCD.
  - `--cache-io-split N` fans each expert read into page-aligned chunks to raise SSD throughput.
  - F_NOCACHE gave +3% (2-bit only).
  - "Trust the OS": the page cache (~35 GB) hit ~71%.
  - Removing a Metal LRU cache gave +38%. A malloc cache and an LZ4-compressed cache were also slower; LZ4 was -13%.
  - Source: [Anemll/flash-moe](https://github.com/Anemll/flash-moe)
- **Failed ideas:**
  - mmap: 5x slower.
  - F_RDADVISE prefetch: net 0%, because SSD DMA slowed the GPU by 73% (unified memory).
  - Temporal expert prediction: -18% (25% hit rate, wasted bandwidth).
  - MLP routing predictor: 31% accuracy.
  - Spin-poll GPU wait: -23% (thermal).
  - MTP speculative decoding: break-even, because "MoE I/O scales per token".
  - Source: [Anemll/flash-moe](https://github.com/Anemll/flash-moe)

**streamlx** (MLX, M4 MacBook Air 32 GB)
- Routed experts live on SSD and are read in parallel directly into pool slots while resident experts compute.
- An MTP draft head pipelines several tokens "one layer apart" to overlap reads; it falls back to plain decoding when slower.
- Output is exact (token-for-token) with greedy decoding.
- **Inkling-2-Mini oQ4e (16 GB checkpoint, fully resident in a 12.8 GiB pool):** 18-26 tok/s decode, 194 tok/s prefill. 18.5 plain → 26 with draft head → 45 with lookup drafts on copy-heavy output. Decode falls from 19 tok/s at 4k context to 8 tok/s at 128k.
- **Streaming cases:**
  - Qwen3.8-Flash-Next (99 GB, 16-18 GiB pool): 5.5-7.1 tok/s.
  - DeepSeek-V4.1-Flash (343 GB, 9.8 GiB pool): 1.7-1.8 tok/s.
  - Inkling-2-Small oQ2e (181 GB): 1.5-1.7 tok/s.
- Summary: "A larger-than-RAM model is bound by the drive."
- Source: [srcterm/streamlx](https://github.com/srcterm/streamlx)

**Other Mac streaming projects** (self-reported, not independently verified):
- ssd-moe/deepseek-v4-flash-mlx: ~100B MoE on 48 GB at ~4.5-5 tok/s, SSD-bound. — [GitHub](https://github.com/ssd-moe/deepseek-v4-flash-mlx)
- SlotStream: 125B MoE on M5 Pro 48 GB at ~12 tok/s warm (12.8 with MTP). — [modelfit.io](https://modelfit.io/blog/slotstream-125b-on-48gb-mac/)
- mlx-flash: inconsistent claims. — [szibis/mlx-flash](https://github.com/szibis/mlx-flash)
- The mlx-lm feature request for expert streaming is issue #1438. — [ml-explore/mlx-lm#1438](https://github.com/ml-explore/mlx-lm/issues/1438)

**llama.cpp on Macs**
- A discussion proposing expert-aware SSD streaming cites Ollama running qwen3:30b-a3b at **1.7 tok/s on an M1 MacBook Pro 16 GB**. It projects ~6.3 tok/s with streaming (an estimate, not a measurement) and an 11.4x per-layer I/O reduction (263 → 31 MB). — [llama.cpp discussion #27149](https://github.com/ggml-org/llama.cpp/discussions/27149)
- Feature request for a two-tier GPU+RAM expert cache with pluggable eviction. — [llama.cpp #20757](https://github.com/ggml-org/llama.cpp/issues/20757)
- A blog reports 17.3 tok/s for Qwen3.5-35B-A3B UD-IQ3_XXS, CPU-only, mmap, on a 16 GB Mac mini M4, with zero swap (secondhand). — [maloyan.xyz](https://maloyan.xyz/blog/running-qwen-locally-mac-mini-m4)
- On Macs, `--n-cpu-moe` mainly frees Metal working-set budget; it does not reduce bytes. — [aliteq.com](https://aliteq.com/n-cpu-moe-llama-cpp-what-it-actually-does)

### Inferences
- **Do not add a prefetch stream that competes with the GPU.** Flash-MoE's -73% GPU slowdown from SSD DMA on unified memory, and break-even MTP, line up with our observation that pre-gating made us slower. On M1, I/O and GPU share the same DRAM bandwidth.
  - Their evidence that MTP is break-even for streaming MoE also argues against expecting speculative decoding to solve the I/O bound. streamlx's pipelined drafts help mainly through overlap, on a much faster SSD.
- **Our explicit cache may be the right choice, but A/B it.** Flash-MoE's "trust the OS" result came on a 48 GB machine with ~35-42 GB free for the page cache. With 8 GB, the OS page cache cannot be large, and our explicit 2 GiB GPU cache plus F_NOCACHE is probably right. Still worth an A/B: shrink the Metal cache and let the page cache hold compressed/raw experts.
- **Reference ceiling for Inkling-2-Mini fully resident:** ~18.5 tok/s plain decode on M4 Air 32 GB (MLX, 4-bit). An M1 at ~68 GB/s memory bandwidth with 1.6-2.5-bit experts would be lower, but this bounds expectations.
- **The 10 tok/s target needs both levers.** The only Mac result near 10+ tok/s for streaming MoE (Flash-MoE) uses a ~17.5 GB/s SSD, ≈30x ours, so at our bandwidth bytes/token must drop by roughly an order of magnitude. The quality-trading levers in Q3 (cache-aware re-ranking plus low-bit/skip for low-share misses) are therefore essential, alongside I/O parallelism tuning (cache-io-split-style concurrent reads, F_NOCACHE).

### Gaps
- No measured numbers exist for any 20-30B MoE on an **8 GB** Mac with SSD streaming. The closest is the 1.7 tok/s Ollama figure on a 16 GB M1.
- No benchmark of `--n-cpu-moe` on Apple silicon was found.
- No SSD throughput vs queue-depth/chunk-size curve for base-M1 256 GB SSDs was found.
- Most Mac project numbers are self-reported READMEs.
