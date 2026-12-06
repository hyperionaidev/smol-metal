# Shrink GPU time and SSD bytes together

None of the three researched directions reaches 10 tok/s by itself. The most plausible route combines three changes. First, **cut GPU time from ~110 ms to ≤70 ms per token** by making the expert kernels faster and dropping to top-7 routing. Second, **cut SSD bytes on the critical path from ~100 MB to ~15-20 MB per token**. That takes a larger expert cache of ~3.2 GB, cache-conditioned routing ("Cache-Prior"), and skipping the low-share misses that remain. Cache-Prior can be built as a dynamic term added to Inkling's existing selection bias. Third, **light loop-aware pruning and speculative decoding come later**, as refinements. Exact decode cannot get there. At ~0.5 GB/s, 100 MB of misses costs 200 ms on its own, and even a perfectly tuned 1 GB/s SSD with free compute would cap decode at 10 tok/s. Pruning to fit in RAM removes the I/O but not the compute, so it still stalls near 9 tok/s on today's kernels. It also has a steep, hidden quality cost: a sub-5 GB Inkling-2-Mini prune keeps its perplexity but drops GSM8K to 22% ([MAPLE](https://huggingface.co/AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF)). Speculative decoding breaks even at best here, because the 2 GiB cache already captures most of the expert reuse between consecutive tokens. My estimate for the combined plan is **~8-12 tok/s (central ~10) at roughly +3-5% perplexity**. That estimate rests on unmeasured assumptions, so the first experiments are the three measurements that make or break it: a GPU-time breakdown, an in-engine sweep of Cache-Prior strength × cache size, and a sweep of SSD read concurrency (queue depth).

## Exact decode caps near 5 tok/s, and the GPU caps everything near 9

The per-token budget explains why no single lever is enough. Today's ~333 ms per token splits into **~200 ms of SSD reads** (100 MB at 0.5 GB/s), **~110 ms of GPU work** and **~23 ms of other host-side time**. Ten tokens per second allows 100 ms in total. Without quality loss, the only lever on the SSD side is effective bandwidth, and 100 MB per token at 1 GB/s already consumes the whole budget. A better eviction policy has little room left. Your cache hits 86% against a Belady (offline-optimal) ceiling of 91.7%, so even a perfect policy only cuts misses from 14% to 8.3%, about −41% of bytes. Published multi-signal policies such as HOBBIT's recover only 4.7-8.7% of the miss penalty over LRU ([HOBBIT](https://arxiv.org/html/2411.01433v2)). **Any ≥10 tok/s plan therefore trades some quality for bytes, and it must also shrink GPU time**, because 110 ms of compute alone caps decode at ~9.1 tok/s.

Your own measurements suggest where the GPU time goes. Exact decode spends ~110 ms of GPU time on 384 expert visits (48 layer visits × top-8). Skipping every non-resident expert computes ~86% of those visits and runs at 10.7 tok/s, which is ≤93 ms per token in total. That is almost exactly 110 × 0.86 ≈ 95 ms. The two points fit a model in which **nearly all GPU time is expert work, at ~0.29 ms per expert visit**. Each expert is ~2 MB, so that rate is an effective ~7 GB/s, roughly **10x below the M1's ~68 GB/s memory bus**. The bandwidth floor for the ~0.8 GB of active expert weights plus the non-expert weights is on the order of 20-25 ms per token (my arithmetic).

A competent implementation can do much better. streamlx runs a 4-bit Inkling-2-Mini, which reads roughly twice our bytes per token, fully resident at **18.5 tok/s plain decode on an M4 MacBook Air** ([streamlx](https://github.com/srcterm/streamlx)). One alternative explanation also deserves a test. Flash-MoE found that **SSD DMA slowed the GPU by 73%** on unified memory ([Flash-MoE](https://github.com/Anemll/flash-moe)), so part of the 110 ms may be contention, not kernel inefficiency. Either way, the GPU number is not fixed. It is the cheapest large lever, and it is also the one every ≥10 tok/s plan depends on.

The GPU levers stack in a clear order:

- **Fused expert kernels.** One dispatch for all eight experts' gate and up projections, with fused SwiGLU, then one dispatch for down. Fewer CPU-GPU syncs per token, which also attacks the 23 ms of host time.
- **Fewer experts computed.** Your measured top-7 costs +1.3% perplexity and removes 12.5% of expert visits, taking ~110 ms to ~96 ms. Adaptive top-k, which skips a low-weight expert when its gate is below β times the top expert's, gave 1.2-1.27x on Mixtral at "negligible" average loss, with more damage on math ([Lu et al.](https://arxiv.org/html/2402.14800v2)).
- **Fewer loop passes (wildcard).** Thinking Machines published a research variant that runs 1 or 2 loop passes ([HF blog](https://huggingface.co/blog/inkling2mini)). Two passes would cut 48 visits to 36, removing 25% of both GPU time and expert bytes. Cutting pass 3 on the standard checkpoint is untested and probably costly, but it takes an hour to measure.

| Budget line for 10 tok/s | Today | Target | Main levers |
|---|---|---|---|
| GPU compute | ~110 ms | ≤70 ms | Fused expert kernels, top-7 or adaptive k, fewer syncs |
| SSD reads on critical path | ~200 ms (100 MB) | ≤20 ms (~10-20 MB) | Bigger cache, Cache-Prior routing, skip low-share misses, parallel reads |
| Host / other | ~23 ms | ≤10 ms | One command buffer per token, GPU-side residency lookup |

## Cache-aware routing buys the most bytes per point of perplexity

The offloading literature mostly targets GPU HBM fed from host DRAM over PCIe at 16-32 GB/s. Most of its gains come from overlapping transfers with compute, and those gains disappear when the link is a ~0.5 GB/s SSD that is busy all the time. Prefetching illustrates the problem. HOBBIT predicts next-layer top-1 experts with ~96% accuracy yet gains only **~1.05x in decode** ([HOBBIT](https://arxiv.org/html/2411.01433v2)). Flash-MoE's F_RDADVISE prefetch netted 0%, and its temporal expert prediction cost −18% ([Flash-MoE](https://github.com/Anemll/flash-moe)). Both match your result that next-layer prefetch caught 63.5% of misses but ran slower. Prefetch changes when bytes move, not how many, and a 2.4 ms lead time is shorter than a single 4-5 ms read.

The techniques that actually remove bytes change which experts run:

- **Mixed precision on a miss.** HOBBIT loads an int4 or int2 copy of less important missed experts, at ≤1% accuracy loss ([HOBBIT](https://arxiv.org/html/2411.01433v2)).
- **Bit-sliced experts.** SliceMoE runs non-critical experts on their most-significant-bit slice only. Its hardware model, ~1.25 GB/s UFS flash with 1.8-3.6 GB expert caches, is the closest published match to this machine, and it reports **up to 1.81x decode** ([SliceMoE](https://arxiv.org/html/2512.12990v3)).
- **Cache-conditional routing.** This has the strongest evidence of the three ([Skliar et al.](https://arxiv.org/html/2412.00099v2)), detailed below.

Cache-Prior works as follows. It adds λ·Δavg to the router logits of cached experts, re-ranks, and takes the output weights from the *unmodified* logits. In the paper's tests the cache held half the experts. Cache-Prior with a 1% perplexity budget **beat the Belady-optimal cache bound on every model except Phi-3.5-MoE**. Fine-grained models tolerated it best: DeepSeek-V2-Lite (top-6) went from a 28% to a **7% miss rate at ~0.1% perplexity cost**, and expert lifetime rose from 19 to 76 tokens. On phones, where flash reads dominate, throughput scaled almost linearly with hit rate, beating LRU by more than 2x ([Skliar et al.](https://arxiv.org/html/2412.00099v2)).

Cache-Prior fits this engine unusually well. Inkling already routes with a selection bias. If that bias works as it does in DeepSeek-V3-style routers, affecting which experts are selected but not their weights, then Cache-Prior is simply a per-token edit of that vector: `bias_eff = bias + λ·resident_mask`, keeping the weights from the unbiased sigmoid scores. That edit differs from your current skip mode in one important way. A missed expert is *replaced* by the next-ranked resident expert instead of being dropped and renormalized. This matters because your skip curve shows that dropping the high-share misses is what costs most: +1.2% at 4 tok/s but +95% at 10.7 tok/s.

The paper's tested regime implies a second change: **enlarge the cache from 2 GiB to ~3.1-3.4 GB**. That is the expert budget left inside a 4.0-4.5 GB engine footprint, and it makes the cache hold about half of the 3,072 experts instead of about a third. In a looped model the bias should also reward cross-pass reuse automatically, since passes 2 and 3 of layers 6-17 can select experts that pass 1 already loaded. That is an inference I have not seen tested.

I/O engineering is the zero-quality-cost complement. Apple's LLM in a Flash sustained **~1.25 GiB/s on 32 KiB random reads using 32 threads** on an M1 Max ([LLM in a Flash](https://arxiv.org/html/2312.11514v3)). Your 2 MB random reads at 0.4-0.6 GB/s therefore look queue-depth-limited, not SSD-limited. A base M1 SSD will have a lower ceiling than the M1 Max, and that ceiling is unmeasured. Flash-MoE's lessons transfer directly ([Flash-MoE](https://github.com/Anemll/flash-moe)):

- Explicit pread was **5x faster than mmap**.
- It splits each expert read into page-aligned parallel chunks (`--cache-io-split`).
- F_NOCACHE helped slightly.
- Its "trust the OS page cache" result came from a 48 GB machine. With 8 GB, our explicit cache is likely still right.

The other ideas in LLM in a Flash do not transfer. Its neuron-level predictors depend on ReLU sparsity that SwiGLU experts lack. Its "windowing" is our LRU cache. Its row-column bundling is already achieved, because each expert is one contiguous 2 MB read.

**Estimates (mine, derived from the cited results):**

- Cache-Prior alone halves misses (to ~50 MB per token) at well under +1% perplexity, for **~4.5-5 tok/s**.
- The full Direction 2 stack reaches **~6-7.5 tok/s at an estimated +2-4%**. That stack is a ~3.2 GB cache, Cache-Prior, skipping the remaining misses whose gate share is under ~10%, and reads tuned for queue depth. It leaves ~15-25 MB of misses per token.
- Direction 2 is capped below ~9 tok/s until the GPU work above lands.

**Effort (my estimates):**

- Cache-Prior: 2-3 days, including a GPU-resident residency bitmap so routing needs no CPU round-trip.
- Cache resize: hours.
- Queue-depth sweep: half a day.
- SliceMoE-style bit slicing: weeks, plus a requantization source. HOBBIT-style duplicate low-bit copies do not fit here, because our experts are already 1.6-2.5 bits and a second copy is not small.

**Risks:**

- SliceMoE reports that Cache-Prior's **accuracy "collapses" when pushed into the <5% miss-rate regime** ([SliceMoE](https://arxiv.org/html/2512.12990v3)), which is exactly where this plan must operate. That is why λ alone cannot carry the load, and the bigger cache and skipped low-share misses must share it.
- No paper tests Cache-Prior on a sigmoid top-8 router with a selection bias.
- A larger cache raises the risk of memory pressure on an 8 GB machine.
- Concurrent DMA can inflate GPU time.

## Pruning to fit RAM deletes I/O, not compute, and taxes knowledge

REAP is the reference method ([REAP](https://arxiv.org/html/2510.13999)). It scores each expert by the mean, over the tokens routed to it, of gate value × output norm, then drops the lowest-scoring experts without retraining. On 128-expert top-8 models, **25% pruning is near-lossless on generative tasks**. At 50%, coding largely holds (Qwen3-30B Eval+ 0.814 → 0.780) but multiple-choice knowledge collapses (0.721 → 0.503). The row that matters most for us is REAP's combination of 50% pruning with 2-bit weights: **Eval+ 28.6 against 77.6 at 4-bit**. Its authors conclude that quantization beats pruning down to 4 bits ([REAP](https://arxiv.org/html/2510.13999)).

Inkling-family evidence is worse than the Qwen numbers:

- Big Inkling "routes very uniformly, so it is only lightly prunable". Its REAP builds cost **+3.0% perplexity at 25% and +22.2% at 50%** ([pipenetwork](https://huggingface.co/pipenetwork/Inkling-MLX-REAP25-4bit)).
- For Inkling-2-Mini, the MAPLE 64- and 56-expert IQ2_XXS builds land at **4.85 and 4.39 GB**, close to our size target. Their perplexity is only slightly above the unpruned IQ2_XXS (30.0 vs 28.5), yet **GSM8K falls from ~81% to 22%**. The authors report that **pruning below 64 experts collapsed routing under 3-pass looping** ([MAPLE](https://huggingface.co/AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF)).
- LA-REAP's loop-aware 64-expert prune shows that aggregating saliency across the three passes beats pooled REAP on KLD. At a matched ~8.5 GB, however, the **unpruned 128-expert IQ2_XXS scored 33.5% on MMLU-Pro against ~18% for the pruned 4-bit model** ([LA-REAP](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF)).

Merging is worse than pruning on fine-grained models. HC-SMoE at 50% scored a WildBench of 0.008 on Qwen3-30B, a failure the REAP authors attribute to "functional subspace collapse" ([REAP](https://arxiv.org/html/2510.13999)). From a ~2-bit GGUF, merging would also add a second round of quantization error.

Size math settles what pruning can buy. At ~2.05 MB per expert, 64 experts per layer needs ~3.15 GB, plus ~0.9 GB of non-expert weights, so **~4.05 GB fully resident**. That fits, and it removes every SSD read. But pruning leaves compute unchanged: every token still runs top-8 over 48 visits. It is also quality-expensive. Sigmoid top-8 routing over the survivors keeps 384 visits per token, so **a fully resident 64-expert model runs at ~9 tok/s on today's kernels and only beats 10 once the GPU work lands** (~13-16 tok/s at 55-65 ms, my estimate). LExI makes the same observation: expert pruning by itself yields little speedup ([LExI](https://arxiv.org/pdf/2509.02753)).

The more useful configuration is a **25% loop-aware prune to 96 experts** (~4.7 GB of experts). It does not fit in RAM, but a 3.2 GB cache would then cover ~68% of the remaining experts, against ~34% today. The cost on big Inkling was about +3% perplexity. Pruning and Cache-Prior share one implementation primitive: pruning sets an expert's selection bias to −∞, and Cache-Prior adds +λ. Static pruning is therefore the context-blind limit of cache-aware routing. That explains why it costs more quality per byte saved than a cache that tracks expert lifetimes of tens of tokens.

Mixed-bit allocation helps quality more than speed. Profiled hot/cold allocation (Q8 or Q4 hot, Q2 cold) closed most of the gap from uniform Q2 to Q4 on a 256-expert model ([Alderson](https://martinalderson.com/posts/expert-aware-quantisation/)). No source validates cold experts below 2 bits. Locally we can only keep or downgrade bits, but the original checkpoint ships **NVFP4 routed experts** in layers 0-19 ([rafax DSpark notes](https://raw.githubusercontent.com/rafax/spec-dec-train/main/docs/dspark.md)). A custom GGUF is therefore possible, built on a larger machine: drop the least salient 25%, keep hot experts at IQ2-class and cold ones at IQ1_S.

**Effort (my estimates):**

- Collecting REAP and MAN statistics needs only what the engine already computes: top-k indices, gates, and the norms of the selected experts' outputs.
- Masking needs no file rewrite.
- 0.5M tokens of calibration should take ~3-7 hours on the M1.
- Slicing the GGUF along the expert dimension needs no requantization.
- Total: 1-2 weeks.

Router knowledge distillation is the published fix for routing drift after pruning, at ~2 GPU-hours for Qwen3-30B ([Router KD](https://arxiv.org/html/2603.02217v1)). It needs backpropagation, so it is impractical on this machine.

**Risks:**

- **Calibration domain dominates.** C4-only calibration collapsed REAP's coding accuracy, in some models to 0% ([REAP](https://arxiv.org/html/2510.13999)).
- **Perplexity hides the damage**, as MAPLE shows.
- No pruning results exist for an Inkling-2-Mini build below ~2 bits per weight.

## Speculative decoding adds expert bytes instead of amortizing them

On an MoE, a verify pass over k+1 tokens needs the union of their experts. Consecutive tokens share only 44-50% of their experts on 128-expert top-8 models, so **8 tokens touch ~3.5x the experts of one** ([Lan](https://arxiv.org/abs/2610.34440)). The decisive measurement for a cached engine comes from SpecFit. With a 48-slot expert cache, **EAGLE-3 moved 15-48% more expert transfers per output token than plain decoding**, and vanilla EAGLE-3 ran at 0.90x of plain decoding without a cache ([SpecFit](https://arxiv.org/html/2610.15417)). The reason is that an LRU cache already captures consecutive-token reuse sequentially, so batching accepted tokens saves almost no SSD bytes, while rejected positions add bytes.

Systems built for offloading do reach 1.3-2.5x over plain decoding: SpecFit, BigMoMo, DraftExpert, S2-MoE and CCAMoE. They get there only by co-designing the drafter, a cost-aware verify subset and prefetching, and they run over PCIe or ~4 GB/s phone flash ([BigMoMo](https://arxiv.org/html/2609.14643); [DraftExpert](https://arxiv.org/html/2607.24434v1); [CCAMoE](https://arxiv.org/html/2611.28550)). Apple-specific evidence points the same way. Flash-MoE's MTP speculation broke even because "MoE I/O scales per token" ([Flash-MoE](https://github.com/Anemll/flash-moe)). Even fully in memory on an M4 Max, plain decoding beat a real draft model on 33 of 37 MT-Bench prompts in llama.cpp Metal ([Lan](https://arxiv.org/abs/2610.34440)).

Inkling's own drafter is a modest fit. Inkling-2-Mini ships a 3-layer DSpark block drafter: **0.636 GB in BF16, 0.40 GB as Q8_0**. It conditions on target features from visits 5, 23, 41 and the final norm ([rafax](https://raw.githubusercontent.com/rafax/spec-dec-train/main/docs/dspark.md); [Unsloth README](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/dspark/README.md)). Per-position acceptance at T=1.0 falls from **~0.6 to 0.33 to 0.19** ([HF hill-climb blog](https://huggingface.co/blog/inkling-2-mini-inference-hillclimb)). Even on a B200 the speedup is only 1.11-1.24x ([Unsloth guide](https://unsloth.ai/docs/models/inkling-2-mini)). On two RTX 3060s, users reported DSpark *slower* than plain decoding ([llama.cpp PR #32218](https://github.com/ggml-org/llama.cpp/pull/32218)).

Modeling our engine with today's IO-dominated step time gives:

- Exact DSpark at k=1-2: **~2.5-3.5 tok/s**, against 3.0 today.
- Using your skip mode as a self-drafter loses outright, at 1.9-2.9 tok/s. Each draft token costs ~93 ms, and the skip-all mode matches exact top-1 only 65.9% of the time.
- The drafter's ~0.4-0.5 GB would also come out of the expert cache, about 20% of it, which raises the miss rate.

Draft-free methods are the exception for repetitive workloads. SuffixDecoding reaches **5.3x on agentic SQL and 2.5x on SWE-Bench** but trails EAGLE on chat ([SuffixDecoding](https://arxiv.org/html/2411.04975v3)). Repetitive text also reuses more experts within a verify pass ([Lan](https://arxiv.org/abs/2610.34440)).

Speculative decoding becomes relevant again only after Directions 1 and 2 have made the engine GPU-bound. It then pays off only if a large share of per-token GPU time is fixed cost that verification amortizes: the LM head over 201,024 tokens (~463M parameters at hidden size 2,304), attention, dispatch and syncs. It does not pay off if expert kernels dominate, as the 0.29 ms-per-visit fit suggests they do.

**Effort (my estimates):**

- A batched verify path plus rollback: truncate the KV pointer, size the sliding-window ring at window + k_max, and replay the buffered inputs for any short-conv state, as ReplaySSM does ([NVIDIA ReplaySSM](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)). About 1-2 weeks.
- DSpark integration on top: another 1-2 weeks.

## A ranked plan puts kernels and cache-aware routing first

| Rank | Lever | Est. effect on this M1 | Est. quality cost | Effort | Main risk |
|---|---|---|---|---|---|
| 1 | Expert-kernel fusion, single command buffer, GPU-side residency | GPU ~110 → 60-80 ms | None | 1-3 weeks | The ~7 GB/s effective rate may be DMA contention rather than kernel inefficiency |
| 2 | 3.2 GB cache + Cache-Prior on selection bias + skip remaining misses under ~10% share | ~100 → 15-25 MB/token | +2-4% ppl (est.) | ~1 week | Accuracy collapse below 5% misses; untested on sigmoid routers |
| 3 | Top-7 or adaptive top-k | −12.5% GPU time and bytes | +1.3% ppl (measured, top-7) | Hours | Math-heavy text degrades first |
| 4 | Parallel page-aligned reads with F_NOCACHE | Up to ~2x read bandwidth (unmeasured) | None | Half a day | Base-M1 SSD ceiling unknown |
| 5 | 25% loop-aware REAP prune | Cache coverage ~34% → ~68% | ~+3% ppl (big-Inkling analogue) | 1-2 weeks | Calibration-domain sensitivity |
| 6 | Prompt-lookup or suffix drafting, gated on a match | Large on code and RAG, ~0 on chat | None | 1-2 weeks | Needs the verify and rollback path |
| 7 | DSpark speculative decoding | ≤1.2x once GPU-bound; <1x today | None | 2-4 weeks | Costs ~20% of cache RAM |
| — | 50% prune, merging, sub-2-bit cold experts, neuron predictors, CPU expert compute, prefetch while bandwidth-bound | Not recommended | Large, or no gain | — | — |

Ranks 1-4 together are the plan. If they land at GPU 65-80 ms, 15-20 MB of misses read at 0.5-1 GB/s (15-40 ms), and ≤10 ms of host time, decode reaches **~8.5-12 tok/s, centered near 10**. The quality cost should come in around +3-5% perplexity. These estimates do not simply add, and they must be checked with KLD and top-1 agreement against exact decode, not perplexity alone. Your skip-curve modes reached 92.8% top-1 agreement at +1.2% perplexity and 89.8% at +8%, which suggests a gate of **≥90% top-1 agreement, ≤+5% perplexity, and no collapse on small GSM8K and code slices**. Rank 5 is the reserve if Cache-Prior hits SliceMoE's accuracy cliff. Prefetch deserves a retry only once bytes per token fall below bandwidth × GPU time, using a lookahead of 2-3 layers. HOBBIT measured ~90% top-1 accuracy at that distance ([HOBBIT](https://arxiv.org/html/2411.01433v2)).

Three experiments come first:

1. **GPU attribution (1-2 days).** Capture Metal timestamps per kernel family with I/O disabled, then repeat with SSD reads running concurrently. This measures ms per expert visit, effective GB/s, the LM head's share, sync cost, and the contention penalty. Run a one-hour probe that drops pass 3 at the same time. If expert mat-vec runs below ~30 GB/s effective, write the fused kernel.
2. **In-engine sweep: Cache-Prior strength × cache size × top-k.** Sweep λ ∈ {0, 0.25, 0.5, 1.0} on the sigmoid selection scores, cache sizes {2.0, 2.6, 3.2 GB} and top-k {8, 7}. Log MB per token, tok/s, perplexity, KLD and top-1 agreement on held-out text from your use domain, and plot every point against the existing skip curve. Collect REAP and MAN statistics per pass at the same time, essentially free. Success means **≤25 MB per token at ≤+3% perplexity**.
3. **SSD queue-depth sweep (half a day).** Split each 2 MB read into 2-8 page-aligned chunks at queue depths 1-32 with pread and F_NOCACHE. This sets the bandwidth term for every estimate above.

## Conclusion

The binding constraint moves. Today the SSD dominates, but the moment bytes per token fall to ~20 MB the GPU is the wall, and the two measured operating points imply that its 110 ms is mostly expert kernels running an order of magnitude below the memory bus. That makes kernel engineering a precondition for 10 tok/s, not polish. The selection-bias vector turns out to be the single control surface for the byte side. A bias of −∞ gives static pruning, and +λ on resident experts gives cache-aware routing. Seen that way, the research says the adaptive end of that dial is cheaper in quality per byte than the static end.

The negative results so far, slower prefetch and break-even speculative decoding, are not verdicts on those techniques. They depend on the regime: both fail while the SSD is saturated, and both deserve a second look once the plan above leaves bandwidth idle.
