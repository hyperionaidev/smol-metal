# Speculative decoding for SSD-streamed MoE decode (Inkling-2-Mini on M1 8 GB)

Scope: whether speculative decoding (SD) amortizes expert IO in an offloaded MoE, measured expert-union growth, offloading results, Inkling-2 drafters (DSpark), self-speculation, draft-free methods, state rollback, and a speedup model for our engine. Dates are arXiv or post dates. Most 2026 MoE-SD papers are unreviewed preprints. Model-specific Inkling facts are kept separate from general findings.

---

## 1. SD for MoE in general: why verify cost grows with k, measured expert-union growth, offloading results

### Takeaway
On an MoE, a verify pass of k+1 tokens needs the union of their experts. Consecutive-token reuse is real (about 44-50% at n=2 on 128-expert top-8 models) but far from total: 5 tokens touch about 3x the experts of 1, and 8 tokens about 3.5x. When the engine already has an expert cache, SD adds expert bytes per committed token instead of saving them. With a cache, EAGLE-3 moves 15-48% more host-to-device (H2D) expert traffic per output token than autoregressive (AR) decoding. Offloading-specific systems get 1.3-2.5x over AR only by co-designing the draft, the verify subset, prefetching and the cache. Naive SD under offloading is sometimes slower than AR.

### Cited Findings
**Union growth and the reuse model**
- Lan (ReClan AI, 25 Oct 2026) gives an exact union model. The distinct experts for n consecutive tokens are U_l(n) = m·Σ_{j=1..n}(1−ρ_l(j)), where ρ is consecutive-token reuse. Under independent uniform routing, 1−ρ(j) = q^{j−1} with q = 1−m/N (the MoESD model of Huang et al. 2025). The verify pass "needs the experts of all k+1 verified tokens" — [Lan, arXiv 2610.34440](https://arxiv.org/abs/2610.34440)
- Measured next-token reuse ρ(2), layer mean on WikiText-103: OLMoE (64 experts, top-8) 0.363, Qwen3-30B-A3B (128 experts, top-8) 0.480, gpt-oss-20b (32 experts, top-4) 0.492. Uniform routing would give only 0.125, 0.0625 and 0.125. At n=9, ρ(9) is 0.762, 0.780 and 0.856 — [Lan](https://arxiv.org/abs/2610.34440)
- Elsewhere, next-token expert reuse is measured at 44-48% on Qwen3-30B-A3B (Zhang et al. 2026) and 0.444 in llama.cpp router traces (Suram 2026). Both are cited in [Lan](https://arxiv.org/abs/2610.34440)
- A deduplicating (dedup) kernel reads each distinct expert once per pass. At n=2 its share of per-slot bytes is ū(2) = 0.72-0.83, and at n=8 ū(8) = 0.36-0.62 (Table 1). So two tokens still request 72-83% of the bytes of two separate tokens — [Lan](https://arxiv.org/abs/2610.34440)
- EcoSpec (14 Jul 2026, 8×H200) measured average activated experts per layer at γ=4 (5 verified tokens), greedy:
  - Qwen3-235B-A22B: AR 8.0, EAGLE-3 23.7, EcoSpec 20.5.
  - GPT-OSS-120B: 4.0, 11.6 and 10.6.
  - DeepSeek-V3.1: AR 8.0, MTP 31.4.
  - Confidence-driven drafting causes "expert scattering." Speedups vs AR: EcoSpec 1.36× and EAGLE-3 1.22× on Qwen3. Mean acceptance length at γ=4 is 2.32-2.41.
  - Source: [EcoSpec, arXiv 2607.12696](https://arxiv.org/html/2607.12696)
- DraftExpert (Jul 2026) reports unique layer-experts touched at K=4 on DeepSeek-V2-Lite (64 experts, top-6): top-1 drafter 84, top-2 183, top-3 244 — [DraftExpert, arXiv 2607.24434](https://arxiv.org/html/2607.24434v1)

**Kernel and bandwidth subtlety (Apple-relevant)**
- On llama.cpp Metal (M4 Max, 546 GB/s), the per-slot expert kernel reaches 131-428 GB/s effective, while the dedup kernel moves its distinct bytes at only 65-219 GB/s. Their ratio r(n) is 0.37-0.59 at n=2 and 0.34-0.51 at n=8. The dedup kernel is faster only when ū(n) < r(n), which happens only from 5 to 8 tokens per pass, or never — [Lan](https://arxiv.org/abs/2610.34440)
- With a real draft model on llama.cpp Metal (in-memory, M4 Max), plain decoding was fastest on 33 of 37 held-out MT-Bench prompts — [Lan](https://arxiv.org/abs/2610.34440)
- The speedup condition is that drafting length k beats plain decoding iff V(k)−V(0) < (a+…+a^k)·V(0), where V is step time. The best k is a monotone "staircase" in acceptance a, and k=1 pays iff a > V(1)/V(0) − 1 — [Lan](https://arxiv.org/abs/2610.34440)

**Offloading results (experts in host RAM or flash)**
- SpecFit (11 Oct 2026): A100 PCIe 40 GB, experts in pinned host memory, Qwen3-30B-A3B-Instruct-2507 (128 experts, top-8), EAGLE-3 drafter.
  - H2D expert transfers per output token: summarization with no cache, AR 400.7 vs EAGLE-3 486.5; with a 48-slot cache, AR 49.7 vs EAGLE-3 73.4.
  - GSM8K with no cache: AR 398.2 vs EAGLE-3 345.7; with cache, 76.5 vs 92.7.
  - Vanilla EAGLE-3 runs at 0.90× AR on summarization without cache.
  - SpecFit's verify-subtree selection maximizes R̂(S)/T̂(S), with T̂ = b_|S| + β·(per-layer expert union). It reaches 8.27 tok/s vs AR 6.64 (summarization, cache) and 10.79 vs 6.53 (GSM8K). That is 1.72-1.97× over vanilla EAGLE-3 without cache, and 2.51× AR on an RTX 4090.
  - Source: [SpecFit, arXiv 2610.15417](https://arxiv.org/html/2610.15417)
- Prefetch-Steered Routing (2026) states that with exact routing, SD copies more expert bytes per committed token than AR — [arXiv 2610.34721](https://arxiv.org/pdf/2610.34721) (search-snippet level, not fully read)
- BigMoMo (Oct 2026): phones with UFS 4.x flash (about 4 GB/s generic), Qwen3-30B-A3B and others at Q4_0, small external drafters, tree D=2 and B=2 best.
  - Rejected draft nodes account for 82.1% of verify compute and 81.8% of expert-movement time.
  - Speedups: 4.83× vs on-demand AR offloading, 3.00× vs naive SD with on-demand loading, and 1.76× vs the best SD+offload baseline (SpecMoEOff, SP-MoE, MoE-SpAc).
  - Flash reads per output token: 131.5 by default vs 82.7 with co-activation-aware layout.
  - Expert pruning during verify is lossy: GSM8K −0.13 points.
  - Source: [BigMoMo, arXiv 2609.14643](https://arxiv.org/html/2609.14643)
- DraftExpert (Jul 2026): self-speculative, CPU→GPU (RTX 4090) and Flash→NPU (Snapdragon 8 Elite), DeepSeek-V2-Lite and Moonlight-16B.
  - AR 2.19 → 2.99 tok/s (1.36×) on DeepSeek CPU→GPU, and 10.18 → 15.47 tok/s (1.52×) on Flash→NPU. Average 1.45×.
  - Training-free shared+top-r self-drafting was slower than AR in every case (for example 1.19 vs 2.19 tok/s).
  - Source: [DraftExpert](https://arxiv.org/html/2607.24434v1)
- S2-MoE (Peking University, Aug 2026, in llama.cpp) says naive MoE SD "incurs excessive verification overhead and poor expert reuse." It uses routing-aware adaptive expansion, reuse-aware expert gating and a KV cache shared between draft and target. Reported: 1.3-5.3× on Jetson Orin and 1.2-2.9× on RTX 4090 over AR, about 2.0× on average — [S2-MoE, arXiv 2608.15018](https://arxiv.org/pdf/2608.15018)
- AcceptMoE reports 2.06× throughput under offloading on an RTX 5090, with verifier expert sets conditioned on cache residency — [arXiv 2608.02989](https://arxiv.org/pdf/2608.02989) (search-snippet level)

### Inferences
- In SpecFit's no-cache case, SD reduced transfers per token on GSM8K (dedup helps when nothing is cached). With a cache, SD increased them in both tasks. Our engine is the "with cache" case: 2 GiB at an 86% hit rate.
- This is expected. Within a verify pass, an LRU expert cache already captures the reuse between consecutive tokens. If token t loads expert e, token t+1 hits it sequentially. So batching accepted tokens saves almost no SSD bytes versus sequential decode, and rejected positions add bytes.
- SD then helps an IO-bound offloaded engine only by:
  1. amortizing non-IO per-token time (our about 110 ms of GPU time),
  2. raising SSD queue depth and read size,
  3. overlapping IO with compute,
  4. using draft routing as prefetch hints.
- Lan's Metal result also suggests the batched expert kernel on Apple GPUs may not move bytes efficiently at small n. Our own batched path should be measured at n=2-4, not only at ubatch 1024.

### Gaps
- No paper measures SD with experts streamed from a Mac SSD at about 0.5 GB/s, or on Apple Silicon with offload.
- "SpecMoEOff" and "MoE-SpAc" appear only as BigMoMo baselines. I did not read their own numbers.
- "Utility-driven SD for MoE" (Saxena et al. 2025) is known only via Lan's citation: it disables speculation online when a measured utility falls below 1. Its numbers were not retrieved.
- I did not retrieve per-paper results for "MoE-Spec", "Speculative MoE", AdaSpec or Cascade.

---

## 2. Inkling-2-Mini drafters: DSpark, the bundled block drafter, and llama.cpp support (model-specific)

### Takeaway
Inkling-2-Mini ships a 3-layer DSpark block drafter (`mtp.safetensors`, 317.9M parameters, BF16, 0.636 GB), not an MTP head. It is a DFlash-style block-parallel drafter with block size 8 (1 anchor + 7 proposals) and a low-rank GRU ("Markov RNN") head over drafted tokens. It conditions on four target features taken at loop visits [5, 23, 41, 48]. Measured acceptance at temperature 1.0 is about 0.6, 0.33 and 0.19 for positions 1-3, so depth 2-3 is the sweet spot. On fast GPUs it gives 1.11-1.4× over AR. Community llama.cpp reports on weak or multi-GPU setups show slowdowns.

### Cited Findings
**Architecture and config** (from `mtp_config`, as documented in a community MLX repo; the official HF card does not mention the drafter)
- `num_hidden_layers` 3: layers 0 and 2 local (window 1024), layer 1 global.
- `block_size` 8 (1 anchor + 7 proposals), `target_layer_ids` [5, 23, 41, 48], `markov_rank` 256, `markov_head_type` `rnn_hidden`.
- `intermediate_size` 9216, 24 query heads, 8 KV heads, head_dim 128, rope_theta 1e6.
- Drafter checkpoint: 0.636 GB BF16, 317.9M parameters.
- Source: [rafax/spec-dec-train docs/dspark.md](https://raw.githubusercontent.com/rafax/spec-dec-train/main/docs/dspark.md)

**Conditioning**
- The drafter taps the residual stream entering loop visits 5, 23 and 41, plus the final RMS-normed hidden (index 48). These are visit indices, not physical layers, because the model makes 48 visits over 24 layers.
- The four 2304-dimension features are concatenated to 9216 values, about 18 KB per token in BF16. Each drafter layer mixes them with a softmax over a [4,4] `fuse_weight`, then applies RMSNorm.
- Only context K/V enter the persistent drafter KV cache. Block queries attend to the context and bidirectionally within the block.
- The Markov head is a low-rank GRU with softcap 30.
- Source: [rafax docs/dspark.md](https://raw.githubusercontent.com/rafax/spec-dec-train/main/docs/dspark.md)

**Target layout and checkpoint**
- Hidden 2304, vocabulary 201,024 (200,058 unpadded), 24 physical layers. Looping uses core layers 6-17 for 3 passes, giving 48 visits.
- 20 of 24 layers are sliding-window (window 1024). Layers 5, 11, 17 and 23 are global, so 8 of 48 visits keep full KV.
- Routed experts are NVFP4 in layers 0-19 and MXFP8 in layers 20-23. The checkpoint is 19.53 GB.
- Source: [rafax](https://raw.githubusercontent.com/rafax/spec-dec-train/main/docs/dspark.md)
- The official card says 24 layers with the middle 12 looped 3×, 128 experts with top-8, 26.4B total, 3.4B active (about 5.4B effective with loops), a local/global hybrid and 1M context. It does not mention short-conv or recurrent state, or the drafter — [HF thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

**What DSpark is (general)**
- DSpark (DeepSeek, arXiv 2607.05147, Jul 2026) is "Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation." It extends DFlash block-parallel drafting with:
  - a Markov head: a low-rank logit bias W1·W2 on the previous block token, rank 256, with vanilla, gated and RNN variants;
  - a confidence head that predicts per-position acceptance, to decide how much of the block to verify.
- Pure block-parallel drafting loses acceptance toward the end of the block, and the Markov head restores the dependency between draft tokens.
- Sources: [vLLM Speculators DSpark docs](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/); [DSpark paper](https://arxiv.org/pdf/2607.05147) (not read in full)
- Inkling 2's DSpark uses the Markov-RNN variant and does not use the confidence head — reviewer ruixiang63 in [llama.cpp PR #32218](https://github.com/ggml-org/llama.cpp/pull/32218)

**Unsloth GGUF drafters**
- The drafters are converted from Inkling's own block drafter `mtp.safetensors`: 54 tensors, `general.architecture = dflash`.
- The Q8_0 file is 0.40 GB (worst relative RMSE 0.62% on 27 projections) and BF16 is 0.65 GB. The Markov head (`markov_w1`, `dspark_hidden_out`, `joint_proj`) stays BF16.
- Token embeddings and the LM head are not included; the drafter borrows them from the target. So it must span the same devices, and you should not pin it with `-devd`.
- Mainline-format variants are 0.50 GB (Q8_0) and 0.75 GB (BF16).
- `--spec-draft-n-max` is clamped to 7, and the first slot of each block is the last accepted token. `--mtp` and `draft-mtp` do not apply.
- Q8_0 accepts at the same rate as BF16 in their tests.
- Source: [unsloth dspark/README](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/dspark/README.md)

**Unsloth guide**
- Flags: `--model-draft dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99`.
- Depth 2 is fastest on their build "since the third draft token is rarely accepted." Their default uses the older DSpark module, and the newer llama.cpp DSpark implementation should use depth 3.
- B200 tg1024 results:

  | Build | Sampling | AR tok/s | With DSpark tok/s | Speedup |
  |---|---|---|---|---|
  | Previous (b12631) | Greedy | 77.5 | 96.1 | 1.24× |
  | New | Greedy | 99.9 | 117.3 | 1.17× |
  | Previous | T=1.0 | 69.8 | 79.0 | 1.13× |
  | New | T=1.0 | 86.9 | 96.6 | 1.11× |

- The `Mainline_Support` drafter gives 0.97-1.16× at depths 2-5.
- No acceptance rates are reported.
- Source: [Unsloth Inkling-2-Mini guide](https://unsloth.ai/docs/models/inkling-2-mini)

**HF hill-climb blog (RTX PRO 6000, 96 GB, about 1,469 GB/s)**
- vLLM: 157.0 → 190.6 tok/s single-user with DSpark. SGLang: 134-139 → 166.6 tok/s.
- Both engines force the draft count to block size − 1 = 7. vLLM rejects 3-6 drafts at startup.
- About 2.3 tokens per step at T=1.0. Per-position acceptance "falls from about 0.6 on the first draft to 0.33 and then 0.19."
- Probabilistic drafting beats greedy drafting by about 11% at T=1.0.
- Verifying 8 positions reads "roughly 40% of each layer's experts, compared with about 6% for plain decode." That lowers the bandwidth ceiling from about 256 to about 201 tok/s.
- Greedy outputs were byte-identical on 6 of 6 prompts.
- Source: [HF blog: Hill-climbing Inkling 2 Mini inference](https://huggingface.co/blog/inkling-2-mini-inference-hillclimb)

**llama.cpp support**
- PR #32218 (Inkling 2 DSpark speculator) merged 24 Nov 2026 and depends on the Inkling 2 base PR #32205. Mainline now reads a newer drafter format: unpadded `markov_w1` [256, 200058], an explicit `markov_w2`, and softmax-normalized `ctx_mix`. Padded-vocab Unsloth Q8_0 files (markov_w1 256×201024) are tracked in issue #33091.
- User reports in the PR thread:
  - 2× RTX 3060 split: acceptance 19-47%, mean accepted length 1.6-2.4, and slower with DSpark (24-28 vs 33-40 tok/s).
  - T4: about 28% of GPU time in MoE gather/copy; the user suggested an adaptive gate that disables drafting when acceptance is low.
  - No Metal results. ggerganov asked for Mac testing.
- DFlash2 support for Inkling-2-Mini is PR #33073 (merged).
- Sources: [llama.cpp PR #32218](https://github.com/ggml-org/llama.cpp/pull/32218); [unsloth README](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/dspark/README.md)

**Community retrained drafters** (model-card claims, not verified)
- AngelSpec DSpark: about 2.7× on H100 (468 vs 172 tok/s).
- archmag3: self-distilled DSpark.
- cubiculum: hot-31k-vocabulary GGUF, +6.3% on 32 prompts.
- Lanilen: Draft-Kit with an n-gram dictionary and a learned draft exit.
- intuit: Inkling-2-Mini-dspark.
- Source: [search results listing these HF repos](https://huggingface.co/Siddartha10/Inkling-2-Mini-AngelSpec-DSpark), [archmag3](https://huggingface.co/archmag3/Inkling-2-Mini-DSpark-drafter-selfdistill), [cubiculum](https://huggingface.co/cubiculum/Inkling-2-Mini-DSpark-hot31k-GGUF), [Lanilen](https://huggingface.co/Lanilen/Inkling-2-Mini-Draft-Kit)

### Inferences
- Expected accepted tokens per step at T=1.0, taking 0.6/0.33/0.19 as marginal per-position acceptance: k=1 → 1.60, k=2 → 1.93, k=3 → 2.12, k=7 → about 2.3, which matches the blog's 2.3.
  - Greedy acceptance is higher: Unsloth's greedy speedups beat its T=1 speedups. I found no greedy per-position numbers.
- The drafter costs one forward per block, not one per token. With 3 layers at hidden 2304 and 0.4 GB in Q8, it should take on the order of 5-15 ms on an M1 GPU (my estimate, not measured).
- To use it, our engine must:
  - export 4 × 2304 target features per token at visits 5, 23, 41 and the final norm;
  - keep the drafter's KV, where layer 1 is global (8 KV heads × 128 × 2 × BF16 = 4 KB per token);
  - share the embedding and LM head (the vocabulary is 201k).
- On 8 GB RAM, 0.4 GB of drafter weights plus about 0.1 GB of activations probably comes out of the expert cache. That raises the miss rate (see section 6).
- The blog's "about 40% vs 6% per layer" for 8 positions works out to about 51 of 128 experts per layer-visit. That is 6.4× the 1-token footprint, above Lan's 3.5× for Qwen3 at n=8.
  - The blog's accounting may count all 3 loop passes of a core layer. Treat 3.5-6.4× as the range for 8 positions on Inkling.

### Gaps
- I did not find an official Thinking Machines statement of DSpark acceptance or speedup. The official card is silent on the drafter.
- There are no per-position acceptance numbers for greedy decoding, by task (chat, code, RAG), or for the Q8 GGUF in llama.cpp.
- There are no Apple Metal or MLX tok/s numbers for DSpark: the rafax MLX repo publishes no results.
- I could not confirm the exact `ctx_mix` vs `fuse_weight` semantics in mainline.
- I did not read "incoai/Inkling-2-Mini-DFlash2" or the ISTA-DASLab GSQ-RCO drafter card.

---

## 3. Self-speculative decoding: layer skip, quantized drafts, expert-skipping and cache-only drafts

### Takeaway
Cache-resident-only drafting has been studied directly (CCAMoE, Nov 2026), and it is close to our "skip non-resident experts" mode. At 12.5% of experts resident it reaches a mean accepted length (MAL) of 2.28 per 8 proposals, and 4.75 at 31.25%. Under offloading, its gains come with heavy co-design: prefetching, a cost-aware draft length and CPU execution of missing experts. Training-free reduced-expert self-drafts (top-1 to top-3) accept only 22-46% and were slower than AR in DraftExpert's offload tests. A small trained per-layer draft expert raises acceptance to 84-87%.

### Cited Findings
- **CCAMoE** (USTC, 21 Nov 2026). Drafts use only GPU-resident experts: non-resident candidates are dropped after residency-biased top-k and the weights renormalized. The full router still emits hints for prefetch.
  - Qwen3-30B-A3B-Base probe with 8 proposals: 12.5% resident (16 of 128) → MAL 2.28; 31.25% resident (40 of 128) → MAL 4.75. Median verifier-route recall is 64-85%.
  - Full system on MT-Bench, RTX 4090, 12-24 GB: Qwen token acceptance 77.5-93.3% (MAL 1.33-2.83); DeepSeek-V2-Lite 70.2-91.6% (MAL 2.40-3.64).
  - The best fixed draft length grows with memory: Qwen K=1 → 3, DeepSeek K=2 → 6.
  - Prefetch cut verify latency at K=4 from 83.4 to 42.9 ms.
  - Speedups: 1.78-2.33× over the strongest baseline, 2.66-2.91× over eager CPU-GPU offloading, and 1.20-1.34× over KTransformers on an RTX 3080 with PCIe 3.
  - Rejected drafts' approximate KV is discarded; only target-computed KV for the accepted prefix is kept.
  - Source: [CCAMoE, arXiv 2611.28550](https://arxiv.org/html/2611.28550)
- **DraftExpert.** Training-free shared+top-r drafts at K=4 accept: top-1 about 22%, top-2 about 30-31%, top-3 about 44-46%. A self-distilled draft expert per layer reaches 85% (DeepSeek) and 83% (Moonlight), and up to 87.0% and 84.5% with full training.
  - Draft-router prefetch hits 88% and 86%, with 12-14% waste.
  - Confidence-expansion truncation stops drafting when the next token would add many verifier experts.
  - Source: [DraftExpert](https://arxiv.org/html/2607.24434v1)
- **S2-MoE.** Self-speculative MoE drafting in llama.cpp. Lists quantization, expert sparsity (fewer experts per token) and layer sparsity as self-draft families. Its draft shares the target's KV cache to "prevent approximation errors in the draft from accumulating" — [S2-MoE](https://arxiv.org/pdf/2608.15018)
- **Classic dense self-speculation.** Numbers are from the paper abstracts as I recall them; the abstracts were not re-fetched in this session.
  - LayerSkip (Meta, Apr 2024): early-exit self-drafting, up to 2.16× on CNN/DM, 1.82× on coding, 2.0× on TOPv2. Requires LayerSkip training — [arXiv 2404.16710](https://arxiv.org/abs/2404.16710)
  - Draft&Verify (2023, ACL 2024): skips intermediate layers when drafting, up to 1.99× on LLaMA-2 — [arXiv 2309.08168](https://arxiv.org/abs/2309.08168)
  - SWIFT (Oct 2024): on-the-fly adaptive layer skipping, 1.3-1.6× with no training — [arXiv 2410.06916](https://arxiv.org/abs/2410.06916)

### Inferences
- Our lossy mode's 65.9% top-1 agreement matches CCAMoE's low-residency regime. Our 2 GiB cache likely holds about 13-15% of experts, assuming Q4 routed experts total about 13-15 GB (my estimate).
  - Under geometric acceptance, a = 0.659 gives MAL ≈ 2.09 at k=2 and 2.86 at k=8, consistent with CCAMoE's 2.28 at 12.5%.
- Three advantages over DSpark:
  - zero extra RAM;
  - its full-router logits give exact predictions of which non-resident experts each draft position will need, which can drive prefetch;
  - it can share the target KV for the accepted prefix.
- Its weakness is draft cost: 93 ms per draft token, against about 10 ms per block for DSpark.
- The 89.8% (5.7 tok/s) and 92.8% (4 tok/s) modes cost too much per draft to pay off (section 6).

### Gaps
- I did not retrieve per-paper numbers for quantized self-drafts (QSpec and similar).
- I found no study that uses exactly "skip non-resident experts with SSD streaming on Apple."

---

## 4. Draft-free methods: n-gram/PLD, lookahead, SuffixDecoding

### Takeaway
Draft-free methods cost no memory and almost no draft compute, which suits an 8 GB box. But their acceptance depends heavily on the workload. They are strong on repetitive or agentic, code-editing and RAG output, and weak on open chat. SuffixDecoding alone trails EAGLE on Spec-Bench chat, while reaching 5.3× on AgenticSQL and 2.5× on SWE-Bench.

### Cited Findings
- SuffixDecoding (CMU/Snowflake, NeurIPS 2025):
  - AgenticSQL: 5.3× mean speedup over vanilla, 2.8× better than EAGLE-2/3.
  - SWE-Bench: 2.5× vanilla and 1.7× better than Prompt Lookup Decoding (PLD), the next best.
  - OpenHands end-to-end: 1.8-4.5×.
  - Spec-Bench (chat-like): SuffixDecoding alone trails EAGLE-2/3. The SuffixDecoding+EAGLE-3 hybrid reaches 2.5× vs 2.4× for EAGLE-3.
  - PLD's fixed speculation length is identified as its weakness.
  - Source: [SuffixDecoding, arXiv 2411.04975](https://arxiv.org/html/2411.04975v3)
- Lookahead decoding (Fu et al., 2024): Jacobi plus n-gram pool, about 1.8× on MT-Bench and higher on code. These numbers are from memory of the abstract, not re-fetched this session — [arXiv 2402.02057](https://arxiv.org/abs/2402.02057)
- The Lanilen "Draft-Kit" for Inkling adds an n-gram drafting dictionary and a learned draft exit (model-card claim) — [Lanilen/Inkling-2-Mini-Draft-Kit](https://huggingface.co/Lanilen/Inkling-2-Mini-Draft-Kit)
- Lan's gpt-oss runs show a caveat: repetitive continuations route unlike the reference text. At d=4096, 81% of 4-grams recurred, and the distinct-expert share was 0.08-0.16 lower, meaning more reuse. So repetitive text, where n-gram drafts succeed, also has higher expert reuse within a pass — [Lan](https://arxiv.org/abs/2610.34440)

### Inferences
- For our engine, PLD or a suffix tree is the cheapest experiment: zero RAM, sub-millisecond drafting. Gate it on a match. With n-gram matches it rarely costs rejected IO; when nothing matches, decode normally.
- Expect acceptance to be high on code editing and RAG quoting, and near zero on open chat.

### Gaps
- I found no per-workload acceptance numbers for PLD or SuffixDecoding on Inkling. I also found no clean head-to-head acceptance-rate table for PLD vs Suffix on chat vs code.

---

## 5. KV and recurrent-state rollback on rejection

### Takeaway
KV rollback is a pointer truncate. Sliding-window ring buffers need window + k_max slots so that drafted positions don't overwrite entries needed after rollback. Recurrent and short-conv state is the hard part. llama.cpp uses per-sequence checkpoint/restore of recurrent state, which has been buggy for hybrids. ReplaySSM-style "buffer the inputs, commit the accepted prefix" is the clean approach. For a short conv this is cheap: the state is just the last (K−1) inputs per layer.

### Cited Findings
- llama.cpp PR #20075, "speculative decoding broken on hybrid SSM/MoE (Qwen3.5 MoE)", added checkpoint/restore for the recurrent memory module, with reverts and follow-ups. PR #23269 fixes parallel decoding with recurrent rollback, and notes that parallel MTP on recurrent models is still suboptimal — [SemanticDiff mirror of #20075](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/20075/overview); [PR #23269](https://github.com/ggml-org/llama.cpp/pull/23269)
- The verify pass updates recurrent state token by token, so after partial acceptance the server needs the state after the last accepted token. Short-lived rollback states are kept separate from prompt-cache checkpoints, which are about 50 MiB each for the model studied — [Tandem, arXiv 2610.26660](https://arxiv.org/pdf/2610.26660)
- Recurrent models (Mamba, RWKV, Jamba) cannot roll back to an arbitrary position. A binding falls back to the nearest checkpoint or to clearing the context — [rig-llama-cpp checkpoint.rs](https://docs.rs/crate/rig-llama-cpp/0.1.4/source/src/checkpoint.rs)
- NVIDIA ReplaySSM: attention rolls back by moving a pointer, but undoing an SSM update is expensive. It buffers draft inputs and commits the accepted prefix afterward — [NVIDIA blog](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)
- CCAMoE discards the drafter's approximate KV for rejected suffixes and keeps only target-computed KV for the accepted prefix — [CCAMoE](https://arxiv.org/html/2611.28550)
- Inkling's local layers use window 1024, and 8 of 48 visits are global — [rafax](https://raw.githubusercontent.com/rafax/spec-dec-train/main/docs/dspark.md)

### Inferences
- For our engine, during the batched verify of n tokens:
  - store each layer's per-position conv input rows (n × (K−1) × d, in KB);
  - after acceptance of j tokens, set the conv state from the rows ending at position j;
  - truncate the KV pointer to n_past + j and advance the SWA ring by j;
  - size the SWA ring at window + k_max.
- With the looped model, state exists per visit (48), not per physical layer.
- Cost is negligible next to 200 ms of IO, so rollback is not a performance concern, only a correctness one.
- If the self-drafter runs the lossy model sequentially, its draft-position KV and conv writes must be overwritten by the verify pass. The simplest option is to give the drafter scratch state, or to recompute in verify, which happens anyway.

### Gaps
- The official card and community config notes do not mention short-conv state for Inkling. The short-conv state comes from the brief. I could not confirm the conv kernel size, or how llama.cpp's Inkling implementation handles conv state on rejection.

---

## 6. Expected speedup model for our case

### Takeaway
The analytic models (Leviathan; Lan's step-time generalization; SpecFit's intercept + β·union) say SD pays when V(k)−V(0) < (a+…+a^k)·V(0). Our step time is dominated by SSD misses, about 200 ms of the 333 ms per token, and an LRU cache already captures within-window expert reuse. So accepted tokens cost almost the same IO batched or sequential, and rejected positions add IO.
- Exact SD then tops out at about 3.0-3.5 tok/s with DSpark at k=1-2, against a 3.0 baseline. The lossy self-drafter is a net loss: 1.9-2.9 tok/s.
- The bigger lever is IO/compute overlap and higher SSD queue depth (prefetch). That alone bounds exact decode at about 4.5-5 tok/s. SD only beats this if batched reads raise effective SSD bandwidth.

### Cited Findings
- Throughput under geometric acceptance: T_a(k) = G_a(k)/V(k), with G_a(k) = 1+a+…+a^k. SD beats plain decoding iff V(k)−V(0) < (a+…+a^k)V(0), and k=1 pays iff a > V(1)/V(0)−1. The best k is a monotone staircase in a — [Lan](https://arxiv.org/abs/2610.34440)
- Lan's deduplicating-engine step time: V(k)−V(0) = ΔD_k/β_D + Δφ_k + E_dedup(k+1)/B_k − mW/β(1), with E_dedup(k+1) = mW + mWk(1−ρ̄_k). Predicted best k was within one of the measured best at 7-11 of 11 acceptance values on Apple engines — [Lan](https://arxiv.org/abs/2610.34440)
- SpecFit's cycle model: T̂(S) = b_|S| + β·Σ_ℓ|union of experts|. It picks the subtree maximizing (1+Σp_v)/T̂ — [SpecFit](https://arxiv.org/html/2610.15417)
- EcoSpec's marginal cost: ΔCost(t_i | B) = |E_traj(t_i) \ B|, score P(t_i)/(ΔCost+ε). This is the natural form for "cost = experts not already in cache or batch" — [EcoSpec](https://arxiv.org/html/2607.12696)
- DSpark acceptance on Inkling at T=1: per position about 0.6, 0.33, 0.19 — [HF blog](https://huggingface.co/blog/inkling-2-mini-inference-hillclimb)

**Our model (my calculation, assumptions stated)**

Assumptions:
- Baseline 333 ms/token = 200 ms SSD IO (100 MB at 0.5 GB/s) + 110 ms GPU + about 23 ms other.
- Verify GPU time C(n) = 110 + 15(n−1) ms. This is an assumption: batched prefill implies ≤ 45 ms per extra token, so measure it.
- Accepted positions cost a full 200 ms of IO each. Rejected positions cost w × 200 ms, where w is the share of their misses that never get reused (w = 1, 0.5 or 0).
- DSpark draft about 10 ms per block. Self-draft 93 ms per token (a = 0.659) or 175 ms (a = 0.898).

Results (tok/s; baseline 3.00 serial, 4.48 if IO and GPU fully overlap with no SD):

| Drafter | k | E[tokens/step] | w=1 serial | w=1 overlap | w=0.5 serial | w=0.5 overlap | w=0 serial | w=0 overlap |
|---|---|---|---|---|---|---|---|---|
| DSpark T=1 | 1 | 1.60 | 2.87 | 3.70 | 3.09 | 4.07 | 3.35 | 4.53 |
| DSpark T=1 | 2 | 1.93 | 2.50 | 3.05 | 2.90 | 3.67 | 3.45 | 4.61 |
| DSpark T=1 | 3 | 2.12 | 2.15 | 2.55 | 2.65 | 3.29 | 3.46 | 4.64 |
| Skip-mode a=.659 | 1 | 1.66 | 2.59 | 3.22 | 2.73 | 3.44 | 2.90 | 3.70 |
| Skip-mode a=.659 | 2 | 2.09 | 2.21 | 2.59 | 2.44 | 2.91 | 2.73 | 3.34 |
| Skip-mode a=.898 | 1 | 1.90 | 2.63 | 3.17 | 2.66 | 3.23 | 2.70 | 3.29 |
| Skip-mode a=.898 | 3 | 3.43 | 2.28 | 2.54 | 2.37 | 2.66 | 2.47 | 2.78 |
| Ideal a=.8, free draft | 2 | 2.44 | 3.18 | 3.89 | 3.43 | 4.27 | 3.72 | 4.73 |

- **If batched verify doubles effective SSD bandwidth** (higher queue depth; IO 100 ms per position), serial results become: DSpark k=1 4.47-4.73, k=2 4.08-4.60; skip-mode a=.659 k=1 3.76-3.91. The same queue-depth gain is also available to AR decode through prefetch.
- **Memory cost.** DSpark plus its features take about 0.4-0.5 GB, likely carved from the 2 GiB expert cache (about 20-25% of it). If the miss rate rose from 14% to, say, 17%, IO per token would rise by about 21% and erase the gains above. That figure is illustrative; measure the hit-rate curve. The self-drafter and PLD take no RAM.

### Inferences
- Exact SD is roughly break-even on our hardware. The union-of-experts "amortization" that helps on GPUs without a cache (SpecFit no-cache GSM8K; 8 tokens reading 40% of experts on the RTX PRO 6000) does not apply once a 2 GiB LRU already captures consecutive-token reuse. SpecFit's with-cache transfer counts confirm the direction: SD adds about 15-48% H2D per output token.
- Recommended order of experiments:
  1. Prefetch and overlap in AR mode. Use the lossy pass's or the router's predicted non-resident experts as hints (DraftExpert/CCAMoE-style, 86-88% prefetch hit rates). Raise SSD queue depth. The target is to bound decode by max(IO, GPU) ≈ 200 ms, about 4.5-5 tok/s exact.
  2. PLD/suffix drafts gated on a match (zero RAM, near-zero draft cost; wins on code and RAG).
  3. DSpark at k=1-2 with a cost-aware verify. Use SpecFit/EcoSpec-style selection: only verify draft positions whose predicted non-resident expert set is small, and stop when the marginal miss bytes outweigh p·V(0).
  4. Skip the lossy self-drafter as a drafter: at 93 ms per draft token it loses in every scenario. Keep it as a prefetch oracle.
- Measure V(n) for n = 1-4 on our batched path (GPU time and SSD bytes separately). Also measure the per-position miss bytes of draft positions given the cache, which is the w term. These numbers decide whether k* is 0, 1 or 2.

### Gaps
- No published SD + SSD-offload measurement on Apple Silicon exists. The model's C(n), w, and queue-depth scaling of the SSD are unmeasured assumptions.
- I found no greedy-decoding DSpark acceptance for Inkling. Greedy would raise E[tokens/step] and improve the DSpark rows.
