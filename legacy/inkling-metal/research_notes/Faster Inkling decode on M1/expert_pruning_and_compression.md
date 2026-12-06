# Expert pruning, expert merging and mixed-bit expert allocation for fine-grained MoE (fitting Inkling-2-Mini in ~4-4.5 GB)

Research date: 2026-12-01. Sources fetched directly unless marked "(search snippet only)". Inkling-specific findings are kept separate from general findings.

Budget arithmetic used throughout (derived from the task brief, not from a source): one Inkling-2-Mini expert = 3 x (2304 x 1152) = ~7.96M params, so 24 layers x 128 = 3,072 experts ≈ 24.5B params. At ~2.05 bpw that is ~2.05 MB/expert and ~6.3 GB total, which matches the brief. Non-expert weights in the 7.2 GiB UD-IQ1_S file ≈ 0.9 GB. A 4.0-4.5 GB target leaves ~3.1-3.6 GB for experts.

---

## 1. REAP (Cerebras): method, prune ratios, quality, calibration, applicability to 128-expert top-8 models

### Takeaway
REAP scores each expert by the mean over the tokens routed to it of (gate value x L2 norm of the expert output), then drops the lowest-scoring experts with no retraining. On 128-expert top-8 models (Qwen3-30B-A3B, GLM-4.5-Air), 25% pruning is close to lossless on generative tasks. At 50%, coding and math mostly hold (Qwen3-30B Eval+ 0.814 to 0.780), but MCQ/knowledge drops a lot (Qwen3-30B MC 0.721 to 0.503). REAP's own appendix also shows that pruning combined with 2-bit quantization collapses quality.

### Cited Findings
- **Method.** Saliency S_j = (1/|X_j|) Σ_{x∈X_j} g_j(x)·‖f_j(x)‖₂, where X_j is the set of tokens for which expert j is in the top-k. The lowest S_j are pruned. Averaging only over routed tokens separates impact from frequency. The paper was first submitted on 2025-10-15, with v3 on 2026-05-13, and is an ICLR 2026 paper. — [REAP arXiv HTML](https://arxiv.org/html/2510.13999); [abs](https://arxiv.org/abs/2510.13999)
- **Models evaluated.** ERNIE-4.5-21B-A3B (64 experts, top-6), **Qwen3-30B-A3B (128 experts, top-8, no shared expert)**, **GLM-4.5-Air (128 experts, top-8, 1 shared)**, Mixtral-8x7B (8 experts, top-2), Llama-4-Scout (16 experts, top-1), Qwen3-Coder-480B (160 experts, top-8), Kimi-K2 (384 experts, top-8). — [REAP HTML](https://arxiv.org/html/2510.13999)
- **Qwen3-30B-A3B** (baseline: Eval+ 0.814, LiveCode 0.302, WildBench 0.811, GSM8K 0.903, MATH-500 0.872, MC avg 0.721):
  - REAP 25%: Eval+ 0.797, LiveCode 0.304, WildBench 0.804, GSM8K 0.896, MATH-500 0.881, MC 0.665.
  - REAP 50%: Eval+ 0.780, LiveCode 0.302, WildBench 0.718, GSM8K 0.877, MATH-500 0.838, MC 0.503.
  - Frequency pruning at 50%: Eval+ 0.668, MC 0.483. EAN at 50%: Eval+ 0.753.
  - Source: [REAP HTML Table 2](https://arxiv.org/html/2510.13999)
- **GLM-4.5-Air** (baseline: Eval+ 0.786, LiveCode 0.374, WildBench 0.839, MATH-500 0.918, MC 0.747):
  - REAP 25%: Eval+ 0.759, LiveCode 0.412, WildBench 0.831, MATH-500 0.920, MC 0.674.
  - REAP 50%: Eval+ 0.679, LiveCode 0.352, WildBench 0.754, MATH-500 0.900, MC 0.554.
  - Frequency at 50% collapses: Eval+ 0.511, LiveCode 0.104.
  - Source: [REAP HTML](https://arxiv.org/html/2510.13999)
- **Large models.** Qwen3-Coder-480B with REAP 50%: Code avg 0.619 vs 0.636, SWE-Bench-V 0.522 vs 0.540, MC 0.692 vs 0.750. Kimi-K2 with REAP 50%: Code avg 0.624 vs 0.631, MC 0.643 vs 0.780, BFCL multi-turn 0.164 vs 0.355. Frequency pruning at 50% fully collapses both models (Qwen3-Coder Eval+ 0.007, Kimi Eval+ 0.112). — [REAP HTML Table 3](https://arxiv.org/html/2510.13999)
- **Granularity.** At 50% REAP, MC avg falls to 0.576 for ERNIE (from 0.721), 0.503 for Qwen3-30B (from 0.721), 0.673 for Mixtral (from 0.736) and 0.689 for Llama-4-Scout (from 0.738). Eval+ for Mixtral falls from 0.469 to 0.275. The paper does not state a clean "granularity → prunability" law. — [REAP HTML, appendix](https://arxiv.org/html/2510.13999)
- **Calibration.**
  - Models up to 110B: 1,024 samples packed to 2,048 tokens (~2.1M tokens). Models of 110B and above: 12,228 samples of up to 16,384 tokens.
  - Domain datasets: evol-codealpaca for code, WritingPrompts for creative writing, tulu-3-sft-personas-math for math, and C4 for MC.
  - **C4-only calibration collapses code accuracy, in some models to 0%.** Domain or mixed calibration is required.
  - No sample-count ablation and no GPU-hour figure are reported.
  - Source: [REAP HTML](https://arxiv.org/html/2510.13999)
- **Pruning plus quantization (Appendix E, Table A5, Qwen3-30B Eval+, baseline 81.4).**

  | Configuration | Size vs BF16 | Eval+ |
  |---|---|---|
  | 64 experts, 16-bit | 50% | 78.0 |
  | 128 experts, 4-bit G128 | 25% | 80.5 |
  | 64 experts, 4-bit G128 | 12.5% | 77.6 |
  | **64 experts, 2-bit G128** | **12.5%** | **28.6** |

  The authors conclude that "quantization beats expert pruning up to 4-bit weights", and that combining the two beats more aggressive quantization alone. Kimi-K2 was calibrated and pruned while in W4A16, and Qwen3-Coder-480B while in FP8. — [REAP HTML appendix](https://arxiv.org/html/2510.13999)
- **Repository and checkpoints.**
  - Code is at CerebrasResearch/reap: `experiments/pruning-cli.sh <gpu> <model> reap <seed> <ratio> <dataset>`, with a default ratio of 0.25.
  - A single-GPU layer-wise calibration mode was added on 2026-03-30.
  - The full recipe is 24,576 samples x 16,384 max tokens drawn from coding, reasoning and tool-calling data.
  - Released checkpoints: GLM-4.6, GLM-4.5-Air, Qwen3-Coder-480B, Qwen3-Coder-30B, MiniMax-M2, Kimi-Linear, DeepSeek-V3.2.
  - Source: [GitHub CerebrasResearch/reap](https://github.com/CerebrasResearch/reap)
- **Cerebras Qwen3-Coder-REAP-25B-A3B** (20% prune of Qwen3-Coder-30B-A3B, 128 experts, top-8): HumanEval 94.5 vs 92.1, HumanEval+ 89.0 vs 87.8, MBPP 87.3 vs 87.6, MBPP+ 72.8 vs 73.5. — [HF card](https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B) (search snippet summary)
- **Community 50% REAP of plain Qwen3-30B-A3B** (128 to 64 experts, ~15B total) has no evals. — [atbender/Qwen3-REAP-15B-A3B](https://huggingface.co/atbender/Qwen3-REAP-15B-A3B) (search snippet only)
- REAP is also integrated into vLLM's llm-compressor as an example. — [vLLM llm-compressor docs](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/reap_expert_pruning/) (search result; not fetched)

### Inferences
- For a 128-expert top-8 model, 25% REAP is a safe zone and 50% REAP is the edge. At 50%, expect general knowledge and MCQ to drop by 20-30% relative, while in-domain generative tasks keep ~90-96% of their score, provided calibration matches the use domain.
- The Table A5 row with 2-bit and 64 experts (Eval+ 28.6) is the most relevant data point for us. A 50% prune on top of ~2-bit weights compounds badly on a 128-expert top-8 model. Our weights are at 1.6-2.5 bits, so expect worse than the paper's 50% numbers.

### Gaps
- REAP reports no compute cost (GPU-hours) and no calibration-size ablation.
- REAP does not test non-uniform per-layer ratios, which EvoESAP covers in section 3.
- REAP has no results at 1.5-2 bit quantization beyond the single 2-bit G128 row.

---

## 2. Pruned / REAP variants of Inkling and Inkling-2-Mini on Hugging Face (INKLING-SPECIFIC)

### Takeaway
Pruned Inkling-2-Mini derivatives already exist on Hugging Face.
- **MAPLE** (AmSach) is a loop-aware 64- and 56-expert IQ2_XXS GGUF at 4.85 and 4.39 GB. It is the closest match to our 4-4.5 GB target.
- **LA-REAP-64E** (saimcodes) is a loop-aware REAP at 64 experts, with GGUFs from 7.74 GB.

Both report large losses outside the calibration domain: MMLU-Pro roughly halves, and MAPLE's GSM8K falls to 22%. Pruning below 64 experts reportedly collapses routing under 3-pass looping. At equal file size, an unpruned 128-expert IQ2_XXS beat the 64-expert pruned 4-bit model on most benchmarks.

### Cited Findings
- **Architecture** (HF blog, 2026-11-20):
  - 24 physical layers. Layers 6-17 run 3 times, for 48 layer visits per token.
  - Hidden size 2,304, expert intermediate size 1,152, 128 SwiGLU experts, top-8.
  - Selected scores are normalized and scaled by 8.
  - Passes 2 and 3 attend over residual blocks from the previous pass (cross-pass messages).
  - The checkpoint ships with NVFP4/MXFP8 expert weights.
  - A research variant, TML-d24-varloop-research, can run 1 or 2 loop passes.
  - The blog says "about 3B active". MAPLE says 3.4B active, or 5.4B "effective" through looping. These differ from the brief's 5.4B active.
  - The blog has no guidance on pruning or on 8 GB machines.
  - Source: [HF blog: Welcome Inkling 2 Mini](https://huggingface.co/blog/inkling2mini)
- **AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF** ("Mass-Aware Pruning of Looped MoE"):
  - 64 of 128 experts kept: IQ2_XXS, 4.85 GB, 8K context.
  - 56 of 128 kept: IQ2_XXS, 4.39 GB, 16K context.
  - A 44-expert control at IQ3_XXS failed: 0% HumanEval and "collapsed routing". The card says "Pruning below 64 experts caused routing collapse under 3-pass looping."
  - Calibration was a "leak-free coding and multi-turn corpus" of unstated size. Math and arithmetic experts were "intentionally excised".
  - Source: [MAPLE card](https://huggingface.co/AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF)
- **MAPLE quality** (WikiText-2 PPL at 512 context; HumanEval and GSM8K pass@1):

  | Model | HumanEval | GSM8K | PPL |
  |---|---|---|---|
  | BF16 teacher | 89.0-92.7% | 94.8-95.4% | ~12.4 |
  | Unpruned UD-IQ3_XXS | ~82% | ~87.5% | ~24.8 |
  | Unpruned UD-IQ2_XXS | ~76-80% | ~81.2% | ~28.5 |
  | MAPLE 64E | 78.0% | 22.0% | 30.0 |
  | MAPLE 56E | 72.0% | 18.0% | 31.4 |

  ARC-AGI is 0% for all sub-5GB variants. Speed on an RTX 4050 6GB: 64E fully on GPU runs at 35.8 tok/s, against 12.1 tok/s for the unpruned IQ2_XXS with partial offload. That is a 2.95x speedup, driven by fitting in memory. The card's metadata is internally inconsistent: it lists 12B vs 18.8B params and two different VRAM figures. — [MAPLE card](https://huggingface.co/AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF)
- **saimcodes/Inkling-2-Mini-LA-REAP-64E** ("Loop-Aware REAP"):
  - Uniform 128 to 64 experts per layer, ~14.15B total params. Per-layer kept indices are in `pruning_manifest.json`.
  - Saliency variants are named `mean`, `mass`, `max_only` and `hybrid` (aggregation across loop passes), but not defined.
  - Calibration data and size are not stated.
  - Source: [LA-REAP card](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E)
- **LA-REAP KLD vs full model** (mean KLD / top-1 agreement):
  - mass: 0.548 / 72.8%
  - hybrid: 0.526 / 73.4%
  - max_only: 0.577 / 72.4%
  - Best, a briefly fine-tuned "tier1_1epoch_step40": 0.519 / 73.5%
  - Non-loop-aware baselines (`freq_only`, `pooled_reap_mean/mass`) score worse on KLD.
  - WikiText-2 PPL of the pruned variants: 12.88-14.82.
  - Source: [LA-REAP GGUF card](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF)
- **Equal-size comparison (LA-REAP).** Unpruned 128E UD-IQ2_XXS (8.49 GB) vs pruned 64E LA-Q4_Mix (8.86 GB) vs pruned 64E IQ4_XS (7.74 GB):

  | Benchmark | Unpruned 128E IQ2_XXS | 64E LA-Q4_Mix | 64E IQ4_XS |
  |---|---|---|---|
  | ARC-C | 94.4% | 86.0% | 85.2% |
  | HellaSwag | 64.5% | 54.0% | 48.5% |
  | MMLU-Pro | 33.5% | 18.5% | 18.0% |
  | GSM8K | 93.3% | 85.0% | 86.7% |
  | HumanEval | 44.0% | 46.0% | 50.0% |

  BF16 128E reference: ARC 95.2%, HellaSwag 64.0%, MMLU-Pro 36.5%. The page gives inconsistent duplicate numbers (for example LA-Q4_Mix ARC 84.8% in another table). Raw pixel-coordinate grounding drops to 0/5. — [LA-REAP GGUF card](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF); [LA-REAP card](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E)
- **Other Inkling-2-Mini GGUFs** keep all experts: bartowski, Xylolabs, InterpreticAI, ISTA-DASLab GSQ-RCO non-uniform quants at 2.75-3.50 bpw, agentionai AP quants, and drofn 8/16 GB builds. — [search results](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) (search snippet only; [bartowski](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF), [drofn](https://huggingface.co/drofn/Inkling-2-Mini-16GB-GGUF))
- **Big Inkling (256 routed + 2 shared experts), REAP MLX builds by pipenetwork** (4-bit affine, text PPL vs unpruned 3.830):

  | Build | Experts kept | Size | Text PPL | Change |
  |---|---|---|---|---|
  | REAP12 | 225 | ~470 GB | 3.806 | -0.6% |
  | REAP25 | 192 | ~402 GB | 3.946 | +3.0% |
  | REAP50 | 128 | ~272 GB | 4.682 | +22.2% |

  The card says "Inkling routes very uniformly, so it is only lightly prunable". It also says pruning after quantization is "bit-identical" to pruning BF16 and requantizing. Text-only calibration destroyed vision grounding. Text+image calibration dropped speech word-overlap from 0.88 to 0.57 at 25%, while text PPL looked fine. — [pipenetwork/Inkling-MLX-REAP25-4bit](https://huggingface.co/pipenetwork/Inkling-MLX-REAP25-4bit)
- **Inkling-Small** (256 experts): a 25% REAP build is claimed to have "no measurable loss". A separate Inkling-Small pruning attempt was dropped because text PPL "roughly doubled". — [pipenetwork/Inkling-Small-MLX-REAP25-4bit](https://huggingface.co/pipenetwork/Inkling-Small-MLX-REAP25-4bit) (search snippet only)

### Inferences
- **MAPLE 56E or 64E at 4.39 or 4.85 GB is a ready-made test candidate for our 4-4.5 GB target.** It is a GGUF of roughly the right size, at IQ2_XXS, which is a higher bpw than our IQ1_S.
  - Its quality is skewed by its coding-focused calibration (GSM8K 22%).
  - Its PPL (30.0) is only slightly worse than unpruned IQ2_XXS (28.5), suggesting a modest general-text cost.
  - Our engine would need to accept `expert_count=64/56` with per-layer kept-index remapping. Most likely the router tensor is simply sliced, but this needs verifying.
- Evidence from Inkling-family models suggests flatter routing than Qwen3, making them less prunable. Two points support this: big Inkling's "very uniform routing" and MAPLE's collapse below 64 experts. The practical floor for Inkling-2-Mini looks like ~50% (64 experts).
- Language and modality coverage in calibration matters. Use our own use-case text, and include images if vision matters.
- Separate MAPLE and LA-REAP evaluations give different absolute numbers for the same unpruned quants: HumanEval 76-80% vs 44% for UD-IQ2_XXS, and PPL ~28.5 vs pruned ~12.9. Their harnesses clearly differ, so only compare within a card.

### Gaps
- No primary Thinking Machines statement exists on routing entropy or expert-usage statistics for Inkling-2-Mini.
- The LA-REAP aggregation formulas (mean, mass, max, hybrid across loop passes) and the calibration corpora are undocumented.
- No Inkling-2-Mini pruned build at ~1.6-2 bpw was found, and none was evaluated on Apple M1.
- I did not verify file listings or llama.cpp version requirements for MAPLE beyond the card's "b12774+".

---

## 3. Other expert-pruning methods and degradation vs prune ratio

### Takeaway
Plain frequency pruning is fragile. On Qwen3-Coder-480B and Kimi-K2 at 50%, and on Qwen3 coding at 25% with C4 calibration, it collapses to near zero. Activation-norm-based criteria (EAN, REAP, MAN/MSAN) are robust. Calibration domain matters more than criterion details. Non-uniform per-layer budgets add large gains at 50%: up to +19.6 points on MATH-500.

### Cited Findings
- **Survey of maximum evaluated prune ratios:** NAEE ~50%, EEP up to 75%, MoE-Pruner 50% (unstructured), STUN 70% (expert clustering plus unstructured). — [MoE inference survey, arXiv 2412.14219](https://arxiv.org/abs/2412.14219) (search snippet; the table differs slightly between the arXiv and ACM versions)
- **NAEE** ("Not All Experts are Equal", 2024-02): post-training task-agnostic and task-specific expert pruning plus dynamic skipping, evaluated on Mixtral. The abstract gives no numbers. — [arXiv 2402.14800](https://arxiv.org/abs/2402.14800)
- **EEP** (2024-07): evolutionary search over which experts to prune, followed by merging to recover knowledge, with no fine-tuning. Its ablation shows merging after pruning helps, for example 57.8 to 59.6. — [arXiv 2407.00945](https://arxiv.org/pdf/2407.00945) (search snippet)
- **MoE-Pruner** (2024-10): unstructured weight pruning using router weights. It stays stable at high sparsity where Wanda fails at 70%. — [arXiv 2410.12013](https://arxiv.org/pdf/2410.12013) (search snippet)
- **"How to Score Experts for One-Shot MoE Expert Pruning"** (v2, 2026-10-30):
  - Unifies criteria as S_j(b,α,β). Frequency is (0,0,0), SEER (gate mass) (0,1,0), EAN (0,0,1), REAP (1,1,1). New criteria: MAN (1,0,1) and MSAN (1,0,2).
  - Principle: task-agnostic pruning should use routed-token-averaged, gate-free activation criteria.
  - Qwen3-30B-A3B at 25% with C4 calibration (full model 0.724): MAN 0.707, MSAN 0.700, REAP 0.619, Frequency/SEER/EAN ~0.411.
  - At 25%, Frequency, SEER and EAN "nearly collapse on EvalPlus and LiveCodeBench".
  - At 50% task-agnostic: MAN reaches GSM8K 0.898 (vs 0.923), but MAN's HumanEval is 0.000 against MSAN's 0.256.
  - With capability-aligned calibration, RCN (0,1,1) and RCE (0,2,2) rank best at 50% on Qwen3.
  - Calibration was 0.5M tokens. Pruning is uniform across layers.
  - Source: [arXiv 2606.15716](https://arxiv.org/html/2606.15716)
- **EvoESAP** (2026-03): decouples within-layer ranking from cross-layer budget. It uses evolutionary search over non-uniform per-layer sparsity with a teacher-forced, speculative-decoding-style acceptance metric. It plugs into Frequency, EAN, SEER and REAP. It reports up to +19.6% on MATH-500 at 50% sparsity vs uniform, with MC competitive, on 7B-30B SMoEs. — [arXiv 2603.06003](https://arxiv.org/abs/2603.06003)
- **AIMER** proposes calibration-free, task-agnostic expert pruning. Its tables show STUN degrading from 25% to 50% (Mixtral math avg ~0.24 to ~0.14). — [arXiv 2603.18492](https://arxiv.org/html/2603.18492) (search snippet only)
- **LExI** argues that expert pruning often gives little inference speedup, and sometimes a slowdown from load imbalance. It proposes layer-adaptive top-k instead. — [arXiv 2509.02753](https://arxiv.org/pdf/2509.02753) (search snippet only). This matters less for us, because our win comes from memory fit, not FLOPs.

### Inferences
- For our use, compute REAP and also MAN/MSAN-style (gate-free) scores on our own use-domain text, and compare them by KLD on held-out text before committing.
- Allocate per-layer budgets non-uniformly, keeping more experts where pruning increases KLD most. EvoESAP's search is costly, but a greedy per-layer KLD sensitivity sweep is a cheap approximation (inference).

### Gaps
- I could not retrieve the full NAEE, STUN or MC-SMoE numeric tables. Known specifics, such as STUN on Snowflake Arctic, are not verified here.
- No ratio sweep finer than 25% and 50% was found for 128-expert top-8 models, other than REAP's 20% Qwen3-Coder build.

---

## 4. Expert merging (M-SMoE / MC-SMoE, HC-SMoE, Sub-MoE, REAM, PRIME) vs pruning

### Takeaway
For generative tasks on fine-grained (128-expert) models, one-shot merging is generally worse than REAP pruning at the same ratio, and catastrophically worse at 50% (HC-SMoE WildBench 0.008 on Qwen3-30B). Merging is sometimes competitive on MCQ. Newer router-weighted merging (REAM) and hybrid prune-or-merge (PRIME) claim to beat pruning, but I could not verify their tables.

### Cited Findings
- **Qwen3-30B at 25%:**
  - HC-SMoE: Eval+ 0.752, WildBench 0.497, MC 0.674.
  - M-SMoE: Eval+ 0.781, WildBench 0.805, MC 0.558.
  - REAP: Eval+ 0.797, WildBench 0.804, MC 0.665.
  - Source: [REAP HTML](https://arxiv.org/html/2510.13999)
- **Qwen3-30B at 50%:**
  - HC-SMoE: Eval+ 0.543, **WildBench 0.008**, MC 0.542.
  - M-SMoE: Eval+ 0.590, WildBench 0.725.
  - REAP: Eval+ 0.780, WildBench 0.718, MC 0.503.
  - Source: [REAP HTML](https://arxiv.org/html/2510.13999)
- **GLM-4.5-Air at 50%:**
  - M-SMoE: Eval+ 0.468, MATH-500 0.466.
  - HC-SMoE: Eval+ 0.618, MATH-500 0.732, MC 0.564.
  - REAP: Eval+ 0.679, MATH-500 0.900, MC 0.554.
  - Source: [REAP HTML](https://arxiv.org/html/2510.13999)
- **Why merging fails on generative tasks:** "functional subspace collapse".
  - Merged experts contract toward the manifold center, with up to a 100x reduction in spread in late layers of many-expert models.
  - Merged 50% models also produce lower n-gram diversity.
  - The collapse is "more pronounced" in high-granularity models.
  - Source: [REAP HTML](https://arxiv.org/html/2510.13999)
- **REAM** (Jha et al., 2026, arXiv 2604.04356) claims router-weighted merging outperforms pruning. A Qwen3-Coder-30B-A3B-REAM AWQ checkpoint exists. — [search snippet](https://arxiv.org/pdf/2610.13982); [mattbucci/Qwen3-Coder-30B-A3B-REAM-AWQ](https://huggingface.co/mattbucci/Qwen3-Coder-30B-A3B-REAM-AWQ) (unverified tables)
- **PRIME** (arXiv 2610.13982) chooses merge-or-prune per expert via an ILP. 73% of removed experts end up merged and 27% pruned, benchmarked against HC-SMoE and REAP. — [PRIME](https://arxiv.org/pdf/2610.13982) (search snippet only)
- **HC-SMoE** often produces singleton clusters, so most experts stay untouched. — (search snippet referencing [ConMoE arXiv 2605.29350](https://arxiv.org/pdf/2605.29350); unverified)

### Inferences
- For Inkling-2-Mini (128 fine-grained experts, generative use), pruning is the lower-risk default.
- Merging also requires dequantizing, averaging and requantizing expert weights. From a 1.6-2 bit GGUF this would add a second round of quantization error, because no BF16 source is available. That makes merging unattractive in our disk-constrained setting.

### Gaps
- No REAM, PRIME or Sub-MoE numbers were verified.
- No merging results exist for looped models.

---

## 5. Mixed-precision expert quantization by importance or frequency (how low can cold experts go)

### Takeaway
Hot/cold bit allocation works. Profiled Q8-hot/Q2-cold closes most of the Q2-to-Q4 gap at 14-18 GB on a 35B MoE. But 2 bits is roughly the floor reported. No source validates sub-2-bit cold experts, and REAP shows 2-bit combined with 50% pruning is catastrophic. For Inkling-2-Mini, even all experts at IQ1_S (~4.8 GB for experts alone) cannot reach 4-4.5 GB total. Pruning, not bit allocation alone, is mandatory for the target.

### Cited Findings
- **Martin Alderson** (2026-06-22), Qwen3.6-35B-A3B (256 experts), llama.cpp patched to allow per-expert quant types. Hot = 64 of 256 experts, profiled on the C++ domain. Perplexity on reading / writing C++:

  | Model | Size | Reading C++ | Writing C++ |
  |---|---|---|---|
  | Q8 baseline | 35 GB | 1.568 | n/a |
  | Uniform Q4 | 20 GB | 1.582 | 1.449 |
  | Q8-hot / Q2-cold, profiled | 18 GB | 1.620 | 1.456 |
  | Q8-hot / Q2-cold, random | 18 GB | 1.667 | 1.492 |
  | Q4-hot / Q2-cold, profiled | 14 GB | 1.635 | 1.477 |
  | Q4-hot / Q2-cold, random | 14 GB | 1.684 | 1.511 |
  | Uniform Q2 | 13 GB | 2.103 | 1.977 |

  Routing is nearly uniform when reading code (Gini ~0) but skewed when generating (Gini ~0.61, top 32 of 256 experts take ~50% of routing). Random choice of 64 hot experts still recovers ~80% of the Q2-to-Q4 gap. Sub-2-bit cold experts were suggested but not tested. — [Alderson blog](https://martinalderson.com/posts/expert-aware-quantisation/)
- **MoQE** (2023): expert FFN layers are much more robust to low-bit quantization than dense FFN layers. — [arXiv 2310.02410](https://arxiv.org/pdf/2310.02410)
- **QuantMoE-Bench / "Examining PTQ for MoE"** (2024-06, revised 2025-02): structure-aware mixed precision. Shared, always-active experts may need more bits. Fine-grained mixed precision averages 65.35% vs 64.30% for GPTQ. — [arXiv 2406.08155](https://arxiv.org/abs/2406.08155)
- **MxMoE** (2025-05): per-linear-block bit allocation using sensitivity and activation frequency, plus fused mixed-precision grouped GEMM. It beats uniform GPTQ at 2.25-bit. It is reported as very costly to search. — [arXiv 2505.05799](https://arxiv.org/abs/2505.05799) (numbers via search snippet)
- **MoPEQ** (2025-09): per-expert bit width via Hessian-trace sensitivity on VLM MoEs (DeepSeek-VL2, MolmoE). Sources conflict on whether it also uses frequency. — [arXiv 2509.02512](https://arxiv.org/abs/2509.02512)
- **AlphaQ** (2026): calibration-free per-layer bit allocation from {1,2,3,4} bits for MoE. — [arXiv 2606.04980](https://arxiv.org/pdf/2606.04980) (search snippet only)
- **ProQuant** (2026-10-22): weight-only MoE PTQ with "PoP: Prune-or-Prioritize" allocation. It jointly decides which experts to prune and how many bits the rest get, so higher-precision experts replace heavily degraded ones. It adds RMSNorm fine-tuning to limit routing drift. The authors argue that ultra-low-bit error is underestimated when cross-layer propagation is ignored. No numbers were visible to me. — [arXiv 2610.30779](https://arxiv.org/abs/2610.30779)
- A 2026 paper reportedly argues that compressing below ~2.0 bits per expert is "too aggressive" (search snippet attributing this to an ICLR 2026 paper, possibly [arXiv 2604.06515](https://arxiv.org/pdf/2604.06515)). Unverified.

### Inferences
- **Size math for Inkling-2-Mini** (computed): 3,072 experts x 7.96M params.
  - All at IQ1_S (~1.56 bpw, ~1.55 MB each): ~4.8 GB of experts, ~5.7 GB total. **Does not fit 4.5 GB.**
  - Budget for experts at 4.0-4.5 GB total: 3.1-3.6 GB.
  - At today's ~2.05 MB average per expert, that means keeping ~1,500-1,750 experts, i.e. ~63-73 per layer (43-51% pruned).
  - Mixing IQ1_S for cold kept experts and IQ2_XXS/IQ2_S for hot ones would allow ~80-90 experts per layer within the same budget.
- Our setting is ~2-bit weights plus ~50% pruning. This is exactly where REAP's Qwen3 row collapsed (Eval+ 28.6/81.4) and where ProQuant says errors compound. The best strategy is probably joint: prune the least salient experts and spend the freed bytes upgrading the hottest experts (ProQuant's "prioritize"). This is not "keep 128 at 1.5 bits".
- Requantizing kept experts to a different type is limited because we only have the IQ1_S/UD source. Upgrading bits is impossible without the higher-precision source. Only downgrading or keeping is possible locally. A higher-bit source of selected experts would need a partial download, for example per-tensor ranges from a Q4 GGUF via HTTP range requests (inference; not verified for this repo).

### Gaps
- I found no published evaluation of IQ1-class (≤1.6 bpw) cold experts with hot experts at 2-4 bits on any MoE.
- No ProQuant or MxMoE numbers were read directly.

---

## 6. On-device feasibility: importance statistics from the quantized GGUF, masking without retraining, calibration size

### Takeaway
REAP-style statistics need only forward passes and per-token quantities that the engine already computes: top-k indices, gate weights, and the output of each selected expert. So they can be gathered from the quantized GGUF on the M1. Pruning by removing or masking experts, then re-running top-8 over the survivors with the existing normalization, is exactly how REAP and the Inkling REAP builds are deployed, with no retraining. A router-only distillation fix exists, but it needs gradients (~2 h on GPU for Qwen3-30B).

### Cited Findings
- REAP's score needs only g_j(x) and ‖f_j(x)‖ for tokens where j is in the top-k. Pruning calibration "does not require recording activations from every expert for every token", unlike HC-SMoE. — [REAP HTML](https://arxiv.org/html/2510.13999)
- Calibrating on already-quantized models works at 4-8 bit. The REAP authors calibrated and pruned Kimi-K2 in W4A16 and Qwen3-Coder-480B in FP8. — [REAP HTML appendix E](https://arxiv.org/html/2510.13999)
- Pipenetwork pruned big Inkling after 4-bit quantization ("bit-identical" to pruning BF16 then requantizing). After pruning, "the router renormalizes over the rest". — [pipenetwork card](https://huggingface.co/pipenetwork/Inkling-MLX-REAP25-4bit)
- **Renormalization detail in REAP code:** top-k router weights are renormalized to sum to 1 for saliency (`ObserverArgs.renormalize_router_weights`, a fix added on 2026-03-11). — [GitHub reap](https://github.com/CerebrasResearch/reap)
- **Inkling-2-Mini routing:** top-8 selected scores are normalized and scaled by 8. — [HF blog](https://huggingface.co/blog/inkling2mini)
- **Calibration sizes in the literature:**
  - REAP, models up to 110B: 1,024 x 2,048 tokens (~2.1M).
  - REAP, models 110B and above: 12k samples of up to 16k tokens.
  - "How to Score Experts": 0.5M tokens.
  - Domain matters more than size: C4-only calibration collapses coding.
  - Sources: [REAP HTML](https://arxiv.org/html/2510.13999); [arXiv 2606.15716](https://arxiv.org/html/2606.15716)
- **Router mismatch after retraining-free compression:**
  - Pruning shifts routing probabilities more than merging does, and top-8 overlap with the original falls in deeper layers.
  - **Router KD** fixes this by training only the router (0.04% of Qwen3-30B-A3B params) with a KL loss to the original model, on C4. It takes ~2 h for Qwen3-30B (~40 min for Mixtral) and gives "pronounced improvements" at 62.5-75% expert retention.
  - Paper dated 2026-02-10.
  - Source: [arXiv 2603.02217](https://arxiv.org/html/2603.02217v1)
- LA-REAP's best Inkling-2-Mini variant included a short fine-tune ("tier1_1epoch_step40"), which reached KLD 0.519 vs 0.526 for the best one-shot variant. Healing therefore gave only a small gain at 64E. — [LA-REAP GGUF card](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF)

### Inferences
- **Feasible pipeline on the M1:**
  1. Run 0.5-2M tokens of in-domain text through the current GGUF.
  2. For each (physical layer, expert), accumulate count, Σg, Σ‖f‖ and Σg·‖f‖, keeping looped passes 1, 2 and 3 separately.
  3. Compute REAP, MAN and frequency scores.
  4. Evaluate candidate masks by KLD and top-1 agreement against the unpruned model on held-out text, using the same engine and logit dumps. Masking needs no file rewrite: set router logits of pruned experts to -inf before top-8.
  5. Physically slice the expert tensors (`ffn_{gate,up,down}_exps` along the expert dimension), the router `ffn_gate_inp` rows and the selection-bias vector, then rewrite the GGUF with gguf-py. Byte-level slicing needs no requantization, because each expert's blocks are contiguous along the expert dimension.
- **Calibration time:** at an illustrative 20-50 tok/s of batched prefill on the M1 with mmap'd 7.2 GB weights, 0.5M tokens takes ~3-7 h. The SSD-thrashing regime makes it slower. Cheaper paths are a short (100-200k token) pass and checking stability of the ranking, or computing on a larger machine.
- The ‖f_j(x)‖ captured from IQ1_S weights is a noisy estimate of the BF16 expert's norm. Ranking error is likely modest for clearly salient or clearly dead experts and largest near the cut line. That is speculative, since there is no source at <2 bpw.
- Router KD needs backprop through the full model and is probably infeasible on an 8 GB M1. A cheap substitute is adjusting per-expert selection-bias terms to restore load balance after pruning, which is gradient-free and tunable by KLD (untested idea).

### Gaps
- No source quantifies saliency-ranking stability when computed on a ~1.6-2 bpw model.
- No source reports the M1 prefill throughput for this model.
- Whether llama.cpp's `inkling2_loop` loader accepts per-layer expert counts, or needs a uniform count, is unverified. MAPLE and LA-REAP use uniform per-layer counts.

---

## 7. Looped / recurrent-depth transformers, very fine-grained experts (128+), and interaction with heavy (1.6-2 bit) quantization

### Takeaway
The only looped-MoE pruning evidence is community work on Inkling-2-Mini itself.
- Loop-aware aggregation of saliency across the 3 passes beats pooled REAP (lower KLD).
- 64 of 128 experts is the reported floor before routing collapse.
- 2-bit quantization stacked on 50% pruning hurts most outside the calibration domain.

Fine-grained models are robust to REAP pruning on generative tasks but fragile to merging and to frequency pruning.

### Cited Findings
- **Looped layers share expert weights across passes.** Layers 6-17 x 3 passes give 48 routing sites from 24 physical layers. — [HF blog](https://huggingface.co/blog/inkling2mini); [MAPLE card](https://huggingface.co/AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF)
- **Loop-aware aggregation** (mean, mass, max_only, hybrid across passes) beats non-loop-aware baselines (`freq_only`, `pooled_reap_mean/mass`) on KLD at 64E. The best one-shot variant is hybrid, at KLD 0.526 and 73.4% top-1 agreement. — [LA-REAP GGUF card](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF)
- **"Pruning below 64 experts caused routing collapse under 3-pass looping"** (44E at IQ3_XXS: 0% HumanEval). — [MAPLE card](https://huggingface.co/AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF)
- **Heavy-quantization interaction:**
  - REAP: 64E at 2-bit G128 gives Eval+ 28.6 vs 77.6 at 4-bit on Qwen3-30B. — [REAP HTML](https://arxiv.org/html/2510.13999)
  - MAPLE at IQ2_XXS keeps HumanEval at 78% but GSM8K falls to 22%. — [MAPLE card](https://huggingface.co/AmSach/Inkling-2-Mini-MAPLE-Sub5GB-GGUF)
  - At ~8.5 GB, unpruned 128E IQ2_XXS beats pruned 64E 4-bit on knowledge and reasoning (MMLU-Pro 33.5 vs ~18). — [LA-REAP GGUF card](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF)
- **Fine-grained experts and merging:** subspace collapse from merging is worse in high-granularity models, and low-granularity models preserve variance better. — [REAP HTML](https://arxiv.org/html/2510.13999)
- **Uniform routing limits prunability:**
  - Big Inkling "routes very uniformly, so it is only lightly prunable" (+22% PPL at 50%). — [pipenetwork card](https://huggingface.co/pipenetwork/Inkling-MLX-REAP25-4bit)
  - Qwen3.6 routing is near-uniform when reading code and skewed when generating. — [Alderson](https://martinalderson.com/posts/expert-aware-quantisation/)

### Inferences
- In a looped layer, one physical expert serves 3 routing sites. Pruning it removes it from all three, so saliency must be aggregated across passes; max- or hybrid-style aggregation protects experts that are critical in only one pass. Looped layers (6-17) probably deserve a larger share of the expert budget than once-run layers. That is unverified, but it is consistent with the 3x usage and with EvoESAP-style non-uniform gains.
- Expected quality at our target, 4.0-4.5 GB with ~64 experts per layer at ~1.6-2 bpw (inference):
  - Domain-calibrated tasks (for example coding or chat in our domain) are probably usable.
  - Expect broad knowledge (MMLU-Pro-like) to drop roughly 40-50% relative.
  - Expect math to be fragile unless math is in the calibration set.
- Alternatives worth weighing (outside this note's scope):
  - Keep all 128 experts and rely on hot-expert RAM caching with SSD for cold experts. This works only if routing is skewed in our workload.
  - Use the varloop research checkpoint (fewer passes) for speed. That does not shrink the weights.

### Gaps
- No peer-reviewed paper on expert pruning in looped or recurrent-depth MoE transformers was found. All looped-model evidence is from community HF cards with internal inconsistencies, undisclosed calibration and no independent replication.
- No data exists below IQ2_XXS for pruned Inkling-2-Mini.
- No per-layer or per-pass routing-entropy statistics for Inkling-2-Mini were found. Our engine's router logging would be the first such data.
