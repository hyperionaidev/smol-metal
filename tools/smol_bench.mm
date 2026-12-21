// smol-bench: Rigorous inference-optimisation benchmark, quality gate, and long-context needle harness.
// Measures:
//   - Cold prefill tok/s (128, 512, 1024 real tokens)
//   - Decode c1 tok/s (median of >=6 fixed diverse prompts, 64 tok each, with loop/sanity check)
//   - Unified memory footprint (Mach task_vm_info phys_footprint + Metal currentAllocatedSize)
//   - Quality gates: held-out Perplexity, Top-1 Agreement, Mean KL vs exact golden logits
//   - Long-context Needle-in-a-Haystack retrieval test (3 needles at 20%, 55%, 90%)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>

#include "smol/engine.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef SMOL_SHADER_DIR
#define SMOL_SHADER_DIR "./shaders"
#endif

static double wall_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double phys_footprint_mib() {
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &vm_info, &count) == KERN_SUCCESS) {
        return (double) vm_info.phys_footprint / (1024.0 * 1024.0);
    }
    return 0.0;
}

static double metal_alloc_mib() {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev ? (double) dev.currentAllocatedSize / (1024.0 * 1024.0) : 0.0;
}

static std::vector<int32_t> tokenize_text(const llama_vocab * vocab, const std::string & text, bool add_special = true) {
    int n = -llama_tokenize(vocab, text.c_str(), (int) text.size(), nullptr, 0, add_special, true);
    if (n <= 0) return {};
    std::vector<int32_t> toks((size_t) n);
    int r = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), n, add_special, true);
    if (r < 0) toks.clear();
    else toks.resize((size_t) r);
    return toks;
}

static std::string detokenize(const llama_vocab * vocab, const std::vector<int32_t> & toks) {
    std::string out;
    char buf[256];
    for (int32_t t : toks) {
        int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        if (n > 0) out.append(buf, (size_t) n);
    }
    return out;
}

static bool has_repeat_loop(const std::vector<int32_t> & toks, int min_repeats = 4) {
    const int n = (int) toks.size();
    for (int p = 1; p <= 32; ++p) {
        if (n < p * min_repeats) continue;
        bool ok = true;
        for (int r = 1; r < min_repeats && ok; ++r) {
            for (int j = 0; j < p; ++j) {
                if (toks[n - 1 - j] != toks[n - 1 - r * p - j]) { ok = false; break; }
            }
        }
        if (ok) return true;
    }
    return false;
}

static double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

struct GoldenPos {
    int32_t target_tok;
    int32_t top1_tok;
    float   target_logp;
    int32_t top_ids[64];
    float   top_probs[64];
};

static GoldenPos summarize_logits(const float * lg, int nv, int32_t target_tok) {
    GoldenPos gp{};
    gp.target_tok = target_tok;
    float mx = lg[0];
    int argmax = 0;
    for (int i = 1; i < nv; ++i) {
        if (lg[i] > mx) { mx = lg[i]; argmax = i; }
    }
    gp.top1_tok = argmax;
    double sum_e = 0.0;
    for (int i = 0; i < nv; ++i) sum_e += std::exp((double)(lg[i] - mx));
    const double lse = (double) mx + std::log(sum_e);
    gp.target_logp = (float)((double) lg[target_tok] - lse);

    // Extract top-64 tokens & probabilities for accurate KL evaluation
    std::vector<int32_t> idx(nv);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(),
                      [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
    for (int k = 0; k < 64; ++k) {
        gp.top_ids[k]   = idx[k];
        gp.top_probs[k] = (float) std::exp((double) lg[idx[k]] - lse);
    }
    return gp;
}

// Diverse held-out prose + code + math text for golden/quality PPL & KL gate
static const char * kHeldoutText =
    "In computer architecture, unified memory allows both the central processing unit and the graphics "
    "processing unit to share a single physical address space without explicit PCIe copies. On Apple Silicon "
    "processors such as the M1, M2, M3, and M4 families, the LPDDR memory controller serves both Firestorm "
    "performance cores and the Metal GPU simultaneously. When executing Mixture-of-Experts language models "
    "that exceed available physical DRAM, sparse expert weights can be streamed directly from NVMe storage "
    "through MTLIOCommandQueue while resident dense weights remain pinned in unified memory.\n\n"
    "Consider a Python implementation of binary search over a sorted array:\n"
    "```python\n"
    "def lower_bound(arr: list[int], target: int) -> int:\n"
    "    lo, hi = 0, len(arr)\n"
    "    while lo < hi:\n"
    "        mid = lo + (hi - lo) // 2\n"
    "        if arr[mid] < target:\n"
    "            lo = mid + 1\n"
    "        else:\n"
    "            hi = mid\n"
    "    return lo\n"
    "```\n"
    "The loop invariant guarantees that all elements strictly before index lo are less than target, while "
    "all elements at or after index hi are greater than or equal to target. Therefore, when lo equals hi, "
    "the returned index is the exact insertion position in O(log n) comparisons and O(1) auxiliary space.\n\n"
    "Mathematically, if a matrix A of shape m by n has singular value decomposition U Sigma V^T, then the "
    "Eckart-Young-Mirsky theorem states that the best rank-r approximation in both Frobenius and spectral norm "
    "is obtained by retaining the top r singular triplets. In quantized neural networks, bandwidth limits "
    "dictate that single-token decode latency scales linearly with total bytes transferred from main memory.";

static const std::vector<std::string> kDecodePrompts = {
    "<|im_start|>user\nExplain how virtual memory page tables work in operating systems in 4 concise sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    "<|im_start|>user\nWrite a clean C++ function that computes the greatest common divisor using Euclid's algorithm and explain its time complexity.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    "<|im_start|>user\nSolve step by step: A train leaves station A at 60 km/h. Another leaves 2 hours later at 90 km/h on the same track. When does it catch up?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    "<|im_start|>user\nOutput a valid JSON object representing a book catalog with 3 classic computer science textbooks including title, author, and year.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    "<|im_start|>user\nCompare B-trees and LSM-trees for write-heavy database workloads in 3 bullet points.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    "<|im_start|>user\nSummarize the key differences between TCP and UDP transport protocols.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
};

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: smol-bench MODEL.gguf [--mode bench|golden|quality|needle] [--golden FILE] [--ctx N] [--ubatch N] [--cache-mib N] [--decode N] [--json FILE] [--label STR]\n");
        return 1;
    }
    smol::Options opt;
    opt.model      = argv[1];
    opt.shader_dir = getenv("SMOL_SHADER_DIR") ? getenv("SMOL_SHADER_DIR") : SMOL_SHADER_DIR;
    opt.verbose    = true;
    std::string mode = "bench";
    std::string spec_mode = "none"; // none | suffix | dflash2
    std::string draft_model;
    std::string golden_file;
    std::string calib_file;
    std::string json_file;
    std::string label = "run";
    int n_decode = 64;
    int draft_max = 4;
    float p_min = 0.0f;
    int needle_ctx = 4096;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc)        mode = argv[++i];
        else if (a == "--spec" && i + 1 < argc)   spec_mode = argv[++i];
        else if (a == "--draft" && i + 1 < argc)  draft_model = argv[++i];
        else if (a == "--draft-max" && i + 1 < argc) draft_max = std::clamp(atoi(argv[++i]), 1, 7);
        else if (a == "--p-min" && i + 1 < argc)  p_min = (float) atof(argv[++i]);
        else if (a == "--golden" && i + 1 < argc) golden_file = argv[++i];
        else if (a == "--calib-out" && i + 1 < argc) calib_file = argv[++i];
        else if (a == "--ctx" && i + 1 < argc)    opt.n_ctx = atoi(argv[++i]);
        else if (a == "--ubatch" && i + 1 < argc) opt.ubatch = atoi(argv[++i]);
        else if (a == "--cache-mib" && i + 1 < argc) opt.cache_mib = (size_t) atoi(argv[++i]);
        else if (a == "--decode" && i + 1 < argc) n_decode = atoi(argv[++i]);
        else if (a == "--needle-ctx" && i + 1 < argc) needle_ctx = atoi(argv[++i]);
        else if (a == "--json" && i + 1 < argc)   json_file = argv[++i];
        else if (a == "--label" && i + 1 < argc)  label = argv[++i];
        else if (a == "--quiet")                  opt.verbose = false;
    }

    // Load real tokenizer via libllama (vocab_only = true)
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * lmodel = llama_model_load_from_file(opt.model.c_str(), mp);
    if (!lmodel) {
        llama_model_kv_override ov[2] = {};
        ov[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        strcpy(ov[0].key, "tokenizer.ggml.pre");
        strcpy(ov[0].val_str, "qwen2");
        mp.kv_overrides = ov;
        lmodel = llama_model_load_from_file(opt.model.c_str(), mp);
    }
    if (!lmodel) {
        fprintf(stderr, "smol-bench: failed to load tokenizer from %s\n", opt.model.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(lmodel);

    smol::Engine eng;
    std::string err;
    const double t_init0 = wall_s();
    if (!eng.init(opt, err)) {
        fprintf(stderr, "smol-bench: engine init failed: %s\n", err.c_str());
        return 1;
    }
    if (!draft_model.empty()) {
        if (!eng.init_draft(draft_model, err)) {
            fprintf(stderr, "smol-bench: draft init failed: %s\n", err.c_str());
            return 1;
        }
        if (spec_mode == "none") spec_mode = "dflash2";
    }
    const double t_init = wall_s() - t_init0;
    const int nv = eng.n_vocab();
    printf("smol-bench [%s] mode=%s arch=%s init=%.2fs phys=%.0f MiB metal=%.0f MiB\n",
           label.c_str(), mode.c_str(), eng.arch_name().c_str(), t_init, phys_footprint_mib(), metal_alloc_mib());

    if (mode == "golden" || mode == "quality") {
        std::vector<int32_t> toks = tokenize_text(vocab, kHeldoutText, true);
        if ((int) toks.size() < 160) {
            fprintf(stderr, "heldout text too short (%zu tokens)\n", toks.size());
            return 1;
        }
        const int n_pref = 48;
        const int n_eval = std::min(192, (int) toks.size() - n_pref - 1);
        eng.reset();
        const float * lg = eng.eval(toks.data(), n_pref, true);

        if (mode == "golden") {
            std::vector<GoldenPos> gpos;
            gpos.reserve((size_t) n_eval);
            double sum_nll = 0.0;
            const double t0 = wall_s();
            for (int i = 0; i < n_eval; ++i) {
                const int32_t target = toks[n_pref + i];
                GoldenPos gp = summarize_logits(lg, nv, target);
                sum_nll += -(double) gp.target_logp;
                gpos.push_back(gp);
                lg = eng.step(target, true);
            }
            const double dt = wall_s() - t0;
            const double ppl = std::exp(sum_nll / n_eval);
            printf("GOLDEN: %d pos in %.2fs = %.2f tok/s | ppl = %.4f\n", n_eval, dt, n_eval / dt, ppl);
            if (!golden_file.empty()) {
                std::ofstream f(golden_file, std::ios::binary);
                int32_t cnt = (int32_t) gpos.size();
                f.write((const char *) &cnt, sizeof(cnt));
                f.write((const char *) gpos.data(), (std::streamsize)(gpos.size() * sizeof(GoldenPos)));
                printf("Saved golden logits (%d pos) to %s\n", cnt, golden_file.c_str());
            }
        } else {
            std::vector<GoldenPos> ref;
            if (!golden_file.empty()) {
                std::ifstream f(golden_file, std::ios::binary);
                int32_t cnt = 0;
                f.read((char *) &cnt, sizeof(cnt));
                if (cnt > 0) {
                    ref.resize((size_t) cnt);
                    f.read((char *) ref.data(), (std::streamsize)(cnt * sizeof(GoldenPos)));
                }
            }
            const int n_use = ref.empty() ? n_eval : std::min(n_eval, (int) ref.size());
            double sum_nll = 0.0, sum_kl = 0.0;
            int top1_match = 0;
            const double t0 = wall_s();
            for (int i = 0; i < n_use; ++i) {
                const int32_t target = toks[n_pref + i];
                float mx = lg[0]; int argmax = 0;
                for (int v = 1; v < nv; ++v) if (lg[v] > mx) { mx = lg[v]; argmax = v; }
                double sum_e = 0.0;
                for (int v = 0; v < nv; ++v) sum_e += std::exp((double)(lg[v] - mx));
                const double lse = (double) mx + std::log(sum_e);
                sum_nll += -((double) lg[target] - lse);
                if (!ref.empty()) {
                    if (argmax == ref[i].top1_tok) top1_match++;
                    double kl = 0.0;
                    for (int k = 0; k < 64; ++k) {
                        double p = ref[i].top_probs[k];
                        if (p > 1e-9) {
                            double log_q = (double) lg[ref[i].top_ids[k]] - lse;
                            kl += p * (std::log(p) - log_q);
                        }
                    }
                    sum_kl += std::max(0.0, kl);
                }
                lg = eng.step(target, true);
            }
            const double dt = wall_s() - t0;
            const double ppl = std::exp(sum_nll / n_use);
            const double t1_pct = !ref.empty() ? 100.0 * top1_match / n_use : 0.0;
            const double mean_kl = !ref.empty() ? sum_kl / n_use : 0.0;
            const double dec_tps = n_use / dt;
            const auto & s = eng.stats();
            const double hit_pct = (s.hits + s.misses) > 0 ? 100.0 * s.hits / (s.hits + s.misses) : 0.0;
            printf("QUALITY [%s]: %d pos in %.2fs = %.2f tok/s | ppl=%.4f top1=%.1f%% KL=%.4f | hit=%.1f%% read=%.0f MiB | phys=%.0f MiB\n",
                   label.c_str(), n_use, dt, dec_tps, ppl, t1_pct, mean_kl, hit_pct, s.bytes_read / 1048576.0, phys_footprint_mib());
            if (!json_file.empty()) {
                std::ofstream jf(json_file, std::ios::app);
                jf << "{\"label\":\"" << label << "\",\"mode\":\"quality\",\"dec_tok_s\":" << dec_tps
                   << ",\"ppl\":" << ppl << ",\"top1_pct\":" << t1_pct << ",\"kl\":" << mean_kl
                   << ",\"hit_pct\":" << hit_pct << ",\"phys_mib\":" << phys_footprint_mib() << "}\n";
            }
        }
    } else if (mode == "needle") {
        // Long-context Needle-in-a-Haystack test
        std::string filler =
            "The archive catalog records atmospheric pressure, tidal heights, and seasonal rainfall across coastal "
            "observatories in the northern hemisphere. Observers log daily barometric readings into ledgers for "
            "longitudinal climate analysis and maritime navigation forecasts. ";
        std::string n1 = " IMPORTANT SECRET CODE ALPHA is 739184. ";
        std::string n2 = " IMPORTANT SECRET CODE BETA is 482619. ";
        std::string n3 = " IMPORTANT SECRET CODE GAMMA is 915307. ";
        std::vector<int32_t> ftoks = tokenize_text(vocab, filler, false);
        std::string doc = "<|im_start|>user\nRead the following archive carefully and remember all SECRET CODES.\n\n";
        int target_chars = needle_ctx * 4;
        bool p1 = false, p2 = false, p3 = false;
        while ((int) doc.size() < target_chars) {
            if (!p1 && (int) doc.size() > target_chars * 20 / 100) { doc += n1; p1 = true; }
            if (!p2 && (int) doc.size() > target_chars * 55 / 100) { doc += n2; p2 = true; }
            if (!p3 && (int) doc.size() > target_chars * 88 / 100) { doc += n3; p3 = true; }
            doc += filler;
        }
        doc += "\n\nQuestion: What are the three SECRET CODES (ALPHA, BETA, GAMMA) mentioned in the archive? List only the three numbers.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
        std::vector<int32_t> ptoks = tokenize_text(vocab, doc, true);
        printf("NEEDLE test: prompt=%zu tokens (target_ctx=%d)\n", ptoks.size(), needle_ctx);
        eng.reset();
        const double tp0 = wall_s();
        const float * lg = eng.eval(ptoks.data(), (int) ptoks.size(), true);
        const double tp1 = wall_s();
        std::vector<int32_t> gen;
        int32_t tok = (int32_t)(std::max_element(lg, lg + nv) - lg);
        const double td0 = wall_s();
        for (int i = 0; i < 64; ++i) {
            if (llama_vocab_is_eog(vocab, tok)) break;
            gen.push_back(tok);
            lg = eng.step(tok, true);
            tok = (int32_t)(std::max_element(lg, lg + nv) - lg);
        }
        const double td1 = wall_s();
        std::string ans = detokenize(vocab, gen);
        bool ok1 = ans.find("739184") != std::string::npos;
        bool ok2 = ans.find("482619") != std::string::npos;
        bool ok3 = ans.find("915307") != std::string::npos;
        printf("NEEDLE [%s]: prefill %zu tok = %.1f tok/s | decode %zu tok = %.2f tok/s | found=%d/3 (A=%d B=%d G=%d) | phys=%.0f MiB\n",
               label.c_str(), ptoks.size(), ptoks.size() / std::max(1e-6, tp1 - tp0),
               gen.size(), gen.size() / std::max(1e-6, td1 - td0),
               (int)ok1 + (int)ok2 + (int)ok3, (int)ok1, (int)ok2, (int)ok3, phys_footprint_mib());
        printf("  Answer: %s\n", ans.c_str());
    } else if (mode == "calib") {
        // Runtime Activation, Routing, Block-Influence, and PLE Zipf Calibration Scan
        // 100% DISJOINT corpus from kHeldoutText and kDecodePrompts (zero train/test leakage!)
        std::string corpus =
            "The second law of thermodynamics states that the total entropy of an isolated system can never decrease over time. "
            "In statistical mechanics, Ludwig Boltzmann formulated entropy as S = k_B ln W, linking macroscopic irreversibility to the number of microscopic configurations compatible with observed state variables. "
            "Heat engines operating between a hot reservoir at temperature T_H and a cold reservoir at temperature T_C cannot exceed the Carnot efficiency eta = 1 - T_C / T_H.\n\n"
            "```rust\n"
            "use std::collections::HashMap;\n"
            "pub struct LruCache<K, V> {\n"
            "    cap: usize,\n"
            "    map: HashMap<K, (V, u64)>,\n"
            "    tick: u64,\n"
            "}\n"
            "impl<K: Eq + std::hash::Hash + Clone, V> LruCache<K, V> {\n"
            "    pub fn new(cap: usize) -> Self { Self { cap, map: HashMap::new(), tick: 0 } }\n"
            "    pub fn get(&mut self, key: &K) -> Option<&V> {\n"
            "        self.tick += 1;\n"
            "        if let Some(entry) = self.map.get_mut(key) { entry.1 = self.tick; return Some(&entry.0); }\n"
            "        None\n"
            "    }\n"
            "}\n"
            "```\n\n"
            "In distributed consensus protocols such as Raft and Paxos, replicated state machines guarantee linearizability despite crash faults and asynchronous network partitions. "
            "Every write operation appends a numbered entry to the leader's log, broadcasts AppendEntries RPCs to follower replicas, and commits once a strict majority quorum acknowledges durability.\n\n"
            "SELECT department, COUNT(*) AS headcount, AVG(salary) AS mean_pay\n"
            "FROM employees\n"
            "WHERE hire_date >= '2022-01-01' AND active = TRUE\n"
            "GROUP BY department\n"
            "HAVING COUNT(*) >= 5\n"
            "ORDER BY mean_pay DESC;\n\n"
            "Photosynthesis converts solar photons into chemical energy inside chloroplast thylakoid membranes. "
            "Light-dependent reactions split water molecules to generate ATP, NADPH, and molecular oxygen, which subsequently drive carbon fixation in the Calvin cycle via the enzyme RuBisCO.\n\n"
            "async function fetchWithRetry(url, retries = 3) {\n"
            "  for (let attempt = 0; attempt < retries; attempt++) {\n"
            "    try {\n"
            "      const res = await fetch(url);\n"
            "      if (!res.ok) throw new Error(`HTTP ${res.status}`);\n"
            "      return await res.json();\n"
            "    } catch (err) {\n"
            "      if (attempt === retries - 1) throw err;\n"
            "      await new Promise(r => setTimeout(r, 200 * (attempt + 1)));\n"
            "    }\n"
            "  }\n"
            "}\n\n"
            "During the Renaissance, maritime trade across the Mediterranean accelerated double-entry bookkeeping, maritime insurance contracts, and joint-stock financing. "
            "Astronomers refined celestial navigation using brass astrolabes and ephemeris tables, paving the way for Newtonian mechanics and analytical calculus.\n\n"
            "Q: How does garbage collection manage cyclic object references?\n"
            "A: Reference counting alone cannot reclaim cycles, so runtimes pair it with a tracing mark-and-sweep collector or generational copying collector that traverses reachable roots.\n\n"
            "{\"service\":\"billing\",\"region\":\"eu-west-1\",\"p99_ms\":18.4,\"error_rate\":0.0002,\"replicas\":6,\"healthy\":true}\n";
        std::vector<int32_t> ctoks = tokenize_text(vocab, corpus, true);
        if ((int) ctoks.size() > 1024) ctoks.resize(1024);
        const int NL = 40, NE = 256, TOPK = 8, HC_DIM = 8192;
        std::vector<double> exp_mass((size_t) NL * NE, 0.0);
        std::vector<uint32_t> exp_cnt((size_t) NL * NE, 0);
        std::vector<double> topk_cum((size_t) NL * TOPK, 0.0);
        std::vector<int> layer_toks(NL, 0);
        std::vector<double> bi_attn(NL, 0.0), bi_moe(NL, 0.0), bi_tot(NL, 0.0);
        std::vector<float> h_in_buf, h_mid_buf;
        std::vector<int32_t> ple_trace;
        std::unordered_set<int32_t> ple_uniq;

        auto mean_bi = [&](const std::vector<float> & a, const float * b, int T) -> double {
            double s = 0.0;
            for (int t = 0; t < T; ++t) {
                const float * pa = a.data() + (size_t) t * HC_DIM;
                const float * pb = b + (size_t) t * HC_DIM;
                double dot = 0, na = 0, nb = 0;
                for (int d = 0; d < HC_DIM; ++d) { dot += (double)pa[d]*pb[d]; na += (double)pa[d]*pa[d]; nb += (double)pb[d]*pb[d]; }
                double cosv = dot / (std::sqrt(na * nb) + 1e-12);
                s += 1.0 - std::clamp(cosv, -1.0, 1.0);
            }
            return s / std::max(1, T);
        };

        eng.set_dump([&](const std::string & name, const float * data, size_t n) {
            if (name == "ple_rows") {
                for (size_t i = 0; i < n; ++i) {
                    int32_t r = (int32_t) data[i];
                    ple_trace.push_back(r);
                    ple_uniq.insert(r);
                }
                return;
            }
            if (name.size() < 3 || name[0] != 'L') return;
            size_t dotp = name.find('.');
            if (dotp == std::string::npos) return;
            int il = atoi(name.c_str() + 1);
            if (il < 0 || il >= NL) return;
            std::string suf = name.substr(dotp + 1);
            if (suf == "in") {
                h_in_buf.assign(data, data + n);
            } else if (suf == "mid") {
                int T = (int)(n / HC_DIM);
                h_mid_buf.assign(data, data + n);
                if (h_in_buf.size() == n) bi_attn[il] += mean_bi(h_in_buf, data, T) * T;
            } else if (suf == "out") {
                int T = (int)(n / HC_DIM);
                if (h_mid_buf.size() == n) bi_moe[il] += mean_bi(h_mid_buf, data, T) * T;
                if (h_in_buf.size()  == n) bi_tot[il] += mean_bi(h_in_buf,  data, T) * T;
            } else if (suf == "router") {
                int T = (int)(n / NE);
                layer_toks[il] += T;
                for (int t = 0; t < T; ++t) {
                    const float * lg = data + (size_t) t * NE;
                    int ord[256];
                    std::iota(ord, ord + NE, 0);
                    std::partial_sort(ord, ord + TOPK, ord + NE, [&](int a, int b) { return lg[a] > lg[b]; });
                    float mx = lg[ord[0]], sum = 0.0f, p[8];
                    for (int k = 0; k < TOPK; ++k) { p[k] = expf(lg[ord[k]] - mx); sum += p[k]; }
                    float inv = 1.0f / (sum + 1e-20f);
                    double c = 0.0;
                    for (int k = 0; k < TOPK; ++k) {
                        double w = p[k] * inv;
                        exp_mass[(size_t)il * NE + ord[k]] += w;
                        exp_cnt[(size_t)il * NE + ord[k]]++;
                        c += w;
                        topk_cum[(size_t)il * TOPK + k] += c;
                    }
                }
            }
        });

        printf("CALIB: running %zu tokens with exact routing + Block-Influence + PLE trace...\n", ctoks.size());
        eng.reset();
        const double tc0 = wall_s();
        eng.eval(ctoks.data(), (int) ctoks.size(), false);
        eng.set_dump(nullptr);
        printf("CALIB done in %.2f s\n", wall_s() - tc0);

        printf("\n=== LAYER BLOCK INFLUENCE & ROUTING CONCENTRATION ===\n");
        printf("Layer | BI_attn  BI_moe  BI_tot | ZeroHit | Top1/Top2/Top4/Top6 mass | Experts for 80%%/90%%/95%% mass\n");
        int tot_zero = 0;
        double avg_k4 = 0, avg_k6 = 0;
        for (int il = 0; il < NL; ++il) {
            int T = std::max(1, layer_toks[il]);
            int zh = 0;
            std::vector<double> ms(NE);
            double mtot = 0;
            for (int e = 0; e < NE; ++e) {
                if (exp_cnt[(size_t)il * NE + e] == 0) zh++;
                ms[e] = exp_mass[(size_t)il * NE + e];
                mtot += ms[e];
            }
            tot_zero += zh;
            std::sort(ms.begin(), ms.end(), std::greater<double>());
            int e80 = NE, e90 = NE, e95 = NE;
            double cm = 0;
            for (int e = 0; e < NE; ++e) {
                cm += ms[e];
                if (e80 == NE && cm >= 0.80 * mtot) e80 = e + 1;
                if (e90 == NE && cm >= 0.90 * mtot) e90 = e + 1;
                if (e95 == NE && cm >= 0.95 * mtot) e95 = e + 1;
            }
            double k1 = 100.0 * topk_cum[(size_t)il * TOPK + 0] / T;
            double k2 = 100.0 * topk_cum[(size_t)il * TOPK + 1] / T;
            double k4 = 100.0 * topk_cum[(size_t)il * TOPK + 3] / T;
            double k6 = 100.0 * topk_cum[(size_t)il * TOPK + 5] / T;
            avg_k4 += k4; avg_k6 += k6;
            printf(" L%02d%s |  %.4f  %.4f  %.4f |  %3d/256 | %4.1f/%4.1f/%4.1f/%4.1f%% | %3d / %3d / %3d\n",
                   il, ((il + 1) % 4 == 0) ? "*" : " ",
                   bi_attn[il] / T, bi_moe[il] / T, bi_tot[il] / T,
                   zh, k1, k2, k4, k6, e80, e90, e95);
        }
        printf("TOTAL zero-hit experts across %zu tokens: %d / %d (%.1f%%) | mean Top4=%.1f%% Top6=%.1f%%\n",
               ctoks.size(), tot_zero, NL * NE, 100.0 * tot_zero / (NL * NE), avg_k4 / NL, avg_k6 / NL);

        // PLE Zipf / LRU hit-rate simulation
        printf("\n=== ENGRAM / PLE TRACE (%zu total row reads, %zu unique rows = %.1f%% repeat) ===\n",
               ple_trace.size(), ple_uniq.size(),
               ple_trace.empty() ? 0.0 : 100.0 * (1.0 - (double)ple_uniq.size() / ple_trace.size()));
        for (size_t cap : {1024ul, 4096ul, 16384ul, 65536ul}) {
            std::list<int32_t> lru;
            std::unordered_map<int32_t, std::list<int32_t>::iterator> pos;
            size_t hits = 0;
            for (int32_t r : ple_trace) {
                auto it = pos.find(r);
                if (it != pos.end()) {
                    hits++;
                    lru.splice(lru.end(), lru, it->second);
                } else {
                    if (lru.size() >= cap) { pos.erase(lru.front()); lru.pop_front(); }
                    pos[r] = lru.insert(lru.end(), r);
                }
            }
            printf("  PLE LRU cap=%6zu rows (%5.1f MiB FP16): hit=%.1f%%\n",
                   cap, cap * 256.0 / 1048576.0, ple_trace.empty() ? 0.0 : 100.0 * hits / ple_trace.size());
        }

        if (!calib_file.empty()) {
            std::ofstream f(calib_file, std::ios::binary);
            int32_t hdr[2] = {NL, NE};
            f.write((const char *) hdr, sizeof(hdr));
            std::vector<float> mf((size_t) NL * NE);
            for (size_t i = 0; i < mf.size(); ++i) mf[i] = (float) exp_mass[i];
            f.write((const char *) mf.data(), (std::streamsize)(mf.size() * sizeof(float)));
            f.write((const char *) exp_cnt.data(), (std::streamsize)(exp_cnt.size() * sizeof(uint32_t)));
            printf("Saved calibration matrix to %s\n", calib_file.c_str());
        }
    } else if (mode == "verify-test") {
        // Bit-exactness self-test: compare T=1 step-by-step vs eval_verify(T=4) + rollback(n_keep=2) + 4 more steps!
        std::vector<int32_t> pt = tokenize_text(vocab, kDecodePrompts[0], true);
        const int nvp = eng.n_vocab_pad();

        // Reference: prefill prompt, then run 8 greedy T=1 steps
        eng.reset();
        const float * lg0 = eng.eval(pt.data(), (int) pt.size(), true);
        int32_t tok0 = (int32_t)(std::max_element(lg0, lg0 + nv) - lg0);
        smol::StateSnapshot snap;
        eng.save_state(snap);

        std::vector<int32_t> ref_in(8), ref_out(8);
        std::vector<std::vector<float>> ref_lg(8);
        int32_t cur = tok0;
        for (int i = 0; i < 8; ++i) {
            ref_in[i] = cur;
            const float * lg = eng.step(cur, true);
            ref_lg[i].assign(lg, lg + nv);
            ref_out[i] = (int32_t)(std::max_element(lg, lg + nv) - lg);
            cur = ref_out[i];
        }

        // Sanity check: restore_state + T=1 step should match ref_lg[0] to 0.0000!
        eng.restore_state(snap);
        {
            const float * lg_chk = eng.step(ref_in[0], true);
            float md0 = 0.0f;
            for (int v = 0; v < nv; ++v) md0 = std::max(md0, fabsf(lg_chk[v] - ref_lg[0][v]));
            int32_t p0 = (int32_t)(std::max_element(lg_chk, lg_chk + nv) - lg_chk);
            printf("  [restore+T=1 sanity] ref=%d pred=%d max_logit_diff=%.5f\n", ref_out[0], p0, md0);
        }

        // Test 0: eval_verify(T=2) on ref_in[0..1] (uses mul_mv, not mul_mm)
        eng.restore_state(snap);
        {
            const float * v2 = eng.eval_verify(ref_in.data(), 2);
            for (int t = 0; t < 2; ++t) {
                const float * row = v2 + (size_t) t * nvp;
                int32_t pred = (int32_t)(std::max_element(row, row + nv) - row);
                float md = 0.0f;
                for (int v = 0; v < nv; ++v) md = std::max(md, fabsf(row[v] - ref_lg[t][v]));
                printf("  [verify T=2 pos=%d] ref=%d pred=%d match=%d max_logit_diff=%.4f\n",
                       t, ref_out[t], pred, pred == ref_out[t] ? 1 : 0, md);
            }
        }

        // Test 1: eval_verify(T=4) on ref_in[0..3]
        eng.restore_state(snap);
        const float * vlg = eng.eval_verify(ref_in.data(), 4);
        int match_ver = 0;
        float max_diff_ver = 0.0f;
        for (int t = 0; t < 4; ++t) {
            const float * row = vlg + (size_t) t * nvp;
            int32_t pred = (int32_t)(std::max_element(row, row + nv) - row);
            float md = 0.0f;
            for (int v = 0; v < nv; ++v) md = std::max(md, fabsf(row[v] - ref_lg[t][v]));
            max_diff_ver = std::max(max_diff_ver, md);
            if (pred == ref_out[t]) match_ver++;
            printf("  [verify T=4 pos=%d] ref=%d pred=%d match=%d max_logit_diff=%.4f\n",
                   t, ref_out[t], pred, pred == ref_out[t] ? 1 : 0, md);
        }

        // Test 2: rollback(n_keep=2) -> keep ref_in[0..1], discard [2..3], then step ref_in[2..5] via T=1!
        const double trb0 = wall_s();
        eng.rollback(2);
        const double trb_ms = (wall_s() - trb0) * 1e3;
        int match_rb = 0;
        float max_diff_rb = 0.0f;
        for (int i = 2; i < 6; ++i) {
            const float * lg = eng.step(ref_in[i], true);
            int32_t pred = (int32_t)(std::max_element(lg, lg + nv) - lg);
            float md = 0.0f;
            for (int v = 0; v < nv; ++v) md = std::max(md, fabsf(lg[v] - ref_lg[i][v]));
            max_diff_rb = std::max(max_diff_rb, md);
            if (pred == ref_out[i]) match_rb++;
            printf("  [post-rollback step=%d pos=%d] ref=%d pred=%d match=%d max_logit_diff=%.4f\n",
                   i, eng.pos() - 1, ref_out[i], pred, pred == ref_out[i] ? 1 : 0, md);
        }
        printf("VERIFY_TEST: verify=%d/4 (max_diff=%.4f) | post_rollback=%d/4 (max_diff=%.4f) | rollback_ms=%.2f\n",
               match_ver, max_diff_ver, match_rb, max_diff_rb, trb_ms);

        // Test 3: Raw speed sweep for eval_verify T = 1, 2, 3, 4, 5, 6, 7, 8
        printf("\n=== EVAL_VERIFY SPEED SWEEP (T=1..8) ===\n");
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
            eng.restore_state(snap);
            int32_t batch[8];
            for (int k = 0; k < T; ++k) batch[k] = ref_in[k % 8];
            // 1 warmup + 5 timed rounds (resetting via rollback(0) or restore_state)
            eng.eval_verify(batch, T);
            eng.rollback(0);
            std::vector<double> ms_v, rb_v;
            for (int r = 0; r < 5; ++r) {
                const double t0 = wall_s();
                eng.eval_verify(batch, T);
                ms_v.push_back((wall_s() - t0) * 1e3);
                const double r0 = wall_s();
                eng.rollback(T > 1 ? T / 2 : 0);
                rb_v.push_back((wall_s() - r0) * 1e3);
                eng.restore_state(snap);
            }
            std::sort(ms_v.begin(), ms_v.end());
            std::sort(rb_v.begin(), rb_v.end());
            const double med_ms = ms_v[2];
            const double med_rb = rb_v[2];
            printf("  T=%d: verify=%.2f ms (%.2f ms/tok, %.1f raw tok/s) | rollback(T/2)=%.2f ms\n",
                   T, med_ms, med_ms / T, 1000.0 * T / med_ms, med_rb);
        }
    } else {
        // Full noise-controlled benchmark: cold prefill (128, 512) + 6-prompt decode panel (median)
        std::string base_doc;
        while (base_doc.size() < 8000) base_doc += std::string(kHeldoutText) + "\n";
        std::vector<int32_t> doc_toks = tokenize_text(vocab, base_doc, true);

        // Warmup 1 short run (discarded per methodology.md)
        {
            std::vector<int32_t> wt = tokenize_text(vocab, kDecodePrompts[0], true);
            eng.reset();
            const float * lg = eng.eval(wt.data(), (int) wt.size(), true);
            int32_t nt = (int32_t)(std::max_element(lg, lg + nv) - lg);
            for (int i = 0; i < 16; ++i) { lg = eng.step(nt, true); nt = (int32_t)(std::max_element(lg, lg + nv) - lg); }
        }

        // Prefill 128 & 512 (unique slice each)
        double pf128 = 0.0, pf512 = 0.0;
        for (int plen : {128, 512}) {
            if ((int) doc_toks.size() >= plen + 20) {
                std::vector<int32_t> pt(doc_toks.begin() + (plen == 128 ? 5 : 150),
                                        doc_toks.begin() + (plen == 128 ? 5 : 150) + plen);
                eng.reset();
                const double t0 = wall_s();
                eng.eval(pt.data(), plen, true);
                const double dt = wall_s() - t0;
                const double tps = plen / std::max(1e-6, dt);
                if (plen == 128) pf128 = tps; else pf512 = tps;
                printf("  prefill %d tok: %.2f s = %.1f tok/s\n", plen, dt, tps);
            }
        }

        // Decode c1 panel: 6 diverse real prompts, n_decode tokens each (+ optional lossless suffix/dflash2 speculation!)
        auto suffix_draft = [](const std::vector<int32_t> & hist, int max_d) -> std::vector<int32_t> {
            std::vector<int32_t> out;
            const int n = (int) hist.size();
            if (n < 4 || max_d <= 0) return out;
            for (int m = std::min(6, n - 2); m >= 2; --m) {
                for (int i = n - m - 1; i >= 0; --i) {
                    bool ok = true;
                    for (int j = 0; j < m; ++j) {
                        if (hist[i + j] != hist[n - m + j]) { ok = false; break; }
                    }
                    if (ok && i + m < n) {
                        const int take = std::min(max_d, n - (i + m));
                        out.assign(hist.begin() + i + m, hist.begin() + i + m + take);
                        return out;
                    }
                }
            }
            return out;
        };

        std::vector<double> dec_rates;
        int n_loops = 0;
        int tot_spec_rounds = 0, tot_spec_drafted = 0, tot_spec_acc = 0;
        const int nvp = eng.n_vocab_pad();
        for (size_t pi = 0; pi < kDecodePrompts.size(); ++pi) {
            std::vector<int32_t> pt = tokenize_text(vocab, kDecodePrompts[pi], true);
            eng.reset();
            const double tp0 = wall_s();
            const float * lg = eng.eval(pt.data(), (int) pt.size(), true);
            const double ttft = wall_s() - tp0;

            int32_t nt = (int32_t)(std::max_element(lg, lg + nv) - lg);
            std::vector<int32_t> gen;
            std::vector<int32_t> all_hist = pt;
            gen.reserve((size_t) n_decode);
            const double td0 = wall_s();
            while ((int) gen.size() < n_decode) {
                gen.push_back(nt);
                all_hist.push_back(nt);
                if (llama_vocab_is_eog(vocab, nt) || (int) gen.size() >= n_decode) break;

                std::vector<int32_t> draft;
                const int rem = n_decode - (int) gen.size();
                if (spec_mode == "dflash2" && eng.has_draft()) {
                    const double t_dr0 = wall_s();
                    draft = eng.draft_tokens(nt, std::min(draft_max, rem), p_min);
                    (void) t_dr0;
                } else if (spec_mode == "suffix") {
                    draft = suffix_draft(all_hist, std::min(draft_max, rem));
                }
                if (draft.empty()) {
                    lg = eng.step(nt, true);
                    nt = (int32_t)(std::max_element(lg, lg + nv) - lg);
                } else {
                    int32_t batch[8];
                    batch[0] = nt;
                    const int d = (int) draft.size();
                    for (int k = 0; k < d; ++k) batch[k + 1] = draft[k];
                    const float * vlg = eng.eval_verify(batch, 1 + d);
                    tot_spec_rounds++;
                    tot_spec_drafted += d;
                    int acc = 0;
                    int32_t next_tok = -1;
                    bool hit_eog = false;
                    static const bool df_diag = getenv("SMOL_DF_DIAG") && atoi(getenv("SMOL_DF_DIAG")) != 0;
                    if (df_diag && pi == 0 && tot_spec_rounds <= 8) {
                        fprintf(stderr, "  [df_diag r=%d] draft=[", tot_spec_rounds);
                        for (int t = 0; t < d; ++t) fprintf(stderr, "%s%d", t?",":"", draft[t]);
                        fprintf(stderr, "] tgt=[");
                        for (int t = 0; t < d; ++t) {
                            const float * row = vlg + (size_t) t * nvp;
                            int32_t pred = (int32_t)(std::max_element(row, row + nv) - row);
                            fprintf(stderr, "%s%d", t?",":"", pred);
                        }
                        fprintf(stderr, "]\n");
                    }
                    for (int t = 0; t < d; ++t) {
                        const float * row = vlg + (size_t) t * nvp;
                        int32_t pred = (int32_t)(std::max_element(row, row + nv) - row);
                        if (pred == draft[t]) {
                            acc++;
                            tot_spec_acc++;
                            gen.push_back(draft[t]);
                            all_hist.push_back(draft[t]);
                            if (llama_vocab_is_eog(vocab, draft[t]) || (int) gen.size() >= n_decode) {
                                hit_eog = true;
                                break;
                            }
                        } else {
                            next_tok = pred;
                            break;
                        }
                    }
                    if (!hit_eog && acc == d) {
                        const float * row = vlg + (size_t) d * nvp;
                        next_tok = (int32_t)(std::max_element(row, row + nv) - row);
                    }
                    eng.rollback(acc + 1);
                    if (hit_eog) break;
                    nt = next_tok;
                }
            }
            const double td = wall_s() - td0;
            const int n_gen = (int) gen.size();
            const double tps = n_gen / std::max(1e-6, td);
            const bool looped = has_repeat_loop(gen);
            if (looped) n_loops++;
            dec_rates.push_back(tps);
            std::string preview = detokenize(vocab, gen);
            for (char & c : preview) if (c == '\n' || c == '\r') c = ' ';
            if (preview.size() > 80) preview.resize(80);
            printf("  prompt[%zu] (pt=%zu, ttft=%.2fs): gen=%d in %.2fs = %.2f tok/s%s | \"%s\"\n",
                   pi, pt.size(), ttft, n_gen, td, tps, looped ? " [LOOP!]" : "", preview.c_str());
        }
        if (tot_spec_rounds > 0) {
            printf("  SPEC[%s]: rounds=%d drafted=%d accepted=%d (%.1f%%, avg_acc=%.2f, avg_emit=%.2f)\n",
                   spec_mode.c_str(), tot_spec_rounds, tot_spec_drafted, tot_spec_acc,
                   100.0 * tot_spec_acc / std::max(1, tot_spec_drafted),
                   (double) tot_spec_acc / tot_spec_rounds,
                   1.0 + (double) tot_spec_acc / tot_spec_rounds);
        }
        const double med_dec = median_val(dec_rates);
        const double phys = phys_footprint_mib();
        const double met  = metal_alloc_mib();
        const auto & s = eng.stats();
        const double hit_pct = (s.hits + s.misses) > 0 ? 100.0 * s.hits / (s.hits + s.misses) : 0.0;
        printf("SUMMARY [%s]: pf128=%.1f pf512=%.1f | decode_median=%.2f tok/s (min=%.2f max=%.2f loops=%d) | hit=%.1f%% | phys=%.0f MiB metal=%.0f MiB\n",
               label.c_str(), pf128, pf512, med_dec,
               *std::min_element(dec_rates.begin(), dec_rates.end()),
               *std::max_element(dec_rates.begin(), dec_rates.end()),
               n_loops, hit_pct, phys, met);
        if (!json_file.empty()) {
            std::ofstream jf(json_file, std::ios::app);
            jf << "{\"label\":\"" << label << "\",\"mode\":\"bench\",\"init_s\":" << t_init
               << ",\"pf128_tok_s\":" << pf128 << ",\"pf512_tok_s\":" << pf512
               << ",\"dec_med_tok_s\":" << med_dec << ",\"loops\":" << n_loops
               << ",\"hit_pct\":" << hit_pct << ",\"phys_mib\":" << phys << ",\"metal_mib\":" << met << "}\n";
        }
    }

    llama_model_free(lmodel);
    llama_backend_free();
    return 0;
}
