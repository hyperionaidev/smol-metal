// Qwen4-35B-A3B (qwen4exp) Metal + Apple Silicon AMX + SSD-streaming ArchBackend for smol-metal.
// Reference architecture: ggml-org/llama.cpp src/models/qwen4exp.cpp (PR #33626).
//   - 40 layers (3:1 ratio = 30 Gated DeltaNet + 10 Qwen Sparse Attention / QSA)
//   - 4-stream Hyper-Connections (hc_attn_*, hc_ffn_*, hc_head_*)
//   - 256 routed experts (top-8 softmax, SSD-streamed via ExpertCache + MTLIO->MTLSharedEvent + AMX) + 1 gated shared expert
//   - 20.5B Engram / PLE n-gram hash table at Layer 2 (0 MiB wired RAM, lazy SSD pread per token)
//   - Q8_0 KV cache on the 10 QSA layers (2 KV heads * 256 head_dim = 512 width -> only ~170 MiB @ 16K ctx!)

#include "smol/arch.h"
#include "core/metal_runtime.h"
#include "core/gguf_utils.h"
#include "core/expert_cache.h"
#include "core/cpu_hybrid.h"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace smol {

namespace {

struct Qwen4HParams {
    int n_embd          = 2048;
    int n_layer         = 40;
    int n_vocab         = 151936;
    int n_vocab_pad     = 151936;
    int n_head          = 16;
    int n_head_kv       = 2;
    int head_dim        = 256;
    int rope_dim        = 64;
    float rope_base     = 10000000.0f;
    float rms_eps       = 1e-6f;

    // MoE
    int n_expert        = 256;
    int n_expert_used   = 8;
    int n_ff_exp        = 512;
    int n_ff_shexp      = 512;
    float exp_w_scale   = 1.0f;

    // Hyper-Connections
    int hc              = 4;
    int hc_low_rank     = 64;

    // Gated DeltaNet
    int ssm_d_conv      = 4;
    int ssm_d_inner     = 4096; // 32 * 128
    int ssm_d_state     = 128;
    int ssm_dt_rank     = 32;   // n_v_heads
    int ssm_n_group     = 16;   // n_k_heads

    // PLE / Engram
    int ple_layer       = -1;
    int ple_ngram_size  = 0;
    int ple_heads_per   = 0;
    int ple_n_heads     = 0;
    int ple_head_dim    = 0;
    int ple_conv_kernel = 0;
    int ple_eos_id      = 0;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocabs;

    std::vector<bool> is_recr; // true = Gated DeltaNet, false = QSA
};

struct Qwen4Layer {
    bool is_recr = true;
    bool is_ple  = false;

    // Hyper-Connections
    TensorInfo hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject, hc_attn_down_inject;
    TensorInfo hc_ffn_norm,  hc_ffn_down,  hc_ffn_up,  hc_ffn_inject,  hc_ffn_down_inject;

    // Gated DeltaNet (if is_recr)
    TensorInfo wqkv, wqkv_gate, wqkv_z;
    TensorInfo ssm_conv1d, ssm_dt, ssm_a, ssm_beta, ssm_alpha, ssm_beta_alpha_cat;
    TensorInfo ssm_norm, ssm_out;

    // QSA (if !is_recr)
    TensorInfo wq, wk, wv, wo, attn_q_norm, attn_k_norm;

    // PLE (if is_ple)
    TensorInfo ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // MoE + Shared Expert
    TensorInfo ffn_gate_inp;
    TensorInfo ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    bool       has_shexp = false;
};

class Qwen4ExpBackend final : public ArchBackend {
public:
    Options      opt;
    Stats        st;
    DumpFn       dump;
    Qwen4HParams hp;
    GGUFFile     gguf;
    MetalRuntime rt;
    IOPool       io;
    ExpertCache  ecache;

    // Global tensors (tok_embd & ple_embd stay on SSD; hc_head_* & output in resident RAM)
    TensorInfo tok_embd, ple_embd, output;
    float      ple_scale = 1.0f;
    TensorInfo hc_head_norm, hc_head_down, hc_head_up;
    std::vector<Qwen4Layer> L;

    id<MTLBuffer> res = nil; // single resident weights buffer

    // Persistent states across tokens
    int n_past = 0;
    std::vector<int32_t> tok_history; // for PLE n-gram window

    // Recurrent states (30 DeltaNet layers): conv_state + S[nv, D, D]
    std::vector<id<MTLBuffer>> gdn_conv_st; // [conv_ch * (d_conv - 1)] FP32
    std::vector<id<MTLBuffer>> gdn_ssm_st;  // [nv * D * D] FP32
    id<MTLBuffer>              ple_conv_st = nil; // [hc_dim * (K-1)*dil] FP32

    // Q8_0 KV cache (10 QSA layers)
    std::vector<id<MTLBuffer>> kc, vc, ks, vs;

    // Scratch activation buffers (sized for UB)
    int UB = 512;
    id<MTLBuffer> b_res_hc = nil, b_xn = nil, b_cur = nil, b_lo = nil, b_gate = nil, b_inj = nil;
    id<MTLBuffer> b_qkv = nil, b_z = nil, b_conv = nil, b_beta = nil, b_alpha = nil, b_attn_out = nil;
    id<MTLBuffer> b_q = nil, b_k = nil, b_v = nil, b_q_gate = nil;
    id<MTLBuffer> b_ple_emb = nil, b_ple_k = nil, b_ple_v = nil, b_ple_kn = nil, b_ple_qn = nil, b_ple_g = nil, b_ple_n = nil;
    id<MTLBuffer> b_router = nil, b_shexp_g = nil, b_shexp_u = nil, b_shexp_h = nil, b_shexp_o = nil, b_shexp_s = nil;
    id<MTLBuffer> b_xg = nil, b_gu = nil, b_up = nil, b_h = nil, b_y = nil, b_moe = nil;
    id<MTLBuffer> b_wts = nil, b_rows = nil, b_logits = nil;
    id<MTLBuffer> b_sel_slots = nil, b_sel_wts = nil, b_miss_log = nil, b_hit_log = nil;
    id<MTLBuffer> b_dom_miss_log = nil, b_dom_miss_cnt = nil;

    // Reusable snapshot buffer for Chunked Speculative 1-CB Exact-Dominant Decode rollback
    struct BakSlice { int il; id<MTLBuffer> buf; size_t off; size_t len; };
    std::vector<BakSlice> gdn_bak_slices;
    std::vector<uint8_t>  gdn_bak;
    std::vector<float>    res_hc_bak;

    // Decode routing modes:
    //   SMOL_GPU_ROUTE=0: exact CPU routing (fetches all 8 experts, 0 drops)
    //   SMOL_GPU_ROUTE=1: 1-CB pure-cached GPU routing (fastest ~21 tok/s, drops all misses)
    //   SMOL_GPU_ROUTE=2: layer-by-layer ratio-gated hybrid routing (81 CBs, exact top-k/dominant)
    //   SMOL_GPU_ROUTE=3 (default): Chunked Speculative Exact-Dominant Decode (e.g. 5 chunks x 8 layers,
    //                               retries ONLY the affected 8-layer chunk on a dominant miss!)
    int   gpu_route_mode = getenv("SMOL_GPU_ROUTE")  ? atoi(getenv("SMOL_GPU_ROUTE")) : 3;
    float cache_prior    = getenv("SMOL_CACHE_PRIOR") ? (float) atof(getenv("SMOL_CACHE_PRIOR")) : 0.40f;
    float dom_ratio      = getenv("SMOL_DOM_RATIO")   ? (float) atof(getenv("SMOL_DOM_RATIO"))   : 0.80f;
    int   exact_top      = getenv("SMOL_EXACT_TOP")   ? atoi(getenv("SMOL_EXACT_TOP"))           : 1;
    int   min_hits       = getenv("SMOL_MIN_HITS")    ? atoi(getenv("SMOL_MIN_HITS"))            : 4;
    int   pf_max         = getenv("SMOL_PREFETCH_MAX") ? atoi(getenv("SMOL_PREFETCH_MAX"))       : 40;
    int   spec_retries   = getenv("SMOL_SPEC_RETRIES") ? atoi(getenv("SMOL_SPEC_RETRIES"))       : 2;
    int   spec_chunk     = getenv("SMOL_SPEC_CHUNK")   ? atoi(getenv("SMOL_SPEC_CHUNK"))         : 8;

    // Prefill weight-mass cap (scales smoothly with T: min(pf_cap, max(8, T/4)); 0 = 100% exact)
    int   pf_exact_top   = getenv("SMOL_PF_EXACT_TOP") ? atoi(getenv("SMOL_PF_EXACT_TOP"))       : 8;
    float pf_dom_ratio   = getenv("SMOL_PF_DOM_RATIO") ? (float) atof(getenv("SMOL_PF_DOM_RATIO")) : 0.35f;
    int   pf_min_tok     = getenv("SMOL_PF_MIN_TOK")   ? atoi(getenv("SMOL_PF_MIN_TOK"))         : 3;
    int   pf_cap         = getenv("SMOL_PF_CAP")       ? atoi(getenv("SMOL_PF_CAP"))             : 48;
    int   pf_io_mode     = getenv("SMOL_PF_IO")        ? atoi(getenv("SMOL_PF_IO"))              : 0;

    struct StagedExp { int il, ex; std::vector<uint8_t> gu, up, dn; };
    std::thread pf_thread;
    std::mutex pf_mu;
    std::condition_variable pf_cv;
    bool pf_stop = false;
    std::vector<std::pair<int, int>> pf_req;
    std::vector<StagedExp> pf_done;

    // 4-P-core Firestorm NEON/SDOT CPU pool for 50/50 Q3_K LM-head split (zero-copy via MTLSharedEvent)
    ink_cpu::PCorePool cpu_pool;
    id<MTLSharedEvent> ev_lm = nil;
    uint64_t           ev_lm_seq = 0;
    float              cpu_lm_frac = getenv("SMOL_CPU_LM_FRAC") ? (float) atof(getenv("SMOL_CPU_LM_FRAC")) : 0.45f;

    // Apple AMX scratch (dynamic token-weighted prefill offload)
    float amx_pf_frac = getenv("SMOL_AMX_PF_FRAC") ? (float) atof(getenv("SMOL_AMX_PF_FRAC")) : 0.20f;
    std::vector<float> amx_w1, amx_w2, amx_wd, amx_x, amx_g, amx_u, amx_h;

    ~Qwen4ExpBackend() override {
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            pf_stop = true;
        }
        pf_cv.notify_all();
        if (pf_thread.joinable()) pf_thread.join();
    }

    void start_prefetcher() {
        if (pf_thread.joinable()) return;
        pf_thread = std::thread([this]() {
            while (true) {
                std::vector<std::pair<int, int>> batch;
                {
                    std::unique_lock<std::mutex> lk(pf_mu);
                    pf_cv.wait(lk, [&]() { return pf_stop || !pf_req.empty(); });
                    if (pf_stop) break;
                    batch.swap(pf_req);
                }
                // Sort by file offset for sequential NVMe prefetch throughput
                std::sort(batch.begin(), batch.end(), [&](const auto & a, const auto & b) {
                    const uint64_t oa = ecache.layers[a.first].gu_off + (uint64_t) a.second * ecache.layers[a.first].gu_bytes;
                    const uint64_t ob = ecache.layers[b.first].gu_off + (uint64_t) b.second * ecache.layers[b.first].gu_bytes;
                    return oa < ob;
                });
                for (const auto & [il, ex] : batch) {
                    if (pf_stop) break;
                    const auto & d  = ecache.layers[il];
                    const auto & gr = ecache.groups[d.group];
                    StagedExp se;
                    se.il = il; se.ex = ex;
                    se.gu.resize(gr.gu_bytes);
                    se.dn.resize(gr.dn_bytes);
                    bool ok = pread(gguf.fd_nocache, se.gu.data(), gr.gu_bytes,
                                    (off_t) (d.gu_off + (uint64_t) ex * d.gu_bytes)) == (ssize_t) gr.gu_bytes;
                    if (ok && gr.split_gu) {
                        se.up.resize(gr.up_bytes);
                        ok = pread(gguf.fd_nocache, se.up.data(), gr.up_bytes,
                                   (off_t) (d.up_off + (uint64_t) ex * d.up_bytes)) == (ssize_t) gr.up_bytes;
                    }
                    if (ok) {
                        ok = pread(gguf.fd_nocache, se.dn.data(), gr.dn_bytes,
                                   (off_t) (d.dn_off + (uint64_t) ex * d.dn_bytes)) == (ssize_t) gr.dn_bytes;
                    }
                    if (ok) {
                        std::lock_guard<std::mutex> lk(pf_mu);
                        pf_done.push_back(std::move(se));
                    }
                }
            }
        });
    }

    void drain_prefetched() {
        std::vector<StagedExp> ready;
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            ready.swap(pf_done);
        }
        for (const auto & se : ready) {
            ecache.install_staged(se.il, se.ex, se.gu.data(),
                                  se.up.empty() ? nullptr : se.up.data(), se.dn.data());
            st.bytes_read += se.gu.size() + se.up.size() + se.dn.size();
        }
    }

    std::string arch_name() const override { return "qwen4exp"; }
    int  n_vocab()     const override { return hp.n_vocab; }
    int  n_vocab_pad() const override { return hp.n_vocab_pad; }
    int  pos()         const override { return n_past; }
    void set_dump(DumpFn fn) override { dump = std::move(fn); }
    const Stats & stats() const override { return st; }

    bool init(const Options & o, std::string & err) override {
        opt = o;
        UB = std::max(1, opt.ubatch);
        io.start(opt.io_threads);

        if (!gguf.open(opt.model, err)) return false;

        // 1. Parse Qwen4 hyperparameters from GGUF metadata
        const std::string arch = gguf.get_str("general.architecture", "qwen4exp");
        auto k = [&](const std::string & suffix) { return arch + "." + suffix; };

        hp.n_embd        = (int) gguf.get_u32(k("embedding_length"), 2048);
        const int block_count = (int) gguf.get_u32(k("block_count"), 40);
        const int nextn_layers = (int) gguf.get_u32(k("nextn_predict_layers"), 0);
        hp.n_layer = block_count - nextn_layers;
        if (hp.n_layer <= 0) hp.n_layer = block_count;
        hp.n_head        = (int) gguf.get_u32(k("attention.head_count"), 16);
        hp.n_head_kv     = (int) gguf.get_u32(k("attention.head_count_kv"), 2);
        hp.head_dim      = (int) gguf.get_u32(k("attention.key_length"), 256);
        hp.rope_dim      = (int) gguf.get_u32(k("rope.dimension_count"), 64);
        hp.rope_base     = gguf.get_f32(k("rope.freq_base"), 10000000.0f);
        hp.rms_eps       = gguf.get_f32(k("attention.layer_norm_rms_epsilon"), 1e-6f);
        hp.n_expert      = (int) gguf.get_u32(k("expert_count"), 256);
        hp.n_expert_used = (int) gguf.get_u32(k("expert_used_count"), 8);
        hp.n_ff_exp      = (int) gguf.get_u32(k("expert_feed_forward_length"), 512);
        hp.n_ff_shexp    = (int) gguf.get_u32(k("expert_shared_feed_forward_length"), 512);
        hp.exp_w_scale   = gguf.get_f32(k("expert_weights_scale"), 1.0f);
        hp.hc            = (int) gguf.get_u32(k("hyper_connection.count"), 4);
        hp.hc_low_rank   = (int) gguf.get_u32(k("hyper_connection.low_rank"), 64);
        hp.ssm_d_conv    = (int) gguf.get_u32(k("ssm.conv_kernel"), 4);
        hp.ssm_d_inner   = (int) gguf.get_u32(k("ssm.inner_size"), 4096);
        hp.ssm_d_state   = (int) gguf.get_u32(k("ssm.state_size"), 128);
        hp.ssm_dt_rank   = (int) gguf.get_u32(k("ssm.time_step_rank"), 32);
        hp.ssm_n_group   = (int) gguf.get_u32(k("ssm.group_count"), 16);

        // Recurrent layer mask (default 3:1 Gated DeltaNet : QSA)
        const uint32_t full_interval = gguf.get_u32(k("full_attention_interval"), 4);
        hp.is_recr.resize(hp.n_layer);
        for (int il = 0; il < hp.n_layer; ++il) {
            hp.is_recr[il] = ((il + 1) % (int) std::max(1u, full_interval) != 0);
        }

        // PLE / Engram metadata
        auto ple_layers = gguf.get_u32_arr(k("ple.layers"));
        if (!ple_layers.empty()) {
            hp.ple_layer       = (int) ple_layers[0];
            hp.ple_ngram_size  = (int) gguf.get_u32(k("ple.ngram_size"), 3);
            hp.ple_heads_per   = (int) gguf.get_u32(k("ple.heads_per_ngram"), 8);
            hp.ple_n_heads     = (hp.ple_ngram_size - 1) * hp.ple_heads_per;
            hp.ple_head_dim    = (int) gguf.get_u32(k("embedding_length_per_layer_input"),
                                       gguf.get_u32(k("embedding_length_per_layer"), 128));
            hp.ple_conv_kernel = (int) gguf.get_u32(k("ple.conv_kernel"), 4);
            hp.ple_eos_id      = (int) gguf.get_u32(k("ple.eos_token_id"), 151645);
            hp.ple_multipliers = gguf.get_u64_arr(k("ple.layer_multipliers"));
            hp.ple_head_offsets = gguf.get_u32_arr(k("ple.head_offsets"));
            hp.ple_head_vocabs  = gguf.get_u32_arr(k("ple.head_vocab_sizes"));
        }

        // 2. Compile Metal shaders
        const std::vector<std::string> shaders = {
            opt.shader_dir + "/ggml_mv.metal",
            opt.shader_dir + "/smol_common.metal",
            opt.shader_dir + "/qwen4exp.metal",
        };
        if (!rt.init(opt.model, shaders, opt.mlock, opt.verbose, err)) return false;

        // 3. Classify tensors: resident vs SSD-streamed (MoE experts, token_embd, 20.5B Engram/PLE)
        if (const auto * te = gguf.find("token_embd.weight")) {
            tok_embd = *te;
            hp.n_vocab = (int) te->ne[1];
            hp.n_vocab_pad = hp.n_vocab;
        } else {
            err = "GGUF missing token_embd.weight";
            return false;
        }
        if (const auto * pe = gguf.find("per_layer_token_embd.weight")) {
            ple_embd = *pe;
            if (opt.verbose) {
                fprintf(stderr, "smol: Qwen4 Engram/PLE table on SSD (%.2f GiB, 0 MiB wired RAM)\n",
                        (double) pe->nbytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
        if (const auto * ps = gguf.find("per_layer_token_embd.scale")) {
            float sc = 1.0f;
            if (pread(gguf.fd_cached, &sc, sizeof(float), (off_t) ps->file_off) == sizeof(float)) ple_scale = sc;
        }

        // Collect resident tensors into a single page-aligned Metal buffer
        // Any 1D/norm/bias/conv1d/ssm_a tensor stored as F16/BF16 is widened to F32 on load;
        // any 2D BF16 projection (e.g. output_hc_down/up) is converted to F16 on load;
        // optional on-load requantization (SMOL_LM_QUANT=q3_k|q4_0|q4_k|raw, SMOL_DENSE_QUANT=q4_k|q4_0|raw)
        // shrinks resident RAM by ~500 MiB and cuts decode DRAM bandwidth by ~35%!
        auto parse_qtype = [](const char * env_name, ggml_type def_t) -> ggml_type {
            const char * v = getenv(env_name);
            if (!v || !*v) return def_t;
            if (strcmp(v, "raw")  == 0 || strcmp(v, "0") == 0) return GGML_TYPE_COUNT;
            if (strcmp(v, "q3_k") == 0 || strcmp(v, "Q3_K") == 0) return GGML_TYPE_Q3_K;
            if (strcmp(v, "q4_k") == 0 || strcmp(v, "Q4_K") == 0) return GGML_TYPE_Q4_K;
            if (strcmp(v, "q4_0") == 0 || strcmp(v, "Q4_0") == 0) return GGML_TYPE_Q4_0;
            return def_t;
        };
        const ggml_type lm_qtype    = parse_qtype("SMOL_LM_QUANT",    GGML_TYPE_Q3_K);
        const ggml_type dense_qtype = parse_qtype("SMOL_DENSE_QUANT", GGML_TYPE_Q4_K);

        struct ResLoadItem {
            TensorInfo * dst; ggml_type src_type; uint64_t src_off; size_t src_bytes;
            int64_t n_elems; int conv_mode; // 0=raw, 1=to_f32, 2=bf16_to_f16, 3=requant
        };
        std::vector<ResLoadItem> res_list;
        size_t res_bytes = 0, raw_res_bytes = 0;
        auto want_res = [&](const std::string & name, TensorInfo & dst, bool req = false, bool force_f32 = false,
                            ggml_type target_q = GGML_TYPE_COUNT) -> bool {
            const auto * ti = gguf.find(name);
            if (!ti) {
                if (req) { err = "missing required GGUF tensor: " + name; return false; }
                return true;
            }
            dst = *ti;
            dst.resident = true;
            raw_res_bytes += ti->nbytes;
            const int64_t ne_tot = ti->ne[0] * ti->ne[1] * ti->ne[2] * ti->ne[3];
            int cmode = 0;
            if (force_f32 && ti->type != GGML_TYPE_F32) {
                cmode         = 1;
                dst.type      = GGML_TYPE_F32;
                dst.nbytes    = (size_t) ne_tot * sizeof(float);
                dst.row_bytes = (size_t) ti->ne[0] * sizeof(float);
            } else if (!force_f32 && ti->type == GGML_TYPE_BF16) {
                cmode         = 2;
                dst.type      = GGML_TYPE_F16;
                dst.nbytes    = (size_t) ne_tot * sizeof(ggml_fp16_t);
                dst.row_bytes = (size_t) ti->ne[0] * sizeof(ggml_fp16_t);
            } else if (!force_f32 && target_q != GGML_TYPE_COUNT && target_q != ti->type &&
                       (ti->ne[0] % (int64_t) ggml_blck_size(target_q) == 0)) {
                const size_t new_rb = ggml_row_size(target_q, ti->ne[0]);
                const size_t new_nb = new_rb * (size_t) (ne_tot / ti->ne[0]);
                if (new_nb < ti->nbytes) {
                    cmode         = 3;
                    dst.type      = target_q;
                    dst.row_bytes = new_rb;
                    dst.nbytes    = new_nb;
                }
            }
            dst.buf_off = (res_bytes + 255u) & ~255u;
            res_bytes = dst.buf_off + dst.nbytes;
            res_list.push_back({&dst, ti->type, ti->file_off, ti->nbytes, ne_tot, cmode});
            return true;
        };

        if (!want_res("output_hc_norm.weight", hc_head_norm, true, true)) return false;
        if (!want_res("output_hc_down.weight", hc_head_down, true)) return false;
        if (!want_res("output_hc_up.weight",   hc_head_up,   true)) return false;
        if (!want_res("output.weight",       output,       false, false, lm_qtype)) return false;
        if (!output.ok()) {
            // Tied embeddings: load token_embd as resident output head
            if (!want_res("token_embd.weight", output, true, false, lm_qtype)) return false;
        }

        L.resize(hp.n_layer);
        std::vector<ExpertLayerDesc> exp_descs(hp.n_layer);

        for (int il = 0; il < hp.n_layer; ++il) {
            auto & l = L[il];
            l.is_recr = hp.is_recr[il];
            l.is_ple  = (il == hp.ple_layer);
            const std::string p = "blk." + std::to_string(il) + ".";

            // Keep sensitive 4-stream Hyper-Connection highway projections in full raw precision
            want_res(p + "hc_attn_norm.weight",        l.hc_attn_norm, true, true);
            want_res(p + "hc_attn_up.weight",          l.hc_attn_up,   true);
            want_res(p + "hc_attn_down_inject.weight", l.hc_attn_down_inject, false);
            if (!l.hc_attn_down_inject.ok()) {
                want_res(p + "hc_attn_down.weight",    l.hc_attn_down, true);
                want_res(p + "hc_attn_inject.weight",  l.hc_attn_inject, true);
            }
            want_res(p + "hc_ffn_norm.weight",         l.hc_ffn_norm, true, true);
            want_res(p + "hc_ffn_up.weight",           l.hc_ffn_up,   true);
            want_res(p + "hc_ffn_down_inject.weight",  l.hc_ffn_down_inject, false);
            if (!l.hc_ffn_down_inject.ok()) {
                want_res(p + "hc_ffn_down.weight",     l.hc_ffn_down, true);
                want_res(p + "hc_ffn_inject.weight",   l.hc_ffn_inject, true);
            }

            if (l.is_recr) {
                want_res(p + "attn_qkv_gate.weight",      l.wqkv_z, false, false, dense_qtype);
                if (!l.wqkv_z.ok()) {
                    want_res(p + "attn_qkv.weight",       l.wqkv, true, false, dense_qtype);
                    want_res(p + "attn_gate.weight",      l.wqkv_gate, true, false, dense_qtype);
                }
                want_res(p + "ssm_conv1d.weight",         l.ssm_conv1d, true, true);
                want_res(p + "ssm_dt.bias",               l.ssm_dt, true, true);
                want_res(p + "ssm_a",                     l.ssm_a, true, true);
                want_res(p + "ssm_beta_alpha.weight", l.ssm_beta_alpha_cat, false);
                if (!l.ssm_beta_alpha_cat.ok()) want_res(p + "ssm_beta_alpha_cat.weight", l.ssm_beta_alpha_cat, false);
                if (!l.ssm_beta_alpha_cat.ok()) {
                    want_res(p + "ssm_beta.weight",       l.ssm_beta, true);
                    want_res(p + "ssm_alpha.weight",      l.ssm_alpha, true);
                }
                want_res(p + "ssm_norm.weight",           l.ssm_norm, true, true);
                want_res(p + "ssm_out.weight",            l.ssm_out, true, false, dense_qtype);
            } else {
                want_res(p + "attn_q.weight",             l.wq, true, false, dense_qtype);
                want_res(p + "attn_k.weight",             l.wk, true, false, dense_qtype);
                want_res(p + "attn_v.weight",             l.wv, true, false, dense_qtype);
                want_res(p + "attn_output.weight",        l.wo, true, false, dense_qtype);
                want_res(p + "attn_q_norm.weight",        l.attn_q_norm, true, true);
                want_res(p + "attn_k_norm.weight",        l.attn_k_norm, true, true);
            }

            if (l.is_ple) {
                want_res(p + "ple_key.weight",        l.ple_key, true);
                want_res(p + "ple_value.weight",      l.ple_value, true);
                want_res(p + "ple_norm_key.weight",   l.ple_norm_key, true, true);
                want_res(p + "ple_norm_query.weight", l.ple_norm_query, true, true);
                want_res(p + "ple_norm_conv.weight",  l.ple_norm_conv, true, true);
                want_res(p + "ple_conv1d.weight",     l.ple_conv1d, true, true);
            }

            want_res(p + "ffn_gate_inp.weight",       l.ffn_gate_inp, false);
            want_res(p + "ffn_gate_inp_shexp.weight", l.ffn_gate_inp_shexp, false);
            want_res(p + "ffn_gate_shexp.weight",     l.ffn_gate_shexp, false, false, dense_qtype);
            want_res(p + "ffn_up_shexp.weight",       l.ffn_up_shexp, false, false, dense_qtype);
            want_res(p + "ffn_down_shexp.weight",     l.ffn_down_shexp, false, false, dense_qtype);
            l.has_shexp = l.ffn_up_shexp.ok() && l.ffn_gate_shexp.ok() && l.ffn_down_shexp.ok();

            // SSD-streamed MoE expert tensors (never pinned in resident buffer!)
            const auto * t_gu = gguf.find(p + "ffn_gate_up_exps.weight");
            const auto * t_g  = gguf.find(p + "ffn_gate_exps.weight");
            const auto * t_u  = gguf.find(p + "ffn_up_exps.weight");
            const auto * t_dn = gguf.find(p + "ffn_down_exps.weight");
            if (t_dn && (t_gu || (t_g && t_u))) {
                auto & ed = exp_descs[il];
                ed.dn_type  = t_dn->type;
                ed.dn_bytes = t_dn->nbytes / (size_t) hp.n_expert;
                ed.dn_off   = t_dn->file_off;
                if (t_gu) {
                    ed.gu_type  = t_gu->type;
                    ed.gu_bytes = t_gu->nbytes / (size_t) hp.n_expert;
                    ed.gu_off   = t_gu->file_off;
                } else {
                    ed.gu_type  = t_g->type;
                    ed.up_type  = t_u->type;
                    ed.gu_bytes = t_g->nbytes / (size_t) hp.n_expert;
                    ed.gu_off   = t_g->file_off;
                    ed.up_bytes = t_u->nbytes / (size_t) hp.n_expert;
                    ed.up_off   = t_u->file_off;
                }
            }
        }

        // Load all resident weights into Metal buffer (widening norms to F32 and converting BF16 projections to F16)
        res = rt.buf_vm(res_bytes, true);
        if (!res) { err = "failed to allocate resident weights buffer"; return false; }
        std::vector<IOPool::Job> rjobs;
        rjobs.reserve(res_list.size());
        for (const auto & item : res_list) {
            if (item.conv_mode == 0) {
                rjobs.push_back({gguf.fd_nocache, item.src_off, item.src_bytes, (uint8_t *) res.contents + item.dst->buf_off, nullptr});
            }
        }
        if (!io.run_all(rjobs)) { err = "failed reading resident weights from GGUF"; return false; }
        for (const auto & item : res_list) {
            if (item.conv_mode != 0) {
                std::vector<uint8_t> raw(item.src_bytes);
                if (pread(gguf.fd_cached, raw.data(), item.src_bytes, (off_t) item.src_off) != (ssize_t) item.src_bytes) {
                    err = "failed reading converted tensor: " + item.dst->name;
                    return false;
                }
                const auto to_f = ggml_get_type_traits(item.src_type)->to_float;
                if (item.conv_mode == 1) {
                    float * dst_f = (float *) ((uint8_t *) res.contents + item.dst->buf_off);
                    if (to_f) to_f(raw.data(), dst_f, item.n_elems);
                    else      memset(dst_f, 0, (size_t) item.n_elems * sizeof(float));
                } else if (item.conv_mode == 2) {
                    std::vector<float> tmp((size_t) item.n_elems);
                    if (to_f) to_f(raw.data(), tmp.data(), item.n_elems);
                    ggml_fp16_t * dst_h = (ggml_fp16_t *) ((uint8_t *) res.contents + item.dst->buf_off);
                    ggml_fp32_to_fp16_row(tmp.data(), dst_h, item.n_elems);
                } else if (item.conv_mode == 3) {
                    const int64_t ne0 = item.dst->ne[0];
                    const int64_t nrows = item.n_elems / ne0;
                    const size_t src_rb = ggml_row_size(item.src_type, ne0);
                    const size_t dst_rb = item.dst->row_bytes;
                    uint8_t * dst_base = (uint8_t *) res.contents + item.dst->buf_off;
                    const int nth = (nrows >= 256) ? 4 : 1;
                    auto worker = [&](int tid) {
                        const int64_t r0 = (nrows * tid) / nth;
                        const int64_t r1 = (nrows * (tid + 1)) / nth;
                        const int64_t chunk = 64;
                        std::vector<float> fbuf((size_t) (chunk * ne0));
                        for (int64_t r = r0; r < r1; r += chunk) {
                            const int64_t n = std::min(chunk, r1 - r);
                            for (int64_t k = 0; k < n; ++k) {
                                const uint8_t * sr = raw.data() + (size_t) (r + k) * src_rb;
                                float * fr = fbuf.data() + (size_t) k * ne0;
                                if (item.src_type == GGML_TYPE_F32) memcpy(fr, sr, (size_t) ne0 * 4);
                                else if (to_f) to_f(sr, fr, ne0);
                            }
                            ggml_quantize_chunk(item.dst->type, fbuf.data(), dst_base + (size_t) r * dst_rb,
                                                0, n, ne0, nullptr);
                        }
                    };
                    if (nth == 1) {
                        worker(0);
                    } else {
                        std::vector<std::thread> ths;
                        for (int t = 0; t < nth; ++t) ths.emplace_back(worker, t);
                        for (auto & th : ths) th.join();
                    }
                }
            }
        }
        if (opt.verbose) {
            fprintf(stderr, "smol: Qwen4 resident weights %.1f MiB (raw %.1f MiB, saved %.1f MiB, %zu tensors)\n",
                    (double) res_bytes / 1048576.0, (double) raw_res_bytes / 1048576.0,
                    (double) (raw_res_bytes > res_bytes ? raw_res_bytes - res_bytes : 0) / 1048576.0,
                    res_list.size());
        }

        // 4. Initialize generalized RAM+SSD ExpertCache
        if (!ecache.init(rt, hp.n_layer, hp.n_expert, exp_descs, opt.cache_mib, opt.verbose, err)) return false;

        // 5. Allocate DeltaNet recurrent states & Q8_0 KV caches
        const int conv_ch = 2 * hp.ssm_n_group * hp.ssm_d_state + hp.ssm_dt_rank * hp.ssm_d_state;
        gdn_conv_st.resize(hp.n_layer, nil);
        gdn_ssm_st.resize(hp.n_layer, nil);
        kc.resize(hp.n_layer, nil); vc.resize(hp.n_layer, nil);
        ks.resize(hp.n_layer, nil); vs.resize(hp.n_layer, nil);

        size_t kv_tot = 0, ssm_tot = 0;
        const int kvw = hp.n_head_kv * hp.head_dim;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recr[il]) {
                const size_t cb = (size_t) conv_ch * (size_t) std::max(1, hp.ssm_d_conv - 1) * sizeof(float);
                const size_t sb = (size_t) hp.ssm_dt_rank * (size_t) hp.ssm_d_state * (size_t) hp.ssm_d_state * sizeof(float);
                gdn_conv_st[il] = rt.buf(cb);
                gdn_ssm_st[il]  = rt.buf(sb);
                ssm_tot += cb + sb;
            } else {
                const size_t qb = (size_t) opt.n_ctx * (size_t) kvw;
                const size_t sb = (size_t) opt.n_ctx * (size_t) (kvw / 32) * 2;
                kc[il] = rt.buf_vm(qb, false);
                vc[il] = rt.buf_vm(qb, false);
                ks[il] = rt.buf_vm(sb, false);
                vs[il] = rt.buf_vm(sb, false);
                kv_tot += 2 * (qb + sb);
            }
        }
        if (hp.ple_layer >= 0 && hp.ple_conv_kernel > 1) {
            const size_t pb = (size_t) hp.hc * hp.n_embd * (size_t) (hp.ple_conv_kernel - 1) * (size_t) hp.ple_ngram_size * sizeof(float);
            ple_conv_st = rt.buf(pb);
        }
        if (opt.verbose) {
            fprintf(stderr, "smol: Qwen4 states: DeltaNet %.1f MiB (fixed) + QSA Q8_0 KV %.1f MiB (n_ctx=%d)\n",
                    ssm_tot / 1048576.0, kv_tot / 1048576.0, opt.n_ctx);
        }

        // 6. Allocate scratch buffers for ubatch UB
        auto fbuf = [&](size_t n) { return rt.buf(n * sizeof(float)); };
        const size_t hc_dim = (size_t) hp.hc * hp.n_embd;
        b_res_hc   = fbuf((size_t) UB * hc_dim);
        b_xn       = fbuf((size_t) UB * hc_dim);
        b_cur      = fbuf((size_t) UB * hp.n_embd);
        b_lo       = fbuf((size_t) UB * (hp.hc_low_rank + hp.hc));
        b_gate     = fbuf((size_t) UB * hc_dim);
        b_inj      = fbuf((size_t) UB * hp.hc);
        b_qkv      = fbuf((size_t) UB * (conv_ch + hp.ssm_d_inner));
        b_z        = fbuf((size_t) UB * hp.ssm_d_inner);
        b_conv     = fbuf((size_t) UB * conv_ch);
        b_beta     = fbuf((size_t) UB * hp.ssm_dt_rank * 2);
        b_alpha    = fbuf((size_t) UB * hp.ssm_dt_rank);
        b_attn_out = fbuf((size_t) UB * std::max(hp.ssm_d_inner, hp.n_head * hp.head_dim));
        b_q        = fbuf((size_t) UB * hp.n_head * hp.head_dim * 2);
        b_q_gate   = fbuf((size_t) UB * hp.n_head * hp.head_dim);
        b_k        = fbuf((size_t) UB * kvw);
        b_v        = fbuf((size_t) UB * kvw);
        if (hp.ple_layer >= 0) {
            b_ple_emb = fbuf((size_t) UB * hp.ple_n_heads * hp.ple_head_dim);
            b_ple_k   = fbuf((size_t) UB * hc_dim);
            b_ple_v   = fbuf((size_t) UB * hp.n_embd);
            b_ple_kn  = fbuf((size_t) UB * hc_dim);
            b_ple_qn  = fbuf((size_t) UB * hc_dim);
            b_ple_g   = fbuf((size_t) UB * hc_dim);
            b_ple_n   = fbuf((size_t) UB * hc_dim);
        }
        b_router  = fbuf((size_t) UB * hp.n_expert);
        b_shexp_g = fbuf((size_t) UB * hp.n_ff_shexp);
        b_shexp_u = fbuf((size_t) UB * hp.n_ff_shexp);
        b_shexp_h = fbuf((size_t) UB * hp.n_ff_shexp);
        b_shexp_o = fbuf((size_t) UB * hp.n_embd);
        b_shexp_s = fbuf((size_t) UB);
        b_xg      = fbuf((size_t) UB * hp.n_expert_used * hp.n_embd);
        b_gu      = fbuf((size_t) UB * hp.n_expert_used * 2 * hp.n_ff_exp);
        b_up      = fbuf((size_t) UB * hp.n_expert_used * hp.n_ff_exp);
        b_h       = fbuf((size_t) UB * hp.n_expert_used * hp.n_ff_exp);
        b_y       = fbuf((size_t) UB * hp.n_expert_used * hp.n_embd);
        b_moe     = fbuf((size_t) UB * hp.n_embd);
        b_wts     = fbuf((size_t) UB * hp.n_expert_used);
        b_rows    = rt.buf((size_t) UB * hp.n_expert_used * sizeof(int32_t));
        b_logits  = fbuf((size_t) hp.n_vocab_pad);
        b_sel_slots = rt.buf((size_t) hp.n_expert_used * sizeof(int32_t));
        b_sel_wts   = fbuf((size_t) hp.n_expert_used);
        b_miss_log     = rt.buf((size_t) hp.n_layer * hp.n_expert_used * sizeof(int32_t));
        b_hit_log      = rt.buf((size_t) hp.n_layer * hp.n_expert_used * sizeof(int32_t));
        b_dom_miss_log = rt.buf((size_t) hp.n_layer * hp.n_expert_used * sizeof(int32_t));
        b_dom_miss_cnt = rt.buf(sizeof(int32_t));

        // Build snapshot slice table for fast parallel DeltaNet+PLE rollback in Chunked Speculative mode
        size_t bak_tot = 0;
        gdn_bak_slices.clear();
        for (int il = 0; il < hp.n_layer; ++il) {
            if (gdn_conv_st[il]) {
                gdn_bak_slices.push_back({il, gdn_conv_st[il], bak_tot, gdn_conv_st[il].length});
                bak_tot += gdn_conv_st[il].length;
            }
            if (gdn_ssm_st[il]) {
                gdn_bak_slices.push_back({il, gdn_ssm_st[il], bak_tot, gdn_ssm_st[il].length});
                bak_tot += gdn_ssm_st[il].length;
            }
        }
        if (ple_conv_st) {
            gdn_bak_slices.push_back({hp.ple_layer, ple_conv_st, bak_tot, ple_conv_st.length});
            bak_tot += ple_conv_st.length;
        }
        if (gpu_route_mode == 3) {
            gdn_bak.resize(bak_tot);
            res_hc_bak.resize(hc_dim);
        }

        if (gpu_route_mode > 0) start_prefetcher();
        if (output.type == GGML_TYPE_Q3_K && cpu_lm_frac > 0.0f) {
            ev_lm = [rt.dev newSharedEvent];
            ev_lm.signaledValue = 0;
            cpu_pool.start(4);
            if (opt.verbose) {
                fprintf(stderr, "smol: 4-P-core NEON SDOT Q3_K LM-head split active (cpu_frac=%.2f)\n", cpu_lm_frac);
            }
        }
        reset();
        return true;
    }

    void reset() override {
        n_past = 0;
        tok_history.clear();
        for (int il = 0; il < hp.n_layer; ++il) {
            if (gdn_conv_st[il]) memset(gdn_conv_st[il].contents, 0, gdn_conv_st[il].length);
            if (gdn_ssm_st[il])  memset(gdn_ssm_st[il].contents,  0, gdn_ssm_st[il].length);
        }
        if (ple_conv_st) memset(ple_conv_st.contents, 0, ple_conv_st.length);
    }

    void save_state(StateSnapshot & out) const override {
        out.arch = "qwen4exp";
        out.n_past = n_past;
        size_t tot = sizeof(uint32_t) + tok_history.size() * sizeof(int32_t);
        const int kvw = hp.n_head_kv * hp.head_dim;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recr[il]) {
                tot += gdn_conv_st[il].length + gdn_ssm_st[il].length;
            } else {
                const size_t qb = (size_t) n_past * (size_t) kvw;
                const size_t sb = (size_t) n_past * (size_t) (kvw / 32) * 2;
                tot += 2 * (qb + sb);
            }
        }
        if (ple_conv_st) tot += ple_conv_st.length;
        out.payload.resize(tot);
        uint8_t * dst = out.payload.data();
        const uint32_t hsz = (uint32_t) tok_history.size();
        memcpy(dst, &hsz, sizeof(hsz)); dst += sizeof(hsz);
        if (hsz > 0) { memcpy(dst, tok_history.data(), hsz * sizeof(int32_t)); dst += hsz * sizeof(int32_t); }
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recr[il]) {
                memcpy(dst, gdn_conv_st[il].contents, gdn_conv_st[il].length); dst += gdn_conv_st[il].length;
                memcpy(dst, gdn_ssm_st[il].contents,  gdn_ssm_st[il].length);  dst += gdn_ssm_st[il].length;
            } else if (n_past > 0) {
                const size_t qb = (size_t) n_past * (size_t) kvw;
                const size_t sb = (size_t) n_past * (size_t) (kvw / 32) * 2;
                memcpy(dst, kc[il].contents, qb); dst += qb;
                memcpy(dst, vc[il].contents, qb); dst += qb;
                memcpy(dst, ks[il].contents, sb); dst += sb;
                memcpy(dst, vs[il].contents, sb); dst += sb;
            }
        }
        if (ple_conv_st) { memcpy(dst, ple_conv_st.contents, ple_conv_st.length); }
    }

    void restore_state(const StateSnapshot & in) override {
        if (in.arch != "qwen4exp" || in.payload.size() < sizeof(uint32_t)) return;
        n_past = in.n_past;
        const uint8_t * src = in.payload.data();
        uint32_t hsz = 0;
        memcpy(&hsz, src, sizeof(hsz)); src += sizeof(hsz);
        tok_history.resize(hsz);
        if (hsz > 0) { memcpy(tok_history.data(), src, hsz * sizeof(int32_t)); src += hsz * sizeof(int32_t); }
        const int kvw = hp.n_head_kv * hp.head_dim;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recr[il]) {
                memcpy(gdn_conv_st[il].contents, src, gdn_conv_st[il].length); src += gdn_conv_st[il].length;
                memcpy(gdn_ssm_st[il].contents,  src, gdn_ssm_st[il].length);  src += gdn_ssm_st[il].length;
            } else if (n_past > 0) {
                const size_t qb = (size_t) n_past * (size_t) kvw;
                const size_t sb = (size_t) n_past * (size_t) (kvw / 32) * 2;
                memcpy(kc[il].contents, src, qb); src += qb;
                memcpy(vc[il].contents, src, qb); src += qb;
                memcpy(ks[il].contents, src, sb); src += sb;
                memcpy(vs[il].contents, src, sb); src += sb;
            }
        }
        if (ple_conv_st) { memcpy(ple_conv_st.contents, src, ple_conv_st.length); }
    }

    // Standard ggml Metal mat-vec / mat-mat projection (T rows of in_buf @ W^T -> out_buf)
    void proj(id<MTLComputeCommandEncoder> enc, const TensorInfo & w,
              id<MTLBuffer> in_buf, size_t in_off, int T,
              id<MTLBuffer> out_buf, size_t out_off) {
        rt.proj_ggml(enc, w.type, w.ne[0], w.ne[1], res, w.buf_off, in_buf, in_off, T, out_buf, out_off);
        st.n_disp++;
    }

    // Compute Qwen4 Layer-2 Engram/PLE n-gram hash rows and lazy-read from SSD
    void load_ple_rows(const int32_t * tokens, int T) {
        if (hp.ple_layer < 0 || !ple_embd.ok()) return;
        const int n_gram   = hp.ple_ngram_size;
        const int n_heads  = hp.ple_n_heads;
        const int per_gram = hp.ple_heads_per;
        const int eos      = hp.ple_eos_id;
        std::vector<int32_t> row_ids((size_t) T * (size_t) n_heads, 0);

        for (int i = 0; i < T; ++i) {
            std::vector<int64_t> ctx(n_gram, eos);
            ctx[0] = tokens[i];
            bool cut = false;
            const int global_p = n_past + i;
            for (int s = 1; s < n_gram; ++s) {
                const int prev_p = global_p - s;
                const int32_t t = (cut || prev_p < 0) ? -1
                                : (prev_p < n_past ? tok_history[prev_p] : tokens[prev_p - n_past]);
                cut = cut || (t < 0) || (t == eos);
                ctx[s] = cut ? eos : t;
            }
            for (int n = 2; n <= n_gram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * hp.ple_multipliers[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * hp.ple_multipliers[j];
                const int base = (n - 2) * per_gram;
                for (int g = 0; g < per_gram; ++g) {
                    const int h = base + g;
                    row_ids[(size_t) i * n_heads + h] =
                        (int32_t) (mixed % hp.ple_head_vocabs[h] + hp.ple_head_offsets[h]);
                }
            }
        }
        gguf.read_rows_f32_parallel(io, ple_embd, row_ids.data(), (int) row_ids.size(),
                                    (float *) b_ple_emb.contents, ple_scale, &st.ple_bytes);
        st.ple_reads += row_ids.size();
    }

    const float * eval_ubatch(const int32_t * tokens, int T, bool want_logits) {
        const double t0 = now_s();
        const int hc_dim = hp.hc * hp.n_embd;
        const bool prof = getenv("SMOL_PROFILE") && atoi(getenv("SMOL_PROFILE")) != 0;

        // 1. Lazy-read token embeddings from SSD and replicate across hc streams
        std::vector<float> emb_tmp((size_t) T * hp.n_embd);
        gguf.read_rows_f32_parallel(io, tok_embd, tokens, T, emb_tmp.data(), 1.0f, &st.bytes_read);
        float * r_hc = (float *) b_res_hc.contents;
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < hp.hc; ++c) {
                memcpy(r_hc + ((size_t) t * hp.hc + c) * hp.n_embd,
                       emb_tmp.data() + (size_t) t * hp.n_embd,
                       (size_t) hp.n_embd * sizeof(float));
            }
        }
        const double t_emb = now_s();
        // Lazy-read Layer-2 Engram/PLE rows from SSD (0 MiB wired RAM!)
        load_ple_rows(tokens, T);
        const double t_ple = now_s();

        auto bar = [&](id<MTLComputeCommandEncoder> e) {
            if (rt.use_concurrent) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        auto new_enc = [&](id<MTLCommandBuffer> cb) {
            return rt.use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                     : [cb computeCommandEncoder];
        };

        auto run_hc_mix = [&](id<MTLComputeCommandEncoder> enc,
                              const TensorInfo & wn, const TensorInfo & wd, const TensorInfo & wu,
                              const TensorInfo & wi, const TensorInfo & wdi) {
            struct { int32_t n, nrows; float eps; int32_t w_rows; } na = {hp.n_embd, T * hp.hc, hp.rms_eps, hp.hc};
            [enc setComputePipelineState:rt.pipe("smol_rmsnorm")];
            [enc setBytes:&na length:sizeof(na) atIndex:0];
            [enc setBuffer:b_res_hc offset:0 atIndex:1];
            [enc setBuffer:res offset:wn.buf_off atIndex:2];
            [enc setBuffer:b_xn offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T * hp.hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);

            const float inv_hc = 1.0f / (float) hp.hc;
            if (wdi.ok()) {
                // Packed [T, hc_low_rank + hc] -> split into b_lo (using b_gate as temp) & b_inj, both scaled by 1/hc!
                proj(enc, wdi, b_xn, 0, T, b_gate, 0);
                bar(enc);
                struct { int32_t n0, n1, T; float s0, s1; } spa = {hp.hc_low_rank, hp.hc, T, inv_hc, inv_hc};
                [enc setComputePipelineState:rt.pipe("smol_split_2d")];
                [enc setBytes:&spa length:sizeof(spa) atIndex:0];
                [enc setBuffer:b_gate offset:0 atIndex:1];
                [enc setBuffer:b_lo   offset:0 atIndex:2];
                [enc setBuffer:b_inj  offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(hp.hc_low_rank + hp.hc, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            } else {
                proj(enc, wd, b_xn, 0, T, b_lo, 0);
                if (wi.ok()) proj(enc, wi, b_xn, 0, T, b_inj, 0);
                bar(enc);
                struct { int32_t n; float f0, f1; int32_t i0; } sa0 = {T * hp.hc_low_rank, inv_hc, 0, 0};
                [enc setComputePipelineState:rt.pipe("smol_scale_inplace")];
                [enc setBytes:&sa0 length:sizeof(sa0) atIndex:0];
                [enc setBuffer:b_lo offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(sa0.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (wi.ok()) {
                    struct { int32_t n; float f0, f1; int32_t i0; } sa1 = {T * hp.hc, inv_hc, 0, 0};
                    [enc setBytes:&sa1 length:sizeof(sa1) atIndex:0];
                    [enc setBuffer:b_inj offset:0 atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(sa1.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bar(enc);
            }
            struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.hc_low_rank, 1.0f, 0, 0};
            [enc setComputePipelineState:rt.pipe("smol_silu_inplace")];
            [enc setBytes:&sa length:sizeof(sa) atIndex:0];
            [enc setBuffer:b_lo offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);

            proj(enc, wu, b_lo, 0, T, b_gate, 0);
            bar(enc);

            struct { int32_t n_embd, hc, T; } hca = {hp.n_embd, hp.hc, T};
            [enc setComputePipelineState:rt.pipe("q4_hc_pre_mix")];
            [enc setBytes:&hca length:sizeof(hca) atIndex:0];
            [enc setBuffer:b_xn offset:0 atIndex:1];
            [enc setBuffer:b_gate offset:0 atIndex:2];
            [enc setBuffer:b_cur offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);
        };

        auto run_hc_combine = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> block_out) {
            struct { int32_t n_embd, hc, T; } hca = {hp.n_embd, hp.hc, T};
            [enc setComputePipelineState:rt.pipe("q4_hc_post_combine")];
            [enc setBytes:&hca length:sizeof(hca) atIndex:0];
            [enc setBuffer:b_res_hc offset:0 atIndex:1];
            [enc setBuffer:block_out offset:0 atIndex:2];
            [enc setBuffer:b_inj offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);
        };

        // Helper for 1-CB/token indirect GPU MoE dispatch (all topk experts in ONE dispatch!)
        auto ind_mv_name = [](ggml_type t) -> const char * {
            switch (t) {
                case GGML_TYPE_IQ1_M:   return "q4_moe_mv_ind_iq1_m";
                case GGML_TYPE_IQ2_S:   return "q4_moe_mv_ind_iq2_s";
                case GGML_TYPE_IQ3_S:   return "q4_moe_mv_ind_iq3_s";
                case GGML_TYPE_IQ3_XXS: return "q4_moe_mv_ind_iq3_xxs";
                default: return nullptr;
            }
        };
        auto can_ind_moe = [&]() -> bool {
            if (T != 1) return false;
            for (const auto & gr : ecache.groups) {
                if (!gr.split_gu) return false;
                if (!ind_mv_name(gr.gu_type) || !ind_mv_name(gr.up_type) || !ind_mv_name(gr.dn_type)) return false;
            }
            return true;
        };
        auto can_gpu_route = [&]() -> bool {
            if ((gpu_route_mode != 1 && gpu_route_mode != 3) || !can_ind_moe()) return false;
            for (const auto & gr : ecache.groups) {
                if (gr.slot_of.empty()) return false;
            }
            return true;
        };

        // Drain any asynchronously prefetched experts into ExpertCache while GPU is idle
        drain_prefetched();
        const bool fast_1cb   = can_gpu_route();
        const bool spec_1cb   = (fast_1cb && gpu_route_mode == 3);
        const bool hybrid_dec = (!fast_1cb && (gpu_route_mode == 2 || gpu_route_mode == 3) && can_ind_moe());
        std::vector<std::pair<int, int>> hybrid_pf;

        id<MTLCommandBuffer> cb1 = nil;
        id<MTLComputeCommandEncoder> enc1 = nil;

        auto proj_ind = [&](id<MTLComputeCommandEncoder> e, ggml_type wt, int ne00, int ne01,
                            id<MTLBuffer> wbank, size_t exp_bytes,
                            id<MTLBuffer> inb, size_t src1_stride, id<MTLBuffer> outb) {
            const auto p = MetalRuntime::mv_params(wt, ne00);
            const size_t row = ggml_row_size(wt, ne00);
            struct {
                int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03;
                int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
                int32_t ne0, ne1, nr0; int16_t r2, r3;
            } a = {
                ne00, ne01, 1, ggml_type_size(wt), row, row * (size_t) ne01, row * (size_t) ne01,
                ne00, 1, 1, 4, (uint64_t) ne00 * 4, (uint64_t) ne00 * 4, (uint64_t) ne00 * 4,
                ne01, 1, p.nr0, 1, 1
            };
            struct { uint64_t exp_bytes, src1_stride; } meta = { (uint64_t) exp_bytes, (uint64_t) src1_stride };
            [e setComputePipelineState:rt.pipe_mv_named(ind_mv_name(wt), p.nsg)];
            [e setBytes:&a length:sizeof(a) atIndex:0];
            [e setBuffer:wbank offset:0 atIndex:1];
            [e setBuffer:inb   offset:0 atIndex:2];
            [e setBuffer:outb  offset:0 atIndex:3];
            [e setBuffer:b_sel_slots offset:0 atIndex:4];
            [e setBytes:&meta length:sizeof(meta) atIndex:5];
            [e setThreadgroupMemoryLength:(p.smem ? ((p.smem + 15u) & ~15u) : 16u) atIndex:0];
            const int64_t ng = (ne01 + p.nr0 * p.nsg - 1) / (p.nr0 * p.nsg);
            [e dispatchThreadgroups:MTLSizeMake(ng, 1, hp.n_expert_used)
                threadsPerThreadgroup:MTLSizeMake(32, p.nsg, 1)];
            st.n_disp++;
        };

        // 2. Execute all 40 decoder layers (Chunked Speculative Exact-Dominant Decode when SMOL_GPU_ROUTE=3!)
        double pf_bak = 0, pf_cb1 = 0, pf_io = 0, pf_amx = 0, pf_cb2 = 0, pf_lm = 0;
        int pf_misses = 0, pf_need = 0, pf_retries = 0;
        const int max_attempts = spec_1cb ? std::max(0, spec_retries) : 0;
        const int chunk_size   = spec_1cb ? std::clamp(spec_chunk, 1, hp.n_layer) : hp.n_layer;
        std::vector<std::pair<int, int>> all_next_pf;

        for (int il0 = 0; il0 < hp.n_layer; il0 += chunk_size) {
        const int il1 = std::min(hp.n_layer, il0 + chunk_size);
        const bool is_last_chunk = (il1 == hp.n_layer);

        // Snapshot ONLY the DeltaNet/PLE states & 32 KiB residual inside this chunk [il0, il1)
        std::vector<BakSlice> chunk_slices;
        if (spec_1cb && !gdn_bak.empty()) {
            const double t_b0 = prof ? now_s() : 0.0;
            chunk_slices.reserve(16);
            for (const auto & sl : gdn_bak_slices) {
                if (sl.il >= il0 && sl.il < il1) chunk_slices.push_back(sl);
            }
            memcpy(res_hc_bak.data(), r_hc, (size_t) hc_dim * sizeof(float));
            if (!chunk_slices.empty()) {
                uint8_t * dst_base = gdn_bak.data();
                const BakSlice * slices = chunk_slices.data();
                dispatch_apply(chunk_slices.size(),
                               dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                               ^(size_t idx) {
                                   memcpy(dst_base + slices[idx].off, slices[idx].buf.contents, slices[idx].len);
                               });
            }
            if (prof) pf_bak += now_s() - t_b0;
        }

        for (int attempt = 0; attempt <= max_attempts; ++attempt) {
            if (attempt > 0) {
                const double t_b0 = prof ? now_s() : 0.0;
                if (!chunk_slices.empty()) {
                    const uint8_t * src_base = gdn_bak.data();
                    const BakSlice * slices = chunk_slices.data();
                    dispatch_apply(chunk_slices.size(),
                                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                   ^(size_t idx) {
                                       memcpy(slices[idx].buf.contents, src_base + slices[idx].off, slices[idx].len);
                                   });
                }
                memcpy(r_hc, res_hc_bak.data(), (size_t) hc_dim * sizeof(float));
                if (prof) pf_bak += now_s() - t_b0;
            }
            if (fast_1cb) {
                *(int32_t *) b_dom_miss_cnt.contents = 0;
                cb1  = [rt.queue commandBuffer];
                enc1 = new_enc(cb1);
            }

            for (int il = il0; il < il1; ++il) {
            const auto & l = L[il];
            id<MTLCommandBuffer> cb = fast_1cb ? cb1 : [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = fast_1cb ? enc1 : new_enc(cb);

            // Optional Layer-2 Engram / PLE fold
            if (l.is_ple && ple_embd.ok()) {
                proj(enc, l.ple_key,   b_ple_emb, 0, T, b_ple_k, 0);
                proj(enc, l.ple_value, b_ple_emb, 0, T, b_ple_v, 0);
                bar(enc);
                struct { int32_t n, nrows; float eps; int32_t w_rows; } na = {hp.n_embd, T * hp.hc, hp.rms_eps, hp.hc};
                [enc setComputePipelineState:rt.pipe("smol_rmsnorm")];
                [enc setBytes:&na length:sizeof(na) atIndex:0];
                [enc setBuffer:b_ple_k offset:0 atIndex:1]; [enc setBuffer:res offset:l.ple_norm_key.buf_off atIndex:2]; [enc setBuffer:b_ple_kn offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T * hp.hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:b_res_hc offset:0 atIndex:1]; [enc setBuffer:res offset:l.ple_norm_query.buf_off atIndex:2]; [enc setBuffer:b_ple_qn offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T * hp.hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
                struct { int32_t n_embd, hc, T; float eps; } pa = {hp.n_embd, hp.hc, T, hp.rms_eps};
                [enc setComputePipelineState:rt.pipe("q4_ple_gate_value")];
                [enc setBytes:&pa length:sizeof(pa) atIndex:0];
                [enc setBuffer:b_ple_kn offset:0 atIndex:1]; [enc setBuffer:b_ple_qn offset:0 atIndex:2];
                [enc setBuffer:b_ple_v offset:0 atIndex:3];  [enc setBuffer:b_ple_g offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(hp.hc, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
                [enc setComputePipelineState:rt.pipe("smol_rmsnorm")];
                [enc setBytes:&na length:sizeof(na) atIndex:0];
                [enc setBuffer:b_ple_g offset:0 atIndex:1]; [enc setBuffer:res offset:l.ple_norm_conv.buf_off atIndex:2]; [enc setBuffer:b_ple_n offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T * hp.hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
                struct { int32_t hc_dim, K, dil, T; } pca = {hc_dim, hp.ple_conv_kernel, hp.ple_ngram_size, T};
                [enc setComputePipelineState:rt.pipe("q4_ple_dilated_conv_add")];
                [enc setBytes:&pca length:sizeof(pca) atIndex:0];
                [enc setBuffer:b_ple_n offset:0 atIndex:1]; [enc setBuffer:b_ple_g offset:0 atIndex:2];
                [enc setBuffer:res offset:l.ple_conv1d.buf_off atIndex:3]; [enc setBuffer:ple_conv_st offset:0 atIndex:4];
                [enc setBuffer:b_res_hc offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(hc_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            }

            // Attention / Gated DeltaNet block
            run_hc_mix(enc, l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, l.hc_attn_inject, l.hc_attn_down_inject);
            if (l.is_recr) {
                const int conv_ch = 2 * hp.ssm_n_group * hp.ssm_d_state + hp.ssm_dt_rank * hp.ssm_d_state;
                if (l.wqkv_z.ok()) {
                    proj(enc, l.wqkv_z, b_cur, 0, T, b_qkv, 0);
                } else {
                    proj(enc, l.wqkv, b_cur, 0, T, b_qkv, 0);
                    proj(enc, l.wqkv_gate, b_cur, 0, T, b_z, 0);
                }
                if (l.ssm_beta_alpha_cat.ok()) {
                    proj(enc, l.ssm_beta_alpha_cat, b_cur, 0, T, b_beta, 0);
                } else {
                    proj(enc, l.ssm_beta, b_cur, 0, T, b_beta, 0);
                    proj(enc, l.ssm_alpha, b_cur, 0, T, b_alpha, 0);
                }
                bar(enc);
                if (l.wqkv_z.ok()) {
                    // Split packed [T, conv_ch + ssm_d_inner] -> b_conv (temp qkv) & b_z, then copy into b_qkv
                    struct { int32_t n0, n1, T; float s0, s1; } spa = {conv_ch, hp.ssm_d_inner, T, 1.0f, 1.0f};
                    [enc setComputePipelineState:rt.pipe("smol_split_2d")];
                    [enc setBytes:&spa length:sizeof(spa) atIndex:0];
                    [enc setBuffer:b_qkv  offset:0 atIndex:1];
                    [enc setBuffer:b_conv offset:0 atIndex:2];
                    [enc setBuffer:b_z    offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(conv_ch + hp.ssm_d_inner, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (l.ssm_beta_alpha_cat.ok()) {
                    struct { int32_t n0, n1, T; float s0, s1; } spa = {hp.ssm_dt_rank, hp.ssm_dt_rank, T, 1.0f, 1.0f};
                    [enc setComputePipelineState:rt.pipe("smol_split_2d")];
                    [enc setBytes:&spa length:sizeof(spa) atIndex:0];
                    [enc setBuffer:b_beta  offset:0 atIndex:1];
                    [enc setBuffer:b_q_gate offset:0 atIndex:2];
                    [enc setBuffer:b_alpha offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(2 * hp.ssm_dt_rank, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (l.wqkv_z.ok() || l.ssm_beta_alpha_cat.ok()) bar(enc);
                struct { int32_t C, K, T; } ca = {conv_ch, hp.ssm_d_conv, T};
                [enc setComputePipelineState:rt.pipe("q4_gdn_conv_silu")];
                [enc setBytes:&ca length:sizeof(ca) atIndex:0];
                [enc setBuffer:(l.wqkv_z.ok() ? b_conv : b_qkv) offset:0 atIndex:1];
                [enc setBuffer:res offset:l.ssm_conv1d.buf_off atIndex:2];
                [enc setBuffer:gdn_conv_st[il] offset:0 atIndex:3];
                [enc setBuffer:(l.wqkv_z.ok() ? b_qkv : b_conv) offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(conv_ch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
                struct { int32_t nk, nv, D, conv_ch, T; float eps; } ga = {
                    hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, conv_ch, T, hp.rms_eps
                };
                [enc setComputePipelineState:rt.pipe("q4_gdn_recurrence")];
                [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                [enc setBuffer:(l.wqkv_z.ok() ? b_qkv : b_conv) offset:0 atIndex:1];
                [enc setBuffer:(l.ssm_beta_alpha_cat.ok() ? b_q_gate : b_beta) offset:0 atIndex:2];
                [enc setBuffer:b_alpha offset:0 atIndex:3]; [enc setBuffer:res offset:l.ssm_dt.buf_off atIndex:4];
                [enc setBuffer:res offset:l.ssm_a.buf_off atIndex:5]; [enc setBuffer:gdn_ssm_st[il] offset:0 atIndex:6];
                [enc setBuffer:b_attn_out offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                bar(enc);
                struct { int32_t D, nrows; float eps; } nga = {hp.ssm_d_state, T * hp.ssm_dt_rank, hp.rms_eps};
                [enc setComputePipelineState:rt.pipe("q4_gdn_norm_gate")];
                [enc setBytes:&nga length:sizeof(nga) atIndex:0];
                [enc setBuffer:b_attn_out offset:0 atIndex:1]; [enc setBuffer:res offset:l.ssm_norm.buf_off atIndex:2];
                [enc setBuffer:b_z offset:0 atIndex:3]; [enc setBuffer:b_attn_out offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T * hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                bar(enc);
                proj(enc, l.ssm_out, b_attn_out, 0, T, b_cur, 0);
                bar(enc);
            } else {
                proj(enc, l.wq, b_cur, 0, T, b_q, 0);
                proj(enc, l.wk, b_cur, 0, T, b_k, 0);
                proj(enc, l.wv, b_cur, 0, T, b_v, 0);
                bar(enc);
                struct { int32_t nh, nkv, D, rdim, pos0, T; float rbase, eps; } qa = {
                    hp.n_head, hp.n_head_kv, hp.head_dim, hp.rope_dim, n_past, T, hp.rope_base, hp.rms_eps
                };
                [enc setComputePipelineState:rt.pipe("q4_qsa_prep_q")];
                [enc setBytes:&qa length:sizeof(qa) atIndex:0];
                [enc setBuffer:b_q offset:0 atIndex:1]; [enc setBuffer:res offset:l.attn_q_norm.buf_off atIndex:2];
                [enc setBuffer:b_attn_out offset:0 atIndex:3]; [enc setBuffer:b_q_gate offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(hp.n_head, T, 1) threadsPerThreadgroup:MTLSizeMake(hp.head_dim, 1, 1)];
                [enc setComputePipelineState:rt.pipe("q4_qsa_prep_kv_q8")];
                [enc setBytes:&qa length:sizeof(qa) atIndex:0];
                [enc setBuffer:b_k offset:0 atIndex:1]; [enc setBuffer:b_v offset:0 atIndex:2];
                [enc setBuffer:res offset:l.attn_k_norm.buf_off atIndex:3];
                [enc setBuffer:kc[il] offset:0 atIndex:4]; [enc setBuffer:vc[il] offset:0 atIndex:5];
                [enc setBuffer:ks[il] offset:0 atIndex:6]; [enc setBuffer:vs[il] offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(hp.n_head_kv, T, 1) threadsPerThreadgroup:MTLSizeMake(hp.head_dim, 1, 1)];
                bar(enc);
                struct { int32_t nh, nkv, D, pos0, T; float scale; } aa = {
                    hp.n_head, hp.n_head_kv, hp.head_dim, n_past, T, 1.0f / sqrtf((float) hp.head_dim)
                };
                [enc setComputePipelineState:rt.pipe("q4_qsa_attn_q8")];
                [enc setBytes:&aa length:sizeof(aa) atIndex:0];
                [enc setBuffer:b_attn_out offset:0 atIndex:1];
                [enc setBuffer:kc[il] offset:0 atIndex:2]; [enc setBuffer:vc[il] offset:0 atIndex:3];
                [enc setBuffer:ks[il] offset:0 atIndex:4]; [enc setBuffer:vs[il] offset:0 atIndex:5];
                [enc setBuffer:b_q_gate offset:0 atIndex:6]; [enc setBuffer:b_q offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(hp.n_head, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                bar(enc);
                proj(enc, l.wo, b_q, 0, T, b_cur, 0);
                bar(enc);
            }
            run_hc_combine(enc, b_cur);

            // MoE + Shared Expert block
            run_hc_mix(enc, l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, l.hc_ffn_inject, l.hc_ffn_down_inject);
            if (l.ffn_gate_inp.ok()) proj(enc, l.ffn_gate_inp, b_cur, 0, T, b_router, 0);
            if (l.has_shexp) {
                proj(enc, l.ffn_gate_shexp, b_cur, 0, T, b_shexp_g, 0);
                proj(enc, l.ffn_up_shexp,   b_cur, 0, T, b_shexp_u, 0);
                proj(enc, l.ffn_gate_inp_shexp, b_cur, 0, T, b_shexp_s, 0);
            }

            if (fast_1cb && l.ffn_gate_inp.ok()) {
                // 1-CB/token GPU-side routing + indirect MoE (ZERO CPU syncs; logs dominant misses in spec_1cb!)
                bar(enc);
                struct { int32_t ne, topk, il, mh, etop; float dom_r, prior, wsc; } ra = {
                    hp.n_expert, hp.n_expert_used, il, min_hits,
                    spec_1cb ? exact_top : 0, spec_1cb ? dom_ratio : 0.0f,
                    cache_prior, hp.exp_w_scale
                };
                [enc setComputePipelineState:rt.pipe("q4_gpu_route_softmax")];
                [enc setBytes:&ra length:sizeof(ra) atIndex:0];
                [enc setBuffer:b_router        offset:0 atIndex:1];
                [enc setBuffer:ecache.slot_map offset:(size_t) il * hp.n_expert * sizeof(int32_t) atIndex:2];
                [enc setBuffer:b_sel_slots     offset:0 atIndex:3];
                [enc setBuffer:b_sel_wts       offset:0 atIndex:4];
                [enc setBuffer:b_miss_log      offset:0 atIndex:5];
                [enc setBuffer:b_hit_log       offset:0 atIndex:6];
                [enc setBuffer:b_dom_miss_log  offset:0 atIndex:7];
                [enc setBuffer:b_dom_miss_cnt  offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (l.has_shexp) {
                    struct { int32_t n; float f0, f1; int32_t i0; } sa = {hp.n_ff_shexp, 0, 0, 0};
                    [enc setComputePipelineState:rt.pipe("smol_silu_mul")];
                    [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                    [enc setBuffer:b_shexp_g offset:0 atIndex:1];
                    [enc setBuffer:b_shexp_u offset:0 atIndex:2];
                    [enc setBuffer:b_shexp_h offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bar(enc);
                const auto & gr = ecache.groups[ecache.layers[il].group];
                proj_ind(enc, gr.gu_type, hp.n_embd, hp.n_ff_exp, gr.gu_bank, gr.gu_bytes, b_cur, 0, b_gu);
                proj_ind(enc, gr.up_type, hp.n_embd, hp.n_ff_exp, gr.up_bank, gr.up_bytes, b_cur, 0, b_up);
                if (l.has_shexp) proj(enc, l.ffn_down_shexp, b_shexp_h, 0, 1, b_shexp_o, 0);
                bar(enc);
                {
                    struct { int32_t n; float f0, f1; int32_t i0; } sa = {hp.n_expert_used * hp.n_ff_exp, 0, 0, 0};
                    [enc setComputePipelineState:rt.pipe("smol_silu_mul")];
                    [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                    [enc setBuffer:b_gu offset:0 atIndex:1];
                    [enc setBuffer:b_up offset:0 atIndex:2];
                    [enc setBuffer:b_h  offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bar(enc);
                proj_ind(enc, gr.dn_type, hp.n_ff_exp, hp.n_embd, gr.dn_bank, gr.dn_bytes,
                         b_h, (size_t) hp.n_ff_exp * sizeof(float), b_y);
                bar(enc);
                struct { int32_t n_embd, topk, has_shexp; } ria = {hp.n_embd, hp.n_expert_used, l.has_shexp ? 1 : 0};
                [enc setComputePipelineState:rt.pipe("q4_moe_reduce_ind")];
                [enc setBytes:&ria length:sizeof(ria) atIndex:0];
                [enc setBuffer:b_y         offset:0 atIndex:1];
                [enc setBuffer:b_sel_slots offset:0 atIndex:2];
                [enc setBuffer:b_sel_wts   offset:0 atIndex:3];
                [enc setBuffer:b_shexp_o   offset:0 atIndex:4];
                [enc setBuffer:b_shexp_s   offset:0 atIndex:5];
                [enc setBuffer:b_moe       offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
                run_hc_combine(enc, b_moe);
                continue;
            }

            const double t_c1 = prof ? now_s() : 0.0;
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            st.n_cb++;
            if (prof) pf_cb1 += now_s() - t_c1;

            if (hybrid_dec && l.ffn_gate_inp.ok()) {
                // Ratio-gated hybrid decode: top-3 + dominant misses ALWAYS exact via MTLIO->MTLSharedEvent;
                // only low-weight tail misses (rank >= exact_top && w < dom_ratio * w_max) are dropped & prefetched!
                const float * lg = (const float *) b_router.contents;
                const int32_t * smp = ecache.slot_map_ptr() + (size_t) il * hp.n_expert;
                int ord[256];
                std::iota(ord, ord + hp.n_expert, 0);
                std::partial_sort(ord, ord + hp.n_expert_used, ord + hp.n_expert,
                                  [&](int a, int b) {
                                      const float sa = lg[a] + (smp[a] >= 0 ? cache_prior : 0.0f);
                                      const float sb = lg[b] + (smp[b] >= 0 ? cache_prior : 0.0f);
                                      return sa > sb;
                                  });
                float mx = lg[ord[0]];
                for (int k = 1; k < hp.n_expert_used; ++k) if (lg[ord[k]] > mx) mx = lg[ord[k]];
                float p[16];
                for (int k = 0; k < hp.n_expert_used; ++k) p[k] = expf(lg[ord[k]] - mx);
                const float p_max = *std::max_element(p, p + hp.n_expert_used);

                int need_ex[16];
                int need_k[16];
                int n_need = 0;
                int32_t * sel_sl = (int32_t *) b_sel_slots.contents;
                float   * sel_wt = (float *)   b_sel_wts.contents;
                for (int k = 0; k < hp.n_expert_used; ++k) {
                    const int ex = ord[k];
                    const int sl = smp[ex];
                    if (sl >= 0) {
                        sel_sl[k] = sl;
                        ecache.touch_hit(il, ex);
                        st.hits++;
                    } else if (k < exact_top || p[k] >= dom_ratio * p_max) {
                        need_ex[n_need] = ex;
                        need_k[n_need]  = k;
                        n_need++;
                        sel_sl[k] = -1;
                    } else {
                        sel_sl[k] = -1;
                        st.misses++;
                        if ((int) hybrid_pf.size() < pf_max) hybrid_pf.push_back({il, ex});
                    }
                }

                uint64_t io_ev = 0;
                id<MTLIOCommandBuffer> io_cb = nil;
                const double t_i0 = prof ? now_s() : 0.0;
                if (n_need > 0) {
                    int32_t fetched_sl[16];
                    ecache.fetch(rt, io, gguf.fd_nocache, il, need_ex, n_need, fetched_sl, st, &io_ev, &io_cb);
                    for (int j = 0; j < n_need; ++j) sel_sl[need_k[j]] = fetched_sl[j];
                    pf_need += n_need;
                }
                if (prof) pf_io += now_s() - t_i0;

                float sum = 0.0f;
                for (int k = 0; k < hp.n_expert_used; ++k) if (sel_sl[k] >= 0) sum += p[k];
                const float inv = (sum > 0.0f) ? (hp.exp_w_scale / sum) : 0.0f;
                for (int k = 0; k < hp.n_expert_used; ++k) sel_wt[k] = (sel_sl[k] >= 0) ? (p[k] * inv) : 0.0f;

                id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                if (io_ev > 0 && rt.ev_io) [cb2 encodeWaitForEvent:rt.ev_io value:io_ev];
                id<MTLComputeCommandEncoder> enc2 = new_enc(cb2);
                const auto & gr = ecache.groups[ecache.layers[il].group];
                proj_ind(enc2, gr.gu_type, hp.n_embd, hp.n_ff_exp, gr.gu_bank, gr.gu_bytes, b_cur, 0, b_gu);
                proj_ind(enc2, gr.up_type, hp.n_embd, hp.n_ff_exp, gr.up_bank, gr.up_bytes, b_cur, 0, b_up);
                if (l.has_shexp) {
                    struct { int32_t n; float f0, f1; int32_t i0; } sa = {hp.n_ff_shexp, 0, 0, 0};
                    [enc2 setComputePipelineState:rt.pipe("smol_silu_mul")];
                    [enc2 setBytes:&sa length:sizeof(sa) atIndex:0];
                    [enc2 setBuffer:b_shexp_g offset:0 atIndex:1];
                    [enc2 setBuffer:b_shexp_u offset:0 atIndex:2];
                    [enc2 setBuffer:b_shexp_h offset:0 atIndex:3];
                    [enc2 dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bar(enc2);
                {
                    struct { int32_t n; float f0, f1; int32_t i0; } sa = {hp.n_expert_used * hp.n_ff_exp, 0, 0, 0};
                    [enc2 setComputePipelineState:rt.pipe("smol_silu_mul")];
                    [enc2 setBytes:&sa length:sizeof(sa) atIndex:0];
                    [enc2 setBuffer:b_gu offset:0 atIndex:1];
                    [enc2 setBuffer:b_up offset:0 atIndex:2];
                    [enc2 setBuffer:b_h  offset:0 atIndex:3];
                    [enc2 dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (l.has_shexp) proj(enc2, l.ffn_down_shexp, b_shexp_h, 0, 1, b_shexp_o, 0);
                bar(enc2);
                proj_ind(enc2, gr.dn_type, hp.n_ff_exp, hp.n_embd, gr.dn_bank, gr.dn_bytes,
                         b_h, (size_t) hp.n_ff_exp * sizeof(float), b_y);
                bar(enc2);
                struct { int32_t n_embd, topk, has_shexp; } ria = {hp.n_embd, hp.n_expert_used, l.has_shexp ? 1 : 0};
                [enc2 setComputePipelineState:rt.pipe("q4_moe_reduce_ind")];
                [enc2 setBytes:&ria length:sizeof(ria) atIndex:0];
                [enc2 setBuffer:b_y         offset:0 atIndex:1];
                [enc2 setBuffer:b_sel_slots offset:0 atIndex:2];
                [enc2 setBuffer:b_sel_wts   offset:0 atIndex:3];
                [enc2 setBuffer:b_shexp_o   offset:0 atIndex:4];
                [enc2 setBuffer:b_shexp_s   offset:0 atIndex:5];
                [enc2 setBuffer:b_moe       offset:0 atIndex:6];
                [enc2 dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc2);
                run_hc_combine(enc2, b_moe);
                const double t_c2 = prof ? now_s() : 0.0;
                [enc2 endEncoding];
                [cb2 commit];
                [cb2 waitUntilCompleted];
                st.n_cb++;
                if (prof) pf_cb2 += now_s() - t_c2;
                continue;
            }

            // CPU top-8 softmax routing + SSD ExpertCache fetch (MTLIO->MTLSharedEvent or sorted IOPool)
            if (l.ffn_gate_inp.ok()) {
                const float * r_all = (const float *) b_router.contents;
                float * wts_p = (float *) b_wts.contents;
                int32_t * rows_p = (int32_t *) b_rows.contents;
                std::vector<std::vector<int>> by(hp.n_expert);
                const bool prune_tail = (T >= 16 && (pf_exact_top < hp.n_expert_used || pf_cap > 0));
                if (!prune_tail) {
                    for (int t = 0; t < T; ++t) {
                        const float * lg = r_all + (size_t) t * hp.n_expert;
                        int ord[256];
                        std::iota(ord, ord + hp.n_expert, 0);
                        std::partial_sort(ord, ord + hp.n_expert_used, ord + hp.n_expert,
                                          [&](int a, int b) { return lg[a] > lg[b]; });
                        float mx = lg[ord[0]], sum = 0.0f, p[16];
                        for (int k = 0; k < hp.n_expert_used; ++k) { p[k] = expf(lg[ord[k]] - mx); sum += p[k]; }
                        const float inv = hp.exp_w_scale / (sum + 1e-20f);
                        for (int k = 0; k < hp.n_expert_used; ++k) {
                            wts_p[t * hp.n_expert_used + k] = p[k] * inv;
                            by[ord[k]].push_back(t * hp.n_expert_used + k);
                        }
                    }
                } else {
                    // Weight-mass & ratio-gated prefill expert selection:
                    //   - ALWAYS keep all already-cached experts (0 SSD reads!)
                    //   - ALWAYS keep every token's top-1 expert (or top-pf_exact_top if pf_cap == 0)
                    //   - When pf_cap > 0: rank remaining uncached misses by total normalized routing mass
                    //     across the batch and fetch the top pf_cap misses (renormalizing kept weights)!
                    const int32_t * smp = ecache.slot_map_ptr() + (size_t) il * hp.n_expert;
                    std::vector<int>   tok_ord((size_t) T * hp.n_expert_used);
                    std::vector<float> tok_p((size_t) T * hp.n_expert_used);
                    int   cnt[256]  = {0};
                    float mass[256] = {0.0f};
                    char  keep[256] = {0};
                    for (int e = 0; e < hp.n_expert; ++e) if (smp[e] >= 0) keep[e] = 1;
                    for (int t = 0; t < T; ++t) {
                        const float * lg = r_all + (size_t) t * hp.n_expert;
                        int ord[256];
                        std::iota(ord, ord + hp.n_expert, 0);
                        std::partial_sort(ord, ord + hp.n_expert_used, ord + hp.n_expert,
                                          [&](int a, int b) { return lg[a] > lg[b]; });
                        float mx = lg[ord[0]], tsum = 0.0f;
                        for (int k = 0; k < hp.n_expert_used; ++k) {
                            const float pk = expf(lg[ord[k]] - mx);
                            tok_ord[(size_t) t * hp.n_expert_used + k] = ord[k];
                            tok_p[(size_t) t * hp.n_expert_used + k]   = pk;
                            tsum += pk;
                        }
                        const float inv_t = 1.0f / (tsum + 1e-20f);
                        for (int k = 0; k < hp.n_expert_used; ++k) {
                            const int ex = ord[k];
                            const float pk = tok_p[(size_t) t * hp.n_expert_used + k];
                            cnt[ex]++;
                            mass[ex] += pk * inv_t;
                            if (pf_cap > 0) {
                                if (k == 0) keep[ex] = 1; // every token ALWAYS gets its exact top-1
                            } else {
                                if (k < pf_exact_top || pk >= pf_dom_ratio) keep[ex] = 1;
                            }
                        }
                    }
                    if (pf_cap > 0) {
                        // Scale cap smoothly with prompt batch size T so short prompts don't over-fetch tail misses
                        const int eff_cap = std::min(pf_cap, std::max(8, T / 4));
                        int n_miss_kept = 0;
                        std::vector<int> cand;
                        for (int e = 0; e < hp.n_expert; ++e) {
                            if (smp[e] < 0 && keep[e]) n_miss_kept++;
                            else if (smp[e] < 0 && cnt[e] > 0) cand.push_back(e);
                        }
                        if (n_miss_kept < eff_cap && !cand.empty()) {
                            std::sort(cand.begin(), cand.end(), [&](int a, int b) { return mass[a] > mass[b]; });
                            const int take = std::min((int) cand.size(), eff_cap - n_miss_kept);
                            for (int i = 0; i < take; ++i) keep[cand[i]] = 1;
                        }
                    } else {
                        for (int e = 0; e < hp.n_expert; ++e) if (cnt[e] >= pf_min_tok) keep[e] = 1;
                    }
                    for (int t = 0; t < T; ++t) {
                        float sum = 0.0f;
                        for (int k = 0; k < hp.n_expert_used; ++k) {
                            const int ex = tok_ord[(size_t) t * hp.n_expert_used + k];
                            if (keep[ex]) sum += tok_p[(size_t) t * hp.n_expert_used + k];
                        }
                        const float inv = hp.exp_w_scale / (sum + 1e-20f);
                        for (int k = 0; k < hp.n_expert_used; ++k) {
                            const int idx = t * hp.n_expert_used + k;
                            const int ex  = tok_ord[idx];
                            if (keep[ex]) {
                                wts_p[idx] = tok_p[idx] * inv;
                                by[ex].push_back(idx);
                            } else {
                                wts_p[idx]  = 0.0f;
                                rows_p[idx] = -1;
                            }
                        }
                    }
                }
                std::vector<int> uniq;
                std::vector<int> start(hp.n_expert, 0);
                int r_tot = 0;
                for (int x = 0; x < hp.n_expert; ++x) {
                    if (!by[x].empty()) {
                        uniq.push_back(x);
                        start[x] = r_tot;
                        for (int idx : by[x]) rows_p[idx] = r_tot++;
                    }
                }
                // Gather token activations for each routed expert row into b_xg BEFORE SSD I/O
                const float * cur_f = (const float *) b_cur.contents;
                float * xg_f = (float *) b_xg.contents;
                for (int x : uniq) {
                    int r_cur = start[x];
                    for (int idx : by[x]) {
                        const int t = idx / hp.n_expert_used;
                        memcpy(xg_f + (size_t) r_cur * hp.n_embd, cur_f + (size_t) t * hp.n_embd, (size_t) hp.n_embd * sizeof(float));
                        ++r_cur;
                    }
                }

                const auto & ed = ecache.layers[il];
                const auto & gr = ecache.groups[ed.group];
                auto proj_bank = [&](id<MTLComputeCommandEncoder> e2, ggml_type wt, int ne00, int ne01,
                                     id<MTLBuffer> wbank, size_t woff, id<MTLBuffer> inb, size_t inoff,
                                     int ne, id<MTLBuffer> outb, size_t outoff) {
                    rt.proj_ggml(e2, wt, ne00, ne01, wbank, woff, inb, inoff, ne, outb, outoff);
                    st.n_disp++;
                };

                // 2-Wave GPU/SSD overlap during prefill (T >= 16): run Wave 1 (hits + first 45% of misses + shared expert)
                // on GPU CONCURRENTLY while IOPool reads Wave 2 from SSD -> hides GPU compute behind NVMe reads!
                std::vector<int32_t> slots(uniq.size(), -1);
                uint64_t io_ev = 0;
                id<MTLIOCommandBuffer> io_cb = nil;
                const int pf_fd = (pf_io_mode == 2) ? gguf.fd_cached : gguf.fd_nocache;
                const bool use_2wave = (T >= 16 && gr.split_gu && uniq.size() >= 16 && pf_io_mode != 1);

                id<MTLCommandBuffer> cb_w1 = nil;
                std::vector<char> in_w1(uniq.size(), 0);
                if (use_2wave) {
                    const int32_t * smp = ecache.slot_map_ptr() + (size_t) il * hp.n_expert;
                    std::vector<size_t> w1_idx, w2_idx, miss_idx;
                    for (size_t i = 0; i < uniq.size(); ++i) {
                        if (smp[uniq[i]] >= 0) w1_idx.push_back(i);
                        else                   miss_idx.push_back(i);
                    }
                    const size_t w1_miss_n = miss_idx.size() * 45 / 100;
                    for (size_t k = 0; k < w1_miss_n; ++k) w1_idx.push_back(miss_idx[k]);
                    for (size_t k = w1_miss_n; k < miss_idx.size(); ++k) w2_idx.push_back(miss_idx[k]);

                    // Fetch Wave 1
                    if (!w1_idx.empty()) {
                        std::vector<int> w1_ex(w1_idx.size());
                        std::vector<int32_t> w1_sl(w1_idx.size());
                        for (size_t k = 0; k < w1_idx.size(); ++k) { w1_ex[k] = uniq[w1_idx[k]]; in_w1[w1_idx[k]] = 1; }
                        const uint64_t m_b = st.misses;
                        const double t_i0 = prof ? now_s() : 0.0;
                        ecache.fetch(rt, io, pf_fd, il, w1_ex.data(), (int) w1_ex.size(), w1_sl.data(), st);
                        if (prof) { pf_io += now_s() - t_i0; pf_misses += (int) (st.misses - m_b); }
                        for (size_t k = 0; k < w1_idx.size(); ++k) slots[w1_idx[k]] = w1_sl[k];

                        // Launch Wave 1 + shared expert on GPU ASYNC while CPU/IOPool reads Wave 2!
                        cb_w1 = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc_w1 = new_enc(cb_w1);
                        for (size_t i : w1_idx) {
                            const int x = uniq[i], r0 = start[x], ne = (int) by[x].size();
                            const size_t sl = (size_t) slots[i];
                            proj_bank(enc_w1, gr.gu_type, hp.n_embd, hp.n_ff_exp, gr.gu_bank, sl * gr.gu_bytes,
                                      b_xg, (size_t) r0 * hp.n_embd * 4, ne, b_gu, (size_t) r0 * hp.n_ff_exp * 4);
                            proj_bank(enc_w1, gr.up_type, hp.n_embd, hp.n_ff_exp, gr.up_bank, sl * gr.up_bytes,
                                      b_xg, (size_t) r0 * hp.n_embd * 4, ne, b_up, (size_t) r0 * hp.n_ff_exp * 4);
                        }
                        if (l.has_shexp) {
                            struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.n_ff_shexp, 0, 0, 0};
                            [enc_w1 setComputePipelineState:rt.pipe("smol_silu_mul")];
                            [enc_w1 setBytes:&sa length:sizeof(sa) atIndex:0];
                            [enc_w1 setBuffer:b_shexp_g offset:0 atIndex:1];
                            [enc_w1 setBuffer:b_shexp_u offset:0 atIndex:2];
                            [enc_w1 setBuffer:b_shexp_h offset:0 atIndex:3];
                            [enc_w1 dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        bar(enc_w1);
                        for (size_t i : w1_idx) {
                            const int x = uniq[i], r0 = start[x], ne = (int) by[x].size();
                            struct { int32_t n; float f0, f1; int32_t i0; } sa = {ne * hp.n_ff_exp, 0, 0, 0};
                            [enc_w1 setComputePipelineState:rt.pipe("smol_silu_mul")];
                            [enc_w1 setBytes:&sa length:sizeof(sa) atIndex:0];
                            [enc_w1 setBuffer:b_gu offset:(size_t) r0 * hp.n_ff_exp * 4 atIndex:1];
                            [enc_w1 setBuffer:b_up offset:(size_t) r0 * hp.n_ff_exp * 4 atIndex:2];
                            [enc_w1 setBuffer:b_h  offset:(size_t) r0 * hp.n_ff_exp * 4 atIndex:3];
                            [enc_w1 dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        if (l.has_shexp) proj(enc_w1, l.ffn_down_shexp, b_shexp_h, 0, T, b_shexp_o, 0);
                        bar(enc_w1);
                        for (size_t i : w1_idx) {
                            const int x = uniq[i], r0 = start[x], ne = (int) by[x].size();
                            proj_bank(enc_w1, gr.dn_type, hp.n_ff_exp, hp.n_embd, gr.dn_bank, (size_t) slots[i] * gr.dn_bytes,
                                      b_h, (size_t) r0 * hp.n_ff_exp * 4, ne, b_y, (size_t) r0 * hp.n_embd * 4);
                        }
                        [enc_w1 endEncoding];
                        [cb_w1 commit];
                        st.n_cb++;
                    }

                    // Fetch Wave 2 from SSD while GPU executes Wave 1!
                    if (!w2_idx.empty()) {
                        std::vector<int> w2_ex(w2_idx.size());
                        std::vector<int32_t> w2_sl(w2_idx.size());
                        for (size_t k = 0; k < w2_idx.size(); ++k) w2_ex[k] = uniq[w2_idx[k]];
                        const uint64_t m_b = st.misses;
                        const double t_i0 = prof ? now_s() : 0.0;
                        ecache.fetch(rt, io, pf_fd, il, w2_ex.data(), (int) w2_ex.size(), w2_sl.data(), st);
                        if (prof) { pf_io += now_s() - t_i0; pf_misses += (int) (st.misses - m_b); }
                        for (size_t k = 0; k < w2_idx.size(); ++k) slots[w2_idx[k]] = w2_sl[k];
                    }
                    if (cb_w1) [cb_w1 waitUntilCompleted];
                } else {
                    const uint64_t m_before = st.misses;
                    const double t_i0 = prof ? now_s() : 0.0;
                    ecache.fetch(rt, io, pf_fd, il, uniq.data(), (int) uniq.size(), slots.data(), st, &io_ev, &io_cb);
                    if (prof) { pf_io += now_s() - t_i0; pf_misses += (int) (st.misses - m_before); }
                }

                // Dynamic Apple AMX (Accelerate cblas_sgemm) parallel prefill MoE offload (T >= 16)
                std::vector<char> is_amx(uniq.size(), 0);
                std::vector<size_t> amx_list;
                if (T >= 16 && amx_pf_frac > 0.0f && gr.split_gu && uniq.size() >= 4) {
                    std::vector<size_t> by_cnt;
                    by_cnt.reserve(uniq.size());
                    int rem_rows = 0;
                    for (size_t i = 0; i < uniq.size(); ++i) {
                        if (!in_w1[i]) { by_cnt.push_back(i); rem_rows += (int) by[uniq[i]].size(); }
                    }
                    std::sort(by_cnt.begin(), by_cnt.end(), [&](size_t a, size_t b) {
                        return by[uniq[a]].size() > by[uniq[b]].size();
                    });
                    const int target_rows = std::max(1, (int) ((float) rem_rows * amx_pf_frac));
                    int acc_rows = 0;
                    for (size_t idx : by_cnt) {
                        if ((int) by[uniq[idx]].size() < 4) break;
                        is_amx[idx] = 1;
                        amx_list.push_back(idx);
                        acc_rows += (int) by[uniq[idx]].size();
                        if (acc_rows >= target_rows) break;
                    }
                }
                const bool use_amx = !amx_list.empty();

                id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                if (io_ev > 0 && rt.ev_io) [cb2 encodeWaitForEvent:rt.ev_io value:io_ev];
                id<MTLComputeCommandEncoder> enc2 = new_enc(cb2);
                for (size_t i = 0; i < uniq.size(); ++i) {
                    if (in_w1[i] || is_amx[i]) continue;
                    const int x = uniq[i], r0 = start[x], ne = (int) by[x].size();
                    const size_t sl = (size_t) slots[i];
                    if (gr.split_gu) {
                        proj_bank(enc2, gr.gu_type, hp.n_embd, hp.n_ff_exp, gr.gu_bank, sl * gr.gu_bytes,
                                  b_xg, (size_t) r0 * hp.n_embd * 4, ne, b_gu, (size_t) r0 * hp.n_ff_exp * 4);
                        proj_bank(enc2, gr.up_type, hp.n_embd, hp.n_ff_exp, gr.up_bank, sl * gr.up_bytes,
                                  b_xg, (size_t) r0 * hp.n_embd * 4, ne, b_up, (size_t) r0 * hp.n_ff_exp * 4);
                    } else {
                        proj_bank(enc2, gr.gu_type, hp.n_embd, 2 * hp.n_ff_exp, gr.gu_bank, sl * gr.gu_bytes,
                                  b_xg, (size_t) r0 * hp.n_embd * 4, ne, b_gu, (size_t) r0 * 2 * hp.n_ff_exp * 4);
                    }
                }
                bar(enc2);
                if (gr.split_gu) {
                    if (use_2wave) {
                        for (size_t i = 0; i < uniq.size(); ++i) {
                            if (in_w1[i] || is_amx[i]) continue;
                            const int x = uniq[i], r0 = start[x], ne = (int) by[x].size();
                            struct { int32_t n; float f0, f1; int32_t i0; } sa = {ne * hp.n_ff_exp, 0, 0, 0};
                            [enc2 setComputePipelineState:rt.pipe("smol_silu_mul")];
                            [enc2 setBytes:&sa length:sizeof(sa) atIndex:0];
                            [enc2 setBuffer:b_gu offset:(size_t) r0 * hp.n_ff_exp * 4 atIndex:1];
                            [enc2 setBuffer:b_up offset:(size_t) r0 * hp.n_ff_exp * 4 atIndex:2];
                            [enc2 setBuffer:b_h  offset:(size_t) r0 * hp.n_ff_exp * 4 atIndex:3];
                            [enc2 dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    } else {
                        struct { int32_t n; float f0, f1; int32_t i0; } sa = {r_tot * hp.n_ff_exp, 0, 0, 0};
                        [enc2 setComputePipelineState:rt.pipe("smol_silu_mul")];
                        [enc2 setBytes:&sa length:sizeof(sa) atIndex:0];
                        [enc2 setBuffer:b_gu offset:0 atIndex:1];
                        [enc2 setBuffer:b_up offset:0 atIndex:2];
                        [enc2 setBuffer:b_h offset:0 atIndex:3];
                        [enc2 dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    // Fused gate_up layout: [gate(n_ff_exp) | up(n_ff_exp)] per row
                    for (int rr = 0; rr < r_tot; ++rr) {
                        struct { int32_t n; float f0, f1; int32_t i0; } sa = {hp.n_ff_exp, 0, 0, 0};
                        [enc2 setComputePipelineState:rt.pipe("smol_silu_mul")];
                        [enc2 setBytes:&sa length:sizeof(sa) atIndex:0];
                        [enc2 setBuffer:b_gu offset:(size_t) rr * 2 * hp.n_ff_exp * 4 atIndex:1];
                        [enc2 setBuffer:b_gu offset:((size_t) rr * 2 + 1) * hp.n_ff_exp * 4 atIndex:2];
                        [enc2 setBuffer:b_h  offset:(size_t) rr * hp.n_ff_exp * 4 atIndex:3];
                        [enc2 dispatchThreads:MTLSizeMake(hp.n_ff_exp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                bar(enc2);
                for (size_t i = 0; i < uniq.size(); ++i) {
                    if (in_w1[i] || is_amx[i]) continue;
                    const int x = uniq[i], r0 = start[x], ne = (int) by[x].size();
                    proj_bank(enc2, gr.dn_type, hp.n_ff_exp, hp.n_embd, gr.dn_bank, (size_t) slots[i] * gr.dn_bytes,
                              b_h, (size_t) r0 * hp.n_ff_exp * 4, ne, b_y, (size_t) r0 * hp.n_embd * 4);
                }
                if (l.has_shexp && !cb_w1) {
                    struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.n_ff_shexp, 0, 0, 0};
                    [enc2 setComputePipelineState:rt.pipe("smol_silu_mul")];
                    [enc2 setBytes:&sa length:sizeof(sa) atIndex:0];
                    [enc2 setBuffer:b_shexp_g offset:0 atIndex:1];
                    [enc2 setBuffer:b_shexp_u offset:0 atIndex:2];
                    [enc2 setBuffer:b_shexp_h offset:0 atIndex:3];
                    [enc2 dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc2);
                    proj(enc2, l.ffn_down_shexp, b_shexp_h, 0, T, b_shexp_o, 0);
                }
                if (use_amx) {
                    // Commit GPU experts now so Apple AMX runs concurrently on the top-token experts!
                    const double t_a0 = prof ? now_s() : 0.0;
                    [enc2 endEncoding];
                    [cb2 commit];
                    st.n_cb++;

                    if (io_ev > 0 && rt.ev_io) {
                        while (rt.ev_io.signaledValue < io_ev) std::this_thread::yield();
                    }
                    const double t_a1 = prof ? now_s() : 0.0;
                    if (prof) pf_io += t_a1 - t_a0;
                    const auto gu_to_f = ggml_get_type_traits(gr.gu_type)->to_float;
                    const auto up_to_f = ggml_get_type_traits(gr.up_type)->to_float;
                    const auto dn_to_f = ggml_get_type_traits(gr.dn_type)->to_float;
                    amx_w1.resize((size_t) hp.n_ff_exp * hp.n_embd);
                    amx_w2.resize((size_t) hp.n_ff_exp * hp.n_embd);
                    amx_wd.resize((size_t) hp.n_embd   * hp.n_ff_exp);
                    float * y_base = (float *) b_y.contents;
                    for (size_t i : amx_list) {
                        const int x = uniq[i], r0 = start[x], ne = (int) by[x].size();
                        const size_t sl = (size_t) slots[i];
                        gu_to_f((const uint8_t *) gr.gu_bank.contents + sl * gr.gu_bytes, amx_w1.data(), (int64_t) hp.n_ff_exp * hp.n_embd);
                        up_to_f((const uint8_t *) gr.up_bank.contents + sl * gr.up_bytes, amx_w2.data(), (int64_t) hp.n_ff_exp * hp.n_embd);
                        dn_to_f((const uint8_t *) gr.dn_bank.contents + sl * gr.dn_bytes, amx_wd.data(), (int64_t) hp.n_embd   * hp.n_ff_exp);
                        amx_g.resize((size_t) ne * hp.n_ff_exp);
                        amx_u.resize((size_t) ne * hp.n_ff_exp);
                        amx_h.resize((size_t) ne * hp.n_ff_exp);
                        const float * xe = xg_f + (size_t) r0 * hp.n_embd;
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ne, hp.n_ff_exp, hp.n_embd,
                                    1.0f, xe, hp.n_embd, amx_w1.data(), hp.n_embd, 0.0f, amx_g.data(), hp.n_ff_exp);
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ne, hp.n_ff_exp, hp.n_embd,
                                    1.0f, xe, hp.n_embd, amx_w2.data(), hp.n_embd, 0.0f, amx_u.data(), hp.n_ff_exp);
                        const int nh = ne * hp.n_ff_exp;
                        for (int k = 0; k < nh; ++k) {
                            const float gv = amx_g[k];
                            amx_h[k] = (gv / (1.0f + expf(-gv))) * amx_u[k];
                        }
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ne, hp.n_embd, hp.n_ff_exp,
                                    1.0f, amx_h.data(), hp.n_ff_exp, amx_wd.data(), hp.n_ff_exp, 0.0f,
                                    y_base + (size_t) r0 * hp.n_embd, hp.n_embd);
                    }
                    if (prof) pf_amx += now_s() - t_a1;
                    const double t_w0 = prof ? now_s() : 0.0;
                    [cb2 waitUntilCompleted];
                    if (prof) pf_cb2 += now_s() - t_w0;
                    cb2 = [rt.queue commandBuffer];
                    enc2 = new_enc(cb2);
                } else {
                    bar(enc2);
                }
                struct { int32_t n_embd, topk, T, has_shexp; } mra = {hp.n_embd, hp.n_expert_used, T, l.has_shexp ? 1 : 0};
                [enc2 setComputePipelineState:rt.pipe("smol_moe_reduce")];
                [enc2 setBytes:&mra length:sizeof(mra) atIndex:0];
                [enc2 setBuffer:b_y offset:0 atIndex:1];
                [enc2 setBuffer:b_wts offset:0 atIndex:2];
                [enc2 setBuffer:b_rows offset:0 atIndex:3];
                [enc2 setBuffer:b_shexp_o offset:0 atIndex:4];
                [enc2 setBuffer:b_shexp_s offset:0 atIndex:5];
                [enc2 setBuffer:b_moe offset:0 atIndex:6];
                [enc2 dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc2);
                run_hc_combine(enc2, b_moe);
                const double t_c2b = prof ? now_s() : 0.0;
                [enc2 endEncoding];
                [cb2 commit];
                [cb2 waitUntilCompleted];
                st.n_cb++;
                if (prof) pf_cb2 += now_s() - t_c2b;
            }
        }

        // 3. Finalize this chunk's CB (plus final HC head + LM head on the last chunk)
        if (fast_1cb) {
            const bool do_lm     = is_last_chunk && want_logits;
            const bool do_cpu_lm = do_lm && output.type == GGML_TYPE_Q3_K && ev_lm && cpu_lm_frac > 0.0f;
            int r_split = hp.n_vocab;
            uint64_t lm_ev = 0;
            if (do_lm) {
                run_hc_mix(enc1, hc_head_norm, hc_head_down, hc_head_up, TensorInfo{}, TensorInfo{});
                if (do_cpu_lm) {
                    r_split = (int) ((float) hp.n_vocab * (1.0f - cpu_lm_frac));
                    r_split = (r_split + 63) & ~63;
                    r_split = std::clamp(r_split, 64, hp.n_vocab - 64);
                    // End encoder briefly to signal MTLSharedEvent right after hc_head_mix completes,
                    // then run GPU slice [0..r_split) in parallel with 4-P-core CPU slice [r_split..n_vocab)!
                    [enc1 endEncoding];
                    lm_ev = ++ev_lm_seq;
                    [cb1 encodeSignalEvent:ev_lm value:lm_ev];
                    enc1 = new_enc(cb1);
                    rt.proj_ggml(enc1, output.type, output.ne[0], r_split, res, output.buf_off, b_cur, 0, 1, b_logits, 0);
                    st.n_disp++;
                } else {
                    proj(enc1, output, b_cur, 0, 1, b_logits, 0);
                }
            }
            const double t_c1 = prof ? now_s() : 0.0;
            [enc1 endEncoding];
            [cb1 commit];
            if (do_cpu_lm) {
                while (ev_lm.signaledValue < lm_ev) {
                    std::this_thread::yield();
                }
                const bool skip_cpu_lm = spec_1cb && attempt < max_attempts &&
                                         (*(volatile int32_t *) b_dom_miss_cnt.contents > 0);
                if (!skip_cpu_lm) {
                    cpu_pool.run_q3k_lm_slice(
                        (const uint8_t *) res.contents + output.buf_off,
                        output.row_bytes, hp.n_embd, r_split, hp.n_vocab,
                        (const float *) b_cur.contents, 0.0f, (float *) b_logits.contents, true);
                }
            }
            [cb1 waitUntilCompleted];
            st.n_cb++;
            if (prof) pf_cb1 += now_s() - t_c1;

            const int32_t n_dom = spec_1cb ? *(const int32_t *) b_dom_miss_cnt.contents : 0;
            const int32_t * hl = (const int32_t *) b_hit_log.contents;
            if (n_dom > 0 && attempt < max_attempts) {
                // Keep all hits in this chunk warm in LRU, then fetch ONLY this chunk's dominant misses!
                for (int il = il0; il < il1; ++il) {
                    for (int k = 0; k < hp.n_expert_used; ++k) {
                        const int idx = il * hp.n_expert_used + k;
                        if (hl[idx] >= 0) ecache.touch_hit(il, hl[idx]);
                    }
                }
                const int32_t * dml = (const int32_t *) b_dom_miss_log.contents;
                std::vector<std::pair<int, int>> dom_batch;
                dom_batch.reserve((size_t) n_dom);
                for (int il = il0; il < il1; ++il) {
                    for (int k = 0; k < hp.n_expert_used; ++k) {
                        const int idx = il * hp.n_expert_used + k;
                        if (dml[idx] >= 0) dom_batch.push_back({il, dml[idx]});
                    }
                }
                const double t_i0 = prof ? now_s() : 0.0;
                ecache.fetch_multi(rt, io, gguf.fd_nocache, dom_batch, st);
                if (prof) pf_io += now_s() - t_i0;
                pf_need += (int) dom_batch.size();
                pf_retries++;
                continue;
            }

            // Chunk accepted! Record hits/misses for this chunk's layers
            const int32_t * ml = (const int32_t *) b_miss_log.contents;
            for (int il = il0; il < il1; ++il) {
                for (int k = 0; k < hp.n_expert_used; ++k) {
                    const int idx = il * hp.n_expert_used + k;
                    if (hl[idx] >= 0) {
                        ecache.touch_hit(il, hl[idx]);
                        st.hits++;
                    }
                    if (ml[idx] >= 0) {
                        st.misses++;
                        if ((int) all_next_pf.size() < pf_max) all_next_pf.push_back({il, ml[idx]});
                    }
                }
            }
            break;
        }
        } // end attempt loop
        } // end chunk loop

        if (fast_1cb && !all_next_pf.empty()) {
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_req.swap(all_next_pf);
            }
            pf_cv.notify_one();
        }

        if (!fast_1cb && want_logits) {
            const bool do_cpu_lm = (T == 1) && output.type == GGML_TYPE_Q3_K && ev_lm && cpu_lm_frac > 0.0f;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = new_enc(cb);
            run_hc_mix(enc, hc_head_norm, hc_head_down, hc_head_up, TensorInfo{}, TensorInfo{});
            int r_split = hp.n_vocab;
            uint64_t lm_ev = 0;
            if (do_cpu_lm) {
                r_split = (int) ((float) hp.n_vocab * (1.0f - cpu_lm_frac));
                r_split = (r_split + 63) & ~63;
                r_split = std::clamp(r_split, 64, hp.n_vocab - 64);
                [enc endEncoding];
                lm_ev = ++ev_lm_seq;
                [cb encodeSignalEvent:ev_lm value:lm_ev];
                enc = new_enc(cb);
                rt.proj_ggml(enc, output.type, output.ne[0], r_split, res, output.buf_off, b_cur, 0, 1, b_logits, 0);
                st.n_disp++;
            } else {
                proj(enc, output, b_cur, (size_t) (T - 1) * hp.n_embd * sizeof(float), 1, b_logits, 0);
            }
            const double t_lm0 = prof ? now_s() : 0.0;
            [enc endEncoding];
            [cb commit];
            if (do_cpu_lm) {
                while (ev_lm.signaledValue < lm_ev) std::this_thread::yield();
                cpu_pool.run_q3k_lm_slice(
                    (const uint8_t *) res.contents + output.buf_off,
                    output.row_bytes, hp.n_embd, r_split, hp.n_vocab,
                    (const float *) b_cur.contents, 0.0f, (float *) b_logits.contents, true);
            }
            [cb waitUntilCompleted];
            st.n_cb++;
            if (prof) pf_lm += now_s() - t_lm0;
            if (hybrid_dec && !hybrid_pf.empty()) {
                {
                    std::lock_guard<std::mutex> lk(pf_mu);
                    pf_req.swap(hybrid_pf);
                }
                pf_cv.notify_one();
            }
        }

        tok_history.insert(tok_history.end(), tokens, tokens + T);
        n_past += T;
        st.tokens += (uint64_t) T;
        const double t_end = now_s();
        st.t_total += t_end - t0;
        if (prof && T > 1) {
            fprintf(stderr, "  [prof-pf] T=%d total=%.2fs (emb=%.2fs ple=%.2fs cb1=%.2fs io=%.2fs amx=%.2fs cb2=%.2fs lm=%.2fs misses=%d)\n",
                    T, t_end - t0, t_emb - t0, t_ple - t_emb, pf_cb1, pf_io, pf_amx, pf_cb2, pf_lm, pf_misses);
        } else if (prof && T == 1 && (n_past % 8 == 0)) {
            fprintf(stderr, "  [prof] tok=%d total=%.1fms (ple=%.1f bak=%.1f cb1=%.1f io=%.1f cb2=%.1f lm=%.1f need=%d ret=%d mode=%d)\n",
                    n_past, (t_end - t0) * 1e3, (t_ple - t_emb) * 1e3, pf_bak * 1e3, pf_cb1 * 1e3, pf_io * 1e3,
                    pf_cb2 * 1e3, pf_lm * 1e3, pf_need, pf_retries, fast_1cb ? gpu_route_mode : (hybrid_dec ? 2 : 0));
        }
        return want_logits ? (const float *) b_logits.contents : nullptr;
    }

    const float * eval(const int32_t * tokens, int n, bool want_logits) override {
        const float * out = nullptr;
        for (int off = 0; off < n; off += UB) {
            const int chunk = std::min(UB, n - off);
            out = eval_ubatch(tokens + off, chunk, want_logits && (off + chunk == n));
        }
        return out;
    }

    const float * eval_verify(const int32_t * tokens, int T) override {
        return eval_ubatch(tokens, T, true);
    }

    void rollback(int n_keep) override {
        if (n_keep < n_past) {
            n_past = std::max(0, n_keep);
            if ((int) tok_history.size() > n_past) tok_history.resize(n_past);
        }
    }
};

} // namespace

std::unique_ptr<ArchBackend> create_qwen4exp_backend() {
    return std::make_unique<Qwen4ExpBackend>();
}

} // namespace smol
