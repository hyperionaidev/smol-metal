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
#include "core/qwen4_cpu_neon.h"
#include "archs/qwen4exp/qwen4_dflash2.h"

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
    size_t                gdn_bak_bytes = 0;
    std::vector<uint8_t>  gdn_bak;
    std::vector<float>    res_hc_bak;

    // EXP-05: Batched eval_verify(T=2..8) + exact GPU-blit GDN/PLE rollback state
    static constexpr int MAX_VERIFY_T = 8;
    std::vector<int> recr_idx; // [n_layer] -> 0..n_recr-1 for GDN, -1 for QSA
    int              n_recr = 0;
    id<MTLBuffer>    b_ver_snap    = nil; // GPU pre-verify copy of all gdn_bak_slices (~33 MiB FP16)
    id<MTLBuffer>    b_ver_gdn_qkv = nil; // [n_recr, MAX_VERIFY_T, conv_ch] FP32
    id<MTLBuffer>    b_ver_gdn_ba  = nil; // [n_recr, MAX_VERIFY_T, 2 * nv] FP32
    int              ver_n_past0   = -1;
    int              ver_T         = 0;
    bool             ver_valid     = false;

    // EXP-05c: Native Metal DFlash2 Block-8 Speculative Drafter
    DFlash2Drafter   dflash;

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

    // Prefill weight-mass cap (scales smoothly with T: min(pf_cap, max(8, T/4)); 0 = 100% exact, -1 = cached-only!)
    int   pf_exact_top   = getenv("SMOL_PF_EXACT_TOP") ? atoi(getenv("SMOL_PF_EXACT_TOP"))       : 8;
    float pf_dom_ratio   = getenv("SMOL_PF_DOM_RATIO") ? (float) atof(getenv("SMOL_PF_DOM_RATIO")) : 0.35f;
    int   pf_min_tok     = getenv("SMOL_PF_MIN_TOK")   ? atoi(getenv("SMOL_PF_MIN_TOK"))         : 3;
    int   pf_cap         = getenv("SMOL_PF_CAP")       ? atoi(getenv("SMOL_PF_CAP"))             : 48;
    int   pf_top1_always = getenv("SMOL_PF_TOP1")      ? atoi(getenv("SMOL_PF_TOP1"))            : 1;
    float pf_cache_prior = getenv("SMOL_PF_CACHE_PRIOR") ? (float) atof(getenv("SMOL_PF_CACHE_PRIOR")) : 0.0f;
    int   pf_io_mode     = getenv("SMOL_PF_IO")        ? atoi(getenv("SMOL_PF_IO"))              : 0;

    struct StagedExp { int il, ex; std::vector<uint8_t> gu, up, dn; };
    std::thread pf_thread;
    std::mutex pf_mu;
    std::condition_variable pf_cv;
    bool pf_stop = false;
    std::vector<std::pair<int, int>> pf_req;
    std::vector<StagedExp> pf_done;

    // 4-P-core Firestorm NEON/SDOT CPU pool for 50/50 Q3_K LM-head + heterogeneous IQ1_M MoE & Q4_0 dense split
    ink_cpu::PCorePool cpu_pool;
    id<MTLSharedEvent> ev_lm = nil;
    uint64_t           ev_lm_seq = 0;
    id<MTLSharedEvent> ev_cpu_go = nil;
    id<MTLSharedEvent> ev_cpu_done = nil;
    uint64_t           ev_cpu_seq = 0;
    float              cpu_lm_frac  = getenv("SMOL_CPU_LM_FRAC")  ? (float) atof(getenv("SMOL_CPU_LM_FRAC"))  : 0.45f;
    int                cpu_moe_k    = getenv("SMOL_CPU_MOE")      ? atoi(getenv("SMOL_CPU_MOE"))              : 0;
    float              cpu_q40_frac = getenv("SMOL_CPU_Q40_FRAC") ? (float) atof(getenv("SMOL_CPU_Q40_FRAC")) : 0.0f;
    int                warm_pct     = getenv("SMOL_WARM_PCT")     ? atoi(getenv("SMOL_WARM_PCT"))             : 82;
    qwen4_cpu::PackedQ8K  cpu_px_iq1m, cpu_ph_iq1m;
    qwen4_cpu::PackedQ8_0 cpu_px_q40;
    alignas(64) float     cpu_h_tmp[1024];

    // Apple AMX scratch (dynamic token-weighted prefill offload, pre-allocated for up to 4 P-cores!)
    float amx_pf_frac = getenv("SMOL_AMX_PF_FRAC") ? (float) atof(getenv("SMOL_AMX_PF_FRAC")) : 0.22f;
    int   amx_threads = getenv("SMOL_AMX_THR")     ? std::clamp(atoi(getenv("SMOL_AMX_THR")), 1, 4) : 4;
    int   amx_min_ne  = getenv("SMOL_AMX_MIN_NE")  ? atoi(getenv("SMOL_AMX_MIN_NE")) : 8;
    std::vector<float> amx_tw1[4], amx_tw2[4], amx_twd[4], amx_tg[4], amx_tu[4], amx_th[4];
    id<MTLSharedEvent> ev_amx = nil;
    uint64_t           ev_amx_seq = 0;

    // Pre-cached Metal pipeline states (eliminates ~600 std::string hash lookups/tok = -0.8 ms/tok!)
    id<MTLComputePipelineState> pso_rmsnorm = nil, pso_hc_dn = nil, pso_hc_up = nil, pso_hc_pre = nil;
    id<MTLComputePipelineState> pso_hc_comb = nil, pso_hc_comb_norm = nil, pso_moe_red_comb_norm = nil;
    id<MTLComputePipelineState> pso_hc_ss = nil, pso_gdn_conv_s = nil, pso_gdn_f128 = nil, pso_gdn_f256 = nil;
    id<MTLComputePipelineState> pso_route = nil, pso_silu_mul = nil, pso_moe_red = nil, pso_moe_red_hc = nil;
    id<MTLComputePipelineState> pso_gu_v2 = nil, pso_dn_v2 = nil, pso_iq3s_v2 = nil, pso_iq4xs_v2 = nil;

    // Apple Silicon custom extension toggles (verified winning defaults; every lever remains env-overridable!)
    static bool env_bool(const char * name, bool def) {
        const char * v = getenv(name);
        return (v && *v) ? (atoi(v) != 0) : def;
    }
    bool  opt_fused_moe = env_bool("SMOL_FUSED_MOE",    false);
    bool  opt_split_dn  = env_bool("SMOL_SPLIT_DN",     true);
    bool  opt_gdn       = env_bool("SMOL_GDN_OPT",      false);
    bool  opt_gdn_fp16  = env_bool("SMOL_GDN_FP16",     true);
    bool  opt_router_q8 = env_bool("SMOL_ROUTER_Q8",    true);
    bool  opt_ba_f16    = env_bool("SMOL_BA_F16",       true);
    bool  opt_async_ple = env_bool("SMOL_ASYNC_PLE",    true);
    bool  opt_skip_ple  = env_bool("SMOL_SKIP_PLE",     false);
    int   opt_fuse_hc   = getenv("SMOL_FUSE_HC")   ? atoi(getenv("SMOL_FUSE_HC"))     : 3;
    int   opt_fuse_gdn  = getenv("SMOL_FUSE_GDN")  ? atoi(getenv("SMOL_FUSE_GDN"))    : 2;
    int   opt_fuse_comb = getenv("SMOL_FUSE_COMB") ? atoi(getenv("SMOL_FUSE_COMB"))   : 0;
    int   opt_iq1m_v2   = getenv("SMOL_IQ1M_V2")   ? atoi(getenv("SMOL_IQ1M_V2"))     : 3;
    int   opt_dense_v2  = getenv("SMOL_DENSE_V2")  ? atoi(getenv("SMOL_DENSE_V2"))    : 0;
    bool  opt_gqa8_pf   = env_bool("SMOL_GQA8_PF",      true);
    bool  opt_par_pf    = env_bool("SMOL_PAR_PF",       false);
    float opt_top_p     = getenv("SMOL_TOP_P")     ? (float) atof(getenv("SMOL_TOP_P")) : 1.0f;
    int   opt_min_k     = getenv("SMOL_MIN_K")     ? atoi(getenv("SMOL_MIN_K"))         : 4;
    int   opt_eff_topk  = getenv("SMOL_EFF_TOPK")  ? atoi(getenv("SMOL_EFF_TOPK"))      : 8;
    int   opt_bi_topk   = getenv("SMOL_BI_TOPK")   ? atoi(getenv("SMOL_BI_TOPK"))       : 0;
    bool  opt_stage_prof = env_bool("SMOL_STAGE_PROF",  false);
    bool  opt_fast_dense = env_bool("SMOL_FAST_DENSE",  false);
    bool  opt_fast_iq1m  = env_bool("SMOL_FAST_IQ1M",   false);
    bool  opt_fused_red  = env_bool("SMOL_FUSED_RED_HC", true);
    std::vector<bool> skip_layer;
    std::vector<bool> skip_moe_layer;
    std::vector<int>  layer_topk;

    // Async PLE E-core thread + MTLSharedEvent (overlaps 16 PLE preads behind Layers 0 & 1!)
    id<MTLSharedEvent> ev_ple = nil;
    uint64_t           ev_ple_seq = 0;
    std::thread        ple_thread;
    std::mutex         ple_mu;
    std::condition_variable ple_cv;
    bool               ple_stop = false;
    bool               ple_has_job = false;
    std::vector<int32_t> ple_job_rows;
    uint64_t           ple_job_sig = 0;

    // Small direct-mapped RAM cache for hot token_embd rows (4096 rows x 2048 FP16 = 16 MiB)
    static constexpr int EMB_CACHE_SZ = 4096;
    std::vector<int32_t> emb_cache_id;
    std::vector<ggml_fp16_t> emb_cache_val;

    void start_ple_worker() {
        if (ple_thread.joinable()) return;
        ev_ple = [rt.dev newSharedEvent];
        ev_ple.signaledValue = 0;
        ple_thread = std::thread([this]() {
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
            while (true) {
                std::vector<int32_t> rids;
                uint64_t sig = 0;
                {
                    std::unique_lock<std::mutex> lk(ple_mu);
                    ple_cv.wait(lk, [&]() { return ple_stop || ple_has_job; });
                    if (ple_stop) break;
                    rids.swap(ple_job_rows);
                    sig = ple_job_sig;
                    ple_has_job = false;
                }
                gguf.read_rows_f32_parallel(io, ple_embd, rids.data(), (int) rids.size(),
                                            (float *) b_ple_emb.contents, ple_scale, &st.ple_bytes);
                ev_ple.signaledValue = sig;
            }
        });
    }

    ~Qwen4ExpBackend() override {
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            pf_stop = true;
        }
        pf_cv.notify_all();
        if (pf_thread.joinable()) pf_thread.join();
        {
            std::lock_guard<std::mutex> lk(ple_mu);
            ple_stop = true;
        }
        ple_cv.notify_all();
        if (ple_thread.joinable()) ple_thread.join();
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
                    if (gr.split_gu) se.up.resize(gr.up_bytes);
                    se.dn.resize(gr.dn_bytes);
                    bool ok = ecache.read_expert_from_pack(il, ex, se.gu.data(),
                                                           gr.split_gu ? se.up.data() : nullptr, se.dn.data());
                    if (!ok) {
                        ok = pread(gguf.fd_nocache, se.gu.data(), gr.gu_bytes,
                                   (off_t) (d.gu_off + (uint64_t) ex * d.gu_bytes)) == (ssize_t) gr.gu_bytes;
                        if (ok && gr.split_gu) {
                            ok = pread(gguf.fd_nocache, se.up.data(), gr.up_bytes,
                                       (off_t) (d.up_off + (uint64_t) ex * d.up_bytes)) == (ssize_t) gr.up_bytes;
                        }
                        if (ok) {
                            ok = pread(gguf.fd_nocache, se.dn.data(), gr.dn_bytes,
                                       (off_t) (d.dn_off + (uint64_t) ex * d.dn_bytes)) == (ssize_t) gr.dn_bytes;
                        }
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
            if (strcmp(v, "f16")  == 0 || strcmp(v, "F16") == 0) return GGML_TYPE_F16;
            if (strcmp(v, "q8_0") == 0 || strcmp(v, "Q8_0") == 0) return GGML_TYPE_Q8_0;
            if (strcmp(v, "q2_k") == 0 || strcmp(v, "Q2_K") == 0) return GGML_TYPE_Q2_K;
            if (strcmp(v, "q3_k") == 0 || strcmp(v, "Q3_K") == 0) return GGML_TYPE_Q3_K;
            if (strcmp(v, "q4_k") == 0 || strcmp(v, "Q4_K") == 0) return GGML_TYPE_Q4_K;
            if (strcmp(v, "q4_0") == 0 || strcmp(v, "Q4_0") == 0) return GGML_TYPE_Q4_0;
            return def_t;
        };
        const ggml_type lm_qtype     = parse_qtype("SMOL_LM_QUANT",    GGML_TYPE_Q3_K);
        const ggml_type dense_qtype  = parse_qtype("SMOL_DENSE_QUANT", GGML_TYPE_Q4_0);
        const ggml_type hc_qtype     = parse_qtype("SMOL_HC_QUANT",    GGML_TYPE_Q4_0);
        const ggml_type router_qtype = opt_router_q8 ? parse_qtype("SMOL_ROUTER_QUANT", GGML_TYPE_Q8_0) : GGML_TYPE_COUNT;
        const ggml_type ba_qtype     = opt_ba_f16    ? GGML_TYPE_F16  : GGML_TYPE_COUNT;
        const bool      force_requant = getenv("SMOL_FORCE_REQUANT") && atoi(getenv("SMOL_FORCE_REQUANT")) != 0;

        // Parse optional Block-Influence layer pruning / MoE pruning / per-layer top-K masks
        skip_layer.assign(hp.n_layer, false);
        skip_moe_layer.assign(hp.n_layer, false);
        layer_topk.assign(hp.n_layer, std::clamp(opt_eff_topk, 1, hp.n_expert_used));
        auto parse_layer_list = [&](const char * env_name, std::vector<bool> & mask) {
            const char * s = getenv(env_name);
            if (!s || !*s) return;
            const char * p = s;
            while (*p) {
                while (*p == ',' || *p == ' ') ++p;
                if (!*p) break;
                int v = atoi(p);
                if (v >= 0 && v < hp.n_layer) mask[v] = true;
                while (*p && *p != ',' && *p != ' ') ++p;
            }
        };
        parse_layer_list("SMOL_SKIP_LAYERS",     skip_layer);
        parse_layer_list("SMOL_SKIP_MOE_LAYERS", skip_moe_layer);
        if (opt_bi_topk > 0) {
            // Measured Block Influence (BI_moe) across 40 layers from calibration scan:
            // High BI_moe (>=0.02): L00,11,12,13,14,17,18,20,21,22,23,24,26,39 -> keep full 8
            // Med  BI_moe (0.01..0.02): L02,03,04,05,09,10,15,16,19,25,31,32 -> keep 6 (or 5 if mode=2)
            // Low  BI_moe (<0.01): L01,06,07,08,27,28,29,30,33,34,35,36,37,38 -> keep 4 (or 3 if mode=2)
            static const float kBiMoe[40] = {
                0.195f,0.005f,0.014f,0.012f,0.014f,0.010f,0.005f,0.005f,0.007f,0.012f,
                0.011f,0.025f,0.039f,0.058f,0.153f,0.011f,0.019f,0.060f,0.035f,0.012f,
                0.021f,0.038f,0.102f,0.083f,0.028f,0.011f,0.081f,0.009f,0.008f,0.006f,
                0.007f,0.011f,0.011f,0.006f,0.007f,0.006f,0.007f,0.008f,0.008f,0.038f
            };
            for (int il = 0; il < hp.n_layer && il < 40; ++il) {
                if (kBiMoe[il] >= 0.020f)      layer_topk[il] = 8;
                else if (kBiMoe[il] >= 0.010f) layer_topk[il] = (opt_bi_topk >= 2 ? 5 : 6);
                else                           layer_topk[il] = (opt_bi_topk >= 2 ? 3 : 4);
            }
        }

        struct ResLoadItem {
            TensorInfo * dst; ggml_type src_type; uint64_t src_off; size_t src_bytes;
            int64_t n_elems; int conv_mode; // 0=raw, 1=to_f32, 2=to_f16, 3=requant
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
            } else if (!force_f32 && (ti->type == GGML_TYPE_BF16 || (target_q == GGML_TYPE_F16 && ti->type == GGML_TYPE_F32))) {
                cmode         = 2;
                dst.type      = GGML_TYPE_F16;
                dst.nbytes    = (size_t) ne_tot * sizeof(ggml_fp16_t);
                dst.row_bytes = (size_t) ti->ne[0] * sizeof(ggml_fp16_t);
            } else if (!force_f32 && target_q != GGML_TYPE_COUNT && target_q != GGML_TYPE_F16 && target_q != ti->type &&
                       (ti->ne[0] % (int64_t) ggml_blck_size(target_q) == 0)) {
                const size_t new_rb = ggml_row_size(target_q, ti->ne[0]);
                const size_t new_nb = new_rb * (size_t) (ne_tot / ti->ne[0]);
                if (force_requant || new_nb < ti->nbytes) {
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

            // Hyper-Connection highway projections (optional SMOL_HC_QUANT)
            want_res(p + "hc_attn_norm.weight",        l.hc_attn_norm, true, true);
            want_res(p + "hc_attn_up.weight",          l.hc_attn_up,   true, false, hc_qtype);
            want_res(p + "hc_attn_down_inject.weight", l.hc_attn_down_inject, false, false, hc_qtype);
            if (!l.hc_attn_down_inject.ok()) {
                want_res(p + "hc_attn_down.weight",    l.hc_attn_down, true, false, hc_qtype);
                want_res(p + "hc_attn_inject.weight",  l.hc_attn_inject, true);
            }
            want_res(p + "hc_ffn_norm.weight",         l.hc_ffn_norm, true, true);
            want_res(p + "hc_ffn_up.weight",           l.hc_ffn_up,   true, false, hc_qtype);
            want_res(p + "hc_ffn_down_inject.weight",  l.hc_ffn_down_inject, false, false, hc_qtype);
            if (!l.hc_ffn_down_inject.ok()) {
                want_res(p + "hc_ffn_down.weight",     l.hc_ffn_down, true, false, hc_qtype);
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
                want_res(p + "ssm_beta_alpha.weight", l.ssm_beta_alpha_cat, false, false, ba_qtype);
                if (!l.ssm_beta_alpha_cat.ok()) want_res(p + "ssm_beta_alpha_cat.weight", l.ssm_beta_alpha_cat, false, false, ba_qtype);
                if (!l.ssm_beta_alpha_cat.ok()) {
                    want_res(p + "ssm_beta.weight",       l.ssm_beta, true, false, ba_qtype);
                    want_res(p + "ssm_alpha.weight",      l.ssm_alpha, true, false, ba_qtype);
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

            want_res(p + "ffn_gate_inp.weight",       l.ffn_gate_inp, false, false, router_qtype);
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
                    ggml_fp16_t * dst_h = (ggml_fp16_t *) ((uint8_t *) res.contents + item.dst->buf_off);
                    if (item.src_type == GGML_TYPE_F32) {
                        ggml_fp32_to_fp16_row((const float *) raw.data(), dst_h, item.n_elems);
                    } else {
                        std::vector<float> tmp((size_t) item.n_elems);
                        if (to_f) to_f(raw.data(), tmp.data(), item.n_elems);
                        ggml_fp32_to_fp16_row(tmp.data(), dst_h, item.n_elems);
                    }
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

        // 4. Initialize generalized RAM+SSD ExpertCache (+ auto-detected .q4pack sequential pre-warm or calib pre-warm!)
        if (!ecache.init(rt, hp.n_layer, hp.n_expert, exp_descs, opt.cache_mib, opt.verbose, err)) return false;
        bool cache_prewarmed = false;
        const char * pack_env = getenv("SMOL_EXPERT_PACK");
        if (pack_env) {
            if (*pack_env && strcmp(pack_env, "0") != 0 && strcmp(pack_env, "none") != 0) {
                if (ecache.attach_pack(pack_env, opt.verbose)) {
                    cache_prewarmed = ecache.warm_from_pack(warm_pct, opt.verbose);
                }
            }
        } else {
            // Auto-discover sibling .q4pack beside model GGUF (<stem>-hot128.q4pack or <stem>.q4pack)
            std::string stem = opt.model;
            if (stem.size() > 5 && stem.compare(stem.size() - 5, 5, ".gguf") == 0) {
                stem.resize(stem.size() - 5);
            }
            const std::string cands[2] = { stem + "-hot128.q4pack", stem + ".q4pack" };
            for (const auto & cp : cands) {
                if (ecache.attach_pack(cp, opt.verbose)) {
                    cache_prewarmed = ecache.warm_from_pack(warm_pct, opt.verbose);
                    break;
                }
            }
        }
        if (!cache_prewarmed) if (const char * warm_path = getenv("SMOL_WARM_CALIB"); warm_path && *warm_path) {
            FILE * fp = fopen(warm_path, "rb");
            if (fp) {
                int32_t hdr[2] = {0, 0};
                if (fread(hdr, sizeof(int32_t), 2, fp) == 2 && hdr[0] == hp.n_layer && hdr[1] == hp.n_expert) {
                    std::vector<float> mass((size_t) hp.n_layer * hp.n_expert);
                    if (fread(mass.data(), sizeof(float), mass.size(), fp) == mass.size()) {
                        const double tw0 = now_s();
                        std::vector<std::pair<int, int>> warm_pairs;
                        for (size_t g = 0; g < ecache.groups.size(); ++g) {
                            const int n_slots = ecache.groups[g].n_slots;
                            std::vector<std::pair<float, std::pair<int, int>>> cands;
                            for (int il = 0; il < hp.n_layer; ++il) {
                                if (ecache.layers[il].group != (int) g) continue;
                                // Normalize per-layer mass so every layer in the group gets fair coverage
                                float lsum = 0.0f;
                                for (int e = 0; e < hp.n_expert; ++e) lsum += mass[(size_t) il * hp.n_expert + e];
                                const float inv = lsum > 0.0f ? (1.0f / lsum) : 1.0f;
                                for (int e = 0; e < hp.n_expert; ++e) {
                                    cands.push_back({mass[(size_t) il * hp.n_expert + e] * inv, {il, e}});
                                }
                            }
                            std::sort(cands.begin(), cands.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                            // Reserve headroom for live misses & avoid 8GB unified swap pressure during prefill
                            const int pct_use = std::clamp(warm_pct, 10, 98);
                            const int take = std::min((int) cands.size(), std::max(1, (n_slots * pct_use) / 100));
                            for (int i = 0; i < take; ++i) warm_pairs.push_back(cands[i].second);
                        }
                        Stats dummy_st;
                        ecache.fetch_multi(rt, io, gguf.fd_nocache, warm_pairs, dummy_st);
                        // Give warmed entries gentle initial LFU score so active prompt experts easily beat cold pre-warmed ones
                        for (auto & gr : ecache.groups) {
                            for (float & sc : gr.lfu_score) if (sc > 0.0f) sc = 0.25f;
                        }
                        cache_prewarmed = true;
                        if (opt.verbose) {
                            fprintf(stderr, "smol: pre-warmed %zu experts from %s in %.2f s (%.1f MiB)\n",
                                    warm_pairs.size(), warm_path, now_s() - tw0, dummy_st.bytes_read / 1048576.0);
                        }
                    }
                }
                fclose(fp);
            }
        }
        // When cache is pre-warmed (~97.5% hit rate), promote fast 1-CB cached routing & capped prefill (<=4 misses/layer)
        // so both 4K & 16K Needle-in-a-Haystack pass 3/3 exact while keeping 4-thread AMX active (~200+ tok/s prefill)!
        if (cache_prewarmed) {
            if (!getenv("SMOL_GPU_ROUTE"))      gpu_route_mode = 1;
            if (!getenv("SMOL_PF_CAP"))         pf_cap         = 4;
            if (!getenv("SMOL_PF_TOP1"))        pf_top1_always = 0;
            if (!getenv("SMOL_PF_CACHE_PRIOR")) pf_cache_prior = 0.40f;
        }

        // 5. Allocate DeltaNet recurrent states & Q8_0 KV caches
        const int conv_ch = 2 * hp.ssm_n_group * hp.ssm_d_state + hp.ssm_dt_rank * hp.ssm_d_state;
        gdn_conv_st.resize(hp.n_layer, nil);
        gdn_ssm_st.resize(hp.n_layer, nil);
        kc.resize(hp.n_layer, nil); vc.resize(hp.n_layer, nil);
        ks.resize(hp.n_layer, nil); vs.resize(hp.n_layer, nil);

        size_t kv_tot = 0, ssm_tot = 0;
        const int kvw = hp.n_head_kv * hp.head_dim;
        const size_t ssm_elem_bytes = opt_gdn_fp16 ? sizeof(ggml_fp16_t) : sizeof(float);
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recr[il]) {
                const size_t cb = (size_t) conv_ch * (size_t) std::max(1, hp.ssm_d_conv - 1) * sizeof(float);
                const size_t sb = (size_t) hp.ssm_dt_rank * (size_t) hp.ssm_d_state * (size_t) hp.ssm_d_state * ssm_elem_bytes;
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
            fprintf(stderr, "smol: Qwen4 states: DeltaNet %.1f MiB (%s) + QSA Q8_0 KV %.1f MiB (n_ctx=%d)\n",
                    ssm_tot / 1048576.0, opt_gdn_fp16 ? "FP16" : "FP32", kv_tot / 1048576.0, opt.n_ctx);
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
        b_logits  = fbuf((size_t) MAX_VERIFY_T * hp.n_vocab_pad);
        b_sel_slots = rt.buf((size_t) hp.n_layer * MAX_VERIFY_T * hp.n_expert_used * sizeof(int32_t));
        b_sel_wts   = fbuf((size_t) hp.n_layer * MAX_VERIFY_T * hp.n_expert_used);
        b_miss_log     = rt.buf((size_t) hp.n_layer * MAX_VERIFY_T * hp.n_expert_used * sizeof(int32_t));
        b_hit_log      = rt.buf((size_t) hp.n_layer * MAX_VERIFY_T * hp.n_expert_used * sizeof(int32_t));
        b_dom_miss_log = rt.buf((size_t) hp.n_layer * hp.n_expert_used * sizeof(int32_t));
        b_dom_miss_cnt = rt.buf(sizeof(int32_t));

        // Build snapshot slice table for fast parallel DeltaNet+PLE rollback (Chunked Speculative & eval_verify!)
        size_t bak_tot = 0;
        gdn_bak_slices.clear();
        recr_idx.assign(hp.n_layer, -1);
        n_recr = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recr[il]) recr_idx[il] = n_recr++;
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
        gdn_bak_bytes = bak_tot;
        if (gpu_route_mode == 3) {
            gdn_bak.resize(bak_tot);
            res_hc_bak.resize(hc_dim);
        }

        if (gpu_route_mode > 0) start_prefetcher();
        if (opt_async_ple) {
            start_ple_worker();
            emb_cache_id.assign(EMB_CACHE_SZ, -1);
            emb_cache_val.resize((size_t) EMB_CACHE_SZ * hp.n_embd);
        }
        if ((output.type == GGML_TYPE_Q3_K && cpu_lm_frac > 0.0f) || cpu_moe_k > 0 || cpu_q40_frac > 0.0f) {
            ev_lm = [rt.dev newSharedEvent];
            ev_lm.signaledValue = 0;
            ev_cpu_go = [rt.dev newSharedEvent];
            ev_cpu_go.signaledValue = 0;
            ev_cpu_done = [rt.dev newSharedEvent];
            ev_cpu_done.signaledValue = 0;
            qwen4_cpu::q4_tables();
            cpu_pool.start(4);
            if (opt.verbose) {
                fprintf(stderr, "smol: 4-P-core NEON SDOT active (lm_frac=%.2f cpu_moe=%d cpu_q40=%.2f)\n",
                        cpu_lm_frac, cpu_moe_k, cpu_q40_frac);
            }
        }
        if (amx_pf_frac > 0.0f) {
            ev_amx = [rt.dev newSharedEvent];
            ev_amx.signaledValue = 0;
            for (int t = 0; t < amx_threads; ++t) {
                amx_tw1[t].resize((size_t) hp.n_ff_exp * hp.n_embd);
                amx_tw2[t].resize((size_t) hp.n_ff_exp * hp.n_embd);
                amx_twd[t].resize((size_t) hp.n_embd   * hp.n_ff_exp);
            }
        }
        // Pre-cache hot Metal pipeline states (zero std::string / hash-table lookup on T=1 decode path!)
        pso_rmsnorm           = rt.pipe("smol_rmsnorm");
        pso_hc_dn             = rt.pipe("q4_hc_down_inject_silu_q4_0");
        pso_hc_up             = rt.pipe("q4_hc_up_pre_mix_q4_0");
        pso_hc_pre            = rt.pipe("q4_hc_pre_mix");
        pso_hc_comb           = rt.pipe("q4_hc_post_combine");
        pso_hc_comb_norm      = rt.pipe("q4_hc_combine_rmsnorm");
        pso_moe_red_comb_norm = rt.pipe("q4_moe_reduce_combine_rmsnorm");
        pso_hc_ss             = rt.pipe("q4_hc_split_silu");
        pso_gdn_conv_s        = rt.pipe("q4_gdn_conv_silu_strided");
        pso_gdn_f128          = rt.pipe("q4_gdn_rec_norm_gate_fp16");
        pso_gdn_f256          = rt.pipe("q4_gdn_rec_norm_gate_fp16_256");
        pso_route             = rt.pipe("q4_gpu_route_softmax");
        pso_silu_mul          = rt.pipe("smol_silu_mul");
        pso_moe_red           = rt.pipe("q4_moe_reduce_ind");
        pso_moe_red_hc        = rt.pipe("q4_moe_reduce_hc_combine");
        pso_gu_v2             = rt.pipe("q4_moe_gu_pair_ind_iq1_m_v2");
        pso_dn_v2             = rt.pipe("q4_moe_dn_ind_iq1_m_v2");
        pso_iq3s_v2           = rt.pipe("q4_mv_iq3_s_v2");
        pso_iq4xs_v2          = rt.pipe("q4_mv_iq4_xs_v2");
        reset();
        return true;
    }

    void reset() override {
        n_past = 0;
        tok_history.clear();
        ver_valid = false;
        ver_T = 0;
        ver_n_past0 = -1;
        if (dflash.active) dflash.reset();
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
    // For 2 <= T <= 8 and ne01 >= 32, uses Apple Silicon simdgroup_half8x8 32x8 micro-GEMM (1.88 TFLOPS, 1x DRAM BW!)
    void proj(id<MTLComputeCommandEncoder> enc, const TensorInfo & w,
              id<MTLBuffer> in_buf, size_t in_off, int T,
              id<MTLBuffer> out_buf, size_t out_off) {
        if (T == 1 && (opt_dense_v2 != 0) && (w.ne[0] % 256) == 0) {
            id<MTLComputePipelineState> dp = nil;
            if      ((opt_dense_v2 & 1) && w.type == GGML_TYPE_IQ3_S)  dp = pso_iq3s_v2;
            else if ((opt_dense_v2 & 2) && w.type == GGML_TYPE_IQ4_XS) dp = pso_iq4xs_v2;
            if (dp) {
                struct { int32_t ne00, ne01; uint64_t nb01; } ma = { (int32_t) w.ne[0], (int32_t) w.ne[1], (uint64_t) w.row_bytes };
                [enc setComputePipelineState:dp];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:res     offset:w.buf_off atIndex:1];
                [enc setBuffer:in_buf  offset:in_off    atIndex:2];
                [enc setBuffer:out_buf offset:out_off   atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.ne[1] + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                st.n_disp++;
                return;
            }
        }
        if (T == 1 && opt_fast_dense && (w.ne[0] % 256) == 0) {
            const char * fk = nullptr;
            if      (w.type == GGML_TYPE_IQ3_S)  fk = "q4_mv_iq3_s_f32_fast";
            else if (w.type == GGML_TYPE_IQ4_XS) fk = "q4_mv_iq4_xs_f32_fast";
            if (fk) {
                struct { int32_t ne00, ne01; uint64_t nb01; } ma = { (int32_t) w.ne[0], (int32_t) w.ne[1], (uint64_t) w.row_bytes };
                [enc setComputePipelineState:rt.pipe(fk)];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:res     offset:w.buf_off atIndex:1];
                [enc setBuffer:in_buf  offset:in_off    atIndex:2];
                [enc setBuffer:out_buf offset:out_off   atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.ne[1] + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                st.n_disp++;
                return;
            }
        }
        if (T >= 2 && T <= 8) {
            static const bool use_mm8 = getenv("SMOL_MM8") && atoi(getenv("SMOL_MM8")) != 0;
            if (use_mm8 && w.ne[1] >= 32 && (w.ne[0] % 32) == 0) {
                const char * mmk = nullptr;
                if      (w.type == GGML_TYPE_Q4_0)  mmk = "q4_mm8_q4_0";
                else if (w.type == GGML_TYPE_Q8_0)  mmk = "q4_mm8_q8_0";
                else if (w.type == GGML_TYPE_F16)   mmk = "q4_mm8_f16";
                else if (w.type == GGML_TYPE_Q4_K && (w.ne[0] % 256) == 0) mmk = "q4_mm8_q4_K";
                if (mmk) {
                    struct { int32_t ne00, ne01, T, pad; uint64_t nb01; } ba = {
                        (int32_t) w.ne[0], (int32_t) w.ne[1], T, 0, (uint64_t) w.row_bytes
                    };
                    [enc setComputePipelineState:rt.pipe(mmk)];
                    [enc setBytes:&ba length:sizeof(ba) atIndex:0];
                    [enc setBuffer:res     offset:w.buf_off atIndex:1];
                    [enc setBuffer:in_buf  offset:in_off    atIndex:2];
                    [enc setBuffer:out_buf offset:out_off   atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((w.ne[1] + 31) / 32, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    st.n_disp++;
                    return;
                }
            }
            const char * prefix = nullptr;
            if      (w.type == GGML_TYPE_Q4_0   && (w.ne[0] % 32)  == 0) prefix = "q4_mv_q4_0_batch_t";
            else if (w.type == GGML_TYPE_Q8_0   && (w.ne[0] % 32)  == 0) prefix = "q4_mv_q8_0_batch_t";
            else if (w.type == GGML_TYPE_F16    && (w.ne[0] % 8)   == 0) prefix = "q4_mv_f16_batch_t";
            else if (w.type == GGML_TYPE_Q4_K   && (w.ne[0] % 256) == 0) prefix = "q4_mv_q4_K_batch_t";
            else if (T <= 4 && w.type == GGML_TYPE_IQ4_XS && (w.ne[0] % 256) == 0) prefix = "q4_mv_iq4_xs_batch_t";
            else if (T <= 4 && w.type == GGML_TYPE_IQ3_S  && (w.ne[0] % 256) == 0) prefix = "q4_mv_iq3_s_batch_t";
            if (prefix) {
                const int nr  = (T <= 4) ? 4 : 2;
                const int nsg = 2;
                struct { int32_t ne00, ne01, T, pad; uint64_t nb01; } ba = {
                    (int32_t) w.ne[0], (int32_t) w.ne[1], T, 0, (uint64_t) w.row_bytes
                };
                const std::string kname = std::string(prefix) + std::to_string(T);
                [enc setComputePipelineState:rt.pipe(kname)];
                [enc setBytes:&ba length:sizeof(ba) atIndex:0];
                [enc setBuffer:res     offset:w.buf_off atIndex:1];
                [enc setBuffer:in_buf  offset:in_off    atIndex:2];
                [enc setBuffer:out_buf offset:out_off   atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w.ne[1] + nr * nsg - 1) / (nr * nsg), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
                st.n_disp++;
                return;
            }
        }
        rt.proj_ggml(enc, w.type, w.ne[0], w.ne[1], res, w.buf_off, in_buf, in_off, T, out_buf, out_off);
        st.n_disp++;
    }

    // Compute Qwen4 Layer-2 Engram/PLE n-gram hash rows (and optionally launch async E-core read!)
    uint64_t load_ple_rows(const int32_t * tokens, int T, bool async_mode = false) {
        if (opt_skip_ple || hp.ple_layer < 0 || !ple_embd.ok()) return 0;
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
        st.ple_reads += row_ids.size();
        if (async_mode && ev_ple && ple_thread.joinable()) {
            const uint64_t sig = ++ev_ple_seq;
            {
                std::lock_guard<std::mutex> lk(ple_mu);
                ple_job_rows = std::move(row_ids);
                ple_job_sig  = sig;
                ple_has_job  = true;
            }
            ple_cv.notify_one();
            return sig;
        }
        gguf.read_rows_f32_parallel(io, ple_embd, row_ids.data(), (int) row_ids.size(),
                                    (float *) b_ple_emb.contents, ple_scale, &st.ple_bytes);
        if (dump) {
            std::vector<float> rf(row_ids.size());
            for (size_t i = 0; i < row_ids.size(); ++i) rf[i] = (float) row_ids[i];
            dump("ple_rows", rf.data(), rf.size());
        }
        return 0;
    }

    const float * eval_ubatch(const int32_t * tokens, int T, bool want_logits) {
        const double t0 = now_s();
        const int hc_dim = hp.hc * hp.n_embd;
        const bool prof = getenv("SMOL_PROFILE") && atoi(getenv("SMOL_PROFILE")) != 0;

        // 1. Lazy-read token embeddings (with optional 4K-row RAM cache when SMOL_ASYNC_PLE=1) and replicate across hc streams
        std::vector<float> emb_tmp((size_t) T * hp.n_embd);
        if (opt_async_ple && T == 1 && !emb_cache_id.empty()) {
            const int32_t tid = tokens[0];
            const int slot = (int) ((uint32_t) tid & (EMB_CACHE_SZ - 1));
            if (emb_cache_id[slot] == tid) {
                ggml_fp16_to_fp32_row(emb_cache_val.data() + (size_t) slot * hp.n_embd, emb_tmp.data(), hp.n_embd);
            } else {
                gguf.read_rows_f32(tok_embd, tokens, 1, emb_tmp.data(), 1.0f, &st.bytes_read);
                ggml_fp32_to_fp16_row(emb_tmp.data(), emb_cache_val.data() + (size_t) slot * hp.n_embd, hp.n_embd);
                emb_cache_id[slot] = tid;
            }
        } else {
            gguf.read_rows_f32_parallel(io, tok_embd, tokens, T, emb_tmp.data(), 1.0f, &st.bytes_read);
        }
        float * r_hc = (float *) b_res_hc.contents;
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < hp.hc; ++c) {
                memcpy(r_hc + ((size_t) t * hp.hc + c) * hp.n_embd,
                       emb_tmp.data() + (size_t) t * hp.n_embd,
                       (size_t) hp.n_embd * sizeof(float));
            }
        }
        const double t_emb = now_s();
        // Lazy-read Layer-2 Engram/PLE rows from SSD (async overlapped behind Layers 0 & 1 for BOTH T=1 and prefill!)
        const bool do_async_ple = opt_async_ple && !dump && !opt_skip_ple && hp.ple_layer >= 0 && ple_embd.ok();
        uint64_t ple_sig = load_ple_rows(tokens, T, do_async_ple);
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
                              const TensorInfo & wi, const TensorInfo & wdi, bool skip_norm = false) {
            if (!skip_norm) {
                struct { int32_t n, nrows; float eps; int32_t w_rows; } na = {hp.n_embd, T * hp.hc, hp.rms_eps, hp.hc};
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBytes:&na length:sizeof(na) atIndex:0];
                [enc setBuffer:b_res_hc offset:0 atIndex:1];
                [enc setBuffer:res offset:wn.buf_off atIndex:2];
                [enc setBuffer:b_xn offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T * hp.hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            }

            const float inv_hc = 1.0f / (float) hp.hc;
            if (wdi.ok()) {
                if (T == 1 && (opt_fuse_hc & 2) && wdi.type == GGML_TYPE_Q4_0 && (wdi.ne[0] % 32) == 0) {
                    struct { int32_t ne00, n_lo, n_inj; float inv_hc; uint64_t nb01; } hda = {
                        (int32_t) wdi.ne[0], hp.hc_low_rank, hp.hc, inv_hc, (uint64_t) wdi.row_bytes
                    };
                    [enc setComputePipelineState:pso_hc_dn];
                    [enc setBytes:&hda length:sizeof(hda) atIndex:0];
                    [enc setBuffer:res   offset:wdi.buf_off atIndex:1];
                    [enc setBuffer:b_xn  offset:0 atIndex:2];
                    [enc setBuffer:b_lo  offset:0 atIndex:3];
                    [enc setBuffer:b_inj offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(hp.hc_low_rank + hp.hc, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    st.n_disp++;
                    bar(enc);
                } else {
                    // Packed [T, hc_low_rank + hc] -> split into b_lo (using b_gate as temp) & b_inj, both scaled by 1/hc!
                    proj(enc, wdi, b_xn, 0, T, b_gate, 0);
                    bar(enc);
                    if (opt_gdn || opt_fuse_hc) {
                        struct { int32_t n0, n1, T; float sc; } hss = {hp.hc_low_rank, hp.hc, T, inv_hc};
                        [enc setComputePipelineState:pso_hc_ss];
                        [enc setBytes:&hss length:sizeof(hss) atIndex:0];
                        [enc setBuffer:b_gate offset:0 atIndex:1];
                        [enc setBuffer:b_lo   offset:0 atIndex:2];
                        [enc setBuffer:b_inj  offset:0 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(hp.hc_low_rank + hp.hc, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        bar(enc);
                    } else {
                        struct { int32_t n0, n1, T; float s0, s1; } spa = {hp.hc_low_rank, hp.hc, T, inv_hc, inv_hc};
                        [enc setComputePipelineState:rt.pipe("smol_split_2d")];
                        [enc setBytes:&spa length:sizeof(spa) atIndex:0];
                        [enc setBuffer:b_gate offset:0 atIndex:1];
                        [enc setBuffer:b_lo   offset:0 atIndex:2];
                        [enc setBuffer:b_inj  offset:0 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(hp.hc_low_rank + hp.hc, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        bar(enc);
                        struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.hc_low_rank, 1.0f, 0, 0};
                        [enc setComputePipelineState:rt.pipe("smol_silu_inplace")];
                        [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                        [enc setBuffer:b_lo offset:0 atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        bar(enc);
                    }
                }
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
                struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.hc_low_rank, 1.0f, 0, 0};
                [enc setComputePipelineState:rt.pipe("smol_silu_inplace")];
                [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                [enc setBuffer:b_lo offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            }

            if (T == 1 && (opt_fuse_hc & 1) && wu.type == GGML_TYPE_Q4_0 && hp.hc_low_rank == 256) {
                struct { int32_t n_embd, hc; uint64_t nb01; } hua = {
                    hp.n_embd, hp.hc, (uint64_t) wu.row_bytes
                };
                [enc setComputePipelineState:pso_hc_up];
                [enc setBytes:&hua length:sizeof(hua) atIndex:0];
                [enc setBuffer:res   offset:wu.buf_off atIndex:1];
                [enc setBuffer:b_lo  offset:0 atIndex:2];
                [enc setBuffer:b_xn  offset:0 atIndex:3];
                [enc setBuffer:b_cur offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((hp.n_embd + 15) / 16, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                st.n_disp++;
                bar(enc);
            } else {
                proj(enc, wu, b_lo, 0, T, b_gate, 0);
                bar(enc);

                struct { int32_t n_embd, hc, T; } hca = {hp.n_embd, hp.hc, T};
                [enc setComputePipelineState:pso_hc_pre];
                [enc setBytes:&hca length:sizeof(hca) atIndex:0];
                [enc setBuffer:b_xn offset:0 atIndex:1];
                [enc setBuffer:b_gate offset:0 atIndex:2];
                [enc setBuffer:b_cur offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            }
        };

        auto run_hc_combine = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> block_out) {
            struct { int32_t n_embd, hc, T; } hca = {hp.n_embd, hp.hc, T};
            [enc setComputePipelineState:pso_hc_comb];
            [enc setBytes:&hca length:sizeof(hca) atIndex:0];
            [enc setBuffer:b_res_hc offset:0 atIndex:1];
            [enc setBuffer:block_out offset:0 atIndex:2];
            [enc setBuffer:b_inj offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar(enc);
        };

        // Helper for 1-CB/token indirect GPU MoE dispatch (all topk experts in ONE dispatch!)
        auto ind_mv_name = [](ggml_type t, bool split) -> const char * {
            if (split) {
                switch (t) {
                    case GGML_TYPE_IQ1_M:   return "q4_moe_mv_ind_iq1_m_split";
                    case GGML_TYPE_IQ2_S:   return "q4_moe_mv_ind_iq2_s_split";
                    case GGML_TYPE_IQ3_S:   return "q4_moe_mv_ind_iq3_s_split";
                    case GGML_TYPE_IQ3_XXS: return "q4_moe_mv_ind_iq3_xxs_split";
                    default: return nullptr;
                }
            }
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
                if (!ind_mv_name(gr.gu_type, false) || !ind_mv_name(gr.up_type, false) || !ind_mv_name(gr.dn_type, false)) return false;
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
        const bool fast_1cb   = !dump && can_gpu_route();
        const bool spec_1cb   = (fast_1cb && gpu_route_mode == 3);
        const bool hybrid_dec = (!dump && !fast_1cb && (gpu_route_mode == 2 || gpu_route_mode == 3) && can_ind_moe());
        std::vector<std::pair<int, int>> hybrid_pf;

        id<MTLCommandBuffer> cb1 = nil;
        id<MTLComputeCommandEncoder> enc1 = nil;

        struct CpuJob {
            int kind; // 0 = MOE_IQ1M, 1 = PROJ_Q40
            uint64_t seq;
            int il, gpu_k, topk;
            const uint8_t * w_ptr; size_t w_rb;
            int n_in, r0, r1;
            const float * x_ptr;
            float * y_ptr;
        };
        std::vector<CpuJob> cpu_jobs;

        auto proj_ind = [&](id<MTLComputeCommandEncoder> e, ggml_type wt, int ne00, int ne01,
                            id<MTLBuffer> wbank, size_t exp_bytes,
                            id<MTLBuffer> inb, size_t src1_stride, id<MTLBuffer> outb,
                            bool allow_split = false, size_t slots_off = 0, int n_z = -1) {
            if (n_z < 0) n_z = hp.n_expert_used;
            if (n_z <= 0) return;
            if (opt_fast_iq1m && wt == GGML_TYPE_IQ1_M && (ne00 % 256) == 0) {
                struct { int32_t ne00, ne01; uint64_t nb01, exp_bytes, src1_stride; } fa = {
                    ne00, ne01, (uint64_t) ggml_row_size(wt, ne00), (uint64_t) exp_bytes, (uint64_t) src1_stride
                };
                [e setComputePipelineState:rt.pipe("q4_moe_mv_ind_iq1_m_fast")];
                [e setBytes:&fa length:sizeof(fa) atIndex:0];
                [e setBuffer:wbank       offset:0         atIndex:1];
                [e setBuffer:inb         offset:0         atIndex:2];
                [e setBuffer:outb        offset:0         atIndex:3];
                [e setBuffer:b_sel_slots offset:slots_off atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((ne01 + 7) / 8, 1, n_z)
                    threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                st.n_disp++;
                return;
            }
            const auto p = MetalRuntime::mv_params(wt, ne00);
            const bool do_split = allow_split && (ne00 == 512) &&
                                  (wt == GGML_TYPE_IQ1_M || wt == GGML_TYPE_IQ2_S || wt == GGML_TYPE_IQ3_S || wt == GGML_TYPE_IQ3_XXS);
            const int nr0 = do_split ? 8 : p.nr0;
            const size_t row = ggml_row_size(wt, ne00);
            struct {
                int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03;
                int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
                int32_t ne0, ne1, nr0; int16_t r2, r3;
            } a = {
                ne00, ne01, 1, ggml_type_size(wt), row, row * (size_t) ne01, row * (size_t) ne01,
                ne00, 1, 1, 4, (uint64_t) ne00 * 4, (uint64_t) ne00 * 4, (uint64_t) ne00 * 4,
                ne01, 1, nr0, 1, 1
            };
            struct { uint64_t exp_bytes, src1_stride; } meta = { (uint64_t) exp_bytes, (uint64_t) src1_stride };
            [e setComputePipelineState:rt.pipe_mv_named(ind_mv_name(wt, do_split), p.nsg, do_split)];
            [e setBytes:&a length:sizeof(a) atIndex:0];
            [e setBuffer:wbank offset:0 atIndex:1];
            [e setBuffer:inb   offset:0 atIndex:2];
            [e setBuffer:outb  offset:0 atIndex:3];
            [e setBuffer:b_sel_slots offset:slots_off atIndex:4];
            [e setBytes:&meta length:sizeof(meta) atIndex:5];
            [e setThreadgroupMemoryLength:(p.smem ? ((p.smem + 15u) & ~15u) : 16u) atIndex:0];
            const int64_t ng = (ne01 + nr0 * p.nsg - 1) / (nr0 * p.nsg);
            [e dispatchThreadgroups:MTLSizeMake(ng, 1, n_z)
                threadsPerThreadgroup:MTLSizeMake(32, p.nsg, 1)];
            st.n_disp++;
        };

        auto proj_dense_het = [&](id<MTLCommandBuffer> cb, __strong id<MTLComputeCommandEncoder> & enc,
                                  const TensorInfo & w, id<MTLBuffer> inb, id<MTLBuffer> outb) {
            if (fast_1cb && T == 1 && cpu_q40_frac > 0.0f && ev_cpu_go && w.type == GGML_TYPE_Q4_0 &&
                w.ne[1] >= 2048 && w.ne[0] >= 2048) {
                int r_split = (int)((float) w.ne[1] * (1.0f - cpu_q40_frac));
                r_split = (r_split + 31) & ~31;
                r_split = std::clamp(r_split, 64, (int) w.ne[1] - 64);
                const uint64_t seq = ++ev_cpu_seq;
                [enc endEncoding];
                [cb encodeSignalEvent:ev_cpu_go value:seq];
                enc = new_enc(cb);
                if (fast_1cb) enc1 = enc;
                rt.proj_ggml(enc, w.type, w.ne[0], r_split, res, w.buf_off, inb, 0, 1, outb, 0);
                st.n_disp++;
                [enc endEncoding];
                [cb encodeWaitForEvent:ev_cpu_done value:seq];
                enc = new_enc(cb);
                if (fast_1cb) enc1 = enc;
                cpu_jobs.push_back({1, seq, -1, 0, 0,
                                    (const uint8_t *) res.contents + w.buf_off, w.row_bytes,
                                    (int) w.ne[0], r_split, (int) w.ne[1],
                                    (const float *) inb.contents, (float *) outb.contents});
                return;
            }
            proj(enc, w, inb, 0, T, outb, 0);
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
                cpu_jobs.clear();
                cb1  = [rt.queue commandBuffer];
                enc1 = new_enc(cb1);
            }
            bool xn_precomputed = false;

            for (int il = il0; il < il1; ++il) {
            if (skip_layer[il]) continue;
            const auto & l = L[il];
            if (dump && !fast_1cb) {
                dump("L" + std::to_string(il) + ".in", (const float *) b_res_hc.contents, (size_t) T * hc_dim);
            }
            id<MTLCommandBuffer> cb = fast_1cb ? cb1 : [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = fast_1cb ? enc1 : new_enc(cb);

            // EXP-05c: Tap hc_stream_mean(res_hc) for DFlash2 before target layer il runs!
            if (dflash.active && il < 64 && dflash.layer_to_tap[il] >= 0) {
                struct { int32_t n_embd, hc, T, n_taps, tap_idx; } ta = {
                    hp.n_embd, hp.hc, T, (int32_t) dflash.target_layers.size(), dflash.layer_to_tap[il]
                };
                [enc setComputePipelineState:rt.pipe("q4_hc_stream_mean_tap")];
                [enc setBytes:&ta length:sizeof(ta) atIndex:0];
                [enc setBuffer:b_res_hc      offset:0 atIndex:1];
                [enc setBuffer:dflash.b_taps offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Optional Layer-2 Engram / PLE fold
            if (!opt_skip_ple && l.is_ple && ple_embd.ok()) {
                if (ple_sig > 0 && ev_ple) {
                    if (fast_1cb) {
                        [enc1 endEncoding];
                        [cb1 encodeWaitForEvent:ev_ple value:ple_sig];
                        enc1 = new_enc(cb1);
                        enc = enc1;
                    } else {
                        [enc endEncoding];
                        [cb encodeWaitForEvent:ev_ple value:ple_sig];
                        enc = new_enc(cb);
                    }
                    ple_sig = 0; // already ready for any chunk retries
                }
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
            run_hc_mix(enc, l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, l.hc_attn_inject, l.hc_attn_down_inject, xn_precomputed);
            xn_precomputed = false;
            if (l.is_recr) {
                const int conv_ch = 2 * hp.ssm_n_group * hp.ssm_d_state + hp.ssm_dt_rank * hp.ssm_d_state;
                if (l.wqkv_z.ok()) {
                    proj_dense_het(cb, enc, l.wqkv_z, b_cur, b_qkv);
                } else {
                    proj_dense_het(cb, enc, l.wqkv, b_cur, b_qkv);
                    proj(enc, l.wqkv_gate, b_cur, 0, T, b_z, 0);
                }
                if (l.ssm_beta_alpha_cat.ok()) {
                    proj(enc, l.ssm_beta_alpha_cat, b_cur, 0, T, b_beta, 0);
                } else {
                    proj(enc, l.ssm_beta, b_cur, 0, T, b_beta, 0);
                    proj(enc, l.ssm_alpha, b_cur, 0, T, b_alpha, 0);
                }
                bar(enc);
                if (opt_gdn || opt_gdn_fp16) {
                    // Strided zero-split GDN path: skips BOTH smol_split_2d dispatches & barriers!
                    const int qkv_stride = l.wqkv_z.ok() ? (conv_ch + hp.ssm_d_inner) : conv_ch;
                    struct { int32_t C, K, T, in_stride; } ca = {conv_ch, hp.ssm_d_conv, T, qkv_stride};
                    [enc setComputePipelineState:pso_gdn_conv_s];
                    [enc setBytes:&ca length:sizeof(ca) atIndex:0];
                    [enc setBuffer:b_qkv offset:0 atIndex:1];
                    [enc setBuffer:res offset:l.ssm_conv1d.buf_off atIndex:2];
                    [enc setBuffer:gdn_conv_st[il] offset:0 atIndex:3];
                    [enc setBuffer:b_conv offset:0 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(conv_ch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);

                    const int ba_stride = l.ssm_beta_alpha_cat.ok() ? (2 * hp.ssm_dt_rank) : hp.ssm_dt_rank;
                    const int a_off     = l.ssm_beta_alpha_cat.ok() ? hp.ssm_dt_rank : 0;
                    id<MTLBuffer> alpha_buf = l.ssm_beta_alpha_cat.ok() ? b_beta : b_alpha;
                    const bool use_fused_gdn = (T == 1 && opt_gdn_fp16 && opt_fuse_gdn > 0);
                    if (use_fused_gdn) {
                        struct { int32_t nk, nv, D, conv_ch, a_off, z_off; float eps; } gfa = {
                            hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, conv_ch, a_off,
                            l.wqkv_z.ok() ? conv_ch : 0, hp.rms_eps
                        };
                        const bool use_256 = (opt_fuse_gdn >= 2);
                        [enc setComputePipelineState:(use_256 ? pso_gdn_f256 : pso_gdn_f128)];
                        [enc setBytes:&gfa length:sizeof(gfa) atIndex:0];
                        [enc setBuffer:b_conv offset:0 atIndex:1];
                        [enc setBuffer:b_beta offset:0 atIndex:2];
                        [enc setBuffer:alpha_buf offset:0 atIndex:3];
                        [enc setBuffer:res offset:l.ssm_dt.buf_off atIndex:4];
                        [enc setBuffer:res offset:l.ssm_a.buf_off atIndex:5];
                        [enc setBuffer:gdn_ssm_st[il] offset:0 atIndex:6];
                        [enc setBuffer:res offset:l.ssm_norm.buf_off atIndex:7];
                        [enc setBuffer:(l.wqkv_z.ok() ? b_qkv : b_z) offset:0 atIndex:8];
                        [enc setBuffer:b_attn_out offset:0 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(use_256 ? hp.ssm_d_state * 2 : hp.ssm_d_state, 1, 1)];
                        st.n_disp++;
                        bar(enc);
                    } else {
                        if (opt_gdn_fp16) {
                            struct { int32_t nk, nv, D, conv_ch, T, ba_stride, a_off; float eps; } ga = {
                                hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, conv_ch, T, ba_stride, a_off, hp.rms_eps
                            };
                            const bool use_256 = (T >= 8);
                            [enc setComputePipelineState:rt.pipe(use_256 ? "q4_gdn_recurrence_fp16_256" : "q4_gdn_recurrence_fp16")];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                            [enc setBuffer:b_conv offset:0 atIndex:1];
                            [enc setBuffer:b_beta offset:0 atIndex:2];
                            [enc setBuffer:alpha_buf offset:0 atIndex:3]; [enc setBuffer:res offset:l.ssm_dt.buf_off atIndex:4];
                            [enc setBuffer:res offset:l.ssm_a.buf_off atIndex:5]; [enc setBuffer:gdn_ssm_st[il] offset:0 atIndex:6];
                            [enc setBuffer:b_attn_out offset:0 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(use_256 ? hp.ssm_d_state * 2 : hp.ssm_d_state, 1, 1)];
                        } else if (T == 1) {
                            struct { int32_t nk, nv, D, conv_ch, T, ba_stride, a_off; float eps; } ga = {
                                hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, conv_ch, 1, ba_stride, a_off, hp.rms_eps
                            };
                            [enc setComputePipelineState:rt.pipe("q4_gdn_recurrence_f32_1pass")];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                            [enc setBuffer:b_conv offset:0 atIndex:1];
                            [enc setBuffer:b_beta offset:0 atIndex:2];
                            [enc setBuffer:alpha_buf offset:0 atIndex:3]; [enc setBuffer:res offset:l.ssm_dt.buf_off atIndex:4];
                            [enc setBuffer:res offset:l.ssm_a.buf_off atIndex:5]; [enc setBuffer:gdn_ssm_st[il] offset:0 atIndex:6];
                            [enc setBuffer:b_attn_out offset:0 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state * 2, 1, 1)];
                        } else {
                            // T > 1 FP32 state: split beta/alpha if packed so standard prefill half-reg kernel works
                            if (l.ssm_beta_alpha_cat.ok()) {
                                struct { int32_t n0, n1, T; float s0, s1; } spa = {hp.ssm_dt_rank, hp.ssm_dt_rank, T, 1.0f, 1.0f};
                                [enc setComputePipelineState:rt.pipe("smol_split_2d")];
                                [enc setBytes:&spa length:sizeof(spa) atIndex:0];
                                [enc setBuffer:b_beta  offset:0 atIndex:1];
                                [enc setBuffer:b_q_gate offset:0 atIndex:2];
                                [enc setBuffer:b_alpha offset:0 atIndex:3];
                                [enc dispatchThreads:MTLSizeMake(2 * hp.ssm_dt_rank, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                bar(enc);
                            }
                            struct { int32_t nk, nv, D, conv_ch, T; float eps; } ga = {
                                hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, conv_ch, T, hp.rms_eps
                            };
                            [enc setComputePipelineState:rt.pipe("q4_gdn_recurrence")];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                            [enc setBuffer:b_conv offset:0 atIndex:1];
                            [enc setBuffer:(l.ssm_beta_alpha_cat.ok() ? b_q_gate : b_beta) offset:0 atIndex:2];
                            [enc setBuffer:b_alpha offset:0 atIndex:3]; [enc setBuffer:res offset:l.ssm_dt.buf_off atIndex:4];
                            [enc setBuffer:res offset:l.ssm_a.buf_off atIndex:5]; [enc setBuffer:gdn_ssm_st[il] offset:0 atIndex:6];
                            [enc setBuffer:b_attn_out offset:0 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                        }
                        bar(enc);
                        if (l.wqkv_z.ok()) {
                            struct { int32_t D, nrows, nv, z_stride, z_off; float eps; } nga = {
                                hp.ssm_d_state, T * hp.ssm_dt_rank, hp.ssm_dt_rank, conv_ch + hp.ssm_d_inner, conv_ch, hp.rms_eps
                            };
                            [enc setComputePipelineState:rt.pipe("q4_gdn_norm_gate_strided")];
                            [enc setBytes:&nga length:sizeof(nga) atIndex:0];
                            [enc setBuffer:b_attn_out offset:0 atIndex:1]; [enc setBuffer:res offset:l.ssm_norm.buf_off atIndex:2];
                            [enc setBuffer:b_qkv offset:0 atIndex:3]; [enc setBuffer:b_attn_out offset:0 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(T * hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                        } else {
                            struct { int32_t D, nrows; float eps; } nga = {hp.ssm_d_state, T * hp.ssm_dt_rank, hp.rms_eps};
                            [enc setComputePipelineState:rt.pipe("q4_gdn_norm_gate")];
                            [enc setBytes:&nga length:sizeof(nga) atIndex:0];
                            [enc setBuffer:b_attn_out offset:0 atIndex:1]; [enc setBuffer:res offset:l.ssm_norm.buf_off atIndex:2];
                            [enc setBuffer:b_z offset:0 atIndex:3]; [enc setBuffer:b_attn_out offset:0 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(T * hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                        }
                        bar(enc);
                    }
                } else {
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
                }
                proj_dense_het(cb, enc, l.ssm_out, b_attn_out, b_cur);
                bar(enc);
            } else {
                proj_dense_het(cb, enc, l.wq, b_cur, b_q);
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
                const bool use_gqa8 = opt_gqa8_pf && T >= 16 && hp.n_head == hp.n_head_kv * 8 && hp.head_dim == 256;
                [enc setComputePipelineState:rt.pipe(use_gqa8 ? "q4_qsa_attn_q8_gqa8" : "q4_qsa_attn_q8")];
                [enc setBytes:&aa length:sizeof(aa) atIndex:0];
                [enc setBuffer:b_attn_out offset:0 atIndex:1];
                [enc setBuffer:kc[il] offset:0 atIndex:2]; [enc setBuffer:vc[il] offset:0 atIndex:3];
                [enc setBuffer:ks[il] offset:0 atIndex:4]; [enc setBuffer:vs[il] offset:0 atIndex:5];
                [enc setBuffer:b_q_gate offset:0 atIndex:6]; [enc setBuffer:b_q offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(use_gqa8 ? hp.n_head_kv : hp.n_head, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                bar(enc);
                proj_dense_het(cb, enc, l.wo, b_q, b_cur);
                bar(enc);
            }
            const bool fuse_attn_comb = (fast_1cb && T == 1 && (opt_fuse_comb & 1) && hp.n_embd <= 2048);
            if (fuse_attn_comb) {
                struct { int32_t n_embd, hc; float eps; } cna = {hp.n_embd, hp.hc, hp.rms_eps};
                [enc setComputePipelineState:pso_hc_comb_norm];
                [enc setBytes:&cna length:sizeof(cna) atIndex:0];
                [enc setBuffer:b_res_hc offset:0 atIndex:1];
                [enc setBuffer:b_cur    offset:0 atIndex:2];
                [enc setBuffer:b_inj    offset:0 atIndex:3];
                [enc setBuffer:res      offset:l.hc_ffn_norm.buf_off atIndex:4];
                [enc setBuffer:b_xn     offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(hp.hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                st.n_disp++;
                bar(enc);
                run_hc_mix(enc, l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, l.hc_ffn_inject, l.hc_ffn_down_inject, true);
            } else {
                run_hc_combine(enc, b_cur);
                // MoE + Shared Expert block
                run_hc_mix(enc, l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, l.hc_ffn_inject, l.hc_ffn_down_inject, false);
            }
            const bool do_routed_moe = l.ffn_gate_inp.ok() && !skip_moe_layer[il];
            if (do_routed_moe) proj(enc, l.ffn_gate_inp, b_cur, 0, T, b_router, 0);
            if (l.has_shexp) {
                proj(enc, l.ffn_gate_shexp, b_cur, 0, T, b_shexp_g, 0);
                proj(enc, l.ffn_up_shexp,   b_cur, 0, T, b_shexp_u, 0);
                proj(enc, l.ffn_gate_inp_shexp, b_cur, 0, T, b_shexp_s, 0);
            }

            if (!do_routed_moe) {
                // Pruned routed MoE layer: run shared expert only + fold into HC residual!
                if (l.has_shexp) {
                    bar(enc);
                    struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.n_ff_shexp, 0, 0, 0};
                    [enc setComputePipelineState:rt.pipe("smol_silu_mul")];
                    [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                    [enc setBuffer:b_shexp_g offset:0 atIndex:1];
                    [enc setBuffer:b_shexp_u offset:0 atIndex:2];
                    [enc setBuffer:b_shexp_h offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);
                    proj(enc, l.ffn_down_shexp, b_shexp_h, 0, T, b_shexp_o, 0);
                    bar(enc);
                    struct { int32_t n_embd, topk, T, has_shexp; } mra = {hp.n_embd, 0, T, 1};
                    [enc setComputePipelineState:rt.pipe("smol_moe_reduce")];
                    [enc setBytes:&mra length:sizeof(mra) atIndex:0];
                    [enc setBuffer:b_y offset:0 atIndex:1];
                    [enc setBuffer:b_wts offset:0 atIndex:2];
                    [enc setBuffer:b_rows offset:0 atIndex:3];
                    [enc setBuffer:b_shexp_o offset:0 atIndex:4];
                    [enc setBuffer:b_shexp_s offset:0 atIndex:5];
                    [enc setBuffer:b_moe offset:0 atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);
                    run_hc_combine(enc, b_moe);
                }
                if (!fast_1cb) {
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; st.n_cb++;
                }
                continue;
            }

            if (fast_1cb && do_routed_moe) {
                // 1-CB/token GPU-side routing + indirect MoE (+ optional 4-P-core ARM64 SDOT heterogeneous MoE split!)
                bar(enc);
                const size_t sl_off = (size_t) il * hp.n_expert_used * sizeof(int32_t);
                const size_t wt_off = (size_t) il * hp.n_expert_used * sizeof(float);
                struct { int32_t ne, topk, il, mh, etop; float dom_r, prior, wsc, top_p; int32_t min_k, eff_topk; } ra = {
                    hp.n_expert, hp.n_expert_used, il, min_hits,
                    spec_1cb ? exact_top : 0, spec_1cb ? dom_ratio : 0.0f,
                    cache_prior, hp.exp_w_scale,
                    opt_top_p, opt_min_k, layer_topk[il]
                };
                [enc setComputePipelineState:pso_route];
                [enc setBytes:&ra length:sizeof(ra) atIndex:0];
                [enc setBuffer:b_router        offset:0 atIndex:1];
                [enc setBuffer:ecache.slot_map offset:(size_t) il * hp.n_expert * sizeof(int32_t) atIndex:2];
                [enc setBuffer:b_sel_slots     offset:sl_off atIndex:3];
                [enc setBuffer:b_sel_wts       offset:wt_off atIndex:4];
                [enc setBuffer:b_miss_log      offset:0 atIndex:5];
                [enc setBuffer:b_hit_log       offset:0 atIndex:6];
                [enc setBuffer:b_dom_miss_log  offset:0 atIndex:7];
                [enc setBuffer:b_dom_miss_cnt  offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (l.has_shexp) {
                    struct { int32_t n; float f0, f1; int32_t i0; } sa = {hp.n_ff_shexp, 0, 0, 0};
                    [enc setComputePipelineState:pso_silu_mul];
                    [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                    [enc setBuffer:b_shexp_g offset:0 atIndex:1];
                    [enc setBuffer:b_shexp_u offset:0 atIndex:2];
                    [enc setBuffer:b_shexp_h offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                const auto & gr = ecache.groups[ecache.layers[il].group];
                const int do_cpu_k = (cpu_moe_k > 0 && ev_cpu_go && !opt_fused_moe &&
                                      gr.gu_type == GGML_TYPE_IQ1_M && gr.up_type == GGML_TYPE_IQ1_M && gr.dn_type == GGML_TYPE_IQ1_M)
                                     ? std::min(cpu_moe_k, hp.n_expert_used - 1) : 0;
                const int gpu_k = hp.n_expert_used - do_cpu_k;
                uint64_t moe_seq = 0;
                if (do_cpu_k > 0) {
                    moe_seq = ++ev_cpu_seq;
                    [enc1 endEncoding];
                    [cb1 encodeSignalEvent:ev_cpu_go value:moe_seq];
                    enc1 = new_enc(cb1);
                    enc = enc1;
                    cpu_jobs.push_back({0, moe_seq, il, gpu_k, hp.n_expert_used, nullptr, 0, 0, 0, 0, nullptr, nullptr});
                } else {
                    bar(enc);
                }
                const bool use_gu_v2    = (opt_iq1m_v2 & 1) && gr.gu_type == GGML_TYPE_IQ1_M && gr.up_type == GGML_TYPE_IQ1_M;
                const bool use_dn_v2    = (opt_iq1m_v2 & 2) && gr.dn_type == GGML_TYPE_IQ1_M && hp.n_ff_exp == 512;
                const bool use_fused_gu = !use_gu_v2 && opt_fused_moe && gr.gu_type == GGML_TYPE_IQ1_M && gr.up_type == GGML_TYPE_IQ1_M;
                const bool use_fused_dn = opt_fused_moe && (gr.dn_type == GGML_TYPE_IQ1_M || gr.dn_type == GGML_TYPE_IQ2_S);
                if (use_gu_v2) {
                    struct { int32_t ne00, ne01; uint64_t nb01, gu_bytes, up_bytes; } fga = {
                        hp.n_embd, hp.n_ff_exp, ggml_row_size(gr.gu_type, hp.n_embd),
                        (uint64_t) gr.gu_bytes, (uint64_t) gr.up_bytes
                    };
                    [enc setComputePipelineState:pso_gu_v2];
                    [enc setBytes:&fga length:sizeof(fga) atIndex:0];
                    [enc setBuffer:gr.gu_bank   offset:0 atIndex:1];
                    [enc setBuffer:gr.up_bank   offset:0 atIndex:2];
                    [enc setBuffer:b_cur        offset:0 atIndex:3];
                    [enc setBuffer:b_gu         offset:0 atIndex:4];
                    [enc setBuffer:b_up         offset:0 atIndex:5];
                    [enc setBuffer:b_sel_slots  offset:sl_off atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((hp.n_ff_exp + 7) / 8, 2, gpu_k)
                        threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                    st.n_disp++;
                    if (l.has_shexp) proj(enc, l.ffn_down_shexp, b_shexp_h, 0, 1, b_shexp_o, 0);
                    bar(enc);
                    {
                        struct { int32_t n; float f0, f1; int32_t i0; } sa = {gpu_k * hp.n_ff_exp, 0, 0, 0};
                        [enc setComputePipelineState:pso_silu_mul];
                        [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                        [enc setBuffer:b_gu offset:0 atIndex:1];
                        [enc setBuffer:b_up offset:0 atIndex:2];
                        [enc setBuffer:b_h  offset:0 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    bar(enc);
                } else if (use_fused_gu) {
                    struct { int32_t ne00, ne01; uint64_t nb01, gu_bytes, up_bytes; } fga = {
                        hp.n_embd, hp.n_ff_exp, ggml_row_size(gr.gu_type, hp.n_embd),
                        (uint64_t) gr.gu_bytes, (uint64_t) gr.up_bytes
                    };
                    [enc setComputePipelineState:rt.pipe("q4_moe_gu_silu_ind_iq1_m")];
                    [enc setBytes:&fga length:sizeof(fga) atIndex:0];
                    [enc setBuffer:gr.gu_bank   offset:0 atIndex:1];
                    [enc setBuffer:gr.up_bank   offset:0 atIndex:2];
                    [enc setBuffer:b_cur        offset:0 atIndex:3];
                    [enc setBuffer:b_h          offset:0 atIndex:4];
                    [enc setBuffer:b_sel_slots  offset:sl_off atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((hp.n_ff_exp + 7) / 8, 1, gpu_k)
                        threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                    st.n_disp++;
                    if (l.has_shexp) proj(enc, l.ffn_down_shexp, b_shexp_h, 0, 1, b_shexp_o, 0);
                    bar(enc);
                } else {
                    proj_ind(enc, gr.gu_type, hp.n_embd, hp.n_ff_exp, gr.gu_bank, gr.gu_bytes, b_cur, 0, b_gu, false, sl_off, gpu_k);
                    proj_ind(enc, gr.up_type, hp.n_embd, hp.n_ff_exp, gr.up_bank, gr.up_bytes, b_cur, 0, b_up, false, sl_off, gpu_k);
                    if (l.has_shexp) proj(enc, l.ffn_down_shexp, b_shexp_h, 0, 1, b_shexp_o, 0);
                    bar(enc);
                    {
                        struct { int32_t n; float f0, f1; int32_t i0; } sa = {gpu_k * hp.n_ff_exp, 0, 0, 0};
                        [enc setComputePipelineState:pso_silu_mul];
                        [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                        [enc setBuffer:b_gu offset:0 atIndex:1];
                        [enc setBuffer:b_up offset:0 atIndex:2];
                        [enc setBuffer:b_h  offset:0 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    bar(enc);
                }
                if (use_fused_dn) {
                    struct { int32_t ne00, ne01, topk, hc, has_shexp; uint64_t nb01, dn_bytes; } fda = {
                        hp.n_ff_exp, hp.n_embd, hp.n_expert_used, hp.hc, l.has_shexp ? 1 : 0,
                        ggml_row_size(gr.dn_type, hp.n_ff_exp), (uint64_t) gr.dn_bytes
                    };
                    const char * dn_k = (gr.dn_type == GGML_TYPE_IQ1_M) ? "q4_moe_dn_reduce_ind_iq1_m" : "q4_moe_dn_reduce_ind_iq2_s";
                    [enc setComputePipelineState:rt.pipe(dn_k)];
                    [enc setBytes:&fda length:sizeof(fda) atIndex:0];
                    [enc setBuffer:gr.dn_bank  offset:0 atIndex:1];
                    [enc setBuffer:b_h         offset:0 atIndex:2];
                    [enc setBuffer:b_sel_slots offset:sl_off atIndex:3];
                    [enc setBuffer:b_sel_wts   offset:wt_off atIndex:4];
                    [enc setBuffer:b_shexp_o   offset:0 atIndex:5];
                    [enc setBuffer:b_shexp_s   offset:0 atIndex:6];
                    [enc setBuffer:b_inj       offset:0 atIndex:7];
                    [enc setBuffer:b_res_hc    offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((hp.n_embd + 31) / 32, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    st.n_disp++;
                    bar(enc);
                } else {
                    if (use_dn_v2) {
                        struct { int32_t ne00, ne01; uint64_t nb01, exp_bytes, src1_stride; } dna = {
                            hp.n_ff_exp, hp.n_embd, ggml_row_size(gr.dn_type, hp.n_ff_exp),
                            (uint64_t) gr.dn_bytes, (uint64_t) hp.n_ff_exp * sizeof(float)
                        };
                        [enc setComputePipelineState:pso_dn_v2];
                        [enc setBytes:&dna length:sizeof(dna) atIndex:0];
                        [enc setBuffer:gr.dn_bank  offset:0 atIndex:1];
                        [enc setBuffer:b_h         offset:0 atIndex:2];
                        [enc setBuffer:b_y         offset:0 atIndex:3];
                        [enc setBuffer:b_sel_slots offset:sl_off atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((hp.n_embd + 15) / 16, 1, gpu_k)
                            threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                        st.n_disp++;
                    } else {
                        proj_ind(enc, gr.dn_type, hp.n_ff_exp, hp.n_embd, gr.dn_bank, gr.dn_bytes,
                                 b_h, (size_t) hp.n_ff_exp * sizeof(float), b_y, opt_split_dn, sl_off, gpu_k);
                    }
                    if (do_cpu_k > 0) {
                        [enc1 endEncoding];
                        [cb1 encodeWaitForEvent:ev_cpu_done value:moe_seq];
                        enc1 = new_enc(cb1);
                        enc = enc1;
                    } else {
                        bar(enc);
                    }
                    // Determine if next consumer of b_res_hc is a direct RMSNorm (next layer attn or hc_head_norm!)
                    const TensorInfo * next_wn = nullptr;
                    if ((opt_fuse_comb & 2) && hp.n_embd <= 2048 && !dflash.active) {
                        if (il + 1 < il1) {
                            const bool next_has_ple = (!opt_skip_ple && L[il + 1].is_ple && ple_embd.ok());
                            if (!next_has_ple && !skip_layer[il + 1]) next_wn = &L[il + 1].hc_attn_norm;
                        } else if (is_last_chunk && want_logits) {
                            next_wn = &hc_head_norm;
                        }
                    }
                    if (next_wn) {
                        struct { int32_t n_embd, topk, hc, has_shexp; float eps; } mcna = {
                            hp.n_embd, hp.n_expert_used, hp.hc, l.has_shexp ? 1 : 0, hp.rms_eps
                        };
                        [enc setComputePipelineState:pso_moe_red_comb_norm];
                        [enc setBytes:&mcna length:sizeof(mcna) atIndex:0];
                        [enc setBuffer:b_y         offset:0 atIndex:1];
                        [enc setBuffer:b_sel_slots offset:sl_off atIndex:2];
                        [enc setBuffer:b_sel_wts   offset:wt_off atIndex:3];
                        [enc setBuffer:b_shexp_o   offset:0 atIndex:4];
                        [enc setBuffer:b_shexp_s   offset:0 atIndex:5];
                        [enc setBuffer:b_inj       offset:0 atIndex:6];
                        [enc setBuffer:b_res_hc    offset:0 atIndex:7];
                        [enc setBuffer:res         offset:next_wn->buf_off atIndex:8];
                        [enc setBuffer:b_xn        offset:0 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(hp.hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        st.n_disp++;
                        bar(enc);
                        xn_precomputed = true;
                    } else if (opt_fused_red) {
                        struct { int32_t n_embd, topk, hc, has_shexp; } rha = {hp.n_embd, hp.n_expert_used, hp.hc, l.has_shexp ? 1 : 0};
                        [enc setComputePipelineState:pso_moe_red_hc];
                        [enc setBytes:&rha length:sizeof(rha) atIndex:0];
                        [enc setBuffer:b_y         offset:0 atIndex:1];
                        [enc setBuffer:b_sel_slots offset:sl_off atIndex:2];
                        [enc setBuffer:b_sel_wts   offset:wt_off atIndex:3];
                        [enc setBuffer:b_shexp_o   offset:0 atIndex:4];
                        [enc setBuffer:b_shexp_s   offset:0 atIndex:5];
                        [enc setBuffer:b_inj       offset:0 atIndex:6];
                        [enc setBuffer:b_res_hc    offset:0 atIndex:7];
                        [enc dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        bar(enc);
                    } else {
                        struct { int32_t n_embd, topk, has_shexp; } ria = {hp.n_embd, hp.n_expert_used, l.has_shexp ? 1 : 0};
                        [enc setComputePipelineState:pso_moe_red];
                        [enc setBytes:&ria length:sizeof(ria) atIndex:0];
                        [enc setBuffer:b_y         offset:0 atIndex:1];
                        [enc setBuffer:b_sel_slots offset:sl_off atIndex:2];
                        [enc setBuffer:b_sel_wts   offset:wt_off atIndex:3];
                        [enc setBuffer:b_shexp_o   offset:0 atIndex:4];
                        [enc setBuffer:b_shexp_s   offset:0 atIndex:5];
                        [enc setBuffer:b_moe       offset:0 atIndex:6];
                        [enc dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        bar(enc);
                        run_hc_combine(enc, b_moe);
                    }
                }
                continue;
            }

            const double t_c1 = prof ? now_s() : 0.0;
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            st.n_cb++;
            if (prof) pf_cb1 += now_s() - t_c1;
            if (dump) {
                dump("L" + std::to_string(il) + ".mid", (const float *) b_res_hc.contents, (size_t) T * hc_dim);
                if (l.ffn_gate_inp.ok()) {
                    dump("L" + std::to_string(il) + ".router", (const float *) b_router.contents, (size_t) T * hp.n_expert);
                }
            }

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
                const bool prune_tail = (T >= 16 && (pf_exact_top < hp.n_expert_used || pf_cap != 0));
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
                    // Parallelize per-token top-8 sorting across 4 P-cores when T >= 32!
                    int *   tok_ord_p = tok_ord.data();
                    float * tok_p_p   = tok_p.data();
                    const int n_exp_loc = hp.n_expert;
                    const int topk_loc  = hp.n_expert_used;
                    const float prior_loc = pf_cache_prior;
                    auto sort_range = [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            const float * lg = r_all + (size_t) t * n_exp_loc;
                            int ord[256];
                            std::iota(ord, ord + n_exp_loc, 0);
                            if (prior_loc > 0.0f) {
                                std::partial_sort(ord, ord + topk_loc, ord + n_exp_loc,
                                                  [&](int a, int b) {
                                                      return (lg[a] + (smp[a] >= 0 ? prior_loc : 0.0f)) >
                                                             (lg[b] + (smp[b] >= 0 ? prior_loc : 0.0f));
                                                  });
                            } else {
                                std::partial_sort(ord, ord + topk_loc, ord + n_exp_loc,
                                                  [&](int a, int b) { return lg[a] > lg[b]; });
                            }
                            const float mx = lg[ord[0]];
                            for (int k = 0; k < topk_loc; ++k) {
                                tok_ord_p[(size_t) t * topk_loc + k] = ord[k];
                                tok_p_p[(size_t) t * topk_loc + k]   = expf(lg[ord[k]] - mx);
                            }
                        }
                    };
                    if (opt_par_pf && T >= 32) {
                        dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
                            const int t0 = (int) ((c * (size_t) T) / 4);
                            const int t1 = (int) (((c + 1) * (size_t) T) / 4);
                            sort_range(t0, t1);
                        });
                    } else {
                        sort_range(0, T);
                    }
                    for (int t = 0; t < T; ++t) {
                        float tsum = 0.0f;
                        int n_tok_cached = 0;
                        for (int k = 0; k < hp.n_expert_used; ++k) {
                            const int ex = tok_ord[(size_t) t * hp.n_expert_used + k];
                            tsum += tok_p[(size_t) t * hp.n_expert_used + k];
                            if (smp[ex] >= 0) n_tok_cached++;
                        }
                        const float inv_t = 1.0f / (tsum + 1e-20f);
                        for (int k = 0; k < hp.n_expert_used; ++k) {
                            const int ex = tok_ord[(size_t) t * hp.n_expert_used + k];
                            const float pk = tok_p[(size_t) t * hp.n_expert_used + k];
                            cnt[ex]++;
                            mass[ex] += pk * inv_t;
                            if (pf_cap < 0) {
                                // Cached-only prefill: keep only cached experts (fallback to top-1 if token has 0 cached!)
                                if (k == 0 && n_tok_cached == 0) keep[ex] = 1;
                            } else if (pf_cap > 0) {
                                if (k == 0 && (pf_top1_always || n_tok_cached == 0)) keep[ex] = 1;
                            } else {
                                if (k < pf_exact_top || pk >= pf_dom_ratio) keep[ex] = 1;
                            }
                        }
                    }
                    if (pf_cap > 0) {
                        // Scale cap smoothly with prompt batch size T so short prompts don't over-fetch tail misses
                        const int eff_cap = std::min(pf_cap, std::max(4, T / 4));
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
                    } else if (pf_cap == 0) {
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
                // Parallelized across 4 P-cores when T >= 32 (cuts 1.28 GB gather from ~200 ms -> ~25 ms!)
                const float * cur_f = (const float *) b_cur.contents;
                float * xg_f = (float *) b_xg.contents;
                if (opt_par_pf && T >= 32 && uniq.size() >= 8) {
                    const int * uniq_p = uniq.data();
                    const int * start_p = start.data();
                    const auto * by_p = by.data();
                    const size_t n_u = uniq.size();
                    const int embd_loc = hp.n_embd;
                    const int topk_loc = hp.n_expert_used;
                    dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
                        const size_t u0 = (c * n_u) / 4;
                        const size_t u1 = ((c + 1) * n_u) / 4;
                        for (size_t ui = u0; ui < u1; ++ui) {
                            const int x = uniq_p[ui];
                            int r_cur = start_p[x];
                            for (int idx : by_p[x]) {
                                const int t = idx / topk_loc;
                                memcpy(xg_f + (size_t) r_cur * embd_loc,
                                       cur_f + (size_t) t * embd_loc,
                                       (size_t) embd_loc * sizeof(float));
                                ++r_cur;
                            }
                        }
                    });
                } else {
                    for (int x : uniq) {
                        int r_cur = start[x];
                        for (int idx : by[x]) {
                            const int t = idx / hp.n_expert_used;
                            memcpy(xg_f + (size_t) r_cur * hp.n_embd, cur_f + (size_t) t * hp.n_embd, (size_t) hp.n_embd * sizeof(float));
                            ++r_cur;
                        }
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
                int n_miss_u = 0;
                {
                    const int32_t * smp_chk = ecache.slot_map_ptr() + (size_t) il * hp.n_expert;
                    for (int x : uniq) if (smp_chk[x] < 0) n_miss_u++;
                }
                // Only split into 2 GPU waves when there are heavy cold-cache SSD misses (>=24/layer);
                // for small miss counts (<=23), a single GPU CB + 4-thread AMX offload is dramatically faster!
                const bool use_2wave = (T >= 16 && gr.split_gu && uniq.size() >= 16 && n_miss_u >= 24 && pf_io_mode != 1);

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
                        if ((int) by[uniq[idx]].size() < amx_min_ne) break;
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
                    // Encode wait-for-AMX + moe_reduce + hc_combine in the SAME cb2 (eliminates 40 CB splits/prefill!)
                    // and reuse pre-allocated 2-thread AMX buffers (eliminates 960 MB malloc/page-fault churn!).
                    const uint64_t amx_sig = ++ev_amx_seq;
                    [enc2 endEncoding];
                    [cb2 encodeWaitForEvent:ev_amx value:amx_sig];
                    enc2 = new_enc(cb2);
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
                    [enc2 endEncoding];
                    [cb2 commit];
                    st.n_cb++;

                    const double t_a0 = prof ? now_s() : 0.0;
                    if (io_ev > 0 && rt.ev_io) {
                        while (rt.ev_io.signaledValue < io_ev) std::this_thread::yield();
                    }
                    const double t_a1 = prof ? now_s() : 0.0;
                    if (prof) pf_io += t_a1 - t_a0;
                    const auto gu_to_f = ggml_get_type_traits(gr.gu_type)->to_float;
                    const auto up_to_f = ggml_get_type_traits(gr.up_type)->to_float;
                    const auto dn_to_f = ggml_get_type_traits(gr.dn_type)->to_float;
                    float * y_base = (float *) b_y.contents;
                    const int n_amx_thr = std::min(amx_threads, std::max(1, (int) amx_list.size() / 2));
                    dispatch_apply((size_t) n_amx_thr,
                                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                                   ^(size_t tid) {
                        auto & tw1 = amx_tw1[tid];
                        auto & tw2 = amx_tw2[tid];
                        auto & twd = amx_twd[tid];
                        auto & tg  = amx_tg[tid];
                        auto & tu  = amx_tu[tid];
                        auto & th  = amx_th[tid];
                        for (size_t idx = tid; idx < amx_list.size(); idx += (size_t) n_amx_thr) {
                            const size_t i = amx_list[idx];
                            const int x = uniq[i], r0 = start[x], ne = (int) by[x].size();
                            const size_t sl = (size_t) slots[i];
                            gu_to_f((const uint8_t *) gr.gu_bank.contents + sl * gr.gu_bytes, tw1.data(), (int64_t) hp.n_ff_exp * hp.n_embd);
                            up_to_f((const uint8_t *) gr.up_bank.contents + sl * gr.up_bytes, tw2.data(), (int64_t) hp.n_ff_exp * hp.n_embd);
                            dn_to_f((const uint8_t *) gr.dn_bank.contents + sl * gr.dn_bytes, twd.data(), (int64_t) hp.n_embd   * hp.n_ff_exp);
                            const size_t nh_sz = (size_t) ne * hp.n_ff_exp;
                            if (tg.size() < nh_sz) { tg.resize(nh_sz); tu.resize(nh_sz); th.resize(nh_sz); }
                            const float * xe = xg_f + (size_t) r0 * hp.n_embd;
                            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ne, hp.n_ff_exp, hp.n_embd,
                                        1.0f, xe, hp.n_embd, tw1.data(), hp.n_embd, 0.0f, tg.data(), hp.n_ff_exp);
                            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ne, hp.n_ff_exp, hp.n_embd,
                                        1.0f, xe, hp.n_embd, tw2.data(), hp.n_embd, 0.0f, tu.data(), hp.n_ff_exp);
                            const int nh = ne * hp.n_ff_exp;
                            for (int k = 0; k < nh; ++k) {
                                const float gv = tg[k];
                                th[k] = (gv / (1.0f + expf(-gv))) * tu[k];
                            }
                            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ne, hp.n_embd, hp.n_ff_exp,
                                        1.0f, th.data(), hp.n_ff_exp, twd.data(), hp.n_ff_exp, 0.0f,
                                        y_base + (size_t) r0 * hp.n_embd, hp.n_embd);
                        }
                    });
                    ev_amx.signaledValue = amx_sig;
                    if (prof) pf_amx += now_s() - t_a1;
                    const double t_w0 = prof ? now_s() : 0.0;
                    [cb2 waitUntilCompleted];
                    if (prof) pf_cb2 += now_s() - t_w0;
                    if (dump) {
                        dump("L" + std::to_string(il) + ".out", (const float *) b_res_hc.contents, (size_t) T * hc_dim);
                    }
                    continue;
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
                if (dump) {
                    dump("L" + std::to_string(il) + ".out", (const float *) b_res_hc.contents, (size_t) T * hc_dim);
                }
            }
        }

        // 3. Finalize this chunk's CB (plus final HC head + LM head on the last chunk)
        if (fast_1cb) {
            const bool do_lm     = is_last_chunk && want_logits;
            const bool do_cpu_lm = do_lm && output.type == GGML_TYPE_Q3_K && ev_lm && cpu_lm_frac > 0.0f;
            int r_split = hp.n_vocab;
            uint64_t lm_ev = 0;
            if (do_lm) {
                run_hc_mix(enc1, hc_head_norm, hc_head_down, hc_head_up, TensorInfo{}, TensorInfo{}, xn_precomputed);
                xn_precomputed = false;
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
            if (!cpu_jobs.empty() || do_cpu_lm) {
                cpu_pool.begin_active();
                const int32_t * all_slots = (const int32_t *) b_sel_slots.contents;
                float * y_base = (float *) b_y.contents;
                const size_t iq1m_rb_e = ggml_row_size(GGML_TYPE_IQ1_M, hp.n_embd);
                const size_t iq1m_rb_f = ggml_row_size(GGML_TYPE_IQ1_M, hp.n_ff_exp);
                for (const auto & job : cpu_jobs) {
                    while (ev_cpu_go.signaledValue < job.seq) {
#if defined(__aarch64__)
                        __asm__ __volatile__("yield" ::: "memory");
#else
                        std::this_thread::yield();
#endif
                    }
                    if (job.kind == 0) {
                        const auto & gr = ecache.groups[ecache.layers[job.il].group];
                        const int32_t * lslots = all_slots + (size_t) job.il * job.topk;
                        bool any = false;
                        for (int k = job.gpu_k; k < job.topk; ++k) if (lslots[k] >= 0) { any = true; break; }
                        if (any) {
                            cpu_px_iq1m.pack((const float *) b_cur.contents, hp.n_embd);
                            for (int k = job.gpu_k; k < job.topk; ++k) {
                                const int sl = lslots[k];
                                if (sl < 0) continue;
                                qwen4_cpu::run_qwen4_iq1m_expert(
                                    cpu_pool,
                                    (const uint8_t *) gr.gu_bank.contents + (size_t) sl * gr.gu_bytes, iq1m_rb_e,
                                    (const uint8_t *) gr.up_bank.contents + (size_t) sl * gr.up_bytes, iq1m_rb_e,
                                    (const uint8_t *) gr.dn_bank.contents + (size_t) sl * gr.dn_bytes, iq1m_rb_f,
                                    hp.n_embd, hp.n_ff_exp,
                                    cpu_px_iq1m, cpu_ph_iq1m, cpu_h_tmp, y_base + (size_t) k * hp.n_embd);
                            }
                        }
                    } else if (job.kind == 1) {
                        qwen4_cpu::run_q4_0_slice(
                            cpu_pool, job.w_ptr, job.w_rb, job.n_in, job.r0, job.r1,
                            job.x_ptr, cpu_px_q40, job.y_ptr);
                    }
                    ev_cpu_done.signaledValue = job.seq;
                }
                if (do_cpu_lm) {
                    while (ev_lm.signaledValue < lm_ev) {
#if defined(__aarch64__)
                        __asm__ __volatile__("yield" ::: "memory");
#else
                        std::this_thread::yield();
#endif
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
                cpu_pool.end_active();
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

        if (dflash.active) {
            dflash.inject_now(rt, T, n_past);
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
        ver_valid = false;
        if (dflash.active) dflash.flush_pending(rt);
        const float * out = nullptr;
        for (int off = 0; off < n; off += UB) {
            const int chunk = std::min(UB, n - off);
            out = eval_ubatch(tokens + off, chunk, want_logits && (off + chunk == n));
        }
        return out;
    }

    bool init_draft(const std::string & path, std::string & err) override {
        return dflash.init(path, rt, io, gguf, tok_embd, UB, opt.verbose, err);
    }

    bool has_draft() const override { return dflash.active; }

    std::vector<int32_t> draft_tokens(int32_t anchor_tok, int max_draft, float p_min) override {
        if (!dflash.active || max_draft <= 0) return {};
        std::vector<float> aemb((size_t) hp.n_embd);
        if (opt_async_ple && !emb_cache_id.empty()) {
            const int slot = (int) ((uint32_t) anchor_tok & (EMB_CACHE_SZ - 1));
            if (emb_cache_id[slot] == anchor_tok) {
                ggml_fp16_to_fp32_row(emb_cache_val.data() + (size_t) slot * hp.n_embd, aemb.data(), hp.n_embd);
            } else {
                gguf.read_rows_f32(tok_embd, &anchor_tok, 1, aemb.data(), 1.0f, &st.bytes_read);
                ggml_fp32_to_fp16_row(aemb.data(), emb_cache_val.data() + (size_t) slot * hp.n_embd, hp.n_embd);
                emb_cache_id[slot] = anchor_tok;
            }
        } else {
            gguf.read_rows_f32(tok_embd, &anchor_tok, 1, aemb.data(), 1.0f, &st.bytes_read);
        }
        return dflash.draft(rt, res, output, b_logits, hp.n_vocab, hp.n_vocab_pad,
                            aemb.data(), anchor_tok, n_past, max_draft, p_min);
    }

    // 1-CB Batched Speculative Verification (T=2..8) with GPU-blit state snapshot & batched Q3_K LM head!
    const float * eval_verify(const int32_t * tokens, int T) override {
        if (T <= 0) return nullptr;
        if (T == 1) {
            ver_n_past0 = n_past;
            ver_T = 1;
            ver_valid = false;
            return eval_ubatch(tokens, 1, true);
        }
        if (T > MAX_VERIFY_T) {
            fprintf(stderr, "smol: qwen4 eval_verify T=%d > MAX_VERIFY_T=%d\n", T, MAX_VERIFY_T);
            abort();
        }
        // Check indirect MoE batch availability
        auto ind_mv_batch_name = [](ggml_type t, bool split) -> const char * {
            if (split) {
                switch (t) {
                    case GGML_TYPE_IQ1_M:   return "q4_moe_mv_ind_iq1_m_split_batch";
                    case GGML_TYPE_IQ2_S:   return "q4_moe_mv_ind_iq2_s_split_batch";
                    case GGML_TYPE_IQ3_S:   return "q4_moe_mv_ind_iq3_s_split_batch";
                    case GGML_TYPE_IQ3_XXS: return "q4_moe_mv_ind_iq3_xxs_split_batch";
                    default: return nullptr;
                }
            }
            switch (t) {
                case GGML_TYPE_IQ1_M:   return "q4_moe_mv_ind_iq1_m_batch";
                case GGML_TYPE_IQ2_S:   return "q4_moe_mv_ind_iq2_s_batch";
                case GGML_TYPE_IQ3_S:   return "q4_moe_mv_ind_iq3_s_batch";
                case GGML_TYPE_IQ3_XXS: return "q4_moe_mv_ind_iq3_xxs_batch";
                default: return nullptr;
            }
        };
        bool ok_batch = true;
        for (const auto & gr : ecache.groups) {
            if (!gr.split_gu || gr.slot_of.empty() ||
                !ind_mv_batch_name(gr.gu_type, false) || !ind_mv_batch_name(gr.up_type, false) ||
                !ind_mv_batch_name(gr.dn_type, false)) {
                ok_batch = false;
                break;
            }
        }
        if (!ok_batch) {
            // Safe fallback: step-by-step (unlikely on Qwen4 IQ1_M)
            return eval_ubatch(tokens, T, true);
        }

        const double t0 = now_s();
        const int hc_dim  = hp.hc * hp.n_embd;
        const int conv_ch = 2 * hp.ssm_n_group * hp.ssm_d_state + hp.ssm_dt_rank * hp.ssm_d_state;
        const bool prof   = getenv("SMOL_PROFILE") && atoi(getenv("SMOL_PROFILE")) != 0;

        // Lazy-allocate verify snapshot & GDN trace buffers once (~40.8 MiB FP16)
        if (!b_ver_snap && gdn_bak_bytes > 0) {
            b_ver_snap    = rt.buf(gdn_bak_bytes);
            b_ver_gdn_qkv = rt.buf((size_t) std::max(1, n_recr) * MAX_VERIFY_T * conv_ch * sizeof(float));
            b_ver_gdn_ba  = rt.buf((size_t) std::max(1, n_recr) * MAX_VERIFY_T * 2 * hp.ssm_dt_rank * sizeof(float));
        }

        drain_prefetched();
        ver_n_past0 = n_past;
        ver_T       = T;
        ver_valid   = true;

        // 1. Token embeddings (using 4K RAM cache if enabled) + replicate across hc streams
        std::vector<float> emb_tmp((size_t) T * hp.n_embd);
        if (opt_async_ple && !emb_cache_id.empty()) {
            std::vector<int32_t> miss_toks;
            std::vector<int> miss_pos;
            for (int t = 0; t < T; ++t) {
                const int32_t tid = tokens[t];
                const int slot = (int) ((uint32_t) tid & (EMB_CACHE_SZ - 1));
                if (emb_cache_id[slot] == tid) {
                    ggml_fp16_to_fp32_row(emb_cache_val.data() + (size_t) slot * hp.n_embd,
                                          emb_tmp.data() + (size_t) t * hp.n_embd, hp.n_embd);
                } else {
                    miss_toks.push_back(tid);
                    miss_pos.push_back(t);
                }
            }
            if (!miss_toks.empty()) {
                std::vector<float> mbuf(miss_toks.size() * hp.n_embd);
                gguf.read_rows_f32_parallel(io, tok_embd, miss_toks.data(), (int) miss_toks.size(),
                                            mbuf.data(), 1.0f, &st.bytes_read);
                for (size_t i = 0; i < miss_toks.size(); ++i) {
                    const int t = miss_pos[i];
                    const int32_t tid = miss_toks[i];
                    const int slot = (int) ((uint32_t) tid & (EMB_CACHE_SZ - 1));
                    memcpy(emb_tmp.data() + (size_t) t * hp.n_embd, mbuf.data() + i * hp.n_embd, (size_t) hp.n_embd * 4);
                    ggml_fp32_to_fp16_row(mbuf.data() + i * hp.n_embd, emb_cache_val.data() + (size_t) slot * hp.n_embd, hp.n_embd);
                    emb_cache_id[slot] = tid;
                }
            }
        } else {
            gguf.read_rows_f32_parallel(io, tok_embd, tokens, T, emb_tmp.data(), 1.0f, &st.bytes_read);
        }
        float * r_hc = (float *) b_res_hc.contents;
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < hp.hc; ++c) {
                memcpy(r_hc + ((size_t) t * hp.hc + c) * hp.n_embd,
                       emb_tmp.data() + (size_t) t * hp.n_embd,
                       (size_t) hp.n_embd * sizeof(float));
            }
        }

        // 2. Load T*16 Layer-2 PLE rows (async overlapped behind Layers 0 & 1 when SMOL_ASYNC_PLE=1!)
        const bool do_async_ple = opt_async_ple && !opt_skip_ple && hp.ple_layer >= 0 && ple_embd.ok();
        uint64_t ple_sig = load_ple_rows(tokens, T, do_async_ple);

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
                proj(enc, wdi, b_xn, 0, T, b_gate, 0);
                bar(enc);
                struct { int32_t n0, n1, T; float sc; } hss = {hp.hc_low_rank, hp.hc, T, inv_hc};
                [enc setComputePipelineState:rt.pipe("q4_hc_split_silu")];
                [enc setBytes:&hss length:sizeof(hss) atIndex:0];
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
                struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.hc_low_rank, 1.0f, 0, 0};
                [enc setComputePipelineState:rt.pipe("smol_silu_inplace")];
                [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                [enc setBuffer:b_lo offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar(enc);
            }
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
        auto proj_ind_batch = [&](id<MTLComputeCommandEncoder> e, ggml_type wt, int ne00, int ne01,
                                  id<MTLBuffer> wbank, size_t exp_bytes,
                                  id<MTLBuffer> inb, size_t tok_stride, size_t k_stride,
                                  id<MTLBuffer> outb, bool allow_split, size_t slots_off) {
            const auto p = MetalRuntime::mv_params(wt, ne00);
            const bool do_split = allow_split && (ne00 == 512) &&
                                  (wt == GGML_TYPE_IQ1_M || wt == GGML_TYPE_IQ2_S || wt == GGML_TYPE_IQ3_S || wt == GGML_TYPE_IQ3_XXS);
            const int nr0 = do_split ? 8 : p.nr0;
            const size_t row = ggml_row_size(wt, ne00);
            struct {
                int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03;
                int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
                int32_t ne0, ne1, nr0; int16_t r2, r3;
            } a = {
                ne00, ne01, 1, ggml_type_size(wt), row, row * (size_t) ne01, row * (size_t) ne01,
                ne00, 1, 1, 4, (uint64_t) ne00 * 4, (uint64_t) ne00 * 4, (uint64_t) ne00 * 4,
                ne01, 1, nr0, 1, 1
            };
            struct { uint64_t exp_bytes, tok_stride, k_stride; int32_t topk, pad; } meta = {
                (uint64_t) exp_bytes, (uint64_t) tok_stride, (uint64_t) k_stride, hp.n_expert_used, 0
            };
            [e setComputePipelineState:rt.pipe_mv_named(ind_mv_batch_name(wt, do_split), p.nsg, do_split)];
            [e setBytes:&a length:sizeof(a) atIndex:0];
            [e setBuffer:wbank offset:0 atIndex:1];
            [e setBuffer:inb   offset:0 atIndex:2];
            [e setBuffer:outb  offset:0 atIndex:3];
            [e setBuffer:b_sel_slots offset:slots_off atIndex:4];
            [e setBytes:&meta length:sizeof(meta) atIndex:5];
            [e setThreadgroupMemoryLength:(p.smem ? ((p.smem + 15u) & ~15u) : 16u) atIndex:0];
            const int64_t ng = (ne01 + nr0 * p.nsg - 1) / (nr0 * p.nsg);
            [e dispatchThreadgroups:MTLSizeMake(ng, 1, T * hp.n_expert_used)
                threadsPerThreadgroup:MTLSizeMake(32, p.nsg, 1)];
            st.n_disp++;
        };

        // 3. Single Metal command buffer: GPU-blit pre-verify snapshot + all 40 layers + batched Q3_K LM head!
        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        if (b_ver_snap && !gdn_bak_slices.empty()) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (const auto & sl : gdn_bak_slices) {
                [blit copyFromBuffer:sl.buf sourceOffset:0 toBuffer:b_ver_snap destinationOffset:sl.off size:sl.len];
            }
            [blit endEncoding];
        }
        id<MTLComputeCommandEncoder> enc = new_enc(cb);

        for (int il = 0; il < hp.n_layer; ++il) {
            if (skip_layer[il]) continue;
            const auto & l = L[il];

            // EXP-05c: Tap hc_stream_mean(res_hc) for DFlash2 before target layer il runs!
            if (dflash.active && il < 64 && dflash.layer_to_tap[il] >= 0) {
                struct { int32_t n_embd, hc, T, n_taps, tap_idx; } ta = {
                    hp.n_embd, hp.hc, T, (int32_t) dflash.target_layers.size(), dflash.layer_to_tap[il]
                };
                [enc setComputePipelineState:rt.pipe("q4_hc_stream_mean_tap")];
                [enc setBytes:&ta length:sizeof(ta) atIndex:0];
                [enc setBuffer:b_res_hc      offset:0 atIndex:1];
                [enc setBuffer:dflash.b_taps offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (!opt_skip_ple && l.is_ple && ple_embd.ok()) {
                if (ple_sig > 0 && ev_ple) {
                    [enc endEncoding];
                    [cb encodeWaitForEvent:ev_ple value:ple_sig];
                    enc = new_enc(cb);
                    ple_sig = 0;
                }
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

            // Attention / Gated DeltaNet
            run_hc_mix(enc, l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, l.hc_attn_inject, l.hc_attn_down_inject);
            if (l.is_recr) {
                if (l.wqkv_z.ok()) {
                    proj(enc, l.wqkv_z, b_cur, 0, T, b_qkv, 0);
                } else {
                    proj(enc, l.wqkv,      b_cur, 0, T, b_qkv, 0);
                    proj(enc, l.wqkv_gate, b_cur, 0, T, b_z,   0);
                }
                if (l.ssm_beta_alpha_cat.ok()) {
                    proj(enc, l.ssm_beta_alpha_cat, b_cur, 0, T, b_beta, 0);
                } else {
                    proj(enc, l.ssm_beta,  b_cur, 0, T, b_beta,  0);
                    proj(enc, l.ssm_alpha, b_cur, 0, T, b_alpha, 0);
                }
                bar(enc);

                const int qkv_stride = l.wqkv_z.ok() ? (conv_ch + hp.ssm_d_inner) : conv_ch;
                const int r_i = recr_idx[il];
                // Save GDN inputs concurrently with conv_silu (both read-only on b_qkv/b_beta/b_alpha!)
                if (b_ver_gdn_qkv && r_i >= 0) {
                    struct { int32_t conv_ch, qkv_stride, nv, ba_packed, T; } sga = {
                        conv_ch, qkv_stride, hp.ssm_dt_rank, l.ssm_beta_alpha_cat.ok() ? 1 : 0, T
                    };
                    [enc setComputePipelineState:rt.pipe("q4_save_gdn_inputs")];
                    [enc setBytes:&sga length:sizeof(sga) atIndex:0];
                    [enc setBuffer:b_qkv   offset:0 atIndex:1];
                    [enc setBuffer:b_beta  offset:0 atIndex:2];
                    [enc setBuffer:b_alpha offset:0 atIndex:3];
                    [enc setBuffer:b_ver_gdn_qkv offset:(size_t) r_i * MAX_VERIFY_T * conv_ch * sizeof(float) atIndex:4];
                    [enc setBuffer:b_ver_gdn_ba  offset:(size_t) r_i * MAX_VERIFY_T * 2 * hp.ssm_dt_rank * sizeof(float) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(conv_ch, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    struct { int32_t C, K, T, in_stride; } ca = {conv_ch, hp.ssm_d_conv, T, qkv_stride};
                    [enc setComputePipelineState:rt.pipe("q4_gdn_conv_silu_strided")];
                    [enc setBytes:&ca length:sizeof(ca) atIndex:0];
                    [enc setBuffer:b_qkv offset:0 atIndex:1];
                    [enc setBuffer:res offset:l.ssm_conv1d.buf_off atIndex:2];
                    [enc setBuffer:gdn_conv_st[il] offset:0 atIndex:3];
                    [enc setBuffer:b_conv offset:0 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(conv_ch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bar(enc);

                const int ba_stride = l.ssm_beta_alpha_cat.ok() ? (2 * hp.ssm_dt_rank) : hp.ssm_dt_rank;
                const int a_off     = l.ssm_beta_alpha_cat.ok() ? hp.ssm_dt_rank : 0;
                id<MTLBuffer> alpha_buf = l.ssm_beta_alpha_cat.ok() ? b_beta : b_alpha;
                if (opt_gdn_fp16) {
                    struct { int32_t nk, nv, D, conv_ch, T, ba_stride, a_off; float eps; } ga = {
                        hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, conv_ch, T, ba_stride, a_off, hp.rms_eps
                    };
                    [enc setComputePipelineState:rt.pipe("q4_gdn_recurrence_fp16")];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                    [enc setBuffer:b_conv offset:0 atIndex:1];
                    [enc setBuffer:b_beta offset:0 atIndex:2];
                    [enc setBuffer:alpha_buf offset:0 atIndex:3]; [enc setBuffer:res offset:l.ssm_dt.buf_off atIndex:4];
                    [enc setBuffer:res offset:l.ssm_a.buf_off atIndex:5]; [enc setBuffer:gdn_ssm_st[il] offset:0 atIndex:6];
                    [enc setBuffer:b_attn_out offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                } else {
                    if (l.ssm_beta_alpha_cat.ok()) {
                        struct { int32_t n0, n1, T; float s0, s1; } spa = {hp.ssm_dt_rank, hp.ssm_dt_rank, T, 1.0f, 1.0f};
                        [enc setComputePipelineState:rt.pipe("smol_split_2d")];
                        [enc setBytes:&spa length:sizeof(spa) atIndex:0];
                        [enc setBuffer:b_beta offset:0 atIndex:1];
                        [enc setBuffer:b_q_gate offset:0 atIndex:2];
                        [enc setBuffer:b_alpha offset:0 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(2 * hp.ssm_dt_rank, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        bar(enc);
                    }
                    struct { int32_t nk, nv, D, conv_ch, T; float eps; } ga = {
                        hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, conv_ch, T, hp.rms_eps
                    };
                    [enc setComputePipelineState:rt.pipe("q4_gdn_recurrence")];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                    [enc setBuffer:b_conv offset:0 atIndex:1];
                    [enc setBuffer:(l.ssm_beta_alpha_cat.ok() ? b_q_gate : b_beta) offset:0 atIndex:2];
                    [enc setBuffer:b_alpha offset:0 atIndex:3]; [enc setBuffer:res offset:l.ssm_dt.buf_off atIndex:4];
                    [enc setBuffer:res offset:l.ssm_a.buf_off atIndex:5]; [enc setBuffer:gdn_ssm_st[il] offset:0 atIndex:6];
                    [enc setBuffer:b_attn_out offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                }
                bar(enc);
                if (l.wqkv_z.ok()) {
                    struct { int32_t D, nrows, nv, z_stride, z_off; float eps; } nga = {
                        hp.ssm_d_state, T * hp.ssm_dt_rank, hp.ssm_dt_rank, conv_ch + hp.ssm_d_inner, conv_ch, hp.rms_eps
                    };
                    [enc setComputePipelineState:rt.pipe("q4_gdn_norm_gate_strided")];
                    [enc setBytes:&nga length:sizeof(nga) atIndex:0];
                    [enc setBuffer:b_attn_out offset:0 atIndex:1]; [enc setBuffer:res offset:l.ssm_norm.buf_off atIndex:2];
                    [enc setBuffer:b_qkv offset:0 atIndex:3]; [enc setBuffer:b_attn_out offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T * hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                } else {
                    struct { int32_t D, nrows; float eps; } nga = {hp.ssm_d_state, T * hp.ssm_dt_rank, hp.rms_eps};
                    [enc setComputePipelineState:rt.pipe("q4_gdn_norm_gate")];
                    [enc setBytes:&nga length:sizeof(nga) atIndex:0];
                    [enc setBuffer:b_attn_out offset:0 atIndex:1]; [enc setBuffer:res offset:l.ssm_norm.buf_off atIndex:2];
                    [enc setBuffer:b_z offset:0 atIndex:3]; [enc setBuffer:b_attn_out offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T * hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                }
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
                const bool use_gqa8 = opt_gqa8_pf && T >= 16 && hp.n_head == hp.n_head_kv * 8 && hp.head_dim == 256;
                [enc setComputePipelineState:rt.pipe(use_gqa8 ? "q4_qsa_attn_q8_gqa8" : "q4_qsa_attn_q8")];
                [enc setBytes:&aa length:sizeof(aa) atIndex:0];
                [enc setBuffer:b_attn_out offset:0 atIndex:1];
                [enc setBuffer:kc[il] offset:0 atIndex:2]; [enc setBuffer:vc[il] offset:0 atIndex:3];
                [enc setBuffer:ks[il] offset:0 atIndex:4]; [enc setBuffer:vs[il] offset:0 atIndex:5];
                [enc setBuffer:b_q_gate offset:0 atIndex:6]; [enc setBuffer:b_q offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(use_gqa8 ? hp.n_head_kv : hp.n_head, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                bar(enc);
                proj(enc, l.wo, b_q, 0, T, b_cur, 0);
                bar(enc);
            }
            run_hc_combine(enc, b_cur);

            // MoE + Shared Expert (1-CB batched!)
            run_hc_mix(enc, l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, l.hc_ffn_inject, l.hc_ffn_down_inject);
            const bool do_routed_moe = l.ffn_gate_inp.ok() && !skip_moe_layer[il];
            if (do_routed_moe) proj(enc, l.ffn_gate_inp, b_cur, 0, T, b_router, 0);
            if (l.has_shexp) {
                proj(enc, l.ffn_gate_shexp,     b_cur, 0, T, b_shexp_g, 0);
                proj(enc, l.ffn_up_shexp,       b_cur, 0, T, b_shexp_u, 0);
                proj(enc, l.ffn_gate_inp_shexp, b_cur, 0, T, b_shexp_s, 0);
            }
            bar(enc);

            if (!do_routed_moe) {
                if (l.has_shexp) {
                    struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.n_ff_shexp, 0, 0, 0};
                    [enc setComputePipelineState:rt.pipe("smol_silu_mul")];
                    [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                    [enc setBuffer:b_shexp_g offset:0 atIndex:1];
                    [enc setBuffer:b_shexp_u offset:0 atIndex:2];
                    [enc setBuffer:b_shexp_h offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);
                    proj(enc, l.ffn_down_shexp, b_shexp_h, 0, T, b_shexp_o, 0);
                    bar(enc);
                    struct { int32_t n_embd, topk, T, has_shexp; } rba = {hp.n_embd, 0, T, 1};
                    [enc setComputePipelineState:rt.pipe("q4_moe_reduce_ind_batch")];
                    [enc setBytes:&rba length:sizeof(rba) atIndex:0];
                    [enc setBuffer:b_y         offset:0 atIndex:1];
                    [enc setBuffer:b_sel_slots offset:0 atIndex:2];
                    [enc setBuffer:b_sel_wts   offset:0 atIndex:3];
                    [enc setBuffer:b_shexp_o   offset:0 atIndex:4];
                    [enc setBuffer:b_shexp_s   offset:0 atIndex:5];
                    [enc setBuffer:b_moe       offset:0 atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar(enc);
                    run_hc_combine(enc, b_moe);
                }
                continue;
            }

            const size_t sl_off = (size_t) il * T * hp.n_expert_used * sizeof(int32_t);
            const size_t wt_off = (size_t) il * T * hp.n_expert_used * sizeof(float);
            {
                struct { int32_t ne, topk, il, T, mh; float prior, wsc, top_p; int32_t min_k, eff_topk; } rba = {
                    hp.n_expert, hp.n_expert_used, il, T, min_hits,
                    cache_prior, hp.exp_w_scale, opt_top_p, opt_min_k, layer_topk[il]
                };
                [enc setComputePipelineState:rt.pipe("q4_gpu_route_softmax_batch")];
                [enc setBytes:&rba length:sizeof(rba) atIndex:0];
                [enc setBuffer:b_router        offset:0 atIndex:1];
                [enc setBuffer:ecache.slot_map offset:(size_t) il * hp.n_expert * sizeof(int32_t) atIndex:2];
                [enc setBuffer:b_sel_slots     offset:sl_off atIndex:3];
                [enc setBuffer:b_sel_wts       offset:wt_off atIndex:4];
                [enc setBuffer:b_miss_log      offset:0 atIndex:5];
                [enc setBuffer:b_hit_log       offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            if (l.has_shexp) {
                struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.n_ff_shexp, 0, 0, 0};
                [enc setComputePipelineState:rt.pipe("smol_silu_mul")];
                [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                [enc setBuffer:b_shexp_g offset:0 atIndex:1];
                [enc setBuffer:b_shexp_u offset:0 atIndex:2];
                [enc setBuffer:b_shexp_h offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar(enc);

            const auto & gr = ecache.groups[ecache.layers[il].group];
            proj_ind_batch(enc, gr.gu_type, hp.n_embd, hp.n_ff_exp, gr.gu_bank, gr.gu_bytes,
                           b_cur, (size_t) hp.n_embd * sizeof(float), 0, b_gu, false, sl_off);
            proj_ind_batch(enc, gr.up_type, hp.n_embd, hp.n_ff_exp, gr.up_bank, gr.up_bytes,
                           b_cur, (size_t) hp.n_embd * sizeof(float), 0, b_up, false, sl_off);
            if (l.has_shexp) proj(enc, l.ffn_down_shexp, b_shexp_h, 0, T, b_shexp_o, 0);
            bar(enc);
            {
                struct { int32_t n; float f0, f1; int32_t i0; } sa = {T * hp.n_expert_used * hp.n_ff_exp, 0, 0, 0};
                [enc setComputePipelineState:rt.pipe("smol_silu_mul")];
                [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                [enc setBuffer:b_gu offset:0 atIndex:1];
                [enc setBuffer:b_up offset:0 atIndex:2];
                [enc setBuffer:b_h  offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar(enc);
            proj_ind_batch(enc, gr.dn_type, hp.n_ff_exp, hp.n_embd, gr.dn_bank, gr.dn_bytes,
                           b_h, 0, (size_t) hp.n_ff_exp * sizeof(float), b_y, opt_split_dn, sl_off);
            bar(enc);
            {
                struct { int32_t n_embd, topk, T, has_shexp; } rba = {hp.n_embd, hp.n_expert_used, T, l.has_shexp ? 1 : 0};
                [enc setComputePipelineState:rt.pipe("q4_moe_reduce_ind_batch")];
                [enc setBytes:&rba length:sizeof(rba) atIndex:0];
                [enc setBuffer:b_y         offset:0 atIndex:1];
                [enc setBuffer:b_sel_slots offset:sl_off atIndex:2];
                [enc setBuffer:b_sel_wts   offset:wt_off atIndex:3];
                [enc setBuffer:b_shexp_o   offset:0 atIndex:4];
                [enc setBuffer:b_shexp_s   offset:0 atIndex:5];
                [enc setBuffer:b_moe       offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(hp.n_embd, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar(enc);
            run_hc_combine(enc, b_moe);
        }

        // 4. Final HC head mix + Batched Q3_K LM head (scale down CPU split for T>=2 so 4 P-cores never bottleneck GPU!)
        run_hc_mix(enc, hc_head_norm, hc_head_down, hc_head_up, TensorInfo{}, TensorInfo{});
        const bool do_q3k_batch = (output.type == GGML_TYPE_Q3_K);
        const float batch_cpu_frac = (T == 2) ? 0.22f : ((T == 3) ? 0.14f : ((T == 4) ? 0.08f : 0.0f));
        const bool do_cpu_lm    = do_q3k_batch && ev_lm && cpu_lm_frac > 0.0f && batch_cpu_frac > 0.0f;
        int r_split = hp.n_vocab;
        uint64_t lm_ev = 0;
        if (do_q3k_batch) {
            if (do_cpu_lm) {
                r_split = (int) ((float) hp.n_vocab * (1.0f - batch_cpu_frac));
                r_split = (r_split + 63) & ~63;
                r_split = std::clamp(r_split, 64, hp.n_vocab - 64);
                [enc endEncoding];
                lm_ev = ++ev_lm_seq;
                [cb encodeSignalEvent:ev_lm value:lm_ev];
                enc = new_enc(cb);
            }
            struct { int32_t ne00, ne01, T, dst_stride; uint64_t nb01; float softcap; } q3a = {
                hp.n_embd, r_split, T, hp.n_vocab_pad, (uint64_t) output.row_bytes, 0.0f
            };
            const std::string q3k_name = std::string("q4_mv_q3_K_batch_t") + std::to_string(T);
            [enc setComputePipelineState:rt.pipe(q3k_name)];
            [enc setBytes:&q3a length:sizeof(q3a) atIndex:0];
            [enc setBuffer:res      offset:output.buf_off atIndex:1];
            [enc setBuffer:b_cur    offset:0 atIndex:2];
            [enc setBuffer:b_logits offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((r_split + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            st.n_disp++;
        } else {
            proj(enc, output, b_cur, 0, T, b_logits, 0);
        }

        [enc endEncoding];
        [cb commit];
        if (do_cpu_lm) {
            cpu_pool.begin_active();
            while (ev_lm.signaledValue < lm_ev) {
#if defined(__aarch64__)
                __asm__ __volatile__("yield" ::: "memory");
#else
                std::this_thread::yield();
#endif
            }
            cpu_pool.run_q3k_lm_batch(
                (const uint8_t *) res.contents + output.buf_off,
                output.row_bytes, hp.n_embd, T, hp.n_vocab_pad,
                r_split, hp.n_vocab, (const float *) b_cur.contents,
                0.0f, (float *) b_logits.contents);
            cpu_pool.end_active();
        }
        [cb waitUntilCompleted];
        st.n_cb++;

        // 5. Update LFU hits & enqueue background prefetch for misses
        const int32_t * hl = (const int32_t *) b_hit_log.contents;
        const int32_t * ml = (const int32_t *) b_miss_log.contents;
        std::vector<std::pair<int, int>> next_pf;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (skip_layer[il] || skip_moe_layer[il] || !L[il].ffn_gate_inp.ok()) continue;
            for (int t = 0; t < T; ++t) {
                const int base = (il * T + t) * hp.n_expert_used;
                for (int k = 0; k < hp.n_expert_used; ++k) {
                    if (hl[base + k] >= 0) {
                        ecache.touch_hit(il, hl[base + k]);
                        st.hits++;
                    }
                    if (ml[base + k] >= 0) {
                        st.misses++;
                        if ((int) next_pf.size() < pf_max) next_pf.push_back({il, ml[base + k]});
                    }
                }
            }
        }
        if (!next_pf.empty() && pf_thread.joinable()) {
            std::sort(next_pf.begin(), next_pf.end());
            next_pf.erase(std::unique(next_pf.begin(), next_pf.end()), next_pf.end());
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_req.swap(next_pf);
            }
            pf_cv.notify_one();
        }

        tok_history.insert(tok_history.end(), tokens, tokens + T);
        n_past += T;
        st.tokens += (uint64_t) T;
        const double t_end = now_s();
        st.t_total += t_end - t0;
        if (prof) {
            fprintf(stderr, "  [prof-ver] T=%d pos=%d total=%.2fms (%.2fms/tok)\n",
                    T, ver_n_past0, (t_end - t0) * 1e3, (t_end - t0) * 1e3 / (double) T);
        }
        return (const float *) b_logits.contents;
    }

    // Exact GPU-blit + parallel 1-barrier GDN/PLE replay rollback after eval_verify(T)!
    // Contract (matches smol-metal Engine/Inkling2/smol_server): n_keep in [0..ver_T] keeps tokens[0..n_keep-1].
    void rollback(int n_keep) override {
        if (!ver_valid) return;
        ver_valid = false;
        if (n_keep < 0) n_keep = 0;
        if (n_keep > ver_T) n_keep = ver_T;
        // Defer DFlash2 KV injection of accepted tokens [0..n_keep-1] into next draft CB!
        if (dflash.active && n_keep > 0) {
            dflash.defer_inject(n_keep, ver_n_past0);
        }
        if (n_keep >= ver_T) return; // all T tokens accepted -> 0 ms!

        const int hc_dim  = hp.hc * hp.n_embd;
        const int conv_ch = 2 * hp.ssm_n_group * hp.ssm_d_state + hp.ssm_dt_rank * hp.ssm_d_state;

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        // 1. GPU-blit restore pre-verify GDN & PLE states (~0.55 ms)
        if (b_ver_snap && !gdn_bak_slices.empty()) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (const auto & sl : gdn_bak_slices) {
                [blit copyFromBuffer:b_ver_snap sourceOffset:sl.off toBuffer:sl.buf destinationOffset:0 size:sl.len];
            }
            [blit endEncoding];
        }
        // 2. Parallel 1-barrier replay of n_keep steps across ALL 30 GDN layers + PLE conv state!
        if (n_keep > 0) {
            id<MTLComputeCommandEncoder> enc = rt.use_concurrent
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
            // Wave A: all 30 GDN conv_silu_strided in parallel (each writes its own slice of b_conv!)
            for (int il = 0; il < hp.n_layer; ++il) {
                if (skip_layer[il] || !L[il].is_recr) continue;
                const int r_i = recr_idx[il];
                const size_t qkv_off  = (size_t) r_i * MAX_VERIFY_T * conv_ch * sizeof(float);
                const size_t conv_off = (size_t) r_i * n_keep * conv_ch * sizeof(float);
                struct { int32_t C, K, T, in_stride; } ca = {conv_ch, hp.ssm_d_conv, n_keep, conv_ch};
                [enc setComputePipelineState:rt.pipe("q4_gdn_conv_silu_strided")];
                [enc setBytes:&ca length:sizeof(ca) atIndex:0];
                [enc setBuffer:b_ver_gdn_qkv  offset:qkv_off  atIndex:1];
                [enc setBuffer:res            offset:L[il].ssm_conv1d.buf_off atIndex:2];
                [enc setBuffer:gdn_conv_st[il] offset:0       atIndex:3];
                [enc setBuffer:b_conv         offset:conv_off atIndex:4];
                [enc dispatchThreads:MTLSizeMake(conv_ch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // Concurrently advance PLE dilated conv history by n_keep steps (from b_ple_n still holding Layer 2 normed rows!)
            if (!opt_skip_ple && hp.ple_layer >= 0 && ple_conv_st && b_ple_n) {
                struct { int32_t hc_dim, K, dil, T; } pca = {hc_dim, hp.ple_conv_kernel, hp.ple_ngram_size, n_keep};
                [enc setComputePipelineState:rt.pipe("q4_ple_conv_state_only")];
                [enc setBytes:&pca length:sizeof(pca) atIndex:0];
                [enc setBuffer:b_ple_n     offset:0 atIndex:1];
                [enc setBuffer:ple_conv_st offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(hc_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (rt.use_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            // Wave B: all 30 GDN state recurrences in parallel!
            for (int il = 0; il < hp.n_layer; ++il) {
                if (skip_layer[il] || !L[il].is_recr) continue;
                const int r_i = recr_idx[il];
                const size_t conv_off = (size_t) r_i * n_keep * conv_ch * sizeof(float);
                const size_t ba_off   = (size_t) r_i * MAX_VERIFY_T * 2 * hp.ssm_dt_rank * sizeof(float);
                if (opt_gdn_fp16) {
                    struct { int32_t nk, nv, D, conv_ch, T, ba_stride, a_off; float eps; } ga = {
                        hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, conv_ch, n_keep, 2 * hp.ssm_dt_rank, hp.ssm_dt_rank, hp.rms_eps
                    };
                    [enc setComputePipelineState:rt.pipe("q4_gdn_recurrence_fp16")];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                    [enc setBuffer:b_conv         offset:conv_off atIndex:1];
                    [enc setBuffer:b_ver_gdn_ba   offset:ba_off   atIndex:2];
                    [enc setBuffer:b_ver_gdn_ba   offset:ba_off   atIndex:3];
                    [enc setBuffer:res            offset:L[il].ssm_dt.buf_off atIndex:4];
                    [enc setBuffer:res            offset:L[il].ssm_a.buf_off  atIndex:5];
                    [enc setBuffer:gdn_ssm_st[il] offset:0        atIndex:6];
                    [enc setBuffer:b_attn_out     offset:(size_t) r_i * n_keep * hp.ssm_d_inner * sizeof(float) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                } else {
                    // Split packed b_ver_gdn_ba for FP32 path
                    struct { int32_t n0, n1, T; float s0, s1; } spa = {hp.ssm_dt_rank, hp.ssm_dt_rank, n_keep, 1.0f, 1.0f};
                    [enc setComputePipelineState:rt.pipe("smol_split_2d")];
                    [enc setBytes:&spa length:sizeof(spa) atIndex:0];
                    [enc setBuffer:b_ver_gdn_ba offset:ba_off atIndex:1];
                    [enc setBuffer:b_q_gate     offset:0      atIndex:2];
                    [enc setBuffer:b_alpha      offset:0      atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(2 * hp.ssm_dt_rank, n_keep, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (rt.use_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    struct { int32_t nk, nv, D, conv_ch, T; float eps; } ga = {
                        hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, conv_ch, n_keep, hp.rms_eps
                    };
                    [enc setComputePipelineState:rt.pipe("q4_gdn_recurrence")];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                    [enc setBuffer:b_conv         offset:conv_off atIndex:1];
                    [enc setBuffer:b_q_gate       offset:0        atIndex:2];
                    [enc setBuffer:b_alpha        offset:0        atIndex:3];
                    [enc setBuffer:res            offset:L[il].ssm_dt.buf_off atIndex:4];
                    [enc setBuffer:res            offset:L[il].ssm_a.buf_off  atIndex:5];
                    [enc setBuffer:gdn_ssm_st[il] offset:0        atIndex:6];
                    [enc setBuffer:b_attn_out     offset:0        atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(hp.ssm_d_state, 1, 1)];
                    if (rt.use_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        st.n_cb++;

        n_past = ver_n_past0 + n_keep;
        if ((int) tok_history.size() > n_past) tok_history.resize(n_past);
    }
};

} // namespace

std::unique_ptr<ArchBackend> create_qwen4exp_backend() {
    return std::make_unique<Qwen4ExpBackend>();
}

} // namespace smol
