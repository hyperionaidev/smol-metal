// inkling-metal engine: forward pass of Inkling-2-Mini on Metal, experts streamed from SSD into a GPU cache.
// Reference: llama.cpp src/models/inkling2.cpp and inkling2-loop.cpp (graph), src/llama-graph.cpp (MoE, attention).
// Layer-major batching: a ubatch of T tokens goes through one layer visit before the next, so each expert is read
// from SSD at most once per visit and applied to all its tokens with one matrix-matrix product.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>

#include "ink_engine.h"
#include "calib_data.h"
#include "inkpack.h"
#include "core/cpu_hybrid.h"
#include "inkpack.h"
#include "inkpack_spec.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <map>
#include <mutex>
#include <numeric>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace ink {

// ------------------------------------------------------------------ model constants (checked against the GGUF at load)
static constexpr int N_EMBD = 2304, N_HEAD = 24, N_HEAD_KV = 8, HEAD_DIM = 128, N_FF = 1152, N_EXPERT = 128, N_USED = 8;
static constexpr int N_PHYS = 24, CORE_START = 6, CORE_END = 18, N_PASSES = 3, N_SLOT = 48;
static constexpr int N_REL = 16, N_CONV = 4, BLOCK = 6, N_SWA = 1024;
static constexpr int KV_W = N_HEAD_KV * HEAD_DIM;            // 1024
static constexpr int N_Q = N_HEAD * HEAD_DIM;                // 3072
static constexpr int N_CH = 2 * KV_W + 2 * N_EMBD;           // conv state channels per slot (6656)
static constexpr int OFF_K = 0, OFF_V = KV_W, OFF_ATTN = 2 * KV_W, OFF_FFN = 2 * KV_W + N_EMBD;
static constexpr int FC_MUL_MV = 600, FC_MUL_MM = 700;
static constexpr int ARENA_ROWS = 16;

static inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Wt {
    std::string name;
    ggml_type   type = GGML_TYPE_COUNT;
    int64_t     ne[4] = {1, 1, 1, 1};
    size_t      off = 0, nbytes = 0;
    bool ok() const { return type != GGML_TYPE_COUNT; }
};

struct ExpertSrc {
    ggml_type gu_type, dn_type;
    uint64_t  gu_off, dn_off;
    size_t    gu_bytes, dn_bytes;
    std::vector<float> gu_scale, dn_scale;
    int       group = -1;
};

struct Group {
    ggml_type gu_type, dn_type;
    size_t gu_bytes, dn_bytes, stride;           // stride: gu_bytes + dn_bytes (memory per slot)
    int n_slots = 0;
    id<MTLBuffer> gu_bank = nil, dn_bank = nil;  // slot s: gu_bank + s*gu_bytes, dn_bank + s*dn_bytes
    int next_run = 0;                            // where the next contiguous prefill run starts
    int core_fill = 0;                           // prefill: pinned core slots [0..core_fill) survive cyclic passes
    int warm_core_fill = 0;                      // pre-warmed core slots preserved across reset()
    std::unique_ptr<std::atomic<int>[]> pending; // per slot: reads in flight
    std::list<int> lru;
    std::vector<std::list<int>::iterator> pos;
    // S3-FIFO (alg=2) & Aged-LFU (alg=1) eviction metadata
    std::vector<uint8_t>  freq;
    std::vector<uint8_t>  in_main;
    std::list<int>        q_small, q_main;
    std::vector<std::list<int>::iterator> q_pos;
    std::vector<float>    lfu_score;
    std::vector<uint64_t> load_step;
    std::vector<int64_t> key_of;
    std::unordered_map<int64_t, int> slot_of;
};

struct Layer {
    bool swa = true;
    Wt attn_norm, q_inp_norm, k_inp_norm, v_inp_norm;
    Wt wq, wk, wv, wo, wgate, q_clip, sink_proj, rel, rel_bias, rel_clip;
    Wt attn_qgr; // .inkpack pre-fused [wq, wgate, rel (, wk, wv)]
    bool qgr_has_kv = false;
    Wt k_conv, v_conv, post_conv, ffn_post_conv, k_conv_proj, v_conv_proj;
    Wt attn_res_query, ffn_res_query, ffn_norm, gate_inp, probs_b;
    Wt msg_query, ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
    int extent = N_SWA;
    ExpertSrc ex;
    // .inkpack RAM-resident zero-LUT MoE metadata
    int      n_experts      = N_EXPERT;
    uint8_t  gu_q2l_dtype   = inkpack::DTYPE_NONE;
    uint8_t  dn_q2l_dtype   = inkpack::DTYPE_NONE;
    uint64_t gu_pack_off    = 0, dn_pack_off    = 0;
    uint64_t gu_pack_stride = 0, dn_pack_stride = 0;
};

// ------------------------------------------------------------------ IO pool (persistent threads, F_NOCACHE pread)
// jobs carry a completion counter; urgent jobs go to the front of the queue, prefetches to the back
class IOPool {
public:
    struct Job { int fd; uint64_t off; size_t len; uint8_t * dst; std::atomic<int> * counter = nullptr; };
    void start(int n) { for (int i = 0; i < n; ++i) th.emplace_back([this] { run(); }); }
    ~IOPool() {
        { std::lock_guard<std::mutex> l(m); quit = true; }
        cv.notify_all();
        for (auto & t : th) t.join();
    }
    void submit(const Job & j, bool urgent) {
        { std::lock_guard<std::mutex> l(m); if (urgent) q.push_front(j); else q.push_back(j); }
        cv.notify_one();
    }
    // Submit a batch of jobs preserving forward sequential file order (even when urgent!)
    void submit_batch(const std::vector<Job> & jobs, bool urgent) {
        if (jobs.empty()) return;
        {
            std::lock_guard<std::mutex> l(m);
            if (urgent) q.insert(q.begin(), jobs.begin(), jobs.end());
            else        q.insert(q.end(), jobs.begin(), jobs.end());
        }
        cv.notify_all();
    }
    size_t queued() { std::lock_guard<std::mutex> l(m); return q.size(); }
    void wait(std::atomic<int> * c) {
        if (c->load() <= 0) return;
        std::unique_lock<std::mutex> l(m);
        cv_done.wait(l, [&] { return c->load() <= 0; });
    }
    void notify_done() {
        { std::lock_guard<std::mutex> l(m); }
        cv_done.notify_all();
    }
    bool run_all(std::vector<Job> & jobs) {
        if (jobs.empty()) return true;
        std::atomic<int> c((int) jobs.size());
        for (auto & j : jobs) j.counter = &c;
        submit_batch(jobs, true);
        wait(&c);
        return !failed;
    }
    bool failed = false;
private:
    void run() {
#if defined(__APPLE__)
        // Pin SSD I/O threads to Icestorm E-cores so background prefetches never preempt Firestorm P-core NEON compute!
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [&] { return quit || !q.empty(); });
                if (quit) return;
                j = q.front(); q.pop_front();
            }
            size_t got = 0;
            while (got < j.len) {
                const ssize_t r = pread(j.fd, j.dst + got, j.len - got, (off_t) (j.off + got));
                if (r <= 0) { failed = true; break; }
                got += (size_t) r;
            }
            { std::lock_guard<std::mutex> l(m); if (j.counter) j.counter->fetch_sub(1); }
            cv_done.notify_all();
        }
    }
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv, cv_done;
    std::deque<Job> q;
    bool quit = false;
};

// ------------------------------------------------------------------ engine
struct Engine::Impl {
    Options opt;
    DumpFn dump;
    CalibData * calib = nullptr;
    Stats st;
    int UB = 256;

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    std::map<std::string, id<MTLComputePipelineState>> pso;
    std::unordered_map<const char *, id<MTLComputePipelineState>> pso_lit; // fast pointer-keyed cache for kind==0 literals
    id<MTLComputePipelineState> pso_mv_fast[GGML_TYPE_COUNT][9][2] = {};   // [type][nsg][mod4]
    void clear_pso_caches() {
        pso.clear();
        pso_lit.clear();
        for (int i = 0; i < GGML_TYPE_COUNT; ++i)
            for (int j = 0; j < 9; ++j)
                for (int k = 0; k < 2; ++k) pso_mv_fast[i][j][k] = nil;
    }
    std::string shader_src;
    std::map<int, std::pair<int, int>> tune;                 // ggml_type -> (nr0, nsg)
    static const char * nr0_name(ggml_type t) {
        switch (t) {
            case GGML_TYPE_Q2_0: return "N_R0_Q2_0";     case GGML_TYPE_NVFP4: return "N_R0_NVFP4";
            case GGML_TYPE_Q4_0: return "N_R0_Q4_0";
            case GGML_TYPE_Q4_K: return "N_R0_Q4_K";     case GGML_TYPE_Q5_K: return "N_R0_Q5_K";   case GGML_TYPE_Q6_K: return "N_R0_Q6_K";
            case GGML_TYPE_Q8_0: return "N_R0_Q8_0";     case GGML_TYPE_IQ1_S: return "N_R0_IQ1_S"; case GGML_TYPE_IQ2_XXS: return "N_R0_IQ2_XXS";
            case GGML_TYPE_IQ2_XS: return "N_R0_IQ2_XS"; case GGML_TYPE_IQ2_S: return "N_R0_IQ2_S"; case GGML_TYPE_IQ3_XXS: return "N_R0_IQ3_XXS";
            case GGML_TYPE_IQ4_XS: return "N_R0_IQ4_XS"; default: return nullptr;
        }
    }
    id<MTLLibrary> compile(const std::map<int, int> & nr0, std::string & err) {
        std::string src = shader_src;
        for (auto & [t, v] : nr0) {
            const std::string key = std::string("#define ") + nr0_name((ggml_type) t) + " ";
            const size_t p = src.find(key);
            if (p == std::string::npos) continue;
            const size_t e = src.find('\n', p);
            src.replace(p, e - p, key + std::to_string(v));
        }
        NSError * e = nil;
        MTLCompileOptions * co = [MTLCompileOptions new];
        co.preprocessorMacros = @{@"GGML_METAL_EMBED_LIBRARY": @"1"};
        id<MTLLibrary> l = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:co error:&e];
        if (!l) err = std::string("shader compile failed: ") + e.localizedDescription.UTF8String;
        return l;
    }

    int fd = -1, fd_emb = -1;
    bool is_pack = false;
    int n_ff = N_FF; // dynamic for .inkpack neuron pruning (1152, 1024, 896, ...)
    void * pack_mmap = nullptr;
    size_t pack_mmap_size = 0;
    id<MTLBuffer> res = nil;
    id<MTLBuffer> moe_bank = nil;      // .inkpack: single 100%-RAM-resident expert buffer
    id<MTLBuffer> lm_buf = nil;        // GGUF: res; .inkpack: zero-copy LM_HEAD buffer
    size_t lm_off = 0;                 // GGUF: output.off; .inkpack: 0
    // SHRT 2-stage SVD LM-head
    bool shrt_ok = false;
    bool shrt_enabled    = !getenv("INK_SHRT") || atoi(getenv("INK_SHRT")) != 0;
    bool shrt_draft_only =  getenv("INK_SHRT_DRAFT_ONLY") && atoi(getenv("INK_SHRT_DRAFT_ONLY")) != 0;
    id<MTLBuffer> b_shrt_vr = nil, b_shrt_ur = nil, b_shrt_usc = nil;
    id<MTLBuffer> b_shrt_z = nil, b_shrt_cand_sc = nil, b_shrt_cand_id = nil, b_shrt_cands = nil;
    int shrt_rank = 0, shrt_k = 2048;
    // VCFG per-visit budgets
    bool has_vcfg = false;
    inkpack::VcfgSection vcfg = {};
    // .inkpack scratch buffers & Round-3 GPU prefill / Q4_K / GGUF grouped BN=32 / Core-Pin / early-commit toggles
    id<MTLBuffer> b_qgr = nil, b_moe_tiles = nil, b_top_pf = nil, b_moe_ind = nil;
    bool gpu_pf_route    = !getenv("INK_GPU_PF_ROUTE") || atoi(getenv("INK_GPU_PF_ROUTE")) != 0;
    bool use_mm_q4k_bn64 =  getenv("INK_MM_Q4K_BN64")  && atoi(getenv("INK_MM_Q4K_BN64"))  != 0;
    bool gguf_grouped_pf =  getenv("INK_MM_MOE")
                         ? (atoi(getenv("INK_MM_MOE")) != 0)
                         : (getenv("INK_GGUF_GROUPED_PF") && atoi(getenv("INK_GGUF_GROUPED_PF")) != 0);
    bool core_pin_cache  =  getenv("INK_CORE_PIN")     && atoi(getenv("INK_CORE_PIN"))     != 0;
    bool early_commit    =  getenv("INK_EARLY_COMMIT") && atoi(getenv("INK_EARLY_COMMIT")) != 0;
    bool warmed_cache    = false;
    bool has_warm_rank   = false;
    int  warm_rank[N_PHYS][N_EXPERT] = {};
    bool cap_prefetch    =  getenv("INK_CAP_PREFETCH") && atoi(getenv("INK_CAP_PREFETCH")) != 0;
    std::vector<id<MTLCommandBuffer>> early_cbs;
    ~Impl() {
        res = nil; moe_bank = nil; lm_buf = nil;
        b_shrt_vr = nil; b_shrt_ur = nil; b_shrt_usc = nil;
        b_shrt_z = nil; b_shrt_cand_sc = nil; b_shrt_cand_id = nil; b_shrt_cands = nil;
        if (ds_mmap) { munmap(ds_mmap, ds_mmap_len); ds_mmap = nullptr; }
        if (ds_fd >= 0) { close(ds_fd); ds_fd = -1; }
        if (pack_mmap) { munmap(pack_mmap, pack_mmap_size); pack_mmap = nullptr; }
        if (fd_emb >= 0 && fd_emb != fd) { close(fd_emb); fd_emb = -1; }
        if (fd >= 0) { close(fd); fd = -1; }
    }
    std::vector<Layer> L;
    Wt tok_norm, output, output_norm, output_res_query;
    uint64_t emb_off = 0; size_t emb_row = 0;          // token_embd stays on disk: hot prefix preloaded + OS-cached fd_emb
    int emb_preload_n = getenv("INK_EMB_PRELOAD") ? std::max(0, atoi(getenv("INK_EMB_PRELOAD"))) : 16384;
    std::vector<uint8_t> emb_preload;
    std::unordered_map<int32_t, std::vector<uint8_t>> emb_cache;
    uint64_t emb_hits = 0, emb_misses = 0;
    float eps = 1e-6f, qk_clip = 0, rel_clip = 0, log_alpha = 0, situ_beta = 0, situ_lambda = 0, w_scale = 1, softcap = 0;
    int log_floor = 8192, rel_extent = 1024, n_vocab_pad = 0, n_vocab = 0, ring = N_SWA;
    std::vector<Group> groups;

    std::vector<id<MTLBuffer>> kc, vc, ks, vs;
    bool kv_q8 = !getenv("INK_KV_Q8") || atoi(getenv("INK_KV_Q8")) != 0;
    bool use_mtlio = !getenv("INK_MTLIO") || atoi(getenv("INK_MTLIO")) != 0;
    bool use_mtlio_event = !getenv("INK_MTLIO_EVENT") || atoi(getenv("INK_MTLIO_EVENT")) != 0;
    id<MTLIOCommandQueue> mtl_io_q = nil;
    id<MTLIOFileHandle>   mtl_io_f = nil;
    id<MTLSharedEvent>    ev_io    = nil;
    uint64_t              ev_io_seq = 0;
    int amx_pf_experts = getenv("INK_AMX_PF_EXPERTS") ? std::max(0, atoi(getenv("INK_AMX_PF_EXPERTS"))) : 3;
    float amx_pf_frac  = getenv("INK_AMX_PF_FRAC") ? std::max(0.0f, std::min(0.6f, (float) atof(getenv("INK_AMX_PF_FRAC")))) : 0.20f;
    std::vector<float> amx_w_gu, amx_w_dn, amx_x, amx_gu, amx_h;
    id<MTLBuffer> hist = nil;
    int n_past = 0;

    id<MTLBuffer> b_emb, b_cur, b_inpSA, b_in[3], b_x, b_q, b_k, b_v, b_kpre, b_vpre, b_r, b_sink, b_dk, b_dv, b_att, b_gate,
                  b_o, b_ffn_inp, b_router, b_ids, b_xg, b_gu, b_h, b_y, b_gu_d, b_h_d, b_y_d, b_rows, b_wt, b_rscale, b_src, b_moe, b_msg, b_g, b_gd,
                  b_g_c3, b_gd_c3, b_gain, b_forget, b_arena, b_idx, b_mixq, b_logits, b_prelude,
                  b_slot_tbl, b_gu_sc, b_dn_sc, b_probs_b, b_hit_log, b_miss_log,
                  b_hist_trace, b_u_slots, b_u_rsc, b_u_mask, b_u_count, b_tok_u, b_tok_wt;
    bool verify_mode = false;
    int last_verify_pos0 = 0, last_verify_T = 0;
    IOPool io;

    // ---------------------------------------------------------- SHRT tail-damp & DSpark toggles + cal_dump
    float shrt_tail_damp  = getenv("INK_SHRT_TAIL_DAMP")      ? (float) atof(getenv("INK_SHRT_TAIL_DAMP")) : 4.0f;
    bool  ds_shrt_enable  = !getenv("INK_DSPARK_SHRT")        || atoi(getenv("INK_DSPARK_SHRT")) != 0;
    bool  ds_defer_inject = !getenv("INK_DSPARK_DEFER_INJECT") || atoi(getenv("INK_DSPARK_DEFER_INJECT")) != 0;
    uint64_t skip_moe_mask = 0;
    uint64_t skip_visit_mask = 0;

    bool cal_mode = false;
    struct VisitAudit {
        double sum_attn_rel = 0, sum_moe_rel = 0, sum_cos = 0;
        double sum_top1 = 0, sum_top4 = 0, sum_k85 = 0;
        uint64_t n = 0;
        uint64_t n_route = 0;
    };
    VisitAudit cal_audit[N_SLOT];
    std::vector<uint16_t> cal_emb, cal_pre, cal_p0, cal_p1, cal_fin;

    bool visit_skip_moe(int il) const {
        if (il < 0 || il >= N_SLOT) return false;
        if ((skip_moe_mask >> il) & 1ULL) return true;
        return has_vcfg && (vcfg.skip_flags[il] & ink_spec::VSKIP_MOE) != 0;
    }
    bool visit_skip_all(int il) const {
        if (il < 0 || il >= N_SLOT) return false;
        if ((skip_visit_mask >> il) & 1ULL) return true;
        return has_vcfg && (vcfg.skip_flags[il] & ink_spec::VSKIP_VISIT) != 0;
    }

    // 2-Stage Activation-Weighted SVD LM-Head (T=1..8): strided 512B-coalesced Stage-1 + 1024-bin exact global top-K!
    // Uses (lm_buf, lm_off) so it works identically on BOTH .inkpack and .gguf; sc_override=0.0f gives uncapped DSpark base logits.
    void dispatch_shrt_lm(id<MTLComputeCommandEncoder> e, id<MTLBuffer> xb, size_t xoff, int T,
                          id<MTLBuffer> dst_logits, float sc_override = -1.0f) {
        const float eff_sc = sc_override >= 0.0f ? sc_override : softcap;
        // Stage 0: z[T, R] = x[T, D] @ V_R^T
        {
            struct { int32_t D, R, T; } a = {N_EMBD, shrt_rank, T};
            [e setComputePipelineState:pipe_lit("ink_lm_svd_proj")];
            [e setBytes:&a length:sizeof(a) atIndex:0];
            [e setBuffer:b_shrt_vr offset:0 atIndex:1];
            [e setBuffer:xb offset:xoff atIndex:2];
            [e setBuffer:b_shrt_z offset:0 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((shrt_rank + 3) / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        if (use_concurrent && e == enc) bar();
        // Stage 1: strided U_R @ z -> approx softcapped logits (damped tail kills false-positive spikes!) + 16384 candidates/token
        {
            const float eff_damp = (eff_sc > 0.0f) ? shrt_tail_damp : 0.0f;
            struct { int32_t R, V, V_pad, T; float softcap, tail_damp; } a = {shrt_rank, n_vocab, n_vocab_pad, T, eff_sc, eff_damp};
            [e setComputePipelineState:pipe_lit(T == 1 ? "ink_lm_svd_stage1_q8_t1" : "ink_lm_svd_stage1_q8_batch")];
            [e setBytes:&a length:sizeof(a) atIndex:0];
            [e setBuffer:b_shrt_ur offset:0 atIndex:1];
            [e setBuffer:b_shrt_usc offset:0 atIndex:2];
            [e setBuffer:b_shrt_z offset:0 atIndex:3];
            [e setBuffer:dst_logits offset:0 atIndex:4];
            [e setBuffer:b_shrt_cand_sc offset:0 atIndex:5];
            [e setBuffer:b_shrt_cand_id offset:0 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(256, T == 1 ? 1 : (T + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        if (use_concurrent && e == enc) bar();
        // Stage 1.5: 1024-bin histogram exact global top-K compaction (16384 -> shrt_k)
        {
            struct { int32_t n_cand, K, T; } a = {16384, shrt_k, T};
            [e setComputePipelineState:pipe_lit("ink_lm_shortlist_select")];
            [e setBytes:&a length:sizeof(a) atIndex:0];
            [e setBuffer:b_shrt_cand_sc offset:0 atIndex:1];
            [e setBuffer:b_shrt_cand_id offset:0 atIndex:2];
            [e setBuffer:b_shrt_cands offset:0 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(1, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (use_concurrent && e == enc) bar();
        // Stage 2: Exact indexed Q3_K + softcap on ONLY top-K candidate rows
        {
            struct { int32_t ne00, ne01, K, T, dst_stride; uint64_t nb01; float softcap; } a = {
                N_EMBD, n_vocab, shrt_k, T, n_vocab_pad, ggml_row_size(output.type, N_EMBD), eff_sc
            };
            [e setComputePipelineState:pipe_lit("ink_mv_q3_K_indexed")];
            [e setBytes:&a length:sizeof(a) atIndex:0];
            [e setBuffer:lm_buf offset:lm_off atIndex:1];
            [e setBuffer:xb offset:xoff atIndex:2];
            [e setBuffer:b_shrt_cands offset:0 atIndex:3];
            [e setBuffer:dst_logits offset:0 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((shrt_k + 3) / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        }
    }

    // ---------------------------------------------------------- DSpark (Official DFlash 3-block parallel drafter)
    struct DSparkLayer {
        bool swa = true;
        Wt attn_norm, wq, wk, wv, wo, q_norm, k_norm;
        Wt ffn_norm, gate, up, down;
        Wt ctx_mix, ctx_norm, wk_ctx, wv_ctx, k_ctx_norm;
    };
    bool ds_active = false;
    int  ds_n_layers = 3, ds_ff = 9216, ds_block_size = 8, ds_swa_win = 1025, ds_markov_rank = 256;
    float ds_eps = 1e-6f, ds_rope_base = 1e6f;
    int  ds_rope_neox = 1, ds_pos = 0, ds_last_T = 0;
    int  ds_pend_n = 0, ds_pend_pos0 = 0, ds_pend_stride = 0;
    int  ds_tap_ord[4] = {4, 22, 40, 47};
    std::vector<DSparkLayer> ds_L;
    Wt ds_tok_norm, ds_out_norm, ds_mask_embd, ds_markov_ctx_mix, ds_markov_ctx_norm, ds_joint_proj, ds_joint_proj_b, ds_markov_w2_b;
    id<MTLBuffer> ds_res = nil;
    std::vector<id<MTLBuffer>> ds_kc, ds_vc;
    id<MTLBuffer> b_ds_taps = nil, b_ds_f_rnn = nil, b_ds_ctx = nil, b_ds_cur = nil, b_ds_x = nil,
                  b_ds_q = nil, b_ds_k = nil, b_ds_v = nil, b_ds_att = nil, b_ds_o = nil,
                  b_ds_gate = nil, b_ds_up = nil, b_ds_emb_row = nil;
    id<MTLBuffer> b_ds_ctx_s[3] = {}, b_ds_k_s[3] = {}, b_ds_v_s[3] = {};
    int    ds_fd = -1;
    void * ds_mmap = nullptr;
    size_t ds_mmap_len = 0;
    uint64_t ds_w1_off = 0, ds_w2_off = 0;
    ggml_type ds_w1_type = GGML_TYPE_BF16, ds_w2_type = GGML_TYPE_BF16;
    size_t ds_w1_row = 0, ds_w2_row = 0;
    bool   ds_no_markov = false;
    std::vector<uint8_t>  ds_w2_q4;   // [n_vocab * (R/2)] packed signed int4 (+8 bias), 24.4 MiB RAM (0 SSD faults!)
    std::vector<uint16_t> ds_w2_sc;   // [n_vocab] FP16 per-row scale (0.38 MiB)
    std::vector<uint8_t>  ds_w1_q4;   // [n_vocab * (R/2)] wired int4 markov_w1 (24.4 MiB RAM, kills 3.5 ms SSD page faults!)
    std::vector<uint16_t> ds_w1_sc;   // [n_vocab] FP16 per-row scale (0.38 MiB)
    std::vector<uint16_t> ds_w1_pre;  // hot-16384 exact BF16 rows of markov_w1 (8.0 MiB)
    std::unordered_map<int32_t, std::vector<float>> ds_w1_cache;
    double ds_t_inject = 0.0, ds_t_draft_gpu = 0.0, ds_t_markov = 0.0;
    uint64_t ds_n_drafts = 0;

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = (uint32_t) b << 16;
        float f; memcpy(&f, &u, 4); return f;
    }
    void ds_rmsnorm(id<MTLComputeCommandEncoder> e, id<MTLBuffer> x, size_t xo, const Wt & w, id<MTLBuffer> out, size_t oo, int n, int nrows, float eps_v) {
        struct { int32_t n, nrows; float eps; int32_t has_w, w_rows, o_stride; } a = {n, nrows, eps_v, 1, 1, 0};
        [e setComputePipelineState:pipe_lit("ink_rmsnorm")];
        [e setBytes:&a length:sizeof(a) atIndex:0];
        [e setBuffer:x offset:xo atIndex:1];
        [e setBuffer:ds_res offset:w.off atIndex:2];
        [e setBuffer:out offset:oo atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(nrows, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, ((n + 31) / 32) * 32), 1, 1)];
    }
    void ds_proj(id<MTLComputeCommandEncoder> e, const Wt & w, id<MTLBuffer> xb, int T, id<MTLBuffer> yb) {
        if (T == 1)      mv(e, w.type, w.ne[0], w.ne[1], ds_res, w.off, xb, 0, yb, 0);
        else if (T <= 8) mv_batch_ggml(e, w.type, w.ne[0], w.ne[1], ds_res, w.off, xb, 0, T, yb, 0);
        else             mm(e, w.type, w.ne[0], w.ne[1], ds_res, w.off, xb, 0, T, yb, 0);
    }

    bool load_dspark(const std::string & path, std::string & err) {
        ggml_context * meta = nullptr;
        gguf_init_params gp = {true, &meta};
        gguf_context * g = gguf_init_from_file(path.c_str(), gp);
        if (!g) { err = "cannot read DSpark GGUF " + path; return false; }
        auto u32 = [&](const char * k, uint32_t d = 0) { const int64_t i = gguf_find_key(g, k); return i < 0 ? d : gguf_get_val_u32(g, i); };
        auto f32 = [&](const char * k, float d = 0.0f) { const int64_t i = gguf_find_key(g, k); return i < 0 ? d : gguf_get_val_f32(g, i); };
        ds_n_layers   = (int) u32("dflash.block_count", 3);
        ds_ff         = (int) u32("dflash.feed_forward_length", 9216);
        ds_block_size = (int) u32("dflash.block_size", 8);
        ds_swa_win    = (int) u32("dflash.attention.sliding_window", 1025);
        ds_eps        = f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
        ds_rope_base  = f32("dflash.rope.freq_base", 1e6f);
        if (getenv("INK_DSPARK_ROPE_NEOX")) ds_rope_neox = atoi(getenv("INK_DSPARK_ROPE_NEOX"));
        if (const char * tp = getenv("INK_DSPARK_TAPS")) {
            sscanf(tp, "%d,%d,%d,%d", &ds_tap_ord[0], &ds_tap_ord[1], &ds_tap_ord[2], &ds_tap_ord[3]);
        } else {
            const int64_t tk = gguf_find_key(g, "dflash.target_layers");
            if (tk >= 0 && gguf_get_arr_n(g, tk) == 4) {
                int raw_taps[4] = {5, 23, 41, 48};
                const gguf_type at = gguf_get_arr_type(g, tk);
                if (at == GGUF_TYPE_INT64 || at == GGUF_TYPE_UINT64) {
                    const int64_t * arr = (const int64_t *) gguf_get_arr_data(g, tk);
                    for (int i = 0; i < 4; ++i) raw_taps[i] = (int) arr[i];
                } else {
                    const int32_t * arr = (const int32_t *) gguf_get_arr_data(g, tk);
                    for (int i = 0; i < 4; ++i) raw_taps[i] = (int) arr[i];
                }
                // dflash.target_layers is 1-based ([5,23,41,48] -> 0-based exec_ord [4,22,40,47])
                const bool one_based = (raw_taps[3] >= N_SLOT && raw_taps[0] >= 1);
                for (int i = 0; i < 4; ++i) ds_tap_ord[i] = one_based ? (raw_taps[i] - 1) : raw_taps[i];
            }
        }
        ds_L.resize(ds_n_layers);
        const int64_t swk = gguf_find_key(g, "dflash.attention.sliding_window_pattern");
        if (swk >= 0 && gguf_get_arr_n(g, swk) == (size_t) ds_n_layers) {
            const bool * pat = (const bool *) gguf_get_arr_data(g, swk);
            for (int i = 0; i < ds_n_layers; ++i) ds_L[i].swa = pat[i];
        } else {
            for (int i = 0; i < ds_n_layers; ++i) ds_L[i].swa = (i != 1);
        }

        const size_t data_off = gguf_get_data_offset(g);
        ds_fd = open(path.c_str(), O_RDONLY);
        if (ds_fd < 0) { gguf_free(g); ggml_free(meta); err = "cannot open DSpark " + path; return false; }
        ds_mmap_len = (size_t) lseek(ds_fd, 0, SEEK_END);
        ds_mmap = mmap(nullptr, ds_mmap_len, PROT_READ, MAP_PRIVATE, ds_fd, 0);
        if (ds_mmap == MAP_FAILED) { ds_mmap = nullptr; close(ds_fd); gguf_free(g); ggml_free(meta); err = "mmap DSpark failed"; return false; }

        const bool keep_q8 = getenv("INK_DSPARK_Q8") && atoi(getenv("INK_DSPARK_Q8")) != 0;
        const ggml_type blk_target = keep_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;

        struct DsPend { uint64_t foff; size_t dst; ggml_type src_t, dst_t; size_t src_bytes; int64_t nrows, ncols; int conv; };
        std::vector<DsPend> pend;
        std::map<std::string, Wt> W;
        size_t total = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
            const std::string name = t->name;
            const uint64_t foff = data_off + gguf_get_tensor_offset(g, gguf_find_tensor(g, t->name));
            if (name == "markov_w1.weight") {
                ds_w1_off = foff; ds_w1_type = t->type; ds_markov_rank = (int) t->ne[0];
                ds_w1_row = ggml_row_size(t->type, t->ne[0]);
                continue;
            }
            if (name == "markov_w2.weight") {
                ds_w2_off = foff; ds_w2_type = t->type;
                ds_w2_row = ggml_row_size(t->type, t->ne[0]);
                continue;
            }
            Wt w; w.name = name; w.type = t->type;
            for (int d = 0; d < 4; ++d) w.ne[d] = t->ne[d];
            const size_t src_bytes = ggml_nbytes(t);
            const bool is_blk_mat = (name.rfind("blk.", 0) == 0) &&
                (name.find("attn_q.weight") != std::string::npos || name.find("attn_k.weight") != std::string::npos ||
                 name.find("attn_v.weight") != std::string::npos || name.find("attn_output.weight") != std::string::npos ||
                 name.find("attn_k_ctx.weight") != std::string::npos || name.find("attn_v_ctx.weight") != std::string::npos ||
                 name.find("ffn_gate.weight") != std::string::npos || name.find("ffn_up.weight") != std::string::npos ||
                 name.find("ffn_down.weight") != std::string::npos);
            const bool is_joint = (name == "joint_proj.weight");
            int conv = 0;
            ggml_type dst_t = t->type;
            if (is_blk_mat && t->type != blk_target && (t->ne[0] % 32 == 0)) {
                conv = 2; w.type = blk_target; dst_t = blk_target;
            } else if (is_joint) {
                conv = 2; w.type = GGML_TYPE_Q8_0; dst_t = GGML_TYPE_Q8_0;
            } else if (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16) {
                conv = 3; w.type = GGML_TYPE_F32; dst_t = GGML_TYPE_F32;
            }
            w.nbytes = conv == 2 ? ggml_row_size(dst_t, t->ne[0]) * (size_t) t->ne[1]
                     : (conv == 1 ? (size_t) ggml_nelements(t) * 2
                     : (conv == 3 ? (size_t) ggml_nelements(t) * 4 : src_bytes));
            w.off = total;
            total += (w.nbytes + 255) & ~(size_t) 255;
            pend.push_back({foff, w.off, t->type, dst_t, src_bytes, t->ne[1], t->ne[0], conv});
            W[name] = w;
        }
        ds_res = buf_vm(total, true);
        if (!ds_res) { gguf_free(g); ggml_free(meta); err = "cannot allocate DSpark resident buffer"; return false; }
        for (const auto & pd : pend) {
            const uint8_t * src = (const uint8_t *) ds_mmap + pd.foff;
            uint8_t * dst = (uint8_t *) ds_res.contents + pd.dst;
            if (pd.conv == 0) {
                memcpy(dst, src, pd.src_bytes);
            } else {
                const size_t ne = (size_t) pd.nrows * pd.ncols;
                std::vector<float> tmp(ne);
                if (pd.src_t == GGML_TYPE_F32) memcpy(tmp.data(), src, ne * 4);
                else ggml_get_type_traits(pd.src_t)->to_float(src, tmp.data(), (int64_t) ne);
                if (pd.conv == 2) {
                    ggml_quantize_chunk(pd.dst_t, tmp.data(), dst, 0, pd.nrows, pd.ncols, nullptr);
                } else if (pd.conv == 1) {
                    uint16_t * h = (uint16_t *) dst;
                    for (size_t k = 0; k < ne; ++k) h[k] = ggml_fp32_to_fp16(tmp[k]);
                } else {
                    memcpy(dst, tmp.data(), ne * 4);
                }
            }
        }
        auto get = [&](const std::string & k) -> Wt { auto it = W.find(k); return it == W.end() ? Wt{} : it->second; };
        for (int i = 0; i < ds_n_layers; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";
            auto & l = ds_L[i];
            l.attn_norm  = get(p + "attn_norm.weight");
            l.wq         = get(p + "attn_q.weight");
            l.wk         = get(p + "attn_k.weight");
            l.wv         = get(p + "attn_v.weight");
            l.wo         = get(p + "attn_output.weight");
            l.q_norm     = get(p + "attn_q_norm.weight");
            l.k_norm     = get(p + "attn_k_norm.weight");
            l.ffn_norm   = get(p + "ffn_norm.weight");
            l.gate       = get(p + "ffn_gate.weight");
            l.up         = get(p + "ffn_up.weight");
            l.down       = get(p + "ffn_down.weight");
            l.ctx_mix    = get(p + "ctx_mix.weight");
            l.ctx_norm   = get(p + "ctx_norm.weight");
            l.wk_ctx     = get(p + "attn_k_ctx.weight");
            l.wv_ctx     = get(p + "attn_v_ctx.weight");
            l.k_ctx_norm = get(p + "attn_k_ctx_norm.weight");
        }
        ds_tok_norm        = get("token_embd_norm.weight");
        ds_out_norm        = get("output_norm.weight");
        ds_mask_embd       = get("mask_embd.weight");
        if (!ds_mask_embd.ok()) ds_mask_embd = get("mask_embd");
        if (!ds_mask_embd.ok()) ds_mask_embd = get("dspark_mask_embd.weight");
        ds_markov_ctx_mix  = get("markov_ctx_mix.weight");
        ds_markov_ctx_norm = get("markov_ctx_norm.weight");
        ds_joint_proj      = get("joint_proj.weight");
        ds_joint_proj_b    = get("joint_proj.bias");
        ds_markov_w2_b     = get("markov_w2.bias");
        // Verify all required DSpark tensors loaded cleanly (catches silent offset-0 mismatches!)
        {
            int missing = 0;
            auto req = [&](const char * lbl, const Wt & wt) {
                if (!wt.ok()) { fprintf(stderr, "ink: DSpark WARNING missing tensor %s!\n", lbl); missing++; }
            };
            req("token_embd_norm.weight", ds_tok_norm);
            req("output_norm.weight",     ds_out_norm);
            req("mask_embd",              ds_mask_embd);
            req("markov_ctx_mix.weight",  ds_markov_ctx_mix);
            req("markov_ctx_norm.weight", ds_markov_ctx_norm);
            req("joint_proj.weight",      ds_joint_proj);
            req("joint_proj.bias",        ds_joint_proj_b);
            req("markov_w2.bias",         ds_markov_w2_b);
            for (int i = 0; i < ds_n_layers; ++i) {
                const auto & l = ds_L[i];
                req("blk.attn_norm", l.attn_norm); req("blk.wq", l.wq); req("blk.wk", l.wk); req("blk.wv", l.wv); req("blk.wo", l.wo);
                req("blk.q_norm", l.q_norm); req("blk.k_norm", l.k_norm); req("blk.ffn_norm", l.ffn_norm);
                req("blk.gate", l.gate); req("blk.up", l.up); req("blk.down", l.down);
                req("blk.ctx_mix", l.ctx_mix); req("blk.ctx_norm", l.ctx_norm);
                req("blk.wk_ctx", l.wk_ctx); req("blk.wv_ctx", l.wv_ctx); req("blk.k_ctx_norm", l.k_ctx_norm);
            }
            if (missing > 0) {
                fprintf(stderr, "ink: DSpark had %d missing tensors; available tensors in GGUF:\n", missing);
                for (const auto & kv : W) fprintf(stderr, "  - %s\n", kv.first.c_str());
            }
        }

        ds_kc.resize(ds_n_layers); ds_vc.resize(ds_n_layers);
        for (int i = 0; i < ds_n_layers; ++i) {
            ds_kc[i] = buf_vm((size_t) opt.n_ctx * KV_W * 2, false);
            ds_vc[i] = buf_vm((size_t) opt.n_ctx * KV_W * 2, false);
        }
        b_ds_taps    = buf((size_t) 4 * UB * N_EMBD * 4);
        b_ds_f_rnn   = buf((size_t) N_EMBD * 4);
        b_ds_ctx     = buf((size_t) UB * N_EMBD * 4);
        b_ds_cur     = buf((size_t) 8 * N_EMBD * 4);
        b_ds_x       = buf((size_t) 8 * N_EMBD * 4);
        b_ds_q       = buf((size_t) 8 * N_Q * 4);
        b_ds_k       = buf((size_t) std::max(UB, 8) * KV_W * 4);
        b_ds_v       = buf((size_t) std::max(UB, 8) * KV_W * 4);
        b_ds_att     = buf((size_t) 8 * N_Q * 4);
        b_ds_o       = buf((size_t) 8 * N_EMBD * 4);
        b_ds_gate    = buf((size_t) 8 * ds_ff * 4);
        b_ds_up      = buf((size_t) 8 * ds_ff * 4);
        b_ds_emb_row = buf(emb_row);
        for (int i = 0; i < 3; ++i) {
            b_ds_ctx_s[i] = buf((size_t) 8 * N_EMBD * 4);
            b_ds_k_s[i]   = buf((size_t) 8 * KV_W * 4);
            b_ds_v_s[i]   = buf((size_t) 8 * KV_W * 4);
        }

        ds_no_markov = getenv("INK_DSPARK_NO_MARKOV") && atoi(getenv("INK_DSPARK_NO_MARKOV")) != 0;
        if (!ds_no_markov && ds_w2_off > 0 && ds_markov_rank > 0) {
            // Quantize markov_w2 (200k x 256 BF16 = 97.7 MiB) into wired int4 (24.8 MiB) -> 0 SSD faults!
            const int R = ds_markov_rank;
            const int half_R = R / 2;
            ds_w2_q4.resize((size_t) n_vocab * half_R);
            ds_w2_sc.resize((size_t) n_vocab);
            const uint8_t * w2_src = (const uint8_t *) ds_mmap + ds_w2_off;
            for (int v = 0; v < n_vocab; ++v) {
                const uint16_t * row = (const uint16_t *)(w2_src + (uint64_t) v * ds_w2_row);
                float amax = 0.0f;
                float tmp[256];
                for (int r = 0; r < R; ++r) { tmp[r] = bf16_to_f32(row[r]); amax = fmaxf(amax, fabsf(tmp[r])); }
                const float sc = amax > 0.0f ? (amax / 7.0f) : 0.0f;
                const uint16_t sc_h = ggml_fp32_to_fp16(sc);
                const float sc_q = ggml_fp16_to_fp32(sc_h);
                ds_w2_sc[v] = sc_h;
                const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
                uint8_t * dst = ds_w2_q4.data() + (size_t) v * half_R;
                for (int j = 0; j < half_R; ++j) {
                    int q0 = (int) lroundf(tmp[2 * j + 0] * inv); q0 = std::max(-7, std::min(7, q0));
                    int q1 = (int) lroundf(tmp[2 * j + 1] * inv); q1 = std::max(-7, std::min(7, q1));
                    dst[j] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
                }
            }
            // Preload hot-16384 exact BF16 rows of markov_w1 (8.0 MiB) + quantize all 200k rows to wired int4 (24.8 MiB -> 0 SSD faults!)
            const int n_pre = std::min(16384, n_vocab);
            ds_w1_pre.resize((size_t) n_pre * R);
            memcpy(ds_w1_pre.data(), (const uint8_t *) ds_mmap + ds_w1_off, (size_t) n_pre * ds_w1_row);
            if (ds_w1_off > 0) {
                ds_w1_q4.resize((size_t) n_vocab * half_R);
                ds_w1_sc.resize((size_t) n_vocab);
                const uint8_t * w1_src = (const uint8_t *) ds_mmap + ds_w1_off;
                for (int v = 0; v < n_vocab; ++v) {
                    const uint16_t * row = (const uint16_t *)(w1_src + (uint64_t) v * ds_w1_row);
                    float amax = 0.0f, tmp[256];
                    for (int r = 0; r < R; ++r) { tmp[r] = bf16_to_f32(row[r]); amax = fmaxf(amax, fabsf(tmp[r])); }
                    const float sc = amax > 0.0f ? (amax / 7.0f) : 0.0f;
                    const uint16_t sc_h = ggml_fp32_to_fp16(sc);
                    const float sc_q = ggml_fp16_to_fp32(sc_h);
                    ds_w1_sc[v] = sc_h;
                    const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
                    uint8_t * dst = ds_w1_q4.data() + (size_t) v * half_R;
                    for (int j = 0; j < half_R; ++j) {
                        int q0 = (int) lroundf(tmp[2 * j + 0] * inv); q0 = std::max(-7, std::min(7, q0));
                        int q1 = (int) lroundf(tmp[2 * j + 1] * inv); q1 = std::max(-7, std::min(7, q1));
                        dst[j] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
                    }
                }
            }
        }

        ds_active = true;
        ds_pos = 0;
        if (opt.verbose) {
            const double w2_mib = (ds_w2_q4.size() + ds_w2_sc.size() * 2 + ds_w1_q4.size() + ds_w1_sc.size() * 2 + ds_w1_pre.size() * 2) / 1048576.0;
            fprintf(stderr, "ink: loaded DSpark %s (%d blocks %s, wired %.1f MiB + markov_ram %.1f MiB, taps=[%d,%d,%d,%d], neox=%d, no_markov=%d)\n",
                    path.c_str(), ds_n_layers, ggml_type_name(blk_target), total / 1048576.0, w2_mib,
                    ds_tap_ord[0], ds_tap_ord[1], ds_tap_ord[2], ds_tap_ord[3], ds_rope_neox, (int) ds_no_markov);
        }
        gguf_free(g);
        ggml_free(meta);
        return true;
    }

    static inline float fp16_u16_to_f32(uint16_t h) {
#if INK_ARM_NEON_FP16
        __fp16 v; memcpy(&v, &h, 2); return (float) v;
#else
        return ggml_fp16_to_fp32(h);
#endif
    }
    static inline void ds_quant_q8_blocks(const float * src, int n_blk, int8_t * dst_q, float * dst_d) {
        for (int b = 0; b < n_blk; ++b) {
            const float * xb = src + (size_t) b * 32;
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) amax = fmaxf(amax, fabsf(xb[k]));
            const float sc  = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv = sc > 0.0f ? (127.0f / amax) : 0.0f;
            dst_d[b] = sc;
            int8_t * dst = dst_q + (size_t) b * 32;
            for (int k = 0; k < 32; ++k) {
                int v = (int) lroundf(xb[k] * inv);
                dst[k] = (int8_t)(v < -127 ? -127 : (v > 127 ? 127 : v));
            }
        }
    }
    static inline float ds_q8_dot_range(const uint8_t * rp, int b0, int b1, const int8_t * xq, const float * xd) {
        float s = 0.0f;
        for (int b = b0; b < b1; ++b) {
            const uint8_t * bp = rp + (size_t) b * 34;
            uint16_t dh; memcpy(&dh, bp, 2);
            const int8_t * wq  = (const int8_t *)(bp + 2);
            const int8_t * xqb = xq + (size_t)(b - b0) * 32;
#if INK_ARM_NEON_FP16 && defined(__ARM_FEATURE_DOTPROD)
            int32x4_t acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wq),      vld1q_s8(xqb));
            acc           = vdotq_s32(acc,            vld1q_s8(wq + 16), vld1q_s8(xqb + 16));
            const int32_t isum = vaddvq_s32(acc);
#else
            int32_t isum = 0;
            for (int k = 0; k < 32; ++k) isum += (int32_t) wq[k] * (int32_t) xqb[k];
#endif
            s += fp16_u16_to_f32(dh) * xd[b - b0] * (float) isum;
        }
        return s;
    }

    // Encode DSpark context KV + f_rnn injection into an active encoder (for n_tok <= 8 runs all 3 layers in parallel with 5 barriers!)
    void encode_dspark_inject(id<MTLComputeCommandEncoder> e, int n_tok, int pos0, int tap_stride) {
        if (n_tok <= 8 && ds_n_layers <= 3) {
            // Stage 1: f_rnn + all 3 layers' ctx_mix concurrently
            struct { int32_t D, n_taps, T, tap_stride; float eps; } ma = {N_EMBD, 4, n_tok, tap_stride, ds_eps};
            [e setComputePipelineState:pipe_lit("ink_dspark_ctx_mix")];
            [e setBytes:&ma length:sizeof(ma) atIndex:0];
            [e setBuffer:b_ds_taps offset:0 atIndex:1];
            if (ds_markov_ctx_mix.ok()) {
                [e setBuffer:ds_res offset:ds_markov_ctx_mix.off atIndex:2];
                [e setBuffer:ds_res offset:ds_markov_ctx_norm.off atIndex:3];
                [e setBuffer:b_ds_ctx offset:0 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            for (int il = 0; il < ds_n_layers; ++il) {
                const auto & l = ds_L[il];
                [e setBuffer:ds_res offset:l.ctx_mix.off atIndex:2];
                [e setBuffer:ds_res offset:l.ctx_norm.off atIndex:3];
                [e setBuffer:b_ds_ctx_s[il] offset:0 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (use_concurrent && e == enc) bar();
            // Stage 2: copy f_rnn + all 3 layers' wk_ctx & wv_ctx concurrently
            if (ds_markov_ctx_mix.ok()) {
                copy(e, b_ds_ctx, (size_t)(n_tok - 1) * N_EMBD * 4, b_ds_f_rnn, 0, N_EMBD);
            }
            for (int il = 0; il < ds_n_layers; ++il) {
                const auto & l = ds_L[il];
                ds_proj(e, l.wk_ctx, b_ds_ctx_s[il], n_tok, b_ds_k_s[il]);
                ds_proj(e, l.wv_ctx, b_ds_ctx_s[il], n_tok, b_ds_v_s[il]);
            }
            if (use_concurrent && e == enc) bar();
            // Stage 3: k_ctx_norm across all 3 layers
            for (int il = 0; il < ds_n_layers; ++il) {
                ds_rmsnorm(e, b_ds_k_s[il], 0, ds_L[il].k_ctx_norm, b_ds_k_s[il], 0, HEAD_DIM, n_tok * N_HEAD_KV, ds_eps);
            }
            if (use_concurrent && e == enc) bar();
            // Stage 4: RoPE on K across all 3 layers
            {
                struct { int32_t n_heads, head_dim, pos0, T; float freq_base; int32_t neox; } ra =
                    {N_HEAD_KV, HEAD_DIM, pos0, n_tok, ds_rope_base, ds_rope_neox};
                [e setComputePipelineState:pipe_lit("ink_dspark_rope")];
                [e setBytes:&ra length:sizeof(ra) atIndex:0];
                for (int il = 0; il < ds_n_layers; ++il) {
                    [e setBuffer:b_ds_k_s[il] offset:0 atIndex:1];
                    [e dispatchThreadgroups:MTLSizeMake(N_HEAD_KV, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(HEAD_DIM / 2, 1, 1)];
                }
            }
            if (use_concurrent && e == enc) bar();
            // Stage 5: KV store across all 3 layers
            {
                struct { int32_t width, cell0, ring, T; } ka = {KV_W, pos0, 0, n_tok};
                [e setComputePipelineState:pipe_lit("ink_kv_store")];
                [e setBytes:&ka length:sizeof(ka) atIndex:0];
                for (int il = 0; il < ds_n_layers; ++il) {
                    [e setBuffer:b_ds_k_s[il] offset:0 atIndex:1];
                    [e setBuffer:b_ds_v_s[il] offset:0 atIndex:2];
                    [e setBuffer:ds_kc[il] offset:0 atIndex:3];
                    [e setBuffer:ds_vc[il] offset:0 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(KV_W, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            if (use_concurrent && e == enc) bar();
            return;
        }
        // Large n_tok (prefill): sequential across layers reusing UB-sized b_ds_ctx/b_ds_k/b_ds_v
        if (ds_markov_ctx_mix.ok()) {
            struct { int32_t D, n_taps, T, tap_stride; float eps; } ma = {N_EMBD, 4, n_tok, tap_stride, ds_eps};
            [e setComputePipelineState:pipe_lit("ink_dspark_ctx_mix")];
            [e setBytes:&ma length:sizeof(ma) atIndex:0];
            [e setBuffer:b_ds_taps offset:0 atIndex:1];
            [e setBuffer:ds_res offset:ds_markov_ctx_mix.off atIndex:2];
            [e setBuffer:ds_res offset:ds_markov_ctx_norm.off atIndex:3];
            [e setBuffer:b_ds_ctx offset:0 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (use_concurrent && e == enc) bar();
            copy(e, b_ds_ctx, (size_t)(n_tok - 1) * N_EMBD * 4, b_ds_f_rnn, 0, N_EMBD);
            if (use_concurrent && e == enc) bar();
        }
        for (int il = 0; il < ds_n_layers; ++il) {
            const auto & l = ds_L[il];
            struct { int32_t D, n_taps, T, tap_stride; float eps; } ma = {N_EMBD, 4, n_tok, tap_stride, ds_eps};
            [e setComputePipelineState:pipe_lit("ink_dspark_ctx_mix")];
            [e setBytes:&ma length:sizeof(ma) atIndex:0];
            [e setBuffer:b_ds_taps offset:0 atIndex:1];
            [e setBuffer:ds_res offset:l.ctx_mix.off atIndex:2];
            [e setBuffer:ds_res offset:l.ctx_norm.off atIndex:3];
            [e setBuffer:b_ds_ctx offset:0 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (use_concurrent && e == enc) bar();
            ds_proj(e, l.wk_ctx, b_ds_ctx, n_tok, b_ds_k);
            ds_proj(e, l.wv_ctx, b_ds_ctx, n_tok, b_ds_v);
            if (use_concurrent && e == enc) bar();
            ds_rmsnorm(e, b_ds_k, 0, l.k_ctx_norm, b_ds_k, 0, HEAD_DIM, n_tok * N_HEAD_KV, ds_eps);
            if (use_concurrent && e == enc) bar();
            {
                struct { int32_t n_heads, head_dim, pos0, T; float freq_base; int32_t neox; } ra =
                    {N_HEAD_KV, HEAD_DIM, pos0, n_tok, ds_rope_base, ds_rope_neox};
                [e setComputePipelineState:pipe_lit("ink_dspark_rope")];
                [e setBytes:&ra length:sizeof(ra) atIndex:0];
                [e setBuffer:b_ds_k offset:0 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(N_HEAD_KV, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(HEAD_DIM / 2, 1, 1)];
            }
            if (use_concurrent && e == enc) bar();
            {
                struct { int32_t width, cell0, ring, T; } ka = {KV_W, pos0, 0, n_tok};
                [e setComputePipelineState:pipe_lit("ink_kv_store")];
                [e setBytes:&ka length:sizeof(ka) atIndex:0];
                [e setBuffer:b_ds_k offset:0 atIndex:1];
                [e setBuffer:b_ds_v offset:0 atIndex:2];
                [e setBuffer:ds_kc[il] offset:0 atIndex:3];
                [e setBuffer:ds_vc[il] offset:0 atIndex:4];
                [e dispatchThreads:MTLSizeMake(KV_W, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (use_concurrent && e == enc) bar();
        }
    }

    // Standalone inject for large prefill ubatches
    void dspark_inject(int n_tok, int pos0) {
        if (!ds_active || n_tok <= 0) return;
        const double t0 = now_s();
        const int tap_stride = std::max(n_tok, ds_last_T);
        begin();
        encode_dspark_inject(enc, n_tok, pos0, tap_stride);
        end_wait();
        ds_pos = pos0 + n_tok;
        ds_pend_n = 0;
        ds_t_inject += (now_s() - t0);
    }

    int dspark_draft(int32_t anchor_tok, int K_draft, int32_t * out_tokens) {
        if (!ds_active || K_draft < 1) return 0;
        K_draft = std::min(K_draft, ds_block_size - 1);
        const int B = K_draft + 1;
        const int pos_anchor = ds_pend_n > 0 ? (ds_pend_pos0 + ds_pend_n) : ds_pos;

        // 1. Fetch anchor embedding row (.inkpack zero-syscall mmap OR hot preload / cache / fd_emb)
        const double tg0 = now_s();
        {
            uint8_t * dst = (uint8_t *) b_ds_emb_row.contents;
            if (is_pack && pack_mmap) {
                const uint8_t * emb_base = (const uint8_t *) pack_mmap + emb_off;
                const int32_t tok = std::max(0, std::min(n_vocab - 1, anchor_tok));
                memcpy(dst, emb_base + (uint64_t) tok * emb_row, emb_row);
            } else {
                const int n_pre = emb_row > 0 ? (int)(emb_preload.size() / emb_row) : 0;
                if (anchor_tok >= 0 && anchor_tok < n_pre) {
                    memcpy(dst, emb_preload.data() + (size_t) anchor_tok * emb_row, emb_row);
                } else {
                    auto it = emb_cache.find(anchor_tok);
                    if (it != emb_cache.end()) memcpy(dst, it->second.data(), emb_row);
                    else if (pread(fd_emb, dst, emb_row, (off_t)(emb_off + (uint64_t) anchor_tok * emb_row)) != (ssize_t) emb_row) return 0;
                }
            }
        }
        // 2. Single Metal CB: fused pending inject (0 extra sync!) + anchor embed/masks -> 3 DSpark layers -> uncapped LM-head
        begin();
        if (ds_pend_n > 0) {
            encode_dspark_inject(enc, ds_pend_n, ds_pend_pos0, ds_pend_stride);
            ds_pos = ds_pend_pos0 + ds_pend_n;
            ds_pend_n = 0;
        }
        {
            int32_t n = N_EMBD;
            [enc setComputePipelineState:pipe_lit("ink_embed_iq4xs")];
            [enc setBuffer:b_ds_emb_row offset:0 atIndex:0];
            [enc setBytes:&n length:4 atIndex:1];
            [enc setBuffer:b_ds_cur offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N_EMBD / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(144, 1, 1)];
            bar();
            if (ds_tok_norm.ok()) {
                ds_rmsnorm(enc, b_ds_cur, 0, ds_tok_norm, b_ds_cur, 0, N_EMBD, 1, ds_eps);
            }
            copy(enc, ds_res, ds_mask_embd.off, b_ds_cur, (size_t) N_EMBD * 4, K_draft * N_EMBD);
            bar();
        }
        for (int il = 0; il < ds_n_layers; ++il) {
            const auto & l = ds_L[il];
            ds_rmsnorm(enc, b_ds_cur, 0, l.attn_norm, b_ds_x, 0, N_EMBD, B, ds_eps);
            bar();
            ds_proj(enc, l.wq, b_ds_x, B, b_ds_q);
            ds_proj(enc, l.wk, b_ds_x, B, b_ds_k);
            ds_proj(enc, l.wv, b_ds_x, B, b_ds_v);
            bar();
            ds_rmsnorm(enc, b_ds_q, 0, l.q_norm, b_ds_q, 0, HEAD_DIM, B * N_HEAD, ds_eps);
            ds_rmsnorm(enc, b_ds_k, 0, l.k_norm, b_ds_k, 0, HEAD_DIM, B * N_HEAD_KV, ds_eps);
            bar();
            {
                struct { int32_t n_heads, head_dim, pos0, T; float freq_base; int32_t neox; } raq =
                    {N_HEAD, HEAD_DIM, pos_anchor, B, ds_rope_base, ds_rope_neox};
                [enc setComputePipelineState:pipe_lit("ink_dspark_rope")];
                [enc setBytes:&raq length:sizeof(raq) atIndex:0];
                [enc setBuffer:b_ds_q offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(N_HEAD, B, 1) threadsPerThreadgroup:MTLSizeMake(HEAD_DIM / 2, 1, 1)];

                struct { int32_t n_heads, head_dim, pos0, T; float freq_base; int32_t neox; } rak =
                    {N_HEAD_KV, HEAD_DIM, pos_anchor, B, ds_rope_base, ds_rope_neox};
                [enc setBytes:&rak length:sizeof(rak) atIndex:0];
                [enc setBuffer:b_ds_k offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(N_HEAD_KV, B, 1) threadsPerThreadgroup:MTLSizeMake(HEAD_DIM / 2, 1, 1)];
            }
            bar();
            {
                const int k_start = l.swa ? std::max(0, pos_anchor - (ds_swa_win - 1)) : 0;
                struct { int32_t n_heads, n_kv_heads, head_dim, k_start, pos_anchor, B; float scale; } aa =
                    {N_HEAD, N_HEAD_KV, HEAD_DIM, k_start, pos_anchor, B, 1.0f / sqrtf((float) HEAD_DIM)};
                [enc setComputePipelineState:pipe_lit("ink_dspark_attn")];
                [enc setBytes:&aa length:sizeof(aa) atIndex:0];
                [enc setBuffer:b_ds_q offset:0 atIndex:1];
                [enc setBuffer:ds_kc[il] offset:0 atIndex:2];
                [enc setBuffer:ds_vc[il] offset:0 atIndex:3];
                [enc setBuffer:b_ds_k offset:0 atIndex:4];
                [enc setBuffer:b_ds_v offset:0 atIndex:5];
                [enc setBuffer:b_ds_att offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N_HEAD, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            bar();
            ds_proj(enc, l.wo, b_ds_att, B, b_ds_o);
            bar();
            ew(enc, "ink_add", {B * N_EMBD, 0, 0, 0, 0}, {b_ds_cur, b_ds_o, b_ds_cur});
            bar();
            ds_rmsnorm(enc, b_ds_cur, 0, l.ffn_norm, b_ds_x, 0, N_EMBD, B, ds_eps);
            bar();
            ds_proj(enc, l.gate, b_ds_x, B, b_ds_gate);
            ds_proj(enc, l.up,   b_ds_x, B, b_ds_up);
            bar();
            ew(enc, "ink_silu_mul", {B * ds_ff, 0, 0, 0, 0}, {b_ds_gate, b_ds_up, b_ds_gate});
            bar();
            ds_proj(enc, l.down, b_ds_gate, B, b_ds_o);
            bar();
            ew(enc, "ink_add", {B * N_EMBD, 0, 0, 0, 0}, {b_ds_cur, b_ds_o, b_ds_cur});
            bar();
        }
        ds_rmsnorm(enc, b_ds_cur, 0, ds_out_norm, b_ds_x, 0, N_EMBD, B, ds_eps);
        bar();
        // Uncapped base LM-head logits on draft slots [1..K_draft] (written into b_logits[0..K_draft-1])
        const bool ds_use_shrt = (ds_shrt_enable && shrt_ok && shrt_enabled && output.type == GGML_TYPE_Q3_K);
        if (ds_use_shrt) {
            dispatch_shrt_lm(enc, b_ds_x, (size_t) N_EMBD * 4, K_draft, b_logits, 0.0f);
        } else {
            mv_batch_ggml(enc, output.type, output.ne[0], output.ne[1], lm_buf, lm_off, b_ds_x, (size_t) N_EMBD * 4, K_draft, b_logits, 0, 0.0f, n_vocab_pad);
        }
        end_wait();
        const double tg1 = now_s();
        ds_t_draft_gpu += (tg1 - tg0);

        // 3. 4-P-core Split Markov RNN head (reads static 90% of joint_proj ONCE across all K_draft slots -> <0.6 ms!)
        const bool use_shrt_cands = ds_use_shrt;
        const int32_t * shrt_ids = use_shrt_cands ? (const int32_t *) b_shrt_cands.contents : nullptr;
        if (ds_no_markov) {
            for (int i = 0; i < K_draft; ++i) {
                const float * base_lg = (const float *) b_logits.contents + (size_t) i * n_vocab_pad;
                int best_tok = 0; float best_sc = -1e30f;
                if (use_shrt_cands) {
                    const int32_t * cp = shrt_ids + (size_t) i * shrt_k;
                    for (int ci = 0; ci < shrt_k; ++ci) {
                        const int v = cp[ci];
                        if (v >= 0 && v < n_vocab && base_lg[v] > best_sc) { best_sc = base_lg[v]; best_tok = v; }
                    }
                } else {
                    for (int v = 0; v < n_vocab; ++v) if (base_lg[v] > best_sc) { best_sc = base_lg[v]; best_tok = v; }
                }
                out_tokens[i] = best_tok;
            }
            ds_t_markov += (now_s() - tg1);
            ds_n_drafts++;
            return K_draft;
        }

        ensure_cpu_pool();
        cpu_pool.begin_active();

        const int R = ds_markov_rank;
        const int half_R = R / 2;
        const int n_out = 3 * R;
        const int n_joint = 2 * R + 2 * N_EMBD;
        const int nb_dyn = (2 * R) / 32;
        const int nb_hid = N_EMBD / 32;
        const float * f_rnn   = (const float *) b_ds_f_rnn.contents;
        const float * hid_all = (const float *) b_ds_x.contents;
        const uint8_t * jp_base = (const uint8_t *) ds_res.contents + ds_joint_proj.off;
        const size_t    jp_row_b = ggml_row_size(GGML_TYPE_Q8_0, n_joint);
        const float   * jp_b = ds_joint_proj_b.ok() ? (const float *)((const uint8_t *) ds_res.contents + ds_joint_proj_b.off) : nullptr;
        const float   * w2_b = ds_markov_w2_b.ok()  ? (const float *)((const uint8_t *) ds_res.contents + ds_markov_w2_b.off)  : nullptr;
        const uint8_t * w1_base = (const uint8_t *) ds_mmap + ds_w1_off;
        const int n_w1_pre = (int)(ds_w1_pre.size() / std::max(1, R));

        // 3a. Pre-quantize f_rnn & hid_all[1..K_draft] and compute 90% static joint_proj ONCE across 4 P-cores!
        std::vector<int8_t> frnn_q8(N_EMBD), hid_q8((size_t) K_draft * N_EMBD), dyn_q8(2 * R);
        std::vector<float>  frnn_d8(nb_hid), hid_d8((size_t) K_draft * nb_hid), dyn_d8(nb_dyn);
        ds_quant_q8_blocks(f_rnn, nb_hid, frnn_q8.data(), frnn_d8.data());
        for (int i = 0; i < K_draft; ++i) {
            ds_quant_q8_blocks(hid_all + (size_t)(i + 1) * N_EMBD, nb_hid,
                               hid_q8.data() + (size_t) i * N_EMBD, hid_d8.data() + (size_t) i * nb_hid);
        }
        std::vector<float> base_joint((size_t) K_draft * n_out, 0.0f);
        cpu_pool.parallel_for([&](int tid, int nt) {
            const int o0 = (tid * n_out) / nt;
            const int o1 = ((tid + 1) * n_out) / nt;
            for (int o = o0; o < o1; ++o) {
                const uint8_t * rp = jp_base + (size_t) o * jp_row_b;
                const float s_frnn = (jp_b ? jp_b[o] : 0.0f)
                                   + ds_q8_dot_range(rp, nb_dyn + nb_hid, nb_dyn + 2 * nb_hid, frnn_q8.data(), frnn_d8.data());
                float s_hid[8] = {};
                for (int b = nb_dyn; b < nb_dyn + nb_hid; ++b) {
                    const uint8_t * bp = rp + (size_t) b * 34;
                    uint16_t dh; memcpy(&dh, bp, 2);
                    const float wd = fp16_u16_to_f32(dh);
                    const int8_t * wq = (const int8_t *)(bp + 2);
                    const int bl = b - nb_dyn;
#if INK_ARM_NEON_FP16 && defined(__ARM_FEATURE_DOTPROD)
                    int8x16_t w0 = vld1q_s8(wq), w1 = vld1q_s8(wq + 16);
                    for (int i = 0; i < K_draft; ++i) {
                        const int8_t * xqb = hid_q8.data() + ((size_t) i * nb_hid + bl) * 32;
                        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xqb));
                        acc           = vdotq_s32(acc,            w1, vld1q_s8(xqb + 16));
                        s_hid[i] += wd * hid_d8[(size_t) i * nb_hid + bl] * (float) vaddvq_s32(acc);
                    }
#else
                    for (int i = 0; i < K_draft; ++i) {
                        const int8_t * xqb = hid_q8.data() + ((size_t) i * nb_hid + bl) * 32;
                        int32_t isum = 0;
                        for (int k = 0; k < 32; ++k) isum += (int32_t) wq[k] * (int32_t) xqb[k];
                        s_hid[i] += wd * hid_d8[(size_t) i * nb_hid + bl] * (float) isum;
                    }
#endif
                }
                for (int i = 0; i < K_draft; ++i) base_joint[(size_t) i * n_out + o] = s_frnn + s_hid[i];
            }
        });

        std::vector<float> state(R, 0.0f), dyn_in(2 * R, 0.0f), joint_out(n_out, 0.0f), markov(R, 0.0f);
        std::vector<int32_t> fallback_cands;
        fallback_cands.reserve(2048);

        int32_t prev = std::max(0, std::min(n_vocab - 1, anchor_tok));
        for (int i = 0; i < K_draft; ++i) {
            memcpy(dyn_in.data(), state.data(), (size_t) R * 4);
            float * w1_dst = dyn_in.data() + R;
            if (prev < n_w1_pre) {
                const uint16_t * w1r = ds_w1_pre.data() + (size_t) prev * R;
                for (int r = 0; r < R; ++r) w1_dst[r] = bf16_to_f32(w1r[r]);
            } else if (!ds_w1_q4.empty()) {
                const uint8_t * qp = ds_w1_q4.data() + (size_t) prev * half_R;
                const float sc = fp16_u16_to_f32(ds_w1_sc[prev]);
                for (int j = 0; j < half_R; ++j) {
                    const uint8_t b = qp[j];
                    w1_dst[2 * j + 0] = sc * (float)((int)(b & 0x0F) - 8);
                    w1_dst[2 * j + 1] = sc * (float)((int)(b >> 4)   - 8);
                }
            } else {
                auto it = ds_w1_cache.find(prev);
                if (it != ds_w1_cache.end()) {
                    memcpy(w1_dst, it->second.data(), (size_t) R * 4);
                } else {
                    const uint16_t * w1r = (const uint16_t *)(w1_base + (uint64_t) prev * ds_w1_row);
                    std::vector<float> tmp(R);
                    for (int r = 0; r < R; ++r) { tmp[r] = bf16_to_f32(w1r[r]); w1_dst[r] = tmp[r]; }
                    if (ds_w1_cache.size() < 8192) ds_w1_cache.emplace(prev, std::move(tmp));
                }
            }
            ds_quant_q8_blocks(dyn_in.data(), nb_dyn, dyn_q8.data(), dyn_d8.data());

            // 3b. Dynamic 10% of joint_proj (0.42 MiB L2-hot!) across 4 P-cores (~0.02 ms)
            const float * bj = base_joint.data() + (size_t) i * n_out;
            cpu_pool.parallel_for([&](int tid, int nt) {
                const int o0 = (tid * n_out) / nt;
                const int o1 = ((tid + 1) * n_out) / nt;
                for (int o = o0; o < o1; ++o) {
                    const uint8_t * rp = jp_base + (size_t) o * jp_row_b;
                    joint_out[o] = bj[o] + ds_q8_dot_range(rp, 0, nb_dyn, dyn_q8.data(), dyn_d8.data());
                }
            });
            for (int r = 0; r < R; ++r) {
                const float g = 1.0f / (1.0f + expf(-joint_out[r]));
                const float c = tanhf(joint_out[R + r]);
                state[r]  = g * state[r] + (1.0f - g) * c;
                markov[r] = tanhf(joint_out[2 * R + r]);
            }

            // 3c. Quantize markov[256] once for NEON SDOT against wired int4 markov_w2
            float m_amax = 0.0f;
            for (int r = 0; r < R; ++r) m_amax = fmaxf(m_amax, fabsf(markov[r]));
            const float m_sc  = m_amax > 0.0f ? (m_amax / 127.0f) : 0.0f;
            const float m_inv = m_sc > 0.0f ? (127.0f / m_amax) : 0.0f;
            alignas(16) int8_t m_q8_even[128], m_q8_odd[128];
            int32_t m_sum_even = 0, m_sum_odd = 0;
            for (int j = 0; j < half_R; ++j) {
                int v0 = (int) lroundf(markov[2 * j + 0] * m_inv); v0 = std::max(-127, std::min(127, v0));
                int v1 = (int) lroundf(markov[2 * j + 1] * m_inv); v1 = std::max(-127, std::min(127, v1));
                m_q8_even[j] = (int8_t) v0; m_sum_even += v0;
                m_q8_odd[j]  = (int8_t) v1; m_sum_odd  += v1;
            }
            const int32_t m_bias8 = 8 * (m_sum_even + m_sum_odd);

            const float * base_lg = (const float *) b_logits.contents + (size_t) i * n_vocab_pad;
            const int32_t * cand_ptr = nullptr;
            int n_cand = 0;
            if (use_shrt_cands) {
                cand_ptr = shrt_ids + (size_t) i * shrt_k;
                n_cand   = shrt_k;
            } else {
                // Fast O(V) 4-P-core threshold filter (~0.10 ms vs 1.2 ms partial_sort!)
                float t_max[8] = {-1e30f,-1e30f,-1e30f,-1e30f,-1e30f,-1e30f,-1e30f,-1e30f};
                cpu_pool.parallel_for([&](int tid, int nt) {
                    const int v0 = (tid * n_vocab) / nt, v1 = ((tid + 1) * n_vocab) / nt;
                    float mx = -1e30f;
                    for (int v = v0; v < v1; ++v) if (base_lg[v] > mx) mx = base_lg[v];
                    t_max[tid] = mx;
                });
                float g_max = -1e30f;
                for (int t = 0; t < cpu_pool.num_threads(); ++t) if (t_max[t] > g_max) g_max = t_max[t];
                const float thresh = g_max - 11.0f;
                fallback_cands.clear();
                for (int v = 0; v < n_vocab; ++v) {
                    if (base_lg[v] >= thresh) {
                        fallback_cands.push_back(v);
                        if (fallback_cands.size() >= 2048) break;
                    }
                }
                if (fallback_cands.empty()) fallback_cands.push_back(0);
                cand_ptr = fallback_cands.data();
                n_cand   = (int) fallback_cands.size();
            }

            // 3d. Parallel 4-P-core markov_w2 int4 SDOT scoring (~0.04 ms/slot!)
            float   t_best_sc[8];
            int32_t t_best_tok[8];
            for (int t = 0; t < 8; ++t) { t_best_sc[t] = -1e30f; t_best_tok[t] = 0; }
            cpu_pool.parallel_for([&](int tid, int nt) {
                const int c0 = (tid * n_cand) / nt;
                const int c1 = ((tid + 1) * n_cand) / nt;
                float bsc = -1e30f;
                int32_t btk = 0;
                for (int ci = c0; ci < c1; ++ci) {
                    const int v = cand_ptr[ci];
                    if (v < 0 || v >= n_vocab) continue;
                    const uint8_t * qp = ds_w2_q4.data() + (size_t) v * half_R;
#if INK_ARM_NEON_FP16 && defined(__ARM_FEATURE_DOTPROD)
                    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
                    int32x4_t acc = vdupq_n_s32(0);
                    for (int j = 0; j < half_R; j += 16) {
                        uint8x16_t b = vld1q_u8(qp + j);
                        int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(b, mask0f));
                        int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(b, 4));
                        acc = vdotq_s32(acc, lo, vld1q_s8(m_q8_even + j));
                        acc = vdotq_s32(acc, hi, vld1q_s8(m_q8_odd  + j));
                    }
                    const int32_t isum = vaddvq_s32(acc) - m_bias8;
#else
                    int32_t isum = -m_bias8;
                    for (int j = 0; j < half_R; ++j) {
                        isum += (int32_t)(qp[j] & 0x0F) * (int32_t) m_q8_even[j] + (int32_t)(qp[j] >> 4) * (int32_t) m_q8_odd[j];
                    }
#endif
                    const float bias = (w2_b ? w2_b[v] : 0.0f) + fp16_u16_to_f32(ds_w2_sc[v]) * m_sc * (float) isum;
                    const float sc = base_lg[v] + bias;
                    if (sc > bsc) { bsc = sc; btk = v; }
                }
                t_best_sc[tid]  = bsc;
                t_best_tok[tid] = btk;
            });
            int best_tok = t_best_tok[0];
            float best_sc = t_best_sc[0];
            for (int t = 1; t < cpu_pool.num_threads(); ++t) {
                if (t_best_sc[t] > best_sc) { best_sc = t_best_sc[t]; best_tok = t_best_tok[t]; }
            }
            prev = best_tok;
            out_tokens[i] = best_tok;
        }
        cpu_pool.end_active();
        ds_t_markov += (now_s() - tg1);
        ds_n_drafts++;
        return K_draft;
    }

    // ---------------------------------------------------------- metal helpers
    id<MTLBuffer> buf(size_t bytes) { return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]; }
    id<MTLBuffer> buf_vm(size_t bytes, bool lock) {
        const size_t pg = getpagesize();
        bytes = (bytes + pg - 1) / pg * pg;
        void * p = nullptr;
        if (posix_memalign(&p, pg, bytes) != 0) return nil;
        memset(p, 0, bytes);
        if (lock && opt.mlock) mlock(p, bytes);
        return [dev newBufferWithBytesNoCopy:p length:bytes options:MTLResourceStorageModeShared deallocator:^(void * ptr, NSUInteger) { free(ptr); }];
    }
    id<MTLComputePipelineState> pipe_lit(const char * fn) {
        auto it = pso_lit.find(fn);
        if (it != pso_lit.end()) return it->second;
        id<MTLComputePipelineState> p = pipe(std::string(fn));
        pso_lit[fn] = p;
        return p;
    }
    id<MTLComputePipelineState> pipe_mv(ggml_type t, int nsg, bool mod4, const std::string & suffix) {
        const int ti = (int) t;
        const int m4 = mod4 ? 1 : 0;
        if (ti >= 0 && ti < GGML_TYPE_COUNT && nsg >= 0 && nsg <= 8) {
            if (pso_mv_fast[ti][nsg][m4]) return pso_mv_fast[ti][nsg][m4];
            id<MTLComputePipelineState> p = pipe(std::string("kernel_mul_mv_") + ggml_type_name(t) + "_f32" + suffix, 1, nsg);
            pso_mv_fast[ti][nsg][m4] = p;
            return p;
        }
        return pipe(std::string("kernel_mul_mv_") + ggml_type_name(t) + "_f32" + suffix, 1, nsg);
    }
    id<MTLComputePipelineState> pipe(const std::string & fn, int kind = 0, int nsg = 0, bool bci = false, bool bco = false) {
        const std::string key = fn + "#" + std::to_string(kind) + "#" + std::to_string(nsg) + "#" + std::to_string(bci) + std::to_string(bco);
        auto it = pso.find(key);
        if (it != pso.end()) return it->second;
        NSError * e = nil;
        id<MTLFunction> f;
        NSString * name = [NSString stringWithUTF8String:fn.c_str()];
        if (kind == 1) {            // ggml mat-vec
            MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
            int16_t v_nsg = (int16_t) nsg, one = 1; bool v_split = false;
            [cv setConstantValue:&v_nsg type:MTLDataTypeShort atIndex:FC_MUL_MV + 0];
            [cv setConstantValue:&one type:MTLDataTypeShort atIndex:FC_MUL_MV + 2];
            [cv setConstantValue:&one type:MTLDataTypeShort atIndex:FC_MUL_MV + 3];
            [cv setConstantValue:&one type:MTLDataTypeShort atIndex:FC_MUL_MV + 4];
            [cv setConstantValue:&v_split type:MTLDataTypeBool atIndex:FC_MUL_MV + 5];
            f = [lib newFunctionWithName:name constantValues:cv error:&e];
        } else if (kind == 2) {     // ggml mat-mat
            MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
            int16_t one = 1;
            [cv setConstantValue:&bci type:MTLDataTypeBool atIndex:FC_MUL_MM + 0];
            [cv setConstantValue:&bco type:MTLDataTypeBool atIndex:FC_MUL_MM + 1];
            for (int i = 2; i <= 5; ++i) [cv setConstantValue:&one type:MTLDataTypeShort atIndex:FC_MUL_MM + i];
            f = [lib newFunctionWithName:name constantValues:cv error:&e];
        } else {
            f = [lib newFunctionWithName:name];
        }
        if (!f) { fprintf(stderr, "ink: missing kernel %s %s\n", fn.c_str(), e ? e.localizedDescription.UTF8String : ""); abort(); }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
        if (!p) { fprintf(stderr, "ink: pipeline %s: %s\n", fn.c_str(), e.localizedDescription.UTF8String); abort(); }
        pso[key] = p;
        return p;
    }

    struct MV { int nsg, nr0; size_t smem; bool row_grid; std::string suffix; };
    MV mv_params(ggml_type t, int64_t ne00) {
        MV p = mv_params_default(t, ne00);
        auto it = tune.find(t);
        if (it != tune.end()) {
            p.nr0 = it->second.first; p.nsg = it->second.second;
            if (t == GGML_TYPE_Q8_0) p.smem = 32 * 4 * p.nr0;
        }
        return p;
    }
    MV mv_params_default(ggml_type t, int64_t ne00) {
        switch (t) {
            case GGML_TYPE_F32:    return {std::min(4, (int) (ne00 + 127) / 128), 2, 32 * 4 * 2, true, ne00 % 4 == 0 ? "_4" : ""};
            case GGML_TYPE_F16:    return {std::min(4, (int) (ne00 + 127) / 128), 2, 32 * 4 * 2, true, ne00 % 4 == 0 ? "_4" : ""};
            case GGML_TYPE_Q8_0:   return {4, 2, 32 * 4 * 2, true, ""};
            case GGML_TYPE_Q4_0:   return {2, 4, 0, false, ""};
            case GGML_TYPE_Q2_0:   return {2, 8, 0, false, ""};
            case GGML_TYPE_Q2_K:   return {2, 4, 0, false, ""};
            case GGML_TYPE_Q3_K:   return {2, 2, 0, false, ""};
            case GGML_TYPE_NVFP4:  return {2, 2, 0, false, ""};
            case GGML_TYPE_Q4_K:   return {2, 2, 0, false, ""};
            case GGML_TYPE_Q5_K:   return {2, 1, 0, false, ""};
            case GGML_TYPE_Q6_K:   return {2, 2, 0, false, ""};
            case GGML_TYPE_IQ1_S:  return {2, 4, 0, false, ""};
            case GGML_TYPE_IQ2_XXS:return {2, 4, 256 * 8 + 128, false, ""};
            case GGML_TYPE_IQ2_XS: return {2, 4, 512 * 8 + 128, false, ""};
            case GGML_TYPE_IQ2_S:  return {2, 4, 0, false, ""};
            case GGML_TYPE_IQ3_XXS:return {2, 4, 256 * 4 + 128, false, ""};
            case GGML_TYPE_IQ4_XS: return {2, 2, 32 * 4, false, ""};
            default: fprintf(stderr, "ink: no mat-vec for %s\n", ggml_type_name(t)); abort();
        }
    }
    static size_t pad16(size_t x) { return (x + 15) & ~(size_t) 15; }

    // y[ne01] = W . x[ne00]   (one token)
    void mv(id<MTLComputeCommandEncoder> enc, ggml_type t, int64_t ne00, int64_t ne01,
            id<MTLBuffer> wb, size_t woff, id<MTLBuffer> xb, size_t xoff, id<MTLBuffer> yb, size_t yoff) {
        MV p = mv_params(t, ne00);
        struct {
            int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03;
            int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
            int32_t ne0, ne1, nr0; int16_t r2, r3;
        } a;
        const size_t row = ggml_row_size(t, ne00);
        a.ne00 = (int32_t) ne00; a.ne01 = (int32_t) ne01; a.ne02 = 1;
        a.nb00 = ggml_type_size(t); a.nb01 = row; a.nb02 = row * ne01; a.nb03 = a.nb02;
        a.ne10 = (int32_t) ne00; a.ne11 = 1; a.ne12 = 1;
        a.nb10 = 4; a.nb11 = 4 * ne00; a.nb12 = a.nb11; a.nb13 = a.nb11;
        a.ne0 = (int32_t) ne01; a.ne1 = 1; a.nr0 = p.nr0; a.r2 = 1; a.r3 = 1;
        [enc setComputePipelineState:pipe_mv(t, p.nsg, (ne00 % 4) == 0, p.suffix)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:wb offset:woff atIndex:1];
        [enc setBuffer:xb offset:xoff atIndex:2];
        [enc setBuffer:yb offset:yoff atIndex:3];
        if (p.smem) [enc setThreadgroupMemoryLength:pad16(p.smem) atIndex:0];
        const int64_t ng = p.row_grid ? (ne01 + p.nr0 - 1) / p.nr0 : (ne01 + p.nr0 * p.nsg - 1) / (p.nr0 * p.nsg);
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, p.nsg, 1)];
    }
    // Y[T][ne01] = X[T][ne00] . W^T   (T tokens; custom BN=64 Q4_K GEMM for T>=64, else ggml 64x32)
    void mm(id<MTLComputeCommandEncoder> enc, ggml_type t, int64_t ne00, int64_t ne01, id<MTLBuffer> wb, size_t woff,
            id<MTLBuffer> xb, size_t xoff, int T, id<MTLBuffer> yb, size_t yoff) {
        if (t == GGML_TYPE_Q4_K && use_mm_q4k_bn64 && T >= 64 && (ne00 % 256) == 0 && (ne01 % 64) == 0) {
            struct { int32_t ne00, ne01, T; uint64_t nb01; } aq = {
                (int32_t) ne00, (int32_t) ne01, T, ggml_row_size(t, ne00)
            };
            [enc setComputePipelineState:pipe_lit("ink_mm_q4_K_f32")];
            [enc setBytes:&aq length:sizeof(aq) atIndex:0];
            [enc setBuffer:wb offset:woff atIndex:1];
            [enc setBuffer:xb offset:xoff atIndex:2];
            [enc setBuffer:yb offset:yoff atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((T + 63) / 64, ne01 / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return;
        }
        struct {
            int32_t ne00, ne02; uint64_t nb01, nb02, nb03;
            int32_t ne12; uint64_t nb10, nb11, nb12, nb13;
            int32_t ne0, ne1; int16_t r2, r3;
        } a;
        const size_t row = ggml_row_size(t, ne00);
        a.ne00 = (int32_t) ne00; a.ne02 = 1; a.nb01 = row; a.nb02 = row * ne01; a.nb03 = a.nb02;
        a.ne12 = 1; a.nb10 = 4; a.nb11 = 4 * ne00; a.nb12 = a.nb11 * T; a.nb13 = a.nb12;
        a.ne0 = (int32_t) ne01; a.ne1 = T; a.r2 = 1; a.r3 = 1;
        const bool bci = ne00 % 32 != 0, bco = ne01 % 64 != 0 || T % 32 != 0;
        [enc setComputePipelineState:pipe(std::string("kernel_mul_mm_") + ggml_type_name(t) + "_f32", 2, 0, bci, bco)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:wb offset:woff atIndex:1];
        [enc setBuffer:xb offset:xoff atIndex:2];
        [enc setBuffer:yb offset:yoff atIndex:3];
        [enc setThreadgroupMemoryLength:(bco ? 8192 : 6144) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((T + 31) / 32, (ne01 + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    // ggml mv with ne1 = T (Q4_0, Q4_K, Q8_0, Q3_K, F16 use zero-spill batched kernels reading W ONCE for T <= 8!)
    void mv_batch_ggml(id<MTLComputeCommandEncoder> enc, ggml_type t, int64_t ne00, int64_t ne01,
                       id<MTLBuffer> wb, size_t woff, id<MTLBuffer> xb, size_t xoff, int T, id<MTLBuffer> yb, size_t yoff,
                       float q3k_softcap = 0.0f, int32_t q3k_dst_stride = 0) {
        if (t == GGML_TYPE_Q4_0 && T <= 8) {
            struct { int32_t ne00, ne01, T; uint64_t nb01; } a = {(int32_t) ne00, (int32_t) ne01, T, ggml_row_size(t, ne00)};
            if (T == 2) {
                [enc setComputePipelineState:pipe_lit("ink_mv_q4_0_batch_t2")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:wb offset:woff atIndex:1]; [enc setBuffer:xb offset:xoff atIndex:2]; [enc setBuffer:yb offset:yoff atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ne01 + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            } else if (T <= 4) {
                [enc setComputePipelineState:pipe_lit("ink_mv_q4_0_batch")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:wb offset:woff atIndex:1]; [enc setBuffer:xb offset:xoff atIndex:2]; [enc setBuffer:yb offset:yoff atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ne01 + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            } else {
                [enc setComputePipelineState:pipe_lit("ink_mv_q4_0_batch_t8")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:wb offset:woff atIndex:1]; [enc setBuffer:xb offset:xoff atIndex:2]; [enc setBuffer:yb offset:yoff atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ne01 + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            return;
        }
        if (t == GGML_TYPE_Q4_K && T <= 8) {
            struct { int32_t ne00, ne01, T; uint64_t nb01; } a = {(int32_t) ne00, (int32_t) ne01, T, ggml_row_size(t, ne00)};
            if (T == 2) {
                [enc setComputePipelineState:pipe_lit("ink_mv_q4_K_batch_t2")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:wb offset:woff atIndex:1]; [enc setBuffer:xb offset:xoff atIndex:2]; [enc setBuffer:yb offset:yoff atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ne01 + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            } else {
                [enc setComputePipelineState:pipe_lit("ink_mv_q4_K_batch")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:wb offset:woff atIndex:1]; [enc setBuffer:xb offset:xoff atIndex:2]; [enc setBuffer:yb offset:yoff atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ne01 + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            return;
        }
        if (t == GGML_TYPE_Q8_0 && T <= 8) {
            struct { int32_t ne00, ne01, T; uint64_t nb01; } a = {(int32_t) ne00, (int32_t) ne01, T, ggml_row_size(t, ne00)};
            [enc setComputePipelineState:pipe_lit("ink_mv_q8_0_batch")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:wb offset:woff atIndex:1]; [enc setBuffer:xb offset:xoff atIndex:2]; [enc setBuffer:yb offset:yoff atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ne01 + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return;
        }
        if (t == GGML_TYPE_Q3_K && T <= 8) {
            struct { int32_t ne00, ne01, T, dst_stride; uint64_t nb01; float softcap; } a =
                {(int32_t) ne00, (int32_t) ne01, T, q3k_dst_stride > 0 ? q3k_dst_stride : (int32_t) ne01, ggml_row_size(t, ne00), q3k_softcap};
            if (T == 2) {
                [enc setComputePipelineState:pipe_lit("ink_mv_q3_K_batch_t2")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:wb offset:woff atIndex:1]; [enc setBuffer:xb offset:xoff atIndex:2]; [enc setBuffer:yb offset:yoff atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ne01 + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            } else {
                [enc setComputePipelineState:pipe_lit("ink_mv_q3_K_batch")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:wb offset:woff atIndex:1]; [enc setBuffer:xb offset:xoff atIndex:2]; [enc setBuffer:yb offset:yoff atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ne01 + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            return;
        }
        if (t == GGML_TYPE_F16 && T <= 8 && (ne00 % 4 == 0)) {
            struct { int32_t ne00, ne01, T; uint64_t nb01; } a = {(int32_t) ne00, (int32_t) ne01, T, ggml_row_size(t, ne00)};
            [enc setComputePipelineState:pipe_lit("ink_mv_f16_batch")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:wb offset:woff atIndex:1]; [enc setBuffer:xb offset:xoff atIndex:2]; [enc setBuffer:yb offset:yoff atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ne01 + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return;
        }
        MV p = mv_params(t, ne00);
        struct {
            int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03;
            int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
            int32_t ne0, ne1, nr0; int16_t r2, r3;
        } a;
        const size_t row = ggml_row_size(t, ne00);
        a.ne00 = (int32_t) ne00; a.ne01 = (int32_t) ne01; a.ne02 = 1;
        a.nb00 = ggml_type_size(t); a.nb01 = row; a.nb02 = row * ne01; a.nb03 = a.nb02;
        a.ne10 = (int32_t) ne00; a.ne11 = T; a.ne12 = 1;
        a.nb10 = 4; a.nb11 = 4 * ne00; a.nb12 = a.nb11 * T; a.nb13 = a.nb12;
        a.ne0 = (int32_t) ne01; a.ne1 = T; a.nr0 = p.nr0; a.r2 = 1; a.r3 = 1;
        [enc setComputePipelineState:pipe_mv(t, p.nsg, (ne00 % 4) == 0, p.suffix)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:wb offset:woff atIndex:1];
        [enc setBuffer:xb offset:xoff atIndex:2];
        [enc setBuffer:yb offset:yoff atIndex:3];
        if (p.smem) [enc setThreadgroupMemoryLength:pad16(p.smem) atIndex:0];
        const int64_t ng = p.row_grid ? (ne01 + p.nr0 - 1) / p.nr0 : (ne01 + p.nr0 * p.nsg - 1) / (p.nr0 * p.nsg);
        [enc dispatchThreadgroups:MTLSizeMake(ng, T, 1) threadsPerThreadgroup:MTLSizeMake(32, p.nsg, 1)];
    }
    // T == 1: mat-vec, T <= 8: fast batched mv, else mat-mat
    void proj(id<MTLComputeCommandEncoder> enc, const Wt & w, id<MTLBuffer> xb, int T, id<MTLBuffer> yb) {
        if (T == 1)      mv(enc, w.type, w.ne[0], w.ne[1], res, w.off, xb, 0, yb, 0);
        else if (T <= 8) mv_batch_ggml(enc, w.type, w.ne[0], w.ne[1], res, w.off, xb, 0, T, yb, 0);
        else             mm(enc, w.type, w.ne[0], w.ne[1], res, w.off, xb, 0, T, yb, 0);
    }
    // decode experts: dst[slot][ne01] = bank[ids[slot]] . src1[slot % ne11]
    void mv_id(id<MTLComputeCommandEncoder> enc, ggml_type t, int64_t ne00, int64_t ne01, id<MTLBuffer> bank, size_t boff,
               size_t stride, id<MTLBuffer> x, int ne11, id<MTLBuffer> dst, int n_ids, size_t ids_off = 0) {
        MV p = mv_params(t, ne00);
        struct {
            int32_t nei0, nei1; uint64_t nbi1;
            int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02;
            int32_t ne10, ne11, ne12, ne13; uint64_t nb10, nb11, nb12;
            int32_t ne0, ne1; uint64_t nb1; int32_t nr0;
        } a;
        a.nei0 = n_ids; a.nei1 = 1; a.nbi1 = 4 * n_ids;
        a.ne00 = (int32_t) ne00; a.ne01 = (int32_t) ne01; a.ne02 = 1;
        a.nb00 = ggml_type_size(t); a.nb01 = ggml_row_size(t, ne00); a.nb02 = stride;
        a.ne10 = (int32_t) ne00; a.ne11 = ne11; a.ne12 = 1; a.ne13 = 1;
        a.nb10 = 4; a.nb11 = 4 * ne00; a.nb12 = 4 * ne00 * ne11;
        a.ne0 = (int32_t) ne01; a.ne1 = n_ids; a.nb1 = 4 * ne01; a.nr0 = p.nr0;
        [enc setComputePipelineState:pipe(std::string("kernel_mul_mv_id_") + ggml_type_name(t) + "_f32" + p.suffix, 1, p.nsg)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:bank offset:boff atIndex:1];
        [enc setBuffer:x offset:0 atIndex:2];
        [enc setBuffer:dst offset:0 atIndex:3];
        [enc setBuffer:b_ids offset:ids_off atIndex:4];
        if (p.smem) [enc setThreadgroupMemoryLength:pad16(p.smem) atIndex:0];
        const int64_t ng = p.row_grid ? (ne01 + p.nr0 - 1) / p.nr0 : (ne01 + p.nr0 * p.nsg - 1) / (p.nr0 * p.nsg);
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1, n_ids) threadsPerThreadgroup:MTLSizeMake(32, p.nsg, 1)];
    }

    struct EW { int32_t n; float f0, f1; int32_t i0, i1; };
    void ew(id<MTLComputeCommandEncoder> enc, const char * fn, EW a, std::initializer_list<id<MTLBuffer>> bufs,
            std::initializer_list<size_t> offs = {}) {
        [enc setComputePipelineState:pipe_lit(fn)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        int i = 1; auto o = offs.begin();
        for (auto b : bufs) { [enc setBuffer:b offset:(o != offs.end() ? *o++ : 0) atIndex:i++]; }
        [enc dispatchThreads:MTLSizeMake(a.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(a.n, 256), 1, 1)];
    }
    void copy(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, size_t yo, int n) {
        ew(enc, "ink_copy", {n, 0, 0, 0, 0}, {x, y}, {xo, yo});
    }
    void rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, size_t xo, const Wt * w, int w_rows, id<MTLBuffer> out, size_t oo,
                 int n, int nrows, float e, int o_stride = 0) {
        struct { int32_t n, nrows; float eps; int32_t has_w, w_rows, o_stride; } a = {n, nrows, e, w ? 1 : 0, w_rows, o_stride};
        [enc setComputePipelineState:pipe_lit("ink_rmsnorm")];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:x offset:xo atIndex:1];
        [enc setBuffer:(w ? res : x) offset:(w ? w->off : 0) atIndex:2];
        [enc setBuffer:out offset:oo atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, ((n + 31) / 32) * 32), 1, 1)];
    }
    void l2clip(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const Wt * s, int s_rows, int n, int nrows, float t) {
        struct { int32_t n, nrows; float eps; int32_t has_w, w_rows, o_stride; } a = {n, nrows, t, s ? 1 : 0, s_rows, 0};
        [enc setComputePipelineState:pipe_lit("ink_l2clip")];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:(s ? res : x) offset:(s ? s->off : 0) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nrows, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(128, ((n + 31) / 32) * 32), 1, 1)];
    }
    void conv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> cur, const Wt & w, id<MTLBuffer> dyn, int n_heads, int slot, int off,
              int C, int T, id<MTLBuffer> out) {
        if (verify_mode && b_hist_trace) {
            struct { int32_t C, off, n_heads; float norm; int32_t T, ch_total, slot, n_slot; } a =
                {C, off, n_heads, 1.0f / sqrtf((n_heads ? 2.0f : 1.0f) * N_CONV + 1.0f), T, N_CH, slot, N_SLOT};
            [enc setComputePipelineState:pipe_lit("ink_conv_trace")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:cur offset:0 atIndex:1];
            [enc setBuffer:res offset:w.off atIndex:2];
            [enc setBuffer:(dyn ? dyn : cur) offset:0 atIndex:3];
            [enc setBuffer:hist offset:0 atIndex:4];
            [enc setBuffer:out offset:0 atIndex:5];
            [enc setBuffer:b_hist_trace offset:0 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        struct { int32_t C, off, n_heads; float norm; int32_t T, ch_total; } a =
            {C, off, n_heads, 1.0f / sqrtf((n_heads ? 2.0f : 1.0f) * N_CONV + 1.0f), T, N_CH};
        [enc setComputePipelineState:pipe_lit("ink_conv")];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:cur offset:0 atIndex:1];
        [enc setBuffer:res offset:w.off atIndex:2];
        [enc setBuffer:(dyn ? dyn : cur) offset:0 atIndex:3];
        [enc setBuffer:hist offset:(size_t) slot * N_CH * 3 * 4 atIndex:4];
        [enc setBuffer:out offset:0 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // out[q][T][n] = mix over arena rows idx with queries (qbuf, qoff)
    void mix(id<MTLComputeCommandEncoder> enc, const std::vector<int> & idx, id<MTLBuffer> qbuf, size_t qoff, int nq, int T,
             id<MTLBuffer> out, size_t idx_slot) {
        (void) idx_slot;
        int32_t ip[16] = {};
        for (size_t i = 0; i < idx.size(); ++i) ip[i] = idx[i];
        struct { int32_t n_states, n_embd, n_query; float scale; int32_t T, ub; } a =
            {(int32_t) idx.size(), N_EMBD, nq, 1.0f / sqrtf((float) N_EMBD), T, UB};
        [enc setComputePipelineState:pipe_lit("ink_mix")];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:b_arena offset:0 atIndex:1];
        [enc setBytes:ip length:sizeof(ip) atIndex:2];
        [enc setBuffer:qbuf offset:qoff atIndex:3];
        [enc setBuffer:out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nq, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // ---------------------------------------------------------- loading
    id<MTLBuffer> buf_nocopy_or_copy(uint8_t * ptr, size_t len, bool mlock_it) {
        const size_t pg = inkpack::PAGE_ALIGN;
        const size_t aligned = (len + pg - 1) / pg * pg;
        if (aligned == 0) return buf(16);
        madvise(ptr, aligned, MADV_WILLNEED);
        if (mlock_it) mlock(ptr, aligned);
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:ptr length:aligned options:MTLResourceStorageModeShared deallocator:nil];
        if (b) return b;
        // Fallback: copy into buf_vm if zero-copy mmap binding is unavailable
        b = buf_vm(aligned, mlock_it);
        if (b) memcpy(b.contents, ptr, len);
        return b;
    }

    bool load_shrt_from_bytes(const uint8_t * data, size_t size, const char * src_label) {
        if (size < sizeof(inkpack::ShrtHeader)) return false;
        inkpack::ShrtHeader sh{};
        memcpy(&sh, data, sizeof(sh));
        if (sh.magic != inkpack::TAG_SHRT || sh.version != 1u || sh.mode != 1u ||
            sh.rank == 0 || (sh.rank % 16) != 0 || sh.rank > 128 || sh.n_vocab_pad < (uint32_t) n_vocab) {
            fprintf(stderr, "ink: SHRT unsupported header (%s: magic=0x%x v=%u mode=%u rank=%u nvp=%u)\n",
                    src_label, sh.magic, sh.version, sh.mode, sh.rank, sh.n_vocab_pad);
            return false;
        }
        const size_t vr_bytes  = (size_t) sh.rank * N_EMBD * 2;
        const size_t ur_bytes  = (size_t) sh.n_vocab_pad * sh.rank;
        const size_t usc_bytes = (size_t) sh.n_vocab_pad * 2;
        if (sh.v_off + vr_bytes > size || sh.u_off + ur_bytes > size || sh.u_sc_off + usc_bytes > size) {
            fprintf(stderr, "ink: SHRT truncated (%s)\n", src_label);
            return false;
        }
        b_shrt_vr  = buf(vr_bytes);  memcpy(b_shrt_vr.contents,  data + sh.v_off,    vr_bytes);
        b_shrt_ur  = buf(ur_bytes);  memcpy(b_shrt_ur.contents,  data + sh.u_off,    ur_bytes);
        b_shrt_usc = buf(usc_bytes); memcpy(b_shrt_usc.contents, data + sh.u_sc_off, usc_bytes);
        shrt_rank = (int) sh.rank;
        int want_k = getenv("INK_SHRT_K") ? atoi(getenv("INK_SHRT_K")) : (int) sh.default_K;
        shrt_k = std::max(256, std::min(16384, want_k));
        b_shrt_z       = buf(8 * 128 * 4);
        b_shrt_cand_sc = buf((size_t) 8 * 16384 * 4);
        b_shrt_cand_id = buf((size_t) 8 * 16384 * 4);
        b_shrt_cands   = buf((size_t) 8 * shrt_k * 4);
        shrt_ok = true;
        if (opt.verbose) {
            fprintf(stderr, "ink: SHRT SVD_Q8 loaded (%s): rank=%d K=%d nvp=%u (%.1f MiB)\n",
                    src_label, shrt_rank, shrt_k, sh.n_vocab_pad, (vr_bytes + ur_bytes + usc_bytes) / 1048576.0);
        }
        return true;
    }

    bool load_shrt_file(const char * path) {
        FILE * fp = fopen(path, "rb");
        if (!fp) { fprintf(stderr, "ink: cannot open INK_SHRT_PATH=%s\n", path); return false; }
        fseek(fp, 0, SEEK_END);
        const size_t sz = (size_t) ftell(fp);
        fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> tmp(sz);
        const bool ok = (fread(tmp.data(), 1, sz, fp) == sz);
        fclose(fp);
        return ok && load_shrt_from_bytes(tmp.data(), sz, path);
    }

    bool load_vcfg_from_bytes(const uint8_t * data, size_t size, const char * src_label) {
        if (size < sizeof(inkpack::VcfgSection)) return false;
        inkpack::VcfgSection vc{};
        memcpy(&vc, data, sizeof(vc));
        if (vc.magic != inkpack::TAG_VCFG || vc.version != 1u || vc.n_visits != N_SLOT) {
            fprintf(stderr, "ink: VCFG unsupported header (%s: magic=0x%x v=%u n=%u)\n",
                    src_label, vc.magic, vc.version, vc.n_visits);
            return false;
        }
        vcfg = vc;
        has_vcfg = true;
        if (vc.flags & 1u) res_top_p = true;
        if (opt.verbose) fprintf(stderr, "ink: VCFG per-visit budgets loaded (%s, flags=0x%x)\n", src_label, vc.flags);
        return true;
    }

    bool load_vcfg_file(const char * path) {
        FILE * fp = fopen(path, "rb");
        if (!fp) { fprintf(stderr, "ink: cannot open INK_VCFG_PATH=%s\n", path); return false; }
        fseek(fp, 0, SEEK_END);
        const size_t sz = (size_t) ftell(fp);
        fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> tmp(sz);
        const bool ok = (fread(tmp.data(), 1, sz, fp) == sz);
        fclose(fp);
        return ok && load_vcfg_from_bytes(tmp.data(), sz, path);
    }

    bool load_inkpack(std::string & err) {
        const double t0 = now_s();
        fd = open(opt.model.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open .inkpack " + opt.model; return false; }
        struct stat sb;
        if (fstat(fd, &sb) != 0 || sb.st_size < (off_t) sizeof(inkpack::InkPackHeader)) {
            err = "invalid .inkpack file size"; return false;
        }
        pack_mmap_size = (size_t) sb.st_size;
        pack_mmap = mmap(nullptr, pack_mmap_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        if (pack_mmap == MAP_FAILED) { pack_mmap = nullptr; err = "mmap failed for .inkpack"; return false; }

        const inkpack::InkPackHeader * hdr = (const inkpack::InkPackHeader *) pack_mmap;
        if (hdr->magic != inkpack::MAGIC || hdr->version != inkpack::VERSION) {
            err = "unsupported .inkpack magic/version"; return false;
        }
        if (hdr->n_embd != N_EMBD || hdr->n_phys != N_PHYS || hdr->core_start != CORE_START ||
            hdr->core_end != CORE_END || hdr->n_passes != N_PASSES) {
            err = ".inkpack shape mismatch"; return false;
        }
        is_pack = true;
        n_ff = (int) hdr->n_ff;
        if (n_ff <= 0 || n_ff > N_FF || (n_ff % 128) != 0) {
            err = ".inkpack unsupported n_ff (must be multiple of 128 <= 1152)"; return false;
        }
        eps = hdr->eps; qk_clip = hdr->qk_clip; rel_clip = hdr->rel_clip;
        log_alpha = hdr->log_alpha; log_floor = (int) hdr->log_floor; rel_extent = (int) hdr->rel_extent;
        situ_beta = hdr->situ_beta; situ_lambda = hdr->situ_lambda;
        w_scale = hdr->w_scale; softcap = hdr->softcap;
        n_vocab = (int) hdr->n_vocab; n_vocab_pad = (int) hdr->n_vocab_pad;
        emb_off = hdr->emb_off; emb_row = hdr->emb_row_bytes;

        const bool pack_mlock = getenv("INK_PACK_MLOCK") && atoi(getenv("INK_PACK_MLOCK")) != 0;
        uint8_t * base = (uint8_t *) pack_mmap;
        res      = buf_nocopy_or_copy(base + hdr->res_off, hdr->res_size, pack_mlock);
        moe_bank = buf_nocopy_or_copy(base + hdr->moe_off, hdr->moe_size, pack_mlock);
        lm_buf   = buf_nocopy_or_copy(base + hdr->lm_off,  hdr->lm_size,  pack_mlock);
        lm_off   = 0;
        if (!res || !moe_bank || !lm_buf) { err = "failed to bind .inkpack Metal buffers"; return false; }
        if (hdr->emb_size > 0) madvise(base + hdr->emb_off, hdr->emb_size, MADV_RANDOM);

        // Parse RESIDENT_DENSE tensor directory
        std::map<std::string, Wt> W;
        const inkpack::TensorEntry * tdir = (const inkpack::TensorEntry *)(base + hdr->tensor_dir_off);
        for (uint32_t i = 0; i < hdr->n_tensors; ++i) {
            Wt w;
            w.name = std::string(tdir[i].name);
            w.type = (ggml_type) tdir[i].ggml_type;
            for (int d = 0; d < 4; ++d) w.ne[d] = tdir[i].ne[d];
            w.off    = (size_t) tdir[i].off;
            w.nbytes = (size_t) tdir[i].nbytes;
            W[w.name] = w;
        }
        auto get = [&](const std::string & n, bool req = true) -> Wt {
            auto it = W.find(n);
            if (it == W.end()) { if (req) fprintf(stderr, "inkpack: missing %s\n", n.c_str()); return Wt(); }
            return it->second;
        };
        auto bn = [](int il, const std::string & s) { return "blk." + std::to_string(il) + "." + s; };

        tok_norm         = get("token_embd_norm.weight");
        output_norm      = get("output_norm.weight");
        output_res_query = get("output_res_query.weight");
        output.name   = "output.weight";
        output.type   = (ggml_type) hdr->lm_ggml_type;
        output.ne[0]  = N_EMBD; output.ne[1] = n_vocab_pad; output.ne[2] = 1; output.ne[3] = 1;
        output.off    = 0;
        output.nbytes = (size_t) hdr->lm_size;

        L.resize(N_PHYS);
        const char * ctrl[4] = {"q", "k", "v", "ffn"};
        int tot_exp = 0;
        for (int il = 0; il < N_PHYS; ++il) {
            Layer & l = L[il];
            l.swa    = ((hdr->swa_mask & (1u << il)) != 0);
            l.extent = l.swa ? N_SWA : rel_extent;
            l.qgr_has_kv = ((hdr->qgr_has_kv_mask & (1u << il)) != 0);
            l.attn_qgr   = get(bn(il, "attn_qgr.weight"), false);
            if (!l.attn_qgr.ok()) {
                l.wq = get(bn(il, "attn_q.weight"));
                l.wgate = get(bn(il, "attn_gate.weight"));
                l.rel = get(bn(il, "attn_rel.weight"));
            }
            if (!l.attn_qgr.ok() || !l.qgr_has_kv) {
                l.wk = get(bn(il, "attn_k.weight"));
                l.wv = get(bn(il, "attn_v.weight"));
            }
            l.wo = get(bn(il, "attn_output.weight"));
            l.q_clip = get(bn(il, "attn_q_clip.weight")); l.sink_proj = get(bn(il, "attn_sink_proj.weight"));
            l.rel_bias = get(bn(il, "attn_rel_bias.weight")); l.rel_clip = get(bn(il, "attn_rel_clip.weight"));
            l.k_conv = get(bn(il, "attn_k_conv.weight")); l.v_conv = get(bn(il, "attn_v_conv.weight"));
            l.post_conv = get(bn(il, "attn_post_conv.weight")); l.ffn_post_conv = get(bn(il, "ffn_post_conv.weight"));
            if (l.swa) {
                l.attn_norm = get(bn(il, "attn_norm.weight"));
            } else {
                l.q_inp_norm = get(bn(il, "attn_q_inp_norm.weight")); l.k_inp_norm = get(bn(il, "attn_k_inp_norm.weight"));
                l.v_inp_norm = get(bn(il, "attn_v_inp_norm.weight"));
                l.k_conv_proj = get(bn(il, "attn_k_conv_proj.weight")); l.v_conv_proj = get(bn(il, "attn_v_conv_proj.weight"));
            }
            if (il > 0) l.attn_res_query = get(bn(il, "attn_res_query.weight"));
            l.ffn_res_query = get(bn(il, "ffn_res_query.weight")); l.ffn_norm = get(bn(il, "ffn_norm.weight"));
            l.gate_inp = get(bn(il, "ffn_gate_inp.weight")); l.probs_b = get(bn(il, "exp_probs_b.bias"), false);
            if (il >= CORE_START && il < CORE_END) {
                l.msg_query = get(bn(il, "loop_msg_query.weight"));
                for (int c = 0; c < 4; ++c) {
                    l.ctrl_down[c]   = get(bn(il, std::string("loop_") + ctrl[c] + "_ctrl_down.weight"));
                    l.ctrl_gain[c]   = get(bn(il, std::string("loop_") + ctrl[c] + "_ctrl_gain.weight"));
                    l.ctrl_forget[c] = get(bn(il, std::string("loop_") + ctrl[c] + "_ctrl_forget.weight"));
                }
            }
            l.n_experts      = (int) hdr->n_experts[il];
            l.gu_q2l_dtype   = hdr->gu_dtype[il];
            l.dn_q2l_dtype   = hdr->dn_dtype[il];
            l.gu_pack_off    = hdr->gu_off[il];
            l.dn_pack_off    = hdr->dn_off[il];
            l.gu_pack_stride = hdr->gu_stride[il];
            l.dn_pack_stride = hdr->dn_stride[il];
            tot_exp += l.n_experts;
        }

        // Parse optional sections (SHRT, VCFG)
        const inkpack::SectionEntry * sdir = (const inkpack::SectionEntry *)(base + hdr->sec_dir_off);
        for (uint32_t i = 0; i < hdr->n_sections; ++i) {
            if (sdir[i].tag == inkpack::TAG_SHRT && sdir[i].size >= sizeof(inkpack::ShrtHeader)) {
                load_shrt_from_bytes(base + sdir[i].off, (size_t) sdir[i].size, "inkpack:SHRT");
            } else if (sdir[i].tag == inkpack::TAG_VCFG && sdir[i].size >= sizeof(inkpack::VcfgSection)) {
                load_vcfg_from_bytes(base + sdir[i].off, (size_t) sdir[i].size, "inkpack:VCFG");
            }
        }
        if (const char * sp = getenv("INK_SHRT_PATH")) load_shrt_file(sp);
        if (const char * vp = getenv("INK_VCFG_PATH")) load_vcfg_file(vp);

        if (opt.verbose) {
            fprintf(stderr, "inkpack v1 loaded in %.1f ms (ZERO SSD I/O!): res %.1f MiB + moe %.1f MiB (%d experts) + lm %.1f MiB = %.2f GiB RAM (emb %.1f MiB mmap)\n",
                    (now_s() - t0) * 1e3, hdr->res_size / 1048576.0, hdr->moe_size / 1048576.0, tot_exp,
                    hdr->lm_size / 1048576.0, (hdr->res_size + hdr->moe_size + hdr->lm_size) / 1073741824.0,
                    hdr->emb_size / 1048576.0);
        }
        return true;
    }

    bool load(std::string & err) {
        // Auto-detect .inkpack v1 by 4-byte magic ("INKP")
        {
            FILE * mf = fopen(opt.model.c_str(), "rb");
            if (mf) {
                uint32_t m = 0;
                const bool ok = (fread(&m, 4, 1, mf) == 1);
                fclose(mf);
                if (ok && m == inkpack::MAGIC) return load_inkpack(err);
            }
        }
        ggml_context * meta = nullptr;
        gguf_init_params gp = {true, &meta};
        gguf_context * g = gguf_init_from_file(opt.model.c_str(), gp);
        if (!g) { err = "cannot read GGUF " + opt.model; return false; }
        auto u32 = [&](const char * k) { const int64_t i = gguf_find_key(g, k); return i < 0 ? 0u : gguf_get_val_u32(g, i); };
        auto f32 = [&](const char * k) { const int64_t i = gguf_find_key(g, k); return i < 0 ? 0.0f : gguf_get_val_f32(g, i); };
        if (u32("inkling2_loop.embedding_length") != N_EMBD || u32("inkling2_loop.block_count") != N_PHYS ||
            u32("inkling2_loop.expert_count") != N_EXPERT || u32("inkling2_loop.loop.start") != CORE_START ||
            u32("inkling2_loop.loop.end") != CORE_END || u32("inkling2_loop.loop.count") != N_PASSES) {
            err = "not an Inkling-2-Mini GGUF (inkling2_loop with the expected shape)"; return false;
        }
        eps = f32("inkling2_loop.attention.layer_norm_rms_epsilon");
        qk_clip = f32("inkling2_loop.attention.qk_clip");
        rel_clip = f32("inkling2_loop.attention.relative_clip");
        log_alpha = f32("inkling2_loop.attention.log_scale_alpha");
        log_floor = (int) u32("inkling2_loop.attention.log_scale_floor");
        rel_extent = (int) u32("inkling2_loop.attention.relative_extent");
        situ_beta = f32("inkling2_loop.activation.situ_beta");
        situ_lambda = f32("inkling2_loop.activation.situ_linear_beta");
        w_scale = f32("inkling2_loop.expert_weights_scale");
        softcap = f32("inkling2_loop.final_logit_softcapping");
        n_vocab_pad = (int) u32("inkling2_loop.vocab_size");
        n_vocab = (int) u32("inkling2_loop.vocab_size_unpadded");
        L.resize(N_PHYS);
        {
            const bool * pat = (const bool *) gguf_get_arr_data(g, gguf_find_key(g, "inkling2_loop.attention.sliding_window_pattern"));
            for (int i = 0; i < N_PHYS; ++i) { L[i].swa = pat[i]; L[i].extent = pat[i] ? N_SWA : rel_extent; }
        }
        const size_t data_off = gguf_get_data_offset(g);
        fd = open(opt.model.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + opt.model; return false; }
        fcntl(fd, F_NOCACHE, 1);
        // Separate OS-cached fd for tiny 1.2 KB token_embd rows so unseen decode tokens don't stall 4ms on uncached SSD!
        fd_emb = open(opt.model.c_str(), O_RDONLY);
        if (fd_emb < 0) fd_emb = fd;

        std::map<std::string, Wt> W;
        size_t total = 0;
        const bool attn_q4      = getenv("INK_ATTN_Q4")      && atoi(getenv("INK_ATTN_Q4"))      != 0;
        const bool attn_q4k     = getenv("INK_ATTN_Q4K")     && atoi(getenv("INK_ATTN_Q4K"))     != 0;
        const bool attn_q5k     = getenv("INK_ATTN_Q5K")     && atoi(getenv("INK_ATTN_Q5K"))     != 0;
        const bool attn_q6k      = getenv("INK_ATTN_Q6K")      && atoi(getenv("INK_ATTN_Q6K"))      != 0;
        const bool attn_mix      = getenv("INK_ATTN_MIX")      && atoi(getenv("INK_ATTN_MIX"))      != 0;
        const bool core_attn_q3k = getenv("INK_CORE_ATTN_Q3K") && atoi(getenv("INK_CORE_ATTN_Q3K")) != 0;
        const bool router_q8     = getenv("INK_ROUTER_Q8")     && atoi(getenv("INK_ROUTER_Q8"))     != 0;
        const bool fuse_qgr_gguf = !getenv("INK_FUSE_QGR") || atoi(getenv("INK_FUSE_QGR")) != 0;
        const bool ctrl_f16      = getenv("INK_CTRL_FP16")     && atoi(getenv("INK_CTRL_FP16"))     != 0;
        const bool ctrl_q8      = getenv("INK_CTRL_Q8")      && atoi(getenv("INK_CTRL_Q8"))      != 0;
        const bool ctrl_up_fp16 = getenv("INK_CTRL_UP_FP16") && atoi(getenv("INK_CTRL_UP_FP16")) != 0;
        const bool lm_q4        = getenv("INK_LM_Q4")        && atoi(getenv("INK_LM_Q4"))        != 0;
        const bool lm_q4k       = getenv("INK_LM_Q4K")       && atoi(getenv("INK_LM_Q4K"))       != 0;
        const bool lm_q3        = getenv("INK_LM_Q3")        && atoi(getenv("INK_LM_Q3"))        != 0;
        const bool lm_q2        = getenv("INK_LM_Q2")        && atoi(getenv("INK_LM_Q2"))        != 0;
        const ggml_type attn_target = attn_q6k ? GGML_TYPE_Q6_K : (attn_q5k ? GGML_TYPE_Q5_K : ((attn_q4k || attn_mix) ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0));
        struct Pending { uint64_t off; size_t dst; ggml_type src_t; ggml_type dst_t; size_t src_bytes; int64_t nrows, ncols; int conv; }; // conv: 0=copy, 1=f32->f16, 2=any->dst_t
        std::vector<Pending> pend;
        // Order [attn_q, attn_gate, attn_rel (, attn_k, attn_v)] contiguously per layer for zero-copy attn_qgr fusion!
        std::vector<ggml_tensor *> ordered_tensors;
        {
            std::unordered_map<std::string, ggml_tensor *> by_name;
            std::vector<ggml_tensor *> all_t;
            for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
                all_t.push_back(t);
                by_name[t->name] = t;
            }
            if (fuse_qgr_gguf && (attn_q4k || attn_mix || core_attn_q3k)) {
                std::unordered_set<std::string> placed;
                auto push_if = [&](const std::string & nm) {
                    auto it = by_name.find(nm);
                    if (it != by_name.end() && placed.insert(nm).second) ordered_tensors.push_back(it->second);
                };
                for (int il = 0; il < N_PHYS; ++il) {
                    const std::string p = "blk." + std::to_string(il) + ".";
                    push_if(p + "attn_q.weight");
                    push_if(p + "attn_gate.weight");
                    push_if(p + "attn_rel.weight");
                    if (L[il].swa && !(il >= CORE_START && il < CORE_END)) {
                        push_if(p + "attn_k.weight");
                        push_if(p + "attn_v.weight");
                    }
                }
                for (ggml_tensor * t : all_t) if (!placed.count(t->name)) ordered_tensors.push_back(t);
            } else {
                ordered_tensors = std::move(all_t);
            }
        }
        for (ggml_tensor * t : ordered_tensors) {
            const std::string name = t->name;
            const uint64_t foff = data_off + gguf_get_tensor_offset(g, gguf_find_tensor(g, t->name));
            if (name == "token_embd.weight") {
                if (t->type != GGML_TYPE_IQ4_XS) { err = "token_embd must be IQ4_XS"; return false; }
                emb_off = foff; emb_row = ggml_row_size(t->type, t->ne[0]);
                continue;
            }
            if (name.find("_exps.weight") != std::string::npos) {
                int il = -1; sscanf(t->name, "blk.%d.", &il);
                ExpertSrc & e = L[il].ex;
                const size_t bytes = ggml_row_size(t->type, t->ne[0]) * t->ne[1];
                if (name.find("gate_up") != std::string::npos) {
                    if (t->ne[0] != N_EMBD || t->ne[1] != 2 * N_FF || t->ne[2] != N_EXPERT) { err = "unexpected gate_up shape"; return false; }
                    e.gu_type = t->type; e.gu_bytes = bytes; e.gu_off = foff;
                } else {
                    if (t->ne[0] != N_FF || t->ne[1] != N_EMBD || t->ne[2] != N_EXPERT) { err = "unexpected down shape"; return false; }
                    e.dn_type = t->type; e.dn_bytes = bytes; e.dn_off = foff;
                }
                continue;
            }
            Wt w; w.name = name; w.type = t->type;
            for (int d = 0; d < 4; ++d) w.ne[d] = t->ne[d];
            const size_t src_bytes = ggml_nbytes(t);
            const bool is_attn_proj = (name.find("attn_q.weight") != std::string::npos || name.find("attn_k.weight") != std::string::npos ||
                                       name.find("attn_v.weight") != std::string::npos || name.find("attn_output.weight") != std::string::npos ||
                                       name.find("attn_gate.weight") != std::string::npos || name.find("attn_rel.weight") != std::string::npos);
            const bool is_ctrl_up   = ((name.find("_ctrl_gain.weight") != std::string::npos || name.find("_ctrl_forget.weight") != std::string::npos) && t->type == GGML_TYPE_F32);
            const bool is_ctrl      = (name.find("_ctrl_") != std::string::npos && t->type == GGML_TYPE_F32);
            const bool is_router = (name.find("ffn_gate_inp.weight") != std::string::npos && t->type == GGML_TYPE_F32 && !pg_study && pf_K == 0);
            const bool is_lm   = (name == "output.weight");
            int blk_il = -1;
            if (name.rfind("blk.", 0) == 0) sscanf(name.c_str(), "blk.%d.", &blk_il);
            const bool is_core_blk = (blk_il >= CORE_START && blk_il < CORE_END);
            int conv = 0;
            ggml_type dst_t = t->type;
            const int64_t blk_align = (attn_target == GGML_TYPE_Q4_0) ? 32 : 256;
            if (core_attn_q3k && is_core_blk && is_attn_proj && (t->ne[0] % 256 == 0)) {
                conv = 2; w.type = GGML_TYPE_Q3_K; dst_t = GGML_TYPE_Q3_K;
            } else if ((attn_q4 || attn_q4k || attn_q5k || attn_q6k || (attn_mix && is_core_blk)) && is_attn_proj && (t->ne[0] % blk_align == 0)) {
                conv = 2; w.type = attn_target; dst_t = attn_target;
            } else if (router_q8 && is_router && (t->ne[0] % 32 == 0)) {
                conv = 2; w.type = GGML_TYPE_Q8_0; dst_t = GGML_TYPE_Q8_0;
            } else if (!ctrl_f16 && !(ctrl_up_fp16 && is_ctrl_up) && (ctrl_q8 || attn_q4 || attn_q4k || attn_q5k || attn_q6k || attn_mix) && is_ctrl && (t->ne[0] % 32 == 0)) {
                const ggml_type ct = ctrl_q8 ? GGML_TYPE_Q8_0 : ((!ctrl_up_fp16 && attn_target != GGML_TYPE_Q4_0 && (t->ne[0] % 256 == 0)) ? attn_target : GGML_TYPE_Q4_0);
                conv = 2; w.type = ct; dst_t = ct;
            } else if ((lm_q4 || lm_q4k || lm_q3 || lm_q2) && is_lm) {
                const ggml_type lm_t = lm_q2 ? GGML_TYPE_Q2_K : (lm_q3 ? GGML_TYPE_Q3_K : (lm_q4k ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0));
                conv = 2; w.type = lm_t; dst_t = lm_t;
            } else if (is_ctrl || is_router) {
                conv = 1; w.type = GGML_TYPE_F16; dst_t = GGML_TYPE_F16;
            } else if (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16) {
                w.type = GGML_TYPE_F32; dst_t = GGML_TYPE_F32;
            }
            w.nbytes = conv == 2 ? ggml_row_size(dst_t, t->ne[0]) * (size_t) t->ne[1]
                     : (w.type == GGML_TYPE_F32 ? (size_t) ggml_nelements(t) * 4
                     : (conv == 1 ? (size_t) ggml_nelements(t) * 2 : src_bytes));
            w.off = total;
            total += (w.nbytes + 255) & ~(size_t) 255;
            pend.push_back({foff, w.off, t->type, dst_t, src_bytes, t->ne[1], t->ne[0], conv});
            W[name] = w;
        }
        res = buf_vm(total, true);
        if (!res) { err = "cannot allocate resident weights"; return false; }
        {
            std::vector<IOPool::Job> jobs;
            for (auto & pd : pend) {
                if (pd.conv == 2) {
                    std::vector<uint8_t> raw(pd.src_bytes);
                    if (pread(fd, raw.data(), pd.src_bytes, (off_t) pd.off) != (ssize_t) pd.src_bytes) { err = "read failed"; return false; }
                    const size_t ne = (size_t) pd.nrows * pd.ncols;
                    std::vector<float> tmp(ne);
                    if (pd.src_t == GGML_TYPE_F32) memcpy(tmp.data(), raw.data(), ne * 4);
                    else ggml_get_type_traits(pd.src_t)->to_float(raw.data(), tmp.data(), (int64_t) ne);
                    ggml_quantize_chunk(pd.dst_t, tmp.data(), (uint8_t *) res.contents + pd.dst, 0, pd.nrows, pd.ncols, nullptr);
                } else if (pd.conv == 1) {
                    std::vector<float> raw(pd.src_bytes / 4);
                    if (pread(fd, raw.data(), pd.src_bytes, (off_t) pd.off) != (ssize_t) pd.src_bytes) { err = "read failed"; return false; }
                    uint16_t * dst = (uint16_t *) ((uint8_t *) res.contents + pd.dst);
                    for (size_t k = 0; k < raw.size(); ++k) dst[k] = ggml_fp32_to_fp16(raw[k]);
                } else if (pd.src_t == GGML_TYPE_BF16 || pd.src_t == GGML_TYPE_F16) {
                    std::vector<uint16_t> raw(pd.src_bytes / 2);
                    if (pread(fd, raw.data(), pd.src_bytes, (off_t) pd.off) != (ssize_t) pd.src_bytes) { err = "read failed"; return false; }
                    float * dst = (float *) ((uint8_t *) res.contents + pd.dst);
                    for (size_t k = 0; k < raw.size(); ++k) {
                        if (pd.src_t == GGML_TYPE_BF16) { uint32_t u = (uint32_t) raw[k] << 16; memcpy(&dst[k], &u, 4); }
                        else dst[k] = ggml_fp16_to_fp32(raw[k]);
                    }
                } else {
                    jobs.push_back({fd, pd.off, pd.src_bytes, (uint8_t *) res.contents + pd.dst});
                }
            }
            if (!io.run_all(jobs)) { err = "resident read failed"; return false; }
        }
        gguf_free(g);
        ggml_free(meta);

        auto get = [&](const std::string & n, bool req = true) -> Wt {
            auto it = W.find(n);
            if (it == W.end()) { if (req) fprintf(stderr, "ink: missing %s\n", n.c_str()); return Wt(); }
            return it->second;
        };
        auto bn = [](int il, const std::string & s) { return "blk." + std::to_string(il) + "." + s; };
        tok_norm = get("token_embd_norm.weight");
        output = get("output.weight"); output_norm = get("output_norm.weight"); output_res_query = get("output_res_query.weight");
        const char * ctrl[4] = {"q", "k", "v", "ffn"};
        for (int il = 0; il < N_PHYS; ++il) {
            Layer & l = L[il];
            l.wq = get(bn(il, "attn_q.weight")); l.wk = get(bn(il, "attn_k.weight")); l.wv = get(bn(il, "attn_v.weight"));
            l.wo = get(bn(il, "attn_output.weight")); l.wgate = get(bn(il, "attn_gate.weight"));
            l.q_clip = get(bn(il, "attn_q_clip.weight")); l.sink_proj = get(bn(il, "attn_sink_proj.weight"));
            l.rel = get(bn(il, "attn_rel.weight")); l.rel_bias = get(bn(il, "attn_rel_bias.weight")); l.rel_clip = get(bn(il, "attn_rel_clip.weight"));
            if (fuse_qgr_gguf && (l.wq.type == GGML_TYPE_Q4_K || l.wq.type == GGML_TYPE_Q3_K) &&
                l.wgate.type == l.wq.type && l.rel.type == l.wq.type &&
                l.wgate.off == l.wq.off + l.wq.nbytes && l.rel.off == l.wgate.off + l.wgate.nbytes) {
                const bool has_kv = (l.swa && !(il >= CORE_START && il < CORE_END) &&
                                     l.wk.type == l.wq.type && l.wv.type == l.wq.type &&
                                     l.wk.off == l.rel.off + l.rel.nbytes && l.wv.off == l.wk.off + l.wk.nbytes);
                l.attn_qgr = l.wq;
                l.attn_qgr.name = bn(il, "attn_qgr.weight");
                l.attn_qgr.ne[1] = has_kv ? 8576 : 6528;
                l.attn_qgr.nbytes = ggml_row_size(l.wq.type, l.wq.ne[0]) * (size_t) l.attn_qgr.ne[1];
                l.qgr_has_kv = has_kv;
            }
            l.k_conv = get(bn(il, "attn_k_conv.weight")); l.v_conv = get(bn(il, "attn_v_conv.weight"));
            l.post_conv = get(bn(il, "attn_post_conv.weight")); l.ffn_post_conv = get(bn(il, "ffn_post_conv.weight"));
            if (l.swa) {
                l.attn_norm = get(bn(il, "attn_norm.weight"));
            } else {
                l.q_inp_norm = get(bn(il, "attn_q_inp_norm.weight")); l.k_inp_norm = get(bn(il, "attn_k_inp_norm.weight"));
                l.v_inp_norm = get(bn(il, "attn_v_inp_norm.weight"));
                l.k_conv_proj = get(bn(il, "attn_k_conv_proj.weight")); l.v_conv_proj = get(bn(il, "attn_v_conv_proj.weight"));
            }
            if (il > 0) l.attn_res_query = get(bn(il, "attn_res_query.weight"));
            l.ffn_res_query = get(bn(il, "ffn_res_query.weight")); l.ffn_norm = get(bn(il, "ffn_norm.weight"));
            l.gate_inp = get(bn(il, "ffn_gate_inp.weight")); l.probs_b = get(bn(il, "exp_probs_b.bias"), false);
            if (il >= CORE_START && il < CORE_END) {
                l.msg_query = get(bn(il, "loop_msg_query.weight"));
                for (int c = 0; c < 4; ++c) {
                    l.ctrl_down[c]   = get(bn(il, std::string("loop_") + ctrl[c] + "_ctrl_down.weight"));
                    l.ctrl_gain[c]   = get(bn(il, std::string("loop_") + ctrl[c] + "_ctrl_gain.weight"));
                    l.ctrl_forget[c] = get(bn(il, std::string("loop_") + ctrl[c] + "_ctrl_forget.weight"));
                }
            }
            ExpertSrc & e = l.ex;
            e.gu_scale.assign(N_EXPERT, 1.0f); e.dn_scale.assign(N_EXPERT, 1.0f);
            Wt s1 = get(bn(il, "ffn_gate_up_exps.scale"), false), s2 = get(bn(il, "ffn_down_exps.scale"), false);
            if (s1.ok()) memcpy(e.gu_scale.data(), (uint8_t *) res.contents + s1.off, 4 * N_EXPERT);
            if (s2.ok()) memcpy(e.dn_scale.data(), (uint8_t *) res.contents + s2.off, 4 * N_EXPERT);
        }
        if (emb_preload_n > 0 && emb_row > 0) {
            const int n_pre = std::min(emb_preload_n, n_vocab);
            emb_preload.resize((size_t) n_pre * emb_row);
            size_t got = 0;
            const size_t want = emb_preload.size();
            while (got < want) {
                const ssize_t r = pread(fd, emb_preload.data() + got, want - got, (off_t)(emb_off + got));
                if (r <= 0) { emb_preload.clear(); break; }
                got += (size_t) r;
            }
            if (opt.verbose && !emb_preload.empty())
                fprintf(stderr, "ink: preloaded %d hot token embeddings (%.1f MiB)\n", n_pre, emb_preload.size() / 1048576.0);
        }
        lm_buf = res;
        lm_off = output.off;
        if (const char * sp = getenv("INK_SHRT_PATH")) load_shrt_file(sp);
        if (const char * vp = getenv("INK_VCFG_PATH")) load_vcfg_file(vp);
        if (opt.verbose) fprintf(stderr, "ink: resident weights %.1f MiB (token_embd stays on disk)\n", total / 1048576.0);
        return true;
    }

    bool init_cache(std::string & err) {
        std::map<std::tuple<int, size_t, int, size_t>, int> gid;
        std::vector<int> visits, n_layers;
        for (int il = 0; il < N_PHYS; ++il) {
            ExpertSrc & e = L[il].ex;
            auto key = std::make_tuple((int) e.gu_type, e.gu_bytes, (int) e.dn_type, e.dn_bytes);
            auto it = gid.find(key);
            if (it == gid.end()) {
                Group gr; gr.gu_type = e.gu_type; gr.dn_type = e.dn_type; gr.gu_bytes = e.gu_bytes; gr.dn_bytes = e.dn_bytes;
                gr.stride = e.gu_bytes + e.dn_bytes;
                it = gid.emplace(key, (int) groups.size()).first;
                groups.push_back(std::move(gr)); visits.push_back(0); n_layers.push_back(0);
            }
            e.group = it->second;
            visits[it->second] += (il >= CORE_START && il < CORE_END) ? N_PASSES : 1;
            n_layers[it->second] += 1;
        }
        double wsum = 0;
        for (size_t i = 0; i < groups.size(); ++i) wsum += (double) visits[i] * groups[i].stride;
        const size_t budget = opt.cache_mib << 20;
        std::vector<int> slots(groups.size(), 0);
        for (size_t i = 0; i < groups.size(); ++i) {
            slots[i] = std::max(N_USED + 1, (int) (budget * (visits[i] * groups[i].stride / wsum) / groups[i].stride));
        }
        // Cap any over-allocated group at n_layers[i]*N_EXPERT and redistribute surplus bytes to under-capped groups
        {
            size_t surplus = 0;
            for (size_t i = 0; i < groups.size(); ++i) {
                const int cap = n_layers[i] * N_EXPERT;
                if (slots[i] > cap) {
                    surplus += (size_t) (slots[i] - cap) * groups[i].stride;
                    slots[i] = cap;
                }
            }
            for (int iter = 0; iter < 4 && surplus > 0; ++iter) {
                double rsum = 0;
                for (size_t i = 0; i < groups.size(); ++i)
                    if (slots[i] < n_layers[i] * N_EXPERT) rsum += (double) visits[i] * groups[i].stride;
                if (rsum <= 0) break;
                size_t given = 0;
                for (size_t i = 0; i < groups.size(); ++i) {
                    const int room = n_layers[i] * N_EXPERT - slots[i];
                    if (room <= 0) continue;
                    const int add = std::min(room, (int) ((double) surplus * (visits[i] * groups[i].stride / rsum) / groups[i].stride));
                    if (add > 0) { slots[i] += add; given += (size_t) add * groups[i].stride; }
                }
                if (given == 0) break;
                surplus = surplus > given ? surplus - given : 0;
            }
        }
        // Ensure every core group (visits >= N_PASSES) fits at least 1 full layer (128 experts) to avoid mid-layer prefill chunking/thrashing
        if (core_pin_cache && budget >= (3200ULL << 20)) {
            // Core-Pin Mode: pin 100% of ALL 12 Core layers (3.10 GiB = 36/48 visits, 0 Core SSD I/O ever!)
            std::vector<int> n_core(groups.size(), 0), n_edge(groups.size(), 0);
            for (int il = 0; il < N_PHYS; ++il) {
                const int gi = L[il].ex.group;
                if (il >= CORE_START && il < CORE_END) n_core[gi]++;
                else n_edge[gi]++;
            }
            size_t pin_bytes = 0;
            for (size_t i = 0; i < groups.size(); ++i) {
                slots[i] = n_core[i] > 0 ? (n_core[i] * N_EXPERT) : (N_USED + 1);
                pin_bytes += (size_t) slots[i] * groups[i].stride;
            }
            size_t rem = budget > pin_bytes ? (budget - pin_bytes) : 0;
            // First guarantee EVERY shared (core+edge) group fair scratch room (>= 36 slots each)
            // so Prelude/Coda layers in groups 0,1,3,4 NEVER starve or evict pinned Core experts!
            const int fair_edge = std::max(N_USED * 2, std::min(36, prefill_cap));
            for (size_t i = 0; i < groups.size() && rem > 0; ++i) {
                if (n_core[i] > 0 && n_edge[i] > 0 && slots[i] < n_layers[i] * N_EXPERT) {
                    const int want = std::min(fair_edge, n_layers[i] * N_EXPERT - slots[i]);
                    const int add  = std::min(want, (int)(rem / groups[i].stride));
                    slots[i] += add;
                    rem -= (size_t) add * groups[i].stride;
                }
            }
            // Distribute remaining budget proportionally across Prelude/Coda groups
            for (int iter = 0; iter < 4 && rem > 0; ++iter) {
                double esum = 0.0;
                for (size_t i = 0; i < groups.size(); ++i)
                    if (slots[i] < n_layers[i] * N_EXPERT) esum += (double) std::max(1, n_edge[i]) * groups[i].stride;
                if (esum <= 0.0) break;
                size_t given = 0;
                for (size_t i = 0; i < groups.size(); ++i) {
                    const int room = n_layers[i] * N_EXPERT - slots[i];
                    if (room <= 0) continue;
                    const int add = std::min(room, (int)((double) rem * (std::max(1, n_edge[i]) * groups[i].stride / esum) / groups[i].stride));
                    if (add > 0) { slots[i] += add; given += (size_t) add * groups[i].stride; }
                }
                if (given == 0) break;
                rem = rem > given ? rem - given : 0;
            }
        } else if (budget >= (2048ULL << 20)) {
            size_t extra_bytes = 0;
            for (size_t i = 0; i < groups.size(); ++i) {
                if (visits[i] >= N_PASSES && slots[i] < N_EXPERT) {
                    extra_bytes += (size_t)(N_EXPERT - slots[i]) * groups[i].stride;
                    slots[i] = N_EXPERT;
                }
            }
            if (extra_bytes > 0) {
                size_t biggest = 0;
                for (size_t i = 1; i < groups.size(); ++i) if (slots[i] > slots[biggest]) biggest = i;
                const int trim = (int)((extra_bytes + groups[biggest].stride - 1) / groups[biggest].stride);
                if (slots[biggest] - trim >= 2 * N_EXPERT) slots[biggest] -= trim;
            }
        }
        size_t used = 0;
        for (size_t i = 0; i < groups.size(); ++i) {
            Group & gr = groups[i];
            gr.n_slots = slots[i];
            gr.gu_bank = buf_vm(gr.n_slots * gr.gu_bytes, true);
            gr.dn_bank = buf_vm(gr.n_slots * gr.dn_bytes, true);
            if (!gr.gu_bank || !gr.dn_bank) { err = "cannot allocate the expert cache"; return false; }
            gr.key_of.assign(gr.n_slots, -1);
            gr.pending.reset(new std::atomic<int>[gr.n_slots]);
            for (int s2 = 0; s2 < gr.n_slots; ++s2) gr.pending[s2] = 0;
            gr.pos.resize(gr.n_slots);
            gr.freq.assign(gr.n_slots, 0);
            gr.in_main.assign(gr.n_slots, 0);
            gr.q_pos.resize(gr.n_slots);
            gr.lfu_score.assign(gr.n_slots, 0.0f);
            gr.load_step.assign(gr.n_slots, 0);
            for (int s = 0; s < gr.n_slots; ++s) {
                gr.pos[s] = gr.lru.insert(gr.lru.end(), s);
                gr.q_pos[s] = gr.q_small.insert(gr.q_small.end(), s);
            }
            used += gr.n_slots * gr.stride;
            if (opt.verbose) fprintf(stderr, "ink: group %zu %s+%s, %d layers (%d visits/tok), %d/%d slots (%.1f MiB)\n", i,
                                     ggml_type_name(gr.gu_type), ggml_type_name(gr.dn_type), n_layers[i], visits[i], gr.n_slots, n_layers[i] * N_EXPERT, gr.n_slots * gr.stride / 1048576.0);
        }
        if (opt.verbose) fprintf(stderr, "ink: expert cache %.1f MiB\n", used / 1048576.0);
        return true;
    }

    bool init(const Options & o, std::string & err) {
        opt = o;
        UB = std::max(1, opt.ubatch);
        ring = N_SWA + UB;
        io.start(opt.io_threads);
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { err = "no Metal device"; return false; }
        queue = [dev newCommandQueue];
        if (use_mtlio) {
            if (@available(macOS 13.0, *)) {
                NSError * ioe = nil;
                MTLIOCommandQueueDescriptor * iod = [MTLIOCommandQueueDescriptor new];
                iod.type = MTLIOCommandQueueTypeConcurrent;
                iod.priority = MTLIOPriorityHigh;
                mtl_io_q = [dev newIOCommandQueueWithDescriptor:iod error:&ioe];
                if (mtl_io_q) {
                    NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:opt.model.c_str()]];
                    mtl_io_f = [dev newIOFileHandleWithURL:url error:&ioe];
                }
                if (!mtl_io_q || !mtl_io_f) {
                    fprintf(stderr, "ink: MTLIOCommandQueue init failed (%s), falling back to pread\n",
                            ioe ? ioe.localizedDescription.UTF8String : "unknown");
                    mtl_io_q = nil; mtl_io_f = nil; use_mtlio = false;
                } else if (opt.verbose) {
                    fprintf(stderr, "ink: MTLIOCommandQueue active (concurrent, high priority)\n");
                }
            } else {
                use_mtlio = false;
            }
        }
        {
            NSError * e = nil;
            auto rd = [&](const std::string & p) {
                NSString * s = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:p.c_str()] encoding:NSUTF8StringEncoding error:&e];
                return s ? std::string(s.UTF8String) : std::string();
            };
            shader_src = rd(opt.shader_dir + "/ggml_mv.metal") + "\n" + rd(opt.shader_dir + "/inkling2.metal");
            if (shader_src.size() < 1000) { err = "cannot read shaders from " + opt.shader_dir; return false; }
            if (!opt.tuning.empty()) {
                FILE * tf = fopen(opt.tuning.c_str(), "r");
                char tn[32]; int a, b;
                while (tf && fscanf(tf, "%31s %d %d", tn, &a, &b) == 3)
                    for (int t = 0; t < GGML_TYPE_COUNT; ++t) if (ggml_type_name((ggml_type) t) && std::string(ggml_type_name((ggml_type) t)) == tn) tune[t] = {a, b};
                if (tf) fclose(tf);
            }
            std::map<int, int> nr0; for (auto & [t, v] : tune) nr0[t] = v.first;
            const double t0 = now_s();
            lib = compile(nr0, err);
            if (!lib) return false;
            if (opt.verbose) fprintf(stderr, "ink: shaders compiled in %.2f s\n", now_s() - t0);
        }
        if (!load(err)) return false;
        if (!is_pack && !init_cache(err)) return false;
        size_t kv_bytes_tot = 0;
        for (int il = 0; il < N_SLOT; ++il) {
            const int phys = il < N_PHYS ? il : CORE_START + (il - N_PHYS) % (CORE_END - CORE_START);
            const int cells = L[phys].swa ? ring : opt.n_ctx;
            if (kv_q8) {
                const size_t qb = (size_t) cells * KV_W;
                const size_t sb = (size_t) cells * (KV_W / 32) * 2;
                kc.push_back(buf_vm(qb, false));
                vc.push_back(buf_vm(qb, false));
                ks.push_back(buf_vm(sb, false));
                vs.push_back(buf_vm(sb, false));
                kv_bytes_tot += 2 * (qb + sb);
            } else {
                const size_t fb = (size_t) cells * KV_W * 2;
                kc.push_back(buf_vm(fb, false));
                vc.push_back(buf_vm(fb, false));
                kv_bytes_tot += 2 * fb;
            }
        }
        if (opt.verbose) fprintf(stderr, "ink: KV cache %s %.1f MiB (n_ctx=%d, ring=%d)\n",
                                 kv_q8 ? "Q8_0" : "FP16", kv_bytes_tot / 1048576.0, opt.n_ctx, ring);
        hist = buf((size_t) N_SLOT * N_CH * 3 * 4);
        const size_t T = UB;
        auto f = [&](size_t n) { return buf(n * 4); };
        b_emb = buf(T * emb_row);
        b_cur = f(T * N_EMBD); b_inpSA = f(T * N_EMBD); for (auto & b : b_in) b = f(T * N_EMBD); b_x = f(T * N_EMBD);
        b_q = f(T * N_Q); b_k = f(T * KV_W); b_v = f(T * KV_W); b_kpre = f(T * KV_W); b_vpre = f(T * KV_W);
        b_r = f(T * N_REL * N_HEAD); b_sink = f(T * N_HEAD); b_dk = f(T * N_CONV * N_HEAD_KV); b_dv = f(T * N_CONV * N_HEAD_KV);
        b_att = f(T * N_Q); b_gate = f(T * N_Q); b_o = f(T * N_EMBD); b_ffn_inp = f(T * N_EMBD); b_router = f(T * N_EXPERT);
        const size_t n_slot_t = std::max<size_t>(T, N_SLOT);
        b_ids = f(N_SLOT * N_USED);
        b_xg  = is_pack ? f(4 * N_EMBD) : f(T * N_USED * N_EMBD);
        b_gu  = is_pack ? f(16)         : f(T * N_USED * 2 * N_FF);
        b_moe_tiles = buf(16384 * 16); // up to 16384 (ex, r0, ne, pad) tiles (used by .inkpack + native GGUF grouped BN=64!)
        if (is_pack || (!L.empty() && L[0].attn_qgr.ok())) {
            b_qgr = f(T * 8576);
        }
        if (is_pack) {
            b_top_pf    = f(T * N_USED);
            b_moe_ind   = buf(64);         // 2x MTLDispatchThreadgroupsIndirectArguments (gu + dn)
        }
        b_h = f(std::max<size_t>(T * N_USED, 512) * N_FF);
        b_y = f(std::max<size_t>(T * N_USED, 512) * N_EMBD);
        // Tiny dedicated decode/verify MoE scratch (~7.6 MiB vs ~236 MiB at UB=1280) to keep decode Metal CB working set lean!
        b_gu_d = f(8 * N_USED * 2 * N_FF);
        b_h_d  = f(512 * N_FF);
        b_y_d  = f(512 * N_EMBD);
        memset(b_y.contents, 0, b_y.length);
        memset(b_y_d.contents, 0, b_y_d.length);
        ev_gpu = [dev newSharedEvent];
        ev_cpu = [dev newSharedEvent];
        ev_io  = [dev newSharedEvent];
        ev_gpu.signaledValue = 0;
        ev_cpu.signaledValue = 0;
        ev_io.signaledValue  = 0;
        {
            size_t max_gu = 0, max_dn = 0;
            for (const auto & gr : groups) { max_gu = std::max(max_gu, gr.gu_bytes); max_dn = std::max(max_dn, gr.dn_bytes); }
            rescue_gu_buf.resize(max_gu);
            rescue_dn_buf.resize(max_dn);
        }
        b_rows = f(n_slot_t * N_USED); b_wt = f(n_slot_t * N_USED); b_rscale = f(n_slot_t * N_USED); b_src = f(T * N_USED);
        b_moe = f(T * N_EMBD); b_msg = f(4 * T * N_EMBD); b_g = f(T * 2 * N_EMBD); b_gd = f(T * 64);
        b_g_c3 = f(3 * 8 * 2 * N_EMBD); b_gd_c3 = f(3 * 8 * 64);
        b_gain = f(T * N_EMBD); b_forget = f(T * N_EMBD);
        b_arena = f((size_t) ARENA_ROWS * T * N_EMBD); b_idx = f(16 * 16); b_mixq = f(4 * T * N_EMBD);
        b_logits = f(8 * n_vocab_pad); b_prelude = f(T * N_EMBD);
        b_slot_tbl = f(N_PHYS * N_EXPERT);
        b_gu_sc = f(N_PHYS * N_EXPERT); b_dn_sc = f(N_PHYS * N_EXPERT); b_probs_b = f(N_PHYS * N_EXPERT);
        b_hit_log = f(N_SLOT * 8 * N_USED); b_miss_log = f(N_SLOT * 8 * N_USED);
        b_u_slots = f(N_SLOT * 64); b_u_rsc = f(N_SLOT * 64); b_u_mask = f(N_SLOT * 64); b_u_count = f(N_SLOT);
        b_tok_u = f(N_SLOT * 8 * N_USED); b_tok_wt = f(N_SLOT * 8 * N_USED);
        {
            float * gs = (float *) b_gu_sc.contents, * ds = (float *) b_dn_sc.contents, * pb = (float *) b_probs_b.contents;
            memset(pb, 0, N_PHYS * N_EXPERT * 4);
            for (int il = 0; il < N_PHYS; ++il) {
                if (is_pack) {
                    for (int k = 0; k < N_EXPERT; ++k) { gs[il * N_EXPERT + k] = 1.0f; ds[il * N_EXPERT + k] = 1.0f; }
                    if (L[il].probs_b.ok()) memcpy(pb + il * N_EXPERT, (uint8_t *) res.contents + L[il].probs_b.off, (size_t) L[il].n_experts * 4);
                } else {
                    memcpy(gs + il * N_EXPERT, L[il].ex.gu_scale.data(), N_EXPERT * 4);
                    memcpy(ds + il * N_EXPERT, L[il].ex.dn_scale.data(), N_EXPERT * 4);
                    if (L[il].probs_b.ok()) memcpy(pb + il * N_EXPERT, (uint8_t *) res.contents + L[il].probs_b.off, N_EXPERT * 4);
                }
            }
            int32_t * tbl = (int32_t *) b_slot_tbl.contents;
            for (int i = 0; i < N_PHYS * N_EXPERT; ++i) tbl[i] = -1;
            init_emap_mask(pb);
            if (!is_pack) warm_cache_from_calib();
        }
        if (const char * sm = getenv("INK_SKIP_MOE_MASK"))   skip_moe_mask   = strtoull(sm, nullptr, 0);
        if (const char * sv = getenv("INK_SKIP_VISIT_MASK")) skip_visit_mask = strtoull(sv, nullptr, 0);
        if (const char * dp = getenv("INK_DSPARK_MODEL")) {
            if (!load_dspark(dp, err)) return false;
        }
        reset();
        return true;
    }

    // Startup sequential pre-warm of dynamic expert cache from calib_4096.bin (INK_WARM_CALIB=/path/to/calib.bin)
    // Prioritizes 3x-visited Core experts into pinned slots [0..keep) first, then hottest Prelude/Coda experts.
    void warm_cache_from_calib() {
        const char * cal_path = getenv("INK_WARM_CALIB");
        if (!cal_path || !cal_path[0]) return;
        CalibData cal;
        if (!cal.load(cal_path)) {
            fprintf(stderr, "ink: INK_WARM_CALIB load failed: %s\n", cal_path);
            return;
        }
        const bool core_only = getenv("INK_WARM_CORE_ONLY") && atoi(getenv("INK_WARM_CORE_ONLY")) != 0;
        const double t0 = now_s();

        // Normalize per-layer expert energy so each layer is comparable; weight Core layers by 3.0x (3 loop visits!)
        double layer_tot[N_PHYS] = {};
        for (int ip = 0; ip < N_PHYS; ++ip) {
            for (int e = 0; e < N_EXPERT; ++e) {
                layer_tot[ip] += cal.exp_energy[(size_t) ip * N_EXPERT + e] + 1e-12;
                warm_rank[ip][e] = e;
            }
            std::sort(warm_rank[ip], warm_rank[ip] + N_EXPERT, [&](int a, int b) {
                return cal.exp_energy[(size_t) ip * N_EXPERT + a] > cal.exp_energy[(size_t) ip * N_EXPERT + b];
            });
        }
        has_warm_rank = true;

        struct Cand { int ip; int ex; bool is_core; double score; };
        std::vector<IOPool::Job> jobs;
        const size_t piece = 1u << 20;
        auto add_chunked = [&](uint64_t off, size_t len, uint8_t * dst) {
            for (size_t d = 0; d < len; d += piece)
                jobs.push_back({fd, off + d, std::min(piece, len - d), dst + d, nullptr});
        };

        int tot_warm = 0, core_warm = 0, edge_warm = 0;
        size_t tot_bytes = 0;

        for (size_t gi = 0; gi < groups.size(); ++gi) {
            Group & gr = groups[gi];
            std::vector<Cand> cands;
            double max_sc = 1e-12;
            for (int ip = 0; ip < N_PHYS; ++ip) {
                if (L[ip].ex.group != (int) gi) continue;
                const bool is_core = (ip >= CORE_START && ip < CORE_END);
                if (core_only && !is_core) continue;
                const double vw = is_core ? (double) N_PASSES : 1.0;
                for (int ex = 0; ex < N_EXPERT; ++ex) {
                    if (!emap_mask.empty() && !emap_mask[ip * N_EXPERT + ex]) continue;
                    const double sc = vw * ((cal.exp_energy[(size_t) ip * N_EXPERT + ex] + 1e-12) / layer_tot[ip]);
                    if (sc > max_sc) max_sc = sc;
                    cands.push_back({ip, ex, is_core, sc});
                }
            }
            if (cands.empty()) continue;

            // In Core-Pin mode, fill all Core experts first; in balanced mode (CORE_PIN=0),
            // rank by visit-weighted energy (vw = 3x Core vs 1x Edge) so hot Prelude/Coda experts are warmed too!
            if (core_pin_cache) {
                std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
                    if (a.is_core != b.is_core) return a.is_core > b.is_core;
                    return a.score > b.score;
                });
            } else {
                std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
                    return a.score > b.score;
                });
            }
            const int n_take = std::min((int) cands.size(), gr.n_slots);
            cands.resize(n_take);

            // Partition [core] before [edge] and sort each by (ip, ex) ascending for large sequential NVMe reads!
            auto core_end = std::stable_partition(cands.begin(), cands.end(), [](const Cand & c) { return c.is_core; });
            auto by_off = [](const Cand & a, const Cand & b) { return a.ip != b.ip ? a.ip < b.ip : a.ex < b.ex; };
            std::sort(cands.begin(), core_end, by_off);
            std::sort(core_end, cands.end(), by_off);

            const int n_core_grp = (int)(core_end - cands.begin());
            const int keep = core_pin_cache ? std::min(n_core_grp, gr.n_slots) : 0;
            gr.warm_core_fill = std::min(n_core_grp, keep);
            gr.core_fill = gr.warm_core_fill;

            int run_ip = -1, run_ex = -1, run_s = -1, run_n = 0;
            auto flush_run = [&]() {
                if (run_n <= 0) return;
                const ExpertSrc & e = L[run_ip].ex;
                add_chunked(e.gu_off + (uint64_t) run_ex * e.gu_bytes, (size_t) run_n * e.gu_bytes,
                            (uint8_t *) gr.gu_bank.contents + (size_t) run_s * gr.gu_bytes);
                add_chunked(e.dn_off + (uint64_t) run_ex * e.dn_bytes, (size_t) run_n * e.dn_bytes,
                            (uint8_t *) gr.dn_bank.contents + (size_t) run_s * gr.dn_bytes);
                run_n = 0;
            };

            for (int s = 0; s < n_take; ++s) {
                const Cand & c = cands[s];
                const int64_t key = (int64_t) c.ip * N_EXPERT + c.ex;
                gr.key_of[s] = key;
                gr.slot_of[key] = s;
                const float init_sc = core_pin_cache ? (float)(1.0 + 4.0 * (c.score / max_sc))
                                                     : (float)(0.25 + 0.50 * (c.score / max_sc));
                cache_insert(gr, s, c.ip, core_pin_cache, init_sc);
                const bool cont = (run_n > 0 && c.ip == run_ip && c.ex == run_ex + run_n && s == run_s + run_n);
                if (!cont) { flush_run(); run_ip = c.ip; run_ex = c.ex; run_s = s; }
                run_n++;
                tot_warm++;
                if (c.is_core) core_warm++; else edge_warm++;
                tot_bytes += gr.stride;
            }
            flush_run();
        }

        // Single sorted sequential NVMe sweep across the file (~1.5-2.5 GB/s!)
        std::sort(jobs.begin(), jobs.end(), [](const IOPool::Job & a, const IOPool::Job & b) { return a.off < b.off; });
        if (!io.run_all(jobs)) {
            fprintf(stderr, "ink: INK_WARM_CALIB I/O failed\n");
            return;
        }
        sync_slot_table();
        warmed_cache = true;
        const double dt = now_s() - t0;
        fprintf(stderr, "ink: warmed %d/%d experts (%.1f MiB, core=%d/1536, pre/coda=%d/1536) from %s in %.2f s (%.0f MB/s)\n",
                tot_warm, N_PHYS * N_EXPERT, tot_bytes / 1048576.0, core_warm, edge_warm,
                cal_path, dt, (tot_bytes / 1e6) / std::max(dt, 1e-6));
    }

    // Optional expert pruning mask for GGUF A/B diagnostics (INK_EMAP_PACK or INK_PRUNE_CALIB + INK_PRUNE_BUDGET)
    std::vector<uint8_t> emap_mask;
    void init_emap_mask(float * pb) {
        const char * emap_path = getenv("INK_EMAP_PACK");
        const char * cal_path  = getenv("INK_PRUNE_CALIB");
        const char * bud_str   = getenv("INK_PRUNE_BUDGET");
        if (emap_path && emap_path[0]) {
            int pfd = ::open(emap_path, O_RDONLY);
            if (pfd < 0) { fprintf(stderr, "ink: INK_EMAP_PACK open failed: %s\n", emap_path); return; }
            inkpack::InkPackHeader hdr = {};
            if (pread(pfd, &hdr, sizeof(hdr), 0) == (ssize_t) sizeof(hdr) && hdr.magic == inkpack::MAGIC && hdr.n_sections > 0) {
                std::vector<inkpack::SectionEntry> secs(hdr.n_sections);
                if (pread(pfd, secs.data(), secs.size() * sizeof(inkpack::SectionEntry), (off_t) hdr.sec_dir_off) == (ssize_t)(secs.size() * sizeof(inkpack::SectionEntry))) {
                    for (const auto & se : secs) {
                        if (se.tag == inkpack::TAG_EMAP && se.size >= sizeof(inkpack::EmapSection)) {
                            inkpack::EmapSection em = {};
                            if (pread(pfd, &em, sizeof(em), (off_t) se.off) == (ssize_t) sizeof(em)) {
                                emap_mask.assign(N_PHYS * N_EXPERT, 0);
                                for (int ip = 0; ip < N_PHYS; ++ip) {
                                    for (int k = 0; k < N_EXPERT; ++k) {
                                        int16_t oe = em.orig_id[ip][k];
                                        if (oe >= 0 && oe < N_EXPERT) emap_mask[ip * N_EXPERT + oe] = 1;
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
            }
            ::close(pfd);
        } else if (cal_path && cal_path[0] && bud_str && atoi(bud_str) > 0) {
            CalibData cal;
            if (!cal.load(cal_path)) { fprintf(stderr, "ink: INK_PRUNE_CALIB load failed: %s\n", cal_path); return; }
            const int budget = std::min(N_PHYS * N_EXPERT, std::max(N_PHYS * N_USED, atoi(bud_str)));
            const int min_ne = getenv("INK_PRUNE_MIN") ? std::max(N_USED, atoi(getenv("INK_PRUNE_MIN"))) : 40;
            const int fixed_ne = getenv("INK_PRUNE_FIXED") ? atoi(getenv("INK_PRUNE_FIXED")) : 0;
            int ne[N_PHYS];
            std::vector<int> ord[N_PHYS];
            std::vector<double> norm_imp[N_PHYS];
            for (int ip = 0; ip < N_PHYS; ++ip) {
                ord[ip].resize(N_EXPERT);
                double tot = 0.0;
                for (int e = 0; e < N_EXPERT; ++e) { ord[ip][e] = e; tot += cal.exp_energy[(size_t) ip * N_EXPERT + e] + 1e-12; }
                std::sort(ord[ip].begin(), ord[ip].end(), [&](int a, int b) {
                    return cal.exp_energy[(size_t) ip * N_EXPERT + a] > cal.exp_energy[(size_t) ip * N_EXPERT + b];
                });
                norm_imp[ip].resize(N_EXPERT);
                for (int k = 0; k < N_EXPERT; ++k) norm_imp[ip][k] = (cal.exp_energy[(size_t) ip * N_EXPERT + ord[ip][k]] + 1e-12) / tot;
                ne[ip] = fixed_ne > 0 ? std::min(N_EXPERT, fixed_ne) : std::min(N_EXPERT, min_ne);
            }
            if (fixed_ne == 0) {
                int used = 0; for (int ip = 0; ip < N_PHYS; ++ip) used += ne[ip];
                while (used < budget) {
                    int best_l = -1; double best_s = -1.0;
                    for (int ip = 0; ip < N_PHYS; ++ip) {
                        if (ne[ip] >= N_EXPERT) continue;
                        double lw = (ip < CORE_START || ip >= CORE_END) ? 1.15 : 1.00;
                        double s = lw * norm_imp[ip][ne[ip]];
                        if (s > best_s) { best_s = s; best_l = ip; }
                    }
                    if (best_l < 0) break;
                    ne[best_l]++; used++;
                }
            }
            emap_mask.assign(N_PHYS * N_EXPERT, 0);
            for (int ip = 0; ip < N_PHYS; ++ip)
                for (int k = 0; k < ne[ip]; ++k) emap_mask[ip * N_EXPERT + ord[ip][k]] = 1;
        }
        if (!emap_mask.empty()) {
            int tot = 0, l0 = 0, core_tot = 0;
            for (int ip = 0; ip < N_PHYS; ++ip) {
                int lc = 0;
                for (int e = 0; e < N_EXPERT; ++e) {
                    if (emap_mask[ip * N_EXPERT + e]) lc++;
                    else if (pb) pb[ip * N_EXPERT + e] = -1e20f;
                }
                tot += lc; if (ip == 0) l0 = lc; if (ip >= CORE_START && ip < CORE_END) core_tot += lc;
            }
            fprintf(stderr, "ink: EMAP pruning mask active: %d/%d experts kept (L00=%d, core_avg=%.1f)\n",
                    tot, N_PHYS * N_EXPERT, l0, core_tot / 12.0);
        }
    }

    void reset() {
        n_past = 0;
        ds_pos = 0;
        ds_last_T = 0;
        ds_pend_n = 0;
        ds_pend_pos0 = 0;
        ds_pend_stride = 0;
        memset(hist.contents, 0, hist.length);
        for (auto & gr : groups) gr.core_fill = gr.warm_core_fill;
        for (int i = 0; i < N_PHYS; ++i) prev_top0[i] = -1;
        memset(last_lm_wait_s, 0, sizeof(last_lm_wait_s));
    }

    void save_kv_state(KVState & out) const {
        out.n_past = n_past;
        out.ds_pos = ds_pos;
        out.prev_top0.assign(prev_top0, prev_top0 + N_PHYS);
        out.hist_bytes.resize(hist.length);
        memcpy(out.hist_bytes.data(), hist.contents, hist.length);
        out.slot_bytes.resize(N_SLOT);
        size_t total = 0;
        for (int il = 0; il < N_SLOT; ++il) {
            const int phys = il < N_PHYS ? il : CORE_START + (il - N_PHYS) % (CORE_END - CORE_START);
            const int used = L[phys].swa ? std::min(n_past, ring) : n_past;
            if (kv_q8) {
                const size_t qb = (size_t) std::max(0, used) * KV_W;
                const size_t sb = (size_t) std::max(0, used) * (KV_W / 32) * 2;
                out.slot_bytes[il] = qb;
                total += 2 * (qb + sb);
            } else {
                const size_t b = (size_t) std::max(0, used) * KV_W * 2;
                out.slot_bytes[il] = b;
                total += b * 2;
            }
        }
        out.kv_blob.resize(total);
        size_t off = 0;
        for (int il = 0; il < N_SLOT; ++il) {
            const size_t b = out.slot_bytes[il];
            if (b > 0) {
                memcpy(out.kv_blob.data() + off, kc[il].contents, b); off += b;
                memcpy(out.kv_blob.data() + off, vc[il].contents, b); off += b;
                if (kv_q8) {
                    const size_t sb = (b / 32) * 2;
                    memcpy(out.kv_blob.data() + off, ks[il].contents, sb); off += sb;
                    memcpy(out.kv_blob.data() + off, vs[il].contents, sb); off += sb;
                }
            }
        }
        out.ds_kv_blob.clear();
        if (ds_active && ds_pos > 0 && !ds_kc.empty()) {
            const size_t b = (size_t) ds_pos * KV_W * 2;
            out.ds_kv_blob.resize(b * 2 * ds_kc.size());
            size_t doff = 0;
            for (size_t i = 0; i < ds_kc.size(); ++i) {
                memcpy(out.ds_kv_blob.data() + doff, ds_kc[i].contents, b); doff += b;
                memcpy(out.ds_kv_blob.data() + doff, ds_vc[i].contents, b); doff += b;
            }
        }
    }

    void restore_kv_state(const KVState & in) {
        n_past = in.n_past;
        ds_pos = in.ds_pos;
        ds_last_T = 0;
        ds_pend_n = 0;
        ds_pend_pos0 = 0;
        ds_pend_stride = 0;
        if (in.hist_bytes.size() == hist.length) {
            memcpy(hist.contents, in.hist_bytes.data(), hist.length);
        }
        if ((int) in.prev_top0.size() == N_PHYS) {
            memcpy(prev_top0, in.prev_top0.data(), sizeof(int) * N_PHYS);
        }
        size_t off = 0;
        for (int il = 0; il < N_SLOT && il < (int) in.slot_bytes.size(); ++il) {
            const size_t b = in.slot_bytes[il];
            const size_t sb = kv_q8 ? (b / 32) * 2 : 0;
            if (b > 0 && off + 2 * (b + sb) <= in.kv_blob.size()) {
                memcpy(kc[il].contents, in.kv_blob.data() + off, b); off += b;
                memcpy(vc[il].contents, in.kv_blob.data() + off, b); off += b;
                if (kv_q8) {
                    memcpy(ks[il].contents, in.kv_blob.data() + off, sb); off += sb;
                    memcpy(vs[il].contents, in.kv_blob.data() + off, sb); off += sb;
                }
            }
        }
        if (ds_active && ds_pos > 0 && !ds_kc.empty()) {
            const size_t b = (size_t) ds_pos * KV_W * 2;
            if (in.ds_kv_blob.size() == b * 2 * ds_kc.size()) {
                size_t doff = 0;
                for (size_t i = 0; i < ds_kc.size(); ++i) {
                    memcpy(ds_kc[i].contents, in.ds_kv_blob.data() + doff, b); doff += b;
                    memcpy(ds_vc[i].contents, in.ds_kv_blob.data() + doff, b); doff += b;
                }
            }
        }
        memset(last_lm_wait_s, 0, sizeof(last_lm_wait_s));
    }

    // ---------------------------------------------------------- expert cache
    // Eviction algorithm: 0 = LRU (default), 1 = Aged-LFU + core boost, 2 = S3-FIFO + core boost
    int      cache_alg = getenv("INK_CACHE_ALG") ? atoi(getenv("INK_CACHE_ALG")) : 0;
    float    lfu_decay = getenv("INK_LFU_DECAY") ? (float) atof(getenv("INK_LFU_DECAY")) : 0.985f;
    uint64_t decode_step = 0;

    void cache_touch(Group & gr, int s, int ip, float boost = 1.0f) {
        gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[s]);
        const bool is_core = (ip >= CORE_START && ip < CORE_END);
        if (cache_alg == 1) {
            gr.lfu_score[s] += (is_core ? 1.5f : 1.0f) * boost;
        } else if (cache_alg == 2) {
            const uint8_t cap = is_core ? 5 : 3;
            if (gr.freq[s] < cap) gr.freq[s]++;
        }
    }
    void cache_insert(Group & gr, int s, int ip, bool from_prefill, float init_score = 1.0f) {
        gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[s]);
        const bool is_core = (ip >= CORE_START && ip < CORE_END);
        if (cache_alg == 1) {
            gr.lfu_score[s] = from_prefill ? std::max(1.5f, init_score * (is_core ? 1.5f : 1.0f))
                                           : (is_core ? 1.25f : 0.85f);
            gr.load_step[s] = decode_step;
        } else if (cache_alg == 2) {
            if (gr.in_main[s]) gr.q_main.erase(gr.q_pos[s]);
            else               gr.q_small.erase(gr.q_pos[s]);
            if (from_prefill) {
                gr.in_main[s] = 1;
                gr.freq[s] = is_core ? 3 : 1;
                gr.q_pos[s] = gr.q_main.insert(gr.q_main.end(), s);
            } else {
                gr.in_main[s] = 0;
                gr.freq[s] = 0;
                gr.q_pos[s] = gr.q_small.insert(gr.q_small.end(), s);
            }
        }
    }
    void cache_decay() {
        if (cache_alg != 1) return;
        for (auto & gr : groups) {
            for (int s = 0; s < gr.n_slots; ++s) gr.lfu_score[s] *= lfu_decay;
        }
    }
    // picks a slot to (re)fill: respects cache_alg (LRU / Aged-LFU / S3-FIFO), never pinned, protects core_pin_cache [0..core_fill)
    int victim(Group & gr, const std::vector<char> & pinned) {
        const int prot = (core_pin_cache && gr.core_fill > 0 && gr.core_fill < gr.n_slots) ? gr.core_fill : 0;
        auto blocked = [&](int s) -> bool { return pinned[s] || s < prot; };
        if (cache_alg == 1) {
            if (gr.slot_of.size() < (size_t) gr.n_slots) {
                for (int s2 : gr.lru) if (!blocked(s2) && gr.key_of[s2] < 0 && gr.pending[s2].load() == 0) return s2;
            }
            int best = -1; float best_sc = 1e30f;
            int fb = -1;   float fb_sc = 1e30f;
            for (int s2 = prot; s2 < gr.n_slots; ++s2) {
                if (pinned[s2] || gr.pending[s2].load() != 0) continue;
                const float sc = gr.lfu_score[s2];
                if (sc < fb_sc) { fb_sc = sc; fb = s2; }
                if (decode_step >= gr.load_step[s2] + 2 && sc < best_sc) { best_sc = sc; best = s2; }
            }
            if (best >= 0) return best;
            if (fb >= 0) return fb;
        } else if (cache_alg == 2) {
            if (gr.slot_of.size() < (size_t) gr.n_slots) {
                for (int s2 : gr.q_small) if (!blocked(s2) && gr.key_of[s2] < 0 && gr.pending[s2].load() == 0) return s2;
            }
            const int small_target = std::max(N_USED * 2, (gr.n_slots - prot) / 6);
            size_t small_lim = gr.q_small.size();
            while ((int) gr.q_small.size() > small_target && small_lim-- > 0) {
                const int s = gr.q_small.front();
                if (blocked(s) || gr.pending[s].load() != 0) {
                    gr.q_small.splice(gr.q_small.end(), gr.q_small, gr.q_pos[s]);
                    continue;
                }
                if (gr.freq[s] > 0) {
                    gr.q_small.erase(gr.q_pos[s]);
                    gr.in_main[s] = 1;
                    gr.freq[s]--;
                    gr.q_pos[s] = gr.q_main.insert(gr.q_main.end(), s);
                } else {
                    return s;
                }
            }
            size_t main_lim = gr.q_main.size() * 7;
            while (!gr.q_main.empty() && main_lim-- > 0) {
                const int s = gr.q_main.front();
                if (blocked(s) || gr.pending[s].load() != 0) {
                    gr.q_main.splice(gr.q_main.end(), gr.q_main, gr.q_pos[s]);
                    continue;
                }
                if (gr.freq[s] > 0) {
                    gr.freq[s]--;
                    gr.q_main.splice(gr.q_main.end(), gr.q_main, gr.q_pos[s]);
                } else {
                    return s;
                }
            }
            for (int s2 : gr.q_small) if (!blocked(s2) && gr.pending[s2].load() == 0) return s2;
        }
        for (int s2 : gr.lru) if (!blocked(s2) && gr.pending[s2].load() == 0) return s2;
        for (int s2 : gr.lru) if (!blocked(s2)) { io.wait(&gr.pending[s2]); return s2; }
        for (int s2 : gr.lru) if (!pinned[s2] && gr.pending[s2].load() == 0) return s2;
        for (int s2 : gr.lru) if (!pinned[s2]) { io.wait(&gr.pending[s2]); return s2; }
        abort();
    }
    void assign(Group & gr, const ExpertSrc & e, int s2, int64_t key, int ex, bool urgent) {
        if (gr.key_of[s2] >= 0) gr.slot_of.erase(gr.key_of[s2]);
        gr.key_of[s2] = key; gr.slot_of[key] = s2;
        gr.pending[s2] += 2;
        io.submit({fd, e.gu_off + (uint64_t) ex * e.gu_bytes, e.gu_bytes, (uint8_t *) gr.gu_bank.contents + (size_t) s2 * gr.gu_bytes, &gr.pending[s2]}, urgent);
        io.submit({fd, e.dn_off + (uint64_t) ex * e.dn_bytes, e.dn_bytes, (uint8_t *) gr.dn_bank.contents + (size_t) s2 * gr.dn_bytes, &gr.pending[s2]}, urgent);
        st.bytes_read += e.gu_bytes + e.dn_bytes;
    }
    // makes experts ex[0..n) of physical layer il resident (waits for reads in flight); writes their slots
    void fetch(int il, const int * ex, int n, int32_t * slots) {
        ExpertSrc & e = L[il].ex;
        Group & gr = groups[e.group];
        std::vector<char> pinned(gr.n_slots, 0);
        for (int i = 0; i < n; ++i) {
            const int64_t key = (int64_t) il * N_EXPERT + ex[i];
            auto it = gr.slot_of.find(key);
            int s2;
            bool was_hit = false;
            if (it != gr.slot_of.end()) {
                s2 = it->second;
                was_hit = true;
                if (gr.pending[s2].load() > 0) st.pf_inflight++;
                else st.hits++;
            } else {
                s2 = victim(gr, pinned);
                assign(gr, e, s2, key, ex[i], true);
                st.misses++;
            }
            pinned[s2] = 1;
            if (was_hit) cache_touch(gr, s2, il);
            else         cache_insert(gr, s2, il, false);
            slots[i] = s2;
        }
        const double t0 = now_s();
        for (int i = 0; i < n; ++i) io.wait(&gr.pending[slots[i]]);
        st.t_read += now_s() - t0;
        if (io.failed) { fprintf(stderr, "ink: expert read failed\n"); abort(); }
        cur_pins.assign(slots, slots + n); cur_group = e.group;
    }
    // speculative reads for experts likely needed soon; never evicts the slots of the visit in flight
    void prefetch(int il, const int * ex, int n) {
        ExpertSrc & e = L[il].ex;
        Group & gr = groups[e.group];
        std::vector<char> pinned(gr.n_slots, 0);
        if (cur_group == e.group) for (int s2 : cur_pins) pinned[s2] = 1;
        for (int i = 0; i < n; ++i) {
            const int64_t key = (int64_t) il * N_EXPERT + ex[i];
            if (gr.slot_of.count(key)) continue;
            const int s2 = victim(gr, pinned);
            pinned[s2] = 1;
            assign(gr, e, s2, key, ex[i], false);
            cache_insert(gr, s2, il, false);
            st.pf_issued++;
        }
    }
    std::vector<int> cur_pins; int cur_group = -1;
    std::atomic<int> prefill_pf_cnt{0};

    // prefill: async contiguous prefetch of missing experts for physical layer ip while GPU runs previous layer + current attention
    void prefetch_contig_async(int ip, int cap_limit = N_EXPERT) {
        if (ip < 0 || ip >= N_PHYS) return;
        if (prefill_pf_cnt.load() > 0) {
            const double tw = now_s();
            io.wait(&prefill_pf_cnt);
            st.t_read += now_s() - tw;
        }
        ExpertSrc & e = L[ip].ex;
        Group & gr = groups[e.group];
        // Safe if different group from currently executing GPU layer, OR group has enough room beyond cur_pins
        const int need_free = std::min(cap_limit, N_EXPERT);
        if (cur_group == e.group && gr.n_slots < (int) cur_pins.size() + need_free) return;

        std::vector<char> pinned(gr.n_slots, 0);
        if (cur_group == e.group) for (int s2 : cur_pins) pinned[s2] = 1;
        std::vector<int> miss;
        miss.reserve(need_free);
        if (cap_limit < N_EXPERT && has_warm_rank) {
            for (int k = 0; k < need_free; ++k) {
                const int ex = warm_rank[ip][k];
                auto it = gr.slot_of.find((int64_t) ip * N_EXPERT + ex);
                if (it != gr.slot_of.end()) pinned[it->second] = 1;
                else miss.push_back(ex);
            }
            std::sort(miss.begin(), miss.end());
        } else {
            for (int ex = 0; ex < N_EXPERT; ++ex) {
                auto it = gr.slot_of.find((int64_t) ip * N_EXPERT + ex);
                if (it != gr.slot_of.end()) pinned[it->second] = 1;
                else miss.push_back(ex);
            }
        }
        if (miss.empty()) return;

        const bool use_pin = (core_pin_cache && gr.warm_core_fill > 0 && gr.warm_core_fill < gr.n_slots) || gr.n_slots >= 2 * N_EXPERT;
        const int keep = (core_pin_cache && gr.warm_core_fill > 0 && gr.warm_core_fill < gr.n_slots)
                       ? gr.warm_core_fill
                       : (use_pin ? gr.n_slots - (gr.n_slots >= 3 * N_EXPERT ? 2 * N_EXPERT : N_EXPERT) : 0);
        const int scratch_sz = std::max(1, gr.n_slots - keep);
        const bool is_core = (ip >= CORE_START && ip < CORE_END);
        int s = use_pin ? (is_core && gr.core_fill < keep ? gr.core_fill : keep + (gr.next_run % scratch_sz)) : gr.next_run;

        std::vector<IOPool::Job> jobs;
        const size_t piece = getenv("INK_PIECE_KB") ? (size_t) atoi(getenv("INK_PIECE_KB")) << 10 : 1u << 20;
        auto add = [&](uint64_t off, size_t len, uint8_t * dst) {
            for (size_t d = 0; d < len; d += piece) jobs.push_back({fd, off + d, std::min(piece, len - d), dst + d, &prefill_pf_cnt});
        };
        int prev_ex = -1, prev_s = -1, run_ex = -1, run_s = -1, run_n = 0;
        auto flush = [&]() {
            if (run_n == 0) return;
            add(e.gu_off + (uint64_t) run_ex * e.gu_bytes, run_n * e.gu_bytes, (uint8_t *) gr.gu_bank.contents + (size_t) run_s * gr.gu_bytes);
            add(e.dn_off + (uint64_t) run_ex * e.dn_bytes, run_n * e.dn_bytes, (uint8_t *) gr.dn_bank.contents + (size_t) run_s * gr.dn_bytes);
            run_n = 0;
        };
        for (int ex : miss) {
            int slot = -1;
            if (use_pin) {
                if (is_core && gr.core_fill < keep) {
                    while (gr.core_fill < keep && pinned[gr.core_fill]) ++gr.core_fill;
                    if (gr.core_fill < keep) slot = gr.core_fill++;
                }
                if (slot < 0) {
                    int tries = 0;
                    while (pinned[keep + (s % scratch_sz)] && tries < scratch_sz) { ++s; ++tries; }
                    if (tries >= scratch_sz) break;
                    slot = keep + (s % scratch_sz);
                    ++s;
                }
            } else {
                int tries = 0;
                while (pinned[s % gr.n_slots] && tries < gr.n_slots) { ++s; ++tries; }
                if (tries >= gr.n_slots) break;
                slot = s % gr.n_slots;
                ++s;
            }
            if (gr.pending[slot].load() > 0) io.wait(&gr.pending[slot]);
            const int64_t key = (int64_t) ip * N_EXPERT + ex;
            if (gr.key_of[slot] >= 0) gr.slot_of.erase(gr.key_of[slot]);
            gr.key_of[slot] = key; gr.slot_of[key] = slot;
            pinned[slot] = 1;
            cache_insert(gr, slot, ip, true);
            st.misses++; st.bytes_read += gr.stride;
            const bool cont = run_n > 0 && ex == prev_ex + 1 && slot == prev_s + 1;
            if (!cont) { flush(); run_ex = ex; run_s = slot; }
            run_n++;
            prev_ex = ex; prev_s = slot;
        }
        flush();
        gr.next_run = use_pin ? (s % scratch_sz) : (s % gr.n_slots);
        if (!jobs.empty()) {
            std::sort(jobs.begin(), jobs.end(), [](const IOPool::Job & a, const IOPool::Job & b) { return a.off < b.off; });
            prefill_pf_cnt.fetch_add((int) jobs.size());
            io.submit_batch(jobs, true);
        }
    }

    // prefill: async layer-ahead prefetch of all missing experts for physical layer np while GPU runs previous layer's mm()
    void prefetch_layer_prefill(int np) {
        if (np < 0) return;
        ExpertSrc & e = L[np].ex;
        Group & gr = groups[e.group];
        // Safe only if different group from currently executing GPU layer, OR group has >= 256 slots so we never evict pinned slots
        if (cur_group == e.group && gr.n_slots < 256) return;
        std::vector<char> pinned(gr.n_slots, 0);
        if (cur_group == e.group) for (int s2 : cur_pins) pinned[s2] = 1;
        for (int ex = 0; ex < N_EXPERT; ++ex) {
            const int64_t key = (int64_t) np * N_EXPERT + ex;
            auto it = gr.slot_of.find(key);
            if (it != gr.slot_of.end()) { pinned[it->second] = 1; continue; }
            int s = gr.next_run, tries = 0;
            while ((pinned[s % gr.n_slots] || gr.pending[s % gr.n_slots].load() > 0) && tries < gr.n_slots) { ++s; ++tries; }
            if (tries >= gr.n_slots) break;
            const int slot = s % gr.n_slots;
            gr.next_run = (slot + 1) % gr.n_slots;
            pinned[slot] = 1;
            assign(gr, e, slot, key, ex, false);
            gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[slot]);
            st.pf_issued++;
        }
    }

    // prefill: experts ex[0..n) (ascending). Cached experts stay where they are; misses go to consecutive free slots
    // from a rotating pointer, so runs of consecutive missing ids become big sequential reads.
    void fetch_contig(int il, const int * ex, int n, int32_t * slots, const std::vector<int> * extra_pins = nullptr,
                      uint64_t * out_io_ev = nullptr, id<MTLIOCommandBuffer> * out_iocb = nullptr) {
        if (out_io_ev) *out_io_ev = 0;
        if (out_iocb)  *out_iocb  = nil;
        if (prefill_pf_cnt.load() > 0) {
            const double tw = now_s();
            io.wait(&prefill_pf_cnt);
            st.t_read += now_s() - tw;
        }
        ExpertSrc & e = L[il].ex;
        Group & gr = groups[e.group];
        std::vector<char> pinned(gr.n_slots, 0);
        if (extra_pins) for (int ps : *extra_pins) if (ps >= 0 && ps < gr.n_slots) pinned[ps] = 1;
        std::vector<int> miss;
        for (int i = 0; i < n; ++i) {
            auto it = gr.slot_of.find((int64_t) il * N_EXPERT + ex[i]);
            if (it != gr.slot_of.end()) {
                slots[i] = it->second; pinned[it->second] = 1;
                if (gr.pending[it->second].load() > 0) st.pf_inflight++; else st.hits++;
                cache_touch(gr, slots[i], il, 1.5f);
            } else { slots[i] = -1; miss.push_back(i); }
        }
        std::vector<IOPool::Job> jobs;
        struct MtlIOJob { uint64_t off; size_t len; id<MTLBuffer> buf; size_t dst_off; };
        std::vector<MtlIOJob> mjobs;
        const size_t piece = getenv("INK_PIECE_KB") ? (size_t) atoi(getenv("INK_PIECE_KB")) << 10 : 1u << 20;
        auto add = [&](uint64_t off, size_t len, id<MTLBuffer> buf, size_t dst_off) {
            if (use_mtlio && mtl_io_q && mtl_io_f) {
                mjobs.push_back({off, len, buf, dst_off});
            } else {
                uint8_t * dst = (uint8_t *) buf.contents + dst_off;
                for (size_t d = 0; d < len; d += piece) jobs.push_back({fd, off + d, std::min(piece, len - d), dst + d});
            }
        };
        // Loop-aware prefill placement: match prefetch_contig_async's keep + scratch_sz split
        const bool loop_pin = (core_pin_cache && gr.warm_core_fill > 0 && gr.warm_core_fill < gr.n_slots) || gr.n_slots >= 2 * N_EXPERT;
        const int keep = (core_pin_cache && gr.warm_core_fill > 0 && gr.warm_core_fill < gr.n_slots)
                       ? gr.warm_core_fill
                       : (loop_pin ? gr.n_slots - (gr.n_slots >= 3 * N_EXPERT ? 2 * N_EXPERT : N_EXPERT) : 0);
        const int scratch_sz = std::max(1, gr.n_slots - keep);
        const bool is_core = (il >= CORE_START && il < CORE_END);
        int s = loop_pin ? (is_core && gr.core_fill < keep ? gr.core_fill : keep + (gr.next_run % scratch_sz)) : gr.next_run;
        int prev_i = -1, prev_s = -1, run_i = -1, run_s = -1, run_n = 0;
        auto flush = [&]() {
            if (run_n == 0) return;
            add(e.gu_off + (uint64_t) ex[run_i] * e.gu_bytes, run_n * e.gu_bytes, gr.gu_bank, (size_t) run_s * gr.gu_bytes);
            add(e.dn_off + (uint64_t) ex[run_i] * e.dn_bytes, run_n * e.dn_bytes, gr.dn_bank, (size_t) run_s * gr.dn_bytes);
            run_n = 0;
        };
        for (int i : miss) {
            int slot;
            if (loop_pin) {
                if (is_core && gr.core_fill < keep) {
                    while (gr.core_fill < keep && pinned[gr.core_fill]) ++gr.core_fill;
                    if (gr.core_fill < keep) {
                        slot = gr.core_fill++;
                    } else {
                        int tries = 0;
                        while (pinned[keep + (s % scratch_sz)] && tries < scratch_sz) { ++s; ++tries; }
                        if (tries < scratch_sz) {
                            slot = keep + (s % scratch_sz);
                            ++s;
                        } else {
                            int t2 = 0;
                            while (pinned[t2 % gr.n_slots] && t2 < gr.n_slots) ++t2;
                            slot = t2 % gr.n_slots;
                        }
                    }
                } else {
                    int tries = 0;
                    while (pinned[keep + (s % scratch_sz)] && tries < scratch_sz) { ++s; ++tries; }
                    if (tries < scratch_sz) {
                        slot = keep + (s % scratch_sz);
                        ++s;
                    } else {
                        int t2 = 0;
                        while (pinned[t2 % gr.n_slots] && t2 < gr.n_slots) ++t2;
                        slot = t2 % gr.n_slots;
                    }
                }
            } else {
                while (pinned[s % gr.n_slots]) ++s;
                slot = s % gr.n_slots;
                ++s;
            }
            if (gr.pending[slot].load() > 0) io.wait(&gr.pending[slot]);
            const int64_t key = (int64_t) il * N_EXPERT + ex[i];
            if (gr.key_of[slot] >= 0) gr.slot_of.erase(gr.key_of[slot]);
            gr.key_of[slot] = key; gr.slot_of[key] = slot;
            pinned[slot] = 1;
            slots[i] = slot;
            st.misses++; st.bytes_read += gr.stride;
            const bool cont = run_n > 0 && ex[i] == ex[prev_i] + 1 && slot == prev_s + 1;
            if (!cont) { flush(); run_i = i; run_s = slot; }
            run_n++;
            prev_i = i; prev_s = slot;
        }
        flush();
        gr.next_run = loop_pin ? (s % scratch_sz) : (s % gr.n_slots);
        for (int i : miss) cache_insert(gr, slots[i], il, true);
        const double t0 = now_s();
        if (use_mtlio && mtl_io_q && mtl_io_f) {
            if (!mjobs.empty()) {
                std::sort(mjobs.begin(), mjobs.end(), [](const MtlIOJob & a, const MtlIOJob & b) { return a.off < b.off; });
                if (@available(macOS 13.0, *)) {
                    id<MTLIOCommandBuffer> iocb = [mtl_io_q commandBuffer];
                    for (const auto & mj : mjobs) {
                        [iocb loadBuffer:mj.buf offset:mj.dst_off size:mj.len
                            sourceHandle:mtl_io_f sourceHandleOffset:mj.off];
                    }
                    if (use_mtlio_event && out_io_ev && ev_io) {
                        const uint64_t seq = ++ev_io_seq;
                        [iocb signalEvent:ev_io value:seq];
                        [iocb commit];
                        *out_io_ev = seq;
                        if (out_iocb) *out_iocb = iocb;
                    } else {
                        [iocb commit];
                        [iocb waitUntilCompleted];
                        if (iocb.status != MTLIOStatusComplete) { fprintf(stderr, "ink: MTLIO expert read failed\n"); abort(); }
                    }
                }
            }
        } else {
            std::sort(jobs.begin(), jobs.end(), [](const IOPool::Job & a, const IOPool::Job & b) { return a.off < b.off; });
            if (!io.run_all(jobs)) { fprintf(stderr, "ink: expert read failed\n"); abort(); }
        }
        for (int i = 0; i < n; ++i) io.wait(&gr.pending[slots[i]]);
        st.t_read += now_s() - t0;
        cur_pins.assign(slots, slots + n); cur_group = e.group;
    }

    // ---------------------------------------------------------- command buffers
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    id<MTLSharedEvent> ev_gpu = nil, ev_cpu = nil;
    uint64_t ev_seq = 0;
    double last_lm_wait_s[9] = {};
    ink_cpu::PCorePool cpu_pool;
    ink_cpu::PackedX cpu_px;
    std::vector<uint8_t> rescue_gu_buf, rescue_dn_buf;

    int   cpu_experts         = getenv("INK_CPU_EXPERTS")         ? std::max(0, std::min(N_USED - 1, atoi(getenv("INK_CPU_EXPERTS")))) : 0;
    int   cpu_experts_max_ctx = getenv("INK_CPU_EXPERTS_MAX_CTX") ? std::max(0, atoi(getenv("INK_CPU_EXPERTS_MAX_CTX"))) : 768; // 0 = unlimited
    int   cpu_threads         = getenv("INK_CPU_THREADS")         ? std::max(1, std::min(8, atoi(getenv("INK_CPU_THREADS")))) : 4;
    float cpu_rescue_tau      = getenv("INK_CPU_RESCUE_TAU")      ? (float) atof(getenv("INK_CPU_RESCUE_TAU")) : 0.0f;
    int   cpu_lm_pct          = getenv("INK_CPU_LM_PCT")          ? std::max(0, std::min(60, atoi(getenv("INK_CPU_LM_PCT")))) : 0;
    int   cpu_group_mask      = getenv("INK_CPU_GROUP_MASK")      ? atoi(getenv("INK_CPU_GROUP_MASK")) : 0; // 0 = all groups
    int   cpu_sleep_ms        = getenv("INK_CPU_SLEEP_MS")        ? std::max(0, atoi(getenv("INK_CPU_SLEEP_MS"))) : 0; // 0 = tight spin (proven fastest)
    bool  cpu_sdot            = !getenv("INK_CPU_SDOT") || atoi(getenv("INK_CPU_SDOT")) != 0;         // 1 = NEON SDOT Q3_K LM-head
    bool  cpu_moe_sdot        = getenv("INK_CPU_MOE_SDOT") && atoi(getenv("INK_CPU_MOE_SDOT")) != 0;  // 1 = NEON SDOT IQ2+Q2_0 MoE
    bool  cpu_prof            = getenv("INK_CPU_PROF") && atoi(getenv("INK_CPU_PROF")) != 0;

    struct CpuJob {
        int il, ip, eff_topk, cpu_k;
        uint64_t seq;
        bool is_lm;
        int lm_r0, lm_r1, lm_T;
    };
    std::vector<CpuJob> cpu_jobs;
    uint64_t cpu_tok_n = 0, cpu_exp_n = 0, cpu_rescue_ram = 0, cpu_rescue_ssd = 0;
    double   cpu_t_compute = 0, cpu_t_wait_gpu = 0, cpu_t_rescue_io = 0, cpu_t_lm = 0;
    uint64_t dec_gap_n = 0;
    double   dec_t_pre = 0, dec_t_sync = 0, dec_t_emb = 0, dec_t_enc = 0, dec_t_wait = 0, dec_t_gpu = 0, dec_t_post = 0;

    void ensure_cpu_pool() {
        if (cpu_pool.num_threads() != cpu_threads) cpu_pool.start(cpu_threads);
    }

    bool use_concurrent = !getenv("INK_SERIAL") || atoi(getenv("INK_SERIAL")) == 0;
    void begin() {
        cb = [queue commandBuffer];
        enc = use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                             : [cb computeCommandEncoder];
    }
    void bar() { if (use_concurrent && enc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
    void commit_async() {
        [enc endEncoding]; [cb commit];
        st.n_cb++;
        enc = nil; cb = nil;
    }
    void run_cpu_jobs_during_cb() {
        ensure_cpu_pool();
        const bool lm_only = (cpu_jobs.size() == 1 && cpu_jobs[0].is_lm);
        if (!lm_only) cpu_pool.begin_active();
        [enc endEncoding];
        [cb commit];
        const double tw0 = now_s();
        for (size_t ji = 0; ji < cpu_jobs.size(); ++ji) {
            const auto & job = cpu_jobs[ji];
            const double ts0 = now_s();
            const int lmt = (lm_only && job.lm_T >= 1 && job.lm_T <= 8) ? job.lm_T : 0;
            if (lmt > 0 && cpu_sleep_ms > 0) {
                const double est = last_lm_wait_s[lmt];
                const double margin = cpu_sleep_ms * 1e-3;
                if (est > margin + 0.002) {
                    const double sleep_s = std::min(est - margin, est * 0.85);
                    if (sleep_s > 0.002) usleep((useconds_t)(sleep_s * 1e6));
                }
            }
            while (ev_gpu.signaledValue < job.seq) {
                const MTLCommandBufferStatus s = cb.status;
                if (s == MTLCommandBufferStatusError || s == MTLCommandBufferStatusCompleted) break;
#if defined(__aarch64__)
                __asm__ __volatile__("yield" ::: "memory");
#endif
            }
            const double ts1 = now_s();
            cpu_t_wait_gpu += (ts1 - ts0);
            if (lmt > 0) {
                const double w = ts1 - ts0;
                double & est = last_lm_wait_s[lmt];
                if (est == 0.0) est = w;
                else if (w < est) est = 0.5 * est + 0.5 * w;
                else              est = 0.9 * est + 0.1 * w;
            }
            std::atomic_thread_fence(std::memory_order_acquire);

            if (job.is_lm) {
                if (lm_only) cpu_pool.begin_active();
                if (job.lm_T > 1) {
                    cpu_pool.run_q3k_lm_batch(
                        (const uint8_t *) lm_buf.contents + lm_off,
                        ggml_row_size(output.type, N_EMBD), N_EMBD, job.lm_T, n_vocab_pad,
                        job.lm_r0, job.lm_r1,
                        (const float *) b_x.contents, softcap,
                        (float *) b_logits.contents);
                } else {
                    cpu_pool.run_q3k_lm_slice(
                        (const uint8_t *) lm_buf.contents + lm_off,
                        ggml_row_size(output.type, N_EMBD), N_EMBD,
                        job.lm_r0, job.lm_r1,
                        (const float *) b_x.contents, softcap,
                        (float *) b_logits.contents, cpu_sdot);
                }
                if (lm_only) cpu_pool.end_active();
                cpu_t_lm += (now_s() - ts1);
                continue;
            }

            if (is_pack) {
                const Layer & l = L[job.ip];
                const size_t gu_nb01 = inkpack::moe_row_bytes((inkpack::MoeDtype) l.gu_q2l_dtype, N_EMBD);
                const size_t dn_nb01 = inkpack::moe_row_bytes((inkpack::MoeDtype) l.dn_q2l_dtype, n_ff);
                const int32_t * ids = (const int32_t *) b_ids.contents + (size_t) job.il * N_USED;
                const int gpu_k = job.eff_topk - job.cpu_k;
                bool any = false;
                for (int k = gpu_k; k < job.eff_topk; ++k) if (ids[k] >= 0) { any = true; break; }
                if (any) {
                    if (cpu_moe_sdot) cpu_px.pack_q8((const float *) b_x.contents, N_EMBD);
                    else              cpu_px.pack   ((const float *) b_x.contents, N_EMBD);
                    const uint8_t * mb = (const uint8_t *) moe_bank.contents;
                    for (int k = gpu_k; k < job.eff_topk; ++k) {
                        const int32_t ex = ids[k];
                        if (ex < 0) continue;
                        float * y_dst = (float *) b_y_d.contents + (size_t) k * N_EMBD;
                        cpu_pool.run_expert_q2l(
                            l.gu_q2l_dtype, mb + l.gu_pack_off + (size_t) ex * l.gu_pack_stride, gu_nb01,
                            l.dn_q2l_dtype, mb + l.dn_pack_off + (size_t) ex * l.dn_pack_stride, dn_nb01,
                            N_EMBD, n_ff, situ_beta, situ_lambda, cpu_px, y_dst, cpu_moe_sdot);
                        cpu_exp_n++;
                    }
                }
                cpu_t_compute += (now_s() - ts1);
                std::atomic_thread_fence(std::memory_order_release);
                ev_cpu.signaledValue = job.seq;
                continue;
            }

            const Layer & l = L[job.ip];
            const ExpertSrc & e = l.ex;
            const Group & gr = groups[e.group];
            const size_t gu_nb01 = ggml_row_size(gr.gu_type, N_EMBD);
            const size_t dn_nb01 = ggml_row_size(gr.dn_type, N_FF);
            const int32_t * ids = (const int32_t *) b_ids.contents + (size_t) job.il * N_USED;
            const float   * rsc = (const float *) b_rscale.contents + (size_t) job.il * N_USED;
            const int gpu_k = job.eff_topk - job.cpu_k;

            bool any = false;
            for (int k = gpu_k; k < job.eff_topk; ++k) if (ids[k] != -1) { any = true; break; }
            if (any) {
                if (cpu_moe_sdot && gr.gu_type != GGML_TYPE_IQ1_S) cpu_px.pack_q8((const float *) b_x.contents, N_EMBD);
                else                                               cpu_px.pack((const float *) b_x.contents, N_EMBD);
                for (int k = gpu_k; k < job.eff_topk; ++k) {
                    const int32_t sl = ids[k];
                    if (sl == -1) continue;
                    float * y_dst = (float *) b_y_d.contents + (size_t) k * N_EMBD;
                    if (sl >= 0) {
                        cpu_pool.run_expert(
                            gr.gu_type, (const uint8_t *) gr.gu_bank.contents + (size_t) sl * gr.gu_bytes, gu_nb01,
                            gr.dn_type, (const uint8_t *) gr.dn_bank.contents + (size_t) sl * gr.dn_bytes, dn_nb01,
                            N_EMBD, N_FF, rsc[k], situ_beta, situ_lambda, cpu_px, y_dst, cpu_moe_sdot);
                        cpu_exp_n++;
                    } else {
                        const int ex = -sl - 2;
                        const int64_t key = (int64_t) job.ip * N_EXPERT + ex;
                        auto it = gr.slot_of.find(key);
                        if (it != gr.slot_of.end() && gr.pending[it->second].load() == 0) {
                            const int s2 = it->second;
                            cpu_pool.run_expert(
                                gr.gu_type, (const uint8_t *) gr.gu_bank.contents + (size_t) s2 * gr.gu_bytes, gu_nb01,
                                gr.dn_type, (const uint8_t *) gr.dn_bank.contents + (size_t) s2 * gr.dn_bytes, dn_nb01,
                                N_EMBD, N_FF, rsc[k], situ_beta, situ_lambda, cpu_px, y_dst, cpu_moe_sdot);
                            cpu_rescue_ram++;
                            cpu_exp_n++;
                        } else {
                            const double tio0 = now_s();
                            std::vector<IOPool::Job> rjobs;
                            const size_t gu_half = (e.gu_bytes / 2 + 4095) & ~(size_t) 4095;
                            const size_t dn_half = (e.dn_bytes / 2 + 4095) & ~(size_t) 4095;
                            rjobs.push_back({fd, e.gu_off + (uint64_t) ex * e.gu_bytes, gu_half, rescue_gu_buf.data()});
                            rjobs.push_back({fd, e.gu_off + (uint64_t) ex * e.gu_bytes + gu_half, e.gu_bytes - gu_half, rescue_gu_buf.data() + gu_half});
                            rjobs.push_back({fd, e.dn_off + (uint64_t) ex * e.dn_bytes, dn_half, rescue_dn_buf.data()});
                            rjobs.push_back({fd, e.dn_off + (uint64_t) ex * e.dn_bytes + dn_half, e.dn_bytes - dn_half, rescue_dn_buf.data() + dn_half});
                            io.run_all(rjobs);
                            cpu_t_rescue_io += (now_s() - tio0);
                            st.bytes_read += e.gu_bytes + e.dn_bytes;
                            cpu_pool.run_expert(
                                gr.gu_type, rescue_gu_buf.data(), gu_nb01,
                                gr.dn_type, rescue_dn_buf.data(), dn_nb01,
                                N_EMBD, N_FF, rsc[k], situ_beta, situ_lambda, cpu_px, y_dst, cpu_moe_sdot);
                            cpu_rescue_ssd++;
                            cpu_exp_n++;
                        }
                    }
                }
            }
            cpu_t_compute += (now_s() - ts1);
            std::atomic_thread_fence(std::memory_order_release);
            ev_cpu.signaledValue = job.seq;
        }
        if (!lm_only) cpu_pool.end_active();
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "ink: Metal CB error (hybrid): %s\n", cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
        }
        st.t_wait += now_s() - tw0;
        for (id<MTLCommandBuffer> ecb : early_cbs) {
            st.t_gpu += ecb.GPUEndTime - ecb.GPUStartTime;
            st.n_cb++;
        }
        early_cbs.clear();
        st.t_gpu += cb.GPUEndTime - cb.GPUStartTime;
        st.n_cb++;
        cpu_tok_n++;
        cpu_jobs.clear();
        enc = nil; cb = nil;
    }
    void end_wait() {
        if (!cpu_jobs.empty()) {
            run_cpu_jobs_during_cb();
            return;
        }
        [enc endEncoding]; [cb commit];
        const double t0 = now_s();
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "ink: Metal CB error: %s\n", cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
        }
        st.t_wait += now_s() - t0;
        for (id<MTLCommandBuffer> ecb : early_cbs) {
            st.t_gpu += ecb.GPUEndTime - ecb.GPUStartTime;
            st.n_cb++;
        }
        early_cbs.clear();
        st.t_gpu += cb.GPUEndTime - cb.GPUStartTime;
        if (prof) { prof_t[prof_cur] += cb.GPUEndTime - cb.GPUStartTime; prof_cur = "start"; }
        st.n_cb++;
        enc = nil; cb = nil;
    }
    bool prof = getenv("INK_PROF") != nullptr;
    bool pg_study = getenv("INK_PREGATE_STUDY") != nullptr;
    int pg_K = getenv("INK_PREGATE_K") ? atoi(getenv("INK_PREGATE_K")) : 12;
    // lossy (off by default): skip a non-resident expert whose routing-weight share is below defer_tau; it is read in
    // the background for later tokens and the kept experts are renormalized. defer_tau >= 1 skips every miss.
    int topk = getenv("INK_TOPK") ? std::max(1, std::min(N_USED, atoi(getenv("INK_TOPK")))) : N_USED;   // lossy if < 8
    int n_passes = getenv("INK_PASSES") ? std::max(1, std::min(N_PASSES, atoi(getenv("INK_PASSES")))) : N_PASSES;
    float defer_tau = getenv("INK_DEFER") ? (float) atof(getenv("INK_DEFER")) : 0.0f;
    float cache_prior = getenv("INK_CACHE_PRIOR") ? (float) atof(getenv("INK_CACHE_PRIOR")) : 0.0f;
    float cache_prior_core = getenv("INK_PRIOR_CORE") ? (float) atof(getenv("INK_PRIOR_CORE")) : -1.0f;
    float prob_tau = getenv("INK_PROB_TAU") ? (float) atof(getenv("INK_PROB_TAU")) : 0.0f;
    float top_p    = getenv("INK_TOP_P")    ? (float) atof(getenv("INK_TOP_P"))    : 0.0f;
    float top_p_p0 = getenv("INK_TOP_P_P0") ? (float) atof(getenv("INK_TOP_P_P0")) : -1.0f;
    float top_p_p1 = getenv("INK_TOP_P_P1") ? (float) atof(getenv("INK_TOP_P_P1")) : -1.0f;
    float top_p_p2 = getenv("INK_TOP_P_P2") ? (float) atof(getenv("INK_TOP_P_P2")) : -1.0f;
    float top_p_pre  = getenv("INK_TOP_P_PRE")  ? (float) atof(getenv("INK_TOP_P_PRE"))  : -1.0f;
    float top_p_coda = getenv("INK_TOP_P_CODA") ? (float) atof(getenv("INK_TOP_P_CODA")) : -1.0f;
    int   min_k    = getenv("INK_MIN_K")    ? atoi(getenv("INK_MIN_K")) : 4;
    int   min_k_p0 = getenv("INK_MIN_K_P0") ? atoi(getenv("INK_MIN_K_P0")) : -1;
    int   min_k_p1 = getenv("INK_MIN_K_P1") ? atoi(getenv("INK_MIN_K_P1")) : -1;
    int   min_k_p2 = getenv("INK_MIN_K_P2") ? atoi(getenv("INK_MIN_K_P2")) : -1;
    int   topk_p0  = getenv("INK_TOPK_P0")  ? std::max(1, std::min(N_USED, atoi(getenv("INK_TOPK_P0")))) : -1;
    int   topk_p1  = getenv("INK_TOPK_P1")  ? std::max(1, std::min(N_USED, atoi(getenv("INK_TOPK_P1")))) : -1;
    int   topk_p2  = getenv("INK_TOPK_P2")  ? std::max(1, std::min(N_USED, atoi(getenv("INK_TOPK_P2")))) : -1;
    bool  protect_p0 = getenv("INK_PROTECT_P0") && atoi(getenv("INK_PROTECT_P0")) != 0;
    bool  protect_p2 = getenv("INK_PROTECT_P2") && atoi(getenv("INK_PROTECT_P2")) != 0;
    bool  res_top_p  = getenv("INK_RES_TOP_P")  && atoi(getenv("INK_RES_TOP_P"))  != 0;
    int   coact_pf   = getenv("INK_COACT_PF")   ? atoi(getenv("INK_COACT_PF")) : 0;
    std::vector<uint8_t> trans_tbl;
    int   prev_top0[N_PHYS] = {};
    float miss_sub_ratio = getenv("INK_MISS_SUB_RATIO") ? (float) atof(getenv("INK_MISS_SUB_RATIO"))
                         : ((getenv("INK_MISS_DROP") && atoi(getenv("INK_MISS_DROP")) != 0) ? 100.0f : -1.0f);
    int   miss_min_res = getenv("INK_MISS_MIN_RES") ? std::max(1, std::min(N_USED, atoi(getenv("INK_MISS_MIN_RES")))) : 1;
    bool  pf_prio = getenv("INK_PF_PRIO") ? (atoi(getenv("INK_PF_PRIO")) != 0) : (cache_alg > 0 || miss_sub_ratio >= 0.0f);
    int   prefill_cap = getenv("INK_PREFILL_CAP") ? std::max(N_USED, std::min(N_EXPERT, atoi(getenv("INK_PREFILL_CAP")))) : N_EXPERT;
    int   prefill_topk = getenv("INK_PREFILL_TOPK") ? std::max(1, std::min(N_USED, atoi(getenv("INK_PREFILL_TOPK")))) : 0;
    bool  core_tau = getenv("INK_CORE_TAU") && atoi(getenv("INK_CORE_TAU")) != 0;
    bool fused_moe = !getenv("INK_FUSED_MOE") || atoi(getenv("INK_FUSED_MOE")) != 0;
    int  fused_dn  = getenv("INK_FUSED_DN") ? atoi(getenv("INK_FUSED_DN")) : 3;
    int  xxs_mode  = getenv("INK_XXS_MODE") ? atoi(getenv("INK_XXS_MODE")) : 3;
    bool fused_dense = !getenv("INK_FUSED_DENSE") || atoi(getenv("INK_FUSED_DENSE")) != 0;
    bool fused_qkv   = !getenv("INK_FUSED_QKV")   || atoi(getenv("INK_FUSED_QKV"))   != 0;
    bool fused_lm_q3 = getenv("INK_FUSED_LM_Q3")  && atoi(getenv("INK_FUSED_LM_Q3")) != 0;
    bool gpu_route = getenv("INK_GPU_ROUTE") && atoi(getenv("INK_GPU_ROUTE")) != 0;
    bool gpu_route_active = false;
    size_t defer_queue_max = getenv("INK_DEFER_Q") ? (size_t) atoi(getenv("INK_DEFER_Q")) : 48;
    int pf_K = getenv("INK_PREFETCH_K") ? atoi(getenv("INK_PREFETCH_K")) : 0;   // rejected on this SSD: see PLAN.md
    std::vector<int> pg_pred;            // predicted experts for the next visit (physical layer pg_layer)
    int pg_layer = -1;
    uint64_t pg_miss = 0, pg_miss_caught = 0, pg_pred_n = 0, pg_pred_used = 0, pg_pred_uncached = 0;
    bool seq_prefill = !getenv("INK_SEQ") || atoi(getenv("INK_SEQ")) != 0;
    const char * prof_cur = "start";
    std::map<std::string, double> prof_t;
    void tag(const char * name) {
        if (!prof || !enc) return;
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        prof_t[prof_cur] += cb.GPUEndTime - cb.GPUStartTime;
        prof_cur = name;
        begin();
    }
    void prof_report() {
        double tot = 0; for (auto & [k, v] : prof_t) tot += v;
        std::vector<std::pair<double, std::string>> v; for (auto & [k, t] : prof_t) v.push_back({t, k});
        std::sort(v.rbegin(), v.rend());
        fprintf(stderr, "profile (GPU time, %.1f ms total):\n", tot * 1e3);
        for (auto & [t, k] : v) fprintf(stderr, "  %-14s %8.2f ms  %5.1f%%\n", k.c_str(), t * 1e3, 100 * t / tot);
        prof_t.clear();
    }
    void dumpbuf(const std::string & name, id<MTLBuffer> b, size_t n, size_t off = 0) {
        if (dump) dump(name, (const float *) ((uint8_t *) b.contents + off), n);
    }
    void sync_dump() { end_wait(); begin(); }

    int arena_n = 0;
    static constexpr int ARENA_TMP = 0;                  // row 0 holds the temporary norm(cur) of each mix
    int arena_add(id<MTLBuffer> x, int T, int row = -1) {
        const int r = row >= 0 ? row : arena_n++;
        if (r >= ARENA_ROWS) { fprintf(stderr, "ink: arena overflow\n"); abort(); }
        rmsnorm(enc, x, 0, nullptr, 0, b_arena, (size_t) r * UB * N_EMBD * 4, N_EMBD, T, 1e-6f);
        return r;
    }

    static bool ctrl_up_fast_type(ggml_type t) {
        return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_F16;
    }
    void ctrl_down_dispatch(const Wt & w, id<MTLBuffer> gb, size_t goff, id<MTLBuffer> gdb, size_t gdoff, int T) {
        if (T == 1 && w.type == GGML_TYPE_Q4_0) {
            struct { int32_t ne00, ne01; uint64_t nb01; } a = {(int32_t) w.ne[0], (int32_t) w.ne[1], ggml_row_size(w.type, w.ne[0])};
            [enc setComputePipelineState:pipe_lit("ink_ctrl_down_q4_0")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:res offset:w.off atIndex:1];
            [enc setBuffer:gb offset:goff atIndex:2];
            [enc setBuffer:gdb offset:gdoff atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w.ne[1] + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (T == 1) {
            mv(enc, w.type, w.ne[0], w.ne[1], res, w.off, gb, goff, gdb, gdoff);
        } else {
            mv_batch_ggml(enc, w.type, w.ne[0], w.ne[1], res, w.off, gb, goff, T, gdb, gdoff);
        }
    }
    void ctrl_up_mix_dispatch(const Wt & wg, const Wt & wf, id<MTLBuffer> gdb, size_t gdoff, size_t msg_off, id<MTLBuffer> xb, int T) {
        struct { int32_t ne01, T; uint64_t nb01; } a = {(int32_t) wg.ne[1], T, ggml_row_size(wg.type, wg.ne[0])};
        const char * fn = wg.type == GGML_TYPE_Q4_0 ? "ink_ctrl_up_mix_q4_0"
                        : (wg.type == GGML_TYPE_Q8_0 ? "ink_ctrl_up_mix_q8_0" : "ink_ctrl_up_mix_f16");
        [enc setComputePipelineState:pipe_lit(fn)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:res offset:wg.off atIndex:1];
        [enc setBuffer:res offset:wf.off atIndex:2];
        [enc setBuffer:gdb offset:gdoff atIndex:3];
        [enc setBuffer:b_msg offset:msg_off atIndex:4];
        [enc setBuffer:xb offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((wg.ne[1] + 255) / 256, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // loop control: x = x - tanh(forget)*x + tanh(gain)*message[c]
    void control(const Layer & l, int c, id<MTLBuffer> xb, int T) {
        const size_t msg_off = (size_t) c * T * N_EMBD * 4;
        rmsnorm(enc, xb, 0, nullptr, 0, b_g, 0, N_EMBD, T, 1e-6f, 2 * N_EMBD);
        rmsnorm(enc, b_msg, msg_off, nullptr, 0, b_g, N_EMBD * 4, N_EMBD, T, 1e-6f, 2 * N_EMBD);
        bar();
        if (T <= 8 && fused_dense && ctrl_up_fast_type(l.ctrl_gain[c].type)) {
            ctrl_down_dispatch(l.ctrl_down[c], b_g, 0, b_gd, 0, T);
            bar();
            ctrl_up_mix_dispatch(l.ctrl_gain[c], l.ctrl_forget[c], b_gd, 0, msg_off, xb, T);
            bar();
            return;
        }
        proj(enc, l.ctrl_down[c], b_g, T, b_gd);
        bar();
        proj(enc, l.ctrl_gain[c], b_gd, T, b_gain);
        proj(enc, l.ctrl_forget[c], b_gd, T, b_forget);
        bar();
        EW a = {T * N_EMBD, 0, 0, 0, 0};
        [enc setComputePipelineState:pipe_lit("ink_control_mix")];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:xb offset:0 atIndex:1]; [enc setBuffer:b_msg offset:msg_off atIndex:2];
        [enc setBuffer:b_gain offset:0 atIndex:3]; [enc setBuffer:b_forget offset:0 atIndex:4]; [enc setBuffer:xb offset:0 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(a.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        bar();
    }

    // Concurrent loop control for c=0,1,2 (Q, K, V): collapses 12 barriers -> 3 barriers and triples GPU occupancy!
    void control_batch3(const Layer & l, id<MTLBuffer> b0, id<MTLBuffer> b1, id<MTLBuffer> b2, int T) {
        id<MTLBuffer> in[3] = {b0, b1, b2};
        for (int c = 0; c < 3; ++c) {
            const size_t msg_off = (size_t) c * T * N_EMBD * 4;
            const size_t g_off   = (size_t) c * T * 2 * N_EMBD * 4;
            rmsnorm(enc, in[c], 0, nullptr, 0, b_g_c3, g_off, N_EMBD, T, 1e-6f, 2 * N_EMBD);
            rmsnorm(enc, b_msg, msg_off, nullptr, 0, b_g_c3, g_off + N_EMBD * 4, N_EMBD, T, 1e-6f, 2 * N_EMBD);
        }
        bar();
        for (int c = 0; c < 3; ++c) {
            const size_t g_off  = (size_t) c * T * 2 * N_EMBD * 4;
            const size_t gd_off = (size_t) c * T * 64 * 4;
            ctrl_down_dispatch(l.ctrl_down[c], b_g_c3, g_off, b_gd_c3, gd_off, T);
        }
        bar();
        for (int c = 0; c < 3; ++c) {
            const size_t msg_off = (size_t) c * T * N_EMBD * 4;
            const size_t gd_off  = (size_t) c * T * 64 * 4;
            ctrl_up_mix_dispatch(l.ctrl_gain[c], l.ctrl_forget[c], b_gd_c3, gd_off, msg_off, in[c], T);
        }
        bar();
    }

    // ---------------------------------------------------------- one layer visit for T tokens at positions pos0..pos0+T-1
    void layer(int il, int ip, int T, std::vector<int> & blocks, const std::vector<int> * bank, int bank_out) {
        if (visit_skip_all(il)) {
            if (ip % BLOCK == 0) { blocks.push_back(arena_add(b_cur, T)); bar(); }
            return;
        }
        const Layer & l = L[ip];
        const bool swa = l.swa, loop = bank != nullptr;
        const int pos0 = n_past;
        const std::string sfx = "-" + std::to_string(il);
        const size_t row = (size_t) T * N_EMBD;
        id<MTLBuffer> in[3] = {b_in[0], b_in[1], b_in[2]};

        tag("mix_in");
        copy(enc, b_cur, 0, b_inpSA, 0, (int) row);
        if (l.attn_res_query.ok()) {
            std::vector<int> stt = blocks; stt.push_back(arena_add(b_cur, T, ARENA_TMP));
            bar();
            const int nq = (int) l.attn_res_query.ne[1];
            if (swa && !loop && nq == 1) {
                mix(enc, stt, res, l.attn_res_query.off, nq, T, in[0], 0);
            } else {
                mix(enc, stt, res, l.attn_res_query.off, nq, T, b_mixq, 0);
                bar();
                const int n_cp = (swa && !loop) ? 1 : 3;
                for (int j = 0; j < n_cp; ++j) copy(enc, b_mixq, (size_t) (swa ? 0 : j) * row * 4, in[j], 0, (int) row);
            }
        } else {
            const int n_cp = (swa && !loop) ? 1 : 3;
            for (int j = 0; j < n_cp; ++j) copy(enc, b_cur, 0, in[j], 0, (int) row);
        }
        bar();
        tag("loop_ctrl");
        if (loop) {
            std::vector<int> stt = *bank; stt.push_back(bank_out);
            mix(enc, stt, res, l.msg_query.off, 4, T, b_msg, 1);
            bar();
            if (T <= 8 && fused_dense && ctrl_up_fast_type(l.ctrl_gain[0].type)) {
                control_batch3(l, in[0], in[1], in[2], T);
            } else {
                for (int j = 0; j < 3; ++j) control(l, j, in[j], T);
            }
        }
        tag("norms");
        if (swa) {
            for (int j = 0; j < (loop ? 3 : 1); ++j) rmsnorm(enc, in[j], 0, &l.attn_norm, 1, in[j], 0, N_EMBD, T, eps);
            if (!loop) { in[1] = in[0]; in[2] = in[0]; }
        } else {
            rmsnorm(enc, in[0], 0, &l.q_inp_norm, 1, in[0], 0, N_EMBD, T, eps);
            rmsnorm(enc, in[1], 0, &l.k_inp_norm, 1, in[1], 0, N_EMBD, T, eps);
            rmsnorm(enc, in[2], 0, &l.v_inp_norm, 1, in[2], 0, N_EMBD, T, eps);
        }
        bar();
        if (calib) {
            end_wait();
            if (swa) {
                const int n_in = loop ? 3 : 1;
                for (int j = 0; j < n_in; ++j)
                    CalibData::add_sq_rows(&calib->attn_q_sq[(size_t) ip * N_EMBD], (const float *) in[j].contents, T, N_EMBD);
                calib->attn_q_cnt[ip] += (uint64_t) T * n_in;
            } else {
                CalibData::add_sq_rows(&calib->attn_q_sq[(size_t) ip * N_EMBD], (const float *) in[0].contents, T, N_EMBD);
                CalibData::add_sq_rows(&calib->attn_k_sq[(size_t) ip * N_EMBD], (const float *) in[1].contents, T, N_EMBD);
                CalibData::add_sq_rows(&calib->attn_v_sq[(size_t) ip * N_EMBD], (const float *) in[2].contents, T, N_EMBD);
                calib->attn_q_cnt[ip] += T; calib->attn_k_cnt[ip] += T; calib->attn_v_cnt[ip] += T;
            }
            begin();
        }
        tag("qkv_proj");
        if (l.attn_qgr.ok()) {
            // .inkpack pre-fused attn_qgr: 1 launch instead of 3..5 for BOTH prefill (mm) AND decode (mv / mv_batch)!
            proj(enc, l.attn_qgr, in[0], T, b_qgr);
            if (!l.qgr_has_kv) {
                proj(enc, l.wk, in[1], T, b_kpre);
                proj(enc, l.wv, in[2], T, b_vpre);
            }
            proj(enc, l.sink_proj, in[0], T, b_sink);
            if (!swa) { proj(enc, l.k_conv_proj, in[1], T, b_dk); proj(enc, l.v_conv_proj, in[2], T, b_dv); }
            bar();
            struct { int32_t T, tot, has_kv; } sqa = {T, (int32_t) l.attn_qgr.ne[1], l.qgr_has_kv ? 1 : 0};
            [enc setComputePipelineState:pipe_lit("ink_split_qgr")];
            [enc setBytes:&sqa length:sizeof(sqa) atIndex:0];
            [enc setBuffer:b_qgr offset:0 atIndex:1];
            [enc setBuffer:b_q offset:0 atIndex:2];
            [enc setBuffer:b_gate offset:0 atIndex:3];
            [enc setBuffer:b_r offset:0 atIndex:4];
            [enc setBuffer:b_kpre offset:0 atIndex:5];
            [enc setBuffer:b_vpre offset:0 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(sqa.tot / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (T == 1 && fused_qkv && l.wq.type == GGML_TYPE_Q4_0 &&
            l.wgate.type == l.wq.type && l.rel.type == l.wq.type) {
            const bool fuse_kv = (swa && !loop && l.wk.type == l.wq.type && l.wv.type == l.wq.type);
            struct { int32_t ne00, n0, n1, n2, n3, n4; uint64_t nb01, off0, off1, off2, off3, off4; } qa = {
                (int32_t) l.wq.ne[0], (int32_t) l.wq.ne[1], (int32_t) l.wgate.ne[1], (int32_t) l.rel.ne[1],
                fuse_kv ? (int32_t) l.wk.ne[1] : 0, fuse_kv ? (int32_t) l.wv.ne[1] : 0,
                ggml_row_size(l.wq.type, l.wq.ne[0]),
                l.wq.off, l.wgate.off, l.rel.off,
                fuse_kv ? l.wk.off : 0, fuse_kv ? l.wv.off : 0
            };
            const int tot = qa.n0 + qa.n1 + qa.n2 + qa.n3 + qa.n4;
            const bool is_q4 = (l.wq.type == GGML_TYPE_Q4_0);
            [enc setComputePipelineState:pipe_lit(is_q4 ? "ink_mv_q4_0_qgr" : "ink_mv_q4_K_qgr")];
            [enc setBytes:&qa length:sizeof(qa) atIndex:0];
            [enc setBuffer:res offset:0 atIndex:1];
            [enc setBuffer:in[0] offset:0 atIndex:2];
            [enc setBuffer:b_q offset:0 atIndex:3];
            [enc setBuffer:b_gate offset:0 atIndex:4];
            [enc setBuffer:b_r offset:0 atIndex:5];
            [enc setBuffer:b_kpre offset:0 atIndex:6];
            [enc setBuffer:b_vpre offset:0 atIndex:7];
            const int rptg = is_q4 ? 8 : 4;
            [enc dispatchThreadgroups:MTLSizeMake((tot + rptg - 1) / rptg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            if (!fuse_kv) {
                proj(enc, l.wk, in[1], T, b_kpre);
                proj(enc, l.wv, in[2], T, b_vpre);
            }
            proj(enc, l.sink_proj, in[0], T, b_sink);
            if (!swa) { proj(enc, l.k_conv_proj, in[1], T, b_dk); proj(enc, l.v_conv_proj, in[2], T, b_dv); }
        } else {
            proj(enc, l.wq, in[0], T, b_q);
            proj(enc, l.wk, in[1], T, b_kpre);
            proj(enc, l.wv, in[2], T, b_vpre);
            proj(enc, l.rel, in[0], T, b_r);
            proj(enc, l.sink_proj, in[0], T, b_sink);
            proj(enc, l.wgate, in[0], T, b_gate);
            if (!swa) { proj(enc, l.k_conv_proj, in[1], T, b_dk); proj(enc, l.v_conv_proj, in[2], T, b_dv); }
        }
        bar();
        const int rg = swa ? ring : 0;
        const bool fuse_pf_kv = getenv("INK_FUSED_PF_KV") && atoi(getenv("INK_FUSED_PF_KV")) != 0;
        if ((T <= 8 || fuse_pf_kv) && !dump && fused_dense) {
            tag("conv_kv");
            const float eff_alpha = swa ? 0.0f : log_alpha;
            {
                struct { int32_t n, nrows; float eps; int32_t has_w, w_rows; float log_alpha, pos0; int32_t log_floor, n_heads_row; } a =
                    {HEAD_DIM, T * N_HEAD, qk_clip, 1, N_HEAD, eff_alpha, (float) pos0, log_floor, N_HEAD};
                [enc setComputePipelineState:pipe_lit("ink_l2clip_tau")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_q offset:0 atIndex:1];
                [enc setBuffer:res offset:l.q_clip.off atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T * N_HEAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
                struct { int32_t n, nrows; float eps; int32_t has_w, w_rows; float log_alpha, pos0; int32_t log_floor, n_heads_row; } a =
                    {N_REL, T * N_HEAD, rel_clip, 1, N_HEAD, eff_alpha, (float) pos0, log_floor, N_HEAD};
                [enc setComputePipelineState:pipe_lit("ink_l2clip_tau")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_r offset:0 atIndex:1];
                [enc setBuffer:res offset:l.rel_clip.off atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T * N_HEAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            const int32_t has_tr = (verify_mode && b_hist_trace) ? 1 : 0;
            const int32_t cell0 = swa ? pos0 % ring : pos0;
            const float kv_norm = 1.0f / sqrtf((swa ? 1.0f : 2.0f) * N_CONV + 1.0f);
            {
                struct { int32_t C, off, n_heads; float norm; int32_t T, ch_total, slot, n_slot, has_trace, cell0, ring, is_v; float eps_or_clip; } a =
                    {KV_W, OFF_K, swa ? 0 : N_HEAD_KV, kv_norm, T, N_CH, il, N_SLOT, has_tr, cell0, rg, 0, qk_clip};
                [enc setComputePipelineState:pipe_lit(kv_q8 ? "ink_conv_kv_fused_q8" : "ink_conv_kv_fused")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_kpre offset:0 atIndex:1];
                [enc setBuffer:res offset:l.k_conv.off atIndex:2];
                [enc setBuffer:(swa ? b_kpre : b_dk) offset:0 atIndex:3];
                [enc setBuffer:hist offset:0 atIndex:4];
                [enc setBuffer:(has_tr ? b_hist_trace : hist) offset:0 atIndex:5];
                [enc setBuffer:kc[il] offset:0 atIndex:6];
                if (kv_q8) [enc setBuffer:ks[il] offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(N_HEAD_KV, 1, 1) threadsPerThreadgroup:MTLSizeMake(HEAD_DIM, 1, 1)];
            }
            {
                struct { int32_t C, off, n_heads; float norm; int32_t T, ch_total, slot, n_slot, has_trace, cell0, ring, is_v; float eps_or_clip; } a =
                    {KV_W, OFF_V, swa ? 0 : N_HEAD_KV, kv_norm, T, N_CH, il, N_SLOT, has_tr, cell0, rg, 1, eps};
                [enc setComputePipelineState:pipe_lit(kv_q8 ? "ink_conv_kv_fused_q8" : "ink_conv_kv_fused")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_vpre offset:0 atIndex:1];
                [enc setBuffer:res offset:l.v_conv.off atIndex:2];
                [enc setBuffer:(swa ? b_vpre : b_dv) offset:0 atIndex:3];
                [enc setBuffer:hist offset:0 atIndex:4];
                [enc setBuffer:(has_tr ? b_hist_trace : hist) offset:0 atIndex:5];
                [enc setBuffer:vc[il] offset:0 atIndex:6];
                if (kv_q8) [enc setBuffer:vs[il] offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(N_HEAD_KV, 1, 1) threadsPerThreadgroup:MTLSizeMake(HEAD_DIM, 1, 1)];
            }
            bar();
        } else {
            tag("conv_kv");
            conv(enc, b_kpre, l.k_conv, swa ? nil : b_dk, swa ? 0 : N_HEAD_KV, il, OFF_K, KV_W, T, b_k);
            conv(enc, b_vpre, l.v_conv, swa ? nil : b_dv, swa ? 0 : N_HEAD_KV, il, OFF_V, KV_W, T, b_v);
            bar();
            tag("clip_norm");
            l2clip(enc, b_q, &l.q_clip, N_HEAD, HEAD_DIM, T * N_HEAD, qk_clip);
            l2clip(enc, b_k, nullptr, 0, HEAD_DIM, T * N_HEAD_KV, qk_clip);
            rmsnorm(enc, b_v, 0, nullptr, 0, b_v, 0, HEAD_DIM, T * N_HEAD_KV, eps);
            l2clip(enc, b_r, &l.rel_clip, N_HEAD, N_REL, T * N_HEAD, rel_clip);
            bar();
            if (!swa) {
                ew(enc, "ink_scale_tau", {T * N_Q, log_alpha, (float) pos0, N_Q, log_floor}, {b_q});
                ew(enc, "ink_scale_tau", {T * N_REL * N_HEAD, log_alpha, (float) pos0, N_REL * N_HEAD, log_floor}, {b_r});
                bar();
            }
            tag("kv_store");
            {
                struct { int32_t width, cell0, ring, T; } a = {KV_W, swa ? pos0 % ring : pos0, rg, T};
                if (kv_q8) {
                    [enc setComputePipelineState:pipe_lit("ink_kv_store_q8")];
                    [enc setBytes:&a length:sizeof(a) atIndex:0];
                    [enc setBuffer:b_k offset:0 atIndex:1]; [enc setBuffer:b_v offset:0 atIndex:2];
                    [enc setBuffer:kc[il] offset:0 atIndex:3]; [enc setBuffer:vc[il] offset:0 atIndex:4];
                    [enc setBuffer:ks[il] offset:0 atIndex:5]; [enc setBuffer:vs[il] offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(KV_W / 32, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:pipe_lit("ink_kv_store")];
                    [enc setBytes:&a length:sizeof(a) atIndex:0];
                    [enc setBuffer:b_k offset:0 atIndex:1]; [enc setBuffer:b_v offset:0 atIndex:2];
                    [enc setBuffer:kc[il] offset:0 atIndex:3]; [enc setBuffer:vc[il] offset:0 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(KV_W, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            bar();
        }
        bool gate_fused = false;
        {
            const int last = pos0 + T - 1;
            struct { int32_t n_head, n_kv_heads, head_dim, n_rel, pos0, last, n_cells, ring, window, extent; float scale; } a =
                {N_HEAD, N_HEAD_KV, HEAD_DIM, N_REL, pos0, last, swa ? std::min(last + 1, ring) : last + 1, rg,
                 swa ? N_SWA : 0, l.extent, 1.0f / sqrtf((float) HEAD_DIM)};
        tag("attention");
            const bool use_fa2 = (T >= 32) && (!getenv("INK_FA2") || atoi(getenv("INK_FA2")) != 0);
            if (use_fa2) {
                const int32_t T32 = T;
                [enc setComputePipelineState:pipe_lit(kv_q8 ? "ink_attn_fa2_q8" : "ink_attn_fa2")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_q offset:0 atIndex:1];
                [enc setBuffer:kc[il] offset:0 atIndex:2]; [enc setBuffer:vc[il] offset:0 atIndex:3];
                [enc setBuffer:b_r offset:0 atIndex:4]; [enc setBuffer:res offset:l.rel_bias.off atIndex:5];
                [enc setBuffer:b_sink offset:0 atIndex:6]; [enc setBuffer:b_att offset:0 atIndex:7];
                [enc setBytes:&T32 length:sizeof(T32) atIndex:8];
                if (kv_q8) { [enc setBuffer:ks[il] offset:0 atIndex:9]; [enc setBuffer:vs[il] offset:0 atIndex:10]; }
                [enc dispatchThreadgroups:MTLSizeMake(N_HEAD, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else if (T >= 16) {
                const int32_t T32 = T;
                [enc setComputePipelineState:pipe_lit(kv_q8 ? "ink_attn_prefill_q8" : "ink_attn_prefill")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_q offset:0 atIndex:1];
                [enc setBuffer:kc[il] offset:0 atIndex:2]; [enc setBuffer:vc[il] offset:0 atIndex:3];
                [enc setBuffer:b_r offset:0 atIndex:4]; [enc setBuffer:res offset:l.rel_bias.off atIndex:5];
                [enc setBuffer:b_sink offset:0 atIndex:6]; [enc setBuffer:b_att offset:0 atIndex:7];
                [enc setBytes:&T32 length:sizeof(T32) atIndex:8];
                if (kv_q8) { [enc setBuffer:ks[il] offset:0 atIndex:9]; [enc setBuffer:vs[il] offset:0 atIndex:10]; }
                [enc dispatchThreadgroups:MTLSizeMake(N_HEAD_KV, (T + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                const int32_t apply_g = fused_dense ? 1 : 0;
                gate_fused = (apply_g != 0);
                [enc setComputePipelineState:pipe_lit(kv_q8 ? "ink_attn_q8" : "ink_attn")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_q offset:0 atIndex:1];
                [enc setBuffer:kc[il] offset:0 atIndex:2]; [enc setBuffer:vc[il] offset:0 atIndex:3];
                [enc setBuffer:b_r offset:0 atIndex:4]; [enc setBuffer:res offset:l.rel_bias.off atIndex:5];
                [enc setBuffer:b_sink offset:0 atIndex:6]; [enc setBuffer:b_att offset:0 atIndex:7];
                [enc setBuffer:b_gate offset:0 atIndex:8];
                [enc setBytes:&apply_g length:sizeof(apply_g) atIndex:9];
                if (kv_q8) { [enc setBuffer:ks[il] offset:0 atIndex:10]; [enc setBuffer:vs[il] offset:0 atIndex:11]; }
                [enc dispatchThreadgroups:MTLSizeMake(N_HEAD_KV, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
        }
        bar();
        tag("attn_out");
        if (!gate_fused) {
            ew(enc, "ink_gate_sigmoid", {T * N_Q, 0, 0, 0, 0}, {b_att, b_gate});
            bar();
        }
        if (calib) {
            end_wait();
            CalibData::add_sq_rows(&calib->attn_o_sq[(size_t) ip * N_Q], (const float *) b_att.contents, T, N_Q);
            calib->attn_o_cnt[ip] += T;
            begin();
        }
        proj(enc, l.wo, b_att, T, b_o);
        bar();
        const bool fuse_post_t1 = (T == 1 && !dump && !cal_mode && fused_dense);
        if (fuse_post_t1) {
            if (ip % BLOCK == 0) blocks.push_back(arena_add(b_inpSA, 1));
            const int32_t has_tr = (verify_mode && b_hist_trace) ? 1 : 0;
            struct { int32_t C, off; float norm; int32_t ch_total, slot, has_trace, add_res; float eps; } a =
                {N_EMBD, OFF_ATTN, 1.0f / sqrtf((float) N_CONV + 1.0f), N_CH, il, has_tr, (ip % BLOCK == 0) ? 0 : 1, 1e-6f};
            [enc setComputePipelineState:pipe_lit("ink_post_conv_res_norm_t1")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:b_o offset:0 atIndex:1];
            [enc setBuffer:res offset:l.post_conv.off atIndex:2];
            [enc setBuffer:hist offset:0 atIndex:3];
            [enc setBuffer:(has_tr ? b_hist_trace : hist) offset:0 atIndex:4];
            [enc setBuffer:b_inpSA offset:0 atIndex:5];
            [enc setBuffer:b_cur offset:0 atIndex:6];
            [enc setBuffer:b_arena offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar();
            if (visit_skip_moe(il)) return;
            tag("mix_ffn");
            {
                std::vector<int> stt = blocks; stt.push_back(ARENA_TMP);
                mix(enc, stt, res, l.ffn_res_query.off, 1, 1, b_x, 2);
                bar();
            }
        } else {
            conv(enc, b_o, l.post_conv, nil, 0, il, OFF_ATTN, N_EMBD, T, b_o);
            bar();
            if (dump) {
                sync_dump();
                dumpbuf("Qcur" + sfx, b_q, T * N_Q); dumpbuf("Kcur" + sfx, b_k, T * KV_W); dumpbuf("Vcur" + sfx, b_v, T * KV_W);
                dumpbuf("Rcur" + sfx, b_r, T * N_REL * N_HEAD); dumpbuf("attn_out" + sfx, b_o, row);
            }
            if (cal_mode) {
                end_wait();
                const float * po = (const float *) b_o.contents;
                const float * pi = (const float *) b_inpSA.contents;
                for (int t = 0; t < T; ++t) {
                    double no = 0, ni = 0;
                    for (int j = 0; j < N_EMBD; ++j) { double a = po[(size_t)t*N_EMBD+j], b = pi[(size_t)t*N_EMBD+j]; no += a*a; ni += b*b; }
                    cal_audit[il].sum_attn_rel += sqrt(no) / (sqrt(ni) + 1e-12);
                }
                begin();
            }
            tag("residual");
            if (ip % BLOCK == 0) {
                blocks.push_back(arena_add(b_inpSA, T));
                copy(enc, b_o, 0, b_cur, 0, (int) row);
            } else {
                ew(enc, "ink_add", {(int) row, 0, 0, 0, 0}, {b_inpSA, b_o, b_cur});
            }
            bar();
            if (visit_skip_moe(il)) return;
            copy(enc, b_cur, 0, b_ffn_inp, 0, (int) row);
            tag("mix_ffn");
            {
                std::vector<int> stt = blocks; stt.push_back(arena_add(b_cur, T, ARENA_TMP));
                bar();
                mix(enc, stt, res, l.ffn_res_query.off, 1, T, b_x, 2);
                bar();
            }
        }
        const bool skip_moe = visit_skip_moe(il);
        if (!skip_moe) {
            if (loop) control(l, 3, b_x, T);
            rmsnorm(enc, b_x, 0, &l.ffn_norm, 1, b_x, 0, N_EMBD, T, eps);
            bar();
            tag("router");
            proj(enc, l.gate_inp, b_x, T, b_router);
            if (is_pack) {
                if (gpu_route_active) {
                    bar();
                    if (T == 1) moe_pack_gpu(l, il, ip);
                    else        moe_pack_gpu_batch(l, il, ip, T);
                } else if (gpu_pf_route && !dump && !calib && !cal_mode) {
                    bar();
                    moe_pack_prefill_gpu(l, il, ip, T);
                } else {
                    end_wait();
                    if (dump) dumpbuf("ffn_inp" + sfx, b_ffn_inp, row);
                    moe_pack_prefill(l, il, ip, T);
                }
            } else if (gpu_route_active) {
                bar();
                if (T == 1) moe_gpu(l, il, ip);
                else        moe_gpu_batch(l, il, ip, T);
            } else {
                if (T >= 64 && seq_prefill && !dump && prefill_cap >= N_EXPERT) prefetch_contig_async(ip);
                end_wait();
                if (dump) dumpbuf("ffn_inp" + sfx, b_ffn_inp, row);
                moe(l, il, T);
            }
            if (dump) {
                sync_dump(); dumpbuf("moe_raw" + sfx, b_moe, row);
            }

            tag("ffn_post");
            if (fuse_post_t1) {
                const int32_t has_tr = (verify_mode && b_hist_trace) ? 1 : 0;
                struct { int32_t C, off; float norm; int32_t ch_total, slot, has_trace, add_res; float eps; } a =
                    {N_EMBD, OFF_FFN, 1.0f / sqrtf((float) N_CONV + 1.0f), N_CH, il, has_tr, 1, 1e-6f};
                [enc setComputePipelineState:pipe_lit("ink_ffn_post_conv_add_t1")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_moe offset:0 atIndex:1];
                [enc setBuffer:res offset:l.ffn_post_conv.off atIndex:2];
                [enc setBuffer:hist offset:0 atIndex:3];
                [enc setBuffer:(has_tr ? b_hist_trace : hist) offset:0 atIndex:4];
                [enc setBuffer:b_cur offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(N_EMBD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();
            } else {
                conv(enc, b_moe, l.ffn_post_conv, nil, 0, il, OFF_FFN, N_EMBD, T, b_moe);
                bar();
                ew(enc, "ink_add", {(int) row, 0, 0, 0, 0}, {b_ffn_inp, b_moe, b_cur});
                bar();
            }
        }
        if (cal_mode) {
            end_wait();
            const float * pm = (const float *) b_moe.contents;
            const float * pf = (const float *) b_ffn_inp.contents;
            const float * pi = (const float *) b_inpSA.contents;
            const float * pc = (const float *) b_cur.contents;
            for (int t = 0; t < T; ++t) {
                double nm = 0, nf = 0, dp = 0, ni = 0, nc = 0;
                for (int j = 0; j < N_EMBD; ++j) {
                    const size_t idx = (size_t) t * N_EMBD + j;
                    double vm = pm[idx], vf = pf[idx], vi = pi[idx], vc = pc[idx];
                    nm += vm*vm; nf += vf*vf; dp += vi*vc; ni += vi*vi; nc += vc*vc;
                }
                cal_audit[il].sum_moe_rel += sqrt(nm) / (sqrt(nf) + 1e-12);
                cal_audit[il].sum_cos     += dp / (sqrt(ni * nc) + 1e-12);
                cal_audit[il].n++;
            }
            begin();
        }
        if (dump) { sync_dump(); dumpbuf("ffn_out" + sfx, b_moe, row); dumpbuf("l_out" + sfx, b_cur, row); }
    }

    // routing on the CPU, experts on the GPU; leaves an open command buffer with b_moe being written
    // next visit's physical layer after slot il
    int next_phys(int il) const {
        static const int order[N_SLOT] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,18,19,20,21,22,23};
        for (int i = 0; i + 1 < N_SLOT; ++i) if (order[i] == il) { const int n = order[i + 1]; return n < N_PHYS ? n : CORE_START + (n - N_PHYS) % (CORE_END - CORE_START); }
        return -1;
    }
    void pregate_study(const Layer & l, int il, const std::vector<int> & top) {
        const int ip = &l - L.data();
        Group & gr = groups[l.ex.group];
        // score the prediction made at the previous visit against this visit's actual routing
        if (pg_layer == ip && !pg_pred.empty()) {
            std::vector<char> pred(N_EXPERT, 0);
            for (int x : pg_pred) pred[x] = 1;
            for (int k = 0; k < N_USED; ++k) {
                const bool cached = gr.slot_of.count((int64_t) ip * N_EXPERT + top[k]) > 0;
                if (!cached) { pg_miss++; pg_miss_caught += pred[top[k]]; }
            }
            for (int x : pg_pred) {
                pg_pred_n++;
                bool used = false; for (int k = 0; k < N_USED; ++k) used |= top[k] == x;
                pg_pred_used += used;
                pg_pred_uncached += gr.slot_of.count((int64_t) ip * N_EXPERT + x) == 0;
            }
        }
        const int np = next_phys(il);
        pg_layer = np;
        pg_pred = predict(np, pg_K);
    }
    // the next visit's likely experts: its router applied to this visit's normalized FFN input (b_x)
    std::vector<int> predict(int np, int K) {
        if (np < 0) return {};
        const Wt & w = L[np].gate_inp;
        const float * W = (const float *) ((uint8_t *) res.contents + w.off);
        const float * x = (const float *) b_x.contents;
        const float * bias = L[np].probs_b.ok() ? (const float *) ((uint8_t *) res.contents + L[np].probs_b.off) : nullptr;
        float sel[N_EXPERT]; int order[N_EXPERT];
        for (int ex = 0; ex < N_EXPERT; ++ex) {
            float d = 0; const float * row = W + (size_t) ex * N_EMBD;
            for (int i = 0; i < N_EMBD; ++i) d += row[i] * x[i];
            sel[ex] = 1.0f / (1.0f + expf(-d)) + (bias ? bias[ex] : 0.0f); order[ex] = ex;
        }
        std::partial_sort(order, order + K, order + N_EXPERT, [&](int a, int b) { return sel[a] > sel[b]; });
        return std::vector<int>(order, order + K);
    }
    void pregate_report() {
        if (dec_gap_n > 0 && cpu_prof) {
            const double dn = (double) dec_gap_n;
            const double tot = (dec_t_pre + dec_t_enc + dec_t_wait + dec_t_post) * 1e3 / dn;
            fprintf(stderr, "decode_wall_gap (%llu toks): total %.2f ms = pre %.2f (sync %.2f, emb %.2f; hit %llu/%llu) + enc %.2f + wait %.2f (gpu %.2f, drv_gap %.2f) + post %.2f ms\n",
                    (unsigned long long) dec_gap_n, tot,
                    dec_t_pre * 1e3 / dn, dec_t_sync * 1e3 / dn, dec_t_emb * 1e3 / dn,
                    (unsigned long long) emb_hits, (unsigned long long) (emb_hits + emb_misses),
                    dec_t_enc * 1e3 / dn,
                    dec_t_wait * 1e3 / dn, dec_t_gpu * 1e3 / dn, (dec_t_wait - dec_t_gpu) * 1e3 / dn,
                    dec_t_post * 1e3 / dn);
        }
        if (cpu_tok_n > 0 && (cpu_prof || opt.verbose)) {
            const double nt = (double) cpu_tok_n;
            fprintf(stderr, "cpu_hybrid (%d threads, %llu toks): %.1f exp/tok | compute %.2f ms/tok, wait_gpu %.2f ms/tok, lm %.2f ms/tok | rescues: %llu RAM + %llu SSD (io %.2f ms/tok)\n",
                    cpu_threads, (unsigned long long) cpu_tok_n, (double) cpu_exp_n / nt,
                    cpu_t_compute * 1e3 / nt, cpu_t_wait_gpu * 1e3 / nt, cpu_t_lm * 1e3 / nt,
                    (unsigned long long) cpu_rescue_ram, (unsigned long long) cpu_rescue_ssd, cpu_t_rescue_io * 1e3 / nt);
        }
        if (ds_n_drafts > 0) {
            const double nd = (double) ds_n_drafts;
            fprintf(stderr, "dspark (%llu drafts): gpu %.2f ms/draft, markov %.2f ms/draft, inject %.2f ms/draft (total %.2f ms/draft)\n",
                    (unsigned long long) ds_n_drafts, ds_t_draft_gpu * 1e3 / nd, ds_t_markov * 1e3 / nd,
                    ds_t_inject * 1e3 / nd, (ds_t_draft_gpu + ds_t_markov + ds_t_inject) * 1e3 / nd);
        }
        if (!pg_study) return;
        fprintf(stderr, "pregate K=%d: next-visit misses caught %llu/%llu = %.1f%%; predictions used %.1f%%, uncached %.1f%% (avg %.2f reads/visit)\n", pg_K,
                (unsigned long long) pg_miss_caught, (unsigned long long) pg_miss, 100.0 * pg_miss_caught / std::max<uint64_t>(1, pg_miss),
                100.0 * pg_pred_used / std::max<uint64_t>(1, pg_pred_n), 100.0 * pg_pred_uncached / std::max<uint64_t>(1, pg_pred_n),
                (double) pg_pred_uncached / std::max<uint64_t>(1, pg_pred_n / pg_K));
    }

    const char * gu_situ_kernel(ggml_type t) const {
        switch (t) {
            case GGML_TYPE_IQ2_XXS:
                if (xxs_mode == 3) return nullptr;
                if (xxs_mode == 1) return "ink_moe_gu_situ_iq2_xxs_nr2";
                if (xxs_mode == 2) return "ink_moe_gu_situ_iq2_xxs_sh4";
                return "ink_moe_gu_situ_iq2_xxs";
            case GGML_TYPE_IQ2_XS:  return "ink_moe_gu_situ_iq2_xs";
            case GGML_TYPE_IQ2_S:   return "ink_moe_gu_situ_iq2_s";
            case GGML_TYPE_IQ1_S:   return "ink_moe_gu_situ_iq1_s";
            default: return nullptr;
        }
    }
    void moe_gu_situ(id<MTLComputeCommandEncoder> e, const Group & gr, id<MTLBuffer> xb, int n_active, size_t off = 0, const char * fn_override = nullptr, int mode_override = -1) {
        if (n_active <= 0) return;
        const char * fn = fn_override ? fn_override : gu_situ_kernel(gr.gu_type);
        const int xm = mode_override >= 0 ? mode_override : xxs_mode;
        struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; } a =
            {N_EMBD, N_FF, ggml_row_size(gr.gu_type, N_EMBD), gr.gu_bytes, situ_beta, situ_lambda};
        [e setComputePipelineState:pipe_lit(fn)];
        [e setBytes:&a length:sizeof(a) atIndex:0];
        [e setBuffer:gr.gu_bank offset:0 atIndex:1];
        [e setBuffer:xb offset:0 atIndex:2];
        [e setBuffer:b_ids offset:off atIndex:3];
        [e setBuffer:b_rscale offset:off atIndex:4];
        [e setBuffer:b_h_d offset:0 atIndex:5];
        if (gr.gu_type == GGML_TYPE_IQ2_XXS) {
            [e setThreadgroupMemoryLength:pad16((256 + 128) * 8) atIndex:0];
            if (xm == 2) {
                [e dispatchThreadgroups:MTLSizeMake((N_FF + 15) / 16, 1, n_active) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else if (xm == 1) {
                [e dispatchThreadgroups:MTLSizeMake((N_FF + 7) / 8, 1, n_active) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                [e dispatchThreadgroups:MTLSizeMake((N_FF + 3) / 4, 1, n_active) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            }
        } else if (gr.gu_type == GGML_TYPE_IQ2_XS) {
            [e setThreadgroupMemoryLength:pad16((512 + 128) * 8) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake((N_FF + 15) / 16, 1, n_active) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            [e dispatchThreadgroups:MTLSizeMake((N_FF + 7) / 8, 1, n_active) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        }
    }
    void sync_slot_table() {
        int32_t * tbl = (int32_t *) b_slot_tbl.contents;
        for (int i = 0; i < N_PHYS * N_EXPERT; ++i) tbl[i] = -1;
        for (auto & gr : groups) {
            for (int s = 0; s < gr.n_slots; ++s) {
                if (gr.key_of[s] >= 0 && gr.pending[s].load() == 0) tbl[gr.key_of[s]] = s;
            }
        }
    }
    void route_params(int il, int ip, int & eff_topk, float & eff_tau, float & eff_top_p, int & eff_min_k) const {
        const bool is_pre  = (ip < CORE_START);
        const bool is_coda = (ip >= CORE_END);
        const bool is_p0   = (!is_pre && !is_coda && il < N_PHYS);
        const bool is_p1   = (il >= N_PHYS && il < N_PHYS + (CORE_END - CORE_START));
        const bool is_p2   = (il >= N_PHYS + (CORE_END - CORE_START));
        eff_topk  = topk;
        eff_tau   = prob_tau;
        eff_top_p = top_p;
        eff_min_k = min_k;
        if (has_vcfg && il >= 0 && il < N_SLOT) {
            if (vcfg.topk[il] > 0)      eff_topk  = std::min(N_USED, (int) vcfg.topk[il]);
            if (vcfg.min_k[il] > 0)     eff_min_k = std::min(eff_topk, (int) vcfg.min_k[il]);
            if (vcfg.top_p[il] > 0.0f)  eff_top_p = vcfg.top_p[il];
            if (vcfg.prob_tau[il] > 0.0f) eff_tau = vcfg.prob_tau[il];
        }
        if (core_tau && (is_pre || is_coda)) { eff_tau = 0.0f; eff_top_p = 0.0f; }
        if (protect_p0 && is_p0)             { eff_tau = 0.0f; eff_top_p = 0.0f; }
        if (protect_p2 && is_p2)             { eff_tau = 0.0f; eff_top_p = 0.0f; }
        if (is_pre  && top_p_pre  >= 0.0f) eff_top_p = top_p_pre;
        if (is_coda && top_p_coda >= 0.0f) eff_top_p = top_p_coda;
        if (is_p0) {
            if (top_p_p0 >= 0.0f) eff_top_p = top_p_p0;
            if (min_k_p0 > 0)     eff_min_k = min_k_p0;
            if (topk_p0  > 0)     eff_topk  = topk_p0;
        } else if (is_p1) {
            if (top_p_p1 >= 0.0f) eff_top_p = top_p_p1;
            if (min_k_p1 > 0)     eff_min_k = min_k_p1;
            if (topk_p1  > 0)     eff_topk  = topk_p1;
        } else if (is_p2) {
            if (top_p_p2 >= 0.0f) eff_top_p = top_p_p2;
            if (min_k_p2 > 0)     eff_min_k = min_k_p2;
            if (topk_p2  > 0)     eff_topk  = topk_p2;
        }
        if (res_top_p && !is_pack && eff_top_p > 0.0f && eff_top_p < 1.0f) eff_top_p = -eff_top_p;
    }

    // ---------------------------------------------------------- .inkpack zero-SSD MoE dispatches
    void moe_pack_gpu(const Layer & l, int il, int ip) {
        const size_t off = (size_t) il * N_USED * 4;
        int eff_topk, eff_min_k; float eff_tau, eff_top_p;
        route_params(il, ip, eff_topk, eff_tau, eff_top_p, eff_min_k);
        eff_topk = std::min(eff_topk, l.n_experts);
        const bool ctx_ok = (cpu_experts_max_ctx == 0) || (n_past < cpu_experts_max_ctx);
        int eff_cpu_k = 0;
        if (!prof && !dump && cpu_experts > 0 && ctx_ok && eff_topk > 1) {
            eff_cpu_k = std::min(cpu_experts, eff_topk - 1);
        }
        const int gpu_k = eff_topk - eff_cpu_k;
        {
            struct { int32_t n_experts, topk, n_used, min_k, cpu_k; float w_scale, prob_tau, top_p; } a =
                {l.n_experts, eff_topk, N_USED, eff_min_k, eff_cpu_k, w_scale, eff_tau, eff_top_p};
            [enc setComputePipelineState:pipe_lit("ink_gpu_route_pack")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:b_router offset:0 atIndex:1];
            [enc setBuffer:b_probs_b offset:(size_t) ip * N_EXPERT * 4 atIndex:2];
            [enc setBuffer:b_ids offset:off atIndex:3];
            [enc setBuffer:b_wt offset:off atIndex:4];
            [enc setBuffer:b_rows offset:off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        uint64_t my_seq = 0;
        if (eff_cpu_k > 0) {
            my_seq = ++ev_seq;
            [enc endEncoding];
            [cb encodeSignalEvent:ev_gpu value:my_seq];
            enc = use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                 : [cb computeCommandEncoder];
            cpu_jobs.push_back({il, ip, eff_topk, eff_cpu_k, my_seq, false, 0, 0, 1});
        } else {
            bar();
        }
        tag("experts");
        bool did_reduce = false;
        if (gpu_k > 0) {
            const bool gu_128 = (l.gu_q2l_dtype == inkpack::DTYPE_Q2L128);
            const bool dn_128 = (l.dn_q2l_dtype == inkpack::DTYPE_Q2L128);
            {
                struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; } a = {
                    N_EMBD, n_ff, inkpack::moe_row_bytes((inkpack::MoeDtype) l.gu_q2l_dtype, N_EMBD),
                    l.gu_pack_stride, situ_beta, situ_lambda
                };
                [enc setComputePipelineState:pipe_lit(gu_128 ? "ink_moe_gu_situ_q2l128" : "ink_moe_gu_situ_q2l64")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:moe_bank offset:l.gu_pack_off atIndex:1];
                [enc setBuffer:b_x offset:0 atIndex:2];
                [enc setBuffer:b_ids offset:off atIndex:3];
                [enc setBuffer:b_h_d offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_ff + 31) / 32, 1, gpu_k) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            bar();
            if (eff_cpu_k == 0 && fused_dn == 1) {
                struct { int32_t ne00, ne01; uint64_t nb01, stride; int32_t n_active; } a = {
                    n_ff, N_EMBD, inkpack::moe_row_bytes((inkpack::MoeDtype) l.dn_q2l_dtype, n_ff),
                    l.dn_pack_stride, gpu_k
                };
                [enc setComputePipelineState:pipe_lit(dn_128 ? "ink_moe_dn_reduce_q2l128" : "ink_moe_dn_reduce_q2l64")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:moe_bank offset:l.dn_pack_off atIndex:1];
                [enc setBuffer:b_h_d offset:0 atIndex:2];
                [enc setBuffer:b_ids offset:off atIndex:3];
                [enc setBuffer:b_wt offset:off atIndex:4];
                [enc setBuffer:b_moe offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N_EMBD + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                did_reduce = true;
            } else {
                struct { int32_t ne00, ne01; uint64_t nb01, stride; } a = {
                    n_ff, N_EMBD, inkpack::moe_row_bytes((inkpack::MoeDtype) l.dn_q2l_dtype, n_ff),
                    l.dn_pack_stride
                };
                [enc setComputePipelineState:pipe_lit(dn_128 ? "ink_moe_dn_q2l128" : "ink_moe_dn_q2l64")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:moe_bank offset:l.dn_pack_off atIndex:1];
                [enc setBuffer:b_h_d offset:0 atIndex:2];
                [enc setBuffer:b_ids offset:off atIndex:3];
                [enc setBuffer:b_y_d offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N_EMBD + 63) / 64, 1, gpu_k) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
        }
        if (eff_cpu_k > 0) {
            [enc endEncoding];
            [cb encodeWaitForEvent:ev_cpu value:my_seq];
            enc = use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                 : [cb computeCommandEncoder];
        } else {
            bar();
        }
        if (!did_reduce) {
            struct { int32_t n, k, T; } ar = {N_EMBD, eff_topk, 1};
            [enc setComputePipelineState:pipe_lit("ink_moe_reduce")];
            [enc setBytes:&ar length:sizeof(ar) atIndex:0];
            [enc setBuffer:b_y_d offset:0 atIndex:1];
            [enc setBuffer:b_wt offset:off atIndex:2];
            [enc setBuffer:b_rows offset:off atIndex:3];
            [enc setBuffer:b_moe offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N_EMBD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar();
        }
    }

    void moe_pack_gpu_batch(const Layer & l, int il, int ip, int T) {
        const size_t u_off = (size_t) il * 64 * 4;
        const size_t c_off = (size_t) il * 4;
        const size_t t_off = (size_t) il * 8 * N_USED * 4;
        int eff_topk, eff_min_k; float eff_tau, eff_top_p;
        route_params(il, ip, eff_topk, eff_tau, eff_top_p, eff_min_k);
        eff_topk = std::min(eff_topk, l.n_experts);
        {
            struct { int32_t n_experts, topk, n_used, T, min_k; float w_scale, prob_tau, top_p; } a =
                {l.n_experts, eff_topk, N_USED, T, eff_min_k, w_scale, eff_tau, eff_top_p};
            [enc setComputePipelineState:pipe_lit("ink_gpu_route_pack_batch")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:b_router offset:0 atIndex:1];
            [enc setBuffer:b_probs_b offset:(size_t) ip * N_EXPERT * 4 atIndex:2];
            [enc setBuffer:b_u_slots offset:u_off atIndex:3];
            [enc setBuffer:b_u_mask offset:u_off atIndex:4];
            [enc setBuffer:b_u_count offset:c_off atIndex:5];
            [enc setBuffer:b_tok_u offset:t_off atIndex:6];
            [enc setBuffer:b_tok_wt offset:t_off atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        bar();
        tag("experts");
        const int max_u = std::min(64, std::min(l.n_experts, T * eff_topk));
        const bool gu_128 = (l.gu_q2l_dtype == inkpack::DTYPE_Q2L128);
        const bool dn_128 = (l.dn_q2l_dtype == inkpack::DTYPE_Q2L128);
        {
            struct { int32_t ne00, n_ff, T; uint64_t nb01, stride; float beta, lambda; } a = {
                N_EMBD, n_ff, T, inkpack::moe_row_bytes((inkpack::MoeDtype) l.gu_q2l_dtype, N_EMBD),
                l.gu_pack_stride, situ_beta, situ_lambda
            };
            [enc setComputePipelineState:pipe_lit(gu_128 ? "ink_moe_gu_situ_batch_q2l128" : "ink_moe_gu_situ_batch_q2l64")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:moe_bank offset:l.gu_pack_off atIndex:1];
            [enc setBuffer:b_x offset:0 atIndex:2];
            [enc setBuffer:b_u_slots offset:u_off atIndex:3];
            [enc setBuffer:b_u_mask offset:u_off atIndex:4];
            [enc setBuffer:b_u_count offset:c_off atIndex:5];
            [enc setBuffer:b_h_d offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((n_ff + 31) / 32, 1, max_u) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        bar();
        {
            struct { int32_t ne00, ne01, T; uint64_t nb01, stride; } a = {
                n_ff, N_EMBD, T, inkpack::moe_row_bytes((inkpack::MoeDtype) l.dn_q2l_dtype, n_ff),
                l.dn_pack_stride
            };
            [enc setComputePipelineState:pipe_lit(dn_128 ? "ink_moe_dn_batch_q2l128" : "ink_moe_dn_batch_q2l64")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:moe_bank offset:l.dn_pack_off atIndex:1];
            [enc setBuffer:b_h_d offset:0 atIndex:2];
            [enc setBuffer:b_u_slots offset:u_off atIndex:3];
            [enc setBuffer:b_u_mask offset:u_off atIndex:4];
            [enc setBuffer:b_u_count offset:c_off atIndex:5];
            [enc setBuffer:b_y_d offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N_EMBD + 63) / 64, 1, max_u) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        bar();
        {
            struct { int32_t n, k, n_used, T; } a = {N_EMBD, eff_topk, N_USED, T};
            [enc setComputePipelineState:pipe_lit("ink_moe_reduce_batch")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:b_y_d offset:0 atIndex:1];
            [enc setBuffer:b_tok_wt offset:t_off atIndex:2];
            [enc setBuffer:b_tok_u offset:t_off atIndex:3];
            [enc setBuffer:b_moe offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N_EMBD, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();
    }

    // 100% GPU-resident prefill routing + bucketing + indirect dispatch (ZERO end_wait() stalls across all 48 visits!)
    void moe_pack_prefill_gpu(const Layer & l, int il, int ip, int T) {
        const int ne_lay = l.n_experts;
        int eff_topk, eff_min_k; float eff_tau, eff_tp;
        route_params(il, ip, eff_topk, eff_tau, eff_tp, eff_min_k);
        eff_topk = std::min(eff_topk, ne_lay);
        const int tk_in = (T > 1 && prefill_topk > 0) ? std::min(prefill_topk, eff_topk) : eff_topk;
        const float eff_tp_in  = (T > 1 && prefill_topk > 0) ? 0.0f : eff_tp;
        const float eff_tau_in = (T > 1 && prefill_topk > 0) ? 0.0f : eff_tau;

        {
            struct { int32_t n_experts, topk, n_used, min_k, T; float w_scale, prob_tau, top_p; } ar = {
                ne_lay, tk_in, N_USED, eff_min_k, T, w_scale, eff_tau_in, eff_tp_in
            };
            [enc setComputePipelineState:pipe_lit("ink_route_pack_prefill")];
            [enc setBytes:&ar length:sizeof(ar) atIndex:0];
            [enc setBuffer:b_router offset:0 atIndex:1];
            [enc setBuffer:b_probs_b offset:(size_t) ip * N_EXPERT * 4 atIndex:2];
            [enc setBuffer:b_top_pf offset:0 atIndex:3];
            [enc setBuffer:b_wt offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        bar();
        {
            struct { int32_t n_experts, n_used, T, gx_gu, gx_dn; } ab = {
                ne_lay, N_USED, T, n_ff / 32, N_EMBD / 64
            };
            [enc setComputePipelineState:pipe_lit("ink_bucket_pack_prefill")];
            [enc setBytes:&ab length:sizeof(ab) atIndex:0];
            [enc setBuffer:b_top_pf offset:0 atIndex:1];
            [enc setBuffer:b_src offset:0 atIndex:2];
            [enc setBuffer:b_rows offset:0 atIndex:3];
            [enc setBuffer:b_moe_tiles offset:0 atIndex:4];
            [enc setBuffer:b_moe_ind offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();
        tag("experts");
        const bool gu_128 = (l.gu_q2l_dtype == inkpack::DTYPE_Q2L128);
        const bool dn_128 = (l.dn_q2l_dtype == inkpack::DTYPE_Q2L128);
        {
            struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; int32_t n_tiles; } a = {
                N_EMBD, n_ff, inkpack::moe_row_bytes((inkpack::MoeDtype) l.gu_q2l_dtype, N_EMBD),
                l.gu_pack_stride, situ_beta, situ_lambda, 0
            };
            [enc setComputePipelineState:pipe_lit(gu_128 ? "ink_mm_q2l128_gu_situ" : "ink_mm_q2l64_gu_situ")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:moe_bank offset:l.gu_pack_off atIndex:1];
            [enc setBuffer:b_x offset:0 atIndex:2];
            [enc setBuffer:b_src offset:0 atIndex:3];
            [enc setBuffer:b_moe_tiles offset:0 atIndex:4];
            [enc setBuffer:b_h offset:0 atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_ind indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        bar();
        {
            struct { int32_t ne00, ne01; uint64_t nb01, stride; int32_t n_tiles; } a = {
                n_ff, N_EMBD, inkpack::moe_row_bytes((inkpack::MoeDtype) l.dn_q2l_dtype, n_ff),
                l.dn_pack_stride, 0
            };
            [enc setComputePipelineState:pipe_lit(dn_128 ? "ink_mm_q2l128_dn" : "ink_mm_q2l64_dn")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:moe_bank offset:l.dn_pack_off atIndex:1];
            [enc setBuffer:b_h offset:0 atIndex:2];
            [enc setBuffer:b_moe_tiles offset:0 atIndex:3];
            [enc setBuffer:b_y offset:0 atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_moe_ind indirectBufferOffset:12 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        bar();
        {
            struct { int32_t n, k, T; } ar = {N_EMBD, N_USED, T};
            [enc setComputePipelineState:pipe_lit("ink_moe_reduce")];
            [enc setBytes:&ar length:sizeof(ar) atIndex:0];
            [enc setBuffer:b_y offset:0 atIndex:1];
            [enc setBuffer:b_wt offset:0 atIndex:2];
            [enc setBuffer:b_rows offset:0 atIndex:3];
            [enc setBuffer:b_moe offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N_EMBD, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();
        st.hits += (uint64_t) T * (uint64_t) tk_in;
    }

    // Single-launch grouped simdgroup_half8x8 prefill MoE (CPU fallback for dump/calib/INK_GPU_PF_ROUTE=0)
    void moe_pack_prefill(const Layer & l, int il, int ip, int T) {
        const int ne_lay = l.n_experts;
        const float * bias = l.probs_b.ok() ? (const float *)((uint8_t *) res.contents + l.probs_b.off) : nullptr;
        int eff_topk, eff_min_k; float eff_tau, eff_tp;
        route_params(il, ip, eff_topk, eff_tau, eff_tp, eff_min_k);
        eff_topk = std::min(eff_topk, ne_lay);
        const float tp_val = fabsf(eff_tp);

        std::vector<int> top(T * N_USED, -1);
        std::vector<float> wts(T * N_USED, 0.0f);
        for (int t = 0; t < T; ++t) {
            const float * lg = (const float *) b_router.contents + (size_t) t * ne_lay;
            float prob[N_EXPERT], sel[N_EXPERT]; int order[N_EXPERT];
            for (int x = 0; x < ne_lay; ++x) {
                prob[x] = 1.0f / (1.0f + expf(-lg[x]));
                sel[x]  = prob[x] + (bias ? bias[x] : 0.0f);
                order[x] = x;
            }
            std::partial_sort(order, order + eff_topk, order + ne_lay, [&](int a, int b) { return sel[a] > sel[b]; });
            int tk = (T > 1 && prefill_topk > 0) ? std::min(prefill_topk, eff_topk) : eff_topk;
            if (T > 1 && prefill_topk == 0) {
                if (tp_val > 0.0f && tp_val < 1.0f) {
                    std::sort(order, order + eff_topk, [&](int a, int b) { return prob[a] > prob[b]; });
                    float psum = 0; for (int k = 0; k < eff_topk; ++k) psum += prob[order[k]];
                    const float goal = tp_val * psum;
                    float cum = 0; int kept = 0;
                    const int mk = std::min(eff_min_k, eff_topk);
                    for (int k = 0; k < eff_topk; ++k) { cum += prob[order[k]]; kept = k + 1; if (kept >= mk && cum >= goal) break; }
                    tk = kept;
                } else if (eff_tau > 0.0f) {
                    float psum = 0; for (int k = 0; k < eff_topk; ++k) psum += prob[order[k]];
                    const float thresh = eff_tau * psum;
                    int kept = 0;
                    for (int k = 0; k < eff_topk; ++k) if (k < eff_min_k || prob[order[k]] >= thresh) order[kept++] = order[k];
                    tk = kept;
                }
            }
            float ws = 0;
            for (int k = 0; k < tk; ++k) ws += prob[order[k]];
            const float inv = w_scale / (ws + 1e-20f);
            for (int k = 0; k < tk; ++k) {
                top[t * N_USED + k] = order[k];
                wts[t * N_USED + k] = prob[order[k]] * inv;
            }
        }

        // Zero-alloc flat counting sort into BN=32 zero-spill tile descriptors!
        int cnt[N_EXPERT] = {}, start_off[N_EXPERT] = {}, cur_off[N_EXPERT] = {};
        float * wt = (float *) b_wt.contents;
        int32_t * rows = (int32_t *) b_rows.contents;
        int32_t * src  = (int32_t *) b_src.contents;
        const int tot_slots = T * N_USED;
        for (int i = 0; i < tot_slots; ++i) {
            const int ex = top[i];
            if (ex >= 0) cnt[ex]++;
            else { rows[i] = 0; wt[i] = 0.0f; }
        }
        struct Tile { int32_t ex, r0, ne, pad; };
        Tile * tiles = (Tile *) b_moe_tiles.contents;
        int r = 0, n_tiles = 0;
        for (int x = 0; x < ne_lay; ++x) {
            const int c = cnt[x];
            if (c == 0) continue;
            start_off[x] = r;
            cur_off[x]   = r;
            for (int off = 0; off < c; off += 32) {
                tiles[n_tiles++] = {x, r + off, std::min(32, c - off), 0};
            }
            r += c;
        }
        for (int i = 0; i < tot_slots; ++i) {
            const int ex = top[i];
            if (ex >= 0) {
                const int rr = cur_off[ex]++;
                src[rr]  = i / N_USED;
                rows[i]  = rr;
                wt[i]    = wts[i];
            }
        }
        st.hits += (uint64_t) r;

        begin();
        if (prof) prof_cur = "experts";
        if (n_tiles > 0) {
            const bool gu_128 = (l.gu_q2l_dtype == inkpack::DTYPE_Q2L128);
            const bool dn_128 = (l.dn_q2l_dtype == inkpack::DTYPE_Q2L128);
            {
                struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; int32_t n_tiles; } a = {
                    N_EMBD, n_ff, inkpack::moe_row_bytes((inkpack::MoeDtype) l.gu_q2l_dtype, N_EMBD),
                    l.gu_pack_stride, situ_beta, situ_lambda, n_tiles
                };
                [enc setComputePipelineState:pipe_lit(gu_128 ? "ink_mm_q2l128_gu_situ" : "ink_mm_q2l64_gu_situ")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:moe_bank offset:l.gu_pack_off atIndex:1];
                [enc setBuffer:b_x offset:0 atIndex:2];
                [enc setBuffer:b_src offset:0 atIndex:3];
                [enc setBuffer:b_moe_tiles offset:0 atIndex:4];
                [enc setBuffer:b_h offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_ff / 32, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            bar();
            {
                struct { int32_t ne00, ne01; uint64_t nb01, stride; int32_t n_tiles; } a = {
                    n_ff, N_EMBD, inkpack::moe_row_bytes((inkpack::MoeDtype) l.dn_q2l_dtype, n_ff),
                    l.dn_pack_stride, n_tiles
                };
                [enc setComputePipelineState:pipe_lit(dn_128 ? "ink_mm_q2l128_dn" : "ink_mm_q2l64_dn")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:moe_bank offset:l.dn_pack_off atIndex:1];
                [enc setBuffer:b_h offset:0 atIndex:2];
                [enc setBuffer:b_moe_tiles offset:0 atIndex:3];
                [enc setBuffer:b_y offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N_EMBD / 64, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            bar();
        }
        {
            struct { int32_t n, k, T; } ar = {N_EMBD, N_USED, T};
            [enc setComputePipelineState:pipe_lit("ink_moe_reduce")];
            [enc setBytes:&ar length:sizeof(ar) atIndex:0];
            [enc setBuffer:b_y offset:0 atIndex:1];
            [enc setBuffer:b_wt offset:0 atIndex:2];
            [enc setBuffer:b_rows offset:0 atIndex:3];
            [enc setBuffer:b_moe offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N_EMBD, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();
    }
    void moe_gpu(const Layer & l, int il, int ip) {
        const ExpertSrc & e = l.ex;
        const Group & gr = groups[e.group];
        const size_t off = (size_t) il * N_USED * 4;
        int eff_topk, eff_min_k; float eff_tau, eff_top_p;
        route_params(il, ip, eff_topk, eff_tau, eff_top_p, eff_min_k);
        const float eff_prior = (cache_prior_core >= 0.0f && ip >= CORE_START && ip < CORE_END) ? cache_prior_core : cache_prior;
        const bool grp_ok = (cpu_group_mask == 0) || ((cpu_group_mask & (1 << e.group)) != 0);
        const bool can_cpu = !prof && !dump && grp_ok &&
                             (gr.gu_type == GGML_TYPE_IQ2_XXS || gr.gu_type == GGML_TYPE_IQ2_XS ||
                              gr.gu_type == GGML_TYPE_IQ2_S   || gr.gu_type == GGML_TYPE_IQ1_S) &&
                             (gr.dn_type == GGML_TYPE_Q2_0    || gr.dn_type == GGML_TYPE_NVFP4);
        int eff_cpu_k = 0;
        const bool ctx_ok = (cpu_experts_max_ctx == 0) || (n_past < cpu_experts_max_ctx);
        if (can_cpu && eff_topk > 1) {
            if (cpu_experts > 0 && ctx_ok) eff_cpu_k = std::min(cpu_experts, eff_topk - 1);
            else if (cpu_rescue_tau > 0.0f) eff_cpu_k = 1;
        }
        const int gpu_k = eff_topk - eff_cpu_k;
        {
            struct { int32_t ip, topk, n_used; float cache_prior, w_scale, prob_tau; int32_t min_k; float top_p, miss_sub_ratio; int32_t miss_min_res, cpu_k; float rescue_tau; } a =
                {ip, eff_topk, N_USED, eff_prior, w_scale, eff_tau, eff_min_k, eff_top_p, miss_sub_ratio, miss_min_res, eff_cpu_k, can_cpu ? cpu_rescue_tau : 0.0f};
            [enc setComputePipelineState:pipe_lit("ink_gpu_route")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:b_router offset:0 atIndex:1];
            [enc setBuffer:b_probs_b offset:0 atIndex:2];
            [enc setBuffer:b_slot_tbl offset:0 atIndex:3];
            [enc setBuffer:b_gu_sc offset:0 atIndex:4];
            [enc setBuffer:b_dn_sc offset:0 atIndex:5];
            [enc setBuffer:b_ids offset:off atIndex:6];
            [enc setBuffer:b_wt offset:off atIndex:7];
            [enc setBuffer:b_rscale offset:off atIndex:8];
            [enc setBuffer:b_rows offset:off atIndex:9];
            [enc setBuffer:b_hit_log offset:off atIndex:10];
            [enc setBuffer:b_miss_log offset:off atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        uint64_t my_seq = 0;
        if (eff_cpu_k > 0) {
            my_seq = ++ev_seq;
            [enc endEncoding];
            [cb encodeSignalEvent:ev_gpu value:my_seq];
            enc = use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                 : [cb computeCommandEncoder];
            cpu_jobs.push_back({il, ip, eff_topk, eff_cpu_k, my_seq, false, 0, 0, 1});
        } else {
            bar();
        }
        tag("experts");
        bool did_reduce = false;
        if (gpu_k > 0) {
            if (fused_moe && gu_situ_kernel(gr.gu_type)) {
                moe_gu_situ(enc, gr, b_x, gpu_k, off);
            } else {
                mv_id(enc, gr.gu_type, N_EMBD, 2 * N_FF, gr.gu_bank, 0, gr.gu_bytes, b_x, 1, b_gu_d, gpu_k, off);
                bar();
                struct { int32_t n_ff, n_rows; float beta, lambda; } a = {N_FF, gpu_k, situ_beta, situ_lambda};
                [enc setComputePipelineState:pipe_lit("ink_situ")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_gu_d offset:0 atIndex:1];
                [enc setBuffer:b_rscale offset:off atIndex:2];
                [enc setBuffer:b_h_d offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_FF, gpu_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();
            if (fused_dn > 0 && gr.dn_type == GGML_TYPE_Q2_0) {
                if (fused_dn == 3 || eff_cpu_k > 0) {
                    // Parallel NR=8 half4-LUT Q2_0 down into b_y_d[0..gpu_k-1] (CPU writes b_y_d[gpu_k..eff_topk-1] in parallel!)
                    struct { int32_t ne00, ne01; uint64_t nb01, stride; } a = {N_FF, N_EMBD, ggml_row_size(gr.dn_type, N_FF), gr.dn_bytes};
                    [enc setComputePipelineState:pipe_lit("ink_mv_id_q2_0")];
                    [enc setBytes:&a length:sizeof(a) atIndex:0];
                    [enc setBuffer:gr.dn_bank offset:0 atIndex:1];
                    [enc setBuffer:b_h_d offset:0 atIndex:2];
                    [enc setBuffer:b_ids offset:off atIndex:3];
                    [enc setBuffer:b_y_d offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N_EMBD + 15) / 16, 1, gpu_k) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                } else {
                    moe_dn_reduce_q2_0(enc, gr, b_moe, gpu_k, off, fused_dn == 2);
                    did_reduce = true;
                }
            } else {
                mv_id(enc, gr.dn_type, N_FF, N_EMBD, gr.dn_bank, 0, gr.dn_bytes, b_h_d, gpu_k, b_y_d, gpu_k, off);
            }
        }
        if (eff_cpu_k > 0) {
            [enc endEncoding];
            [cb encodeWaitForEvent:ev_cpu value:my_seq];
            enc = use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                 : [cb computeCommandEncoder];
        } else {
            bar();
        }
        if (!did_reduce) {
            struct { int32_t n, k, T; } ar = {N_EMBD, eff_topk, 1};
            [enc setComputePipelineState:pipe_lit("ink_moe_reduce")];
            [enc setBytes:&ar length:sizeof(ar) atIndex:0];
            [enc setBuffer:b_y_d offset:0 atIndex:1];
            [enc setBuffer:b_wt offset:off atIndex:2];
            [enc setBuffer:b_rows offset:off atIndex:3];
            [enc setBuffer:b_moe offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N_EMBD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar();
        }
    }
    static const char * gu_situ_batch_kernel(ggml_type t) {
        switch (t) {
            case GGML_TYPE_IQ2_XXS: return "ink_moe_gu_situ_batch_iq2_xxs";
            case GGML_TYPE_IQ2_XS:  return "ink_moe_gu_situ_batch_iq2_xs";
            case GGML_TYPE_IQ2_S:   return "ink_moe_gu_situ_batch_iq2_s";
            case GGML_TYPE_IQ1_S:   return "ink_moe_gu_situ_batch_iq1_s";
            default: return nullptr;
        }
    }
    void moe_gpu_batch(const Layer & l, int il, int ip, int T) {
        const ExpertSrc & e = l.ex;
        const Group & gr = groups[e.group];
        const size_t u_off = (size_t) il * 64 * 4;
        const size_t c_off = (size_t) il * 4;
        const size_t t_off = (size_t) il * 8 * N_USED * 4;
        int eff_topk, eff_min_k; float eff_tau, eff_top_p;
        route_params(il, ip, eff_topk, eff_tau, eff_top_p, eff_min_k);
        const float eff_prior = (cache_prior_core >= 0.0f && ip >= CORE_START && ip < CORE_END) ? cache_prior_core : cache_prior;
        {
            struct { int32_t ip, topk, n_used, T; float cache_prior, w_scale, prob_tau; int32_t min_k; float top_p, miss_sub_ratio; int32_t miss_min_res; } a =
                {ip, eff_topk, N_USED, T, eff_prior, w_scale, eff_tau, eff_min_k, eff_top_p, miss_sub_ratio, miss_min_res};
            [enc setComputePipelineState:pipe_lit("ink_gpu_route_batch")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:b_router offset:0 atIndex:1];
            [enc setBuffer:b_probs_b offset:0 atIndex:2];
            [enc setBuffer:b_slot_tbl offset:0 atIndex:3];
            [enc setBuffer:b_gu_sc offset:0 atIndex:4];
            [enc setBuffer:b_dn_sc offset:0 atIndex:5];
            [enc setBuffer:b_u_slots offset:u_off atIndex:6];
            [enc setBuffer:b_u_rsc offset:u_off atIndex:7];
            [enc setBuffer:b_u_mask offset:u_off atIndex:8];
            [enc setBuffer:b_u_count offset:c_off atIndex:9];
            [enc setBuffer:b_tok_u offset:t_off atIndex:10];
            [enc setBuffer:b_tok_wt offset:t_off atIndex:11];
            [enc setBuffer:b_hit_log offset:t_off atIndex:12];
            [enc setBuffer:b_miss_log offset:t_off atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        bar();
        tag("experts");
        const int max_u = std::min(64, T * eff_topk);
        {
            struct { int32_t ne00, n_ff, T; uint64_t nb01, stride; float beta, lambda; } a =
                {N_EMBD, N_FF, T, ggml_row_size(gr.gu_type, N_EMBD), gr.gu_bytes, situ_beta, situ_lambda};
            [enc setComputePipelineState:pipe_lit(gu_situ_batch_kernel(gr.gu_type))];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:gr.gu_bank offset:0 atIndex:1];
            [enc setBuffer:b_x offset:0 atIndex:2];
            [enc setBuffer:b_u_slots offset:u_off atIndex:3];
            [enc setBuffer:b_u_rsc offset:u_off atIndex:4];
            [enc setBuffer:b_u_mask offset:u_off atIndex:5];
            [enc setBuffer:b_u_count offset:c_off atIndex:6];
            [enc setBuffer:b_h_d offset:0 atIndex:7];
            if (gr.gu_type == GGML_TYPE_IQ2_XXS) {
                [enc setThreadgroupMemoryLength:pad16((256 + 128) * 8) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((N_FF + 15) / 16, 1, max_u) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else if (gr.gu_type == GGML_TYPE_IQ2_XS) {
                [enc setThreadgroupMemoryLength:pad16((512 + 128) * 8) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((N_FF + 15) / 16, 1, max_u) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((N_FF + 7) / 8, 1, max_u) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            }
        }
        bar();
        {
            struct { int32_t ne00, ne01, T; uint64_t nb01, stride; } a =
                {N_FF, N_EMBD, T, ggml_row_size(gr.dn_type, N_FF), gr.dn_bytes};
            const bool is_q2 = gr.dn_type == GGML_TYPE_Q2_0;
            [enc setComputePipelineState:pipe_lit(is_q2 ? "ink_moe_dn_batch_q2_0" : "ink_moe_dn_batch_nvfp4")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:gr.dn_bank offset:0 atIndex:1];
            [enc setBuffer:b_h_d offset:0 atIndex:2];
            [enc setBuffer:b_u_slots offset:u_off atIndex:3];
            [enc setBuffer:b_u_mask offset:u_off atIndex:4];
            [enc setBuffer:b_u_count offset:c_off atIndex:5];
            [enc setBuffer:b_y_d offset:0 atIndex:6];
            if (is_q2) [enc dispatchThreadgroups:MTLSizeMake((N_EMBD + 15) / 16, 1, max_u) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
            else       [enc dispatchThreadgroups:MTLSizeMake((N_EMBD + 3) / 4, 1, max_u) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        bar();
        {
            struct { int32_t n, k, n_used, T; } a = {N_EMBD, eff_topk, N_USED, T};
            [enc setComputePipelineState:pipe_lit("ink_moe_reduce_batch")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:b_y_d offset:0 atIndex:1];
            [enc setBuffer:b_tok_wt offset:t_off atIndex:2];
            [enc setBuffer:b_tok_u offset:t_off atIndex:3];
            [enc setBuffer:b_moe offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N_EMBD, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();
    }
    void moe_dn_reduce_q2_0(id<MTLComputeCommandEncoder> e, const Group & gr, id<MTLBuffer> out, int n_active, size_t off = 0, bool ib8 = false) {
        struct { int32_t ne00, ne01; uint64_t nb01, stride; int32_t n_active; } a =
            {N_FF, N_EMBD, ggml_row_size(gr.dn_type, N_FF), gr.dn_bytes, n_active};
        [e setComputePipelineState:pipe(ib8 ? "ink_moe_dn_reduce_q2_0_ib8" : "ink_moe_dn_reduce_q2_0")];
        [e setBytes:&a length:sizeof(a) atIndex:0];
        [e setBuffer:gr.dn_bank offset:0 atIndex:1];
        [e setBuffer:b_h_d offset:0 atIndex:2];
        [e setBuffer:b_ids offset:off atIndex:3];
        [e setBuffer:b_wt offset:off atIndex:4];
        [e setBuffer:out offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
    }

    void moe(const Layer & l, int il, int T) {
        const ExpertSrc & e = l.ex;
        Group & gr = groups[e.group];
        const int ip = (int) (&l - L.data());
        const float * bias = l.probs_b.ok() ? (const float *) ((uint8_t *) res.contents + l.probs_b.off) : nullptr;
        // per token: top-8 experts and their weights (with optional layer-level popularity cap for fast prefill)
        std::vector<int> top(T * N_USED);
        std::vector<float> wts(T * N_USED);
        std::vector<char> allowed;
        auto top_k_scan = [](const float * sel, int k, int * out) {
            float bv[N_USED];
            for (int i = 0; i < k; ++i) { bv[i] = -1e38f; out[i] = 0; }
            for (int x = 0; x < N_EXPERT; ++x) {
                const float v = sel[x];
                if (v > bv[k - 1]) {
                    int pos = k - 1;
                    while (pos > 0 && v > bv[pos - 1]) {
                        bv[pos] = bv[pos - 1];
                        out[pos] = out[pos - 1];
                        --pos;
                    }
                    bv[pos] = v;
                    out[pos] = x;
                }
            }
        };
        if (T > 1 && !cal_mode) {
            const float * router_all = (const float *) b_router.contents;
            std::vector<float> all_prob((size_t) T * N_EXPERT);
            const int n_chunks = (T >= 64) ? 4 : 1;
            const int chunk_sz = (T + n_chunks - 1) / n_chunks;
            const bool need_cap = (prefill_cap < N_EXPERT);
            float pop_chunks[4][N_EXPERT] = {};
            float * pop_base = &pop_chunks[0][0];
            float * prob_mut = all_prob.data();
            const bool reuse_pass0 = (!warmed_cache || il >= N_PHYS);
            if (need_cap) {
                dispatch_apply((size_t) n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
                    const int t0 = (int) c * chunk_sz;
                    const int t1 = std::min(T, t0 + chunk_sz);
                    float * lpop = pop_base + c * N_EXPERT;
                    for (int t = t0; t < t1; ++t) {
                        const float * lg = router_all + (size_t) t * N_EXPERT;
                        float * pr = prob_mut + (size_t) t * N_EXPERT;
                        float sel[N_EXPERT];
                        for (int x = 0; x < N_EXPERT; ++x) {
                            const float p = 1.0f / (1.0f + expf(-lg[x]));
                            pr[x] = p;
                            sel[x] = p + (bias ? bias[x] : 0.0f);
                        }
                        int ord[N_USED];
                        top_k_scan(sel, topk, ord);
                        for (int k = 0; k < topk; ++k) lpop[ord[k]] += pr[ord[k]];
                    }
                });
                float pop[N_EXPERT] = {};
                for (int x = 0; x < N_EXPERT; ++x) {
                    float s = 0.0f;
                    for (int c = 0; c < n_chunks; ++c) s += pop_chunks[c][x];
                    auto it = gr.slot_of.find((int64_t) ip * N_EXPERT + x);
                    if (reuse_pass0 && it != gr.slot_of.end() && gr.pending[it->second].load() == 0) s += 1000.0f;
                    pop[x] = s;
                }
                int eord[N_EXPERT]; for (int x = 0; x < N_EXPERT; ++x) eord[x] = x;
                std::partial_sort(eord, eord + prefill_cap, eord + N_EXPERT, [&](int a, int b) { return pop[a] > pop[b]; });
                allowed.assign(N_EXPERT, 0);
                for (int i = 0; i < prefill_cap; ++i) allowed[eord[i]] = 1;
            }
            int eff_topk = topk, eff_min_k = min_k;
            float eff_tau = 0.0f, eff_tp = 0.0f;
            if (prefill_topk == 0) route_params(il, ip, eff_topk, eff_tau, eff_tp, eff_min_k);
            const float tp_val = fabsf(eff_tp);
            const char * allow_ptr = allowed.empty() ? nullptr : allowed.data();
            const uint8_t * emask_ptr = emap_mask.empty() ? nullptr : (emap_mask.data() + (size_t) ip * N_EXPERT);
            const float * dn_sc = e.dn_scale.data();
            const float ws_mul = w_scale;
            const int pf_topk_val = prefill_topk;
            const int base_tk = pf_topk_val > 0 ? pf_topk_val : topk;
            int * top_ptr = top.data();
            float * wts_ptr = wts.data();
            const float * prob_base = all_prob.data();
            dispatch_apply((size_t) n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
                const int t0 = (int) c * chunk_sz;
                const int t1 = std::min(T, t0 + chunk_sz);
                for (int t = t0; t < t1; ++t) {
                    const float * lg = router_all + (size_t) t * N_EXPERT;
                    float pr_local[N_EXPERT];
                    const float * prob = need_cap ? (prob_base + (size_t) t * N_EXPERT) : pr_local;
                    float sel[N_EXPERT];
                    for (int x = 0; x < N_EXPERT; ++x) {
                        const float p = need_cap ? prob[x] : (pr_local[x] = 1.0f / (1.0f + expf(-lg[x])));
                        const bool masked = (allow_ptr && !allow_ptr[x]) || (emask_ptr && !emask_ptr[x]);
                        sel[x] = masked ? -1e30f : (p + (bias ? bias[x] : 0.0f));
                    }
                    int order[N_USED];
                    top_k_scan(sel, N_USED, order);
                    int tk = base_tk;
                    if (pf_topk_val == 0) {
                        if (tp_val > 0.0f && tp_val < 1.0f) {
                            std::sort(order, order + eff_topk, [&](int a, int b) { return prob[a] > prob[b]; });
                            float psum = 0;
                            for (int k = 0; k < eff_topk; ++k) psum += prob[order[k]];
                            const float goal = tp_val * psum;
                            float cum = 0; int kept = 0;
                            const int mk = std::min(eff_min_k, eff_topk);
                            for (int k = 0; k < eff_topk; ++k) {
                                cum += prob[order[k]]; kept = k + 1;
                                if (kept >= mk && cum >= goal) break;
                            }
                            tk = kept;
                        } else if (eff_tau > 0.0f) {
                            float psum = 0;
                            for (int k = 0; k < eff_topk; ++k) psum += prob[order[k]];
                            const float thresh = eff_tau * psum;
                            int kept = 0;
                            for (int k = 0; k < eff_topk; ++k) if (k < eff_min_k || prob[order[k]] >= thresh) order[kept++] = order[k];
                            tk = kept;
                        }
                    }
                    float ws = 0;
                    for (int k = 0; k < tk; ++k) ws += prob[order[k]];
                    const float inv_ws = ws_mul / (ws + 1e-20f);
                    for (int k = 0; k < N_USED; ++k) {
                        top_ptr[t * N_USED + k] = k < tk ? order[k] : -1;
                        wts_ptr[t * N_USED + k] = k < tk ? prob[order[k]] * inv_ws * dn_sc[order[k]] : 0.0f;
                    }
                }
            });
        } else {
        if (T > 1 && prefill_cap < N_EXPERT) {
            float pop[N_EXPERT] = {};
            for (int x = 0; x < N_EXPERT; ++x) {
                auto it = gr.slot_of.find((int64_t) ip * N_EXPERT + x);
                if ((!warmed_cache || il >= N_PHYS) && it != gr.slot_of.end() && gr.pending[it->second].load() == 0) pop[x] += 1000.0f;
            }
            for (int t = 0; t < T; ++t) {
                const float * lg = (const float *) b_router.contents + (size_t) t * N_EXPERT;
                float prob[N_EXPERT], sel[N_EXPERT]; int order[N_EXPERT];
                for (int x = 0; x < N_EXPERT; ++x) {
                    prob[x] = 1.0f / (1.0f + expf(-lg[x]));
                    sel[x] = prob[x] + (bias ? bias[x] : 0.0f);
                    order[x] = x;
                }
                std::partial_sort(order, order + topk, order + N_EXPERT, [&](int a, int b) { return sel[a] > sel[b]; });
                for (int k = 0; k < topk; ++k) pop[order[k]] += prob[order[k]];
            }
            int eord[N_EXPERT]; for (int x = 0; x < N_EXPERT; ++x) eord[x] = x;
            std::partial_sort(eord, eord + prefill_cap, eord + N_EXPERT, [&](int a, int b) { return pop[a] > pop[b]; });
            allowed.assign(N_EXPERT, 0);
            for (int i = 0; i < prefill_cap; ++i) allowed[eord[i]] = 1;
        }
        for (int t = 0; t < T; ++t) {
            const float * lg = (const float *) b_router.contents + (size_t) t * N_EXPERT;
            float prob[N_EXPERT], sel[N_EXPERT]; int order[N_EXPERT];
            for (int x = 0; x < N_EXPERT; ++x) {
                prob[x] = 1.0f / (1.0f + expf(-lg[x]));
                const bool masked = (!allowed.empty() && !allowed[x]) || (!emap_mask.empty() && !emap_mask[ip * N_EXPERT + x]);
                sel[x] = masked ? -1e30f : (prob[x] + (bias ? bias[x] : 0.0f));
                if (T == 1 && cache_prior > 0.0f) {
                    auto it = gr.slot_of.find((int64_t) ip * N_EXPERT + x);
                    if (it != gr.slot_of.end() && gr.pending[it->second].load() == 0) sel[x] += cache_prior;
                }
                order[x] = x;
            }
            std::partial_sort(order, order + N_USED, order + N_EXPERT, [&](int a, int b) { return sel[a] > sel[b]; });
            if (cal_mode && il >= 0 && il < N_SLOT) {
                int tmp_o[N_USED];
                for (int k = 0; k < N_USED; ++k) tmp_o[k] = order[k];
                std::sort(tmp_o, tmp_o + N_USED, [&](int a, int b) { return prob[a] > prob[b]; });
                float ps = 0; for (int k = 0; k < N_USED; ++k) ps += prob[tmp_o[k]];
                const float inv = 1.0f / (ps + 1e-20f);
                float c4 = 0, cum = 0; int k85 = N_USED;
                for (int k = 0; k < N_USED; ++k) {
                    const float p = prob[tmp_o[k]] * inv;
                    if (k < 4) c4 += p;
                    cum += p;
                    if (k85 == N_USED && cum >= 0.85f) k85 = k + 1;
                }
                cal_audit[il].sum_top1 += prob[tmp_o[0]] * inv;
                cal_audit[il].sum_top4 += c4;
                cal_audit[il].sum_k85  += k85;
                cal_audit[il].n_route++;
            }
            int tk = (T > 1 && prefill_topk > 0) ? prefill_topk : topk;
            if (T > 1 && prefill_topk == 0) {
                int eff_topk, eff_min_k; float eff_tau, eff_tp;
                route_params(il, ip, eff_topk, eff_tau, eff_tp, eff_min_k);
                const float tp_val = fabsf(eff_tp);
                if (tp_val > 0.0f && tp_val < 1.0f) {
                    std::sort(order, order + eff_topk, [&](int a, int b) { return prob[a] > prob[b]; });
                    float psum = 0;
                    for (int k = 0; k < eff_topk; ++k) psum += prob[order[k]];
                    const float goal = tp_val * psum;
                    float cum = 0; int kept = 0;
                    const int mk = std::min(eff_min_k, eff_topk);
                    for (int k = 0; k < eff_topk; ++k) {
                        cum += prob[order[k]]; kept = k + 1;
                        if (kept >= mk && cum >= goal) break;
                    }
                    tk = kept;
                } else if (eff_tau > 0.0f) {
                    float psum = 0;
                    for (int k = 0; k < eff_topk; ++k) psum += prob[order[k]];
                    const float thresh = eff_tau * psum;
                    int kept = 0;
                    for (int k = 0; k < eff_topk; ++k) if (k < eff_min_k || prob[order[k]] >= thresh) order[kept++] = order[k];
                    tk = kept;
                }
            }
            float ws = 0;
            for (int k = 0; k < tk; ++k) ws += prob[order[k]];
            for (int k = 0; k < N_USED; ++k) {
                top[t * N_USED + k] = k < tk ? order[k] : -1;
                wts[t * N_USED + k] = k < tk ? prob[order[k]] / (ws + 1e-20f) * w_scale * e.dn_scale[order[k]] : 0.0f;
            }
        }
        }
        // Seed Markov next-token transition table during prefill when INK_COACT_PF > 0 (zero GPU cost, <0.05 ms CPU)
        if (coact_pf > 0 && T > 1) {
            if (trans_tbl.empty()) trans_tbl.assign((size_t) N_PHYS * N_EXPERT * N_EXPERT, 0);
            uint8_t * tbase = trans_tbl.data() + (size_t) ip * N_EXPERT * N_EXPERT;
            for (int t = 1; t < T; ++t) {
                const int p0 = top[(t - 1) * N_USED];
                if (p0 < 0) continue;
                uint8_t * row = tbase + (size_t) p0 * N_EXPERT;
                for (int k = 0; k < N_USED; ++k) {
                    const int ex = top[t * N_USED + k];
                    if (ex >= 0 && row[ex] < 255) row[ex]++;
                }
            }
            if (top[(T - 1) * N_USED] >= 0) prev_top0[ip] = top[(T - 1) * N_USED];
        }
        if (dump) {
            std::vector<float> tk(top.begin(), top.end());
            dump("ffn_moe_topk-" + std::to_string(il), tk.data(), tk.size());
        }
        float * wt = (float *) b_wt.contents;
        int32_t * rows = (int32_t *) b_rows.contents;
        float * rsc = (float *) b_rscale.contents;
        bool did_reduce = false;
        int reduce_k = N_USED;
        if (T == 1) {
            if (pg_study) pregate_study(l, il, top);
            int32_t slots[N_USED];
            int nk = 0;
            int keep_ex[N_USED];
            float keep_wt[N_USED];
            if (defer_tau > 0) {
                float prob[N_USED], psum = 0;
                const float * lg0 = (const float *) b_router.contents;
                for (int k = 0; k < topk; ++k) { prob[k] = 1.0f / (1.0f + expf(-lg0[top[k]])); psum += prob[k]; }
                int keep_k[N_USED];
                float ksum = 0;
                for (int k = 0; k < topk; ++k) {
                    auto it = gr.slot_of.find((int64_t) ip * N_EXPERT + top[k]);
                    const bool resident = it != gr.slot_of.end() && gr.pending[it->second].load() == 0;
                    if (resident || prob[k] / psum >= defer_tau) { keep_ex[nk] = top[k]; keep_k[nk++] = k; ksum += prob[k]; }
                    else {
                        st.deferred++;
                        if (it == gr.slot_of.end() && io.queued() < defer_queue_max) { const int x = top[k]; prefetch(ip, &x, 1); }
                    }
                }
                fetch(ip, keep_ex, nk, slots);
                for (int i = 0; i < nk; ++i) keep_wt[i] = prob[keep_k[i]] / (ksum + 1e-20f) * w_scale * e.dn_scale[keep_ex[i]];
            } else {
                nk = topk;
                for (int k = 0; k < nk; ++k) { keep_ex[k] = top[k]; keep_wt[k] = wts[k]; }
                fetch(ip, keep_ex, nk, slots);
            }
            if (pf_K > 0) {
                const int np = next_phys(il);
                if (np >= 0) { auto pred = predict(np, pf_K); prefetch(np, pred.data(), (int) pred.size()); }
            }
            int32_t * ids = (int32_t *) b_ids.contents;
            for (int k = 0; k < nk; ++k) { ids[k] = slots[k]; wt[k] = keep_wt[k]; rows[k] = k; rsc[k] = e.gu_scale[keep_ex[k]]; }
            begin();
            if (prof) prof_cur = "experts";
            if (fused_moe && gu_situ_kernel(gr.gu_type)) {
                moe_gu_situ(enc, gr, b_x, nk);
            } else if (nk > 0) {
                mv_id(enc, gr.gu_type, N_EMBD, 2 * N_FF, gr.gu_bank, 0, gr.gu_bytes, b_x, 1, b_gu_d, nk);
                bar();
                situ(nk, 0, true);
            }
            bar();
            if (fused_dn > 0 && gr.dn_type == GGML_TYPE_Q2_0) {
                if (fused_dn == 3) {
                    struct { int32_t ne00, ne01; uint64_t nb01, stride; } a = {N_FF, N_EMBD, ggml_row_size(gr.dn_type, N_FF), gr.dn_bytes};
                    [enc setComputePipelineState:pipe_lit("ink_mv_id_q2_0")];
                    [enc setBytes:&a length:sizeof(a) atIndex:0];
                    [enc setBuffer:gr.dn_bank offset:0 atIndex:1];
                    [enc setBuffer:b_h_d offset:0 atIndex:2];
                    [enc setBuffer:b_ids offset:0 atIndex:3];
                    [enc setBuffer:b_y_d offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N_EMBD + 15) / 16, 1, nk) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                    bar();
                    reduce_k = nk;
                } else {
                    moe_dn_reduce_q2_0(enc, gr, b_moe, nk, 0, fused_dn == 2);
                    did_reduce = true;
                }
            } else {
                if (nk > 0) {
                    mv_id(enc, gr.dn_type, N_FF, N_EMBD, gr.dn_bank, 0, gr.dn_bytes, b_h_d, nk, b_y_d, nk);
                    bar();
                }
                reduce_k = nk;
            }
        } else {
            // group rows by expert: row r = one (token, expert) pair; rows of an expert are contiguous
            std::vector<std::vector<int>> by(N_EXPERT);
            for (int i = 0; i < T * N_USED; ++i) {
                if (top[i] >= 0) by[top[i]].push_back(i);
                else { rows[i] = 0; wt[i] = 0.0f; }
            }
            std::vector<int> uniq, start(N_EXPERT + 1, 0);
            int32_t * src = (int32_t *) b_src.contents;
            int r = 0;
            for (int x = 0; x < N_EXPERT; ++x) {
                if (by[x].empty()) continue;
                uniq.push_back(x);
                start[x] = r;
                for (int i : by[x]) { src[r] = i / N_USED; rows[i] = r; wt[i] = wts[i]; rsc[r] = e.gu_scale[x]; r++; }
            }
            if (calib) {
                const float * bx = (const float *) b_x.contents;
                const float * bfi = (const float *) b_ffn_inp.contents;
                CalibData::add_sq_rows(&calib->ffn_in_sq[(size_t) ip * N_EMBD], bx, T, N_EMBD);
                calib->ffn_in_cnt[ip] += T;
                double in_nrm = 0.0;
                for (int t = 0; t < T; ++t) {
                    const float * row_in = bfi + (size_t) t * N_EMBD;
                    double s2 = 0.0;
                    for (int c = 0; c < N_EMBD; ++c) s2 += (double) row_in[c] * (double) row_in[c];
                    in_nrm += sqrt(s2);
                }
                calib->visit_in_norm[il] += in_nrm;
                for (int x : uniq) {
                    float * ex_x = &calib->exp_x_sq[((size_t) ip * N_EXPERT + x) * N_EMBD];
                    double psum_e = 0.0;
                    for (int i : by[x]) {
                        const int t = i / N_USED;
                        const float * xr = bx + (size_t) t * N_EMBD;
                        for (int c = 0; c < N_EMBD; ++c) ex_x[c] += xr[c] * xr[c];
                        psum_e += (double) fabsf(wts[i]);
                    }
                    calib->exp_count[(size_t) ip * N_EXPERT + x] += (uint64_t) by[x].size();
                    calib->exp_prob_sum[(size_t) ip * N_EXPERT + x] += psum_e;
                    calib->visit_exp_prob[(size_t) il * N_EXPERT + x] += (float) psum_e;
                }
            }
            const bool use_grp_gu = gguf_grouped_pf && !calib &&
                                    (gr.gu_type == GGML_TYPE_IQ2_XXS || gr.gu_type == GGML_TYPE_IQ2_XS || gr.gu_type == GGML_TYPE_IQ1_S);
            const bool use_grp_dn = gguf_grouped_pf && !calib && (gr.dn_type == GGML_TYPE_Q2_0);
            begin();
            if (!use_grp_gu) {
                // gather the expert inputs: xg[r] = x[src[r]] (skipped when native grouped BN=64 gu_situ reads b_x[src] directly!)
                struct { int32_t n, n_rows; } a = {N_EMBD, r};
                [enc setComputePipelineState:pipe_lit("ink_gather")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:b_x offset:0 atIndex:1]; [enc setBuffer:b_src offset:0 atIndex:2]; [enc setBuffer:b_xg offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N_EMBD, r, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();
            }
            // experts in chunks: pipeline SSD reads with GPU mm() inside the same layer when >= 24 experts miss!
            int n_miss = 0;
            for (int x : uniq) if (!gr.slot_of.count((int64_t) ip * N_EXPERT + x)) n_miss++;
            const bool edge_pinned = core_pin_cache && !(ip >= CORE_START && ip < CORE_END) &&
                                     gr.warm_core_fill > 0 && gr.warm_core_fill < gr.n_slots;
            const int avail_slots = edge_pinned ? (gr.n_slots - gr.warm_core_fill) : gr.n_slots;
            const int pf_chunk = getenv("INK_PF_CHUNK") ? std::max(8, atoi(getenv("INK_PF_CHUNK"))) : 16;
            const bool do_pipe = (T >= 128 && seq_prefill && !prof && !dump && !calib && uniq.size() <= (size_t) avail_slots && n_miss >= 24);
            const int cap = do_pipe ? std::min(pf_chunk, avail_slots) : avail_slots;
            std::vector<int> layer_pins;
            if (do_pipe || uniq.size() <= (size_t) avail_slots) layer_pins.reserve(uniq.size());
            struct Tile { int32_t ex, r0, ne, pad; };
            Tile * all_tiles = (Tile *) b_moe_tiles.contents;
            int tile_cursor = 0;
            for (size_t c0 = 0; c0 < uniq.size(); c0 += cap) {
                const int n = (int) std::min<size_t>(cap, uniq.size() - c0);
                std::vector<int32_t> slots(n);
                uint64_t io_ev_wait = 0;
                id<MTLIOCommandBuffer> io_cb_wait = nil;
                if (c0 > 0 && !do_pipe) { end_wait(); tile_cursor = 0; }
                if (seq_prefill) fetch_contig(ip, uniq.data() + c0, n, slots.data(), do_pipe ? &layer_pins : nullptr, &io_ev_wait, &io_cb_wait);
                else             fetch(ip, uniq.data() + c0, n, slots.data());
                if (do_pipe || uniq.size() <= (size_t) gr.n_slots) layer_pins.insert(layer_pins.end(), slots.begin(), slots.end());
                if (c0 > 0) begin();
                if (io_ev_wait > 0 && ev_io) {
                    // Hardware GPU wait on MTLIOCommandQueue: ink_gather + CPU mm() encoding overlap with NVMe DMA!
                    if (enc) { [enc endEncoding]; enc = nil; }
                    [cb encodeWaitForEvent:ev_io value:io_ev_wait];
                    enc = use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                         : [cb computeCommandEncoder];
                }

                // Optional Apple AMX (Accelerate cblas_sgemm) parallel prefill offload:
                // run top-ne experts on 4 P-cores + AMX concurrently while GPU computes the rest!
                std::vector<int> amx_list;
                std::vector<char> is_amx(n, 0);
                if ((amx_pf_experts > 0 || amx_pf_frac > 0.0f) && T >= 32 && !do_pipe && !calib && !dump && !prof &&
                    !use_grp_gu && !use_grp_dn && c0 == 0 && (size_t) n == uniq.size()) {
                    std::vector<int> ord(n);
                    std::iota(ord.begin(), ord.end(), 0);
                    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return by[uniq[a]].size() > by[uniq[b]].size(); });
                    if (amx_pf_frac > 0.0f) {
                        size_t tot_rows = 0;
                        for (int i = 0; i < n; ++i) tot_rows += by[uniq[i]].size();
                        const size_t target_rows = (size_t) ((double) tot_rows * (double) amx_pf_frac);
                        const int max_amx = std::min(8, n / 2);
                        size_t cur_rows = 0;
                        for (int k = 0; k < max_amx && cur_rows < target_rows; ++k) {
                            const size_t ne_k = by[uniq[ord[k]]].size();
                            if (ne_k < 16) break;
                            is_amx[ord[k]] = 1;
                            amx_list.push_back(ord[k]);
                            cur_rows += ne_k;
                        }
                    } else if (T >= 64) {
                        const int max_amx = std::min(amx_pf_experts, n / 2);
                        for (int k = 0; k < max_amx; ++k) {
                            if ((int) by[uniq[ord[k]]].size() >= 16) {
                                is_amx[ord[k]] = 1;
                                amx_list.push_back(ord[k]);
                            }
                        }
                    }
                }

                const int tile_base = tile_cursor;
                int n_chunk_tiles = 0;
                if (use_grp_gu || use_grp_dn) {
                    for (int i = 0; i < n; ++i) {
                        const int x = uniq[c0 + i], r0 = start[x], ne = (int) by[x].size();
                        for (int off = 0; off < ne; off += 32) {
                            all_tiles[tile_cursor++] = {slots[i], r0 + off, std::min(32, ne - off), x};
                            n_chunk_tiles++;
                        }
                    }
                }
                if (use_grp_gu && n_chunk_tiles > 0) {
                    const char * kname = gr.gu_type == GGML_TYPE_IQ2_XXS ? "ink_mm_iq2_xxs_gu_situ"
                                       : (gr.gu_type == GGML_TYPE_IQ2_XS ? "ink_mm_iq2_xs_gu_situ" : "ink_mm_iq1_s_gu_situ");
                    struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; int32_t n_tiles; } ag = {
                        N_EMBD, N_FF, ggml_row_size(gr.gu_type, N_EMBD), gr.gu_bytes, situ_beta, situ_lambda, n_chunk_tiles
                    };
                    [enc setComputePipelineState:pipe_lit(kname)];
                    [enc setBytes:&ag length:sizeof(ag) atIndex:0];
                    [enc setBuffer:gr.gu_bank offset:0 atIndex:1];
                    [enc setBuffer:b_x offset:0 atIndex:2];
                    [enc setBuffer:b_src offset:0 atIndex:3];
                    [enc setBuffer:b_moe_tiles offset:(size_t) tile_base * sizeof(Tile) atIndex:4];
                    [enc setBuffer:b_gu_sc offset:(size_t) ip * N_EXPERT * 4 atIndex:5];
                    [enc setBuffer:b_h offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N_FF / 32, n_chunk_tiles, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    bar();
                } else {
                    for (int i = 0; i < n; ++i) {
                        if (is_amx[i]) continue;
                        const int x = uniq[c0 + i], r0 = start[x], ne = (int) by[x].size();
                        const size_t base = (size_t) slots[i] * gr.gu_bytes;
                        mm(enc, gr.gu_type, N_EMBD, 2 * N_FF, gr.gu_bank, base, b_xg, (size_t) r0 * N_EMBD * 4, ne, b_gu, (size_t) r0 * 2 * N_FF * 4);
                    }
                    bar();
                    const int ra = start[uniq[c0]], rb = c0 + n < uniq.size() ? start[uniq[c0 + n]] : r;
                    situ(rb - ra, ra);
                    bar();
                }
                if (use_grp_dn && n_chunk_tiles > 0) {
                    struct { int32_t ne00, ne01; uint64_t nb01, stride; int32_t n_tiles; } ad = {
                        N_FF, N_EMBD, ggml_row_size(gr.dn_type, N_FF), gr.dn_bytes, n_chunk_tiles
                    };
                    [enc setComputePipelineState:pipe_lit("ink_mm_q2_0_dn")];
                    [enc setBytes:&ad length:sizeof(ad) atIndex:0];
                    [enc setBuffer:gr.dn_bank offset:0 atIndex:1];
                    [enc setBuffer:b_h offset:0 atIndex:2];
                    [enc setBuffer:b_moe_tiles offset:(size_t) tile_base * sizeof(Tile) atIndex:3];
                    [enc setBuffer:b_y offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(N_EMBD / 64, n_chunk_tiles, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    bar();
                } else {
                    for (int i = 0; i < n; ++i) {
                        if (is_amx[i]) continue;
                        const int x = uniq[c0 + i], r0 = start[x], ne = (int) by[x].size();
                        const size_t base = (size_t) slots[i] * gr.dn_bytes;
                        mm(enc, gr.dn_type, N_FF, N_EMBD, gr.dn_bank, base, b_h, (size_t) r0 * N_FF * 4, ne, b_y, (size_t) r0 * N_EMBD * 4);
                    }
                    bar();
                }
                if (!amx_list.empty()) {
                    // Kick GPU asynchronously and run AMX experts in parallel on 4 P-cores + AMX!
                    commit_async();
                    if (io_cb_wait) {
                        if (@available(macOS 13.0, *)) {
                            [io_cb_wait waitUntilCompleted];
                            if (io_cb_wait.status != MTLIOStatusComplete) { fprintf(stderr, "ink: MTLIO expert read failed\n"); abort(); }
                        }
                    }
                    if (amx_w_gu.size() < (size_t) 2 * N_FF * N_EMBD) amx_w_gu.resize((size_t) 2 * N_FF * N_EMBD);
                    if (amx_w_dn.size() < (size_t) N_EMBD * N_FF)     amx_w_dn.resize((size_t) N_EMBD * N_FF);
                    const auto gu_to_f = ggml_get_type_traits(gr.gu_type)->to_float;
                    const auto dn_to_f = ggml_get_type_traits(gr.dn_type)->to_float;
                    const size_t gu_row_b = ggml_row_size(gr.gu_type, N_EMBD);
                    const size_t dn_row_b = ggml_row_size(gr.dn_type, N_FF);
                    const float * bx_f = (const float *) b_x.contents;
                    const int32_t * src_p = (const int32_t *) b_src.contents;
                    float * by_f = (float *) b_y.contents;
                    const float beta = situ_beta, lambda = situ_lambda;
                    dispatch_queue_t pq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                    for (int idx : amx_list) {
                        const int x = uniq[idx], r0 = start[x], ne = (int) by[x].size();
                        if ((int) amx_x.size()  < ne * N_EMBD)    amx_x.resize((size_t) ne * N_EMBD);
                        if ((int) amx_gu.size() < ne * 2 * N_FF)  amx_gu.resize((size_t) ne * 2 * N_FF);
                        if ((int) amx_h.size()  < ne * N_FF)      amx_h.resize((size_t) ne * N_FF);
                        for (int j = 0; j < ne; ++j) {
                            memcpy(amx_x.data() + (size_t) j * N_EMBD, bx_f + (size_t) src_p[r0 + j] * N_EMBD, (size_t) N_EMBD * 4);
                        }
                        const uint8_t * gu_src = (const uint8_t *) gr.gu_bank.contents + (size_t) slots[idx] * gr.gu_bytes;
                        float * wgu = amx_w_gu.data();
                        dispatch_apply(4, pq, ^(size_t c) {
                            const int r_lo = (int) c * (2 * N_FF / 4);
                            const int r_hi = (c == 3) ? (2 * N_FF) : (r_lo + (2 * N_FF / 4));
                            for (int rr = r_lo; rr < r_hi; ++rr)
                                gu_to_f(gu_src + (size_t) rr * gu_row_b, wgu + (size_t) rr * N_EMBD, N_EMBD);
                        });
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    ne, 2 * N_FF, N_EMBD, e.gu_scale[x],
                                    amx_x.data(), N_EMBD, wgu, N_EMBD, 0.0f, amx_gu.data(), 2 * N_FF);
                        const float * agu = amx_gu.data();
                        float * ah = amx_h.data();
                        dispatch_apply(4, pq, ^(size_t c) {
                            const int j0 = (int) ((size_t) ne * c / 4);
                            const int j1 = (int) ((size_t) ne * (c + 1) / 4);
                            for (int j = j0; j < j1; ++j) {
                                const float * gr_p = agu + (size_t) j * 2 * N_FF;
                                float * hr_p = ah + (size_t) j * N_FF;
                                for (int k = 0; k < N_FF; ++k) {
                                    const float g = gr_p[k], u = gr_p[N_FF + k];
                                    hr_p[k] = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g))) * lambda * tanhf(u / lambda);
                                }
                            }
                        });
                        const uint8_t * dn_src = (const uint8_t *) gr.dn_bank.contents + (size_t) slots[idx] * gr.dn_bytes;
                        float * wdn = amx_w_dn.data();
                        dispatch_apply(4, pq, ^(size_t c) {
                            const int r_lo = (int) c * (N_EMBD / 4);
                            const int r_hi = (c == 3) ? N_EMBD : (r_lo + (N_EMBD / 4));
                            for (int rr = r_lo; rr < r_hi; ++rr)
                                dn_to_f(dn_src + (size_t) rr * dn_row_b, wdn + (size_t) rr * N_FF, N_FF);
                        });
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    ne, N_EMBD, N_FF, 1.0f,
                                    ah, N_FF, wdn, N_FF, 0.0f, by_f + (size_t) r0 * N_EMBD, N_EMBD);
                    }
                    end_wait();
                    begin();
                } else if (do_pipe && c0 + n < uniq.size()) commit_async();
            }
            if (do_pipe || uniq.size() <= (size_t) gr.n_slots) { cur_pins = std::move(layer_pins); cur_group = e.group; }
            if (T >= 64 && seq_prefill && !prof && !dump && !calib) {
                const int np = next_phys(il);
                if (np >= 0) {
                    if (prefill_cap >= N_EXPERT) prefetch_contig_async(np, N_EXPERT);
                    else if (cap_prefetch && has_warm_rank) prefetch_contig_async(np, prefill_cap);
                }
            }
            if (calib) {
                end_wait();
                const float * bh = (const float *) b_h.contents;
                const float * by_f = (const float *) b_y.contents;
                for (int x : uniq) {
                    const int r0 = start[x];
                    const int ne = (int) by[x].size();
                    float * ex_h = &calib->exp_h_sq[((size_t) ip * N_EXPERT + x) * N_FF];
                    double en = 0.0, en2 = 0.0;
                    for (int j = 0; j < ne; ++j) {
                        const int rr = r0 + j;
                        const float w = wts[by[x][j]];
                        const float * hr = bh + (size_t) rr * N_FF;
                        for (int c = 0; c < N_FF; ++c) ex_h[c] += hr[c] * hr[c];
                        const float * yr = by_f + (size_t) rr * N_EMBD;
                        double norm2 = 0.0;
                        for (int c = 0; c < N_EMBD; ++c) norm2 += (double) yr[c] * (double) yr[c];
                        const double we = (double) fabsf(w) * sqrt(norm2);
                        en  += we;
                        en2 += we * we;
                    }
                    calib->exp_energy[(size_t) ip * N_EXPERT + x]    += en;
                    calib->exp_energy_sq[(size_t) ip * N_EXPERT + x] += en2;
                }
                double moe_nrm = 0.0;
                for (int t = 0; t < T; ++t) {
                    double s2 = 0.0;
                    for (int c = 0; c < N_EMBD; ++c) {
                        float acc = 0.0f;
                        for (int k = 0; k < N_USED; ++k) {
                            const float w = wt[t * N_USED + k];
                            if (w != 0.0f) acc += w * by_f[(size_t) rows[t * N_USED + k] * N_EMBD + c];
                        }
                        s2 += (double) acc * (double) acc;
                    }
                    moe_nrm += sqrt(s2);
                }
                calib->visit_moe_norm[il] += moe_nrm;
                begin();
            }
        }
        if (!did_reduce) {   // b_moe[t] = sum_k wt[t,k] * y[rows[t,k]]
            struct { int32_t n, k, T; } a = {N_EMBD, reduce_k, T};
            [enc setComputePipelineState:pipe_lit("ink_moe_reduce")];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:(T == 1 ? b_y_d : b_y) offset:0 atIndex:1]; [enc setBuffer:b_wt offset:0 atIndex:2];
            [enc setBuffer:b_rows offset:0 atIndex:3]; [enc setBuffer:b_moe offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(N_EMBD, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();
    }
    void situ(int n_rows, int r0, bool decode = false) {
        struct { int32_t n_ff, n_rows; float beta, lambda; } a = {N_FF, n_rows, situ_beta, situ_lambda};
        [enc setComputePipelineState:pipe_lit("ink_situ")];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:(decode ? b_gu_d : b_gu) offset:(size_t) r0 * 2 * N_FF * 4 atIndex:1];
        [enc setBuffer:b_rscale offset:(size_t) r0 * 4 atIndex:2];
        [enc setBuffer:(decode ? b_h_d : b_h) offset:(size_t) r0 * N_FF * 4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(N_FF, n_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // ---------------------------------------------------------- one ubatch
    const float * ubatch(const int32_t * tokens, int T, bool want_logits, bool all_logits = false) {
        const double t0 = now_s();
        arena_n = 1;                                      // row 0 is the temporary
        cpu_jobs.clear();
        gpu_route_active = !cal_mode && (is_pack ? (T <= 8 && !dump)
                                                 : ((T == 1 && gpu_route && !dump && n_past >= 8) || (verify_mode && T <= 8)));
        if (gpu_route_active && !is_pack) sync_slot_table();
        const double t_sync_end = now_s();
        if (verify_mode && !b_hist_trace) b_hist_trace = buf(8 * hist.length);
        if (is_pack) {
            const uint8_t * emb_base = (const uint8_t *) pack_mmap + emb_off;
            for (int t = 0; t < T; ++t) {
                memcpy((uint8_t *) b_emb.contents + (size_t) t * emb_row, emb_base + (uint64_t) tokens[t] * emb_row, emb_row);
                emb_hits++;
            }
        } else {   // embedding rows: O(1) hot-vocab preload + 8192-row RAM cache + OS-cached fd_emb (kills 3-4ms SSD stall!)
            const int n_pre = emb_row > 0 ? (int)(emb_preload.size() / emb_row) : 0;
            if (T <= 8 && gpu_route_active) {
                for (int t = 0; t < T; ++t) {
                    const int32_t tok = tokens[t];
                    uint8_t * dst = (uint8_t *) b_emb.contents + (size_t) t * emb_row;
                    if (tok >= 0 && tok < n_pre) {
                        memcpy(dst, emb_preload.data() + (size_t) tok * emb_row, emb_row);
                        emb_hits++;
                    } else {
                        auto it = emb_cache.find(tok);
                        if (it != emb_cache.end()) {
                            memcpy(dst, it->second.data(), emb_row);
                            emb_hits++;
                        } else {
                            if (pread(fd_emb, dst, emb_row, (off_t)(emb_off + (uint64_t) tok * emb_row)) != (ssize_t) emb_row) {
                                fprintf(stderr, "ink: emb read failed\n"); abort();
                            }
                            emb_misses++;
                            if (emb_cache.size() >= 8192) emb_cache.clear();
                            auto & v = emb_cache[tok];
                            v.resize(emb_row);
                            memcpy(v.data(), dst, emb_row);
                        }
                    }
                }
            } else {
                std::vector<IOPool::Job> jobs;
                for (int t = 0; t < T; ++t) {
                    const int32_t tok = tokens[t];
                    uint8_t * dst = (uint8_t *) b_emb.contents + (size_t) t * emb_row;
                    if (tok >= 0 && tok < n_pre) {
                        memcpy(dst, emb_preload.data() + (size_t) tok * emb_row, emb_row);
                    } else {
                        auto it = emb_cache.find(tok);
                        if (it != emb_cache.end()) memcpy(dst, it->second.data(), emb_row);
                        else jobs.push_back({fd_emb, emb_off + (uint64_t) tok * emb_row, emb_row, dst});
                    }
                }
                if (!jobs.empty()) io.run_all(jobs);
                // Warm emb_cache with prompt tokens read during prefill so decode hits them at 0.00 ms!
                for (int t = 0; t < T; ++t) {
                    const int32_t tok = tokens[t];
                    if (tok >= n_pre && emb_cache.size() < 8192 && !emb_cache.count(tok)) {
                        auto & v = emb_cache[tok];
                        v.resize(emb_row);
                        memcpy(v.data(), (uint8_t *) b_emb.contents + (size_t) t * emb_row, emb_row);
                    }
                }
            }
        }
        const double t_pre_end = now_s();
        begin();
        if (ds_active && ds_pend_n > 0) {
            encode_dspark_inject(enc, ds_pend_n, ds_pend_pos0, ds_pend_stride);
            ds_pos = ds_pend_pos0 + ds_pend_n;
            ds_pend_n = 0;
        }
        {
            int32_t n = N_EMBD;
            [enc setComputePipelineState:pipe_lit("ink_embed_iq4xs")];
            [enc setBuffer:b_emb offset:0 atIndex:0];
            [enc setBytes:&n length:4 atIndex:1];
            [enc setBuffer:b_cur offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N_EMBD / 16, T, 1) threadsPerThreadgroup:MTLSizeMake(144, 1, 1)];
            bar();
            rmsnorm(enc, b_cur, 0, &tok_norm, 1, b_cur, 0, N_EMBD, T, eps);
            bar();
        }
        auto append_fp16 = [&](id<MTLBuffer> bb, std::vector<uint16_t> & dst) {
            end_wait();
            const float * p = (const float *) bb.contents;
            const size_t n = (size_t) T * N_EMBD;
            const size_t old = dst.size();
            dst.resize(old + n);
            for (size_t i = 0; i < n; ++i) dst[old + i] = ggml_fp32_to_fp16(p[i]);
            begin();
        };
        if (cal_mode) append_fp16(b_cur, cal_emb);
        auto maybe_ds_tap = [&](int ord, id<MTLBuffer> src_b) {
            if (!ds_active || cal_mode) return;
            for (int m = 0; m < 4; ++m) {
                if (ds_tap_ord[m] == ord) {
                    copy(enc, src_b, 0, b_ds_taps, (size_t) m * T * N_EMBD * 4, T * N_EMBD);
                    bar();
                }
            }
        };
        auto maybe_split_enc = [&](int ord) {
            // Early-commit pipelining (opt-in via INK_EARLY_COMMIT=1; default OFF on GGUF to avoid IOPool drv_gap!)
            if (early_commit && T <= 8 && !prof && cpu_jobs.empty() && (ord == 3 || ord == 15)) {
                [enc endEncoding];
                [cb commit];
                early_cbs.push_back(cb);
                cb = [queue commandBuffer];
                enc = use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                     : [cb computeCommandEncoder];
            }
        };
        int exec_ord = 0;
        std::vector<int> blocks;
        for (int il = 0; il < CORE_START; ++il) {
            layer(il, il, T, blocks, nullptr, -1);
            maybe_ds_tap(exec_ord, b_cur);
            maybe_split_enc(exec_ord++);
        }
        copy(enc, b_cur, 0, b_prelude, 0, T * N_EMBD);
        bar();
        if (cal_mode) append_fp16(b_cur, cal_pre);
        const std::vector<int> prelude_blocks = blocks;
        for (int pass = 0; pass < n_passes; ++pass) {
            std::vector<int> bank;
            int bank_out = -1;
            if (pass > 0) {
                bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                bank_out = arena_add(b_cur, T);
                bar();
                copy(enc, b_prelude, 0, b_cur, 0, T * N_EMBD);
                bar();
                blocks = prelude_blocks;
            }
            for (int ip = CORE_START; ip < CORE_END; ++ip) {
                const int il = pass == 0 ? ip : N_PHYS + (pass - 1) * (CORE_END - CORE_START) + (ip - CORE_START);
                layer(il, ip, T, blocks, pass == 0 ? nullptr : &bank, bank_out);
                maybe_ds_tap(exec_ord, b_cur);
                maybe_split_enc(exec_ord++);
            }
            if (cal_mode && pass == 0) append_fp16(b_cur, cal_p0);
            if (cal_mode && pass == 1) append_fp16(b_cur, cal_p1);
        }
        for (int il = CORE_END; il < N_PHYS; ++il) {
            layer(il, il, T, blocks, nullptr, -1);
            maybe_ds_tap(exec_ord, b_cur);
            maybe_split_enc(exec_ord++);
        }
        tag("output_mix");
        {
            std::vector<int> stt = blocks; stt.push_back(arena_add(b_cur, T, ARENA_TMP));
            bar();
            mix(enc, stt, res, output_res_query.off, 1, T, b_x, 3);
            bar();
            maybe_ds_tap(48, b_x);
            rmsnorm(enc, b_x, 0, &output_norm, 1, b_x, 0, N_EMBD, T, eps);
            bar();
            if (calib) {
                end_wait();
                const float * ox = (const float *) b_x.contents;
                CalibData::add_sq_rows(calib->out_in_sq.data(), ox, T, N_EMBD);
                calib->out_in_cnt += T;
                calib->n_tokens += (uint32_t) T;
                if (!calib->out_cov.empty()) {
                    for (int t = 0; t < T; ++t) {
                        const float * xr = ox + (size_t) t * N_EMBD;
                        for (int i = 0; i < N_EMBD; ++i) {
                            const float xi = xr[i];
                            float * crow = calib->out_cov.data() + (size_t) i * N_EMBD;
                            for (int j = i; j < N_EMBD; ++j) crow[j] += xi * xr[j];
                        }
                    }
                }
                begin();
            }
            maybe_ds_tap(49, b_x);
            if (cal_mode) append_fp16(b_x, cal_fin);
            if (want_logits) {
                tag("lm_head");
                const bool use_shrt = (shrt_ok && shrt_enabled && !shrt_draft_only && output.type == GGML_TYPE_Q3_K && !dump);
                if (all_logits && T > 1) {
                    if (use_shrt && T <= 8) {
                        dispatch_shrt_lm(enc, b_x, 0, T, b_logits);
                    } else if (T <= 8 && !prof && !dump && cpu_lm_pct > 0 && output.type == GGML_TYPE_Q3_K) {
                        const int n_cpu = (n_vocab * cpu_lm_pct / 100) & ~31;
                        const int n_gpu = (n_vocab - n_cpu) & ~31;
                        const uint64_t seq = ++ev_seq;
                        [enc endEncoding];
                        [cb encodeSignalEvent:ev_gpu value:seq];
                        enc = use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                             : [cb computeCommandEncoder];
                        cpu_jobs.push_back({-1, -1, 0, 0, seq, true, n_gpu, n_vocab, T});
                        mv_batch_ggml(enc, output.type, output.ne[0], n_gpu, lm_buf, lm_off, b_x, 0, T, b_logits, 0, softcap, n_vocab_pad);
                    } else if (T <= 8 && output.type == GGML_TYPE_Q3_K) {
                        mv_batch_ggml(enc, output.type, output.ne[0], output.ne[1], lm_buf, lm_off, b_x, 0, T, b_logits, 0, softcap);
                    } else {
                        if (T <= 8) mv_batch_ggml(enc, output.type, output.ne[0], output.ne[1], lm_buf, lm_off, b_x, 0, T, b_logits, 0);
                        else        mm(enc, output.type, output.ne[0], output.ne[1], lm_buf, lm_off, b_x, 0, T, b_logits, 0);
                        bar();
                        ew(enc, "ink_softcap", {T * n_vocab_pad, softcap, 0, 0, 0}, {b_logits});
                    }
                } else if (use_shrt) {
                    dispatch_shrt_lm(enc, b_x, (size_t)(T - 1) * N_EMBD * 4, 1, b_logits);
                } else if (T == 1 && !prof && !dump && cpu_lm_pct > 0 && output.type == GGML_TYPE_Q3_K) {
                    const int n_cpu = (n_vocab * cpu_lm_pct / 100) & ~31;
                    const int n_gpu = (n_vocab - n_cpu) & ~31;
                    const uint64_t seq = ++ev_seq;
                    [enc endEncoding];
                    [cb encodeSignalEvent:ev_gpu value:seq];
                    enc = use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                         : [cb computeCommandEncoder];
                    cpu_jobs.push_back({-1, -1, 0, 0, seq, true, n_gpu, n_vocab, 1});
                    mv(enc, output.type, output.ne[0], n_gpu, lm_buf, lm_off, b_x, 0, b_logits, 0);
                    bar();
                    ew(enc, "ink_softcap", {n_gpu, softcap, 0, 0, 0}, {b_logits});
                } else if (output.type == GGML_TYPE_Q3_K && fused_lm_q3) {
                    struct { int32_t ne00, ne01; uint64_t nb01; float softcap; } a =
                        {(int32_t) output.ne[0], n_vocab, ggml_row_size(output.type, output.ne[0]), softcap};
                    [enc setComputePipelineState:pipe_lit("ink_mv_q3_K_softcap")];
                    [enc setBytes:&a length:sizeof(a) atIndex:0];
                    [enc setBuffer:lm_buf offset:lm_off atIndex:1];
                    [enc setBuffer:b_x offset:(size_t)(T - 1) * N_EMBD * 4 atIndex:2];
                    [enc setBuffer:b_logits offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n_vocab + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                } else {
                    mv(enc, output.type, output.ne[0], output.ne[1], lm_buf, lm_off, b_x, (size_t) (T - 1) * N_EMBD * 4, b_logits, 0);
                    bar();
                    ew(enc, "ink_softcap", {n_vocab, softcap, 0, 0, 0}, {b_logits});
                }
            }
        }
        const double t_enc_end = now_s();
        const double gpu0 = st.t_gpu;
        end_wait();
        const double t_wait_end = now_s();
        const bool was_dec1 = (T == 1 && gpu_route_active);
        if (gpu_route_active && is_pack) {
            decode_step++;
            st.hits += (uint64_t) T * N_SLOT * topk;
            gpu_route_active = false;
        } else if (gpu_route_active) {
            decode_step++;
            cache_decay();
            const int32_t * hl = (const int32_t *) b_hit_log.contents;
            const int32_t * ml = (const int32_t *) b_miss_log.contents;
            cur_pins.clear(); cur_group = -1;
            const int stride_log = (T == 1) ? N_USED : 8 * N_USED;
            for (int il = 0; il < N_SLOT; ++il) {
                const int ip = il < N_PHYS ? il : CORE_START + (il - N_PHYS) % (CORE_END - CORE_START);
                Group & gr = groups[L[ip].ex.group];
                for (int t = 0; t < T; ++t) {
                    const int base = il * stride_log + t * N_USED;
                    for (int k = 0; k < N_USED; ++k) {
                        const int ex = hl[base + k];
                        if (ex < 0) break;
                        st.hits++;
                        auto it = gr.slot_of.find((int64_t) ip * N_EXPERT + ex);
                        if (it != gr.slot_of.end()) cache_touch(gr, it->second, ip);
                    }
                }
            }
            if (pf_prio) {
                struct MissCand { int prio, ip, ex; };
                std::vector<MissCand> cands;
                cands.reserve(64);
                for (int il = 0; il < N_SLOT; ++il) {
                    const int ip = il < N_PHYS ? il : CORE_START + (il - N_PHYS) % (CORE_END - CORE_START);
                    const bool is_core = (ip >= CORE_START && ip < CORE_END);
                    for (int t = 0; t < T; ++t) {
                        const int base = il * stride_log + t * N_USED;
                        for (int k = 0; k < N_USED; ++k) {
                            const int ex = ml[base + k];
                            if (ex < 0) break;
                            st.misses++; st.deferred++;
                            cands.push_back({(is_core ? 100 : 0) + (N_USED - k), ip, ex});
                        }
                    }
                }
                std::sort(cands.begin(), cands.end(), [](const MissCand & a, const MissCand & b) { return a.prio > b.prio; });
                for (const auto & mc : cands) {
                    Group & gr = groups[L[mc.ip].ex.group];
                    const int64_t key = (int64_t) mc.ip * N_EXPERT + mc.ex;
                    if (!gr.slot_of.count(key) && io.queued() < defer_queue_max) {
                        prefetch(mc.ip, &mc.ex, 1);
                    }
                }
            } else {
                for (int il = 0; il < N_SLOT; ++il) {
                    const int ip = il < N_PHYS ? il : CORE_START + (il - N_PHYS) % (CORE_END - CORE_START);
                    Group & gr = groups[L[ip].ex.group];
                    for (int t = 0; t < T; ++t) {
                        const int base = il * stride_log + t * N_USED;
                        for (int k = 0; k < N_USED; ++k) {
                            const int ex = ml[base + k];
                            if (ex < 0) break;
                            st.misses++; st.deferred++;
                            const int64_t key = (int64_t) ip * N_EXPERT + ex;
                            if (!gr.slot_of.count(key) && io.queued() < defer_queue_max) {
                                prefetch(ip, &ex, 1);
                            }
                        }
                    }
                }
            }
            // Optional Markov transition predictive prefetch when SSD queue has idle slack
            if (coact_pf > 0) {
                if (trans_tbl.empty()) trans_tbl.assign((size_t) N_PHYS * N_EXPERT * N_EXPERT, 0);
                int cur_top0[N_PHYS];
                for (int ip = 0; ip < N_PHYS; ++ip) cur_top0[ip] = -1;
                for (int il = 0; il < N_SLOT; ++il) {
                    const int ip = il < N_PHYS ? il : CORE_START + (il - N_PHYS) % (CORE_END - CORE_START);
                    const int base = il * stride_log + (T - 1) * N_USED;
                    const int t0 = hl[base] >= 0 ? hl[base] : ml[base];
                    if (t0 >= 0) cur_top0[ip] = t0;
                    if (prev_top0[ip] >= 0) {
                        uint8_t * row = trans_tbl.data() + ((size_t) ip * N_EXPERT + prev_top0[ip]) * N_EXPERT;
                        for (int k = 0; k < N_USED; ++k) {
                            if (hl[base + k] >= 0 && row[hl[base + k]] < 255) row[hl[base + k]]++;
                            if (ml[base + k] >= 0 && row[ml[base + k]] < 255) row[ml[base + k]]++;
                        }
                    }
                }
                if (io.queued() < 8) {
                    struct PredCand { int score, ip, ex; };
                    std::vector<PredCand> pc;
                    pc.reserve(32);
                    for (int ip = CORE_START; ip < CORE_END; ++ip) {
                        const int t0 = cur_top0[ip];
                        if (t0 < 0) continue;
                        const Group & gr = groups[L[ip].ex.group];
                        const uint8_t * row = trans_tbl.data() + ((size_t) ip * N_EXPERT + t0) * N_EXPERT;
                        int best_ex = -1, best_sc = 1; // require count >= 2
                        for (int ex = 0; ex < N_EXPERT; ++ex) {
                            if ((int) row[ex] > best_sc && !gr.slot_of.count((int64_t) ip * N_EXPERT + ex)) {
                                best_sc = row[ex]; best_ex = ex;
                            }
                        }
                        if (best_ex >= 0) pc.push_back({best_sc, ip, best_ex});
                    }
                    std::sort(pc.begin(), pc.end(), [](const PredCand & a, const PredCand & b) { return a.score > b.score; });
                    int issued = 0;
                    for (const auto & p : pc) {
                        if (issued >= coact_pf || io.queued() >= 10) break;
                        prefetch(p.ip, &p.ex, 1);
                        issued++;
                    }
                }
                for (int ip = 0; ip < N_PHYS; ++ip) if (cur_top0[ip] >= 0) prev_top0[ip] = cur_top0[ip];
            }
            gpu_route_active = false;
        }
        if (was_dec1) {
            const double t_post_end = now_s();
            dec_gap_n++;
            dec_t_pre  += (t_pre_end - t0);
            dec_t_sync += (t_sync_end - t0);
            dec_t_emb  += (t_pre_end - t_sync_end);
            dec_t_enc  += (t_enc_end - t_pre_end);
            dec_t_wait += (t_wait_end - t_enc_end);
            dec_t_gpu  += (st.t_gpu - gpu0);
            dec_t_post += (t_post_end - t_wait_end);
        }
        if (prof) prof_report();
        if (dump) { dumpbuf("result_norm", b_x, (size_t) T * N_EMBD); if (want_logits) dumpbuf("result_output", b_logits, n_vocab); }
        ds_last_T = T;
        const int prev_past = n_past;
        n_past += T;
        if (ds_active && !verify_mode && !cal_mode) {
            dspark_inject(T, prev_past);
        }
        st.tokens += T;
        st.t_total += now_s() - t0;
        return want_logits ? (const float *) b_logits.contents : nullptr;
    }

    // times one candidate: R repetitions of the real decode shape (mv_id over 8 slots for experts, mv for projections)
    double time_kernel(ggml_type t, int ne00, int ne01, bool expert, id<MTLBuffer> w, size_t woff, size_t stride, int R, std::vector<float> & out) {
        float * x = (float *) b_xg.contents;
        for (int i = 0; i < N_USED * ne00; ++i) x[i] = sinf(i * 0.37f) * 0.5f;
        int32_t * ids = (int32_t *) b_ids.contents;
        for (int k = 0; k < N_USED; ++k) ids[k] = k;
        id<MTLCommandBuffer> c = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        for (int r = 0; r < R; ++r) {
            if (expert) mv_id(e, t, ne00, ne01, w, woff, stride, b_xg, 1, b_y, N_USED);
            else        mv(e, t, ne00, ne01, w, woff, b_xg, 0, b_y, 0);
        }
        [e endEncoding]; [c commit]; [c waitUntilCompleted];
        const size_t n = (size_t) (expert ? N_USED : 1) * ne01;
        out.assign((const float *) b_y.contents, (const float *) b_y.contents + n);
        return (c.GPUEndTime - c.GPUStartTime) / R;
    }
    int autotune(const std::string & path) {
        struct Case { ggml_type t; int ne00, ne01; bool expert; id<MTLBuffer> w; size_t woff, stride; std::string what; };
        std::vector<Case> cases;
        // experts: the first layer of every group, all 8 slots filled with real experts 0..7
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            Group & gr = groups[gi];
            int il = 0; while (L[il].ex.group != (int) gi) ++il;
            int ex[N_USED]; int32_t sl[N_USED]; for (int k = 0; k < N_USED; ++k) ex[k] = k;
            fetch(il, ex, N_USED, sl);
            // the slots of experts 0..7 may be anywhere; copy them into slots 0..7 order through ids
            int32_t * ids = (int32_t *) b_ids.contents; (void) ids;
            cases.push_back({gr.gu_type, N_EMBD, 2 * N_FF, true, gr.gu_bank, (size_t) 0, gr.gu_bytes, std::string("gate_up ") + ggml_type_name(gr.gu_type)});
            cases.push_back({gr.dn_type, N_FF, N_EMBD, true, gr.dn_bank, (size_t) 0, gr.dn_bytes, std::string("down    ") + ggml_type_name(gr.dn_type)});
        }
        // projections: one representative tensor per type
        std::map<int, const Wt *> rep_w;
        for (auto & l : L) for (const Wt * w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wgate, &l.rel})
            if (w->ok() && w->type != GGML_TYPE_F32 && !rep_w.count(w->type)) rep_w[w->type] = w;
        rep_w[output.type] = &output;
        for (auto & [t, w] : rep_w) cases.push_back({(ggml_type) t, (int) w->ne[0], (int) w->ne[1], false, res, w->off, 0, std::string("proj    ") + ggml_type_name((ggml_type) t)});

        const bool table_kernel[GGML_TYPE_COUNT] = {};
        auto nsg_ok = [&](ggml_type t) -> std::vector<int> {
            (void) table_kernel;
            if (t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ4_XS) return {2};
            return {1, 2, 4, 8};
        };
        // libraries per nr0 candidate (all types set to the same value)
        std::map<int, id<MTLLibrary>> libs;
        id<MTLLibrary> lib0 = lib;
        auto saved_pso = pso;
        std::string err;
        for (int v : {1, 2, 4, 8}) {
            std::map<int, int> nr0;
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) if (nr0_name((ggml_type) t)) nr0[t] = v;
            libs[v] = compile(nr0, err);
            if (!libs[v]) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        }
        std::map<int, std::tuple<double, int, int>> best;      // type -> (time, nr0, nsg), summed over its cases
        std::map<int, std::map<std::pair<int, int>, double>> acc;
        const int R = 40;
        for (auto & c : cases) {
            // reference output: default parameters, default library
            lib = lib0; clear_pso_caches(); pso = saved_pso; tune.clear();
            std::vector<float> ref;
            const double t_def = time_kernel(c.t, c.ne00, c.ne01, c.expert, c.w, c.woff, c.stride, R, ref);
            const MV d = mv_params_default(c.t, c.ne00);
            double bt = t_def; int bn = d.nr0, bs = d.nsg;
            for (int v : {1, 2, 4, 8}) for (int g : nsg_ok(c.t)) {
                if (c.ne00 < g * v * 32 / 32) continue;
                lib = libs[v]; clear_pso_caches(); tune.clear(); tune[c.t] = {v, g};
                std::vector<float> o;
                const double tt = time_kernel(c.t, c.ne00, c.ne01, c.expert, c.w, c.woff, c.stride, R, o);
                double num = 0, den = 0;
                for (size_t i = 0; i < ref.size(); ++i) { const double dd = o[i] - ref[i]; num += dd * dd; den += (double) ref[i] * ref[i]; }
                const double rel = sqrt(num / std::max(den, 1e-30));
                const bool ok = rel < 1e-4;
                acc[c.t][{v, g}] += ok ? tt : 1e9;
                if (ok && tt < bt) { bt = tt; bn = v; bs = g; }
            }
            fprintf(stderr, "tune %-14s %5dx%-5d default nr0=%d nsg=%d %7.1f us | best nr0=%d nsg=%d %7.1f us (%.2fx)\n", c.what.c_str(), c.ne01, c.ne00,
                    d.nr0, d.nsg, t_def * 1e6, bn, bs, bt * 1e6, t_def / bt);
            acc[c.t][{-1, -1}] += t_def;
        }
        // per type: the parameters with the lowest total time over its cases (default if nothing beats it)
        FILE * f = fopen(path.c_str(), "w");
        for (auto & [t, m] : acc) {
            const double t_def = m[{-1, -1}];
            double bt = t_def; std::pair<int, int> bp = {-1, -1};
            for (auto & [k, v] : m) if (k.first > 0 && v < bt) { bt = v; bp = k; }
            if (bp.first > 0 && bt < t_def * 0.97) {
                fprintf(f, "%s %d %d\n", ggml_type_name((ggml_type) t), bp.first, bp.second);
                fprintf(stderr, "tuned %-8s nr0=%d nsg=%d  %.2fx\n", ggml_type_name((ggml_type) t), bp.first, bp.second, t_def / bt);
            }
        }
        fclose(f);
        lib = lib0; clear_pso_caches(); pso = saved_pso; tune.clear();
        return 0;
    }

    // dispatch overhead: n tiny dispatches, serial vs concurrent encoders with a barrier every k dispatches
    void dispatch_bench() {
        for (int mode = 0; mode < 4; ++mode) {
            const int n = 2500, k = mode == 0 ? 1 : (mode == 1 ? 1 : (mode == 2 ? 4 : 16));
            id<MTLCommandBuffer> c = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = mode == 0 ? [c computeCommandEncoder] : [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int i = 0; i < n; ++i) {
                EW a = {N_EMBD, 1.0f, 0, 0, 0};
                [e setComputePipelineState:pipe("ink_copy")];
                [e setBytes:&a length:sizeof(a) atIndex:0];
                [e setBuffer:b_cur offset:0 atIndex:1];
                [e setBuffer:b_in[i % 3] offset:0 atIndex:2];
                [e dispatchThreads:MTLSizeMake(N_EMBD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (mode > 0 && (i + 1) % k == 0) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [e endEncoding]; [c commit]; [c waitUntilCompleted];
            const char * names[] = {"serial", "concurrent, barrier every 1", "concurrent, barrier every 4", "concurrent, barrier every 16"};
            fprintf(stderr, "dispatch_bench %-30s %d dispatches: %.2f ms GPU = %.1f us each\n", names[mode], n,
                    (c.GPUEndTime - c.GPUStartTime) * 1e3, (c.GPUEndTime - c.GPUStartTime) * 1e6 / n);
        }
    }

    // mat-mat (T rows) vs mat-vec per row, + fused decode MoE vs unfused
    int selftest() {
        int fails = 0;
        // 1. Fused decode MoE kernels vs unfused (8 experts per group)
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            Group & gr = groups[gi];
            int il = 0; while (L[il].ex.group != (int) gi) ++il;
            int ex[N_USED]; int32_t sl[N_USED]; for (int k = 0; k < N_USED; ++k) ex[k] = k;
            fetch(il, ex, N_USED, sl);
            float * x = (float *) b_x.contents;
            for (int i = 0; i < N_EMBD; ++i) x[i] = sinf(i * 0.37f) * 0.5f;
            int32_t * ids = (int32_t *) b_ids.contents;
            float * wt = (float *) b_wt.contents;
            int32_t * rows = (int32_t *) b_rows.contents;
            float * rsc = (float *) b_rscale.contents;
            for (int k = 0; k < N_USED; ++k) { ids[k] = sl[k]; wt[k] = 0.1f + 0.02f * k; rows[k] = k; rsc[k] = L[il].ex.gu_scale[k]; }

            const int R = 20;
            // Unfused gate_up + situ
            double t_gu_old = 0, t_gu_new = 0;
            std::vector<float> ref_h, got_h;
            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                for (int r = 0; r < R; ++r) {
                    mv_id(e, gr.gu_type, N_EMBD, 2 * N_FF, gr.gu_bank, 0, gr.gu_bytes, b_x, 1, b_gu_d, N_USED);
                    struct { int32_t n_ff, n_rows; float beta, lambda; } a = {N_FF, N_USED, situ_beta, situ_lambda};
                    [e setComputePipelineState:pipe("ink_situ")];
                    [e setBytes:&a length:sizeof(a) atIndex:0];
                    [e setBuffer:b_gu_d offset:0 atIndex:1]; [e setBuffer:b_rscale offset:0 atIndex:2]; [e setBuffer:b_h_d offset:0 atIndex:3];
                    [e dispatchThreads:MTLSizeMake(N_FF, N_USED, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                t_gu_old = (c.GPUEndTime - c.GPUStartTime) / R;
                ref_h.assign((const float *) b_h_d.contents, (const float *) b_h_d.contents + N_USED * N_FF);
            }
            if (gr.gu_type == GGML_TYPE_IQ2_XXS) {
                struct Var { const char * label; const char * fn; int mode; };
                const Var vars[] = {
                    {"iq2_xxs NR2-sh2", "ink_moe_gu_situ_iq2_xxs",     0},
                    {"iq2_xxs NR2-sh4", "ink_moe_gu_situ_iq2_xxs_nr2", 1},
                    {"iq2_xxs NR4-sh4", "ink_moe_gu_situ_iq2_xxs_sh4", 2},
                };
                for (auto & v : vars) {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < R; ++r) moe_gu_situ(e, gr, b_x, N_USED, 0, v.fn, v.mode);
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_gu_new = (c.GPUEndTime - c.GPUStartTime) / R;
                    got_h.assign((const float *) b_h_d.contents, (const float *) b_h_d.contents + N_USED * N_FF);
                    double num = 0, den = 0;
                    for (size_t i = 0; i < ref_h.size(); ++i) { double d = got_h[i] - ref_h[i]; num += d * d; den += (double) ref_h[i] * ref_h[i]; }
                    double rel = sqrt(num / std::max(den, 1e-30));
                    bool bad = rel > 1e-4; fails += bad;
                    fprintf(stderr, "fused gu+situ %-16s: old %6.1f us -> new %6.1f us (%.2fx) rel %.2e %s\n",
                            v.label, t_gu_old * 1e6, t_gu_new * 1e6, t_gu_old / t_gu_new, rel, bad ? "FAIL" : "OK");
                }
            } else if (gu_situ_kernel(gr.gu_type)) {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                for (int r = 0; r < R; ++r) moe_gu_situ(e, gr, b_x, N_USED);
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                t_gu_new = (c.GPUEndTime - c.GPUStartTime) / R;
                got_h.assign((const float *) b_h_d.contents, (const float *) b_h_d.contents + N_USED * N_FF);
                double num = 0, den = 0;
                for (size_t i = 0; i < ref_h.size(); ++i) { double d = got_h[i] - ref_h[i]; num += d * d; den += (double) ref_h[i] * ref_h[i]; }
                double rel = sqrt(num / std::max(den, 1e-30));
                bool bad = rel > 1e-4; fails += bad;
                fprintf(stderr, "fused gu+situ %-16s: old %6.1f us -> new %6.1f us (%.2fx) rel %.2e %s\n",
                        ggml_type_name(gr.gu_type), t_gu_old * 1e6, t_gu_new * 1e6, t_gu_old / t_gu_new, rel, bad ? "FAIL" : "OK");
            }
            // Down + reduce
            if (gr.dn_type == GGML_TYPE_Q2_0) {
                double t_dn_old = 0, t_dn_new = 0;
                std::vector<float> ref_o, got_o;
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < R; ++r) {
                        mv_id(e, gr.dn_type, N_FF, N_EMBD, gr.dn_bank, 0, gr.dn_bytes, b_h_d, N_USED, b_y_d, N_USED);
                        struct { int32_t n, k, T; } a = {N_EMBD, N_USED, 1};
                        [e setComputePipelineState:pipe("ink_moe_reduce")];
                        [e setBytes:&a length:sizeof(a) atIndex:0];
                        [e setBuffer:b_y_d offset:0 atIndex:1]; [e setBuffer:b_wt offset:0 atIndex:2];
                        [e setBuffer:b_rows offset:0 atIndex:3]; [e setBuffer:b_moe offset:0 atIndex:4];
                        [e dispatchThreads:MTLSizeMake(N_EMBD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_dn_old = (c.GPUEndTime - c.GPUStartTime) / R;
                    ref_o.assign((const float *) b_moe.contents, (const float *) b_moe.contents + N_EMBD);
                }
                for (int mode = 1; mode <= 3; ++mode) {
                    const char * lbl = mode == 1 ? "q2_0 fused-ib16" : (mode == 2 ? "q2_0 fused-ib8" : "q2_0 par-nr8+red");
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < R; ++r) {
                        if (mode == 3) {
                            struct { int32_t ne00, ne01; uint64_t nb01, stride; } a = {N_FF, N_EMBD, ggml_row_size(gr.dn_type, N_FF), gr.dn_bytes};
                            [e setComputePipelineState:pipe("ink_mv_id_q2_0")];
                            [e setBytes:&a length:sizeof(a) atIndex:0];
                            [e setBuffer:gr.dn_bank offset:0 atIndex:1];
                            [e setBuffer:b_h_d offset:0 atIndex:2];
                            [e setBuffer:b_ids offset:0 atIndex:3];
                            [e setBuffer:b_y_d offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 15) / 16, 1, N_USED) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                            struct { int32_t n, k, T; } ar = {N_EMBD, N_USED, 1};
                            [e setComputePipelineState:pipe("ink_moe_reduce")];
                            [e setBytes:&ar length:sizeof(ar) atIndex:0];
                            [e setBuffer:b_y_d offset:0 atIndex:1]; [e setBuffer:b_wt offset:0 atIndex:2];
                            [e setBuffer:b_rows offset:0 atIndex:3]; [e setBuffer:b_moe offset:0 atIndex:4];
                            [e dispatchThreads:MTLSizeMake(N_EMBD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            moe_dn_reduce_q2_0(e, gr, b_moe, N_USED, 0, mode == 2);
                        }
                    }
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_dn_new = (c.GPUEndTime - c.GPUStartTime) / R;
                    got_o.assign((const float *) b_moe.contents, (const float *) b_moe.contents + N_EMBD);
                    double num = 0, den = 0;
                    for (size_t i = 0; i < ref_o.size(); ++i) { double d = got_o[i] - ref_o[i]; num += d * d; den += (double) ref_o[i] * ref_o[i]; }
                    double rel = sqrt(num / std::max(den, 1e-30));
                    bool bad = rel > 1e-4; fails += bad;
                    fprintf(stderr, "fused dn+red  %-16s: old %6.1f us -> new %6.1f us (%.2fx) rel %.2e %s\n",
                            lbl, t_dn_old * 1e6, t_dn_new * 1e6, t_dn_old / t_dn_new, rel, bad ? "FAIL" : "OK");
                }
            }
            // Batched MoE correctness across all 3 mask paths (u=0: 1-tok mask=1, u=1: 2-tok mask=3, u=2: 3-tok mask=7)
            if (gu_situ_batch_kernel(gr.gu_type)) {
                const int Tb = 3;
                float * xb = (float *) b_xg.contents;
                for (int t = 0; t < Tb; ++t) for (int i = 0; i < N_EMBD; ++i) xb[t * N_EMBD + i] = sinf(i * 0.31f + t * 1.1f) * 0.5f;
                int32_t * us = (int32_t *) b_u_slots.contents;
                float   * ur = (float *)   b_u_rsc.contents;
                uint32_t * um = (uint32_t *) b_u_mask.contents;
                int32_t * uc = (int32_t *) b_u_count.contents;
                uc[0] = 3;
                us[0] = sl[0]; ur[0] = L[il].ex.gu_scale[0]; um[0] = 1u;  // 1-tok
                us[1] = sl[1]; ur[1] = L[il].ex.gu_scale[1]; um[1] = 3u;  // 2-tok
                us[2] = sl[2]; ur[2] = L[il].ex.gu_scale[2]; um[2] = 7u;  // 3-tok
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    struct { int32_t ne00, n_ff, T; uint64_t nb01, stride; float beta, lambda; } a =
                        {N_EMBD, N_FF, Tb, ggml_row_size(gr.gu_type, N_EMBD), gr.gu_bytes, situ_beta, situ_lambda};
                    [e setComputePipelineState:pipe(gu_situ_batch_kernel(gr.gu_type))];
                    [e setBytes:&a length:sizeof(a) atIndex:0];
                    [e setBuffer:gr.gu_bank offset:0 atIndex:1]; [e setBuffer:b_xg offset:0 atIndex:2];
                    [e setBuffer:b_u_slots offset:0 atIndex:3]; [e setBuffer:b_u_rsc offset:0 atIndex:4];
                    [e setBuffer:b_u_mask offset:0 atIndex:5]; [e setBuffer:b_u_count offset:0 atIndex:6];
                    [e setBuffer:b_h_d offset:0 atIndex:7];
                    if (gr.gu_type == GGML_TYPE_IQ2_XXS) {
                        [e setThreadgroupMemoryLength:pad16((256 + 128) * 8) atIndex:0];
                        [e dispatchThreadgroups:MTLSizeMake((N_FF + 15) / 16, 1, 3) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    } else if (gr.gu_type == GGML_TYPE_IQ2_XS) {
                        [e setThreadgroupMemoryLength:pad16((512 + 128) * 8) atIndex:0];
                        [e dispatchThreadgroups:MTLSizeMake((N_FF + 15) / 16, 1, 3) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    } else {
                        [e dispatchThreadgroups:MTLSizeMake((N_FF + 7) / 8, 1, 3) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                    }
                    struct { int32_t ne00, ne01, T; uint64_t nb01, stride; } ad =
                        {N_FF, N_EMBD, Tb, ggml_row_size(gr.dn_type, N_FF), gr.dn_bytes};
                    const bool is_q2 = gr.dn_type == GGML_TYPE_Q2_0;
                    [e setComputePipelineState:pipe(is_q2 ? "ink_moe_dn_batch_q2_0" : "ink_moe_dn_batch_nvfp4")];
                    [e setBytes:&ad length:sizeof(ad) atIndex:0];
                    [e setBuffer:gr.dn_bank offset:0 atIndex:1]; [e setBuffer:b_h_d offset:0 atIndex:2];
                    [e setBuffer:b_u_slots offset:0 atIndex:3]; [e setBuffer:b_u_mask offset:0 atIndex:4];
                    [e setBuffer:b_u_count offset:0 atIndex:5]; [e setBuffer:b_y_d offset:0 atIndex:6];
                    if (is_q2) [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 15) / 16, 1, 3) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                    else       [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 3) / 4, 1, 3) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                }
                std::vector<float> got_hb((const float *) b_h_d.contents, (const float *) b_h_d.contents + 3 * Tb * N_FF);
                std::vector<float> got_yb((const float *) b_y_d.contents, (const float *) b_y_d.contents + 3 * Tb * N_EMBD);
                double worst_h = 0, worst_y = 0;
                for (int u = 0; u < 3; ++u) {
                    for (int t = 0; t < Tb; ++t) {
                        if (!(um[u] & (1u << t))) continue;
                        ids[0] = us[u]; rsc[0] = ur[u];
                        memcpy(b_x.contents, xb + t * N_EMBD, N_EMBD * 4);
                        id<MTLCommandBuffer> c = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        mv_id(e, gr.gu_type, N_EMBD, 2 * N_FF, gr.gu_bank, 0, gr.gu_bytes, b_x, 1, b_gu_d, 1);
                        struct { int32_t n_ff, n_rows; float beta, lambda; } a = {N_FF, 1, situ_beta, situ_lambda};
                        [e setComputePipelineState:pipe("ink_situ")];
                        [e setBytes:&a length:sizeof(a) atIndex:0];
                        [e setBuffer:b_gu_d offset:0 atIndex:1]; [e setBuffer:b_rscale offset:0 atIndex:2]; [e setBuffer:b_h_d offset:0 atIndex:3];
                        [e dispatchThreads:MTLSizeMake(N_FF, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        mv_id(e, gr.dn_type, N_FF, N_EMBD, gr.dn_bank, 0, gr.dn_bytes, b_h_d, 1, b_y_d, 1);
                        [e endEncoding]; [c commit]; [c waitUntilCompleted];
                        const float * rh = (const float *) b_h_d.contents, * ry = (const float *) b_y_d.contents;
                        double nh = 0, dh = 0, ny = 0, dy = 0;
                        for (int i = 0; i < N_FF; ++i) { double d = got_hb[(u * Tb + t) * N_FF + i] - rh[i]; nh += d * d; dh += (double) rh[i] * rh[i]; }
                        for (int i = 0; i < N_EMBD; ++i) { double d = got_yb[(u * Tb + t) * N_EMBD + i] - ry[i]; ny += d * d; dy += (double) ry[i] * ry[i]; }
                        worst_h = std::max(worst_h, sqrt(nh / std::max(dh, 1e-30)));
                        worst_y = std::max(worst_y, sqrt(ny / std::max(dy, 1e-30)));
                    }
                }
                const double tol = (gr.gu_type == GGML_TYPE_IQ1_S) ? 5e-3 : 1e-3;
                bool bad = worst_h > tol || worst_y > tol; fails += bad;
                fprintf(stderr, "batch moe %-8s+%-6s (1/2/3-tok): rel_h %.2e rel_y %.2e %s\n",
                        ggml_type_name(gr.gu_type), ggml_type_name(gr.dn_type), worst_h, worst_y, bad ? "FAIL" : "OK");
            }
            // 1b. CPU ARM NEON FP16 + SDOT expert correctness + standalone speed + MTLSharedEvent CPU+GPU overlap microbench
            {
                ensure_cpu_pool();
                for (int i = 0; i < N_EMBD; ++i) x[i] = sinf(i * 0.37f) * 0.5f;
                for (int k = 0; k < N_USED; ++k) { ids[k] = sl[k]; wt[k] = 0.1f + 0.02f * k; rows[k] = k; rsc[k] = L[il].ex.gu_scale[k]; }
                // GPU reference full expert 0..7 output in b_y_d
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    mv_id(e, gr.gu_type, N_EMBD, 2 * N_FF, gr.gu_bank, 0, gr.gu_bytes, b_x, 1, b_gu_d, N_USED);
                    struct { int32_t n_ff, n_rows; float beta, lambda; } a = {N_FF, N_USED, situ_beta, situ_lambda};
                    [e setComputePipelineState:pipe_lit("ink_situ")];
                    [e setBytes:&a length:sizeof(a) atIndex:0];
                    [e setBuffer:b_gu_d offset:0 atIndex:1]; [e setBuffer:b_rscale offset:0 atIndex:2]; [e setBuffer:b_h_d offset:0 atIndex:3];
                    [e dispatchThreads:MTLSizeMake(N_FF, N_USED, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    mv_id(e, gr.dn_type, N_FF, N_EMBD, gr.dn_bank, 0, gr.dn_bytes, b_h_d, N_USED, b_y_d, N_USED);
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                }
                std::vector<float> ref_y((const float *) b_y_d.contents, (const float *) b_y_d.contents + N_EMBD);
                std::vector<float> got_y(N_EMBD, 0.0f);
                const size_t gu_nb01 = ggml_row_size(gr.gu_type, N_EMBD);
                const size_t dn_nb01 = ggml_row_size(gr.dn_type, N_FF);
                cpu_pool.begin_active();
                cpu_px.pack((const float *) b_x.contents, N_EMBD);
                cpu_pool.run_expert(
                    gr.gu_type, (const uint8_t *) gr.gu_bank.contents + (size_t) sl[0] * gr.gu_bytes, gu_nb01,
                    gr.dn_type, (const uint8_t *) gr.dn_bank.contents + (size_t) sl[0] * gr.dn_bytes, dn_nb01,
                    N_EMBD, N_FF, rsc[0], situ_beta, situ_lambda, cpu_px, got_y.data(), false);
                double num = 0, den = 0;
                for (int i = 0; i < N_EMBD; ++i) { double d = got_y[i] - ref_y[i]; num += d * d; den += (double) ref_y[i] * ref_y[i]; }
                const double rel = sqrt(num / std::max(den, 1e-30));
                const bool bad = rel > 2e-3;
                fails += bad;

                const double tc0 = now_s();
                for (int r = 0; r < R; ++r) {
                    cpu_px.pack((const float *) b_x.contents, N_EMBD);
                    cpu_pool.run_expert(
                        gr.gu_type, (const uint8_t *) gr.gu_bank.contents + (size_t) sl[r % N_USED] * gr.gu_bytes, gu_nb01,
                        gr.dn_type, (const uint8_t *) gr.dn_bank.contents + (size_t) sl[r % N_USED] * gr.dn_bytes, dn_nb01,
                        N_EMBD, N_FF, rsc[r % N_USED], situ_beta, situ_lambda, cpu_px, got_y.data(), false);
                }
                const double t_cpu1 = (now_s() - tc0) / R;
                if (gr.gu_type != GGML_TYPE_IQ1_S) cpu_px.pack_q8((const float *) b_x.contents, N_EMBD);
                else                               cpu_px.pack   ((const float *) b_x.contents, N_EMBD);
                cpu_pool.run_expert(
                    gr.gu_type, (const uint8_t *) gr.gu_bank.contents + (size_t) sl[0] * gr.gu_bytes, gu_nb01,
                    gr.dn_type, (const uint8_t *) gr.dn_bank.contents + (size_t) sl[0] * gr.dn_bytes, dn_nb01,
                    N_EMBD, N_FF, rsc[0], situ_beta, situ_lambda, cpu_px, got_y.data(), true);
                double snum = 0;
                for (int i = 0; i < N_EMBD; ++i) { double d = got_y[i] - ref_y[i]; snum += d * d; }
                const double rel_sd = sqrt(snum / std::max(den, 1e-30));
                const bool bad_sd = rel_sd > 1.5e-2;
                fails += bad_sd;
                const double tsd0 = now_s();
                for (int r = 0; r < R; ++r) {
                    if (gr.gu_type != GGML_TYPE_IQ1_S) cpu_px.pack_q8((const float *) b_x.contents, N_EMBD);
                    else                               cpu_px.pack   ((const float *) b_x.contents, N_EMBD);
                    cpu_pool.run_expert(
                        gr.gu_type, (const uint8_t *) gr.gu_bank.contents + (size_t) sl[r % N_USED] * gr.gu_bytes, gu_nb01,
                        gr.dn_type, (const uint8_t *) gr.dn_bank.contents + (size_t) sl[r % N_USED] * gr.dn_bytes, dn_nb01,
                        N_EMBD, N_FF, rsc[r % N_USED], situ_beta, situ_lambda, cpu_px, got_y.data(), true);
                }
                const double t_cpu1_sd = (now_s() - tsd0) / R;
                cpu_pool.end_active();

                // Single-CB MTLSharedEvent CPU+GPU overlap timing for c = 0, 1, 2, 3 (using integrated b_gu_d/b_h_d/b_y_d + ink_mv_id_q2_0)
                double t_ov[4] = {};
                for (int c_exp = 0; c_exp <= 3; ++c_exp) {
                    const int g_exp = N_USED - c_exp;
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    std::vector<uint64_t> seqs;
                    for (int r = 0; r < R; ++r) {
                        uint64_t sq = 0;
                        if (c_exp > 0) {
                            sq = ++ev_seq;
                            [e endEncoding];
                            [c encodeSignalEvent:ev_gpu value:sq];
                            e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                            seqs.push_back(sq);
                        }
                        if (fused_moe && gu_situ_kernel(gr.gu_type)) {
                            moe_gu_situ(e, gr, b_x, g_exp, 0);
                        } else {
                            mv_id(e, gr.gu_type, N_EMBD, 2 * N_FF, gr.gu_bank, 0, gr.gu_bytes, b_x, 1, b_gu_d, g_exp, 0);
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            struct { int32_t n_ff, n_rows; float beta, lambda; } as = {N_FF, g_exp, situ_beta, situ_lambda};
                            [e setComputePipelineState:pipe_lit("ink_situ")];
                            [e setBytes:&as length:sizeof(as) atIndex:0];
                            [e setBuffer:b_gu_d offset:0 atIndex:1]; [e setBuffer:b_rscale offset:0 atIndex:2]; [e setBuffer:b_h_d offset:0 atIndex:3];
                            [e dispatchThreads:MTLSizeMake(N_FF, g_exp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        if (fused_dn == 3 && gr.dn_type == GGML_TYPE_Q2_0) {
                            struct { int32_t ne00, ne01; uint64_t nb01, stride; } adn = {N_FF, N_EMBD, ggml_row_size(gr.dn_type, N_FF), gr.dn_bytes};
                            [e setComputePipelineState:pipe_lit("ink_mv_id_q2_0")];
                            [e setBytes:&adn length:sizeof(adn) atIndex:0];
                            [e setBuffer:gr.dn_bank offset:0 atIndex:1]; [e setBuffer:b_h_d offset:0 atIndex:2];
                            [e setBuffer:b_ids offset:0 atIndex:3]; [e setBuffer:b_y_d offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 15) / 16, 1, g_exp) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                        } else {
                            mv_id(e, gr.dn_type, N_FF, N_EMBD, gr.dn_bank, 0, gr.dn_bytes, b_h_d, g_exp, b_y_d, g_exp, 0);
                        }
                        if (c_exp > 0) {
                            [e endEncoding];
                            [c encodeWaitForEvent:ev_cpu value:sq];
                            e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        } else {
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        struct { int32_t n, k, T; } ar = {N_EMBD, N_USED, 1};
                        [e setComputePipelineState:pipe_lit("ink_moe_reduce")];
                        [e setBytes:&ar length:sizeof(ar) atIndex:0];
                        [e setBuffer:b_y_d offset:0 atIndex:1]; [e setBuffer:b_wt offset:0 atIndex:2];
                        [e setBuffer:b_rows offset:0 atIndex:3]; [e setBuffer:b_moe offset:0 atIndex:4];
                        [e dispatchThreads:MTLSizeMake(N_EMBD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [e endEncoding];
                    if (c_exp > 0) cpu_pool.begin_active();
                    const double tw0 = now_s();
                    [c commit];
                    for (uint64_t sq : seqs) {
                        while (ev_gpu.signaledValue < sq) {
                            const MTLCommandBufferStatus s = c.status;
                            if (s == MTLCommandBufferStatusError || s == MTLCommandBufferStatusCompleted) break;
#if defined(__aarch64__)
                            __asm__ __volatile__("yield" ::: "memory");
#endif
                        }
                        std::atomic_thread_fence(std::memory_order_acquire);
                        if (cpu_moe_sdot && gr.gu_type != GGML_TYPE_IQ1_S) cpu_px.pack_q8((const float *) b_x.contents, N_EMBD);
                        else                                               cpu_px.pack   ((const float *) b_x.contents, N_EMBD);
                        for (int k = g_exp; k < N_USED; ++k) {
                            cpu_pool.run_expert(
                                gr.gu_type, (const uint8_t *) gr.gu_bank.contents + (size_t) sl[k] * gr.gu_bytes, gu_nb01,
                                gr.dn_type, (const uint8_t *) gr.dn_bank.contents + (size_t) sl[k] * gr.dn_bytes, dn_nb01,
                                N_EMBD, N_FF, rsc[k], situ_beta, situ_lambda, cpu_px, (float *) b_y_d.contents + (size_t) k * N_EMBD, cpu_moe_sdot);
                        }
                        std::atomic_thread_fence(std::memory_order_release);
                        ev_cpu.signaledValue = sq;
                    }
                    if (c_exp > 0) cpu_pool.end_active();
                    [c waitUntilCompleted];
                    t_ov[c_exp] = (now_s() - tw0) / R;
                }
                fprintf(stderr, "cpu_hybrid grp%zu %-7s+%-5s: fp16 %.2e %s %5.1f us | sdot %.2e %s %5.1f us | 8G %5.1f | G7+C1 %5.1f (%.2fx) | G6+C2 %5.1f (%.2fx) | G5+C3 %5.1f (%.2fx)\n",
                        gi, ggml_type_name(gr.gu_type), ggml_type_name(gr.dn_type),
                        rel, bad ? "FAIL" : "OK", t_cpu1 * 1e6,
                        rel_sd, bad_sd ? "FAIL" : "OK", t_cpu1_sd * 1e6,
                        t_ov[0] * 1e6,
                        t_ov[1] * 1e6, t_ov[0] / t_ov[1],
                        t_ov[2] * 1e6, t_ov[0] / t_ov[2],
                        t_ov[3] * 1e6, t_ov[0] / t_ov[3]);
            }
        }
        // 2. LM head Q3_K + softcap microbench (T=1, T=2, T=4 when INK_LM_Q3=1)
        if (!is_pack && output.type == GGML_TYPE_Q3_K) {
            float * x = (float *) b_xg.contents;
            for (int i = 0; i < 4 * N_EMBD; ++i) x[i] = sinf(i * 0.23f) * 0.5f;
            const int R = 10;
            for (int T : {1, 2, 4}) {
                double t_old = 0, t_new = 0;
                std::vector<float> ref_l, got_l;
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < R; ++r) {
                        for (int t = 0; t < T; ++t)
                            mv(e, output.type, output.ne[0], output.ne[1], res, output.off, b_xg, (size_t) t * N_EMBD * 4, b_logits, (size_t) t * n_vocab_pad * 4);
                        ew(e, "ink_softcap", {T * n_vocab_pad, softcap, 0, 0, 0}, {b_logits});
                    }
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_old = (c.GPUEndTime - c.GPUStartTime) / R;
                    ref_l.assign((const float *) b_logits.contents, (const float *) b_logits.contents + T * n_vocab_pad);
                }
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < R; ++r) {
                        if (T == 1) {
                            struct { int32_t ne00, ne01; uint64_t nb01; float softcap; } a =
                                {(int32_t) output.ne[0], n_vocab, ggml_row_size(output.type, output.ne[0]), softcap};
                            [e setComputePipelineState:pipe("ink_mv_q3_K_softcap")];
                            [e setBytes:&a length:sizeof(a) atIndex:0];
                            [e setBuffer:res offset:output.off atIndex:1];
                            [e setBuffer:b_xg offset:0 atIndex:2];
                            [e setBuffer:b_logits offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake((n_vocab + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                        } else {
                            mv_batch_ggml(e, output.type, output.ne[0], output.ne[1], res, output.off, b_xg, 0, T, b_logits, 0, softcap);
                        }
                    }
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_new = (c.GPUEndTime - c.GPUStartTime) / R;
                    got_l.assign((const float *) b_logits.contents, (const float *) b_logits.contents + T * n_vocab_pad);
                }
                double num = 0, den = 0;
                const int nchk = (T == 1) ? n_vocab : T * n_vocab_pad;
                for (int i = 0; i < nchk; ++i) { double d = got_l[i] - ref_l[i]; num += d * d; den += (double) ref_l[i] * ref_l[i]; }
                double rel = sqrt(num / std::max(den, 1e-30));
                bool bad = rel > 1e-3; fails += bad;
                fprintf(stderr, "lm_head q3_K+sc T=%d           : old %6.1f us -> new %6.1f us (%.2fx) rel %.2e %s\n",
                        T, t_old * 1e6, t_new * 1e6, t_old / t_new, rel, bad ? "FAIL" : "OK");
            }
        }
        // 3. Fused QKV+gate+rel (T=1) microbench
        if (L[0].wq.type == GGML_TYPE_Q4_0 || L[0].wq.type == GGML_TYPE_Q4_K) {
            const Layer & l = L[0];
            float * x = (float *) b_x.contents;
            for (int i = 0; i < N_EMBD; ++i) x[i] = sinf(i * 0.17f) * 0.5f;
            const int R = 40;
            double t_old = 0, t_new = 0;
            std::vector<float> ref_q, ref_g, ref_r, ref_k, ref_v;
            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (int r = 0; r < R; ++r) {
                    mv(e, l.wq.type, l.wq.ne[0], l.wq.ne[1], res, l.wq.off, b_x, 0, b_q, 0);
                    mv(e, l.wgate.type, l.wgate.ne[0], l.wgate.ne[1], res, l.wgate.off, b_x, 0, b_gate, 0);
                    mv(e, l.rel.type, l.rel.ne[0], l.rel.ne[1], res, l.rel.off, b_x, 0, b_r, 0);
                    mv(e, l.wk.type, l.wk.ne[0], l.wk.ne[1], res, l.wk.off, b_x, 0, b_kpre, 0);
                    mv(e, l.wv.type, l.wv.ne[0], l.wv.ne[1], res, l.wv.off, b_x, 0, b_vpre, 0);
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                t_old = (c.GPUEndTime - c.GPUStartTime) / R;
                ref_q.assign((const float *) b_q.contents, (const float *) b_q.contents + N_Q);
                ref_g.assign((const float *) b_gate.contents, (const float *) b_gate.contents + N_Q);
                ref_r.assign((const float *) b_r.contents, (const float *) b_r.contents + N_REL * N_HEAD);
                ref_k.assign((const float *) b_kpre.contents, (const float *) b_kpre.contents + KV_W);
                ref_v.assign((const float *) b_vpre.contents, (const float *) b_vpre.contents + KV_W);
            }
            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                struct { int32_t ne00, n0, n1, n2, n3, n4; uint64_t nb01, off0, off1, off2, off3, off4; } qa = {
                    (int32_t) l.wq.ne[0], (int32_t) l.wq.ne[1], (int32_t) l.wgate.ne[1], (int32_t) l.rel.ne[1],
                    (int32_t) l.wk.ne[1], (int32_t) l.wv.ne[1],
                    ggml_row_size(l.wq.type, l.wq.ne[0]), l.wq.off, l.wgate.off, l.rel.off, l.wk.off, l.wv.off
                };
                const int tot = qa.n0 + qa.n1 + qa.n2 + qa.n3 + qa.n4;
                const bool is_q4 = (l.wq.type == GGML_TYPE_Q4_0);
                const int rptg = is_q4 ? 8 : 4;
                for (int r = 0; r < R; ++r) {
                    [e setComputePipelineState:pipe(is_q4 ? "ink_mv_q4_0_qgr" : "ink_mv_q4_K_qgr")];
                    [e setBytes:&qa length:sizeof(qa) atIndex:0];
                    [e setBuffer:res offset:0 atIndex:1]; [e setBuffer:b_x offset:0 atIndex:2];
                    [e setBuffer:b_q offset:0 atIndex:3]; [e setBuffer:b_gate offset:0 atIndex:4];
                    [e setBuffer:b_r offset:0 atIndex:5]; [e setBuffer:b_kpre offset:0 atIndex:6]; [e setBuffer:b_vpre offset:0 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake((tot + rptg - 1) / rptg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                }
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                t_new = (c.GPUEndTime - c.GPUStartTime) / R;
            }
            auto rel_err = [](const std::vector<float> & ref, const float * got) {
                double num = 0, den = 0;
                for (size_t i = 0; i < ref.size(); ++i) { double d = got[i] - ref[i]; num += d * d; den += (double) ref[i] * ref[i]; }
                return sqrt(num / std::max(den, 1e-30));
            };
            double rel = std::max({rel_err(ref_q, (const float *) b_q.contents), rel_err(ref_g, (const float *) b_gate.contents),
                                   rel_err(ref_r, (const float *) b_r.contents), rel_err(ref_k, (const float *) b_kpre.contents),
                                   rel_err(ref_v, (const float *) b_vpre.contents)});
            bool bad = rel > 1e-4; fails += bad;
            fprintf(stderr, "fused qgr5 %-18s : old %6.1f us -> new %6.1f us (%.2fx) rel %.2e %s\n",
                    ggml_type_name(l.wq.type), t_old * 1e6, t_new * 1e6, t_old / t_new, rel, bad ? "FAIL" : "OK");
        }
        // 4. Q8_0 loop control (ctrl_down + ctrl_up_mix) microbench when INK_CTRL_Q8=1
        if (L[CORE_START].ctrl_down[0].type == GGML_TYPE_Q8_0) {
            const Layer & l = L[CORE_START];
            float * g = (float *) b_g.contents, * xb = (float *) b_cur.contents, * ms = (float *) b_msg.contents;
            for (int i = 0; i < 2 * N_EMBD; ++i) g[i] = sinf(i * 0.13f) * 0.5f;
            for (int i = 0; i < N_EMBD; ++i) { xb[i] = cosf(i * 0.11f) * 0.5f; ms[i] = sinf(i * 0.29f) * 0.5f; }
            std::vector<float> xb0(xb, xb + N_EMBD), ref_gd, got_gd, ref_x, got_x;
            const int R = 40;
            double t_d_old = 0, t_d_new = 0, t_u_old = 0, t_u_new = 0;
            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                for (int r = 0; r < R; ++r) mv(e, l.ctrl_down[0].type, l.ctrl_down[0].ne[0], l.ctrl_down[0].ne[1], res, l.ctrl_down[0].off, b_g, 0, b_gd, 0);
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                t_d_old = (c.GPUEndTime - c.GPUStartTime) / R;
                ref_gd.assign((const float *) b_gd.contents, (const float *) b_gd.contents + 64);
            }
            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                struct { int32_t ne00, ne01; uint64_t nb01; } a = {(int32_t) l.ctrl_down[0].ne[0], (int32_t) l.ctrl_down[0].ne[1], ggml_row_size(GGML_TYPE_Q8_0, l.ctrl_down[0].ne[0])};
                for (int r = 0; r < R; ++r) {
                    [e setComputePipelineState:pipe("ink_ctrl_down_q8_0")];
                    [e setBytes:&a length:sizeof(a) atIndex:0];
                    [e setBuffer:res offset:l.ctrl_down[0].off atIndex:1]; [e setBuffer:b_g offset:0 atIndex:2]; [e setBuffer:b_gd offset:0 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((l.ctrl_down[0].ne[1] + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                t_d_new = (c.GPUEndTime - c.GPUStartTime) / R;
                got_gd.assign((const float *) b_gd.contents, (const float *) b_gd.contents + 64);
            }
            double num = 0, den = 0;
            for (int i = 0; i < 64; ++i) { double d = got_gd[i] - ref_gd[i]; num += d * d; den += (double) ref_gd[i] * ref_gd[i]; }
            double rel_d = sqrt(num / std::max(den, 1e-30));
            bool bad_d = rel_d > 1e-4; fails += bad_d;
            fprintf(stderr, "ctrl_down q8_0                : old %6.1f us -> new %6.1f us (%.2fx) rel %.2e %s\n",
                    t_d_old * 1e6, t_d_new * 1e6, t_d_old / t_d_new, rel_d, bad_d ? "FAIL" : "OK");
            if (l.ctrl_gain[0].type == GGML_TYPE_Q8_0) {
                memcpy(b_cur.contents, xb0.data(), N_EMBD * 4);
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    mv(e, l.ctrl_gain[0].type, l.ctrl_gain[0].ne[0], l.ctrl_gain[0].ne[1], res, l.ctrl_gain[0].off, b_gd, 0, b_gain, 0);
                    mv(e, l.ctrl_forget[0].type, l.ctrl_forget[0].ne[0], l.ctrl_forget[0].ne[1], res, l.ctrl_forget[0].off, b_gd, 0, b_forget, 0);
                    EW a = {N_EMBD, 0, 0, 0, 0};
                    [e setComputePipelineState:pipe("ink_control_mix")];
                    [e setBytes:&a length:sizeof(a) atIndex:0];
                    [e setBuffer:b_cur offset:0 atIndex:1]; [e setBuffer:b_msg offset:0 atIndex:2];
                    [e setBuffer:b_gain offset:0 atIndex:3]; [e setBuffer:b_forget offset:0 atIndex:4]; [e setBuffer:b_cur offset:0 atIndex:5];
                    [e dispatchThreads:MTLSizeMake(a.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_u_old = c.GPUEndTime - c.GPUStartTime;
                    ref_x.assign((const float *) b_cur.contents, (const float *) b_cur.contents + N_EMBD);
                }
                memcpy(b_cur.contents, xb0.data(), N_EMBD * 4);
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    struct { int32_t ne01, T; uint64_t nb01; } a = {(int32_t) l.ctrl_gain[0].ne[1], 1, ggml_row_size(GGML_TYPE_Q8_0, l.ctrl_gain[0].ne[0])};
                    [e setComputePipelineState:pipe("ink_ctrl_up_mix_q8_0")];
                    [e setBytes:&a length:sizeof(a) atIndex:0];
                    [e setBuffer:res offset:l.ctrl_gain[0].off atIndex:1]; [e setBuffer:res offset:l.ctrl_forget[0].off atIndex:2];
                    [e setBuffer:b_gd offset:0 atIndex:3]; [e setBuffer:b_msg offset:0 atIndex:4]; [e setBuffer:b_cur offset:0 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake((l.ctrl_gain[0].ne[1] + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_u_new = c.GPUEndTime - c.GPUStartTime;
                    got_x.assign((const float *) b_cur.contents, (const float *) b_cur.contents + N_EMBD);
                }
                num = 0; den = 0;
                for (int i = 0; i < N_EMBD; ++i) { double d = got_x[i] - ref_x[i]; num += d * d; den += (double) ref_x[i] * ref_x[i]; }
                double rel_u = sqrt(num / std::max(den, 1e-30));
                bool bad_u = rel_u > 1e-4; fails += bad_u;
                fprintf(stderr, "ctrl_up+mix q8_0              : old %6.1f us -> new %6.1f us (%.2fx) rel %.2e %s\n",
                        t_u_old * 1e6, t_u_new * 1e6, t_u_old / t_u_new, rel_u, bad_u ? "FAIL" : "OK");
            }
        }
        // 5. Batched mat-vec kernels (Q4_0 T=2/6, Q4_K T=2/4, Q8_0 T=2/4, F16 T=2/4) vs T*mv
        if (!is_pack) {
            auto check_batch = [&](const char * lbl, const Wt & w, int T) {
                float * x = (float *) b_xg.contents;
                for (int i = 0; i < T * (int) w.ne[0]; ++i) x[i] = sinf(i * 0.19f + T) * 0.5f;
                const int R = 20;
                double t_old = 0, t_new = 0;
                std::vector<float> ref_v, got_v;
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < R; ++r)
                        for (int t = 0; t < T; ++t)
                            mv(e, w.type, w.ne[0], w.ne[1], res, w.off, b_xg, (size_t) t * w.ne[0] * 4, b_y, (size_t) t * w.ne[1] * 4);
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_old = (c.GPUEndTime - c.GPUStartTime) / R;
                    ref_v.assign((const float *) b_y.contents, (const float *) b_y.contents + T * w.ne[1]);
                }
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < R; ++r)
                        mv_batch_ggml(e, w.type, w.ne[0], w.ne[1], res, w.off, b_xg, 0, T, b_gu, 0);
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_new = (c.GPUEndTime - c.GPUStartTime) / R;
                    got_v.assign((const float *) b_gu.contents, (const float *) b_gu.contents + T * w.ne[1]);
                }
                double num = 0, den = 0;
                for (size_t i = 0; i < ref_v.size(); ++i) { double d = got_v[i] - ref_v[i]; num += d * d; den += (double) ref_v[i] * ref_v[i]; }
                double rel = sqrt(num / std::max(den, 1e-30));
                bool bad = rel > 1e-4; fails += bad;
                fprintf(stderr, "batch mv %-16s T=%d: old %6.1f us -> new %6.1f us (%.2fx) rel %.2e %s\n",
                        lbl, T, t_old * 1e6, t_new * 1e6, t_old / t_new, rel, bad ? "FAIL" : "OK");
            };
            if (L[0].wq.type == GGML_TYPE_Q4_0) { check_batch("wq Q4_0", L[0].wq, 2); check_batch("wq Q4_0", L[0].wq, 6); }
            if (L[0].wq.type == GGML_TYPE_Q4_K) { check_batch("wq Q4_K", L[0].wq, 2); check_batch("wq Q4_K", L[0].wq, 4); }
            if (L[CORE_START].ctrl_down[0].type == GGML_TYPE_Q8_0) { check_batch("ctrl_down Q8_0", L[CORE_START].ctrl_down[0], 2); check_batch("ctrl_down Q8_0", L[CORE_START].ctrl_down[0], 4); }
            if (L[0].gate_inp.type == GGML_TYPE_F16) { check_batch("router F16", L[0].gate_inp, 2); check_batch("router F16", L[0].gate_inp, 4); }
        }
        // 6. Q3_K SDOT LM-head CPU+GPU split accuracy + speed (T=1 and batched T=4 with inline softcap)
        if (!is_pack && output.type == GGML_TYPE_Q3_K) {
            ensure_cpu_pool();
            float * x = (float *) b_x.contents;
            for (int i = 0; i < N_EMBD; ++i) x[i] = sinf(i * 0.23f) * 0.5f;
            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                mv(e, output.type, output.ne[0], n_vocab, res, output.off, b_x, 0, b_logits, 0);
                ew(e, "ink_softcap", {n_vocab, softcap, 0, 0, 0}, {b_logits});
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
            }
            const int check_n = 4096;
            std::vector<float> ref_lg((const float *) b_logits.contents, (const float *) b_logits.contents + check_n);
            std::vector<float> got_lg(check_n, 0.0f);
            cpu_pool.begin_active();
            cpu_pool.run_q3k_lm_slice((const uint8_t *) res.contents + output.off, ggml_row_size(output.type, N_EMBD),
                                      N_EMBD, 0, check_n, x, softcap, got_lg.data(), true);
            cpu_pool.end_active();
            double num = 0, den = 0;
            for (int i = 0; i < check_n; ++i) { double d = got_lg[i] - ref_lg[i]; num += d * d; den += (double) ref_lg[i] * ref_lg[i]; }
            const double rel = sqrt(num / std::max(den, 1e-30));
            const bool bad = rel > 8e-3;
            fails += bad;

            const int RL = 8;
            double t_lm[5] = {};
            const int pcts[5] = {0, 25, 35, 45, 55};
            for (int pi = 0; pi < 5; ++pi) {
                const int n_cpu = (n_vocab * pcts[pi] / 100) & ~31;
                const int n_gpu = (n_vocab - n_cpu) & ~31;
                const double t0 = now_s();
                cpu_pool.begin_active();
                for (int r = 0; r < RL; ++r) {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    mv(e, output.type, output.ne[0], n_gpu, res, output.off, b_x, 0, b_logits, 0);
                    ew(e, "ink_softcap", {n_gpu, softcap, 0, 0, 0}, {b_logits});
                    [e endEncoding];
                    [c commit];
                    if (n_cpu > 0) {
                        cpu_pool.run_q3k_lm_slice((const uint8_t *) res.contents + output.off, ggml_row_size(output.type, N_EMBD),
                                                  N_EMBD, n_gpu, n_vocab, x, softcap, (float *) b_logits.contents, true);
                    }
                    [c waitUntilCompleted];
                }
                cpu_pool.end_active();
                t_lm[pi] = (now_s() - t0) / RL;
            }
            fprintf(stderr, "cpu_hybrid Q3_K SDOT lm_head: rel %.2e %s | GPU100 %5.2f ms | C25 %5.2f (%.2fx) | C35 %5.2f (%.2fx) | C45 %5.2f (%.2fx) | C55 %5.2f (%.2fx)\n",
                    rel, bad ? "FAIL" : "OK",
                    t_lm[0] * 1e3, t_lm[1] * 1e3, t_lm[0] / t_lm[1],
                    t_lm[2] * 1e3, t_lm[0] / t_lm[2], t_lm[3] * 1e3, t_lm[0] / t_lm[3],
                    t_lm[4] * 1e3, t_lm[0] / t_lm[4]);

            // Batched T=4 Q3_K SDOT LM-head split accuracy + speed (unified inline softcap + dst_stride = n_vocab_pad)
            for (int t = 1; t < 4; ++t) for (int i = 0; i < N_EMBD; ++i) x[t * N_EMBD + i] = sinf(i * 0.23f + t) * 0.5f;
            std::vector<float> ref_l4;
            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                mv_batch_ggml(e, output.type, output.ne[0], output.ne[1], res, output.off, b_x, 0, 4, b_logits, 0, softcap);
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                ref_l4.assign((const float *) b_logits.contents, (const float *) b_logits.contents + 4 * n_vocab_pad);
            }
            double t_lmb[3] = {}, rel_b4 = 0.0;
            const int bpcts[3] = {0, 35, 50};
            for (int pi = 0; pi < 3; ++pi) {
                const int n_cpu = (n_vocab * bpcts[pi] / 100) & ~31;
                const int n_gpu = (n_vocab - n_cpu) & ~31;
                const double t0 = now_s();
                cpu_pool.begin_active();
                for (int r = 0; r < RL; ++r) {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    mv_batch_ggml(e, output.type, output.ne[0], n_gpu, res, output.off, b_x, 0, 4, b_logits, 0, softcap, n_vocab_pad);
                    [e endEncoding];
                    [c commit];
                    if (n_cpu > 0) {
                        cpu_pool.run_q3k_lm_batch((const uint8_t *) res.contents + output.off, ggml_row_size(output.type, N_EMBD),
                                                  N_EMBD, 4, n_vocab_pad, n_gpu, n_vocab, x, softcap, (float *) b_logits.contents);
                    }
                    [c waitUntilCompleted];
                }
                cpu_pool.end_active();
                t_lmb[pi] = (now_s() - t0) / RL;
                if (pi == 2) {
                    const float * got4 = (const float *) b_logits.contents;
                    double n4 = 0, d4 = 0;
                    for (int t = 0; t < 4; ++t)
                        for (int i = 0; i < n_vocab; ++i) {
                            double diff = got4[t * n_vocab_pad + i] - ref_l4[t * n_vocab_pad + i];
                            n4 += diff * diff;
                            d4 += (double) ref_l4[t * n_vocab_pad + i] * ref_l4[t * n_vocab_pad + i];
                        }
                    rel_b4 = sqrt(n4 / std::max(d4, 1e-30));
                }
            }
            const bool bad_b4 = rel_b4 > 8e-3;
            fails += bad_b4;
            fprintf(stderr, "cpu_hybrid Q3_K T=4  lm_head: rel %.2e %s | GPU100 %5.2f ms | C35 %5.2f (%.2fx) | C50 %5.2f (%.2fx)\n",
                    rel_b4, bad_b4 ? "FAIL" : "OK",
                    t_lmb[0] * 1e3, t_lmb[1] * 1e3, t_lmb[0] / t_lmb[1], t_lmb[2] * 1e3, t_lmb[0] / t_lmb[2]);

            // SHRT 2-stage SVD shortlist LM-head: full 4-stage CPU-vs-GPU + End-to-End in-span KL/argmax verification + speed bench!
            if (shrt_ok) {
                const int R = shrt_rank;
                const uint16_t * vr_h = (const uint16_t *) b_shrt_vr.contents;
                const int8_t   * ur_q = (const int8_t   *) b_shrt_ur.contents;
                const uint16_t * us_h = (const uint16_t *) b_shrt_usc.contents;

                // Build realistic in-span test vectors x_span[t] = sum_r c[t,r] * V_R[r] (for which SHRT MUST match full Q3_K!)
                std::vector<float> x_span((size_t) 4 * N_EMBD, 0.0f);
                for (int t = 0; t < 4; ++t) {
                    for (int r = 0; r < R; ++r) {
                        const float c = sinf((r + 1) * 1.13f + t * 2.71f) * (12.0f / sqrtf((float) R));
                        for (int j = 0; j < N_EMBD; ++j) x_span[(size_t) t * N_EMBD + j] += c * fp16_u16_to_f32(vr_h[(size_t) r * N_EMBD + j]);
                    }
                }
                id<MTLBuffer> b_xs = buf((size_t) 4 * N_EMBD * 4);
                memcpy(b_xs.contents, x_span.data(), x_span.size() * 4);

                // Exact full Q3_K reference on x_span (T=4)
                std::vector<float> ref_span((size_t) 4 * n_vocab_pad, 0.0f);
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    mv_batch_ggml(e, output.type, output.ne[0], output.ne[1], lm_buf, lm_off, b_xs, 0, 4, b_logits, 0, softcap);
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    memcpy(ref_span.data(), b_logits.contents, ref_span.size() * 4);
                }

                for (int Tt : {1, 4}) {
                    const int RS = 12;
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    id<MTLComputeCommandEncoder> saved_enc = enc;
                    enc = e;
                    for (int r = 0; r < RS; ++r) {
                        dispatch_shrt_lm(e, b_xs, 0, Tt, b_logits);
                        bar();
                    }
                    enc = saved_enc;
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    const double t_shrt = (c.GPUEndTime - c.GPUStartTime) / RS;

                    // Verify Stage 0 (z), Stage 1 (non-shortlist logits), Stage 1.5 (top-K selection), Stage 2 (exact Q3_K), AND end-to-end argmax + KL!
                    const float   * got_z  = (const float   *) b_shrt_z.contents;
                    const float   * got_lg = (const float   *) b_logits.contents;
                    const int32_t * sids   = (const int32_t *) b_shrt_cands.contents;
                    double max_z_err = 0.0, max_s1_err = 0.0, max_s2_err = 0.0, kl_sum = 0.0;
                    int exact_am = 0, am_in_k = 0, sel_top1 = 0, sel_top128 = 0, uniq_ok = 0, bad_fp = 0;
                    std::vector<uint8_t> in_k(n_vocab, 0);
                    std::vector<float> raw_cpu(n_vocab);
                    std::vector<int> ord(n_vocab);
                    for (int t = 0; t < Tt; ++t) {
                        std::vector<float> z_cpu(R, 0.0f);
                        for (int r = 0; r < R; ++r) {
                            double s = 0.0;
                            for (int j = 0; j < N_EMBD; ++j) s += fp16_u16_to_f32(vr_h[(size_t) r * N_EMBD + j]) * x_span[(size_t) t * N_EMBD + j];
                            z_cpu[r] = (float) s;
                            max_z_err = std::max(max_z_err, (double) fabsf(got_z[t * R + r] - z_cpu[r]));
                        }
                        for (int v = 0; v < n_vocab; ++v) {
                            double s = 0.0;
                            const int8_t * urow = ur_q + (size_t) v * R;
                            for (int r = 0; r < R; ++r) s += (double) urow[r] * z_cpu[r];
                            raw_cpu[v] = (float)(s * fp16_u16_to_f32(us_h[v]));
                        }
                        int ucnt = 0;
                        for (int k = 0; k < shrt_k; ++k) {
                            int id = sids[t * shrt_k + k];
                            if (id >= 0 && id < n_vocab && !in_k[id]) { in_k[id] = 1; ucnt++; }
                        }
                        if (ucnt == shrt_k) uniq_ok++;
                        std::iota(ord.begin(), ord.end(), 0);
                        std::partial_sort(ord.begin(), ord.begin() + 128, ord.end(), [&](int i, int j) { return raw_cpu[i] > raw_cpu[j]; });
                        sel_top1 += in_k[ord[0]];
                        for (int m = 0; m < 128; ++m) sel_top128 += in_k[ord[m]];

                        const float * ref_row = ref_span.data() + (size_t) t * n_vocab_pad;
                        const float * got_row = got_lg + (size_t) t * n_vocab_pad;
                        int a = 0, b = 0;
                        for (int v = 0; v < n_vocab; ++v) {
                            if (!std::isfinite(got_row[v])) bad_fp++;
                            if (v > 0 && got_row[v] > got_row[a]) a = v;
                            if (v > 0 && ref_row[v] > ref_row[b]) b = v;
                            if (in_k[v]) {
                                max_s2_err = std::max(max_s2_err, (double) fabsf(got_row[v] - ref_row[v]));
                            } else {
                                float tr = raw_cpu[v] - (softcap > 0.0f ? shrt_tail_damp : 0.0f);
                                float ref_s1 = softcap > 0.0f ? softcap * tanhf(tr / softcap) : tr;
                                max_s1_err = std::max(max_s1_err, (double) fabsf(got_row[v] - ref_s1));
                            }
                        }
                        if (a == b) exact_am++;
                        if (in_k[b]) am_in_k++;
                        // KL over exact top-128
                        std::iota(ord.begin(), ord.end(), 0);
                        std::partial_sort(ord.begin(), ord.begin() + 128, ord.end(), [&](int i, int j) { return ref_row[i] > ref_row[j]; });
                        double zg = 0, ze = 0;
                        for (int m = 0; m < 128; ++m) {
                            zg += exp(ref_row[ord[m]] - ref_row[ord[0]]);
                            ze += exp(got_row[ord[m]] - got_row[ord[0]]);
                        }
                        double kl = 0;
                        for (int m = 0; m < 128; ++m) {
                            double pg = exp(ref_row[ord[m]] - ref_row[ord[0]]) / zg;
                            double pe = exp(got_row[ord[m]] - got_row[ord[0]]) / ze;
                            if (pg > 0) kl += pg * log(pg / std::max(pe, 1e-30));
                        }
                        kl_sum += kl;
                        for (int k = 0; k < shrt_k; ++k) { int id = sids[t * shrt_k + k]; if (id >= 0 && id < n_vocab) in_k[id] = 0; }
                    }
                    const double base_gpu = (Tt == 1) ? t_lm[0] : t_lmb[0];
                    const bool ok_s = (max_z_err < 1e-2 && max_s1_err < 1e-2 && max_s2_err < 1e-2 && bad_fp == 0 &&
                                       uniq_ok == Tt && sel_top1 == Tt && exact_am == Tt && (kl_sum / Tt) < 0.05);
                    if (!ok_s) fails++;
                    fprintf(stderr, "SHRT SVD Q3_K T=%d (R=%d, K=%d): %.2f ms (%.2fx vs %.2f ms) | z=%.1e s1=%.1e s2=%.1e | sel %d/%d(128:%d/%d) | in-span am=%d/%d(inK=%d/%d) KL=%.5f %s\n",
                            Tt, R, shrt_k, t_shrt * 1e3, base_gpu / t_shrt, base_gpu * 1e3,
                            max_z_err, max_s1_err, max_s2_err, sel_top1, Tt, sel_top128, Tt * 128,
                            exact_am, Tt, am_in_k, Tt, kl_sum / Tt, ok_s ? "OK" : "FAIL");
                }
            }
            // DSpark unit verification (when INK_DSPARK_MODEL is loaded):
            // (a) 4-P-core pre-split joint_proj vs direct single-threaded joint_proj
            // (b) Parallel n_tok<=8 encode_dspark_inject vs sequential reference (ds_kc, ds_vc, b_ds_f_rnn)
            if (ds_active && ds_joint_proj.ok()) {
                const int R = ds_markov_rank;
                const int n_out = 3 * R, n_joint = 2 * R + 2 * N_EMBD;
                const int nb_j = n_joint / 32, nb_dyn = (2 * R) / 32, nb_hid = N_EMBD / 32;
                const uint8_t * jp_base = (const uint8_t *) ds_res.contents + ds_joint_proj.off;
                const size_t jp_row_b = ggml_row_size(GGML_TYPE_Q8_0, n_joint);
                const float * jp_b = ds_joint_proj_b.ok() ? (const float *)((const uint8_t *) ds_res.contents + ds_joint_proj_b.off) : nullptr;
                std::vector<float> t_frnn(N_EMBD), t_hid(4 * N_EMBD), t_dyn(2 * R);
                for (int i = 0; i < N_EMBD; ++i) t_frnn[i] = sinf(i * 0.13f);
                for (int i = 0; i < 4 * N_EMBD; ++i) t_hid[i] = cosf(i * 0.17f);
                for (int i = 0; i < 2 * R; ++i) t_dyn[i] = sinf(i * 0.29f);
                std::vector<int8_t> fq(N_EMBD), hq(4 * N_EMBD), dq(2 * R);
                std::vector<float>  fd(nb_hid), hd(4 * nb_hid), dd(nb_dyn);
                ds_quant_q8_blocks(t_frnn.data(), nb_hid, fq.data(), fd.data());
                for (int s = 0; s < 4; ++s) ds_quant_q8_blocks(t_hid.data() + (size_t) s * N_EMBD, nb_hid, hq.data() + (size_t) s * N_EMBD, hd.data() + (size_t) s * nb_hid);
                ds_quant_q8_blocks(t_dyn.data(), nb_dyn, dq.data(), dd.data());
                std::vector<float> joint_full(n_joint);
                memcpy(joint_full.data(), t_dyn.data(), (size_t) 2 * R * 4);
                memcpy(joint_full.data() + 2 * R, t_hid.data() + (size_t) 2 * N_EMBD, (size_t) N_EMBD * 4);
                memcpy(joint_full.data() + 2 * R + N_EMBD, t_frnn.data(), (size_t) N_EMBD * 4);
                std::vector<int8_t> jq(n_joint); std::vector<float> jd(nb_j);
                ds_quant_q8_blocks(joint_full.data(), nb_j, jq.data(), jd.data());
                double max_jp_err = 0.0;
                for (int o = 0; o < n_out; ++o) {
                    const uint8_t * rp = jp_base + (size_t) o * jp_row_b;
                    float got = (jp_b ? jp_b[o] : 0.0f)
                              + ds_q8_dot_range(rp, 0, nb_dyn, dq.data(), dd.data())
                              + ds_q8_dot_range(rp, nb_dyn, nb_dyn + nb_hid, hq.data() + (size_t) 2 * N_EMBD, hd.data() + (size_t) 2 * nb_hid)
                              + ds_q8_dot_range(rp, nb_dyn + nb_hid, nb_dyn + 2 * nb_hid, fq.data(), fd.data());
                    float ref = (jp_b ? jp_b[o] : 0.0f) + ds_q8_dot_range(rp, 0, nb_j, jq.data(), jd.data());
                    max_jp_err = std::max(max_jp_err, (double) fabsf(got - ref));
                }

                // Compare parallel encode_dspark_inject (n_tok=3) vs sequential path
                float * taps = (float *) b_ds_taps.contents;
                for (int i = 0; i < 4 * 5 * N_EMBD; ++i) taps[i] = sinf(i * 0.07f) * 0.5f;
                begin();
                encode_dspark_inject(enc, 3, 0, 5);
                end_wait();
                std::vector<float> frnn_par((const float *) b_ds_f_rnn.contents, (const float *) b_ds_f_rnn.contents + N_EMBD);
                std::vector<uint16_t> kc_par[3], vc_par[3];
                for (int il = 0; il < ds_n_layers; ++il) {
                    kc_par[il].assign((const uint16_t *) ds_kc[il].contents, (const uint16_t *) ds_kc[il].contents + 3 * KV_W);
                    vc_par[il].assign((const uint16_t *) ds_vc[il].contents, (const uint16_t *) ds_vc[il].contents + 3 * KV_W);
                }
                // Run sequential path explicitly (pos0=8)
                begin();
                if (ds_markov_ctx_mix.ok()) {
                    struct { int32_t D, n_taps, T, tap_stride; float eps; } ma = {N_EMBD, 4, 3, 5, ds_eps};
                    [enc setComputePipelineState:pipe_lit("ink_dspark_ctx_mix")];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                    [enc setBuffer:b_ds_taps offset:0 atIndex:1];
                    [enc setBuffer:ds_res offset:ds_markov_ctx_mix.off atIndex:2];
                    [enc setBuffer:ds_res offset:ds_markov_ctx_norm.off atIndex:3];
                    [enc setBuffer:b_ds_ctx offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar();
                    copy(enc, b_ds_ctx, (size_t) 2 * N_EMBD * 4, b_ds_f_rnn, 0, N_EMBD);
                    bar();
                }
                for (int il = 0; il < ds_n_layers; ++il) {
                    const auto & l = ds_L[il];
                    struct { int32_t D, n_taps, T, tap_stride; float eps; } ma = {N_EMBD, 4, 3, 5, ds_eps};
                    [enc setComputePipelineState:pipe_lit("ink_dspark_ctx_mix")];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                    [enc setBuffer:b_ds_taps offset:0 atIndex:1];
                    [enc setBuffer:ds_res offset:l.ctx_mix.off atIndex:2];
                    [enc setBuffer:ds_res offset:l.ctx_norm.off atIndex:3];
                    [enc setBuffer:b_ds_ctx offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar();
                    ds_proj(enc, l.wk_ctx, b_ds_ctx, 3, b_ds_k);
                    ds_proj(enc, l.wv_ctx, b_ds_ctx, 3, b_ds_v);
                    bar();
                    ds_rmsnorm(enc, b_ds_k, 0, l.k_ctx_norm, b_ds_k, 0, HEAD_DIM, 3 * N_HEAD_KV, ds_eps);
                    bar();
                    struct { int32_t n_heads, head_dim, pos0, T; float freq_base; int32_t neox; } ra = {N_HEAD_KV, HEAD_DIM, 0, 3, ds_rope_base, ds_rope_neox};
                    [enc setComputePipelineState:pipe_lit("ink_dspark_rope")];
                    [enc setBytes:&ra length:sizeof(ra) atIndex:0];
                    [enc setBuffer:b_ds_k offset:0 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(N_HEAD_KV, 3, 1) threadsPerThreadgroup:MTLSizeMake(HEAD_DIM / 2, 1, 1)];
                    bar();
                    struct { int32_t width, cell0, ring, T; } ka = {KV_W, 0, 0, 3};
                    [enc setComputePipelineState:pipe_lit("ink_kv_store")];
                    [enc setBytes:&ka length:sizeof(ka) atIndex:0];
                    [enc setBuffer:b_ds_k offset:0 atIndex:1]; [enc setBuffer:b_ds_v offset:0 atIndex:2];
                    [enc setBuffer:ds_kc[il] offset:0 atIndex:3]; [enc setBuffer:ds_vc[il] offset:0 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(KV_W, 3, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar();
                }
                end_wait();
                double max_frnn_err = 0.0, max_kv_err = 0.0;
                const float * frnn_seq = (const float *) b_ds_f_rnn.contents;
                for (int i = 0; i < N_EMBD; ++i) max_frnn_err = std::max(max_frnn_err, (double) fabsf(frnn_par[i] - frnn_seq[i]));
                for (int il = 0; il < ds_n_layers; ++il) {
                    const uint16_t * ks = (const uint16_t *) ds_kc[il].contents;
                    const uint16_t * vs = (const uint16_t *) ds_vc[il].contents;
                    for (int i = 0; i < 3 * KV_W; ++i) {
                        max_kv_err = std::max(max_kv_err, (double) fabsf(fp16_u16_to_f32(kc_par[il][i]) - fp16_u16_to_f32(ks[i])));
                        max_kv_err = std::max(max_kv_err, (double) fabsf(fp16_u16_to_f32(vc_par[il][i]) - fp16_u16_to_f32(vs[i])));
                    }
                }
                const bool ok_ds = (max_jp_err < 1e-3 && max_frnn_err < 1e-4 && max_kv_err < 1e-3);
                if (!ok_ds) fails++;
                fprintf(stderr, "DSpark selftest: split_jp=%.2e | par_inject frnn=%.2e kv=%.2e %s\n",
                        max_jp_err, max_frnn_err, max_kv_err, ok_ds ? "OK" : "FAIL");
            }
        }
        fails += selftest_q2l_and_shrt();
        return fails;
    }

    // Comprehensive microbenchmark & accuracy verifier for Zero-LUT INK_Q2L64 / INK_Q2L128 (Prefill GEMM, Decode T=1,
    // Batched T=2..6, ARM NEON CPU+GPU MTLSharedEvent overlap) and 2-Stage SVD SHRT LM-Head!
    int selftest_q2l_and_shrt() {
        int fails = 0;
        fprintf(stderr, "\n=== INK_Q2L + SHRT Zero-LUT Microkernel Selftest ===\n");
        const int n_ex_test = 8;
        uint32_t rng = 0x13579BDFu;
        auto randf = [&]() -> float { rng = rng * 1664525u + 1013904223u; return ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f; };

        std::vector<float> x_ref(8 * N_EMBD);
        for (size_t i = 0; i < x_ref.size(); ++i) x_ref[i] = randf() * 0.7f;

        for (inkpack::MoeDtype dt : {inkpack::DTYPE_Q2L64, inkpack::DTYPE_Q2L128}) {
            const bool is_128 = (dt == inkpack::DTYPE_Q2L128);
            const char * dname = is_128 ? "q2l128" : "q2l64 ";
            const size_t gu_nb = inkpack::moe_row_bytes(dt, N_EMBD);
            const size_t dn_nb = inkpack::moe_row_bytes(dt, N_FF);
            const size_t gu_st = inkpack::align_up(gu_nb * (size_t)(2 * N_FF), 256);
            const size_t dn_st = inkpack::align_up(dn_nb * (size_t) N_EMBD, 256);

            id<MTLBuffer> gu_b = buf(gu_st * n_ex_test);
            id<MTLBuffer> dn_b = buf(dn_st * n_ex_test);
            // Populate 8 experts (if is_pack && matching dtype, use real layer 5 weights; else fast synthetic Q2L!)
            bool used_real = false;
            if (is_pack && n_ff == N_FF && L[5].gu_q2l_dtype == dt && L[5].dn_q2l_dtype == dt && L[5].n_experts >= n_ex_test) {
                memcpy(gu_b.contents, (const uint8_t *) moe_bank.contents + L[5].gu_pack_off, gu_st * n_ex_test);
                memcpy(dn_b.contents, (const uint8_t *) moe_bank.contents + L[5].dn_pack_off, dn_st * n_ex_test);
                used_real = true;
            } else {
                // Fast deterministic Q2L fill (valid FP16 d, m + pseudo-random 2-bit quants)
                for (int e = 0; e < n_ex_test; ++e) {
                    uint8_t * gp = (uint8_t *) gu_b.contents + e * gu_st;
                    uint8_t * dp = (uint8_t *) dn_b.contents + e * dn_st;
                    auto fill_mat = [&](uint8_t * base, int nrows, int ncols, size_t nb) {
                        const int nblk = is_128 ? (ncols / 128) : (ncols / 64);
                        for (int r = 0; r < nrows; ++r) {
                            uint8_t * row = base + r * nb;
                            for (int b = 0; b < nblk; ++b) {
                                const float d = 0.03f + 0.02f * fabsf(randf());
                                const float m = -1.5f * d + 0.005f * randf();
                                const uint16_t dh = inkpack::f32_to_fp16_bits(d);
                                const uint16_t mh = inkpack::f32_to_fp16_bits(m);
                                if (is_128) {
                                    auto * blk = (inkpack::blk_q2l128 *) row + b;
                                    blk->d = dh; blk->m = mh;
                                    for (int j = 0; j < 32; ++j) { rng = rng * 1664525u + 1013904223u; blk->qs[j] = (uint8_t)(rng >> 24); }
                                } else {
                                    auto * blk = (inkpack::blk_q2l64 *) row + b;
                                    blk->d = dh; blk->m = mh;
                                    for (int j = 0; j < 16; ++j) { rng = rng * 1664525u + 1013904223u; blk->qs[j] = (uint8_t)(rng >> 24); }
                                }
                            }
                        }
                    };
                    fill_mat(gp, 2 * N_FF, N_EMBD, gu_nb);
                    fill_mat(dp, N_EMBD, N_FF, dn_nb);
                }
            }
            (void) used_real;

            // Exact FP32 CPU reference for expert 0 on token 0
            std::vector<float> ref_h0(N_FF), ref_y0(N_EMBD);
            {
                std::vector<float> dq(N_EMBD);
                const uint8_t * gp = (const uint8_t *) gu_b.contents;
                for (int r = 0; r < N_FF; ++r) {
                    double g = 0, u = 0;
                    if (is_128) inkpack::dequantize_q2l128_row((const inkpack::blk_q2l128 *)(gp + (size_t)(2*r)*gu_nb), N_EMBD, dq.data());
                    else        inkpack::dequantize_q2l64_row ((const inkpack::blk_q2l64  *)(gp + (size_t)(2*r)*gu_nb), N_EMBD, dq.data());
                    for (int k = 0; k < N_EMBD; ++k) g += (double) dq[k] * x_ref[k];
                    if (is_128) inkpack::dequantize_q2l128_row((const inkpack::blk_q2l128 *)(gp + (size_t)(2*r+1)*gu_nb), N_EMBD, dq.data());
                    else        inkpack::dequantize_q2l64_row ((const inkpack::blk_q2l64  *)(gp + (size_t)(2*r+1)*gu_nb), N_EMBD, dq.data());
                    for (int k = 0; k < N_EMBD; ++k) u += (double) dq[k] * x_ref[k];
                    ref_h0[r] = ink_cpu::situ_scalar((float) g, (float) u, situ_beta, situ_lambda);
                }
                const uint8_t * dp = (const uint8_t *) dn_b.contents;
                for (int r = 0; r < N_EMBD; ++r) {
                    if (is_128) inkpack::dequantize_q2l128_row((const inkpack::blk_q2l128 *)(dp + (size_t) r * dn_nb), N_FF, dq.data());
                    else        inkpack::dequantize_q2l64_row ((const inkpack::blk_q2l64  *)(dp + (size_t) r * dn_nb), N_FF, dq.data());
                    double s = 0;
                    for (int k = 0; k < N_FF; ++k) s += (double) dq[k] * ref_h0[k];
                    ref_y0[r] = (float) s;
                }
            }

            // 1. Decode T=1 (8 experts): gu_situ + dn (parallel vs fused dn_reduce)
            memcpy(b_x.contents, x_ref.data(), N_EMBD * 4);
            int32_t * ids = (int32_t *) b_ids.contents;
            float   * wt  = (float *)   b_wt.contents;
            int32_t * rws = (int32_t *) b_rows.contents;
            for (int k = 0; k < N_USED; ++k) { ids[k] = k; wt[k] = 0.125f; rws[k] = k; }

            const int R = 25;
            double t_gu = 0, t_dn_par = 0, t_dn_fus = 0;
            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; } ag = {N_EMBD, N_FF, gu_nb, gu_st, situ_beta, situ_lambda};
                for (int r = 0; r < R; ++r) {
                    [e setComputePipelineState:pipe_lit(is_128 ? "ink_moe_gu_situ_q2l128" : "ink_moe_gu_situ_q2l64")];
                    [e setBytes:&ag length:sizeof(ag) atIndex:0];
                    [e setBuffer:gu_b offset:0 atIndex:1]; [e setBuffer:b_x offset:0 atIndex:2];
                    [e setBuffer:b_ids offset:0 atIndex:3]; [e setBuffer:b_h_d offset:0 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((N_FF + 31) / 32, 1, N_USED) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                t_gu = (c.GPUEndTime - c.GPUStartTime) / R;
            }
            const float * got_h0 = (const float *) b_h_d.contents;
            double nh = 0, dh = 0;
            for (int i = 0; i < N_FF; ++i) { double d = got_h0[i] - ref_h0[i]; nh += d * d; dh += (double) ref_h0[i] * ref_h0[i]; }
            const double rel_h = sqrt(nh / std::max(dh, 1e-30));

            std::vector<float> ref_moe_par;
            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                struct { int32_t ne00, ne01; uint64_t nb01, stride; } ad = {N_FF, N_EMBD, dn_nb, dn_st};
                struct { int32_t n, k, T; } ar = {N_EMBD, N_USED, 1};
                for (int r = 0; r < R; ++r) {
                    [e setComputePipelineState:pipe_lit(is_128 ? "ink_moe_dn_q2l128" : "ink_moe_dn_q2l64")];
                    [e setBytes:&ad length:sizeof(ad) atIndex:0];
                    [e setBuffer:dn_b offset:0 atIndex:1]; [e setBuffer:b_h_d offset:0 atIndex:2];
                    [e setBuffer:b_ids offset:0 atIndex:3]; [e setBuffer:b_y_d offset:0 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 63) / 64, 1, N_USED) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [e setComputePipelineState:pipe_lit("ink_moe_reduce")];
                    [e setBytes:&ar length:sizeof(ar) atIndex:0];
                    [e setBuffer:b_y_d offset:0 atIndex:1]; [e setBuffer:b_wt offset:0 atIndex:2];
                    [e setBuffer:b_rows offset:0 atIndex:3]; [e setBuffer:b_moe offset:0 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(N_EMBD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                t_dn_par = (c.GPUEndTime - c.GPUStartTime) / R;
                ref_moe_par.assign((const float *) b_moe.contents, (const float *) b_moe.contents + N_EMBD);
            }
            const float * got_y0 = (const float *) b_y_d.contents;
            double ny = 0, dy = 0;
            for (int i = 0; i < N_EMBD; ++i) { double d = got_y0[i] - ref_y0[i]; ny += d * d; dy += (double) ref_y0[i] * ref_y0[i]; }
            const double rel_y = sqrt(ny / std::max(dy, 1e-30));

            {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                struct { int32_t ne00, ne01; uint64_t nb01, stride; int32_t n_active; } ad = {N_FF, N_EMBD, dn_nb, dn_st, N_USED};
                for (int r = 0; r < R; ++r) {
                    [e setComputePipelineState:pipe_lit(is_128 ? "ink_moe_dn_reduce_q2l128" : "ink_moe_dn_reduce_q2l64")];
                    [e setBytes:&ad length:sizeof(ad) atIndex:0];
                    [e setBuffer:dn_b offset:0 atIndex:1]; [e setBuffer:b_h_d offset:0 atIndex:2];
                    [e setBuffer:b_ids offset:0 atIndex:3]; [e setBuffer:b_wt offset:0 atIndex:4];
                    [e setBuffer:b_moe offset:0 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                }
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                t_dn_fus = (c.GPUEndTime - c.GPUStartTime) / R;
            }
            const float * got_fus = (const float *) b_moe.contents;
            double nf = 0, df = 0;
            for (int i = 0; i < N_EMBD; ++i) { double d = got_fus[i] - ref_moe_par[i]; nf += d * d; df += (double) ref_moe_par[i] * ref_moe_par[i]; }
            const double rel_f = sqrt(nf / std::max(df, 1e-30));
            const bool bad1 = (rel_h > 3e-3 || rel_y > 3e-3 || rel_f > 2e-4);
            fails += bad1;
            const double bw_gb = (double)(N_USED * (gu_nb * 2 * N_FF + dn_nb * N_EMBD)) / ((t_gu + std::min(t_dn_par, t_dn_fus)) * 1e9);
            fprintf(stderr, "Q2L T=1 %-6s (8 exp): gu %5.1f us + dn_par %5.1f / dn_fus %5.1f us (%.1f GB/s) | rel h=%.2e y=%.2e fus=%.2e %s\n",
                    dname, t_gu * 1e6, t_dn_par * 1e6, t_dn_fus * 1e6, bw_gb, rel_h, rel_y, rel_f, bad1 ? "FAIL" : "OK");

            // 2. Grouped simdgroup_half8x8 Prefill GEMM correctness (ex=0, tok=0..33 -> tests full + tail tile!) & T=1280 throughput!
            {
                const int T_pf = 1280;
                const int n_pairs = T_pf * 6; // 7680 (tok, exp) pairs = 240 tiles across 8 experts (30 tiles/exp = 960 tok/exp)
                id<MTLBuffer> x_pf = buf((size_t) T_pf * N_EMBD * 4);
                id<MTLBuffer> s_pf = buf((size_t) n_pairs * 4);
                id<MTLBuffer> t_pf = buf((size_t) 512 * 16);
                id<MTLBuffer> h_pf = buf((size_t) n_pairs * N_FF * 4);
                id<MTLBuffer> y_pf = buf((size_t) n_pairs * N_EMBD * 4);
                memcpy(x_pf.contents, x_ref.data(), 8 * N_EMBD * 4);
                for (int t = 8; t < T_pf; ++t) memcpy((float *) x_pf.contents + (size_t) t * N_EMBD, x_ref.data() + (size_t)(t % 8) * N_EMBD, N_EMBD * 4);
                // First verify exact correctness on 33 rows of expert 0 (1 full 32-tok tile + 1 tail 1-tok tile)
                struct Tile { int32_t ex, r0, ne, pad; };
                int32_t * sp = (int32_t *) s_pf.contents;
                Tile * tp = (Tile *) t_pf.contents;
                for (int i = 0; i < 33; ++i) sp[i] = i % 8;
                tp[0] = {0, 0, 32, 0};
                tp[1] = {0, 32, 1, 0};
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; int32_t n_tiles; } ag =
                        {N_EMBD, N_FF, gu_nb, gu_st, situ_beta, situ_lambda, 2};
                    [e setComputePipelineState:pipe_lit(is_128 ? "ink_mm_q2l128_gu_situ" : "ink_mm_q2l64_gu_situ")];
                    [e setBytes:&ag length:sizeof(ag) atIndex:0];
                    [e setBuffer:gu_b offset:0 atIndex:1]; [e setBuffer:x_pf offset:0 atIndex:2];
                    [e setBuffer:s_pf offset:0 atIndex:3]; [e setBuffer:t_pf offset:0 atIndex:4]; [e setBuffer:h_pf offset:0 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(N_FF / 32, 2, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    struct { int32_t ne00, ne01; uint64_t nb01, stride; int32_t n_tiles; } ad =
                        {N_FF, N_EMBD, dn_nb, dn_st, 2};
                    [e setComputePipelineState:pipe_lit(is_128 ? "ink_mm_q2l128_dn" : "ink_mm_q2l64_dn")];
                    [e setBytes:&ad length:sizeof(ad) atIndex:0];
                    [e setBuffer:dn_b offset:0 atIndex:1]; [e setBuffer:h_pf offset:0 atIndex:2];
                    [e setBuffer:t_pf offset:0 atIndex:3]; [e setBuffer:y_pf offset:0 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(N_EMBD / 64, 2, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                }
                const float * mh0 = (const float *) h_pf.contents;
                const float * my0 = (const float *) y_pf.contents;
                const float * my32 = my0 + 32 * N_EMBD; // row 32 also has src=0 -> must equal ref_y0!
                double nhm = 0, nym0 = 0, nym32 = 0;
                for (int i = 0; i < N_FF; ++i) { double d = mh0[i] - ref_h0[i]; nhm += d * d; }
                for (int i = 0; i < N_EMBD; ++i) { double d0 = my0[i] - ref_y0[i], d32 = my32[i] - ref_y0[i]; nym0 += d0 * d0; nym32 += d32 * d32; }
                const double rel_mh = sqrt(nhm / std::max(dh, 1e-30));
                const double rel_my0 = sqrt(nym0 / std::max(dy, 1e-30));
                const double rel_my32 = sqrt(nym32 / std::max(dy, 1e-30));

                // Now benchmark full T=1280 layer (240 BN=32 tiles = 7680 pairs)
                const int n_tiles = n_pairs / 32;
                for (int i = 0; i < n_pairs; ++i) sp[i] = i % T_pf;
                for (int ti = 0; ti < n_tiles; ++ti) tp[ti] = {ti % n_ex_test, ti * 32, 32, 0};
                double t_pf_gu = 0, t_pf_dn = 0;
                const int RP = 4;
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; int32_t n_tiles; } ag =
                        {N_EMBD, N_FF, gu_nb, gu_st, situ_beta, situ_lambda, n_tiles};
                    for (int r = 0; r < RP; ++r) {
                        [e setComputePipelineState:pipe_lit(is_128 ? "ink_mm_q2l128_gu_situ" : "ink_mm_q2l64_gu_situ")];
                        [e setBytes:&ag length:sizeof(ag) atIndex:0];
                        [e setBuffer:gu_b offset:0 atIndex:1]; [e setBuffer:x_pf offset:0 atIndex:2];
                        [e setBuffer:s_pf offset:0 atIndex:3]; [e setBuffer:t_pf offset:0 atIndex:4]; [e setBuffer:h_pf offset:0 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(N_FF / 32, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_pf_gu = (c.GPUEndTime - c.GPUStartTime) / RP;
                }
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    struct { int32_t ne00, ne01; uint64_t nb01, stride; int32_t n_tiles; } ad =
                        {N_FF, N_EMBD, dn_nb, dn_st, n_tiles};
                    for (int r = 0; r < RP; ++r) {
                        [e setComputePipelineState:pipe_lit(is_128 ? "ink_mm_q2l128_dn" : "ink_mm_q2l64_dn")];
                        [e setBytes:&ad length:sizeof(ad) atIndex:0];
                        [e setBuffer:dn_b offset:0 atIndex:1]; [e setBuffer:h_pf offset:0 atIndex:2];
                        [e setBuffer:t_pf offset:0 atIndex:3]; [e setBuffer:y_pf offset:0 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(N_EMBD / 64, n_tiles, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_pf_dn = (c.GPUEndTime - c.GPUStartTime) / RP;
                }
                const bool bad_mm = (rel_mh > 5e-3 || rel_my0 > 5e-3 || rel_my32 > 5e-3);
                fails += bad_mm;
                const double tot_ms = (t_pf_gu + t_pf_dn) * 1e3;
                const double tflops = (double) n_pairs * (2.0 * N_EMBD * 2 * N_FF + 2.0 * N_FF * N_EMBD) / ((t_pf_gu + t_pf_dn) * 1e12);
                fprintf(stderr, "Q2L PF %-6s (1280x6): gu %5.2f + dn %5.2f = %5.2f ms/L (48L=%.2fs, %.2f TFLOPS) | rel h=%.2e y0=%.2e tail=%.2e %s\n",
                        dname, t_pf_gu * 1e3, t_pf_dn * 1e3, tot_ms, tot_ms * 48e-3, tflops, rel_mh, rel_my0, rel_my32, bad_mm ? "FAIL" : "OK");
            }

            // 3. Batched Verify (1-tok, 2-tok, 3-tok masks) correctness + T=4 shared-weight scaling
            {
                id<MTLBuffer> xb = buf(8 * N_EMBD * 4);
                memcpy(xb.contents, x_ref.data(), 8 * N_EMBD * 4);
                int32_t * ue = (int32_t *) b_u_slots.contents;
                uint32_t * um = (uint32_t *) b_u_mask.contents;
                int32_t * uc = (int32_t *) b_u_count.contents;
                uc[0] = 3;
                ue[0] = 0; um[0] = 1u; // 1-tok (tok 0)
                ue[1] = 0; um[1] = 3u; // 2-tok (tok 0, 1)
                ue[2] = 0; um[2] = 7u; // 3-tok (tok 0, 1, 2)
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    struct { int32_t ne00, n_ff, T; uint64_t nb01, stride; float beta, lambda; } ag = {N_EMBD, N_FF, 3, gu_nb, gu_st, situ_beta, situ_lambda};
                    [e setComputePipelineState:pipe_lit(is_128 ? "ink_moe_gu_situ_batch_q2l128" : "ink_moe_gu_situ_batch_q2l64")];
                    [e setBytes:&ag length:sizeof(ag) atIndex:0];
                    [e setBuffer:gu_b offset:0 atIndex:1]; [e setBuffer:xb offset:0 atIndex:2];
                    [e setBuffer:b_u_slots offset:0 atIndex:3]; [e setBuffer:b_u_mask offset:0 atIndex:4];
                    [e setBuffer:b_u_count offset:0 atIndex:5]; [e setBuffer:b_h_d offset:0 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake((N_FF + 31) / 32, 1, 3) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    struct { int32_t ne00, ne01, T; uint64_t nb01, stride; } ad = {N_FF, N_EMBD, 3, dn_nb, dn_st};
                    [e setComputePipelineState:pipe_lit(is_128 ? "ink_moe_dn_batch_q2l128" : "ink_moe_dn_batch_q2l64")];
                    [e setBytes:&ad length:sizeof(ad) atIndex:0];
                    [e setBuffer:dn_b offset:0 atIndex:1]; [e setBuffer:b_h_d offset:0 atIndex:2];
                    [e setBuffer:b_u_slots offset:0 atIndex:3]; [e setBuffer:b_u_mask offset:0 atIndex:4];
                    [e setBuffer:b_u_count offset:0 atIndex:5]; [e setBuffer:b_y_d offset:0 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 63) / 64, 1, 3) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                }
                const float * yb = (const float *) b_y_d.contents;
                double wrel = 0.0;
                for (int u = 0; u < 3; ++u) {
                    // token 0 of u=0,1,2 all run expert 0 on x_ref[0] -> must match ref_y0!
                    const float * row = yb + (size_t)(u * 3 + 0) * N_EMBD;
                    double nm = 0;
                    for (int i = 0; i < N_EMBD; ++i) { double d = row[i] - ref_y0[i]; nm += d * d; }
                    wrel = std::max(wrel, sqrt(nm / std::max(dy, 1e-30)));
                }
                // Time 8 unique experts at T=4 (mask=0xF = all 4 tokens share!) vs T=1 (mask=1)
                uc[0] = 8;
                double tb1 = 0, tb4 = 0;
                for (int mode = 0; mode < 2; ++mode) {
                    const int Tb = mode == 0 ? 1 : 4;
                    const uint32_t mk = mode == 0 ? 1u : 15u;
                    for (int u = 0; u < 8; ++u) { ue[u] = u; um[u] = mk; }
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    struct { int32_t ne00, n_ff, T; uint64_t nb01, stride; float beta, lambda; } ag = {N_EMBD, N_FF, Tb, gu_nb, gu_st, situ_beta, situ_lambda};
                    struct { int32_t ne00, ne01, T; uint64_t nb01, stride; } ad = {N_FF, N_EMBD, Tb, dn_nb, dn_st};
                    for (int r = 0; r < 15; ++r) {
                        [e setComputePipelineState:pipe_lit(is_128 ? "ink_moe_gu_situ_batch_q2l128" : "ink_moe_gu_situ_batch_q2l64")];
                        [e setBytes:&ag length:sizeof(ag) atIndex:0];
                        [e setBuffer:gu_b offset:0 atIndex:1]; [e setBuffer:xb offset:0 atIndex:2];
                        [e setBuffer:b_u_slots offset:0 atIndex:3]; [e setBuffer:b_u_mask offset:0 atIndex:4];
                        [e setBuffer:b_u_count offset:0 atIndex:5]; [e setBuffer:b_h_d offset:0 atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake((N_FF + 31) / 32, 1, 8) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e setComputePipelineState:pipe_lit(is_128 ? "ink_moe_dn_batch_q2l128" : "ink_moe_dn_batch_q2l64")];
                        [e setBytes:&ad length:sizeof(ad) atIndex:0];
                        [e setBuffer:dn_b offset:0 atIndex:1]; [e setBuffer:b_h_d offset:0 atIndex:2];
                        [e setBuffer:b_u_slots offset:0 atIndex:3]; [e setBuffer:b_u_mask offset:0 atIndex:4];
                        [e setBuffer:b_u_count offset:0 atIndex:5]; [e setBuffer:b_y_d offset:0 atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 63) / 64, 1, 8) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    if (mode == 0) tb1 = (c.GPUEndTime - c.GPUStartTime) / 15;
                    else           tb4 = (c.GPUEndTime - c.GPUStartTime) / 15;
                }
                const bool bad_b = wrel > 3e-3;
                fails += bad_b;
                fprintf(stderr, "Q2L BT %-6s (1/2/3m): rel %.2e %s | 8exp T=1 %5.1f us -> T=4(4x shared) %5.1f us (%.2fx cost)\n",
                        dname, wrel, bad_b ? "FAIL" : "OK", tb1 * 1e6, tb4 * 1e6, tb4 / tb1);
            }

            // 4. ARM NEON FP16 + SDOT + Single-CB MTLSharedEvent CPU+GPU Overlap
            {
                ensure_cpu_pool();
                std::vector<float> cy(N_EMBD);
                cpu_pool.begin_active();
                cpu_px.pack(x_ref.data(), N_EMBD);
                cpu_pool.run_expert_q2l(dt, (const uint8_t *) gu_b.contents, gu_nb, dt, (const uint8_t *) dn_b.contents, dn_nb,
                                        N_EMBD, N_FF, situ_beta, situ_lambda, cpu_px, cy.data(), false);
                double nfp = 0;
                for (int i = 0; i < N_EMBD; ++i) { double d = cy[i] - ref_y0[i]; nfp += d * d; }
                const double rel_fp = sqrt(nfp / std::max(dy, 1e-30));
                const double t0 = now_s();
                for (int r = 0; r < 20; ++r) {
                    cpu_px.pack(x_ref.data(), N_EMBD);
                    cpu_pool.run_expert_q2l(dt, (const uint8_t *) gu_b.contents + (r % 8) * gu_st, gu_nb,
                                            dt, (const uint8_t *) dn_b.contents + (r % 8) * dn_st, dn_nb,
                                            N_EMBD, N_FF, situ_beta, situ_lambda, cpu_px, cy.data(), false);
                }
                const double t_fp = (now_s() - t0) / 20;

                cpu_px.pack_q8(x_ref.data(), N_EMBD);
                cpu_pool.run_expert_q2l(dt, (const uint8_t *) gu_b.contents, gu_nb, dt, (const uint8_t *) dn_b.contents, dn_nb,
                                        N_EMBD, N_FF, situ_beta, situ_lambda, cpu_px, cy.data(), true);
                double nsd = 0;
                for (int i = 0; i < N_EMBD; ++i) { double d = cy[i] - ref_y0[i]; nsd += d * d; }
                const double rel_sd = sqrt(nsd / std::max(dy, 1e-30));
                const double t1 = now_s();
                for (int r = 0; r < 20; ++r) {
                    cpu_px.pack_q8(x_ref.data(), N_EMBD);
                    cpu_pool.run_expert_q2l(dt, (const uint8_t *) gu_b.contents + (r % 8) * gu_st, gu_nb,
                                            dt, (const uint8_t *) dn_b.contents + (r % 8) * dn_st, dn_nb,
                                            N_EMBD, N_FF, situ_beta, situ_lambda, cpu_px, cy.data(), true);
                }
                const double t_sd = (now_s() - t1) / 20;
                cpu_pool.end_active();

                // Overlap 8G / G7+C1 / G6+C2 / G5+C3 using FP16 NEON
                double t_ov[4] = {};
                for (int ce = 0; ce <= 3; ++ce) {
                    const int ge = N_USED - ce;
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    std::vector<uint64_t> seqs;
                    struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; } ag = {N_EMBD, N_FF, gu_nb, gu_st, situ_beta, situ_lambda};
                    struct { int32_t ne00, ne01; uint64_t nb01, stride; } ad = {N_FF, N_EMBD, dn_nb, dn_st};
                    struct { int32_t n, k, T; } ar = {N_EMBD, N_USED, 1};
                    for (int r = 0; r < 20; ++r) {
                        uint64_t sq = 0;
                        if (ce > 0) {
                            sq = ++ev_seq;
                            [e endEncoding]; [c encodeSignalEvent:ev_gpu value:sq];
                            e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                            seqs.push_back(sq);
                        }
                        [e setComputePipelineState:pipe_lit(is_128 ? "ink_moe_gu_situ_q2l128" : "ink_moe_gu_situ_q2l64")];
                        [e setBytes:&ag length:sizeof(ag) atIndex:0];
                        [e setBuffer:gu_b offset:0 atIndex:1]; [e setBuffer:b_x offset:0 atIndex:2];
                        [e setBuffer:b_ids offset:0 atIndex:3]; [e setBuffer:b_h_d offset:0 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((N_FF + 31) / 32, 1, ge) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [e setComputePipelineState:pipe_lit(is_128 ? "ink_moe_dn_q2l128" : "ink_moe_dn_q2l64")];
                        [e setBytes:&ad length:sizeof(ad) atIndex:0];
                        [e setBuffer:dn_b offset:0 atIndex:1]; [e setBuffer:b_h_d offset:0 atIndex:2];
                        [e setBuffer:b_ids offset:0 atIndex:3]; [e setBuffer:b_y_d offset:0 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((N_EMBD + 63) / 64, 1, ge) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        if (ce > 0) {
                            [e endEncoding]; [c encodeWaitForEvent:ev_cpu value:sq];
                            e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        } else {
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                        [e setComputePipelineState:pipe_lit("ink_moe_reduce")];
                        [e setBytes:&ar length:sizeof(ar) atIndex:0];
                        [e setBuffer:b_y_d offset:0 atIndex:1]; [e setBuffer:b_wt offset:0 atIndex:2];
                        [e setBuffer:b_rows offset:0 atIndex:3]; [e setBuffer:b_moe offset:0 atIndex:4];
                        [e dispatchThreads:MTLSizeMake(N_EMBD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    [e endEncoding];
                    if (ce > 0) cpu_pool.begin_active();
                    const double tw0 = now_s();
                    [c commit];
                    for (uint64_t sq : seqs) {
                        while (ev_gpu.signaledValue < sq) {
                            const MTLCommandBufferStatus s = c.status;
                            if (s == MTLCommandBufferStatusError || s == MTLCommandBufferStatusCompleted) break;
#if defined(__aarch64__)
                            __asm__ __volatile__("yield" ::: "memory");
#endif
                        }
                        std::atomic_thread_fence(std::memory_order_acquire);
                        cpu_px.pack((const float *) b_x.contents, N_EMBD);
                        for (int k = ge; k < N_USED; ++k) {
                            cpu_pool.run_expert_q2l(dt, (const uint8_t *) gu_b.contents + k * gu_st, gu_nb,
                                                    dt, (const uint8_t *) dn_b.contents + k * dn_st, dn_nb,
                                                    N_EMBD, N_FF, situ_beta, situ_lambda, cpu_px, (float *) b_y_d.contents + k * N_EMBD, false);
                        }
                        std::atomic_thread_fence(std::memory_order_release);
                        ev_cpu.signaledValue = sq;
                    }
                    if (ce > 0) cpu_pool.end_active();
                    [c waitUntilCompleted];
                    t_ov[ce] = (now_s() - tw0) / 20;
                }
                const bool bad_c = (rel_fp > 3e-3 || rel_sd > 2.5e-2);
                fails += bad_c;
                fprintf(stderr, "Q2L CPU %-6s: fp16 %.2e %5.1f us | sdot %.2e %5.1f us | 8G %5.1f | G7+C1 %5.1f (%.2fx) | G6+C2 %5.1f (%.2fx) | G5+C3 %5.1f (%.2fx) %s\n",
                        dname, rel_fp, t_fp * 1e6, rel_sd, t_sd * 1e6,
                        t_ov[0] * 1e6, t_ov[1] * 1e6, t_ov[0] / t_ov[1],
                        t_ov[2] * 1e6, t_ov[0] / t_ov[2], t_ov[3] * 1e6, t_ov[0] / t_ov[3], bad_c ? "FAIL" : "OK");
            }
        }

        // 5. SHRT 2-Stage SVD LM-Head microbench (T=1 & T=4)
        if (output.type == GGML_TYPE_Q3_K) {
            bool temp_shrt = false;
            if (!shrt_ok) {
                // Allocate synthetic R=64 SHRT buffers to verify & benchmark kernels even without INK_SHRT_PATH
                shrt_rank = 64; shrt_k = 2048;
                b_shrt_vr      = buf((size_t) shrt_rank * N_EMBD * 2);
                b_shrt_ur      = buf((size_t) n_vocab_pad * shrt_rank);
                b_shrt_usc     = buf((size_t) n_vocab_pad * 2);
                b_shrt_z       = buf(8 * 128 * 4);
                b_shrt_cand_sc = buf((size_t) 8 * 16384 * 4);
                b_shrt_cand_id = buf((size_t) 8 * 16384 * 4);
                b_shrt_cands   = buf((size_t) 8 * shrt_k * 4);
                uint16_t * vr = (uint16_t *) b_shrt_vr.contents;
                for (int i = 0; i < shrt_rank * N_EMBD; ++i) vr[i] = inkpack::f32_to_fp16_bits(randf() * 0.05f);
                int8_t * ur = (int8_t *) b_shrt_ur.contents;
                for (int i = 0; i < n_vocab_pad * shrt_rank; ++i) ur[i] = (int8_t)((i * 37) % 127 - 63);
                uint16_t * us = (uint16_t *) b_shrt_usc.contents;
                for (int i = 0; i < n_vocab_pad; ++i) us[i] = inkpack::f32_to_fp16_bits(0.01f);
                temp_shrt = true;
            }
            id<MTLBuffer> xb = buf(4 * N_EMBD * 4);
            memcpy(xb.contents, x_ref.data(), 4 * N_EMBD * 4);
            for (int T : {1, 4}) {
                // Exact full Q3_K reference
                std::vector<float> ref_l;
                double t_full = 0, t_shrt = 0;
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < 10; ++r) {
                        if (T == 1) {
                            struct { int32_t ne00, ne01; uint64_t nb01; float softcap; } a =
                                {(int32_t) output.ne[0], n_vocab, ggml_row_size(output.type, output.ne[0]), softcap};
                            [e setComputePipelineState:pipe_lit("ink_mv_q3_K_softcap")];
                            [e setBytes:&a length:sizeof(a) atIndex:0];
                            [e setBuffer:lm_buf offset:lm_off atIndex:1]; [e setBuffer:xb offset:0 atIndex:2]; [e setBuffer:b_logits offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake((n_vocab + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                        } else {
                            mv_batch_ggml(e, output.type, output.ne[0], output.ne[1], lm_buf, lm_off, xb, 0, T, b_logits, 0, softcap);
                        }
                    }
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_full = (c.GPUEndTime - c.GPUStartTime) / 10;
                    ref_l.assign((const float *) b_logits.contents, (const float *) b_logits.contents + T * n_vocab_pad);
                }
                {
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < 10; ++r) dispatch_shrt_lm(e, xb, 0, T, b_logits);
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_shrt = (c.GPUEndTime - c.GPUStartTime) / 10;
                }
                // Verify every selected candidate row matches exact Q3_K!
                const int32_t * cids = (const int32_t *) b_shrt_cands.contents;
                const float * got_l = (const float *) b_logits.contents;
                double nc = 0, dc = 0;
                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < shrt_k; ++k) {
                        const int vid = cids[t * shrt_k + k];
                        if (vid < 0 || vid >= n_vocab) continue;
                        double diff = got_l[t * n_vocab_pad + vid] - ref_l[t * n_vocab_pad + vid];
                        nc += diff * diff;
                        dc += (double) ref_l[t * n_vocab_pad + vid] * ref_l[t * n_vocab_pad + vid];
                    }
                }
                const double rel_c = sqrt(nc / std::max(dc, 1e-30));
                const bool bad_s = rel_c > 1e-3;
                fails += bad_s;
                fprintf(stderr, "SHRT LM R=%d K=%d T=%d: full Q3_K %5.2f ms -> SHRT %5.2f ms (%.2fx!) | indexed rel %.2e %s\n",
                        shrt_rank, shrt_k, T, t_full * 1e3, t_shrt * 1e3, t_full / t_shrt, rel_c, bad_s ? "FAIL" : "OK");
            }
            if (temp_shrt) { b_shrt_vr = nil; b_shrt_ur = nil; b_shrt_usc = nil; b_shrt_z = nil; b_shrt_cand_sc = nil; b_shrt_cand_id = nil; b_shrt_cands = nil; shrt_rank = 0; }
        }
        // 6. BN=64 Q4_K Prefill GEMM verification (opt-in via INK_MM_Q4K_BN64=1; default uses ggml's zero-spill BN=32!)
        if (use_mm_q4k_bn64 && !L.empty()) {
            const Wt & w = L[0].attn_qgr.ok() ? L[0].attn_qgr : L[0].wq;
            if (w.ok() && w.type == GGML_TYPE_Q4_K && (w.ne[0] % 256) == 0 && (w.ne[1] % 64) == 0) {
                const int Tq = 512;
                const int64_t ne00 = w.ne[0], ne01 = w.ne[1];
                id<MTLBuffer> xq = buf((size_t) Tq * ne00 * 4);
                id<MTLBuffer> y_ref = buf((size_t) Tq * ne01 * 4);
                id<MTLBuffer> y_got = buf((size_t) Tq * ne01 * 4);
                float * xp = (float *) xq.contents;
                for (int t = 0; t < Tq; ++t) memcpy(xp + (size_t) t * ne00, x_ref.data() + (size_t)(t % 8) * N_EMBD, (size_t) ne00 * 4);
                const bool saved = use_mm_q4k_bn64;
                double t_gg = 0, t_bn64 = 0;
                {
                    use_mm_q4k_bn64 = false;
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < 5; ++r) mm(e, w.type, ne00, ne01, res, w.off, xq, 0, Tq, y_ref, 0);
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_gg = (c.GPUEndTime - c.GPUStartTime) / 5;
                }
                {
                    use_mm_q4k_bn64 = true;
                    id<MTLCommandBuffer> c = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                    for (int r = 0; r < 5; ++r) mm(e, w.type, ne00, ne01, res, w.off, xq, 0, Tq, y_got, 0);
                    [e endEncoding]; [c commit]; [c waitUntilCompleted];
                    t_bn64 = (c.GPUEndTime - c.GPUStartTime) / 5;
                }
                use_mm_q4k_bn64 = saved;
                const float * ra = (const float *) y_ref.contents, * ga = (const float *) y_got.contents;
                double nq = 0, dq = 0;
                const size_t ntot = (size_t) Tq * ne01;
                for (size_t i = 0; i < ntot; ++i) { double d = ga[i] - ra[i]; nq += d * d; dq += (double) ra[i] * ra[i]; }
                const double rel_q4k = sqrt(nq / std::max(dq, 1e-30));
                const double gflop = 2.0 * (double) Tq * ne00 * ne01 / 1e12;
                const bool bad_q4k = rel_q4k > 2e-3;
                fails += bad_q4k;
                fprintf(stderr, "Q4_K MM BN=64 (%lldx%lld T=%d): ggml %.2f ms (%.2f TF) -> BN=64 %.2f ms (%.2f TF, %.2fx) | rel %.2e %s\n",
                        (long long) ne01, (long long) ne00, Tq,
                        t_gg * 1e3, gflop / t_gg, t_bn64 * 1e3, gflop / t_bn64, t_gg / t_bn64,
                        rel_q4k, bad_q4k ? "FAIL" : "OK");
            }
        }
        // 7. Native GGUF Grouped BN=32 Zero-Spill Prefill MoE GEMMs (Q2_0 dn, IQ2_XXS/IQ2_XS/IQ1_S gu_situ) vs ggml mm + ink_situ
        if (!is_pack && !groups.empty()) {
            struct Tile { int32_t ex, r0, ne, pad; };
            const int Tt = 161; // 5 full 32-tok tiles + 1 tail 1-tok tile (216 TGs -> realistic M1 occupancy + tail check!)
            const int n_tiles_t = (Tt + 31) / 32;
            id<MTLBuffer> xt = buf((size_t) Tt * N_EMBD * 4);
            id<MTLBuffer> st = buf((size_t) Tt * 4);
            id<MTLBuffer> tt = buf(16 * sizeof(Tile));
            id<MTLBuffer> h_ref = buf((size_t) Tt * N_FF * 4);
            id<MTLBuffer> h_got = buf((size_t) Tt * N_FF * 4);
            id<MTLBuffer> y_ref = buf((size_t) Tt * N_EMBD * 4);
            id<MTLBuffer> y_got = buf((size_t) Tt * N_EMBD * 4);
            id<MTLBuffer> gu_tmp = buf((size_t) Tt * 2 * N_FF * 4);
            id<MTLBuffer> sc_tmp = buf((size_t) Tt * 4);
            for (int i = 0; i < Tt; ++i) {
                memcpy((float *) xt.contents + (size_t) i * N_EMBD, x_ref.data() + (size_t)(i % 8) * N_EMBD, N_EMBD * 4);
                ((int32_t *) st.contents)[i] = i;
            }
            bool tested_q2 = false;
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                const Group & gr = groups[gi];
                int il = 0;
                while (il < N_PHYS && L[il].ex.group != (int) gi) ++il;
                if (il >= N_PHYS) continue;
                int ex0 = 0; int32_t sl0 = 0;
                fetch(il, &ex0, 1, &sl0);
                const float gsc = L[il].ex.gu_scale[ex0];
                for (int i = 0; i < Tt; ++i) ((float *) sc_tmp.contents)[i] = gsc;
                Tile * tp = (Tile *) tt.contents;
                for (int ti = 0; ti < n_tiles_t; ++ti) {
                    const int off = ti * 32;
                    tp[ti] = {sl0, off, std::min(32, Tt - off), ex0};
                }

                if (gr.gu_type == GGML_TYPE_IQ2_XXS || gr.gu_type == GGML_TYPE_IQ2_XS || gr.gu_type == GGML_TYPE_IQ1_S) {
                    const char * kn = gr.gu_type == GGML_TYPE_IQ2_XXS ? "ink_mm_iq2_xxs_gu_situ"
                                    : (gr.gu_type == GGML_TYPE_IQ2_XS ? "ink_mm_iq2_xs_gu_situ" : "ink_mm_iq1_s_gu_situ");
                    double t_gg = 0, t_gr = 0;
                    {
                        id<MTLCommandBuffer> c = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        for (int r = 0; r < 5; ++r) {
                            mm(e, gr.gu_type, N_EMBD, 2 * N_FF, gr.gu_bank, (size_t) sl0 * gr.gu_bytes, xt, 0, Tt, gu_tmp, 0);
                            struct { int32_t n_ff, n_rows; float beta, lambda; } as = {N_FF, Tt, situ_beta, situ_lambda};
                            [e setComputePipelineState:pipe_lit("ink_situ")];
                            [e setBytes:&as length:sizeof(as) atIndex:0];
                            [e setBuffer:gu_tmp offset:0 atIndex:1]; [e setBuffer:sc_tmp offset:0 atIndex:2]; [e setBuffer:h_ref offset:0 atIndex:3];
                            [e dispatchThreads:MTLSizeMake(N_FF, Tt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [e endEncoding]; [c commit]; [c waitUntilCompleted];
                        t_gg = (c.GPUEndTime - c.GPUStartTime) / 5;
                    }
                    {
                        id<MTLCommandBuffer> c = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        struct { int32_t ne00, n_ff; uint64_t nb01, stride; float beta, lambda; int32_t n_tiles; } ag = {
                            N_EMBD, N_FF, ggml_row_size(gr.gu_type, N_EMBD), gr.gu_bytes, situ_beta, situ_lambda, n_tiles_t
                        };
                        for (int r = 0; r < 5; ++r) {
                            [e setComputePipelineState:pipe_lit(kn)];
                            [e setBytes:&ag length:sizeof(ag) atIndex:0];
                            [e setBuffer:gr.gu_bank offset:0 atIndex:1]; [e setBuffer:xt offset:0 atIndex:2];
                            [e setBuffer:st offset:0 atIndex:3]; [e setBuffer:tt offset:0 atIndex:4];
                            [e setBuffer:b_gu_sc offset:(size_t) il * N_EXPERT * 4 atIndex:5]; [e setBuffer:h_got offset:0 atIndex:6];
                            [e dispatchThreadgroups:MTLSizeMake(N_FF / 32, n_tiles_t, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        }
                        [e endEncoding]; [c commit]; [c waitUntilCompleted];
                        t_gr = (c.GPUEndTime - c.GPUStartTime) / 5;
                    }
                    const float * ra = (const float *) h_ref.contents, * ga = (const float *) h_got.contents;
                    double n0 = 0, d0 = 0;
                    for (int i = 0; i < Tt * N_FF; ++i) { double dd = ga[i] - ra[i]; n0 += dd * dd; d0 += (double) ra[i] * ra[i]; }
                    const double rel = sqrt(n0 / std::max(d0, 1e-30));
                    const bool bad = rel > 2e-3;
                    fails += bad;
                    fprintf(stderr, "GGUF BN=32 %-8s gu_situ (T=%d): ggml %.2f ms -> grp %.2f ms (%.2fx) | rel %.2e %s\n",
                            ggml_type_name(gr.gu_type), Tt, t_gg * 1e3, t_gr * 1e3, t_gg / t_gr, rel, bad ? "FAIL" : "OK");
                }
                if (gr.dn_type == GGML_TYPE_Q2_0 && !tested_q2) {
                    tested_q2 = true;
                    // Reuse h_ref as realistic down input
                    double t_gg = 0, t_gr = 0;
                    {
                        id<MTLCommandBuffer> c = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        for (int r = 0; r < 5; ++r) mm(e, gr.dn_type, N_FF, N_EMBD, gr.dn_bank, (size_t) sl0 * gr.dn_bytes, h_ref, 0, Tt, y_ref, 0);
                        [e endEncoding]; [c commit]; [c waitUntilCompleted];
                        t_gg = (c.GPUEndTime - c.GPUStartTime) / 5;
                    }
                    {
                        id<MTLCommandBuffer> c = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        struct { int32_t ne00, ne01; uint64_t nb01, stride; int32_t n_tiles; } ad = {
                            N_FF, N_EMBD, ggml_row_size(gr.dn_type, N_FF), gr.dn_bytes, n_tiles_t
                        };
                        for (int r = 0; r < 5; ++r) {
                            [e setComputePipelineState:pipe_lit("ink_mm_q2_0_dn")];
                            [e setBytes:&ad length:sizeof(ad) atIndex:0];
                            [e setBuffer:gr.dn_bank offset:0 atIndex:1]; [e setBuffer:h_ref offset:0 atIndex:2];
                            [e setBuffer:tt offset:0 atIndex:3]; [e setBuffer:y_got offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(N_EMBD / 64, n_tiles_t, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        }
                        [e endEncoding]; [c commit]; [c waitUntilCompleted];
                        t_gr = (c.GPUEndTime - c.GPUStartTime) / 5;
                    }
                    const float * ra = (const float *) y_ref.contents, * ga = (const float *) y_got.contents;
                    double n0 = 0, d0 = 0;
                    for (int i = 0; i < Tt * N_EMBD; ++i) { double dd = ga[i] - ra[i]; n0 += dd * dd; d0 += (double) ra[i] * ra[i]; }
                    const double rel = sqrt(n0 / std::max(d0, 1e-30));
                    const bool bad = rel > 2e-3;
                    fails += bad;
                    fprintf(stderr, "GGUF BN=32 q2_0     dn      (T=%d): ggml %.2f ms -> grp %.2f ms (%.2fx) | rel %.2e %s\n",
                            Tt, t_gg * 1e3, t_gr * 1e3, t_gg / t_gr, rel, bad ? "FAIL" : "OK");
                }
            }
        }
        return fails;
    }

    // original mat-mat selftest
    int selftest_mm() {
        dispatch_bench();
        int fails = 0;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            Group & gr = groups[gi];
            int il = 0;
            while (L[il].ex.group != (int) gi) ++il;
            int ex0 = 0; int32_t slot;
            fetch(il, &ex0, 1, &slot);
            for (int pass = 0; pass < 2; ++pass) {
                const bool down = pass == 1;
                const ggml_type t = down ? gr.dn_type : gr.gu_type;
                const int ne00 = down ? N_FF : N_EMBD, ne01 = down ? N_EMBD : 2 * N_FF;
                const size_t woff = (size_t) slot * (down ? gr.dn_bytes : gr.gu_bytes);
                id<MTLBuffer> bank = down ? gr.dn_bank : gr.gu_bank;
                for (int T : {1, 2, 3, 5, 8, 17, 31, 32, 33, 40}) {
                    float * x = (float *) b_xg.contents;
                    for (int i = 0; i < T * ne00; ++i) x[i] = sinf(i * 0.37f + T) * 0.5f;
                    begin();
                    mm(enc, t, ne00, ne01, bank, woff, b_xg, 0, T, b_y, 0);
                    for (int r = 0; r < T; ++r) mv(enc, t, ne00, ne01, bank, woff, b_xg, (size_t) r * ne00 * 4, b_gu, (size_t) r * ne01 * 4);
                    end_wait();
                    const float * a = (const float *) b_y.contents, * bb = (const float *) b_gu.contents;
                    double worst = 0; int wr = -1;
                    for (int r = 0; r < T; ++r) {
                        double num = 0, den = 0;
                        for (int i = 0; i < ne01; ++i) { const double d = a[r * ne01 + i] - bb[r * ne01 + i]; num += d * d; den += (double) bb[r * ne01 + i] * bb[r * ne01 + i]; }
                        const double rel = sqrt(num / std::max(den, 1e-30));
                        if (rel > worst) { worst = rel; wr = r; }
                    }
                    const bool bad = worst > 5e-3;
                    fails += bad;
                    if (bad || opt.verbose) fprintf(stderr, "selftest %-8s %s T=%2d: worst row %2d rel %.2e %s\n", ggml_type_name(t),
                                                    down ? "down   " : "gate_up", T, wr, worst, bad ? "FAIL" : "");
                }
            }
        }
        return fails;
    }

    const float * eval_verify(const int32_t * tokens, int T) {
        if (T < 1 || T > 8) { fprintf(stderr, "ink: eval_verify T=%d out of range\n", T); abort(); }
        last_verify_pos0 = n_past;
        last_verify_T = T;
        verify_mode = true;
        const float * lg = ubatch(tokens, T, true, true);
        verify_mode = false;
        return lg;
    }
    void rollback(int n_keep) {
        if (n_keep < 1 || n_keep > last_verify_T) return;
        if (n_keep < last_verify_T) {
            n_past = last_verify_pos0 + n_keep;
            memcpy(hist.contents, (uint8_t *) b_hist_trace.contents + (size_t)(n_keep - 1) * hist.length, hist.length);
        }
    }
    void dspark_commit(int n_accepted) {
        if (!ds_active || n_accepted <= 0) return;
        if (ds_defer_inject && n_accepted <= 8) {
            // Defer into the next Metal CB (dspark_draft or ubatch) -> 0 extra CB submit/wait!
            ds_pend_n = n_accepted;
            ds_pend_pos0 = last_verify_pos0;
            ds_pend_stride = std::max(n_accepted, ds_last_T);
        } else {
            dspark_inject(n_accepted, last_verify_pos0);
        }
    }

    const float * eval(const int32_t * tokens, int n, bool want_logits) {
        if (prof) prof_t.clear();
        const float * lg = nullptr;
        for (int i = 0; i < n; i += UB) {
            const int T = std::min(UB, n - i);
            lg = ubatch(tokens + i, T, want_logits && i + T == n);
        }
        return lg;
    }

    bool cal_dump(const int32_t * tokens, int n, const std::string & out_cald_path) {
        reset();
        for (int il = 0; il < N_SLOT; ++il) cal_audit[il] = {};
        cal_emb.clear(); cal_pre.clear(); cal_p0.clear(); cal_p1.clear(); cal_fin.clear();
        cal_emb.reserve((size_t) n * N_EMBD);
        cal_pre.reserve((size_t) n * N_EMBD);
        cal_p0.reserve((size_t) n * N_EMBD);
        cal_p1.reserve((size_t) n * N_EMBD);
        cal_fin.reserve((size_t) n * N_EMBD);

        cal_mode = true;
        eval(tokens, n, false);
        cal_mode = false;

        // Print 48-visit sensitivity & router concentration table in execution order!
        static const int exec_order[N_SLOT] = {
             0, 1, 2, 3, 4, 5,
             6, 7, 8, 9,10,11,12,13,14,15,16,17,
            24,25,26,27,28,29,30,31,32,33,34,35,
            36,37,38,39,40,41,42,43,44,45,46,47,
            18,19,20,21,22,23
        };
        printf("\n=== 48-Visit Residual Delta & Router Concentration Audit (N=%d cal tokens) ===\n", n);
        printf("%-4s %-4s %-6s | %-8s %-8s %-7s | %-6s %-6s %-5s\n",
               "ord", "il", "stage", "attn_rel", "moe_rel", "cos_io", "top1%", "top4%", "k@85%");
        for (int ord = 0; ord < N_SLOT; ++ord) {
            const int il = exec_order[ord];
            const int ip = il < N_PHYS ? il : CORE_START + (il - N_PHYS) % (CORE_END - CORE_START);
            const char * stg = (ip < CORE_START) ? "PRE" : (ip >= CORE_END ? "CODA" : (il < N_PHYS ? "P0" : (il < N_PHYS + 12 ? "P1" : "P2")));
            const auto & a = cal_audit[il];
            const double dn = std::max<double>(1.0, (double) a.n);
            const double dr = std::max<double>(1.0, (double) a.n_route);
            printf("%3d  %2d   %-4s%02d | %8.4f %8.4f %7.4f | %5.1f%% %5.1f%% %5.2f\n",
                   ord, il, stg, ip,
                   a.sum_attn_rel / dn, a.sum_moe_rel / dn, a.sum_cos / dn,
                   100.0 * a.sum_top1 / dr, 100.0 * a.sum_top4 / dr, a.sum_k85 / dr);
        }

        if (!out_cald_path.empty()) {
            FILE * f = fopen(out_cald_path.c_str(), "wb");
            if (!f) { fprintf(stderr, "ink: cannot write %s\n", out_cald_path.c_str()); return false; }
            ink_spec::CaldHeader ch{};
            ch.magic    = ink_spec::TAG_CALD;
            ch.version  = 1;
            ch.n_tokens = (uint32_t) n;
            ch.n_embd   = N_EMBD;
            ch.n_vocab  = (uint32_t) n_vocab;
            ch.flags    = 0x1F;
            fwrite(&ch, sizeof(ch), 1, f);
            fwrite(tokens, sizeof(int32_t), (size_t) n, f);
            fwrite(cal_emb.data(), sizeof(uint16_t), cal_emb.size(), f);
            fwrite(cal_pre.data(), sizeof(uint16_t), cal_pre.size(), f);
            fwrite(cal_p0.data(),  sizeof(uint16_t), cal_p0.size(),  f);
            fwrite(cal_p1.data(),  sizeof(uint16_t), cal_p1.size(),  f);
            fwrite(cal_fin.data(), sizeof(uint16_t), cal_fin.size(), f);
            fclose(f);
            const double mib = (sizeof(ch) + n * 4.0 + 5.0 * n * N_EMBD * 2.0) / 1048576.0;
            printf("ink: wrote CALD %s (N=%d, %.2f MiB)\n", out_cald_path.c_str(), n, mib);
        }
        return true;
    }
};

Engine::Engine() : p(new Impl) {}
Engine::~Engine() {}
bool Engine::init(const Options & o, std::string & err) { return p->init(o, err); }
void Engine::reset() { p->reset(); }
void Engine::save_kv_state(KVState & out) const { p->save_kv_state(out); }
void Engine::restore_kv_state(const KVState & in) { p->restore_kv_state(in); }
const float * Engine::eval(const int32_t * t, int n, bool want_logits) { return p->eval(t, n, want_logits); }
const float * Engine::eval_verify(const int32_t * t, int T) { return p->eval_verify(t, T); }
void Engine::rollback(int n_keep) { p->rollback(n_keep); }
bool Engine::has_dspark() const { return p->ds_active; }
int  Engine::dspark_draft(int32_t anchor_tok, int K_draft, int32_t * out_tokens) { return p->dspark_draft(anchor_tok, K_draft, out_tokens); }
void Engine::dspark_commit(int n_accepted) { p->dspark_commit(n_accepted); }
int Engine::n_vocab() const { return p->n_vocab; }
int Engine::n_vocab_pad() const { return p->n_vocab_pad; }
int Engine::pos() const { return p->n_past; }
void Engine::set_dump(DumpFn fn) { p->dump = std::move(fn); }
void Engine::set_calib(CalibData * c) { p->calib = c; }
int Engine::selftest() { return p->selftest(); }
void Engine::report() { p->pregate_report(); }
int Engine::autotune(const std::string & out) { return p->autotune(out); }
bool Engine::cal_dump(const int32_t * t, int n, const std::string & out) { return p->cal_dump(t, n, out); }
const Stats & Engine::stats() const { return p->st; }

} // namespace ink
