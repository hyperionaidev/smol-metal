// Native Apple Silicon Metal DFlash2 Block-8 Speculative Drafter for Qwen4-35B-A3B.
// Reference: ggml-org/llama.cpp src/models/dflash.cpp, src/models/dflash2.cpp, common/speculative.cpp.
//   - 5 transformer layers (Q4_K/Q6_K, ~152 MiB wired RAM; selector tables stay paged on disk -> 0 MiB wired RAM!)
//   - Taps Qwen4 hc_stream_mean(res_hc) at target_layers [20, 24, 28, 32, 36] directly on GPU
//   - Dynamic grouped causal depthwise conv1d (kernel=2, group=16) pre & post attn/ffn
//   - FP16 sliding-window ring-buffer KV cache (swa=2048 -> only 10 MiB total!)
//   - Shares target tok_embd & Q3_K LM head directly; GPU 2-stage top-16 + <0.08 ms CPU selector lattice walk.
#pragma once

#include "core/metal_runtime.h"
#include "core/gguf_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace smol {

struct DFlash2Layer {
    TensorInfo attn_norm, attn_conv_base, attn_conv_proj;
    TensorInfo wq, wk, wv, wo, attn_q_norm, attn_k_norm;
    TensorInfo ffn_norm, ffn_conv_base, ffn_conv_proj;
    TensorInfo ffn_gate, ffn_up, ffn_down;
};

struct DFlash2Drafter {
    GGUFFile gguf;
    bool     active = false;
    bool     verbose = false;

    // Hyperparameters
    int   n_layer         = 5;
    int   n_embd          = 2048;
    int   n_ff            = 6144;
    int   n_head          = 16;
    int   n_head_kv       = 2;
    int   head_dim        = 128;
    int   rope_dim        = 128;
    float rope_base       = 10000000.0f;
    float rms_eps         = 1e-6f;
    int   block_size      = 8;
    int   conv_kernel     = 2;
    int   conv_group      = 16;
    int   selector_rank   = 256;
    int   selector_top_k  = 16;
    int   swa             = 2048;
    bool  causal_attn     = true;
    int32_t mask_token_id = 248077;
    std::vector<int> target_layers; // e.g. {20, 24, 28, 32, 36}
    int   layer_to_tap[64];

    // Weights
    TensorInfo fc, enc_output_norm, output_norm, selector_hidden;
    TensorInfo selector_prev, selector_next; // paged on disk via gguf.fd_cached (saves 68 MiB wired RAM!)
    std::vector<DFlash2Layer> L;
    id<MTLBuffer> res = nil;

    // FP16 sliding-window KV cache (5 layers x 2048 x 2 x 128 x 2 B = 10 MiB total!)
    std::vector<id<MTLBuffer>> kc, vc;

    // Target feature tap buffer [UB, n_taps, n_embd] FP32
    int UB = 512;
    id<MTLBuffer> b_taps  = nil;
    id<MTLBuffer> b_inp_g = nil; // [UB, n_embd]
    id<MTLBuffer> b_k_inj = nil; // [UB, n_kv * head_dim]
    id<MTLBuffer> b_v_inj = nil; // [UB, n_kv * head_dim]

    // Draft block scratch buffers (sized for MAX_B = 8)
    static constexpr int MAX_B = 8;
    static constexpr int TOP16_BLOCKS = 64;
    id<MTLBuffer> b_x       = nil; // [8, n_embd]
    id<MTLBuffer> b_h       = nil; // [8, n_embd]
    id<MTLBuffer> b_h2      = nil; // [8, n_embd]
    id<MTLBuffer> b_dyn     = nil; // [8, 512]
    id<MTLBuffer> b_q       = nil; // [8, n_head * head_dim]
    id<MTLBuffer> b_kb      = nil; // [8, n_kv * head_dim]
    id<MTLBuffer> b_vb      = nil; // [8, n_kv * head_dim]
    id<MTLBuffer> b_attn    = nil; // [8, n_head * head_dim]
    id<MTLBuffer> b_ff_g    = nil; // [8, n_ff]
    id<MTLBuffer> b_ff_u    = nil; // [8, n_ff]
    id<MTLBuffer> b_ff_m    = nil; // [8, n_ff]
    id<MTLBuffer> b_gate    = nil; // [8, selector_rank]
    id<MTLBuffer> b_p_id    = nil; // [8, TOP16_BLOCKS * 16]
    id<MTLBuffer> b_p_val   = nil; // [8, TOP16_BLOCKS * 16]
    id<MTLBuffer> b_top_id  = nil; // [8, 16]
    id<MTLBuffer> b_top_val = nil; // [8, 16]

    // Cached mask token embedding [n_embd] FP32
    std::vector<float> mask_emb;

    // Deferred KV injection state (fused into next draft CB -> 0 extra CBs!)
    int pend_n    = 0;
    int pend_pos0 = 0;

    // Timing diagnostics
    double   t_inject_tot = 0.0;
    double   t_draft_tot  = 0.0;
    double   t_sel_tot    = 0.0;
    uint64_t n_draft_calls = 0;

    ~DFlash2Drafter() {
        if (verbose && n_draft_calls > 0) {
            fprintf(stderr, "smol: DFlash2 stats: calls=%llu avg_draft=%.2f ms (sel=%.2f ms) inject_tot=%.2f s\n",
                    (unsigned long long) n_draft_calls,
                    1e3 * t_draft_tot / (double) n_draft_calls,
                    1e3 * t_sel_tot / (double) n_draft_calls,
                    t_inject_tot);
        }
    }

    DFlash2Drafter() {
        for (int i = 0; i < 64; ++i) layer_to_tap[i] = -1;
    }

    bool init(const std::string & path, MetalRuntime & rt, IOPool & io,
              const GGUFFile & target_gguf, const TensorInfo & target_tok_embd,
              int ubatch_sz, bool verb, std::string & err) {
        verbose = verb;
        UB = std::max(8, ubatch_sz);
        if (!gguf.open(path, err)) return false;

        const std::string arch = gguf.get_str("general.architecture", "dflash");
        auto k = [&](const std::string & suf) { return arch + "." + suf; };

        n_layer        = (int) gguf.get_u32(k("block_count"), 5);
        n_embd         = (int) gguf.get_u32(k("embedding_length"), 2048);
        n_ff           = (int) gguf.get_u32(k("feed_forward_length"), 6144);
        n_head         = (int) gguf.get_u32(k("attention.head_count"), 16);
        n_head_kv      = (int) gguf.get_u32(k("attention.head_count_kv"), 2);
        head_dim       = (int) gguf.get_u32(k("attention.key_length"), 128);
        rope_dim       = (int) gguf.get_u32(k("rope.dimension_count"), 128);
        rope_base      = gguf.get_f32(k("rope.freq_base"), 10000000.0f);
        rms_eps        = gguf.get_f32(k("attention.layer_norm_rms_epsilon"), 1e-6f);
        block_size     = (int) gguf.get_u32(k("block_size"), 8);
        conv_kernel    = (int) gguf.get_u32(k("conv_kernel_size"), 2);
        conv_group     = (int) gguf.get_u32(k("conv_group_size"), 16);
        selector_rank  = (int) gguf.get_u32(k("selector_rank"), 256);
        selector_top_k = (int) gguf.get_u32(k("selector_top_k"), 16);
        swa            = (int) gguf.get_u32(k("attention.sliding_window"), 2048);
        if (swa <= 0) swa = 2048;
        // Read causal flag (u8/bool in GGUF)
        causal_attn    = (gguf.get_u32(k("attention.causal"), 1) != 0);
        if (const char * ec = getenv("SMOL_DF_CAUSAL"); ec && *ec) causal_attn = (atoi(ec) != 0);
        mask_token_id  = (int32_t) gguf.get_u32("tokenizer.ggml.mask_token_id", 248077);

        auto tlayers = gguf.get_u32_arr(k("target_layers"));
        if (tlayers.empty()) {
            err = "DFlash2 GGUF missing dflash.target_layers";
            return false;
        }
        target_layers.clear();
        for (int i = 0; i < 64; ++i) layer_to_tap[i] = -1;
        for (size_t i = 0; i < tlayers.size(); ++i) {
            int il = (int) tlayers[i];
            target_layers.push_back(il);
            if (il >= 0 && il < 64) layer_to_tap[il] = (int) i;
        }

        // Selector lookup tables stay paged on disk (only ~17 KB read per draft call via OS page cache!)
        const auto * sp = gguf.find("selector_predecessor.weight");
        const auto * sn = gguf.find("selector_successor.weight");
        if (!sp || !sn) {
            err = "DFlash2 GGUF missing selector_predecessor/successor weights";
            return false;
        }
        selector_prev = *sp;
        selector_next = *sn;

        // Collect all active resident tensors into ONE Metal buffer
        struct Item { TensorInfo * dst; ggml_type src_type; uint64_t src_off; size_t src_bytes; int64_t n_elems; bool to_f32; };
        std::vector<Item> items;
        size_t res_bytes = 0;
        auto want = [&](const std::string & name, TensorInfo & dst, bool force_f32 = false) -> bool {
            const auto * ti = gguf.find(name);
            if (!ti) { err = "DFlash2 missing tensor: " + name; return false; }
            dst = *ti;
            dst.resident = true;
            const int64_t ne_tot = ti->ne[0] * ti->ne[1] * ti->ne[2] * ti->ne[3];
            bool conv_f32 = force_f32 && ti->type != GGML_TYPE_F32;
            if (conv_f32) {
                dst.type = GGML_TYPE_F32;
                dst.nbytes = (size_t) ne_tot * sizeof(float);
                dst.row_bytes = (size_t) ti->ne[0] * sizeof(float);
            }
            dst.buf_off = (res_bytes + 255u) & ~255u;
            res_bytes = dst.buf_off + dst.nbytes;
            items.push_back({&dst, ti->type, ti->file_off, ti->nbytes, ne_tot, conv_f32});
            return true;
        };

        if (!want("fc.weight",              fc,              false)) return false;
        if (!want("enc.output_norm.weight", enc_output_norm, true))  return false;
        if (!want("output_norm.weight",     output_norm,     true))  return false;
        if (!want("selector_hidden.weight", selector_hidden, false)) return false;

        L.resize(n_layer);
        for (int il = 0; il < n_layer; ++il) {
            auto & l = L[il];
            const std::string p = "blk." + std::to_string(il) + ".";
            if (!want(p + "attn_norm.weight",      l.attn_norm,      true))  return false;
            if (!want(p + "attn_conv_base",        l.attn_conv_base, true))  return false;
            if (!want(p + "attn_conv_proj.weight", l.attn_conv_proj, false)) return false;
            if (!want(p + "attn_q.weight",         l.wq,             false)) return false;
            if (!want(p + "attn_k.weight",         l.wk,             false)) return false;
            if (!want(p + "attn_v.weight",         l.wv,             false)) return false;
            if (!want(p + "attn_output.weight",    l.wo,             false)) return false;
            if (!want(p + "attn_q_norm.weight",    l.attn_q_norm,    true))  return false;
            if (!want(p + "attn_k_norm.weight",    l.attn_k_norm,    true))  return false;
            if (!want(p + "ffn_norm.weight",       l.ffn_norm,       true))  return false;
            if (!want(p + "ffn_conv_base",         l.ffn_conv_base,  true))  return false;
            if (!want(p + "ffn_conv_proj.weight",  l.ffn_conv_proj,  false)) return false;
            if (!want(p + "ffn_gate.weight",       l.ffn_gate,       false)) return false;
            if (!want(p + "ffn_up.weight",         l.ffn_up,         false)) return false;
            if (!want(p + "ffn_down.weight",       l.ffn_down,       false)) return false;
        }

        res = rt.buf_vm(res_bytes, false);
        if (!res) { err = "DFlash2 failed to allocate weights buffer"; return false; }
        std::vector<IOPool::Job> rjobs;
        for (const auto & it : items) {
            if (!it.to_f32) {
                rjobs.push_back({gguf.fd_nocache, it.src_off, it.src_bytes, (uint8_t *) res.contents + it.dst->buf_off, nullptr});
            }
        }
        if (!io.run_all(rjobs)) { err = "DFlash2 failed reading weights"; return false; }
        for (const auto & it : items) {
            if (it.to_f32) {
                std::vector<uint8_t> raw(it.src_bytes);
                if (pread(gguf.fd_cached, raw.data(), it.src_bytes, (off_t) it.src_off) != (ssize_t) it.src_bytes) {
                    err = "DFlash2 failed reading norm tensor";
                    return false;
                }
                const auto to_f = ggml_get_type_traits(it.src_type)->to_float;
                float * dst_f = (float *) ((uint8_t *) res.contents + it.dst->buf_off);
                if (to_f) to_f(raw.data(), dst_f, it.n_elems);
            }
        }

        // Allocate FP16 sliding-window KV caches (only 10 MiB total!)
        const size_t kvw = (size_t) n_head_kv * head_dim;
        const size_t kv_layer_bytes = (size_t) swa * kvw * sizeof(ggml_fp16_t);
        kc.resize(n_layer, nil);
        vc.resize(n_layer, nil);
        for (int il = 0; il < n_layer; ++il) {
            kc[il] = rt.buf(kv_layer_bytes);
            vc[il] = rt.buf(kv_layer_bytes);
        }

        // Allocate tap & scratch buffers
        auto fbuf = [&](size_t n) { return rt.buf(n * sizeof(float)); };
        b_taps    = fbuf((size_t) UB * target_layers.size() * n_embd);
        b_inp_g   = fbuf((size_t) UB * n_embd);
        b_k_inj   = fbuf((size_t) UB * kvw);
        b_v_inj   = fbuf((size_t) UB * kvw);
        b_x       = fbuf((size_t) MAX_B * n_embd);
        b_h       = fbuf((size_t) MAX_B * n_embd);
        b_h2      = fbuf((size_t) MAX_B * n_embd);
        b_dyn     = fbuf((size_t) MAX_B * 2 * conv_kernel * (n_embd / conv_group));
        b_q       = fbuf((size_t) MAX_B * n_head * head_dim);
        b_kb      = fbuf((size_t) MAX_B * kvw);
        b_vb      = fbuf((size_t) MAX_B * kvw);
        b_attn    = fbuf((size_t) MAX_B * n_head * head_dim);
        b_ff_g    = fbuf((size_t) MAX_B * n_ff);
        b_ff_u    = fbuf((size_t) MAX_B * n_ff);
        b_ff_m    = fbuf((size_t) MAX_B * n_ff);
        b_gate    = fbuf((size_t) MAX_B * selector_rank);
        b_p_id    = rt.buf((size_t) MAX_B * TOP16_BLOCKS * 16 * sizeof(int32_t));
        b_p_val   = fbuf((size_t) MAX_B * TOP16_BLOCKS * 16);
        b_top_id  = rt.buf((size_t) MAX_B * 16 * sizeof(int32_t));
        b_top_val = fbuf((size_t) MAX_B * 16);

        // Cache mask token embedding from target tok_embd once!
        mask_emb.resize((size_t) n_embd, 0.0f);
        target_gguf.read_rows_f32(target_tok_embd, &mask_token_id, 1, mask_emb.data(), 1.0f, nullptr);

        active = true;
        reset();
        if (verbose) {
            fprintf(stderr, "smol: DFlash2 active (%d layers, block=%d, swa=%d, causal=%d, mask=%d, taps=[",
                    n_layer, block_size, swa, causal_attn ? 1 : 0, mask_token_id);
            for (size_t i = 0; i < target_layers.size(); ++i) fprintf(stderr, "%s%d", i ? "," : "", target_layers[i]);
            fprintf(stderr, "], resident=%.1f MiB + KV=%.1f MiB, selector paged)\n",
                    res_bytes / 1048576.0, (double) n_layer * 2 * kv_layer_bytes / 1048576.0);
        }
        return true;
    }

    void reset() {
        pend_n = 0;
        pend_pos0 = 0;
        for (int il = 0; il < n_layer; ++il) {
            if (kc[il]) memset(kc[il].contents, 0, kc[il].length);
            if (vc[il]) memset(vc[il].contents, 0, vc[il].length);
        }
    }

    void proj_df(MetalRuntime & rt, id<MTLComputeCommandEncoder> enc, const TensorInfo & w,
                 id<MTLBuffer> in_buf, size_t in_off, int T,
                 id<MTLBuffer> out_buf, size_t out_off) {
        static const bool force_ggml = getenv("SMOL_DF_USE_GGML") && atoi(getenv("SMOL_DF_USE_GGML")) != 0;
        if (!force_ggml && T >= 2 && T <= 8 && w.type == GGML_TYPE_Q4_K && (w.ne[0] % 256) == 0) {
            const int nr  = (T <= 4) ? 4 : 2;
            const int nsg = 2;
            struct { int32_t ne00, ne01, T, pad; uint64_t nb01; } ba = {
                (int32_t) w.ne[0], (int32_t) w.ne[1], T, 0, (uint64_t) w.row_bytes
            };
            const std::string kname = std::string("q4_mv_q4_K_batch_t") + std::to_string(T);
            [enc setComputePipelineState:rt.pipe(kname)];
            [enc setBytes:&ba length:sizeof(ba) atIndex:0];
            [enc setBuffer:res     offset:w.buf_off atIndex:1];
            [enc setBuffer:in_buf  offset:in_off    atIndex:2];
            [enc setBuffer:out_buf offset:out_off   atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w.ne[1] + nr * nsg - 1) / (nr * nsg), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
            return;
        }
        rt.proj_ggml(enc, w.type, w.ne[0], w.ne[1], res, w.buf_off, in_buf, in_off, T, out_buf, out_off);
    }

    // Encode target-feature KV injection for T tokens starting at pos0 inside an open compute encoder.
    void encode_inject(MetalRuntime & rt, id<MTLComputeCommandEncoder> enc, int T, int pos0) {
        if (!active || T <= 0) return;
        auto bar = [&]() { if (rt.use_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        proj_df(rt, enc, fc, b_taps, 0, T, b_inp_g, 0);
        bar();
        {
            struct { int32_t n, nrows; float eps; int32_t w_rows; } na = {n_embd, T, rms_eps, 1};
            [enc setComputePipelineState:rt.pipe("smol_rmsnorm")];
            [enc setBytes:&na length:sizeof(na) atIndex:0];
            [enc setBuffer:b_inp_g offset:0 atIndex:1];
            [enc setBuffer:res offset:enc_output_norm.buf_off atIndex:2];
            [enc setBuffer:b_inp_g offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();
        for (int il = 0; il < n_layer; ++il) {
            const auto & l = L[il];
            proj_df(rt, enc, l.wk, b_inp_g, 0, T, b_k_inj, 0);
            proj_df(rt, enc, l.wv, b_inp_g, 0, T, b_v_inj, 0);
            bar();
            struct { int32_t nh, D, rdim, pos0, T, swa; float rbase, eps; } pa = {
                n_head_kv, head_dim, rope_dim, pos0, T, swa, rope_base, rms_eps
            };
            [enc setComputePipelineState:rt.pipe("q4_df2_inject_kv_f16")];
            [enc setBytes:&pa length:sizeof(pa) atIndex:0];
            [enc setBuffer:b_k_inj offset:0 atIndex:1];
            [enc setBuffer:b_v_inj offset:0 atIndex:2];
            [enc setBuffer:res     offset:l.attn_k_norm.buf_off atIndex:3];
            [enc setBuffer:kc[il]  offset:0 atIndex:4];
            [enc setBuffer:vc[il]  offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_head_kv, T, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
            bar();
        }
    }

    // Immediate standalone inject (used after prefill ubatch or single-token eval)
    void inject_now(MetalRuntime & rt, int T, int pos0) {
        if (!active || T <= 0) return;
        const double t0 = now_s();
        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = rt.use_concurrent
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cb computeCommandEncoder];
        encode_inject(rt, enc, T, pos0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        t_inject_tot += now_s() - t0;
    }

    void defer_inject(int T, int pos0) {
        pend_n    = T;
        pend_pos0 = pos0;
    }

    void flush_pending(MetalRuntime & rt) {
        if (pend_n > 0) {
            inject_now(rt, pend_n, pend_pos0);
            pend_n = 0;
        }
    }

    // Parallel block-B drafting: returns up to max_draft (<= block_size-1) candidate tokens via DFlash2 + selector!
    std::vector<int32_t> draft(
            MetalRuntime & rt,
            id<MTLBuffer> q4_res, const TensorInfo & q4_output, id<MTLBuffer> q4_logits,
            int n_vocab, int n_vocab_pad,
            const float * anchor_emb, int32_t anchor_tok, int pos0, int max_draft, float p_min) {
        std::vector<int32_t> out;
        if (!active || max_draft <= 0) return out;
        const int n_draft = std::min(max_draft, block_size - 1);
        const int B = 1 + n_draft; // [anchor_tok, mask, mask, ...]
        if (B < 2 || B > MAX_B) return out;

        const double t0 = now_s();

        // 1. Prepare input embeddings [anchor_emb, mask_emb, ..., mask_emb] in b_x
        float * xp = (float *) b_x.contents;
        memcpy(xp, anchor_emb, (size_t) n_embd * sizeof(float));
        for (int t = 1; t < B; ++t) {
            memcpy(xp + (size_t) t * n_embd, mask_emb.data(), (size_t) n_embd * sizeof(float));
        }

        // 2. Single Metal CB: fused pending KV inject + 5 DFlash2 layers + shared Q3_K LM head + GPU top-16!
        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = rt.use_concurrent
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cb computeCommandEncoder];
        auto bar = [&]() { if (rt.use_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        if (pend_n > 0) {
            encode_inject(rt, enc, pend_n, pend_pos0);
            pend_n = 0;
        }

        for (int il = 0; il < n_layer; ++il) {
            const auto & l = L[il];

            // Pre-attn RMSNorm: b_x -> b_h
            {
                struct { int32_t n, nrows; float eps; int32_t w_rows; } na = {n_embd, B, rms_eps, 1};
                [enc setComputePipelineState:rt.pipe("smol_rmsnorm")];
                [enc setBytes:&na length:sizeof(na) atIndex:0];
                [enc setBuffer:b_x offset:0 atIndex:1];
                [enc setBuffer:res offset:l.attn_norm.buf_off atIndex:2];
                [enc setBuffer:b_h offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();

            // Dynamic attn conv (side 0): b_h -> b_h2
            proj_df(rt, enc, l.attn_conv_proj, b_h, 0, B, b_dyn, 0);
            bar();
            {
                struct { int32_t n_embd, B, K, G, side; } ca = {n_embd, B, conv_kernel, conv_group, 0};
                [enc setComputePipelineState:rt.pipe("q4_df2_conv")];
                [enc setBytes:&ca length:sizeof(ca) atIndex:0];
                [enc setBuffer:b_h   offset:0 atIndex:1];
                [enc setBuffer:b_dyn offset:0 atIndex:2];
                [enc setBuffer:res   offset:l.attn_conv_base.buf_off atIndex:3];
                [enc setBuffer:b_h2  offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n_embd, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();

            // Q, K_blk, V_blk projections from b_h2
            proj_df(rt, enc, l.wq, b_h2, 0, B, b_q,  0);
            proj_df(rt, enc, l.wk, b_h2, 0, B, b_kb, 0);
            proj_df(rt, enc, l.wv, b_h2, 0, B, b_vb, 0);
            bar();

            // Per-head QK-Norm + NeoX RoPE (in-place on b_q, b_kb)
            {
                struct { int32_t nh, D, rdim, pos0, T, swa; float rbase, eps; } qa = {
                    n_head, head_dim, rope_dim, pos0, B, swa, rope_base, rms_eps
                };
                [enc setComputePipelineState:rt.pipe("q4_df2_norm_rope")];
                [enc setBytes:&qa length:sizeof(qa) atIndex:0];
                [enc setBuffer:b_q offset:0 atIndex:1];
                [enc setBuffer:res offset:l.attn_q_norm.buf_off atIndex:2];
                [enc setBuffer:b_q offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_head, B, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];

                struct { int32_t nh, D, rdim, pos0, T, swa; float rbase, eps; } ka = {
                    n_head_kv, head_dim, rope_dim, pos0, B, swa, rope_base, rms_eps
                };
                [enc setBytes:&ka length:sizeof(ka) atIndex:0];
                [enc setBuffer:b_kb offset:0 atIndex:1];
                [enc setBuffer:res  offset:l.attn_k_norm.buf_off atIndex:2];
                [enc setBuffer:b_kb offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_head_kv, B, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
            }
            bar();

            // Context + Block GQA-8 Attention: b_q, kc/vc, b_kb/b_vb -> b_attn
            {
                struct { int32_t nh, nkv, D, pos0, B, swa, causal; float scale; } aa = {
                    n_head, n_head_kv, head_dim, pos0, B, swa, causal_attn ? 1 : 0, 1.0f / sqrtf((float) head_dim)
                };
                [enc setComputePipelineState:rt.pipe("q4_df2_attn")];
                [enc setBytes:&aa length:sizeof(aa) atIndex:0];
                [enc setBuffer:b_q    offset:0 atIndex:1];
                [enc setBuffer:kc[il] offset:0 atIndex:2];
                [enc setBuffer:vc[il] offset:0 atIndex:3];
                [enc setBuffer:b_kb   offset:0 atIndex:4];
                [enc setBuffer:b_vb   offset:0 atIndex:5];
                [enc setBuffer:b_attn offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_head, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            bar();

            // Output proj + post-attn dynamic conv (side 1) + residual add to b_x
            proj_df(rt, enc, l.wo, b_attn, 0, B, b_h, 0);
            bar();
            {
                struct { int32_t n_embd, B, K, G, side; } ca = {n_embd, B, conv_kernel, conv_group, 1};
                [enc setComputePipelineState:rt.pipe("q4_df2_conv")];
                [enc setBytes:&ca length:sizeof(ca) atIndex:0];
                [enc setBuffer:b_h   offset:0 atIndex:1];
                [enc setBuffer:b_dyn offset:0 atIndex:2];
                [enc setBuffer:res   offset:l.attn_conv_base.buf_off atIndex:3];
                [enc setBuffer:b_h2  offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n_embd, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();
            {
                struct { int32_t n; } ada = {B * n_embd};
                [enc setComputePipelineState:rt.pipe("q4_df2_add_inplace")];
                [enc setBytes:&ada length:sizeof(ada) atIndex:0];
                [enc setBuffer:b_x  offset:0 atIndex:1];
                [enc setBuffer:b_h2 offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(ada.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();

            // Pre-FFN RMSNorm: b_x -> b_h
            {
                struct { int32_t n, nrows; float eps; int32_t w_rows; } na = {n_embd, B, rms_eps, 1};
                [enc setComputePipelineState:rt.pipe("smol_rmsnorm")];
                [enc setBytes:&na length:sizeof(na) atIndex:0];
                [enc setBuffer:b_x offset:0 atIndex:1];
                [enc setBuffer:res offset:l.ffn_norm.buf_off atIndex:2];
                [enc setBuffer:b_h offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();

            // Dynamic FFN conv (side 0): b_h -> b_h2
            proj_df(rt, enc, l.ffn_conv_proj, b_h, 0, B, b_dyn, 0);
            bar();
            {
                struct { int32_t n_embd, B, K, G, side; } ca = {n_embd, B, conv_kernel, conv_group, 0};
                [enc setComputePipelineState:rt.pipe("q4_df2_conv")];
                [enc setBytes:&ca length:sizeof(ca) atIndex:0];
                [enc setBuffer:b_h   offset:0 atIndex:1];
                [enc setBuffer:b_dyn offset:0 atIndex:2];
                [enc setBuffer:res   offset:l.ffn_conv_base.buf_off atIndex:3];
                [enc setBuffer:b_h2  offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n_embd, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();

            // SwiGLU FFN: gate, up -> silu_mul -> down -> b_h
            proj_df(rt, enc, l.ffn_gate, b_h2, 0, B, b_ff_g, 0);
            proj_df(rt, enc, l.ffn_up,   b_h2, 0, B, b_ff_u, 0);
            bar();
            {
                struct { int32_t n; float f0, f1; int32_t i0; } sa = {B * n_ff, 0, 0, 0};
                [enc setComputePipelineState:rt.pipe("smol_silu_mul")];
                [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                [enc setBuffer:b_ff_g offset:0 atIndex:1];
                [enc setBuffer:b_ff_u offset:0 atIndex:2];
                [enc setBuffer:b_ff_m offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(sa.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();
            proj_df(rt, enc, l.ffn_down, b_ff_m, 0, B, b_h, 0);
            bar();

            // Post-FFN dynamic conv (side 1) + residual add to b_x
            {
                struct { int32_t n_embd, B, K, G, side; } ca = {n_embd, B, conv_kernel, conv_group, 1};
                [enc setComputePipelineState:rt.pipe("q4_df2_conv")];
                [enc setBytes:&ca length:sizeof(ca) atIndex:0];
                [enc setBuffer:b_h   offset:0 atIndex:1];
                [enc setBuffer:b_dyn offset:0 atIndex:2];
                [enc setBuffer:res   offset:l.ffn_conv_base.buf_off atIndex:3];
                [enc setBuffer:b_h2  offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n_embd, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();
            {
                struct { int32_t n; } ada = {B * n_embd};
                [enc setComputePipelineState:rt.pipe("q4_df2_add_inplace")];
                [enc setBytes:&ada length:sizeof(ada) atIndex:0];
                [enc setBuffer:b_x  offset:0 atIndex:1];
                [enc setBuffer:b_h2 offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(ada.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();
        }

        // Final output RMSNorm ONLY for positions 1..n_draft (offset = n_embd * 4)!
        const size_t draft_off = (size_t) n_embd * sizeof(float);
        {
            struct { int32_t n, nrows; float eps; int32_t w_rows; } na = {n_embd, n_draft, rms_eps, 1};
            [enc setComputePipelineState:rt.pipe("smol_rmsnorm")];
            [enc setBytes:&na length:sizeof(na) atIndex:0];
            [enc setBuffer:b_x offset:draft_off atIndex:1];
            [enc setBuffer:res offset:output_norm.buf_off atIndex:2];
            [enc setBuffer:b_h offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_draft, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();

        // Shared Target LM Head (positions 1..n_draft) + Selector Hidden Gate concurrently!
        static const bool df_diag = getenv("SMOL_DF_DIAG") && atoi(getenv("SMOL_DF_DIAG")) != 0;
        double t_mid_layers = 0.0;
        if (df_diag && n_draft_calls < 3) {
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            t_mid_layers = (now_s() - t0) * 1e3;
            cb = [rt.queue commandBuffer];
            enc = rt.use_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
        }
        const double t_lm0 = now_s();
        if (q4_output.type == GGML_TYPE_Q3_K && n_draft >= 2 && n_draft <= 8) {
            struct { int32_t ne00, ne01, T, dst_stride; uint64_t nb01; float softcap; } q3a = {
                n_embd, n_vocab, n_draft, n_vocab_pad, (uint64_t) q4_output.row_bytes, 0.0f
            };
            const std::string q3k_name = std::string("q4_mv_q3_K_batch_t") + std::to_string(n_draft);
            [enc setComputePipelineState:rt.pipe(q3k_name)];
            [enc setBytes:&q3a length:sizeof(q3a) atIndex:0];
            [enc setBuffer:q4_res    offset:q4_output.buf_off atIndex:1];
            [enc setBuffer:b_h       offset:0 atIndex:2];
            [enc setBuffer:q4_logits offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n_vocab + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            rt.proj_ggml(enc, q4_output.type, q4_output.ne[0], q4_output.ne[1],
                         q4_res, q4_output.buf_off, b_h, 0, n_draft, q4_logits, 0);
        }
        proj_df(rt, enc, selector_hidden, b_h, 0, n_draft, b_gate, 0);
        bar();

        // GPU 2-stage Top-16 per draft position!
        {
            struct { int32_t nv, stride, n_blocks; } ta = {n_vocab, n_vocab_pad, TOP16_BLOCKS};
            [enc setComputePipelineState:rt.pipe("q4_df2_top16_s1")];
            [enc setBytes:&ta length:sizeof(ta) atIndex:0];
            [enc setBuffer:q4_logits offset:0 atIndex:1];
            [enc setBuffer:b_p_id    offset:0 atIndex:2];
            [enc setBuffer:b_p_val   offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(TOP16_BLOCKS, n_draft, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            bar();
            [enc setComputePipelineState:rt.pipe("q4_df2_top16_s2")];
            [enc setBytes:&ta length:sizeof(ta) atIndex:0];
            [enc setBuffer:b_p_id    offset:0 atIndex:1];
            [enc setBuffer:b_p_val   offset:0 atIndex:2];
            [enc setBuffer:b_top_id  offset:0 atIndex:3];
            [enc setBuffer:b_top_val offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, n_draft, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (df_diag && n_draft_calls < 3) {
            fprintf(stderr, "  [df_time call=%llu] 5layers=%.2f ms, lm+top16=%.2f ms\n",
                    (unsigned long long) n_draft_calls, t_mid_layers, (now_s() - t_lm0) * 1e3);
        }

        const double t_sel0 = now_s();

        // 3. Exact DFlash2 Greedy Selector Lattice Walk (<0.08 ms on CPU, 0 MiB wired RAM!)
        const int32_t * top_id  = (const int32_t *) b_top_id.contents;
        const float   * top_val = (const float *)   b_top_val.contents;
        const float   * gate_p  = (const float *)   b_gate.contents;

        static const bool no_sel = getenv("SMOL_DF_NO_SEL") && atoi(getenv("SMOL_DF_NO_SEL")) != 0;
        if (no_sel) {
            out.reserve((size_t) n_draft);
            for (int i = 0; i < n_draft; ++i) out.push_back(top_id[(size_t) i * 16]);
            const double t_end = now_s();
            t_sel_tot   += t_end - t_sel0;
            t_draft_tot += t_end - t0;
            n_draft_calls++;
            return out;
        }

        const int R = selector_rank; // 256
        const int K = std::min(16, selector_top_k);
        std::vector<float> prev_v((size_t) R), cond((size_t) R), next_v((size_t) K * R);

        int32_t pred_tok = anchor_tok;
        out.reserve((size_t) n_draft);
        for (int i = 0; i < n_draft; ++i) {
            // Read predecessor row for pred_tok
            gguf.read_rows_f32(selector_prev, &pred_tok, 1, prev_v.data(), 1.0f, nullptr);
            const float * gi = gate_p + (size_t) i * R;
            for (int j = 0; j < R; ++j) cond[j] = prev_v[j] * gi[j];

            // Read K successor rows for cand_ids[i, 0..K-1]
            const int32_t * cids = top_id  + (size_t) i * 16;
            const float   * cval = top_val + (size_t) i * 16;
            gguf.read_rows_f32(selector_next, cids, K, next_v.data(), 1.0f, nullptr);

            float scores[16];
            int best_k = 0;
            float best_s = -1e30f;
            for (int k = 0; k < K; ++k) {
                const float * nv_k = next_v.data() + (size_t) k * R;
                float dot_s = 0.0f;
                for (int j = 0; j < R; ++j) dot_s += nv_k[j] * cond[j];
                scores[k] = cval[k] + dot_s;
                if (scores[k] > best_s) { best_s = scores[k]; best_k = k; }
            }
            if (p_min > 0.0f) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) sum += expf(scores[k] - best_s);
                if (1.0f / sum < p_min) break;
            }
            pred_tok = cids[best_k];
            out.push_back(pred_tok);
        }

        const double t_end = now_s();
        t_sel_tot   += t_end - t_sel0;
        t_draft_tot += t_end - t0;
        n_draft_calls++;
        return out;
    }
};

} // namespace smol
