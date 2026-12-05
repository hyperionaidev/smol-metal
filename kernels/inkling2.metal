// inkling.metal - Inkling-2-Mini specific kernels. Appended after the flattened ggml mat-vec/mat-mat source,
// so the ggml block types and dequantize_* functions are in scope. All kernels take T tokens (rows).

static inline float ink_simd_tg_sum(float v, threadgroup float * sh, ushort tiisg, ushort sgitg, ushort nsg) {
    v = simd_sum(v);
    if (tiisg == 0) sh[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = tiisg < nsg ? sh[tiisg] : 0.0f;
    r = simd_sum(r);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// ---------------------------------------------------------------- embedding rows (IQ4_XS), one row per token
// src: T rows of the embedding matrix, already gathered (row-contiguous); out: [T][n]
kernel void ink_embed_iq4xs(
        device const block_iq4_xs * w   [[buffer(0)]],
        constant int32_t &          n   [[buffer(1)]],
        device float *              out [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int nb = n / QK_K;
    const int tid = gid.x, t = gid.y;
    if (tid >= nb * 16) return;
    const int ib = tid / 16, il = tid % 16;
    float4x4 reg;
    dequantize_iq4_xs(w + (int64_t) t * nb + ib, il, reg);
    device float * o = out + (int64_t) t * n + ib * QK_K + il * 16;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) o[i * 4 + j] = reg[i][j];
}

// ---------------------------------------------------------------- norms

struct ink_norm_args { int32_t n; int32_t nrows; float eps; int32_t has_w; int32_t w_rows; int32_t o_stride; };

// out[r] = x[r] / rms(x[r]) * w[(r % w_rows)]   (one threadgroup per row, float4 vectorized)
kernel void ink_rmsnorm(
        constant ink_norm_args & a [[buffer(0)]],
        device const float * x     [[buffer(1)]],
        device const float * w     [[buffer(2)]],
        device float *       out   [[buffer(3)]],
        uint  row   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device const float * xr = x + (int64_t) row * a.n;
    device float * orow = out + (int64_t) row * (a.o_stride > 0 ? a.o_stride : a.n);
    device const float * wr = w + (int64_t) (a.w_rows > 0 ? row % a.w_rows : 0) * a.n;
    float s = 0.0f;
    if ((a.n & 3) == 0) {
        const int n4 = a.n >> 2;
        device const float4 * x4 = (device const float4 *) xr;
        for (int i = tid; i < n4; i += ntg) { const float4 v = x4[i]; s += dot(v, v); }
        s = ink_simd_tg_sum(s, sh, tiisg, sgitg, (ntg + 31) / 32);
        const float scale = rsqrt(s / a.n + a.eps);
        device float4 * o4 = (device float4 *) orow;
        if (a.has_w) {
            device const float4 * w4 = (device const float4 *) wr;
            for (int i = tid; i < n4; i += ntg) o4[i] = x4[i] * scale * w4[i];
        } else {
            for (int i = tid; i < n4; i += ntg) o4[i] = x4[i] * scale;
        }
    } else {
        for (int i = tid; i < a.n; i += ntg) s += xr[i] * xr[i];
        s = ink_simd_tg_sum(s, sh, tiisg, sgitg, (ntg + 31) / 32);
        const float scale = rsqrt(s / a.n + a.eps);
        for (int i = tid; i < a.n; i += ntg) orow[i] = xr[i] * scale * (a.has_w ? wr[i] : 1.0f);
    }
}

// in place: x[r] = t * (x[r]*s) / max(|x[r]*s|, t), s = scale row (r % w_rows)   (eps carries t)
kernel void ink_l2clip(
        constant ink_norm_args & a [[buffer(0)]],
        device float *       x     [[buffer(1)]],
        device const float * s     [[buffer(2)]],
        uint  row   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device float * xr = x + (int64_t) row * a.n;
    device const float * sr = s + (int64_t) (a.w_rows > 0 ? row % a.w_rows : 0) * a.n;
    float acc = 0.0f;
    for (int i = tid; i < a.n; i += ntg) { const float v = xr[i] * (a.has_w ? sr[i] : 1.0f); acc += v * v; }
    acc = ink_simd_tg_sum(acc, sh, tiisg, sgitg, (ntg + 31) / 32);
    const float k = a.eps / max(sqrt(acc), a.eps);
    for (int i = tid; i < a.n; i += ntg) xr[i] = xr[i] * (a.has_w ? sr[i] : 1.0f) * k;
}

// Fused l2clip + optional log-position tau scale (for full-attention Q and R)
struct ink_l2clip_tau_args {
    int32_t n; int32_t nrows; float eps; int32_t has_w; int32_t w_rows;
    float log_alpha; float pos0; int32_t log_floor; int32_t n_heads_row;
};

kernel void ink_l2clip_tau(
        constant ink_l2clip_tau_args & a [[buffer(0)]],
        device float *       x           [[buffer(1)]],
        device const float * s           [[buffer(2)]],
        uint  row   [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device float * xr = x + (int64_t) row * a.n;
    device const float * sr = s + (int64_t) (a.w_rows > 0 ? row % a.w_rows : 0) * a.n;
    float acc = 0.0f;
    for (int i = tid; i < a.n; i += ntg) { const float v = xr[i] * (a.has_w ? sr[i] : 1.0f); acc += v * v; }
    acc = ink_simd_tg_sum(acc, sh, tiisg, sgitg, (ntg + 31) / 32);
    float k = a.eps / max(sqrt(acc), a.eps);
    if (a.log_alpha != 0.0f) {
        const int t = (int) row / a.n_heads_row;
        k *= 1.0f + a.log_alpha * log(max(1.0f, (a.pos0 + (float) t + 1.0f) / (float) a.log_floor));
    }
    for (int i = tid; i < a.n; i += ntg) xr[i] = xr[i] * (a.has_w ? sr[i] : 1.0f) * k;
}

// ---------------------------------------------------------------- elementwise (flat over T rows)

struct ink_ew_args { int32_t n; float f0; float f1; int32_t i0; int32_t i1; };

kernel void ink_add(constant ink_ew_args & a [[buffer(0)]], device const float * x [[buffer(1)]], device const float * y [[buffer(2)]],
                    device float * out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) out[i] = x[i] + y[i];
}
kernel void ink_copy(constant ink_ew_args & a [[buffer(0)]], device const float * x [[buffer(1)]], device float * out [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) out[i] = x[i];
}
kernel void ink_gate_sigmoid(constant ink_ew_args & a [[buffer(0)]], device float * x [[buffer(1)]], device const float * g [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) x[i] *= 1.0f / (1.0f + exp(-g[i]));
}
kernel void ink_control_mix(constant ink_ew_args & a [[buffer(0)]], device const float * cur [[buffer(1)]], device const float * msg [[buffer(2)]],
                            device const float * g [[buffer(3)]], device const float * f [[buffer(4)]], device float * out [[buffer(5)]],
                            uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) out[i] = cur[i] - tanh(f[i]) * cur[i] + tanh(g[i]) * msg[i];
}
kernel void ink_softcap(constant ink_ew_args & a [[buffer(0)]], device float * x [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) x[i] = a.f0 * tanh(x[i] / a.f0);
}
// log position scale of full-attention layers: row t (width i0) *= 1 + f0*log(max(1, (pos0 + t + 1)/i1)), pos0 in f1
kernel void ink_scale_tau(constant ink_ew_args & a [[buffer(0)]], device float * x [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if ((int) i >= a.n) return;
    const int t = i / a.i0;
    x[i] *= 1.0f + a.f0 * log(max(1.0f, (a.f1 + t + 1.0f) / (float) a.i1));
}

// ---------------------------------------------------------------- short convolution over T tokens (causal, kernel 4)

struct ink_conv_args { int32_t C; int32_t off; int32_t n_heads; float norm; int32_t T; int32_t ch_total; };

// hist: [ch_total][3] oldest first; cur/out: [T][C]; w: [C][4]; dyn: [T][heads][4]
kernel void ink_conv(
        constant ink_conv_args & a [[buffer(0)]],
        device const float * cur  [[buffer(1)]],
        device const float * w    [[buffer(2)]],
        device const float * dyn  [[buffer(3)]],
        device float *       hist [[buffer(4)]],
        device float *       out  [[buffer(5)]],
        uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    device float * h = hist + (int64_t) (a.off + c) * 3;
    float x0 = h[0], x1 = h[1], x2 = h[2];
    const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    const int hd = a.n_heads > 0 ? c / (a.C / a.n_heads) : 0;
    for (int t = 0; t < a.T; ++t) {
        const float x3 = cur[(int64_t) t * a.C + c];
        float y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        if (a.n_heads > 0) {
            device const float * d = dyn + (int64_t) t * a.n_heads * 4 + hd * 4;
            y += d[0] * x3 + d[1] * x2 + d[2] * x1 + d[3] * x0;
        }
        out[(int64_t) t * a.C + c] = (x3 + y) * a.norm;
        x0 = x1; x1 = x2; x2 = x3;
    }
    h[0] = x0; h[1] = x1; h[2] = x2;
}

struct ink_conv_trace_args { int32_t C; int32_t off; int32_t n_heads; float norm; int32_t T; int32_t ch_total; int32_t slot; int32_t n_slot; };

kernel void ink_conv_trace(
        constant ink_conv_trace_args & a [[buffer(0)]],
        device const float * cur        [[buffer(1)]],
        device const float * w          [[buffer(2)]],
        device const float * dyn        [[buffer(3)]],
        device float *       hist       [[buffer(4)]],
        device float *       out        [[buffer(5)]],
        device float *       hist_trace [[buffer(6)]],
        uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int64_t ch_idx = (int64_t) a.slot * a.ch_total + (a.off + c);
    device float * h = hist + ch_idx * 3;
    float x0 = h[0], x1 = h[1], x2 = h[2];
    const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    const int hd = a.n_heads > 0 ? c / (a.C / a.n_heads) : 0;
    const int64_t frame_floats = (int64_t) a.n_slot * a.ch_total * 3;
    for (int t = 0; t < a.T; ++t) {
        const float x3 = cur[(int64_t) t * a.C + c];
        float y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        if (a.n_heads > 0) {
            device const float * d = dyn + (int64_t) t * a.n_heads * 4 + hd * 4;
            y += d[0] * x3 + d[1] * x2 + d[2] * x1 + d[3] * x0;
        }
        out[(int64_t) t * a.C + c] = (x3 + y) * a.norm;
        x0 = x1; x1 = x2; x2 = x3;
        device float * ht = hist_trace + (int64_t) t * frame_floats + ch_idx * 3;
        ht[0] = x0; ht[1] = x1; ht[2] = x2;
    }
    h[0] = x0; h[1] = x1; h[2] = x2;
}

// Fused conv + (l2clip for K | rmsnorm for V) + kv_store directly into fp16 KV cache (grid: N_HEAD_KV=8, threads: 128)
struct ink_conv_kv_args {
    int32_t C; int32_t off; int32_t n_heads; float norm; int32_t T; int32_t ch_total;
    int32_t slot; int32_t n_slot; int32_t has_trace;
    int32_t cell0; int32_t ring; int32_t is_v; float eps_or_clip;
};

kernel void ink_conv_kv_fused(
        constant ink_conv_kv_args & a [[buffer(0)]],
        device const float * cur        [[buffer(1)]],
        device const float * w          [[buffer(2)]],
        device const float * dyn        [[buffer(3)]],
        device float *       hist       [[buffer(4)]],
        device float *       hist_trace [[buffer(5)]],
        device half *        kv_cache   [[buffer(6)]],
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int h = (int) tg;
    const int c = h * 128 + (int) tid;
    const int64_t ch_idx = (int64_t) a.slot * a.ch_total + (a.off + c);
    device float * hp = hist + ch_idx * 3;
    float x0 = hp[0], x1 = hp[1], x2 = hp[2];
    const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    const int64_t frame_floats = (int64_t) a.n_slot * a.ch_total * 3;
    for (int t = 0; t < a.T; ++t) {
        const float x3 = cur[(int64_t) t * a.C + c];
        float y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        if (a.n_heads > 0) {
            device const float * d = dyn + (int64_t) t * a.n_heads * 4 + h * 4;
            y += d[0] * x3 + d[1] * x2 + d[2] * x1 + d[3] * x0;
        }
        const float val = (x3 + y) * a.norm;
        x0 = x1; x1 = x2; x2 = x3;
        if (a.has_trace) {
            device float * ht = hist_trace + (int64_t) t * frame_floats + ch_idx * 3;
            ht[0] = x0; ht[1] = x1; ht[2] = x2;
        }
        const float acc = ink_simd_tg_sum(val * val, sh, tiisg, sgitg, 4);
        const float sc = a.is_v ? rsqrt(acc / 128.0f + a.eps_or_clip)
                                : (a.eps_or_clip / max(sqrt(acc), a.eps_or_clip));
        const int cell = a.ring > 0 ? (a.cell0 + t) % a.ring : a.cell0 + t;
        kv_cache[(int64_t) cell * a.C + c] = (half)(val * sc);
    }
    hp[0] = x0; hp[1] = x1; hp[2] = x2;
}

kernel void ink_conv_kv_fused_q8(
        constant ink_conv_kv_args & a [[buffer(0)]],
        device const float * cur        [[buffer(1)]],
        device const float * w          [[buffer(2)]],
        device const float * dyn        [[buffer(3)]],
        device float *       hist       [[buffer(4)]],
        device float *       hist_trace [[buffer(5)]],
        device char *        kv_cache   [[buffer(6)]],
        device half *        kv_scale   [[buffer(7)]],
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[4];
    const int h = (int) tg;
    const int c = h * 128 + (int) tid;
    const int64_t ch_idx = (int64_t) a.slot * a.ch_total + (a.off + c);
    device float * hp = hist + ch_idx * 3;
    float x0 = hp[0], x1 = hp[1], x2 = hp[2];
    const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    const int64_t frame_floats = (int64_t) a.n_slot * a.ch_total * 3;
    const int n_blk = a.C >> 5;
    const int blk = c >> 5;
    for (int t = 0; t < a.T; ++t) {
        const float x3 = cur[(int64_t) t * a.C + c];
        float y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        if (a.n_heads > 0) {
            device const float * d = dyn + (int64_t) t * a.n_heads * 4 + h * 4;
            y += d[0] * x3 + d[1] * x2 + d[2] * x1 + d[3] * x0;
        }
        const float val = (x3 + y) * a.norm;
        x0 = x1; x1 = x2; x2 = x3;
        if (a.has_trace) {
            device float * ht = hist_trace + (int64_t) t * frame_floats + ch_idx * 3;
            ht[0] = x0; ht[1] = x1; ht[2] = x2;
        }
        const float acc = ink_simd_tg_sum(val * val, sh, tiisg, sgitg, 4);
        const float sc = a.is_v ? rsqrt(acc / 128.0f + a.eps_or_clip)
                                : (a.eps_or_clip / max(sqrt(acc), a.eps_or_clip));
        const float out_v = val * sc;
        const float amax = simd_max(fabs(out_v));
        const float qsc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int cell = a.ring > 0 ? (a.cell0 + t) % a.ring : a.cell0 + t;
        kv_cache[(int64_t) cell * a.C + c] = (char) clamp(rint(out_v * inv), -127.0f, 127.0f);
        if (tiisg == 0) kv_scale[(int64_t) cell * n_blk + blk] = (half) qsc;
    }
    hp[0] = x0; hp[1] = x1; hp[2] = x2;
}

// Fused post_conv + optional residual add + arena_add(ARENA_TMP) for T=1 (1 TG of 256 threads, C=2304=9*256)
struct ink_post_conv_res_args {
    int32_t C; int32_t off; float norm; int32_t ch_total;
    int32_t slot; int32_t has_trace; int32_t add_res; float eps;
};

kernel void ink_post_conv_res_norm_t1(
        constant ink_post_conv_res_args & a [[buffer(0)]],
        device const float * b_o         [[buffer(1)]],
        device const float * w           [[buffer(2)]],
        device float *       hist        [[buffer(3)]],
        device float *       hist_trace  [[buffer(4)]],
        device const float * b_inpSA     [[buffer(5)]],
        device float *       b_cur       [[buffer(6)]],
        device float *       b_arena_tmp [[buffer(7)]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[8];
    float vals[9];
    float s = 0.0f;
    for (int k = 0; k < 9; ++k) {
        const int c = k * 256 + (int) tid;
        const int64_t ch_idx = (int64_t) a.slot * a.ch_total + (a.off + c);
        device float * hp = hist + ch_idx * 3;
        const float x0 = hp[0], x1 = hp[1], x2 = hp[2], x3 = b_o[c];
        const float y = x0 * w[4 * c] + x1 * w[4 * c + 1] + x2 * w[4 * c + 2] + x3 * w[4 * c + 3];
        const float o = (x3 + y) * a.norm;
        hp[0] = x1; hp[1] = x2; hp[2] = x3;
        if (a.has_trace) {
            device float * ht = hist_trace + ch_idx * 3;
            ht[0] = x1; ht[1] = x2; ht[2] = x3;
        }
        const float cur = a.add_res ? (b_inpSA[c] + o) : o;
        b_cur[c] = cur;
        vals[k] = cur;
        s += cur * cur;
    }
    s = ink_simd_tg_sum(s, sh, tiisg, sgitg, 8);
    const float sc = rsqrt(s / (float) a.C + a.eps);
    for (int k = 0; k < 9; ++k) {
        b_arena_tmp[k * 256 + (int) tid] = vals[k] * sc;
    }
}

// Fused ffn_post_conv + in-place residual add into b_cur for T=1 (C=2304)
kernel void ink_ffn_post_conv_add_t1(
        constant ink_post_conv_res_args & a [[buffer(0)]],
        device const float * b_moe      [[buffer(1)]],
        device const float * w          [[buffer(2)]],
        device float *       hist       [[buffer(3)]],
        device float *       hist_trace [[buffer(4)]],
        device float *       b_cur      [[buffer(5)]],
        uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int64_t ch_idx = (int64_t) a.slot * a.ch_total + (a.off + (int) c);
    device float * hp = hist + ch_idx * 3;
    const float x0 = hp[0], x1 = hp[1], x2 = hp[2], x3 = b_moe[c];
    const float y = x0 * w[4 * c] + x1 * w[4 * c + 1] + x2 * w[4 * c + 2] + x3 * w[4 * c + 3];
    const float o = (x3 + y) * a.norm;
    hp[0] = x1; hp[1] = x2; hp[2] = x3;
    if (a.has_trace) {
        device float * ht = hist_trace + ch_idx * 3;
        ht[0] = x1; ht[1] = x2; ht[2] = x3;
    }
    b_cur[c] += o;
}

// High-occupancy Q4_0 ctrl_down (ne00=4608, ne01=64 -> NR0=1, NSG=4 -> 16 TGs x 4 SGs = 64 SGs per ctrl!)
struct ink_ctrl_down_args { int32_t ne00; int32_t ne01; uint64_t nb01; };

kernel void ink_ctrl_down_q4_0(
        constant ink_ctrl_down_args & a [[buffer(0)]],
        device const char *  w          [[buffer(1)]],
        device const float * x          [[buffer(2)]],
        device float *       dst        [[buffer(3)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int row = (int) tgpig * (int) nsg + (int) sgitg;
    if (row >= a.ne01) return;
    const int nb = a.ne00 / QK4_0;
    device const block_q4_0 * ax = (device const block_q4_0 *)(w + (uint64_t) row * a.nb01);
    const short ix = tiisg / 2;
    const short il = (tiisg % 2) * 8;
    float sumf = 0.0f;
    for (int ib = ix; ib < nb; ib += 16) {
        device const float * yb = x + ib * QK4_0 + il;
        float yl[16];
        float sumy0 = 0.0f, sumy1 = 0.0f;
        for (short i = 0; i < 8; i += 2) {
            sumy0 += yb[i + 0] + yb[i + 1];
            yl[i + 0] = yb[i + 0];
            yl[i + 1] = yb[i + 1] * (1.0f / 256.0f);
            sumy1 += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16] * (1.0f / 16.0f);
            yl[i + 9] = yb[i + 17] * (1.0f / 4096.0f);
        }
        sumf += block_q_n_dot_y(ax + ib, sumy0 + sumy1, yl, il);
    }
    const float tot = simd_sum(sumf);
    if (tiisg == 0) dst[row] = tot;
}

// Fused ctrl_gain + ctrl_forget + control_mix (1 thread/output row -> 100% SIMD lane util on ne00=64!)
struct ink_ctrl_up_args { int32_t ne01; int32_t T; uint64_t nb01; };

inline float ink_dot_q4_0_64(device const block_q4_0 * b, threadgroup const float * y) {
    float tot = 0.0f;
    for (int ib = 0; ib < 2; ++ib) {
        const float d = float(b[ib].d);
        device const uint16_t * qs = (device const uint16_t *) b[ib].qs;
        threadgroup const float * yb = y + ib * 32;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, sy = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const uint16_t q = qs[k];
            const float y0 = yb[2 * k], y1 = yb[2 * k + 1], y2 = yb[2 * k + 16], y3 = yb[2 * k + 17];
            sy += (y0 + y1) + (y2 + y3);
            s0 += y0 * float(q & 0x000Fu);
            s1 += y1 * float((q >> 8) & 0x000Fu);
            s2 += y2 * float((q >> 4) & 0x000Fu);
            s3 += y3 * float(q >> 12);
        }
        tot += d * ((s0 + s1) + (s2 + s3) - 8.0f * sy);
    }
    return tot;
}

kernel void ink_ctrl_up_mix_q4_0(
        constant ink_ctrl_up_args & a [[buffer(0)]],
        device const char *  w_gain   [[buffer(1)]],
        device const char *  w_forget [[buffer(2)]],
        device const float * gd       [[buffer(3)]],
        device const float * msg      [[buffer(4)]],
        device float *       xb       [[buffer(5)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_gd[64];
    const int t = (int) tg.y;
    if (tid < 64) sh_gd[tid] = gd[(int64_t) t * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row = (int) tg.x * 256 + (int) tid;
    if (row >= a.ne01) return;
    const float g = ink_dot_q4_0_64((device const block_q4_0 *)(w_gain   + (uint64_t) row * a.nb01), sh_gd);
    const float f = ink_dot_q4_0_64((device const block_q4_0 *)(w_forget + (uint64_t) row * a.nb01), sh_gd);
    const int64_t idx = (int64_t) t * a.ne01 + row;
    const float cur = xb[idx];
    xb[idx] = cur - tanh(f) * cur + tanh(g) * msg[idx];
}

kernel void ink_ctrl_up_mix_f16(
        constant ink_ctrl_up_args & a [[buffer(0)]],
        device const char *  w_gain   [[buffer(1)]],
        device const char *  w_forget [[buffer(2)]],
        device const float * gd       [[buffer(3)]],
        device const float * msg      [[buffer(4)]],
        device float *       xb       [[buffer(5)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_gd[64];
    const int t = (int) tg.y;
    if (tid < 64) sh_gd[tid] = gd[(int64_t) t * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row = (int) tg.x * 256 + (int) tid;
    if (row >= a.ne01) return;
    device const half4 * wg = (device const half4 *)(w_gain   + (uint64_t) row * a.nb01);
    device const half4 * wf = (device const half4 *)(w_forget + (uint64_t) row * a.nb01);
    threadgroup const float4 * y4 = (threadgroup const float4 *) sh_gd;
    float g = 0.0f, f = 0.0f;
    for (int k = 0; k < 16; ++k) {
        const float4 yv = y4[k];
        g += dot(float4(wg[k]), yv);
        f += dot(float4(wf[k]), yv);
    }
    const int64_t idx = (int64_t) t * a.ne01 + row;
    const float cur = xb[idx];
    xb[idx] = cur - tanh(f) * cur + tanh(g) * msg[idx];
}

// High-occupancy Q8_0 ctrl_down (ne00=4608, ne01=64 -> NR0=1, NSG=4 -> 64 SGs/ctrl, 100% lane util!)
kernel void ink_ctrl_down_q8_0(
        constant ink_ctrl_down_args & a [[buffer(0)]],
        device const char *  w          [[buffer(1)]],
        device const float * x          [[buffer(2)]],
        device float *       dst        [[buffer(3)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int row = (int) tgpig * (int) nsg + (int) sgitg;
    if (row >= a.ne01) return;
    const int nb = a.ne00 / QK8_0;
    device const block_q8_0 * ax = (device const block_q8_0 *)(w + (uint64_t) row * a.nb01);
    const short ix = tiisg >> 1;      // 0..15 (16 blocks/iter)
    const short il = (tiisg & 1) * 16; // 0 or 16
    float sumf = 0.0f;
    for (int ib = ix; ib < nb; ib += 16) {
        device const block_q8_0 * b = ax + ib;
        device const uint16_t * qp = (device const uint16_t *)(b->qs + il);
        device const float4 * y4 = (device const float4 *)(x + ib * QK8_0 + il);
        const char4 q0 = as_type<char4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
        const char4 q1 = as_type<char4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
        const char4 q2 = as_type<char4>((uint32_t) qp[4] | ((uint32_t) qp[5] << 16));
        const char4 q3 = as_type<char4>((uint32_t) qp[6] | ((uint32_t) qp[7] << 16));
        const float acc = dot(y4[0], float4(q0)) + dot(y4[1], float4(q1))
                        + dot(y4[2], float4(q2)) + dot(y4[3], float4(q3));
        sumf += float(b->d) * acc;
    }
    const float tot = simd_sum(sumf);
    if (tiisg == 0) dst[row] = tot;
}

inline float ink_dot_q8_0_64(device const block_q8_0 * b, threadgroup const float4 * y4) {
    float tot = 0.0f;
    for (int ib = 0; ib < 2; ++ib) {
        device const uint16_t * qp = (device const uint16_t *) b[ib].qs;
        float s = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const char4 q = as_type<char4>((uint32_t) qp[2 * k] | ((uint32_t) qp[2 * k + 1] << 16));
            s += dot(y4[ib * 8 + k], float4(q));
        }
        tot += float(b[ib].d) * s;
    }
    return tot;
}

kernel void ink_ctrl_up_mix_q8_0(
        constant ink_ctrl_up_args & a [[buffer(0)]],
        device const char *  w_gain   [[buffer(1)]],
        device const char *  w_forget [[buffer(2)]],
        device const float * gd       [[buffer(3)]],
        device const float * msg      [[buffer(4)]],
        device float *       xb       [[buffer(5)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_gd[64];
    const int t = (int) tg.y;
    if (tid < 64) sh_gd[tid] = gd[(int64_t) t * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row = (int) tg.x * 256 + (int) tid;
    if (row >= a.ne01) return;
    threadgroup const float4 * y4 = (threadgroup const float4 *) sh_gd;
    const float g = ink_dot_q8_0_64((device const block_q8_0 *)(w_gain   + (uint64_t) row * a.nb01), y4);
    const float f = ink_dot_q8_0_64((device const block_q8_0 *)(w_forget + (uint64_t) row * a.nb01), y4);
    const int64_t idx = (int64_t) t * a.ne01 + row;
    const float cur = xb[idx];
    xb[idx] = cur - tanh(f) * cur + tanh(g) * msg[idx];
}

// Fused multi-output Q4_0 / Q4_K mat-vec for QKV + gate + rel (T=1, 1 dispatch instead of 3-5, zero extra RAM!)
struct ink_qgr_args {
    int32_t  ne00;
    int32_t  n0, n1, n2, n3, n4;
    uint64_t nb01;
    uint64_t off0, off1, off2, off3, off4;
};

kernel void ink_mv_q4_0_qgr(
        constant ink_qgr_args & a [[buffer(0)]],
        device const char *  res  [[buffer(1)]],
        device const float * x    [[buffer(2)]],
        device float *       d0   [[buffer(3)]],
        device float *       d1   [[buffer(4)]],
        device float *       d2   [[buffer(5)]],
        device float *       d3   [[buffer(6)]],
        device float *       d4   [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr short NR0 = 4;
    const int r_glob = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR0;
    uint64_t woff; device float * dst; int r0;
    if (r_glob < a.n0)                                        { woff = a.off0; dst = d0; r0 = r_glob; }
    else if (r_glob < a.n0 + a.n1)                            { woff = a.off1; dst = d1; r0 = r_glob - a.n0; }
    else if (r_glob < a.n0 + a.n1 + a.n2)                     { woff = a.off2; dst = d2; r0 = r_glob - a.n0 - a.n1; }
    else if (r_glob < a.n0 + a.n1 + a.n2 + a.n3)              { woff = a.off3; dst = d3; r0 = r_glob - a.n0 - a.n1 - a.n2; }
    else if (r_glob < a.n0 + a.n1 + a.n2 + a.n3 + a.n4)       { woff = a.off4; dst = d4; r0 = r_glob - a.n0 - a.n1 - a.n2 - a.n3; }
    else return;

    const int nb = a.ne00 / QK4_0;
    device const char * base = res + woff + (uint64_t) r0 * a.nb01;
    device const block_q4_0 * ax[NR0];
    for (int r = 0; r < NR0; ++r) ax[r] = (device const block_q4_0 *)(base + (uint64_t) r * a.nb01);

    const short ix = tiisg / 2;
    const short il = (tiisg % 2) * 8;
    float sumf[NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib = ix; ib < nb; ib += 16) {
        device const float * yb = x + ib * QK4_0 + il;
        float yl[16];
        float sumy0 = 0.f, sumy1 = 0.f;
        for (short i = 0; i < 8; i += 2) {
            sumy0 += yb[i + 0] + yb[i + 1];
            yl[i + 0] = yb[i + 0];
            yl[i + 1] = yb[i + 1] * (1.f / 256.f);
            sumy1 += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16] * (1.f / 16.f);
            yl[i + 9] = yb[i + 17] * (1.f / 4096.f);
        }
        const float sumy = sumy0 + sumy1;
        for (short r = 0; r < NR0; ++r) sumf[r] += block_q_n_dot_y(ax[r] + ib, sumy, yl, il);
    }
    for (int r = 0; r < NR0; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (tiisg == 0) dst[r0 + r] = tot;
    }
}

kernel void ink_mv_q4_K_qgr(
        constant ink_qgr_args & a [[buffer(0)]],
        device const char *  res  [[buffer(1)]],
        device const float * y    [[buffer(2)]],
        device float *       d0   [[buffer(3)]],
        device float *       d1   [[buffer(4)]],
        device float *       d2   [[buffer(5)]],
        device float *       d3   [[buffer(6)]],
        device float *       d4   [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr short NR0 = 2;
    const int r_glob = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR0;
    uint64_t woff; device float * dst; int r0;
    if (r_glob < a.n0)                                        { woff = a.off0; dst = d0; r0 = r_glob; }
    else if (r_glob < a.n0 + a.n1)                            { woff = a.off1; dst = d1; r0 = r_glob - a.n0; }
    else if (r_glob < a.n0 + a.n1 + a.n2)                     { woff = a.off2; dst = d2; r0 = r_glob - a.n0 - a.n1; }
    else if (r_glob < a.n0 + a.n1 + a.n2 + a.n3)              { woff = a.off3; dst = d3; r0 = r_glob - a.n0 - a.n1 - a.n2; }
    else if (r_glob < a.n0 + a.n1 + a.n2 + a.n3 + a.n4)       { woff = a.off4; dst = d4; r0 = r_glob - a.n0 - a.n1 - a.n2 - a.n3; }
    else return;

    constexpr uint16_t kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    const short ix = tiisg / 8, it = tiisg % 8, iq = it / 4, ir = it % 4;
    const int nb = a.ne00 / QK_K;
    device const block_q4_K * x = (device const block_q4_K *)(res + woff + (uint64_t) r0 * a.nb01);
    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;
    float yl[16], yh[16];
    float sumf[NR0] = {0.f, 0.f};

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        device const uint16_t * sc = (device const uint16_t *) x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *) x[ib].qs + 16 * iq + 4 * ir;
        device const half * dh = &x[ib].d;
        for (short row = 0; row < NR0; ++row) {
            const uint16_t s01 = sc[0] & kmask1;
            const uint16_t s23 = sc[2] & kmask1;
            const uint16_t s45 = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            const uint16_t s67 = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            device const uint16_t * q2 = q1 + 32;
            float4 acc1 = {0.f, 0.f, 0.f, 0.f}, acc2 = {0.f, 0.f, 0.f, 0.f};
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
            }
            sumf[row] += float(dh[0]) * ((acc1[0] + (1.f / 256.f) * acc1[1]) * float(s01 & 0xFFu)
                                       + (acc1[2] + (1.f / 256.f) * acc1[3]) * float(s01 >> 8) * (1.f / 16.f)
                                       + (acc2[0] + (1.f / 256.f) * acc2[1]) * float(s45 & 0xFFu)
                                       + (acc2[2] + (1.f / 256.f) * acc2[3]) * float(s45 >> 8) * (1.f / 16.f))
                       - float(dh[1]) * (sumy[0] * float(s23 & 0xFFu) + sumy[1] * float(s23 >> 8)
                                       + sumy[2] * float(s67 & 0xFFu) + sumy[3] * float(s67 >> 8));
            q1 += a.nb01 / 2; sc += a.nb01 / 2; dh += a.nb01 / 2;
        }
        y4 += 4 * QK_K;
    }
    for (int r = 0; r < NR0; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (tiisg == 0) dst[r0 + r] = tot;
    }
}

// ---------------------------------------------------------------- depth mix

struct ink_mix_args { int32_t n_states; int32_t n_embd; int32_t n_query; float scale; int32_t T; int32_t ub; };

// arena row r, token t at (r*ub + t)*n_embd (already RMS-normalized); out [q][T][n_embd]; grid (q, t)
// Vectorized float4 + single-barrier all-states reduction
kernel void ink_mix(
        constant ink_mix_args & a [[buffer(0)]],
        device const float * arena [[buffer(1)]],
        device const int32_t * idx [[buffer(2)]],
        device const float * query [[buffer(3)]],
        device float *       out   [[buffer(4)]],
        uint2 tg    [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        uint2  ntg2 [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[16 * 8];   // [state][sg] for up to 8 simdgroups (256 threads)
    threadgroup float ew[16];
    const int q = tg.x, t = tg.y;
    const ushort ntg = ntg2.x;
    const ushort nsg = (ntg + 31) / 32;
    const int n4 = a.n_embd >> 2;
    device const float4 * qv4 = (device const float4 *)(query + (int64_t) q * a.n_embd);

    float d[16];
    for (int s = 0; s < a.n_states; ++s) d[s] = 0.0f;
    for (int i = tid; i < n4; i += ntg) {
        const float4 q4 = qv4[i];
        for (int s = 0; s < a.n_states; ++s) {
            device const float4 * st4 = (device const float4 *)(arena + ((int64_t) idx[s] * a.ub + t) * a.n_embd);
            d[s] += dot(st4[i], q4);
        }
    }
    for (int s = 0; s < a.n_states; ++s) {
        const float sd = simd_sum(d[s]);
        if (tiisg == 0) sh[s * 8 + sgitg] = sd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg < (ushort) a.n_states) {
        float tot = 0.0f;
        for (ushort g = 0; g < nsg; ++g) tot += sh[tiisg * 8 + g];
        ew[tiisg] = tot * a.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -INFINITY;
    for (int s = 0; s < a.n_states; ++s) m = max(m, ew[s]);
    float z = 0.0f, e[16];
    for (int s = 0; s < a.n_states; ++s) { e[s] = exp(ew[s] - m); z += e[s]; }
    const float inv_z = 1.0f / z;
    for (int s = 0; s < a.n_states; ++s) e[s] *= inv_z;

    device float4 * o4 = (device float4 *)(out + ((int64_t) q * a.T + t) * a.n_embd);
    for (int i = tid; i < n4; i += ntg) {
        float4 acc = 0.0f;
        for (int s = 0; s < a.n_states; ++s) {
            device const float4 * st4 = (device const float4 *)(arena + ((int64_t) idx[s] * a.ub + t) * a.n_embd);
            acc += e[s] * st4[i];
        }
        o4[i] = acc;
    }
}

// ---------------------------------------------------------------- KV + attention

struct ink_kv_args { int32_t width; int32_t cell0; int32_t ring; int32_t T; };

// K/V rows for tokens t at cell (cell0 + t) % ring (ring = 0: cell0 + t)
kernel void ink_kv_store(
        constant ink_kv_args & a [[buffer(0)]],
        device const float * K  [[buffer(1)]],
        device const float * V  [[buffer(2)]],
        device half *        kc [[buffer(3)]],
        device half *        vc [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int i = gid.x, t = gid.y;
    if (i >= a.width || t >= a.T) return;
    const int cell = a.ring > 0 ? (a.cell0 + t) % a.ring : a.cell0 + t;
    kc[(int64_t) cell * a.width + i] = (half) K[(int64_t) t * a.width + i];
    vc[(int64_t) cell * a.width + i] = (half) V[(int64_t) t * a.width + i];
}

// Q8_0 (group-32) KV store: grid (width/32, T, 1), threads (32, 1, 1)
kernel void ink_kv_store_q8(
        constant ink_kv_args & a [[buffer(0)]],
        device const float * K   [[buffer(1)]],
        device const float * V   [[buffer(2)]],
        device char *        kc  [[buffer(3)]],
        device char *        vc  [[buffer(4)]],
        device half *        ks  [[buffer(5)]],
        device half *        vs  [[buffer(6)]],
        uint2  tg    [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int blk = (int) tg.x;
    const int t   = (int) tg.y;
    const int i   = blk * 32 + (int) tiisg;
    if (i >= a.width || t >= a.T) return;
    const int cell  = a.ring > 0 ? (a.cell0 + t) % a.ring : a.cell0 + t;
    const int n_blk = a.width >> 5;
    {
        const float kv = K[(int64_t) t * a.width + i];
        const float amax = simd_max(fabs(kv));
        const float qsc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        kc[(int64_t) cell * a.width + i] = (char) clamp(rint(kv * inv), -127.0f, 127.0f);
        if (tiisg == 0) ks[(int64_t) cell * n_blk + blk] = (half) qsc;
    }
    {
        const float vv = V[(int64_t) t * a.width + i];
        const float amax = simd_max(fabs(vv));
        const float qsc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        vc[(int64_t) cell * a.width + i] = (char) clamp(rint(vv * inv), -127.0f, 127.0f);
        if (tiisg == 0) vs[(int64_t) cell * n_blk + blk] = (half) qsc;
    }
}

struct ink_attn_args {
    int32_t n_head; int32_t n_kv_heads; int32_t head_dim; int32_t n_rel;
    int32_t pos0;     // position of token 0
    int32_t last;     // newest position stored
    int32_t n_cells;  // cells to scan
    int32_t ring;     // 0: cell j holds position j; >0: ring, cell j holds the newest position = j mod ring
    int32_t window;   // visible distances < window (0 = unlimited)
    int32_t extent;   // rel-bias extent; distances >= extent use the zero pad column
    float   scale;    // 1/sqrt(head_dim)
};

// GQA-grouped decode attention: grid (n_kv_heads, token), 8 simdgroups (256 threads -> 64 SGs across M1's 8 cores!);
// handles all 3 Q heads per KV head in one pass (3x less KV DRAM traffic), half4 Q·K dot + 1-exp2 online softmax.
kernel void ink_attn(
        constant ink_attn_args & a [[buffer(0)]],
        device const float * Q    [[buffer(1)]],
        device const half *  kc   [[buffer(2)]],
        device const half *  vc   [[buffer(3)]],
        device const float * R    [[buffer(4)]],
        device const float * relb [[buffer(5)]],
        device const float * sink [[buffer(6)]],
        device float *       out  [[buffer(7)]],
        device const float * gate [[buffer(8)]],
        constant int32_t &   apply_gate [[buffer(9)]],
        uint2 tg     [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup float sh_m[3 * 8], sh_s[3 * 8];
    threadgroup float sh_acc[3 * 8 * 128];
    const int g = tg.x, t = tg.y;
    const int h0 = g * 3;
    const int kvw = a.n_kv_heads * a.head_dim;
    const int p = a.pos0 + t;
    const float LOG2E = 1.4426950408889634f;
    const float sc2 = a.scale * LOG2E;

    const half4 hq0 = half4(*((device const float4 *) (Q + ((int64_t) t * a.n_head + h0 + 0) * a.head_dim) + tiisg) * sc2);
    const half4 hq1 = half4(*((device const float4 *) (Q + ((int64_t) t * a.n_head + h0 + 1) * a.head_dim) + tiisg) * sc2);
    const half4 hq2 = half4(*((device const float4 *) (Q + ((int64_t) t * a.n_head + h0 + 2) * a.head_dim) + tiisg) * sc2);
    const float rr0 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 0) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float rr1 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 1) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float rr2 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 2) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float sk0 = sink[(int64_t) t * a.n_head + h0 + 0] * LOG2E;
    const float sk1 = sink[(int64_t) t * a.n_head + h0 + 1] * LOG2E;
    const float sk2 = sink[(int64_t) t * a.n_head + h0 + 2] * LOG2E;

    const int last_mod = a.ring > 0 ? a.last % a.ring : 0;
    const bool linear = (a.ring == 0 || a.last < a.ring);
    const int j_lo = (linear && a.window > 0) ? max(0, p - a.window + 1) : 0;
    const int j_hi = linear ? min(a.n_cells, p + 1) : a.n_cells;

    float m0 = -INFINITY, s0 = 0.0f; float4 acc0 = 0.0f;
    float m1 = -INFINITY, s1 = 0.0f; float4 acc1 = 0.0f;
    float m2 = -INFINITY, s2 = 0.0f; float4 acc2 = 0.0f;

    device const half * kc_g = kc + g * a.head_dim;
    device const half * vc_g = vc + g * a.head_dim;

    for (int j = j_lo + sgitg; j < j_hi; j += nsg) {
        const int pj = linear ? j : (j <= last_mod ? a.last - (last_mod - j) : a.last - (last_mod + a.ring - j));
        const int d = p - pj;
        if (!linear && (pj < 0 || d < 0 || (a.window > 0 && d >= a.window))) continue;

        const half4  hk = *((device const half4 *) (kc_g + (int64_t) j * kvw) + tiisg);
        const float4 v  = float4(*((device const half4 *) (vc_g + (int64_t) j * kvw) + tiisg));
        const float  rb = (d < a.extent && tiisg < a.n_rel) ? relb[tiisg + a.n_rel * d] : 0.0f;

        {
            const float l = simd_sum(float(dot(hq0, hk)) + rb * rr0) - sk0;
            if (l > m0) {
                const float cprev = exp2(m0 - l);
                acc0 = acc0 * cprev + v; s0 = s0 * cprev + 1.0f; m0 = l;
            } else {
                const float cj = exp2(l - m0);
                acc0 += v * cj; s0 += cj;
            }
        }
        {
            const float l = simd_sum(float(dot(hq1, hk)) + rb * rr1) - sk1;
            if (l > m1) {
                const float cprev = exp2(m1 - l);
                acc1 = acc1 * cprev + v; s1 = s1 * cprev + 1.0f; m1 = l;
            } else {
                const float cj = exp2(l - m1);
                acc1 += v * cj; s1 += cj;
            }
        }
        {
            const float l = simd_sum(float(dot(hq2, hk)) + rb * rr2) - sk2;
            if (l > m2) {
                const float cprev = exp2(m2 - l);
                acc2 = acc2 * cprev + v; s2 = s2 * cprev + 1.0f; m2 = l;
            } else {
                const float cj = exp2(l - m2);
                acc2 += v * cj; s2 += cj;
            }
        }
    }

    if (tiisg == 0) {
        sh_m[0 * 8 + sgitg] = m0; sh_s[0 * 8 + sgitg] = s0;
        sh_m[1 * 8 + sgitg] = m1; sh_s[1 * 8 + sgitg] = s1;
        sh_m[2 * 8 + sgitg] = m2; sh_s[2 * 8 + sgitg] = s2;
    }
    for (int c = 0; c < 4; ++c) {
        sh_acc[(0 * 8 + sgitg) * 128 + tiisg * 4 + c] = acc0[c];
        sh_acc[(1 * 8 + sgitg) * 128 + tiisg * 4 + c] = acc1[c];
        sh_acc[(2 * 8 + sgitg) * 128 + tiisg * 4 + c] = acc2[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg < 3) {
        const int qh = sgitg;
        float M = 0.0f;
        for (int i = 0; i < nsg; ++i) M = max(M, sh_m[qh * 8 + i]);
        float S = exp2(-M);
        float4 A = 0.0f;
        for (int i = 0; i < nsg; ++i) {
            const float c = sh_m[qh * 8 + i] == -INFINITY ? 0.0f : exp2(sh_m[qh * 8 + i] - M);
            S += sh_s[qh * 8 + i] * c;
            A += float4(sh_acc[(qh * 8 + i) * 128 + tiisg * 4 + 0], sh_acc[(qh * 8 + i) * 128 + tiisg * 4 + 1],
                        sh_acc[(qh * 8 + i) * 128 + tiisg * 4 + 2], sh_acc[(qh * 8 + i) * 128 + tiisg * 4 + 3]) * c;
        }
        float4 res = A / S;
        if (apply_gate) {
            const float4 gv = *((device const float4 *)(gate + ((int64_t) t * a.n_head + h0 + qh) * a.head_dim) + tiisg);
            res *= 1.0f / (1.0f + exp(-gv));
        }
        *((device float4 *) (out + ((int64_t) t * a.n_head + h0 + qh) * a.head_dim) + tiisg) = res;
    }
}

// 0-shmem, 0-barrier GQA-3 lockstep prefill attention: grid (n_kv_heads, ceil(T / 4), 1), threads (32, 4, 1).
// Each of the 4 simdgroups owns 1 query token (all 3 GQA Q heads) and steps j in lockstep -> 12x KV L1 reuse, full occupancy!
kernel void ink_attn_prefill(
        constant ink_attn_args & a [[buffer(0)]],
        device const float * Q    [[buffer(1)]],
        device const half *  kc   [[buffer(2)]],
        device const half *  vc   [[buffer(3)]],
        device const float * R    [[buffer(4)]],
        device const float * relb [[buffer(5)]],
        device const float * sink [[buffer(6)]],
        device float *       out  [[buffer(7)]],
        constant int32_t &   T    [[buffer(8)]],
        uint2 tg     [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int g = (int) tg.x;
    const int t = (int) tg.y * 4 + (int) sgitg;
    if (t >= T) return;

    const int h0 = g * 3;
    const int kvw = a.n_kv_heads * a.head_dim;
    const int p = a.pos0 + t;
    const float LOG2E = 1.4426950408889634f;
    const float sc2 = a.scale * LOG2E;

    const half4 hq0 = half4(*((device const float4 *)(Q + ((int64_t) t * a.n_head + h0 + 0) * a.head_dim) + tiisg) * sc2);
    const half4 hq1 = half4(*((device const float4 *)(Q + ((int64_t) t * a.n_head + h0 + 1) * a.head_dim) + tiisg) * sc2);
    const half4 hq2 = half4(*((device const float4 *)(Q + ((int64_t) t * a.n_head + h0 + 2) * a.head_dim) + tiisg) * sc2);
    const float rr0 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 0) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float rr1 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 1) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float rr2 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 2) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float sk0 = sink[(int64_t) t * a.n_head + h0 + 0] * LOG2E;
    const float sk1 = sink[(int64_t) t * a.n_head + h0 + 1] * LOG2E;
    const float sk2 = sink[(int64_t) t * a.n_head + h0 + 2] * LOG2E;

    const int last_mod = a.ring > 0 ? a.last % a.ring : 0;
    const bool linear = (a.ring == 0 || a.last < a.ring);
    const int j_lo = (linear && a.window > 0) ? max(0, p - a.window + 1) : 0;
    const int j_hi = linear ? min(a.n_cells, p + 1) : a.n_cells;

    float m0 = -INFINITY, s0 = 0.0f; float4 acc0 = 0.0f;
    float m1 = -INFINITY, s1 = 0.0f; float4 acc1 = 0.0f;
    float m2 = -INFINITY, s2 = 0.0f; float4 acc2 = 0.0f;

    device const half * kc_g = kc + g * a.head_dim;
    device const half * vc_g = vc + g * a.head_dim;

    for (int j = j_lo; j < j_hi; ++j) {
        const int pj = linear ? j : (j <= last_mod ? a.last - (last_mod - j) : a.last - (last_mod + a.ring - j));
        const int d = p - pj;
        if (!linear && (pj < 0 || d < 0 || (a.window > 0 && d >= a.window))) continue;

        const half4  hk = *((device const half4 *)(kc_g + (int64_t) j * kvw) + tiisg);
        const float4 v  = float4(*((device const half4 *)(vc_g + (int64_t) j * kvw) + tiisg));
        const float  rb = (d < a.extent && tiisg < a.n_rel) ? relb[tiisg + a.n_rel * d] : 0.0f;

        {
            const float l = simd_sum(float(dot(hq0, hk)) + rb * rr0) - sk0;
            if (l > m0) {
                const float cprev = exp2(m0 - l);
                acc0 = acc0 * cprev + v; s0 = s0 * cprev + 1.0f; m0 = l;
            } else {
                const float cj = exp2(l - m0);
                acc0 += v * cj; s0 += cj;
            }
        }
        {
            const float l = simd_sum(float(dot(hq1, hk)) + rb * rr1) - sk1;
            if (l > m1) {
                const float cprev = exp2(m1 - l);
                acc1 = acc1 * cprev + v; s1 = s1 * cprev + 1.0f; m1 = l;
            } else {
                const float cj = exp2(l - m1);
                acc1 += v * cj; s1 += cj;
            }
        }
        {
            const float l = simd_sum(float(dot(hq2, hk)) + rb * rr2) - sk2;
            if (l > m2) {
                const float cprev = exp2(m2 - l);
                acc2 = acc2 * cprev + v; s2 = s2 * cprev + 1.0f; m2 = l;
            } else {
                const float cj = exp2(l - m2);
                acc2 += v * cj; s2 += cj;
            }
        }
    }

    {
        const float M = max(0.0f, m0);
        const float c = m0 == -INFINITY ? 0.0f : exp2(m0 - M);
        *((device float4 *)(out + ((int64_t) t * a.n_head + h0 + 0) * a.head_dim) + tiisg) = (acc0 * c) / (exp2(-M) + s0 * c);
    }
    {
        const float M = max(0.0f, m1);
        const float c = m1 == -INFINITY ? 0.0f : exp2(m1 - M);
        *((device float4 *)(out + ((int64_t) t * a.n_head + h0 + 1) * a.head_dim) + tiisg) = (acc1 * c) / (exp2(-M) + s1 * c);
    }
    {
        const float M = max(0.0f, m2);
        const float c = m2 == -INFINITY ? 0.0f : exp2(m2 - M);
        *((device float4 *)(out + ((int64_t) t * a.n_head + h0 + 2) * a.head_dim) + tiisg) = (acc2 * c) / (exp2(-M) + s2 * c);
    }
}

// FlashAttention-2 prefill kernel using Apple M1 simdgroup_half8x8 / simdgroup_float8x8 matrix hardware!
// Grid: (n_head, ceil(T / 32), 1), threadsPerThreadgroup: (32, 4, 1) -> BQ=32 (8 Q rows/SG), BK=32, D=128.
// Total shmem: ~14.6 KB (< 16 KB -> 2 TGs/core occupancy). 100% FP32 softmax + FP32 output accumulation.
kernel void ink_attn_fa2(
        constant ink_attn_args & a [[buffer(0)]],
        device const float * Q    [[buffer(1)]],
        device const half *  kc   [[buffer(2)]],
        device const half *  vc   [[buffer(3)]],
        device const float * R    [[buffer(4)]],
        device const float * relb [[buffer(5)]],
        device const float * sink [[buffer(6)]],
        device float *       out  [[buffer(7)]],
        constant int32_t &   T    [[buffer(8)]],
        uint2 tg     [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half    sh_kv[32 * 128];     // 8192 B: staged Q, then K, then V
    threadgroup float   sh_s[4 * 8 * 32];    // 4096 B: S[8x32] FP32 scores, aliased for P[8x32] FP16
    threadgroup half    sh_r[32 * 16];       // 1024 B: R[32][16] pre-scaled by LOG2E
    threadgroup float   sh_diag[4 * 64];     // 1024 B: 8x8 diagonal rescale matrix + tail staging
    threadgroup float   sh_sk[32];           //  128 B: sink[32] pre-scaled by LOG2E
    threadgroup int32_t sh_pj[32];           //  128 B: positions of current BK=32 KV block

    const int h = (int) tg.x;
    const int t_base = (int) tg.y * 32;
    const int t_sg = t_base + (int) sgitg * 8;
    const int g = h / (a.n_head / a.n_kv_heads);
    const int kvw = a.n_kv_heads * a.head_dim;
    const float LOG2E = 1.4426950408889634f;
    const float sc2 = a.scale * LOG2E;
    const uint tid = (uint) sgitg * 32u + (uint) tiisg;

    // 1. Stage Q[t_base..t_base+31] (pre-scaled by sc2) into sh_kv, plus R and sink
    for (int r = (int) sgitg; r < 32; r += 4) {
        const int t = t_base + r;
        if (t < T) {
            const float4 qv = *((device const float4 *)(Q + ((int64_t) t * a.n_head + h) * 128) + tiisg) * sc2;
            *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(qv);
            if (tiisg < 16) sh_r[r * 16 + tiisg] = half(R[((int64_t) t * a.n_head + h) * a.n_rel + tiisg] * LOG2E);
            if (tiisg == 0) sh_sk[r] = sink[(int64_t) t * a.n_head + h] * LOG2E;
        } else {
            *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(0.0h);
            if (tiisg < 16) sh_r[r * 16 + tiisg] = 0.0h;
            if (tiisg == 0) sh_sk[r] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load this simdgroup's 8x128 Q tile into 16 simdgroup_half8x8 registers
    simdgroup_half8x8 mq[16];
    for (int d8 = 0; d8 < 16; ++d8) {
        simdgroup_load(mq[d8], sh_kv + (sgitg * 8) * 128 + d8 * 8, 128);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Output accumulators O[8x128] in FP32 + online softmax state for 8 query rows
    simdgroup_float8x8 mo[16];
    for (int d8 = 0; d8 < 16; ++d8) mo[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m[8], s[8];
    for (int r = 0; r < 8; ++r) { m[r] = -INFINITY; s[r] = 0.0f; }

    threadgroup float * sh_s_sg = sh_s + (int) sgitg * (8 * 32);
    threadgroup half  * sh_p_sg = (threadgroup half *) sh_s_sg;
    threadgroup float * sh_d_sg = sh_diag + (int) sgitg * 64;

    const int last_mod = a.ring > 0 ? a.last % a.ring : 0;
    const bool linear = (a.ring == 0 || a.last < a.ring);
    const int p_min = a.pos0 + t_base;
    const int p_max = a.pos0 + min(T - 1, t_base + 31);
    const int j_start = (linear && a.window > 0) ? max(0, (p_min - a.window + 1) & ~31) : 0;
    const int j_end   = linear ? min(a.n_cells, p_max + 1) : a.n_cells;

    device const half * kc_g = kc + g * 128;
    device const half * vc_g = vc + g * 128;

    for (int jb = j_start; jb < j_end; jb += 32) {
        const int bk = min(32, j_end - jb);

        // 2. Cooperative load K[jb..jb+bk-1] into sh_kv
        for (int r = (int) sgitg; r < 32; r += 4) {
            if (r < bk) {
                const int j = jb + r;
                if (tiisg == 0) {
                    sh_pj[r] = linear ? j : (j <= last_mod ? a.last - (last_mod - j) : a.last - (last_mod + a.ring - j));
                }
                *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = *((device const half4 *)(kc_g + (int64_t) j * kvw) + tiisg);
            } else {
                if (tiisg == 0) sh_pj[r] = -1;
                *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Matrix multiply S[8x32] = Q[8x128] @ K[32x128]^T on simdgroup_matrix hardware
        simdgroup_float8x8 ms[4];
        for (int c8 = 0; c8 < 4; ++c8) ms[c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int d8 = 0; d8 < 16; ++d8) {
            for (int c8 = 0; c8 < 4; ++c8) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sh_kv + (c8 * 8) * 128 + d8 * 8, 128, 0, true);
                simdgroup_multiply_accumulate(ms[c8], mq[d8], mk, ms[c8]);
            }
        }
        for (int c8 = 0; c8 < 4; ++c8) simdgroup_store(ms[c8], sh_s_sg + c8 * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Add relative bias + sink + causal/SWA mask + online softmax (lane tiisg owns KV column c = tiisg)
        const int c = (int) tiisg;
        const int pj = (c < bk) ? sh_pj[c] : -1;
        half  p_reg[8];
        float cprev[8];
        bool any_rescale = false;
        bool any_valid = false;
        for (int r = 0; r < 8; ++r) {
            const int t = t_sg + r;
            const int d = (t < T && pj >= 0) ? (a.pos0 + t - pj) : -1;
            float l = -INFINITY;
            if (t < T && c < bk && pj >= 0 && d >= 0 && (a.window == 0 || d < a.window)) {
                float b = 0.0f;
                if (d < a.extent) {
                    device const float4 * rb4 = (device const float4 *)(relb + a.n_rel * d);
                    threadgroup const half4 * rh4 = (threadgroup const half4 *)(sh_r + ((int) sgitg * 8 + r) * 16);
                    b = dot(rb4[0], float4(rh4[0])) + dot(rb4[1], float4(rh4[1]))
                      + dot(rb4[2], float4(rh4[2])) + dot(rb4[3], float4(rh4[3]));
                }
                l = sh_s_sg[r * 32 + c] + b - sh_sk[(int) sgitg * 8 + r];
            }
            const float rmax = simd_max(l);
            if (rmax == -INFINITY) {
                cprev[r] = 1.0f;
                p_reg[r] = 0.0h;
            } else {
                any_valid = true;
                const float mn = max(m[r], rmax);
                const float cp = (m[r] == -INFINITY) ? 0.0f : exp2(m[r] - mn);
                if (cp != 1.0f) any_rescale = true;
                cprev[r] = cp;
                const float pv = (l == -INFINITY) ? 0.0f : exp2(l - mn);
                s[r] = s[r] * cp + simd_sum(pv);
                m[r] = mn;
                p_reg[r] = half(pv);
            }
        }

        // Write P[8x32] (half) into aliased sh_p_sg AFTER reading all of sh_s_sg
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) sh_p_sg[r * 32 + c] = p_reg[r];

        // Rescale O accumulators if any row increased its running max
        if (any_rescale) {
            for (int idx = c; idx < 64; idx += 32) {
                const int rr = idx >> 3, cc = idx & 7;
                sh_d_sg[idx] = (rr == cc) ? cprev[rr] : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 md;
            simdgroup_load(md, sh_d_sg, 8);
            for (int d8 = 0; d8 < 16; ++d8) simdgroup_multiply(mo[d8], md, mo[d8]);
        }

        // 5. Cooperative load V[jb..jb+bk-1] into sh_kv (reusing K staging!)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = (int) sgitg; r < 32; r += 4) {
            if (r < bk) {
                const int j = jb + r;
                *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = *((device const half4 *)(vc_g + (int64_t) j * kvw) + tiisg);
            } else {
                *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Matrix multiply O[8x128] += P[8x32] @ V[32x128] on simdgroup_matrix hardware
        if (any_valid) {
            simdgroup_half8x8 mp[4];
            for (int c8 = 0; c8 < 4; ++c8) simdgroup_load(mp[c8], sh_p_sg + c8 * 8, 32);
            for (int d8 = 0; d8 < 16; ++d8) {
                for (int c8 = 0; c8 < 4; ++c8) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, sh_kv + (c8 * 8) * 128 + d8 * 8, 128);
                    simdgroup_multiply_accumulate(mo[d8], mp[c8], mv, mo[d8]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Final normalization (with sink = exp2(0)) and store to out[T][n_head][128]
    if (t_sg >= T) return;
    {
        float inv_s[8];
        for (int r = 0; r < 8; ++r) {
            const float M = max(0.0f, m[r]);
            const float c = (m[r] == -INFINITY) ? 0.0f : exp2(m[r] - M);
            inv_s[r] = c / (exp2(-M) + s[r] * c);
        }
        for (int idx = (int) tiisg; idx < 64; idx += 32) {
            const int rr = idx >> 3, cc = idx & 7;
            sh_d_sg[idx] = (rr == cc) ? inv_s[rr] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 md;
        simdgroup_load(md, sh_d_sg, 8);
        for (int d8 = 0; d8 < 16; ++d8) simdgroup_multiply(mo[d8], md, mo[d8]);
    }

    const uint64_t out_stride = (uint64_t) a.n_head * 128u;
    if (t_sg + 8 <= T) {
        device float * obase = out + ((int64_t) t_sg * a.n_head + h) * 128;
        for (int d8 = 0; d8 < 16; ++d8) simdgroup_store(mo[d8], obase + d8 * 8, out_stride);
    } else {
        const int valid_r = T - t_sg;
        for (int d8 = 0; d8 < 16; ++d8) {
            simdgroup_store(mo[d8], sh_d_sg, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int idx = (int) tiisg; idx < valid_r * 8; idx += 32) {
                const int rr = idx >> 3, cc = idx & 7;
                out[((int64_t)(t_sg + rr) * a.n_head + h) * 128 + d8 * 8 + cc] = sh_d_sg[idx];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    (void) tid;
}

// Q8_0 (group-32) GQA-grouped decode attention (2x less KV DRAM traffic)
kernel void ink_attn_q8(
        constant ink_attn_args & a [[buffer(0)]],
        device const float * Q    [[buffer(1)]],
        device const char *  kc   [[buffer(2)]],
        device const char *  vc   [[buffer(3)]],
        device const float * R    [[buffer(4)]],
        device const float * relb [[buffer(5)]],
        device const float * sink [[buffer(6)]],
        device float *       out  [[buffer(7)]],
        device const float * gate [[buffer(8)]],
        constant int32_t &   apply_gate [[buffer(9)]],
        device const half *  ks   [[buffer(10)]],
        device const half *  vs   [[buffer(11)]],
        uint2 tg     [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup float sh_m[3 * 8], sh_s[3 * 8];
    threadgroup float sh_acc[3 * 8 * 128];
    const int g = tg.x, t = tg.y;
    const int h0 = g * 3;
    const int kvw = a.n_kv_heads * a.head_dim;
    const int ksw = a.n_kv_heads * 4;
    const int sb  = g * 4 + (tiisg >> 3);
    const int p = a.pos0 + t;
    const float LOG2E = 1.4426950408889634f;
    const float sc2 = a.scale * LOG2E;

    const half4 hq0 = half4(*((device const float4 *) (Q + ((int64_t) t * a.n_head + h0 + 0) * a.head_dim) + tiisg) * sc2);
    const half4 hq1 = half4(*((device const float4 *) (Q + ((int64_t) t * a.n_head + h0 + 1) * a.head_dim) + tiisg) * sc2);
    const half4 hq2 = half4(*((device const float4 *) (Q + ((int64_t) t * a.n_head + h0 + 2) * a.head_dim) + tiisg) * sc2);
    const float rr0 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 0) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float rr1 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 1) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float rr2 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 2) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float sk0 = sink[(int64_t) t * a.n_head + h0 + 0] * LOG2E;
    const float sk1 = sink[(int64_t) t * a.n_head + h0 + 1] * LOG2E;
    const float sk2 = sink[(int64_t) t * a.n_head + h0 + 2] * LOG2E;

    const int last_mod = a.ring > 0 ? a.last % a.ring : 0;
    const bool linear = (a.ring == 0 || a.last < a.ring);
    const int j_lo = (linear && a.window > 0) ? max(0, p - a.window + 1) : 0;
    const int j_hi = linear ? min(a.n_cells, p + 1) : a.n_cells;

    float m0 = -INFINITY, s0 = 0.0f; float4 acc0 = 0.0f;
    float m1 = -INFINITY, s1 = 0.0f; float4 acc1 = 0.0f;
    float m2 = -INFINITY, s2 = 0.0f; float4 acc2 = 0.0f;

    device const char * kc_g = kc + g * a.head_dim;
    device const char * vc_g = vc + g * a.head_dim;

    for (int j = j_lo + sgitg; j < j_hi; j += nsg) {
        const int pj = linear ? j : (j <= last_mod ? a.last - (last_mod - j) : a.last - (last_mod + a.ring - j));
        const int d = p - pj;
        if (!linear && (pj < 0 || d < 0 || (a.window > 0 && d >= a.window))) continue;

        const int64_t soff = (int64_t) j * ksw + sb;
        const half4  hk = half4(*((device const char4 *) (kc_g + (int64_t) j * kvw) + tiisg)) * ks[soff];
        const float4 v  = float4(*((device const char4 *) (vc_g + (int64_t) j * kvw) + tiisg)) * float(vs[soff]);
        const float  rb = (d < a.extent && tiisg < a.n_rel) ? relb[tiisg + a.n_rel * d] : 0.0f;

        {
            const float l = simd_sum(float(dot(hq0, hk)) + rb * rr0) - sk0;
            if (l > m0) {
                const float cprev = exp2(m0 - l);
                acc0 = acc0 * cprev + v; s0 = s0 * cprev + 1.0f; m0 = l;
            } else {
                const float cj = exp2(l - m0);
                acc0 += v * cj; s0 += cj;
            }
        }
        {
            const float l = simd_sum(float(dot(hq1, hk)) + rb * rr1) - sk1;
            if (l > m1) {
                const float cprev = exp2(m1 - l);
                acc1 = acc1 * cprev + v; s1 = s1 * cprev + 1.0f; m1 = l;
            } else {
                const float cj = exp2(l - m1);
                acc1 += v * cj; s1 += cj;
            }
        }
        {
            const float l = simd_sum(float(dot(hq2, hk)) + rb * rr2) - sk2;
            if (l > m2) {
                const float cprev = exp2(m2 - l);
                acc2 = acc2 * cprev + v; s2 = s2 * cprev + 1.0f; m2 = l;
            } else {
                const float cj = exp2(l - m2);
                acc2 += v * cj; s2 += cj;
            }
        }
    }

    if (tiisg == 0) {
        sh_m[0 * 8 + sgitg] = m0; sh_s[0 * 8 + sgitg] = s0;
        sh_m[1 * 8 + sgitg] = m1; sh_s[1 * 8 + sgitg] = s1;
        sh_m[2 * 8 + sgitg] = m2; sh_s[2 * 8 + sgitg] = s2;
    }
    for (int c = 0; c < 4; ++c) {
        sh_acc[(0 * 8 + sgitg) * 128 + tiisg * 4 + c] = acc0[c];
        sh_acc[(1 * 8 + sgitg) * 128 + tiisg * 4 + c] = acc1[c];
        sh_acc[(2 * 8 + sgitg) * 128 + tiisg * 4 + c] = acc2[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg < 3) {
        const int qh = sgitg;
        float M = 0.0f;
        for (int i = 0; i < nsg; ++i) M = max(M, sh_m[qh * 8 + i]);
        float S = exp2(-M);
        float4 A = 0.0f;
        for (int i = 0; i < nsg; ++i) {
            const float c = sh_m[qh * 8 + i] == -INFINITY ? 0.0f : exp2(sh_m[qh * 8 + i] - M);
            S += sh_s[qh * 8 + i] * c;
            A += float4(sh_acc[(qh * 8 + i) * 128 + tiisg * 4 + 0], sh_acc[(qh * 8 + i) * 128 + tiisg * 4 + 1],
                        sh_acc[(qh * 8 + i) * 128 + tiisg * 4 + 2], sh_acc[(qh * 8 + i) * 128 + tiisg * 4 + 3]) * c;
        }
        float4 res = A / S;
        if (apply_gate) {
            const float4 gv = *((device const float4 *)(gate + ((int64_t) t * a.n_head + h0 + qh) * a.head_dim) + tiisg);
            res *= 1.0f / (1.0f + exp(-gv));
        }
        *((device float4 *) (out + ((int64_t) t * a.n_head + h0 + qh) * a.head_dim) + tiisg) = res;
    }
}

// Q8_0 (group-32) GQA-3 lockstep prefill attention
kernel void ink_attn_prefill_q8(
        constant ink_attn_args & a [[buffer(0)]],
        device const float * Q    [[buffer(1)]],
        device const char *  kc   [[buffer(2)]],
        device const char *  vc   [[buffer(3)]],
        device const float * R    [[buffer(4)]],
        device const float * relb [[buffer(5)]],
        device const float * sink [[buffer(6)]],
        device float *       out  [[buffer(7)]],
        constant int32_t &   T    [[buffer(8)]],
        device const half *  ks   [[buffer(9)]],
        device const half *  vs   [[buffer(10)]],
        uint2 tg     [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int g = (int) tg.x;
    const int t = (int) tg.y * 4 + (int) sgitg;
    if (t >= T) return;

    const int h0 = g * 3;
    const int kvw = a.n_kv_heads * a.head_dim;
    const int ksw = a.n_kv_heads * 4;
    const int sb  = g * 4 + (tiisg >> 3);
    const int p = a.pos0 + t;
    const float LOG2E = 1.4426950408889634f;
    const float sc2 = a.scale * LOG2E;

    const half4 hq0 = half4(*((device const float4 *)(Q + ((int64_t) t * a.n_head + h0 + 0) * a.head_dim) + tiisg) * sc2);
    const half4 hq1 = half4(*((device const float4 *)(Q + ((int64_t) t * a.n_head + h0 + 1) * a.head_dim) + tiisg) * sc2);
    const half4 hq2 = half4(*((device const float4 *)(Q + ((int64_t) t * a.n_head + h0 + 2) * a.head_dim) + tiisg) * sc2);
    const float rr0 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 0) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float rr1 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 1) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float rr2 = tiisg < a.n_rel ? R[((int64_t) t * a.n_head + h0 + 2) * a.n_rel + tiisg] * LOG2E : 0.0f;
    const float sk0 = sink[(int64_t) t * a.n_head + h0 + 0] * LOG2E;
    const float sk1 = sink[(int64_t) t * a.n_head + h0 + 1] * LOG2E;
    const float sk2 = sink[(int64_t) t * a.n_head + h0 + 2] * LOG2E;

    const int last_mod = a.ring > 0 ? a.last % a.ring : 0;
    const bool linear = (a.ring == 0 || a.last < a.ring);
    const int j_lo = (linear && a.window > 0) ? max(0, p - a.window + 1) : 0;
    const int j_hi = linear ? min(a.n_cells, p + 1) : a.n_cells;

    float m0 = -INFINITY, s0 = 0.0f; float4 acc0 = 0.0f;
    float m1 = -INFINITY, s1 = 0.0f; float4 acc1 = 0.0f;
    float m2 = -INFINITY, s2 = 0.0f; float4 acc2 = 0.0f;

    device const char * kc_g = kc + g * a.head_dim;
    device const char * vc_g = vc + g * a.head_dim;

    for (int j = j_lo; j < j_hi; ++j) {
        const int pj = linear ? j : (j <= last_mod ? a.last - (last_mod - j) : a.last - (last_mod + a.ring - j));
        const int d = p - pj;
        if (!linear && (pj < 0 || d < 0 || (a.window > 0 && d >= a.window))) continue;

        const int64_t soff = (int64_t) j * ksw + sb;
        const half4  hk = half4(*((device const char4 *)(kc_g + (int64_t) j * kvw) + tiisg)) * ks[soff];
        const float4 v  = float4(*((device const char4 *)(vc_g + (int64_t) j * kvw) + tiisg)) * float(vs[soff]);
        const float  rb = (d < a.extent && tiisg < a.n_rel) ? relb[tiisg + a.n_rel * d] : 0.0f;

        {
            const float l = simd_sum(float(dot(hq0, hk)) + rb * rr0) - sk0;
            if (l > m0) {
                const float cprev = exp2(m0 - l);
                acc0 = acc0 * cprev + v; s0 = s0 * cprev + 1.0f; m0 = l;
            } else {
                const float cj = exp2(l - m0);
                acc0 += v * cj; s0 += cj;
            }
        }
        {
            const float l = simd_sum(float(dot(hq1, hk)) + rb * rr1) - sk1;
            if (l > m1) {
                const float cprev = exp2(m1 - l);
                acc1 = acc1 * cprev + v; s1 = s1 * cprev + 1.0f; m1 = l;
            } else {
                const float cj = exp2(l - m1);
                acc1 += v * cj; s1 += cj;
            }
        }
        {
            const float l = simd_sum(float(dot(hq2, hk)) + rb * rr2) - sk2;
            if (l > m2) {
                const float cprev = exp2(m2 - l);
                acc2 = acc2 * cprev + v; s2 = s2 * cprev + 1.0f; m2 = l;
            } else {
                const float cj = exp2(l - m2);
                acc2 += v * cj; s2 += cj;
            }
        }
    }

    {
        const float M = max(0.0f, m0);
        const float c = m0 == -INFINITY ? 0.0f : exp2(m0 - M);
        *((device float4 *)(out + ((int64_t) t * a.n_head + h0 + 0) * a.head_dim) + tiisg) = (acc0 * c) / (exp2(-M) + s0 * c);
    }
    {
        const float M = max(0.0f, m1);
        const float c = m1 == -INFINITY ? 0.0f : exp2(m1 - M);
        *((device float4 *)(out + ((int64_t) t * a.n_head + h0 + 1) * a.head_dim) + tiisg) = (acc1 * c) / (exp2(-M) + s1 * c);
    }
    {
        const float M = max(0.0f, m2);
        const float c = m2 == -INFINITY ? 0.0f : exp2(m2 - M);
        *((device float4 *)(out + ((int64_t) t * a.n_head + h0 + 2) * a.head_dim) + tiisg) = (acc2 * c) / (exp2(-M) + s2 * c);
    }
}

// Q8_0 (group-32) FlashAttention-2 prefill kernel (dequant K/V to half4 on cooperative shmem load)
kernel void ink_attn_fa2_q8(
        constant ink_attn_args & a [[buffer(0)]],
        device const float * Q    [[buffer(1)]],
        device const char *  kc   [[buffer(2)]],
        device const char *  vc   [[buffer(3)]],
        device const float * R    [[buffer(4)]],
        device const float * relb [[buffer(5)]],
        device const float * sink [[buffer(6)]],
        device float *       out  [[buffer(7)]],
        constant int32_t &   T    [[buffer(8)]],
        device const half *  ks   [[buffer(9)]],
        device const half *  vs   [[buffer(10)]],
        uint2 tg     [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half    sh_kv[32 * 128];
    threadgroup float   sh_s[4 * 8 * 32];
    threadgroup half    sh_r[32 * 16];
    threadgroup float   sh_diag[4 * 64];
    threadgroup float   sh_sk[32];
    threadgroup int32_t sh_pj[32];

    const int h = (int) tg.x;
    const int t_base = (int) tg.y * 32;
    const int t_sg = t_base + (int) sgitg * 8;
    const int g = h / (a.n_head / a.n_kv_heads);
    const int kvw = a.n_kv_heads * a.head_dim;
    const int ksw = a.n_kv_heads * 4;
    const int sb  = g * 4 + (tiisg >> 3);
    const float LOG2E = 1.4426950408889634f;
    const float sc2 = a.scale * LOG2E;
    const uint tid = (uint) sgitg * 32u + (uint) tiisg;

    for (int r = (int) sgitg; r < 32; r += 4) {
        const int t = t_base + r;
        if (t < T) {
            const float4 qv = *((device const float4 *)(Q + ((int64_t) t * a.n_head + h) * 128) + tiisg) * sc2;
            *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(qv);
            if (tiisg < 16) sh_r[r * 16 + tiisg] = half(R[((int64_t) t * a.n_head + h) * a.n_rel + tiisg] * LOG2E);
            if (tiisg == 0) sh_sk[r] = sink[(int64_t) t * a.n_head + h] * LOG2E;
        } else {
            *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(0.0h);
            if (tiisg < 16) sh_r[r * 16 + tiisg] = 0.0h;
            if (tiisg == 0) sh_sk[r] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 mq[16];
    for (int d8 = 0; d8 < 16; ++d8) {
        simdgroup_load(mq[d8], sh_kv + (sgitg * 8) * 128 + d8 * 8, 128);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mo[16];
    for (int d8 = 0; d8 < 16; ++d8) mo[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m[8], s[8];
    for (int r = 0; r < 8; ++r) { m[r] = -INFINITY; s[r] = 0.0f; }

    threadgroup float * sh_s_sg = sh_s + (int) sgitg * (8 * 32);
    threadgroup half  * sh_p_sg = (threadgroup half *) sh_s_sg;
    threadgroup float * sh_d_sg = sh_diag + (int) sgitg * 64;

    const int last_mod = a.ring > 0 ? a.last % a.ring : 0;
    const bool linear = (a.ring == 0 || a.last < a.ring);
    const int p_min = a.pos0 + t_base;
    const int p_max = a.pos0 + min(T - 1, t_base + 31);
    const int j_start = (linear && a.window > 0) ? max(0, (p_min - a.window + 1) & ~31) : 0;
    const int j_end   = linear ? min(a.n_cells, p_max + 1) : a.n_cells;

    device const char * kc_g = kc + g * 128;
    device const char * vc_g = vc + g * 128;

    for (int jb = j_start; jb < j_end; jb += 32) {
        const int bk = min(32, j_end - jb);

        for (int r = (int) sgitg; r < 32; r += 4) {
            if (r < bk) {
                const int j = jb + r;
                if (tiisg == 0) {
                    sh_pj[r] = linear ? j : (j <= last_mod ? a.last - (last_mod - j) : a.last - (last_mod + a.ring - j));
                }
                const half sk = ks[(int64_t) j * ksw + sb];
                *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(*((device const char4 *)(kc_g + (int64_t) j * kvw) + tiisg)) * sk;
            } else {
                if (tiisg == 0) sh_pj[r] = -1;
                *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms[4];
        for (int c8 = 0; c8 < 4; ++c8) ms[c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int d8 = 0; d8 < 16; ++d8) {
            for (int c8 = 0; c8 < 4; ++c8) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sh_kv + (c8 * 8) * 128 + d8 * 8, 128, 0, true);
                simdgroup_multiply_accumulate(ms[c8], mq[d8], mk, ms[c8]);
            }
        }
        for (int c8 = 0; c8 < 4; ++c8) simdgroup_store(ms[c8], sh_s_sg + c8 * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const int c = (int) tiisg;
        const int pj = (c < bk) ? sh_pj[c] : -1;
        half  p_reg[8];
        float cprev[8];
        bool any_rescale = false;
        bool any_valid = false;
        for (int r = 0; r < 8; ++r) {
            const int t = t_sg + r;
            const int d = (t < T && pj >= 0) ? (a.pos0 + t - pj) : -1;
            float l = -INFINITY;
            if (t < T && c < bk && pj >= 0 && d >= 0 && (a.window == 0 || d < a.window)) {
                float b = 0.0f;
                if (d < a.extent) {
                    device const float4 * rb4 = (device const float4 *)(relb + a.n_rel * d);
                    threadgroup const half4 * rh4 = (threadgroup const half4 *)(sh_r + ((int) sgitg * 8 + r) * 16);
                    b = dot(rb4[0], float4(rh4[0])) + dot(rb4[1], float4(rh4[1]))
                      + dot(rb4[2], float4(rh4[2])) + dot(rb4[3], float4(rh4[3]));
                }
                l = sh_s_sg[r * 32 + c] + b - sh_sk[(int) sgitg * 8 + r];
            }
            const float rmax = simd_max(l);
            if (rmax == -INFINITY) {
                cprev[r] = 1.0f;
                p_reg[r] = 0.0h;
            } else {
                any_valid = true;
                const float mn = max(m[r], rmax);
                const float cp = (m[r] == -INFINITY) ? 0.0f : exp2(m[r] - mn);
                if (cp != 1.0f) any_rescale = true;
                cprev[r] = cp;
                const float pv = (l == -INFINITY) ? 0.0f : exp2(l - mn);
                s[r] = s[r] * cp + simd_sum(pv);
                m[r] = mn;
                p_reg[r] = half(pv);
            }
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) sh_p_sg[r * 32 + c] = p_reg[r];

        if (any_rescale) {
            for (int idx = c; idx < 64; idx += 32) {
                const int rr = idx >> 3, cc = idx & 7;
                sh_d_sg[idx] = (rr == cc) ? cprev[rr] : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 md;
            simdgroup_load(md, sh_d_sg, 8);
            for (int d8 = 0; d8 < 16; ++d8) simdgroup_multiply(mo[d8], md, mo[d8]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = (int) sgitg; r < 32; r += 4) {
            if (r < bk) {
                const int j = jb + r;
                const half sv = vs[(int64_t) j * ksw + sb];
                *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(*((device const char4 *)(vc_g + (int64_t) j * kvw) + tiisg)) * sv;
            } else {
                *((threadgroup half4 *)(sh_kv + r * 128) + tiisg) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_valid) {
            simdgroup_half8x8 mp[4];
            for (int c8 = 0; c8 < 4; ++c8) simdgroup_load(mp[c8], sh_p_sg + c8 * 8, 32);
            for (int d8 = 0; d8 < 16; ++d8) {
                for (int c8 = 0; c8 < 4; ++c8) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, sh_kv + (c8 * 8) * 128 + d8 * 8, 128);
                    simdgroup_multiply_accumulate(mo[d8], mp[c8], mv, mo[d8]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t_sg >= T) return;
    {
        float inv_s[8];
        for (int r = 0; r < 8; ++r) {
            const float M = max(0.0f, m[r]);
            const float c = (m[r] == -INFINITY) ? 0.0f : exp2(m[r] - M);
            inv_s[r] = c / (exp2(-M) + s[r] * c);
        }
        for (int idx = (int) tiisg; idx < 64; idx += 32) {
            const int rr = idx >> 3, cc = idx & 7;
            sh_d_sg[idx] = (rr == cc) ? inv_s[rr] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 md;
        simdgroup_load(md, sh_d_sg, 8);
        for (int d8 = 0; d8 < 16; ++d8) simdgroup_multiply(mo[d8], md, mo[d8]);
    }

    const uint64_t out_stride = (uint64_t) a.n_head * 128u;
    if (t_sg + 8 <= T) {
        device float * obase = out + ((int64_t) t_sg * a.n_head + h) * 128;
        for (int d8 = 0; d8 < 16; ++d8) simdgroup_store(mo[d8], obase + d8 * 8, out_stride);
    } else {
        const int valid_r = T - t_sg;
        for (int d8 = 0; d8 < 16; ++d8) {
            simdgroup_store(mo[d8], sh_d_sg, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int idx = (int) tiisg; idx < valid_r * 8; idx += 32) {
                const int rr = idx >> 3, cc = idx & 7;
                out[((int64_t)(t_sg + rr) * a.n_head + h) * 128 + d8 * 8 + cc] = sh_d_sg[idx];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    (void) tid;
}

// ---------------------------------------------------------------- MoE

struct ink_situ_args { int32_t n_ff; int32_t n_rows; float beta; float lambda; };

// gu: [row][2*n_ff] (gate | up), sc: per-row gate_up scale; h[row][n_ff] = b*tanh(g/b)*sigmoid(g)*l*tanh(u/l)
kernel void ink_situ(
        constant ink_situ_args & a [[buffer(0)]],
        device const float * gu [[buffer(1)]],
        device const float * sc [[buffer(2)]],
        device float *       hh [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int i = gid.x, e = gid.y;
    if (i >= a.n_ff || e >= a.n_rows) return;
    const float g = gu[(int64_t) e * 2 * a.n_ff + i] * sc[e];
    const float u = gu[(int64_t) e * 2 * a.n_ff + a.n_ff + i] * sc[e];
    hh[(int64_t) e * a.n_ff + i] = a.beta * tanh(g / a.beta) * (1.0f / (1.0f + exp(-g))) * a.lambda * tanh(u / a.lambda);
}

struct ink_gather_args { int32_t n; int32_t n_rows; };

// out[r] = x[src[r]]  (rows of n floats)
kernel void ink_gather(
        constant ink_gather_args & a [[buffer(0)]],
        device const float * x     [[buffer(1)]],
        device const int32_t * src [[buffer(2)]],
        device float *       out   [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int i = gid.x, r = gid.y;
    if (i >= a.n || r >= a.n_rows) return;
    out[(int64_t) r * a.n + i] = x[(int64_t) src[r] * a.n + i];
}

struct ink_reduce_args { int32_t n; int32_t k; int32_t T; };

// out[t] = sum_j wt[t*k + j] * y[rows[t*k + j]]
kernel void ink_moe_reduce(
        constant ink_reduce_args & a [[buffer(0)]],
        device const float * y      [[buffer(1)]],
        device const float * wt     [[buffer(2)]],
        device const int32_t * rows [[buffer(3)]],
        device float *       out    [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int i = gid.x, t = gid.y;
    if (i >= a.n || t >= a.T) return;
    float acc = 0.0f;
    for (int j = 0; j < a.k; ++j) {
        const float w = wt[t * a.k + j];
        if (w != 0.0f) acc += w * y[(int64_t) rows[t * a.k + j] * a.n + i];
    }
    out[(int64_t) t * a.n + i] = acc;
}

// ---------------------------------------------------------------- Fused decode MoE kernels

struct ink_moe_gu_situ_args {
    int32_t  ne00;
    int32_t  n_ff;
    uint64_t nb01;
    uint64_t stride;
    float    beta;
    float    lambda;
};

inline float ink_dot8_signed_h(half4 y0, half4 y1, uint64_t g, uint8_t signs) {
    const uchar4 b0 = as_type<uchar4>(uint(g));
    const uchar4 b1 = as_type<uchar4>(uint(g >> 32));
    const half4 f0 = half4(b0);
    const half4 f1 = half4(b1);
    const half4 s0 = select(f0, -f0, bool4(signs & 1, signs & 2, signs & 4, signs & 8));
    const half4 s1 = select(f1, -f1, bool4(signs & 16, signs & 32, signs & 64, signs & 128));
    return float(dot(y0, s0) + dot(y1, s1));
}

// Fast branchless/select-free 8-element signed dot using ksigns64 (max grid byte = 43 <= 127 -> exact char4 negation!)
inline float ink_dot8_signed_h64(half4 y0, half4 y1, uint64_t g, uint64_t sm) {
    const uint64_t x = g ^ sm;
    const char4 s0 = as_type<char4>(uint(x))       - as_type<char4>(uint(sm));
    const char4 s1 = as_type<char4>(uint(x >> 32)) - as_type<char4>(uint(sm >> 32));
    return float(dot(y0, half4(s0)) + dot(y1, half4(s1)));
}

inline void ink_decode8_signed_h64(uint64_t g, uint64_t sm, thread half4 & w0, thread half4 & w1) {
    const uint64_t x = g ^ sm;
    w0 = half4(as_type<char4>(uint(x))       - as_type<char4>(uint(sm)));
    w1 = half4(as_type<char4>(uint(x >> 32)) - as_type<char4>(uint(sm >> 32)));
}

inline float ink_dot8_iq1s_h(half4 y0, half4 y1, uint32_t g) {
    const uchar4 b = as_type<uchar4>(g);
    const half4 f0 = half4(b & uchar4(0x0F));
    const half4 f1 = half4(b >> uchar4(4));
    return float(dot(y0, f0) + dot(y1, f1));
}

inline float ink_situ_val(float g, float u, float beta, float lambda) {
    return beta * tanh(g / beta) * (1.0f / (1.0f + exp(-g))) * lambda * tanh(u / lambda);
}

// IQ2_XXS fused gate_up + situ (BOTH svalues[256] + ssigns64[128] = 3 KB in threadgroup SRAM, 1-at-a-time loads!)
template<int NR>
inline void ink_moe_gu_situ_iq2_xxs_sh_impl(
        constant ink_moe_gu_situ_args & a,
        device const char *    bank,
        device const float *   x,
        device const int32_t * ids,
        device const float *   rsc,
        device float *         hh,
        threadgroup char *     shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int e = (int) tgpig.z;
    const int slot = ids[e];
    if (slot < 0) return;

    threadgroup uint64_t * svalues  = (threadgroup uint64_t *) shmem;
    threadgroup uint64_t * ssigns64 = svalues + 256;
    {
        const uint tid = (uint) sgitg * 32u + (uint) tiisg;
        const uint nth = (uint) nsg * 32u;
        for (uint i = tid; i < 256u; i += nth) svalues[i]  = iq2xxs_grid[i];
        for (uint i = tid; i < 128u; i += nth) ssigns64[i] = ksigns64[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.n_ff) return;

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int nb32 = (a.ne00 / QK_K) * (QK_K / 32);

    float sum_g[NR];
    float sum_u[NR];
    for (int r = 0; r < NR; ++r) { sum_g[r] = 0.0f; sum_u[r] = 0.0f; }

    device const char * g_row0 = ebase + (uint64_t) first_row * a.nb01;
    device const char * u_row0 = ebase + (uint64_t)(first_row + a.n_ff) * a.nb01;

    for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
        device const float4 * y4 = (device const float4 *)(x + 32 * ib32);
        const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);
        const half4 y4v = half4(y4[4]), y5 = half4(y4[5]), y6 = half4(y4[6]), y7 = half4(y4[7]);

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        const uint64_t blk_off = (uint64_t) ibl * sizeof(block_iq2_xxs);

        device const char * gp = g_row0 + blk_off;
        for (int r = 0; r < NR; ++r) {
            device const block_iq2_xxs * xr = (device const block_iq2_xxs *) gp;
            device const uint16_t * q2 = xr->qs + 4 * ib;
            const uint32_t aux01 = (uint32_t) q2[0] | ((uint32_t) q2[1] << 16);
            const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
            const uchar4 a8 = as_type<uchar4>(aux01);
            const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
            float s = ink_dot8_signed_h64(y0,  y1, svalues[a8.x], ssigns64[ aux32        & 127u]);
            s      += ink_dot8_signed_h64(y2,  y3, svalues[a8.y], ssigns64[(aux32 >>  7) & 127u]);
            s      += ink_dot8_signed_h64(y4v, y5, svalues[a8.z], ssigns64[(aux32 >> 14) & 127u]);
            s      += ink_dot8_signed_h64(y6,  y7, svalues[a8.w], ssigns64[(aux32 >> 21) & 127u]);
            sum_g[r] += d * s;
            gp += a.nb01;
        }
        device const char * up = u_row0 + blk_off;
        for (int r = 0; r < NR; ++r) {
            device const block_iq2_xxs * xr = (device const block_iq2_xxs *) up;
            device const uint16_t * q2 = xr->qs + 4 * ib;
            const uint32_t aux01 = (uint32_t) q2[0] | ((uint32_t) q2[1] << 16);
            const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
            const uchar4 a8 = as_type<uchar4>(aux01);
            const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
            float s = ink_dot8_signed_h64(y0,  y1, svalues[a8.x], ssigns64[ aux32        & 127u]);
            s      += ink_dot8_signed_h64(y2,  y3, svalues[a8.y], ssigns64[(aux32 >>  7) & 127u]);
            s      += ink_dot8_signed_h64(y4v, y5, svalues[a8.z], ssigns64[(aux32 >> 14) & 127u]);
            s      += ink_dot8_signed_h64(y6,  y7, svalues[a8.w], ssigns64[(aux32 >> 21) & 127u]);
            sum_u[r] += d * s;
            up += a.nb01;
        }
    }

    const float sc = 0.25f * rsc[e];
    for (int r = 0; r < NR; ++r) {
        const float g = simd_sum(sum_g[r]) * sc;
        const float u = simd_sum(sum_u[r]) * sc;
        const int row = first_row + r;
        if (tiisg == 0 && row < a.n_ff) {
            hh[(int64_t) e * a.n_ff + row] = ink_situ_val(g, u, a.beta, a.lambda);
        }
    }
}

kernel void ink_moe_gu_situ_iq2_xxs(
        constant ink_moe_gu_situ_args & a [[buffer(0)]],
        device const char *    bank       [[buffer(1)]],
        device const float *   x          [[buffer(2)]],
        device const int32_t * ids        [[buffer(3)]],
        device const float *   rsc        [[buffer(4)]],
        device float *         hh         [[buffer(5)]],
        threadgroup char *     shmem      [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_gu_situ_iq2_xxs_sh_impl<2>(a, bank, x, ids, rsc, hh, shmem, tgpig, tiisg, sgitg, nsg);
}

kernel void ink_moe_gu_situ_iq2_xxs_nr2(
        constant ink_moe_gu_situ_args & a [[buffer(0)]],
        device const char *    bank       [[buffer(1)]],
        device const float *   x          [[buffer(2)]],
        device const int32_t * ids        [[buffer(3)]],
        device const float *   rsc        [[buffer(4)]],
        device float *         hh         [[buffer(5)]],
        threadgroup char *     shmem      [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_gu_situ_iq2_xxs_sh_impl<2>(a, bank, x, ids, rsc, hh, shmem, tgpig, tiisg, sgitg, nsg);
}

kernel void ink_moe_gu_situ_iq2_xxs_sh4(
        constant ink_moe_gu_situ_args & a [[buffer(0)]],
        device const char *    bank       [[buffer(1)]],
        device const float *   x          [[buffer(2)]],
        device const int32_t * ids        [[buffer(3)]],
        device const float *   rsc        [[buffer(4)]],
        device float *         hh         [[buffer(5)]],
        threadgroup char *     shmem      [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_gu_situ_iq2_xxs_sh_impl<4>(a, bank, x, ids, rsc, hh, shmem, tgpig, tiisg, sgitg, nsg);
}

// IQ2_XS fused gate_up + situ with threadgroup SRAM LUTs (svalues[512] + ssigns64[128] = 5 KB)
kernel void ink_moe_gu_situ_iq2_xs(
        constant ink_moe_gu_situ_args & a [[buffer(0)]],
        device const char *    bank       [[buffer(1)]],
        device const float *   x          [[buffer(2)]],
        device const int32_t * ids        [[buffer(3)]],
        device const float *   rsc        [[buffer(4)]],
        device float *         hh         [[buffer(5)]],
        threadgroup char *     shmem      [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int e = (int) tgpig.z;
    const int slot = ids[e];
    if (slot < 0) return;

    threadgroup uint64_t * svalues  = (threadgroup uint64_t *) shmem;
    threadgroup uint64_t * ssigns64 = svalues + 512;
    {
        const uint tid = (uint) sgitg * 32u + (uint) tiisg;
        const uint nth = (uint) nsg * 32u;
        for (uint i = tid; i < 512u; i += nth) svalues[i]  = iq2xs_grid[i];
        for (uint i = tid; i < 128u; i += nth) ssigns64[i] = ksigns64[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.n_ff) return;

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int nb32 = (a.ne00 / QK_K) * (QK_K / 32);

    float sum_g[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_u[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    device const char * g_row0 = ebase + (uint64_t) first_row * a.nb01;
    device const char * u_row0 = ebase + (uint64_t)(first_row + a.n_ff) * a.nb01;

    for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
        device const float4 * y4 = (device const float4 *)(x + 32 * ib32);
        const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);
        const half4 y4v = half4(y4[4]), y5 = half4(y4[5]), y6 = half4(y4[6]), y7 = half4(y4[7]);

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        const uint64_t blk_off = (uint64_t) ibl * sizeof(block_iq2_xs);

        device const char * gp = g_row0 + blk_off;
        for (int r = 0; r < NR; ++r) {
            device const block_iq2_xs * xr = (device const block_iq2_xs *) gp;
            device const uint16_t * q2 = xr->qs + 4 * ib;
            const uint8_t scb = xr->scales[ib];
            const float db = float(xr->d);
            const float d1 = db * (0.5f + float(scb & 0xf));
            const float d2 = db * (0.5f + float(scb >> 4));
            const float s1 = ink_dot8_signed_h64(y0,  y1, svalues[q2[0] & 511u], ssigns64[q2[0] >> 9])
                           + ink_dot8_signed_h64(y2,  y3, svalues[q2[1] & 511u], ssigns64[q2[1] >> 9]);
            const float s2 = ink_dot8_signed_h64(y4v, y5, svalues[q2[2] & 511u], ssigns64[q2[2] >> 9])
                           + ink_dot8_signed_h64(y6,  y7, svalues[q2[3] & 511u], ssigns64[q2[3] >> 9]);
            sum_g[r] += d1 * s1 + d2 * s2;
            gp += a.nb01;
        }
        device const char * up = u_row0 + blk_off;
        for (int r = 0; r < NR; ++r) {
            device const block_iq2_xs * xr = (device const block_iq2_xs *) up;
            device const uint16_t * q2 = xr->qs + 4 * ib;
            const uint8_t scb = xr->scales[ib];
            const float db = float(xr->d);
            const float d1 = db * (0.5f + float(scb & 0xf));
            const float d2 = db * (0.5f + float(scb >> 4));
            const float s1 = ink_dot8_signed_h64(y0,  y1, svalues[q2[0] & 511u], ssigns64[q2[0] >> 9])
                           + ink_dot8_signed_h64(y2,  y3, svalues[q2[1] & 511u], ssigns64[q2[1] >> 9]);
            const float s2 = ink_dot8_signed_h64(y4v, y5, svalues[q2[2] & 511u], ssigns64[q2[2] >> 9])
                           + ink_dot8_signed_h64(y6,  y7, svalues[q2[3] & 511u], ssigns64[q2[3] >> 9]);
            sum_u[r] += d1 * s1 + d2 * s2;
            up += a.nb01;
        }
    }

    const float sc = 0.25f * rsc[e];
    for (int r = 0; r < NR; ++r) {
        const float g = simd_sum(sum_g[r]) * sc;
        const float u = simd_sum(sum_u[r]) * sc;
        const int row = first_row + r;
        if (tiisg == 0 && row < a.n_ff) {
            hh[(int64_t) e * a.n_ff + row] = ink_situ_val(g, u, a.beta, a.lambda);
        }
    }
}

// IQ2_S fused gate_up + situ
kernel void ink_moe_gu_situ_iq2_s(
        constant ink_moe_gu_situ_args & a [[buffer(0)]],
        device const char *    bank       [[buffer(1)]],
        device const float *   x          [[buffer(2)]],
        device const int32_t * ids        [[buffer(3)]],
        device const float *   rsc        [[buffer(4)]],
        device float *         hh         [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int e = (int) tgpig.z;
    const int slot = ids[e];
    if (slot < 0) return;
    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.n_ff) return;

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int nb32 = (a.ne00 / QK_K) * (QK_K / 32);

    float sum_g[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_u[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
        device const float4 * y4 = (device const float4 *)(x + 32 * ib32);
        const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);
        const half4 y4v = half4(y4[4]), y5 = half4(y4[5]), y6 = half4(y4[6]), y7 = half4(y4[7]);

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;

        for (int r = 0; r < NR; ++r) {
            const int row = first_row + r;
            if (row >= a.n_ff) break;
            {
                device const block_iq2_s * xr = (device const block_iq2_s *)(ebase + (uint64_t) row * a.nb01) + ibl;
                device const uint8_t * qs = xr->qs + 4 * ib;
                device const uint8_t * signs = qs + QK_K / 8;
                const uint qh = (uint) xr->qh[ib];
                const uint8_t scb = xr->scales[ib];
                const float db = float(xr->d);
                const float d1 = db * (0.5f + float(scb & 0xf));
                const float d2 = db * (0.5f + float(scb >> 4));
                const float s1 = ink_dot8_signed_h(y0,  y1, iq2s_grid[qs[0] | ((qh << 8) & 0x300u)], signs[0])
                               + ink_dot8_signed_h(y2,  y3, iq2s_grid[qs[1] | ((qh << 6) & 0x300u)], signs[1]);
                const float s2 = ink_dot8_signed_h(y4v, y5, iq2s_grid[qs[2] | ((qh << 4) & 0x300u)], signs[2])
                               + ink_dot8_signed_h(y6,  y7, iq2s_grid[qs[3] | ((qh << 2) & 0x300u)], signs[3]);
                sum_g[r] += d1 * s1 + d2 * s2;
            }
            {
                device const block_iq2_s * xr = (device const block_iq2_s *)(ebase + (uint64_t)(row + a.n_ff) * a.nb01) + ibl;
                device const uint8_t * qs = xr->qs + 4 * ib;
                device const uint8_t * signs = qs + QK_K / 8;
                const uint qh = (uint) xr->qh[ib];
                const uint8_t scb = xr->scales[ib];
                const float db = float(xr->d);
                const float d1 = db * (0.5f + float(scb & 0xf));
                const float d2 = db * (0.5f + float(scb >> 4));
                const float s1 = ink_dot8_signed_h(y0,  y1, iq2s_grid[qs[0] | ((qh << 8) & 0x300u)], signs[0])
                               + ink_dot8_signed_h(y2,  y3, iq2s_grid[qs[1] | ((qh << 6) & 0x300u)], signs[1]);
                const float s2 = ink_dot8_signed_h(y4v, y5, iq2s_grid[qs[2] | ((qh << 4) & 0x300u)], signs[2])
                               + ink_dot8_signed_h(y6,  y7, iq2s_grid[qs[3] | ((qh << 2) & 0x300u)], signs[3]);
                sum_u[r] += d1 * s1 + d2 * s2;
            }
        }
    }

    const float sc = 0.25f * rsc[e];
    for (int r = 0; r < NR; ++r) {
        const float g = simd_sum(sum_g[r]) * sc;
        const float u = simd_sum(sum_u[r]) * sc;
        const int row = first_row + r;
        if (tiisg == 0 && row < a.n_ff) {
            hh[(int64_t) e * a.n_ff + row] = ink_situ_val(g, u, a.beta, a.lambda);
        }
    }
}

// IQ1_S fused gate_up + situ
kernel void ink_moe_gu_situ_iq1_s(
        constant ink_moe_gu_situ_args & a [[buffer(0)]],
        device const char *    bank       [[buffer(1)]],
        device const float *   x          [[buffer(2)]],
        device const int32_t * ids        [[buffer(3)]],
        device const float *   rsc        [[buffer(4)]],
        device float *         hh         [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int e = (int) tgpig.z;
    const int slot = ids[e];
    if (slot < 0) return;
    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.n_ff) return;

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int nb32 = (a.ne00 / QK_K) * (QK_K / 32);

    float sum_g[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_u[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
        device const float4 * y4 = (device const float4 *)(x + 32 * ib32);
        const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);
        const half4 y4v = half4(y4[4]), y5 = half4(y4[5]), y6 = half4(y4[6]), y7 = half4(y4[7]);
        const half4 ys = (y0 + y1) + (y2 + y3) + (y4v + y5) + (y6 + y7);
        const float sumy = float((ys.x + ys.y) + (ys.z + ys.w));

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;

        for (int r = 0; r < NR; ++r) {
            const int row = first_row + r;
            if (row >= a.n_ff) break;
            {
                device const block_iq1_s * xr = (device const block_iq1_s *)(ebase + (uint64_t) row * a.nb01) + ibl;
                device const uint8_t * qs = xr->qs + 4 * ib;
                const uint qh = (uint) xr->qh[ib];
                const float d = float(xr->d) * float(2 * ((qh >> 12) & 7u) + 1);
                const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
                const float s = ink_dot8_iq1s_h(y0,  y1, iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)])
                              + ink_dot8_iq1s_h(y2,  y3, iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)])
                              + ink_dot8_iq1s_h(y4v, y5, iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)])
                              + ink_dot8_iq1s_h(y6,  y7, iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)]);
                sum_g[r] += d * (s + sumy * delta);
            }
            {
                device const block_iq1_s * xr = (device const block_iq1_s *)(ebase + (uint64_t)(row + a.n_ff) * a.nb01) + ibl;
                device const uint8_t * qs = xr->qs + 4 * ib;
                const uint qh = (uint) xr->qh[ib];
                const float d = float(xr->d) * float(2 * ((qh >> 12) & 7u) + 1);
                const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
                const float s = ink_dot8_iq1s_h(y0,  y1, iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)])
                              + ink_dot8_iq1s_h(y2,  y3, iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)])
                              + ink_dot8_iq1s_h(y4v, y5, iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)])
                              + ink_dot8_iq1s_h(y6,  y7, iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)]);
                sum_u[r] += d * (s + sumy * delta);
            }
        }
    }

    const float sc = rsc[e];
    for (int r = 0; r < NR; ++r) {
        const float g = simd_sum(sum_g[r]) * sc;
        const float u = simd_sum(sum_u[r]) * sc;
        const int row = first_row + r;
        if (tiisg == 0 && row < a.n_ff) {
            hh[(int64_t) e * a.n_ff + row] = ink_situ_val(g, u, a.beta, a.lambda);
        }
    }
}

// Q2_0 256-entry half4 LUT (2 KB -> 100% resident in M1 L1 constant cache, bakes in w - 1 in {-1, 0, +1, +2} -> zero sumy!)
static const constant half4 ink_q2_lut_h4[256] = {
    {-1.0h,-1.0h,-1.0h,-1.0h}, { 0.0h,-1.0h,-1.0h,-1.0h}, { 1.0h,-1.0h,-1.0h,-1.0h}, { 2.0h,-1.0h,-1.0h,-1.0h},
    {-1.0h, 0.0h,-1.0h,-1.0h}, { 0.0h, 0.0h,-1.0h,-1.0h}, { 1.0h, 0.0h,-1.0h,-1.0h}, { 2.0h, 0.0h,-1.0h,-1.0h},
    {-1.0h, 1.0h,-1.0h,-1.0h}, { 0.0h, 1.0h,-1.0h,-1.0h}, { 1.0h, 1.0h,-1.0h,-1.0h}, { 2.0h, 1.0h,-1.0h,-1.0h},
    {-1.0h, 2.0h,-1.0h,-1.0h}, { 0.0h, 2.0h,-1.0h,-1.0h}, { 1.0h, 2.0h,-1.0h,-1.0h}, { 2.0h, 2.0h,-1.0h,-1.0h},
    {-1.0h,-1.0h, 0.0h,-1.0h}, { 0.0h,-1.0h, 0.0h,-1.0h}, { 1.0h,-1.0h, 0.0h,-1.0h}, { 2.0h,-1.0h, 0.0h,-1.0h},
    {-1.0h, 0.0h, 0.0h,-1.0h}, { 0.0h, 0.0h, 0.0h,-1.0h}, { 1.0h, 0.0h, 0.0h,-1.0h}, { 2.0h, 0.0h, 0.0h,-1.0h},
    {-1.0h, 1.0h, 0.0h,-1.0h}, { 0.0h, 1.0h, 0.0h,-1.0h}, { 1.0h, 1.0h, 0.0h,-1.0h}, { 2.0h, 1.0h, 0.0h,-1.0h},
    {-1.0h, 2.0h, 0.0h,-1.0h}, { 0.0h, 2.0h, 0.0h,-1.0h}, { 1.0h, 2.0h, 0.0h,-1.0h}, { 2.0h, 2.0h, 0.0h,-1.0h},
    {-1.0h,-1.0h, 1.0h,-1.0h}, { 0.0h,-1.0h, 1.0h,-1.0h}, { 1.0h,-1.0h, 1.0h,-1.0h}, { 2.0h,-1.0h, 1.0h,-1.0h},
    {-1.0h, 0.0h, 1.0h,-1.0h}, { 0.0h, 0.0h, 1.0h,-1.0h}, { 1.0h, 0.0h, 1.0h,-1.0h}, { 2.0h, 0.0h, 1.0h,-1.0h},
    {-1.0h, 1.0h, 1.0h,-1.0h}, { 0.0h, 1.0h, 1.0h,-1.0h}, { 1.0h, 1.0h, 1.0h,-1.0h}, { 2.0h, 1.0h, 1.0h,-1.0h},
    {-1.0h, 2.0h, 1.0h,-1.0h}, { 0.0h, 2.0h, 1.0h,-1.0h}, { 1.0h, 2.0h, 1.0h,-1.0h}, { 2.0h, 2.0h, 1.0h,-1.0h},
    {-1.0h,-1.0h, 2.0h,-1.0h}, { 0.0h,-1.0h, 2.0h,-1.0h}, { 1.0h,-1.0h, 2.0h,-1.0h}, { 2.0h,-1.0h, 2.0h,-1.0h},
    {-1.0h, 0.0h, 2.0h,-1.0h}, { 0.0h, 0.0h, 2.0h,-1.0h}, { 1.0h, 0.0h, 2.0h,-1.0h}, { 2.0h, 0.0h, 2.0h,-1.0h},
    {-1.0h, 1.0h, 2.0h,-1.0h}, { 0.0h, 1.0h, 2.0h,-1.0h}, { 1.0h, 1.0h, 2.0h,-1.0h}, { 2.0h, 1.0h, 2.0h,-1.0h},
    {-1.0h, 2.0h, 2.0h,-1.0h}, { 0.0h, 2.0h, 2.0h,-1.0h}, { 1.0h, 2.0h, 2.0h,-1.0h}, { 2.0h, 2.0h, 2.0h,-1.0h},
    {-1.0h,-1.0h,-1.0h, 0.0h}, { 0.0h,-1.0h,-1.0h, 0.0h}, { 1.0h,-1.0h,-1.0h, 0.0h}, { 2.0h,-1.0h,-1.0h, 0.0h},
    {-1.0h, 0.0h,-1.0h, 0.0h}, { 0.0h, 0.0h,-1.0h, 0.0h}, { 1.0h, 0.0h,-1.0h, 0.0h}, { 2.0h, 0.0h,-1.0h, 0.0h},
    {-1.0h, 1.0h,-1.0h, 0.0h}, { 0.0h, 1.0h,-1.0h, 0.0h}, { 1.0h, 1.0h,-1.0h, 0.0h}, { 2.0h, 1.0h,-1.0h, 0.0h},
    {-1.0h, 2.0h,-1.0h, 0.0h}, { 0.0h, 2.0h,-1.0h, 0.0h}, { 1.0h, 2.0h,-1.0h, 0.0h}, { 2.0h, 2.0h,-1.0h, 0.0h},
    {-1.0h,-1.0h, 0.0h, 0.0h}, { 0.0h,-1.0h, 0.0h, 0.0h}, { 1.0h,-1.0h, 0.0h, 0.0h}, { 2.0h,-1.0h, 0.0h, 0.0h},
    {-1.0h, 0.0h, 0.0h, 0.0h}, { 0.0h, 0.0h, 0.0h, 0.0h}, { 1.0h, 0.0h, 0.0h, 0.0h}, { 2.0h, 0.0h, 0.0h, 0.0h},
    {-1.0h, 1.0h, 0.0h, 0.0h}, { 0.0h, 1.0h, 0.0h, 0.0h}, { 1.0h, 1.0h, 0.0h, 0.0h}, { 2.0h, 1.0h, 0.0h, 0.0h},
    {-1.0h, 2.0h, 0.0h, 0.0h}, { 0.0h, 2.0h, 0.0h, 0.0h}, { 1.0h, 2.0h, 0.0h, 0.0h}, { 2.0h, 2.0h, 0.0h, 0.0h},
    {-1.0h,-1.0h, 1.0h, 0.0h}, { 0.0h,-1.0h, 1.0h, 0.0h}, { 1.0h,-1.0h, 1.0h, 0.0h}, { 2.0h,-1.0h, 1.0h, 0.0h},
    {-1.0h, 0.0h, 1.0h, 0.0h}, { 0.0h, 0.0h, 1.0h, 0.0h}, { 1.0h, 0.0h, 1.0h, 0.0h}, { 2.0h, 0.0h, 1.0h, 0.0h},
    {-1.0h, 1.0h, 1.0h, 0.0h}, { 0.0h, 1.0h, 1.0h, 0.0h}, { 1.0h, 1.0h, 1.0h, 0.0h}, { 2.0h, 1.0h, 1.0h, 0.0h},
    {-1.0h, 2.0h, 1.0h, 0.0h}, { 0.0h, 2.0h, 1.0h, 0.0h}, { 1.0h, 2.0h, 1.0h, 0.0h}, { 2.0h, 2.0h, 1.0h, 0.0h},
    {-1.0h,-1.0h, 2.0h, 0.0h}, { 0.0h,-1.0h, 2.0h, 0.0h}, { 1.0h,-1.0h, 2.0h, 0.0h}, { 2.0h,-1.0h, 2.0h, 0.0h},
    {-1.0h, 0.0h, 2.0h, 0.0h}, { 0.0h, 0.0h, 2.0h, 0.0h}, { 1.0h, 0.0h, 2.0h, 0.0h}, { 2.0h, 0.0h, 2.0h, 0.0h},
    {-1.0h, 1.0h, 2.0h, 0.0h}, { 0.0h, 1.0h, 2.0h, 0.0h}, { 1.0h, 1.0h, 2.0h, 0.0h}, { 2.0h, 1.0h, 2.0h, 0.0h},
    {-1.0h, 2.0h, 2.0h, 0.0h}, { 0.0h, 2.0h, 2.0h, 0.0h}, { 1.0h, 2.0h, 2.0h, 0.0h}, { 2.0h, 2.0h, 2.0h, 0.0h},
    {-1.0h,-1.0h,-1.0h, 1.0h}, { 0.0h,-1.0h,-1.0h, 1.0h}, { 1.0h,-1.0h,-1.0h, 1.0h}, { 2.0h,-1.0h,-1.0h, 1.0h},
    {-1.0h, 0.0h,-1.0h, 1.0h}, { 0.0h, 0.0h,-1.0h, 1.0h}, { 1.0h, 0.0h,-1.0h, 1.0h}, { 2.0h, 0.0h,-1.0h, 1.0h},
    {-1.0h, 1.0h,-1.0h, 1.0h}, { 0.0h, 1.0h,-1.0h, 1.0h}, { 1.0h, 1.0h,-1.0h, 1.0h}, { 2.0h, 1.0h,-1.0h, 1.0h},
    {-1.0h, 2.0h,-1.0h, 1.0h}, { 0.0h, 2.0h,-1.0h, 1.0h}, { 1.0h, 2.0h,-1.0h, 1.0h}, { 2.0h, 2.0h,-1.0h, 1.0h},
    {-1.0h,-1.0h, 0.0h, 1.0h}, { 0.0h,-1.0h, 0.0h, 1.0h}, { 1.0h,-1.0h, 0.0h, 1.0h}, { 2.0h,-1.0h, 0.0h, 1.0h},
    {-1.0h, 0.0h, 0.0h, 1.0h}, { 0.0h, 0.0h, 0.0h, 1.0h}, { 1.0h, 0.0h, 0.0h, 1.0h}, { 2.0h, 0.0h, 0.0h, 1.0h},
    {-1.0h, 1.0h, 0.0h, 1.0h}, { 0.0h, 1.0h, 0.0h, 1.0h}, { 1.0h, 1.0h, 0.0h, 1.0h}, { 2.0h, 1.0h, 0.0h, 1.0h},
    {-1.0h, 2.0h, 0.0h, 1.0h}, { 0.0h, 2.0h, 0.0h, 1.0h}, { 1.0h, 2.0h, 0.0h, 1.0h}, { 2.0h, 2.0h, 0.0h, 1.0h},
    {-1.0h,-1.0h, 1.0h, 1.0h}, { 0.0h,-1.0h, 1.0h, 1.0h}, { 1.0h,-1.0h, 1.0h, 1.0h}, { 2.0h,-1.0h, 1.0h, 1.0h},
    {-1.0h, 0.0h, 1.0h, 1.0h}, { 0.0h, 0.0h, 1.0h, 1.0h}, { 1.0h, 0.0h, 1.0h, 1.0h}, { 2.0h, 0.0h, 1.0h, 1.0h},
    {-1.0h, 1.0h, 1.0h, 1.0h}, { 0.0h, 1.0h, 1.0h, 1.0h}, { 1.0h, 1.0h, 1.0h, 1.0h}, { 2.0h, 1.0h, 1.0h, 1.0h},
    {-1.0h, 2.0h, 1.0h, 1.0h}, { 0.0h, 2.0h, 1.0h, 1.0h}, { 1.0h, 2.0h, 1.0h, 1.0h}, { 2.0h, 2.0h, 1.0h, 1.0h},
    {-1.0h,-1.0h, 2.0h, 1.0h}, { 0.0h,-1.0h, 2.0h, 1.0h}, { 1.0h,-1.0h, 2.0h, 1.0h}, { 2.0h,-1.0h, 2.0h, 1.0h},
    {-1.0h, 0.0h, 2.0h, 1.0h}, { 0.0h, 0.0h, 2.0h, 1.0h}, { 1.0h, 0.0h, 2.0h, 1.0h}, { 2.0h, 0.0h, 2.0h, 1.0h},
    {-1.0h, 1.0h, 2.0h, 1.0h}, { 0.0h, 1.0h, 2.0h, 1.0h}, { 1.0h, 1.0h, 2.0h, 1.0h}, { 2.0h, 1.0h, 2.0h, 1.0h},
    {-1.0h, 2.0h, 2.0h, 1.0h}, { 0.0h, 2.0h, 2.0h, 1.0h}, { 1.0h, 2.0h, 2.0h, 1.0h}, { 2.0h, 2.0h, 2.0h, 1.0h},
    {-1.0h,-1.0h,-1.0h, 2.0h}, { 0.0h,-1.0h,-1.0h, 2.0h}, { 1.0h,-1.0h,-1.0h, 2.0h}, { 2.0h,-1.0h,-1.0h, 2.0h},
    {-1.0h, 0.0h,-1.0h, 2.0h}, { 0.0h, 0.0h,-1.0h, 2.0h}, { 1.0h, 0.0h,-1.0h, 2.0h}, { 2.0h, 0.0h,-1.0h, 2.0h},
    {-1.0h, 1.0h,-1.0h, 2.0h}, { 0.0h, 1.0h,-1.0h, 2.0h}, { 1.0h, 1.0h,-1.0h, 2.0h}, { 2.0h, 1.0h,-1.0h, 2.0h},
    {-1.0h, 2.0h,-1.0h, 2.0h}, { 0.0h, 2.0h,-1.0h, 2.0h}, { 1.0h, 2.0h,-1.0h, 2.0h}, { 2.0h, 2.0h,-1.0h, 2.0h},
    {-1.0h,-1.0h, 0.0h, 2.0h}, { 0.0h,-1.0h, 0.0h, 2.0h}, { 1.0h,-1.0h, 0.0h, 2.0h}, { 2.0h,-1.0h, 0.0h, 2.0h},
    {-1.0h, 0.0h, 0.0h, 2.0h}, { 0.0h, 0.0h, 0.0h, 2.0h}, { 1.0h, 0.0h, 0.0h, 2.0h}, { 2.0h, 0.0h, 0.0h, 2.0h},
    {-1.0h, 1.0h, 0.0h, 2.0h}, { 0.0h, 1.0h, 0.0h, 2.0h}, { 1.0h, 1.0h, 0.0h, 2.0h}, { 2.0h, 1.0h, 0.0h, 2.0h},
    {-1.0h, 2.0h, 0.0h, 2.0h}, { 0.0h, 2.0h, 0.0h, 2.0h}, { 1.0h, 2.0h, 0.0h, 2.0h}, { 2.0h, 2.0h, 0.0h, 2.0h},
    {-1.0h,-1.0h, 1.0h, 2.0h}, { 0.0h,-1.0h, 1.0h, 2.0h}, { 1.0h,-1.0h, 1.0h, 2.0h}, { 2.0h,-1.0h, 1.0h, 2.0h},
    {-1.0h, 0.0h, 1.0h, 2.0h}, { 0.0h, 0.0h, 1.0h, 2.0h}, { 1.0h, 0.0h, 1.0h, 2.0h}, { 2.0h, 0.0h, 1.0h, 2.0h},
    {-1.0h, 1.0h, 1.0h, 2.0h}, { 0.0h, 1.0h, 1.0h, 2.0h}, { 1.0h, 1.0h, 1.0h, 2.0h}, { 2.0h, 1.0h, 1.0h, 2.0h},
    {-1.0h, 2.0h, 1.0h, 2.0h}, { 0.0h, 2.0h, 1.0h, 2.0h}, { 1.0h, 2.0h, 1.0h, 2.0h}, { 2.0h, 2.0h, 1.0h, 2.0h},
    {-1.0h,-1.0h, 2.0h, 2.0h}, { 0.0h,-1.0h, 2.0h, 2.0h}, { 1.0h,-1.0h, 2.0h, 2.0h}, { 2.0h,-1.0h, 2.0h, 2.0h},
    {-1.0h, 0.0h, 2.0h, 2.0h}, { 0.0h, 0.0h, 2.0h, 2.0h}, { 1.0h, 0.0h, 2.0h, 2.0h}, { 2.0h, 0.0h, 2.0h, 2.0h},
    {-1.0h, 1.0h, 2.0h, 2.0h}, { 0.0h, 1.0h, 2.0h, 2.0h}, { 1.0h, 1.0h, 2.0h, 2.0h}, { 2.0h, 1.0h, 2.0h, 2.0h},
    {-1.0h, 2.0h, 2.0h, 2.0h}, { 0.0h, 2.0h, 2.0h, 2.0h}, { 1.0h, 2.0h, 2.0h, 2.0h}, { 2.0h, 2.0h, 2.0h, 2.0h}
};

// Q2_0 fused down + moe_reduce across all active experts (NR=8, NSG=2 -> 16 rows/TG, half4 LUT -> 4 dot4s/16 weights!)
struct ink_moe_dn_args {
    int32_t  ne00;
    int32_t  ne01;
    uint64_t nb01;
    uint64_t stride;
    int32_t  n_active;
};

kernel void ink_moe_dn_reduce_q2_0(
        constant ink_moe_dn_args & a [[buffer(0)]],
        device const char *    bank  [[buffer(1)]],
        device const float *   hh    [[buffer(2)]],
        device const int32_t * ids   [[buffer(3)]],
        device const float *   wt    [[buffer(4)]],
        device float *         out   [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr int NR = 8;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;

    const int nb16 = a.ne00 / 16;
    float sumf[NR] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int e = 0; e < a.n_active; ++e) {
        const int slot = ids[e];
        if (slot < 0) continue;
        const float w = wt[e];
        device const char * row0 = bank + (uint64_t) slot * a.stride + (uint64_t) first_row * a.nb01;
        device const float * he = hh + (int64_t) e * a.ne00;

        for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
            device const float4 * y4 = (device const float4 *)(he + ib16 * 16);
            const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);

            const int ibl = ib16 >> 2;
            const int sub = ib16 & 3;
            device const char * p = row0 + (uint64_t) ibl * sizeof(block_q2_0);

            for (int r = 0; r < NR; ++r) {
                if (first_row + r >= a.ne01) break;
                device const block_q2_0 * qb = (device const block_q2_0 *) p;
                device const uint16_t * qs16 = (device const uint16_t *)(qb->qs + sub * 4);
                const uchar4 b = as_type<uchar4>((uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16));
                const half acc = dot(y0, ink_q2_lut_h4[b.x]) + dot(y1, ink_q2_lut_h4[b.y])
                               + dot(y2, ink_q2_lut_h4[b.z]) + dot(y3, ink_q2_lut_h4[b.w]);
                sumf[r] += (w * float(qb->d)) * float(acc);
                p += a.nb01;
            }
        }
    }

    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        const int row = first_row + r;
        if (tiisg == 0 && row < a.ne01) {
            out[row] = tot;
        }
    }
}

// Q2_0 fused down + moe_reduce (NR=8, ib8 -> 90% SIMD lane utilization on N_FF=1152!)
kernel void ink_moe_dn_reduce_q2_0_ib8(
        constant ink_moe_dn_args & a [[buffer(0)]],
        device const char *    bank  [[buffer(1)]],
        device const float *   hh    [[buffer(2)]],
        device const int32_t * ids   [[buffer(3)]],
        device const float *   wt    [[buffer(4)]],
        device float *         out   [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr int NR = 8;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;

    const int nb8 = a.ne00 / 8;
    float sumf[NR] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int e = 0; e < a.n_active; ++e) {
        const int slot = ids[e];
        if (slot < 0) continue;
        const float w = wt[e];
        device const char * row0 = bank + (uint64_t) slot * a.stride + (uint64_t) first_row * a.nb01;
        device const float * he = hh + (int64_t) e * a.ne00;

        for (int ib8 = (int) tiisg; ib8 < nb8; ib8 += 32) {
            device const float4 * y4 = (device const float4 *)(he + ib8 * 8);
            const half4 y0 = half4(y4[0]), y1 = half4(y4[1]);

            const int ibl = ib8 >> 3;
            const int sub = ib8 & 7;
            device const char * p = row0 + (uint64_t) ibl * sizeof(block_q2_0);

            for (int r = 0; r < NR; ++r) {
                if (first_row + r >= a.ne01) break;
                device const block_q2_0 * qb = (device const block_q2_0 *) p;
                const uint16_t q = *((device const uint16_t *)(qb->qs + sub * 2));
                const half acc = dot(y0, ink_q2_lut_h4[q & 0xffu]) + dot(y1, ink_q2_lut_h4[q >> 8]);
                sumf[r] += (w * float(qb->d)) * float(acc);
                p += a.nb01;
            }
        }
    }

    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        const int row = first_row + r;
        if (tiisg == 0 && row < a.ne01) {
            out[row] = tot;
        }
    }
}

// ---------------------------------------------------------------- GPU-side decode routing (1 CB/token)
struct ink_route_args {
    int32_t ip;
    int32_t topk;
    int32_t n_used;
    float   cache_prior;
    float   w_scale;
    float   prob_tau;
    int32_t min_k;
    float   top_p;          // 0 = off; (0,1) = top-p; (-1,0) = resident-mass top-p
    float   miss_sub_ratio; // <0 = legacy unconditional sub; >=10 = drop misses & renorm; (0..10) = prob-ratio gated sub
    int32_t miss_min_res;   // minimum resident experts to keep when dropping misses
    int32_t cpu_k;          // number of experts routed to CPU tail slots [topk - cpu_k .. topk - 1]
    float   rescue_tau;     // if > 0, misses with share >= rescue_tau go to CPU exact rescue (slot = -(ex+2))
};

kernel void ink_gpu_route(
        constant ink_route_args & a   [[buffer(0)]],
        device const float *   router [[buffer(1)]],
        device const float *   probs_b [[buffer(2)]],
        device const int32_t * slot_tbl [[buffer(3)]],
        device const float *   gu_sc  [[buffer(4)]],
        device const float *   dn_sc  [[buffer(5)]],
        device int32_t *       ids    [[buffer(6)]],
        device float *         wt     [[buffer(7)]],
        device float *         rsc    [[buffer(8)]],
        device int32_t *       rows   [[buffer(9)]],
        device int32_t *       hits   [[buffer(10)]],
        device int32_t *       misses [[buffer(11)]],
        uint tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float   sh_prob[128];
    threadgroup int32_t sh_slot[128];
    threadgroup float   sh_sg_v[4];
    threadgroup int32_t sh_sg_i[4];
    threadgroup int32_t sh_chosen[8];
    threadgroup int32_t sh_chosen_sl[8];
    threadgroup float   sh_miss_prob[8];
    threadgroup int32_t sh_best;
    threadgroup int32_t sh_nk;
    threadgroup int32_t sh_nhit;
    threadgroup int32_t sh_nm;
    threadgroup int32_t sh_sub_limit;
    threadgroup int32_t sh_min_res;

    const int idx = a.ip * 128 + (int) tid;
    const float my_prob = 1.0f / (1.0f + exp(-router[tid]));
    const int32_t my_slot = slot_tbl[idx];
    const float orig_sel = my_prob + probs_b[idx] + (my_slot >= 0 ? a.cache_prior : 0.0f);
    float my_sel = orig_sel;
    sh_prob[tid] = my_prob;
    sh_slot[tid] = my_slot;

    // Parallel top-k selection across all 128 threads (4 simdgroups)
    for (int k = 0; k < a.topk; ++k) {
        const float sg_max = simd_max(my_sel);
        const int32_t cand = (my_sel == sg_max) ? (int32_t) tid : 128;
        const int32_t sg_idx = simd_min(cand);
        if (tiisg == 0) { sh_sg_v[sgitg] = sg_max; sh_sg_i[sgitg] = sg_idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int best = sh_sg_i[0]; float bv = sh_sg_v[0];
            for (int g = 1; g < 4; ++g) {
                if (sh_sg_v[g] > bv || (sh_sg_v[g] == bv && sh_sg_i[g] < best)) { bv = sh_sg_v[g]; best = sh_sg_i[g]; }
            }
            sh_best = best;
            sh_chosen[k] = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int) tid == sh_best) my_sel = -1e30f;
    }

    if (tid == 0) {
        const bool res_top_p = (a.top_p < 0.0f && a.top_p > -1.0f);
        const bool use_top_p = (a.top_p > 0.0f && a.top_p < 1.0f) || res_top_p;
        const float tp_val   = res_top_p ? -a.top_p : a.top_p;
        if (use_top_p || a.prob_tau > 0.0f || a.miss_sub_ratio >= 0.0f) {
            for (int i = 1; i < a.topk; ++i) {
                const int32_t ex = sh_chosen[i];
                const float pv = sh_prob[ex];
                int j = i - 1;
                while (j >= 0 && sh_prob[sh_chosen[j]] < pv) {
                    sh_chosen[j + 1] = sh_chosen[j];
                    --j;
                }
                sh_chosen[j + 1] = ex;
            }
        }
        float psum = 0.0f;
        for (int k = 0; k < a.topk; ++k) psum += sh_prob[sh_chosen[k]];
        int target_k = a.topk;
        const int eff_min_k = min(a.min_k, a.topk);
        const float rescue_thresh = a.rescue_tau * psum;
        int nk = 0, nhit = 0, nm = 0, n_rescue = 0;
        if (res_top_p) {
            const float mass_goal = tp_val * psum;
            float cum = 0.0f;
            for (int k = 0; k < a.topk; ++k) {
                const int ex = sh_chosen[k];
                const int32_t sl = sh_slot[ex];
                if (sl >= 0) {
                    sh_chosen[nk] = ex;
                    sh_chosen_sl[nk] = sl;
                    hits[nhit++] = ex;
                    cum += sh_prob[ex];
                    nk++;
                    if (nk >= eff_min_k && cum >= mass_goal) break;
                } else {
                    sh_miss_prob[nm] = sh_prob[ex];
                    misses[nm++] = ex;
                    if (a.cpu_k > 0 && a.rescue_tau > 0.0f && sh_prob[ex] >= rescue_thresh && n_rescue < a.cpu_k) {
                        sh_chosen[nk] = ex;
                        sh_chosen_sl[nk] = -(ex + 2);
                        cum += sh_prob[ex];
                        n_rescue++;
                        nk++;
                        if (nk >= eff_min_k && cum >= mass_goal) break;
                    }
                }
            }
            target_k = max(nk, min(a.topk, max(1, a.miss_min_res)));
        } else {
            if (use_top_p) {
                const float mass_goal = tp_val * psum;
                float cum = 0.0f;
                int kept = 0;
                for (int k = 0; k < a.topk; ++k) {
                    cum += sh_prob[sh_chosen[k]];
                    kept = k + 1;
                    if (kept >= eff_min_k && cum >= mass_goal) break;
                }
                target_k = kept;
            } else if (a.prob_tau > 0.0f) {
                const float thresh = a.prob_tau * psum;
                int kept = 0;
                for (int k = 0; k < a.topk; ++k) {
                    if (k < eff_min_k || sh_prob[sh_chosen[k]] >= thresh) sh_chosen[kept++] = sh_chosen[k];
                }
                target_k = kept;
            }
            for (int k = 0; k < target_k; ++k) {
                const int ex = sh_chosen[k];
                const int32_t sl = sh_slot[ex];
                if (sl >= 0) {
                    sh_chosen[nk] = ex;
                    sh_chosen_sl[nk] = sl;
                    hits[nhit++] = ex;
                    nk++;
                } else {
                    sh_miss_prob[nm] = sh_prob[ex];
                    misses[nm++] = ex;
                    if (a.cpu_k > 0 && a.rescue_tau > 0.0f && sh_prob[ex] >= rescue_thresh && n_rescue < a.cpu_k) {
                        sh_chosen[nk] = ex;
                        sh_chosen_sl[nk] = -(ex + 2);
                        n_rescue++;
                        nk++;
                    }
                }
            }
        }
        for (int k = nm; k < a.n_used; ++k) misses[k] = -1;
        sh_nk = nk;
        sh_nhit = nhit;
        sh_nm = nm;
        const int mres = min(target_k, max(1, a.miss_min_res));
        sh_min_res = mres;
        sh_sub_limit = (a.miss_sub_ratio >= 10.0f || res_top_p) ? mres : target_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel resident substitution (skipped when miss_sub_ratio >= 10 and nk >= miss_min_res, or gated by prob ratio)
    const int sub_limit = sh_sub_limit;
    const int orig_nk = sh_nk;
    const int nm = sh_nm;
    const int min_res = sh_min_res;
    int nk = orig_nk;
    if (nk < sub_limit) {
        if (my_slot < 0) {
            my_sel = -1e30f;
        } else if (a.miss_sub_ratio >= 0.0f) {
            bool taken = false;
            for (int k = 0; k < orig_nk; ++k) if ((int) tid == sh_chosen[k]) taken = true;
            my_sel = taken ? -1e30f : orig_sel;
        }
    }
    while (nk < sub_limit) {
        const float sg_max = simd_max(my_sel);
        const int32_t cand = (my_sel == sg_max) ? (int32_t) tid : 128;
        const int32_t sg_idx = simd_min(cand);
        if (tiisg == 0) { sh_sg_v[sgitg] = sg_max; sh_sg_i[sgitg] = sg_idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int best = -1; float bv = -1e29f;
            for (int g = 0; g < 4; ++g) {
                if (sh_sg_v[g] > bv || (sh_sg_v[g] == bv && sh_sg_i[g] < best)) { bv = sh_sg_v[g]; best = sh_sg_i[g]; }
            }
            if (best >= 0 && a.miss_sub_ratio >= 0.0f && a.miss_sub_ratio < 10.0f && nk >= min_res) {
                const int sub_i = nk - orig_nk;
                if (sub_i < nm && sh_prob[best] < a.miss_sub_ratio * sh_miss_prob[sub_i]) {
                    best = -1;
                }
            }
            sh_best = best;
            if (best >= 0) {
                sh_chosen[nk] = best;
                sh_chosen_sl[nk] = sh_slot[best];
                hits[sh_nhit++] = best;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_best < 0) break;
        if ((int) tid == sh_best) my_sel = -1e30f;
        nk++;
    }

    if (tid == 0) {
        for (int k = sh_nhit; k < a.n_used; ++k) hits[k] = -1;
        float ksum = 0.0f;
        for (int k = 0; k < nk; ++k) ksum += sh_prob[sh_chosen[k]];
        const float inv = a.w_scale / (ksum + 1e-20f);

        for (int k = 0; k < a.n_used; ++k) {
            ids[k] = -1;
            wt[k] = 0.0f;
            rsc[k] = 1.0f;
            rows[k] = k;
        }

        if (a.cpu_k <= 0) {
            for (int k = 0; k < nk; ++k) {
                const int ex = sh_chosen[k];
                ids[k] = sh_chosen_sl[k];
                wt[k] = sh_prob[ex] * inv * dn_sc[a.ip * 128 + ex];
                rsc[k] = gu_sc[a.ip * 128 + ex];
                rows[k] = k;
            }
        } else {
            // Partition active experts: GPU owns [0 .. gpu_k - 1], CPU owns [gpu_k .. topk - 1].
            const int gpu_k = a.topk - a.cpu_k;
            int cpu_pos = gpu_k;
            int gpu_pos = 0;
            int32_t res_ex[8], res_sl[8];
            int n_res = 0;
            for (int k = 0; k < nk; ++k) {
                if (sh_chosen_sl[k] <= -2 && cpu_pos < a.topk) {
                    const int ex = sh_chosen[k];
                    ids[cpu_pos]  = sh_chosen_sl[k];
                    wt[cpu_pos]   = sh_prob[ex] * inv * dn_sc[a.ip * 128 + ex];
                    rsc[cpu_pos]  = gu_sc[a.ip * 128 + ex];
                    rows[cpu_pos] = cpu_pos;
                    cpu_pos++;
                } else {
                    res_ex[n_res] = sh_chosen[k];
                    res_sl[n_res] = sh_chosen_sl[k];
                    n_res++;
                }
            }
            const int free_cpu = a.topk - cpu_pos;
            const int n_res_cpu = n_res > 0 ? min(free_cpu, max(n_res - gpu_k, (n_res - 1) / 3)) : 0;
            const int n_res_gpu = n_res - n_res_cpu;
            for (int i = 0; i < n_res_gpu; ++i) {
                const int ex = res_ex[i];
                ids[gpu_pos]  = res_sl[i];
                wt[gpu_pos]   = sh_prob[ex] * inv * dn_sc[a.ip * 128 + ex];
                rsc[gpu_pos]  = gu_sc[a.ip * 128 + ex];
                rows[gpu_pos] = gpu_pos;
                gpu_pos++;
            }
            for (int i = n_res_gpu; i < n_res; ++i) {
                const int ex = res_ex[i];
                ids[cpu_pos]  = res_sl[i];
                wt[cpu_pos]   = sh_prob[ex] * inv * dn_sc[a.ip * 128 + ex];
                rsc[cpu_pos]  = gu_sc[a.ip * 128 + ex];
                rows[cpu_pos] = cpu_pos;
                cpu_pos++;
            }
        }
    }
}

// ---------------------------------------------------------------- Batched GPU-side routing + deduplicated MoE (T <= 8)
struct ink_route_batch_args {
    int32_t ip;
    int32_t topk;
    int32_t n_used;
    int32_t T;
    float   cache_prior;
    float   w_scale;
    float   prob_tau;
    int32_t min_k;
    float   top_p;
    float   miss_sub_ratio;
    int32_t miss_min_res;
};

// Parallel 128-thread batched GPU routing (T <= 8): exact parity with ink_gpu_route (top_p, res_top_p, prob_tau, miss drop/sub)!
kernel void ink_gpu_route_batch(
        constant ink_route_batch_args & a [[buffer(0)]],
        device const float *   router     [[buffer(1)]],   // [T][128]
        device const float *   probs_b    [[buffer(2)]],   // [N_PHYS][128]
        device const int32_t * slot_tbl   [[buffer(3)]],   // [N_PHYS][128]
        device const float *   gu_sc      [[buffer(4)]],   // [N_PHYS][128]
        device const float *   dn_sc      [[buffer(5)]],   // [N_PHYS][128]
        device int32_t *       u_slots    [[buffer(6)]],   // [64]
        device float *         u_rsc      [[buffer(7)]],   // [64]
        device uint32_t *      u_mask     [[buffer(8)]],   // [64]
        device int32_t *       u_count    [[buffer(9)]],   // [1]
        device int32_t *       tok_u      [[buffer(10)]],  // [T][8]
        device float *         tok_wt     [[buffer(11)]],  // [T][8]
        device int32_t *       hits       [[buffer(12)]],  // [T][8]
        device int32_t *       misses     [[buffer(13)]],  // [T][8]
        uint   tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float   sh_prob[128];
    threadgroup int32_t sh_slot[128];
    threadgroup int32_t sh_ex_to_u[128];
    threadgroup float   sh_sg_v[4];
    threadgroup int32_t sh_sg_i[4];
    threadgroup int32_t sh_chosen[8];
    threadgroup float   sh_miss_prob[8];
    threadgroup int32_t sh_best;
    threadgroup int32_t sh_nk;
    threadgroup int32_t sh_nm;
    threadgroup int32_t sh_sub_limit;
    threadgroup int32_t sh_min_res;
    threadgroup int32_t sh_U;

    const int idx = a.ip * 128 + (int) tid;
    const int32_t my_slot = slot_tbl[idx];
    const float   my_pb   = probs_b[idx];
    const float   my_cp   = my_slot >= 0 ? a.cache_prior : 0.0f;
    sh_slot[tid] = my_slot;
    sh_ex_to_u[tid] = -1;
    if (tid == 0) sh_U = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool res_top_p = (a.top_p < 0.0f && a.top_p > -1.0f);
    const bool use_top_p = (a.top_p > 0.0f && a.top_p < 1.0f) || res_top_p;
    const float tp_val   = res_top_p ? -a.top_p : a.top_p;
    const int eff_min_k  = min(a.min_k, a.topk);

    for (int t = 0; t < a.T; ++t) {
        const float my_prob = 1.0f / (1.0f + exp(-router[t * 128 + (int) tid]));
        const float orig_sel = my_prob + my_pb + my_cp;
        float my_sel = orig_sel;
        sh_prob[tid] = my_prob;

        // Parallel top-k selection across all 128 threads (4 simdgroups)
        for (int k = 0; k < a.topk; ++k) {
            const float sg_max = simd_max(my_sel);
            const int32_t cand = (my_sel == sg_max) ? (int32_t) tid : 128;
            const int32_t sg_idx = simd_min(cand);
            if (tiisg == 0) { sh_sg_v[sgitg] = sg_max; sh_sg_i[sgitg] = sg_idx; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                int best = sh_sg_i[0]; float bv = sh_sg_v[0];
                for (int g = 1; g < 4; ++g) {
                    if (sh_sg_v[g] > bv || (sh_sg_v[g] == bv && sh_sg_i[g] < best)) { bv = sh_sg_v[g]; best = sh_sg_i[g]; }
                }
                sh_best = best;
                sh_chosen[k] = best;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((int) tid == sh_best) my_sel = -1e30f;
        }

        if (tid == 0) {
            if (use_top_p || a.prob_tau > 0.0f || a.miss_sub_ratio >= 0.0f) {
                for (int i = 1; i < a.topk; ++i) {
                    const int32_t ex = sh_chosen[i];
                    const float pv = sh_prob[ex];
                    int j = i - 1;
                    while (j >= 0 && sh_prob[sh_chosen[j]] < pv) {
                        sh_chosen[j + 1] = sh_chosen[j];
                        --j;
                    }
                    sh_chosen[j + 1] = ex;
                }
            }
            float psum = 0.0f;
            for (int k = 0; k < a.topk; ++k) psum += sh_prob[sh_chosen[k]];
            int target_k = a.topk;
            int nk = 0, nm = 0;
            if (res_top_p) {
                const float mass_goal = tp_val * psum;
                float cum = 0.0f;
                for (int k = 0; k < a.topk; ++k) {
                    const int ex = sh_chosen[k];
                    if (sh_slot[ex] >= 0) {
                        sh_chosen[nk] = ex;
                        hits[t * a.n_used + nk] = ex;
                        cum += sh_prob[ex];
                        nk++;
                        if (nk >= eff_min_k && cum >= mass_goal) break;
                    } else {
                        sh_miss_prob[nm] = sh_prob[ex];
                        misses[t * a.n_used + nm] = ex;
                        nm++;
                    }
                }
                target_k = max(nk, min(a.topk, max(1, a.miss_min_res)));
            } else {
                if (use_top_p) {
                    const float mass_goal = tp_val * psum;
                    float cum = 0.0f;
                    int kept = 0;
                    for (int k = 0; k < a.topk; ++k) {
                        cum += sh_prob[sh_chosen[k]];
                        kept = k + 1;
                        if (kept >= eff_min_k && cum >= mass_goal) break;
                    }
                    target_k = kept;
                } else if (a.prob_tau > 0.0f) {
                    const float thresh = a.prob_tau * psum;
                    int kept = 0;
                    for (int k = 0; k < a.topk; ++k) {
                        if (k < eff_min_k || sh_prob[sh_chosen[k]] >= thresh) sh_chosen[kept++] = sh_chosen[k];
                    }
                    target_k = kept;
                }
                for (int k = 0; k < target_k; ++k) {
                    const int ex = sh_chosen[k];
                    if (sh_slot[ex] >= 0) {
                        sh_chosen[nk] = ex;
                        hits[t * a.n_used + nk] = ex;
                        nk++;
                    } else {
                        sh_miss_prob[nm] = sh_prob[ex];
                        misses[t * a.n_used + nm] = ex;
                        nm++;
                    }
                }
            }
            for (int k = nm; k < a.n_used; ++k) misses[t * a.n_used + k] = -1;
            sh_nk = nk;
            sh_nm = nm;
            const int mres = min(target_k, max(1, a.miss_min_res));
            sh_min_res = mres;
            sh_sub_limit = (a.miss_sub_ratio >= 10.0f || res_top_p) ? mres : target_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel resident substitution for any deferred misses
        const int sub_limit = sh_sub_limit;
        const int orig_nk = sh_nk;
        const int nm = sh_nm;
        const int min_res = sh_min_res;
        int nk = orig_nk;
        if (nk < sub_limit) {
            if (my_slot < 0) {
                my_sel = -1e30f;
            } else if (a.miss_sub_ratio >= 0.0f) {
                bool taken = false;
                for (int k = 0; k < orig_nk; ++k) if ((int) tid == sh_chosen[k]) taken = true;
                my_sel = taken ? -1e30f : orig_sel;
            }
        }
        while (nk < sub_limit) {
            const float sg_max = simd_max(my_sel);
            const int32_t cand = (my_sel == sg_max) ? (int32_t) tid : 128;
            const int32_t sg_idx = simd_min(cand);
            if (tiisg == 0) { sh_sg_v[sgitg] = sg_max; sh_sg_i[sgitg] = sg_idx; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                int best = -1; float bv = -1e29f;
                for (int g = 0; g < 4; ++g) {
                    if (sh_sg_v[g] > bv || (sh_sg_v[g] == bv && sh_sg_i[g] < best)) { bv = sh_sg_v[g]; best = sh_sg_i[g]; }
                }
                if (best >= 0 && a.miss_sub_ratio >= 0.0f && a.miss_sub_ratio < 10.0f && nk >= min_res) {
                    const int sub_i = nk - orig_nk;
                    if (sub_i < nm && sh_prob[best] < a.miss_sub_ratio * sh_miss_prob[sub_i]) {
                        best = -1;
                    }
                }
                sh_best = best;
                if (best >= 0) {
                    sh_chosen[nk] = best;
                    hits[t * a.n_used + nk] = best;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sh_best < 0) break;
            if ((int) tid == sh_best) my_sel = -1e30f;
            nk++;
        }

        if (tid == 0) {
            float ksum = 0.0f;
            for (int k = 0; k < nk; ++k) ksum += sh_prob[sh_chosen[k]];
            const float inv = a.w_scale / (ksum + 1e-20f);
            int U = sh_U;
            for (int k = 0; k < nk; ++k) {
                const int ex = sh_chosen[k];
                int u = sh_ex_to_u[ex];
                if (u < 0) {
                    u = U++;
                    sh_ex_to_u[ex] = u;
                    u_slots[u] = sh_slot[ex];
                    u_rsc[u] = gu_sc[a.ip * 128 + ex];
                    u_mask[u] = 0u;
                }
                u_mask[u] |= (1u << t);
                tok_u[t * a.n_used + k] = u;
                tok_wt[t * a.n_used + k] = sh_prob[ex] * inv * dn_sc[a.ip * 128 + ex];
            }
            sh_U = U;
            for (int k = nk; k < a.n_used; ++k) {
                tok_u[t * a.n_used + k] = -1;
                tok_wt[t * a.n_used + k] = 0.0f;
                hits[t * a.n_used + k] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) u_count[0] = sh_U;
}

struct ink_moe_gu_batch_args {
    int32_t  ne00;
    int32_t  n_ff;
    int32_t  T;
    uint64_t nb01;
    uint64_t stride;
    float    beta;
    float    lambda;
};

// Fast batched Q4_0 mat-vec (T <= 4): loads Q4_0 weight blocks ONCE into registers and dots against all T vectors!
struct ink_mv_q4_batch_args { int32_t ne00; int32_t ne01; int32_t T; uint64_t nb01; };

kernel void ink_mv_q4_0_batch(
        constant ink_mv_q4_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr short NR0 = 2;
    const int r0 = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR0;
    if (r0 >= a.ne01) return;
    const int nb = a.ne00 / QK4_0;

    device const block_q4_0 * ax0 = (device const block_q4_0 *)(src0 + (uint64_t)(r0 + 0) * a.nb01);
    device const block_q4_0 * ax1 = (device const block_q4_0 *)(src0 + (uint64_t)min(r0 + 1, a.ne01 - 1) * a.nb01);

    const short ix = tiisg / 2;       // 0..15 (16 blocks per iter)
    const short il = (tiisg % 2) * 8; // 0 or 8 (half-block of 16 weights)

    float s0_0 = 0, s0_1 = 0, s1_0 = 0, s1_1 = 0, s2_0 = 0, s2_1 = 0, s3_0 = 0, s3_1 = 0;

    for (int ib = ix; ib < nb; ib += 16) {
        device const block_q4_0 * b0 = ax0 + ib;
        device const block_q4_0 * b1 = ax1 + ib;
        // Load Q4_0 weights ONCE into registers (2-byte aligned uint16_t reads!)
        const float d0 = float(b0->d);
        const float d1 = float(b1->d);
        device const uint16_t * p0 = (device const uint16_t *)(b0->qs + il);
        device const uint16_t * p1 = (device const uint16_t *)(b1->qs + il);
        const uint16_t q0_0 = p0[0], q0_1 = p0[1], q0_2 = p0[2], q0_3 = p0[3];
        const uint16_t q1_0 = p1[0], q1_1 = p1[1], q1_2 = p1[2], q1_3 = p1[3];

        const int xoff = ib * QK4_0 + il;
        #define Q4_DOT_REG(Q0, Q1, Q2, Q3, D, YL, SY) \
            ((D) * (((Q0 & 0x000F) * YL[0] + (Q0 & 0x0F00) * YL[1] + (Q0 & 0x00F0) * YL[8]  + (Q0 & 0xF000) * YL[9]  \
                   + (Q1 & 0x000F) * YL[2] + (Q1 & 0x0F00) * YL[3] + (Q1 & 0x00F0) * YL[10] + (Q1 & 0xF000) * YL[11] \
                   + (Q2 & 0x000F) * YL[4] + (Q2 & 0x0F00) * YL[5] + (Q2 & 0x00F0) * YL[12] + (Q2 & 0xF000) * YL[13] \
                   + (Q3 & 0x000F) * YL[6] + (Q3 & 0x0F00) * YL[7] + (Q3 & 0x00F0) * YL[14] + (Q3 & 0xF000) * YL[15]) - 8.f * (SY)))

        #define Q4_B4_STEP(TIDX, A0, A1) \
            if (a.T > TIDX) { \
                device const float * yb = src1 + (int64_t)(TIDX) * a.ne00 + xoff; \
                float yl[16]; float sumy0 = 0.f, sumy1 = 0.f; \
                for (short i = 0; i < 8; i += 2) { \
                    sumy0 += yb[i + 0] + yb[i + 1]; \
                    yl[i + 0] = yb[i + 0]; yl[i + 1] = yb[i + 1] / 256.f; \
                    sumy1 += yb[i + 16] + yb[i + 17]; \
                    yl[i + 8] = yb[i + 16] / 16.f; yl[i + 9] = yb[i + 17] / 4096.f; \
                } \
                const float sy = sumy0 + sumy1; \
                A0 += Q4_DOT_REG(q0_0, q0_1, q0_2, q0_3, d0, yl, sy); \
                A1 += Q4_DOT_REG(q1_0, q1_1, q1_2, q1_3, d1, yl, sy); \
            }
        Q4_B4_STEP(0, s0_0, s0_1);
        Q4_B4_STEP(1, s1_0, s1_1);
        Q4_B4_STEP(2, s2_0, s2_1);
        Q4_B4_STEP(3, s3_0, s3_1);
        #undef Q4_B4_STEP
        #undef Q4_DOT_REG
    }

    #define Q4_B4_OUT(TIDX, A0, A1) \
        if (a.T > TIDX) { \
            float t0 = simd_sum(A0), t1 = simd_sum(A1); \
            if (tiisg == 0) { \
                dst[(int64_t)(TIDX) * a.ne01 + r0] = t0; \
                if (r0 + 1 < a.ne01) dst[(int64_t)(TIDX) * a.ne01 + r0 + 1] = t1; \
            } \
        }
    Q4_B4_OUT(0, s0_0, s0_1);
    Q4_B4_OUT(1, s1_0, s1_1);
    Q4_B4_OUT(2, s2_0, s2_1);
    Q4_B4_OUT(3, s3_0, s3_1);
    #undef Q4_B4_OUT
}

// Specialized T==2 Q4_0 batched mat-vec (NR0=4 rows/SG, NSG=2 -> 8 rows/TG, loads yl ONCE per 4 rows, zero branches!)
kernel void ink_mv_q4_0_batch_t2(
        constant ink_mv_q4_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr short NR0 = 4;
    const int r0 = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR0;
    if (r0 >= a.ne01) return;
    const int nb = a.ne00 / QK4_0;
    device const block_q4_0 * ax[NR0];
    for (int r = 0; r < NR0; ++r) ax[r] = (device const block_q4_0 *)(src0 + (uint64_t) min(r0 + r, a.ne01 - 1) * a.nb01);

    const short ix = tiisg / 2;
    const short il = (tiisg % 2) * 8;
    float s0[NR0] = {0.f, 0.f, 0.f, 0.f};
    float s1[NR0] = {0.f, 0.f, 0.f, 0.f};

    for (int ib = ix; ib < nb; ib += 16) {
        const int xoff = ib * QK4_0 + il;
        float yl0[16], yl1[16];
        float sy0 = 0.f, sy1 = 0.f;
        {
            device const float * yb = src1 + xoff;
            for (short i = 0; i < 8; i += 2) {
                sy0 += (yb[i] + yb[i + 1]) + (yb[i + 16] + yb[i + 17]);
                yl0[i] = yb[i]; yl0[i + 1] = yb[i + 1] * (1.f / 256.f);
                yl0[i + 8] = yb[i + 16] * (1.f / 16.f); yl0[i + 9] = yb[i + 17] * (1.f / 4096.f);
            }
        }
        {
            device const float * yb = src1 + a.ne00 + xoff;
            for (short i = 0; i < 8; i += 2) {
                sy1 += (yb[i] + yb[i + 1]) + (yb[i + 16] + yb[i + 17]);
                yl1[i] = yb[i]; yl1[i + 1] = yb[i + 1] * (1.f / 256.f);
                yl1[i + 8] = yb[i + 16] * (1.f / 16.f); yl1[i + 9] = yb[i + 17] * (1.f / 4096.f);
            }
        }
        for (int r = 0; r < NR0; ++r) {
            device const block_q4_0 * b = ax[r] + ib;
            const float d = float(b->d);
            device const uint16_t * p = (device const uint16_t *)(b->qs + il);
            const uint16_t q0 = p[0], q1 = p[1], q2 = p[2], q3 = p[3];
            s0[r] += d * (((q0 & 0x000F) * yl0[0] + (q0 & 0x0F00) * yl0[1] + (q0 & 0x00F0) * yl0[8]  + (q0 & 0xF000) * yl0[9]
                         + (q1 & 0x000F) * yl0[2] + (q1 & 0x0F00) * yl0[3] + (q1 & 0x00F0) * yl0[10] + (q1 & 0xF000) * yl0[11]
                         + (q2 & 0x000F) * yl0[4] + (q2 & 0x0F00) * yl0[5] + (q2 & 0x00F0) * yl0[12] + (q2 & 0xF000) * yl0[13]
                         + (q3 & 0x000F) * yl0[6] + (q3 & 0x0F00) * yl0[7] + (q3 & 0x00F0) * yl0[14] + (q3 & 0xF000) * yl0[15]) - 8.f * sy0);
            s1[r] += d * (((q0 & 0x000F) * yl1[0] + (q0 & 0x0F00) * yl1[1] + (q0 & 0x00F0) * yl1[8]  + (q0 & 0xF000) * yl1[9]
                         + (q1 & 0x000F) * yl1[2] + (q1 & 0x0F00) * yl1[3] + (q1 & 0x00F0) * yl1[10] + (q1 & 0xF000) * yl1[11]
                         + (q2 & 0x000F) * yl1[4] + (q2 & 0x0F00) * yl1[5] + (q2 & 0x00F0) * yl1[12] + (q2 & 0xF000) * yl1[13]
                         + (q3 & 0x000F) * yl1[6] + (q3 & 0x0F00) * yl1[7] + (q3 & 0x00F0) * yl1[14] + (q3 & 0xF000) * yl1[15]) - 8.f * sy1);
        }
    }
    for (int r = 0; r < NR0; ++r) {
        const float t0 = simd_sum(s0[r]), t1 = simd_sum(s1[r]);
        if (tiisg == 0 && r0 + r < a.ne01) {
            dst[r0 + r] = t0;
            dst[a.ne01 + r0 + r] = t1;
        }
    }
}

// Zero-spill Q4_0 dot against 16-element half-block y using register-resident weights
inline float ink_q4_0_dot_y_reg(device const float * yb, float d, uint16_t q0, uint16_t q1, uint16_t q2, uint16_t q3) {
    const float sy = (yb[0] + yb[1]) + (yb[2] + yb[3]) + (yb[4] + yb[5]) + (yb[6] + yb[7])
                   + (yb[16] + yb[17]) + (yb[18] + yb[19]) + (yb[20] + yb[21]) + (yb[22] + yb[23]);
    const float acc = (q0 & 0x000F) * yb[0] + (q0 & 0x0F00) * (yb[1] * (1.f / 256.f)) + (q0 & 0x00F0) * (yb[16] * (1.f / 16.f)) + (q0 & 0xF000) * (yb[17] * (1.f / 4096.f))
                    + (q1 & 0x000F) * yb[2] + (q1 & 0x0F00) * (yb[3] * (1.f / 256.f)) + (q1 & 0x00F0) * (yb[18] * (1.f / 16.f)) + (q1 & 0xF000) * (yb[19] * (1.f / 4096.f))
                    + (q2 & 0x000F) * yb[4] + (q2 & 0x0F00) * (yb[5] * (1.f / 256.f)) + (q2 & 0x00F0) * (yb[20] * (1.f / 16.f)) + (q2 & 0xF000) * (yb[21] * (1.f / 4096.f))
                    + (q3 & 0x000F) * yb[6] + (q3 & 0x0F00) * (yb[7] * (1.f / 256.f)) + (q3 & 0x00F0) * (yb[22] * (1.f / 16.f)) + (q3 & 0xF000) * (yb[23] * (1.f / 4096.f));
    return d * (acc - 8.f * sy);
}

// Batched Q4_0 mat-vec for T <= 8 (zero stack spills: scalar accumulators s0..s7, NSG=4)
kernel void ink_mv_q4_0_batch_t8(
        constant ink_mv_q4_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int r0 = (int) tgpig.x * (int) nsg + (int) sgitg;
    if (r0 >= a.ne01) return;
    const int nb = a.ne00 / QK4_0;
    device const block_q4_0 * ax = (device const block_q4_0 *)(src0 + (uint64_t) r0 * a.nb01);
    const short ix = tiisg / 2;
    const short il = (tiisg % 2) * 8;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;

    for (int ib = ix; ib < nb; ib += 16) {
        device const block_q4_0 * b = ax + ib;
        const float d = float(b->d);
        device const uint16_t * p = (device const uint16_t *)(b->qs + il);
        const uint16_t q0 = p[0], q1 = p[1], q2 = p[2], q3 = p[3];
        const int xoff = ib * QK4_0 + il;
        s0 += ink_q4_0_dot_y_reg(src1 + xoff, d, q0, q1, q2, q3);
        if (a.T > 1) s1 += ink_q4_0_dot_y_reg(src1 + (int64_t) 1 * a.ne00 + xoff, d, q0, q1, q2, q3);
        if (a.T > 2) s2 += ink_q4_0_dot_y_reg(src1 + (int64_t) 2 * a.ne00 + xoff, d, q0, q1, q2, q3);
        if (a.T > 3) s3 += ink_q4_0_dot_y_reg(src1 + (int64_t) 3 * a.ne00 + xoff, d, q0, q1, q2, q3);
        if (a.T > 4) s4 += ink_q4_0_dot_y_reg(src1 + (int64_t) 4 * a.ne00 + xoff, d, q0, q1, q2, q3);
        if (a.T > 5) s5 += ink_q4_0_dot_y_reg(src1 + (int64_t) 5 * a.ne00 + xoff, d, q0, q1, q2, q3);
        if (a.T > 6) s6 += ink_q4_0_dot_y_reg(src1 + (int64_t) 6 * a.ne00 + xoff, d, q0, q1, q2, q3);
        if (a.T > 7) s7 += ink_q4_0_dot_y_reg(src1 + (int64_t) 7 * a.ne00 + xoff, d, q0, q1, q2, q3);
    }
    #define Q4_T8_OUT(TIDX, ACC) if (a.T > TIDX) { const float tot = simd_sum(ACC); if (tiisg == 0) dst[(int64_t)(TIDX) * a.ne01 + r0] = tot; }
    Q4_T8_OUT(0, s0); Q4_T8_OUT(1, s1); Q4_T8_OUT(2, s2); Q4_T8_OUT(3, s3);
    Q4_T8_OUT(4, s4); Q4_T8_OUT(5, s5); Q4_T8_OUT(6, s6); Q4_T8_OUT(7, s7);
    #undef Q4_T8_OUT
}

// Zero-spill Q4_K dot helper (unrolled over i=0..3, no local arrays!)
inline float ink_q4_K_dot_y_reg(
        device const float * y4,
        uint16_t q1_0, uint16_t q1_1, uint16_t q1_2, uint16_t q1_3,
        uint16_t q2_0, uint16_t q2_1, uint16_t q2_2, uint16_t q2_3,
        float d_s0, float d_s1, float d_s4, float d_s5,
        float m_s2, float m_s3, float m_s6, float m_s7) {
    float4 sumy = {0.f, 0.f, 0.f, 0.f};
    float4 acc1 = {0.f, 0.f, 0.f, 0.f};
    float4 acc2 = {0.f, 0.f, 0.f, 0.f};
    #define Q4K_U(I, V1, V2) { \
        const float yl0 = y4[2 * (I) +   0], yl1 = y4[2 * (I) +   1]; \
        const float yl2 = y4[2 * (I) +  32], yl3 = y4[2 * (I) +  33]; \
        const float yh0 = y4[2 * (I) + 128], yh1 = y4[2 * (I) + 129]; \
        const float yh2 = y4[2 * (I) + 160], yh3 = y4[2 * (I) + 161]; \
        sumy[0] += yl0 + yl1; sumy[1] += yl2 + yl3; sumy[2] += yh0 + yh1; sumy[3] += yh2 + yh3; \
        acc1[0] += yl0 * ((V1) & 0x000F); acc1[1] += yl1 * ((V1) & 0x0F00); \
        acc1[2] += yl2 * ((V1) & 0x00F0); acc1[3] += yl3 * ((V1) & 0xF000); \
        acc2[0] += yh0 * ((V2) & 0x000F); acc2[1] += yh1 * ((V2) & 0x0F00); \
        acc2[2] += yh2 * ((V2) & 0x00F0); acc2[3] += yh3 * ((V2) & 0xF000); \
    }
    Q4K_U(0, q1_0, q2_0); Q4K_U(1, q1_1, q2_1); Q4K_U(2, q1_2, q2_2); Q4K_U(3, q1_3, q2_3);
    #undef Q4K_U
    return (acc1[0] + (1.f / 256.f) * acc1[1]) * d_s0
         + (acc1[2] + (1.f / 256.f) * acc1[3]) * d_s1
         + (acc2[0] + (1.f / 256.f) * acc2[1]) * d_s4
         + (acc2[2] + (1.f / 256.f) * acc2[3]) * d_s5
         - (sumy[0] * m_s2 + sumy[1] * m_s3 + sumy[2] * m_s6 + sumy[3] * m_s7);
}

// Specialized T==2 Q4_K batched mat-vec (NR0=2, NSG=2 -> 4 rows/TG, zero stack spills!)
kernel void ink_mv_q4_K_batch_t2(
        constant ink_mv_q4_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr short NR0 = 2;
    const int r0 = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR0;
    if (r0 >= a.ne01) return;
    constexpr uint16_t kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    const short ix = tiisg / 8, it = tiisg % 8, iq = it / 4, ir = it % 4;
    const int nb = a.ne00 / QK_K;
    device const block_q4_K * x0 = (device const block_q4_K *)(src0 + (uint64_t)(r0 + 0) * a.nb01);
    device const block_q4_K * x1 = (device const block_q4_K *)(src0 + (uint64_t) min(r0 + 1, a.ne01 - 1) * a.nb01);
    float s0_0 = 0.f, s1_0 = 0.f, s0_1 = 0.f, s1_1 = 0.f;

    for (int ib = ix; ib < nb; ib += 4) {
        const int xoff = ib * QK_K + 64 * iq + 8 * ir;
        device const float * y0 = src1 + xoff;
        device const float * y1 = src1 + a.ne00 + xoff;
        #define Q4K_T2_ROW(XB, S0, S1) { \
            device const uint16_t * sc = (device const uint16_t *) (XB).scales + iq; \
            device const uint16_t * q1p = (device const uint16_t *) (XB).qs + 16 * iq + 4 * ir; \
            device const uint16_t * q2p = q1p + 32; \
            const uint16_t s01 = sc[0] & kmask1, s23 = sc[2] & kmask1; \
            const uint16_t s45 = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2); \
            const uint16_t s67 = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2); \
            const float d = float((XB).d), dm = float((XB).dmin); \
            const float d_s0 = d * float(s01 & 0xFFu), d_s1 = d * float(s01 >> 8) * (1.f / 16.f); \
            const float d_s4 = d * float(s45 & 0xFFu), d_s5 = d * float(s45 >> 8) * (1.f / 16.f); \
            const float m_s2 = dm * float(s23 & 0xFFu), m_s3 = dm * float(s23 >> 8); \
            const float m_s6 = dm * float(s67 & 0xFFu), m_s7 = dm * float(s67 >> 8); \
            const uint16_t q1_0 = q1p[0], q1_1 = q1p[1], q1_2 = q1p[2], q1_3 = q1p[3]; \
            const uint16_t q2_0 = q2p[0], q2_1 = q2p[1], q2_2 = q2p[2], q2_3 = q2p[3]; \
            S0 += ink_q4_K_dot_y_reg(y0, q1_0, q1_1, q1_2, q1_3, q2_0, q2_1, q2_2, q2_3, d_s0, d_s1, d_s4, d_s5, m_s2, m_s3, m_s6, m_s7); \
            S1 += ink_q4_K_dot_y_reg(y1, q1_0, q1_1, q1_2, q1_3, q2_0, q2_1, q2_2, q2_3, d_s0, d_s1, d_s4, d_s5, m_s2, m_s3, m_s6, m_s7); \
        }
        Q4K_T2_ROW(x0[ib], s0_0, s1_0);
        Q4K_T2_ROW(x1[ib], s0_1, s1_1);
        #undef Q4K_T2_ROW
    }
    const float v00 = simd_sum(s0_0), v01 = simd_sum(s0_1);
    const float v10 = simd_sum(s1_0), v11 = simd_sum(s1_1);
    if (tiisg == 0) {
        dst[r0] = v00;
        dst[a.ne01 + r0] = v10;
        if (r0 + 1 < a.ne01) {
            dst[r0 + 1] = v01;
            dst[a.ne01 + r0 + 1] = v11;
        }
    }
}

// Fast batched Q4_K mat-vec (T <= 8, NSG=4, zero stack spills: scalar s0..s7!)
kernel void ink_mv_q4_K_batch(
        constant ink_mv_q4_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int r0 = (int) tgpig.x * (int) nsg + (int) sgitg;
    if (r0 >= a.ne01) return;
    constexpr uint16_t kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    const short ix = tiisg / 8, it = tiisg % 8, iq = it / 4, ir = it % 4;
    const int nb = a.ne00 / QK_K;

    device const block_q4_K * x = (device const block_q4_K *)(src0 + (uint64_t) r0 * a.nb01);
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;

    for (int ib = ix; ib < nb; ib += 4) {
        device const uint16_t * sc = (device const uint16_t *) x[ib].scales + iq;
        device const uint16_t * q1p = (device const uint16_t *) x[ib].qs + 16 * iq + 4 * ir;
        device const uint16_t * q2p = q1p + 32;
        const uint16_t s01 = sc[0] & kmask1, s23 = sc[2] & kmask1;
        const uint16_t s45 = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
        const uint16_t s67 = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
        const float d = float(x[ib].d), dm = float(x[ib].dmin);
        const float d_s0 = d * float(s01 & 0xFFu), d_s1 = d * float(s01 >> 8) * (1.f / 16.f);
        const float d_s4 = d * float(s45 & 0xFFu), d_s5 = d * float(s45 >> 8) * (1.f / 16.f);
        const float m_s2 = dm * float(s23 & 0xFFu), m_s3 = dm * float(s23 >> 8);
        const float m_s6 = dm * float(s67 & 0xFFu), m_s7 = dm * float(s67 >> 8);
        const uint16_t q1_0 = q1p[0], q1_1 = q1p[1], q1_2 = q1p[2], q1_3 = q1p[3];
        const uint16_t q2_0 = q2p[0], q2_1 = q2p[1], q2_2 = q2p[2], q2_3 = q2p[3];
        const int xoff = ib * QK_K + 64 * iq + 8 * ir;

        #define Q4K_T8_STEP(TIDX, ACC) if (a.T > TIDX) ACC += ink_q4_K_dot_y_reg(src1 + (int64_t)(TIDX) * a.ne00 + xoff, q1_0, q1_1, q1_2, q1_3, q2_0, q2_1, q2_2, q2_3, d_s0, d_s1, d_s4, d_s5, m_s2, m_s3, m_s6, m_s7);
        Q4K_T8_STEP(0, s0); Q4K_T8_STEP(1, s1); Q4K_T8_STEP(2, s2); Q4K_T8_STEP(3, s3);
        Q4K_T8_STEP(4, s4); Q4K_T8_STEP(5, s5); Q4K_T8_STEP(6, s6); Q4K_T8_STEP(7, s7);
        #undef Q4K_T8_STEP
    }
    #define Q4K_T8_OUT(TIDX, ACC) if (a.T > TIDX) { const float tot = simd_sum(ACC); if (tiisg == 0) dst[(int64_t)(TIDX) * a.ne01 + r0] = tot; }
    Q4K_T8_OUT(0, s0); Q4K_T8_OUT(1, s1); Q4K_T8_OUT(2, s2); Q4K_T8_OUT(3, s3);
    Q4K_T8_OUT(4, s4); Q4K_T8_OUT(5, s5); Q4K_T8_OUT(6, s6); Q4K_T8_OUT(7, s7);
    #undef Q4K_T8_OUT
}

// Fast batched Q8_0 mat-vec (T <= 8, NSG=4, zero stack spills -> accelerates INK_CTRL_Q8=1 verify!)
kernel void ink_mv_q8_0_batch(
        constant ink_mv_q4_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int r0 = (int) tgpig.x * (int) nsg + (int) sgitg;
    if (r0 >= a.ne01) return;
    const int nb = a.ne00 / QK8_0;
    device const block_q8_0 * ax = (device const block_q8_0 *)(src0 + (uint64_t) r0 * a.nb01);
    const short ix = tiisg >> 1;
    const short il = (tiisg & 1) * 16;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;

    for (int ib = ix; ib < nb; ib += 16) {
        device const block_q8_0 * b = ax + ib;
        const float d = float(b->d);
        device const uint16_t * qp = (device const uint16_t *)(b->qs + il);
        const float4 w0 = float4(as_type<char4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16)));
        const float4 w1 = float4(as_type<char4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16)));
        const float4 w2 = float4(as_type<char4>((uint32_t) qp[4] | ((uint32_t) qp[5] << 16)));
        const float4 w3 = float4(as_type<char4>((uint32_t) qp[6] | ((uint32_t) qp[7] << 16)));
        const int xoff = ib * QK8_0 + il;
        #define Q8_T8_STEP(TIDX, ACC) if (a.T > TIDX) { \
            device const float4 * y4 = (device const float4 *)(src1 + (int64_t)(TIDX) * a.ne00 + xoff); \
            ACC += d * (dot(y4[0], w0) + dot(y4[1], w1) + dot(y4[2], w2) + dot(y4[3], w3)); \
        }
        Q8_T8_STEP(0, s0); Q8_T8_STEP(1, s1); Q8_T8_STEP(2, s2); Q8_T8_STEP(3, s3);
        Q8_T8_STEP(4, s4); Q8_T8_STEP(5, s5); Q8_T8_STEP(6, s6); Q8_T8_STEP(7, s7);
        #undef Q8_T8_STEP
    }
    #define Q8_T8_OUT(TIDX, ACC) if (a.T > TIDX) { const float tot = simd_sum(ACC); if (tiisg == 0) dst[(int64_t)(TIDX) * a.ne01 + r0] = tot; }
    Q8_T8_OUT(0, s0); Q8_T8_OUT(1, s1); Q8_T8_OUT(2, s2); Q8_T8_OUT(3, s3);
    Q8_T8_OUT(4, s4); Q8_T8_OUT(5, s5); Q8_T8_OUT(6, s6); Q8_T8_OUT(7, s7);
    #undef Q8_T8_OUT
}

// Fast batched F16 mat-vec (T <= 8, zero stack spills: scalar accumulators!)
kernel void ink_mv_f16_batch(
        constant ink_mv_q4_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr int NR0 = 2;
    const int r0 = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR0;
    if (r0 >= a.ne01) return;
    const int n4 = a.ne00 / 4;
    device const half4 * w0 = (device const half4 *)(src0 + (uint64_t)(r0 + 0) * a.nb01);
    device const half4 * w1 = (device const half4 *)(src0 + (uint64_t) min(r0 + 1, a.ne01 - 1) * a.nb01);
    float s0_0 = 0.f, s0_1 = 0.f, s0_2 = 0.f, s0_3 = 0.f, s0_4 = 0.f, s0_5 = 0.f, s0_6 = 0.f, s0_7 = 0.f;
    float s1_0 = 0.f, s1_1 = 0.f, s1_2 = 0.f, s1_3 = 0.f, s1_4 = 0.f, s1_5 = 0.f, s1_6 = 0.f, s1_7 = 0.f;
    for (int i = (int) tiisg; i < n4; i += 32) {
        const float4 fw0 = float4(w0[i]);
        const float4 fw1 = float4(w1[i]);
        #define F16_T8_STEP(TIDX, A0, A1) if (a.T > TIDX) { \
            const float4 yv = *((device const float4 *)(src1 + (int64_t)(TIDX) * a.ne00) + i); \
            A0 += dot(fw0, yv); A1 += dot(fw1, yv); \
        }
        F16_T8_STEP(0, s0_0, s1_0); F16_T8_STEP(1, s0_1, s1_1); F16_T8_STEP(2, s0_2, s1_2); F16_T8_STEP(3, s0_3, s1_3);
        F16_T8_STEP(4, s0_4, s1_4); F16_T8_STEP(5, s0_5, s1_5); F16_T8_STEP(6, s0_6, s1_6); F16_T8_STEP(7, s0_7, s1_7);
        #undef F16_T8_STEP
    }
    #define F16_T8_OUT(TIDX, A0, A1) if (a.T > TIDX) { \
        const float v0 = simd_sum(A0), v1 = simd_sum(A1); \
        if (tiisg == 0) { \
            dst[(int64_t)(TIDX) * a.ne01 + r0] = v0; \
            if (r0 + 1 < a.ne01) dst[(int64_t)(TIDX) * a.ne01 + r0 + 1] = v1; \
        } \
    }
    F16_T8_OUT(0, s0_0, s1_0); F16_T8_OUT(1, s0_1, s1_1); F16_T8_OUT(2, s0_2, s1_2); F16_T8_OUT(3, s0_3, s1_3);
    F16_T8_OUT(4, s0_4, s1_4); F16_T8_OUT(5, s0_5, s1_5); F16_T8_OUT(6, s0_6, s1_6); F16_T8_OUT(7, s0_7, s1_7);
    #undef F16_T8_OUT
}

// Fast Q3_K LM head + fused softcap (NR=4, NSG=2, ib16 -> 90% SIMD lane util on ne00=2304, 4x lower reg pressure!)
struct ink_mv_q3k_softcap_args { int32_t ne00; int32_t ne01; uint64_t nb01; float softcap; };
struct ink_mv_q3k_batch_args   { int32_t ne00; int32_t ne01; int32_t T; int32_t dst_stride; uint64_t nb01; float softcap; };

kernel void ink_mv_q3_K_softcap(
        constant ink_mv_q3k_softcap_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb16 = a.ne00 / 16; // 144 for ne00=2304
    float sumf[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const char * row0 = src0 + (uint64_t) first_row * a.nb01;

    for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
        device const float4 * y4 = (device const float4 *)(src1 + ib16 * 16);
        const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);

        const int ibl = ib16 >> 4;
        const int is  = ib16 & 15;
        const int ip  = is >> 3;
        const int il  = (is >> 1) & 3;
        const int ir  = is & 1;
        const uint8_t q_sh = (uint8_t)(2 * il);
        const uint8_t hm_m = (uint8_t)(1u << (is >> 1));
        const int q_off = 32 * ip + 16 * ir;
        const int h_off = 16 * ir;
        const int sc_hi_idx = 8 + (is & 3);
        const uint8_t sc_hi_sh = (uint8_t)(2 * (is >> 2));

        device const char * p = row0 + (uint64_t) ibl * sizeof(block_q3_K);
        for (int r = 0; r < NR; ++r) {
            if (first_row + r >= a.ne01) break;
            device const block_q3_K * xb = (device const block_q3_K *) p;
            const uint8_t lo_s = is < 8 ? (xb->scales[is] & 0x0Fu) : (xb->scales[is - 8] >> 4);
            const uint8_t hi_s = ((xb->scales[sc_hi_idx] >> sc_hi_sh) & 3u) << 4;
            const float sc = float(xb->d) * float((int)(lo_s | hi_s) - 32);

            device const uint16_t * qp = (device const uint16_t *)(xb->qs + q_off);
            device const uint16_t * hp = (device const uint16_t *)(xb->hmask + h_off);

            const uchar4 q0 = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
            const uchar4 h0 = as_type<uchar4>((uint32_t) hp[0] | ((uint32_t) hp[1] << 16));
            const half4 w0 = half4(char4((q0 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h0 & uchar4(hm_m)) != uchar4(0)));

            const uchar4 q1 = as_type<uchar4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
            const uchar4 h1 = as_type<uchar4>((uint32_t) hp[2] | ((uint32_t) hp[3] << 16));
            const half4 w1 = half4(char4((q1 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h1 & uchar4(hm_m)) != uchar4(0)));

            const uchar4 q2 = as_type<uchar4>((uint32_t) qp[4] | ((uint32_t) qp[5] << 16));
            const uchar4 h2 = as_type<uchar4>((uint32_t) hp[4] | ((uint32_t) hp[5] << 16));
            const half4 w2 = half4(char4((q2 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h2 & uchar4(hm_m)) != uchar4(0)));

            const uchar4 q3 = as_type<uchar4>((uint32_t) qp[6] | ((uint32_t) qp[7] << 16));
            const uchar4 h3 = as_type<uchar4>((uint32_t) hp[6] | ((uint32_t) hp[7] << 16));
            const half4 w3 = half4(char4((q3 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h3 & uchar4(hm_m)) != uchar4(0)));

            const half acc = (dot(y0, w0) + dot(y1, w1)) + (dot(y2, w2) + dot(y3, w3));
            sumf[r] += sc * float(acc);
            p += a.nb01;
        }
    }
    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + r < a.ne01) {
            dst[first_row + r] = a.softcap > 0.0f ? a.softcap * tanh(tot / a.softcap) : tot;
        }
    }
}

// Specialized T==2 Q3_K batched mat-vec + inline softcap (NR=2, NSG=2, zero spills, loads y[0..1] ONCE per 2 rows!)
kernel void ink_mv_q3_K_batch_t2(
        constant ink_mv_q3k_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr int NR = 2;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb16 = a.ne00 / 16;
    float s0_0 = 0.f, s1_0 = 0.f, s0_1 = 0.f, s1_1 = 0.f;
    device const char * row0 = src0 + (uint64_t) first_row * a.nb01;
    device const char * row1 = src0 + (uint64_t) min(first_row + 1, a.ne01 - 1) * a.nb01;

    for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
        device const float4 * ya = (device const float4 *)(src1 + ib16 * 16);
        device const float4 * yb = (device const float4 *)(src1 + a.ne00 + ib16 * 16);
        const half4 y0 = half4(ya[0]), y1 = half4(ya[1]), y2 = half4(ya[2]), y3 = half4(ya[3]);
        const half4 z0 = half4(yb[0]), z1 = half4(yb[1]), z2 = half4(yb[2]), z3 = half4(yb[3]);

        const int ibl = ib16 >> 4, is = ib16 & 15, ip = is >> 3, il = (is >> 1) & 3, ir = is & 1;
        const uint8_t q_sh = (uint8_t)(2 * il);
        const uint8_t hm_m = (uint8_t)(1u << (is >> 1));
        const int q_off = 32 * ip + 16 * ir, h_off = 16 * ir;
        const int sc_hi_idx = 8 + (is & 3);
        const uint8_t sc_hi_sh = (uint8_t)(2 * (is >> 2));

        #define Q3K_T2_ROW(RP, S0, S1) { \
            device const block_q3_K * xb = (device const block_q3_K *)(RP) + ibl; \
            const uint8_t lo_s = is < 8 ? (xb->scales[is] & 0x0Fu) : (xb->scales[is - 8] >> 4); \
            const uint8_t hi_s = ((xb->scales[sc_hi_idx] >> sc_hi_sh) & 3u) << 4; \
            const float sc = float(xb->d) * float((int)(lo_s | hi_s) - 32); \
            device const uint16_t * qp = (device const uint16_t *)(xb->qs + q_off); \
            device const uint16_t * hp = (device const uint16_t *)(xb->hmask + h_off); \
            const uchar4 q0 = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16)); \
            const uchar4 h0 = as_type<uchar4>((uint32_t) hp[0] | ((uint32_t) hp[1] << 16)); \
            const half4 w0 = half4(char4((q0 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h0 & uchar4(hm_m)) != uchar4(0))); \
            const uchar4 q1 = as_type<uchar4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16)); \
            const uchar4 h1 = as_type<uchar4>((uint32_t) hp[2] | ((uint32_t) hp[3] << 16)); \
            const half4 w1 = half4(char4((q1 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h1 & uchar4(hm_m)) != uchar4(0))); \
            const uchar4 q2 = as_type<uchar4>((uint32_t) qp[4] | ((uint32_t) qp[5] << 16)); \
            const uchar4 h2 = as_type<uchar4>((uint32_t) hp[4] | ((uint32_t) hp[5] << 16)); \
            const half4 w2 = half4(char4((q2 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h2 & uchar4(hm_m)) != uchar4(0))); \
            const uchar4 q3 = as_type<uchar4>((uint32_t) qp[6] | ((uint32_t) qp[7] << 16)); \
            const uchar4 h3 = as_type<uchar4>((uint32_t) hp[6] | ((uint32_t) hp[7] << 16)); \
            const half4 w3 = half4(char4((q3 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h3 & uchar4(hm_m)) != uchar4(0))); \
            S0 += sc * float((dot(y0, w0) + dot(y1, w1)) + (dot(y2, w2) + dot(y3, w3))); \
            S1 += sc * float((dot(z0, w0) + dot(z1, w1)) + (dot(z2, w2) + dot(z3, w3))); \
        }
        Q3K_T2_ROW(row0, s0_0, s1_0);
        Q3K_T2_ROW(row1, s0_1, s1_1);
        #undef Q3K_T2_ROW
    }
    const float v00 = simd_sum(s0_0), v01 = simd_sum(s0_1);
    const float v10 = simd_sum(s1_0), v11 = simd_sum(s1_1);
    const int64_t dstr = a.dst_stride > 0 ? (int64_t) a.dst_stride : (int64_t) a.ne01;
    if (tiisg == 0) {
        dst[first_row] = a.softcap > 0.0f ? a.softcap * tanh(v00 / a.softcap) : v00;
        dst[dstr + first_row] = a.softcap > 0.0f ? a.softcap * tanh(v10 / a.softcap) : v10;
        if (first_row + 1 < a.ne01) {
            dst[first_row + 1] = a.softcap > 0.0f ? a.softcap * tanh(v01 / a.softcap) : v01;
            dst[dstr + first_row + 1] = a.softcap > 0.0f ? a.softcap * tanh(v11 / a.softcap) : v11;
        }
    }
}

// Fast batched Q3_K mat-vec + inline softcap (T <= 8, NSG=4, zero stack spills: scalar s0..s7!)
kernel void ink_mv_q3_K_batch(
        constant ink_mv_q3k_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int r0 = (int) tgpig.x * (int) nsg + (int) sgitg;
    if (r0 >= a.ne01) return;
    const int nb16 = a.ne00 / 16;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
    device const block_q3_K * xrow = (device const block_q3_K *)(src0 + (uint64_t) r0 * a.nb01);

    for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
        const int ibl = ib16 >> 4, is = ib16 & 15, ip = is >> 3, il = (is >> 1) & 3, ir = is & 1;
        const uint8_t q_sh = (uint8_t)(2 * il);
        const uint8_t hm_m = (uint8_t)(1u << (is >> 1));

        device const block_q3_K * xb = xrow + ibl;
        const uint8_t lo_s = is < 8 ? (xb->scales[is] & 0x0Fu) : (xb->scales[is - 8] >> 4);
        const uint8_t hi_s = ((xb->scales[8 + (is & 3)] >> (2 * (is >> 2))) & 3u) << 4;
        const float sc = float(xb->d) * float((int)(lo_s | hi_s) - 32);

        device const uint16_t * qp = (device const uint16_t *)(xb->qs + 32 * ip + 16 * ir);
        device const uint16_t * hp = (device const uint16_t *)(xb->hmask + 16 * ir);

        const uchar4 q0 = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
        const uchar4 h0 = as_type<uchar4>((uint32_t) hp[0] | ((uint32_t) hp[1] << 16));
        const half4 w0 = half4(char4((q0 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h0 & uchar4(hm_m)) != uchar4(0)));

        const uchar4 q1 = as_type<uchar4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
        const uchar4 h1 = as_type<uchar4>((uint32_t) hp[2] | ((uint32_t) hp[3] << 16));
        const half4 w1 = half4(char4((q1 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h1 & uchar4(hm_m)) != uchar4(0)));

        const uchar4 q2 = as_type<uchar4>((uint32_t) qp[4] | ((uint32_t) qp[5] << 16));
        const uchar4 h2 = as_type<uchar4>((uint32_t) hp[4] | ((uint32_t) hp[5] << 16));
        const half4 w2 = half4(char4((q2 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h2 & uchar4(hm_m)) != uchar4(0)));

        const uchar4 q3 = as_type<uchar4>((uint32_t) qp[6] | ((uint32_t) qp[7] << 16));
        const uchar4 h3 = as_type<uchar4>((uint32_t) hp[6] | ((uint32_t) hp[7] << 16));
        const half4 w3 = half4(char4((q3 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h3 & uchar4(hm_m)) != uchar4(0)));

        #define Q3K_T8_STEP(TIDX, ACC) if (a.T > TIDX) { \
            device const float4 * y4 = (device const float4 *)(src1 + (int64_t)(TIDX) * a.ne00 + ib16 * 16); \
            ACC += sc * float((dot(half4(y4[0]), w0) + dot(half4(y4[1]), w1)) + (dot(half4(y4[2]), w2) + dot(half4(y4[3]), w3))); \
        }
        Q3K_T8_STEP(0, s0); Q3K_T8_STEP(1, s1); Q3K_T8_STEP(2, s2); Q3K_T8_STEP(3, s3);
        Q3K_T8_STEP(4, s4); Q3K_T8_STEP(5, s5); Q3K_T8_STEP(6, s6); Q3K_T8_STEP(7, s7);
        #undef Q3K_T8_STEP
    }
    const int64_t dstr = a.dst_stride > 0 ? (int64_t) a.dst_stride : (int64_t) a.ne01;
    #define Q3K_T8_OUT(TIDX, ACC) if (a.T > TIDX) { \
        const float tot = simd_sum(ACC); \
        if (tiisg == 0) dst[(int64_t)(TIDX) * dstr + r0] = a.softcap > 0.0f ? a.softcap * tanh(tot / a.softcap) : tot; \
    }
    Q3K_T8_OUT(0, s0); Q3K_T8_OUT(1, s1); Q3K_T8_OUT(2, s2); Q3K_T8_OUT(3, s3);
    Q3K_T8_OUT(4, s4); Q3K_T8_OUT(5, s5); Q3K_T8_OUT(6, s6); Q3K_T8_OUT(7, s7);
    #undef Q3K_T8_OUT
}

// Helper: decode 8 signed IQ2 weights ONCE into two half4s (w0, w1)
inline void ink_decode8_signed_h(uint64_t g, uint8_t signs, thread half4 & w0, thread half4 & w1) {
    const half4 f0 = half4(as_type<uchar4>(uint(g)));
    const half4 f1 = half4(as_type<uchar4>(uint(g >> 32)));
    w0 = select(f0, -f0, bool4(signs & 1, signs & 2, signs & 4, signs & 8));
    w1 = select(f1, -f1, bool4(signs & 16, signs & 32, signs & 64, signs & 128));
}

inline void ink_decode8_iq1s_h(uint32_t g, thread half4 & w0, thread half4 & w1) {
    const uchar4 b = as_type<uchar4>(g);
    w0 = half4(b & uchar4(0x0F));
    w1 = half4(b >> uchar4(4));
}

// Batched deduplicated IQ2_XXS gate_up + situ (T <= 8, NR=4, NSG=4, 3 KB shmem LUTs, 1-tok & 2-tok fast paths, ZERO stack spills!)
kernel void ink_moe_gu_situ_batch_iq2_xxs(
        constant ink_moe_gu_batch_args & a [[buffer(0)]],
        device const char *     bank       [[buffer(1)]],
        device const float *    x          [[buffer(2)]],  // [T][ne00]
        device const int32_t *  u_slots    [[buffer(3)]],
        device const float *    u_rsc      [[buffer(4)]],
        device const uint32_t * u_mask     [[buffer(5)]],
        device const int32_t *  u_count    [[buffer(6)]],
        device float *          hh         [[buffer(7)]],  // [U][T][n_ff]
        threadgroup char *      shmem      [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int u = (int) tgpig.z;
    if (u >= u_count[0]) return;
    const int slot = u_slots[u];
    const uint32_t mask = u_mask[u];
    if (slot < 0 || mask == 0u) return;

    threadgroup uint64_t * svalues  = (threadgroup uint64_t *) shmem;
    threadgroup uint64_t * ssigns64 = svalues + 256;
    {
        const uint tid = (uint) sgitg * 32u + (uint) tiisg;
        const uint nth = (uint) nsg * 32u;
        for (uint i = tid; i < 256u; i += nth) svalues[i]  = iq2xxs_grid[i];
        for (uint i = tid; i < 128u; i += nth) ssigns64[i] = ksigns64[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.n_ff) return;

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int nb32 = (a.ne00 / QK_K) * (QK_K / 32);
    const float sc = 0.25f * u_rsc[u];
    const uint32_t m_rem = mask & (mask - 1u);

    // Path 1: single token (1-pass shmem LUTs, loads x[t0] ONCE for 4 gate + 4 up rows)
    if (m_rem == 0u) {
        const int t0 = (int) ctz(mask);
        device const float * xt = x + (int64_t) t0 * a.ne00;
        device const char * g_row0 = ebase + (uint64_t) first_row * a.nb01;
        device const char * u_row0 = ebase + (uint64_t)(first_row + a.n_ff) * a.nb01;
        float sum_g[NR] = {0, 0, 0, 0}, sum_u[NR] = {0, 0, 0, 0};
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            device const float4 * y4 = (device const float4 *)(xt + 32 * ib32);
            const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);
            const half4 y4v = half4(y4[4]), y5 = half4(y4[5]), y6 = half4(y4[6]), y7 = half4(y4[7]);
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            const uint64_t blk_off = (uint64_t) ibl * sizeof(block_iq2_xxs);
            device const char * gp = g_row0 + blk_off;
            for (int r = 0; r < NR; ++r) {
                device const block_iq2_xxs * xr = (device const block_iq2_xxs *) gp;
                device const uint16_t * q2 = xr->qs + 4 * ib;
                const uint32_t aux01 = (uint32_t) q2[0] | ((uint32_t) q2[1] << 16);
                const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
                const uchar4 a8 = as_type<uchar4>(aux01);
                const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
                float s = ink_dot8_signed_h64(y0,  y1, svalues[a8.x], ssigns64[ aux32        & 127u]);
                s      += ink_dot8_signed_h64(y2,  y3, svalues[a8.y], ssigns64[(aux32 >>  7) & 127u]);
                s      += ink_dot8_signed_h64(y4v, y5, svalues[a8.z], ssigns64[(aux32 >> 14) & 127u]);
                s      += ink_dot8_signed_h64(y6,  y7, svalues[a8.w], ssigns64[(aux32 >> 21) & 127u]);
                sum_g[r] += d * s;
                gp += a.nb01;
            }
            device const char * up = u_row0 + blk_off;
            for (int r = 0; r < NR; ++r) {
                device const block_iq2_xxs * xr = (device const block_iq2_xxs *) up;
                device const uint16_t * q2 = xr->qs + 4 * ib;
                const uint32_t aux01 = (uint32_t) q2[0] | ((uint32_t) q2[1] << 16);
                const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
                const uchar4 a8 = as_type<uchar4>(aux01);
                const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
                float s = ink_dot8_signed_h64(y0,  y1, svalues[a8.x], ssigns64[ aux32        & 127u]);
                s      += ink_dot8_signed_h64(y2,  y3, svalues[a8.y], ssigns64[(aux32 >>  7) & 127u]);
                s      += ink_dot8_signed_h64(y4v, y5, svalues[a8.z], ssigns64[(aux32 >> 14) & 127u]);
                s      += ink_dot8_signed_h64(y6,  y7, svalues[a8.w], ssigns64[(aux32 >> 21) & 127u]);
                sum_u[r] += d * s;
                up += a.nb01;
            }
        }
        for (int r = 0; r < NR; ++r) {
            const float g = simd_sum(sum_g[r]) * sc, uv = simd_sum(sum_u[r]) * sc;
            if (tiisg == 0 && first_row + r < a.n_ff) hh[((int64_t) u * a.T + t0) * a.n_ff + first_row + r] = ink_situ_val(g, uv, a.beta, a.lambda);
        }
        return;
    }

    // Path 2: 2 shared tokens (loads x[t0] & x[t1] ONCE across 8 rows, unpacks each 8-wt chunk ONCE for both tokens!)
    if ((m_rem & (m_rem - 1u)) == 0u) {
        const int t0 = (int) ctz(mask);
        const int t1 = (int) ctz(m_rem);
        device const float * xt0 = x + (int64_t) t0 * a.ne00;
        device const float * xt1 = x + (int64_t) t1 * a.ne00;
        device const char * g_row0 = ebase + (uint64_t) first_row * a.nb01;
        device const char * u_row0 = ebase + (uint64_t)(first_row + a.n_ff) * a.nb01;
        float sg0[NR] = {0, 0, 0, 0}, sg1[NR] = {0, 0, 0, 0};
        float su0[NR] = {0, 0, 0, 0}, su1[NR] = {0, 0, 0, 0};
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            device const float4 * ya = (device const float4 *)(xt0 + 32 * ib32);
            device const float4 * yb = (device const float4 *)(xt1 + 32 * ib32);
            const half4 y0 = half4(ya[0]), y1 = half4(ya[1]), y2 = half4(ya[2]), y3 = half4(ya[3]);
            const half4 y4v = half4(ya[4]), y5 = half4(ya[5]), y6 = half4(ya[6]), y7 = half4(ya[7]);
            const half4 z0 = half4(yb[0]), z1 = half4(yb[1]), z2 = half4(yb[2]), z3 = half4(yb[3]);
            const half4 z4v = half4(yb[4]), z5 = half4(yb[5]), z6 = half4(yb[6]), z7 = half4(yb[7]);
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            const uint64_t blk_off = (uint64_t) ibl * sizeof(block_iq2_xxs);
            #define XXS_2TOK_ROW(PTR, A0, A1) { \
                device const block_iq2_xxs * xr = (device const block_iq2_xxs *)(PTR); \
                device const uint16_t * q2 = xr->qs + 4 * ib; \
                const uint32_t aux01 = (uint32_t) q2[0] | ((uint32_t) q2[1] << 16); \
                const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16); \
                const uchar4 a8 = as_type<uchar4>(aux01); \
                const float d = float(xr->d) * (0.5f + float(aux32 >> 28)); \
                half4 w0, w1; \
                ink_decode8_signed_h64(svalues[a8.x], ssigns64[ aux32        & 127u], w0, w1); \
                half p0 = dot(y0, w0) + dot(y1, w1), p1 = dot(z0, w0) + dot(z1, w1); \
                ink_decode8_signed_h64(svalues[a8.y], ssigns64[(aux32 >>  7) & 127u], w0, w1); \
                p0 += dot(y2, w0) + dot(y3, w1); p1 += dot(z2, w0) + dot(z3, w1); \
                ink_decode8_signed_h64(svalues[a8.z], ssigns64[(aux32 >> 14) & 127u], w0, w1); \
                p0 += dot(y4v, w0) + dot(y5, w1); p1 += dot(z4v, w0) + dot(z5, w1); \
                ink_decode8_signed_h64(svalues[a8.w], ssigns64[(aux32 >> 21) & 127u], w0, w1); \
                p0 += dot(y6, w0) + dot(y7, w1); p1 += dot(z6, w0) + dot(z7, w1); \
                A0 += d * float(p0); A1 += d * float(p1); \
            }
            device const char * gp = g_row0 + blk_off;
            for (int r = 0; r < NR; ++r) { XXS_2TOK_ROW(gp, sg0[r], sg1[r]); gp += a.nb01; }
            device const char * up = u_row0 + blk_off;
            for (int r = 0; r < NR; ++r) { XXS_2TOK_ROW(up, su0[r], su1[r]); up += a.nb01; }
            #undef XXS_2TOK_ROW
        }
        for (int r = 0; r < NR; ++r) {
            const float g0 = simd_sum(sg0[r]) * sc, u0 = simd_sum(su0[r]) * sc;
            const float g1 = simd_sum(sg1[r]) * sc, u1 = simd_sum(su1[r]) * sc;
            if (tiisg == 0 && first_row + r < a.n_ff) {
                hh[((int64_t) u * a.T + t0) * a.n_ff + first_row + r] = ink_situ_val(g0, u0, a.beta, a.lambda);
                hh[((int64_t) u * a.T + t1) * a.n_ff + first_row + r] = ink_situ_val(g1, u1, a.beta, a.lambda);
            }
        }
        return;
    }

    // Path 3: 3..8 shared tokens (zero stack spills: scalar sg0..sg7, su0..su7 + shmem LUTs!)
    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        if (row >= a.n_ff) break;
        float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f, sg4 = 0.f, sg5 = 0.f, sg6 = 0.f, sg7 = 0.f;
        float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f, su4 = 0.f, su5 = 0.f, su6 = 0.f, su7 = 0.f;
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            #define XXS_MT_DOT(TIDX, ACC) if (mask & (1u << (TIDX))) { \
                device const float4 * y4 = (device const float4 *)(x + (int64_t)(TIDX) * a.ne00 + 32 * ib32); \
                ACC += d * float(dot(half4(y4[0]), w0) + dot(half4(y4[1]), w1) + dot(half4(y4[2]), w2) + dot(half4(y4[3]), w3) \
                               + dot(half4(y4[4]), w4) + dot(half4(y4[5]), w5) + dot(half4(y4[6]), w6) + dot(half4(y4[7]), w7)); \
            }
            {
                device const block_iq2_xxs * xr = (device const block_iq2_xxs *)(ebase + (uint64_t) row * a.nb01) + ibl;
                device const uint16_t * q2 = xr->qs + 4 * ib;
                const uint32_t aux01 = (uint32_t) q2[0] | ((uint32_t) q2[1] << 16);
                const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
                const uchar4 a8 = as_type<uchar4>(aux01);
                const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
                half4 w0, w1, w2, w3, w4, w5, w6, w7;
                ink_decode8_signed_h64(svalues[a8.x], ssigns64[ aux32        & 127u], w0, w1);
                ink_decode8_signed_h64(svalues[a8.y], ssigns64[(aux32 >>  7) & 127u], w2, w3);
                ink_decode8_signed_h64(svalues[a8.z], ssigns64[(aux32 >> 14) & 127u], w4, w5);
                ink_decode8_signed_h64(svalues[a8.w], ssigns64[(aux32 >> 21) & 127u], w6, w7);
                XXS_MT_DOT(0, sg0); XXS_MT_DOT(1, sg1); XXS_MT_DOT(2, sg2); XXS_MT_DOT(3, sg3);
                XXS_MT_DOT(4, sg4); XXS_MT_DOT(5, sg5); XXS_MT_DOT(6, sg6); XXS_MT_DOT(7, sg7);
            }
            {
                device const block_iq2_xxs * xr = (device const block_iq2_xxs *)(ebase + (uint64_t)(row + a.n_ff) * a.nb01) + ibl;
                device const uint16_t * q2 = xr->qs + 4 * ib;
                const uint32_t aux01 = (uint32_t) q2[0] | ((uint32_t) q2[1] << 16);
                const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
                const uchar4 a8 = as_type<uchar4>(aux01);
                const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
                half4 w0, w1, w2, w3, w4, w5, w6, w7;
                ink_decode8_signed_h64(svalues[a8.x], ssigns64[ aux32        & 127u], w0, w1);
                ink_decode8_signed_h64(svalues[a8.y], ssigns64[(aux32 >>  7) & 127u], w2, w3);
                ink_decode8_signed_h64(svalues[a8.z], ssigns64[(aux32 >> 14) & 127u], w4, w5);
                ink_decode8_signed_h64(svalues[a8.w], ssigns64[(aux32 >> 21) & 127u], w6, w7);
                XXS_MT_DOT(0, su0); XXS_MT_DOT(1, su1); XXS_MT_DOT(2, su2); XXS_MT_DOT(3, su3);
                XXS_MT_DOT(4, su4); XXS_MT_DOT(5, su5); XXS_MT_DOT(6, su6); XXS_MT_DOT(7, su7);
            }
            #undef XXS_MT_DOT
        }
        #define XXS_MT_OUT(TIDX, SG, SU) if (mask & (1u << (TIDX))) { \
            const float g = simd_sum(SG) * sc, uv = simd_sum(SU) * sc; \
            if (tiisg == 0) hh[((int64_t) u * a.T + (TIDX)) * a.n_ff + row] = ink_situ_val(g, uv, a.beta, a.lambda); \
        }
        XXS_MT_OUT(0, sg0, su0); XXS_MT_OUT(1, sg1, su1); XXS_MT_OUT(2, sg2, su2); XXS_MT_OUT(3, sg3, su3);
        XXS_MT_OUT(4, sg4, su4); XXS_MT_OUT(5, sg5, su5); XXS_MT_OUT(6, sg6, su6); XXS_MT_OUT(7, sg7, su7);
        #undef XXS_MT_OUT
    }
}

// Batched deduplicated IQ2_XS gate_up + situ (T <= 8, NR=4, NSG=4, 5 KB shmem LUTs, 1-tok & 2-tok fast paths, ZERO stack spills!)
kernel void ink_moe_gu_situ_batch_iq2_xs(
        constant ink_moe_gu_batch_args & a [[buffer(0)]],
        device const char *     bank       [[buffer(1)]],
        device const float *    x          [[buffer(2)]],
        device const int32_t *  u_slots    [[buffer(3)]],
        device const float *    u_rsc      [[buffer(4)]],
        device const uint32_t * u_mask     [[buffer(5)]],
        device const int32_t *  u_count    [[buffer(6)]],
        device float *          hh         [[buffer(7)]],
        threadgroup char *      shmem      [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int u = (int) tgpig.z;
    if (u >= u_count[0]) return;
    const int slot = u_slots[u];
    const uint32_t mask = u_mask[u];
    if (slot < 0 || mask == 0u) return;

    threadgroup uint64_t * svalues  = (threadgroup uint64_t *) shmem;
    threadgroup uint64_t * ssigns64 = svalues + 512;
    {
        const uint tid = (uint) sgitg * 32u + (uint) tiisg;
        const uint nth = (uint) nsg * 32u;
        for (uint i = tid; i < 512u; i += nth) svalues[i]  = iq2xs_grid[i];
        for (uint i = tid; i < 128u; i += nth) ssigns64[i] = ksigns64[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.n_ff) return;

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int nb32 = (a.ne00 / QK_K) * (QK_K / 32);
    const float sc = 0.25f * u_rsc[u];
    const uint32_t m_rem = mask & (mask - 1u);

    if (m_rem == 0u) {
        const int t0 = (int) ctz(mask);
        device const float * xt = x + (int64_t) t0 * a.ne00;
        device const char * g_row0 = ebase + (uint64_t) first_row * a.nb01;
        device const char * u_row0 = ebase + (uint64_t)(first_row + a.n_ff) * a.nb01;
        float sum_g[NR] = {0, 0, 0, 0}, sum_u[NR] = {0, 0, 0, 0};
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            device const float4 * y4 = (device const float4 *)(xt + 32 * ib32);
            const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);
            const half4 y4v = half4(y4[4]), y5 = half4(y4[5]), y6 = half4(y4[6]), y7 = half4(y4[7]);
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            const uint64_t blk_off = (uint64_t) ibl * sizeof(block_iq2_xs);
            device const char * gp = g_row0 + blk_off;
            for (int r = 0; r < NR; ++r) {
                device const block_iq2_xs * xr = (device const block_iq2_xs *) gp;
                device const uint16_t * q2 = xr->qs + 4 * ib;
                const uint8_t scb = xr->scales[ib];
                const float db = float(xr->d), d1 = db * (0.5f + float(scb & 0xf)), d2 = db * (0.5f + float(scb >> 4));
                const float s1 = ink_dot8_signed_h64(y0,  y1, svalues[q2[0] & 511u], ssigns64[q2[0] >> 9])
                               + ink_dot8_signed_h64(y2,  y3, svalues[q2[1] & 511u], ssigns64[q2[1] >> 9]);
                const float s2 = ink_dot8_signed_h64(y4v, y5, svalues[q2[2] & 511u], ssigns64[q2[2] >> 9])
                               + ink_dot8_signed_h64(y6,  y7, svalues[q2[3] & 511u], ssigns64[q2[3] >> 9]);
                sum_g[r] += d1 * s1 + d2 * s2;
                gp += a.nb01;
            }
            device const char * up = u_row0 + blk_off;
            for (int r = 0; r < NR; ++r) {
                device const block_iq2_xs * xr = (device const block_iq2_xs *) up;
                device const uint16_t * q2 = xr->qs + 4 * ib;
                const uint8_t scb = xr->scales[ib];
                const float db = float(xr->d), d1 = db * (0.5f + float(scb & 0xf)), d2 = db * (0.5f + float(scb >> 4));
                const float s1 = ink_dot8_signed_h64(y0,  y1, svalues[q2[0] & 511u], ssigns64[q2[0] >> 9])
                               + ink_dot8_signed_h64(y2,  y3, svalues[q2[1] & 511u], ssigns64[q2[1] >> 9]);
                const float s2 = ink_dot8_signed_h64(y4v, y5, svalues[q2[2] & 511u], ssigns64[q2[2] >> 9])
                               + ink_dot8_signed_h64(y6,  y7, svalues[q2[3] & 511u], ssigns64[q2[3] >> 9]);
                sum_u[r] += d1 * s1 + d2 * s2;
                up += a.nb01;
            }
        }
        for (int r = 0; r < NR; ++r) {
            const float g = simd_sum(sum_g[r]) * sc, uv = simd_sum(sum_u[r]) * sc;
            if (tiisg == 0 && first_row + r < a.n_ff) hh[((int64_t) u * a.T + t0) * a.n_ff + first_row + r] = ink_situ_val(g, uv, a.beta, a.lambda);
        }
        return;
    }

    if ((m_rem & (m_rem - 1u)) == 0u) {
        const int t0 = (int) ctz(mask);
        const int t1 = (int) ctz(m_rem);
        device const float * xt0 = x + (int64_t) t0 * a.ne00;
        device const float * xt1 = x + (int64_t) t1 * a.ne00;
        device const char * g_row0 = ebase + (uint64_t) first_row * a.nb01;
        device const char * u_row0 = ebase + (uint64_t)(first_row + a.n_ff) * a.nb01;
        float sg0[NR] = {0, 0, 0, 0}, sg1[NR] = {0, 0, 0, 0};
        float su0[NR] = {0, 0, 0, 0}, su1[NR] = {0, 0, 0, 0};
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            device const float4 * ya = (device const float4 *)(xt0 + 32 * ib32);
            device const float4 * yb = (device const float4 *)(xt1 + 32 * ib32);
            const half4 y0 = half4(ya[0]), y1 = half4(ya[1]), y2 = half4(ya[2]), y3 = half4(ya[3]);
            const half4 y4v = half4(ya[4]), y5 = half4(ya[5]), y6 = half4(ya[6]), y7 = half4(ya[7]);
            const half4 z0 = half4(yb[0]), z1 = half4(yb[1]), z2 = half4(yb[2]), z3 = half4(yb[3]);
            const half4 z4v = half4(yb[4]), z5 = half4(yb[5]), z6 = half4(yb[6]), z7 = half4(yb[7]);
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            const uint64_t blk_off = (uint64_t) ibl * sizeof(block_iq2_xs);
            #define XS_2TOK_ROW(PTR, A0, A1) { \
                device const block_iq2_xs * xr = (device const block_iq2_xs *)(PTR); \
                device const uint16_t * q2 = xr->qs + 4 * ib; \
                const uint8_t scb = xr->scales[ib]; \
                const float db = float(xr->d), d1 = db * (0.5f + float(scb & 0xf)), d2 = db * (0.5f + float(scb >> 4)); \
                half4 w0, w1; \
                ink_decode8_signed_h64(svalues[q2[0] & 511u], ssigns64[q2[0] >> 9], w0, w1); \
                half p0a = dot(y0, w0) + dot(y1, w1), p1a = dot(z0, w0) + dot(z1, w1); \
                ink_decode8_signed_h64(svalues[q2[1] & 511u], ssigns64[q2[1] >> 9], w0, w1); \
                p0a += dot(y2, w0) + dot(y3, w1); p1a += dot(z2, w0) + dot(z3, w1); \
                ink_decode8_signed_h64(svalues[q2[2] & 511u], ssigns64[q2[2] >> 9], w0, w1); \
                half p0b = dot(y4v, w0) + dot(y5, w1), p1b = dot(z4v, w0) + dot(z5, w1); \
                ink_decode8_signed_h64(svalues[q2[3] & 511u], ssigns64[q2[3] >> 9], w0, w1); \
                p0b += dot(y6, w0) + dot(y7, w1); p1b += dot(z6, w0) + dot(z7, w1); \
                A0 += d1 * float(p0a) + d2 * float(p0b); A1 += d1 * float(p1a) + d2 * float(p1b); \
            }
            device const char * gp = g_row0 + blk_off;
            for (int r = 0; r < NR; ++r) { XS_2TOK_ROW(gp, sg0[r], sg1[r]); gp += a.nb01; }
            device const char * up = u_row0 + blk_off;
            for (int r = 0; r < NR; ++r) { XS_2TOK_ROW(up, su0[r], su1[r]); up += a.nb01; }
            #undef XS_2TOK_ROW
        }
        for (int r = 0; r < NR; ++r) {
            const float g0 = simd_sum(sg0[r]) * sc, u0 = simd_sum(su0[r]) * sc;
            const float g1 = simd_sum(sg1[r]) * sc, u1 = simd_sum(su1[r]) * sc;
            if (tiisg == 0 && first_row + r < a.n_ff) {
                hh[((int64_t) u * a.T + t0) * a.n_ff + first_row + r] = ink_situ_val(g0, u0, a.beta, a.lambda);
                hh[((int64_t) u * a.T + t1) * a.n_ff + first_row + r] = ink_situ_val(g1, u1, a.beta, a.lambda);
            }
        }
        return;
    }

    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        if (row >= a.n_ff) break;
        float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f, sg4 = 0.f, sg5 = 0.f, sg6 = 0.f, sg7 = 0.f;
        float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f, su4 = 0.f, su5 = 0.f, su6 = 0.f, su7 = 0.f;
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            #define XS_MT_DOT(TIDX, ACC) if (mask & (1u << (TIDX))) { \
                device const float4 * y4 = (device const float4 *)(x + (int64_t)(TIDX) * a.ne00 + 32 * ib32); \
                const float p1 = float(dot(half4(y4[0]), w0) + dot(half4(y4[1]), w1) + dot(half4(y4[2]), w2) + dot(half4(y4[3]), w3)); \
                const float p2 = float(dot(half4(y4[4]), w4) + dot(half4(y4[5]), w5) + dot(half4(y4[6]), w6) + dot(half4(y4[7]), w7)); \
                ACC += d1 * p1 + d2 * p2; \
            }
            {
                device const block_iq2_xs * xr = (device const block_iq2_xs *)(ebase + (uint64_t) row * a.nb01) + ibl;
                device const uint16_t * q2 = xr->qs + 4 * ib;
                const uint8_t scb = xr->scales[ib];
                const float db = float(xr->d), d1 = db * (0.5f + float(scb & 0xf)), d2 = db * (0.5f + float(scb >> 4));
                half4 w0, w1, w2, w3, w4, w5, w6, w7;
                ink_decode8_signed_h64(svalues[q2[0] & 511u], ssigns64[q2[0] >> 9], w0, w1);
                ink_decode8_signed_h64(svalues[q2[1] & 511u], ssigns64[q2[1] >> 9], w2, w3);
                ink_decode8_signed_h64(svalues[q2[2] & 511u], ssigns64[q2[2] >> 9], w4, w5);
                ink_decode8_signed_h64(svalues[q2[3] & 511u], ssigns64[q2[3] >> 9], w6, w7);
                XS_MT_DOT(0, sg0); XS_MT_DOT(1, sg1); XS_MT_DOT(2, sg2); XS_MT_DOT(3, sg3);
                XS_MT_DOT(4, sg4); XS_MT_DOT(5, sg5); XS_MT_DOT(6, sg6); XS_MT_DOT(7, sg7);
            }
            {
                device const block_iq2_xs * xr = (device const block_iq2_xs *)(ebase + (uint64_t)(row + a.n_ff) * a.nb01) + ibl;
                device const uint16_t * q2 = xr->qs + 4 * ib;
                const uint8_t scb = xr->scales[ib];
                const float db = float(xr->d), d1 = db * (0.5f + float(scb & 0xf)), d2 = db * (0.5f + float(scb >> 4));
                half4 w0, w1, w2, w3, w4, w5, w6, w7;
                ink_decode8_signed_h64(svalues[q2[0] & 511u], ssigns64[q2[0] >> 9], w0, w1);
                ink_decode8_signed_h64(svalues[q2[1] & 511u], ssigns64[q2[1] >> 9], w2, w3);
                ink_decode8_signed_h64(svalues[q2[2] & 511u], ssigns64[q2[2] >> 9], w4, w5);
                ink_decode8_signed_h64(svalues[q2[3] & 511u], ssigns64[q2[3] >> 9], w6, w7);
                XS_MT_DOT(0, su0); XS_MT_DOT(1, su1); XS_MT_DOT(2, su2); XS_MT_DOT(3, su3);
                XS_MT_DOT(4, su4); XS_MT_DOT(5, su5); XS_MT_DOT(6, su6); XS_MT_DOT(7, su7);
            }
            #undef XS_MT_DOT
        }
        #define XS_MT_OUT(TIDX, SG, SU) if (mask & (1u << (TIDX))) { \
            const float g = simd_sum(SG) * sc, uv = simd_sum(SU) * sc; \
            if (tiisg == 0) hh[((int64_t) u * a.T + (TIDX)) * a.n_ff + row] = ink_situ_val(g, uv, a.beta, a.lambda); \
        }
        XS_MT_OUT(0, sg0, su0); XS_MT_OUT(1, sg1, su1); XS_MT_OUT(2, sg2, su2); XS_MT_OUT(3, sg3, su3);
        XS_MT_OUT(4, sg4, su4); XS_MT_OUT(5, sg5, su5); XS_MT_OUT(6, sg6, su6); XS_MT_OUT(7, sg7, su7);
        #undef XS_MT_OUT
    }
}

kernel void ink_moe_gu_situ_batch_iq2_s(
        constant ink_moe_gu_batch_args & a [[buffer(0)]],
        device const char *     bank       [[buffer(1)]],
        device const float *    x          [[buffer(2)]],
        device const int32_t *  u_slots    [[buffer(3)]],
        device const float *    u_rsc      [[buffer(4)]],
        device const uint32_t * u_mask     [[buffer(5)]],
        device const int32_t *  u_count    [[buffer(6)]],
        device float *          hh         [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int u = (int) tgpig.z;
    if (u >= u_count[0]) return;
    const int slot = u_slots[u];
    const uint32_t mask = u_mask[u];
    if (slot < 0 || mask == 0u) return;

    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.n_ff) return;

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int nb32 = (a.ne00 / QK_K) * (QK_K / 32);
    const float sc = 0.25f * u_rsc[u];

    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = (int) ctz(mask);
        device const float * xt = x + (int64_t) t0 * a.ne00;
        float sum_g[NR] = {0, 0, 0, 0}, sum_u[NR] = {0, 0, 0, 0};
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            device const float4 * y4 = (device const float4 *)(xt + 32 * ib32);
            const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);
            const half4 y4v = half4(y4[4]), y5 = half4(y4[5]), y6 = half4(y4[6]), y7 = half4(y4[7]);
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            for (int r = 0; r < NR; ++r) {
                const int row = first_row + r;
                if (row >= a.n_ff) break;
                {
                    device const block_iq2_s * xr = (device const block_iq2_s *)(ebase + (uint64_t) row * a.nb01) + ibl;
                    device const uint8_t * qs = xr->qs + 4 * ib;
                    device const uint8_t * signs = qs + QK_K / 8;
                    const uint qh = (uint) xr->qh[ib];
                    const uint8_t scb = xr->scales[ib];
                    const float db = float(xr->d), d1 = db * (0.5f + float(scb & 0xf)), d2 = db * (0.5f + float(scb >> 4));
                    const float s1 = ink_dot8_signed_h(y0,  y1, iq2s_grid[qs[0] | ((qh << 8) & 0x300u)], signs[0])
                                   + ink_dot8_signed_h(y2,  y3, iq2s_grid[qs[1] | ((qh << 6) & 0x300u)], signs[1]);
                    const float s2 = ink_dot8_signed_h(y4v, y5, iq2s_grid[qs[2] | ((qh << 4) & 0x300u)], signs[2])
                                   + ink_dot8_signed_h(y6,  y7, iq2s_grid[qs[3] | ((qh << 2) & 0x300u)], signs[3]);
                    sum_g[r] += d1 * s1 + d2 * s2;
                }
                {
                    device const block_iq2_s * xr = (device const block_iq2_s *)(ebase + (uint64_t)(row + a.n_ff) * a.nb01) + ibl;
                    device const uint8_t * qs = xr->qs + 4 * ib;
                    device const uint8_t * signs = qs + QK_K / 8;
                    const uint qh = (uint) xr->qh[ib];
                    const uint8_t scb = xr->scales[ib];
                    const float db = float(xr->d), d1 = db * (0.5f + float(scb & 0xf)), d2 = db * (0.5f + float(scb >> 4));
                    const float s1 = ink_dot8_signed_h(y0,  y1, iq2s_grid[qs[0] | ((qh << 8) & 0x300u)], signs[0])
                                   + ink_dot8_signed_h(y2,  y3, iq2s_grid[qs[1] | ((qh << 6) & 0x300u)], signs[1]);
                    const float s2 = ink_dot8_signed_h(y4v, y5, iq2s_grid[qs[2] | ((qh << 4) & 0x300u)], signs[2])
                                   + ink_dot8_signed_h(y6,  y7, iq2s_grid[qs[3] | ((qh << 2) & 0x300u)], signs[3]);
                    sum_u[r] += d1 * s1 + d2 * s2;
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            const float g = simd_sum(sum_g[r]) * sc, uv = simd_sum(sum_u[r]) * sc;
            if (tiisg == 0 && first_row + r < a.n_ff) hh[((int64_t) u * a.T + t0) * a.n_ff + first_row + r] = ink_situ_val(g, uv, a.beta, a.lambda);
        }
        return;
    }

    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        if (row >= a.n_ff) break;
        float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f, sg4 = 0.f, sg5 = 0.f, sg6 = 0.f, sg7 = 0.f;
        float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f, su4 = 0.f, su5 = 0.f, su6 = 0.f, su7 = 0.f;
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            #define IQ2S_MT_DOT(TIDX, ACC) if (mask & (1u << (TIDX))) { \
                device const float4 * y4 = (device const float4 *)(x + (int64_t)(TIDX) * a.ne00 + 32 * ib32); \
                const float p1 = float(dot(half4(y4[0]), w0) + dot(half4(y4[1]), w1) + dot(half4(y4[2]), w2) + dot(half4(y4[3]), w3)); \
                const float p2 = float(dot(half4(y4[4]), w4) + dot(half4(y4[5]), w5) + dot(half4(y4[6]), w6) + dot(half4(y4[7]), w7)); \
                ACC += d1 * p1 + d2 * p2; \
            }
            {
                device const block_iq2_s * xr = (device const block_iq2_s *)(ebase + (uint64_t) row * a.nb01) + ibl;
                device const uint8_t * qs = xr->qs + 4 * ib;
                device const uint8_t * signs = qs + QK_K / 8;
                const uint qh = (uint) xr->qh[ib];
                const uint8_t scb = xr->scales[ib];
                const float db = float(xr->d), d1 = db * (0.5f + float(scb & 0xf)), d2 = db * (0.5f + float(scb >> 4));
                half4 w0, w1, w2, w3, w4, w5, w6, w7;
                ink_decode8_signed_h(iq2s_grid[qs[0] | ((qh << 8) & 0x300u)], signs[0], w0, w1);
                ink_decode8_signed_h(iq2s_grid[qs[1] | ((qh << 6) & 0x300u)], signs[1], w2, w3);
                ink_decode8_signed_h(iq2s_grid[qs[2] | ((qh << 4) & 0x300u)], signs[2], w4, w5);
                ink_decode8_signed_h(iq2s_grid[qs[3] | ((qh << 2) & 0x300u)], signs[3], w6, w7);
                IQ2S_MT_DOT(0, sg0); IQ2S_MT_DOT(1, sg1); IQ2S_MT_DOT(2, sg2); IQ2S_MT_DOT(3, sg3);
                IQ2S_MT_DOT(4, sg4); IQ2S_MT_DOT(5, sg5); IQ2S_MT_DOT(6, sg6); IQ2S_MT_DOT(7, sg7);
            }
            {
                device const block_iq2_s * xr = (device const block_iq2_s *)(ebase + (uint64_t)(row + a.n_ff) * a.nb01) + ibl;
                device const uint8_t * qs = xr->qs + 4 * ib;
                device const uint8_t * signs = qs + QK_K / 8;
                const uint qh = (uint) xr->qh[ib];
                const uint8_t scb = xr->scales[ib];
                const float db = float(xr->d), d1 = db * (0.5f + float(scb & 0xf)), d2 = db * (0.5f + float(scb >> 4));
                half4 w0, w1, w2, w3, w4, w5, w6, w7;
                ink_decode8_signed_h(iq2s_grid[qs[0] | ((qh << 8) & 0x300u)], signs[0], w0, w1);
                ink_decode8_signed_h(iq2s_grid[qs[1] | ((qh << 6) & 0x300u)], signs[1], w2, w3);
                ink_decode8_signed_h(iq2s_grid[qs[2] | ((qh << 4) & 0x300u)], signs[2], w4, w5);
                ink_decode8_signed_h(iq2s_grid[qs[3] | ((qh << 2) & 0x300u)], signs[3], w6, w7);
                IQ2S_MT_DOT(0, su0); IQ2S_MT_DOT(1, su1); IQ2S_MT_DOT(2, su2); IQ2S_MT_DOT(3, su3);
                IQ2S_MT_DOT(4, su4); IQ2S_MT_DOT(5, su5); IQ2S_MT_DOT(6, su6); IQ2S_MT_DOT(7, su7);
            }
            #undef IQ2S_MT_DOT
        }
        #define IQ2S_MT_OUT(TIDX, SG, SU) if (mask & (1u << (TIDX))) { \
            const float g = simd_sum(SG) * sc, uv = simd_sum(SU) * sc; \
            if (tiisg == 0) hh[((int64_t) u * a.T + (TIDX)) * a.n_ff + row] = ink_situ_val(g, uv, a.beta, a.lambda); \
        }
        IQ2S_MT_OUT(0, sg0, su0); IQ2S_MT_OUT(1, sg1, su1); IQ2S_MT_OUT(2, sg2, su2); IQ2S_MT_OUT(3, sg3, su3);
        IQ2S_MT_OUT(4, sg4, su4); IQ2S_MT_OUT(5, sg5, su5); IQ2S_MT_OUT(6, sg6, su6); IQ2S_MT_OUT(7, sg7, su7);
        #undef IQ2S_MT_OUT
    }
}

kernel void ink_moe_gu_situ_batch_iq1_s(
        constant ink_moe_gu_batch_args & a [[buffer(0)]],
        device const char *     bank       [[buffer(1)]],
        device const float *    x          [[buffer(2)]],
        device const int32_t *  u_slots    [[buffer(3)]],
        device const float *    u_rsc      [[buffer(4)]],
        device const uint32_t * u_mask     [[buffer(5)]],
        device const int32_t *  u_count    [[buffer(6)]],
        device float *          hh         [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int u = (int) tgpig.z;
    if (u >= u_count[0]) return;
    const int slot = u_slots[u];
    const uint32_t mask = u_mask[u];
    if (slot < 0 || mask == 0u) return;

    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.n_ff) return;

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int nb32 = (a.ne00 / QK_K) * (QK_K / 32);
    const float sc = u_rsc[u];

    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = (int) ctz(mask);
        device const float * xt = x + (int64_t) t0 * a.ne00;
        float sum_g[NR] = {0, 0, 0, 0}, sum_u[NR] = {0, 0, 0, 0};
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            device const float4 * y4 = (device const float4 *)(xt + 32 * ib32);
            const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);
            const half4 y4v = half4(y4[4]), y5 = half4(y4[5]), y6 = half4(y4[6]), y7 = half4(y4[7]);
            const half4 ys = (y0 + y1) + (y2 + y3) + (y4v + y5) + (y6 + y7);
            const float sumy = float((ys.x + ys.y) + (ys.z + ys.w));
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            for (int r = 0; r < NR; ++r) {
                const int row = first_row + r;
                if (row >= a.n_ff) break;
                {
                    device const block_iq1_s * xr = (device const block_iq1_s *)(ebase + (uint64_t) row * a.nb01) + ibl;
                    device const uint8_t * qs = xr->qs + 4 * ib;
                    const uint qh = (uint) xr->qh[ib];
                    const float d = float(xr->d) * float(2 * ((qh >> 12) & 7u) + 1);
                    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
                    const float s = ink_dot8_iq1s_h(y0,  y1, iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)])
                                  + ink_dot8_iq1s_h(y2,  y3, iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)])
                                  + ink_dot8_iq1s_h(y4v, y5, iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)])
                                  + ink_dot8_iq1s_h(y6,  y7, iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)]);
                    sum_g[r] += d * (s + sumy * delta);
                }
                {
                    device const block_iq1_s * xr = (device const block_iq1_s *)(ebase + (uint64_t)(row + a.n_ff) * a.nb01) + ibl;
                    device const uint8_t * qs = xr->qs + 4 * ib;
                    const uint qh = (uint) xr->qh[ib];
                    const float d = float(xr->d) * float(2 * ((qh >> 12) & 7u) + 1);
                    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
                    const float s = ink_dot8_iq1s_h(y0,  y1, iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)])
                                  + ink_dot8_iq1s_h(y2,  y3, iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)])
                                  + ink_dot8_iq1s_h(y4v, y5, iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)])
                                  + ink_dot8_iq1s_h(y6,  y7, iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)]);
                    sum_u[r] += d * (s + sumy * delta);
                }
            }
        }
        for (int r = 0; r < NR; ++r) {
            const float g = simd_sum(sum_g[r]) * sc, uv = simd_sum(sum_u[r]) * sc;
            if (tiisg == 0 && first_row + r < a.n_ff) hh[((int64_t) u * a.T + t0) * a.n_ff + first_row + r] = ink_situ_val(g, uv, a.beta, a.lambda);
        }
        return;
    }

    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        if (row >= a.n_ff) break;
        float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f, sg4 = 0.f, sg5 = 0.f, sg6 = 0.f, sg7 = 0.f;
        float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f, su4 = 0.f, su5 = 0.f, su6 = 0.f, su7 = 0.f;
        for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
            const int ibl = ib32 >> 3, ib = ib32 & 7;
            #define IQ1S_MT_DOT(TIDX, ACC) if (mask & (1u << (TIDX))) { \
                device const float4 * y4 = (device const float4 *)(x + (int64_t)(TIDX) * a.ne00 + 32 * ib32); \
                const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]); \
                const half4 y4v = half4(y4[4]), y5 = half4(y4[5]), y6 = half4(y4[6]), y7 = half4(y4[7]); \
                const half4 ys = (y0 + y1) + (y2 + y3) + (y4v + y5) + (y6 + y7); \
                const float sumy = float((ys.x + ys.y) + (ys.z + ys.w)); \
                const float s = float(dot(y0, w0) + dot(y1, w1) + dot(y2, w2) + dot(y3, w3) + dot(y4v, w4) + dot(y5, w5) + dot(y6, w6) + dot(y7, w7)); \
                ACC += d * (s + sumy * delta); \
            }
            {
                device const block_iq1_s * xr = (device const block_iq1_s *)(ebase + (uint64_t) row * a.nb01) + ibl;
                device const uint8_t * qs = xr->qs + 4 * ib;
                const uint qh = (uint) xr->qh[ib];
                const float d = float(xr->d) * float(2 * ((qh >> 12) & 7u) + 1);
                const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
                half4 w0, w1, w2, w3, w4, w5, w6, w7;
                ink_decode8_iq1s_h(iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)], w0, w1);
                ink_decode8_iq1s_h(iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)], w2, w3);
                ink_decode8_iq1s_h(iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)], w4, w5);
                ink_decode8_iq1s_h(iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)], w6, w7);
                IQ1S_MT_DOT(0, sg0); IQ1S_MT_DOT(1, sg1); IQ1S_MT_DOT(2, sg2); IQ1S_MT_DOT(3, sg3);
                IQ1S_MT_DOT(4, sg4); IQ1S_MT_DOT(5, sg5); IQ1S_MT_DOT(6, sg6); IQ1S_MT_DOT(7, sg7);
            }
            {
                device const block_iq1_s * xr = (device const block_iq1_s *)(ebase + (uint64_t)(row + a.n_ff) * a.nb01) + ibl;
                device const uint8_t * qs = xr->qs + 4 * ib;
                const uint qh = (uint) xr->qh[ib];
                const float d = float(xr->d) * float(2 * ((qh >> 12) & 7u) + 1);
                const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
                half4 w0, w1, w2, w3, w4, w5, w6, w7;
                ink_decode8_iq1s_h(iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)], w0, w1);
                ink_decode8_iq1s_h(iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)], w2, w3);
                ink_decode8_iq1s_h(iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)], w4, w5);
                ink_decode8_iq1s_h(iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)], w6, w7);
                IQ1S_MT_DOT(0, su0); IQ1S_MT_DOT(1, su1); IQ1S_MT_DOT(2, su2); IQ1S_MT_DOT(3, su3);
                IQ1S_MT_DOT(4, su4); IQ1S_MT_DOT(5, su5); IQ1S_MT_DOT(6, su6); IQ1S_MT_DOT(7, su7);
            }
            #undef IQ1S_MT_DOT
        }
        #define IQ1S_MT_OUT(TIDX, SG, SU) if (mask & (1u << (TIDX))) { \
            const float g = simd_sum(SG) * sc, uv = simd_sum(SU) * sc; \
            if (tiisg == 0) hh[((int64_t) u * a.T + (TIDX)) * a.n_ff + row] = ink_situ_val(g, uv, a.beta, a.lambda); \
        }
        IQ1S_MT_OUT(0, sg0, su0); IQ1S_MT_OUT(1, sg1, su1); IQ1S_MT_OUT(2, sg2, su2); IQ1S_MT_OUT(3, sg3, su3);
        IQ1S_MT_OUT(4, sg4, su4); IQ1S_MT_OUT(5, sg5, su5); IQ1S_MT_OUT(6, sg6, su6); IQ1S_MT_OUT(7, sg7, su7);
        #undef IQ1S_MT_OUT
    }
}

struct ink_moe_dn_batch_args {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  T;
    uint64_t nb01;
    uint64_t stride;
};

// Batched deduplicated Q2_0 down projection (T <= 8, NR=8, NSG=2, half4 LUT, 1-tok & 2-tok fast paths, ZERO stack spills!)
kernel void ink_moe_dn_batch_q2_0(
        constant ink_moe_dn_batch_args & a [[buffer(0)]],
        device const char *     bank       [[buffer(1)]],
        device const float *    hh         [[buffer(2)]],  // [U][T][ne00]
        device const int32_t *  u_slots    [[buffer(3)]],
        device const uint32_t * u_mask     [[buffer(4)]],
        device const int32_t *  u_count    [[buffer(5)]],
        device float *          out        [[buffer(6)]],  // [U][T][ne01]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int u = (int) tgpig.z;
    if (u >= u_count[0]) return;
    const int slot = u_slots[u];
    const uint32_t mask = u_mask[u];
    if (slot < 0 || mask == 0u) return;

    constexpr int NR = 8;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;

    device const char * row0 = bank + (uint64_t) slot * a.stride + (uint64_t) first_row * a.nb01;
    const int nb16 = a.ne00 / 16;
    const uint32_t m_rem = mask & (mask - 1u);

    // Path 1: single token -> NR=8 + half4 LUT
    if (m_rem == 0u) {
        const int t0 = (int) ctz(mask);
        device const float * he = hh + ((int64_t) u * a.T + t0) * a.ne00;
        float sumf[NR] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
            device const float4 * y4 = (device const float4 *)(he + ib16 * 16);
            const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);
            const int ibl = ib16 >> 2, sub = ib16 & 3;
            device const char * p = row0 + (uint64_t) ibl * sizeof(block_q2_0);
            for (int r = 0; r < NR; ++r) {
                device const block_q2_0 * qb = (device const block_q2_0 *) p;
                device const uint16_t * qs16 = (device const uint16_t *)(qb->qs + sub * 4);
                const uchar4 b = as_type<uchar4>((uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16));
                const half acc = dot(y0, ink_q2_lut_h4[b.x]) + dot(y1, ink_q2_lut_h4[b.y])
                               + dot(y2, ink_q2_lut_h4[b.z]) + dot(y3, ink_q2_lut_h4[b.w]);
                sumf[r] += float(qb->d) * float(acc);
                p += a.nb01;
            }
        }
        for (int r = 0; r < NR; ++r) {
            const float tot = simd_sum(sumf[r]);
            if (tiisg == 0 && first_row + r < a.ne01) out[((int64_t) u * a.T + t0) * a.ne01 + first_row + r] = tot;
        }
        return;
    }

    // Path 2: 2 shared tokens -> NR=8, loads hh[t0] & hh[t1] ONCE across 8 rows AND reads Q2_0 block ONCE for both tokens!
    if ((m_rem & (m_rem - 1u)) == 0u) {
        const int t0 = (int) ctz(mask);
        const int t1 = (int) ctz(m_rem);
        device const float * he0 = hh + ((int64_t) u * a.T + t0) * a.ne00;
        device const float * he1 = hh + ((int64_t) u * a.T + t1) * a.ne00;
        float s0[NR] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float s1[NR] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
            device const float4 * ya = (device const float4 *)(he0 + ib16 * 16);
            device const float4 * yb = (device const float4 *)(he1 + ib16 * 16);
            const half4 y0 = half4(ya[0]), y1 = half4(ya[1]), y2 = half4(ya[2]), y3 = half4(ya[3]);
            const half4 z0 = half4(yb[0]), z1 = half4(yb[1]), z2 = half4(yb[2]), z3 = half4(yb[3]);
            const int ibl = ib16 >> 2, sub = ib16 & 3;
            device const char * p = row0 + (uint64_t) ibl * sizeof(block_q2_0);
            for (int r = 0; r < NR; ++r) {
                device const block_q2_0 * qb = (device const block_q2_0 *) p;
                device const uint16_t * qs16 = (device const uint16_t *)(qb->qs + sub * 4);
                const uchar4 b = as_type<uchar4>((uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16));
                const half4 w0 = ink_q2_lut_h4[b.x], w1 = ink_q2_lut_h4[b.y], w2 = ink_q2_lut_h4[b.z], w3 = ink_q2_lut_h4[b.w];
                const float d = float(qb->d);
                s0[r] += d * float(dot(y0, w0) + dot(y1, w1) + dot(y2, w2) + dot(y3, w3));
                s1[r] += d * float(dot(z0, w0) + dot(z1, w1) + dot(z2, w2) + dot(z3, w3));
                p += a.nb01;
            }
        }
        for (int r = 0; r < NR; ++r) {
            const float v0 = simd_sum(s0[r]), v1 = simd_sum(s1[r]);
            if (tiisg == 0 && first_row + r < a.ne01) {
                out[((int64_t) u * a.T + t0) * a.ne01 + first_row + r] = v0;
                out[((int64_t) u * a.T + t1) * a.ne01 + first_row + r] = v1;
            }
        }
        return;
    }

    // Path 3: 3..8 shared tokens (zero stack spills: scalar s0..s7 + half4 LUT!)
    device const char * rp = row0;
    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        if (row >= a.ne01) break;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
        for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
            const int ibl = ib16 >> 2, sub = ib16 & 3;
            device const block_q2_0 * qb = (device const block_q2_0 *) rp + ibl;
            device const uint16_t * qs16 = (device const uint16_t *)(qb->qs + sub * 4);
            const uchar4 b = as_type<uchar4>((uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16));
            const half4 w0 = ink_q2_lut_h4[b.x], w1 = ink_q2_lut_h4[b.y], w2 = ink_q2_lut_h4[b.z], w3 = ink_q2_lut_h4[b.w];
            const float d = float(qb->d);
            #define Q2_MT_DOT(TIDX, ACC) if (mask & (1u << (TIDX))) { \
                device const float4 * y4 = (device const float4 *)(hh + ((int64_t) u * a.T + (TIDX)) * a.ne00 + ib16 * 16); \
                ACC += d * float(dot(half4(y4[0]), w0) + dot(half4(y4[1]), w1) + dot(half4(y4[2]), w2) + dot(half4(y4[3]), w3)); \
            }
            Q2_MT_DOT(0, s0); Q2_MT_DOT(1, s1); Q2_MT_DOT(2, s2); Q2_MT_DOT(3, s3);
            Q2_MT_DOT(4, s4); Q2_MT_DOT(5, s5); Q2_MT_DOT(6, s6); Q2_MT_DOT(7, s7);
            #undef Q2_MT_DOT
        }
        #define Q2_MT_OUT(TIDX, ACC) if (mask & (1u << (TIDX))) { \
            const float tot = simd_sum(ACC); \
            if (tiisg == 0) out[((int64_t) u * a.T + (TIDX)) * a.ne01 + row] = tot; \
        }
        Q2_MT_OUT(0, s0); Q2_MT_OUT(1, s1); Q2_MT_OUT(2, s2); Q2_MT_OUT(3, s3);
        Q2_MT_OUT(4, s4); Q2_MT_OUT(5, s5); Q2_MT_OUT(6, s6); Q2_MT_OUT(7, s7);
        #undef Q2_MT_OUT
        rp += a.nb01;
    }
}

kernel void ink_moe_dn_batch_nvfp4(
        constant ink_moe_dn_batch_args & a [[buffer(0)]],
        device const char *     bank       [[buffer(1)]],
        device const float *    hh         [[buffer(2)]],
        device const int32_t *  u_slots    [[buffer(3)]],
        device const uint32_t * u_mask     [[buffer(4)]],
        device const int32_t *  u_count    [[buffer(5)]],
        device float *          out        [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int u = (int) tgpig.z;
    if (u >= u_count[0]) return;
    const int slot = u_slots[u];
    const uint32_t mask = u_mask[u];
    if (slot < 0 || mask == 0u) return;

    const int row = (int) tgpig.x * (int) nsg + (int) sgitg;
    if (row >= a.ne01) return;

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int nb = a.ne00 / QK_NVFP4;

    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;

    for (int ib = (int) tiisg; ib < nb; ib += 32) {
        device const block_nvfp4 * xb = (device const block_nvfp4 *)(ebase + (uint64_t) row * a.nb01) + ib;
        for (int sb = 0; sb < 4; ++sb) {
            const float d = ue4m3_to_fp32(xb->d[sb]);
            device const uint8_t * qs = xb->qs + sb * 8;
            const half4 w0 = half4(kvalues_mxfp4_f[qs[0]&15], kvalues_mxfp4_f[qs[1]&15], kvalues_mxfp4_f[qs[2]&15], kvalues_mxfp4_f[qs[3]&15]);
            const half4 w1 = half4(kvalues_mxfp4_f[qs[4]&15], kvalues_mxfp4_f[qs[5]&15], kvalues_mxfp4_f[qs[6]&15], kvalues_mxfp4_f[qs[7]&15]);
            const half4 w2 = half4(kvalues_mxfp4_f[qs[0]>>4], kvalues_mxfp4_f[qs[1]>>4], kvalues_mxfp4_f[qs[2]>>4], kvalues_mxfp4_f[qs[3]>>4]);
            const half4 w3 = half4(kvalues_mxfp4_f[qs[4]>>4], kvalues_mxfp4_f[qs[5]>>4], kvalues_mxfp4_f[qs[6]>>4], kvalues_mxfp4_f[qs[7]>>4]);
            const int xoff = ib * QK_NVFP4 + sb * 16;
            #define NV_MT_DOT(TIDX, ACC) if (mask & (1u << (TIDX))) { \
                device const float4 * y4 = (device const float4 *)(hh + ((int64_t) u * a.T + (TIDX)) * a.ne00 + xoff); \
                ACC += d * float(dot(half4(y4[0]), w0) + dot(half4(y4[1]), w1) + dot(half4(y4[2]), w2) + dot(half4(y4[3]), w3)); \
            }
            NV_MT_DOT(0, s0); NV_MT_DOT(1, s1); NV_MT_DOT(2, s2); NV_MT_DOT(3, s3);
            NV_MT_DOT(4, s4); NV_MT_DOT(5, s5); NV_MT_DOT(6, s6); NV_MT_DOT(7, s7);
            #undef NV_MT_DOT
        }
    }

    #define NV_MT_OUT(TIDX, ACC) if (mask & (1u << (TIDX))) { \
        const float tot = simd_sum(ACC); \
        if (tiisg == 0) out[((int64_t) u * a.T + (TIDX)) * a.ne01 + row] = tot; \
    }
    NV_MT_OUT(0, s0); NV_MT_OUT(1, s1); NV_MT_OUT(2, s2); NV_MT_OUT(3, s3);
    NV_MT_OUT(4, s4); NV_MT_OUT(5, s5); NV_MT_OUT(6, s6); NV_MT_OUT(7, s7);
    #undef NV_MT_OUT
}

// Fast parallel Q2_0 down projection (z = 0..n_active-1, NR=8 rows/SG, NSG=2 -> 16 rows/TG, half4 LUT!)
struct ink_mv_id_q2_args { int32_t ne00; int32_t ne01; uint64_t nb01; uint64_t stride; };

kernel void ink_mv_id_q2_0(
        constant ink_mv_id_q2_args & a [[buffer(0)]],
        device const char *    bank    [[buffer(1)]],
        device const float *   hh      [[buffer(2)]],
        device const int32_t * ids     [[buffer(3)]],
        device float *         out     [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int e = (int) tgpig.z;
    const int slot = ids[e];
    constexpr int NR = 8;
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    if (slot < 0) {
        if (tiisg == 0) {
            for (int r = 0; r < NR && first_row + r < a.ne01; ++r) out[(int64_t) e * a.ne01 + first_row + r] = 0.0f;
        }
        return;
    }

    device const char * row0 = bank + (uint64_t) slot * a.stride + (uint64_t) first_row * a.nb01;
    device const float * he = hh + (int64_t) e * a.ne00;
    const int nb16 = a.ne00 / 16;

    float sumf[NR] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
        device const float4 * y4 = (device const float4 *)(he + ib16 * 16);
        const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);

        const int ibl = ib16 >> 2;
        const int sub = ib16 & 3;
        device const char * p = row0 + (uint64_t) ibl * sizeof(block_q2_0);

        for (int r = 0; r < NR; ++r) {
            if (first_row + r >= a.ne01) break;
            device const block_q2_0 * qb = (device const block_q2_0 *) p;
            device const uint16_t * qs16 = (device const uint16_t *)(qb->qs + sub * 4);
            const uchar4 b = as_type<uchar4>((uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16));
            const half acc = dot(y0, ink_q2_lut_h4[b.x]) + dot(y1, ink_q2_lut_h4[b.y])
                           + dot(y2, ink_q2_lut_h4[b.z]) + dot(y3, ink_q2_lut_h4[b.w]);
            sumf[r] += float(qb->d) * float(acc);
            p += a.nb01;
        }
    }

    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + r < a.ne01) {
            out[(int64_t) e * a.ne01 + first_row + r] = tot;
        }
    }
}

struct ink_reduce_batch_args { int32_t n; int32_t k; int32_t n_used; int32_t T; };

kernel void ink_moe_reduce_batch(
        constant ink_reduce_batch_args & a [[buffer(0)]],
        device const float *   y      [[buffer(1)]],   // [U][T][n]
        device const float *   tok_wt [[buffer(2)]],   // [T][n_used]
        device const int32_t * tok_u  [[buffer(3)]],   // [T][n_used]
        device float *         out    [[buffer(4)]],   // [T][n]
        uint2 gid [[thread_position_in_grid]]) {
    const int i = gid.x, t = gid.y;
    if (i >= a.n || t >= a.T) return;
    float acc = 0.0f;
    for (int j = 0; j < a.k; ++j) {
        const int u = tok_u[t * a.n_used + j];
        if (u >= 0) acc += tok_wt[t * a.n_used + j] * y[((int64_t) u * a.T + t) * a.n + i];
    }
    out[(int64_t) t * a.n + i] = acc;
}

// ============================================================================
// .inkpack v1 Zero-LUT INK_Q2L (Q2L64 / Q2L128), Grouped simdgroup_half8x8
// Prefill MoE GEMM, RAM-Resident Routers, Pre-Fused QGR Split & SHRT LM-Head
// ============================================================================

struct block_ink_q2l64 {
    half    d;
    half    m;
    uint8_t qs[16];
};

struct block_ink_q2l128 {
    half    d;
    half    m;
    uint8_t qs[32];
};

// ---------------------------------------------------------------- Pre-fused attn_qgr split (T > 1)
// qgr: [T][tot] where tot = 6528 (wq 3072 | wgate 3072 | rel 384) or 8576 (+ wk 1024 | wv 1024)
struct ink_split_qgr_args {
    int32_t T;
    int32_t tot;     // 6528 or 8576
    int32_t has_kv;  // 0 or 1
};

kernel void ink_split_qgr(
        constant ink_split_qgr_args & a [[buffer(0)]],
        device const float * qgr        [[buffer(1)]],
        device float *       q          [[buffer(2)]],
        device float *       gate       [[buffer(3)]],
        device float *       r          [[buffer(4)]],
        device float *       k          [[buffer(5)]],
        device float *       v          [[buffer(6)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int i4 = (int) gid.x;
    const int t  = (int) gid.y;
    const int tot4 = a.tot >> 2;
    if (i4 >= tot4 || t >= a.T) return;
    const float4 val = ((device const float4 *)(qgr + (int64_t) t * a.tot))[i4];
    const int i = i4 << 2;
    if (i < 3072) {
        ((device float4 *)(q + (int64_t) t * 3072))[i4] = val;
    } else if (i < 6144) {
        ((device float4 *)(gate + (int64_t) t * 3072))[(i - 3072) >> 2] = val;
    } else if (i < 6528) {
        ((device float4 *)(r + (int64_t) t * 384))[(i - 6144) >> 2] = val;
    } else if (a.has_kv) {
        if (i < 7552) ((device float4 *)(k + (int64_t) t * 1024))[(i - 6528) >> 2] = val;
        else          ((device float4 *)(v + (int64_t) t * 1024))[(i - 7552) >> 2] = val;
    }
}

// ---------------------------------------------------------------- RAM-resident GPU routers (.inkpack)
// Zero slot_tbl, zero miss-substitution, variable N_e in [1..128], scales folded into Q2L blocks!
struct ink_route_pack_args {
    int32_t n_experts;
    int32_t topk;
    int32_t n_used;
    int32_t min_k;
    int32_t cpu_k;
    float   w_scale;
    float   prob_tau;
    float   top_p;
};

kernel void ink_gpu_route_pack(
        constant ink_route_pack_args & a [[buffer(0)]],
        device const float *   router    [[buffer(1)]],
        device const float *   probs_b   [[buffer(2)]],
        device int32_t *       ids       [[buffer(3)]],
        device float *         wt        [[buffer(4)]],
        device int32_t *       rows      [[buffer(5)]],
        uint   tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float   sh_prob[128];
    threadgroup float   sh_sg_v[4];
    threadgroup int32_t sh_sg_i[4];
    threadgroup int32_t sh_chosen[8];
    threadgroup int32_t sh_best;

    const bool valid = ((int) tid < a.n_experts);
    const float my_prob = valid ? (1.0f / (1.0f + exp(-router[tid]))) : 0.0f;
    float my_sel = valid ? (my_prob + probs_b[tid]) : -1e30f;
    sh_prob[tid] = my_prob;

    const int eff_tk = min(a.topk, a.n_experts);
    for (int k = 0; k < eff_tk; ++k) {
        const float sg_max = simd_max(my_sel);
        const int32_t cand = (my_sel == sg_max) ? (int32_t) tid : 128;
        const int32_t sg_idx = simd_min(cand);
        if (tiisg == 0) { sh_sg_v[sgitg] = sg_max; sh_sg_i[sgitg] = sg_idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int best = sh_sg_i[0]; float bv = sh_sg_v[0];
            for (int g = 1; g < 4; ++g) {
                if (sh_sg_v[g] > bv || (sh_sg_v[g] == bv && sh_sg_i[g] < best)) { bv = sh_sg_v[g]; best = sh_sg_i[g]; }
            }
            sh_best = best;
            sh_chosen[k] = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int) tid == sh_best) my_sel = -1e30f;
    }

    if (tid == 0) {
        const float tp = abs(a.top_p);
        const bool use_top_p = (tp > 0.0f && tp < 1.0f);
        if (use_top_p || a.prob_tau > 0.0f) {
            for (int i = 1; i < eff_tk; ++i) {
                const int32_t ex = sh_chosen[i];
                const float pv = sh_prob[ex];
                int j = i - 1;
                while (j >= 0 && sh_prob[sh_chosen[j]] < pv) { sh_chosen[j + 1] = sh_chosen[j]; --j; }
                sh_chosen[j + 1] = ex;
            }
        }
        float psum = 0.0f;
        for (int k = 0; k < eff_tk; ++k) psum += sh_prob[sh_chosen[k]];
        int nk = eff_tk;
        const int mk = min(a.min_k, eff_tk);
        if (use_top_p) {
            const float goal = tp * psum;
            float cum = 0.0f;
            for (int k = 0; k < eff_tk; ++k) {
                cum += sh_prob[sh_chosen[k]];
                nk = k + 1;
                if (nk >= mk && cum >= goal) break;
            }
        } else if (a.prob_tau > 0.0f) {
            const float thresh = a.prob_tau * psum;
            int kept = 0;
            for (int k = 0; k < eff_tk; ++k) {
                if (k < mk || sh_prob[sh_chosen[k]] >= thresh) sh_chosen[kept++] = sh_chosen[k];
            }
            nk = kept;
        }

        float ksum = 0.0f;
        for (int k = 0; k < nk; ++k) ksum += sh_prob[sh_chosen[k]];
        const float inv = a.w_scale / (ksum + 1e-20f);

        for (int k = 0; k < a.n_used; ++k) { ids[k] = -1; wt[k] = 0.0f; rows[k] = k; }

        if (a.cpu_k <= 0) {
            for (int k = 0; k < nk; ++k) {
                const int ex = sh_chosen[k];
                ids[k] = ex;
                wt[k]  = sh_prob[ex] * inv;
            }
        } else {
            const int gpu_k = eff_tk - a.cpu_k;
            const int n_cpu = nk > 0 ? min(a.cpu_k, max(nk - gpu_k, (nk - 1) / 3)) : 0;
            const int n_gpu = nk - n_cpu;
            for (int i = 0; i < n_gpu; ++i) {
                const int ex = sh_chosen[i];
                ids[i] = ex;
                wt[i]  = sh_prob[ex] * inv;
            }
            for (int i = 0; i < n_cpu; ++i) {
                const int ex = sh_chosen[n_gpu + i];
                ids[gpu_k + i] = ex;
                wt[gpu_k + i]  = sh_prob[ex] * inv;
            }
        }
    }
}

struct ink_route_pack_batch_args {
    int32_t n_experts;
    int32_t topk;
    int32_t n_used;
    int32_t T;
    int32_t min_k;
    float   w_scale;
    float   prob_tau;
    float   top_p;
};

kernel void ink_gpu_route_pack_batch(
        constant ink_route_pack_batch_args & a [[buffer(0)]],
        device const float *   router          [[buffer(1)]], // [T][n_experts]
        device const float *   probs_b         [[buffer(2)]], // [n_experts]
        device int32_t *       u_ex            [[buffer(3)]], // [64]
        device uint32_t *      u_mask          [[buffer(4)]], // [64]
        device int32_t *       u_count         [[buffer(5)]], // [1]
        device int32_t *       tok_u           [[buffer(6)]], // [T][n_used]
        device float *         tok_wt          [[buffer(7)]], // [T][n_used]
        uint   tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float   sh_prob[128];
    threadgroup int32_t sh_ex_to_u[128];
    threadgroup float   sh_sg_v[4];
    threadgroup int32_t sh_sg_i[4];
    threadgroup int32_t sh_chosen[8];
    threadgroup int32_t sh_best;
    threadgroup int32_t sh_U;

    const bool valid = ((int) tid < a.n_experts);
    const float my_pb = valid ? probs_b[tid] : 0.0f;
    sh_ex_to_u[tid] = -1;
    if (tid == 0) sh_U = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int eff_tk = min(a.topk, a.n_experts);
    const float tp = abs(a.top_p);
    const bool use_top_p = (tp > 0.0f && tp < 1.0f);
    const int mk = min(a.min_k, eff_tk);

    for (int t = 0; t < a.T; ++t) {
        const float my_prob = valid ? (1.0f / (1.0f + exp(-router[t * a.n_experts + (int) tid]))) : 0.0f;
        float my_sel = valid ? (my_prob + my_pb) : -1e30f;
        sh_prob[tid] = my_prob;

        for (int k = 0; k < eff_tk; ++k) {
            const float sg_max = simd_max(my_sel);
            const int32_t cand = (my_sel == sg_max) ? (int32_t) tid : 128;
            const int32_t sg_idx = simd_min(cand);
            if (tiisg == 0) { sh_sg_v[sgitg] = sg_max; sh_sg_i[sgitg] = sg_idx; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                int best = sh_sg_i[0]; float bv = sh_sg_v[0];
                for (int g = 1; g < 4; ++g) {
                    if (sh_sg_v[g] > bv || (sh_sg_v[g] == bv && sh_sg_i[g] < best)) { bv = sh_sg_v[g]; best = sh_sg_i[g]; }
                }
                sh_best = best;
                sh_chosen[k] = best;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((int) tid == sh_best) my_sel = -1e30f;
        }

        if (tid == 0) {
            if (use_top_p || a.prob_tau > 0.0f) {
                for (int i = 1; i < eff_tk; ++i) {
                    const int32_t ex = sh_chosen[i];
                    const float pv = sh_prob[ex];
                    int j = i - 1;
                    while (j >= 0 && sh_prob[sh_chosen[j]] < pv) { sh_chosen[j + 1] = sh_chosen[j]; --j; }
                    sh_chosen[j + 1] = ex;
                }
            }
            float psum = 0.0f;
            for (int k = 0; k < eff_tk; ++k) psum += sh_prob[sh_chosen[k]];
            int nk = eff_tk;
            if (use_top_p) {
                const float goal = tp * psum;
                float cum = 0.0f;
                for (int k = 0; k < eff_tk; ++k) {
                    cum += sh_prob[sh_chosen[k]];
                    nk = k + 1;
                    if (nk >= mk && cum >= goal) break;
                }
            } else if (a.prob_tau > 0.0f) {
                const float thresh = a.prob_tau * psum;
                int kept = 0;
                for (int k = 0; k < eff_tk; ++k) {
                    if (k < mk || sh_prob[sh_chosen[k]] >= thresh) sh_chosen[kept++] = sh_chosen[k];
                }
                nk = kept;
            }
            float ksum = 0.0f;
            for (int k = 0; k < nk; ++k) ksum += sh_prob[sh_chosen[k]];
            const float inv = a.w_scale / (ksum + 1e-20f);
            int U = sh_U;
            for (int k = 0; k < nk; ++k) {
                const int ex = sh_chosen[k];
                int u = sh_ex_to_u[ex];
                if (u < 0) {
                    u = U++;
                    sh_ex_to_u[ex] = u;
                    u_ex[u] = ex;
                    u_mask[u] = 0u;
                }
                u_mask[u] |= (1u << t);
                tok_u[t * a.n_used + k]  = u;
                tok_wt[t * a.n_used + k] = sh_prob[ex] * inv;
            }
            sh_U = U;
            for (int k = nk; k < a.n_used; ++k) {
                tok_u[t * a.n_used + k]  = -1;
                tok_wt[t * a.n_used + k] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) u_count[0] = sh_U;
}

// ---------------------------------------------------------------- 100% GPU Prefill Routing + Bucketing + Indirect Args (.inkpack)
// Eliminates ALL 48 CPU-GPU end_wait() stalls per ubatch (~4.0 s dead GPU idle time -> 0.0 s)!
struct ink_route_pf_args {
    int32_t n_experts;
    int32_t topk;
    int32_t n_used;
    int32_t min_k;
    int32_t T;
    float   w_scale;
    float   prob_tau;
    float   top_p;
};

// Grid: (T, 1, 1), TG: (128, 1, 1) — 1 threadgroup per token, parallel across all T tokens!
kernel void ink_route_pack_prefill(
        constant ink_route_pf_args & a [[buffer(0)]],
        device const float *   router  [[buffer(1)]],
        device const float *   probs_b [[buffer(2)]],
        device int32_t *       top_out [[buffer(3)]],
        device float *         wt_out  [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int t = (int) tgpig.x;
    if (t >= a.T) return;

    threadgroup float   sh_prob[128];
    threadgroup float   sh_sg_v[4];
    threadgroup int32_t sh_sg_i[4];
    threadgroup int32_t sh_chosen[8];
    threadgroup int32_t sh_best;

    const bool valid = ((int) tid < a.n_experts);
    const float my_prob = valid ? (1.0f / (1.0f + exp(-router[(int64_t) t * a.n_experts + (int) tid]))) : 0.0f;
    float my_sel = valid ? (my_prob + probs_b[tid]) : -1e30f;
    sh_prob[tid] = my_prob;

    const int eff_tk = min(a.topk, a.n_experts);
    for (int k = 0; k < eff_tk; ++k) {
        const float sg_max = simd_max(my_sel);
        const int32_t cand = (my_sel == sg_max) ? (int32_t) tid : 128;
        const int32_t sg_idx = simd_min(cand);
        if (tiisg == 0) { sh_sg_v[sgitg] = sg_max; sh_sg_i[sgitg] = sg_idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int best = sh_sg_i[0]; float bv = sh_sg_v[0];
            for (int g = 1; g < 4; ++g) {
                if (sh_sg_v[g] > bv || (sh_sg_v[g] == bv && sh_sg_i[g] < best)) { bv = sh_sg_v[g]; best = sh_sg_i[g]; }
            }
            sh_best = best;
            sh_chosen[k] = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int) tid == sh_best) my_sel = -1e30f;
    }

    if (tid == 0) {
        const float tp = abs(a.top_p);
        const bool use_top_p = (tp > 0.0f && tp < 1.0f);
        const int mk = min(a.min_k, eff_tk);
        if (use_top_p || a.prob_tau > 0.0f) {
            for (int i = 1; i < eff_tk; ++i) {
                const int32_t ex = sh_chosen[i];
                const float pv = sh_prob[ex];
                int j = i - 1;
                while (j >= 0 && sh_prob[sh_chosen[j]] < pv) { sh_chosen[j + 1] = sh_chosen[j]; --j; }
                sh_chosen[j + 1] = ex;
            }
        }
        float psum = 0.0f;
        for (int k = 0; k < eff_tk; ++k) psum += sh_prob[sh_chosen[k]];
        int nk = eff_tk;
        if (use_top_p) {
            const float goal = tp * psum;
            float cum = 0.0f;
            for (int k = 0; k < eff_tk; ++k) {
                cum += sh_prob[sh_chosen[k]];
                nk = k + 1;
                if (nk >= mk && cum >= goal) break;
            }
        } else if (a.prob_tau > 0.0f) {
            const float thresh = a.prob_tau * psum;
            int kept = 0;
            for (int k = 0; k < eff_tk; ++k) {
                if (k < mk || sh_prob[sh_chosen[k]] >= thresh) sh_chosen[kept++] = sh_chosen[k];
            }
            nk = kept;
        }
        float ksum = 0.0f;
        for (int k = 0; k < nk; ++k) ksum += sh_prob[sh_chosen[k]];
        const float inv = a.w_scale / (ksum + 1e-20f);
        const int base = t * a.n_used;
        for (int k = 0; k < nk; ++k) {
            const int ex = sh_chosen[k];
            top_out[base + k] = ex;
            wt_out[base + k]  = sh_prob[ex] * inv;
        }
        for (int k = nk; k < a.n_used; ++k) {
            top_out[base + k] = -1;
            wt_out[base + k]  = 0.0f;
        }
    }
}

struct ink_moe_tile {
    int32_t ex;
    int32_t r0;
    int32_t ne;
    int32_t pad;
};

struct ink_bucket_pf_args {
    int32_t n_experts;
    int32_t n_used;
    int32_t T;
    int32_t gx_gu;     // n_ff / 32
    int32_t gx_dn;     // N_EMBD / 64
};

// Grid: (1, 1, 1), TG: (256, 1, 1) — builds BN=32 tiles, src, rows, and 2 indirect dispatch descriptors in ~8 us!
kernel void ink_bucket_pack_prefill(
        constant ink_bucket_pf_args & a [[buffer(0)]],
        device const int32_t * top_in   [[buffer(1)]],
        device int32_t *       src_out  [[buffer(2)]],
        device int32_t *       rows_out [[buffer(3)]],
        device ink_moe_tile *  tiles    [[buffer(4)]],
        device uint32_t *      ind_args [[buffer(5)]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint sh_cnt[128];
    threadgroup atomic_uint sh_cur[128];
    threadgroup int32_t     sh_start[128];
    threadgroup int32_t     sh_toff[128];

    if (tid < 128) atomic_store_explicit(&sh_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tot = a.T * a.n_used;
    for (int i = (int) tid; i < tot; i += 256) {
        const int ex = top_in[i];
        if (ex >= 0 && ex < a.n_experts) atomic_fetch_add_explicit(&sh_cnt[ex], 1u, memory_order_relaxed);
        else rows_out[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int r = 0, nt = 0;
        for (int x = 0; x < a.n_experts; ++x) {
            const int c = (int) atomic_load_explicit(&sh_cnt[x], memory_order_relaxed);
            sh_start[x] = r;
            sh_toff[x]  = nt;
            atomic_store_explicit(&sh_cur[x], (uint) r, memory_order_relaxed);
            if (c > 0) {
                r  += c;
                nt += (c + 31) >> 5;
            }
        }
        // MTLDispatchThreadgroupsIndirectArguments[0] = gu_situ, [1] = dn
        ind_args[0] = (uint32_t) a.gx_gu;
        ind_args[1] = (uint32_t) nt;
        ind_args[2] = 1u;
        ind_args[3] = (uint32_t) a.gx_dn;
        ind_args[4] = (uint32_t) nt;
        ind_args[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int) tid < a.n_experts) {
        const int x = (int) tid;
        const int c = (int) atomic_load_explicit(&sh_cnt[x], memory_order_relaxed);
        const int r0 = sh_start[x];
        int t_idx = sh_toff[x];
        for (int off = 0; off < c; off += 32) {
            tiles[t_idx++] = ink_moe_tile{x, r0 + off, min(32, c - off), 0};
        }
    }
    for (int i = (int) tid; i < tot; i += 256) {
        const int ex = top_in[i];
        if (ex >= 0 && ex < a.n_experts) {
            const int rr = (int) atomic_fetch_add_explicit(&sh_cur[ex], 1u, memory_order_relaxed);
            src_out[rr] = i / a.n_used;
            rows_out[i] = rr;
        }
    }
}

// ---------------------------------------------------------------- Zero-LUT INK_Q2L Grouped Prefill GEMM (v4 Zero-Spill BN=32)
// v4: BN=32 tokens, BK=32, KSTR=40 (8.0 KB shmem = 4 TGs/core!), ONLY 8 simdgroup_float8x8 accs/SG (16 regs = ZERO spills!),
//     clean k0+=32 (zero live regs across barrier), bit-shift dequant (0 denormal loss), single-pass coalesced FP32 epilogue!
struct ink_mm_q2l_gu_args {
    int32_t  ne00;     // N_EMBD = 2304
    int32_t  n_ff;     // N_FF = 1152 (multiple of 32)
    uint64_t nb01;     // row stride bytes (720 for Q2L64, 648 for Q2L128)
    uint64_t stride;   // expert stride bytes
    float    beta;
    float    lambda;
    int32_t  n_tiles;
};

template<bool IS_128>
inline void ink_mm_q2l_gu_situ_impl(
        constant ink_mm_q2l_gu_args & a,
        device const char *         bank,
        device const float *        X,
        device const int32_t *      src,
        device const ink_moe_tile * tiles,
        device float *              hh,
        threadgroup float4 *        sh_mem, // 512 * 16B = 8,192 B (sh_g 2560B | sh_u 2560B | sh_x 2560B)
        uint2  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr int KSTR = 40;
    threadgroup half * sh_g = (threadgroup half *) sh_mem;         // 32 * 40 = 1280 halfs (2560 B)
    threadgroup half * sh_u = sh_g + 1280;                         // 32 * 40 = 1280 halfs (2560 B)
    threadgroup half * sh_x = sh_u + 1280;                         // 32 * 40 = 1280 halfs (2560 B)

    const int m0 = (int) tgpig.x * 32;
    const ink_moe_tile tile = tiles[tgpig.y];
    const int ex = tile.ex;
    const int r0 = tile.r0;
    const int ne = tile.ne;
    const uint tid = (uint) sgitg * 32u + (uint) tiisg;

    const int sg_m = (int)(sgitg >> 1); // 0 or 1 (16 situ channels)
    const int sg_n = (int)(sgitg & 1);  // 0 or 1 (16 tokens)
    const bool active_sg = (sg_n * 16 < ne);

    simdgroup_float8x8 acc_g[2][2];
    simdgroup_float8x8 acc_u[2][2];
    for (int ni = 0; ni < 2; ++ni) {
        acc_g[ni][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g[ni][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[ni][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[ni][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    device const char * ebase = bank + (uint64_t) ex * a.stride;
    const int row64 = (int)(tid >> 1);       // 0..63 interleaved [g0,u0,...,g31,u31]
    const int hb    = (int)(tid & 1u);       // 0 or 1 (bytes 0..7 or 8..15)
    device const char * wrow = ebase + (uint64_t)(2 * m0 + row64) * a.nb01;
    threadgroup half * dst_w = ((row64 & 1) == 0 ? sh_g : sh_u) + (row64 >> 1) * KSTR + hb * 8;

    const int xn0 = (int)(tid >> 3);         // 0..15
    const int xk  = (int)(tid & 7u) * 4;     // 0,4,..,28

    const int st0 = (xn0 +  0 < ne) ? src[r0 + xn0 +  0] : -1;
    const int st1 = (xn0 + 16 < ne) ? src[r0 + xn0 + 16] : -1;

    for (int k0 = 0; k0 < a.ne00; k0 += 32) {
        half2 dm;
        uint32_t q0_u, q1_u;
        const int ch32 = (k0 >> 5) & 1;
        if (IS_128) {
            const int ib128 = k0 >> 7;
            const int ch64  = (k0 >> 6) & 1;
            device const block_ink_q2l128 * blk = (device const block_ink_q2l128 *) wrow + ib128;
            dm = *(device const half2 *) blk;
            device const uint32_t * qp = (device const uint32_t *)(blk->qs + ch64 * 16 + hb * 8);
            q0_u = qp[0]; q1_u = qp[1];
        } else {
            const int ib64 = k0 >> 6;
            device const block_ink_q2l64 * blk = (device const block_ink_q2l64 *) wrow + ib64;
            dm = *(device const half2 *) blk;
            device const uint32_t * qp = (device const uint32_t *)(blk->qs + hb * 8);
            q0_u = qp[0]; q1_u = qp[1];
        }
        const half d0 = dm.x, mv = dm.y;
        const uchar4 b0 = as_type<uchar4>(q0_u);
        const uchar4 b1 = as_type<uchar4>(q1_u);
        if (ch32 == 0) {
            *(threadgroup half4 *)(dst_w +  0) = half4(b0 & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w +  4) = half4(b1 & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w + 16) = half4((b0 >> 2) & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w + 20) = half4((b1 >> 2) & uchar4(3)) * d0 + mv;
        } else {
            *(threadgroup half4 *)(dst_w +  0) = half4((b0 >> 4) & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w +  4) = half4((b1 >> 4) & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w + 16) = half4(b0 >> 6) * d0 + mv;
            *(threadgroup half4 *)(dst_w + 20) = half4(b1 >> 6) * d0 + mv;
        }

        *(threadgroup half4 *)(sh_x + (xn0 +  0) * KSTR + xk) = (st0 >= 0) ? half4(*(device const float4 *)(X + (int64_t) st0 * a.ne00 + k0 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 16) * KSTR + xk) = (st1 >= 0) ? half4(*(device const float4 *)(X + (int64_t) st1 * a.ne00 + k0 + xk)) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (int k8 = 0; k8 < 32; k8 += 8) {
                simdgroup_half8x8 mx0, mx1, mg0, mg1, mu0, mu1;
                simdgroup_load(mx0, sh_x + (sg_n * 16 + 0) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx1, sh_x + (sg_n * 16 + 8) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mg0, sh_g + (sg_m * 16 + 0) * KSTR + k8, KSTR, 0, true);
                simdgroup_load(mg1, sh_g + (sg_m * 16 + 8) * KSTR + k8, KSTR, 0, true);
                simdgroup_multiply_accumulate(acc_g[0][0], mx0, mg0, acc_g[0][0]);
                simdgroup_multiply_accumulate(acc_g[0][1], mx0, mg1, acc_g[0][1]);
                simdgroup_multiply_accumulate(acc_g[1][0], mx1, mg0, acc_g[1][0]);
                simdgroup_multiply_accumulate(acc_g[1][1], mx1, mg1, acc_g[1][1]);
                simdgroup_load(mu0, sh_u + (sg_m * 16 + 0) * KSTR + k8, KSTR, 0, true);
                simdgroup_load(mu1, sh_u + (sg_m * 16 + 8) * KSTR + k8, KSTR, 0, true);
                simdgroup_multiply_accumulate(acc_u[0][0], mx0, mu0, acc_u[0][0]);
                simdgroup_multiply_accumulate(acc_u[0][1], mx0, mu1, acc_u[0][1]);
                simdgroup_multiply_accumulate(acc_u[1][0], mx1, mu0, acc_u[1][0]);
                simdgroup_multiply_accumulate(acc_u[1][1], mx1, mu1, acc_u[1][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    // Single-pass FP32 inline situ epilogue reusing sh_mem (4 SGs * 512 floats = 8,192 B exact fit!)
    threadgroup float * sh_fg = (threadgroup float *) sh_mem + (int) sgitg * 512;
    threadgroup float * sh_fu = sh_fg + 256; // 16x16 floats each
    simdgroup_store(acc_g[0][0], sh_fg +   0, 16);
    simdgroup_store(acc_g[0][1], sh_fg +   8, 16);
    simdgroup_store(acc_g[1][0], sh_fg + 128, 16);
    simdgroup_store(acc_g[1][1], sh_fg + 136, 16);
    simdgroup_store(acc_u[0][0], sh_fu +   0, 16);
    simdgroup_store(acc_u[0][1], sh_fu +   8, 16);
    simdgroup_store(acc_u[1][0], sh_fu + 128, 16);
    simdgroup_store(acc_u[1][1], sh_fu + 136, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int m_loc  = (int)(tiisg & 15u);
    const int n_half = (int)(tiisg >> 4);
    const int m_out  = m0 + sg_m * 16 + m_loc;
    for (int i = 0; i < 8; ++i) {
        const int n_loc = n_half * 8 + i;
        const int n_out = sg_n * 16 + n_loc;
        if (n_out < ne) {
            const float g = sh_fg[n_loc * 16 + m_loc];
            const float u = sh_fu[n_loc * 16 + m_loc];
            hh[(int64_t)(r0 + n_out) * a.n_ff + m_out] = ink_situ_val(g, u, a.beta, a.lambda);
        }
    }
}

kernel void ink_mm_q2l64_gu_situ(
        constant ink_mm_q2l_gu_args & a [[buffer(0)]],
        device const char *           bank  [[buffer(1)]],
        device const float *          X     [[buffer(2)]],
        device const int32_t *        src   [[buffer(3)]],
        device const ink_moe_tile *   tiles [[buffer(4)]],
        device float *                hh    [[buffer(5)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_mem[512];
    ink_mm_q2l_gu_situ_impl<false>(a, bank, X, src, tiles, hh, sh_mem, tgpig, tiisg, sgitg);
}

kernel void ink_mm_q2l128_gu_situ(
        constant ink_mm_q2l_gu_args & a [[buffer(0)]],
        device const char *           bank  [[buffer(1)]],
        device const float *          X     [[buffer(2)]],
        device const int32_t *        src   [[buffer(3)]],
        device const ink_moe_tile *   tiles [[buffer(4)]],
        device float *                hh    [[buffer(5)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_mem[512];
    ink_mm_q2l_gu_situ_impl<true>(a, bank, X, src, tiles, hh, sh_mem, tgpig, tiisg, sgitg);
}

struct ink_mm_q2l_dn_args {
    int32_t  ne00;     // N_FF = 1152
    int32_t  ne01;     // N_EMBD = 2304 (multiple of 64)
    uint64_t nb01;     // row stride bytes (360 for Q2L64, 324 for Q2L128)
    uint64_t stride;   // expert stride bytes
    int32_t  n_tiles;
};

// Single-launch grouped MoE down projection v4 (BM=64, BN=32, BK=32, 8 float8x8 accs = ZERO spills, 8.0 KB = 4 TGs/core!)
template<bool IS_128>
inline void ink_mm_q2l_dn_impl(
        constant ink_mm_q2l_dn_args & a,
        device const char *         bank,
        device const float *        hh,
        device const ink_moe_tile * tiles,
        device float *              out,
        threadgroup float4 *        sh_mem, // 512 * 16B = 8,192 B (sh_w 5120B | sh_x 2560B)
        uint2  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr int KSTR = 40;
    threadgroup half * sh_w = (threadgroup half *) sh_mem; // 64 * 40 = 2560 halfs (5120 B)
    threadgroup half * sh_x = sh_w + 2560;                 // 32 * 40 = 1280 halfs (2560 B)

    const int m0 = (int) tgpig.x * 64;
    const ink_moe_tile tile = tiles[tgpig.y];
    const int ex = tile.ex;
    const int r0 = tile.r0;
    const int ne = tile.ne;
    const uint tid = (uint) sgitg * 32u + (uint) tiisg;

    const int sg_m = (int)(sgitg >> 1); // 0 or 1 (32 output channels)
    const int sg_n = (int)(sgitg & 1);  // 0 or 1 (16 tokens)
    const bool active_sg = (sg_n * 16 < ne);

    simdgroup_float8x8 acc[2][4];
    for (int ni = 0; ni < 2; ++ni)
        for (int mi = 0; mi < 4; ++mi)
            acc[ni][mi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const char * ebase = bank + (uint64_t) ex * a.stride;
    const int row64 = (int)(tid >> 1);
    const int hb    = (int)(tid & 1u);
    device const char * wrow = ebase + (uint64_t)(m0 + row64) * a.nb01;
    threadgroup half * dst_w = sh_w + row64 * KSTR + hb * 8;

    const int xn0 = (int)(tid >> 3);     // 0..15
    const int xk  = (int)(tid & 7u) * 4; // 0,4,..,28

    for (int k0 = 0; k0 < a.ne00; k0 += 32) {
        half2 dm;
        uint32_t q0_u, q1_u;
        const int ch32 = (k0 >> 5) & 1;
        if (IS_128) {
            const int ib128 = k0 >> 7;
            const int ch64  = (k0 >> 6) & 1;
            device const block_ink_q2l128 * blk = (device const block_ink_q2l128 *) wrow + ib128;
            dm = *(device const half2 *) blk;
            device const uint32_t * qp = (device const uint32_t *)(blk->qs + ch64 * 16 + hb * 8);
            q0_u = qp[0]; q1_u = qp[1];
        } else {
            const int ib64 = k0 >> 6;
            device const block_ink_q2l64 * blk = (device const block_ink_q2l64 *) wrow + ib64;
            dm = *(device const half2 *) blk;
            device const uint32_t * qp = (device const uint32_t *)(blk->qs + hb * 8);
            q0_u = qp[0]; q1_u = qp[1];
        }
        const half d0 = dm.x, mv = dm.y;
        const uchar4 b0 = as_type<uchar4>(q0_u);
        const uchar4 b1 = as_type<uchar4>(q1_u);
        if (ch32 == 0) {
            *(threadgroup half4 *)(dst_w +  0) = half4(b0 & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w +  4) = half4(b1 & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w + 16) = half4((b0 >> 2) & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w + 20) = half4((b1 >> 2) & uchar4(3)) * d0 + mv;
        } else {
            *(threadgroup half4 *)(dst_w +  0) = half4((b0 >> 4) & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w +  4) = half4((b1 >> 4) & uchar4(3)) * d0 + mv;
            *(threadgroup half4 *)(dst_w + 16) = half4(b0 >> 6) * d0 + mv;
            *(threadgroup half4 *)(dst_w + 20) = half4(b1 >> 6) * d0 + mv;
        }

        *(threadgroup half4 *)(sh_x + (xn0 +  0) * KSTR + xk) = (xn0 +  0 < ne) ? half4(*(device const float4 *)(hh + (int64_t)(r0 + xn0 +  0) * a.ne00 + k0 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 16) * KSTR + xk) = (xn0 + 16 < ne) ? half4(*(device const float4 *)(hh + (int64_t)(r0 + xn0 + 16) * a.ne00 + k0 + xk)) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (int k8 = 0; k8 < 32; k8 += 8) {
                simdgroup_half8x8 mx0, mx1;
                simdgroup_load(mx0, sh_x + (sg_n * 16 + 0) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx1, sh_x + (sg_n * 16 + 8) * KSTR + k8, KSTR, 0, false);
                for (int mi = 0; mi < 4; ++mi) {
                    simdgroup_half8x8 mw;
                    simdgroup_load(mw, sh_w + (sg_m * 32 + mi * 8) * KSTR + k8, KSTR, 0, true);
                    simdgroup_multiply_accumulate(acc[0][mi], mx0, mw, acc[0][mi]);
                    simdgroup_multiply_accumulate(acc[1][mi], mx1, mw, acc[1][mi]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    // Single-pass FP32 coalesced epilogue reusing sh_mem (4 SGs * 16x32 floats = 8,192 B exact fit!)
    threadgroup float * sh_f = (threadgroup float *) sh_mem + (int) sgitg * 512;
    for (int mi = 0; mi < 4; ++mi) {
        simdgroup_store(acc[0][mi], sh_f +   0 + mi * 8, 32);
        simdgroup_store(acc[1][mi], sh_f + 256 + mi * 8, 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int n_base = sg_n * 16;
    const int vn = min(16, ne - n_base);
    const int col_out = m0 + sg_m * 32 + (int) tiisg;
    for (int n_loc = 0; n_loc < vn; ++n_loc) {
        out[(int64_t)(r0 + n_base + n_loc) * a.ne01 + col_out] = sh_f[n_loc * 32 + (int) tiisg];
    }
}

kernel void ink_mm_q2l64_dn(
        constant ink_mm_q2l_dn_args & a [[buffer(0)]],
        device const char *           bank  [[buffer(1)]],
        device const float *          hh    [[buffer(2)]],
        device const ink_moe_tile *   tiles [[buffer(3)]],
        device float *                out   [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_mem[512];
    ink_mm_q2l_dn_impl<false>(a, bank, hh, tiles, out, sh_mem, tgpig, tiisg, sgitg);
}

kernel void ink_mm_q2l128_dn(
        constant ink_mm_q2l_dn_args & a [[buffer(0)]],
        device const char *           bank  [[buffer(1)]],
        device const float *          hh    [[buffer(2)]],
        device const ink_moe_tile *   tiles [[buffer(3)]],
        device float *                out   [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_mem[512];
    ink_mm_q2l_dn_impl<true>(a, bank, hh, tiles, out, sh_mem, tgpig, tiisg, sgitg);
}

// ---------------------------------------------------------------- High-Throughput BN=64 Q4_K Prefill GEMM (2x weight reuse vs ggml BN=32!)
// Grid: ((T + 63) / 64, ne01 / 64, 1), TG: (32, 4, 1) -> BM=64, BN=64, BK=32, KSTR=40 (10.2 KB shmem = 3 TGs/core!)
// Requires ne00 % 256 == 0, ne01 % 64 == 0. Loops k0 += 64 loading 16B-aligned qs ONCE per 64 K!
struct ink_mm_q4k_args {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  T;
    uint64_t nb01;
};

kernel void ink_mm_q4_K_f32(
        constant ink_mm_q4k_args & a [[buffer(0)]],
        device const char *  src0    [[buffer(1)]],
        device const float * src1    [[buffer(2)]],
        device float *       dst     [[buffer(3)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int KSTR = 40;
    threadgroup float4 sh_mem[640];
    threadgroup half * sh_w = (threadgroup half *) sh_mem; // 64 * 40 = 2560 halfs
    threadgroup half * sh_x = sh_w + 2560;                 // 64 * 40 = 2560 halfs

    const int t0 = (int) tgpig.x * 64;
    const int m0 = (int) tgpig.y * 64;
    const int ne = min(64, a.T - t0);
    if (ne <= 0) return;

    const uint tid = (uint) sgitg * 32u + (uint) tiisg;
    const int sg_m = (int)(sgitg >> 1);
    const int sg_n = (int)(sgitg & 1);
    const bool active_sg = (sg_n * 32 < ne);

    simdgroup_float8x8 acc[4][4];
    for (int ni = 0; ni < 4; ++ni)
        for (int mi = 0; mi < 4; ++mi)
            acc[ni][mi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int row64 = (int)(tid >> 1); // 0..63
    const int hb    = (int)(tid & 1u); // 0 or 1 (16 bytes of qs = 16 lo + 16 hi weights!)
    device const char * wrow = src0 + (uint64_t)(m0 + row64) * a.nb01;
    threadgroup half * dst_w = sh_w + row64 * KSTR + hb * 16;

    const int xn0 = (int)(tid >> 3);     // 0..15
    const int xk  = (int)(tid & 7u) * 4; // 0,4,..,28

    for (int k0 = 0; k0 < a.ne00; k0 += 64) {
        const int ib = k0 >> 8;        // QK_K = 256 block index
        const int j  = (k0 >> 6) & 3;  // 0..3 (64-weight pair of 32-weight sub-blocks)
        device const block_q4_K * blk = (device const block_q4_K *) wrow + ib;
        const half d    = blk->d;
        const half dmin = blk->dmin;
        const int is0 = j * 2;
        const int is1 = is0 + 1;
        uint8_t sc0, m0_q, sc1, m1_q;
        if (j < 2) {
            sc0  = blk->scales[is0] & 63u;
            m0_q = blk->scales[is0 + 4] & 63u;
            sc1  = blk->scales[is1] & 63u;
            m1_q = blk->scales[is1 + 4] & 63u;
        } else {
            sc0  = (blk->scales[is0 + 4] & 0x0Fu) | ((blk->scales[is0 - 4] >> 6) << 4);
            m0_q = (blk->scales[is0 + 4] >> 4)    | ((blk->scales[is0]     >> 6) << 4);
            sc1  = (blk->scales[is1 + 4] & 0x0Fu) | ((blk->scales[is1 - 4] >> 6) << 4);
            m1_q = (blk->scales[is1 + 4] >> 4)    | ((blk->scales[is1]     >> 6) << 4);
        }
        const half dl0 = d * half(sc0), ml0 = -dmin * half(m0_q);
        const half dl1 = d * half(sc1), ml1 = -dmin * half(m1_q);

        // Single 16-byte aligned load for 16 bytes of qs (32 4-bit weights = 16 for ch0 + 16 for ch1!)
        const uint4 qv = *(device const uint4 *)(blk->qs + j * 32 + hb * 16);
        const uchar4 b0 = as_type<uchar4>(qv.x);
        const uchar4 b1 = as_type<uchar4>(qv.y);
        const uchar4 b2 = as_type<uchar4>(qv.z);
        const uchar4 b3 = as_type<uchar4>(qv.w);

        // Half 0 (low nibbles): k0 .. k0+31
        *(threadgroup half4 *)(dst_w +  0) = half4(b0 & uchar4(0x0F)) * dl0 + ml0;
        *(threadgroup half4 *)(dst_w +  4) = half4(b1 & uchar4(0x0F)) * dl0 + ml0;
        *(threadgroup half4 *)(dst_w +  8) = half4(b2 & uchar4(0x0F)) * dl0 + ml0;
        *(threadgroup half4 *)(dst_w + 12) = half4(b3 & uchar4(0x0F)) * dl0 + ml0;

        *(threadgroup half4 *)(sh_x + (xn0 +  0) * KSTR + xk) = (xn0 +  0 < ne) ? half4(*(device const float4 *)(src1 + (int64_t)(t0 + xn0 +  0) * a.ne00 + k0 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 16) * KSTR + xk) = (xn0 + 16 < ne) ? half4(*(device const float4 *)(src1 + (int64_t)(t0 + xn0 + 16) * a.ne00 + k0 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 32) * KSTR + xk) = (xn0 + 32 < ne) ? half4(*(device const float4 *)(src1 + (int64_t)(t0 + xn0 + 32) * a.ne00 + k0 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 48) * KSTR + xk) = (xn0 + 48 < ne) ? half4(*(device const float4 *)(src1 + (int64_t)(t0 + xn0 + 48) * a.ne00 + k0 + xk)) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (int k8 = 0; k8 < 32; k8 += 8) {
                simdgroup_half8x8 mx0, mx1, mx2, mx3;
                simdgroup_load(mx0, sh_x + (sg_n * 32 +  0) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx1, sh_x + (sg_n * 32 +  8) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx2, sh_x + (sg_n * 32 + 16) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx3, sh_x + (sg_n * 32 + 24) * KSTR + k8, KSTR, 0, false);
                for (int mi = 0; mi < 4; ++mi) {
                    simdgroup_half8x8 mw;
                    simdgroup_load(mw, sh_w + (sg_m * 32 + mi * 8) * KSTR + k8, KSTR, 0, true);
                    simdgroup_multiply_accumulate(acc[0][mi], mx0, mw, acc[0][mi]);
                    simdgroup_multiply_accumulate(acc[1][mi], mx1, mw, acc[1][mi]);
                    simdgroup_multiply_accumulate(acc[2][mi], mx2, mw, acc[2][mi]);
                    simdgroup_multiply_accumulate(acc[3][mi], mx3, mw, acc[3][mi]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Half 1 (high nibbles): k0+32 .. k0+63 (ZERO device weight loads!)
        *(threadgroup half4 *)(dst_w +  0) = half4(b0 >> 4) * dl1 + ml1;
        *(threadgroup half4 *)(dst_w +  4) = half4(b1 >> 4) * dl1 + ml1;
        *(threadgroup half4 *)(dst_w +  8) = half4(b2 >> 4) * dl1 + ml1;
        *(threadgroup half4 *)(dst_w + 12) = half4(b3 >> 4) * dl1 + ml1;

        const int k1 = k0 + 32;
        *(threadgroup half4 *)(sh_x + (xn0 +  0) * KSTR + xk) = (xn0 +  0 < ne) ? half4(*(device const float4 *)(src1 + (int64_t)(t0 + xn0 +  0) * a.ne00 + k1 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 16) * KSTR + xk) = (xn0 + 16 < ne) ? half4(*(device const float4 *)(src1 + (int64_t)(t0 + xn0 + 16) * a.ne00 + k1 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 32) * KSTR + xk) = (xn0 + 32 < ne) ? half4(*(device const float4 *)(src1 + (int64_t)(t0 + xn0 + 32) * a.ne00 + k1 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 48) * KSTR + xk) = (xn0 + 48 < ne) ? half4(*(device const float4 *)(src1 + (int64_t)(t0 + xn0 + 48) * a.ne00 + k1 + xk)) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (int k8 = 0; k8 < 32; k8 += 8) {
                simdgroup_half8x8 mx0, mx1, mx2, mx3;
                simdgroup_load(mx0, sh_x + (sg_n * 32 +  0) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx1, sh_x + (sg_n * 32 +  8) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx2, sh_x + (sg_n * 32 + 16) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx3, sh_x + (sg_n * 32 + 24) * KSTR + k8, KSTR, 0, false);
                for (int mi = 0; mi < 4; ++mi) {
                    simdgroup_half8x8 mw;
                    simdgroup_load(mw, sh_w + (sg_m * 32 + mi * 8) * KSTR + k8, KSTR, 0, true);
                    simdgroup_multiply_accumulate(acc[0][mi], mx0, mw, acc[0][mi]);
                    simdgroup_multiply_accumulate(acc[1][mi], mx1, mw, acc[1][mi]);
                    simdgroup_multiply_accumulate(acc[2][mi], mx2, mw, acc[2][mi]);
                    simdgroup_multiply_accumulate(acc[3][mi], mx3, mw, acc[3][mi]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    threadgroup float * sh_f = (threadgroup float *) sh_mem + (int) sgitg * 512;
    const int n_sg = sg_n * 32;
    const int col_out = m0 + sg_m * 32 + (int) tiisg;
    for (int pass = 0; pass < 2; ++pass) {
        const int ni0 = pass * 2;
        for (int mi = 0; mi < 4; ++mi) {
            simdgroup_store(acc[ni0 + 0][mi], sh_f +   0 + mi * 8, 32);
            simdgroup_store(acc[ni0 + 1][mi], sh_f + 256 + mi * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int n_base = n_sg + ni0 * 8;
        const int vn = min(16, ne - n_base);
        for (int n_loc = 0; n_loc < vn; ++n_loc) {
            dst[(int64_t)(t0 + n_base + n_loc) * a.ne01 + col_out] = sh_f[n_loc * 32 + (int) tiisg];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------- Native GGUF Grouped BN=32 Zero-Spill Prefill MoE GEMMs (100% Lossless!)
// Covers 45/48 visits of down (Q2_0) + 45/48 visits of gate_up+situ (IQ2_XXS, IQ1_S, IQ2_XS) in 1 launch/chunk!
// BM=64 (32 situ), BN=32, BK=32, 8 simdgroup_float8x8 accs/SG (16 regs = ZERO spills!), 8.0 KB shmem (4 TGs/core!),
// eliminates ink_gather, b_gu (4.5 GiB DRAM!), ink_situ, and 6,144 per-expert launches on unmodified GGUF!

// 1. Grouped BN=32 Q2_0 down projection (45/48 visits! 8.0 KB shmem = 4 TGs/core, zero spills, 4-inst LUT dequant!)
kernel void ink_mm_q2_0_dn(
        constant ink_mm_q2l_dn_args & a [[buffer(0)]],
        device const char *           bank  [[buffer(1)]],
        device const float *          hh    [[buffer(2)]],
        device const ink_moe_tile *   tiles [[buffer(3)]],
        device float *                out   [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int KSTR = 40;
    threadgroup float4 sh_mem[512];
    threadgroup half * sh_w = (threadgroup half *) sh_mem; // 64 * 40 = 2560 halfs (5120 B)
    threadgroup half * sh_x = sh_w + 2560;                 // 32 * 40 = 1280 halfs (2560 B)

    const int m0 = (int) tgpig.x * 64;
    const ink_moe_tile tile = tiles[tgpig.y];
    const int slot = tile.ex;
    const int r0   = tile.r0;
    const int ne   = tile.ne;
    const uint tid = (uint) sgitg * 32u + (uint) tiisg;

    const int sg_m = (int)(sgitg >> 1); // 0 or 1 (32 outputs)
    const int sg_n = (int)(sgitg & 1);  // 0 or 1 (16 tokens)
    const bool active_sg = (sg_n * 16 < ne);

    simdgroup_float8x8 acc[2][4];
    for (int ni = 0; ni < 2; ++ni)
        for (int mi = 0; mi < 4; ++mi)
            acc[ni][mi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int row64 = (int)(tid >> 1);
    const int hb    = (int)(tid & 1u);
    device const char * wrow = ebase + (uint64_t)(m0 + row64) * a.nb01;
    threadgroup half * dst_w = sh_w + row64 * KSTR + hb * 16;

    const int xn0 = (int)(tid >> 3);     // 0..15
    const int xk  = (int)(tid & 7u) * 4; // 0,4,..,28

    for (int k0 = 0; k0 < a.ne00; k0 += 32) {
        const int ib64 = k0 >> 6;
        const int ch32 = (k0 >> 5) & 1;
        device const block_q2_0 * blk = (device const block_q2_0 *) wrow + ib64;
        const half d0 = blk->d;
        device const uint16_t * qp = (device const uint16_t *)(blk->qs + ch32 * 8 + hb * 4);
        const uchar4 b0 = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));

        *(threadgroup half4 *)(dst_w +  0) = ink_q2_lut_h4[b0.x] * d0;
        *(threadgroup half4 *)(dst_w +  4) = ink_q2_lut_h4[b0.y] * d0;
        *(threadgroup half4 *)(dst_w +  8) = ink_q2_lut_h4[b0.z] * d0;
        *(threadgroup half4 *)(dst_w + 12) = ink_q2_lut_h4[b0.w] * d0;

        *(threadgroup half4 *)(sh_x + (xn0 +  0) * KSTR + xk) = (xn0 +  0 < ne) ? half4(*(device const float4 *)(hh + (int64_t)(r0 + xn0 +  0) * a.ne00 + k0 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 16) * KSTR + xk) = (xn0 + 16 < ne) ? half4(*(device const float4 *)(hh + (int64_t)(r0 + xn0 + 16) * a.ne00 + k0 + xk)) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (int k8 = 0; k8 < 32; k8 += 8) {
                simdgroup_half8x8 mx0, mx1;
                simdgroup_load(mx0, sh_x + (sg_n * 16 + 0) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx1, sh_x + (sg_n * 16 + 8) * KSTR + k8, KSTR, 0, false);
                for (int mi = 0; mi < 4; ++mi) {
                    simdgroup_half8x8 mw;
                    simdgroup_load(mw, sh_w + (sg_m * 32 + mi * 8) * KSTR + k8, KSTR, 0, true);
                    simdgroup_multiply_accumulate(acc[0][mi], mx0, mw, acc[0][mi]);
                    simdgroup_multiply_accumulate(acc[1][mi], mx1, mw, acc[1][mi]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    threadgroup float * sh_f = (threadgroup float *) sh_mem + (int) sgitg * 512;
    for (int mi = 0; mi < 4; ++mi) {
        simdgroup_store(acc[0][mi], sh_f +   0 + mi * 8, 32);
        simdgroup_store(acc[1][mi], sh_f + 256 + mi * 8, 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int n_base = sg_n * 16;
    const int vn = min(16, ne - n_base);
    const int col_out = m0 + sg_m * 32 + (int) tiisg;
    for (int n_loc = 0; n_loc < vn; ++n_loc) {
        out[(int64_t)(r0 + n_base + n_loc) * a.ne01 + col_out] = sh_f[n_loc * 32 + (int) tiisg];
    }
}

// 2. Grouped BN=32 Native GGUF gate_up + inline situ (IQ2_XXS=0, IQ2_XS=1, IQ1_S=2) — 45/48 visits!
// tile = {slot, r0, ne, orig_ex}, reads stacked GGUF [gate(0..n_ff-1), up(n_ff..2*n_ff-1)] + gu_sc[orig_ex]!
template<int IQ_KIND>
inline void ink_mm_iq_gu_situ_impl(
        constant ink_mm_q2l_gu_args & a,
        device const char *         bank,
        device const float *        X,
        device const int32_t *      src,
        device const ink_moe_tile * tiles,
        device const float *        gu_sc,
        device float *              hh,
        threadgroup float4 *        sh_mem,
        threadgroup uint64_t *      svalues,
        threadgroup uint64_t *      ssigns64,
        uint2  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr int KSTR = 40;
    threadgroup half * sh_g = (threadgroup half *) sh_mem; // 32 * 40 = 1280 halfs (2560 B)
    threadgroup half * sh_u = sh_g + 1280;                 // 32 * 40 = 1280 halfs (2560 B)
    threadgroup half * sh_x = sh_u + 1280;                 // 32 * 40 = 1280 halfs (2560 B)

    const uint tid = (uint) sgitg * 32u + (uint) tiisg;
    if (IQ_KIND == 0) {
        for (uint i = tid; i < 256u; i += 128u) svalues[i]  = iq2xxs_grid[i];
        svalues[256u + tid] = ksigns64[tid]; // ssigns64 == svalues + 256
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (IQ_KIND == 1) {
        for (uint i = tid; i < 512u; i += 128u) svalues[i]  = iq2xs_grid[i];
        ssigns64[tid] = ksigns64[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int m0 = (int) tgpig.x * 32;
    const ink_moe_tile tile = tiles[tgpig.y];
    const int slot = tile.ex;
    const int r0   = tile.r0;
    const int ne   = tile.ne;
    const float gsc = gu_sc[tile.pad];

    const int sg_m = (int)(sgitg >> 1); // 0 or 1 (16 situ pairs)
    const int sg_n = (int)(sgitg & 1);  // 0 or 1 (16 tokens)
    const bool active_sg = (sg_n * 16 < ne);

    simdgroup_float8x8 acc_g[2][2];
    simdgroup_float8x8 acc_u[2][2];
    for (int ni = 0; ni < 2; ++ni) {
        acc_g[ni][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_g[ni][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[ni][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[ni][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    device const char * ebase = bank + (uint64_t) slot * a.stride;
    const int row64 = (int)(tid >> 1); // 0..31 = gate, 32..63 = up (stacked GGUF layout!)
    const int hb    = (int)(tid & 1u); // 0 = first 16 weights, 1 = second 16 weights of 32-elem sub-block
    const int g_row = (row64 < 32) ? (m0 + row64) : (m0 + (row64 - 32) + a.n_ff);
    device const char * wrow = ebase + (uint64_t) g_row * a.nb01;
    threadgroup half * dst_w = (row64 < 32 ? sh_g : sh_u) + (row64 & 31) * KSTR + hb * 16;

    const int xn0 = (int)(tid >> 3);
    const int xk  = (int)(tid & 7u) * 4;
    const int st0 = (xn0 +  0 < ne) ? src[r0 + xn0 +  0] : -1;
    const int st1 = (xn0 + 16 < ne) ? src[r0 + xn0 + 16] : -1;

    for (int k0 = 0; k0 < a.ne00; k0 += 32) {
        const int ibl = k0 >> 8;
        const int ib  = (k0 >> 5) & 7;
        if (IQ_KIND == 0) {
            device const block_iq2_xxs * xr = (device const block_iq2_xxs *) wrow + ibl;
            device const uint16_t * q2 = xr->qs + 4 * ib;
            const uint32_t aux01 = (uint32_t) q2[0] | ((uint32_t) q2[1] << 16);
            const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
            const uchar4 a8 = as_type<uchar4>(aux01);
            const half d = half(float(xr->d) * (0.5f + float(aux32 >> 28)) * 0.25f * gsc);
            half4 w0, w1, w2, w3;
            if (hb == 0) {
                ink_decode8_signed_h64(svalues[a8.x], ssigns64[ aux32        & 127u], w0, w1);
                ink_decode8_signed_h64(svalues[a8.y], ssigns64[(aux32 >>  7) & 127u], w2, w3);
            } else {
                ink_decode8_signed_h64(svalues[a8.z], ssigns64[(aux32 >> 14) & 127u], w0, w1);
                ink_decode8_signed_h64(svalues[a8.w], ssigns64[(aux32 >> 21) & 127u], w2, w3);
            }
            *(threadgroup half4 *)(dst_w +  0) = w0 * d;
            *(threadgroup half4 *)(dst_w +  4) = w1 * d;
            *(threadgroup half4 *)(dst_w +  8) = w2 * d;
            *(threadgroup half4 *)(dst_w + 12) = w3 * d;
        } else if (IQ_KIND == 1) {
            device const block_iq2_xs * xr = (device const block_iq2_xs *) wrow + ibl;
            device const uint16_t * q2 = xr->qs + 4 * ib;
            const uint8_t scb = xr->scales[ib];
            const half d = half(float(xr->d) * (0.5f + float(hb == 0 ? (scb & 0xf) : (scb >> 4))) * 0.25f * gsc);
            const uint16_t qq0 = q2[hb * 2 + 0];
            const uint16_t qq1 = q2[hb * 2 + 1];
            half4 w0, w1, w2, w3;
            ink_decode8_signed_h64(svalues[qq0 & 511u], ssigns64[qq0 >> 9], w0, w1);
            ink_decode8_signed_h64(svalues[qq1 & 511u], ssigns64[qq1 >> 9], w2, w3);
            *(threadgroup half4 *)(dst_w +  0) = w0 * d;
            *(threadgroup half4 *)(dst_w +  4) = w1 * d;
            *(threadgroup half4 *)(dst_w +  8) = w2 * d;
            *(threadgroup half4 *)(dst_w + 12) = w3 * d;
        } else {
            device const block_iq1_s * xr = (device const block_iq1_s *) wrow + ibl;
            device const uint8_t * qs = xr->qs + 4 * ib;
            const uint qh = (uint) xr->qh[ib];
            const float d_f = float(xr->d) * float(2 * ((qh >> 12) & 7u) + 1) * gsc;
            const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
            const half d = half(d_f);
            const half mv = half(d_f * delta);
            const uint32_t g0 = (hb == 0) ? iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)] : iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)];
            const uint32_t g1 = (hb == 0) ? iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)] : iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)];
            const uchar4 b0 = as_type<uchar4>(g0);
            const uchar4 b1 = as_type<uchar4>(g1);
            *(threadgroup half4 *)(dst_w +  0) = half4(b0 & uchar4(0x0F)) * d + mv;
            *(threadgroup half4 *)(dst_w +  4) = half4(b0 >> 4) * d + mv;
            *(threadgroup half4 *)(dst_w +  8) = half4(b1 & uchar4(0x0F)) * d + mv;
            *(threadgroup half4 *)(dst_w + 12) = half4(b1 >> 4) * d + mv;
        }

        *(threadgroup half4 *)(sh_x + (xn0 +  0) * KSTR + xk) = (st0 >= 0) ? half4(*(device const float4 *)(X + (int64_t) st0 * a.ne00 + k0 + xk)) : half4(0.0h);
        *(threadgroup half4 *)(sh_x + (xn0 + 16) * KSTR + xk) = (st1 >= 0) ? half4(*(device const float4 *)(X + (int64_t) st1 * a.ne00 + k0 + xk)) : half4(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (int k8 = 0; k8 < 32; k8 += 8) {
                simdgroup_half8x8 mx0, mx1, mg0, mg1, mu0, mu1;
                simdgroup_load(mx0, sh_x + (sg_n * 16 + 0) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mx1, sh_x + (sg_n * 16 + 8) * KSTR + k8, KSTR, 0, false);
                simdgroup_load(mg0, sh_g + (sg_m * 16 + 0) * KSTR + k8, KSTR, 0, true);
                simdgroup_load(mg1, sh_g + (sg_m * 16 + 8) * KSTR + k8, KSTR, 0, true);
                simdgroup_multiply_accumulate(acc_g[0][0], mx0, mg0, acc_g[0][0]);
                simdgroup_multiply_accumulate(acc_g[0][1], mx0, mg1, acc_g[0][1]);
                simdgroup_multiply_accumulate(acc_g[1][0], mx1, mg0, acc_g[1][0]);
                simdgroup_multiply_accumulate(acc_g[1][1], mx1, mg1, acc_g[1][1]);
                simdgroup_load(mu0, sh_u + (sg_m * 16 + 0) * KSTR + k8, KSTR, 0, true);
                simdgroup_load(mu1, sh_u + (sg_m * 16 + 8) * KSTR + k8, KSTR, 0, true);
                simdgroup_multiply_accumulate(acc_u[0][0], mx0, mu0, acc_u[0][0]);
                simdgroup_multiply_accumulate(acc_u[0][1], mx0, mu1, acc_u[0][1]);
                simdgroup_multiply_accumulate(acc_u[1][0], mx1, mu0, acc_u[1][0]);
                simdgroup_multiply_accumulate(acc_u[1][1], mx1, mu1, acc_u[1][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    threadgroup float * sh_fg = (threadgroup float *) sh_mem + (int) sgitg * 512;
    threadgroup float * sh_fu = sh_fg + 256;
    simdgroup_store(acc_g[0][0], sh_fg +   0, 16);
    simdgroup_store(acc_g[0][1], sh_fg +   8, 16);
    simdgroup_store(acc_g[1][0], sh_fg + 128, 16);
    simdgroup_store(acc_g[1][1], sh_fg + 136, 16);
    simdgroup_store(acc_u[0][0], sh_fu +   0, 16);
    simdgroup_store(acc_u[0][1], sh_fu +   8, 16);
    simdgroup_store(acc_u[1][0], sh_fu + 128, 16);
    simdgroup_store(acc_u[1][1], sh_fu + 136, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int m_loc  = (int)(tiisg & 15u);
    const int n_half = (int)(tiisg >> 4);
    const int m_out  = m0 + sg_m * 16 + m_loc;
    for (int i = 0; i < 8; ++i) {
        const int n_loc = n_half * 8 + i;
        const int n_out = sg_n * 16 + n_loc;
        if (n_out < ne) {
            const float g = sh_fg[n_loc * 16 + m_loc];
            const float u = sh_fu[n_loc * 16 + m_loc];
            hh[(int64_t)(r0 + n_out) * a.n_ff + m_out] = ink_situ_val(g, u, a.beta, a.lambda);
        }
    }
}

kernel void ink_mm_iq2_xxs_gu_situ(
        constant ink_mm_q2l_gu_args & a [[buffer(0)]],
        device const char *           bank  [[buffer(1)]],
        device const float *          X     [[buffer(2)]],
        device const int32_t *        src   [[buffer(3)]],
        device const ink_moe_tile *   tiles [[buffer(4)]],
        device const float *          gu_sc [[buffer(5)]],
        device float *                hh    [[buffer(6)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4   sh_mem[512];
    threadgroup uint64_t sh_lut[384]; // 256 svalues + 128 ssigns64 = 3 KB
    ink_mm_iq_gu_situ_impl<0>(a, bank, X, src, tiles, gu_sc, hh, sh_mem, sh_lut, sh_lut + 256, tgpig, tiisg, sgitg);
}

kernel void ink_mm_iq2_xs_gu_situ(
        constant ink_mm_q2l_gu_args & a [[buffer(0)]],
        device const char *           bank  [[buffer(1)]],
        device const float *          X     [[buffer(2)]],
        device const int32_t *        src   [[buffer(3)]],
        device const ink_moe_tile *   tiles [[buffer(4)]],
        device const float *          gu_sc [[buffer(5)]],
        device float *                hh    [[buffer(6)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4   sh_mem[512];
    threadgroup uint64_t sh_lut[640]; // 512 svalues + 128 ssigns64 = 5 KB
    ink_mm_iq_gu_situ_impl<1>(a, bank, X, src, tiles, gu_sc, hh, sh_mem, sh_lut, sh_lut + 512, tgpig, tiisg, sgitg);
}

kernel void ink_mm_iq1_s_gu_situ(
        constant ink_mm_q2l_gu_args & a [[buffer(0)]],
        device const char *           bank  [[buffer(1)]],
        device const float *          X     [[buffer(2)]],
        device const int32_t *        src   [[buffer(3)]],
        device const ink_moe_tile *   tiles [[buffer(4)]],
        device const float *          gu_sc [[buffer(5)]],
        device float *                hh    [[buffer(6)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_mem[512];
    threadgroup uint64_t * dummy = (threadgroup uint64_t *) sh_mem;
    ink_mm_iq_gu_situ_impl<2>(a, bank, X, src, tiles, gu_sc, hh, sh_mem, dummy, dummy, tgpig, tiisg, sgitg);
}

// ---------------------------------------------------------------- Zero-LUT INK_Q2L Decode T=1 MoE Kernels (v3)
// v3: 16 lanes/row (144-160B contiguous cache-line streaming!), NR=4 pairs (8 rows) for gu_situ,
//     NR=8 rows for dn & dn_reduce (8x hh register reuse!), unscaled bitshifts + FP32 dot sum (0 denormal loss!).
struct ink_moe_q2l_gu_args {
    int32_t  ne00;
    int32_t  n_ff;
    uint64_t nb01;
    uint64_t stride;
    float    beta;
    float    lambda;
};

inline float ink_q2l_dot32_f(
        device const char * p, int qs_off,
        half4 y0a, half4 y0b, half4 y1a, half4 y1b,
        half4 y2a, half4 y2b, half4 y3a, half4 y3b,
        float sumx) {
    const half2 dm = *(device const half2 *) p;
    device const uint32_t * qp = (device const uint32_t *)(p + 4 + qs_off);
    const uchar4 b0 = as_type<uchar4>(qp[0]);
    const uchar4 b1 = as_type<uchar4>(qp[1]);
    const float a0 = float(dot(y0a, half4(b0 & uchar4(3))) + dot(y0b, half4(b1 & uchar4(3))))
                   + float(dot(y1a, half4((b0 >> 2) & uchar4(3))) + dot(y1b, half4((b1 >> 2) & uchar4(3))));
    const float a1 = float(dot(y2a, half4((b0 >> 4) & uchar4(3))) + dot(y2b, half4((b1 >> 4) & uchar4(3))))
                   + float(dot(y3a, half4(b0 >> 6)) + dot(y3b, half4(b1 >> 6)));
    return float(dm.x) * (a0 + a1) + float(dm.y) * sumx;
}

// 16 lanes/row x 2 sub-groups/SG x NR=4 pairs (8 rows!) = 8 situ/SG, 32 situ/TG (NSG=4).
// 16 lanes span 512 weights = 144B (Q2L128) / 160B (Q2L64) contiguous (> 1 full 128B cache line!), 90% util on 2304!
template<bool IS_128>
inline void ink_moe_gu_situ_q2l_impl(
        constant ink_moe_q2l_gu_args & a,
        device const char *    bank,
        device const float *   x,
        device const int32_t * ids,
        device float *         hh,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int e = (int) tgpig.z;
    const int ex = ids[e];
    if (ex < 0) return;

    const int lane   = (int)(tiisg & 15);
    const int sg_row = (int)(tiisg >> 4); // 0 or 1
    const int pair0  = ((int) tgpig.x * (int) nsg + (int) sgitg) * 8 + sg_row * 4;
    if (pair0 >= a.n_ff) return;
    const int np = min(4, a.n_ff - pair0);

    device const char * r0 = bank + (uint64_t) ex * a.stride + (uint64_t)(2 * pair0) * a.nb01;
    const int hb = lane & 1;
    const int lane_blk = lane >> 1; // 0..7 (8 consecutive 64-weight chunks = 512 weights!)

    float sg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float su[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = 0; k0 < a.ne00; k0 += 512) {
        const int blk64 = (k0 >> 6) + lane_blk;
        if ((blk64 << 6) < a.ne00) {
            const int base  = (blk64 << 6) + (hb << 3);
            const half4 y0a = half4(*(device const float4 *)(x + base +  0));
            const half4 y0b = half4(*(device const float4 *)(x + base +  4));
            const half4 y1a = half4(*(device const float4 *)(x + base + 16));
            const half4 y1b = half4(*(device const float4 *)(x + base + 20));
            const half4 y2a = half4(*(device const float4 *)(x + base + 32));
            const half4 y2b = half4(*(device const float4 *)(x + base + 36));
            const half4 y3a = half4(*(device const float4 *)(x + base + 48));
            const half4 y3b = half4(*(device const float4 *)(x + base + 52));
            const float4 ys4 = (float4(y0a) + float4(y0b)) + (float4(y1a) + float4(y1b))
                             + (float4(y2a) + float4(y2b)) + (float4(y3a) + float4(y3b));
            const float sumx = (ys4.x + ys4.y) + (ys4.z + ys4.w);

            const uint64_t blk_off = IS_128 ? ((uint64_t)(blk64 >> 1) * sizeof(block_ink_q2l128))
                                            : ((uint64_t) blk64       * sizeof(block_ink_q2l64));
            const int qs_off = (IS_128 ? ((blk64 & 1) * 16) : 0) + (hb << 3);

            device const char * p = r0 + blk_off;
            for (int r = 0; r < np; ++r) {
                sg[r] += ink_q2l_dot32_f(p, qs_off, y0a, y0b, y1a, y1b, y2a, y2b, y3a, y3b, sumx); p += a.nb01;
                su[r] += ink_q2l_dot32_f(p, qs_off, y0a, y0b, y1a, y1b, y2a, y2b, y3a, y3b, sumx); p += a.nb01;
            }
        }
    }

    for (int r = 0; r < np; ++r) {
        float g = sg[r], u = su[r];
        g += simd_shuffle_xor(g, 1); g += simd_shuffle_xor(g, 2); g += simd_shuffle_xor(g, 4); g += simd_shuffle_xor(g, 8);
        u += simd_shuffle_xor(u, 1); u += simd_shuffle_xor(u, 2); u += simd_shuffle_xor(u, 4); u += simd_shuffle_xor(u, 8);
        if (lane == 0) hh[(int64_t) e * a.n_ff + pair0 + r] = ink_situ_val(g, u, a.beta, a.lambda);
    }
}

kernel void ink_moe_gu_situ_q2l64(
        constant ink_moe_q2l_gu_args & a [[buffer(0)]],
        device const char *    bank [[buffer(1)]],
        device const float *   x    [[buffer(2)]],
        device const int32_t * ids  [[buffer(3)]],
        device float *         hh   [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_gu_situ_q2l_impl<false>(a, bank, x, ids, hh, tgpig, tiisg, sgitg, nsg);
}

kernel void ink_moe_gu_situ_q2l128(
        constant ink_moe_q2l_gu_args & a [[buffer(0)]],
        device const char *    bank [[buffer(1)]],
        device const float *   x    [[buffer(2)]],
        device const int32_t * ids  [[buffer(3)]],
        device float *         hh   [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_gu_situ_q2l_impl<true>(a, bank, x, ids, hh, tgpig, tiisg, sgitg, nsg);
}

// Parallel INK_Q2L down projection v3 (16 lanes/row x 2 sub-groups/SG x NR=8 rows = 16 rows/SG, 64 rows/TG at NSG=4!)
struct ink_moe_q2l_dn_args {
    int32_t  ne00;
    int32_t  ne01;
    uint64_t nb01;
    uint64_t stride;
};

template<bool IS_128>
inline void ink_moe_dn_q2l_impl(
        constant ink_moe_q2l_dn_args & a,
        device const char *    bank,
        device const float *   hh,
        device const int32_t * ids,
        device float *         out,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int e = (int) tgpig.z;
    const int ex = ids[e];
    const int lane   = (int)(tiisg & 15);
    const int sg_row = (int)(tiisg >> 4); // 0 or 1
    const int row0   = ((int) tgpig.x * (int) nsg + (int) sgitg) * 16 + sg_row * 8;
    if (row0 >= a.ne01) return;
    const int nr = min(8, a.ne01 - row0);
    if (ex < 0) {
        if (lane == 0) {
            for (int r = 0; r < nr; ++r) out[(int64_t) e * a.ne01 + row0 + r] = 0.0f;
        }
        return;
    }

    device const char * rp0 = bank + (uint64_t) ex * a.stride + (uint64_t) row0 * a.nb01;
    device const float * he = hh + (int64_t) e * a.ne00;
    const int hb = lane & 1;
    const int lane_blk = lane >> 1;

    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < a.ne00; k0 += 512) {
        const int blk64 = (k0 >> 6) + lane_blk;
        if ((blk64 << 6) < a.ne00) {
            const int base  = (blk64 << 6) + (hb << 3);
            const half4 y0a = half4(*(device const float4 *)(he + base +  0));
            const half4 y0b = half4(*(device const float4 *)(he + base +  4));
            const half4 y1a = half4(*(device const float4 *)(he + base + 16));
            const half4 y1b = half4(*(device const float4 *)(he + base + 20));
            const half4 y2a = half4(*(device const float4 *)(he + base + 32));
            const half4 y2b = half4(*(device const float4 *)(he + base + 36));
            const half4 y3a = half4(*(device const float4 *)(he + base + 48));
            const half4 y3b = half4(*(device const float4 *)(he + base + 52));
            const float4 ys4 = (float4(y0a) + float4(y0b)) + (float4(y1a) + float4(y1b))
                             + (float4(y2a) + float4(y2b)) + (float4(y3a) + float4(y3b));
            const float sumx = (ys4.x + ys4.y) + (ys4.z + ys4.w);

            const uint64_t blk_off = IS_128 ? ((uint64_t)(blk64 >> 1) * sizeof(block_ink_q2l128))
                                            : ((uint64_t) blk64       * sizeof(block_ink_q2l64));
            const int qs_off = (IS_128 ? ((blk64 & 1) * 16) : 0) + (hb << 3);

            device const char * p = rp0 + blk_off;
            for (int r = 0; r < nr; ++r) {
                s[r] += ink_q2l_dot32_f(p, qs_off, y0a, y0b, y1a, y1b, y2a, y2b, y3a, y3b, sumx);
                p += a.nb01;
            }
        }
    }

    for (int r = 0; r < nr; ++r) {
        float v = s[r];
        v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
        if (lane == 0) out[(int64_t) e * a.ne01 + row0 + r] = v;
    }
}

kernel void ink_moe_dn_q2l64(
        constant ink_moe_q2l_dn_args & a [[buffer(0)]],
        device const char *    bank [[buffer(1)]],
        device const float *   hh   [[buffer(2)]],
        device const int32_t * ids  [[buffer(3)]],
        device float *         out  [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_dn_q2l_impl<false>(a, bank, hh, ids, out, tgpig, tiisg, sgitg, nsg);
}

kernel void ink_moe_dn_q2l128(
        constant ink_moe_q2l_dn_args & a [[buffer(0)]],
        device const char *    bank [[buffer(1)]],
        device const float *   hh   [[buffer(2)]],
        device const int32_t * ids  [[buffer(3)]],
        device float *         out  [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_dn_q2l_impl<true>(a, bank, hh, ids, out, tgpig, tiisg, sgitg, nsg);
}

// Fused INK_Q2L down + reduce v3 (16 lanes/row x 2 sub-groups/SG x NR=8 rows = 16 rows/SG, 32 rows/TG at NSG=2 -> 72 TGs!)
// 8x fewer hh loads + 4x longer contiguous DRAM burst (160B vs 40B) than v2!
template<bool IS_128>
inline void ink_moe_dn_reduce_q2l_impl(
        constant ink_moe_dn_args & a,
        device const char *    bank,
        device const float *   hh,
        device const int32_t * ids,
        device const float *   wt,
        device float *         out,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int lane   = (int)(tiisg & 15);
    const int sg_row = (int)(tiisg >> 4); // 0 or 1
    const int row0   = ((int) tgpig.x * (int) nsg + (int) sgitg) * 16 + sg_row * 8;
    if (row0 >= a.ne01) return;
    const int nr = min(8, a.ne01 - row0);
    const int hb = lane & 1;
    const int lane_blk = lane >> 1;

    float sumf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int e = 0; e < a.n_active; ++e) {
        const int ex = ids[e];
        if (ex < 0) continue;
        const float w = wt[e];
        device const char * rp0 = bank + (uint64_t) ex * a.stride + (uint64_t) row0 * a.nb01;
        device const float * he = hh + (int64_t) e * a.ne00;
        for (int k0 = 0; k0 < a.ne00; k0 += 512) {
            const int blk64 = (k0 >> 6) + lane_blk;
            if ((blk64 << 6) < a.ne00) {
                const int base  = (blk64 << 6) + (hb << 3);
                const half4 y0a = half4(*(device const float4 *)(he + base +  0));
                const half4 y0b = half4(*(device const float4 *)(he + base +  4));
                const half4 y1a = half4(*(device const float4 *)(he + base + 16));
                const half4 y1b = half4(*(device const float4 *)(he + base + 20));
                const half4 y2a = half4(*(device const float4 *)(he + base + 32));
                const half4 y2b = half4(*(device const float4 *)(he + base + 36));
                const half4 y3a = half4(*(device const float4 *)(he + base + 48));
                const half4 y3b = half4(*(device const float4 *)(he + base + 52));
                const float4 ys4 = (float4(y0a) + float4(y0b)) + (float4(y1a) + float4(y1b))
                                 + (float4(y2a) + float4(y2b)) + (float4(y3a) + float4(y3b));
                const float sumx = (ys4.x + ys4.y) + (ys4.z + ys4.w);

                const uint64_t blk_off = IS_128 ? ((uint64_t)(blk64 >> 1) * sizeof(block_ink_q2l128))
                                                : ((uint64_t) blk64       * sizeof(block_ink_q2l64));
                const int qs_off = (IS_128 ? ((blk64 & 1) * 16) : 0) + (hb << 3);
                device const char * p = rp0 + blk_off;
                for (int r = 0; r < nr; ++r) {
                    sumf[r] += w * ink_q2l_dot32_f(p, qs_off, y0a, y0b, y1a, y1b, y2a, y2b, y3a, y3b, sumx);
                    p += a.nb01;
                }
            }
        }
    }

    for (int r = 0; r < nr; ++r) {
        float v = sumf[r];
        v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
        if (lane == 0) out[row0 + r] = v;
    }
}

kernel void ink_moe_dn_reduce_q2l64(
        constant ink_moe_dn_args & a [[buffer(0)]],
        device const char *    bank [[buffer(1)]],
        device const float *   hh   [[buffer(2)]],
        device const int32_t * ids  [[buffer(3)]],
        device const float *   wt   [[buffer(4)]],
        device float *         out  [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_dn_reduce_q2l_impl<false>(a, bank, hh, ids, wt, out, tgpig, tiisg, sgitg, nsg);
}

kernel void ink_moe_dn_reduce_q2l128(
        constant ink_moe_dn_args & a [[buffer(0)]],
        device const char *    bank [[buffer(1)]],
        device const float *   hh   [[buffer(2)]],
        device const int32_t * ids  [[buffer(3)]],
        device const float *   wt   [[buffer(4)]],
        device float *         out  [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_dn_reduce_q2l_impl<true>(a, bank, hh, ids, wt, out, tgpig, tiisg, sgitg, nsg);
}

// ---------------------------------------------------------------- Zero-LUT INK_Q2L Batched Verify (T=2..8) MoE Kernels (v3)
// v3: 16 lanes/row (144-160B contiguous DRAM bursts!), NR=4 pairs (gu) / NR=8 rows (dn) on 1-tok & 2-tok fast paths,
//     bit-shift dequant (ZERO FP16 denormal loss!), zero stack spills!
template<bool IS_128>
inline void ink_moe_gu_situ_batch_q2l_impl(
        constant ink_moe_gu_batch_args & a,
        device const char *     bank,
        device const float *    x,
        device const int32_t *  u_ex,
        device const uint32_t * u_mask,
        device const int32_t *  u_count,
        device float *          hh,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int u = (int) tgpig.z;
    if (u >= u_count[0]) return;
    const int ex = u_ex[u];
    const uint32_t mask = u_mask[u];
    if (ex < 0 || mask == 0u) return;

    const int lane   = (int)(tiisg & 15);
    const int sg_row = (int)(tiisg >> 4); // 0 or 1
    const int pair0  = ((int) tgpig.x * (int) nsg + (int) sgitg) * 8 + sg_row * 4;
    if (pair0 >= a.n_ff) return;
    const int np = min(4, a.n_ff - pair0);

    device const char * r0 = bank + (uint64_t) ex * a.stride + (uint64_t)(2 * pair0) * a.nb01;
    const int hb = lane & 1;
    const int lane_blk = lane >> 1;
    const uint32_t m_rem = mask & (mask - 1u);

    // Path 1: single token (same 55+ GB/s NR=4 16-lane fast path as T=1!)
    if (m_rem == 0u) {
        const int t0 = (int) ctz(mask);
        device const float * xt = x + (int64_t) t0 * a.ne00;
        float sg[4] = {0.f, 0.f, 0.f, 0.f}, su[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < a.ne00; k0 += 512) {
            const int blk64 = (k0 >> 6) + lane_blk;
            if ((blk64 << 6) < a.ne00) {
                const int base  = (blk64 << 6) + (hb << 3);
                const half4 y0a = half4(*(device const float4 *)(xt + base +  0));
                const half4 y0b = half4(*(device const float4 *)(xt + base +  4));
                const half4 y1a = half4(*(device const float4 *)(xt + base + 16));
                const half4 y1b = half4(*(device const float4 *)(xt + base + 20));
                const half4 y2a = half4(*(device const float4 *)(xt + base + 32));
                const half4 y2b = half4(*(device const float4 *)(xt + base + 36));
                const half4 y3a = half4(*(device const float4 *)(xt + base + 48));
                const half4 y3b = half4(*(device const float4 *)(xt + base + 52));
                const float4 ys4 = (float4(y0a) + float4(y0b)) + (float4(y1a) + float4(y1b))
                                 + (float4(y2a) + float4(y2b)) + (float4(y3a) + float4(y3b));
                const float sumx = (ys4.x + ys4.y) + (ys4.z + ys4.w);
                const uint64_t blk_off = IS_128 ? ((uint64_t)(blk64 >> 1) * sizeof(block_ink_q2l128))
                                                : ((uint64_t) blk64       * sizeof(block_ink_q2l64));
                const int qs_off = (IS_128 ? ((blk64 & 1) * 16) : 0) + (hb << 3);
                device const char * p = r0 + blk_off;
                for (int r = 0; r < np; ++r) {
                    sg[r] += ink_q2l_dot32_f(p, qs_off, y0a, y0b, y1a, y1b, y2a, y2b, y3a, y3b, sumx); p += a.nb01;
                    su[r] += ink_q2l_dot32_f(p, qs_off, y0a, y0b, y1a, y1b, y2a, y2b, y3a, y3b, sumx); p += a.nb01;
                }
            }
        }
        for (int r = 0; r < np; ++r) {
            float g = sg[r], u_v = su[r];
            g += simd_shuffle_xor(g, 1); g += simd_shuffle_xor(g, 2); g += simd_shuffle_xor(g, 4); g += simd_shuffle_xor(g, 8);
            u_v += simd_shuffle_xor(u_v, 1); u_v += simd_shuffle_xor(u_v, 2); u_v += simd_shuffle_xor(u_v, 4); u_v += simd_shuffle_xor(u_v, 8);
            if (lane == 0) hh[((int64_t) u * a.T + t0) * a.n_ff + pair0 + r] = ink_situ_val(g, u_v, a.beta, a.lambda);
        }
        return;
    }

    // Path 2: 2..8 shared tokens — 16-lane contiguous bursts, bitshift dequant ONCE across all active tokens!
    for (int rp = 0; rp < np; ++rp) {
        const int row = pair0 + rp;
        float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f, sg4 = 0.f, sg5 = 0.f, sg6 = 0.f, sg7 = 0.f;
        float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f, su4 = 0.f, su5 = 0.f, su6 = 0.f, su7 = 0.f;
        device const char * gp_row = r0 + (uint64_t)(2 * rp) * a.nb01;
        device const char * up_row = gp_row + a.nb01;
        for (int k0 = 0; k0 < a.ne00; k0 += 512) {
            const int blk64 = (k0 >> 6) + lane_blk;
            if ((blk64 << 6) >= a.ne00) continue;
            const int base  = (blk64 << 6) + (hb << 3);
            const uint64_t blk_off = IS_128 ? ((uint64_t)(blk64 >> 1) * sizeof(block_ink_q2l128))
                                            : ((uint64_t) blk64       * sizeof(block_ink_q2l64));
            const int qs_off = (IS_128 ? ((blk64 & 1) * 16) : 0) + (hb << 3);

            const half2 dmg = *(device const half2 *)(gp_row + blk_off);
            device const uint32_t * qpg = (device const uint32_t *)(gp_row + blk_off + 4 + qs_off);
            const uchar4 bg0 = as_type<uchar4>(qpg[0]), bg1 = as_type<uchar4>(qpg[1]);
            const half dg = dmg.x, mg = dmg.y;
            const half4 wg0a = half4(bg0 & uchar4(3)) * dg + mg,        wg0b = half4(bg1 & uchar4(3)) * dg + mg;
            const half4 wg1a = half4((bg0 >> 2) & uchar4(3)) * dg + mg, wg1b = half4((bg1 >> 2) & uchar4(3)) * dg + mg;
            const half4 wg2a = half4((bg0 >> 4) & uchar4(3)) * dg + mg, wg2b = half4((bg1 >> 4) & uchar4(3)) * dg + mg;
            const half4 wg3a = half4(bg0 >> 6) * dg + mg,               wg3b = half4(bg1 >> 6) * dg + mg;

            const half2 dmu = *(device const half2 *)(up_row + blk_off);
            device const uint32_t * qpu = (device const uint32_t *)(up_row + blk_off + 4 + qs_off);
            const uchar4 bu0 = as_type<uchar4>(qpu[0]), bu1 = as_type<uchar4>(qpu[1]);
            const half du = dmu.x, mu = dmu.y;
            const half4 wu0a = half4(bu0 & uchar4(3)) * du + mu,        wu0b = half4(bu1 & uchar4(3)) * du + mu;
            const half4 wu1a = half4((bu0 >> 2) & uchar4(3)) * du + mu, wu1b = half4((bu1 >> 2) & uchar4(3)) * du + mu;
            const half4 wu2a = half4((bu0 >> 4) & uchar4(3)) * du + mu, wu2b = half4((bu1 >> 4) & uchar4(3)) * du + mu;
            const half4 wu3a = half4(bu0 >> 6) * du + mu,               wu3b = half4(bu1 >> 6) * du + mu;

            #define Q2L_GU_MT3(TIDX, AG, AU) if (mask & (1u << (TIDX))) { \
                device const float * xt = x + (int64_t)(TIDX) * a.ne00 + base; \
                const half4 y0a = half4(*(device const float4 *)(xt +  0)), y0b = half4(*(device const float4 *)(xt +  4)); \
                const half4 y1a = half4(*(device const float4 *)(xt + 16)), y1b = half4(*(device const float4 *)(xt + 20)); \
                const half4 y2a = half4(*(device const float4 *)(xt + 32)), y2b = half4(*(device const float4 *)(xt + 36)); \
                const half4 y3a = half4(*(device const float4 *)(xt + 48)), y3b = half4(*(device const float4 *)(xt + 52)); \
                AG += float(dot(y0a, wg0a) + dot(y0b, wg0b)) + float(dot(y1a, wg1a) + dot(y1b, wg1b)) \
                    + float(dot(y2a, wg2a) + dot(y2b, wg2b)) + float(dot(y3a, wg3a) + dot(y3b, wg3b)); \
                AU += float(dot(y0a, wu0a) + dot(y0b, wu0b)) + float(dot(y1a, wu1a) + dot(y1b, wu1b)) \
                    + float(dot(y2a, wu2a) + dot(y2b, wu2b)) + float(dot(y3a, wu3a) + dot(y3b, wu3b)); \
            }
            Q2L_GU_MT3(0, sg0, su0); Q2L_GU_MT3(1, sg1, su1); Q2L_GU_MT3(2, sg2, su2); Q2L_GU_MT3(3, sg3, su3);
            Q2L_GU_MT3(4, sg4, su4); Q2L_GU_MT3(5, sg5, su5); Q2L_GU_MT3(6, sg6, su6); Q2L_GU_MT3(7, sg7, su7);
            #undef Q2L_GU_MT3
        }
        #define Q2L_GU_OUT3(TIDX, SG, SU) if (mask & (1u << (TIDX))) { \
            SG += simd_shuffle_xor(SG, 1); SG += simd_shuffle_xor(SG, 2); SG += simd_shuffle_xor(SG, 4); SG += simd_shuffle_xor(SG, 8); \
            SU += simd_shuffle_xor(SU, 1); SU += simd_shuffle_xor(SU, 2); SU += simd_shuffle_xor(SU, 4); SU += simd_shuffle_xor(SU, 8); \
            if (lane == 0) hh[((int64_t) u * a.T + (TIDX)) * a.n_ff + row] = ink_situ_val(SG, SU, a.beta, a.lambda); \
        }
        Q2L_GU_OUT3(0, sg0, su0); Q2L_GU_OUT3(1, sg1, su1); Q2L_GU_OUT3(2, sg2, su2); Q2L_GU_OUT3(3, sg3, su3);
        Q2L_GU_OUT3(4, sg4, su4); Q2L_GU_OUT3(5, sg5, su5); Q2L_GU_OUT3(6, sg6, su6); Q2L_GU_OUT3(7, sg7, su7);
        #undef Q2L_GU_OUT3
    }
}

kernel void ink_moe_gu_situ_batch_q2l64(
        constant ink_moe_gu_batch_args & a [[buffer(0)]],
        device const char *     bank    [[buffer(1)]],
        device const float *    x       [[buffer(2)]],
        device const int32_t *  u_ex    [[buffer(3)]],
        device const uint32_t * u_mask  [[buffer(4)]],
        device const int32_t *  u_count [[buffer(5)]],
        device float *          hh      [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_gu_situ_batch_q2l_impl<false>(a, bank, x, u_ex, u_mask, u_count, hh, tgpig, tiisg, sgitg, nsg);
}

kernel void ink_moe_gu_situ_batch_q2l128(
        constant ink_moe_gu_batch_args & a [[buffer(0)]],
        device const char *     bank    [[buffer(1)]],
        device const float *    x       [[buffer(2)]],
        device const int32_t *  u_ex    [[buffer(3)]],
        device const uint32_t * u_mask  [[buffer(4)]],
        device const int32_t *  u_count [[buffer(5)]],
        device float *          hh      [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_gu_situ_batch_q2l_impl<true>(a, bank, x, u_ex, u_mask, u_count, hh, tgpig, tiisg, sgitg, nsg);
}

template<bool IS_128>
inline void ink_moe_dn_batch_q2l_impl(
        constant ink_moe_dn_batch_args & a,
        device const char *     bank,
        device const float *    hh,
        device const int32_t *  u_ex,
        device const uint32_t * u_mask,
        device const int32_t *  u_count,
        device float *          out,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int u = (int) tgpig.z;
    if (u >= u_count[0]) return;
    const int ex = u_ex[u];
    const uint32_t mask = u_mask[u];
    if (ex < 0 || mask == 0u) return;

    const int lane   = (int)(tiisg & 15);
    const int sg_row = (int)(tiisg >> 4); // 0 or 1
    const int row0   = ((int) tgpig.x * (int) nsg + (int) sgitg) * 16 + sg_row * 8;
    if (row0 >= a.ne01) return;
    const int nr = min(8, a.ne01 - row0);

    device const char * rp0 = bank + (uint64_t) ex * a.stride + (uint64_t) row0 * a.nb01;
    const int hb = lane & 1;
    const int lane_blk = lane >> 1;
    const uint32_t m_rem = mask & (mask - 1u);

    if (m_rem == 0u) {
        const int t0 = (int) ctz(mask);
        device const float * he = hh + ((int64_t) u * a.T + t0) * a.ne00;
        float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < a.ne00; k0 += 512) {
            const int blk64 = (k0 >> 6) + lane_blk;
            if ((blk64 << 6) < a.ne00) {
                const int base  = (blk64 << 6) + (hb << 3);
                const half4 y0a = half4(*(device const float4 *)(he + base +  0));
                const half4 y0b = half4(*(device const float4 *)(he + base +  4));
                const half4 y1a = half4(*(device const float4 *)(he + base + 16));
                const half4 y1b = half4(*(device const float4 *)(he + base + 20));
                const half4 y2a = half4(*(device const float4 *)(he + base + 32));
                const half4 y2b = half4(*(device const float4 *)(he + base + 36));
                const half4 y3a = half4(*(device const float4 *)(he + base + 48));
                const half4 y3b = half4(*(device const float4 *)(he + base + 52));
                const float4 ys4 = (float4(y0a) + float4(y0b)) + (float4(y1a) + float4(y1b))
                                 + (float4(y2a) + float4(y2b)) + (float4(y3a) + float4(y3b));
                const float sumx = (ys4.x + ys4.y) + (ys4.z + ys4.w);
                const uint64_t blk_off = IS_128 ? ((uint64_t)(blk64 >> 1) * sizeof(block_ink_q2l128))
                                                : ((uint64_t) blk64       * sizeof(block_ink_q2l64));
                const int qs_off = (IS_128 ? ((blk64 & 1) * 16) : 0) + (hb << 3);
                device const char * p = rp0 + blk_off;
                for (int r = 0; r < nr; ++r) {
                    s[r] += ink_q2l_dot32_f(p, qs_off, y0a, y0b, y1a, y1b, y2a, y2b, y3a, y3b, sumx);
                    p += a.nb01;
                }
            }
        }
        for (int r = 0; r < nr; ++r) {
            float v = s[r];
            v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
            if (lane == 0) out[((int64_t) u * a.T + t0) * a.ne01 + row0 + r] = v;
        }
        return;
    }

    // 2..8 shared tokens: 16-lane contiguous bursts, bitshift dequant ONCE across all active tokens!
    for (int r = 0; r < nr; ++r) {
        const int row = row0 + r;
        device const char * rp = rp0 + (uint64_t) r * a.nb01;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
        for (int k0 = 0; k0 < a.ne00; k0 += 512) {
            const int blk64 = (k0 >> 6) + lane_blk;
            if ((blk64 << 6) >= a.ne00) continue;
            const int base  = (blk64 << 6) + (hb << 3);
            const uint64_t blk_off = IS_128 ? ((uint64_t)(blk64 >> 1) * sizeof(block_ink_q2l128))
                                            : ((uint64_t) blk64       * sizeof(block_ink_q2l64));
            const int qs_off = (IS_128 ? ((blk64 & 1) * 16) : 0) + (hb << 3);
            const half2 dm = *(device const half2 *)(rp + blk_off);
            device const uint32_t * qp = (device const uint32_t *)(rp + blk_off + 4 + qs_off);
            const uchar4 b0 = as_type<uchar4>(qp[0]), b1 = as_type<uchar4>(qp[1]);
            const half d0 = dm.x, mv = dm.y;
            const half4 w0a = half4(b0 & uchar4(3)) * d0 + mv,        w0b = half4(b1 & uchar4(3)) * d0 + mv;
            const half4 w1a = half4((b0 >> 2) & uchar4(3)) * d0 + mv, w1b = half4((b1 >> 2) & uchar4(3)) * d0 + mv;
            const half4 w2a = half4((b0 >> 4) & uchar4(3)) * d0 + mv, w2b = half4((b1 >> 4) & uchar4(3)) * d0 + mv;
            const half4 w3a = half4(b0 >> 6) * d0 + mv,               w3b = half4(b1 >> 6) * d0 + mv;
            #define Q2L_DN_MT3(TIDX, ACC) if (mask & (1u << (TIDX))) { \
                device const float * he = hh + ((int64_t) u * a.T + (TIDX)) * a.ne00 + base; \
                const half4 y0a = half4(*(device const float4 *)(he +  0)), y0b = half4(*(device const float4 *)(he +  4)); \
                const half4 y1a = half4(*(device const float4 *)(he + 16)), y1b = half4(*(device const float4 *)(he + 20)); \
                const half4 y2a = half4(*(device const float4 *)(he + 32)), y2b = half4(*(device const float4 *)(he + 36)); \
                const half4 y3a = half4(*(device const float4 *)(he + 48)), y3b = half4(*(device const float4 *)(he + 52)); \
                ACC += float(dot(y0a, w0a) + dot(y0b, w0b)) + float(dot(y1a, w1a) + dot(y1b, w1b)) \
                     + float(dot(y2a, w2a) + dot(y2b, w2b)) + float(dot(y3a, w3a) + dot(y3b, w3b)); \
            }
            Q2L_DN_MT3(0, s0); Q2L_DN_MT3(1, s1); Q2L_DN_MT3(2, s2); Q2L_DN_MT3(3, s3);
            Q2L_DN_MT3(4, s4); Q2L_DN_MT3(5, s5); Q2L_DN_MT3(6, s6); Q2L_DN_MT3(7, s7);
            #undef Q2L_DN_MT3
        }
        #define Q2L_DN_OUT3(TIDX, ACC) if (mask & (1u << (TIDX))) { \
            ACC += simd_shuffle_xor(ACC, 1); ACC += simd_shuffle_xor(ACC, 2); ACC += simd_shuffle_xor(ACC, 4); ACC += simd_shuffle_xor(ACC, 8); \
            if (lane == 0) out[((int64_t) u * a.T + (TIDX)) * a.ne01 + row] = ACC; \
        }
        Q2L_DN_OUT3(0, s0); Q2L_DN_OUT3(1, s1); Q2L_DN_OUT3(2, s2); Q2L_DN_OUT3(3, s3);
        Q2L_DN_OUT3(4, s4); Q2L_DN_OUT3(5, s5); Q2L_DN_OUT3(6, s6); Q2L_DN_OUT3(7, s7);
        #undef Q2L_DN_OUT3
    }
}

kernel void ink_moe_dn_batch_q2l64(
        constant ink_moe_dn_batch_args & a [[buffer(0)]],
        device const char *     bank    [[buffer(1)]],
        device const float *    hh      [[buffer(2)]],
        device const int32_t *  u_ex    [[buffer(3)]],
        device const uint32_t * u_mask  [[buffer(4)]],
        device const int32_t *  u_count [[buffer(5)]],
        device float *          out     [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_dn_batch_q2l_impl<false>(a, bank, hh, u_ex, u_mask, u_count, out, tgpig, tiisg, sgitg, nsg);
}

kernel void ink_moe_dn_batch_q2l128(
        constant ink_moe_dn_batch_args & a [[buffer(0)]],
        device const char *     bank    [[buffer(1)]],
        device const float *    hh      [[buffer(2)]],
        device const int32_t *  u_ex    [[buffer(3)]],
        device const uint32_t * u_mask  [[buffer(4)]],
        device const int32_t *  u_count [[buffer(5)]],
        device float *          out     [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    ink_moe_dn_batch_q2l_impl<true>(a, bank, hh, u_ex, u_mask, u_count, out, tgpig, tiisg, sgitg, nsg);
}

// ------------------------------------------------------------------ 2-Stage Activation-Weighted SVD LM-Head Shortlist (SHRT)
// Stage 0: z[T, R] = x[T, D] @ V_R^T   (V_R is [R, D] half, x is [T, D] float -> z is [T, R] float to prevent FP16 overflow!)
// Grid: ((R + 3) / 4, T, 1), TG: (32, 4, 1)
struct ink_lm_svd_proj_args { int32_t D; int32_t R; int32_t T; };

kernel void ink_lm_svd_proj(
        constant ink_lm_svd_proj_args & a [[buffer(0)]],
        device const half *  V_R [[buffer(1)]],
        device const float * x   [[buffer(2)]],
        device float *       z   [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const int r = (int) tgpig.x * (int) nsg + (int) sgitg;
    const int t = (int) tgpig.y;
    if (r >= a.R || t >= a.T) return;
    device const half4 *  vr = (device const half4 *)(V_R + (uint64_t) r * a.D);
    device const float4 * xv = (device const float4 *)(x + (uint64_t) t * a.D);
    const int n4 = a.D >> 2;
    float sum = 0.0f;
    for (int j = (int) tiisg; j < n4; j += 32) {
        sum += dot(float4(vr[j]), xv[j]);
    }
    sum = simd_sum(sum);
    if (tiisg == 0) z[t * a.R + r] = sum;
}

// Stage 1 (T == 1): Strided 512B-coalesced U_R (int8 [V_pad, R]) @ z (float [R]) + softcap write + per-thread top-2 candidates.
// Uses float4 accumulation to guarantee zero FP16 overflow on high-norm activations / WSVD projections.
// Grid: (256, 1, 1), TG: (32, 4, 1) -> 1024 simdgroups x 8 rows/iter -> stride 8192 rows -> 16384 distinct candidates.
struct ink_lm_svd_s1_args { int32_t R; int32_t V; int32_t V_pad; int32_t T; float softcap; float tail_damp; };

kernel void ink_lm_svd_stage1_q8_t1(
        constant ink_lm_svd_s1_args & a [[buffer(0)]],
        device const char *  U_R     [[buffer(1)]],
        device const half *  U_sc    [[buffer(2)]],
        device const float * z       [[buffer(3)]],
        device float *       logits  [[buffer(4)]],
        device float *       cand_sc [[buffer(5)]],
        device int32_t *     cand_id [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int lane      = (int)(tiisg & 3);
    const int row_in_sg = (int)(tiisg >> 2);                // 0..7
    const int sg_slot   = (int) sgitg * 256 + (int) tgpig.x; // 0..1023
    const int n_chunks  = a.R >> 4;                         // R / 16 (4 for R=64, 6 for R=96, 8 for R=128)
    const int stride    = 1024 * 8;                         // 8192 rows per iteration

    float4 zc0_0 = float4(0), zc0_1 = float4(0), zc0_2 = float4(0), zc0_3 = float4(0);
    float4 zc1_0 = float4(0), zc1_1 = float4(0), zc1_2 = float4(0), zc1_3 = float4(0);
    if (lane < n_chunks) {
        device const float4 * zp = (device const float4 *)(z + lane * 16);
        zc0_0 = zp[0]; zc0_1 = zp[1]; zc0_2 = zp[2]; zc0_3 = zp[3];
    }
    if (lane + 4 < n_chunks) {
        device const float4 * zp = (device const float4 *)(z + (lane + 4) * 16);
        zc1_0 = zp[0]; zc1_1 = zp[1]; zc1_2 = zp[2]; zc1_3 = zp[3];
    }

    float best0 = -1e30f, best1 = -1e30f;
    int   id0   = -1,     id1   = -1;

    for (int row = sg_slot * 8 + row_in_sg; row < a.V; row += stride) {
        device const uint4 * rp = (device const uint4 *)(U_R + (uint64_t) row * (uint64_t) a.R);
        float acc = 0.0f;
        if (lane < n_chunks) {
            const uint4 w = rp[lane];
            acc += (dot(float4(as_type<char4>(w.x)), zc0_0) + dot(float4(as_type<char4>(w.y)), zc0_1))
                 + (dot(float4(as_type<char4>(w.z)), zc0_2) + dot(float4(as_type<char4>(w.w)), zc0_3));
        }
        if (lane + 4 < n_chunks) {
            const uint4 w = rp[lane + 4];
            acc += (dot(float4(as_type<char4>(w.x)), zc1_0) + dot(float4(as_type<char4>(w.y)), zc1_1))
                 + (dot(float4(as_type<char4>(w.z)), zc1_2) + dot(float4(as_type<char4>(w.w)), zc1_3));
        }
        for (int c = lane + 8; c < n_chunks; c += 4) {
            const uint4 w = rp[c];
            device const float4 * zp = (device const float4 *)(z + c * 16);
            acc += (dot(float4(as_type<char4>(w.x)), zp[0]) + dot(float4(as_type<char4>(w.y)), zp[1]))
                 + (dot(float4(as_type<char4>(w.z)), zp[2]) + dot(float4(as_type<char4>(w.w)), zp[3]));
        }
        float s = acc;
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 2);
        if (lane == 0) {
            const float raw = s * float(U_sc[row]);
            const float tr  = raw - a.tail_damp;
            logits[row] = a.softcap > 0.0f ? a.softcap * tanh(tr / a.softcap) : tr;
            if (raw > best0) {
                best1 = best0; id1 = id0;
                best0 = raw;   id0 = row;
            } else if (raw > best1) {
                best1 = raw;   id1 = row;
            }
        }
    }
    if (lane == 0) {
        const int out_idx = (sg_slot * 8 + row_in_sg) * 2;
        cand_sc[out_idx + 0] = best0; cand_id[out_idx + 0] = id0;
        cand_sc[out_idx + 1] = best1; cand_id[out_idx + 1] = id1;
    }
}

// Stage 1 (T = 2..8): Reads U_R ONCE per group of up to 4 tokens (grid.y = (T + 3) / 4).
kernel void ink_lm_svd_stage1_q8_batch(
        constant ink_lm_svd_s1_args & a [[buffer(0)]],
        device const char *  U_R     [[buffer(1)]],
        device const half *  U_sc    [[buffer(2)]],
        device const float * z       [[buffer(3)]],
        device float *       logits  [[buffer(4)]],
        device float *       cand_sc [[buffer(5)]],
        device int32_t *     cand_id [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const int t0 = (int) tgpig.y * 4;
    const int nt = min(4, a.T - t0);
    if (nt <= 0) return;

    threadgroup float4 sh_z4[4][32];
    threadgroup float * sh_z = (threadgroup float *) sh_z4;
    const int R_clamped = min(a.R, 128);
    for (int i = (int) tid; i < nt * R_clamped; i += 128) {
        const int lt = i / R_clamped;
        const int r  = i % R_clamped;
        sh_z[lt * 128 + r] = z[(t0 + lt) * a.R + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int lane      = (int)(tiisg & 3);
    const int row_in_sg = (int)(tiisg >> 2);
    const int sg_slot   = (int) sgitg * 256 + (int) tgpig.x;
    const int n_chunks  = a.R >> 4;
    const int stride    = 1024 * 8;

    float best0[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float best1[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int   id0[4]   = {-1, -1, -1, -1};
    int   id1[4]   = {-1, -1, -1, -1};

    for (int row = sg_slot * 8 + row_in_sg; row < a.V; row += stride) {
        device const uint4 * rp = (device const uint4 *)(U_R + (uint64_t) row * (uint64_t) a.R);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = lane; c < n_chunks; c += 4) {
            const uint4 w = rp[c];
            const float4 w0 = float4(as_type<char4>(w.x));
            const float4 w1 = float4(as_type<char4>(w.y));
            const float4 w2 = float4(as_type<char4>(w.z));
            const float4 w3 = float4(as_type<char4>(w.w));
            for (int lt = 0; lt < nt; ++lt) {
                const int off = c * 16;
                float4 z0, z1, z2, z3;
                if (off + 16 <= 128) {
                    const int c4 = c * 4;
                    z0 = sh_z4[lt][c4 + 0]; z1 = sh_z4[lt][c4 + 1];
                    z2 = sh_z4[lt][c4 + 2]; z3 = sh_z4[lt][c4 + 3];
                } else {
                    device const float4 * zp = (device const float4 *)(z + (t0 + lt) * a.R + off);
                    z0 = zp[0]; z1 = zp[1]; z2 = zp[2]; z3 = zp[3];
                }
                acc[lt] += (dot(w0, z0) + dot(w1, z1)) + (dot(w2, z2) + dot(w3, z3));
            }
        }
        const float sc = float(U_sc[row]);
        for (int lt = 0; lt < nt; ++lt) {
            float s = acc[lt];
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            if (lane == 0) {
                const float raw = s * sc;
                const float tr  = raw - a.tail_damp;
                logits[(uint64_t)(t0 + lt) * a.V_pad + row] = a.softcap > 0.0f ? a.softcap * tanh(tr / a.softcap) : tr;
                if (raw > best0[lt]) {
                    best1[lt] = best0[lt]; id1[lt] = id0[lt];
                    best0[lt] = raw;       id0[lt] = row;
                } else if (raw > best1[lt]) {
                    best1[lt] = raw;       id1[lt] = row;
                }
            }
        }
    }
    if (lane == 0) {
        const int local_idx = (sg_slot * 8 + row_in_sg) * 2;
        for (int lt = 0; lt < nt; ++lt) {
            const int base = (t0 + lt) * 16384 + local_idx;
            cand_sc[base + 0] = best0[lt]; cand_id[base + 0] = id0[lt];
            cand_sc[base + 1] = best1[lt]; cand_id[base + 1] = id1[lt];
        }
    }
}

// Stage 1.5: 1024-bin histogram exact global top-K compaction (16384 candidates -> K distinct vocab IDs per token t).
// Grid: (1, T, 1), TG: (256, 1, 1)
struct ink_lm_sel_args { int32_t n_cand; int32_t K; int32_t T; };

kernel void ink_lm_shortlist_select(
        constant ink_lm_sel_args & a [[buffer(0)]],
        device const float *   cand_sc [[buffer(1)]],
        device const int32_t * cand_id [[buffer(2)]],
        device int32_t *       out_ids [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const int t = (int) tgpig.y;
    if (t >= a.T) return;
    device const float *   sc_in = cand_sc + (uint64_t) t * a.n_cand;
    device const int32_t * id_in = cand_id + (uint64_t) t * a.n_cand;
    device int32_t *       dst   = out_ids + (uint64_t) t * a.K;

    threadgroup float       sh_min[256];
    threadgroup float       sh_max[256];
    threadgroup atomic_uint hist[1024];
    threadgroup atomic_uint bin_pos[1024];
    threadgroup int         sh_bcut;

    float mn = 1e30f, mx = -1e30f;
    for (int i = (int) tid; i < a.n_cand; i += 256) {
        if (id_in[i] >= 0) {
            const float v = sc_in[i];
            mn = min(mn, v);
            mx = max(mx, v);
        }
    }
    sh_min[tid] = mn; sh_max[tid] = mx;
    for (int b = (int) tid; b < 1024; b += 256) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sh_min[tid] = min(sh_min[tid], sh_min[tid + s]);
            sh_max[tid] = max(sh_max[tid], sh_max[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float g_min = sh_min[0];
    const float g_max = sh_max[0];
    const float span  = g_max - g_min;
    const float scale = span > 1e-6f ? (1023.0f / span) : 0.0f;

    for (int i = (int) tid; i < a.n_cand; i += 256) {
        if (id_in[i] >= 0) {
            const int b = clamp((int)((sc_in[i] - g_min) * scale), 0, 1023);
            atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint cum = 0;
        int bcut = 0;
        for (int b = 1023; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            atomic_store_explicit(&bin_pos[b], cum, memory_order_relaxed);
            cum += c;
            if ((int) cum >= a.K) { bcut = b; break; }
        }
        sh_bcut = bcut;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int bcut = sh_bcut;
    for (int i = (int) tid; i < a.n_cand; i += 256) {
        const int id = id_in[i];
        if (id < 0) continue;
        const int b = clamp((int)((sc_in[i] - g_min) * scale), 0, 1023);
        if (b >= bcut) {
            const uint pos = atomic_fetch_add_explicit(&bin_pos[b], 1u, memory_order_relaxed);
            if ((int) pos < a.K) dst[pos] = id;
        }
    }
}

// Stage 2: Exact Q3_K mat-vec + inline softcap on ONLY the K shortlist vocab IDs per token t.
// Grid: ((K + NR*NSG - 1) / (NR*NSG), T, 1), TG: (32, 2, 1), NR=2 (high GPU occupancy for K=512..4096).
struct ink_mv_q3k_idx_args { int32_t ne00; int32_t ne01; int32_t K; int32_t T; int32_t dst_stride; uint64_t nb01; float softcap; };

kernel void ink_mv_q3_K_indexed(
        constant ink_mv_q3k_idx_args & a [[buffer(0)]],
        device const char *    src0      [[buffer(1)]],
        device const float *   src1      [[buffer(2)]],
        device const int32_t * short_ids [[buffer(3)]],
        device float *         dst       [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    constexpr int NR = 2;
    const int t = (int) tgpig.y;
    const int base_idx = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (t >= a.T || base_idx >= a.K) return;

    int row_id[NR];
    for (int r = 0; r < NR; ++r) {
        const int idx = base_idx + r;
        const int rid = idx < a.K ? short_ids[t * a.K + idx] : -1;
        row_id[r] = (rid >= 0 && rid < a.ne01) ? rid : -1;
    }
    if (row_id[0] < 0 && row_id[1] < 0) return;

    const int nb16 = a.ne00 / 16;
    float sumf[NR] = {0.0f, 0.0f};
    device const float * x_row = src1 + (uint64_t) t * a.ne00;

    for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
        device const float4 * y4 = (device const float4 *)(x_row + ib16 * 16);
        const half4 y0 = half4(y4[0]), y1 = half4(y4[1]), y2 = half4(y4[2]), y3 = half4(y4[3]);

        const int ibl = ib16 >> 4;
        const int is  = ib16 & 15;
        const int ip  = is >> 3;
        const int il  = (is >> 1) & 3;
        const int ir  = is & 1;
        const uint8_t q_sh = (uint8_t)(2 * il);
        const uint8_t hm_m = (uint8_t)(1u << (is >> 1));
        const int q_off = 32 * ip + 16 * ir;
        const int h_off = 16 * ir;
        const int sc_hi_idx = 8 + (is & 3);
        const uint8_t sc_hi_sh = (uint8_t)(2 * (is >> 2));

        for (int r = 0; r < NR; ++r) {
            if (row_id[r] < 0) continue;
            device const block_q3_K * xb = (device const block_q3_K *)(src0 + (uint64_t) row_id[r] * a.nb01 + (uint64_t) ibl * sizeof(block_q3_K));
            const uint8_t lo_s = is < 8 ? (xb->scales[is] & 0x0Fu) : (xb->scales[is - 8] >> 4);
            const uint8_t hi_s = ((xb->scales[sc_hi_idx] >> sc_hi_sh) & 3u) << 4;
            const float sc = float(xb->d) * float((int)(lo_s | hi_s) - 32);

            device const uint16_t * qp = (device const uint16_t *)(xb->qs + q_off);
            device const uint16_t * hp = (device const uint16_t *)(xb->hmask + h_off);

            const uchar4 q0 = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
            const uchar4 h0 = as_type<uchar4>((uint32_t) hp[0] | ((uint32_t) hp[1] << 16));
            const half4 w0 = half4(char4((q0 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h0 & uchar4(hm_m)) != uchar4(0)));

            const uchar4 q1 = as_type<uchar4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
            const uchar4 h1 = as_type<uchar4>((uint32_t) hp[2] | ((uint32_t) hp[3] << 16));
            const half4 w1 = half4(char4((q1 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h1 & uchar4(hm_m)) != uchar4(0)));

            const uchar4 q2 = as_type<uchar4>((uint32_t) qp[4] | ((uint32_t) qp[5] << 16));
            const uchar4 h2 = as_type<uchar4>((uint32_t) hp[4] | ((uint32_t) hp[5] << 16));
            const half4 w2 = half4(char4((q2 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h2 & uchar4(hm_m)) != uchar4(0)));

            const uchar4 q3 = as_type<uchar4>((uint32_t) qp[6] | ((uint32_t) qp[7] << 16));
            const uchar4 h3 = as_type<uchar4>((uint32_t) hp[6] | ((uint32_t) hp[7] << 16));
            const half4 w3 = half4(char4((q3 >> uchar4(q_sh)) & uchar4(3)) + select(char4(-4), char4(0), (h3 & uchar4(hm_m)) != uchar4(0)));

            const half acc = (dot(y0, w0) + dot(y1, w1)) + (dot(y2, w2) + dot(y3, w3));
            sumf[r] += sc * float(acc);
        }
    }
    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (tiisg == 0 && row_id[r] >= 0) {
            dst[(uint64_t) t * a.dst_stride + row_id[r]] = a.softcap > 0.0f ? a.softcap * tanh(tot / a.softcap) : tot;
        }
    }
}

// ------------------------------------------------------------------ DSpark (DFlash 3-block parallel drafter) kernels
// 1. Weighted mix of 4 tapped target hidden states + RMSNorm:
//    out[t, d] = rmsnorm(sum_{m=0}^3 mix[m] * feats[(t*4 + m)*D + d], eps) * norm_w[d]
// Grid: (T, 1, 1), TG: (256, 1, 1)
struct ink_ds_mix_args { int32_t D; int32_t n_taps; int32_t T; int32_t tap_stride; float eps; };

kernel void ink_dspark_ctx_mix(
        constant ink_ds_mix_args & a [[buffer(0)]],
        device const float * feats   [[buffer(1)]],
        device const float * mix_w   [[buffer(2)]],
        device const float * norm_w  [[buffer(3)]],
        device float *       out     [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const int t = (int) tgpig.x;
    if (t >= a.T) return;
    const uint64_t t_stride = (uint64_t) a.tap_stride * a.D;
    device float * dst = out + (uint64_t) t * a.D;

    float m0 = mix_w[0], m1 = a.n_taps > 1 ? mix_w[1] : 0.0f;
    float m2 = a.n_taps > 2 ? mix_w[2] : 0.0f, m3 = a.n_taps > 3 ? mix_w[3] : 0.0f;

    float ss = 0.0f;
    for (int j = (int) tid; j < a.D; j += 256) {
        const uint64_t off = (uint64_t) t * a.D + j;
        float v = m0 * feats[off];
        if (a.n_taps > 1) v += m1 * feats[t_stride + off];
        if (a.n_taps > 2) v += m2 * feats[2 * t_stride + off];
        if (a.n_taps > 3) v += m3 * feats[3 * t_stride + off];
        dst[j] = v;
        ss += v * v;
    }
    threadgroup float sh[256];
    sh[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(sh[0] / float(a.D) + a.eps);
    for (int j = (int) tid; j < a.D; j += 256) {
        dst[j] = dst[j] * inv * norm_w[j];
    }
}

// 2. In-place RoPE on [T, n_heads, head_dim] (head_dim = 128, rope_neox = 1 for split-half or 0 for interleaved)
// Grid: (n_heads, T, 1), TG: (64, 1, 1)
struct ink_ds_rope_args { int32_t n_heads; int32_t head_dim; int32_t pos0; int32_t T; float freq_base; int32_t neox; };

kernel void ink_dspark_rope(
        constant ink_ds_rope_args & a [[buffer(0)]],
        device float * x [[buffer(1)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const int h = (int) tgpig.x;
    const int t = (int) tgpig.y;
    const int half_d = a.head_dim >> 1;
    if (h >= a.n_heads || t >= a.T || (int) tid >= half_d) return;

    const float pos = float(a.pos0 + t);
    const float theta = pos * pow(a.freq_base, -2.0f * float(tid) / float(a.head_dim));
    const float c = cos(theta), s = sin(theta);
    device float * vec = x + ((uint64_t) t * a.n_heads + h) * a.head_dim;
    const int i0 = a.neox ? (int) tid : (int) tid * 2;
    const int i1 = a.neox ? (int) tid + half_d : (int) tid * 2 + 1;
    const float x0 = vec[i0], x1 = vec[i1];
    vec[i0] = x0 * c - x1 * s;
    vec[i1] = x0 * s + x1 * c;
}

// 3. Non-causal block attention over injected KV cache [k_start .. pos_anchor-1] (FP16) + block K,V [0 .. B-1] (FP32)
// Grid: (n_heads, B, 1), TG: (32, 4, 1), head_dim == 128 (4 elements per simdgroup lane).
struct ink_ds_attn_args { int32_t n_heads; int32_t n_kv_heads; int32_t head_dim; int32_t k_start; int32_t pos_anchor; int32_t B; float scale; };

kernel void ink_dspark_attn(
        constant ink_ds_attn_args & a [[buffer(0)]],
        device const float * Q      [[buffer(1)]], // [B, n_heads, 128]
        device const half *  kc     [[buffer(2)]], // [n_ctx, n_kv_heads * 128]
        device const half *  vc     [[buffer(3)]], // [n_ctx, n_kv_heads * 128]
        device const float * K_blk  [[buffer(4)]], // [B, n_kv_heads, 128]
        device const float * V_blk  [[buffer(5)]], // [B, n_kv_heads, 128]
        device float *       out    [[buffer(6)]], // [B, n_heads, 128]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int h  = (int) tgpig.x;
    const int b  = (int) tgpig.y;
    if (h >= a.n_heads || b >= a.B) return;
    const int kv_h = h / (a.n_heads / a.n_kv_heads);
    const int kv_w = a.n_kv_heads * a.head_dim;

    device const float4 * q_ptr = (device const float4 *)(Q + ((uint64_t) b * a.n_heads + h) * a.head_dim);
    const float4 q4 = q_ptr[tiisg] * a.scale;

    const int n_ctx_keys = max(0, a.pos_anchor - a.k_start);
    const int n_total = n_ctx_keys + a.B;

    float m = -1e30f;
    float l = 0.0f;
    float4 o4 = float4(0.0f);

    for (int ki = (int) sgitg; ki < n_total; ki += 4) {
        float4 k4, v4;
        if (ki < n_ctx_keys) {
            const int pos = a.k_start + ki;
            const uint64_t off = (uint64_t) pos * kv_w + kv_h * a.head_dim;
            k4 = float4(((device const half4 *)(kc + off))[tiisg]);
            v4 = float4(((device const half4 *)(vc + off))[tiisg]);
        } else {
            const int bk = ki - n_ctx_keys;
            const uint64_t off = (uint64_t) bk * kv_w + kv_h * a.head_dim;
            k4 = ((device const float4 *)(K_blk + off))[tiisg];
            v4 = ((device const float4 *)(V_blk + off))[tiisg];
        }
        const float score = simd_sum(dot(q4, k4));
        const float m_new = max(m, score);
        const float alpha = exp(m - m_new);
        const float p     = exp(score - m_new);
        o4 = o4 * alpha + v4 * p;
        l  = l * alpha + p;
        m  = m_new;
    }

    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o[4][32];
    if (tiisg == 0) { sh_m[sgitg] = m; sh_l[sgitg] = l; }
    sh_o[sgitg][tiisg] = o4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float gm = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float gl = 0.0f;
        float4 go = float4(0.0f);
        for (int s = 0; s < 4; ++s) {
            if (sh_l[s] > 0.0f) {
                const float w = exp(sh_m[s] - gm);
                gl += sh_l[s] * w;
                go += sh_o[s][tiisg] * w;
            }
        }
        const float inv_l = gl > 0.0f ? (1.0f / gl) : 0.0f;
        ((device float4 *)(out + ((uint64_t) b * a.n_heads + h) * a.head_dim))[tiisg] = go * inv_l;
    }
}

// 4. Fused SiLU(gate) * up for DSpark SwiGLU FFN
kernel void ink_silu_mul(
        constant ink_ew_args & a [[buffer(0)]],
        device const float * gate [[buffer(1)]],
        device const float * up   [[buffer(2)]],
        device float *       out  [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if ((int) i >= a.n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + exp(-g))) * up[i];
}


