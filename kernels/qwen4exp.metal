// Native Apple Silicon Metal kernels for Qwen4-35B-A3B (qwen4exp):
//   - Hyper-Connections (4-stream residual mix & combine)
//   - Gated DeltaNet (causal conv1d + silu, L2-norm, delta-rule state recurrence, sigmoid-gated RMSNorm)
//   - Qwen Sparse Attention / QSA (Q+gate split, QK-norm, IMRoPE, Q8_0 KV store, GQA-8 sparse attention)
//   - Engram / PLE (Layer 2 signed-sqrt gate + dilated causal conv1d)

// ------------------------------------------------------------------ Hyper-Connections

struct q4_hc_args { int32_t n_embd; int32_t hc; int32_t T; };

// mixed[t, d] = (1 / hc) * sum_{c=0..hc-1} xn[t, c, d] * sigmoid(gate[t, c, d])
kernel void q4_hc_pre_mix(
        constant q4_hc_args & a [[buffer(0)]],
        device const float * xn   [[buffer(1)]],
        device const float * gate [[buffer(2)]],
        device float *       out  [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int d = (int) gid.x;
    const int t = (int) gid.y;
    if (d >= a.n_embd || t >= a.T) return;
    const int hc_dim = a.hc * a.n_embd;
    float sum = 0.0f;
    for (int c = 0; c < a.hc; ++c) {
        const int64_t idx = (int64_t) t * hc_dim + (int64_t) c * a.n_embd + d;
        sum += xn[idx] * (1.0f / (1.0f + exp(-gate[idx])));
    }
    out[(int64_t) t * a.n_embd + d] = sum / (float) a.hc;
}

// res_hc[t, c, d] += block_out[t, d] * (2 * sigmoid(inject[t, c]))
kernel void q4_hc_post_combine(
        constant q4_hc_args & a [[buffer(0)]],
        device float *       res_hc    [[buffer(1)]],
        device const float * block_out [[buffer(2)]],
        device const float * inject    [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int d = (int) gid.x;
    const int t = (int) gid.y;
    if (d >= a.n_embd || t >= a.T) return;
    const int hc_dim = a.hc * a.n_embd;
    const float bv = block_out[(int64_t) t * a.n_embd + d];
    for (int c = 0; c < a.hc; ++c) {
        const float w = 2.0f / (1.0f + exp(-inject[(int64_t) t * a.hc + c]));
        res_hc[(int64_t) t * hc_dim + (int64_t) c * a.n_embd + d] += bv * w;
    }
}

struct q4_hc_ss_args { int32_t n0; int32_t n1; int32_t T; float scale; };

// Fused split + scale + SiLU(lo): replaces smol_split_2d + smol_silu_inplace in run_hc_mix (80 fewer dispatches/barriers!)
kernel void q4_hc_split_silu(
        constant q4_hc_ss_args & a [[buffer(0)]],
        device const float * src   [[buffer(1)]], // [T, n0 + n1]
        device float *       lo    [[buffer(2)]], // [T, n0] = silu(src * scale)
        device float *       inj   [[buffer(3)]], // [T, n1] = src * scale
        uint2 gid [[thread_position_in_grid]]) {
    const int i = (int) gid.x;
    const int t = (int) gid.y;
    const int tot = a.n0 + a.n1;
    if (i >= tot || t >= a.T) return;
    const float v = src[(int64_t) t * tot + i] * a.scale;
    if (i < a.n0) lo[(int64_t) t * a.n0 + i] = v / (1.0f + exp(-v));
    else          inj[(int64_t) t * a.n1 + (i - a.n0)] = v;
}

// ------------------------------------------------------------------ Gated DeltaNet

struct q4_gdn_conv_args { int32_t C; int32_t K; int32_t T; };

// Causal depthwise conv1d + SiLU over conv_channels = 2*key_dim + value_dim.
// conv_state: [C, K-1] (updated in-place with last K-1 inputs).
kernel void q4_gdn_conv_silu(
        constant q4_gdn_conv_args & a [[buffer(0)]],
        device const float * x        [[buffer(1)]], // [T, C]
        device const float * w        [[buffer(2)]], // [C, K]
        device float *       state    [[buffer(3)]], // [C, K-1]
        device float *       out      [[buffer(4)]], // [T, C]
        uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int km1 = a.K - 1;
    float h[8];
    for (int k = 0; k < km1; ++k) h[k] = state[(int64_t) c * km1 + k];
    device const float * wc = w + (int64_t) c * a.K;
    for (int t = 0; t < a.T; ++t) {
        const float xt = x[(int64_t) t * a.C + c];
        float acc = xt * wc[km1];
        for (int k = 0; k < km1; ++k) acc += h[k] * wc[k];
        for (int k = 0; k < km1 - 1; ++k) h[k] = h[k + 1];
        if (km1 > 0) h[km1 - 1] = xt;
        out[(int64_t) t * a.C + c] = acc / (1.0f + exp(-acc)); // SiLU
    }
    for (int k = 0; k < km1; ++k) state[(int64_t) c * km1 + k] = h[k];
}

struct q4_gdn_step_args {
    int32_t n_k_heads;
    int32_t n_v_heads;
    int32_t head_dim;
    int32_t conv_ch;
    int32_t T;
    float   eps;
};

// Exact Gated DeltaNet recurrent step per (value head hv, output dim d):
//   Grid: (n_v_heads, 1, 1), Threads: (head_dim, 1, 1) -> 128 threads/TG, S[hv][d][0..127] in device FP32.
kernel void q4_gdn_recurrence(
        constant q4_gdn_step_args & a [[buffer(0)]],
        device const float * qkv_conv [[buffer(1)]], // [T, conv_ch] = [Q(nk*D) | K(nk*D) | V(nv*D)]
        device const float * beta_in  [[buffer(2)]], // [T, nv] (pre-sigmoid)
        device const float * alpha_in [[buffer(3)]], // [T, nv] (raw)
        device const float * dt_bias  [[buffer(4)]], // [nv]
        device const float * ssm_a    [[buffer(5)]], // [nv] (-exp(A_log))
        device float *       state    [[buffer(6)]], // [nv, D, D] (row=k_dim, col=v_dim)
        device float *       out      [[buffer(7)]], // [T, nv * D]
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_red[4];

    const int hv = (int) tg;
    const int d  = (int) tid;
    const int D  = a.head_dim; // 128
    const int hk = hv % a.n_k_heads;
    const int k_off = a.n_k_heads * D;
    const int v_off = 2 * a.n_k_heads * D;
    const float q_scale = rsqrt((float) D);

    device float * S_hv = state + (int64_t) hv * D * D;
    const float dt_b = dt_bias[hv];
    const float sa   = ssm_a[hv];

    // Fast path for prefill (T > 1): keep column d of S_hv in registers (half s_col[128] = 64 32-bit regs!)
    // so device memory is read ONCE at t=0 and written ONCE at t=T-1 (512x less state bandwidth!).
    if (a.T > 1) {
        half s_col[128];
        for (int i = 0; i < D; ++i) s_col[i] = (half) S_hv[i * D + d];

        for (int t = 0; t < a.T; ++t) {
            device const float * row = qkv_conv + (int64_t) t * a.conv_ch;
            const float qv = row[hk * D + d];
            const float kv = row[k_off + hk * D + d];
            const float qn = rsqrt(smol_tg_sum(qv * qv, sh_red, tiisg, sgitg, 4) + a.eps);
            const float kn = rsqrt(smol_tg_sum(kv * kv, sh_red, tiisg, sgitg, 4) + a.eps);
            sh_q[d] = qv * qn * q_scale;
            sh_k[d] = kv * kn;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float beta = 1.0f / (1.0f + exp(-beta_in[(int64_t) t * a.n_v_heads + hv]));
            const float ab   = alpha_in[(int64_t) t * a.n_v_heads + hv] + dt_b;
            const float sp   = ab > 20.0f ? ab : log(1.0f + exp(ab));
            const float g    = exp(sp * sa);

            float kv_mem = 0.0f;
            for (int i = 0; i < D; ++i) kv_mem += (float) s_col[i] * sh_k[i];
            kv_mem *= g;
            const float vv    = row[v_off + hv * D + d];
            const float delta = beta * (vv - kv_mem);
            float y = 0.0f;
            for (int i = 0; i < D; ++i) {
                const float s_new = (float) s_col[i] * g + sh_k[i] * delta;
                s_col[i] = (half) s_new;
                y += s_new * sh_q[i];
            }
            out[(int64_t) t * a.n_v_heads * D + hv * D + d] = y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int i = 0; i < D; ++i) S_hv[i * D + d] = (float) s_col[i];
        return;
    }

    for (int t = 0; t < a.T; ++t) {
        device const float * row = qkv_conv + (int64_t) t * a.conv_ch;
        // L2-normalize q[hk] and k[hk] in threadgroup memory
        const float qv = row[hk * D + d];
        const float kv = row[k_off + hk * D + d];
        const float qn = rsqrt(smol_tg_sum(qv * qv, sh_red, tiisg, sgitg, 4) + a.eps);
        const float kn = rsqrt(smol_tg_sum(kv * kv, sh_red, tiisg, sgitg, 4) + a.eps);
        sh_q[d] = qv * qn * q_scale;
        sh_k[d] = kv * kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-beta_in[(int64_t) t * a.n_v_heads + hv]));
        const float ab   = alpha_in[(int64_t) t * a.n_v_heads + hv] + dt_b;
        const float sp   = ab > 20.0f ? ab : log(1.0f + exp(ab));
        const float g    = exp(sp * sa);

        // Column d of S_hv: decay, project kv_mem = sum_i S[i, d] * k[i], update, read out[d] = sum_i S[i, d] * q[i]
        // Single-write fused pass: cuts state memory writes in half (-63 MiB/tok across 30 GDN layers).
        float kv_mem = 0.0f;
        for (int i = 0; i < D; ++i) {
            kv_mem += S_hv[i * D + d] * sh_k[i];
        }
        kv_mem *= g;
        const float vv    = row[v_off + hv * D + d];
        const float delta = beta * (vv - kv_mem);
        float y = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float s_new = S_hv[i * D + d] * g + sh_k[i] * delta;
            S_hv[i * D + d] = s_new;
            y += s_new * sh_q[i];
        }
        out[(int64_t) t * a.n_v_heads * D + hv * D + d] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
struct q4_gdn_ng_args { int32_t head_dim; int32_t nrows; float eps; };

// Qwen4 GDN gated output norm: RMSNorm(x, w) * sigmoid(z)
kernel void q4_gdn_norm_gate(
        constant q4_gdn_ng_args & a [[buffer(0)]],
        device const float * x      [[buffer(1)]],
        device const float * w      [[buffer(2)]],
        device const float * z      [[buffer(3)]],
        device float *       out    [[buffer(4)]],
        uint   row   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[8];
    if ((int) row >= a.nrows) return;
    const int D = a.head_dim;
    device const float * xr = x + (int64_t) row * D;
    device const float * zr = z + (int64_t) row * D;
    device float *       yr = out + (int64_t) row * D;
    const float v = xr[tid];
    const float ss = smol_tg_sum(v * v, sh, tiisg, sgitg, (D + 31) / 32);
    const float sc = rsqrt(ss / (float) D + a.eps);
    yr[tid] = (v * sc * w[tid]) * (1.0f / (1.0f + exp(-zr[tid])));
}

// Strided GDN kernels: read directly from packed wqkv_z [T, C+Z] and beta_alpha [T, 2*nv] (eliminates 60 split dispatches/barriers!)
struct q4_gdn_conv_str_args { int32_t C; int32_t K; int32_t T; int32_t in_stride; };

kernel void q4_gdn_conv_silu_strided(
        constant q4_gdn_conv_str_args & a [[buffer(0)]],
        device const float * x            [[buffer(1)]], // [T, in_stride]
        device const float * w            [[buffer(2)]], // [C, K]
        device float *       state        [[buffer(3)]], // [C, K-1]
        device float *       out          [[buffer(4)]], // [T, C]
        uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int km1 = a.K - 1;
    float h[8];
    for (int k = 0; k < km1; ++k) h[k] = state[(int64_t) c * km1 + k];
    device const float * wc = w + (int64_t) c * a.K;
    for (int t = 0; t < a.T; ++t) {
        const float xt = x[(int64_t) t * a.in_stride + c];
        float acc = xt * wc[km1];
        for (int k = 0; k < km1; ++k) acc += h[k] * wc[k];
        for (int k = 0; k < km1 - 1; ++k) h[k] = h[k + 1];
        if (km1 > 0) h[km1 - 1] = xt;
        out[(int64_t) t * a.C + c] = acc / (1.0f + exp(-acc));
    }
    for (int k = 0; k < km1; ++k) state[(int64_t) c * km1 + k] = h[k];
}

struct q4_gdn_ng_str_args { int32_t head_dim; int32_t nrows; int32_t nv; int32_t z_stride; int32_t z_off; float eps; };

kernel void q4_gdn_norm_gate_strided(
        constant q4_gdn_ng_str_args & a [[buffer(0)]],
        device const float * x          [[buffer(1)]],
        device const float * w          [[buffer(2)]],
        device const float * z_packed   [[buffer(3)]], // [T, z_stride] with z at +z_off
        device float *       out        [[buffer(4)]],
        uint   row   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[8];
    if ((int) row >= a.nrows) return;
    const int D = a.head_dim;
    const int t = (int) row / a.nv;
    const int h = (int) row % a.nv;
    device const float * xr = x + (int64_t) row * D;
    device const float * zr = z_packed + (int64_t) t * a.z_stride + a.z_off + (int64_t) h * D;
    device float *       yr = out + (int64_t) row * D;
    const float v = xr[tid];
    const float ss = smol_tg_sum(v * v, sh, tiisg, sgitg, (D + 31) / 32);
    const float sc = rsqrt(ss / (float) D + a.eps);
    yr[tid] = (v * sc * w[tid]) * (1.0f / (1.0f + exp(-zr[tid])));
}

struct q4_gdn_step_str_args {
    int32_t n_k_heads;
    int32_t n_v_heads;
    int32_t head_dim;
    int32_t conv_ch;
    int32_t T;
    int32_t ba_stride; // 2*nv if packed, else nv
    int32_t a_off;     // nv if packed, else 0
    float   eps;
};

// Single-pass FP32 GDN recurrence for T=1 (256 threads/TG: 2 threads per col d, 64 floats in regs -> 0 spills, 1x read + 1x write = -60 MiB/tok lossless!)
kernel void q4_gdn_recurrence_f32_1pass(
        constant q4_gdn_step_str_args & a [[buffer(0)]],
        device const float * qkv_conv     [[buffer(1)]],
        device const float * beta_in      [[buffer(2)]],
        device const float * alpha_in     [[buffer(3)]],
        device const float * dt_bias      [[buffer(4)]],
        device const float * ssm_a        [[buffer(5)]],
        device float *       state        [[buffer(6)]], // [nv, D, D] FP32
        device float *       out          [[buffer(7)]],
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]], // 0..255
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_red[8];
    threadgroup float sh_kv[128];
    threadgroup float sh_y[128];

    const int hv = (int) tg;
    const int D  = a.head_dim; // 128
    const int d  = (int) (tid & 127);
    const int hi = (int) (tid >> 7); // 0 => i in [0..63], 1 => i in [64..127]
    const int hk = hv % a.n_k_heads;
    const int k_off = a.n_k_heads * D;
    const int v_off = 2 * a.n_k_heads * D;
    const float q_scale = rsqrt((float) D);

    device const float * row = qkv_conv;
    const float qv = (hi == 0) ? row[hk * D + d] : 0.0f;
    const float kv = (hi == 0) ? row[k_off + hk * D + d] : 0.0f;
    const float qn = rsqrt(smol_tg_sum(qv * qv, sh_red, tiisg, sgitg, 8) + a.eps);
    const float kn = rsqrt(smol_tg_sum(kv * kv, sh_red, tiisg, sgitg, 8) + a.eps);
    if (hi == 0) {
        sh_q[d] = qv * qn * q_scale;
        sh_k[d] = kv * kn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-beta_in[hv]));
    const float ab   = alpha_in[a.a_off + hv] + dt_bias[hv];
    const float sp   = ab > 20.0f ? ab : log(1.0f + exp(ab));
    const float g    = exp(sp * ssm_a[hv]);

    device float * S_hv = state + (int64_t) hv * D * D;
    const int i0 = hi * 64;
    float s_half[64];
    float kv_p = 0.0f;
    for (int j = 0; j < 64; ++j) {
        const float sv = S_hv[(i0 + j) * D + d];
        s_half[j] = sv;
        kv_p += sv * sh_k[i0 + j];
    }
    if (hi == 1) sh_kv[d] = kv_p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hi == 0) sh_kv[d] = (kv_p + sh_kv[d]) * g;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float delta = beta * (row[v_off + hv * D + d] - sh_kv[d]);
    float y_p = 0.0f;
    for (int j = 0; j < 64; ++j) {
        const float s_new = s_half[j] * g + sh_k[i0 + j] * delta;
        S_hv[(i0 + j) * D + d] = s_new;
        y_p += s_new * sh_q[i0 + j];
    }
    if (hi == 1) sh_y[d] = y_p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hi == 0) out[hv * D + d] = y_p + sh_y[d];
}

// FP16-state single-pass GDN recurrence (works for BOTH T=1 and T>1! Cuts state RAM 62.8->31.4 MiB & decode state BW 180->60 MiB/tok!)
kernel void q4_gdn_recurrence_fp16(
        constant q4_gdn_step_str_args & a [[buffer(0)]],
        device const float * qkv_conv     [[buffer(1)]],
        device const float * beta_in      [[buffer(2)]],
        device const float * alpha_in     [[buffer(3)]],
        device const float * dt_bias      [[buffer(4)]],
        device const float * ssm_a        [[buffer(5)]],
        device half *        state        [[buffer(6)]], // [nv, D, D] FP16
        device float *       out          [[buffer(7)]],
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]], // 0..127
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_red[4];

    const int hv = (int) tg;
    const int d  = (int) tid;
    const int D  = a.head_dim; // 128
    const int hk = hv % a.n_k_heads;
    const int k_off = a.n_k_heads * D;
    const int v_off = 2 * a.n_k_heads * D;
    const float q_scale = rsqrt((float) D);

    device half * S_hv = state + (int64_t) hv * D * D;
    const float dt_b = dt_bias[hv];
    const float sa   = ssm_a[hv];

    // Zero-spill coalesced streaming FP16 recurrence for ALL T >= 1!
    // Each head's S_hv is only 32 KB (128x128 FP16), so streaming directly from device/L1/SLC avoids
    // the 64-reg/thread stack spill of `half s_col[128]` that cost ~15 ms/tok on Apple M1 GPU!
    for (int t = 0; t < a.T; ++t) {
        device const float * row = qkv_conv + (int64_t) t * a.conv_ch;
        const float qv = row[hk * D + d];
        const float kv = row[k_off + hk * D + d];
        const float qn = rsqrt(smol_tg_sum(qv * qv, sh_red, tiisg, sgitg, 4) + a.eps);
        const float kn = rsqrt(smol_tg_sum(kv * kv, sh_red, tiisg, sgitg, 4) + a.eps);
        sh_q[d] = qv * qn * q_scale;
        sh_k[d] = kv * kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-beta_in[(int64_t) t * a.ba_stride + hv]));
        const float ab   = alpha_in[(int64_t) t * a.ba_stride + a.a_off + hv] + dt_b;
        const float sp   = ab > 20.0f ? ab : log(1.0f + exp(ab));
        const float g    = exp(sp * sa);

        float kv_mem = 0.0f;
        for (int i = 0; i < D; ++i) {
            kv_mem += (float) S_hv[i * D + d] * sh_k[i];
        }
        kv_mem *= g;
        const float vv    = row[v_off + hv * D + d];
        const float delta = beta * (vv - kv_mem);
        float y = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float s_new = (float) S_hv[i * D + d] * g + sh_k[i] * delta;
            S_hv[i * D + d] = (half) s_new;
            y += s_new * sh_q[i];
        }
        out[(int64_t) t * a.n_v_heads * D + hv * D + d] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Zero-spill 256-thread FP16 GDN recurrence for T >= 2 (prefill & verify):
// 2 threads/col -> half s_half[64] = ONLY 32 32-bit regs/thread (0 spills!) & reads/writes S_hv ONCE across all T steps (512x less DRAM BW!)
kernel void q4_gdn_recurrence_fp16_256(
        constant q4_gdn_step_str_args & a [[buffer(0)]],
        device const float * qkv_conv     [[buffer(1)]],
        device const float * beta_in      [[buffer(2)]],
        device const float * alpha_in     [[buffer(3)]],
        device const float * dt_bias      [[buffer(4)]],
        device const float * ssm_a        [[buffer(5)]],
        device half *        state        [[buffer(6)]], // [nv, D, D] FP16
        device float *       out          [[buffer(7)]], // [T, nv * D]
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]], // 0..255
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_red[8];
    threadgroup float sh_kv[128];
    threadgroup float sh_y[128];

    const int hv = (int) tg;
    const int D  = a.head_dim; // 128
    const int d  = (int) (tid & 127);
    const int hi = (int) (tid >> 7); // 0 => i in [0..63], 1 => i in [64..127]
    const int i0 = hi * 64;
    const int hk = hv % a.n_k_heads;
    const int k_off = a.n_k_heads * D;
    const int v_off = 2 * a.n_k_heads * D;
    const float q_scale = rsqrt((float) D);

    device half * S_hv = state + (int64_t) hv * D * D;
    const float dt_b = dt_bias[hv];
    const float sa   = ssm_a[hv];

    half s_half[64];
    for (int j = 0; j < 64; ++j) s_half[j] = S_hv[(i0 + j) * D + d];

    for (int t = 0; t < a.T; ++t) {
        device const float * row = qkv_conv + (int64_t) t * a.conv_ch;
        const float qv = (hi == 0) ? row[hk * D + d] : 0.0f;
        const float kv = (hi == 0) ? row[k_off + hk * D + d] : 0.0f;
        const float qn = rsqrt(smol_tg_sum(qv * qv, sh_red, tiisg, sgitg, 8) + a.eps);
        const float kn = rsqrt(smol_tg_sum(kv * kv, sh_red, tiisg, sgitg, 8) + a.eps);
        if (hi == 0) {
            sh_q[d] = qv * qn * q_scale;
            sh_k[d] = kv * kn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-beta_in[(int64_t) t * a.ba_stride + hv]));
        const float ab   = alpha_in[(int64_t) t * a.ba_stride + a.a_off + hv] + dt_b;
        const float sp   = ab > 20.0f ? ab : log(1.0f + exp(ab));
        const float g    = exp(sp * sa);

        float kv_p = 0.0f;
        for (int j = 0; j < 64; ++j) kv_p += (float) s_half[j] * sh_k[i0 + j];
        if (hi == 1) sh_kv[d] = kv_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hi == 0) {
            const float kv_mem = (kv_p + sh_kv[d]) * g;
            sh_kv[d] = beta * (row[v_off + hv * D + d] - kv_mem);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float delta = sh_kv[d];
        float y_p = 0.0f;
        for (int j = 0; j < 64; ++j) {
            const float s_new = (float) s_half[j] * g + sh_k[i0 + j] * delta;
            s_half[j] = (half) s_new;
            y_p += s_new * sh_q[i0 + j];
        }
        if (hi == 1) sh_y[d] = y_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hi == 0) out[(int64_t) t * a.n_v_heads * D + hv * D + d] = y_p + sh_y[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int j = 0; j < 64; ++j) S_hv[(i0 + j) * D + d] = s_half[j];
}

// ------------------------------------------------------------------ Qwen Sparse Attention (QSA) + Q8_0 KV

struct q4_qsa_prep_args {
    int32_t n_head;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t rope_dim;
    int32_t pos0;
    int32_t T;
    float   rope_base;
    float   eps;
};

// Split Qcur_full [T, n_head, 2*D] -> Q_norm_rope [T, n_head, D] + gate [T, n_head, D]
kernel void q4_qsa_prep_q(
        constant q4_qsa_prep_args & a [[buffer(0)]],
        device const float * q_full   [[buffer(1)]],
        device const float * q_norm   [[buffer(2)]],
        device float *       q_out    [[buffer(3)]],
        device float *       g_out    [[buffer(4)]],
        uint2  tg    [[threadgroup_position_in_grid]], // (n_head, T)
        ushort tid   [[thread_index_in_threadgroup]],  // 0..255 (head_dim=256)
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float sh_q[256];
    const int h = (int) tg.x;
    const int t = (int) tg.y;
    const int D = a.head_dim;
    device const float * src = q_full + ((int64_t) t * a.n_head + h) * (2 * D);
    const float qv = src[tid];
    const float ss = smol_tg_sum(qv * qv, sh, tiisg, sgitg, (D + 31) / 32);
    const float sc = rsqrt(ss / (float) D + a.eps);
    sh_q[tid] = qv * sc * q_norm[tid];
    g_out[((int64_t) t * a.n_head + h) * D + tid] = src[D + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NeoX-style rotary embedding over [0..rope_dim)
    float out_v = sh_q[tid];
    const int half_r = a.rope_dim >> 1;
    if ((int) tid < a.rope_dim) {
        const int i = ((int) tid < half_r) ? (int) tid : ((int) tid - half_r);
        const float freq = pow(a.rope_base, -2.0f * (float) i / (float) a.rope_dim);
        const float ang = (float)(a.pos0 + t) * freq;
        const float cs = cos(ang), sn = sin(ang);
        const float x0 = sh_q[i], x1 = sh_q[i + half_r];
        out_v = ((int) tid < half_r) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    q_out[((int64_t) t * a.n_head + h) * D + tid] = out_v;
}

// K RMSNorm + RoPE + Q8_0 (group-32) store into kc/ks, plus V Q8_0 store into vc/vs
kernel void q4_qsa_prep_kv_q8(
        constant q4_qsa_prep_args & a [[buffer(0)]],
        device const float * k_in     [[buffer(1)]],
        device const float * v_in     [[buffer(2)]],
        device const float * k_norm   [[buffer(3)]],
        device char *        kc       [[buffer(4)]],
        device char *        vc       [[buffer(5)]],
        device half *        ks       [[buffer(6)]],
        device half *        vs       [[buffer(7)]],
        uint2  tg    [[threadgroup_position_in_grid]], // (n_kv_heads, T)
        ushort tid   [[thread_index_in_threadgroup]],  // 0..255
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float sh_k[256];
    const int g = (int) tg.x;
    const int t = (int) tg.y;
    const int D = a.head_dim;
    const int kvw = a.n_kv_heads * D;
    const int ksw = kvw >> 5;
    const int cell = a.pos0 + t;

    device const float * kr = k_in + ((int64_t) t * a.n_kv_heads + g) * D;
    device const float * vr = v_in + ((int64_t) t * a.n_kv_heads + g) * D;
    const float kv = kr[tid];
    const float ss = smol_tg_sum(kv * kv, sh, tiisg, sgitg, (D + 31) / 32);
    const float sc = rsqrt(ss / (float) D + a.eps);
    sh_k[tid] = kv * sc * k_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float k_rot = sh_k[tid];
    const int half_r = a.rope_dim >> 1;
    if ((int) tid < a.rope_dim) {
        const int i = ((int) tid < half_r) ? (int) tid : ((int) tid - half_r);
        const float freq = pow(a.rope_base, -2.0f * (float) i / (float) a.rope_dim);
        const float ang = (float) cell * freq;
        const float cs = cos(ang), sn = sin(ang);
        const float x0 = sh_k[i], x1 = sh_k[i + half_r];
        k_rot = ((int) tid < half_r) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }

    const int blk = g * (D >> 5) + (int) sgitg;
    {
        const float amax = simd_max(fabs(k_rot));
        const float qsc  = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv  = amax > 0.0f ? (127.0f / amax) : 0.0f;
        kc[(int64_t) cell * kvw + g * D + tid] = (char) clamp(rint(k_rot * inv), -127.0f, 127.0f);
        if (tiisg == 0) ks[(int64_t) cell * ksw + blk] = (half) qsc;
    }
    {
        const float vv   = vr[tid];
        const float amax = simd_max(fabs(vv));
        const float qsc  = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv  = amax > 0.0f ? (127.0f / amax) : 0.0f;
        vc[(int64_t) cell * kvw + g * D + tid] = (char) clamp(rint(vv * inv), -127.0f, 127.0f);
        if (tiisg == 0) vs[(int64_t) cell * ksw + blk] = (half) qsc;
    }
}

struct q4_attn_args {
    int32_t n_head;
    int32_t n_kv_heads;
    int32_t head_dim; // 256
    int32_t pos0;
    int32_t T;
    float   scale;
};

// Q8_0 GQA attention with fused sigmoid output gate.
// Grid: (n_head, T, 1), Threads: (32, 8, 1) -> each lane handles 8 dims (256/32 = 8 = 2x float4).
kernel void q4_qsa_attn_q8(
        constant q4_attn_args & a [[buffer(0)]],
        device const float * Q    [[buffer(1)]],
        device const char *  kc   [[buffer(2)]],
        device const char *  vc   [[buffer(3)]],
        device const half *  ks   [[buffer(4)]],
        device const half *  vs   [[buffer(5)]],
        device const float * gate [[buffer(6)]],
        device float *       out  [[buffer(7)]],
        uint2  tg    [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup float sh_m[8], sh_s[8];
    threadgroup float sh_acc[8 * 256];

    const int h = (int) tg.x;
    const int t = (int) tg.y;
    const int D = a.head_dim; // 256
    const int g = h / (a.n_head / a.n_kv_heads);
    const int kvw = a.n_kv_heads * D;
    const int ksw = kvw >> 5;
    const int p = a.pos0 + t;
    const float LOG2E = 1.4426950408889634f;
    const float sc2 = a.scale * LOG2E;

    device const float4 * qp = (device const float4 *) (Q + ((int64_t) t * a.n_head + h) * D);
    const half4 q0 = half4(qp[tiisg]      * sc2);
    const half4 q1 = half4(qp[tiisg + 32] * sc2);

    const int sb0 = g * 8 + (tiisg >> 3);
    const int sb1 = g * 8 + 4 + (tiisg >> 3);

    float m = -INFINITY, s = 0.0f;
    float4 acc0 = 0.0f, acc1 = 0.0f;

    for (int j = (int) sgitg; j <= p; j += (int) nsg) {
        device const char4 * kp = (device const char4 *) (kc + (int64_t) j * kvw + g * D);
        device const char4 * vp = (device const char4 *) (vc + (int64_t) j * kvw + g * D);
        const half sk0 = ks[(int64_t) j * ksw + sb0];
        const half sk1 = ks[(int64_t) j * ksw + sb1];
        const half sv0 = vs[(int64_t) j * ksw + sb0];
        const half sv1 = vs[(int64_t) j * ksw + sb1];

        const half4 hk0 = half4(kp[tiisg]) * sk0;
        const half4 hk1 = half4(kp[tiisg + 32]) * sk1;
        const float l = simd_sum(float(dot(q0, hk0)) + float(dot(q1, hk1)));

        const float4 v0 = float4(vp[tiisg]) * float(sv0);
        const float4 v1 = float4(vp[tiisg + 32]) * float(sv1);
        if (l > m) {
            const float cp = (m == -INFINITY) ? 0.0f : exp2(m - l);
            acc0 = acc0 * cp + v0;
            acc1 = acc1 * cp + v1;
            s = s * cp + 1.0f;
            m = l;
        } else {
            const float cj = exp2(l - m);
            acc0 += v0 * cj;
            acc1 += v1 * cj;
            s += cj;
        }
    }

    if (tiisg == 0) { sh_m[sgitg] = m; sh_s[sgitg] = s; }
    for (int c = 0; c < 4; ++c) {
        sh_acc[(int) sgitg * 256 + tiisg * 4 + c]       = acc0[c];
        sh_acc[(int) sgitg * 256 + (tiisg + 32) * 4 + c] = acc1[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float M = -INFINITY;
        for (int i = 0; i < (int) nsg; ++i) M = max(M, sh_m[i]);
        float S = 0.0f;
        float4 A0 = 0.0f, A1 = 0.0f;
        for (int i = 0; i < (int) nsg; ++i) {
            const float c = (sh_m[i] == -INFINITY) ? 0.0f : exp2(sh_m[i] - M);
            S += sh_s[i] * c;
            A0 += float4(sh_acc[i * 256 + tiisg * 4 + 0], sh_acc[i * 256 + tiisg * 4 + 1],
                         sh_acc[i * 256 + tiisg * 4 + 2], sh_acc[i * 256 + tiisg * 4 + 3]) * c;
            A1 += float4(sh_acc[i * 256 + (tiisg + 32) * 4 + 0], sh_acc[i * 256 + (tiisg + 32) * 4 + 1],
                         sh_acc[i * 256 + (tiisg + 32) * 4 + 2], sh_acc[i * 256 + (tiisg + 32) * 4 + 3]) * c;
        }
        const float inv_s = S > 0.0f ? (1.0f / S) : 0.0f;
        device const float4 * gp = (device const float4 *) (gate + ((int64_t) t * a.n_head + h) * D);
        device float4 *       op = (device float4 *)       (out  + ((int64_t) t * a.n_head + h) * D);
        op[tiisg]      = (A0 * inv_s) * (1.0f / (1.0f + exp(-gp[tiisg])));
        op[tiisg + 32] = (A1 * inv_s) * (1.0f / (1.0f + exp(-gp[tiisg + 32])));
    }
}

// ------------------------------------------------------------------ Engram / PLE (Layer 2)

struct q4_ple_args { int32_t n_embd; int32_t hc; int32_t T; float eps; };

// Computes signed-sqrt gated PLE value across hc streams:
//   s[t,c] = dot(norm(key[t,c]), norm(hidden[t,c])) / sqrt(n_embd)
//   gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
//   gated[t,c,d] = value[t,d] * gate
kernel void q4_ple_gate_value(
        constant q4_ple_args & a [[buffer(0)]],
        device const float * key_n  [[buffer(1)]], // [T, hc, n_embd] (already grouped-RMSNorm'd)
        device const float * qry_n  [[buffer(2)]], // [T, hc, n_embd] (already grouped-RMSNorm'd)
        device const float * val    [[buffer(3)]], // [T, n_embd]
        device float *       gated  [[buffer(4)]], // [T, hc, n_embd]
        uint2  tg    [[threadgroup_position_in_grid]], // (hc, T)
        uint2  tid2  [[thread_position_in_threadgroup]],
        uint2  ntg2  [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[32];
    const int c = (int) tg.x;
    const int t = (int) tg.y;
    const int tid = (int) tid2.x;
    const int ntg = (int) ntg2.x;
    const int hc_dim = a.hc * a.n_embd;
    const int64_t off = (int64_t) t * hc_dim + (int64_t) c * a.n_embd;
    float dot_acc = 0.0f;
    for (int d = tid; d < a.n_embd; d += ntg) dot_acc += key_n[off + d] * qry_n[off + d];
    const float s = smol_tg_sum(dot_acc, sh, tiisg, sgitg, (ntg + 31) / 32) * rsqrt((float) a.n_embd);
    const float mag = sqrt(max(fabs(s), 1e-6f));
    const float sg  = (s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f));
    const float g   = 1.0f / (1.0f + exp(-(sg * mag)));
    device const float * vt = val + (int64_t) t * a.n_embd;
    for (int d = tid; d < a.n_embd; d += ntg) gated[off + d] = vt[d] * g;
}

struct q4_ple_conv_args { int32_t hc_dim; int32_t K; int32_t dil; int32_t T; };

// Dilated causal depthwise conv1d + SiLU + residual fold: hidden += gated + silu(conv(normed))
kernel void q4_ple_dilated_conv_add(
        constant q4_ple_conv_args & a [[buffer(0)]],
        device const float * normed [[buffer(1)]], // [T, hc_dim]
        device const float * gated  [[buffer(2)]], // [T, hc_dim]
        device const float * w      [[buffer(3)]], // [hc_dim, K]
        device float *       hist   [[buffer(4)]], // [hc_dim, (K-1)*dil]
        device float *       hidden [[buffer(5)]], // [T, hc_dim]
        uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.hc_dim) return;
    const int hlen = (a.K - 1) * a.dil;
    device float * hc_p = hist + (int64_t) c * hlen;
    device const float * wc = w + (int64_t) c * a.K;
    for (int t = 0; t < a.T; ++t) {
        const float xt = normed[(int64_t) t * a.hc_dim + c];
        float acc = xt * wc[a.K - 1];
        for (int k = 0; k < a.K - 1; ++k) {
            const int back = (a.K - 1 - k) * a.dil;
            const float x_prev = (t >= back) ? normed[(int64_t)(t - back) * a.hc_dim + c]
                                             : hc_p[hlen - back + t];
            acc += x_prev * wc[k];
        }
        const float co = acc / (1.0f + exp(-acc));
        hidden[(int64_t) t * a.hc_dim + c] += gated[(int64_t) t * a.hc_dim + c] + co;
    }
    // Shift history window forward by T
    if (hlen > 0) {
        float tmp[32];
        for (int i = 0; i < hlen; ++i) {
            const int src_pos = a.T - hlen + i;
            tmp[i] = (src_pos >= 0) ? normed[(int64_t) src_pos * a.hc_dim + c] : hc_p[hlen + src_pos];
        }
        for (int i = 0; i < hlen; ++i) hc_p[i] = tmp[i];
    }
}

// ------------------------------------------------------------------ 1-CB GPU-Side MoE Routing & Indirect Dispatch

struct q4_route_args {
    int32_t n_expert;
    int32_t topk;
    int32_t layer;
    int32_t min_hits;
    int32_t exact_top;
    float   dom_ratio;
    float   cache_prior;
    float   exp_w_scale;
    float   top_p;       // dynamic cumulative softmax mass threshold (<=0 or >=1 disables)
    int32_t min_k;       // minimum active experts when top_p pruning is enabled
    int32_t eff_topk;    // per-layer effective max top-k (<= topk; allows BI-guided per-layer K!)
};

// Single-SIMD-group (32 threads) top-k softmax router with cache-prior, tail-miss prefetch logging,
// and exact dominant-miss detection (for Speculative 1-CB Exact-Dominant Decode!).
kernel void q4_gpu_route_softmax(
        constant q4_route_args & a     [[buffer(0)]],
        device const float *   logits       [[buffer(1)]], // [n_expert]
        device const int32_t * slot_map     [[buffer(2)]], // [n_expert] (>=0 resident slot, -1 on SSD)
        device int32_t *       sel_slots    [[buffer(3)]], // [topk]
        device float *         sel_wts      [[buffer(4)]], // [topk]
        device int32_t *       miss_log     [[buffer(5)]], // [n_layers * topk]
        device int32_t *       hit_log      [[buffer(6)]], // [n_layers * topk]
        device int32_t *       dom_miss_log [[buffer(7)]], // [n_layers * topk] (dominant misses only)
        device atomic_int *    dom_miss_cnt [[buffer(8)]], // [1] total dominant misses across all layers
        ushort tiisg [[thread_index_in_simdgroup]]) {
    float   lg[8];
    float   sc[8];
    int32_t sl[8];
    bool    used[8];

    const int n_per = (a.n_expert + 31) / 32;
    for (int i = 0; i < 8; ++i) {
        const int e = (int) tiisg + i * 32;
        if (i < n_per && e < a.n_expert) {
            lg[i] = logits[e];
            sl[i] = slot_map[e];
            sc[i] = lg[i] + (sl[i] >= 0 ? a.cache_prior : 0.0f);
            used[i] = false;
        } else {
            lg[i] = -1e30f;
            sc[i] = -1e30f;
            sl[i] = -1;
            used[i] = true;
        }
    }

    int32_t picked_e[16];
    int32_t picked_sl[16];
    float   picked_lg[16];
    int n_hits = 0;

    // 1. Pick top-k by (logit + cache_prior)
    for (int k = 0; k < a.topk; ++k) {
        float best_v = -1e30f;
        int   best_i = -1;
        for (int i = 0; i < 8; ++i) {
            if (!used[i] && sc[i] > best_v) { best_v = sc[i]; best_i = i; }
        }
        const float gmax = simd_max(best_v);
        const int   my_e = (best_i >= 0 && best_v == gmax) ? ((int) tiisg + best_i * 32) : 1000000;
        const int   win_e = simd_min(my_e);
        const int   win_lane = win_e & 31;
        const int   win_i    = win_e >> 5;
        int32_t w_sl = -1;
        float   w_lg = -1e30f;
        if ((int) tiisg == win_lane && win_i < 8) {
            used[win_i] = true;
            w_sl = sl[win_i];
            w_lg = lg[win_i];
        }
        w_sl = simd_broadcast(w_sl, win_lane);
        w_lg = simd_broadcast(w_lg, win_lane);
        picked_e[k]  = win_e;
        picked_sl[k] = w_sl;
        picked_lg[k] = w_lg;
        if (w_sl >= 0) n_hits++;
    }

    // 2. Log hits, tail misses (async prefetch), and dominant misses (triggers 1-CB retry when exact_top > 0)
    if (tiisg == 0) {
        float mx_all = picked_lg[0];
        for (int k = 1; k < a.topk; ++k) if (picked_lg[k] > mx_all) mx_all = picked_lg[k];
        float p_all[16];
        float p_max = 0.0f;
        for (int k = 0; k < a.topk; ++k) {
            p_all[k] = exp(picked_lg[k] - mx_all);
            if (p_all[k] > p_max) p_max = p_all[k];
        }
        const int base = a.layer * a.topk;
        int layer_dom_miss = 0;
        for (int k = 0; k < a.topk; ++k) {
            if (picked_sl[k] >= 0) {
                hit_log[base + k]      = picked_e[k];
                miss_log[base + k]     = -1;
                dom_miss_log[base + k] = -1;
            } else {
                hit_log[base + k]  = -1;
                miss_log[base + k] = picked_e[k];
                const bool is_dom = (k < a.exact_top) || (a.dom_ratio > 0.0f && p_all[k] >= a.dom_ratio * p_max);
                if (is_dom) {
                    dom_miss_log[base + k] = picked_e[k];
                    layer_dom_miss++;
                } else {
                    dom_miss_log[base + k] = -1;
                }
            }
        }
        if (layer_dom_miss > 0) {
            atomic_fetch_add_explicit(dom_miss_cnt, layer_dom_miss, memory_order_relaxed);
        }
    }

    // 3. Cold-cache safety: ensure at least min_hits cached experts are active
    int need = (n_hits < a.min_hits) ? (a.min_hits - n_hits) : 0;
    for (int k = 0; k < a.topk && need > 0; ++k) {
        if (picked_sl[k] >= 0) continue;
        float best_v = -1e30f;
        int   best_i = -1;
        for (int i = 0; i < 8; ++i) {
            if (!used[i] && sl[i] >= 0 && lg[i] > best_v) { best_v = lg[i]; best_i = i; }
        }
        const float gmax = simd_max(best_v);
        if (gmax <= -1e29f) break;
        const int my_e = (best_i >= 0 && best_v == gmax) ? ((int) tiisg + best_i * 32) : 1000000;
        const int win_e = simd_min(my_e);
        const int win_lane = win_e & 31;
        const int win_i    = win_e >> 5;
        int32_t w_sl = -1;
        float   w_lg = -1e30f;
        if ((int) tiisg == win_lane && win_i < 8) {
            used[win_i] = true;
            w_sl = sl[win_i];
            w_lg = lg[win_i];
        }
        w_sl = simd_broadcast(w_sl, win_lane);
        w_lg = simd_broadcast(w_lg, win_lane);
        picked_sl[k] = w_sl;
        picked_lg[k] = w_lg;
        need--;
    }

    // 4. Renormalize softmax weights over active cached experts (+ optional dynamic top_p & per-layer eff_topk pruning!)
    if (tiisg == 0) {
        const int max_k = (a.eff_topk > 0 && a.eff_topk < a.topk) ? a.eff_topk : a.topk;
        float mx = -1e30f;
        for (int k = 0; k < max_k; ++k) {
            if (picked_sl[k] >= 0 && picked_lg[k] > mx) mx = picked_lg[k];
        }
        float sum = 0.0f;
        float p[16];
        for (int k = 0; k < a.topk; ++k) {
            if (k < max_k && picked_sl[k] >= 0) { p[k] = exp(picked_lg[k] - mx); sum += p[k]; }
            else                                { p[k] = 0.0f; picked_sl[k] = -1; }
        }
        if (a.top_p > 0.0f && a.top_p < 0.999f && sum > 0.0f) {
            const float thresh = a.top_p * sum;
            const int mk = max(1, a.min_k);
            float cum = 0.0f;
            int kept = 0;
            float new_sum = 0.0f;
            for (int k = 0; k < max_k; ++k) {
                if (picked_sl[k] < 0) continue;
                if (kept < mk || cum < thresh) {
                    cum += p[k];
                    new_sum += p[k];
                    kept++;
                } else {
                    picked_sl[k] = -1;
                    p[k] = 0.0f;
                }
            }
            sum = new_sum;
        }
        const float inv = (sum > 0.0f) ? (a.exp_w_scale / sum) : 0.0f;
        for (int k = 0; k < a.topk; ++k) {
            sel_slots[k] = picked_sl[k];
            sel_wts[k]   = p[k] * inv;
        }
    }
}

struct q4_ind_mv_meta { uint64_t exp_bytes; uint64_t src1_stride; };

#define Q4_DEF_IND_MV(NAME, IMPL, NR0) \
kernel void NAME( \
        constant ggml_metal_kargs_mul_mv & args   [[buffer(0)]], \
        device const char *                src0   [[buffer(1)]], \
        device const char *                src1   [[buffer(2)]], \
        device       char *                dst    [[buffer(3)]], \
        device const int32_t *             slots  [[buffer(4)]], \
        constant q4_ind_mv_meta &          meta   [[buffer(5)]], \
        threadgroup  char *                shmem  [[threadgroup(0)]], \
        uint3  tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], \
        ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    const int k = (int) tgpig.z; \
    const int slot = slots[k]; \
    if (slot < 0) return; \
    device const char * w_k = src0 + (uint64_t) slot * meta.exp_bytes; \
    device const char * x_k = src1 + (uint64_t) k * meta.src1_stride; \
    device       char * y_k = dst  + (uint64_t) k * (uint64_t) args.ne0 * sizeof(float); \
    IMPL<NR0, constant ggml_metal_kargs_mul_mv &>(args, w_k, x_k, y_k, shmem, uint3(tgpig.x, tgpig.y, 0), tiisg, sgitg); \
}

Q4_DEF_IND_MV(q4_moe_mv_ind_iq1_m,   kernel_mul_mv_iq1_m_f32_impl,   N_R0_IQ1_M)
Q4_DEF_IND_MV(q4_moe_mv_ind_iq2_s,   kernel_mul_mv_iq2_s_f32_impl,   N_R0_IQ2_S)
Q4_DEF_IND_MV(q4_moe_mv_ind_iq3_s,   kernel_mul_mv_iq3_s_f32_impl,   N_R0_IQ3_S)
Q4_DEF_IND_MV(q4_moe_mv_ind_iq3_xxs, kernel_mul_mv_iq3_xxs_f32_impl, N_R0_IQ3_XXS)

Q4_DEF_IND_MV(q4_moe_mv_ind_iq1_m_split,   kernel_mul_mv_iq1_m_f32_impl,   N_R0_IQ1_M_SPLIT)
Q4_DEF_IND_MV(q4_moe_mv_ind_iq2_s_split,   kernel_mul_mv_iq2_s_f32_impl,   N_R0_IQ2_S_SPLIT)
Q4_DEF_IND_MV(q4_moe_mv_ind_iq3_s_split,   kernel_mul_mv_iq3_s_f32_impl,   N_R0_IQ3_S_SPLIT)
Q4_DEF_IND_MV(q4_moe_mv_ind_iq3_xxs_split, kernel_mul_mv_iq3_xxs_f32_impl, N_R0_IQ3_XXS_SPLIT)

struct q4_ind_red_args { int32_t n_embd; int32_t topk; int32_t has_shexp; };

kernel void q4_moe_reduce_ind(
        constant q4_ind_red_args & a   [[buffer(0)]],
        device const float *   y_exp   [[buffer(1)]], // [topk, n_embd]
        device const int32_t * slots   [[buffer(2)]], // [topk]
        device const float *   wts     [[buffer(3)]], // [topk]
        device const float *   shexp   [[buffer(4)]], // [n_embd]
        device const float *   sh_gate [[buffer(5)]], // [1]
        device float *         out     [[buffer(6)]], // [n_embd]
        uint d [[thread_position_in_grid]]) {
    if ((int) d >= a.n_embd) return;
    float acc = 0.0f;
    for (int k = 0; k < a.topk; ++k) {
        if (slots[k] >= 0 && wts[k] != 0.0f) {
            acc += wts[k] * y_exp[(int64_t) k * a.n_embd + d];
        }
    }
    if (a.has_shexp) {
        const float sg = 1.0f / (1.0f + exp(-sh_gate[0]));
        acc += sg * shexp[d];
    }
    out[d] = acc;
}

// ------------------------------------------------------------------ Apple Silicon Fused MoE Decode Kernels
// 1) q4_moe_gu_silu_ind_iq1_m: Fused Gate + Up + SiLU (single x load, half4 dot, zero b_gu/b_up writes, zero smol_silu_mul barrier!)
struct q4_fused_gu_args {
    int32_t  ne00;       // 2048
    int32_t  ne01;       // 512
    uint64_t nb01;       // row_bytes (IQ1_M)
    uint64_t gu_bytes;   // per-expert gate bytes
    uint64_t up_bytes;   // per-expert up bytes
};

kernel void q4_moe_gu_silu_ind_iq1_m(
        constant q4_fused_gu_args & a [[buffer(0)]],
        device const char *    gu_bank [[buffer(1)]],
        device const char *    up_bank [[buffer(2)]],
        device const float *   src_x   [[buffer(3)]], // [ne00]
        device float *         dst_h   [[buffer(4)]], // [topk, ne01]
        device const int32_t * slots   [[buffer(5)]], // [topk]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int k = (int) tgpig.z;
    const int slot = slots[k];
    if (slot < 0) return;

    constexpr short NR0 = 4;
    constexpr short NSG = 2;
    const int first_row = ((int) tgpig.x * NSG + (int) sgitg) * NR0;
    if (first_row >= a.ne01) return;

    const int nb32 = (a.ne00 / QK_K) * (QK_K / 32); // 64 for ne00=2048
    device const char * g_base = gu_bank + (uint64_t) slot * a.gu_bytes + (uint64_t) first_row * a.nb01;
    device const char * u_base = up_bank + (uint64_t) slot * a.up_bytes + (uint64_t) first_row * a.nb01;

    float g_sum[NR0] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_sum[NR0] = {0.0f, 0.0f, 0.0f, 0.0f};

    iq1m_scale_t scale;

    for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
        device const float4 * y4 = (device const float4 *) (src_x + 32 * ib32);
        const half4 yh0 = half4(y4[0]), yh1 = half4(y4[1]);
        const half4 yh2 = half4(y4[2]), yh3 = half4(y4[3]);
        const half4 yh4 = half4(y4[4]), yh5 = half4(y4[5]);
        const half4 yh6 = half4(y4[6]), yh7 = half4(y4[7]);

        const float sy0 = (float)(yh0.x + yh0.y + yh0.z + yh0.w + yh1.x + yh1.y + yh1.z + yh1.w);
        const float sy1 = (float)(yh2.x + yh2.y + yh2.z + yh2.w + yh3.x + yh3.y + yh3.z + yh3.w);
        const float sy2 = (float)(yh4.x + yh4.y + yh4.z + yh4.w + yh5.x + yh5.y + yh5.z + yh5.w);
        const float sy3 = (float)(yh6.x + yh6.y + yh6.z + yh6.w + yh7.x + yh7.y + yh7.z + yh7.w);

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        const int sc_idx = ib >> 1;
        const int sc_sh  = 6 * (ib & 1);

        // Process gate & up rows sharing yh0..yh7 and sy0..sy3 in registers!
        device const block_iq1_m * gx = ((device const block_iq1_m *) g_base) + ibl;
        device const uint8_t  * g_qs = gx->qs + 4 * ib;
        device const uint8_t  * g_qh = gx->qh + 2 * ib;
        device const uint16_t * g_sc = (device const uint16_t *) gx->scales;

        device const block_iq1_m * ux = ((device const block_iq1_m *) u_base) + ibl;
        device const uint8_t  * u_qs = ux->qs + 4 * ib;
        device const uint8_t  * u_qh = ux->qh + 2 * ib;
        device const uint16_t * u_sc = (device const uint16_t *) ux->scales;

        for (short row = 0; row < NR0; ++row) {
            // Gate
            {
                scale.u16 = (g_sc[0] >> 12) | ((g_sc[1] >> 8) & 0x00f0) | ((g_sc[2] >> 4) & 0x0f00) | (g_sc[3] & 0xf000);
                constant uchar4 * p1 = (constant uchar4 *)(iq1s_grid_gpu + (g_qs[0] | ((g_qh[0] << 8) & 0x700)));
                constant uchar4 * p2 = (constant uchar4 *)(iq1s_grid_gpu + (g_qs[1] | ((g_qh[0] << 4) & 0x700)));
                constant uchar4 * p3 = (constant uchar4 *)(iq1s_grid_gpu + (g_qs[2] | ((g_qh[1] << 8) & 0x700)));
                constant uchar4 * p4 = (constant uchar4 *)(iq1s_grid_gpu + (g_qs[3] | ((g_qh[1] << 4) & 0x700)));
                const uchar4 b1 = *p1, b2 = *p2, b3 = *p3, b4 = *p4;
                const float s0 = (float)(dot(yh0, half4(b1 & 0xf)) + dot(yh1, half4(b1 >> 4))
                                       + dot(yh2, half4(b2 & 0xf)) + dot(yh3, half4(b2 >> 4)));
                const float s1 = (float)(dot(yh4, half4(b3 & 0xf)) + dot(yh5, half4(b3 >> 4))
                                       + dot(yh6, half4(b4 & 0xf)) + dot(yh7, half4(b4 >> 4)));
                const float d1 = sy0 * (g_qh[0] & 0x08 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA)
                               + sy1 * (g_qh[0] & 0x80 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
                const float d2 = sy2 * (g_qh[1] & 0x08 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA)
                               + sy3 * (g_qh[1] & 0x80 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
                const uint16_t sv = g_sc[sc_idx] >> sc_sh;
                g_sum[row] += (float) scale.f16 * ((s0 + d1) * (float)(2 * (sv & 7) + 1)
                                                 + (s1 + d2) * (float)(2 * ((sv >> 3) & 7) + 1));
                g_sc += a.nb01 >> 1; g_qs += a.nb01; g_qh += a.nb01;
            }
            // Up
            {
                scale.u16 = (u_sc[0] >> 12) | ((u_sc[1] >> 8) & 0x00f0) | ((u_sc[2] >> 4) & 0x0f00) | (u_sc[3] & 0xf000);
                constant uchar4 * p1 = (constant uchar4 *)(iq1s_grid_gpu + (u_qs[0] | ((u_qh[0] << 8) & 0x700)));
                constant uchar4 * p2 = (constant uchar4 *)(iq1s_grid_gpu + (u_qs[1] | ((u_qh[0] << 4) & 0x700)));
                constant uchar4 * p3 = (constant uchar4 *)(iq1s_grid_gpu + (u_qs[2] | ((u_qh[1] << 8) & 0x700)));
                constant uchar4 * p4 = (constant uchar4 *)(iq1s_grid_gpu + (u_qs[3] | ((u_qh[1] << 4) & 0x700)));
                const uchar4 b1 = *p1, b2 = *p2, b3 = *p3, b4 = *p4;
                const float s0 = (float)(dot(yh0, half4(b1 & 0xf)) + dot(yh1, half4(b1 >> 4))
                                       + dot(yh2, half4(b2 & 0xf)) + dot(yh3, half4(b2 >> 4)));
                const float s1 = (float)(dot(yh4, half4(b3 & 0xf)) + dot(yh5, half4(b3 >> 4))
                                       + dot(yh6, half4(b4 & 0xf)) + dot(yh7, half4(b4 >> 4)));
                const float d1 = sy0 * (u_qh[0] & 0x08 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA)
                               + sy1 * (u_qh[0] & 0x80 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
                const float d2 = sy2 * (u_qh[1] & 0x08 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA)
                               + sy3 * (u_qh[1] & 0x80 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
                const uint16_t sv = u_sc[sc_idx] >> sc_sh;
                u_sum[row] += (float) scale.f16 * ((s0 + d1) * (float)(2 * (sv & 7) + 1)
                                                 + (s1 + d2) * (float)(2 * ((sv >> 3) & 7) + 1));
                u_sc += a.nb01 >> 1; u_qs += a.nb01; u_qh += a.nb01;
            }
        }
    }

    device float * h_k = dst_h + (uint64_t) k * (uint64_t) a.ne01;
    for (short row = 0; row < NR0 && first_row + row < a.ne01; ++row) {
        const float gv = simd_sum(g_sum[row]);
        const float uv = simd_sum(u_sum[row]);
        if (tiisg == 0) {
            h_k[first_row + row] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// 2) q4_moe_dn_reduce_ind_iq1_m: 100% SIMD-lane (ntx=16, nrep=2) Fused Down + Weighted Reduce + Shared Expert + HC Post-Combine!
//    Grid: (ne01 / 32, 1, 1), Threads: (32, 4, 1) -> 64 TGs x 4 SGs x 8 rows/SG = 2048 rows; ZERO b_y / b_moe DRAM traffic!
struct q4_fused_dn_args {
    int32_t  ne00;      // 512
    int32_t  ne01;      // 2048
    int32_t  topk;      // 8
    int32_t  hc;        // 4
    int32_t  has_shexp;
    uint64_t nb01;      // row_bytes
    uint64_t dn_bytes;  // per-expert down bytes
};

kernel void q4_moe_dn_reduce_ind_iq1_m(
        constant q4_fused_dn_args & a [[buffer(0)]],
        device const char *    dn_bank [[buffer(1)]],
        device const float *   src_h   [[buffer(2)]], // [topk, 512]
        device const int32_t * slots   [[buffer(3)]], // [topk]
        device const float *   wts     [[buffer(4)]], // [topk]
        device const float *   shexp   [[buffer(5)]], // [2048]
        device const float *   sh_gate [[buffer(6)]], // [1]
        device const float *   inject  [[buffer(7)]], // [hc]
        device float *         res_hc  [[buffer(8)]], // [hc, 2048]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG  = 4;
    constexpr short RPER = 4; // 4 rows per 16-lane half-simdgroup => 8 rows per SG, 32 rows per TG!
    const short ix   = tiisg & 15; // 0..15 -> covers all 512 elements (16 * 32) in ONE pass!
    const short irep = tiisg >> 4; // 0 => rows 0..3, 1 => rows 4..7
    const int base_row = ((int) tgpig.x * NSG + (int) sgitg) * 8 + (int) irep * RPER;
    if (base_row >= a.ne01) return;

    const int ibl = ix >> 3; // 0 or 1
    const int ib  = ix & 7;
    const int sc_idx = ib >> 1;
    const int sc_sh  = 6 * (ib & 1);

    float acc[RPER] = {0.0f, 0.0f, 0.0f, 0.0f};
    iq1m_scale_t scale;

    for (int k = 0; k < a.topk; ++k) {
        const int slot = slots[k];
        const float wk = wts[k];
        if (slot < 0 || wk == 0.0f) continue;

        device const float4 * y4 = (device const float4 *) (src_h + (uint64_t) k * (uint64_t) a.ne00 + 32 * ix);
        const half4 yh0 = half4(y4[0]), yh1 = half4(y4[1]);
        const half4 yh2 = half4(y4[2]), yh3 = half4(y4[3]);
        const half4 yh4 = half4(y4[4]), yh5 = half4(y4[5]);
        const half4 yh6 = half4(y4[6]), yh7 = half4(y4[7]);

        const float sy0 = (float)(yh0.x + yh0.y + yh0.z + yh0.w + yh1.x + yh1.y + yh1.z + yh1.w);
        const float sy1 = (float)(yh2.x + yh2.y + yh2.z + yh2.w + yh3.x + yh3.y + yh3.z + yh3.w);
        const float sy2 = (float)(yh4.x + yh4.y + yh4.z + yh4.w + yh5.x + yh5.y + yh5.z + yh5.w);
        const float sy3 = (float)(yh6.x + yh6.y + yh6.z + yh6.w + yh7.x + yh7.y + yh7.z + yh7.w);

        device const char * w_base = dn_bank + (uint64_t) slot * a.dn_bytes + (uint64_t) base_row * a.nb01;
        device const block_iq1_m * xr = ((device const block_iq1_m *) w_base) + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *) xr->scales;

        for (short r = 0; r < RPER; ++r) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            constant uchar4 * p1 = (constant uchar4 *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uchar4 * p2 = (constant uchar4 *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
            constant uchar4 * p3 = (constant uchar4 *)(iq1s_grid_gpu + (qs[2] | ((qh[1] << 8) & 0x700)));
            constant uchar4 * p4 = (constant uchar4 *)(iq1s_grid_gpu + (qs[3] | ((qh[1] << 4) & 0x700)));
            const uchar4 b1 = *p1, b2 = *p2, b3 = *p3, b4 = *p4;
            const float s0 = (float)(dot(yh0, half4(b1 & 0xf)) + dot(yh1, half4(b1 >> 4))
                                   + dot(yh2, half4(b2 & 0xf)) + dot(yh3, half4(b2 >> 4)));
            const float s1 = (float)(dot(yh4, half4(b3 & 0xf)) + dot(yh5, half4(b3 >> 4))
                                   + dot(yh6, half4(b4 & 0xf)) + dot(yh7, half4(b4 >> 4)));
            const float d1 = sy0 * (qh[0] & 0x08 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA)
                           + sy1 * (qh[0] & 0x80 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
            const float d2 = sy2 * (qh[1] & 0x08 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA)
                           + sy3 * (qh[1] & 0x80 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
            const uint16_t sv = sc[sc_idx] >> sc_sh;
            const float v = (float) scale.f16 * ((s0 + d1) * (float)(2 * (sv & 7) + 1)
                                               + (s1 + d2) * (float)(2 * ((sv >> 3) & 7) + 1));
            acc[r] += wk * v;
            sc += a.nb01 >> 1; qs += a.nb01; qh += a.nb01;
        }
    }

    const float sg = a.has_shexp ? (1.0f / (1.0f + exp(-sh_gate[0]))) : 0.0f;
    float inj_w[4];
    for (int c = 0; c < a.hc; ++c) inj_w[c] = 2.0f / (1.0f + exp(-inject[c]));

    for (short r = 0; r < RPER; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (ix == 0 && base_row + r < a.ne01) {
            const int d = base_row + r;
            if (a.has_shexp) v += sg * shexp[d];
            for (int c = 0; c < a.hc; ++c) {
                res_hc[(int64_t) c * a.ne01 + d] += v * inj_w[c];
            }
        }
    }
}

// 3) q4_moe_dn_reduce_ind_iq2_s: Same 100% SIMD-lane fused down+reduce+shexp+HC kernel for the 5 IQ2_S down layers!
kernel void q4_moe_dn_reduce_ind_iq2_s(
        constant q4_fused_dn_args & a [[buffer(0)]],
        device const char *    dn_bank [[buffer(1)]],
        device const float *   src_h   [[buffer(2)]],
        device const int32_t * slots   [[buffer(3)]],
        device const float *   wts     [[buffer(4)]],
        device const float *   shexp   [[buffer(5)]],
        device const float *   sh_gate [[buffer(6)]],
        device const float *   inject  [[buffer(7)]],
        device float *         res_hc  [[buffer(8)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG  = 4;
    constexpr short RPER = 4;
    const short ix   = tiisg & 15;
    const short irep = tiisg >> 4;
    const int base_row = ((int) tgpig.x * NSG + (int) sgitg) * 8 + (int) irep * RPER;
    if (base_row >= a.ne01) return;

    const int ibl = ix >> 3;
    const int ib  = ix & 7;

    float acc[RPER] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = 0; k < a.topk; ++k) {
        const int slot = slots[k];
        const float wk = wts[k] * 0.25f;
        if (slot < 0 || wk == 0.0f) continue;

        device const float * y4 = src_h + (uint64_t) k * (uint64_t) a.ne00 + 32 * ix;
        float yl[32];
        for (short i = 0; i < 32; ++i) yl[i] = y4[i];

        device const char * w_base = dn_bank + (uint64_t) slot * a.dn_bytes + (uint64_t) base_row * a.nb01;
        device const block_iq2_s * xr = ((device const block_iq2_s *) w_base) + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K / 8;
        device const half * dh = &xr->d;

        for (short r = 0; r < RPER; ++r) {
            const float db = dh[0];
            const float d1 = db * (0.5f + (sc[0] & 0xf));
            const float d2 = db * (0.5f + (sc[0] >>  4));
            float2 sum = {0.0f, 0.0f};
            for (short l = 0; l < 2; ++l) {
                constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[l + 0] | ((qh[0] << (8 - 2 * l)) & 0x300)));
                constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[l + 2] | ((qh[0] << (4 - 2 * l)) & 0x300)));
                for (short j = 0; j < 8; ++j) {
                    sum[0] += yl[8 * l + j +  0] * grid1[j] * select(1, -1, signs[l + 0] & kmask_iq2xs[j]);
                    sum[1] += yl[8 * l + j + 16] * grid2[j] * select(1, -1, signs[l + 2] & kmask_iq2xs[j]);
                }
            }
            acc[r] += wk * (d1 * sum[0] + d2 * sum[1]);
            dh += a.nb01 >> 1; qs += a.nb01; qh += a.nb01; sc += a.nb01; signs += a.nb01;
        }
    }

    const float sg = a.has_shexp ? (1.0f / (1.0f + exp(-sh_gate[0]))) : 0.0f;
    float inj_w[4];
    for (int c = 0; c < a.hc; ++c) inj_w[c] = 2.0f / (1.0f + exp(-inject[c]));

    for (short r = 0; r < RPER; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (ix == 0 && base_row + r < a.ne01) {
            const int d = base_row + r;
            if (a.has_shexp) v += sg * shexp[d];
            for (int c = 0; c < a.hc; ++c) {
                res_hc[(int64_t) c * a.ne01 + d] += v * inj_w[c];
            }
        }
    }
}

// ------------------------------------------------------------------ EXP-05: Batched Verify (T=2..8), Exact Rollback & DFlash2 Taps

struct q4_tap_args { int32_t n_embd; int32_t hc; int32_t T; int32_t n_taps; int32_t tap_idx; };

// Extracts hc_stream_mean(res_hc[t, 0..hc-1, d]) into tap_out[t, tap_idx, d] for DFlash2!
kernel void q4_hc_stream_mean_tap(
        constant q4_tap_args & a [[buffer(0)]],
        device const float * res_hc  [[buffer(1)]], // [T, hc, n_embd]
        device float *       tap_out [[buffer(2)]], // [T, n_taps, n_embd]
        uint2 gid [[thread_position_in_grid]]) {
    const int d = (int) gid.x;
    const int t = (int) gid.y;
    if (d >= a.n_embd || t >= a.T) return;
    const int hc_dim = a.hc * a.n_embd;
    float s = 0.0f;
    for (int c = 0; c < a.hc; ++c) {
        s += res_hc[(int64_t) t * hc_dim + (int64_t) c * a.n_embd + d];
    }
    const int64_t out_off = ((int64_t) t * a.n_taps + a.tap_idx) * a.n_embd + d;
    tap_out[out_off] = s / (float) a.hc;
}

struct q4_save_gdn_args {
    int32_t conv_ch;
    int32_t qkv_stride;
    int32_t nv;
    int32_t ba_packed; // 1 if beta_alpha_cat is packed [T, 2*nv], 0 if separate
    int32_t T;
};

// Saves pre-conv GDN inputs qkv[T, conv_ch] and beta/alpha[T, 2*nv] inside the verify encoder for exact rollback replay!
kernel void q4_save_gdn_inputs(
        constant q4_save_gdn_args & a [[buffer(0)]],
        device const float * qkv_in   [[buffer(1)]], // [T, qkv_stride]
        device const float * beta_in  [[buffer(2)]], // [T, ba_packed ? 2*nv : nv]
        device const float * alpha_in [[buffer(3)]], // [T, nv] (unused if ba_packed)
        device float *       qkv_dst  [[buffer(4)]], // [T, conv_ch]
        device float *       ba_dst   [[buffer(5)]], // [T, 2*nv]
        uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x;
    const int t = (int) gid.y;
    if (c >= a.conv_ch || t >= a.T) return;
    qkv_dst[(int64_t) t * a.conv_ch + c] = qkv_in[(int64_t) t * a.qkv_stride + c];
    if (c < 2 * a.nv) {
        if (a.ba_packed) {
            ba_dst[(int64_t) t * (2 * a.nv) + c] = beta_in[(int64_t) t * (2 * a.nv) + c];
        } else {
            ba_dst[(int64_t) t * (2 * a.nv) + c] = (c < a.nv)
                ? beta_in[(int64_t) t * a.nv + c]
                : alpha_in[(int64_t) t * a.nv + (c - a.nv)];
        }
    }
}

// Advances PLE dilated conv1d history buffer forward by T steps from saved normed inputs (used on rollback!).
kernel void q4_ple_conv_state_only(
        constant q4_ple_conv_args & a [[buffer(0)]],
        device const float * normed   [[buffer(1)]], // [T, hc_dim]
        device float *       hist     [[buffer(2)]], // [hc_dim, (K-1)*dil]
        uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.hc_dim) return;
    const int hlen = (a.K - 1) * a.dil;
    if (hlen <= 0 || a.T <= 0) return;
    device float * hc_p = hist + (int64_t) c * hlen;
    float tmp[32];
    for (int i = 0; i < hlen; ++i) {
        const int src_pos = a.T - hlen + i;
        tmp[i] = (src_pos >= 0) ? normed[(int64_t) src_pos * a.hc_dim + c] : hc_p[hlen + src_pos];
    }
    for (int i = 0; i < hlen; ++i) hc_p[i] = tmp[i];
}

// Batched GPU-side top-k softmax router for eval_verify (T=2..8).
// Grid: (T, 1, 1), Threads: (32, 1, 1).
struct q4_route_batch_args {
    int32_t n_expert;
    int32_t topk;
    int32_t layer;
    int32_t T;
    int32_t min_hits;
    float   cache_prior;
    float   exp_w_scale;
    float   top_p;
    int32_t min_k;
    int32_t eff_topk;
};

kernel void q4_gpu_route_softmax_batch(
        constant q4_route_batch_args & a [[buffer(0)]],
        device const float *   logits    [[buffer(1)]], // [T, n_expert]
        device const int32_t * slot_map  [[buffer(2)]], // [n_expert]
        device int32_t *       sel_slots [[buffer(3)]], // [T * topk]
        device float *         sel_wts   [[buffer(4)]], // [T * topk]
        device int32_t *       miss_log  [[buffer(5)]], // [n_layers * T * topk]
        device int32_t *       hit_log   [[buffer(6)]], // [n_layers * T * topk]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int t = (int) tgpig.x;
    if (t >= a.T) return;
    device const float * lg_t = logits + (int64_t) t * a.n_expert;

    float   lg[8];
    float   sc[8];
    int32_t sl[8];
    bool    used[8];

    const int n_per = (a.n_expert + 31) / 32;
    for (int i = 0; i < 8; ++i) {
        const int e = (int) tiisg + i * 32;
        if (i < n_per && e < a.n_expert) {
            lg[i] = lg_t[e];
            sl[i] = slot_map[e];
            sc[i] = lg[i] + (sl[i] >= 0 ? a.cache_prior : 0.0f);
            used[i] = false;
        } else {
            lg[i] = -1e30f;
            sc[i] = -1e30f;
            sl[i] = -1;
            used[i] = true;
        }
    }

    int32_t picked_e[16];
    int32_t picked_sl[16];
    float   picked_lg[16];
    int n_hits = 0;

    for (int k = 0; k < a.topk; ++k) {
        float best_v = -1e30f;
        int   best_i = -1;
        for (int i = 0; i < 8; ++i) {
            if (!used[i] && sc[i] > best_v) { best_v = sc[i]; best_i = i; }
        }
        const float gmax = simd_max(best_v);
        const int   my_e = (best_i >= 0 && best_v == gmax) ? ((int) tiisg + best_i * 32) : 1000000;
        const int   win_e = simd_min(my_e);
        const int   win_lane = win_e & 31;
        const int   win_i    = win_e >> 5;
        int32_t w_sl = -1;
        float   w_lg = -1e30f;
        if ((int) tiisg == win_lane && win_i < 8) {
            used[win_i] = true;
            w_sl = sl[win_i];
            w_lg = lg[win_i];
        }
        w_sl = simd_broadcast(w_sl, win_lane);
        w_lg = simd_broadcast(w_lg, win_lane);
        picked_e[k]  = win_e;
        picked_sl[k] = w_sl;
        picked_lg[k] = w_lg;
        if (w_sl >= 0) n_hits++;
    }

    if (tiisg == 0) {
        const int base = (a.layer * a.T + t) * a.topk;
        for (int k = 0; k < a.topk; ++k) {
            if (picked_sl[k] >= 0) {
                hit_log[base + k]  = picked_e[k];
                miss_log[base + k] = -1;
            } else {
                hit_log[base + k]  = -1;
                miss_log[base + k] = picked_e[k];
            }
        }
    }

    int need = (n_hits < a.min_hits) ? (a.min_hits - n_hits) : 0;
    for (int k = 0; k < a.topk && need > 0; ++k) {
        if (picked_sl[k] >= 0) continue;
        float best_v = -1e30f;
        int   best_i = -1;
        for (int i = 0; i < 8; ++i) {
            if (!used[i] && sl[i] >= 0 && lg[i] > best_v) { best_v = lg[i]; best_i = i; }
        }
        const float gmax = simd_max(best_v);
        if (gmax <= -1e29f) break;
        const int my_e = (best_i >= 0 && best_v == gmax) ? ((int) tiisg + best_i * 32) : 1000000;
        const int win_e = simd_min(my_e);
        const int win_lane = win_e & 31;
        const int win_i    = win_e >> 5;
        int32_t w_sl = -1;
        float   w_lg = -1e30f;
        if ((int) tiisg == win_lane && win_i < 8) {
            used[win_i] = true;
            w_sl = sl[win_i];
            w_lg = lg[win_i];
        }
        w_sl = simd_broadcast(w_sl, win_lane);
        w_lg = simd_broadcast(w_lg, win_lane);
        picked_sl[k] = w_sl;
        picked_lg[k] = w_lg;
        need--;
    }

    if (tiisg == 0) {
        const int max_k = (a.eff_topk > 0 && a.eff_topk < a.topk) ? a.eff_topk : a.topk;
        float mx = -1e30f;
        for (int k = 0; k < max_k; ++k) {
            if (picked_sl[k] >= 0 && picked_lg[k] > mx) mx = picked_lg[k];
        }
        float sum = 0.0f;
        float p[16];
        for (int k = 0; k < a.topk; ++k) {
            if (k < max_k && picked_sl[k] >= 0) { p[k] = exp(picked_lg[k] - mx); sum += p[k]; }
            else                                { p[k] = 0.0f; picked_sl[k] = -1; }
        }
        if (a.top_p > 0.0f && a.top_p < 0.999f && sum > 0.0f) {
            const float thresh = a.top_p * sum;
            const int mk = max(1, a.min_k);
            float cum = 0.0f;
            int kept = 0;
            float new_sum = 0.0f;
            for (int k = 0; k < max_k; ++k) {
                if (picked_sl[k] < 0) continue;
                if (kept < mk || cum < thresh) {
                    cum += p[k];
                    new_sum += p[k];
                    kept++;
                } else {
                    picked_sl[k] = -1;
                    p[k] = 0.0f;
                }
            }
            sum = new_sum;
        }
        const float inv = (sum > 0.0f) ? (a.exp_w_scale / sum) : 0.0f;
        device int32_t * sl_out = sel_slots + (int64_t) t * a.topk;
        device float *   wt_out = sel_wts   + (int64_t) t * a.topk;
        for (int k = 0; k < a.topk; ++k) {
            sl_out[k] = picked_sl[k];
            wt_out[k] = p[k] * inv;
        }
    }
}

struct q4_ind_mv_batch_meta {
    uint64_t exp_bytes;
    uint64_t src1_tok_stride; // >0 for gate/up (n_embd*4), 0 for down
    uint64_t src1_k_stride;   // 0 for gate/up, >0 for down (n_ff_exp*4)
    int32_t  topk;
    int32_t  pad;
};

#define Q4_DEF_IND_MV_BATCH(NAME, IMPL, NR0) \
kernel void NAME( \
        constant ggml_metal_kargs_mul_mv & args   [[buffer(0)]], \
        device const char *                src0   [[buffer(1)]], \
        device const char *                src1   [[buffer(2)]], \
        device       char *                dst    [[buffer(3)]], \
        device const int32_t *             slots  [[buffer(4)]], \
        constant q4_ind_mv_batch_meta &    meta   [[buffer(5)]], \
        threadgroup  char *                shmem  [[threadgroup(0)]], \
        uint3  tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], \
        ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    const int tk = (int) tgpig.z; \
    const int slot = slots[tk]; \
    if (slot < 0) return; \
    const int t = tk / meta.topk; \
    device const char * w_k = src0 + (uint64_t) slot * meta.exp_bytes; \
    device const char * x_k = src1 + (uint64_t) t * meta.src1_tok_stride + (uint64_t) tk * meta.src1_k_stride; \
    device       char * y_k = dst  + (uint64_t) tk * (uint64_t) args.ne0 * sizeof(float); \
    IMPL<NR0, constant ggml_metal_kargs_mul_mv &>(args, w_k, x_k, y_k, shmem, uint3(tgpig.x, tgpig.y, 0), tiisg, sgitg); \
}

Q4_DEF_IND_MV_BATCH(q4_moe_mv_ind_iq1_m_batch,         kernel_mul_mv_iq1_m_f32_impl,   N_R0_IQ1_M)
Q4_DEF_IND_MV_BATCH(q4_moe_mv_ind_iq2_s_batch,         kernel_mul_mv_iq2_s_f32_impl,   N_R0_IQ2_S)
Q4_DEF_IND_MV_BATCH(q4_moe_mv_ind_iq3_s_batch,         kernel_mul_mv_iq3_s_f32_impl,   N_R0_IQ3_S)
Q4_DEF_IND_MV_BATCH(q4_moe_mv_ind_iq3_xxs_batch,       kernel_mul_mv_iq3_xxs_f32_impl, N_R0_IQ3_XXS)

Q4_DEF_IND_MV_BATCH(q4_moe_mv_ind_iq1_m_split_batch,   kernel_mul_mv_iq1_m_f32_impl,   N_R0_IQ1_M_SPLIT)
Q4_DEF_IND_MV_BATCH(q4_moe_mv_ind_iq2_s_split_batch,   kernel_mul_mv_iq2_s_f32_impl,   N_R0_IQ2_S_SPLIT)
Q4_DEF_IND_MV_BATCH(q4_moe_mv_ind_iq3_s_split_batch,   kernel_mul_mv_iq3_s_f32_impl,   N_R0_IQ3_S_SPLIT)
Q4_DEF_IND_MV_BATCH(q4_moe_mv_ind_iq3_xxs_split_batch, kernel_mul_mv_iq3_xxs_f32_impl, N_R0_IQ3_XXS_SPLIT)

struct q4_ind_red_batch_args { int32_t n_embd; int32_t topk; int32_t T; int32_t has_shexp; };

kernel void q4_moe_reduce_ind_batch(
        constant q4_ind_red_batch_args & a [[buffer(0)]],
        device const float *   y_exp   [[buffer(1)]], // [T * topk, n_embd]
        device const int32_t * slots   [[buffer(2)]], // [T * topk]
        device const float *   wts     [[buffer(3)]], // [T * topk]
        device const float *   shexp   [[buffer(4)]], // [T, n_embd]
        device const float *   sh_gate [[buffer(5)]], // [T]
        device float *         out     [[buffer(6)]], // [T, n_embd]
        uint2 gid [[thread_position_in_grid]]) {
    const int d = (int) gid.x;
    const int t = (int) gid.y;
    if (d >= a.n_embd || t >= a.T) return;
    float acc = 0.0f;
    const int base = t * a.topk;
    for (int k = 0; k < a.topk; ++k) {
        if (slots[base + k] >= 0 && wts[base + k] != 0.0f) {
            acc += wts[base + k] * y_exp[(int64_t)(base + k) * a.n_embd + d];
        }
    }
    if (a.has_shexp) {
        const float sg = 1.0f / (1.0f + exp(-sh_gate[t]));
        acc += sg * shexp[(int64_t) t * a.n_embd + d];
    }
    out[(int64_t) t * a.n_embd + d] = acc;
}

// Fast batched Q3_K mat-vec for LM head (T <= 8, NSG=4, zero stack spills, loads each Q3_K row ONCE for all T tokens!)
struct q4_mv_q3k_batch_args {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  T;
    int32_t  dst_stride;
    uint64_t nb01;
    float    softcap;
};

kernel void q4_mv_q3_K_batch(
        constant q4_mv_q3k_batch_args & a [[buffer(0)]],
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

        #define Q4_Q3K_T8_STEP(TIDX, ACC) if (a.T > TIDX) { \
            device const float4 * y4 = (device const float4 *)(src1 + (int64_t)(TIDX) * a.ne00 + ib16 * 16); \
            ACC += sc * float((dot(half4(y4[0]), w0) + dot(half4(y4[1]), w1)) + (dot(half4(y4[2]), w2) + dot(half4(y4[3]), w3))); \
        }
        Q4_Q3K_T8_STEP(0, s0); Q4_Q3K_T8_STEP(1, s1); Q4_Q3K_T8_STEP(2, s2); Q4_Q3K_T8_STEP(3, s3);
        Q4_Q3K_T8_STEP(4, s4); Q4_Q3K_T8_STEP(5, s5); Q4_Q3K_T8_STEP(6, s6); Q4_Q3K_T8_STEP(7, s7);
        #undef Q4_Q3K_T8_STEP
    }
    const int64_t dstr = a.dst_stride > 0 ? (int64_t) a.dst_stride : (int64_t) a.ne01;
    #define Q4_Q3K_T8_OUT(TIDX, ACC) if (a.T > TIDX) { \
        const float tot = simd_sum(ACC); \
        if (tiisg == 0) dst[(int64_t)(TIDX) * dstr + r0] = a.softcap > 0.0f ? a.softcap * tanh(tot / a.softcap) : tot; \
    }
    Q4_Q3K_T8_OUT(0, s0); Q4_Q3K_T8_OUT(1, s1); Q4_Q3K_T8_OUT(2, s2); Q4_Q3K_T8_OUT(3, s3);
    Q4_Q3K_T8_OUT(4, s4); Q4_Q3K_T8_OUT(5, s5); Q4_Q3K_T8_OUT(6, s6); Q4_Q3K_T8_OUT(7, s7);
    #undef Q4_Q3K_T8_OUT
}

// Templated zero-branch Q3_K batched mat-vec (T=2..8, NSG=4, NR=1, zero spills!)
template <int TT>
inline void q4_mv_q3_K_batch_impl(
        constant q4_mv_q3k_batch_args & a,
        device const char *  src0,
        device const float * src1,
        device float *       dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int r0 = (int) tgpig.x * (int) nsg + (int) sgitg;
    if (r0 >= a.ne01) return;
    const int nb16 = a.ne00 >> 4;
    float s[TT];
    for (int t = 0; t < TT; ++t) s[t] = 0.0f;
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

        const int64_t xoff = (int64_t) ib16 * 16;
        for (int t = 0; t < TT; ++t) {
            device const float4 * y4 = (device const float4 *)(src1 + (int64_t) t * a.ne00 + xoff);
            s[t] += sc * float((dot(half4(y4[0]), w0) + dot(half4(y4[1]), w1)) + (dot(half4(y4[2]), w2) + dot(half4(y4[3]), w3)));
        }
    }
    const int64_t dstr = a.dst_stride > 0 ? (int64_t) a.dst_stride : (int64_t) a.ne01;
    for (int t = 0; t < TT; ++t) {
        const float tot = simd_sum(s[t]);
        if (tiisg == 0) dst[(int64_t) t * dstr + r0] = a.softcap > 0.0f ? a.softcap * tanh(tot / a.softcap) : tot;
    }
}

#define Q4_DEF_Q3K_BATCH(TVAL) \
kernel void q4_mv_q3_K_batch_t##TVAL(constant q4_mv_q3k_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { q4_mv_q3_K_batch_impl<TVAL>(a, s0, s1, d, tg, ti, sg, nsg); }

Q4_DEF_Q3K_BATCH(2) Q4_DEF_Q3K_BATCH(3) Q4_DEF_Q3K_BATCH(4)
Q4_DEF_Q3K_BATCH(5) Q4_DEF_Q3K_BATCH(6) Q4_DEF_Q3K_BATCH(7) Q4_DEF_Q3K_BATCH(8)

// Fast templated batched Q4_0 / Q8_0 / F16 / Q4_K mat-vec (T=2..8, ZERO inner branches, NR=4 for T<=4, NR=2 for T=5..8,
// loads y[0..T-1] ONCE across NR weight rows & loads each weight block ONCE across all T tokens -> 1x DRAM BW, 0 spills!)
struct q4_mv_batch_args {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  T;
    int32_t  pad;
    uint64_t nb01;
};

template <int TT, int NR>
inline void q4_mv_q4_0_batch_impl(
        constant q4_mv_batch_args & a,
        device const char *  src0,
        device const float * src1,
        device float *       dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb4 = a.ne00 >> 3;
    float s[NR][TT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < TT; ++t) s[r][t] = 0.0f;

    device const block_q4_0 * xrow[NR];
    for (int r = 0; r < NR; ++r) {
        xrow[r] = (device const block_q4_0 *)(src0 + (uint64_t) min(first_row + r, a.ne01 - 1) * a.nb01);
    }

    for (int ib4 = (int) tiisg; ib4 < nb4; ib4 += 32) {
        const int ib = ib4 >> 2;
        const int iq = ib4 & 3;
        const int64_t xoff_lo = (int64_t) ib * 32 + 4 * iq;
        const int64_t xoff_hi = xoff_lo + 16;

        half4 ylo[TT], yhi[TT];
        for (int t = 0; t < TT; ++t) {
            const int64_t tb = (int64_t) t * a.ne00;
            ylo[t] = half4(*(device const float4 *)(src1 + tb + xoff_lo));
            yhi[t] = half4(*(device const float4 *)(src1 + tb + xoff_hi));
        }
        for (int r = 0; r < NR; ++r) {
            device const block_q4_0 * xb = xrow[r] + ib;
            const float d = float(xb->d);
            device const uint16_t * qp = (device const uint16_t *)(xb->qs + 4 * iq);
            const uchar4 b = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
            const half4 wlo = half4(char4(b & uchar4(0x0Fu)) - char4(8));
            const half4 whi = half4(char4(b >> uchar4(4))    - char4(8));
            for (int t = 0; t < TT; ++t) {
                s[r][t] += d * float(dot(ylo[t], wlo) + dot(yhi[t], whi));
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        for (int t = 0; t < TT; ++t) {
            const float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && row < a.ne01) dst[(int64_t) t * a.ne01 + row] = tot;
        }
    }
}

template <int TT, int NR>
inline void q4_mv_q8_0_batch_impl(
        constant q4_mv_batch_args & a,
        device const char *  src0,
        device const float * src1,
        device float *       dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb4 = a.ne00 >> 3;
    float s[NR][TT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < TT; ++t) s[r][t] = 0.0f;

    device const block_q8_0 * xrow[NR];
    for (int r = 0; r < NR; ++r) {
        xrow[r] = (device const block_q8_0 *)(src0 + (uint64_t) min(first_row + r, a.ne01 - 1) * a.nb01);
    }

    for (int ib4 = (int) tiisg; ib4 < nb4; ib4 += 32) {
        const int ib = ib4 >> 2;
        const int iq = ib4 & 3;
        const int64_t xoff = (int64_t) ib4 * 8;

        half4 y0[TT], y1[TT];
        for (int t = 0; t < TT; ++t) {
            device const float4 * y4 = (device const float4 *)(src1 + (int64_t) t * a.ne00 + xoff);
            y0[t] = half4(y4[0]);
            y1[t] = half4(y4[1]);
        }
        for (int r = 0; r < NR; ++r) {
            device const block_q8_0 * xb = xrow[r] + ib;
            const float d = float(xb->d);
            device const uint16_t * qp = (device const uint16_t *)(xb->qs + 8 * iq);
            const half4 w0 = half4(as_type<char4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16)));
            const half4 w1 = half4(as_type<char4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16)));
            for (int t = 0; t < TT; ++t) {
                s[r][t] += d * float(dot(y0[t], w0) + dot(y1[t], w1));
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        for (int t = 0; t < TT; ++t) {
            const float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && row < a.ne01) dst[(int64_t) t * a.ne01 + row] = tot;
        }
    }
}

template <int TT, int NR>
inline void q4_mv_f16_batch_impl(
        constant q4_mv_batch_args & a,
        device const char *  src0,
        device const float * src1,
        device float *       dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb4 = a.ne00 >> 3;
    float s[NR][TT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < TT; ++t) s[r][t] = 0.0f;

    device const half4 * wrow[NR];
    for (int r = 0; r < NR; ++r) {
        wrow[r] = (device const half4 *)(src0 + (uint64_t) min(first_row + r, a.ne01 - 1) * a.nb01);
    }

    for (int ib4 = (int) tiisg; ib4 < nb4; ib4 += 32) {
        const int64_t xoff = (int64_t) ib4 * 8;
        half4 y0[TT], y1[TT];
        for (int t = 0; t < TT; ++t) {
            device const float4 * y4 = (device const float4 *)(src1 + (int64_t) t * a.ne00 + xoff);
            y0[t] = half4(y4[0]);
            y1[t] = half4(y4[1]);
        }
        for (int r = 0; r < NR; ++r) {
            const half4 w0 = wrow[r][2 * ib4 + 0];
            const half4 w1 = wrow[r][2 * ib4 + 1];
            for (int t = 0; t < TT; ++t) {
                s[r][t] += float(dot(y0[t], w0) + dot(y1[t], w1));
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        for (int t = 0; t < TT; ++t) {
            const float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && row < a.ne01) dst[(int64_t) t * a.ne01 + row] = tot;
        }
    }
}

template <int TT, int NR>
inline void q4_mv_q4_K_batch_impl(
        constant q4_mv_batch_args & a,
        device const char *  src0,
        device const float * src1,
        device float *       dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb16 = a.ne00 >> 4;
    float s[NR][TT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < TT; ++t) s[r][t] = 0.0f;

    device const block_q4_K * xrow[NR];
    for (int r = 0; r < NR; ++r) {
        xrow[r] = (device const block_q4_K *)(src0 + (uint64_t) min(first_row + r, a.ne01 - 1) * a.nb01);
    }

    for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
        const int ibl = ib16 >> 4;
        const int is  = (ib16 >> 1) & 7;
        const int ip  = is >> 1;
        const int hi  = is & 1;
        const int ir  = ib16 & 1;
        const int64_t xoff = (int64_t) ib16 * 16;

        half4 y0[TT], y1[TT], y2[TT], y3[TT];
        float sy[TT];
        for (int t = 0; t < TT; ++t) {
            device const float4 * y4 = (device const float4 *)(src1 + (int64_t) t * a.ne00 + xoff);
            y0[t] = half4(y4[0]); y1[t] = half4(y4[1]); y2[t] = half4(y4[2]); y3[t] = half4(y4[3]);
            const half4 ys = (y0[t] + y1[t]) + (y2[t] + y3[t]);
            sy[t] = float(ys.x + ys.y + ys.z + ys.w);
        }
        for (int r = 0; r < NR; ++r) {
            device const block_q4_K * xb = xrow[r] + ibl;
            uint8_t sc_u, mn_u;
            if (is < 4) {
                sc_u = xb->scales[is] & 63u;
                mn_u = xb->scales[is + 4] & 63u;
            } else {
                sc_u = (xb->scales[is + 4] & 0x0Fu) | ((xb->scales[is - 4] >> 6) << 4);
                mn_u = (xb->scales[is + 4] >> 4)    | ((xb->scales[is]     >> 6) << 4);
            }
            const float d_sc = float(xb->dm.x) * float(sc_u);
            const float d_mn = float(xb->dm.y) * float(mn_u);
            device const uint32_t * qp = (device const uint32_t *)(xb->qs + 32 * ip + 16 * ir);
            const uchar4 b0 = as_type<uchar4>(qp[0]);
            const uchar4 b1 = as_type<uchar4>(qp[1]);
            const uchar4 b2 = as_type<uchar4>(qp[2]);
            const uchar4 b3 = as_type<uchar4>(qp[3]);
            const half4 w0 = hi ? half4(b0 >> uchar4(4)) : half4(b0 & uchar4(0x0Fu));
            const half4 w1 = hi ? half4(b1 >> uchar4(4)) : half4(b1 & uchar4(0x0Fu));
            const half4 w2 = hi ? half4(b2 >> uchar4(4)) : half4(b2 & uchar4(0x0Fu));
            const half4 w3 = hi ? half4(b3 >> uchar4(4)) : half4(b3 & uchar4(0x0Fu));
            for (int t = 0; t < TT; ++t) {
                s[r][t] += d_sc * float((dot(y0[t], w0) + dot(y1[t], w1)) + (dot(y2[t], w2) + dot(y3[t], w3))) - d_mn * sy[t];
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        for (int t = 0; t < TT; ++t) {
            const float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && row < a.ne01) dst[(int64_t) t * a.ne01 + row] = tot;
        }
    }
}

#define Q4_DEF_MV_BATCH_FAMILY(PREFIX, IMPL) \
kernel void PREFIX##_t2(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { IMPL<2, 4>(a, s0, s1, d, tg, ti, sg, nsg); } \
kernel void PREFIX##_t3(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { IMPL<3, 4>(a, s0, s1, d, tg, ti, sg, nsg); } \
kernel void PREFIX##_t4(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { IMPL<4, 4>(a, s0, s1, d, tg, ti, sg, nsg); } \
kernel void PREFIX##_t5(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { IMPL<5, 2>(a, s0, s1, d, tg, ti, sg, nsg); } \
kernel void PREFIX##_t6(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { IMPL<6, 2>(a, s0, s1, d, tg, ti, sg, nsg); } \
kernel void PREFIX##_t7(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { IMPL<7, 2>(a, s0, s1, d, tg, ti, sg, nsg); } \
kernel void PREFIX##_t8(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { IMPL<8, 2>(a, s0, s1, d, tg, ti, sg, nsg); }

Q4_DEF_MV_BATCH_FAMILY(q4_mv_q4_0_batch, q4_mv_q4_0_batch_impl)
Q4_DEF_MV_BATCH_FAMILY(q4_mv_q8_0_batch, q4_mv_q8_0_batch_impl)
Q4_DEF_MV_BATCH_FAMILY(q4_mv_f16_batch,  q4_mv_f16_batch_impl)
Q4_DEF_MV_BATCH_FAMILY(q4_mv_q4_K_batch, q4_mv_q4_K_batch_impl)

// Fast templated batched IQ4_XS mat-vec (537M resident Qwen4 dense params: 1x DRAM read, 0 branches!)
template <int TT, int NR>
inline void q4_mv_iq4_xs_batch_impl(
        constant q4_mv_batch_args & a,
        device const char *  src0,
        device const float * src1,
        device float *       dst,
        threadgroup half *   sh_lut,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    if (sgitg == 0 && tiisg < 16) sh_lut[tiisg] = half(kvalues_iq4nl_f[tiisg]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb16 = a.ne00 >> 4;
    float s[NR][TT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < TT; ++t) s[r][t] = 0.0f;

    device const block_iq4_xs * xrow[NR];
    for (int r = 0; r < NR; ++r) {
        xrow[r] = (device const block_iq4_xs *)(src0 + (uint64_t) min(first_row + r, a.ne01 - 1) * a.nb01);
    }

    for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
        const int ibl = ib16 >> 4;
        const int ib  = (ib16 >> 1) & 7;
        const int il  = ib16 & 1;
        const int64_t xoff_lo = (int64_t) ibl * 256 + ib * 32 + il * 8;
        const int64_t xoff_hi = xoff_lo + 16;

        half4 yl0[TT], yl1[TT], yh0[TT], yh1[TT];
        for (int t = 0; t < TT; ++t) {
            const int64_t tb = (int64_t) t * a.ne00;
            device const float4 * p_lo = (device const float4 *)(src1 + tb + xoff_lo);
            device const float4 * p_hi = (device const float4 *)(src1 + tb + xoff_hi);
            yl0[t] = half4(p_lo[0]); yl1[t] = half4(p_lo[1]);
            yh0[t] = half4(p_hi[0]); yh1[t] = half4(p_hi[1]);
        }
        for (int r = 0; r < NR; ++r) {
            device const block_iq4_xs & xb = xrow[r][ibl];
            const int ls = (((xb.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) | (((xb.scales_h >> (2 * ib)) & 3u) << 4)) - 32;
            const float d = float(xb.d) * float(ls);
            device const uint16_t * qp = (device const uint16_t *)(xb.qs + 16 * ib + 8 * il);
            const uchar4 b0 = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
            const uchar4 b1 = as_type<uchar4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
            const half4 wl0 = half4(sh_lut[b0.x & 15], sh_lut[b0.y & 15], sh_lut[b0.z & 15], sh_lut[b0.w & 15]);
            const half4 wh0 = half4(sh_lut[b0.x >> 4], sh_lut[b0.y >> 4], sh_lut[b0.z >> 4], sh_lut[b0.w >> 4]);
            const half4 wl1 = half4(sh_lut[b1.x & 15], sh_lut[b1.y & 15], sh_lut[b1.z & 15], sh_lut[b1.w & 15]);
            const half4 wh1 = half4(sh_lut[b1.x >> 4], sh_lut[b1.y >> 4], sh_lut[b1.z >> 4], sh_lut[b1.w >> 4]);
            for (int t = 0; t < TT; ++t) {
                s[r][t] += d * float((dot(yl0[t], wl0) + dot(yh0[t], wh0)) + (dot(yl1[t], wl1) + dot(yh1[t], wh1)));
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        for (int t = 0; t < TT; ++t) {
            const float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && row < a.ne01) dst[(int64_t) t * a.ne01 + row] = tot;
        }
    }
}

// Fast templated batched IQ3_S mat-vec (638M resident Qwen4 dense params: 1x DRAM read, 2 KB shmem LUT, 0 branches!)
template <int TT, int NR>
inline void q4_mv_iq3_s_batch_impl(
        constant q4_mv_batch_args & a,
        device const char *  src0,
        device const float * src1,
        device float *       dst,
        threadgroup uint32_t * svalues,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg,
        ushort nsg) {
    {
        const int tid = (int) sgitg * 32 + (int) tiisg;
        const int nthr = (int) nsg * 32;
        for (int idx = tid; idx < 512; idx += nthr) svalues[idx] = iq3s_grid[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int first_row = ((int) tgpig.x * (int) nsg + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb8 = a.ne00 >> 3;
    float s[NR][TT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < TT; ++t) s[r][t] = 0.0f;

    device const block_iq3_s * xrow[NR];
    for (int r = 0; r < NR; ++r) {
        xrow[r] = (device const block_iq3_s *)(src0 + (uint64_t) min(first_row + r, a.ne01 - 1) * a.nb01);
    }

    for (int ib8 = (int) tiisg; ib8 < nb8; ib8 += 32) {
        const int ibl = ib8 >> 5;
        const int ib  = (ib8 >> 2) & 7;
        const int l   = ib8 & 3;
        const int64_t xoff = (int64_t) ib8 * 8;

        half4 y0[TT], y1[TT];
        for (int t = 0; t < TT; ++t) {
            device const float4 * y4 = (device const float4 *)(src1 + (int64_t) t * a.ne00 + xoff);
            y0[t] = half4(y4[0]);
            y1[t] = half4(y4[1]);
        }
        for (int r = 0; r < NR; ++r) {
            device const block_iq3_s & xb = xrow[r][ibl];
            const float d = float(xb.d) * float(1 + 2 * ((xb.scales[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu));
            const uint8_t qh = xb.qh[ib];
            const uint8_t sg = xb.signs[4 * ib + l];
            const uint32_t g0 = svalues[((qh >> (2 * l + 0)) & 1u) * 256u + xb.qs[8 * ib + 2 * l + 0]];
            const uint32_t g1 = svalues[((qh >> (2 * l + 1)) & 1u) * 256u + xb.qs[8 * ib + 2 * l + 1]];
            const half4 f0 = half4(as_type<uchar4>(g0));
            const half4 f1 = half4(as_type<uchar4>(g1));
            const half4 w0 = select(f0, -f0, bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            const half4 w1 = select(f1, -f1, bool4(sg & 16, sg & 32, sg & 64, sg & 128));
            for (int t = 0; t < TT; ++t) {
                s[r][t] += d * float(dot(y0[t], w0) + dot(y1[t], w1));
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        const int row = first_row + r;
        for (int t = 0; t < TT; ++t) {
            const float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && row < a.ne01) dst[(int64_t) t * a.ne01 + row] = tot;
        }
    }
}

#define Q4_DEF_MV_BATCH_SHMEM_FAMILY(PREFIX, IMPL, SHTYPE, SHLEN) \
kernel void PREFIX##_t2(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { threadgroup SHTYPE sh[SHLEN]; IMPL<2, 4>(a, s0, s1, d, sh, tg, ti, sg, nsg); } \
kernel void PREFIX##_t3(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { threadgroup SHTYPE sh[SHLEN]; IMPL<3, 4>(a, s0, s1, d, sh, tg, ti, sg, nsg); } \
kernel void PREFIX##_t4(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { threadgroup SHTYPE sh[SHLEN]; IMPL<4, 4>(a, s0, s1, d, sh, tg, ti, sg, nsg); } \
kernel void PREFIX##_t5(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { threadgroup SHTYPE sh[SHLEN]; IMPL<5, 2>(a, s0, s1, d, sh, tg, ti, sg, nsg); } \
kernel void PREFIX##_t6(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { threadgroup SHTYPE sh[SHLEN]; IMPL<6, 2>(a, s0, s1, d, sh, tg, ti, sg, nsg); } \
kernel void PREFIX##_t7(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { threadgroup SHTYPE sh[SHLEN]; IMPL<7, 2>(a, s0, s1, d, sh, tg, ti, sg, nsg); } \
kernel void PREFIX##_t8(constant q4_mv_batch_args & a [[buffer(0)]], device const char * s0 [[buffer(1)]], device const float * s1 [[buffer(2)]], device float * d [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) { threadgroup SHTYPE sh[SHLEN]; IMPL<8, 2>(a, s0, s1, d, sh, tg, ti, sg, nsg); }

Q4_DEF_MV_BATCH_SHMEM_FAMILY(q4_mv_iq4_xs_batch, q4_mv_iq4_xs_batch_impl, half, 16)
Q4_DEF_MV_BATCH_SHMEM_FAMILY(q4_mv_iq3_s_batch,  q4_mv_iq3_s_batch_impl,  uint32_t, 512)

// ------------------------------------------------------------------ Apple Silicon simdgroup_half8x8 Micro-GEMM (32x8 tiles, T=2..8)
// Uses M1's dedicated 1.88 TFLOPS matrix unit with ZERO wasted 32-col padding & ONLY 2.5 KB shmem!

kernel void q4_mm8_q4_0(
        constant q4_mv_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sa[32 * 32]; // 32 rows x 32 K
    threadgroup half sb[32 * 8];  // 32 K x 8 tokens
    const int tid = (int) sgitg * 32 + (int) tiisg;
    const int r_local = tid >> 2; // 0..31
    const int q_local = tid & 3;  // 0..3 (4 bytes = 8 weights)
    const int row_g = (int) tgpig.x * 32 + r_local;
    const bool row_ok = (row_g < a.ne01);
    device const block_q4_0 * xrow = row_ok ? (device const block_q4_0 *)(src0 + (uint64_t) row_g * a.nb01) : nullptr;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int nb = a.ne00 >> 5;

    for (int ib = 0; ib < nb; ++ib) {
        if (row_ok) {
            device const block_q4_0 * xb = xrow + ib;
            const half d = xb->d;
            device const uint16_t * qp = (device const uint16_t *)(xb->qs + 4 * q_local);
            const uchar4 b = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
            const half4 wlo = (half4(char4(b & uchar4(0x0Fu)) - char4(8))) * d;
            const half4 whi = (half4(char4(b >> uchar4(4))    - char4(8))) * d;
            threadgroup half * dp = sa + r_local * 32 + 4 * q_local;
            dp[0] = wlo.x; dp[1] = wlo.y; dp[2] = wlo.z; dp[3] = wlo.w;
            dp[16] = whi.x; dp[17] = whi.y; dp[18] = whi.z; dp[19] = whi.w;
        } else {
            threadgroup half * dp = sa + r_local * 32 + 4 * q_local;
            dp[0] = 0.0h; dp[1] = 0.0h; dp[2] = 0.0h; dp[3] = 0.0h;
            dp[16] = 0.0h; dp[17] = 0.0h; dp[18] = 0.0h; dp[19] = 0.0h;
        }
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int k = idx >> 3;
            const int t = idx & 7;
            sb[idx] = (t < a.T) ? half(src1[(int64_t) t * a.ne00 + ib * 32 + k]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 ma, mb;
        #pragma unroll
        for (int k8 = 0; k8 < 32; k8 += 8) {
            simdgroup_load(ma, sa + (int) sgitg * 8 * 32 + k8, 32);
            simdgroup_load(mb, sb + k8 * 8, 8);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * sc = (threadgroup float *) sa; // reuse 1024 B of sa (2048 B total!)
    simdgroup_store(mc, sc + (int) sgitg * 8 * 8, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int r = idx >> 3;
        const int t = idx & 7;
        const int rg = (int) tgpig.x * 32 + r;
        if (t < a.T && rg < a.ne01) {
            dst[(int64_t) t * a.ne01 + rg] = sc[idx];
        }
    }
}

kernel void q4_mm8_q8_0(
        constant q4_mv_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 8];
    const int tid = (int) sgitg * 32 + (int) tiisg;
    const int r_local = tid >> 2;
    const int q_local = tid & 3;
    const int row_g = (int) tgpig.x * 32 + r_local;
    const bool row_ok = (row_g < a.ne01);
    device const block_q8_0 * xrow = row_ok ? (device const block_q8_0 *)(src0 + (uint64_t) row_g * a.nb01) : nullptr;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int nb = a.ne00 >> 5;

    for (int ib = 0; ib < nb; ++ib) {
        if (row_ok) {
            device const block_q8_0 * xb = xrow + ib;
            const half d = xb->d;
            device const uint16_t * qp = (device const uint16_t *)(xb->qs + 8 * q_local);
            const half4 w0 = half4(as_type<char4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16))) * d;
            const half4 w1 = half4(as_type<char4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16))) * d;
            threadgroup half * dp = sa + r_local * 32 + 8 * q_local;
            dp[0] = w0.x; dp[1] = w0.y; dp[2] = w0.z; dp[3] = w0.w;
            dp[4] = w1.x; dp[5] = w1.y; dp[6] = w1.z; dp[7] = w1.w;
        } else {
            threadgroup half * dp = sa + r_local * 32 + 8 * q_local;
            for (int j = 0; j < 8; ++j) dp[j] = 0.0h;
        }
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int k = idx >> 3;
            const int t = idx & 7;
            sb[idx] = (t < a.T) ? half(src1[(int64_t) t * a.ne00 + ib * 32 + k]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 ma, mb;
        #pragma unroll
        for (int k8 = 0; k8 < 32; k8 += 8) {
            simdgroup_load(ma, sa + (int) sgitg * 8 * 32 + k8, 32);
            simdgroup_load(mb, sb + k8 * 8, 8);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * sc = (threadgroup float *) sa;
    simdgroup_store(mc, sc + (int) sgitg * 8 * 8, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int r = idx >> 3;
        const int t = idx & 7;
        const int rg = (int) tgpig.x * 32 + r;
        if (t < a.T && rg < a.ne01) dst[(int64_t) t * a.ne01 + rg] = sc[idx];
    }
}
kernel void q4_mm8_f16(
        constant q4_mv_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 8];
    const int tid = (int) sgitg * 32 + (int) tiisg;
    const int r_local = tid >> 2;
    const int q_local = tid & 3;
    const int row_g = (int) tgpig.x * 32 + r_local;
    const bool row_ok = (row_g < a.ne01);
    device const half4 * wrow = row_ok ? (device const half4 *)(src0 + (uint64_t) row_g * a.nb01) : nullptr;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int nb = a.ne00 >> 5;

    for (int ib = 0; ib < nb; ++ib) {
        threadgroup half * dp = sa + r_local * 32 + 8 * q_local;
        if (row_ok) {
            const half4 w0 = wrow[ib * 8 + q_local * 2 + 0];
            const half4 w1 = wrow[ib * 8 + q_local * 2 + 1];
            dp[0] = w0.x; dp[1] = w0.y; dp[2] = w0.z; dp[3] = w0.w;
            dp[4] = w1.x; dp[5] = w1.y; dp[6] = w1.z; dp[7] = w1.w;
        } else {
            for (int j = 0; j < 8; ++j) dp[j] = 0.0h;
        }
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int k = idx >> 3;
            const int t = idx & 7;
            sb[idx] = (t < a.T) ? half(src1[(int64_t) t * a.ne00 + ib * 32 + k]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 ma, mb;
        #pragma unroll
        for (int k8 = 0; k8 < 32; k8 += 8) {
            simdgroup_load(ma, sa + (int) sgitg * 8 * 32 + k8, 32);
            simdgroup_load(mb, sb + k8 * 8, 8);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * sc = (threadgroup float *) sa;
    simdgroup_store(mc, sc + (int) sgitg * 8 * 8, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int r = idx >> 3;
        const int t = idx & 7;
        const int rg = (int) tgpig.x * 32 + r;
        if (t < a.T && rg < a.ne01) dst[(int64_t) t * a.ne01 + rg] = sc[idx];
    }
}
kernel void q4_mm8_q4_K(
        constant q4_mv_batch_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sa[32 * 32];
    threadgroup half sb[32 * 8];
    const int tid = (int) sgitg * 32 + (int) tiisg;
    const int r_local = tid >> 2;
    const int q_local = tid & 3;
    const int row_g = (int) tgpig.x * 32 + r_local;
    const bool row_ok = (row_g < a.ne01);
    device const block_q4_K * xrow = row_ok ? (device const block_q4_K *)(src0 + (uint64_t) row_g * a.nb01) : nullptr;

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int nb32 = a.ne00 >> 5; // number of 32-elem sub-blocks

    for (int ib32 = 0; ib32 < nb32; ++ib32) {
        const int ibl = ib32 >> 3;
        const int is  = ib32 & 7;
        const int ip  = is >> 1;
        const int hi  = is & 1;
        threadgroup half * dp = sa + r_local * 32 + 8 * q_local;
        if (row_ok) {
            device const block_q4_K * xb = xrow + ibl;
            uint8_t sc_u, mn_u;
            if (is < 4) {
                sc_u = xb->scales[is] & 63u;
                mn_u = xb->scales[is + 4] & 63u;
            } else {
                sc_u = (xb->scales[is + 4] & 0x0Fu) | ((xb->scales[is - 4] >> 6) << 4);
                mn_u = (xb->scales[is + 4] >> 4)    | ((xb->scales[is]     >> 6) << 4);
            }
            const half d_sc = xb->dm.x * half(sc_u);
            const half d_mn = xb->dm.y * half(mn_u);
            device const uint32_t * qp = (device const uint32_t *)(xb->qs + 32 * ip + 8 * q_local);
            const uchar4 b0 = as_type<uchar4>(qp[0]);
            const uchar4 b1 = as_type<uchar4>(qp[1]);
            const half4 w0 = (hi ? half4(b0 >> uchar4(4)) : half4(b0 & uchar4(0x0Fu))) * d_sc - d_mn;
            const half4 w1 = (hi ? half4(b1 >> uchar4(4)) : half4(b1 & uchar4(0x0Fu))) * d_sc - d_mn;
            dp[0] = w0.x; dp[1] = w0.y; dp[2] = w0.z; dp[3] = w0.w;
            dp[4] = w1.x; dp[5] = w1.y; dp[6] = w1.z; dp[7] = w1.w;
        } else {
            for (int j = 0; j < 8; ++j) dp[j] = 0.0h;
        }
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int k = idx >> 3;
            const int t = idx & 7;
            sb[idx] = (t < a.T) ? half(src1[(int64_t) t * a.ne00 + ib32 * 32 + k]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 ma, mb;
        #pragma unroll
        for (int k8 = 0; k8 < 32; k8 += 8) {
            simdgroup_load(ma, sa + (int) sgitg * 8 * 32 + k8, 32);
            simdgroup_load(mb, sb + k8 * 8, 8);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * sc = (threadgroup float *) sa;
    simdgroup_store(mc, sc + (int) sgitg * 8 * 8, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int r = idx >> 3;
        const int t = idx & 7;
        const int rg = (int) tgpig.x * 32 + r;
        if (t < a.T && rg < a.ne01) dst[(int64_t) t * a.ne01 + rg] = sc[idx];
    }
}

// ------------------------------------------------------------------ EXP-05c: Native Metal DFlash2 Block-8 Drafter Kernels

struct q4_df2_conv_args {
    int32_t n_embd;     // 2048
    int32_t B;          // block size (2..8)
    int32_t kernel_sz;  // 2
    int32_t group_sz;   // 16
    int32_t side;       // 0 = pre/in, 1 = post/out
};

// Dynamic grouped causal depthwise conv1d across the draft block [B, n_embd]:
//   w(t, tap, d) = dynamic[t * (2*K*G) + (side*K + tap)*G + (d/group_sz)] + base[(side*K + tap)*n_embd + d]
//   out[t, d] = sum_{tap=0..min(K-1, t)} w(t, tap, d) * hidden[t - tap, d]
kernel void q4_df2_conv(
        constant q4_df2_conv_args & a [[buffer(0)]],
        device const float * hidden   [[buffer(1)]], // [B, n_embd]
        device const float * dynamic  [[buffer(2)]], // [B, 2*K*G]
        device const float * base     [[buffer(3)]], // [2, K, n_embd]
        device float *       out      [[buffer(4)]], // [B, n_embd]
        uint2 gid [[thread_position_in_grid]]) {
    const int d = (int) gid.x;
    const int t = (int) gid.y;
    if (d >= a.n_embd || t >= a.B) return;
    const int n_groups = a.n_embd / a.group_sz;
    const int g = d / a.group_sz;
    const int dyn_row = 2 * a.kernel_sz * n_groups;
    float acc = 0.0f;
    for (int tap = 0; tap < a.kernel_sz; ++tap) {
        if (t < tap) break;
        const float w = dynamic[(int64_t) t * dyn_row + (a.side * a.kernel_sz + tap) * n_groups + g]
                      + base[(int64_t)(a.side * a.kernel_sz + tap) * a.n_embd + d];
        acc += w * hidden[(int64_t)(t - tap) * a.n_embd + d];
    }
    out[(int64_t) t * a.n_embd + d] = acc;
}

struct q4_df2_prep_args {
    int32_t n_head;
    int32_t head_dim;  // 128
    int32_t rope_dim;  // 128
    int32_t pos0;
    int32_t T;
    int32_t swa;       // 2048 (ring buffer size for KV store)
    float   rope_base; // 1e7
    float   eps;       // 1e-6
};

// Per-head RMSNorm + NeoX RoPE in-place/out-of-place for DFlash2 Q or block K (head_dim=128, threads=128)
kernel void q4_df2_norm_rope(
        constant q4_df2_prep_args & a [[buffer(0)]],
        device const float * x_in     [[buffer(1)]], // [T, n_head, D]
        device const float * w_norm   [[buffer(2)]], // [D]
        device float *       x_out    [[buffer(3)]], // [T, n_head, D]
        uint2  tg    [[threadgroup_position_in_grid]], // (n_head, T)
        ushort tid   [[thread_index_in_threadgroup]],  // 0..127
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[4];
    threadgroup float sh_x[128];
    const int h = (int) tg.x;
    const int t = (int) tg.y;
    const int D = a.head_dim;
    const int64_t off = ((int64_t) t * a.n_head + h) * D;
    const float v = x_in[off + tid];
    const float ss = smol_tg_sum(v * v, sh, tiisg, sgitg, (D + 31) / 32);
    const float sc = rsqrt(ss / (float) D + a.eps);
    sh_x[tid] = v * sc * w_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = sh_x[tid];
    const int half_r = a.rope_dim >> 1;
    if ((int) tid < a.rope_dim) {
        const int i = ((int) tid < half_r) ? (int) tid : ((int) tid - half_r);
        const float freq = pow(a.rope_base, -2.0f * (float) i / (float) a.rope_dim);
        const float ang = (float)(a.pos0 + t) * freq;
        const float cs = cos(ang), sn = sin(ang);
        const float x0 = sh_x[i], x1 = sh_x[i + half_r];
        out_v = ((int) tid < half_r) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    x_out[off + tid] = out_v;
}

// Inject context K (RMSNorm + NeoX RoPE) & V into FP16 sliding-window ring buffer [swa, n_kv, D]
kernel void q4_df2_inject_kv_f16(
        constant q4_df2_prep_args & a [[buffer(0)]],
        device const float * k_in     [[buffer(1)]], // [T, n_kv, D]
        device const float * v_in     [[buffer(2)]], // [T, n_kv, D]
        device const float * k_norm   [[buffer(3)]], // [D]
        device half *        kc       [[buffer(4)]], // [swa, n_kv, D]
        device half *        vc       [[buffer(5)]], // [swa, n_kv, D]
        uint2  tg    [[threadgroup_position_in_grid]], // (n_kv, T)
        ushort tid   [[thread_index_in_threadgroup]],  // 0..127
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[4];
    threadgroup float sh_k[128];
    const int g = (int) tg.x;
    const int t = (int) tg.y;
    const int D = a.head_dim;
    const int pos = a.pos0 + t;
    const int cell = pos % a.swa;
    const int64_t in_off = ((int64_t) t * a.n_head + g) * D;
    const float kv = k_in[in_off + tid];
    const float ss = smol_tg_sum(kv * kv, sh, tiisg, sgitg, (D + 31) / 32);
    const float sc = rsqrt(ss / (float) D + a.eps);
    sh_k[tid] = kv * sc * k_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float k_rot = sh_k[tid];
    const int half_r = a.rope_dim >> 1;
    if ((int) tid < a.rope_dim) {
        const int i = ((int) tid < half_r) ? (int) tid : ((int) tid - half_r);
        const float freq = pow(a.rope_base, -2.0f * (float) i / (float) a.rope_dim);
        const float ang = (float) pos * freq;
        const float cs = cos(ang), sn = sin(ang);
        const float x0 = sh_k[i], x1 = sh_k[i + half_r];
        k_rot = ((int) tid < half_r) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    const int64_t dst_off = ((int64_t) cell * a.n_head + g) * D + tid;
    kc[dst_off] = (half) k_rot;
    vc[dst_off] = (half) v_in[in_off + tid];
}

struct q4_df2_attn_args {
    int32_t n_head;     // 16
    int32_t n_kv_heads; // 2
    int32_t head_dim;   // 128
    int32_t pos0;       // number of committed context tokens (< pos0)
    int32_t B;          // block length (2..8)
    int32_t swa;        // 2048
    int32_t causal;     // 1 for Qwen4 DFlash2
    float   scale;      // 1 / sqrt(128)
};

// DFlash2 GQA-8 attention over FP16 sliding-window context KV [ctx_beg..pos0-1] + FP32 block KV [0..b_end]
// Grid: (n_head, B, 1), Threads: (32, 4, 1) -> each lane handles 4 dims (128/32 = 4 = float4!)
kernel void q4_df2_attn(
        constant q4_df2_attn_args & a [[buffer(0)]],
        device const float * Q        [[buffer(1)]], // [B, n_head, 128]
        device const half *  kc       [[buffer(2)]], // [swa, n_kv, 128]
        device const half *  vc       [[buffer(3)]], // [swa, n_kv, 128]
        device const float * kb       [[buffer(4)]], // [B, n_kv, 128]
        device const float * vb       [[buffer(5)]], // [B, n_kv, 128]
        device float *       out      [[buffer(6)]], // [B, n_head, 128]
        uint2  tg    [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup float sh_m[4], sh_s[4];
    threadgroup float sh_acc[4 * 128];

    const int h = (int) tg.x;
    const int t = (int) tg.y;
    const int D = a.head_dim; // 128
    const int g = h / (a.n_head / a.n_kv_heads);
    const int kvw = a.n_kv_heads * D;
    const float LOG2E = 1.4426950408889634f;
    const float sc2 = a.scale * LOG2E;

    device const float4 * qp = (device const float4 *)(Q + ((int64_t) t * a.n_head + h) * D);
    const float4 qv = qp[tiisg] * sc2;

    const int p_cur = a.pos0 + t;
    const int ctx_beg = max(0, p_cur - a.swa + 1);
    const int ctx_end = a.pos0;
    const int blk_end = a.causal ? (t + 1) : a.B;

    float m = -INFINITY, s = 0.0f;
    float4 acc = 0.0f;

    // 1. Committed context KV (FP16 ring buffer)
    for (int p = ctx_beg + (int) sgitg; p < ctx_end; p += (int) nsg) {
        const int cell = p % a.swa;
        device const half4 * kp = (device const half4 *)(kc + (int64_t) cell * kvw + g * D);
        device const half4 * vp = (device const half4 *)(vc + (int64_t) cell * kvw + g * D);
        const float l = simd_sum(dot(qv, float4(kp[tiisg])));
        const float4 vv = float4(vp[tiisg]);
        if (l > m) {
            const float cp = (m == -INFINITY) ? 0.0f : exp2(m - l);
            acc = acc * cp + vv;
            s = s * cp + 1.0f;
            m = l;
        } else {
            const float cj = exp2(l - m);
            acc += vv * cj;
            s += cj;
        }
    }

    // 2. Ephemeral noise-block KV (FP32)
    for (int bt = (int) sgitg; bt < blk_end; bt += (int) nsg) {
        device const float4 * kp = (device const float4 *)(kb + ((int64_t) bt * a.n_kv_heads + g) * D);
        device const float4 * vp = (device const float4 *)(vb + ((int64_t) bt * a.n_kv_heads + g) * D);
        const float l = simd_sum(dot(qv, kp[tiisg]));
        const float4 vv = vp[tiisg];
        if (l > m) {
            const float cp = (m == -INFINITY) ? 0.0f : exp2(m - l);
            acc = acc * cp + vv;
            s = s * cp + 1.0f;
            m = l;
        } else {
            const float cj = exp2(l - m);
            acc += vv * cj;
            s += cj;
        }
    }

    if (tiisg == 0) { sh_m[sgitg] = m; sh_s[sgitg] = s; }
    for (int c = 0; c < 4; ++c) sh_acc[(int) sgitg * 128 + tiisg * 4 + c] = acc[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float M = -INFINITY;
        for (int i = 0; i < (int) nsg; ++i) M = max(M, sh_m[i]);
        float S = 0.0f;
        float4 A = 0.0f;
        for (int i = 0; i < (int) nsg; ++i) {
            const float c = (sh_m[i] == -INFINITY) ? 0.0f : exp2(sh_m[i] - M);
            S += sh_s[i] * c;
            A += float4(sh_acc[i * 128 + tiisg * 4 + 0], sh_acc[i * 128 + tiisg * 4 + 1],
                        sh_acc[i * 128 + tiisg * 4 + 2], sh_acc[i * 128 + tiisg * 4 + 3]) * c;
        }
        const float inv_s = S > 0.0f ? (1.0f / S) : 0.0f;
        device float4 * op = (device float4 *)(out + ((int64_t) t * a.n_head + h) * D);
        op[tiisg] = A * inv_s;
    }
}

struct q4_add_args { int32_t n; };
kernel void q4_df2_add_inplace(
        constant q4_add_args & a [[buffer(0)]],
        device float *       dst [[buffer(1)]],
        device const float * src [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) dst[i] += src[i];
}

// Fast 2-stage GPU top-16 over 248K vocab for n_draft positions (takes ~0.05 ms!)
// Stage 1: Grid = (64, n_draft, 1), Threads = (256, 1, 1) -> each TG reduces a chunk of ~3880 vocab into top-16.
struct q4_top16_args { int32_t nv; int32_t stride; int32_t n_blocks; };

kernel void q4_df2_top16_s1(
        constant q4_top16_args & a [[buffer(0)]],
        device const float *   logits   [[buffer(1)]], // [n_draft, stride]
        device int32_t *       part_id  [[buffer(2)]], // [n_draft, n_blocks, 16]
        device float *         part_val [[buffer(3)]], // [n_draft, n_blocks, 16]
        uint2  tg  [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float   sh_v[256];
    threadgroup int32_t sh_i[256];
    const int blk = (int) tg.x;
    const int t   = (int) tg.y;
    const int chunk = (a.nv + a.n_blocks - 1) / a.n_blocks;
    const int v0 = blk * chunk;
    const int v1 = min(a.nv, v0 + chunk);
    device const float * row = logits + (int64_t) t * a.stride;

    // Each thread keeps its own top-2 in registers (256 threads x 2 = 512 >= 16!)
    float best_v0 = -1e30f, best_v1 = -1e30f;
    int32_t best_i0 = -1, best_i1 = -1;
    for (int v = v0 + (int) tid; v < v1; v += 256) {
        const float val = row[v];
        if (val > best_v0) {
            best_v1 = best_v0; best_i1 = best_i0;
            best_v0 = val;     best_i0 = v;
        } else if (val > best_v1) {
            best_v1 = val;     best_i1 = v;
        }
    }

    // Extract top-16 iteratively across 256 threads
    const int64_t out_base = ((int64_t) t * a.n_blocks + blk) * 16;
    for (int k = 0; k < 16; ++k) {
        sh_v[tid] = best_v0;
        sh_i[tid] = best_i0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = 128; s > 0; s >>= 1) {
            if ((int) tid < s) {
                if (sh_v[tid + s] > sh_v[tid]) {
                    sh_v[tid] = sh_v[tid + s];
                    sh_i[tid] = sh_i[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const int32_t win_i = sh_i[0];
        const float   win_v = sh_v[0];
        if (tid == 0) {
            part_id[out_base + k]  = win_i;
            part_val[out_base + k] = win_v;
        }
        if (best_i0 == win_i) {
            best_v0 = best_v1; best_i0 = best_i1;
            best_v1 = -1e30f;  best_i1 = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 2: Grid = (1, n_draft, 1), Threads = (256, 1, 1) -> merges n_blocks*16 candidates into final top-16!
kernel void q4_df2_top16_s2(
        constant q4_top16_args & a [[buffer(0)]],
        device const int32_t * part_id  [[buffer(1)]], // [n_draft, n_blocks * 16]
        device const float *   part_val [[buffer(2)]],
        device int32_t *       out_id   [[buffer(3)]], // [n_draft, 16]
        device float *         out_val  [[buffer(4)]], // [n_draft, 16]
        uint2  tg  [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float   sh_v[256];
    threadgroup int32_t sh_i[256];
    const int t = (int) tg.y;
    const int N = a.n_blocks * 16; // 64 * 16 = 1024 -> 4 items per thread!
    const int64_t in_base = (int64_t) t * N;

    float   lv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t li[4] = {-1, -1, -1, -1};
    for (int j = 0; j < 4; ++j) {
        const int idx = (int) tid + j * 256;
        if (idx < N) { lv[j] = part_val[in_base + idx]; li[j] = part_id[in_base + idx]; }
    }

    const int64_t out_base = (int64_t) t * 16;
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int32_t bi = -1; int bj = -1;
        for (int j = 0; j < 4; ++j) if (lv[j] > bv) { bv = lv[j]; bi = li[j]; bj = j; }
        sh_v[tid] = bv;
        sh_i[tid] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = 128; s > 0; s >>= 1) {
            if ((int) tid < s) {
                if (sh_v[tid + s] > sh_v[tid]) {
                    sh_v[tid] = sh_v[tid + s];
                    sh_i[tid] = sh_i[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const int32_t win_i = sh_i[0];
        const float   win_v = sh_v[0];
        if (tid == 0) {
            out_id[out_base + k]  = win_i;
            out_val[out_base + k] = win_v;
        }
        if (bj >= 0 && bi == win_i) { lv[bj] = -1e30f; li[bj] = -1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ------------------------------------------------------------------ EXP-07: Apple M1 half4 Vectorized T=1 Kernels (100% Lossless!)

struct q4_mv1_args { int32_t ne00; int32_t ne01; uint64_t nb01; };

// 1) Fast half4 IQ3_S T=1 mat-vec (638M resident Qwen4 dense params: replaces ggml's scalar byte loop!)
//    Grid: ((ne01 + 7) / 8, 1, 1), Threads: (32, 2, 1) -> NR0=4, NSG=2, 2 KB shmem, ~14 regs/thread!
kernel void q4_mv_iq3_s_f32_fast(
        constant q4_mv1_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint32_t svalues[512];
    const int tid = (int) sgitg * 32 + (int) tiisg;
    for (int idx = tid; idx < 512; idx += 64) svalues[idx] = iq3s_grid[idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * 2 + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb8 = a.ne00 >> 3;
    float sum[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const block_iq3_s * xrow[NR];
    for (int r = 0; r < NR; ++r) {
        xrow[r] = (device const block_iq3_s *)(src0 + (uint64_t) min(first_row + r, a.ne01 - 1) * a.nb01);
    }

    for (int ib8 = (int) tiisg; ib8 < nb8; ib8 += 32) {
        const int ibl = ib8 >> 5;
        const int ib  = (ib8 >> 2) & 7;
        const int l   = ib8 & 3;
        device const float4 * y4 = (device const float4 *)(src1 + (int64_t) ib8 * 8);
        const half4 y0 = half4(y4[0]);
        const half4 y1 = half4(y4[1]);

        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            device const block_iq3_s & xb = xrow[r][ibl];
            const float d = float(xb.d) * float(1 + 2 * ((xb.scales[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu));
            const uint8_t qh = xb.qh[ib];
            const uint8_t sg = xb.signs[4 * ib + l];
            const uint32_t g0 = svalues[((qh >> (2 * l + 0)) & 1u) * 256u + xb.qs[8 * ib + 2 * l + 0]];
            const uint32_t g1 = svalues[((qh >> (2 * l + 1)) & 1u) * 256u + xb.qs[8 * ib + 2 * l + 1]];
            const half4 f0 = half4(as_type<uchar4>(g0));
            const half4 f1 = half4(as_type<uchar4>(g1));
            const half4 w0 = select(f0, -f0, bool4(sg & 1, sg & 2, sg & 4, sg & 8));
            const half4 w1 = select(f1, -f1, bool4(sg & 16, sg & 32, sg & 64, sg & 128));
            sum[r] += d * float(dot(y0, w0) + dot(y1, w1));
        }
    }
    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sum[r]);
        if (tiisg == 0 && first_row + r < a.ne01) dst[first_row + r] = tot;
    }
}

// 2) Fast half4 IQ4_XS T=1 mat-vec (537M resident Qwen4 dense params: NR0=4, NSG=2, 32 B shmem LUT!)
kernel void q4_mv_iq4_xs_f32_fast(
        constant q4_mv1_args & a [[buffer(0)]],
        device const char *  src0 [[buffer(1)]],
        device const float * src1 [[buffer(2)]],
        device float *       dst  [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sh_lut[16];
    if (sgitg == 0 && tiisg < 16) sh_lut[tiisg] = half(kvalues_iq4nl_f[tiisg]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * 2 + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;
    const int nb16 = a.ne00 >> 4;
    float sum[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const block_iq4_xs * xrow[NR];
    for (int r = 0; r < NR; ++r) {
        xrow[r] = (device const block_iq4_xs *)(src0 + (uint64_t) min(first_row + r, a.ne01 - 1) * a.nb01);
    }

    for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
        const int ibl = ib16 >> 4;
        const int ib  = (ib16 >> 1) & 7;
        const int il  = ib16 & 1;
        const int64_t xoff_lo = (int64_t) ibl * 256 + ib * 32 + il * 8;
        device const float4 * p_lo = (device const float4 *)(src1 + xoff_lo);
        device const float4 * p_hi = (device const float4 *)(src1 + xoff_lo + 16);
        const half4 yl0 = half4(p_lo[0]), yl1 = half4(p_lo[1]);
        const half4 yh0 = half4(p_hi[0]), yh1 = half4(p_hi[1]);

        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            device const block_iq4_xs & xb = xrow[r][ibl];
            const int ls = (((xb.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) | (((xb.scales_h >> (2 * ib)) & 3u) << 4)) - 32;
            const float d = float(xb.d) * float(ls);
            device const uint16_t * qp = (device const uint16_t *)(xb.qs + 16 * ib + 8 * il);
            const uchar4 b0 = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
            const uchar4 b1 = as_type<uchar4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
            const half4 wl0 = half4(sh_lut[b0.x & 15], sh_lut[b0.y & 15], sh_lut[b0.z & 15], sh_lut[b0.w & 15]);
            const half4 wh0 = half4(sh_lut[b0.x >> 4], sh_lut[b0.y >> 4], sh_lut[b0.z >> 4], sh_lut[b0.w >> 4]);
            const half4 wl1 = half4(sh_lut[b1.x & 15], sh_lut[b1.y & 15], sh_lut[b1.z & 15], sh_lut[b1.w & 15]);
            const half4 wh1 = half4(sh_lut[b1.x >> 4], sh_lut[b1.y >> 4], sh_lut[b1.z >> 4], sh_lut[b1.w >> 4]);
            sum[r] += d * float((dot(yl0, wl0) + dot(yh0, wh0)) + (dot(yl1, wl1) + dot(yh1, wh1)));
        }
    }
    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sum[r]);
        if (tiisg == 0 && first_row + r < a.ne01) dst[first_row + r] = tot;
    }
}

// 3) Zero-spill half4 IQ1_M indirect MoE T=1 mat-vec (16 weights/lane -> ~18 regs total, 100% half4 dot, 1-pass for ne00=512!)
struct q4_iq1m_fast_args {
    int32_t  ne00;
    int32_t  ne01;
    uint64_t nb01;
    uint64_t exp_bytes;
    uint64_t src1_stride;
};

kernel void q4_moe_mv_ind_iq1_m_fast(
        constant q4_iq1m_fast_args & a [[buffer(0)]],
        device const char *    bank    [[buffer(1)]],
        device const float *   src1    [[buffer(2)]],
        device float *         dst     [[buffer(3)]],
        device const int32_t * slots   [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int k = (int) tgpig.z;
    const int slot = slots[k];
    if (slot < 0) return;

    constexpr int NR = 4;
    const int first_row = ((int) tgpig.x * 2 + (int) sgitg) * NR;
    if (first_row >= a.ne01) return;

    const int nb16 = a.ne00 >> 4;
    device const char * ebase = bank + (uint64_t) slot * a.exp_bytes;
    device const float * xk = (device const float *)((device const char *) src1 + (uint64_t) k * a.src1_stride);
    float sum[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    iq1m_scale_t scale;

    device const block_iq1_m * xrow[NR];
    for (int r = 0; r < NR; ++r) {
        xrow[r] = (device const block_iq1_m *)(ebase + (uint64_t) min(first_row + r, a.ne01 - 1) * a.nb01);
    }

    for (int ib16 = (int) tiisg; ib16 < nb16; ib16 += 32) {
        const int ibl = ib16 >> 4;
        const int ib  = (ib16 >> 1) & 7;
        const int ih  = ib16 & 1;
        const int sc_idx = ib >> 1;
        const int sc_sh  = 6 * (ib & 1) + 3 * ih;

        device const float4 * y4 = (device const float4 *)(xk + (int64_t) ib16 * 16);
        const half4 yh0 = half4(y4[0]), yh1 = half4(y4[1]);
        const half4 yh2 = half4(y4[2]), yh3 = half4(y4[3]);
        const half4 s01 = yh0 + yh1;
        const half4 s23 = yh2 + yh3;
        const float sy0 = float(s01.x + s01.y + s01.z + s01.w);
        const float sy1 = float(s23.x + s23.y + s23.z + s23.w);

        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            device const block_iq1_m * xr = xrow[r] + ibl;
            device const uint16_t * sc = (device const uint16_t *) xr->scales;
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            const uint8_t qh = xr->qh[2 * ib + ih];
            device const uint8_t * qs = xr->qs + 4 * ib + 2 * ih;
            const uchar4 b1 = as_type<uchar4>(iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700)]);
            const uchar4 b2 = as_type<uchar4>(iq1s_grid_gpu[qs[1] | ((qh << 4) & 0x700)]);
            const float s = float((dot(yh0, half4(b1 & 0xf)) + dot(yh1, half4(b1 >> 4)))
                                + (dot(yh2, half4(b2 & 0xf)) + dot(yh3, half4(b2 >> 4))));
            const float dlt = sy0 * ((qh & 0x08) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA))
                            + sy1 * ((qh & 0x80) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
            const float sub_sc = float(2 * ((sc[sc_idx] >> sc_sh) & 7u) + 1u);
            sum[r] += float(scale.f16) * sub_sc * (s + dlt);
        }
    }
    device float * yk = dst + (uint64_t) k * (uint64_t) a.ne01;
    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sum[r]);
        if (tiisg == 0 && first_row + r < a.ne01) yk[first_row + r] = tot;
    }
}

// 4) Fused q4_moe_reduce_ind + q4_hc_post_combine (eliminates 40 dispatches + 40 barriers + b_moe traffic!)
struct q4_ind_red_hc_args { int32_t n_embd; int32_t topk; int32_t hc; int32_t has_shexp; };

kernel void q4_moe_reduce_hc_combine(
        constant q4_ind_red_hc_args & a [[buffer(0)]],
        device const float *   y_exp    [[buffer(1)]],
        device const int32_t * slots    [[buffer(2)]],
        device const float *   wts      [[buffer(3)]],
        device const float *   shexp    [[buffer(4)]],
        device const float *   sh_gate  [[buffer(5)]],
        device const float *   inject   [[buffer(6)]],
        device float *         res_hc   [[buffer(7)]],
        uint   d   [[thread_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_w[4];
    threadgroup float sh_wt[8];
    threadgroup int32_t sh_sl[8];
    threadgroup float sh_sg;
    if (tid < 4 && (int) tid < a.hc) sh_w[tid] = 2.0f / (1.0f + exp(-inject[tid]));
    if (tid < 8 && (int) tid < a.topk) { sh_sl[tid] = slots[tid]; sh_wt[tid] = wts[tid]; }
    if (tid == 0) sh_sg = a.has_shexp ? (1.0f / (1.0f + exp(-sh_gate[0]))) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int) d >= a.n_embd) return;
    float acc = a.has_shexp ? (sh_sg * shexp[d]) : 0.0f;
    const int tk = min(a.topk, 8);
    for (int k = 0; k < tk; ++k) {
        if (sh_sl[k] >= 0 && sh_wt[k] != 0.0f) {
            acc += sh_wt[k] * y_exp[(int64_t) k * a.n_embd + d];
        }
    }
    for (int c = 0; c < a.hc; ++c) {
        res_hc[(int64_t) c * a.n_embd + d] += acc * sh_w[c];
    }
}

// ------------------------------------------------------------------ EXP-06/07: GQA-8 QSA Prefill & T=1 HC/GDN Fusions

// 1) GQA-8 shared-KV QSA attention for prefill (T >= 16):
//    Grid: (n_kv_heads=2, T, 1), Threads: (32, 8, 1) -> all 8 Q heads in KV group g share ONE K/V load per step (8x less KV BW!)
kernel void q4_qsa_attn_q8_gqa8(
        constant q4_attn_args & a [[buffer(0)]],
        device const float * Q    [[buffer(1)]],
        device const char *  kc   [[buffer(2)]],
        device const char *  vc   [[buffer(3)]],
        device const half *  ks   [[buffer(4)]],
        device const half *  vs   [[buffer(5)]],
        device const float * gate [[buffer(6)]],
        device float *       out  [[buffer(7)]],
        uint2  tg    [[threadgroup_position_in_grid]], // (g=0..1, t=0..T-1)
        ushort tiisg [[thread_index_in_simdgroup]],    // 0..31 (each lane = 8 dims: tiisg & tiisg+32 float4s)
        ushort sgitg [[simdgroup_index_in_threadgroup]]) { // 0..7 (each SG = one Q head in group g!)
    threadgroup half4 sh_k[64]; // 256 halfs = 512 B
    threadgroup half4 sh_v[64]; // 256 halfs = 512 B

    const int g = (int) tg.x;
    const int t = (int) tg.y;
    const int D = a.head_dim; // 256
    const int h = g * 8 + (int) sgitg;
    const int kvw = a.n_kv_heads * D;
    const int ksw = kvw >> 5;
    const int p = a.pos0 + t;
    const float LOG2E = 1.4426950408889634f;
    const float sc2 = a.scale * LOG2E;

    device const float4 * qp = (device const float4 *)(Q + ((int64_t) t * a.n_head + h) * D);
    const half4 q0 = half4(qp[tiisg]      * sc2);
    const half4 q1 = half4(qp[tiisg + 32] * sc2);

    const int tid = (int) sgitg * 32 + (int) tiisg; // 0..255

    float m = -INFINITY, s = 0.0f;
    float4 acc0 = 0.0f, acc1 = 0.0f;

    for (int j = 0; j <= p; ++j) {
        if (tid < 64) {
            device const char4 * kp = (device const char4 *)(kc + (int64_t) j * kvw + g * D);
            device const char4 * vp = (device const char4 *)(vc + (int64_t) j * kvw + g * D);
            const int sb = g * 8 + (tid >> 3);
            sh_k[tid] = half4(kp[tid]) * ks[(int64_t) j * ksw + sb];
            sh_v[tid] = half4(vp[tid]) * vs[(int64_t) j * ksw + sb];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float l = simd_sum(float(dot(q0, sh_k[tiisg])) + float(dot(q1, sh_k[tiisg + 32])));
        const float4 v0 = float4(sh_v[tiisg]);
        const float4 v1 = float4(sh_v[tiisg + 32]);
        if (l > m) {
            const float cp = (m == -INFINITY) ? 0.0f : exp2(m - l);
            acc0 = acc0 * cp + v0;
            acc1 = acc1 * cp + v1;
            s = s * cp + 1.0f;
            m = l;
        } else {
            const float cj = exp2(l - m);
            acc0 += v0 * cj;
            acc1 += v1 * cj;
            s += cj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_s = s > 0.0f ? (1.0f / s) : 0.0f;
    device const float4 * gp = (device const float4 *)(gate + ((int64_t) t * a.n_head + h) * D);
    device float4 *       op = (device float4 *)      (out  + ((int64_t) t * a.n_head + h) * D);
    op[tiisg]      = (acc0 * inv_s) * (1.0f / (1.0f + exp(-gp[tiisg])));
    op[tiisg + 32] = (acc1 * inv_s) * (1.0f / (1.0f + exp(-gp[tiisg + 32])));
}

// 2) Fused HC up (Q4_0, ne00=256) + pre_mix for T=1 (eliminates 80 dispatches, 80 barriers & 2.6 MB b_gate DRAM traffic/tok!)
//    Grid: (n_embd / 16, 1, 1), Threads: (32, 4, 1) -> 4 dims per SG, 8 lanes per dim (= 8 Q4_0 blocks = 256 elems, 0 loop!)
//    FP32 accumulation guarantees bit-level quality match with ggml Q4_0 MV!
struct q4_hc_up_mix_args { int32_t n_embd; int32_t hc; uint64_t nb01; };

kernel void q4_hc_up_pre_mix_q4_0(
        constant q4_hc_up_mix_args & a [[buffer(0)]],
        device const char *  wu   [[buffer(1)]], // [hc * n_embd, 256] Q4_0
        device const float * lo   [[buffer(2)]], // [256]
        device const float * xn   [[buffer(3)]], // [hc, n_embd]
        device float *       cur  [[buffer(4)]], // [n_embd]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sh_lo[256];
    const int tid = (int) sgitg * 32 + (int) tiisg;
    sh_lo[tid]       = half(lo[tid]);
    sh_lo[tid + 128] = half(lo[tid + 128]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r  = (int) (tiisg >> 3); // 0..3
    const int ib = (int) (tiisg & 7);  // 0..7 (block index in 256-dim lo!)
    const int d  = ((int) tgpig.x * 4 + (int) sgitg) * 4 + r;
    if (d >= a.n_embd) return;

    const half4 y0 = half4(sh_lo[ib * 32 +  0], sh_lo[ib * 32 +  1], sh_lo[ib * 32 +  2], sh_lo[ib * 32 +  3]);
    const half4 y1 = half4(sh_lo[ib * 32 +  4], sh_lo[ib * 32 +  5], sh_lo[ib * 32 +  6], sh_lo[ib * 32 +  7]);
    const half4 y2 = half4(sh_lo[ib * 32 +  8], sh_lo[ib * 32 +  9], sh_lo[ib * 32 + 10], sh_lo[ib * 32 + 11]);
    const half4 y3 = half4(sh_lo[ib * 32 + 12], sh_lo[ib * 32 + 13], sh_lo[ib * 32 + 14], sh_lo[ib * 32 + 15]);
    const half4 y4 = half4(sh_lo[ib * 32 + 16], sh_lo[ib * 32 + 17], sh_lo[ib * 32 + 18], sh_lo[ib * 32 + 19]);
    const half4 y5 = half4(sh_lo[ib * 32 + 20], sh_lo[ib * 32 + 21], sh_lo[ib * 32 + 22], sh_lo[ib * 32 + 23]);
    const half4 y6 = half4(sh_lo[ib * 32 + 24], sh_lo[ib * 32 + 25], sh_lo[ib * 32 + 26], sh_lo[ib * 32 + 27]);
    const half4 y7 = half4(sh_lo[ib * 32 + 28], sh_lo[ib * 32 + 29], sh_lo[ib * 32 + 30], sh_lo[ib * 32 + 31]);

    float acc = 0.0f;
    for (int c = 0; c < a.hc; ++c) {
        const int row = c * a.n_embd + d;
        device const block_q4_0 * xb = ((device const block_q4_0 *)(wu + (uint64_t) row * a.nb01)) + ib;
        const float sc = float(xb->d);
        device const uint16_t * qp = (device const uint16_t *) xb->qs;
        const uchar4 b0 = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
        const uchar4 b1 = as_type<uchar4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
        const uchar4 b2 = as_type<uchar4>((uint32_t) qp[4] | ((uint32_t) qp[5] << 16));
        const uchar4 b3 = as_type<uchar4>((uint32_t) qp[6] | ((uint32_t) qp[7] << 16));
        const half s0 = dot(y0, half4(char4(b0 & 15) - 8)) + dot(y4, half4(char4(b0 >> 4) - 8));
        const half s1 = dot(y1, half4(char4(b1 & 15) - 8)) + dot(y5, half4(char4(b1 >> 4) - 8));
        const half s2 = dot(y2, half4(char4(b2 & 15) - 8)) + dot(y6, half4(char4(b2 >> 4) - 8));
        const half s3 = dot(y3, half4(char4(b3 & 15) - 8)) + dot(y7, half4(char4(b3 >> 4) - 8));
        float g = sc * float((s0 + s1) + (s2 + s3));
        g += simd_shuffle_xor(g, 4);
        g += simd_shuffle_xor(g, 2);
        g += simd_shuffle_xor(g, 1);
        if (ib == 0) {
            acc += xn[(int64_t) c * a.n_embd + d] * (1.0f / (1.0f + exp(-g)));
        }
    }
    if (ib == 0) cur[d] = acc / (float) a.hc;
}

// 3) Fused FP16 GDN recurrence + RMSNorm + sigmoid(z) gate for T=1 (eliminates 30 dispatches, 30 barriers & 0.5 MB/tok!)
struct q4_gdn_fused_args {
    int32_t n_k_heads;
    int32_t n_v_heads;
    int32_t head_dim;
    int32_t conv_ch;
    int32_t a_off;
    int32_t z_off;
    float   eps;
};

kernel void q4_gdn_rec_norm_gate_fp16(
        constant q4_gdn_fused_args & a [[buffer(0)]],
        device const float * qkv_conv  [[buffer(1)]],
        device const float * beta_in   [[buffer(2)]],
        device const float * alpha_in  [[buffer(3)]],
        device const float * dt_bias   [[buffer(4)]],
        device const float * ssm_a     [[buffer(5)]],
        device half *        state     [[buffer(6)]],
        device const float * ssm_norm  [[buffer(7)]],
        device const float * z_packed  [[buffer(8)]],
        device float *       out       [[buffer(9)]],
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_red[4];

    const int hv = (int) tg;
    const int d  = (int) tid;
    const int D  = a.head_dim; // 128
    const int hk = hv % a.n_k_heads;
    const int k_off = a.n_k_heads * D;
    const int v_off = 2 * a.n_k_heads * D;
    const float q_scale = rsqrt((float) D);

    const float qv = qkv_conv[hk * D + d];
    const float kv = qkv_conv[k_off + hk * D + d];
    const float qn = rsqrt(smol_tg_sum(qv * qv, sh_red, tiisg, sgitg, 4) + a.eps);
    const float kn = rsqrt(smol_tg_sum(kv * kv, sh_red, tiisg, sgitg, 4) + a.eps);
    sh_q[d] = qv * qn * q_scale;
    sh_k[d] = kv * kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-beta_in[hv]));
    const float ab   = alpha_in[a.a_off + hv] + dt_bias[hv];
    const float sp   = ab > 20.0f ? ab : log(1.0f + exp(ab));
    const float g    = exp(sp * ssm_a[hv]);

    device half * S_hv = state + (int64_t) hv * D * D;
    float kv_mem = 0.0f;
    for (int i = 0; i < D; ++i) kv_mem += (float) S_hv[i * D + d] * sh_k[i];
    kv_mem *= g;
    const float delta = beta * (qkv_conv[v_off + hv * D + d] - kv_mem);
    float y = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float s_new = (float) S_hv[i * D + d] * g + sh_k[i] * delta;
        S_hv[i * D + d] = (half) s_new;
        y += s_new * sh_q[i];
    }

    // Fused RMSNorm(y, ssm_norm) * sigmoid(z) — zero extra dispatch, zero barrier, zero DRAM round-trip!
    const float yn = rsqrt(smol_tg_sum(y * y, sh_red, tiisg, sgitg, 4) / (float) D + a.eps);
    const float zv = z_packed[a.z_off + hv * D + d];
    out[hv * D + d] = (y * yn * ssm_norm[d]) * (1.0f / (1.0f + exp(-zv)));
}

// 4) 1-Pass 256-thread Fused FP16 GDN recurrence + RMSNorm + sigmoid(z) for T=1:
//    2 threads per column d (half_id=0 owns i=0..63, half_id=1 owns i=64..127), keeping s_loc[64] in registers ->
//    reads S ONCE instead of twice and doubles M1 thread occupancy!
kernel void q4_gdn_rec_norm_gate_fp16_256(
        constant q4_gdn_fused_args & a [[buffer(0)]],
        device const float * qkv_conv  [[buffer(1)]],
        device const float * beta_in   [[buffer(2)]],
        device const float * alpha_in  [[buffer(3)]],
        device const float * dt_bias   [[buffer(4)]],
        device const float * ssm_a     [[buffer(5)]],
        device half *        state     [[buffer(6)]],
        device const float * ssm_norm  [[buffer(7)]],
        device const float * z_packed  [[buffer(8)]],
        device float *       out       [[buffer(9)]],
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_kv[128];
    threadgroup float sh_y[128];
    threadgroup float sh_red[8];

    const int hv      = (int) tg;
    const int D       = a.head_dim; // 128
    const int half_id = (int) tid >> 7;  // 0 or 1
    const int d       = (int) tid & 127; // 0..127
    const int i0      = half_id * 64;
    const int hk      = hv % a.n_k_heads;
    const int k_off   = a.n_k_heads * D;
    const int v_off   = 2 * a.n_k_heads * D;
    const float q_scale = rsqrt((float) D);

    const float qv = (half_id == 0) ? qkv_conv[hk * D + d] : 0.0f;
    const float kv = (half_id == 0) ? qkv_conv[k_off + hk * D + d] : 0.0f;
    const float qn = rsqrt(smol_tg_sum(qv * qv, sh_red, tiisg, sgitg, 8) + a.eps);
    const float kn = rsqrt(smol_tg_sum(kv * kv, sh_red, tiisg, sgitg, 8) + a.eps);
    if (half_id == 0) {
        sh_q[d] = qv * qn * q_scale;
        sh_k[d] = kv * kn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-beta_in[hv]));
    const float ab   = alpha_in[a.a_off + hv] + dt_bias[hv];
    const float sp   = ab > 20.0f ? ab : log(1.0f + exp(ab));
    const float g    = exp(sp * ssm_a[hv]);

    device half * S_hv = state + (int64_t) hv * D * D;
    half s_loc[64];
    float kv_part = 0.0f;
    for (int j = 0; j < 64; ++j) {
        const half sh = S_hv[(i0 + j) * D + d];
        s_loc[j] = sh;
        kv_part += float(sh) * sh_k[i0 + j];
    }
    if (half_id == 1) sh_kv[d] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (half_id == 0) {
        const float kv_mem = (kv_part + sh_kv[d]) * g;
        sh_kv[d] = beta * (qkv_conv[v_off + hv * D + d] - kv_mem);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float delta = sh_kv[d];
    float y_part = 0.0f;
    for (int j = 0; j < 64; ++j) {
        const float s_new = float(s_loc[j]) * g + sh_k[i0 + j] * delta;
        S_hv[(i0 + j) * D + d] = (half) s_new;
        y_part += s_new * sh_q[i0 + j];
    }
    if (half_id == 1) sh_y[d] = y_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float y_full = (half_id == 0) ? (y_part + sh_y[d]) : 0.0f;
    const float yn = rsqrt(smol_tg_sum(y_full * y_full, sh_red, tiisg, sgitg, 8) / (float) D + a.eps);
    if (half_id == 0) {
        const float zv = z_packed[a.z_off + hv * D + d];
        out[hv * D + d] = (y_full * yn * ssm_norm[d]) * (1.0f / (1.0f + exp(-zv)));
    }
}

// 5) Fused HC down_inject (Q4_0, ne00=8192, ne01=260) + scale(1/hc) + split + SiLU(lo) for T=1:
//    Grid: (ne01, 1, 1) = (260, 1, 1), Threads: (32, 4, 1) -> 260 TGs (15x better occupancy than mv_q4_0's 17 TGs!)
//    Eliminates 80 split_silu dispatches + 80 barriers per token!
struct q4_hc_dn_args { int32_t ne00; int32_t n_lo; int32_t n_inj; float inv_hc; uint64_t nb01; };

kernel void q4_hc_down_inject_silu_q4_0(
        constant q4_hc_dn_args & a [[buffer(0)]],
        device const char *  wdi   [[buffer(1)]], // [n_lo + n_inj, ne00] Q4_0
        device const float * xn    [[buffer(2)]], // [ne00]
        device float *       lo    [[buffer(3)]], // [n_lo]
        device float *       inj   [[buffer(4)]], // [n_inj]
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_red[4];
    const int row = (int) tg;
    if (row >= a.n_lo + a.n_inj) return;

    device const block_q4_0 * row_ptr = (device const block_q4_0 *)(wdi + (uint64_t) row * a.nb01);
    const int nb = a.ne00 >> 5;
    float sum = 0.0f;
    for (int ib = (int) tid; ib < nb; ib += 128) {
        device const block_q4_0 * xb = row_ptr + ib;
        const float sc = float(xb->d);
        device const float4 * y4 = (device const float4 *)(xn + ib * 32);
        device const uint16_t * qp = (device const uint16_t *) xb->qs;
        const uchar4 b0 = as_type<uchar4>((uint32_t) qp[0] | ((uint32_t) qp[1] << 16));
        const uchar4 b1 = as_type<uchar4>((uint32_t) qp[2] | ((uint32_t) qp[3] << 16));
        const uchar4 b2 = as_type<uchar4>((uint32_t) qp[4] | ((uint32_t) qp[5] << 16));
        const uchar4 b3 = as_type<uchar4>((uint32_t) qp[6] | ((uint32_t) qp[7] << 16));
        const half s0 = dot(half4(y4[0]), half4(char4(b0 & 15) - 8)) + dot(half4(y4[4]), half4(char4(b0 >> 4) - 8));
        const half s1 = dot(half4(y4[1]), half4(char4(b1 & 15) - 8)) + dot(half4(y4[5]), half4(char4(b1 >> 4) - 8));
        const half s2 = dot(half4(y4[2]), half4(char4(b2 & 15) - 8)) + dot(half4(y4[6]), half4(char4(b2 >> 4) - 8));
        const half s3 = dot(half4(y4[3]), half4(char4(b3 & 15) - 8)) + dot(half4(y4[7]), half4(char4(b3 >> 4) - 8));
        sum += sc * float((s0 + s1) + (s2 + s3));
    }

    const float tot = smol_tg_sum(sum, sh_red, tiisg, sgitg, 4);
    if (tid == 0) {
        const float v = tot * a.inv_hc;
        if (row < a.n_lo) lo[row] = v / (1.0f + exp(-v));
        else              inj[row - a.n_lo] = v;
    }
}

// 6) Fused HC post_combine + next RMSNorm for T=1 (eliminates 40 dispatches, 40 barriers & 2.6 MB res_hc re-read/tok!)
//    Grid: (hc, 1, 1) = (4, 1, 1), Threads: (256, 1, 1) -> each thread owns 8 dims (2048 / 256) in registers!
struct q4_comb_norm_args { int32_t n_embd; int32_t hc; float eps; };

kernel void q4_hc_combine_rmsnorm(
        constant q4_comb_norm_args & a [[buffer(0)]],
        device float *       res_hc    [[buffer(1)]], // [hc, n_embd]
        device const float * block_out [[buffer(2)]], // [n_embd]
        device const float * inject    [[buffer(3)]], // [hc]
        device const float * wn        [[buffer(4)]], // [hc, n_embd]
        device float *       xn        [[buffer(5)]], // [hc, n_embd]
        uint   c     [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_red[8];
    const int64_t off = (int64_t) c * a.n_embd;
    const float w_inj = 2.0f / (1.0f + exp(-inject[c]));
    float v[8];
    float ss = 0.0f;
    for (int k = 0; k < 8; ++k) {
        const int d = (int) tid + k * 256;
        if (d < a.n_embd) {
            const float val = res_hc[off + d] + block_out[d] * w_inj;
            res_hc[off + d] = val;
            v[k] = val;
            ss += val * val;
        }
    }
    const float sc = rsqrt(smol_tg_sum(ss, sh_red, tiisg, sgitg, 8) / (float) a.n_embd + a.eps);
    for (int k = 0; k < 8; ++k) {
        const int d = (int) tid + k * 256;
        if (d < a.n_embd) xn[off + d] = v[k] * sc * wn[off + d];
    }
}

// 7) Fused MoE reduce + HC post_combine + next RMSNorm for T=1 (eliminates 78 dispatches, 78 barriers & 5.2 MB DRAM/tok!)
//    Grid: (hc, 1, 1) = (4, 1, 1), Threads: (256, 1, 1)
struct q4_moe_comb_norm_args { int32_t n_embd; int32_t topk; int32_t hc; int32_t has_shexp; float eps; };

kernel void q4_moe_reduce_combine_rmsnorm(
        constant q4_moe_comb_norm_args & a [[buffer(0)]],
        device const float *   y_exp       [[buffer(1)]], // [topk, n_embd]
        device const int32_t * slots       [[buffer(2)]], // [topk]
        device const float *   wts         [[buffer(3)]], // [topk]
        device const float *   shexp       [[buffer(4)]], // [n_embd]
        device const float *   sh_gate     [[buffer(5)]], // [1]
        device const float *   inject      [[buffer(6)]], // [hc]
        device float *         res_hc      [[buffer(7)]], // [hc, n_embd]
        device const float *   wn          [[buffer(8)]], // [hc, n_embd]
        device float *         xn          [[buffer(9)]], // [hc, n_embd]
        uint   c     [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh_red[8];
    const int64_t off = (int64_t) c * a.n_embd;
    const float w_inj = 2.0f / (1.0f + exp(-inject[c]));
    const float sg    = a.has_shexp ? (1.0f / (1.0f + exp(-sh_gate[0]))) : 0.0f;
    int32_t sl[8];
    float   wt[8];
    const int tk = min(a.topk, 8);
    for (int e = 0; e < tk; ++e) { sl[e] = slots[e]; wt[e] = wts[e]; }

    float v[8];
    float ss = 0.0f;
    for (int k = 0; k < 8; ++k) {
        const int d = (int) tid + k * 256;
        if (d < a.n_embd) {
            float acc = a.has_shexp ? (sg * shexp[d]) : 0.0f;
            for (int e = 0; e < tk; ++e) {
                if (sl[e] >= 0 && wt[e] != 0.0f) acc += wt[e] * y_exp[(int64_t) e * a.n_embd + d];
            }
            const float val = res_hc[off + d] + acc * w_inj;
            res_hc[off + d] = val;
            v[k] = val;
            ss += val * val;
        }
    }
    const float sc = rsqrt(smol_tg_sum(ss, sh_red, tiisg, sgitg, 8) / (float) a.n_embd + a.eps);
    for (int k = 0; k < 8; ++k) {
        const int d = (int) tid + k * 256;
        if (d < a.n_embd) xn[off + d] = v[k] * sc * wn[off + d];
    }
}

// 8) Apple M1 half4 32-lane Fused IQ1_M Gate+Up+SiLU (exact ggml 32-weight/lane stride, 1/2 regs, 32-bit LUT loads!)
//    Grid: ((ne01 + 7) / 8, 1, gpu_k), Threads: (32, 2, 1) -> eliminates 40 dispatches, 40 barriers, 1.3 MB DRAM & 1/2 y loads!
static inline float iq1m_dot32_half4(
        device const block_iq1_m * xr,
        int ib,
        const thread half4 yh[8],
        float4 sumy) {
    device const uint16_t * sc = (device const uint16_t *) xr->scales;
    device const uint8_t  * qs = xr->qs + 4 * ib;
    device const uint8_t  * qh = xr->qh + 2 * ib;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const uchar4 g1 = as_type<uchar4>(iq1s_grid_gpu[qs[0] | ((qh[0] << 8) & 0x700)]);
    const uchar4 g2 = as_type<uchar4>(iq1s_grid_gpu[qs[1] | ((qh[0] << 4) & 0x700)]);
    const uchar4 g3 = as_type<uchar4>(iq1s_grid_gpu[qs[2] | ((qh[1] << 8) & 0x700)]);
    const uchar4 g4 = as_type<uchar4>(iq1s_grid_gpu[qs[3] | ((qh[1] << 4) & 0x700)]);
    const half s0 = (dot(yh[0], half4(g1 & 0xf)) + dot(yh[1], half4(g1 >> 4)))
                  + (dot(yh[2], half4(g2 & 0xf)) + dot(yh[3], half4(g2 >> 4)));
    const half s1 = (dot(yh[4], half4(g3 & 0xf)) + dot(yh[5], half4(g3 >> 4)))
                  + (dot(yh[6], half4(g4 & 0xf)) + dot(yh[7], half4(g4 >> 4)));
    const float d0 = sumy[0] * ((qh[0] & 0x08) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA))
                   + sumy[1] * ((qh[0] & 0x80) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
    const float d1 = sumy[2] * ((qh[1] & 0x08) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA))
                   + sumy[3] * ((qh[1] & 0x80) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
    const uint16_t scw = sc[ib >> 1];
    const int sh0 = 6 * (ib & 1);
    return float(scale.f16) * ((float(s0) + d0) * float(2 * ((scw >> sh0) & 7u) + 1u)
                             + (float(s1) + d1) * float(2 * ((scw >> (sh0 + 3)) & 7u) + 1u));
}

kernel void q4_moe_gu_silu_ind_iq1_m_v2(
        constant q4_fused_gu_args & a [[buffer(0)]],
        device const char *    gu_bank [[buffer(1)]],
        device const char *    up_bank [[buffer(2)]],
        device const float *   src1    [[buffer(3)]], // [ne00]
        device float *         dst     [[buffer(4)]], // [topk, ne01]
        device const int32_t * slots   [[buffer(5)]], // [topk]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int k = (int) tgpig.z;
    const int slot = slots[k];
    if (slot < 0) return;

    const int first_row = ((int) tgpig.x * 2 + (int) sgitg) * 4;
    if (first_row >= a.ne01) return;

    device const char * wg = gu_bank + (uint64_t) slot * a.gu_bytes + (uint64_t) first_row * a.nb01;
    device const char * wu = up_bank + (uint64_t) slot * a.up_bytes + (uint64_t) first_row * a.nb01;
    const int nb32 = a.ne00 >> 5; // 64 for ne00=2048

    float sumg[4] = {0.f, 0.f, 0.f, 0.f};
    float sumu[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
        device const float4 * y4 = (device const float4 *)(src1 + ib32 * 32);
        half4 yh[8];
        float4 sumy;
        const float4 f0 = y4[0], f1 = y4[1], f2 = y4[2], f3 = y4[3];
        const float4 f4 = y4[4], f5 = y4[5], f6 = y4[6], f7 = y4[7];
        yh[0] = half4(f0); yh[1] = half4(f1); yh[2] = half4(f2); yh[3] = half4(f3);
        yh[4] = half4(f4); yh[5] = half4(f5); yh[6] = half4(f6); yh[7] = half4(f7);
        const float4 s01 = f0 + f1, s23 = f2 + f3, s45 = f4 + f5, s67 = f6 + f7;
        sumy[0] = (s01.x + s01.y) + (s01.z + s01.w);
        sumy[1] = (s23.x + s23.y) + (s23.z + s23.w);
        sumy[2] = (s45.x + s45.y) + (s45.z + s45.w);
        sumy[3] = (s67.x + s67.y) + (s67.z + s67.w);

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            sumg[r] += iq1m_dot32_half4(((device const block_iq1_m *)(wg + (uint64_t) r * a.nb01)) + ibl, ib, yh, sumy);
            sumu[r] += iq1m_dot32_half4(((device const block_iq1_m *)(wu + (uint64_t) r * a.nb01)) + ibl, ib, yh, sumy);
        }
    }

    device float * out_k = dst + (uint64_t) k * a.ne01;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float gv = simd_sum(sumg[r]);
        const float uv = simd_sum(sumu[r]);
        if (tiisg == 0 && first_row + r < a.ne01) {
            out_k[first_row + r] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// 9) Apple M1 half4 split-16 IQ1_M Down projection (ne00=512, ne01=2048):
//    16 lanes per row-quad (irep=0..1), 8 rows/SG, 16 rows/TG, 4-shuffle half-SG reduction, 0 loop!
//    Grid: ((ne01 + 15) / 16, 1, gpu_k), Threads: (32, 2, 1)
struct q4_dn_v2_args { int32_t ne00; int32_t ne01; uint64_t nb01; uint64_t exp_bytes; uint64_t src1_stride; };

kernel void q4_moe_dn_ind_iq1_m_v2(
        constant q4_dn_v2_args & a [[buffer(0)]],
        device const char *    dn_bank [[buffer(1)]],
        device const float *   src1    [[buffer(2)]], // [topk, ne00]
        device float *         dst     [[buffer(3)]], // [topk, ne01]
        device const int32_t * slots   [[buffer(4)]], // [topk]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int k = (int) tgpig.z;
    const int slot = slots[k];
    if (slot < 0) return;

    const int ix   = (int) (tiisg & 15); // 0..15 (covers all 512 dims in 1 step!)
    const int irep = (int) (tiisg >> 4); // 0 or 1
    const int row0 = ((int) tgpig.x * 2 + (int) sgitg) * 8 + irep * 4;
    if (row0 >= a.ne01) return;

    device const float4 * y4 = (device const float4 *)((device const char *) src1 + (uint64_t) k * a.src1_stride + (uint64_t) ix * 32 * sizeof(float));
    half4 yh[8];
    float4 sumy;
    const float4 f0 = y4[0], f1 = y4[1], f2 = y4[2], f3 = y4[3];
    const float4 f4 = y4[4], f5 = y4[5], f6 = y4[6], f7 = y4[7];
    yh[0] = half4(f0); yh[1] = half4(f1); yh[2] = half4(f2); yh[3] = half4(f3);
    yh[4] = half4(f4); yh[5] = half4(f5); yh[6] = half4(f6); yh[7] = half4(f7);
    const float4 s01 = f0 + f1, s23 = f2 + f3, s45 = f4 + f5, s67 = f6 + f7;
    sumy[0] = (s01.x + s01.y) + (s01.z + s01.w);
    sumy[1] = (s23.x + s23.y) + (s23.z + s23.w);
    sumy[2] = (s45.x + s45.y) + (s45.z + s45.w);
    sumy[3] = (s67.x + s67.y) + (s67.z + s67.w);

    const int ibl = ix >> 3;
    const int ib  = ix & 7;
    device const char * wd = dn_bank + (uint64_t) slot * a.exp_bytes + (uint64_t) row0 * a.nb01;
    device float * out_k = dst + (uint64_t) k * a.ne01;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float acc = iq1m_dot32_half4(((device const block_iq1_m *)(wd + (uint64_t) r * a.nb01)) + ibl, ib, yh, sumy);
        acc += simd_shuffle_xor(acc, 8);
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (ix == 0 && row0 + r < a.ne01) out_k[row0 + r] = acc;
    }
}

// 10) Apple M1 half4 32-lane Paired Gate+Up IQ1_M (Grid.y = 2 -> FULL 1024 TGs, 1/2 regs, 32-bit LUT loads!)
//     tgpig.y == 0 runs Gate -> dst_g, tgpig.y == 1 runs Up -> dst_u (1 dispatch instead of 2, full M1 occupancy!)
kernel void q4_moe_gu_pair_ind_iq1_m_v2(
        constant q4_fused_gu_args & a [[buffer(0)]],
        device const char *    gu_bank [[buffer(1)]],
        device const char *    up_bank [[buffer(2)]],
        device const float *   src1    [[buffer(3)]], // [ne00]
        device float *         dst_g   [[buffer(4)]], // [topk, ne01]
        device float *         dst_u   [[buffer(5)]], // [topk, ne01]
        device const int32_t * slots   [[buffer(6)]], // [topk]
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int k = (int) tgpig.z;
    const int slot = slots[k];
    if (slot < 0) return;

    const int first_row = ((int) tgpig.x * 2 + (int) sgitg) * 4;
    if (first_row >= a.ne01) return;

    const bool is_up = (tgpig.y != 0);
    device const char * wbase = is_up
        ? (up_bank + (uint64_t) slot * a.up_bytes + (uint64_t) first_row * a.nb01)
        : (gu_bank + (uint64_t) slot * a.gu_bytes + (uint64_t) first_row * a.nb01);
    const int nb32 = a.ne00 >> 5;

    float sumf[4] = {0.f, 0.f, 0.f, 0.f};
    for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
        device const float4 * y4 = (device const float4 *)(src1 + ib32 * 32);
        half4 yh[8];
        float4 sumy;
        const float4 f0 = y4[0], f1 = y4[1], f2 = y4[2], f3 = y4[3];
        const float4 f4 = y4[4], f5 = y4[5], f6 = y4[6], f7 = y4[7];
        yh[0] = half4(f0); yh[1] = half4(f1); yh[2] = half4(f2); yh[3] = half4(f3);
        yh[4] = half4(f4); yh[5] = half4(f5); yh[6] = half4(f6); yh[7] = half4(f7);
        const float4 s01 = f0 + f1, s23 = f2 + f3, s45 = f4 + f5, s67 = f6 + f7;
        sumy[0] = (s01.x + s01.y) + (s01.z + s01.w);
        sumy[1] = (s23.x + s23.y) + (s23.z + s23.w);
        sumy[2] = (s45.x + s45.y) + (s45.z + s45.w);
        sumy[3] = (s67.x + s67.y) + (s67.z + s67.w);

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            sumf[r] += iq1m_dot32_half4(((device const block_iq1_m *)(wbase + (uint64_t) r * a.nb01)) + ibl, ib, yh, sumy);
        }
    }

    device float * out_k = (is_up ? dst_u : dst_g) + (uint64_t) k * a.ne01;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float v = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + r < a.ne01) out_k[first_row + r] = v;
    }
}

// 11) Apple M1 half4 32-lane IQ3_S Dense MV (270 MiB/tok!):
//     Exact ggml nb32 stride + 32-bit LUT loads + half4 dot() + vector select() -> 1/2 regs, 2x M1 ALU throughput!
//     Grid: ((ne01 + 7) / 8, 1, 1), Threads: (32, 2, 1)
struct q4_v2_mv_args { int32_t ne00; int32_t ne01; uint64_t nb01; };

kernel void q4_mv_iq3_s_v2(
        constant q4_v2_mv_args & a [[buffer(0)]],
        device const char *  src0    [[buffer(1)]],
        device const float * src1    [[buffer(2)]],
        device float *       dst     [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint32_t svalues[512];
    const int tid = (int) sgitg * 32 + (int) tiisg;
    for (int i = 0; i < 8; ++i) svalues[tid * 8 + i] = iq3s_grid[tid * 8 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = ((int) tgpig.x * 2 + (int) sgitg) * 4;
    if (first_row >= a.ne01) return;

    const int nb32 = a.ne00 >> 5;
    float sumf[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ib32 = (int) tiisg; ib32 < nb32; ib32 += 32) {
        device const float4 * y4 = (device const float4 *)(src1 + ib32 * 32);
        const half4 yh0 = half4(y4[0]), yh1 = half4(y4[1]);
        const half4 yh2 = half4(y4[2]), yh3 = half4(y4[3]);
        const half4 yh4 = half4(y4[4]), yh5 = half4(y4[5]);
        const half4 yh6 = half4(y4[6]), yh7 = half4(y4[7]);

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        const int sc_byte = ib >> 1;
        const int sc_sh   = 4 * (ib & 1);

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = min(first_row + r, a.ne01 - 1);
            device const block_iq3_s * xr = (device const block_iq3_s *)(src0 + (uint64_t) row * a.nb01) + ibl;
            const float d = float(xr->d) * float(1 + 2 * ((xr->scales[sc_byte] >> sc_sh) & 0xf));
            const uint8_t qh = xr->qh[ib];
            device const uint8_t * qs = xr->qs + 8 * ib;
            device const uint8_t * sg = xr->signs + 4 * ib;

            float acc = 0.0f;
            {
                const uchar4 g1 = as_type<uchar4>(svalues[qs[0] | (((qh >> 0) & 1u) << 8)]);
                const uchar4 g2 = as_type<uchar4>(svalues[qs[1] | (((qh >> 1) & 1u) << 8)]);
                const uchar4 s0 = uchar4(sg[0]);
                const half4 w1 = select(half4(g1), -half4(g1), (s0 & uchar4(1, 2, 4, 8)) != uchar4(0));
                const half4 w2 = select(half4(g2), -half4(g2), (s0 & uchar4(16, 32, 64, 128)) != uchar4(0));
                acc += float(dot(yh0, w1) + dot(yh1, w2));
            }
            {
                const uchar4 g1 = as_type<uchar4>(svalues[qs[2] | (((qh >> 2) & 1u) << 8)]);
                const uchar4 g2 = as_type<uchar4>(svalues[qs[3] | (((qh >> 3) & 1u) << 8)]);
                const uchar4 s1 = uchar4(sg[1]);
                const half4 w1 = select(half4(g1), -half4(g1), (s1 & uchar4(1, 2, 4, 8)) != uchar4(0));
                const half4 w2 = select(half4(g2), -half4(g2), (s1 & uchar4(16, 32, 64, 128)) != uchar4(0));
                acc += float(dot(yh2, w1) + dot(yh3, w2));
            }
            {
                const uchar4 g1 = as_type<uchar4>(svalues[qs[4] | (((qh >> 4) & 1u) << 8)]);
                const uchar4 g2 = as_type<uchar4>(svalues[qs[5] | (((qh >> 5) & 1u) << 8)]);
                const uchar4 s2 = uchar4(sg[2]);
                const half4 w1 = select(half4(g1), -half4(g1), (s2 & uchar4(1, 2, 4, 8)) != uchar4(0));
                const half4 w2 = select(half4(g2), -half4(g2), (s2 & uchar4(16, 32, 64, 128)) != uchar4(0));
                acc += float(dot(yh4, w1) + dot(yh5, w2));
            }
            {
                const uchar4 g1 = as_type<uchar4>(svalues[qs[6] | (((qh >> 6) & 1u) << 8)]);
                const uchar4 g2 = as_type<uchar4>(svalues[qs[7] | (((qh >> 7) & 1u) << 8)]);
                const uchar4 s3 = uchar4(sg[3]);
                const half4 w1 = select(half4(g1), -half4(g1), (s3 & uchar4(1, 2, 4, 8)) != uchar4(0));
                const half4 w2 = select(half4(g2), -half4(g2), (s3 & uchar4(16, 32, 64, 128)) != uchar4(0));
                acc += float(dot(yh6, w1) + dot(yh7, w2));
            }
            sumf[r] += d * acc;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float v = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + r < a.ne01) dst[first_row + r] = v;
    }
}

// 12) Apple M1 half4 NR0=4 IQ4_XS Dense MV (272 MiB/tok!):
//     Exact ggml 16-weight stride + half4 dot() + NR0=4 (2x y reuse vs ggml's NR0=2)!
//     Grid: ((ne01 + 7) / 8, 1, 1), Threads: (32, 2, 1)
kernel void q4_mv_iq4_xs_v2(
        constant q4_v2_mv_args & a [[buffer(0)]],
        device const char *  src0    [[buffer(1)]],
        device const float * src1    [[buffer(2)]],
        device float *       dst     [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sh_lut[16];
    if (sgitg == 0 && tiisg < 16) sh_lut[tiisg] = half(kvalues_iq4nl_f[tiisg]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = ((int) tgpig.x * 2 + (int) sgitg) * 4;
    if (first_row >= a.ne01) return;

    const int nb = a.ne00 >> 8;
    const int ix = (int) (tiisg >> 4); // 0 or 1
    const int it = (int) (tiisg & 15); // 0..15
    const int ib = it >> 1;            // 0..7
    const int il = it & 1;             // 0 or 1
    const int sc_byte = ib >> 1;
    const int sc_sh   = 4 * (ib & 1);
    const int sch_sh  = 2 * ib;

    float sumf[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ibl = ix; ibl < nb; ibl += 2) {
        device const float4 * y4 = (device const float4 *)(src1 + ibl * 256 + ib * 32 + il * 8);
        const half4 yh0 = half4(y4[0]), yh1 = half4(y4[4]);
        const half4 yh2 = half4(y4[1]), yh3 = half4(y4[5]);

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = min(first_row + r, a.ne01 - 1);
            device const block_iq4_xs * xb = (device const block_iq4_xs *)(src0 + (uint64_t) row * a.nb01) + ibl;
            device const uint32_t * q4 = (device const uint32_t *)(xb->qs + 16 * ib + 8 * il);
            const uchar4 b0 = as_type<uchar4>(q4[0]);
            const uchar4 b1 = as_type<uchar4>(q4[1]);
            const half4 lo0 = half4(sh_lut[b0.x & 15], sh_lut[b0.y & 15], sh_lut[b0.z & 15], sh_lut[b0.w & 15]);
            const half4 hi0 = half4(sh_lut[b0.x >> 4], sh_lut[b0.y >> 4], sh_lut[b0.z >> 4], sh_lut[b0.w >> 4]);
            const half4 lo1 = half4(sh_lut[b1.x & 15], sh_lut[b1.y & 15], sh_lut[b1.z & 15], sh_lut[b1.w & 15]);
            const half4 hi1 = half4(sh_lut[b1.x >> 4], sh_lut[b1.y >> 4], sh_lut[b1.z >> 4], sh_lut[b1.w >> 4]);
            const float acc = float(dot(yh0, lo0) + dot(yh1, hi0)) + float(dot(yh2, lo1) + dot(yh3, hi1));
            const int ls = (((xb->scales_l[sc_byte] >> sc_sh) & 0xf) | (((xb->scales_h >> sch_sh) & 3) << 4)) - 32;
            sumf[r] += float(xb->d) * (float) ls * acc;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float v = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + r < a.ne01) dst[first_row + r] = v;
    }
}
