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

    // 4. Renormalize softmax weights over active cached experts
    if (tiisg == 0) {
        float mx = -1e30f;
        for (int k = 0; k < a.topk; ++k) {
            if (picked_sl[k] >= 0 && picked_lg[k] > mx) mx = picked_lg[k];
        }
        float sum = 0.0f;
        float p[16];
        for (int k = 0; k < a.topk; ++k) {
            if (picked_sl[k] >= 0) { p[k] = exp(picked_lg[k] - mx); sum += p[k]; }
            else                   { p[k] = 0.0f; }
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
