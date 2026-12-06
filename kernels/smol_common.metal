// Shared Apple Silicon Metal primitives for smol-metal.
#include <metal_stdlib>
using namespace metal;

static inline float smol_tg_sum(float v, threadgroup float * sh, ushort tiisg, ushort sgitg, ushort nsg) {
    v = simd_sum(v);
    if (tiisg == 0) sh[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float a = tiisg < nsg ? sh[tiisg] : 0.0f;
        a = simd_sum(a);
        if (tiisg == 0) sh[0] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float res = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

struct smol_norm_args { int32_t n; int32_t nrows; float eps; int32_t w_rows; };

kernel void smol_rmsnorm(
        constant smol_norm_args & a [[buffer(0)]],
        device const float * x      [[buffer(1)]],
        device const float * w      [[buffer(2)]],
        device float *       out    [[buffer(3)]],
        uint   row   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort ntg   [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[32];
    if ((int) row >= a.nrows) return;
    device const float * xr = x + (int64_t) row * a.n;
    device float *       yr = out + (int64_t) row * a.n;
    device const float * wr = w + (int64_t) (a.w_rows > 0 ? ((int) row % a.w_rows) : 0) * a.n;
    float acc = 0.0f;
    for (int i = tid; i < a.n; i += ntg) acc += xr[i] * xr[i];
    acc = smol_tg_sum(acc, sh, tiisg, sgitg, (ntg + 31) / 32);
    const float sc = rsqrt(acc / (float) a.n + a.eps);
    for (int i = tid; i < a.n; i += ntg) yr[i] = xr[i] * sc * wr[i];
}

struct smol_ew_args { int32_t n; float f0; float f1; int32_t i0; };

kernel void smol_silu_mul(
        constant smol_ew_args & a [[buffer(0)]],
        device const float * g    [[buffer(1)]],
        device const float * u    [[buffer(2)]],
        device float *       out  [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) {
        const float gv = g[i];
        out[i] = (gv / (1.0f + exp(-gv))) * u[i];
    }
}

kernel void smol_silu_inplace(
        constant smol_ew_args & a [[buffer(0)]],
        device float * x          [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) {
        const float v = x[i];
        x[i] = v / (1.0f + exp(-v));
    }
}

kernel void smol_add(
        constant smol_ew_args & a [[buffer(0)]],
        device const float * x    [[buffer(1)]],
        device const float * y    [[buffer(2)]],
        device float *       out  [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) out[i] = x[i] + y[i];
}

kernel void smol_scale_inplace(
        constant smol_ew_args & a [[buffer(0)]],
        device float * x          [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
    if ((int) i < a.n) x[i] *= a.f0;
}

struct smol_split_args { int32_t n0; int32_t n1; int32_t T; float scale0; float scale1; };

// Splits packed [T, n0 + n1] into a [T, n0] (* scale0) and b [T, n1] (* scale1)
kernel void smol_split_2d(
        constant smol_split_args & a [[buffer(0)]],
        device const float * src     [[buffer(1)]],
        device float *       dst0    [[buffer(2)]],
        device float *       dst1    [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int i = (int) gid.x;
    const int t = (int) gid.y;
    const int tot = a.n0 + a.n1;
    if (i >= tot || t >= a.T) return;
    const float v = src[(int64_t) t * tot + i];
    if (i < a.n0) dst0[(int64_t) t * a.n0 + i] = v * a.scale0;
    else          dst1[(int64_t) t * a.n1 + (i - a.n0)] = v * a.scale1;
}

struct smol_moe_reduce_args { int32_t n_embd; int32_t topk; int32_t T; int32_t has_shexp; };

kernel void smol_moe_reduce(
        constant smol_moe_reduce_args & a [[buffer(0)]],
        device const float *   y_exp      [[buffer(1)]], // [n_rows, n_embd]
        device const float *   wts        [[buffer(2)]], // [T, topk]
        device const int32_t * rows       [[buffer(3)]], // [T, topk]
        device const float *   shexp      [[buffer(4)]], // [T, n_embd] (optional)
        device const float *   shexp_gate [[buffer(5)]], // [T] (optional, pre-sigmoid)
        device float *         out        [[buffer(6)]], // [T, n_embd]
        uint2 gid [[thread_position_in_grid]]) {
    const int d = (int) gid.x;
    const int t = (int) gid.y;
    if (d >= a.n_embd || t >= a.T) return;
    float acc = 0.0f;
    for (int k = 0; k < a.topk; ++k) {
        const int r = rows[t * a.topk + k];
        const float w = wts[t * a.topk + k];
        if (r >= 0 && w != 0.0f) {
            acc += w * y_exp[(int64_t) r * a.n_embd + d];
        }
    }
    if (a.has_shexp) {
        const float sg = 1.0f / (1.0f + exp(-shexp_gate[t]));
        acc += sg * shexp[(int64_t) t * a.n_embd + d];
    }
    out[(int64_t) t * a.n_embd + d] = acc;
}
