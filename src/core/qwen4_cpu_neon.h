// qwen4_cpu_neon.h: Apple Silicon Firestorm 4-P-Core ARM64 NEON SDOT kernels for Qwen4-35B-A3B.
// Implements IQ1_M MoE expert execution (gate + up + SiLU + down) and Q4_0 dense/HC mat-vec
// for true 8-core GPU + 4-P-core CPU heterogeneous co-execution (63.4 GB/s combined M1 bandwidth!).
#pragma once

#include "core/cpu_hybrid.h"
#include "ggml.h"

#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace qwen4_cpu {

#pragma pack(push, 1)
struct blk_iq1_m {
    uint8_t qs[32];
    uint8_t qh[16];
    uint8_t scales[8];
};
struct blk_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
#pragma pack(pop)

static_assert(sizeof(blk_iq1_m) == 56, "blk_iq1_m size");
static_assert(sizeof(blk_q4_0)  == 18, "blk_q4_0 size");

struct Q4Tables {
    // 16 KB L1-resident signed {-1, 0, +1} grid for IQ1_M SDOT (exact match to iq1s_grid_gpu - 1)
    alignas(64) int8_t iq1m_s8[2048][8];
    bool ready = false;

    void init() {
        if (ready) return;
        for (int i = 0; i < 2048; ++i) {
            const uint32_t g = ink_cpu::iq1s_grid_gpu[i];
            for (int j = 0; j < 4; ++j) {
                const uint8_t b = (uint8_t)((g >> (8 * j)) & 0xFFu);
                iq1m_s8[i][j]     = (int8_t)((b & 0x0Fu) - 1);
                iq1m_s8[i][j + 4] = (int8_t)((b >> 4)    - 1);
            }
        }
        ready = true;
    }
};

static inline const Q4Tables & q4_tables() {
    static Q4Tables t;
    if (!t.ready) t.init();
    return t;
}

// Quantize FP32 activation vector x[0..n-1] (n multiple of 256) into Q8_K blocks + 8-element integer sums for IQ1_M SDOT.
struct PackedQ8K {
    static constexpr int MAX_N = 8192;
    alignas(64) int8_t  q8[MAX_N];
    alignas(64) float   d8[MAX_N / 256];
    alignas(64) int16_t sum8[MAX_N / 8];

    void pack(const float * x, int n) {
        const int nb = n >> 8;
        for (int b = 0; b < nb; ++b) {
            const float * xb = x + (b << 8);
            float32x4_t vmax = vdupq_n_f32(0.0f);
            for (int i = 0; i < 256; i += 16) {
                vmax = vmaxq_f32(vmax, vmaxq_f32(
                    vmaxq_f32(vabsq_f32(vld1q_f32(xb + i +  0)), vabsq_f32(vld1q_f32(xb + i +  4))),
                    vmaxq_f32(vabsq_f32(vld1q_f32(xb + i +  8)), vabsq_f32(vld1q_f32(xb + i + 12)))));
            }
            const float amax = vmaxvq_f32(vmax);
            const float sc   = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv  = amax > 0.0f ? (127.0f / amax) : 0.0f;
            d8[b] = sc;
            const float32x4_t vinv = vdupq_n_f32(inv);
            int8_t  * dst = q8   + (b << 8);
            int16_t * s8  = sum8 + (b << 5);
            for (int i = 0; i < 256; i += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  0), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  4), vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  8), vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
                int16x8_t v0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t v1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                int8x16_t vq = vcombine_s8(vqmovn_s16(v0), vqmovn_s16(v1));
                vst1q_s8(dst + i, vq);
                s8[(i >> 3) + 0] = (int16_t) vaddlv_s8(vget_low_s8(vq));
                s8[(i >> 3) + 1] = (int16_t) vaddlv_s8(vget_high_s8(vq));
            }
        }
    }
};

// Quantize FP32 activation vector x[0..n-1] (n multiple of 32) into Q8_0 blocks for Q4_0 SDOT.
struct PackedQ8_0 {
    static constexpr int MAX_N = 8192;
    alignas(64) int8_t q8[MAX_N];
    alignas(64) float  d8[MAX_N / 32];

    void pack(const float * x, int n) {
        const int nb = n >> 5;
        for (int b = 0; b < nb; ++b) {
            const float * xb = x + (b << 5);
            float32x4_t vm0 = vmaxq_f32(vabsq_f32(vld1q_f32(xb +  0)), vabsq_f32(vld1q_f32(xb +  4)));
            float32x4_t vm1 = vmaxq_f32(vabsq_f32(vld1q_f32(xb +  8)), vabsq_f32(vld1q_f32(xb + 12)));
            float32x4_t vm2 = vmaxq_f32(vabsq_f32(vld1q_f32(xb + 16)), vabsq_f32(vld1q_f32(xb + 20)));
            float32x4_t vm3 = vmaxq_f32(vabsq_f32(vld1q_f32(xb + 24)), vabsq_f32(vld1q_f32(xb + 28)));
            const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
            const float sc   = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv  = amax > 0.0f ? (127.0f / amax) : 0.0f;
            d8[b] = sc;
            const float32x4_t vinv = vdupq_n_f32(inv);
            int8_t * dst = q8 + (b << 5);
            for (int i = 0; i < 32; i += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  0), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  4), vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  8), vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
                int16x8_t v0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t v1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(v0), vqmovn_s16(v1)));
            }
        }
    }
};

// Exact ARM64 NEON SDOT inner product for one IQ1_M row against PackedQ8K
static inline float dot_iq1_m_sdot_row(const blk_iq1_m * row, int nb256, const PackedQ8K & px, const Q4Tables & T) {
    const int32x4_t zero = vdupq_n_s32(0);
    float sumf = 0.0f;
    for (int i = 0; i < nb256; ++i) {
        const blk_iq1_m & blk = row[i];
        const uint16_t * sc = (const uint16_t *) blk.scales;
        const uint16_t su16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        const float d_blk = ink_cpu::fp16_to_f32(su16) * px.d8[i];

        const int8_t  * q8 = px.q8   + (i << 8);
        const int16_t * s8 = px.sum8 + (i << 5);
        const uint8_t * qs = blk.qs;
        const uint8_t * qh = blk.qh;

        int32_t acc_main = 0;
        int32_t acc_delta = 0;

        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t idx0 = qs[0] | (((uint32_t) qh[0] << 8) & 0x700u);
            const uint32_t idx1 = qs[1] | (((uint32_t) qh[0] << 4) & 0x700u);
            const uint32_t idx2 = qs[2] | (((uint32_t) qh[1] << 8) & 0x700u);
            const uint32_t idx3 = qs[3] | (((uint32_t) qh[1] << 4) & 0x700u);

            const int8x16_t w0 = vcombine_s8(vld1_s8(T.iq1m_s8[idx0]), vld1_s8(T.iq1m_s8[idx1]));
            const int8x16_t w1 = vcombine_s8(vld1_s8(T.iq1m_s8[idx2]), vld1_s8(T.iq1m_s8[idx3]));
            const int8x16_t x0 = vld1q_s8(q8 +  0);
            const int8x16_t x1 = vld1q_s8(q8 + 16);

            const int32_t dp0 = vaddvq_s32(vdotq_s32(zero, w0, x0));
            const int32_t dp1 = vaddvq_s32(vdotq_s32(zero, w1, x1));

            const int32_t dl0 = ((qh[0] & 0x08u) ? -s8[0] : s8[0]) + ((qh[0] & 0x80u) ? -s8[1] : s8[1]);
            const int32_t dl1 = ((qh[1] & 0x08u) ? -s8[2] : s8[2]) + ((qh[1] & 0x80u) ? -s8[3] : s8[3]);

            const uint16_t sv = sc[ib >> 1] >> (6 * (ib & 1));
            const int32_t ls0 = (int32_t)(2 * (sv & 7u) + 1);
            const int32_t ls1 = (int32_t)(2 * ((sv >> 3) & 7u) + 1);

            acc_main  += ls0 * dp0 + ls1 * dp1;
            acc_delta += ls0 * dl0 + ls1 * dl1;

            qs += 4;
            qh += 2;
            q8 += 32;
            s8 += 4;
        }
        // IQ1M_DELTA = 0.125f exactly
        sumf += d_blk * ((float) acc_main + 0.125f * (float) acc_delta);
    }
    return sumf;
}

// Fast ARM64 NEON SDOT Q4_0 mat-vec over rows [r0, r1)
static inline void dot_q4_0_sdot_rows(
        const uint8_t * wbase, size_t nb01, int r0, int r1, int nb32,
        const PackedQ8_0 & px, float * out) {
    const uint8x16_t m4b = vdupq_n_u8(0x0fu);
    const int8x16_t  s8b = vdupq_n_s8(8);
    const int32x4_t  zero = vdupq_n_s32(0);

    for (int r = r0; r < r1; ++r) {
        const blk_q4_0 * row = (const blk_q4_0 *)(wbase + (size_t) r * nb01);
        float sumf = 0.0f;
        int ib = 0;
        for (; ib + 1 < nb32; ib += 2) {
            const uint8x16_t q0 = vld1q_u8(row[ib + 0].qs);
            const uint8x16_t q1 = vld1q_u8(row[ib + 1].qs);
            const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), s8b);
            const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8b);
            const int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), s8b);
            const int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8b);

            const int8_t * xp = px.q8 + (ib << 5);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(zero, w0l, vld1q_s8(xp +  0)), w0h, vld1q_s8(xp + 16));
            const int32x4_t p1 = vdotq_s32(vdotq_s32(zero, w1l, vld1q_s8(xp + 32)), w1h, vld1q_s8(xp + 48));

            sumf += ink_cpu::fp16_to_f32(row[ib + 0].d) * px.d8[ib + 0] * (float) vaddvq_s32(p0)
                  + ink_cpu::fp16_to_f32(row[ib + 1].d) * px.d8[ib + 1] * (float) vaddvq_s32(p1);
        }
        for (; ib < nb32; ++ib) {
            const uint8x16_t q0 = vld1q_u8(row[ib].qs);
            const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), s8b);
            const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8b);
            const int8_t * xp = px.q8 + (ib << 5);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(zero, w0l, vld1q_s8(xp + 0)), w0h, vld1q_s8(xp + 16));
            sumf += ink_cpu::fp16_to_f32(row[ib].d) * px.d8[ib] * (float) vaddvq_s32(p0);
        }
        out[r] = sumf;
    }
}

// Run one complete Qwen4 IQ1_M MoE expert (gate + up + SiLU + down) across all 4 Firestorm P-cores!
static inline void run_qwen4_iq1m_expert(
        ink_cpu::PCorePool & pool,
        const uint8_t * gu_ptr, size_t gu_nb01,
        const uint8_t * up_ptr, size_t up_nb01,
        const uint8_t * dn_ptr, size_t dn_nb01,
        int n_embd, int n_ff,
        const PackedQ8K & px_in, PackedQ8K & ph_tmp, float * h_buf, float * y_out) {
    const Q4Tables & T = q4_tables();
    const int nb_e = n_embd >> 8;
    const int nb_f = n_ff   >> 8;
    pool.parallel_for([&](int tid, int nt) {
        const int r0 = (tid * n_ff) / nt;
        const int r1 = ((tid + 1) * n_ff) / nt;
        for (int r = r0; r < r1; ++r) {
            const float g = dot_iq1_m_sdot_row((const blk_iq1_m *)(gu_ptr + (size_t) r * gu_nb01), nb_e, px_in, T);
            const float u = dot_iq1_m_sdot_row((const blk_iq1_m *)(up_ptr + (size_t) r * up_nb01), nb_e, px_in, T);
            h_buf[r] = (g / (1.0f + expf(-g))) * u;
        }
    });
    ph_tmp.pack(h_buf, n_ff);
    pool.parallel_for([&](int tid, int nt) {
        const int r0 = (tid * n_embd) / nt;
        const int r1 = ((tid + 1) * n_embd) / nt;
        for (int r = r0; r < r1; ++r) {
            y_out[r] = dot_iq1_m_sdot_row((const blk_iq1_m *)(dn_ptr + (size_t) r * dn_nb01), nb_f, ph_tmp, T);
        }
    });
}

// Run a slice [row_start, row_end) of a Q4_0 mat-vec across all 4 Firestorm P-cores!
static inline void run_q4_0_slice(
        ink_cpu::PCorePool & pool,
        const uint8_t * wbase, size_t nb01, int n_in,
        int row_start, int row_end, const float * x, PackedQ8_0 & px, float * out) {
    px.pack(x, n_in);
    const int nb32 = n_in >> 5;
    const int nrows = row_end - row_start;
    pool.parallel_for([&](int tid, int nt) {
        const int r0 = row_start + (tid * nrows) / nt;
        const int r1 = row_start + ((tid + 1) * nrows) / nt;
        dot_q4_0_sdot_rows(wbase, nb01, r0, r1, nb32, px, out);
    });
}

} // namespace qwen4_cpu
