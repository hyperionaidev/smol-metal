// cpu_hybrid.h: Apple M1 Firestorm P-core ARM NEON FP16 heterogeneous MoE + LM-head compute engine.
// Designed for zero-copy unified memory (MTLResourceStorageModeShared) parallel execution with Metal GPU
// inside a single command buffer via MTLSharedEvent.
#pragma once

#include "cpu_tables.h"
#include "inkpack.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#define INK_ARM_NEON_FP16 1
#else
#define INK_ARM_NEON_FP16 0
#endif

namespace ink_cpu {

// ------------------------------------------------------------------ exact ggml block layouts
#pragma pack(push, 1)
struct blk_q2_0    { uint16_t d; uint8_t qs[16]; };
struct blk_nvfp4   { uint8_t d[4]; uint8_t qs[32]; };
struct blk_q3_K    { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct blk_iq2_xxs { uint16_t d; uint16_t qs[32]; };
struct blk_iq2_xs  { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
struct blk_iq2_s   { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };
struct blk_iq1_s   { uint16_t d; uint8_t qs[32]; uint16_t qh[8]; };
#pragma pack(pop)

static_assert(sizeof(blk_q2_0)    == 18,  "blk_q2_0 size");
static_assert(sizeof(blk_nvfp4)   == 36,  "blk_nvfp4 size");
static_assert(sizeof(blk_q3_K)    == 110, "blk_q3_K size");
static_assert(sizeof(blk_iq2_xxs) == 66,  "blk_iq2_xxs size");
static_assert(sizeof(blk_iq2_xs)  == 74,  "blk_iq2_xs size");
static_assert(sizeof(blk_iq2_s)   == 82,  "blk_iq2_s size");
static_assert(sizeof(blk_iq1_s)   == 50,  "blk_iq1_s size");

static inline float fp16_to_f32(uint16_t h) {
#if INK_ARM_NEON_FP16
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float) v;
#else
    return ggml_fp16_to_fp32(h);
#endif
}

static inline uint16_t f32_to_fp16_bits(float x) {
#if INK_ARM_NEON_FP16
    __fp16 v = (__fp16) x;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
#else
    return ggml_fp32_to_fp16(x);
#endif
}

static inline float ue4m3_to_fp32(uint8_t x) {
    if (x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;
    if (e == 0) return m * (1.0f / 512.0f);
    uint32_t bits = (uint32_t) (((e + 120) << 23) | (m << 20));
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float situ_scalar(float g, float u, float beta, float lambda) {
    return beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g))) * lambda * tanhf(u / lambda);
}

// ------------------------------------------------------------------ L1-resident precomputed FP16 LUTs
// Pre-scaling IQ2_XXS/IQ2_XS/IQ2_S grids by 0.25f is exact in IEEE-754 FP16 (exponent - 2),
// prevents any FP16 accumulator overflow on outlier activations, and removes the final *0.25f multiply.
struct Tables {
    alignas(64) uint16_t sign8_mask[256][8];        // 4 KB: bit j -> 0x8000 if set else 0x0000
    alignas(64) uint16_t ksigns_mask[128][8];       // 2 KB: ksigns_iq2xs[s] -> FP16 sign XOR mask
    alignas(64) uint64_t sign8_64[256];             // 2 KB: byte-wise 0xFF/0x00 mask for SDOT two's-comp negate
    alignas(64) uint64_t ksigns64[128];             // 1 KB: ksigns_iq2xs[s] -> 8-byte 0xFF/0x00 mask
    alignas(64) uint16_t iq2xxs_f16[256][8];        // 4 KB: 0.25 * grid byte as FP16 bits
    alignas(64) uint16_t iq2xs_f16[512][8];         // 8 KB: 0.25 * grid byte as FP16 bits
    alignas(64) uint16_t iq2s_f16[1024][8];         // 16 KB: 0.25 * grid byte as FP16 bits
    alignas(64) uint16_t iq1s_f16[2048][8];         // 32 KB: nibble as FP16 bits
    alignas(64) float    ue4m3[256];                // 1 KB
    alignas(64) int8_t   nvfp4_x2[16];              // 16 B: 2 * kvalues_mxfp4_f (exact int8!)
    bool ready = false;

    void init() {
        if (ready) return;
        for (int s = 0; s < 256; ++s) {
            uint64_t m64 = 0;
            for (int j = 0; j < 8; ++j) {
                sign8_mask[s][j] = (s & (1 << j)) ? 0x8000u : 0x0000u;
                if (s & (1 << j)) m64 |= (0xFFULL << (8 * j));
            }
            sign8_64[s] = m64;
        }
        for (int s = 0; s < 128; ++s) {
            uint8_t m = ksigns_iq2xs[s];
            uint64_t m64 = 0;
            for (int j = 0; j < 8; ++j) {
                ksigns_mask[s][j] = (m & (1 << j)) ? 0x8000u : 0x0000u;
                if (m & (1 << j)) m64 |= (0xFFULL << (8 * j));
            }
            ksigns64[s] = m64;
        }
        for (int i = 0; i < 256; ++i) {
            uint64_t g = iq2xxs_grid[i];
            for (int j = 0; j < 8; ++j) iq2xxs_f16[i][j] = f32_to_fp16_bits(0.25f * (float)((g >> (8 * j)) & 0xFFu));
        }
        for (int i = 0; i < 512; ++i) {
            uint64_t g = iq2xs_grid[i];
            for (int j = 0; j < 8; ++j) iq2xs_f16[i][j] = f32_to_fp16_bits(0.25f * (float)((g >> (8 * j)) & 0xFFu));
        }
        for (int i = 0; i < 1024; ++i) {
            uint64_t g = iq2s_grid[i];
            for (int j = 0; j < 8; ++j) iq2s_f16[i][j] = f32_to_fp16_bits(0.25f * (float)((g >> (8 * j)) & 0xFFu));
        }
        for (int i = 0; i < 2048; ++i) {
            uint32_t g = iq1s_grid_gpu[i];
            // Match ink_dot8_iq1s_h: f0 = b & 0x0F (lanes 0..3), f1 = b >> 4 (lanes 4..7)
            for (int j = 0; j < 4; ++j) {
                uint8_t b = (uint8_t)((g >> (8 * j)) & 0xFFu);
                iq1s_f16[i][j]     = f32_to_fp16_bits((float)(b & 0x0Fu));
                iq1s_f16[i][j + 4] = f32_to_fp16_bits((float)(b >> 4));
            }
        }
        for (int i = 0; i < 256; ++i) ue4m3[i] = ue4m3_to_fp32((uint8_t) i);
        const int8_t nv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        memcpy(nvfp4_x2, nv, 16);
        ready = true;
    }
};

static inline Tables & tables() {
    static Tables t;
    if (!t.ready) t.init();
    return t;
}

// ------------------------------------------------------------------ Input pre-packing helpers (L1-hot)
struct PackedX {
    static constexpr int MAX_N = 2304;
#if INK_ARM_NEON_FP16
    alignas(64) __fp16 x16[MAX_N];
#else
    alignas(64) float  x16[MAX_N];
#endif
    alignas(64) float sum32[MAX_N / 32]; // 32-elem sums for IQ1_S
    alignas(64) float sum64[MAX_N / 64]; // 64-elem sums for INK_Q2L64 (FP16)
    alignas(64) float sum128[MAX_N / 128]; // 128-elem sums for INK_Q2L128 (FP16)
    alignas(64) float sum64_q8[MAX_N / 64]; // 64-elem sums of quantized q8*d8 for exact SDOT cancellation
    alignas(64) float sum128_q8[MAX_N / 128];
    alignas(64) int8_t q8[MAX_N];        // Q8_K int8 quants (per 256-elem block) for ARM NEON SDOT
    alignas(64) float  d8[MAX_N / 256];  // Q8_K scales
    bool has_q8 = false;

    void pack_q8(const float * x, int n) {
        for (int b = 0; b < n / 256; ++b) {
            const float * xb = x + b * 256;
#if INK_ARM_NEON_FP16
            float32x4_t vmax = vdupq_n_f32(0.0f);
            for (int i = 0; i < 256; i += 16) {
                vmax = vmaxq_f32(vmax, vmaxq_f32(vmaxq_f32(vabsq_f32(vld1q_f32(xb + i +  0)), vabsq_f32(vld1q_f32(xb + i +  4))),
                                                 vmaxq_f32(vabsq_f32(vld1q_f32(xb + i +  8)), vabsq_f32(vld1q_f32(xb + i + 12)))));
            }
            const float amax = vmaxvq_f32(vmax);
            const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = scale > 0.0f ? 127.0f / amax : 0.0f;
            d8[b] = scale;
            const float32x4_t vinv = vdupq_n_f32(inv);
            int8_t * dst = q8 + b * 256;
            for (int q = 0; q < 4; ++q) {
                int32_t qs = 0;
                for (int i = q * 64; i < (q + 1) * 64; i += 16) {
                    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  0), vinv));
                    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  4), vinv));
                    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  8), vinv));
                    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
                    int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                    int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                    int8x16_t vq = vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1));
                    vst1q_s8(dst + i, vq);
                    qs += vaddlvq_s8(vq);
                }
                sum64_q8[b * 4 + q] = (float) qs * scale;
            }
            sum128_q8[b * 2 + 0] = sum64_q8[b * 4 + 0] + sum64_q8[b * 4 + 1];
            sum128_q8[b * 2 + 1] = sum64_q8[b * 4 + 2] + sum64_q8[b * 4 + 3];
#else
            float amax = 0.0f;
            for (int i = 0; i < 256; ++i) amax = fmaxf(amax, fabsf(xb[i]));
            const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = scale > 0.0f ? 127.0f / amax : 0.0f;
            d8[b] = scale;
            for (int q = 0; q < 4; ++q) {
                int32_t qs = 0;
                for (int i = q * 64; i < (q + 1) * 64; ++i) {
                    int v = (int) lroundf(xb[i] * inv);
                    int8_t iv = (int8_t)(v < -127 ? -127 : (v > 127 ? 127 : v));
                    q8[b * 256 + i] = iv;
                    qs += iv;
                }
                sum64_q8[b * 4 + q] = (float) qs * scale;
            }
            sum128_q8[b * 2 + 0] = sum64_q8[b * 4 + 0] + sum64_q8[b * 4 + 1];
            sum128_q8[b * 2 + 1] = sum64_q8[b * 4 + 2] + sum64_q8[b * 4 + 3];
#endif
        }
        has_q8 = true;
    }

    void pack(const float * x, int n) {
#if INK_ARM_NEON_FP16
        for (int i = 0; i < n; i += 32) {
            float16x8_t v0 = vcombine_f16(vcvt_f16_f32(vld1q_f32(x + i +  0)), vcvt_f16_f32(vld1q_f32(x + i +  4)));
            float16x8_t v1 = vcombine_f16(vcvt_f16_f32(vld1q_f32(x + i +  8)), vcvt_f16_f32(vld1q_f32(x + i + 12)));
            float16x8_t v2 = vcombine_f16(vcvt_f16_f32(vld1q_f32(x + i + 16)), vcvt_f16_f32(vld1q_f32(x + i + 20)));
            float16x8_t v3 = vcombine_f16(vcvt_f16_f32(vld1q_f32(x + i + 24)), vcvt_f16_f32(vld1q_f32(x + i + 28)));
            vst1q_f16(x16 + i +  0, v0);
            vst1q_f16(x16 + i +  8, v1);
            vst1q_f16(x16 + i + 16, v2);
            vst1q_f16(x16 + i + 24, v3);
            float16x8_t vs = vaddq_f16(vaddq_f16(v0, v1), vaddq_f16(v2, v3));
            float32x4_t s32 = vaddq_f32(vcvt_f32_f16(vget_low_f16(vs)), vcvt_f32_f16(vget_high_f16(vs)));
            sum32[i >> 5] = vaddvq_f32(s32);
        }
#else
        for (int i = 0; i < n; i += 32) {
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) { x16[i + j] = x[i + j]; s += x[i + j]; }
            sum32[i >> 5] = s;
        }
#endif
        for (int b = 0; b < n / 64; ++b) sum64[b] = sum32[2 * b] + sum32[2 * b + 1];
        for (int b = 0; b < n / 128; ++b) sum128[b] = sum64[2 * b] + sum64[2 * b + 1];
    }
};

// De-interleaved activation buffer for Q2_0 & NVFP4 down projection (2.3 KB total, L1d resident)
struct PackedH {
    static constexpr int MAX_FF = 1152;
#if INK_ARM_NEON_FP16
    alignas(64) __fp16 h_q2[MAX_FF];    // per 64-elem block: [lane0(16), lane1(16), lane2(16), lane3(16)]
    alignas(64) __fp16 h_lin[MAX_FF];   // linear FP16 for NVFP4
#else
    alignas(64) float  h_q2[MAX_FF];
    alignas(64) float  h_lin[MAX_FF];
#endif
    alignas(64) float sum64[MAX_FF / 64];
    alignas(64) float sum128[MAX_FF / 128];
    alignas(64) int8_t h_q2_q8[MAX_FF];  // de-interleaved int8 for Q2_0 SDOT
    alignas(64) int8_t h_lin_q8[MAX_FF]; // linear int8 for INK_Q2L SDOT (zero vld4q!)
    alignas(64) float  dh[MAX_FF / 64];

    void pack_for_q2_q8(const float * h, int n_ff) {
        for (int b = 0; b < n_ff; b += 64) {
            const float * hb = h + b;
#if INK_ARM_NEON_FP16
            float32x4_t vmax = vdupq_n_f32(0.0f);
            for (int i = 0; i < 64; i += 16) {
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(hb + i +  0)));
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(hb + i +  4)));
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(hb + i +  8)));
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(hb + i + 12)));
            }
            const float amax = vmaxvq_f32(vmax);
            const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = scale > 0.0f ? 127.0f / amax : 0.0f;
            dh[b >> 6] = scale;
            const float32x4_t vinv = vdupq_n_f32(inv);
            alignas(16) int8_t tmp[64];
            for (int i = 0; i < 64; i += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hb + i +  0), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hb + i +  4), vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hb + i +  8), vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hb + i + 12), vinv));
                int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_s8(tmp + i, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
            }
            int8x16x4_t d = vld4q_s8(tmp);
            int8_t * dst = h_q2_q8 + b;
            vst1q_s8(dst +  0, d.val[0]);
            vst1q_s8(dst + 16, d.val[1]);
            vst1q_s8(dst + 32, d.val[2]);
            vst1q_s8(dst + 48, d.val[3]);
#else
            float amax = 0.0f;
            for (int j = 0; j < 64; ++j) amax = fmaxf(amax, fabsf(hb[j]));
            const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = scale > 0.0f ? 127.0f / amax : 0.0f;
            dh[b >> 6] = scale;
            for (int j = 0; j < 16; ++j) {
                for (int k = 0; k < 4; ++k) {
                    int v = (int) lroundf(hb[4 * j + k] * inv);
                    h_q2_q8[b + k * 16 + j] = (int8_t)(v < -127 ? -127 : (v > 127 ? 127 : v));
                }
            }
#endif
        }
    }

    void pack_for_q2(const float * h, int n_ff) {
#if INK_ARM_NEON_FP16
        for (int b = 0; b < n_ff; b += 64) {
            float16x8_t lin[8];
            float16x8_t vs = vdupq_n_f16((__fp16)0.0f);
            for (int k = 0; k < 8; ++k) {
                lin[k] = vcombine_f16(vcvt_f16_f32(vld1q_f32(h + b + k * 8)),
                                      vcvt_f16_f32(vld1q_f32(h + b + k * 8 + 4)));
                vst1q_f16(h_lin + b + k * 8, lin[k]);
                vs = vaddq_f16(vs, lin[k]);
            }
            sum64[b >> 6] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(vs)), vcvt_f32_f16(vget_high_f16(vs))));
            // De-interleave 64 elements into 4 lanes of 16 using vld4q_f16!
            float16x8x4_t lo = vld4q_f16(h_lin + b);
            float16x8x4_t hi = vld4q_f16(h_lin + b + 32);
            __fp16 * dst = h_q2 + b;
            vst1q_f16(dst +  0, lo.val[0]); vst1q_f16(dst +  8, hi.val[0]);
            vst1q_f16(dst + 16, lo.val[1]); vst1q_f16(dst + 24, hi.val[1]);
            vst1q_f16(dst + 32, lo.val[2]); vst1q_f16(dst + 40, hi.val[2]);
            vst1q_f16(dst + 48, lo.val[3]); vst1q_f16(dst + 56, hi.val[3]);
        }
#else
        for (int b = 0; b < n_ff; b += 64) {
            float s = 0.0f;
            for (int j = 0; j < 64; ++j) { h_lin[b + j] = h[b + j]; s += h[b + j]; }
            sum64[b >> 6] = s;
            for (int j = 0; j < 16; ++j) {
                h_q2[b +  0 + j] = h[b + 4 * j + 0];
                h_q2[b + 16 + j] = h[b + 4 * j + 1];
                h_q2[b + 32 + j] = h[b + 4 * j + 2];
                h_q2[b + 48 + j] = h[b + 4 * j + 3];
            }
        }
#endif
    }

    void pack_linear(const float * h, int n_ff) {
#if INK_ARM_NEON_FP16
        for (int b = 0; b < n_ff; b += 64) {
            float16x8_t vs = vdupq_n_f16((__fp16)0.0f);
            for (int k = 0; k < 8; ++k) {
                float16x8_t v = vcombine_f16(vcvt_f16_f32(vld1q_f32(h + b + k * 8)),
                                             vcvt_f16_f32(vld1q_f32(h + b + k * 8 + 4)));
                vst1q_f16(h_lin + b + k * 8, v);
                vs = vaddq_f16(vs, v);
            }
            sum64[b >> 6] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(vs)), vcvt_f32_f16(vget_high_f16(vs))));
        }
#else
        for (int b = 0; b < n_ff; b += 64) {
            float s = 0.0f;
            for (int j = 0; j < 64; ++j) { h_lin[b + j] = h[b + j]; s += h[b + j]; }
            sum64[b >> 6] = s;
        }
#endif
        for (int b = 0; b < n_ff / 128; ++b) sum128[b] = sum64[2 * b] + sum64[2 * b + 1];
    }

    void pack_for_q2l_q8(const float * h, int n_ff) {
        for (int b = 0; b < n_ff; b += 64) {
            const float * hb = h + b;
#if INK_ARM_NEON_FP16
            float32x4_t vmax = vdupq_n_f32(0.0f);
            for (int i = 0; i < 64; i += 16) {
                vmax = vmaxq_f32(vmax, vmaxq_f32(vmaxq_f32(vabsq_f32(vld1q_f32(hb + i +  0)), vabsq_f32(vld1q_f32(hb + i +  4))),
                                                 vmaxq_f32(vabsq_f32(vld1q_f32(hb + i +  8)), vabsq_f32(vld1q_f32(hb + i + 12)))));
            }
            const float amax = vmaxvq_f32(vmax);
            const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = scale > 0.0f ? 127.0f / amax : 0.0f;
            dh[b >> 6] = scale;
            const float32x4_t vinv = vdupq_n_f32(inv);
            int8_t * dst = h_lin_q8 + b;
            int32_t qs = 0;
            for (int i = 0; i < 64; i += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hb + i +  0), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hb + i +  4), vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hb + i +  8), vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(hb + i + 12), vinv));
                int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                int8x16_t vq = vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1));
                vst1q_s8(dst + i, vq);
                qs += vaddlvq_s8(vq);
            }
            sum64[b >> 6] = (float) qs * scale;
#else
            float amax = 0.0f;
            for (int j = 0; j < 64; ++j) amax = fmaxf(amax, fabsf(hb[j]));
            const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = scale > 0.0f ? 127.0f / amax : 0.0f;
            dh[b >> 6] = scale;
            int32_t qs = 0;
            for (int j = 0; j < 64; ++j) {
                int v = (int) lroundf(hb[j] * inv);
                int8_t iv = (int8_t)(v < -127 ? -127 : (v > 127 ? 127 : v));
                h_lin_q8[b + j] = iv;
                qs += iv;
            }
            sum64[b >> 6] = (float) qs * scale;
#endif
        }
        for (int b = 0; b < n_ff / 128; ++b) sum128[b] = sum64[2 * b] + sum64[2 * b + 1];
    }
};

// ------------------------------------------------------------------ ARM NEON FP16 Dot Product Kernels
#if INK_ARM_NEON_FP16

static inline float hsum_f16x8(float16x8_t v) {
    return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
}

// Compute 1 pair (gate row r + up row r+n_ff) for IQ2_XXS
// Uses L1-hot ksigns_mask + k_sc + superblock FP16 accumulation (only 1 hsum/row!).
static inline void dot_pair_iq2_xxs(
        const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb,
        const PackedX & px, const Tables & T, float & out_g, float & out_u) {
    static const __fp16 k_sc[16] = {
        0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f,
        8.5f, 9.5f, 10.5f, 11.5f, 12.5f, 13.5f, 14.5f, 15.5f
    };
    const blk_iq2_xxs * rg = (const blk_iq2_xxs *)(ebase + (size_t) r * nb01);
    const blk_iq2_xxs * ru = (const blk_iq2_xxs *)(ebase + (size_t)(r + n_ff) * nb01);
    float32x4_t sg_v = vdupq_n_f32(0.0f);
    float32x4_t su_v = vdupq_n_f32(0.0f);

    for (int ibl = 0; ibl < nb; ++ibl) {
        const float dg_blk = fp16_to_f32(rg[ibl].d);
        const float du_blk = fp16_to_f32(ru[ibl].d);
        const uint16_t * qg = rg[ibl].qs;
        const uint16_t * qu = ru[ibl].qs;
        const __fp16 * xp = px.x16 + ibl * 256;
        float16x8_t bg = vdupq_n_f16((__fp16)0.0f);
        float16x8_t bu = vdupq_n_f16((__fp16)0.0f);

        for (int ib = 0; ib < 8; ++ib) {
            const float16x8_t y0 = vld1q_f16(xp + ib * 32 +  0);
            const float16x8_t y1 = vld1q_f16(xp + ib * 32 +  8);
            const float16x8_t y2 = vld1q_f16(xp + ib * 32 + 16);
            const float16x8_t y3 = vld1q_f16(xp + ib * 32 + 24);
            // Gate
            {
                uint32_t a01, a32;
                memcpy(&a01, qg + 4 * ib,     4);
                memcpy(&a32, qg + 4 * ib + 2, 4);
                uint16x8_t w0 = veorq_u16(vld1q_u16(T.iq2xxs_f16[ a01        & 255u]), vld1q_u16(T.ksigns_mask[ a32        & 127u]));
                uint16x8_t w1 = veorq_u16(vld1q_u16(T.iq2xxs_f16[(a01 >>  8) & 255u]), vld1q_u16(T.ksigns_mask[(a32 >>  7) & 127u]));
                uint16x8_t w2 = veorq_u16(vld1q_u16(T.iq2xxs_f16[(a01 >> 16) & 255u]), vld1q_u16(T.ksigns_mask[(a32 >> 14) & 127u]));
                uint16x8_t w3 = veorq_u16(vld1q_u16(T.iq2xxs_f16[(a01 >> 24) & 255u]), vld1q_u16(T.ksigns_mask[(a32 >> 21) & 127u]));
                float16x8_t acc = vmulq_f16(vreinterpretq_f16_u16(w0), y0);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(w1), y1);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(w2), y2);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(w3), y3);
                bg = vfmaq_n_f16(bg, acc, k_sc[a32 >> 28]);
            }
            // Up
            {
                uint32_t a01, a32;
                memcpy(&a01, qu + 4 * ib,     4);
                memcpy(&a32, qu + 4 * ib + 2, 4);
                uint16x8_t w0 = veorq_u16(vld1q_u16(T.iq2xxs_f16[ a01        & 255u]), vld1q_u16(T.ksigns_mask[ a32        & 127u]));
                uint16x8_t w1 = veorq_u16(vld1q_u16(T.iq2xxs_f16[(a01 >>  8) & 255u]), vld1q_u16(T.ksigns_mask[(a32 >>  7) & 127u]));
                uint16x8_t w2 = veorq_u16(vld1q_u16(T.iq2xxs_f16[(a01 >> 16) & 255u]), vld1q_u16(T.ksigns_mask[(a32 >> 14) & 127u]));
                uint16x8_t w3 = veorq_u16(vld1q_u16(T.iq2xxs_f16[(a01 >> 24) & 255u]), vld1q_u16(T.ksigns_mask[(a32 >> 21) & 127u]));
                float16x8_t acc = vmulq_f16(vreinterpretq_f16_u16(w0), y0);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(w1), y1);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(w2), y2);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(w3), y3);
                bu = vfmaq_n_f16(bu, acc, k_sc[a32 >> 28]);
            }
        }
        sg_v = vfmaq_n_f32(sg_v, vaddq_f32(vcvt_f32_f16(vget_low_f16(bg)), vcvt_f32_f16(vget_high_f16(bg))), dg_blk);
        su_v = vfmaq_n_f32(su_v, vaddq_f32(vcvt_f32_f16(vget_low_f16(bu)), vcvt_f32_f16(vget_high_f16(bu))), du_blk);
    }
    out_g = vaddvq_f32(sg_v);
    out_u = vaddvq_f32(su_v);
}

static inline void dot_pair_iq2_xs(
        const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb,
        const PackedX & px, const Tables & T, float & out_g, float & out_u) {
    const blk_iq2_xs * rg = (const blk_iq2_xs *)(ebase + (size_t) r * nb01);
    const blk_iq2_xs * ru = (const blk_iq2_xs *)(ebase + (size_t)(r + n_ff) * nb01);
    float32x4_t sg_v = vdupq_n_f32(0.0f);
    float32x4_t su_v = vdupq_n_f32(0.0f);

    for (int ibl = 0; ibl < nb; ++ibl) {
        const float dg_blk = fp16_to_f32(rg[ibl].d);
        const float du_blk = fp16_to_f32(ru[ibl].d);
        const __fp16 * xp = px.x16 + ibl * 256;
        float16x8_t bg = vdupq_n_f16((__fp16)0.0f);
        float16x8_t bu = vdupq_n_f16((__fp16)0.0f);

        for (int ib = 0; ib < 8; ++ib) {
            const float16x8_t y0 = vld1q_f16(xp + ib * 32 +  0);
            const float16x8_t y1 = vld1q_f16(xp + ib * 32 +  8);
            const float16x8_t y2 = vld1q_f16(xp + ib * 32 + 16);
            const float16x8_t y3 = vld1q_f16(xp + ib * 32 + 24);
            {
                const uint16_t * q2 = rg[ibl].qs + 4 * ib;
                const uint8_t scb = rg[ibl].scales[ib];
                uint16x8_t w0 = veorq_u16(vld1q_u16(T.iq2xs_f16[q2[0] & 511u]), vld1q_u16(T.ksigns_mask[q2[0] >> 9]));
                uint16x8_t w1 = veorq_u16(vld1q_u16(T.iq2xs_f16[q2[1] & 511u]), vld1q_u16(T.ksigns_mask[q2[1] >> 9]));
                uint16x8_t w2 = veorq_u16(vld1q_u16(T.iq2xs_f16[q2[2] & 511u]), vld1q_u16(T.ksigns_mask[q2[2] >> 9]));
                uint16x8_t w3 = veorq_u16(vld1q_u16(T.iq2xs_f16[q2[3] & 511u]), vld1q_u16(T.ksigns_mask[q2[3] >> 9]));
                float16x8_t s1 = vfmaq_f16(vmulq_f16(vreinterpretq_f16_u16(w0), y0), vreinterpretq_f16_u16(w1), y1);
                float16x8_t s2 = vfmaq_f16(vmulq_f16(vreinterpretq_f16_u16(w2), y2), vreinterpretq_f16_u16(w3), y3);
                bg = vfmaq_n_f16(bg, s1, (__fp16)(0.5f + (float)(scb & 0xf)));
                bg = vfmaq_n_f16(bg, s2, (__fp16)(0.5f + (float)(scb >> 4)));
            }
            {
                const uint16_t * q2 = ru[ibl].qs + 4 * ib;
                const uint8_t scb = ru[ibl].scales[ib];
                uint16x8_t w0 = veorq_u16(vld1q_u16(T.iq2xs_f16[q2[0] & 511u]), vld1q_u16(T.ksigns_mask[q2[0] >> 9]));
                uint16x8_t w1 = veorq_u16(vld1q_u16(T.iq2xs_f16[q2[1] & 511u]), vld1q_u16(T.ksigns_mask[q2[1] >> 9]));
                uint16x8_t w2 = veorq_u16(vld1q_u16(T.iq2xs_f16[q2[2] & 511u]), vld1q_u16(T.ksigns_mask[q2[2] >> 9]));
                uint16x8_t w3 = veorq_u16(vld1q_u16(T.iq2xs_f16[q2[3] & 511u]), vld1q_u16(T.ksigns_mask[q2[3] >> 9]));
                float16x8_t s1 = vfmaq_f16(vmulq_f16(vreinterpretq_f16_u16(w0), y0), vreinterpretq_f16_u16(w1), y1);
                float16x8_t s2 = vfmaq_f16(vmulq_f16(vreinterpretq_f16_u16(w2), y2), vreinterpretq_f16_u16(w3), y3);
                bu = vfmaq_n_f16(bu, s1, (__fp16)(0.5f + (float)(scb & 0xf)));
                bu = vfmaq_n_f16(bu, s2, (__fp16)(0.5f + (float)(scb >> 4)));
            }
        }
        sg_v = vfmaq_n_f32(sg_v, vaddq_f32(vcvt_f32_f16(vget_low_f16(bg)), vcvt_f32_f16(vget_high_f16(bg))), dg_blk);
        su_v = vfmaq_n_f32(su_v, vaddq_f32(vcvt_f32_f16(vget_low_f16(bu)), vcvt_f32_f16(vget_high_f16(bu))), du_blk);
    }
    out_g = vaddvq_f32(sg_v);
    out_u = vaddvq_f32(su_v);
}

static inline void dot_pair_iq2_s(
        const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb,
        const PackedX & px, const Tables & T, float & out_g, float & out_u) {
    const blk_iq2_s * rg = (const blk_iq2_s *)(ebase + (size_t) r * nb01);
    const blk_iq2_s * ru = (const blk_iq2_s *)(ebase + (size_t)(r + n_ff) * nb01);
    float32x4_t sg_v = vdupq_n_f32(0.0f);
    float32x4_t su_v = vdupq_n_f32(0.0f);

    for (int ibl = 0; ibl < nb; ++ibl) {
        const float dg_blk = fp16_to_f32(rg[ibl].d);
        const float du_blk = fp16_to_f32(ru[ibl].d);
        const __fp16 * xp = px.x16 + ibl * 256;
        float16x8_t bg = vdupq_n_f16((__fp16)0.0f);
        float16x8_t bu = vdupq_n_f16((__fp16)0.0f);

        for (int ib = 0; ib < 8; ++ib) {
            const float16x8_t y0 = vld1q_f16(xp + ib * 32 +  0);
            const float16x8_t y1 = vld1q_f16(xp + ib * 32 +  8);
            const float16x8_t y2 = vld1q_f16(xp + ib * 32 + 16);
            const float16x8_t y3 = vld1q_f16(xp + ib * 32 + 24);
            {
                const uint8_t * qs = rg[ibl].qs + 4 * ib;
                const uint8_t * signs = qs + 32;
                const uint32_t qh = rg[ibl].qh[ib];
                const uint8_t scb = rg[ibl].scales[ib];
                uint16x8_t w0 = veorq_u16(vld1q_u16(T.iq2s_f16[qs[0] | ((qh << 8) & 0x300u)]), vld1q_u16(T.sign8_mask[signs[0]]));
                uint16x8_t w1 = veorq_u16(vld1q_u16(T.iq2s_f16[qs[1] | ((qh << 6) & 0x300u)]), vld1q_u16(T.sign8_mask[signs[1]]));
                uint16x8_t w2 = veorq_u16(vld1q_u16(T.iq2s_f16[qs[2] | ((qh << 4) & 0x300u)]), vld1q_u16(T.sign8_mask[signs[2]]));
                uint16x8_t w3 = veorq_u16(vld1q_u16(T.iq2s_f16[qs[3] | ((qh << 2) & 0x300u)]), vld1q_u16(T.sign8_mask[signs[3]]));
                float16x8_t s1 = vfmaq_f16(vmulq_f16(vreinterpretq_f16_u16(w0), y0), vreinterpretq_f16_u16(w1), y1);
                float16x8_t s2 = vfmaq_f16(vmulq_f16(vreinterpretq_f16_u16(w2), y2), vreinterpretq_f16_u16(w3), y3);
                bg = vfmaq_n_f16(bg, s1, (__fp16)(0.5f + (float)(scb & 0xf)));
                bg = vfmaq_n_f16(bg, s2, (__fp16)(0.5f + (float)(scb >> 4)));
            }
            {
                const uint8_t * qs = ru[ibl].qs + 4 * ib;
                const uint8_t * signs = qs + 32;
                const uint32_t qh = ru[ibl].qh[ib];
                const uint8_t scb = ru[ibl].scales[ib];
                uint16x8_t w0 = veorq_u16(vld1q_u16(T.iq2s_f16[qs[0] | ((qh << 8) & 0x300u)]), vld1q_u16(T.sign8_mask[signs[0]]));
                uint16x8_t w1 = veorq_u16(vld1q_u16(T.iq2s_f16[qs[1] | ((qh << 6) & 0x300u)]), vld1q_u16(T.sign8_mask[signs[1]]));
                uint16x8_t w2 = veorq_u16(vld1q_u16(T.iq2s_f16[qs[2] | ((qh << 4) & 0x300u)]), vld1q_u16(T.sign8_mask[signs[2]]));
                uint16x8_t w3 = veorq_u16(vld1q_u16(T.iq2s_f16[qs[3] | ((qh << 2) & 0x300u)]), vld1q_u16(T.sign8_mask[signs[3]]));
                float16x8_t s1 = vfmaq_f16(vmulq_f16(vreinterpretq_f16_u16(w0), y0), vreinterpretq_f16_u16(w1), y1);
                float16x8_t s2 = vfmaq_f16(vmulq_f16(vreinterpretq_f16_u16(w2), y2), vreinterpretq_f16_u16(w3), y3);
                bu = vfmaq_n_f16(bu, s1, (__fp16)(0.5f + (float)(scb & 0xf)));
                bu = vfmaq_n_f16(bu, s2, (__fp16)(0.5f + (float)(scb >> 4)));
            }
        }
        sg_v = vfmaq_n_f32(sg_v, vaddq_f32(vcvt_f32_f16(vget_low_f16(bg)), vcvt_f32_f16(vget_high_f16(bg))), dg_blk);
        su_v = vfmaq_n_f32(su_v, vaddq_f32(vcvt_f32_f16(vget_low_f16(bu)), vcvt_f32_f16(vget_high_f16(bu))), du_blk);
    }
    out_g = vaddvq_f32(sg_v);
    out_u = vaddvq_f32(su_v);
}

static inline void dot_pair_iq1_s(
        const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb,
        const PackedX & px, const Tables & T, float & out_g, float & out_u) {
    const blk_iq1_s * rg = (const blk_iq1_s *)(ebase + (size_t) r * nb01);
    const blk_iq1_s * ru = (const blk_iq1_s *)(ebase + (size_t)(r + n_ff) * nb01);
    float32x4_t sg_v = vdupq_n_f32(0.0f);
    float32x4_t su_v = vdupq_n_f32(0.0f);
    float sg_d = 0.0f, su_d = 0.0f;

    for (int ibl = 0; ibl < nb; ++ibl) {
        const float dg_blk = fp16_to_f32(rg[ibl].d);
        const float du_blk = fp16_to_f32(ru[ibl].d);
        const __fp16 * xp = px.x16 + ibl * 256;
        float16x8_t bg = vdupq_n_f16((__fp16)0.0f);
        float16x8_t bu = vdupq_n_f16((__fp16)0.0f);
        float dg_sum = 0.0f, du_sum = 0.0f;

        for (int ib = 0; ib < 8; ++ib) {
            const float16x8_t y0 = vld1q_f16(xp + ib * 32 +  0);
            const float16x8_t y1 = vld1q_f16(xp + ib * 32 +  8);
            const float16x8_t y2 = vld1q_f16(xp + ib * 32 + 16);
            const float16x8_t y3 = vld1q_f16(xp + ib * 32 + 24);
            const float sumy = px.sum32[ibl * 8 + ib];
            {
                const uint8_t * qs = rg[ibl].qs + 4 * ib;
                const uint32_t qh = rg[ibl].qh[ib];
                const float ls = (float)(2 * ((qh >> 12) & 7u) + 1);
                const float delta = (qh & 0x8000u) ? (-1.125f) : (-0.875f);
                float16x8_t acc = vmulq_f16(vreinterpretq_f16_u16(vld1q_u16(T.iq1s_f16[qs[0] | ((qh << 8) & 0x700u)])), y0);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(vld1q_u16(T.iq1s_f16[qs[1] | ((qh << 5) & 0x700u)])), y1);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(vld1q_u16(T.iq1s_f16[qs[2] | ((qh << 2) & 0x700u)])), y2);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(vld1q_u16(T.iq1s_f16[qs[3] | ((qh >> 1) & 0x700u)])), y3);
                bg = vfmaq_n_f16(bg, acc, (__fp16) ls);
                dg_sum += ls * sumy * delta;
            }
            {
                const uint8_t * qs = ru[ibl].qs + 4 * ib;
                const uint32_t qh = ru[ibl].qh[ib];
                const float ls = (float)(2 * ((qh >> 12) & 7u) + 1);
                const float delta = (qh & 0x8000u) ? (-1.125f) : (-0.875f);
                float16x8_t acc = vmulq_f16(vreinterpretq_f16_u16(vld1q_u16(T.iq1s_f16[qs[0] | ((qh << 8) & 0x700u)])), y0);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(vld1q_u16(T.iq1s_f16[qs[1] | ((qh << 5) & 0x700u)])), y1);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(vld1q_u16(T.iq1s_f16[qs[2] | ((qh << 2) & 0x700u)])), y2);
                acc = vfmaq_f16(acc, vreinterpretq_f16_u16(vld1q_u16(T.iq1s_f16[qs[3] | ((qh >> 1) & 0x700u)])), y3);
                bu = vfmaq_n_f16(bu, acc, (__fp16) ls);
                du_sum += ls * sumy * delta;
            }
        }
        sg_v = vfmaq_n_f32(sg_v, vaddq_f32(vcvt_f32_f16(vget_low_f16(bg)), vcvt_f32_f16(vget_high_f16(bg))), dg_blk);
        su_v = vfmaq_n_f32(su_v, vaddq_f32(vcvt_f32_f16(vget_low_f16(bu)), vcvt_f32_f16(vget_high_f16(bu))), du_blk);
        sg_d += dg_blk * dg_sum;
        su_d += du_blk * du_sum;
    }
    out_g = vaddvq_f32(sg_v) + sg_d;
    out_u = vaddvq_f32(su_v) + su_d;
}

// Q2_0 down projection: 2 rows simultaneously using de-interleaved PackedH (0 LUTs, 1 hsum/row!)
static inline void dot_q2_0_rows(
        const uint8_t * ebase, size_t nb01, int r0, int r1, int nb64,
        const PackedH & ph, float * out) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const blk_q2_0 * row0 = (const blk_q2_0 *)(ebase + (size_t) r * nb01);
        const blk_q2_0 * row1 = (const blk_q2_0 *)(ebase + (size_t)(r + 1) * nb01);
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        float dsy0 = 0.0f, dsy1 = 0.0f;
        for (int ibl = 0; ibl < nb64; ++ibl) {
            const __fp16 * hp = ph.h_q2 + ibl * 64;
            const float16x8_t h0l = vld1q_f16(hp +  0), h0h = vld1q_f16(hp +  8);
            const float16x8_t h1l = vld1q_f16(hp + 16), h1h = vld1q_f16(hp + 24);
            const float16x8_t h2l = vld1q_f16(hp + 32), h2h = vld1q_f16(hp + 40);
            const float16x8_t h3l = vld1q_f16(hp + 48), h3h = vld1q_f16(hp + 56);
            const float sy = ph.sum64[ibl];

            {
                const float d = fp16_to_f32(row0[ibl].d);
                const uint8x16_t raw = vld1q_u8(row0[ibl].qs);
                const uint8x16_t b0 = vandq_u8(raw, m3);
                const uint8x16_t b1 = vandq_u8(vshrq_n_u8(raw, 2), m3);
                const uint8x16_t b2 = vandq_u8(vshrq_n_u8(raw, 4), m3);
                const uint8x16_t b3 = vshrq_n_u8(raw, 6);
                float16x8_t a0 = vmulq_f16(vcvtq_f16_u16(vmovl_u8(vget_low_u8(b0))),  h0l);
                float16x8_t a1 = vmulq_f16(vcvtq_f16_u16(vmovl_u8(vget_high_u8(b0))), h0h);
                a0 = vfmaq_f16(a0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(b1))),  h1l);
                a1 = vfmaq_f16(a1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(b1))), h1h);
                a0 = vfmaq_f16(a0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(b2))),  h2l);
                a1 = vfmaq_f16(a1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(b2))), h2h);
                a0 = vfmaq_f16(a0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(b3))),  h3l);
                a1 = vfmaq_f16(a1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(b3))), h3h);
                float16x8_t at = vaddq_f16(a0, a1);
                v0 = vfmaq_n_f32(v0, vaddq_f32(vcvt_f32_f16(vget_low_f16(at)), vcvt_f32_f16(vget_high_f16(at))), d);
                dsy0 += d * sy;
            }
            {
                const float d = fp16_to_f32(row1[ibl].d);
                const uint8x16_t raw = vld1q_u8(row1[ibl].qs);
                const uint8x16_t b0 = vandq_u8(raw, m3);
                const uint8x16_t b1 = vandq_u8(vshrq_n_u8(raw, 2), m3);
                const uint8x16_t b2 = vandq_u8(vshrq_n_u8(raw, 4), m3);
                const uint8x16_t b3 = vshrq_n_u8(raw, 6);
                float16x8_t a0 = vmulq_f16(vcvtq_f16_u16(vmovl_u8(vget_low_u8(b0))),  h0l);
                float16x8_t a1 = vmulq_f16(vcvtq_f16_u16(vmovl_u8(vget_high_u8(b0))), h0h);
                a0 = vfmaq_f16(a0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(b1))),  h1l);
                a1 = vfmaq_f16(a1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(b1))), h1h);
                a0 = vfmaq_f16(a0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(b2))),  h2l);
                a1 = vfmaq_f16(a1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(b2))), h2h);
                a0 = vfmaq_f16(a0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(b3))),  h3l);
                a1 = vfmaq_f16(a1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(b3))), h3h);
                float16x8_t at = vaddq_f16(a0, a1);
                v1 = vfmaq_n_f32(v1, vaddq_f32(vcvt_f32_f16(vget_low_f16(at)), vcvt_f32_f16(vget_high_f16(at))), d);
                dsy1 += d * sy;
            }
        }
        out[r]     = vaddvq_f32(v0) - dsy0;
        out[r + 1] = vaddvq_f32(v1) - dsy1;
    }
    for (; r < r1; ++r) {
        const blk_q2_0 * row0 = (const blk_q2_0 *)(ebase + (size_t) r * nb01);
        float32x4_t v0 = vdupq_n_f32(0.0f);
        float dsy0 = 0.0f;
        for (int ibl = 0; ibl < nb64; ++ibl) {
            const __fp16 * hp = ph.h_q2 + ibl * 64;
            const float d = fp16_to_f32(row0[ibl].d);
            const uint8x16_t raw = vld1q_u8(row0[ibl].qs);
            const uint8x16_t b0 = vandq_u8(raw, m3);
            const uint8x16_t b1 = vandq_u8(vshrq_n_u8(raw, 2), m3);
            const uint8x16_t b2 = vandq_u8(vshrq_n_u8(raw, 4), m3);
            const uint8x16_t b3 = vshrq_n_u8(raw, 6);
            float16x8_t a0 = vmulq_f16(vcvtq_f16_u16(vmovl_u8(vget_low_u8(b0))),  vld1q_f16(hp +  0));
            float16x8_t a1 = vmulq_f16(vcvtq_f16_u16(vmovl_u8(vget_high_u8(b0))), vld1q_f16(hp +  8));
            a0 = vfmaq_f16(a0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(b1))),  vld1q_f16(hp + 16));
            a1 = vfmaq_f16(a1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(b1))), vld1q_f16(hp + 24));
            a0 = vfmaq_f16(a0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(b2))),  vld1q_f16(hp + 32));
            a1 = vfmaq_f16(a1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(b2))), vld1q_f16(hp + 40));
            a0 = vfmaq_f16(a0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(b3))),  vld1q_f16(hp + 48));
            a1 = vfmaq_f16(a1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(b3))), vld1q_f16(hp + 56));
            float16x8_t at = vaddq_f16(a0, a1);
            v0 = vfmaq_n_f32(v0, vaddq_f32(vcvt_f32_f16(vget_low_f16(at)), vcvt_f32_f16(vget_high_f16(at))), d);
            dsy0 += d * ph.sum64[ibl];
        }
        out[r] = vaddvq_f32(v0) - dsy0;
    }
}

// NVFP4 down projection using vqtbl1q_s8 (2*E2M1 exact integer LUT!)
static inline void dot_nvfp4_rows(
        const uint8_t * ebase, size_t nb01, int r0, int r1, int nb64,
        const PackedH & ph, const Tables & T, float * out) {
    const int8x16_t lut = vld1q_s8(T.nvfp4_x2);
    const uint8x16_t m15 = vdupq_n_u8(0x0F);
    for (int r = r0; r < r1; ++r) {
        const blk_nvfp4 * row = (const blk_nvfp4 *)(ebase + (size_t) r * nb01);
        float s = 0.0f;
        for (int ibl = 0; ibl < nb64; ++ibl) {
            for (int sb = 0; sb < 4; ++sb) {
                const float d = 0.5f * T.ue4m3[row[ibl].d[sb]];
                const uint8x8_t q8 = vld1_u8(row[ibl].qs + sb * 8);
                const uint8x16_t idx = vcombine_u8(vand_u8(q8, vget_low_u8(m15)), vshr_n_u8(q8, 4));
                const int8x16_t w2 = vqtbl1q_s8(lut, idx);
                const float16x8_t wf0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(w2)));
                const float16x8_t wf1 = vcvtq_f16_s16(vmovl_s8(vget_high_s8(w2)));
                const __fp16 * hp = ph.h_lin + ibl * 64 + sb * 16;
                float16x8_t acc = vfmaq_f16(vmulq_f16(wf0, vld1q_f16(hp)), wf1, vld1q_f16(hp + 8));
                s += d * hsum_f16x8(acc);
            }
        }
        out[r] = s;
    }
}

// Q3_K LM-head rows with inline optional softcap (superblock FP16 accumulation -> 1 hsum/row!)
static inline void dot_q3_K_rows(
        const uint8_t * wbase, size_t nb01, int r0, int r1, int nb256,
        const PackedX & px, float softcap, float * out) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t c4  = vdupq_n_s8(4);
    for (int r = r0; r < r1; ++r) {
        const blk_q3_K * row = (const blk_q3_K *)(wbase + (size_t) r * nb01);
        float32x4_t sum_v = vdupq_n_f32(0.0f);
        for (int ibl = 0; ibl < nb256; ++ibl) {
            const blk_q3_K & b = row[ibl];
            const float d_all = fp16_to_f32(b.d);
            uint32_t aux[4];
            memcpy(aux, b.scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            const int8_t * sc = (const int8_t *) aux;

            const uint8x16_t hm0 = vld1q_u8(b.hmask);
            const uint8x16_t hm1 = vld1q_u8(b.hmask + 16);
            const __fp16 * xp = px.x16 + ibl * 256;
            float16x8_t bacc = vdupq_n_f16((__fp16)0.0f);
            int is = 0;
            uint8_t m = 1;
            for (int half_i = 0; half_i < 2; ++half_i) {
                const uint8x16_t q0 = vld1q_u8(b.qs + half_i * 32);
                const uint8x16_t q1 = vld1q_u8(b.qs + half_i * 32 + 16);
                for (int sh = 0; sh < 8; sh += 2) {
                    const uint8x16_t vm = vdupq_n_u8(m);
                    uint8x16_t ql0, ql1;
                    if (sh == 0)      { ql0 = vandq_u8(q0, m3); ql1 = vandq_u8(q1, m3); }
                    else if (sh == 2) { ql0 = vandq_u8(vshrq_n_u8(q0, 2), m3); ql1 = vandq_u8(vshrq_n_u8(q1, 2), m3); }
                    else if (sh == 4) { ql0 = vandq_u8(vshrq_n_u8(q0, 4), m3); ql1 = vandq_u8(vshrq_n_u8(q1, 4), m3); }
                    else              { ql0 = vshrq_n_u8(q0, 6); ql1 = vshrq_n_u8(q1, 6); }

                    const int8x16_t s0 = vbslq_s8(vtstq_u8(hm0, vm), vreinterpretq_s8_u8(ql0), vsubq_s8(vreinterpretq_s8_u8(ql0), c4));
                    const int8x16_t s1 = vbslq_s8(vtstq_u8(hm1, vm), vreinterpretq_s8_u8(ql1), vsubq_s8(vreinterpretq_s8_u8(ql1), c4));

                    const float16x8_t d0 = vfmaq_f16(
                        vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(s0))),  vld1q_f16(xp + 0)),
                        vcvtq_f16_s16(vmovl_s8(vget_high_s8(s0))), vld1q_f16(xp + 8));
                    const float16x8_t d1 = vfmaq_f16(
                        vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(s1))),  vld1q_f16(xp + 16)),
                        vcvtq_f16_s16(vmovl_s8(vget_high_s8(s1))), vld1q_f16(xp + 24));
                    bacc = vfmaq_n_f16(bacc, d0, (__fp16)(sc[is] - 32));
                    bacc = vfmaq_n_f16(bacc, d1, (__fp16)(sc[is + 1] - 32));
                    is += 2;
                    m <<= 1;
                    xp += 32;
                }
            }
            sum_v = vfmaq_n_f32(sum_v, vaddq_f32(vcvt_f32_f16(vget_low_f16(bacc)), vcvt_f32_f16(vget_high_f16(bacc))), d_all);
        }
        const float sum = vaddvq_f32(sum_v);
        out[r] = softcap > 0.0f ? (softcap * tanhf(sum / softcap)) : sum;
    }
}

// ARM NEON SDOT (vdotq_s32) Q3_K single-token rows (1.8x faster than FP16 -> ~6 ms for 200k rows on 4 P-cores!)
static inline void dot_q3_K_sdot_rows(
        const uint8_t * wbase, size_t nb01, int r0, int r1, int nb256,
        const PackedX & px, float softcap, float * out) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t c4  = vdupq_n_s8(4);
    const int32x4_t z0  = vdupq_n_s32(0);
    for (int r = r0; r < r1; ++r) {
        const blk_q3_K * row = (const blk_q3_K *)(wbase + (size_t) r * nb01);
        float sum = 0.0f;
        for (int ibl = 0; ibl < nb256; ++ibl) {
            const blk_q3_K & b = row[ibl];
            uint32_t aux[4]; memcpy(aux, b.scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            const int8_t * sc = (const int8_t *) aux;

            const uint8x16_t hm0 = vld1q_u8(b.hmask);
            const uint8x16_t hm1 = vld1q_u8(b.hmask + 16);
            const int8_t * xp = px.q8 + ibl * 256;
            int32x4_t bacc = z0;
            int is = 0; uint8_t m = 1;
            for (int hi = 0; hi < 2; ++hi) {
                const uint8x16_t q0 = vld1q_u8(b.qs + hi * 32);
                const uint8x16_t q1 = vld1q_u8(b.qs + hi * 32 + 16);
                for (int sh = 0; sh < 8; sh += 2) {
                    const uint8x16_t vm = vdupq_n_u8(m);
                    uint8x16_t ql0, ql1;
                    if (sh == 0)      { ql0 = vandq_u8(q0, m3); ql1 = vandq_u8(q1, m3); }
                    else if (sh == 2) { ql0 = vandq_u8(vshrq_n_u8(q0, 2), m3); ql1 = vandq_u8(vshrq_n_u8(q1, 2), m3); }
                    else if (sh == 4) { ql0 = vandq_u8(vshrq_n_u8(q0, 4), m3); ql1 = vandq_u8(vshrq_n_u8(q1, 4), m3); }
                    else              { ql0 = vshrq_n_u8(q0, 6); ql1 = vshrq_n_u8(q1, 6); }
                    const int8x16_t s0 = vbslq_s8(vtstq_u8(hm0, vm), vreinterpretq_s8_u8(ql0), vsubq_s8(vreinterpretq_s8_u8(ql0), c4));
                    const int8x16_t s1 = vbslq_s8(vtstq_u8(hm1, vm), vreinterpretq_s8_u8(ql1), vsubq_s8(vreinterpretq_s8_u8(ql1), c4));
                    bacc = vmlaq_n_s32(bacc, vdotq_s32(z0, s0, vld1q_s8(xp)),      (int32_t)(sc[is] - 32));
                    bacc = vmlaq_n_s32(bacc, vdotq_s32(z0, s1, vld1q_s8(xp + 16)), (int32_t)(sc[is + 1] - 32));
                    is += 2; m <<= 1; xp += 32;
                }
            }
            sum += (fp16_to_f32(b.d) * px.d8[ibl]) * (float) vaddvq_s32(bacc);
        }
        out[r] = softcap > 0.0f ? (softcap * tanhf(sum / softcap)) : sum;
    }
}

// ARM NEON SDOT Q3_K batched (T <= 4): decodes each Q3_K weight block ONCE and dots against all T tokens!
static inline void dot_q3_K_sdot_batch(
        const uint8_t * wbase, size_t nb01, int r0, int r1, int nb256,
        const PackedX * pxs, int T, int n_vocab_pad, float softcap, float * out) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t c4  = vdupq_n_s8(4);
    const int32x4_t z0  = vdupq_n_s32(0);
    for (int r = r0; r < r1; ++r) {
        const blk_q3_K * row = (const blk_q3_K *)(wbase + (size_t) r * nb01);
        float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int ibl = 0; ibl < nb256; ++ibl) {
            const blk_q3_K & b = row[ibl];
            const float d_w = fp16_to_f32(b.d);
            uint32_t aux[4]; memcpy(aux, b.scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            const int8_t * sc = (const int8_t *) aux;

            const uint8x16_t hm0 = vld1q_u8(b.hmask);
            const uint8x16_t hm1 = vld1q_u8(b.hmask + 16);
            int32x4_t bacc[8] = {z0, z0, z0, z0, z0, z0, z0, z0};
            int is = 0; uint8_t m = 1;
            int xoff = ibl * 256;
            for (int hi = 0; hi < 2; ++hi) {
                const uint8x16_t q0 = vld1q_u8(b.qs + hi * 32);
                const uint8x16_t q1 = vld1q_u8(b.qs + hi * 32 + 16);
                for (int sh = 0; sh < 8; sh += 2) {
                    const uint8x16_t vm = vdupq_n_u8(m);
                    uint8x16_t ql0, ql1;
                    if (sh == 0)      { ql0 = vandq_u8(q0, m3); ql1 = vandq_u8(q1, m3); }
                    else if (sh == 2) { ql0 = vandq_u8(vshrq_n_u8(q0, 2), m3); ql1 = vandq_u8(vshrq_n_u8(q1, 2), m3); }
                    else if (sh == 4) { ql0 = vandq_u8(vshrq_n_u8(q0, 4), m3); ql1 = vandq_u8(vshrq_n_u8(q1, 4), m3); }
                    else              { ql0 = vshrq_n_u8(q0, 6); ql1 = vshrq_n_u8(q1, 6); }
                    const int8x16_t s0 = vbslq_s8(vtstq_u8(hm0, vm), vreinterpretq_s8_u8(ql0), vsubq_s8(vreinterpretq_s8_u8(ql0), c4));
                    const int8x16_t s1 = vbslq_s8(vtstq_u8(hm1, vm), vreinterpretq_s8_u8(ql1), vsubq_s8(vreinterpretq_s8_u8(ql1), c4));
                    const int32_t sc0 = (int32_t)(sc[is] - 32);
                    const int32_t sc1 = (int32_t)(sc[is + 1] - 32);
                    for (int t = 0; t < T; ++t) {
                        const int8_t * xp = pxs[t].q8 + xoff;
                        bacc[t] = vmlaq_n_s32(bacc[t], vdotq_s32(z0, s0, vld1q_s8(xp)),      sc0);
                        bacc[t] = vmlaq_n_s32(bacc[t], vdotq_s32(z0, s1, vld1q_s8(xp + 16)), sc1);
                    }
                    is += 2; m <<= 1; xoff += 32;
                }
            }
            for (int t = 0; t < T; ++t) sum[t] += (d_w * pxs[t].d8[ibl]) * (float) vaddvq_s32(bacc[t]);
        }
        for (int t = 0; t < T; ++t) {
            out[(size_t) t * n_vocab_pad + r] = softcap > 0.0f ? (softcap * tanhf(sum[t] / softcap)) : sum[t];
        }
    }
}

// ARM NEON SDOT IQ2_XXS / IQ2_XS / IQ2_S (~2x faster than FP16!)
static inline void dot_pair_iq2_xxs_sdot(
        const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb,
        const PackedX & px, const Tables & T, float & out_g, float & out_u) {
    const blk_iq2_xxs * rg = (const blk_iq2_xxs *)(ebase + (size_t) r * nb01);
    const blk_iq2_xxs * ru = (const blk_iq2_xxs *)(ebase + (size_t)(r + n_ff) * nb01);
    const int32x4_t z0 = vdupq_n_s32(0);
    float sg = 0.0f, su = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float dg = 0.125f * fp16_to_f32(rg[ibl].d) * px.d8[ibl];
        const float du = 0.125f * fp16_to_f32(ru[ibl].d) * px.d8[ibl];
        const uint16_t * qg = rg[ibl].qs, * qu = ru[ibl].qs;
        const int8_t * xp = px.q8 + ibl * 256;
        int32x4_t bg = z0, bu = z0;
        for (int ib = 0; ib < 8; ++ib) {
            const int8x16_t y0 = vld1q_s8(xp + ib * 32);
            const int8x16_t y1 = vld1q_s8(xp + ib * 32 + 16);
            {
                uint32_t a01, a32; memcpy(&a01, qg + 4 * ib, 4); memcpy(&a32, qg + 4 * ib + 2, 4);
                const uint64x2_t g0 = {iq2xxs_grid[a01 & 255u], iq2xxs_grid[(a01 >> 8) & 255u]};
                const uint64x2_t g1 = {iq2xxs_grid[(a01 >> 16) & 255u], iq2xxs_grid[(a01 >> 24) & 255u]};
                const uint64x2_t m0 = {T.ksigns64[a32 & 127u], T.ksigns64[(a32 >> 7) & 127u]};
                const uint64x2_t m1 = {T.ksigns64[(a32 >> 14) & 127u], T.ksigns64[(a32 >> 21) & 127u]};
                const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g0, m0)), vreinterpretq_s8_u64(m0));
                const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g1, m1)), vreinterpretq_s8_u64(m1));
                bg = vmlaq_n_s32(bg, vdotq_s32(vdotq_s32(z0, w0, y0), w1, y1), (int32_t)(2 * (a32 >> 28) + 1));
            }
            {
                uint32_t a01, a32; memcpy(&a01, qu + 4 * ib, 4); memcpy(&a32, qu + 4 * ib + 2, 4);
                const uint64x2_t g0 = {iq2xxs_grid[a01 & 255u], iq2xxs_grid[(a01 >> 8) & 255u]};
                const uint64x2_t g1 = {iq2xxs_grid[(a01 >> 16) & 255u], iq2xxs_grid[(a01 >> 24) & 255u]};
                const uint64x2_t m0 = {T.ksigns64[a32 & 127u], T.ksigns64[(a32 >> 7) & 127u]};
                const uint64x2_t m1 = {T.ksigns64[(a32 >> 14) & 127u], T.ksigns64[(a32 >> 21) & 127u]};
                const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g0, m0)), vreinterpretq_s8_u64(m0));
                const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g1, m1)), vreinterpretq_s8_u64(m1));
                bu = vmlaq_n_s32(bu, vdotq_s32(vdotq_s32(z0, w0, y0), w1, y1), (int32_t)(2 * (a32 >> 28) + 1));
            }
        }
        sg += dg * (float) vaddvq_s32(bg);
        su += du * (float) vaddvq_s32(bu);
    }
    out_g = sg; out_u = su;
}

static inline void dot_pair_iq2_xs_sdot(
        const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb,
        const PackedX & px, const Tables & T, float & out_g, float & out_u) {
    const blk_iq2_xs * rg = (const blk_iq2_xs *)(ebase + (size_t) r * nb01);
    const blk_iq2_xs * ru = (const blk_iq2_xs *)(ebase + (size_t)(r + n_ff) * nb01);
    const int32x4_t z0 = vdupq_n_s32(0);
    float sg = 0.0f, su = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float dg = 0.125f * fp16_to_f32(rg[ibl].d) * px.d8[ibl];
        const float du = 0.125f * fp16_to_f32(ru[ibl].d) * px.d8[ibl];
        const int8_t * xp = px.q8 + ibl * 256;
        int32x4_t bg = z0, bu = z0;
        for (int ib = 0; ib < 8; ++ib) {
            const int8x16_t y0 = vld1q_s8(xp + ib * 32);
            const int8x16_t y1 = vld1q_s8(xp + ib * 32 + 16);
            {
                const uint16_t * q2 = rg[ibl].qs + 4 * ib;
                const uint8_t scb = rg[ibl].scales[ib];
                const uint64x2_t g0 = {iq2xs_grid[q2[0] & 511u], iq2xs_grid[q2[1] & 511u]};
                const uint64x2_t g1 = {iq2xs_grid[q2[2] & 511u], iq2xs_grid[q2[3] & 511u]};
                const uint64x2_t m0 = {T.ksigns64[q2[0] >> 9], T.ksigns64[q2[1] >> 9]};
                const uint64x2_t m1 = {T.ksigns64[q2[2] >> 9], T.ksigns64[q2[3] >> 9]};
                const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g0, m0)), vreinterpretq_s8_u64(m0));
                const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g1, m1)), vreinterpretq_s8_u64(m1));
                bg = vmlaq_n_s32(bg, vdotq_s32(z0, w0, y0), (int32_t)(2 * (scb & 0xf) + 1));
                bg = vmlaq_n_s32(bg, vdotq_s32(z0, w1, y1), (int32_t)(2 * (scb >> 4) + 1));
            }
            {
                const uint16_t * q2 = ru[ibl].qs + 4 * ib;
                const uint8_t scb = ru[ibl].scales[ib];
                const uint64x2_t g0 = {iq2xs_grid[q2[0] & 511u], iq2xs_grid[q2[1] & 511u]};
                const uint64x2_t g1 = {iq2xs_grid[q2[2] & 511u], iq2xs_grid[q2[3] & 511u]};
                const uint64x2_t m0 = {T.ksigns64[q2[0] >> 9], T.ksigns64[q2[1] >> 9]};
                const uint64x2_t m1 = {T.ksigns64[q2[2] >> 9], T.ksigns64[q2[3] >> 9]};
                const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g0, m0)), vreinterpretq_s8_u64(m0));
                const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g1, m1)), vreinterpretq_s8_u64(m1));
                bu = vmlaq_n_s32(bu, vdotq_s32(z0, w0, y0), (int32_t)(2 * (scb & 0xf) + 1));
                bu = vmlaq_n_s32(bu, vdotq_s32(z0, w1, y1), (int32_t)(2 * (scb >> 4) + 1));
            }
        }
        sg += dg * (float) vaddvq_s32(bg);
        su += du * (float) vaddvq_s32(bu);
    }
    out_g = sg; out_u = su;
}

static inline void dot_pair_iq2_s_sdot(
        const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb,
        const PackedX & px, const Tables & T, float & out_g, float & out_u) {
    const blk_iq2_s * rg = (const blk_iq2_s *)(ebase + (size_t) r * nb01);
    const blk_iq2_s * ru = (const blk_iq2_s *)(ebase + (size_t)(r + n_ff) * nb01);
    const int32x4_t z0 = vdupq_n_s32(0);
    float sg = 0.0f, su = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float dg = 0.125f * fp16_to_f32(rg[ibl].d) * px.d8[ibl];
        const float du = 0.125f * fp16_to_f32(ru[ibl].d) * px.d8[ibl];
        const int8_t * xp = px.q8 + ibl * 256;
        int32x4_t bg = z0, bu = z0;
        for (int ib = 0; ib < 8; ++ib) {
            const int8x16_t y0 = vld1q_s8(xp + ib * 32);
            const int8x16_t y1 = vld1q_s8(xp + ib * 32 + 16);
            {
                const uint8_t * qs = rg[ibl].qs + 4 * ib;
                const uint8_t * signs = qs + 32;
                const uint32_t qh = rg[ibl].qh[ib];
                const uint8_t scb = rg[ibl].scales[ib];
                const uint64x2_t g0 = {iq2s_grid[qs[0] | ((qh << 8) & 0x300u)], iq2s_grid[qs[1] | ((qh << 6) & 0x300u)]};
                const uint64x2_t g1 = {iq2s_grid[qs[2] | ((qh << 4) & 0x300u)], iq2s_grid[qs[3] | ((qh << 2) & 0x300u)]};
                const uint64x2_t m0 = {T.sign8_64[signs[0]], T.sign8_64[signs[1]]};
                const uint64x2_t m1 = {T.sign8_64[signs[2]], T.sign8_64[signs[3]]};
                const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g0, m0)), vreinterpretq_s8_u64(m0));
                const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g1, m1)), vreinterpretq_s8_u64(m1));
                bg = vmlaq_n_s32(bg, vdotq_s32(z0, w0, y0), (int32_t)(2 * (scb & 0xf) + 1));
                bg = vmlaq_n_s32(bg, vdotq_s32(z0, w1, y1), (int32_t)(2 * (scb >> 4) + 1));
            }
            {
                const uint8_t * qs = ru[ibl].qs + 4 * ib;
                const uint8_t * signs = qs + 32;
                const uint32_t qh = ru[ibl].qh[ib];
                const uint8_t scb = ru[ibl].scales[ib];
                const uint64x2_t g0 = {iq2s_grid[qs[0] | ((qh << 8) & 0x300u)], iq2s_grid[qs[1] | ((qh << 6) & 0x300u)]};
                const uint64x2_t g1 = {iq2s_grid[qs[2] | ((qh << 4) & 0x300u)], iq2s_grid[qs[3] | ((qh << 2) & 0x300u)]};
                const uint64x2_t m0 = {T.sign8_64[signs[0]], T.sign8_64[signs[1]]};
                const uint64x2_t m1 = {T.sign8_64[signs[2]], T.sign8_64[signs[3]]};
                const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g0, m0)), vreinterpretq_s8_u64(m0));
                const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u64(veorq_u64(g1, m1)), vreinterpretq_s8_u64(m1));
                bu = vmlaq_n_s32(bu, vdotq_s32(z0, w0, y0), (int32_t)(2 * (scb & 0xf) + 1));
                bu = vmlaq_n_s32(bu, vdotq_s32(z0, w1, y1), (int32_t)(2 * (scb >> 4) + 1));
            }
        }
        sg += dg * (float) vaddvq_s32(bg);
        su += du * (float) vaddvq_s32(bu);
    }
    out_g = sg; out_u = su;
}

// ARM NEON SDOT Q2_0 down projection (2 rows in parallel, 4x vdotq_s32 per 64-elem block!)
static inline void dot_q2_0_sdot_rows(
        const uint8_t * ebase, size_t nb01, int r0, int r1, int nb64,
        const PackedH & ph, float * out) {
    const uint8x16_t m3   = vdupq_n_u8(3);
    const int8x16_t  ones = vdupq_n_s8(1);
    const int32x4_t  z0   = vdupq_n_s32(0);
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const blk_q2_0 * row0 = (const blk_q2_0 *)(ebase + (size_t) r * nb01);
        const blk_q2_0 * row1 = (const blk_q2_0 *)(ebase + (size_t)(r + 1) * nb01);
        float s0 = 0.0f, s1 = 0.0f;
        for (int ibl = 0; ibl < nb64; ++ibl) {
            const int8_t * hp = ph.h_q2_q8 + ibl * 64;
            const int8x16_t h0 = vld1q_s8(hp +  0);
            const int8x16_t h1 = vld1q_s8(hp + 16);
            const int8x16_t h2 = vld1q_s8(hp + 32);
            const int8x16_t h3 = vld1q_s8(hp + 48);
            const float dh = ph.dh[ibl];
            {
                const uint8x16_t raw = vld1q_u8(row0[ibl].qs);
                const int8x16_t b0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m3)), ones);
                const int8x16_t b1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3)), ones);
                const int8x16_t b2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3)), ones);
                const int8x16_t b3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), ones);
                int32x4_t acc = vdotq_s32(z0, b0, h0);
                acc = vdotq_s32(acc, b1, h1);
                acc = vdotq_s32(acc, b2, h2);
                acc = vdotq_s32(acc, b3, h3);
                s0 += (fp16_to_f32(row0[ibl].d) * dh) * (float) vaddvq_s32(acc);
            }
            {
                const uint8x16_t raw = vld1q_u8(row1[ibl].qs);
                const int8x16_t b0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m3)), ones);
                const int8x16_t b1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3)), ones);
                const int8x16_t b2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3)), ones);
                const int8x16_t b3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), ones);
                int32x4_t acc = vdotq_s32(z0, b0, h0);
                acc = vdotq_s32(acc, b1, h1);
                acc = vdotq_s32(acc, b2, h2);
                acc = vdotq_s32(acc, b3, h3);
                s1 += (fp16_to_f32(row1[ibl].d) * dh) * (float) vaddvq_s32(acc);
            }
        }
        out[r]     = s0;
        out[r + 1] = s1;
    }
    for (; r < r1; ++r) {
        const blk_q2_0 * row0 = (const blk_q2_0 *)(ebase + (size_t) r * nb01);
        float s0 = 0.0f;
        for (int ibl = 0; ibl < nb64; ++ibl) {
            const int8_t * hp = ph.h_q2_q8 + ibl * 64;
            const uint8x16_t raw = vld1q_u8(row0[ibl].qs);
            const int8x16_t b0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m3)), ones);
            const int8x16_t b1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3)), ones);
            const int8x16_t b2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3)), ones);
            const int8x16_t b3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), ones);
            int32x4_t acc = vdotq_s32(z0, b0, vld1q_s8(hp +  0));
            acc = vdotq_s32(acc, b1, vld1q_s8(hp + 16));
            acc = vdotq_s32(acc, b2, vld1q_s8(hp + 32));
            acc = vdotq_s32(acc, b3, vld1q_s8(hp + 48));
            s0 += (fp16_to_f32(row0[ibl].d) * ph.dh[ibl]) * (float) vaddvq_s32(acc);
        }
        out[r] = s0;
    }
}

// ------------------------------------------------------------------ ARM NEON Zero-LUT INK_Q2L64 & INK_Q2L128
// Helper: dot 64 byte-striped 2-bit quants qs[16] against linear FP16 x[0..63]
static inline float q2l_chunk64_dot_fp16(const uint8_t * qs, const __fp16 * xp) {
    const uint8x16_t m3  = vdupq_n_u8(3);
    const uint8x16_t raw = vld1q_u8(qs);
    const uint8x16_t q0  = vandq_u8(raw, m3);
    const uint8x16_t q1  = vandq_u8(vshrq_n_u8(raw, 2), m3);
    const uint8x16_t q2  = vandq_u8(vshrq_n_u8(raw, 4), m3);
    const uint8x16_t q3  = vshrq_n_u8(raw, 6);
    float16x8_t acc0 = vmulq_f16(vcvtq_f16_u16(vmovl_u8(vget_low_u8(q0))),  vld1q_f16(xp +  0));
    float16x8_t acc1 = vmulq_f16(vcvtq_f16_u16(vmovl_u8(vget_high_u8(q0))), vld1q_f16(xp +  8));
    acc0 = vfmaq_f16(acc0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(q1))),  vld1q_f16(xp + 16));
    acc1 = vfmaq_f16(acc1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(q1))), vld1q_f16(xp + 24));
    acc0 = vfmaq_f16(acc0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(q2))),  vld1q_f16(xp + 32));
    acc1 = vfmaq_f16(acc1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(q2))), vld1q_f16(xp + 40));
    acc0 = vfmaq_f16(acc0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(q3))),  vld1q_f16(xp + 48));
    acc1 = vfmaq_f16(acc1, vcvtq_f16_u16(vmovl_u8(vget_high_u8(q3))), vld1q_f16(xp + 56));
    return hsum_f16x8(vaddq_f16(acc0, acc1));
}

// Helper: dot 64 byte-striped 2-bit quants qs[16] against linear int8 x[0..63] via 4x SDOT
static inline int32_t q2l_chunk64_dot_sdot(const uint8_t * qs, const int8_t * xp) {
    const uint8x16_t m3  = vdupq_n_u8(3);
    const int32x4_t  z0  = vdupq_n_s32(0);
    const uint8x16_t raw = vld1q_u8(qs);
    const int8x16_t  q0  = vreinterpretq_s8_u8(vandq_u8(raw, m3));
    const int8x16_t  q1  = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3));
    const int8x16_t  q2  = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3));
    const int8x16_t  q3  = vreinterpretq_s8_u8(vshrq_n_u8(raw, 6));
    int32x4_t acc = vdotq_s32(z0,  q0, vld1q_s8(xp +  0));
    acc           = vdotq_s32(acc, q1, vld1q_s8(xp + 16));
    acc           = vdotq_s32(acc, q2, vld1q_s8(xp + 32));
    acc           = vdotq_s32(acc, q3, vld1q_s8(xp + 48));
    return vaddvq_s32(acc);
}

// Interleaved [g_r, u_r] gate_up + situ for INK_Q2L64 / INK_Q2L128 (FP16 NEON)
template<bool IS_128>
static inline void dot_pair_q2l_fp16(
        const uint8_t * ebase, size_t nb01, int r, int n_embd,
        const PackedX & px, float & out_g, float & out_u) {
    const uint8_t * rg = ebase + (size_t)(2 * r)     * nb01;
    const uint8_t * ru = ebase + (size_t)(2 * r + 1) * nb01;
    float sg = 0.0f, su = 0.0f;
    if (IS_128) {
        const auto * bg = (const inkpack::blk_q2l128 *) rg;
        const auto * bu = (const inkpack::blk_q2l128 *) ru;
        const int nb = n_embd / 128;
        for (int ib = 0; ib < nb; ++ib) {
            const __fp16 * xp = px.x16 + ib * 128;
            const float sx = px.sum128[ib];
            sg += fp16_to_f32(bg[ib].d) * (q2l_chunk64_dot_fp16(bg[ib].qs, xp) + q2l_chunk64_dot_fp16(bg[ib].qs + 16, xp + 64))
                + fp16_to_f32(bg[ib].m) * sx;
            su += fp16_to_f32(bu[ib].d) * (q2l_chunk64_dot_fp16(bu[ib].qs, xp) + q2l_chunk64_dot_fp16(bu[ib].qs + 16, xp + 64))
                + fp16_to_f32(bu[ib].m) * sx;
        }
    } else {
        const auto * bg = (const inkpack::blk_q2l64 *) rg;
        const auto * bu = (const inkpack::blk_q2l64 *) ru;
        const int nb = n_embd / 64;
        for (int ib = 0; ib < nb; ++ib) {
            const __fp16 * xp = px.x16 + ib * 64;
            const float sx = px.sum64[ib];
            sg += fp16_to_f32(bg[ib].d) * q2l_chunk64_dot_fp16(bg[ib].qs, xp) + fp16_to_f32(bg[ib].m) * sx;
            su += fp16_to_f32(bu[ib].d) * q2l_chunk64_dot_fp16(bu[ib].qs, xp) + fp16_to_f32(bu[ib].m) * sx;
        }
    }
    out_g = sg; out_u = su;
}

// Interleaved [g_r, u_r] gate_up + situ for INK_Q2L64 / INK_Q2L128 (SDOT NEON)
template<bool IS_128>
static inline void dot_pair_q2l_sdot(
        const uint8_t * ebase, size_t nb01, int r, int n_embd,
        const PackedX & px, float & out_g, float & out_u) {
    const uint8_t * rg = ebase + (size_t)(2 * r)     * nb01;
    const uint8_t * ru = ebase + (size_t)(2 * r + 1) * nb01;
    float sg = 0.0f, su = 0.0f;
    if (IS_128) {
        const auto * bg = (const inkpack::blk_q2l128 *) rg;
        const auto * bu = (const inkpack::blk_q2l128 *) ru;
        const int nb = n_embd / 128;
        for (int ib = 0; ib < nb; ++ib) {
            const int8_t * xp = px.q8 + ib * 128;
            const float dx = px.d8[ib >> 1];
            const float sx = px.sum128_q8[ib];
            const int32_t ag = q2l_chunk64_dot_sdot(bg[ib].qs, xp) + q2l_chunk64_dot_sdot(bg[ib].qs + 16, xp + 64);
            const int32_t au = q2l_chunk64_dot_sdot(bu[ib].qs, xp) + q2l_chunk64_dot_sdot(bu[ib].qs + 16, xp + 64);
            sg += (fp16_to_f32(bg[ib].d) * dx) * (float) ag + fp16_to_f32(bg[ib].m) * sx;
            su += (fp16_to_f32(bu[ib].d) * dx) * (float) au + fp16_to_f32(bu[ib].m) * sx;
        }
    } else {
        const auto * bg = (const inkpack::blk_q2l64 *) rg;
        const auto * bu = (const inkpack::blk_q2l64 *) ru;
        const int nb = n_embd / 64;
        for (int ib = 0; ib < nb; ++ib) {
            const int8_t * xp = px.q8 + ib * 64;
            const float dx = px.d8[ib >> 2];
            const float sx = px.sum64_q8[ib];
            sg += (fp16_to_f32(bg[ib].d) * dx) * (float) q2l_chunk64_dot_sdot(bg[ib].qs, xp) + fp16_to_f32(bg[ib].m) * sx;
            su += (fp16_to_f32(bu[ib].d) * dx) * (float) q2l_chunk64_dot_sdot(bu[ib].qs, xp) + fp16_to_f32(bu[ib].m) * sx;
        }
    }
    out_g = sg; out_u = su;
}

// Down projection rows for INK_Q2L64 / INK_Q2L128 (FP16 NEON, linear h_lin!)
template<bool IS_128>
static inline void dot_q2l_rows_fp16(
        const uint8_t * ebase, size_t nb01, int r0, int r1, int n_ff,
        const PackedH & ph, float * out) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = ebase + (size_t) r * nb01;
        float s = 0.0f;
        if (IS_128) {
            const auto * b = (const inkpack::blk_q2l128 *) rp;
            const int nb = n_ff / 128;
            for (int ib = 0; ib < nb; ++ib) {
                const __fp16 * hp = ph.h_lin + ib * 128;
                s += fp16_to_f32(b[ib].d) * (q2l_chunk64_dot_fp16(b[ib].qs, hp) + q2l_chunk64_dot_fp16(b[ib].qs + 16, hp + 64))
                   + fp16_to_f32(b[ib].m) * ph.sum128[ib];
            }
        } else {
            const auto * b = (const inkpack::blk_q2l64 *) rp;
            const int nb = n_ff / 64;
            for (int ib = 0; ib < nb; ++ib) {
                s += fp16_to_f32(b[ib].d) * q2l_chunk64_dot_fp16(b[ib].qs, ph.h_lin + ib * 64)
                   + fp16_to_f32(b[ib].m) * ph.sum64[ib];
            }
        }
        out[r] = s;
    }
}

// Down projection rows for INK_Q2L64 / INK_Q2L128 (SDOT NEON, linear h_lin_q8!)
template<bool IS_128>
static inline void dot_q2l_rows_sdot(
        const uint8_t * ebase, size_t nb01, int r0, int r1, int n_ff,
        const PackedH & ph, float * out) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = ebase + (size_t) r * nb01;
        float s = 0.0f;
        if (IS_128) {
            const auto * b = (const inkpack::blk_q2l128 *) rp;
            const int nb = n_ff / 128;
            for (int ib = 0; ib < nb; ++ib) {
                const int8_t * hp = ph.h_lin_q8 + ib * 128;
                const float a0 = ph.dh[2 * ib + 0] * (float) q2l_chunk64_dot_sdot(b[ib].qs,      hp);
                const float a1 = ph.dh[2 * ib + 1] * (float) q2l_chunk64_dot_sdot(b[ib].qs + 16, hp + 64);
                s += fp16_to_f32(b[ib].d) * (a0 + a1) + fp16_to_f32(b[ib].m) * ph.sum128[ib];
            }
        } else {
            const auto * b = (const inkpack::blk_q2l64 *) rp;
            const int nb = n_ff / 64;
            for (int ib = 0; ib < nb; ++ib) {
                s += (fp16_to_f32(b[ib].d) * ph.dh[ib]) * (float) q2l_chunk64_dot_sdot(b[ib].qs, ph.h_lin_q8 + ib * 64)
                   + fp16_to_f32(b[ib].m) * ph.sum64[ib];
            }
        }
        out[r] = s;
    }
}

#else
// Clean scalar fallback for non-ARM64 hosts
static inline void dot_pair_iq2_xxs(const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb, const PackedX & px, const Tables &, float & out_g, float & out_u) {
    const blk_iq2_xxs * rg = (const blk_iq2_xxs *)(ebase + (size_t) r * nb01);
    const blk_iq2_xxs * ru = (const blk_iq2_xxs *)(ebase + (size_t)(r + n_ff) * nb01);
    float sg = 0, su = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        for (int ib = 0; ib < 8; ++ib) {
            auto run_one = [&](const blk_iq2_xxs & b) {
                uint32_t a01, a32;
                memcpy(&a01, b.qs + 4 * ib, 4); memcpy(&a32, b.qs + 4 * ib + 2, 4);
                float s = 0;
                for (int l = 0; l < 4; ++l) {
                    uint64_t g = iq2xxs_grid[(a01 >> (8 * l)) & 255u];
                    uint8_t sg_m = ksigns_iq2xs[(a32 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        float w = (float)((g >> (8 * j)) & 255u);
                        if (sg_m & (1 << j)) w = -w;
                        s += w * px.x16[ibl * 256 + ib * 32 + l * 8 + j];
                    }
                }
                return 0.25f * fp16_to_f32(b.d) * (0.5f + (float)(a32 >> 28)) * s;
            };
            sg += run_one(rg[ibl]); su += run_one(ru[ibl]);
        }
    }
    out_g = sg; out_u = su;
}
static inline void dot_pair_iq2_xs(const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb, const PackedX & px, const Tables &, float & out_g, float & out_u) {
    const blk_iq2_xs * rg = (const blk_iq2_xs *)(ebase + (size_t) r * nb01);
    const blk_iq2_xs * ru = (const blk_iq2_xs *)(ebase + (size_t)(r + n_ff) * nb01);
    float sg = 0, su = 0;
    for (int ibl = 0; ibl < nb; ++ibl) for (int ib = 0; ib < 8; ++ib) {
        auto run_one = [&](const blk_iq2_xs & b) {
            float db = 0.25f * fp16_to_f32(b.d);
            uint8_t scb = b.scales[ib];
            float s1 = 0, s2 = 0;
            for (int l = 0; l < 4; ++l) {
                uint16_t q = b.qs[4 * ib + l];
                uint64_t g = iq2xs_grid[q & 511u]; uint8_t sm = ksigns_iq2xs[q >> 9];
                float sp = 0;
                for (int j = 0; j < 8; ++j) {
                    float w = (float)((g >> (8 * j)) & 255u); if (sm & (1 << j)) w = -w;
                    sp += w * px.x16[ibl * 256 + ib * 32 + l * 8 + j];
                }
                if (l < 2) s1 += sp; else s2 += sp;
            }
            return db * ((0.5f + (scb & 0xf)) * s1 + (0.5f + (scb >> 4)) * s2);
        };
        sg += run_one(rg[ibl]); su += run_one(ru[ibl]);
    }
    out_g = sg; out_u = su;
}
static inline void dot_pair_iq2_s(const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb, const PackedX & px, const Tables &, float & out_g, float & out_u) {
    const blk_iq2_s * rg = (const blk_iq2_s *)(ebase + (size_t) r * nb01);
    const blk_iq2_s * ru = (const blk_iq2_s *)(ebase + (size_t)(r + n_ff) * nb01);
    float sg = 0, su = 0;
    for (int ibl = 0; ibl < nb; ++ibl) for (int ib = 0; ib < 8; ++ib) {
        auto run_one = [&](const blk_iq2_s & b) {
            float db = 0.25f * fp16_to_f32(b.d);
            uint8_t scb = b.scales[ib]; uint32_t qh = b.qh[ib];
            const uint8_t * qs = b.qs + 4 * ib; const uint8_t * signs = qs + 32;
            float s1 = 0, s2 = 0;
            for (int l = 0; l < 4; ++l) {
                uint64_t g = iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300u)];
                float sp = 0;
                for (int j = 0; j < 8; ++j) {
                    float w = (float)((g >> (8 * j)) & 255u); if (signs[l] & (1 << j)) w = -w;
                    sp += w * px.x16[ibl * 256 + ib * 32 + l * 8 + j];
                }
                if (l < 2) s1 += sp; else s2 += sp;
            }
            return db * ((0.5f + (scb & 0xf)) * s1 + (0.5f + (scb >> 4)) * s2);
        };
        sg += run_one(rg[ibl]); su += run_one(ru[ibl]);
    }
    out_g = sg; out_u = su;
}
static inline void dot_pair_iq1_s(const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb, const PackedX & px, const Tables &, float & out_g, float & out_u) {
    const blk_iq1_s * rg = (const blk_iq1_s *)(ebase + (size_t) r * nb01);
    const blk_iq1_s * ru = (const blk_iq1_s *)(ebase + (size_t)(r + n_ff) * nb01);
    float sg = 0, su = 0;
    for (int ibl = 0; ibl < nb; ++ibl) for (int ib = 0; ib < 8; ++ib) {
        auto run_one = [&](const blk_iq1_s & b) {
            const uint8_t * qs = b.qs + 4 * ib; uint32_t qh = b.qh[ib];
            float d = fp16_to_f32(b.d) * (float)(2 * ((qh >> 12) & 7u) + 1);
            float delta = (qh & 0x8000u) ? -1.125f : -0.875f;
            const int shifts[4] = {8, 5, 2, -1};
            float s = 0;
            for (int l = 0; l < 4; ++l) {
                uint32_t idx = qs[l] | ((shifts[l] >= 0 ? (qh << shifts[l]) : (qh >> 1)) & 0x700u);
                uint32_t g = iq1s_grid_gpu[idx];
                for (int j = 0; j < 4; ++j) {
                    uint8_t byte = (g >> (8 * j)) & 0xFFu;
                    s += (float)(byte & 0xF) * px.x16[ibl * 256 + ib * 32 + l * 8 + j];
                    s += (float)(byte >> 4)  * px.x16[ibl * 256 + ib * 32 + l * 8 + j + 4];
                }
            }
            return d * (s + px.sum32[ibl * 8 + ib] * delta);
        };
        sg += run_one(rg[ibl]); su += run_one(ru[ibl]);
    }
    out_g = sg; out_u = su;
}
static inline void dot_q2_0_rows(const uint8_t * ebase, size_t nb01, int r0, int r1, int nb64, const PackedH & ph, float * out) {
    for (int r = r0; r < r1; ++r) {
        const blk_q2_0 * row = (const blk_q2_0 *)(ebase + (size_t) r * nb01);
        float s = 0;
        for (int ibl = 0; ibl < nb64; ++ibl) {
            float acc = 0;
            for (int j = 0; j < 16; ++j) {
                uint8_t b = row[ibl].qs[j];
                acc += (float)(b & 3) * ph.h_q2[ibl * 64 + j] + (float)((b >> 2) & 3) * ph.h_q2[ibl * 64 + 16 + j]
                     + (float)((b >> 4) & 3) * ph.h_q2[ibl * 64 + 32 + j] + (float)(b >> 6) * ph.h_q2[ibl * 64 + 48 + j];
            }
            s += fp16_to_f32(row[ibl].d) * (acc - ph.sum64[ibl]);
        }
        out[r] = s;
    }
}
static inline void dot_nvfp4_rows(const uint8_t * ebase, size_t nb01, int r0, int r1, int nb64, const PackedH & ph, const Tables & T, float * out) {
    for (int r = r0; r < r1; ++r) {
        const blk_nvfp4 * row = (const blk_nvfp4 *)(ebase + (size_t) r * nb01);
        float s = 0;
        for (int ibl = 0; ibl < nb64; ++ibl) for (int sb = 0; sb < 4; ++sb) {
            float d = 0.5f * T.ue4m3[row[ibl].d[sb]];
            float acc = 0;
            for (int j = 0; j < 8; ++j) {
                uint8_t q = row[ibl].qs[sb * 8 + j];
                acc += T.nvfp4_x2[q & 15] * ph.h_lin[ibl * 64 + sb * 16 + j];
                acc += T.nvfp4_x2[q >> 4] * ph.h_lin[ibl * 64 + sb * 16 + j + 8];
            }
            s += d * acc;
        }
        out[r] = s;
    }
}
static inline void dot_q3_K_rows(const uint8_t * wbase, size_t nb01, int r0, int r1, int nb256, const PackedX & px, float softcap, float * out) {
    for (int r = r0; r < r1; ++r) {
        const blk_q3_K * row = (const blk_q3_K *)(wbase + (size_t) r * nb01);
        float sum = 0;
        for (int ibl = 0; ibl < nb256; ++ibl) {
            const blk_q3_K & b = row[ibl];
            float d_all = fp16_to_f32(b.d);
            uint32_t aux[4]; memcpy(aux, b.scales, 12);
            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            const int8_t * sc = (const int8_t *) aux;
            int is = 0; uint8_t m = 1;
            const float * xp = px.x16 + ibl * 256;
            for (int hi = 0; hi < 2; ++hi) for (int sh = 0; sh < 8; sh += 2) {
                float d0 = 0, d1 = 0;
                for (int l = 0; l < 16; ++l) {
                    int q0 = ((b.qs[hi * 32 + l] >> sh) & 3) - ((b.hmask[l] & m) ? 0 : 4);
                    int q1 = ((b.qs[hi * 32 + 16 + l] >> sh) & 3) - ((b.hmask[16 + l] & m) ? 0 : 4);
                    d0 += q0 * xp[l]; d1 += q1 * xp[16 + l];
                }
                sum += d_all * ((float)(sc[is] - 32) * d0 + (float)(sc[is + 1] - 32) * d1);
                is += 2; m <<= 1; xp += 32;
            }
        }
        out[r] = softcap > 0.0f ? (softcap * tanhf(sum / softcap)) : sum;
    }
}
static inline void dot_q3_K_sdot_rows(const uint8_t * wbase, size_t nb01, int r0, int r1, int nb256, const PackedX & px, float softcap, float * out) {
    dot_q3_K_rows(wbase, nb01, r0, r1, nb256, px, softcap, out);
}
static inline void dot_q3_K_sdot_batch(const uint8_t * wbase, size_t nb01, int r0, int r1, int nb256, const PackedX * pxs, int T, int n_vocab_pad, float softcap, float * out) {
    for (int t = 0; t < T; ++t) dot_q3_K_rows(wbase, nb01, r0, r1, nb256, pxs[t], softcap, out + (size_t) t * n_vocab_pad);
}
static inline void dot_pair_iq2_xxs_sdot(const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb, const PackedX & px, const Tables & T, float & g, float & u) { dot_pair_iq2_xxs(ebase, nb01, r, n_ff, nb, px, T, g, u); }
static inline void dot_pair_iq2_xs_sdot (const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb, const PackedX & px, const Tables & T, float & g, float & u) { dot_pair_iq2_xs (ebase, nb01, r, n_ff, nb, px, T, g, u); }
static inline void dot_pair_iq2_s_sdot  (const uint8_t * ebase, size_t nb01, int r, int n_ff, int nb, const PackedX & px, const Tables & T, float & g, float & u) { dot_pair_iq2_s  (ebase, nb01, r, n_ff, nb, px, T, g, u); }
static inline void dot_q2_0_sdot_rows   (const uint8_t * ebase, size_t nb01, int r0, int r1, int nb64, const PackedH & ph, float * out) { dot_q2_0_rows(ebase, nb01, r0, r1, nb64, ph, out); }

template<bool IS_128>
static inline void dot_pair_q2l_fp16(const uint8_t * ebase, size_t nb01, int r, int n_embd, const PackedX & px, float & out_g, float & out_u) {
    auto dot_one = [&](const uint8_t * rp) {
        float s = 0.0f;
        if (IS_128) {
            const auto * b = (const inkpack::blk_q2l128 *) rp;
            for (int ib = 0; ib < n_embd / 128; ++ib) {
                const float d = fp16_to_f32(b[ib].d), m = fp16_to_f32(b[ib].m);
                float acc = 0.0f;
                for (int c = 0; c < 2; ++c) {
                    const uint8_t * qs = b[ib].qs + c * 16;
                    const float * xp = px.x16 + ib * 128 + c * 64;
                    for (int j = 0; j < 16; ++j) {
                        uint8_t q = qs[j];
                        acc += (q & 3) * xp[j] + ((q >> 2) & 3) * xp[j + 16] + ((q >> 4) & 3) * xp[j + 32] + (q >> 6) * xp[j + 48];
                    }
                }
                s += d * acc + m * px.sum128[ib];
            }
        } else {
            const auto * b = (const inkpack::blk_q2l64 *) rp;
            for (int ib = 0; ib < n_embd / 64; ++ib) {
                const float d = fp16_to_f32(b[ib].d), m = fp16_to_f32(b[ib].m);
                const float * xp = px.x16 + ib * 64;
                float acc = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    uint8_t q = b[ib].qs[j];
                    acc += (q & 3) * xp[j] + ((q >> 2) & 3) * xp[j + 16] + ((q >> 4) & 3) * xp[j + 32] + (q >> 6) * xp[j + 48];
                }
                s += d * acc + m * px.sum64[ib];
            }
        }
        return s;
    };
    out_g = dot_one(ebase + (size_t)(2 * r)     * nb01);
    out_u = dot_one(ebase + (size_t)(2 * r + 1) * nb01);
}
template<bool IS_128>
static inline void dot_pair_q2l_sdot(const uint8_t * ebase, size_t nb01, int r, int n_embd, const PackedX & px, float & g, float & u) {
    dot_pair_q2l_fp16<IS_128>(ebase, nb01, r, n_embd, px, g, u);
}
template<bool IS_128>
static inline void dot_q2l_rows_fp16(const uint8_t * ebase, size_t nb01, int r0, int r1, int n_ff, const PackedH & ph, float * out) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = ebase + (size_t) r * nb01;
        float s = 0.0f;
        if (IS_128) {
            const auto * b = (const inkpack::blk_q2l128 *) rp;
            for (int ib = 0; ib < n_ff / 128; ++ib) {
                const float d = fp16_to_f32(b[ib].d), m = fp16_to_f32(b[ib].m);
                float acc = 0.0f;
                for (int c = 0; c < 2; ++c) {
                    const uint8_t * qs = b[ib].qs + c * 16;
                    const float * hp = ph.h_lin + ib * 128 + c * 64;
                    for (int j = 0; j < 16; ++j) {
                        uint8_t q = qs[j];
                        acc += (q & 3) * hp[j] + ((q >> 2) & 3) * hp[j + 16] + ((q >> 4) & 3) * hp[j + 32] + (q >> 6) * hp[j + 48];
                    }
                }
                s += d * acc + m * ph.sum128[ib];
            }
        } else {
            const auto * b = (const inkpack::blk_q2l64 *) rp;
            for (int ib = 0; ib < n_ff / 64; ++ib) {
                const float d = fp16_to_f32(b[ib].d), m = fp16_to_f32(b[ib].m);
                const float * hp = ph.h_lin + ib * 64;
                float acc = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    uint8_t q = b[ib].qs[j];
                    acc += (q & 3) * hp[j] + ((q >> 2) & 3) * hp[j + 16] + ((q >> 4) & 3) * hp[j + 32] + (q >> 6) * hp[j + 48];
                }
                s += d * acc + m * ph.sum64[ib];
            }
        }
        out[r] = s;
    }
}
template<bool IS_128>
static inline void dot_q2l_rows_sdot(const uint8_t * ebase, size_t nb01, int r0, int r1, int n_ff, const PackedH & ph, float * out) {
    dot_q2l_rows_fp16<IS_128>(ebase, nb01, r0, r1, n_ff, ph, out);
}
#endif

// ------------------------------------------------------------------ Dispatch helper for gate_up + situ slice [r0, r1)
static inline void run_gu_situ_slice(
        ggml_type gu_type, const uint8_t * ebase, size_t nb01, int n_embd, int n_ff,
        float rsc, float beta, float lambda, const PackedX & px, int r0, int r1, float * h_out, bool use_sdot = false) {
    const Tables & T = tables();
    const int nb = n_embd / 256;
    for (int r = r0; r < r1; ++r) {
        float g = 0.0f, u = 0.0f;
        if (use_sdot && px.has_q8) {
            switch (gu_type) {
                case GGML_TYPE_IQ2_XXS: dot_pair_iq2_xxs_sdot(ebase, nb01, r, n_ff, nb, px, T, g, u); break;
                case GGML_TYPE_IQ2_XS:  dot_pair_iq2_xs_sdot (ebase, nb01, r, n_ff, nb, px, T, g, u); break;
                case GGML_TYPE_IQ2_S:   dot_pair_iq2_s_sdot  (ebase, nb01, r, n_ff, nb, px, T, g, u); break;
                case GGML_TYPE_IQ1_S:   dot_pair_iq1_s       (ebase, nb01, r, n_ff, nb, px, T, g, u); break;
                default: break;
            }
        } else {
            switch (gu_type) {
                case GGML_TYPE_IQ2_XXS: dot_pair_iq2_xxs(ebase, nb01, r, n_ff, nb, px, T, g, u); break;
                case GGML_TYPE_IQ2_XS:  dot_pair_iq2_xs (ebase, nb01, r, n_ff, nb, px, T, g, u); break;
                case GGML_TYPE_IQ2_S:   dot_pair_iq2_s  (ebase, nb01, r, n_ff, nb, px, T, g, u); break;
                case GGML_TYPE_IQ1_S:   dot_pair_iq1_s  (ebase, nb01, r, n_ff, nb, px, T, g, u); break;
                default: break;
            }
        }
        h_out[r] = situ_scalar(g * rsc, u * rsc, beta, lambda);
    }
}

static inline void run_dn_slice(
        ggml_type dn_type, const uint8_t * ebase, size_t nb01, int n_ff,
        const PackedH & ph, int r0, int r1, float * y_out, bool use_sdot = false) {
    const int nb64 = n_ff / 64;
    if (dn_type == GGML_TYPE_Q2_0) {
        if (use_sdot) dot_q2_0_sdot_rows(ebase, nb01, r0, r1, nb64, ph, y_out);
        else          dot_q2_0_rows     (ebase, nb01, r0, r1, nb64, ph, y_out);
    } else if (dn_type == GGML_TYPE_NVFP4) {
        dot_nvfp4_rows(ebase, nb01, r0, r1, nb64, ph, tables(), y_out);
    }
}

// ------------------------------------------------------------------ Persistent Firestorm P-Core Worker Pool
// Uses main thread as worker 0 + (N-1) pinned QOS_CLASS_USER_INTERACTIVE worker threads.
// Zero-syscall atomic epoch spin during active tokens (<0.5 us barrier), condvar park when idle (0% CPU).
class PCorePool {
public:
    PCorePool() = default;
    ~PCorePool() { stop(); }

    void start(int n_threads) {
        n_threads = std::max(1, std::min(8, n_threads));
        if (n_threads == total_threads_) return;
        stop();
        tables().init();
        total_threads_ = n_threads;
        quit_.store(false, std::memory_order_relaxed);
        spinning_.store(false, std::memory_order_relaxed);
        epoch_.store(0, std::memory_order_relaxed);
        done_cnt_.store(0, std::memory_order_relaxed);
        n_asleep_.store(0, std::memory_order_relaxed);
        for (int t = 1; t < total_threads_; ++t) {
            workers_.emplace_back([this, t] { worker_loop(t); });
        }
    }

    void stop() {
        if (workers_.empty()) return;
        spinning_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_.store(true, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_.notify_all();
        for (auto & th : workers_) if (th.joinable()) th.join();
        workers_.clear();
        total_threads_ = 1;
    }

    int num_threads() const { return total_threads_; }

    // Enter active token mode: wake workers into low-latency spin so per-layer barriers cost <0.5 us
    void begin_active() {
        if (total_threads_ <= 1) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            spinning_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    // Leave active token mode: workers park on condvar (0% idle CPU)
    void end_active() {
        if (total_threads_ <= 1) return;
        spinning_.store(false, std::memory_order_release);
    }

    // Run fn(tid, n_threads) in parallel across main thread (tid=0) + worker threads (tid=1..N-1)
    template <typename Fn>
    void parallel_for(Fn && fn) {
        const int nt = total_threads_;
        if (nt <= 1) {
            fn(0, 1);
            return;
        }
        auto thunk = [](void * ctx, int tid, int n) { (*static_cast<Fn *>(ctx))(tid, n); };
        fn_ptr_ = thunk;
        fn_ctx_ = &fn;
        done_cnt_.store(0, std::memory_order_relaxed);
        // Dekker seq_cst invariant: publish epoch_ FIRST, then check n_asleep_ (100% deadlock-free on ARM64!)
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (!spinning_.load(std::memory_order_relaxed) || n_asleep_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        // Main thread does slice 0
        fn(0, nt);
        // Spin until all nt-1 workers finish
        while (done_cnt_.load(std::memory_order_acquire) < nt - 1) {
#if defined(__aarch64__)
            __asm__ __volatile__("yield" ::: "memory");
#endif
        }
    }

    // Execute 1 complete MoE expert (gate_up + situ + down) in parallel across all P-cores!
    void run_expert(
            ggml_type gu_type, const uint8_t * gu_ptr, size_t gu_nb01,
            ggml_type dn_type, const uint8_t * dn_ptr, size_t dn_nb01,
            int n_embd, int n_ff, float rsc, float beta, float lambda,
            const PackedX & px, float * y_out, bool use_sdot = false) {
        // Stage 1: gate_up + situ -> h_tmp[0..n_ff-1]
        parallel_for([&](int tid, int nt) {
            const int r0 = (tid * n_ff) / nt;
            const int r1 = ((tid + 1) * n_ff) / nt;
            run_gu_situ_slice(gu_type, gu_ptr, gu_nb01, n_embd, n_ff, rsc, beta, lambda, px, r0, r1, h_tmp_, use_sdot);
        });
        // Pack h_tmp into L1-friendly de-interleaved FP16 or int8 (takes ~0.2 us)
        if (dn_type == GGML_TYPE_Q2_0) {
            if (use_sdot) ph_.pack_for_q2_q8(h_tmp_, n_ff);
            else          ph_.pack_for_q2   (h_tmp_, n_ff);
        } else {
            ph_.pack_linear(h_tmp_, n_ff);
        }
        // Stage 2: down -> y_out[0..n_embd-1]
        parallel_for([&](int tid, int nt) {
            const int r0 = (tid * n_embd) / nt;
            const int r1 = ((tid + 1) * n_embd) / nt;
            run_dn_slice(dn_type, dn_ptr, dn_nb01, n_ff, ph_, r0, r1, y_out, use_sdot);
        });
    }

    // Execute 1 complete Zero-LUT INK_Q2L MoE expert (interleaved gate_up + situ + down) across all P-cores!
    void run_expert_q2l(
            uint8_t gu_dtype, const uint8_t * gu_ptr, size_t gu_nb01,
            uint8_t dn_dtype, const uint8_t * dn_ptr, size_t dn_nb01,
            int n_embd, int n_ff, float beta, float lambda,
            const PackedX & px, float * y_out, bool use_sdot = false) {
        const bool gu_128 = (gu_dtype == inkpack::DTYPE_Q2L128);
        const bool dn_128 = (dn_dtype == inkpack::DTYPE_Q2L128);
        parallel_for([&](int tid, int nt) {
            const int r0 = (tid * n_ff) / nt;
            const int r1 = ((tid + 1) * n_ff) / nt;
            for (int r = r0; r < r1; ++r) {
                float g = 0.0f, u = 0.0f;
                if (use_sdot && px.has_q8) {
                    if (gu_128) dot_pair_q2l_sdot<true> (gu_ptr, gu_nb01, r, n_embd, px, g, u);
                    else        dot_pair_q2l_sdot<false>(gu_ptr, gu_nb01, r, n_embd, px, g, u);
                } else {
                    if (gu_128) dot_pair_q2l_fp16<true> (gu_ptr, gu_nb01, r, n_embd, px, g, u);
                    else        dot_pair_q2l_fp16<false>(gu_ptr, gu_nb01, r, n_embd, px, g, u);
                }
                h_tmp_[r] = situ_scalar(g, u, beta, lambda);
            }
        });
        if (use_sdot) ph_.pack_for_q2l_q8(h_tmp_, n_ff);
        else          ph_.pack_linear    (h_tmp_, n_ff);
        parallel_for([&](int tid, int nt) {
            const int r0 = (tid * n_embd) / nt;
            const int r1 = ((tid + 1) * n_embd) / nt;
            if (use_sdot) {
                if (dn_128) dot_q2l_rows_sdot<true> (dn_ptr, dn_nb01, r0, r1, n_ff, ph_, y_out);
                else        dot_q2l_rows_sdot<false>(dn_ptr, dn_nb01, r0, r1, n_ff, ph_, y_out);
            } else {
                if (dn_128) dot_q2l_rows_fp16<true> (dn_ptr, dn_nb01, r0, r1, n_ff, ph_, y_out);
                else        dot_q2l_rows_fp16<false>(dn_ptr, dn_nb01, r0, r1, n_ff, ph_, y_out);
            }
        });
    }

    // Execute Q3_K LM-head slice [row_start, row_end) in parallel across all P-cores (SDOT default: 1.8x faster!)
    void run_q3k_lm_slice(
            const uint8_t * wbase, size_t nb01, int n_embd,
            int row_start, int row_end, const float * x, float softcap, float * logits_out, bool use_sdot = true) {
        if (use_sdot) px_lm_[0].pack_q8(x, n_embd);
        else          px_lm_[0].pack(x, n_embd);
        const int n_rows = row_end - row_start;
        const int nb256 = n_embd / 256;
        parallel_for([&](int tid, int nt) {
            const int r0 = row_start + (tid * n_rows) / nt;
            const int r1 = row_start + ((tid + 1) * n_rows) / nt;
            if (use_sdot) dot_q3_K_sdot_rows(wbase, nb01, r0, r1, nb256, px_lm_[0], softcap, logits_out);
            else          dot_q3_K_rows     (wbase, nb01, r0, r1, nb256, px_lm_[0], softcap, logits_out);
        });
    }

    // Execute batched Q3_K LM-head slice [row_start, row_end) for T <= 4 tokens (eval_verify)
    void run_q3k_lm_batch(
            const uint8_t * wbase, size_t nb01, int n_embd, int T, int n_vocab_pad,
            int row_start, int row_end, const float * x, float softcap, float * logits_out) {
        for (int t = 0; t < T; ++t) px_lm_[t].pack_q8(x + (size_t) t * n_embd, n_embd);
        const int n_rows = row_end - row_start;
        const int nb256 = n_embd / 256;
        parallel_for([&](int tid, int nt) {
            const int r0 = row_start + (tid * n_rows) / nt;
            const int r1 = row_start + ((tid + 1) * n_rows) / nt;
            dot_q3_K_sdot_batch(wbase, nb01, r0, r1, nb256, px_lm_, T, n_vocab_pad, softcap, logits_out);
        });
    }

private:
    void worker_loop(int tid) {
#if defined(__APPLE__)
        // Schedule onto Firestorm P-cores on Apple Silicon
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        uint64_t seen = 0;
        int idle_spins = 0;
        for (;;) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                // Bounded short spin (~40 us) keeps intra-burst barriers <0.5 us without burning P-cores while GPU is busy!
                if (spinning_.load(std::memory_order_acquire) && idle_spins < 4096) {
                    idle_spins++;
#if defined(__aarch64__)
                    __asm__ __volatile__("yield" ::: "memory");
#endif
                    continue;
                }
                std::unique_lock<std::mutex> lk(mu_);
                n_asleep_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&] {
                    return quit_.load(std::memory_order_seq_cst)
                        || epoch_.load(std::memory_order_seq_cst) != seen;
                });
                n_asleep_.fetch_sub(1, std::memory_order_seq_cst);
                if (quit_.load(std::memory_order_acquire)) return;
                cur = epoch_.load(std::memory_order_acquire);
                if (cur == seen) continue;
            }
            if (quit_.load(std::memory_order_acquire)) return;
            seen = cur;
            idle_spins = 0;
            fn_ptr_(fn_ctx_, tid, total_threads_);
            done_cnt_.fetch_add(1, std::memory_order_release);
        }
    }

    int total_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> quit_{false};
    std::atomic<bool> spinning_{false};
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> done_cnt_{0};
    std::atomic<int> n_asleep_{0};
    void (*fn_ptr_)(void *, int, int) = nullptr;
    void * fn_ctx_ = nullptr;

    alignas(64) float h_tmp_[PackedH::MAX_FF];
    PackedH ph_;
    PackedX px_lm_[8];
};

} // namespace ink_cpu
