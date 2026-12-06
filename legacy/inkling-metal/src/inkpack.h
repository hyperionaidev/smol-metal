// inkpack.h: Binary container format (v1) and zero-LUT linear 2-bit block definitions (INK_Q2L64 / INK_Q2L128)
// shared between the offline repacker (tools/ink_repack.mm), the Metal/NEON runtime (src/engine.mm, src/cpu_hybrid.h),
// and custom model sections (SHRT, VCFG, DRFT, EMAP).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace inkpack {

static constexpr uint32_t MAGIC        = 0x504B4E49u; // "INKP" little-endian
static constexpr uint32_t VERSION      = 1u;
static constexpr size_t   PAGE_ALIGN   = 16384u;      // Apple Silicon 16 KiB VM page
static constexpr size_t   TENSOR_ALIGN = 256u;        // Metal buffer offset alignment
static constexpr int      MAX_PHYS     = 24;
static constexpr int      MAX_EXPERT   = 128;
static constexpr int      MAX_SLOT     = 48;

// Custom MoE expert weight dtypes (stored in InkPackHeader::gu_dtype / dn_dtype)
enum MoeDtype : uint8_t {
    DTYPE_NONE   = 0,
    DTYPE_Q2L64  = 1, // 20 B / 64 weights = 2.50 bpw (half d, half m, qs[16] byte-striped)
    DTYPE_Q2L128 = 2, // 36 B / 128 weights = 2.25 bpw (half d, half m, qs[32] = 2x16B byte-striped)
};

// InkPackHeader::flags bits
static constexpr uint32_t FLAG_AWQ_FOLDED      = (1u << 0); // AWQ scales folded into norms/weights
static constexpr uint32_t FLAG_QGR_FUSED       = (1u << 1); // blk.il.attn_qgr concatenates q+gate+rel (+k+v if qgr_has_kv_mask)
static constexpr uint32_t FLAG_SCALES_FOLDED   = (1u << 2); // gu_scale/dn_scale folded into Q2L blocks
static constexpr uint32_t FLAG_CONTIG_LOSSLESS = (1u << 3); // Zero-pruning (128/layer) native ggml_type MoE laid out contiguously as [gu_e | dn_e]

// Standard extensible section tags (4CC little-endian)
static constexpr uint32_t TAG_SHRT = 0x54524853u; // "SHRT" - 2-stage LM-head shortlist (SVD / cluster)
static constexpr uint32_t TAG_VCFG = 0x47464356u; // "VCFG" - per-visit 48-visit routing/skip budgets
static constexpr uint32_t TAG_DRFT = 0x54465244u; // "DRFT" - calibrated lossless drafter weights
static constexpr uint32_t TAG_EMAP = 0x50414D45u; // "EMAP" - surviving expert -> original GGUF expert ID map

static inline uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

// ------------------------------------------------------------------ Zero-LUT linear 2-bit blocks
// Byte-striped packing inside every 16-byte (64-weight) chunk qs[16]:
//   Byte j (0..15) holds 4 weights:
//     q0 = (qs[j] >> 0) & 3  -> weight base + j
//     q1 = (qs[j] >> 2) & 3  -> weight base + j + 16
//     q2 = (qs[j] >> 4) & 3  -> weight base + j + 32
//     q3 = (qs[j] >> 6) & 3  -> weight base + j + 48
//   Dequantized weight: w = fp16(d) * float(q) + fp16(m)
//
// gate_up rows are pair-interleaved: row 2*r = gate[r], row 2*r + 1 = up[r] for r in [0..n_ff-1].
// Expert scales gu_scale[e] and dn_scale[e] are pre-folded into (d, m) at repack time.
#pragma pack(push, 1)
struct blk_q2l64 {
    uint16_t d;      // IEEE-754 FP16 scale
    uint16_t m;      // IEEE-754 FP16 offset/min
    uint8_t  qs[16]; // 64 x 2-bit byte-striped weights
};

struct blk_q2l128 {
    uint16_t d;      // IEEE-754 FP16 scale
    uint16_t m;      // IEEE-754 FP16 offset/min
    uint8_t  qs[32]; // 128 x 2-bit: qs[0..15] for weights 0..63, qs[16..31] for weights 64..127
};
#pragma pack(pop)

static_assert(sizeof(blk_q2l64)  == 20, "blk_q2l64 must be 20 bytes");
static_assert(sizeof(blk_q2l128) == 36, "blk_q2l128 must be 36 bytes");

static inline size_t moe_row_bytes(MoeDtype dt, int ncols) {
    if (dt == DTYPE_Q2L64)  return (size_t)(ncols / 64)  * sizeof(blk_q2l64);
    if (dt == DTYPE_Q2L128) return (size_t)(ncols / 128) * sizeof(blk_q2l128);
    return 0;
}

static inline size_t moe_expert_bytes(MoeDtype dt, int ncols, int nrows) {
    return moe_row_bytes(dt, ncols) * (size_t) nrows;
}

// ------------------------------------------------------------------ Binary header & tables
// Header is fixed at 4096 bytes at file offset 0.
struct InkPackHeaderFields {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;       // 4096
    uint32_t flags;              // bit0: AWQ folded, bit1: qgr fused, bit2: scales folded

    // Architecture constants
    uint32_t n_embd;             // 2304
    uint32_t n_ff;               // 1152
    uint32_t n_head;             // 24
    uint32_t n_head_kv;          // 8
    uint32_t head_dim;           // 128
    uint32_t n_phys;             // 24
    uint32_t core_start;         // 6
    uint32_t core_end;           // 18
    uint32_t n_passes;           // 3
    uint32_t n_used;             // 8
    uint32_t n_vocab;            // 200058
    uint32_t n_vocab_pad;        // 201024
    uint32_t log_floor;          // 8192
    uint32_t rel_extent;         // 1024
    uint32_t swa_mask;           // bit il = 1 if layer il is SWA
    uint32_t qgr_has_kv_mask;    // bit il = 1 if blk.il.attn_qgr includes [wk, wv] (8576 rows vs 6528)

    float    eps;
    float    qk_clip;
    float    rel_clip;
    float    log_alpha;
    float    situ_beta;
    float    situ_lambda;
    float    w_scale;
    float    softcap;

    // Major 16 KiB page-aligned region spans (file offsets & byte lengths)
    uint64_t res_off, res_size;  // RESIDENT_DENSE (dense attention, ctrl, router, norms, convs)
    uint64_t moe_off, moe_size;  // MOE_BANK (all surviving experts contiguous, zero SSD I/O)
    uint64_t lm_off,  lm_size;   // LM_HEAD (output.weight, e.g. Q3_K)
    uint64_t emb_off, emb_size;  // TOKEN_EMBD (IQ4_XS or Q4_0, mmap page-cached)
    uint32_t emb_ggml_type;      // ggml_type of TOKEN_EMBD
    uint32_t emb_row_bytes;      // bytes per vocab row in TOKEN_EMBD
    uint32_t lm_ggml_type;       // ggml_type of LM_HEAD
    uint32_t lm_row_bytes;       // bytes per vocab row in LM_HEAD

    // Directory tables (stored right after header, before page-aligned regions)
    uint64_t tensor_dir_off;
    uint32_t n_tensors;
    uint32_t n_sections;
    uint64_t sec_dir_off;
    uint64_t total_file_bytes;

    // Per-physical-layer MoE layout (offsets are relative to moe_off!)
    uint16_t n_experts[MAX_PHYS];  // surviving experts N_e(l) in [1..128]
    uint8_t  gu_dtype[MAX_PHYS];   // MoeDtype for gate_up
    uint8_t  dn_dtype[MAX_PHYS];   // MoeDtype for down
    uint64_t gu_off[MAX_PHYS];     // offset relative to moe_off
    uint64_t dn_off[MAX_PHYS];     // offset relative to moe_off
    uint64_t gu_stride[MAX_PHYS];  // bytes per expert for gate_up (256B-aligned)
    uint64_t dn_stride[MAX_PHYS];  // bytes per expert for down (256B-aligned)
};

static_assert(sizeof(InkPackHeaderFields) <= 4096, "InkPackHeaderFields exceeds 4096 B");

struct InkPackHeader : InkPackHeaderFields {
    uint8_t reserved[4096 - sizeof(InkPackHeaderFields)];
};
static_assert(sizeof(InkPackHeader) == 4096, "InkPackHeader must be exactly 4096 bytes");

struct TensorEntry {
    char     name[64];     // null-terminated tensor name (e.g. "blk.0.attn_qgr.weight")
    uint32_t ggml_type;    // ggml_type enum value
    uint32_t ndim;         // 1..4
    int64_t  ne[4];        // ggml dimension order: ne[0] = inner (cols), ne[1] = rows
    uint64_t off;          // byte offset relative to region base (res_off for RESIDENT_DENSE)
    uint64_t nbytes;       // exact tensor byte size
};
static_assert(sizeof(TensorEntry) == 120, "TensorEntry size");

struct SectionEntry {
    uint32_t tag;          // 4CC tag (TAG_SHRT, TAG_VCFG, TAG_DRFT, TAG_EMAP)
    uint32_t flags;
    uint64_t off;          // absolute file offset (16 KiB aligned if large, 256B aligned minimum)
    uint64_t size;         // exact payload size in bytes
};
static_assert(sizeof(SectionEntry) == 24, "SectionEntry size");

// ------------------------------------------------------------------ Optional Section Payloads
// Byte-identical to ink_spec::ShrtHeader / VcfgSection / DrftHeader so standalone .bin files
// (INK_SHRT_PATH) and embedded .inkpack sections (via ink-repack attach) share one exact ABI!

// SHRT: 2-stage LM-head shortlist (Activation-Weighted SVD or Cluster)
struct alignas(8) ShrtHeader {
    uint32_t magic;        // TAG_SHRT
    uint32_t version;      // 1
    uint32_t mode;         // 1 = SVD_Q8, 2 = SVD_Q4, 3 = CLUSTER
    uint32_t rank;         // R (multiple of 32, e.g. 64, 96, 128) or n_clusters
    uint32_t n_embd;       // 2304
    uint32_t n_vocab;      // 200058
    uint32_t n_vocab_pad;  // multiple of 64 (e.g. 200064 or 201024)
    uint32_t default_K;    // candidate rows scored in Stage 2 (2048..4096)
    uint64_t v_off;        // relative to SHRT start: V_R [R x n_embd] FP16 (64B-aligned)
    uint64_t u_off;        // relative to SHRT start: U_R [n_vocab_pad x R] int8 (64B-aligned)
    uint64_t u_sc_off;     // relative to SHRT start: U_scale [n_vocab_pad] FP16 (64B-aligned)
    uint64_t aux_off;      // optional extra table (e.g. mean bias or cluster map)
};
static_assert(sizeof(ShrtHeader) == 64, "ShrtHeader must be 64 bytes");

// VCFG: Per-visit routing & skip budgets across all 48 logical layer visits
struct alignas(8) VcfgSection {
    uint32_t magic;               // TAG_VCFG
    uint32_t version;             // 1
    uint32_t n_visits;            // 48
    uint32_t flags;               // bit0 = res_top_p
    uint8_t  topk[MAX_SLOT];      // 0 = default (8), else 1..8
    uint8_t  min_k[MAX_SLOT];     // 0 = default, else 1..8
    uint8_t  skip_flags[MAX_SLOT];// bit0 = skip MoE, bit1 = skip visit
    uint8_t  reserved[MAX_SLOT];
    float    top_p[MAX_SLOT];     // 0 = disabled, (0,1] = nucleus mass
    float    prob_tau[MAX_SLOT];  // 0 = disabled, >0 = relative threshold
};
static_assert(sizeof(VcfgSection) == 592, "VcfgSection must be 592 bytes");

// DRFT: Calibrated lossless drafter weights
struct alignas(8) DrftHeader {
    uint32_t magic;        // TAG_DRFT
    uint32_t version;      // 1
    uint32_t mode;         // 1 = EAGLE0_LIN, 2 = EAGLE0_MLP, 3 = PRELUDE_BRG, 4 = PASS0_BRG, 5 = PASS1_BRG
    uint32_t dtype;        // 1 = F16, 2 = Q8_0, 3 = Q4_0
    uint32_t in_dim;       // e.g. 4608 or 2304
    uint32_t hid_dim;      // 0 for linear, else MLP hidden dim
    uint32_t out_dim;      // 2304
    uint32_t flags;        // bit0 = has_bias, bit1 = residual_from_h0, bit2 = use_shrt_only
    uint64_t w0_off;       // relative to DRFT start
    uint64_t b0_off;       // optional F32 bias offset (0 if none)
    uint64_t w1_off;       // optional second weight
    uint64_t w2_off;       // optional third weight
};
static_assert(sizeof(DrftHeader) == 64, "DrftHeader must be 64 bytes");

// EMAP: Surviving expert -> original GGUF expert ID map
struct EmapSection {
    int16_t orig_id[MAX_PHYS][MAX_EXPERT]; // orig_id[ip][new_e] = original GGUF expert id (-1 if unused)
};
static_assert(sizeof(EmapSection) == MAX_PHYS * MAX_EXPERT * 2, "EmapSection size");

// ------------------------------------------------------------------ Reference pack / unpack & activation-weighted quantizer
static inline void pack_qs64(const uint8_t q[64], uint8_t qs[16]) {
    for (int j = 0; j < 16; ++j) {
        qs[j] = (uint8_t)((q[j] & 3u) |
                         ((q[j + 16] & 3u) << 2) |
                         ((q[j + 32] & 3u) << 4) |
                         ((q[j + 48] & 3u) << 6));
    }
}

static inline void unpack_qs64(const uint8_t qs[16], uint8_t q[64]) {
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = qs[j];
        q[j]      = (b >> 0) & 3u;
        q[j + 16] = (b >> 2) & 3u;
        q[j + 32] = (b >> 4) & 3u;
        q[j + 48] = (b >> 6) & 3u;
    }
}

// Reference FP16 <-> FP32 conversion (uses native ARM64 __fp16 when available, exact IEEE-754 fallback otherwise)
static inline float fp16_bits_to_f32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float) v;
#else
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
#endif
}

static inline uint16_t f32_to_fp16_bits(float x) {
    if (x > 65504.0f)  x = 65504.0f;
    if (x < -65504.0f) x = -65504.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 v = (__fp16) x;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
#else
    uint32_t u;
    memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m = (m | 0x00800000u) >> (1 - e);
        return (uint16_t)(s + ((m + 0x00001000u) >> 13));
    } else if (e >= 31) {
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)(s | 0x7E00u); // NaN
        return (uint16_t)(s | 0x7BFFu);
    }
    // Note: use '+' (NOT '|') so mantissa rounding carry properly increments exponent e!
    const uint32_t exp_mant = ((uint32_t) e << 10) + ((m + 0x00001000u) >> 13);
    if (exp_mant >= 0x7C00u) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | exp_mant);
#endif
}

// 100% bit-exact lossless conversion from ggml Q2_0 block (64 weights, w = d*(q-1)) to byte-striped blk_q2l64
static inline void convert_q2_0_to_q2l64_exact(uint16_t q2_d_bits, const uint8_t q2_qs[16], float extra_scale, blk_q2l64 & dst) {
    uint8_t q_lin[64];
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = q2_qs[j];
        q_lin[4 * j + 0] = (b >> 0) & 3u;
        q_lin[4 * j + 1] = (b >> 2) & 3u;
        q_lin[4 * j + 2] = (b >> 4) & 3u;
        q_lin[4 * j + 3] = (b >> 6) & 3u;
    }
    pack_qs64(q_lin, dst.qs);
    const float d = fp16_bits_to_f32(q2_d_bits) * extra_scale;
    dst.d = f32_to_fp16_bits(d);
    dst.m = f32_to_fp16_bits(-d);
}

static inline void dequantize_q2l64_row(const blk_q2l64 * row, int ncols, float * dst) {
    const int nb = ncols / 64;
    uint8_t q[64];
    for (int b = 0; b < nb; ++b) {
        const float d = fp16_bits_to_f32(row[b].d);
        const float m = fp16_bits_to_f32(row[b].m);
        unpack_qs64(row[b].qs, q);
        for (int i = 0; i < 64; ++i) dst[b * 64 + i] = d * (float) q[i] + m;
    }
}

static inline void dequantize_q2l128_row(const blk_q2l128 * row, int ncols, float * dst) {
    const int nb = ncols / 128;
    uint8_t q0[64], q1[64];
    for (int b = 0; b < nb; ++b) {
        const float d = fp16_bits_to_f32(row[b].d);
        const float m = fp16_bits_to_f32(row[b].m);
        unpack_qs64(row[b].qs, q0);
        unpack_qs64(row[b].qs + 16, q1);
        for (int i = 0; i < 64; ++i) {
            dst[b * 128 + i]      = d * (float) q0[i] + m;
            dst[b * 128 + 64 + i] = d * (float) q1[i] + m;
        }
    }
}

// Weighted optimal 2-bit asymmetric quantizer for a block of N weights (N = 64 or 128).
// Minimizes sum_i imp[i] * (w[i] - (d * q[i] + m))^2 using 1D clipping search + closed-form LS refit!
// If imp == nullptr, uses uniform weights (imp[i] = 1.0f).
template <int N>
static inline void quantize_q2l_block(
        const float * w, const float * imp,
        float & out_d, float & out_m, uint8_t out_q[N]) {
    float wmin = w[0], wmax = w[0];
    double sw = 0.0, sx = 0.0, sx2 = 0.0;
    for (int i = 0; i < N; ++i) {
        if (w[i] < wmin) wmin = w[i];
        if (w[i] > wmax) wmax = w[i];
        const double wi = imp ? (double) imp[i] : 1.0;
        sw  += wi;
        sx  += wi * (double) w[i];
        sx2 += wi * (double) w[i] * (double) w[i];
    }
    if (wmax - wmin < 1e-12f) {
        out_d = 0.0f;
        out_m = wmin;
        memset(out_q, 0, N);
        return;
    }
    const float mean = sw > 0.0 ? (float)(sx / sw) : 0.5f * (wmin + wmax);
    const float var  = sw > 0.0 ? (float) std::max(0.0, sx2 / sw - (double) mean * (double) mean) : 0.0f;
    const float sd   = std::sqrt(var);

    // Search candidate initial scales spanning [min,max] and sigma-clipped ranges, then run 2 steps of exact weighted Lloyd/LS refit
    const float span = wmax - wmin;
    const float cand_d[6] = {
        span / 3.0f,
        span * 0.85f / 3.0f,
        span * 0.72f / 3.0f,
        sd > 1e-9f ? (sd * 1.15f) : (span * 0.60f / 3.0f),
        sd > 1e-9f ? (sd * 0.95f) : (span * 0.50f / 3.0f),
        sd > 1e-9f ? (sd * 0.78f) : (span * 0.40f / 3.0f),
    };

    double best_err = 1e300;
    float  best_d   = span / 3.0f;
    float  best_m   = wmin;
    uint8_t best_q[N];
    uint8_t cur_q[N];

    for (int ci = 0; ci < 6; ++ci) {
        float d = cand_d[ci];
        if (d < 1e-12f) continue;
        float m = (ci == 0) ? wmin : (mean - 1.5f * d);
        for (int iter = 0; iter < 5; ++iter) {
            const float inv_d = 1.0f / d;
            double s_w = 0.0, s_q = 0.0, s_qq = 0.0, s_x = 0.0, s_qx = 0.0;
            bool changed = (iter == 0);
            for (int i = 0; i < N; ++i) {
                int qi = (int) std::lrintf((w[i] - m) * inv_d);
                if (qi < 0) qi = 0;
                else if (qi > 3) qi = 3;
                if (iter > 0 && cur_q[i] != (uint8_t) qi) changed = true;
                cur_q[i] = (uint8_t) qi;
                const double wi = imp ? (double) imp[i] : 1.0;
                const double qd = (double) qi;
                const double xd = (double) w[i];
                s_w  += wi;
                s_q  += wi * qd;
                s_qq += wi * qd * qd;
                s_x  += wi * xd;
                s_qx += wi * qd * xd;
            }
            if (!changed) break;
            // Exact weighted 2x2 least squares for (d, m):
            //   [s_qq  s_q] [d] = [s_qx]
            //   [s_q   s_w] [m]   [s_x ]
            const double det = s_qq * s_w - s_q * s_q;
            if (det > 1e-18) {
                const double nd = (s_qx * s_w - s_q * s_x) / det;
                const double nm = (s_qq * s_x - s_q * s_qx) / det;
                if (nd > 1e-12) {
                    d = (float) nd;
                    m = (float) nm;
                }
            }
        }
        // Final FP16-exact assignment + weighted error evaluation
        const float d16 = fp16_bits_to_f32(f32_to_fp16_bits(d));
        const float m16 = fp16_bits_to_f32(f32_to_fp16_bits(m));
        const float inv_d = d16 > 1e-12f ? (1.0f / d16) : 0.0f;
        double err = 0.0;
        for (int i = 0; i < N; ++i) {
            int qi = inv_d > 0.0f ? (int) std::lrintf((w[i] - m16) * inv_d) : 0;
            if (qi < 0) qi = 0;
            else if (qi > 3) qi = 3;
            cur_q[i] = (uint8_t) qi;
            const double diff = (double) w[i] - ((double) d16 * (double) qi + (double) m16);
            const double wi = imp ? (double) imp[i] : 1.0;
            err += wi * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_d   = d16;
            best_m   = m16;
            memcpy(best_q, cur_q, N);
        }
    }
    out_d = best_d;
    out_m = best_m;
    memcpy(out_q, best_q, N);
}

} // namespace inkpack
