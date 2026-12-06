// inkpack_spec.h: Shared binary section formats for .inkpack v1 architecture extensions:
//   - SHRT: 2-stage Activation-Weighted SVD (or Cluster) LM-head shortlist
//   - VCFG: Per-visit (48 logical visits) topk/top_p/min_k/skip budgets
//   - DRFT: Calibrated ultra-fast lossless drafter weights (EAGLE-0 / Prelude / Pass0 bridge)
//   - CALD: Calibration hidden-state capture format (offline tool only)
#pragma once

#include <cstdint>
#include <cstring>

namespace ink_spec {

static constexpr uint32_t FOURCC(char a, char b, char c, char d) {
    return (uint32_t)(uint8_t)a | ((uint32_t)(uint8_t)b << 8) | ((uint32_t)(uint8_t)c << 16) | ((uint32_t)(uint8_t)d << 24);
}

static constexpr uint32_t TAG_SHRT = FOURCC('S', 'H', 'R', 'T');
static constexpr uint32_t TAG_VCFG = FOURCC('V', 'C', 'F', 'G');
static constexpr uint32_t TAG_DRFT = FOURCC('D', 'R', 'F', 'T');
static constexpr uint32_t TAG_CALD = FOURCC('C', 'A', 'L', 'D');

// ------------------------------------------------------------------ SHRT: 2-stage LM-head shortlist
enum ShrtMode : uint32_t {
    SHRT_MODE_NONE    = 0,
    SHRT_MODE_SVD_Q8  = 1,  // V_R [R, n_embd] FP16, U_R [n_vocab_pad, R] int8, U_sc [n_vocab_pad] FP16
    SHRT_MODE_SVD_Q4  = 2,  // V_R [R, n_embd] FP16, U_R [n_vocab_pad, R/2] nibbles, U_sc [n_vocab_pad] FP16
    SHRT_MODE_CLUSTER = 3,  // K-means centroids [n_clusters, n_embd] FP16 + cluster_off + row_to_tok
};

struct alignas(8) ShrtHeader {
    uint32_t magic;         // TAG_SHRT
    uint32_t version;       // 1
    uint32_t mode;          // ShrtMode
    uint32_t rank;          // R (multiple of 32, e.g. 64, 96, 128) or n_clusters
    uint32_t n_embd;        // 2304
    uint32_t n_vocab;       // 200058
    uint32_t n_vocab_pad;   // 200064 (multiple of 64)
    uint32_t default_K;     // default Stage-2 exact shortlist size (e.g. 2048 or 4096)
    uint64_t v_off;         // offset from start of SHRT section to V_R (64B aligned)
    uint64_t u_off;         // offset from start of SHRT section to U_R (64B aligned)
    uint64_t u_sc_off;      // offset from start of SHRT section to U_scale (64B aligned)
    uint64_t aux_off;       // optional extra table (e.g. mean bias or cluster map)
};
static_assert(sizeof(ShrtHeader) == 64, "ShrtHeader must be 64 bytes");

// ------------------------------------------------------------------ VCFG: per-visit 48-visit budgets
enum VisitSkipFlags : uint8_t {
    VSKIP_NONE  = 0,
    VSKIP_MOE   = 1 << 0,   // skip MoE FFN on this logical visit
    VSKIP_VISIT = 1 << 1,   // skip entire layer visit (identity residual)
};

struct alignas(8) VcfgSection {
    uint32_t magic;         // TAG_VCFG
    uint32_t version;       // 1
    uint32_t n_visits;      // 48
    uint32_t flags;         // bit0 = res_top_p
    uint8_t  topk[48];      // 0 = keep default (8), else 1..8
    uint8_t  min_k[48];     // 0 = keep default, else 1..8
    uint8_t  skip_flags[48];// VisitSkipFlags
    uint8_t  reserved[48];
    float    top_p[48];     // 0.0 = disabled, else (0, 1]
    float    prob_tau[48];  // 0.0 = disabled
};
static_assert(sizeof(VcfgSection) == 16 + 4 * 48 + 2 * 4 * 48, "VcfgSection size");

// ------------------------------------------------------------------ DRFT: calibrated lossless drafter
enum DrftMode : uint32_t {
    DRFT_MODE_NONE         = 0,
    DRFT_MODE_EAGLE0_LIN   = 1,  // h_hat_{t+1} = W_h * h_t + W_e * e_{t+1} + b   (linear ridge)
    DRFT_MODE_EAGLE0_MLP   = 2,  // linear + residual SwiGLU MLP([h_t; e_{t+1}]) -> h_{t+1}
    DRFT_MODE_PRELUDE_BRG  = 3,  // [h_prelude_{t+1}; h_t] -> h_final_{t+1} (or h_prelude -> h_final)
    DRFT_MODE_PASS0_BRG    = 4,  // h_pass0 -> h_final (or Coda input)
    DRFT_MODE_PASS1_BRG    = 5,  // h_pass1 -> h_final
};

enum DrftDtype : uint32_t {
    DRFT_DTYPE_F16  = 1,
    DRFT_DTYPE_Q8_0 = 2,
    DRFT_DTYPE_Q4_0 = 3,
};

struct alignas(8) DrftHeader {
    uint32_t magic;         // TAG_DRFT
    uint32_t version;       // 1
    uint32_t mode;          // DrftMode
    uint32_t dtype;         // DrftDtype for main weight matrices
    uint32_t in_dim;        // e.g. 4608 (2*2304) or 2304
    uint32_t hid_dim;       // 0 for linear, else MLP hidden dim (e.g. 512 or 1024)
    uint32_t out_dim;       // 2304
    uint32_t flags;         // bit0 = has_bias, bit1 = residual_from_h0, bit2 = use_shrt_only
    uint64_t w0_off;        // offset from start of DRFT section to primary weight [out_dim, in_dim] (or MLP W1)
    uint64_t b0_off;        // offset to F32 bias [out_dim] (0 if none)
    uint64_t w1_off;        // optional second weight (e.g. MLP W2 / gate)
    uint64_t w2_off;        // optional third weight (e.g. MLP down)
};
static_assert(sizeof(DrftHeader) == 64, "DrftHeader must be 64 bytes");

// ------------------------------------------------------------------ CALD: offline calibration state capture
// File layout:
//   CaldHeader (64 B)
//   int32_t  tokens[n_tokens]
//   uint16_t h_emb[n_tokens * n_embd]      (FP16, after tok_norm)
//   uint16_t h_prelude[n_tokens * n_embd]  (FP16, after Prelude layers 0..5)
//   uint16_t h_pass0[n_tokens * n_embd]    (FP16, after Core Pass 0 layers 6..17)
//   uint16_t h_pass1[n_tokens * n_embd]    (FP16, after Core Pass 1 layers 24..35)
//   uint16_t h_final[n_tokens * n_embd]    (FP16, after output_norm, right before lm_head)
struct alignas(8) CaldHeader {
    uint32_t magic;         // TAG_CALD
    uint32_t version;       // 1
    uint32_t n_tokens;
    uint32_t n_embd;        // 2304
    uint32_t n_vocab;       // 200058
    uint32_t flags;         // bitmask of captured states (0x1F = all 5)
    uint64_t reserved[5];
};
static_assert(sizeof(CaldHeader) == 64, "CaldHeader must be 64 bytes");

} // namespace ink_spec
