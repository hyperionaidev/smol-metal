// calib_data.h: Calibration statistics collected from the unmodified GGUF on clean separate corpora.
// Used by tools/ink_repack.mm for non-uniform expert pruning, zero-cost AWQ folding, ggml imatrix,
// activation-weighted INK_Q2L quantization, and shared with @spec-arch for SHRT SVD & VCFG audits.
#pragma once

#include "inkpack.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ink {

static constexpr uint32_t CALIB_MAGIC   = 0x434B4E49u; // "INKC"
static constexpr uint32_t CALIB_VERSION = 1u;

struct CalibHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tokens;
    uint32_t n_phys;      // 24
    uint32_t n_expert;    // 128
    uint32_t n_slot;      // 48
    uint32_t n_embd;      // 2304
    uint32_t n_ff;        // 1152
    uint32_t n_q;         // 3072
    uint32_t flags;       // bit0: has_out_cov, bit1: has_per_expert_xh
    uint64_t reserved[2];
};

struct CalibData {
    static constexpr int NP = 24;
    static constexpr int NE = 128;
    static constexpr int NS = 48;
    static constexpr int D  = 2304;
    static constexpr int FF = 1152;
    static constexpr int NQ = 3072;

    uint32_t n_tokens = 0;

    // Pre-RMSNorm & pre-linear channel squared-activation sums (double precision while accumulating)
    std::vector<double> attn_q_sq;   // [NP * D]  (SWA: attn_norm across Q/K/V; non-SWA: q_inp_norm)
    std::vector<double> attn_k_sq;   // [NP * D]  (non-SWA: k_inp_norm)
    std::vector<double> attn_v_sq;   // [NP * D]  (non-SWA: v_inp_norm)
    std::vector<double> attn_o_sq;   // [NP * NQ] (b_att right before wo, for Q4_K imatrix)
    std::vector<double> ffn_in_sq;   // [NP * D]  (b_x right after ffn_norm across all visits)
    std::vector<double> out_in_sq;   // [D]       (b_x right after output_norm)
    uint64_t attn_q_cnt[NP] = {};
    uint64_t attn_k_cnt[NP] = {};
    uint64_t attn_v_cnt[NP] = {};
    uint64_t attn_o_cnt[NP] = {};
    uint64_t ffn_in_cnt[NP] = {};
    uint64_t out_in_cnt     = 0;

    // Per-layer, per-expert importance & activation importance matrices
    std::vector<uint64_t> exp_count;      // [NP * NE]
    std::vector<double>   exp_prob_sum;   // [NP * NE] sum of normalized routing weight w_{t,e}
    std::vector<double>   exp_energy;     // [NP * NE] sum w_{t,e} * ||y_{t,e}||_2  (L2 routed output energy!)
    std::vector<double>   exp_energy_sq;  // [NP * NE] sum w_{t,e}^2 * ||y_{t,e}||_2^2
    std::vector<float>    exp_x_sq;       // [NP * NE * D]  per-expert input x_j^2 for gate_up (~27 MiB)
    std::vector<float>    exp_h_sq;       // [NP * NE * FF] per-expert hidden h_j^2 for down (~13.5 MiB)

    // Per-visit (48 logical visits) routing & residual delta stats (shared with @spec-arch)
    std::vector<float> visit_exp_prob;    // [NS * NE]
    double visit_moe_norm[NS] = {};       // sum ||b_moe||_2
    double visit_in_norm[NS]  = {};       // sum ||b_cur||_2 before MoE add

    // Unnormalized covariance of output_norm activations: sum_t x_out[t] x_out[t]^T (~20.2 MiB)
    std::vector<float> out_cov;           // [D * D]

    void init(bool with_cov = true) {
        n_tokens = 0;
        attn_q_sq.assign((size_t) NP * D, 0.0);
        attn_k_sq.assign((size_t) NP * D, 0.0);
        attn_v_sq.assign((size_t) NP * D, 0.0);
        attn_o_sq.assign((size_t) NP * NQ, 0.0);
        ffn_in_sq.assign((size_t) NP * D, 0.0);
        out_in_sq.assign((size_t) D, 0.0);
        memset(attn_q_cnt, 0, sizeof(attn_q_cnt));
        memset(attn_k_cnt, 0, sizeof(attn_k_cnt));
        memset(attn_v_cnt, 0, sizeof(attn_v_cnt));
        memset(attn_o_cnt, 0, sizeof(attn_o_cnt));
        memset(ffn_in_cnt, 0, sizeof(ffn_in_cnt));
        out_in_cnt = 0;
        exp_count.assign((size_t) NP * NE, 0);
        exp_prob_sum.assign((size_t) NP * NE, 0.0);
        exp_energy.assign((size_t) NP * NE, 0.0);
        exp_energy_sq.assign((size_t) NP * NE, 0.0);
        exp_x_sq.assign((size_t) NP * NE * D, 0.0f);
        exp_h_sq.assign((size_t) NP * NE * FF, 0.0f);
        visit_exp_prob.assign((size_t) NS * NE, 0.0f);
        memset(visit_moe_norm, 0, sizeof(visit_moe_norm));
        memset(visit_in_norm, 0, sizeof(visit_in_norm));
        if (with_cov) out_cov.assign((size_t) D * D, 0.0f);
        else out_cov.clear();
    }

    static void add_sq_rows(double * dst, const float * x, int T, int cols) {
        for (int t = 0; t < T; ++t) {
            const float * row = x + (size_t) t * cols;
            for (int j = 0; j < cols; ++j) dst[j] += (double) row[j] * (double) row[j];
        }
    }

    bool save(const std::string & path) const {
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) return false;
        CalibHeader h = {};
        h.magic    = CALIB_MAGIC;
        h.version  = CALIB_VERSION;
        h.n_tokens = n_tokens;
        h.n_phys   = NP;
        h.n_expert = NE;
        h.n_slot   = NS;
        h.n_embd   = D;
        h.n_ff     = FF;
        h.n_q      = NQ;
        h.flags    = (out_cov.empty() ? 0u : 1u) | 2u;
        auto wr = [&](const void * p, size_t n) { return fwrite(p, 1, n, f) == n; };
        bool ok = wr(&h, sizeof(h));
        ok = ok && wr(attn_q_sq.data(), attn_q_sq.size() * sizeof(double));
        ok = ok && wr(attn_k_sq.data(), attn_k_sq.size() * sizeof(double));
        ok = ok && wr(attn_v_sq.data(), attn_v_sq.size() * sizeof(double));
        ok = ok && wr(attn_o_sq.data(), attn_o_sq.size() * sizeof(double));
        ok = ok && wr(ffn_in_sq.data(), ffn_in_sq.size() * sizeof(double));
        ok = ok && wr(out_in_sq.data(), out_in_sq.size() * sizeof(double));
        ok = ok && wr(attn_q_cnt, sizeof(attn_q_cnt));
        ok = ok && wr(attn_k_cnt, sizeof(attn_k_cnt));
        ok = ok && wr(attn_v_cnt, sizeof(attn_v_cnt));
        ok = ok && wr(attn_o_cnt, sizeof(attn_o_cnt));
        ok = ok && wr(ffn_in_cnt, sizeof(ffn_in_cnt));
        ok = ok && wr(&out_in_cnt, sizeof(out_in_cnt));
        ok = ok && wr(exp_count.data(), exp_count.size() * sizeof(uint64_t));
        ok = ok && wr(exp_prob_sum.data(), exp_prob_sum.size() * sizeof(double));
        ok = ok && wr(exp_energy.data(), exp_energy.size() * sizeof(double));
        ok = ok && wr(exp_energy_sq.data(), exp_energy_sq.size() * sizeof(double));
        ok = ok && wr(exp_x_sq.data(), exp_x_sq.size() * sizeof(float));
        ok = ok && wr(exp_h_sq.data(), exp_h_sq.size() * sizeof(float));
        ok = ok && wr(visit_exp_prob.data(), visit_exp_prob.size() * sizeof(float));
        ok = ok && wr(visit_moe_norm, sizeof(visit_moe_norm));
        ok = ok && wr(visit_in_norm, sizeof(visit_in_norm));
        if (!out_cov.empty()) {
            // Mirror upper triangle into lower triangle before saving
            std::vector<float> sym = out_cov;
            for (int i = 0; i < D; ++i)
                for (int j = i + 1; j < D; ++j)
                    sym[(size_t) j * D + i] = sym[(size_t) i * D + j];
            ok = ok && wr(sym.data(), sym.size() * sizeof(float));
        }
        fclose(f);
        return ok;
    }

    bool load(const std::string & path) {
        FILE * f = fopen(path.c_str(), "rb");
        if (!f) return false;
        CalibHeader h = {};
        if (fread(&h, sizeof(h), 1, f) != 1 || h.magic != CALIB_MAGIC || h.version != CALIB_VERSION) {
            fclose(f);
            return false;
        }
        const bool has_cov = (h.flags & 1u) != 0;
        init(has_cov);
        n_tokens = h.n_tokens;
        auto rd = [&](void * p, size_t n) { return fread(p, 1, n, f) == n; };
        bool ok = true;
        ok = ok && rd(attn_q_sq.data(), attn_q_sq.size() * sizeof(double));
        ok = ok && rd(attn_k_sq.data(), attn_k_sq.size() * sizeof(double));
        ok = ok && rd(attn_v_sq.data(), attn_v_sq.size() * sizeof(double));
        ok = ok && rd(attn_o_sq.data(), attn_o_sq.size() * sizeof(double));
        ok = ok && rd(ffn_in_sq.data(), ffn_in_sq.size() * sizeof(double));
        ok = ok && rd(out_in_sq.data(), out_in_sq.size() * sizeof(double));
        ok = ok && rd(attn_q_cnt, sizeof(attn_q_cnt));
        ok = ok && rd(attn_k_cnt, sizeof(attn_k_cnt));
        ok = ok && rd(attn_v_cnt, sizeof(attn_v_cnt));
        ok = ok && rd(attn_o_cnt, sizeof(attn_o_cnt));
        ok = ok && rd(ffn_in_cnt, sizeof(ffn_in_cnt));
        ok = ok && rd(&out_in_cnt, sizeof(out_in_cnt));
        ok = ok && rd(exp_count.data(), exp_count.size() * sizeof(uint64_t));
        ok = ok && rd(exp_prob_sum.data(), exp_prob_sum.size() * sizeof(double));
        ok = ok && rd(exp_energy.data(), exp_energy.size() * sizeof(double));
        ok = ok && rd(exp_energy_sq.data(), exp_energy_sq.size() * sizeof(double));
        ok = ok && rd(exp_x_sq.data(), exp_x_sq.size() * sizeof(float));
        ok = ok && rd(exp_h_sq.data(), exp_h_sq.size() * sizeof(float));
        ok = ok && rd(visit_exp_prob.data(), visit_exp_prob.size() * sizeof(float));
        ok = ok && rd(visit_moe_norm, sizeof(visit_moe_norm));
        ok = ok && rd(visit_in_norm, sizeof(visit_in_norm));
        if (has_cov) ok = ok && rd(out_cov.data(), out_cov.size() * sizeof(float));
        fclose(f);
        return ok;
    }
};

} // namespace ink
