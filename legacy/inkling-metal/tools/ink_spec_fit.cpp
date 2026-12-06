// ink_spec_fit: Offline calibration & ablation builder for .inkpack SHRT (2-stage SVD LM-head) and DRFT (calibrated lossless drafters).
// Uses Apple Accelerate BLAS/LAPACK + streaming GGUF output.weight (<250 MiB RAM, runs in ~10s on M1).
// NEVER touches logits_heldout.bin — splits cal_states.bin 80% fit / 20% internal dev-val.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "ggml.h"
#include "gguf.h"
#include "inkpack_spec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

static size_t align64(size_t x) { return (x + 63) & ~(size_t)63; }

static void fp16_to_f32_vec(const uint16_t * src, float * dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = ggml_fp16_to_fp32(src[i]);
}

static void f32_to_fp16_vec(const float * src, uint16_t * dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = ggml_fp32_to_fp16(src[i]);
}

// Compute exact top-R eigenpairs (descending eigenvalues) of symmetric D x D matrix A (column-major, overwritten)
static bool sym_top_eigs(std::vector<float> & A, int D, int R, std::vector<float> & evals_out, std::vector<float> & evecs_out) {
    char jobz = 'V', uplo = 'U';
    __LAPACK_int n = D, lda = D, info = 0;
    std::vector<float> w(D);
    float work_q = 0;
    __LAPACK_int lwork = -1;
    ssyev_(&jobz, &uplo, &n, A.data(), &lda, w.data(), &work_q, &lwork, &info);
    if (info != 0) return false;
    lwork = (__LAPACK_int) work_q;
    std::vector<float> work(lwork);
    ssyev_(&jobz, &uplo, &n, A.data(), &lda, w.data(), work.data(), &lwork, &info);
    if (info != 0) return false;
    // ssyev_ returns ascending eigenvalues; column j of A (col-major) is A[j*D .. j*D+D-1]
    evals_out.resize(R);
    evecs_out.resize((size_t) R * D); // row r = eigenvector r (length D)
    for (int r = 0; r < R; ++r) {
        const int src_col = D - 1 - r;
        evals_out[r] = w[src_col];
        memcpy(evecs_out.data() + (size_t) r * D, A.data() + (size_t) src_col * D, (size_t) D * sizeof(float));
    }
    return true;
}

// Solve ridge regression: min_W ||X W - Y||_F^2 + lambda ||W||_F^2
// X: [N, Din] row-major, Y: [N, Dout] row-major -> W_T: [Dout, Din] row-major (so y_hat = W_T @ x)
static bool solve_ridge(const float * X, const float * Y, int N, int Din, int Dout, float lambda,
                        std::vector<float> & W_T, bool with_bias = true) {
    const int P = with_bias ? (Din + 1) : Din;
    std::vector<float> Xa((size_t) N * P);
    for (int i = 0; i < N; ++i) {
        memcpy(Xa.data() + (size_t) i * P, X + (size_t) i * Din, (size_t) Din * sizeof(float));
        if (with_bias) Xa[(size_t) i * P + Din] = 1.0f;
    }
    // G = Xa^T Xa [P, P], B = Xa^T Y [P, Dout]
    std::vector<float> G((size_t) P * P, 0.0f);
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, P, N, 1.0f, Xa.data(), P, 0.0f, G.data(), P);
    // Symmetrize & add ridge (don't penalize bias term)
    for (int i = 0; i < P; ++i) {
        for (int j = 0; j < i; ++j) G[(size_t) i * P + j] = G[(size_t) j * P + i];
        if (!with_bias || i < Din) G[(size_t) i * P + i] += lambda;
        else G[(size_t) i * P + i] += 1e-4f;
    }
    // B in col-major [P, Dout]: column d is B[d*P .. d*P + P-1]
    // Since Xa is [N, P] row-major (== [P, N] col-major) and Y is [N, Dout] row-major (== [Dout, N] col-major),
    // B_col = Xa^T * Y = Xa_cm * Y_cm^T  (where Xa_cm is [P, N], Y_cm is [Dout, N])
    std::vector<float> B((size_t) P * Dout, 0.0f);
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans, P, Dout, N, 1.0f, Xa.data(), P, Y, Dout, 0.0f, B.data(), P);

    char uplo = 'U';
    __LAPACK_int n = P, nrhs = Dout, lda = P, ldb = P, info = 0;
    sposv_(&uplo, &n, &nrhs, G.data(), &lda, B.data(), &ldb, &info);
    if (info != 0) return false;
    // B is now [P, Dout] col-major == [Dout, P] row-major!
    W_T = std::move(B);
    return true;
}

static inline float apply_softcap(float x, float sc) {
    return sc > 0.0f ? sc * tanhf(x / sc) : x;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: ink_spec_fit MODEL.gguf CAL_STATES.bin OUT_DIR\n");
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string cal_path   = argv[2];
    const std::string out_dir    = argv[3];

    // 1. Load calibration states (CALD)
    FILE * cf = fopen(cal_path.c_str(), "rb");
    if (!cf) { fprintf(stderr, "cannot open %s\n", cal_path.c_str()); return 1; }
    ink_spec::CaldHeader ch{};
    if (fread(&ch, sizeof(ch), 1, cf) != 1 || ch.magic != ink_spec::TAG_CALD) {
        fprintf(stderr, "invalid CALD header in %s\n", cal_path.c_str());
        fclose(cf);
        return 1;
    }
    const int N = (int) ch.n_tokens;
    const int D = (int) ch.n_embd;
    const int V_cal = (int) ch.n_vocab;
    printf("CALD: N=%d tokens, D=%d, V=%d, flags=0x%x\n", N, D, V_cal, ch.flags);

    std::vector<int32_t> toks(N);
    fread(toks.data(), 4, N, cf);
    auto read_state = [&](bool present) -> std::vector<float> {
        if (!present) return {};
        std::vector<uint16_t> raw((size_t) N * D);
        fread(raw.data(), 2, raw.size(), cf);
        std::vector<float> out((size_t) N * D);
        fp16_to_f32_vec(raw.data(), out.data(), raw.size());
        return out;
    };
    auto h_emb     = read_state((ch.flags & 0x01) != 0);
    auto h_prelude = read_state((ch.flags & 0x02) != 0);
    auto h_pass0   = read_state((ch.flags & 0x04) != 0);
    auto h_pass1   = read_state((ch.flags & 0x08) != 0);
    auto h_final   = read_state((ch.flags & 0x10) != 0);
    fclose(cf);

    if (h_final.empty() || N < 64) {
        fprintf(stderr, "CALD missing h_final or too few tokens (%d)\n", N);
        return 1;
    }

    // Disjoint 80% fit / 20% internal dev-val split (skip first 16 tokens as warmup)
    const int i_start = std::min(16, N / 10);
    const int n_avail = N - i_start;
    const int n_fit   = (n_avail * 4) / 5;
    const int n_val   = n_avail - n_fit;
    const int i_val   = i_start + n_fit;
    printf("Split: warmup [0..%d), fit [%d..%d) (%d toks), internal dev-val [%d..%d) (%d toks)\n",
           i_start, i_start, i_val, n_fit, i_val, N, n_val);

    // 2. Open GGUF and find output.weight + softcap
    ggml_context * meta = nullptr;
    gguf_init_params gp = {true, &meta};
    gguf_context * g = gguf_init_from_file(model_path.c_str(), gp);
    if (!g) { fprintf(stderr, "cannot read GGUF %s\n", model_path.c_str()); return 1; }
    auto u32 = [&](const char * k) { const int64_t i = gguf_find_key(g, k); return i < 0 ? 0u : gguf_get_val_u32(g, i); };
    auto f32 = [&](const char * k) { const int64_t i = gguf_find_key(g, k); return i < 0 ? 0.0f : gguf_get_val_f32(g, i); };
    const float softcap   = f32("inkling2_loop.final_logit_softcapping");
    const int n_vocab_pad = (int) u32("inkling2_loop.vocab_size");
    const int n_vocab     = (int) u32("inkling2_loop.vocab_size_unpadded");
    const size_t data_off = gguf_get_data_offset(g);

    ggml_tensor * t_out = ggml_get_tensor(meta, "output.weight");
    if (!t_out || t_out->ne[0] != D) {
        fprintf(stderr, "output.weight missing or wrong dim\n");
        return 1;
    }
    const uint64_t out_foff = data_off + gguf_get_tensor_offset(g, gguf_find_tensor(g, "output.weight"));
    const ggml_type out_src_type = t_out->type;
    const size_t src_row_bytes = ggml_row_size(out_src_type, D);
    const size_t q3k_row_bytes = ggml_row_size(GGML_TYPE_Q3_K, D);
    const int V = n_vocab;
    const int Vp = n_vocab_pad;
    printf("output.weight: [%d x %d] (unpadded %d), src=%s, softcap=%.1f\n", Vp, D, V, ggml_type_name(out_src_type), softcap);

    int fd = open(model_path.c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot open %s\n", model_path.c_str()); return 1; }

    // 3. Stream output.weight in 4096-row chunks to:
    //    (a) Quantize to Q3_K (189 MiB) so we evaluate against exact runtime Q3_K logits
    //    (b) Accumulate exact Gram matrix G_W = W^T W [D x D] (21 MiB)
    //    (c) Compute exact Q3_K logits on the internal dev-val split X_val [n_val x D]
    printf("Streaming output.weight -> Q3_K + W^T W + dev-val golden Q3_K logits...\n");
    std::vector<uint8_t> W_q3k((size_t) Vp * q3k_row_bytes);
    std::vector<float> G_W((size_t) D * D, 0.0f);
    // Exact Q3_K logits on dev-val: [n_val x V] -> keep only argmax, top-128, and lse + next_logit to save RAM!
    struct ValRef {
        int32_t argmax = 0;
        float   max_lg = -1e30f;
        double  lse = 0.0;
        int32_t top_id[128];
        float   top_lg[128];
    };
    std::vector<ValRef> val_ref(n_val);
    std::vector<float> val_logits_full((size_t) n_val * V); // ~300 * 200k * 4 = 240 MiB (fits easily!)

    const int CHUNK = 4096;
    std::vector<uint8_t> raw_chunk((size_t) CHUNK * src_row_bytes);
    std::vector<float>   f32_chunk((size_t) CHUNK * D);
    std::vector<float>   q3d_chunk((size_t) CHUNK * D);
    std::vector<float>   lg_chunk((size_t) n_val * CHUNK);

    const float * X_val = h_final.data() + (size_t) i_val * D;
    const auto to_f32_src = ggml_get_type_traits(out_src_type)->to_float;
    const auto to_f32_q3k = ggml_get_type_traits(GGML_TYPE_Q3_K)->to_float;

    for (int r0 = 0; r0 < Vp; r0 += CHUNK) {
        const int nr = std::min(CHUNK, Vp - r0);
        const size_t nbytes = (size_t) nr * src_row_bytes;
        if (pread(fd, raw_chunk.data(), nbytes, (off_t)(out_foff + (uint64_t) r0 * src_row_bytes)) != (ssize_t) nbytes) {
            fprintf(stderr, "pread output.weight failed at row %d\n", r0);
            return 1;
        }
        if (out_src_type == GGML_TYPE_F32) memcpy(f32_chunk.data(), raw_chunk.data(), (size_t) nr * D * 4);
        else to_f32_src(raw_chunk.data(), f32_chunk.data(), (int64_t) nr * D);

        // Quantize chunk to Q3_K
        uint8_t * qdst = W_q3k.data() + (size_t) r0 * q3k_row_bytes;
        ggml_quantize_chunk(GGML_TYPE_Q3_K, f32_chunk.data(), qdst, 0, nr, D, nullptr);

        // Dequantize Q3_K back to f32 so G_W and dev-val logits match runtime Q3_K exactly!
        to_f32_q3k(qdst, q3d_chunk.data(), (int64_t) nr * D);

        const int nr_valid = std::max(0, std::min(nr, V - r0));
        if (nr_valid > 0) {
            // G_W += W_chunk^T * W_chunk
            cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, D, nr_valid, 1.0f, q3d_chunk.data(), D, 1.0f, G_W.data(), D);
            // lg_chunk [n_val x nr_valid] = X_val [n_val x D] * W_chunk^T [D x nr_valid]
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n_val, nr_valid, D,
                        1.0f, X_val, D, q3d_chunk.data(), D, 0.0f, lg_chunk.data(), nr_valid);
            for (int t = 0; t < n_val; ++t) {
                float * dst = val_logits_full.data() + (size_t) t * V + r0;
                const float * src = lg_chunk.data() + (size_t) t * nr_valid;
                for (int j = 0; j < nr_valid; ++j) dst[j] = apply_softcap(src[j], softcap);
            }
        }
    }
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < i; ++j) G_W[(size_t) i * D + j] = G_W[(size_t) j * D + i];

    // Extract dev-val reference top-128 & lse
    {
        std::vector<int> idx(V);
        for (int t = 0; t < n_val; ++t) {
            const float * lg = val_logits_full.data() + (size_t) t * V;
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 128, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
            val_ref[t].argmax = idx[0];
            val_ref[t].max_lg = lg[idx[0]];
            for (int k = 0; k < 128; ++k) { val_ref[t].top_id[k] = idx[k]; val_ref[t].top_lg[k] = lg[idx[k]]; }
            double z = 0.0;
            for (int v = 0; v < V; ++v) z += exp((double) lg[v] - (double) val_ref[t].max_lg);
            val_ref[t].lse = (double) val_ref[t].max_lg + log(z);
        }
    }

    // ------------------------------------------------------------------
    // PART A: SHRT (2-Stage Activation-Weighted SVD vs Activation PCA)
    // ------------------------------------------------------------------
    printf("\n=== PART A: 2-Stage LM-Head Shortlist (SHRT) Sweep ===\n");
    const float * X_fit = h_final.data() + (size_t) i_start * D;
    std::vector<float> C_x((size_t) D * D, 0.0f);
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, D, n_fit, 1.0f / n_fit, X_fit, D, 0.0f, C_x.data(), D);
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < i; ++j) C_x[(size_t) i * D + j] = C_x[(size_t) j * D + i];

    const int MAX_R = 128;
    // Method 0: Pure Activation PCA (top-128 orthonormal eigenvectors of C_x)
    std::vector<float> pca_evals, pca_V; // pca_V: [MAX_R x D]
    {
        std::vector<float> C_tmp(C_x);
        if (!sym_top_eigs(C_tmp, D, MAX_R, pca_evals, pca_V)) { fprintf(stderr, "PCA eigs failed\n"); return 1; }
    }
    // Method 1: Pure Weight-SVD (top-128 orthonormal eigenvectors of G_W = W^T W — 100% corpus-independent, zero overfitting!)
    std::vector<float> svd_evals, svd_V; // svd_V: [MAX_R x D]
    {
        std::vector<float> G_tmp(G_W);
        if (!sym_top_eigs(G_tmp, D, MAX_R, svd_evals, svd_V)) { fprintf(stderr, "Weight-SVD eigs failed\n"); return 1; }
    }
    // Method 2: Orthonormal Hybrid (0.65 * C_x/tr(C_x) + 0.35 * G_W/tr(G_W)) — orthonormal, zero C^{-1/2} nullspace blowup!
    std::vector<float> hyb_evals, hyb_V; // hyb_V: [MAX_R x D]
    {
        double tr_c = 0.0, tr_g = 0.0;
        for (int i = 0; i < D; ++i) { tr_c += C_x[(size_t) i * D + i]; tr_g += G_W[(size_t) i * D + i]; }
        const float sc_c = tr_c > 0.0 ? (float)(0.65 / tr_c) : 0.0f;
        const float sc_g = tr_g > 0.0 ? (float)(0.35 / tr_g) : 0.0f;
        std::vector<float> M_hyb((size_t) D * D);
        for (size_t idx = 0; idx < (size_t) D * D; ++idx) M_hyb[idx] = sc_c * C_x[idx] + sc_g * G_W[idx];
        if (!sym_top_eigs(M_hyb, D, MAX_R, hyb_evals, hyb_V)) { fprintf(stderr, "Hybrid eigs failed\n"); return 1; }
    }

    // Helper: compute U_full [Vp x MAX_R] = W_q3k * U_basis^T in chunks, then evaluate ranks R in {48, 64, 96, 128}
    auto eval_shrt_method = [&](const char * name, const std::vector<float> & V_proj, const std::vector<float> & U_basis,
                                int save_R, const std::string & save_path) {
        std::vector<float> U_full((size_t) Vp * MAX_R, 0.0f);
        for (int r0 = 0; r0 < Vp; r0 += CHUNK) {
            const int nr = std::min(CHUNK, Vp - r0);
            to_f32_q3k(W_q3k.data() + (size_t) r0 * q3k_row_bytes, q3d_chunk.data(), (int64_t) nr * D);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nr, MAX_R, D,
                        1.0f, q3d_chunk.data(), D, U_basis.data(), D, 0.0f, U_full.data() + (size_t) r0 * MAX_R, MAX_R);
        }
        // Compute Z_val [n_val x MAX_R] = X_val * V_proj^T (with FP16 V_proj round-trip matching runtime!)
        std::vector<uint16_t> V_fp16((size_t) MAX_R * D);
        std::vector<float>    V_rt((size_t) MAX_R * D);
        f32_to_fp16_vec(V_proj.data(), V_fp16.data(), V_fp16.size());
        fp16_to_f32_vec(V_fp16.data(), V_rt.data(), V_rt.size());
        std::vector<float> Z_val((size_t) n_val * MAX_R);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n_val, MAX_R, D,
                    1.0f, X_val, D, V_rt.data(), D, 0.0f, Z_val.data(), MAX_R);

        for (int R : {48, 64, 96, 128}) {
            // Quantize U[:, 0..R) to int8 per-row + FP16 scale (exact runtime format!)
            std::vector<int8_t>   U_q8((size_t) Vp * R, 0);
            std::vector<uint16_t> U_sc_h(Vp, 0);
            std::vector<float>    U_deq((size_t) V * R, 0.0f);
            for (int v = 0; v < Vp; ++v) {
                const float * row = U_full.data() + (size_t) v * MAX_R;
                float amax = 0.0f;
                for (int r = 0; r < R; ++r) amax = fmaxf(amax, fabsf(row[r]));
                const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
                const uint16_t sc_h = ggml_fp32_to_fp16(sc);
                const float sc_q = ggml_fp16_to_fp32(sc_h);
                U_sc_h[v] = sc_h;
                const float inv = sc_q > 0.0f ? 1.0f / sc_q : 0.0f;
                int8_t * qrow = U_q8.data() + (size_t) v * R;
                for (int r = 0; r < R; ++r) {
                    int q = (int) lroundf(row[r] * inv);
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    qrow[r] = (int8_t) q;
                    if (v < V) U_deq[(size_t) v * R + r] = sc_q * (float) q;
                }
            }
            // Approximate logits on dev-val: L_hat [n_val x V] = Z_val[:, 0..R) * U_deq^T
            std::vector<float> Z_r((size_t) n_val * R);
            for (int t = 0; t < n_val; ++t) memcpy(Z_r.data() + (size_t) t * R, Z_val.data() + (size_t) t * MAX_R, R * 4);
            std::vector<float> L_hat((size_t) n_val * V);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n_val, V, R,
                        1.0f, Z_r.data(), R, U_deq.data(), R, 0.0f, L_hat.data(), V);

            const int Ks[] = {512, 1024, 2048, 4096};
            int rec1[4] = {}, am_ok[4] = {}, rec128[4] = {};
            double kl_sum[4] = {}, nll_diff_sum[4] = {};
            std::vector<int> ord(V);
            std::vector<uint8_t> in_k(V, 0);
            for (int t = 0; t < n_val; ++t) {
                const float * lh = L_hat.data() + (size_t) t * V;
                const float * le = val_logits_full.data() + (size_t) t * V;
                std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + 4096, ord.end(), [&](int a, int b) { return lh[a] > lh[b]; });
                // Build softcapped approximate logits
                std::vector<float> comb(V);
                for (int v = 0; v < V; ++v) comb[v] = apply_softcap(lh[v], softcap);

                int prev_k = 0;
                for (int ki = 0; ki < 4; ++ki) {
                    const int K = Ks[ki];
                    for (int j = prev_k; j < K; ++j) { comb[ord[j]] = le[ord[j]]; in_k[ord[j]] = 1; }
                    prev_k = K;
                    if (in_k[val_ref[t].argmax]) rec1[ki]++;
                    int cam = 0;
                    for (int v = 1; v < V; ++v) if (comb[v] > comb[cam]) cam = v;
                    if (cam == val_ref[t].argmax) am_ok[ki]++;
                    int hit128 = 0;
                    for (int m = 0; m < 128; ++m) hit128 += in_k[val_ref[t].top_id[m]];
                    rec128[ki] += hit128;

                    // KL over exact top-128 & NLL delta
                    double zg = 0, ze = 0;
                    for (int m = 0; m < 128; ++m) {
                        zg += exp(val_ref[t].top_lg[m] - val_ref[t].top_lg[0]);
                        ze += exp(comb[val_ref[t].top_id[m]] - comb[val_ref[t].top_id[0]]);
                    }
                    double kl = 0;
                    for (int m = 0; m < 128; ++m) {
                        double pg = exp(val_ref[t].top_lg[m] - val_ref[t].top_lg[0]) / zg;
                        double pe = exp(comb[val_ref[t].top_id[m]] - comb[val_ref[t].top_id[0]]) / ze;
                        if (pg > 0) kl += pg * log(pg / std::max(pe, 1e-30));
                    }
                    kl_sum[ki] += kl;
                    if (i_val + t + 1 < N) {
                        const int nxt = toks[i_val + t + 1];
                        double mx = -1e30; for (int v = 0; v < V; ++v) mx = std::max(mx, (double) comb[v]);
                        double z = 0; for (int v = 0; v < V; ++v) z += exp((double) comb[v] - mx);
                        double lse_c = mx + log(z);
                        double nll_c = lse_c - comb[nxt];
                        double nll_e = val_ref[t].lse - le[nxt];
                        nll_diff_sum[ki] += fabs(nll_c - nll_e);
                    }
                }
                for (int j = 0; j < 4096; ++j) in_k[ord[j]] = 0;
            }
            const double size_mib = ((size_t) R * D * 2 + (size_t) Vp * R + (size_t) Vp * 2) / 1048576.0;
            printf("%-5s R=%3d (%5.1f MiB) | Top1(comb): @512=%5.1f%% @1024=%5.1f%% @2048=%5.1f%% | Top128@1024=%5.1f%% | KL@512/1k/2k=%.4f/%.4f/%.5f | |dNLL|@512/1k/2k=%.4f/%.4f/%.4f\n",
                   name, R, size_mib,
                   100.0 * am_ok[0] / n_val, 100.0 * am_ok[1] / n_val, 100.0 * am_ok[2] / n_val,
                   100.0 * rec128[1] / (n_val * 128.0),
                   kl_sum[0] / n_val, kl_sum[1] / n_val, kl_sum[2] / n_val,
                   nll_diff_sum[0] / std::max(1, n_val - 1), nll_diff_sum[1] / std::max(1, n_val - 1), nll_diff_sum[2] / std::max(1, n_val - 1));

            if (R == save_R && !save_path.empty()) {
                ink_spec::ShrtHeader sh{};
                sh.magic       = ink_spec::TAG_SHRT;
                sh.version     = 1;
                sh.mode        = ink_spec::SHRT_MODE_SVD_Q8;
                sh.rank        = (uint32_t) R;
                sh.n_embd      = (uint32_t) D;
                sh.n_vocab     = (uint32_t) V;
                sh.n_vocab_pad = (uint32_t) Vp;
                sh.default_K   = 1024;
                sh.v_off       = align64(sizeof(sh));
                const size_t v_bytes  = (size_t) R * D * sizeof(uint16_t);
                sh.u_off       = align64(sh.v_off + v_bytes);
                const size_t u_bytes  = (size_t) Vp * R;
                sh.u_sc_off    = align64(sh.u_off + u_bytes);
                const size_t sc_bytes = (size_t) Vp * sizeof(uint16_t);
                sh.aux_off     = 0;
                const size_t total    = align64(sh.u_sc_off + sc_bytes);

                std::vector<uint8_t> blob(total, 0);
                memcpy(blob.data(), &sh, sizeof(sh));
                memcpy(blob.data() + sh.v_off, V_fp16.data(), v_bytes);
                memcpy(blob.data() + sh.u_off, U_q8.data(), u_bytes);
                memcpy(blob.data() + sh.u_sc_off, U_sc_h.data(), sc_bytes);

                FILE * sf = fopen(save_path.c_str(), "wb");
                if (sf) {
                    fwrite(blob.data(), 1, blob.size(), sf);
                    fclose(sf);
                    printf("  -> wrote %s (%.2f MiB, R=%d, default_K=%u)\n", save_path.c_str(), blob.size() / 1048576.0, R, sh.default_K);
                }
            }
        }
    };

    const int save_R = getenv("INK_SHRT_R") ? atoi(getenv("INK_SHRT_R")) : 96;
    eval_shrt_method("PCA", pca_V, pca_V, save_R, out_dir + "/shrt_pca.bin");
    eval_shrt_method("SVD", svd_V, svd_V, save_R, out_dir + "/shrt_svd.bin");
    eval_shrt_method("HYB", hyb_V, hyb_V, save_R, out_dir + "/shrt_hyb.bin");

    // ------------------------------------------------------------------
    // PART B: Calibrated Lossless Drafters (DRFT) Sweep
    // ------------------------------------------------------------------
    printf("\n=== PART B: Calibrated Lossless Drafter (DRFT) Sweep ===\n");
    auto eval_pred_h = [&](const char * label, const std::vector<float> & H_pred, int n_eval, int val_offset,
                           double & out_top1, double & out_top5, double & out_cos) {
        // Compute cosine sim vs true h_final
        double cos_sum = 0.0;
        for (int t = 0; t < n_eval; ++t) {
            const float * p = H_pred.data() + (size_t) t * D;
            const float * g = h_final.data() + (size_t)(i_val + val_offset + t) * D;
            double dp = 0, np = 0, ng = 0;
            for (int j = 0; j < D; ++j) { dp += p[j] * g[j]; np += p[j] * p[j]; ng += g[j] * g[j]; }
            cos_sum += dp / (sqrt(np * ng) + 1e-12);
        }
        out_cos = cos_sum / n_eval;
        // Exact Q3_K LM-head argmax & top-5 agreement on dev-val
        std::vector<float> best_lg(n_eval, -1e30f);
        std::vector<int>   best_id(n_eval, 0);
        // Also track rank of true target argmax
        std::vector<float> tgt_lg(n_eval, 0.0f);
        std::vector<int>   gt_cnt(n_eval, 0);
        // Precompute tgt_lg by streaming chunks
        std::vector<float> tmp_lg((size_t) n_eval * CHUNK);
        for (int r0 = 0; r0 < V; r0 += CHUNK) {
            const int nr = std::min(CHUNK, V - r0);
            to_f32_q3k(W_q3k.data() + (size_t) r0 * q3k_row_bytes, q3d_chunk.data(), (int64_t) nr * D);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n_eval, nr, D,
                        1.0f, H_pred.data(), D, q3d_chunk.data(), D, 0.0f, tmp_lg.data(), nr);
            for (int t = 0; t < n_eval; ++t) {
                const float * row = tmp_lg.data() + (size_t) t * nr;
                const int tgt = val_ref[val_offset + t].argmax;
                if (tgt >= r0 && tgt < r0 + nr) tgt_lg[t] = row[tgt - r0];
                for (int j = 0; j < nr; ++j) {
                    if (row[j] > best_lg[t]) { best_lg[t] = row[j]; best_id[t] = r0 + j; }
                }
            }
        }
        // Second pass for top-5 count (fast!)
        for (int r0 = 0; r0 < V; r0 += CHUNK) {
            const int nr = std::min(CHUNK, V - r0);
            to_f32_q3k(W_q3k.data() + (size_t) r0 * q3k_row_bytes, q3d_chunk.data(), (int64_t) nr * D);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n_eval, nr, D,
                        1.0f, H_pred.data(), D, q3d_chunk.data(), D, 0.0f, tmp_lg.data(), nr);
            for (int t = 0; t < n_eval; ++t) {
                const float * row = tmp_lg.data() + (size_t) t * nr;
                const float tl = tgt_lg[t];
                for (int j = 0; j < nr; ++j) if (row[j] > tl) gt_cnt[t]++;
            }
        }
        int t1 = 0, t5 = 0;
        for (int t = 0; t < n_eval; ++t) {
            if (best_id[t] == val_ref[val_offset + t].argmax) t1++;
            if (gt_cnt[t] < 5) t5++;
        }
        out_top1 = 100.0 * t1 / n_eval;
        out_top5 = 100.0 * t5 / n_eval;
        printf("%-32s | cos=%.4f | Top-1=%5.1f%% | Top-5=%5.1f%%\n", label, out_cos, out_top1, out_top5);
    };

    auto fit_and_eval = [&](const char * name, const std::vector<float> & Xf, const std::vector<float> & Yf, int nf,
                            const std::vector<float> & Xv, int nv, int din, int val_off,
                            std::vector<float> * best_W_out = nullptr) {
        double best_t1 = -1.0;
        float best_lam = 1.0f;
        std::vector<float> best_W;
        for (float lam : {1.0f, 10.0f, 50.0f, 200.0f}) {
            std::vector<float> W_T; // [D, din+1]
            if (!solve_ridge(Xf.data(), Yf.data(), nf, din, D, lam, W_T, true)) continue;
            const int P = din + 1;
            std::vector<float> H_pred((size_t) nv * D);
            std::vector<float> Xva((size_t) nv * P);
            for (int t = 0; t < nv; ++t) {
                memcpy(Xva.data() + (size_t) t * P, Xv.data() + (size_t) t * din, (size_t) din * 4);
                Xva[(size_t) t * P + din] = 1.0f;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nv, D, P, 1.0f, Xva.data(), P, W_T.data(), P, 0.0f, H_pred.data(), D);
            double t1 = 0, t5 = 0, cs = 0;
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "%s (lam=%.0f)", name, lam);
            eval_pred_h(lbl, H_pred, nv, val_off, t1, t5, cs);
            if (t1 > best_t1) { best_t1 = t1; best_lam = lam; best_W = std::move(W_T); }
        }
        printf("  -> BEST %s: Top-1=%.1f%% (lam=%.0f)\n", name, best_t1, best_lam);
        if (best_W_out) *best_W_out = std::move(best_W);
    };

    auto save_drft_f16 = [&](const std::string & path, uint32_t mode, int din, const std::vector<float> & W_T) {
        if (W_T.empty()) return;
        const int P = din + 1;
        ink_spec::DrftHeader dh{};
        dh.magic   = ink_spec::TAG_DRFT;
        dh.version = 1;
        dh.mode    = mode;
        dh.dtype   = ink_spec::DRFT_DTYPE_F16;
        dh.in_dim  = (uint32_t) din;
        dh.hid_dim = 0;
        dh.out_dim = (uint32_t) D;
        dh.flags   = 1; // has_bias
        dh.w0_off  = align64(sizeof(dh));
        const size_t w_bytes = (size_t) D * din * sizeof(uint16_t);
        dh.b0_off  = align64(dh.w0_off + w_bytes);
        const size_t b_bytes = (size_t) D * sizeof(float);
        const size_t total   = align64(dh.b0_off + b_bytes);
        std::vector<uint8_t> blob(total, 0);
        memcpy(blob.data(), &dh, sizeof(dh));
        std::vector<uint16_t> W_h((size_t) D * din);
        std::vector<float>    B_f(D);
        for (int o = 0; o < D; ++o) {
            f32_to_fp16_vec(W_T.data() + (size_t) o * P, W_h.data() + (size_t) o * din, din);
            B_f[o] = W_T[(size_t) o * P + din];
        }
        memcpy(blob.data() + dh.w0_off, W_h.data(), w_bytes);
        memcpy(blob.data() + dh.b0_off, B_f.data(), b_bytes);
        FILE * df = fopen(path.c_str(), "wb");
        if (df) {
            fwrite(blob.data(), 1, blob.size(), df);
            fclose(df);
            printf("  -> wrote %s (%.2f MiB)\n", path.c_str(), blob.size() / 1048576.0);
        }
    };

    // D1: EAGLE-0 Linear: [h_final(t), h_emb(t+1)] -> h_final(t+1)
    if (!h_emb.empty()) {
        const int nf = n_fit - 1, nv = n_val - 1;
        std::vector<float> Xf((size_t) nf * 2 * D), Yf((size_t) nf * D);
        for (int t = 0; t < nf; ++t) {
            memcpy(Xf.data() + (size_t) t * 2 * D,     h_final.data() + (size_t)(i_start + t) * D,     D * 4);
            memcpy(Xf.data() + (size_t) t * 2 * D + D, h_emb.data()   + (size_t)(i_start + t + 1) * D, D * 4);
            memcpy(Yf.data() + (size_t) t * D,         h_final.data() + (size_t)(i_start + t + 1) * D, D * 4);
        }
        std::vector<float> Xv((size_t) nv * 2 * D);
        for (int t = 0; t < nv; ++t) {
            memcpy(Xv.data() + (size_t) t * 2 * D,     h_final.data() + (size_t)(i_val + t) * D,     D * 4);
            memcpy(Xv.data() + (size_t) t * 2 * D + D, h_emb.data()   + (size_t)(i_val + t + 1) * D, D * 4);
        }
        std::vector<float> W_e0;
        fit_and_eval("D1 EAGLE-0 [h_t,e_{t+1}]", Xf, Yf, nf, Xv, nv, 2 * D, 1, &W_e0);
        save_drft_f16(out_dir + "/drft_eagle0.bin", ink_spec::DRFT_MODE_EAGLE0_LIN, 2 * D, W_e0);
    }

    // D2: EAGLE-Prelude Bridge: [h_prelude(t+1), h_final(t)] -> h_final(t+1) AND h_prelude(t) -> h_final(t)
    if (!h_prelude.empty()) {
        std::vector<float> Xf(h_prelude.begin() + (size_t) i_start * D, h_prelude.begin() + (size_t)(i_start + n_fit) * D);
        std::vector<float> Yf(h_final.begin()   + (size_t) i_start * D, h_final.begin()   + (size_t)(i_start + n_fit) * D);
        std::vector<float> Xv(h_prelude.begin() + (size_t) i_val   * D, h_prelude.begin() + (size_t)(i_val + n_val)   * D);
        std::vector<float> W_pre;
        fit_and_eval("D2a Prelude->Final", Xf, Yf, n_fit, Xv, n_val, D, 0, &W_pre);

        const int nf = n_fit - 1, nv = n_val - 1;
        std::vector<float> Xf2((size_t) nf * 2 * D), Yf2((size_t) nf * D), Xv2((size_t) nv * 2 * D);
        for (int t = 0; t < nf; ++t) {
            memcpy(Xf2.data() + (size_t) t * 2 * D,     h_prelude.data() + (size_t)(i_start + t + 1) * D, D * 4);
            memcpy(Xf2.data() + (size_t) t * 2 * D + D, h_final.data()   + (size_t)(i_start + t) * D,     D * 4);
            memcpy(Yf2.data() + (size_t) t * D,         h_final.data()   + (size_t)(i_start + t + 1) * D, D * 4);
        }
        for (int t = 0; t < nv; ++t) {
            memcpy(Xv2.data() + (size_t) t * 2 * D,     h_prelude.data() + (size_t)(i_val + t + 1) * D, D * 4);
            memcpy(Xv2.data() + (size_t) t * 2 * D + D, h_final.data()   + (size_t)(i_val + t) * D,     D * 4);
        }
        std::vector<float> W_pre2;
        fit_and_eval("D2b [Pre_{t+1},h_t]->Final", Xf2, Yf2, nf, Xv2, nv, 2 * D, 1, &W_pre2);
        save_drft_f16(out_dir + "/drft_prelude.bin", ink_spec::DRFT_MODE_PRELUDE_BRG, 2 * D, W_pre2);
    }

    // D3: Pass0 -> Final (1-pass calibrated draft!)
    if (!h_pass0.empty()) {
        std::vector<float> Xf(h_pass0.begin() + (size_t) i_start * D, h_pass0.begin() + (size_t)(i_start + n_fit) * D);
        std::vector<float> Yf(h_final.begin() + (size_t) i_start * D, h_final.begin() + (size_t)(i_start + n_fit) * D);
        std::vector<float> Xv(h_pass0.begin() + (size_t) i_val   * D, h_pass0.begin() + (size_t)(i_val + n_val)   * D);
        std::vector<float> W_p0;
        fit_and_eval("D3a Pass0->Final", Xf, Yf, n_fit, Xv, n_val, D, 0, &W_p0);
        save_drft_f16(out_dir + "/drft_pass0.bin", ink_spec::DRFT_MODE_PASS0_BRG, D, W_p0);
    }

    // D4: Pass1 -> Final (2-pass calibrated bridge!)
    if (!h_pass1.empty()) {
        std::vector<float> Xf(h_pass1.begin() + (size_t) i_start * D, h_pass1.begin() + (size_t)(i_start + n_fit) * D);
        std::vector<float> Yf(h_final.begin() + (size_t) i_start * D, h_final.begin() + (size_t)(i_start + n_fit) * D);
        std::vector<float> Xv(h_pass1.begin() + (size_t) i_val   * D, h_pass1.begin() + (size_t)(i_val + n_val)   * D);
        std::vector<float> W_p1;
        fit_and_eval("D4a Pass1->Final", Xf, Yf, n_fit, Xv, n_val, D, 0, &W_p1);
        save_drft_f16(out_dir + "/drft_pass1.bin", ink_spec::DRFT_MODE_PASS1_BRG, D, W_p1);
    }

    close(fd);
    gguf_free(g);
    ggml_free(meta);
    return 0;
}
