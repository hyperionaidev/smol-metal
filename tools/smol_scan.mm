// smol-scan: Deep Apple Silicon GGUF weight & structure scanner for Qwen4-35B-A3B (and general MoE models).
// Scans all tensors, all 10,240 MoE experts (norms, sparsity, neuron energy, router cosine similarity),
// 248K-row LM head (norms + randomized SVD spectrum via Apple AMX), Engram/PLE table, and dense layers.
#import <Foundation/Foundation.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>

#include "core/gguf_utils.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

static double wall_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool dequant_tensor_f32(const smol::GGUFFile & gf, const smol::TensorInfo & ti, std::vector<float> & out) {
    const int64_t ne0 = ti.ne[0];
    const int64_t nrows = ti.ne[1] * ti.ne[2] * ti.ne[3];
    out.resize((size_t) ne0 * (size_t) nrows);
    std::vector<uint8_t> raw(ti.nbytes);
    if (pread(gf.fd_nocache, raw.data(), ti.nbytes, (off_t) ti.file_off) != (ssize_t) ti.nbytes) {
        if (pread(gf.fd_cached, raw.data(), ti.nbytes, (off_t) ti.file_off) != (ssize_t) ti.nbytes) return false;
    }
    const auto to_f = ggml_get_type_traits(ti.type)->to_float;
    if (ti.type == GGML_TYPE_F32) {
        memcpy(out.data(), raw.data(), ti.nbytes);
    } else if (to_f) {
        for (int64_t r = 0; r < nrows; ++r) {
            to_f(raw.data() + (size_t) r * ti.row_bytes, out.data() + (size_t) r * ne0, ne0);
        }
    } else {
        std::fill(out.begin(), out.end(), 0.0f);
    }
    return true;
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p * (double)(v.size() - 1);
    size_t lo = (size_t) idx;
    size_t hi = std::min(lo + 1, v.size() - 1);
    double f = idx - (double) lo;
    return v[lo] * (1.0 - f) + v[hi] * f;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: smol-scan MODEL.gguf [--out scan_report.json] [--ple-samples N] [--svd-rank R]\n");
        return 1;
    }
    std::string model_path = argv[1];
    std::string out_json;
    int ple_samples = 32768;
    int svd_rank = 192;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--ple-samples" && i + 1 < argc) ple_samples = atoi(argv[++i]);
        else if (a == "--svd-rank" && i + 1 < argc) svd_rank = atoi(argv[++i]);
    }

    const double t_all0 = wall_s();
    smol::GGUFFile gf;
    std::string err;
    if (!gf.open(model_path, err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const std::string arch = gf.get_str("general.architecture", "qwen4exp");
    const std::string name = gf.get_str("general.name", "unknown");
    auto k = [&](const std::string & s) { return arch + "." + s; };
    const int n_embd   = (int) gf.get_u32(k("embedding_length"), 2048);
    const int n_blocks = (int) gf.get_u32(k("block_count"), 40);
    const int nextn    = (int) gf.get_u32(k("nextn_predict_layers"), 0);
    const int n_layer  = (n_blocks - nextn > 0) ? (n_blocks - nextn) : n_blocks;
    const int n_expert = (int) gf.get_u32(k("expert_count"), 256);
    const int topk     = (int) gf.get_u32(k("expert_used_count"), 8);
    const int n_ff_exp = (int) gf.get_u32(k("expert_feed_forward_length"), 512);

    printf("================================================================\n");
    printf("smol-scan: %s (arch=%s)\n", name.c_str(), arch.c_str());
    printf("  n_layer=%d (blocks=%d nextn=%d) n_embd=%d n_expert=%d topk=%d n_ff_exp=%d\n",
           n_layer, n_blocks, nextn, n_embd, n_expert, topk, n_ff_exp);
    printf("================================================================\n");

    // 1. Complete tensor inventory by category & dtype
    struct CatStat { size_t bytes = 0; int count = 0; std::map<std::string, size_t> by_type; };
    std::map<std::string, CatStat> cats;
    size_t total_bytes = 0;
    std::vector<std::string> uncategorized;

    auto classify = [](const std::string & tn) -> std::string {
        if (tn.find("_exps.weight") != std::string::npos) return "moe_routed_exps";
        if (tn.find("per_layer_token_embd") != std::string::npos) return "engram_ple_table";
        if (tn == "token_embd.weight") return "token_embd";
        if (tn == "output.weight") return "lm_head";
        if (tn.find("ffn_gate_inp.weight") != std::string::npos) return "moe_router";
        if (tn.find("_shexp.") != std::string::npos) return "moe_shared_exp";
        if (tn.find("hc_") != std::string::npos || tn.find("output_hc_") != std::string::npos) return "hyper_connections";
        if (tn.find("ple_") != std::string::npos) return "ple_dense";
        if (tn.find("ssm_") != std::string::npos || tn.find("attn_qkv") != std::string::npos || tn.find("attn_gate") != std::string::npos) return "gdn_dense";
        if (tn.find("indexer") != std::string::npos || tn.find("qsa") != std::string::npos) return "qsa_indexer";
        if (tn.find("attn_") != std::string::npos) return "qsa_attn_dense";
        return "other";
    };

    for (const auto & [tn, ti] : gf.tensors) {
        total_bytes += ti.nbytes;
        std::string c = classify(tn);
        cats[c].bytes += ti.nbytes;
        cats[c].count++;
        cats[c].by_type[ggml_type_name(ti.type)] += ti.nbytes;
        if (c == "other" || c == "qsa_indexer") uncategorized.push_back(tn + " (" + ggml_type_name(ti.type) + ", " + std::to_string(ti.nbytes / 1024) + " KiB)");
    }

    printf("\n[1] TENSOR INVENTORY (total %.2f GiB across %zu tensors)\n", total_bytes / (1024.0*1024.0*1024.0), gf.tensors.size());
    for (const auto & [c, st] : cats) {
        printf("  %-20s : %8.2f MiB (%3d tensors)  [", c.c_str(), st.bytes / 1048576.0, st.count);
        bool first = true;
        for (const auto & [dt, b] : st.by_type) {
            if (!first) printf(", ");
            printf("%s:%.1fM", dt.c_str(), b / 1048576.0);
            first = false;
        }
        printf("]\n");
    }
    if (!uncategorized.empty()) {
        printf("  Extra/Indexer tensors (%zu):\n", uncategorized.size());
        for (size_t i = 0; i < std::min<size_t>(20, uncategorized.size()); ++i) {
            printf("    - %s\n", uncategorized[i].c_str());
        }
    }

    // Compute exact per-token DRAM bytes at T=1, T=4 (raw vs smol-metal Q4_K+Q3_K requant)
    const double raw_dense = (cats["gdn_dense"].bytes + cats["qsa_attn_dense"].bytes +
                              cats["hyper_connections"].bytes + cats["moe_router"].bytes +
                              cats["moe_shared_exp"].bytes + cats["ple_dense"].bytes) / 1048576.0;
    const double raw_lm = cats["lm_head"].bytes / 1048576.0;
    const double active_exp_t1 = (cats["moe_routed_exps"].bytes * ((double) topk / n_expert)) / 1048576.0;
    const double union_frac_t4 = 1.0 - std::pow(1.0 - (double) topk / n_expert, 4.0);
    const double active_exp_t4 = (cats["moe_routed_exps"].bytes * union_frac_t4) / 1048576.0;
    const double gdn_state_rw  = 30.0 * 32.0 * 128.0 * 128.0 * 4.0 * 2.0 / 1048576.0; // R+W in FP32
    printf("\n  Decode DRAM Traffic Estimate (raw GGUF weights, short ctx):\n");
    printf("    Dense resident: %.1f MiB | LM head: %.1f MiB | Active experts T=1: %.1f MiB | GDN state R+W: %.1f MiB\n",
           raw_dense, raw_lm, active_exp_t1, gdn_state_rw);
    printf("    Total T=1 (raw): %.1f MiB  |  Total T=4 (raw): %.1f MiB (%.2fx of T=1 for 4x tokens!)\n",
           raw_dense + raw_lm + active_exp_t1 + gdn_state_rw,
           raw_dense + raw_lm + active_exp_t4 + gdn_state_rw,
           (raw_dense + raw_lm + active_exp_t4 + gdn_state_rw) / (raw_dense + raw_lm + active_exp_t1 + gdn_state_rw));

    // Print sample Layer 0 & Layer 3 & Layer 2 tensor shapes & types
    printf("\n  Sample Tensor Details (L0 GDN, L2 PLE, L3 QSA):\n");
    for (int il : {0, 2, 3}) {
        std::string pref = "blk." + std::to_string(il) + ".";
        for (const auto & [tn, ti] : gf.tensors) {
            if (tn.rfind(pref, 0) == 0 && (il == 0 || (il == 2 && tn.find("ple_") != std::string::npos) || (il == 3 && tn.find("attn_") != std::string::npos))) {
                printf("    %-38s %-8s [%lld, %lld, %lld] %7.2f MiB\n",
                       tn.c_str(), ggml_type_name(ti.type),
                       (long long)ti.ne[0], (long long)ti.ne[1], (long long)ti.ne[2], ti.nbytes / 1048576.0);
            }
        }
    }

    // 2. Scan all 10,240 MoE Experts + Routers (multithreaded on 4 P-cores!)
    printf("\n[2] SCANNING ALL %d x %d = %d MoE EXPERTS & ROUTERS...\n", n_layer, n_expert, n_layer * n_expert);
    const double t_exp0 = wall_s();
    struct ExpSummary {
        int layer = 0;
        double min_norm = 0, p5_norm = 0, med_norm = 0, p95_norm = 0, max_norm = 0;
        int n_weak_half = 0;   // experts with norm < 0.5 * median
        int n_weak_75   = 0;   // experts with norm < 0.75 * median
        double mean_zero_frac = 0;
        double neuron_top256_energy = 0; // fraction of SwiGLU neuron importance in top 50% neurons
        double neuron_top384_energy = 0; // top 75% neurons
        double neuron_top448_energy = 0; // top 87.5% neurons
        double router_max_cos = 0;
        int    router_pairs_gt07 = 0;
        int    router_pairs_gt085 = 0;
        double router_norm_min = 0, router_norm_med = 0, router_norm_max = 0;
        std::vector<double> exp_norms;
    };
    std::vector<ExpSummary> esums(n_layer);
    std::atomic<int> next_l{0};

    auto scan_layer_worker = [&]() {
        while (true) {
            int il = next_l.fetch_add(1);
            if (il >= n_layer) break;
            auto & es = esums[il];
            es.layer = il;
            const std::string p = "blk." + std::to_string(il) + ".";

            // Router analysis
            if (const auto * tr = gf.find(p + "ffn_gate_inp.weight")) {
                std::vector<float> R;
                if (dequant_tensor_f32(gf, *tr, R)) {
                    const int ne0 = (int) tr->ne[0]; // 2048
                    const int ne1 = (int) tr->ne[1]; // 256
                    std::vector<double> rn(ne1);
                    for (int e = 0; e < ne1; ++e) {
                        double s = 0;
                        const float * rp = R.data() + (size_t) e * ne0;
                        for (int j = 0; j < ne0; ++j) s += (double) rp[j] * rp[j];
                        rn[e] = std::sqrt(s);
                    }
                    es.router_norm_min = pct(rn, 0.0);
                    es.router_norm_med = pct(rn, 0.5);
                    es.router_norm_max = pct(rn, 1.0);
                    // Normalize rows and compute Gram matrix R_norm @ R_norm^T via AMX!
                    std::vector<float> Rn = R;
                    for (int e = 0; e < ne1; ++e) {
                        float inv = rn[e] > 1e-12 ? (float)(1.0 / rn[e]) : 0.0f;
                        float * rp = Rn.data() + (size_t) e * ne0;
                        for (int j = 0; j < ne0; ++j) rp[j] *= inv;
                    }
                    std::vector<float> G((size_t) ne1 * ne1, 0.0f);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ne1, ne1, ne0,
                                1.0f, Rn.data(), ne0, Rn.data(), ne0, 0.0f, G.data(), ne1);
                    double mx_c = -1.0;
                    int p07 = 0, p085 = 0;
                    for (int i = 0; i < ne1; ++i) {
                        for (int j = i + 1; j < ne1; ++j) {
                            double c = G[(size_t) i * ne1 + j];
                            if (c > mx_c) mx_c = c;
                            if (c > 0.70) p07++;
                            if (c > 0.85) p085++;
                        }
                    }
                    es.router_max_cos = mx_c;
                    es.router_pairs_gt07 = p07;
                    es.router_pairs_gt085 = p085;
                }
            }

            // Routed MoE expert weight scan
            const auto * t_g  = gf.find(p + "ffn_gate_exps.weight");
            const auto * t_u  = gf.find(p + "ffn_up_exps.weight");
            const auto * t_dn = gf.find(p + "ffn_down_exps.weight");
            if (!t_g || !t_u || !t_dn) continue;

            const size_t g_eb = t_g->nbytes / (size_t) n_expert;
            const size_t u_eb = t_u->nbytes / (size_t) n_expert;
            const size_t d_eb = t_dn->nbytes / (size_t) n_expert;
            const size_t g_rb = t_g->row_bytes;
            const size_t u_rb = t_u->row_bytes;
            const size_t d_rb = t_dn->row_bytes;
            const auto g_tof = ggml_get_type_traits(t_g->type)->to_float;
            const auto u_tof = ggml_get_type_traits(t_u->type)->to_float;
            const auto d_tof = ggml_get_type_traits(t_dn->type)->to_float;

            std::vector<uint8_t> g_raw(g_eb), u_raw(u_eb), d_raw(d_eb);
            std::vector<float> row_e(n_embd), row_f(n_ff_exp);
            std::vector<double> g_rn(n_ff_exp), u_rn(n_ff_exp), d_cn(n_ff_exp);
            es.exp_norms.resize(n_expert);

            double tot_zf = 0.0;
            double acc_t256 = 0.0, acc_t384 = 0.0, acc_t448 = 0.0;
            int n_neuron_sampled = 0;

            for (int e = 0; e < n_expert; ++e) {
                pread(gf.fd_nocache, g_raw.data(), g_eb, (off_t)(t_g->file_off + (uint64_t)e * g_eb));
                pread(gf.fd_nocache, u_raw.data(), u_eb, (off_t)(t_u->file_off + (uint64_t)e * u_eb));
                pread(gf.fd_nocache, d_raw.data(), d_eb, (off_t)(t_dn->file_off + (uint64_t)e * d_eb));

                double f2 = 0.0;
                uint64_t zeros = 0, elems = 0;
                for (int r = 0; r < n_ff_exp; ++r) {
                    g_tof(g_raw.data() + (size_t)r * g_rb, row_e.data(), n_embd);
                    double s = 0.0;
                    for (int j = 0; j < n_embd; ++j) { float v = row_e[j]; s += (double)v*v; if (fabsf(v) < 1e-4f) zeros++; }
                    g_rn[r] = std::sqrt(s); f2 += s; elems += n_embd;

                    u_tof(u_raw.data() + (size_t)r * u_rb, row_e.data(), n_embd);
                    s = 0.0;
                    for (int j = 0; j < n_embd; ++j) { float v = row_e[j]; s += (double)v*v; if (fabsf(v) < 1e-4f) zeros++; }
                    u_rn[r] = std::sqrt(s); f2 += s; elems += n_embd;
                }
                std::fill(d_cn.begin(), d_cn.end(), 0.0);
                for (int r = 0; r < n_embd; ++r) {
                    d_tof(d_raw.data() + (size_t)r * d_rb, row_f.data(), n_ff_exp);
                    for (int c = 0; c < n_ff_exp; ++c) {
                        float v = row_f[c];
                        double v2 = (double)v * v;
                        d_cn[c] += v2; f2 += v2;
                        if (fabsf(v) < 1e-4f) zeros++;
                    }
                    elems += n_ff_exp;
                }
                es.exp_norms[e] = std::sqrt(f2);
                tot_zf += (double) zeros / (double) elems;

                // SwiGLU neuron importance I[c] = ||g[c]|| * ||u[c]|| * ||d[:,c]||
                if ((e & 3) == 0) { // sample 64 experts/layer for neuron energy curve (fast & accurate)
                    std::vector<double> imp(n_ff_exp);
                    double tot_imp = 0.0;
                    for (int c = 0; c < n_ff_exp; ++c) {
                        imp[c] = g_rn[c] * u_rn[c] * std::sqrt(d_cn[c]);
                        tot_imp += imp[c];
                    }
                    std::sort(imp.begin(), imp.end(), std::greater<double>());
                    double csum = 0.0;
                    for (int c = 0; c < n_ff_exp; ++c) {
                        csum += imp[c];
                        if (c == 255) acc_t256 += csum / (tot_imp + 1e-30);
                        if (c == 383) acc_t384 += csum / (tot_imp + 1e-30);
                        if (c == 447) acc_t448 += csum / (tot_imp + 1e-30);
                    }
                    n_neuron_sampled++;
                }
            }
            es.min_norm = pct(es.exp_norms, 0.0);
            es.p5_norm  = pct(es.exp_norms, 0.05);
            es.med_norm = pct(es.exp_norms, 0.50);
            es.p95_norm = pct(es.exp_norms, 0.95);
            es.max_norm = pct(es.exp_norms, 1.0);
            for (double v : es.exp_norms) {
                if (v < 0.50 * es.med_norm) es.n_weak_half++;
                if (v < 0.75 * es.med_norm) es.n_weak_75++;
            }
            es.mean_zero_frac = tot_zf / n_expert;
            if (n_neuron_sampled > 0) {
                es.neuron_top256_energy = acc_t256 / n_neuron_sampled;
                es.neuron_top384_energy = acc_t384 / n_neuron_sampled;
                es.neuron_top448_energy = acc_t448 / n_neuron_sampled;
            }
        }
    };
    {
        std::vector<std::thread> ths;
        for (int t = 0; t < 4; ++t) ths.emplace_back(scan_layer_worker);
        for (auto & th : ths) th.join();
    }
    printf("  Scanned all %d experts in %.2f s\n", n_layer * n_expert, wall_s() - t_exp0);
    printf("  Layer | ExpNorm min / p5 / med / p95 / max | <0.5m <0.75m | Zero%% | NeurE 50%%/75%%/87.5%% | RtrMaxCos (>0.7/>0.85)\n");
    int tot_weak50 = 0, tot_weak75 = 0, tot_rtr07 = 0, tot_rtr085 = 0;
    double avg_n256 = 0, avg_n384 = 0, avg_n448 = 0, avg_zf = 0;
    for (int il = 0; il < n_layer; ++il) {
        const auto & e = esums[il];
        tot_weak50 += e.n_weak_half; tot_weak75 += e.n_weak_75;
        tot_rtr07 += e.router_pairs_gt07; tot_rtr085 += e.router_pairs_gt085;
        avg_n256 += e.neuron_top256_energy; avg_n384 += e.neuron_top384_energy; avg_n448 += e.neuron_top448_energy;
        avg_zf += e.mean_zero_frac;
        if (il < 6 || il >= n_layer - 4 || il % 5 == 0 || e.n_weak_half > 0 || e.router_pairs_gt085 > 0) {
            printf("   L%02d  | %5.1f / %5.1f / %5.1f / %5.1f / %5.1f | %4d  %5d  | %4.1f%% | %5.1f%%/%5.1f%%/%5.1f%% |  %.3f (%3d/%2d)\n",
                   il, e.min_norm, e.p5_norm, e.med_norm, e.p95_norm, e.max_norm,
                   e.n_weak_half, e.n_weak_75, e.mean_zero_frac * 100.0,
                   e.neuron_top256_energy * 100.0, e.neuron_top384_energy * 100.0, e.neuron_top448_energy * 100.0,
                   e.router_max_cos, e.router_pairs_gt07, e.router_pairs_gt085);
        }
    }
    printf("  TOTAL across 40 layers: weak(<0.5*med)=%d, weak(<0.75*med)=%d, meanZero=%.1f%%, meanNeuronE(50/75/87.5%%)=%.1f%%/%.1f%%/%.1f%%, rtrPairs(>0.7/>0.85)=%d/%d\n",
           tot_weak50, tot_weak75, 100.0 * avg_zf / n_layer,
           100.0 * avg_n256 / n_layer, 100.0 * avg_n384 / n_layer, 100.0 * avg_n448 / n_layer,
           tot_rtr07, tot_rtr085);

    // 3. Scan 248K-Row LM Head: row norms + Randomized SVD energy spectrum (via Apple AMX)
    printf("\n[3] SCANNING LM HEAD (output.weight)...\n");
    std::vector<double> lm_sv;
    double lm_fro2 = 0.0;
    double lm_n_min = 0, lm_n_p5 = 0, lm_n_med = 0, lm_n_p95 = 0, lm_n_max = 0;
    int lm_n_tiny = 0;
    int lm_rows = 0;
    if (const auto * tlm = gf.find("output.weight")) {
        const double t_lm0 = wall_s();
        lm_rows = (int) tlm->ne[1];
        const int D = (int) tlm->ne[0];
        const int R = std::min(svd_rank, D);
        const int P = R + 16; // oversampling
        // Random Gaussian Omega [D, P]
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float) D));
        std::vector<float> Omega((size_t) D * P);
        for (auto & v : Omega) v = nd(rng);

        // Stream chunks of LM head rows to compute: row norms, fro2, and Y = W @ Omega [lm_rows, P], and M = W^T W [D, D]!
        // Actually computing C = W^T W [2048, 2048] directly via chunked cblas_sgemm gives ALL 2048 EXACT singular values in ~1.5s!
        std::vector<float> WtW((size_t) D * D, 0.0f);
        std::vector<double> rnorms(lm_rows);
        const int CHUNK = 4096;
        std::vector<uint8_t> raw((size_t) CHUNK * tlm->row_bytes);
        std::vector<float> blk((size_t) CHUNK * D);
        const auto to_f = ggml_get_type_traits(tlm->type)->to_float;
        for (int r0 = 0; r0 < lm_rows; r0 += CHUNK) {
            const int nr = std::min(CHUNK, lm_rows - r0);
            const size_t nb = (size_t) nr * tlm->row_bytes;
            pread(gf.fd_nocache, raw.data(), nb, (off_t)(tlm->file_off + (uint64_t)r0 * tlm->row_bytes));
            for (int i = 0; i < nr; ++i) {
                float * dst = blk.data() + (size_t) i * D;
                to_f(raw.data() + (size_t) i * tlm->row_bytes, dst, D);
                double s = 0.0;
                for (int j = 0; j < D; ++j) s += (double) dst[j] * dst[j];
                rnorms[r0 + i] = std::sqrt(s);
                lm_fro2 += s;
            }
            // WtW += blk^T @ blk (Apple AMX!)
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, nr,
                        1.0f, blk.data(), D, blk.data(), D, 1.0f, WtW.data(), D);
        }
        lm_n_min = pct(rnorms, 0.0);
        lm_n_p5  = pct(rnorms, 0.05);
        lm_n_med = pct(rnorms, 0.50);
        lm_n_p95 = pct(rnorms, 0.95);
        lm_n_max = pct(rnorms, 1.0);
        for (double v : rnorms) if (v < 0.25 * lm_n_med) lm_n_tiny++;

        // Exact eigenvalues of WtW (symmetric 2048x2048 -> all 2048 exact singular values squared!)
        char jobz = 'N', uplo = 'U';
        int n = D, lda = D, info = 0;
        std::vector<float> evals(D);
        int lwork = -1; float wkopt = 0;
        ssyev_(&jobz, &uplo, &n, WtW.data(), &lda, evals.data(), &wkopt, &lwork, &info);
        lwork = (int) wkopt;
        std::vector<float> work(lwork);
        ssyev_(&jobz, &uplo, &n, WtW.data(), &lda, evals.data(), work.data(), &lwork, &info);

        std::sort(evals.begin(), evals.end(), std::greater<float>());
        lm_sv.resize(D);
        double tot_ev = 0.0;
        for (int i = 0; i < D; ++i) { lm_sv[i] = std::max(0.0, (double) evals[i]); tot_ev += lm_sv[i]; }
        printf("  LM head [%d x %d] (%s, %.1f MiB) scanned + EXACT 2048-dim SVD in %.2f s\n",
               lm_rows, D, ggml_type_name(tlm->type), tlm->nbytes / 1048576.0, wall_s() - t_lm0);
        printf("  Row norms: min=%.3f p5=%.3f med=%.3f p95=%.3f max=%.3f | tiny(<0.25*med)=%d (%.2f%%)\n",
               lm_n_min, lm_n_p5, lm_n_med, lm_n_p95, lm_n_max, lm_n_tiny, 100.0 * lm_n_tiny / lm_rows);
        double c = 0.0;
        for (int i = 0; i < D; ++i) {
            c += lm_sv[i];
            if (i + 1 == 32 || i + 1 == 64 || i + 1 == 96 || i + 1 == 128 || i + 1 == 192 || i + 1 == 256 || i + 1 == 512 || i + 1 == 1024) {
                printf("    Rank %4d captures %6.2f%% of LM head Frobenius energy (sigma_%d = %.2f vs sigma_1 = %.2f)\n",
                       i + 1, 100.0 * c / (tot_ev + 1e-30), i + 1, std::sqrt(lm_sv[i]), std::sqrt(lm_sv[0]));
            }
        }
    }

    // 4. Scan Engram / PLE table (per_layer_token_embd.weight) + ple_key / ple_value
    printf("\n[4] SCANNING ENGRAM / PLE TABLE...\n");
    double ple_zero_frac = 0.0, ple_norm_min = 0, ple_norm_med = 0, ple_norm_max = 0;
    int ple_tiny_rows = 0;
    if (const auto * tple = gf.find("per_layer_token_embd.weight")) {
        const double t_p0 = wall_s();
        const int64_t n_rows = tple->ne[1];
        const int64_t D = tple->ne[0];
        const int ns = std::min<int>(ple_samples, (int) n_rows);
        std::vector<uint8_t> raw(tple->row_bytes);
        std::vector<float> frow(D);
        std::vector<double> pnorms(ns);
        const auto to_f = ggml_get_type_traits(tple->type)->to_float;
        int64_t z_tot = 0, e_tot = 0;
        for (int i = 0; i < ns; ++i) {
            int64_t r = ((int64_t) i * n_rows) / ns;
            pread(gf.fd_nocache, raw.data(), tple->row_bytes, (off_t)(tple->file_off + (uint64_t)r * tple->row_bytes));
            to_f(raw.data(), frow.data(), D);
            double s = 0.0;
            for (int64_t j = 0; j < D; ++j) { s += (double)frow[j]*frow[j]; if (fabsf(frow[j]) < 1e-5f) z_tot++; }
            pnorms[i] = std::sqrt(s);
            e_tot += D;
        }
        ple_norm_min = pct(pnorms, 0.0);
        ple_norm_med = pct(pnorms, 0.50);
        ple_norm_max = pct(pnorms, 1.0);
        for (double v : pnorms) if (v < 0.1 * ple_norm_med) ple_tiny_rows++;
        ple_zero_frac = (double) z_tot / (double) e_tot;
        printf("  PLE table [%lld x %lld] (%s, %.2f GiB), sampled %d rows in %.2f s\n",
               (long long)n_rows, (long long)D, ggml_type_name(tple->type), tple->nbytes / (1024.0*1024.0*1024.0),
               ns, wall_s() - t_p0);
        printf("  PLE row norms: min=%.5f med=%.5f max=%.5f | tiny(<0.1*med)=%d/%d (%.2f%%) | near-zero elems=%.2f%%\n",
               ple_norm_min, ple_norm_med, ple_norm_max, ple_tiny_rows, ns, 100.0 * ple_tiny_rows / ns, 100.0 * ple_zero_frac);
    }

    // 5. Dense layer SVD & norm check on representative GDN, QSA, HC, Router & Shared Expert matrices
    printf("\n[5] DENSE LAYER EFFECTIVE RANK (exact SVD energy @ 25%%/50%%/75%% rank)...\n");
    for (const std::string & tname : {"blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
                                      "blk.0.hc_ffn_down_inject.weight", "blk.0.hc_ffn_up.weight",
                                      "blk.20.hc_attn_down_inject.weight", "blk.20.hc_attn_up.weight",
                                      "blk.0.ffn_gate_inp.weight", "blk.20.ffn_gate_inp.weight",
                                      "blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate_shexp.weight",
                                      "blk.3.attn_q.weight", "blk.3.attn_output.weight",
                                      "blk.2.ple_key.weight", "blk.2.ple_value.weight",
                                      "blk.20.ssm_out.weight", "blk.20.ffn_down_shexp.weight"}) {
        const auto * ti = gf.find(tname);
        if (!ti) continue;
        std::vector<float> W;
        if (!dequant_tensor_f32(gf, *ti, W)) continue;
        int m = (int) ti->ne[1], n = (int) ti->ne[0];
        int kdim = std::min(m, n);
        std::vector<float> G((size_t) kdim * kdim, 0.0f);
        if (m <= n) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, m, n, 1.0f, W.data(), n, W.data(), n, 0.0f, G.data(), m);
        } else {
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, m, 1.0f, W.data(), n, W.data(), n, 0.0f, G.data(), n);
        }
        char jobz = 'N', uplo = 'U';
        int lda = kdim, info = 0, lwork = -1; float wkopt = 0;
        std::vector<float> ev(kdim);
        ssyev_(&jobz, &uplo, &kdim, G.data(), &lda, ev.data(), &wkopt, &lwork, &info);
        lwork = (int) wkopt; std::vector<float> work(lwork);
        ssyev_(&jobz, &uplo, &kdim, G.data(), &lda, ev.data(), work.data(), &lwork, &info);
        std::sort(ev.begin(), ev.end(), std::greater<float>());
        double tot = 0; for (float v : ev) tot += std::max(0.0f, v);
        double e25 = 0, e50 = 0, e75 = 0;
        for (int i = 0; i < kdim; ++i) {
            double v = std::max(0.0f, ev[i]);
            if (i < kdim / 4) e25 += v;
            if (i < kdim / 2) e50 += v;
            if (i < (3 * kdim) / 4) e75 += v;
        }
        printf("  %-30s [%4d x %4d] %-6s (%5.2f MiB) | rank 25%%=%5.1f%%  50%%=%5.1f%%  75%%=%5.1f%%\n",
               tname.c_str(), m, n, ggml_type_name(ti->type), ti->nbytes / 1048576.0,
               100.0*e25/(tot+1e-30), 100.0*e50/(tot+1e-30), 100.0*e75/(tot+1e-30));
    }

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n";
        f << "  \"model\": \"" << name << "\",\n";
        f << "  \"arch\": \"" << arch << "\",\n";
        f << "  \"n_layer\": " << n_layer << ", \"n_embd\": " << n_embd << ", \"n_expert\": " << n_expert << ", \"topk\": " << topk << ",\n";
        f << "  \"categories_mib\": {\n";
        size_t ci = 0;
        for (const auto & [c, st] : cats) {
            f << "    \"" << c << "\": " << (st.bytes / 1048576.0) << (++ci < cats.size() ? "," : "") << "\n";
        }
        f << "  },\n";
        f << "  \"experts_summary\": {\n";
        f << "    \"weak_lt_0_5_med\": " << tot_weak50 << ",\n";
        f << "    \"weak_lt_0_75_med\": " << tot_weak75 << ",\n";
        f << "    \"mean_zero_frac\": " << (avg_zf / n_layer) << ",\n";
        f << "    \"neuron_top256_energy\": " << (avg_n256 / n_layer) << ",\n";
        f << "    \"neuron_top384_energy\": " << (avg_n384 / n_layer) << ",\n";
        f << "    \"neuron_top448_energy\": " << (avg_n448 / n_layer) << ",\n";
        f << "    \"router_pairs_gt07\": " << tot_rtr07 << ",\n";
        f << "    \"router_pairs_gt085\": " << tot_rtr085 << "\n";
        f << "  },\n";
        f << "  \"lm_head\": { \"rows\": " << lm_rows << ", \"tiny_rows\": " << lm_n_tiny << ", \"med_norm\": " << lm_n_med << " },\n";
        f << "  \"ple\": { \"med_norm\": " << ple_norm_med << ", \"tiny_rows\": " << ple_tiny_rows << ", \"zero_frac\": " << ple_zero_frac << " }\n";
        f << "}\n";
        printf("\nSaved JSON scan report to %s\n", out_json.c_str());
    }
    printf("\nTotal scan time: %.2f s\n", wall_s() - t_all0);
    return 0;
}
