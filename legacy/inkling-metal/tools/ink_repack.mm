// ink-repack: Calibration collector, streaming low-RAM GGUF -> .inkpack v1 repacker, and section attacher.
//
// Usage:
//   ink-repack calib   MODEL.gguf OUT_CALIB.bin [--max-tokens 3072] [--ctx 512] [--ub 256] FILE1 [FILE2 ...]
//   ink-repack inspect CALIB.bin [--budget-experts 1400] [--min-ne 40] [--pre-boost 1.25] [--coda-boost 1.25]
//   ink-repack pack    MODEL.gguf CALIB.bin OUT.inkpack [options]
//   ink-repack attach  MODEL.inkpack TAG PAYLOAD.bin
//
// Never modifies the source GGUF. All heavy MoE repacking streams layer-by-layer in <250 MiB RAM.

#include "engine.h"
#include "calib_data.h"
#include "inkpack.h"

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool pwrite_all(int fd, const void * buf, size_t n, uint64_t off) {
    const uint8_t * p = (const uint8_t *) buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t r = pwrite(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

static bool pread_all(int fd, void * buf, size_t n, uint64_t off) {
    uint8_t * p = (uint8_t *) buf;
    size_t done = 0;
    while (done < n) {
        const ssize_t r = pread(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

// ------------------------------------------------------------------ Shared expert allocation planner
struct AllocConfig {
    int   budget_experts = 1480; // total surviving experts across 24 physical layers
    int   min_ne         = 52;   // floor per layer (prevents starving any core layer)
    int   max_ne         = 128;  // cap per layer
    float pre_boost      = 1.25f;
    float coda_boost     = 1.25f;
    bool  fixed          = false;
    int   ne_pre         = 64;
    int   ne_core        = 52;
    int   ne_coda        = 64;
};

struct LayerPlan {
    int n_keep = 0;
    std::vector<int> surv_orig;   // length n_keep, sorted by descending importance
    double retained_energy = 0.0; // fraction in [0, 1]
    double retained_prob   = 0.0;
};

static std::vector<LayerPlan> plan_experts(const ink::CalibData & cal, const AllocConfig & cfg) {
    constexpr int NP = ink::CalibData::NP;
    constexpr int NE = ink::CalibData::NE;
    std::vector<std::vector<int>> order(NP, std::vector<int>(NE));
    std::vector<std::vector<double>> score(NP, std::vector<double>(NE, 0.0));
    std::vector<double> layer_tot(NP, 0.0);

    for (int ip = 0; ip < NP; ++ip) {
        double tot_e = 0.0, tot_p = 0.0;
        for (int e = 0; e < NE; ++e) {
            tot_e += cal.exp_energy[(size_t) ip * NE + e];
            tot_p += cal.exp_prob_sum[(size_t) ip * NE + e];
        }
        const bool use_energy = (tot_e > 1e-9);
        layer_tot[ip] = use_energy ? tot_e : std::max(tot_p, 1e-9);
        for (int e = 0; e < NE; ++e) {
            order[ip][e] = e;
            score[ip][e] = use_energy ? cal.exp_energy[(size_t) ip * NE + e]
                                      : cal.exp_prob_sum[(size_t) ip * NE + e];
        }
        std::sort(order[ip].begin(), order[ip].end(), [&](int a, int b) {
            if (score[ip][a] != score[ip][b]) return score[ip][a] > score[ip][b];
            return a < b;
        });
    }

    int ne_keep[NP];
    if (cfg.fixed) {
        for (int ip = 0; ip < NP; ++ip) {
            const int v = (ip < 6) ? cfg.ne_pre : (ip < 18 ? cfg.ne_core : cfg.ne_coda);
            ne_keep[ip] = std::max(8, std::min(NE, v));
        }
    } else {
        const int budget = std::max(NP * 8, std::min(NP * NE, cfg.budget_experts));
        const int floor_n = std::min(cfg.min_ne, budget / NP);
        int used = 0;
        for (int ip = 0; ip < NP; ++ip) { ne_keep[ip] = floor_n; used += floor_n; }
        while (used < budget) {
            int best_ip = -1;
            double best_gain = -1.0;
            for (int ip = 0; ip < NP; ++ip) {
                if (ne_keep[ip] >= cfg.max_ne) continue;
                const double sens = (ip < 6) ? cfg.pre_boost : (ip < 18 ? 1.0 : cfg.coda_boost);
                const int next_e = order[ip][ne_keep[ip]];
                const double gain = sens * (score[ip][next_e] / layer_tot[ip]);
                if (gain > best_gain) { best_gain = gain; best_ip = ip; }
            }
            if (best_ip < 0) break;
            ne_keep[best_ip]++;
            used++;
        }
    }

    std::vector<LayerPlan> plans(NP);
    for (int ip = 0; ip < NP; ++ip) {
        plans[ip].n_keep = ne_keep[ip];
        plans[ip].surv_orig.assign(order[ip].begin(), order[ip].begin() + ne_keep[ip]);
        double ke = 0.0, te = 0.0, kp = 0.0, tp = 0.0;
        for (int k = 0; k < NE; ++k) {
            const int e = order[ip][k];
            const double ev = cal.exp_energy[(size_t) ip * NE + e];
            const double pv = cal.exp_prob_sum[(size_t) ip * NE + e];
            te += ev; tp += pv;
            if (k < ne_keep[ip]) { ke += ev; kp += pv; }
        }
        plans[ip].retained_energy = te > 0.0 ? ke / te : 1.0;
        plans[ip].retained_prob   = tp > 0.0 ? kp / tp : 1.0;
    }
    return plans;
}

// ------------------------------------------------------------------ Subcommand 1: calib
static std::vector<int32_t> load_tokens_from_files(const std::string & model_path,
                                                   const std::vector<std::string> & inputs,
                                                   int max_tokens) {
    std::vector<int32_t> all_toks;
    std::vector<std::string> txt_files;
    for (const auto & p : inputs) {
        if (p.size() >= 4 && p.substr(p.size() - 4) == ".bin") {
            FILE * f = fopen(p.c_str(), "rb");
            if (!f) { fprintf(stderr, "calib: cannot open %s\n", p.c_str()); continue; }
            fseek(f, 0, SEEK_END);
            const long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz >= 12) {
                int32_t hdr[3];
                fread(hdr, 4, 3, f);
                // Detect golden logits header [N, n_vocab, K] vs raw int32 stream
                if (hdr[0] > 0 && hdr[0] < 10000000 && hdr[1] > 10000 && hdr[2] >= 1 && hdr[2] <= 1024) {
                    std::vector<int32_t> t(hdr[0]);
                    fread(t.data(), 4, t.size(), f);
                    all_toks.insert(all_toks.end(), t.begin(), t.end());
                } else {
                    fseek(f, 0, SEEK_SET);
                    std::vector<int32_t> t(sz / 4);
                    fread(t.data(), 4, t.size(), f);
                    all_toks.insert(all_toks.end(), t.begin(), t.end());
                }
            }
            fclose(f);
        } else {
            txt_files.push_back(p);
        }
    }
    if (!txt_files.empty()) {
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model * lm = llama_model_load_from_file(model_path.c_str(), mp);
        if (!lm) {
            fprintf(stderr, "calib: llama_model_load_from_file(vocab_only) failed for %s\n", model_path.c_str());
            return {};
        }
        const llama_vocab * vocab = llama_model_get_vocab(lm);
        // Balanced multi-file sampling: allocate equal token quota across ALL input files so one long file never starves diverse domains!
        for (size_t fi = 0; fi < txt_files.size() && (int) all_toks.size() < max_tokens; ++fi) {
            const auto & p = txt_files[fi];
            const int remaining = max_tokens - (int) all_toks.size();
            const int files_left = (int)(txt_files.size() - fi);
            const int file_quota = std::max(1, (remaining + files_left - 1) / files_left);
            std::ifstream f(p);
            if (!f) { fprintf(stderr, "calib: cannot open text %s\n", p.c_str()); continue; }
            std::stringstream ss;
            ss << f.rdbuf();
            const std::string text = ss.str();
            if (text.empty()) continue;
            int got_file = 0;
            // Tokenize in chunks of 64 KiB up to file_quota
            for (size_t off = 0; off < text.size() && got_file < file_quota; off += 65536) {
                const size_t len = std::min<size_t>(65536, text.size() - off);
                std::vector<llama_token> buf(len + 64);
                int n = llama_tokenize(vocab, text.data() + off, (int32_t) len, buf.data(), (int32_t) buf.size(), off == 0, false);
                if (n < 0) {
                    buf.resize((size_t)(-n) + 16);
                    n = llama_tokenize(vocab, text.data() + off, (int32_t) len, buf.data(), (int32_t) buf.size(), off == 0, false);
                }
                if (n > 0) {
                    const int take = std::min(n, file_quota - got_file);
                    all_toks.insert(all_toks.end(), buf.begin(), buf.begin() + take);
                    got_file += take;
                }
            }
            fprintf(stderr, "calib:   [%2zu/%2zu] %4d toks <- %s\n", fi + 1, txt_files.size(), got_file, p.c_str());
        }
        llama_model_free(lm);
        llama_backend_free();
    }
    if ((int) all_toks.size() > max_tokens) all_toks.resize(max_tokens);
    return all_toks;
}

static int cmd_calib(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: ink-repack calib MODEL.gguf OUT_CALIB.bin [--max-tokens 3072] [--ctx 512] [--ub 256] FILE1 [FILE2 ...]\n");
        return 1;
    }
    const std::string model_path = argv[2];
    const std::string out_path   = argv[3];
    int max_tokens = 4096;
    int chunk_ctx  = 512;
    int ubatch     = 256;
    std::vector<std::string> files;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--max-tokens" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc)   chunk_ctx  = atoi(argv[++i]);
        else if (a == "--ub" && i + 1 < argc)    ubatch     = atoi(argv[++i]);
        else files.push_back(a);
    }
    if (files.empty()) { fprintf(stderr, "calib: no input corpus files provided\n"); return 1; }

    const double t0 = now_s();
    auto toks = load_tokens_from_files(model_path, files, max_tokens);
    if (toks.empty()) { fprintf(stderr, "calib: 0 tokens loaded\n"); return 1; }
    fprintf(stderr, "calib: tokenized %zu tokens from %zu file(s) in %.2f s\n", toks.size(), files.size(), now_s() - t0);

    // Ensure exact top-8 routing (no lossy pruning/capping) during calibration!
    setenv("INK_PREFILL_CAP", "128", 1);
    setenv("INK_PREFILL_TOPK", "0", 1);
    setenv("INK_TOPK", "8", 1);
    setenv("INK_TOP_P", "0", 1);
    setenv("INK_PROB_TAU", "0", 1);
    setenv("INK_GPU_ROUTE", "0", 1);

    ink::Options o;
    o.model      = model_path;
    o.shader_dir = INK_SHADER_DIR;
    o.cache_mib  = getenv("INK_CACHE_MIB") ? (size_t) atoi(getenv("INK_CACHE_MIB")) : 2560;
    o.ubatch     = ubatch;
    o.n_ctx      = std::max(chunk_ctx, ubatch);
    o.io_threads = getenv("INK_IO_THREADS") ? atoi(getenv("INK_IO_THREADS")) : 12;
    o.verbose    = true;

    ink::Engine eng;
    std::string err;
    if (!eng.init(o, err)) { fprintf(stderr, "calib init failed: %s\n", err.c_str()); return 1; }

    ink::CalibData cal;
    cal.init(true);
    eng.set_calib(&cal);

    const double t1 = now_s();
    for (size_t pos = 0; pos < toks.size(); pos += (size_t) chunk_ctx) {
        const int n = (int) std::min<size_t>((size_t) chunk_ctx, toks.size() - pos);
        if (n < 16) break;
        eng.reset();
        eng.eval(toks.data() + pos, n, false);
        fprintf(stderr, "calib: processed %zu / %zu tokens (%.1f tok/s)\n",
                pos + n, toks.size(), (pos + n) / std::max(1e-6, now_s() - t1));
    }
    eng.set_calib(nullptr);

    if (!cal.save(out_path)) { fprintf(stderr, "calib: failed to save %s\n", out_path.c_str()); return 1; }
    fprintf(stderr, "calib: saved %s (%u tokens) in %.2f s total\n", out_path.c_str(), cal.n_tokens, now_s() - t0);
    return 0;
}

// ------------------------------------------------------------------ Subcommand 2: inspect
static int cmd_inspect(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: ink-repack inspect CALIB.bin [--budget-experts 1400] [--min-ne 40] [--pre-boost 1.25] [--coda-boost 1.25]\n");
        return 1;
    }
    ink::CalibData cal;
    if (!cal.load(argv[2])) { fprintf(stderr, "inspect: cannot load %s\n", argv[2]); return 1; }
    AllocConfig cfg;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--budget-experts" && i + 1 < argc) cfg.budget_experts = atoi(argv[++i]);
        else if (a == "--min-ne" && i + 1 < argc)    cfg.min_ne         = atoi(argv[++i]);
        else if (a == "--pre-boost" && i + 1 < argc) cfg.pre_boost      = (float) atof(argv[++i]);
        else if (a == "--coda-boost" && i + 1 < argc) cfg.coda_boost    = (float) atof(argv[++i]);
    }
    auto plans = plan_experts(cal, cfg);
    printf("Calibration: %u tokens | Target budget: %d experts (min=%d, pre_boost=%.2f, coda_boost=%.2f)\n",
           cal.n_tokens, cfg.budget_experts, cfg.min_ne, cfg.pre_boost, cfg.coda_boost);
    printf("Layer | Region  | N_keep | RetEnergy | RetProb | FFN_AWQ_max/min | Top32_E | Top64_E | Top96_E\n");
    int tot_keep = 0;
    double sum_re = 0.0;
    for (int ip = 0; ip < ink::CalibData::NP; ++ip) {
        const char * reg = ip < 6 ? "Prelude" : (ip < 18 ? "Core   " : "Coda   ");
        tot_keep += plans[ip].n_keep;
        sum_re += plans[ip].retained_energy;
        // AWQ outlier ratio for ffn_in
        double rmin = 1e30, rmax = 0.0;
        const double inv_c = 1.0 / std::max<uint64_t>(1, cal.ffn_in_cnt[ip]);
        for (int c = 0; c < ink::CalibData::D; ++c) {
            const double rms = sqrt(cal.ffn_in_sq[(size_t) ip * ink::CalibData::D + c] * inv_c);
            if (rms > 1e-8) { rmin = std::min(rmin, rms); rmax = std::max(rmax, rms); }
        }
        // Cumulative energy at 32, 64, 96
        std::vector<double> ev(128);
        double te = 0.0;
        for (int e = 0; e < 128; ++e) { ev[e] = cal.exp_energy[(size_t) ip * 128 + e]; te += ev[e]; }
        std::sort(ev.rbegin(), ev.rend());
        auto topk_pct = [&](int k) {
            double s = 0.0; for (int i = 0; i < k; ++i) s += ev[i];
            return te > 0.0 ? 100.0 * s / te : 0.0;
        };
        printf("  L%02d | %s | %6d |   %6.2f%% | %6.2f%% | %15.1f | %6.1f%% | %6.1f%% | %6.1f%%\n",
               ip, reg, plans[ip].n_keep, 100.0 * plans[ip].retained_energy, 100.0 * plans[ip].retained_prob,
               rmax / std::max(rmin, 1e-8), topk_pct(32), topk_pct(64), topk_pct(96));
    }
    printf("Total surviving experts: %d / 3072 (%.1f%%), mean retained energy: %.2f%%\n",
           tot_keep, 100.0 * tot_keep / 3072.0, 100.0 * sum_re / 24.0);
    printf("\nPer-visit MoE/Input L2 norm ratio (48 visits):\n");
    for (int il = 0; il < 48; ++il) {
        const double rat = cal.visit_in_norm[il] > 0.0 ? cal.visit_moe_norm[il] / cal.visit_in_norm[il] : 0.0;
        printf("  v%02d:%.3f%s", il, rat, ((il + 1) % 8 == 0) ? "\n" : "");
    }
    // Check average per-expert hidden-neuron activation energy concentration (N_FF=1152 -> 1024/896/768)
    double h_top1024 = 0.0, h_top896 = 0.0, h_top768 = 0.0;
    int h_cnt = 0;
    for (int ip = 0; ip < ink::CalibData::NP; ++ip) {
        for (int e : plans[ip].surv_orig) {
            const float * eh = &cal.exp_h_sq[((size_t) ip * 128 + e) * 1152];
            std::vector<float> v(eh, eh + 1152);
            double tot = 0.0; for (float x : v) tot += x;
            if (tot <= 1e-12) continue;
            std::sort(v.rbegin(), v.rend());
            double s = 0.0;
            for (int i = 0; i < 1152; ++i) {
                s += v[i];
                if (i == 767)  h_top768  += s / tot;
                if (i == 895)  h_top896  += s / tot;
                if (i == 1023) h_top1024 += s / tot;
            }
            h_cnt++;
        }
    }
    if (h_cnt > 0) {
        printf("\nSurviving experts hidden-neuron energy (h^2, avg over %d experts): top-1024=%.2f%%, top-896=%.2f%%, top-768=%.2f%%\n",
               h_cnt, 100.0 * h_top1024 / h_cnt, 100.0 * h_top896 / h_cnt, 100.0 * h_top768 / h_cnt);
    }
    return 0;
}

// ------------------------------------------------------------------ AWQ + imatrix helpers
static std::vector<float> compute_awq_scales(const double * act_sq, uint64_t cnt, int D, float alpha) {
    std::vector<float> s(D, 1.0f);
    if (alpha <= 0.0f || cnt == 0) return s;
    std::vector<double> rms(D);
    double log_sum = 0.0;
    for (int j = 0; j < D; ++j) {
        rms[j] = sqrt(std::max(0.0, act_sq[j] / (double) cnt)) + 1e-6;
        log_sum += log(rms[j]);
    }
    const double gmean = exp(log_sum / (double) D);
    for (int j = 0; j < D; ++j) {
        double v = pow(rms[j] / gmean, (double) alpha);
        if (v < 0.25) v = 0.25;
        if (v > 4.0)  v = 4.0;
        s[j] = (float) v;
    }
    return s;
}

static void normalize_clamp_imp(float * imp, int D, float lo = 0.25f, float hi = 16.0f) {
    // Robust median normalization + clamping so a single 15,000x activation sink never starves other channels in a block!
    std::vector<float> tmp(imp, imp + D);
    std::nth_element(tmp.begin(), tmp.begin() + D / 2, tmp.end());
    const float med = tmp[D / 2];
    if (med <= 1e-12f) {
        for (int j = 0; j < D; ++j) imp[j] = 1.0f;
        return;
    }
    const float inv = 1.0f / med;
    for (int j = 0; j < D; ++j) {
        float v = imp[j] * inv;
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        imp[j] = v;
    }
}

static std::vector<float> compute_imatrix(const double * act_sq, uint64_t cnt, const std::vector<float> * awq_s, int D) {
    std::vector<float> im(D, 1.0f);
    if (cnt == 0) return im;
    for (int j = 0; j < D; ++j) {
        const double sj = awq_s ? (double)(*awq_s)[j] : 1.0;
        im[j] = (float)(act_sq[j] / (sj * sj * (double) cnt));
    }
    normalize_clamp_imp(im.data(), D, 0.25f, 8.0f);
    return im;
}

static void dequant_tensor_f32(int fd, uint64_t foff, size_t src_bytes, ggml_type src_t, int64_t ne, std::vector<float> & out) {
    out.resize((size_t) ne);
    std::vector<uint8_t> raw(src_bytes);
    if (!pread_all(fd, raw.data(), src_bytes, foff)) { fprintf(stderr, "pack: pread failed\n"); abort(); }
    if (src_t == GGML_TYPE_F32) {
        memcpy(out.data(), raw.data(), (size_t) ne * 4);
    } else if (src_t == GGML_TYPE_BF16) {
        const uint16_t * p = (const uint16_t *) raw.data();
        for (int64_t i = 0; i < ne; ++i) { uint32_t u = (uint32_t) p[i] << 16; memcpy(&out[i], &u, 4); }
    } else if (src_t == GGML_TYPE_F16) {
        const uint16_t * p = (const uint16_t *) raw.data();
        for (int64_t i = 0; i < ne; ++i) out[i] = ggml_fp16_to_fp32(p[i]);
    } else {
        const auto * tr = ggml_get_type_traits(src_t);
        if (!tr || !tr->to_float) { fprintf(stderr, "pack: no to_float for type %d\n", (int) src_t); abort(); }
        tr->to_float(raw.data(), out.data(), ne);
    }
}

static void scale_cols(std::vector<float> & w, int64_t nrows, int64_t ncols, const std::vector<float> & s) {
    for (int64_t r = 0; r < nrows; ++r) {
        float * row = w.data() + (size_t) r * ncols;
        for (int64_t c = 0; c < ncols; ++c) row[c] *= s[c];
    }
}

static void quantize_matrix_mt(ggml_type dst_t, const float * src, uint8_t * dst, int64_t nrows, int64_t ncols,
                               const float * imatrix, int n_threads) {
    if (dst_t == GGML_TYPE_F32) {
        memcpy(dst, src, (size_t) nrows * ncols * 4);
        return;
    }
    if (dst_t == GGML_TYPE_F16) {
        uint16_t * d16 = (uint16_t *) dst;
        const size_t n = (size_t) nrows * ncols;
        for (size_t i = 0; i < n; ++i) d16[i] = ggml_fp32_to_fp16(src[i]);
        return;
    }
    const size_t row_bytes = ggml_row_size(dst_t, ncols);
    if (n_threads <= 1 || nrows < 512) {
        ggml_quantize_chunk(dst_t, src, dst, 0, nrows, ncols, imatrix);
        return;
    }
    std::vector<std::thread> th;
    const int64_t chunk = (nrows + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        const int64_t r0 = t * chunk;
        const int64_t r1 = std::min(nrows, r0 + chunk);
        if (r0 >= r1) break;
        th.emplace_back([=]() {
            ggml_quantize_chunk(dst_t, src + (size_t) r0 * ncols, dst + (size_t) r0 * row_bytes, 0, r1 - r0, ncols, imatrix);
        });
    }
    for (auto & x : th) x.join();
}

static inkpack::MoeDtype parse_moe_dtype(const std::string & s, int ip) {
    if (s == "q2l64")  return inkpack::DTYPE_Q2L64;
    if (s == "q2l128") return inkpack::DTYPE_Q2L128;
    if (s == "mixed")  return (ip < 6 || ip >= 18) ? inkpack::DTYPE_Q2L64 : inkpack::DTYPE_Q2L128;
    fprintf(stderr, "pack: unknown moe dtype '%s'\n", s.c_str());
    exit(1);
}

static ggml_type parse_dense_dtype(const std::string & s) {
    if (s == "q4_k" || s == "q4k") return GGML_TYPE_Q4_K;
    if (s == "q4_0" || s == "q4")  return GGML_TYPE_Q4_0;
    if (s == "q3_k" || s == "q3k") return GGML_TYPE_Q3_K;
    if (s == "q8_0" || s == "q8")  return GGML_TYPE_Q8_0;
    if (s == "f16")                return GGML_TYPE_F16;
    fprintf(stderr, "pack: unknown dense dtype '%s'\n", s.c_str());
    exit(1);
}

// Quantize one row of floats to INK_Q2L64 or INK_Q2L128
static void quantize_q2l_row(inkpack::MoeDtype dt, const float * row, const float * imp, int ncols, uint8_t * dst) {
    if (dt == inkpack::DTYPE_Q2L64) {
        auto * out = (inkpack::blk_q2l64 *) dst;
        const int nb = ncols / 64;
        uint8_t q[64];
        for (int b = 0; b < nb; ++b) {
            float d, m;
            inkpack::quantize_q2l_block<64>(row + b * 64, imp ? imp + b * 64 : nullptr, d, m, q);
            out[b].d = inkpack::f32_to_fp16_bits(d);
            out[b].m = inkpack::f32_to_fp16_bits(m);
            inkpack::pack_qs64(q, out[b].qs);
        }
    } else {
        auto * out = (inkpack::blk_q2l128 *) dst;
        const int nb = ncols / 128;
        uint8_t q[128];
        for (int b = 0; b < nb; ++b) {
            float d, m;
            inkpack::quantize_q2l_block<128>(row + b * 128, imp ? imp + b * 128 : nullptr, d, m, q);
            out[b].d = inkpack::f32_to_fp16_bits(d);
            out[b].m = inkpack::f32_to_fp16_bits(m);
            inkpack::pack_qs64(q,      out[b].qs);
            inkpack::pack_qs64(q + 64, out[b].qs + 16);
        }
    }
}

// Exact fast-path conversion of one ggml Q2_0 expert down matrix [1152 x 2304] -> INK_Q2L64
#pragma pack(push, 1)
struct ggml_blk_q2_0_raw { uint16_t d; uint8_t qs[16]; };
#pragma pack(pop)
static_assert(sizeof(ggml_blk_q2_0_raw) == 18, "ggml Q2_0 block size");

static void convert_q2_0_expert_to_q2l64(const uint8_t * src, int nrows, int ncols, float dn_scale, uint8_t * dst) {
    const int nb = ncols / 64;
    const size_t src_row = (size_t) nb * sizeof(ggml_blk_q2_0_raw);
    const size_t dst_row = (size_t) nb * sizeof(inkpack::blk_q2l64);
    for (int r = 0; r < nrows; ++r) {
        const auto * s = (const ggml_blk_q2_0_raw *)(src + (size_t) r * src_row);
        auto * d = (inkpack::blk_q2l64 *)(dst + (size_t) r * dst_row);
        for (int b = 0; b < nb; ++b) {
            inkpack::convert_q2_0_to_q2l64_exact(s[b].d, s[b].qs, dn_scale, d[b]);
        }
    }
}

struct SrcTensor {
    std::string name;
    ggml_type type;
    int64_t ne[4];
    uint64_t foff;
    size_t nbytes;
};

static std::string bn(int il, const std::string & s) {
    return "blk." + std::to_string(il) + "." + s;
}

// ------------------------------------------------------------------ Subcommand 3: pack
static int cmd_pack(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr,
            "usage: ink-repack pack MODEL.gguf CALIB.bin OUT.inkpack [options]\n"
            "  --budget-experts N       (default 1480)\n"
            "  --min-ne N               (default 52)\n"
            "  --pre-boost F            (default 1.25)\n"
            "  --coda-boost F           (default 1.25)\n"
            "  --fixed-ne PRE CORE CODA (override greedy allocation)\n"
            "  --gu-dtype q2l64|q2l128|mixed  (default q2l128)\n"
            "  --dn-dtype q2l64|q2l128|mixed  (default q2l64)\n"
            "  --n-ff N                 (default 1152; multiple of 128 e.g. 1024/896 for per-expert neuron pruning)\n"
            "  --awq-alpha F|auto       (default auto; FFN MoE AWQ exponent; 0 disables)\n"
            "  --awq-dense F            (default 0.0: keeps dense attention Q4_K exact without outlier distortion)\n"
            "  --dense-imatrix 0|1      (default 0: uses ggml default Q4_K matching P11 94.2%% top-1)\n"
            "  --awq-lm 0|1             (default 0: keeps output_norm basis exact for SHRT & DSpark)\n"
            "  --lm-imatrix 0|1         (default 0: uses ggml default Q3_K matching P11 94.2%% top-1)\n"
            "  --attn-dtype q4_k|q4_0   (default q4_k)\n"
            "  --core-attn-dtype q4_k|q3_k|q4_0 (default q4_k)\n"
            "  --router-dtype q8_0|f16  (default q8_0)\n"
            "  --lm-dtype q3_k|q4_k|q4_0 (default q3_k)\n"
            "  --fuse-qgr 1|0           (default 1)\n"
            "  --threads N              (default 4)\n");
        return 1;
    }
    const std::string gguf_path  = argv[2];
    const std::string calib_path = argv[3];
    const std::string out_path   = argv[4];

    AllocConfig alloc;
    std::string gu_dt_str = "q2l128";
    std::string dn_dt_str = "q2l64";
    std::string attn_dt_str = "q4_k";
    std::string core_attn_dt_str = "q4_k";
    std::string router_dt_str = "q8_0";
    std::string lm_dt_str = "q3_k";
    float awq_alpha = 0.0f;
    bool awq_auto = true;
    float awq_dense = 0.0f;      // default 0: avoids 15,000x outlier distortion on Q4_K attention!
    bool dense_imatrix = false;  // default false: uses ggml default Q4_K proven at 94.2% top-1 in P11
    bool awq_lm = false;         // default false: keep output_norm basis untouched for SHRT SVD & DSpark compatibility!
    bool lm_imatrix = false;     // default false: uses ggml default Q3_K proven at 94.2% top-1 in P11
    int target_n_ff = 1152;
    bool fuse_qgr = true;
    int n_threads = 4;

    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--budget-experts" && i + 1 < argc) alloc.budget_experts = atoi(argv[++i]);
        else if (a == "--min-ne" && i + 1 < argc)    alloc.min_ne         = atoi(argv[++i]);
        else if (a == "--pre-boost" && i + 1 < argc) alloc.pre_boost      = (float) atof(argv[++i]);
        else if (a == "--coda-boost" && i + 1 < argc) alloc.coda_boost    = (float) atof(argv[++i]);
        else if (a == "--fixed-ne" && i + 3 < argc) {
            alloc.fixed = true;
            alloc.ne_pre  = atoi(argv[++i]);
            alloc.ne_core = atoi(argv[++i]);
            alloc.ne_coda = atoi(argv[++i]);
        }
        else if (a == "--gu-dtype" && i + 1 < argc)        gu_dt_str        = argv[++i];
        else if (a == "--dn-dtype" && i + 1 < argc)        dn_dt_str        = argv[++i];
        else if (a == "--n-ff" && i + 1 < argc)            target_n_ff      = atoi(argv[++i]);
        else if (a == "--awq-alpha" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "auto") { awq_auto = true; awq_alpha = 0.0f; }
            else { awq_auto = false; awq_alpha = (float) atof(v.c_str()); }
        }
        else if (a == "--awq-dense" && i + 1 < argc)       awq_dense        = (float) atof(argv[++i]);
        else if (a == "--dense-imatrix" && i + 1 < argc)   dense_imatrix    = atoi(argv[++i]) != 0;
        else if (a == "--awq-lm" && i + 1 < argc)          awq_lm           = atoi(argv[++i]) != 0;
        else if (a == "--lm-imatrix" && i + 1 < argc)      lm_imatrix       = atoi(argv[++i]) != 0;
        else if (a == "--attn-dtype" && i + 1 < argc)      attn_dt_str      = argv[++i];
        else if (a == "--core-attn-dtype" && i + 1 < argc) core_attn_dt_str = argv[++i];
        else if (a == "--router-dtype" && i + 1 < argc)    router_dt_str    = argv[++i];
        else if (a == "--lm-dtype" && i + 1 < argc)        lm_dt_str        = argv[++i];
        else if (a == "--fuse-qgr" && i + 1 < argc)        fuse_qgr         = atoi(argv[++i]) != 0;
        else if (a == "--threads" && i + 1 < argc)         n_threads        = std::max(1, atoi(argv[++i]));
        else { fprintf(stderr, "pack: unknown option %s\n", a.c_str()); return 1; }
    }
    if (target_n_ff < 128 || target_n_ff > 1152 || (target_n_ff % 128) != 0) {
        fprintf(stderr, "pack: --n-ff must be a multiple of 128 in [128..1152] (got %d)\n", target_n_ff);
        return 1;
    }

    const double t0 = now_s();
    ink::CalibData cal;
    if (!cal.load(calib_path)) { fprintf(stderr, "pack: cannot load calib %s\n", calib_path.c_str()); return 1; }
    auto plans = plan_experts(cal, alloc);

    ggml_context * meta = nullptr;
    gguf_init_params gp = {true, &meta};
    gguf_context * g = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!g) { fprintf(stderr, "pack: cannot read GGUF %s\n", gguf_path.c_str()); return 1; }

    auto u32 = [&](const char * k) { const int64_t i = gguf_find_key(g, k); return i < 0 ? 0u : gguf_get_val_u32(g, i); };
    auto f32 = [&](const char * k) { const int64_t i = gguf_find_key(g, k); return i < 0 ? 0.0f : gguf_get_val_f32(g, i); };

    inkpack::InkPackHeader hdr = {};
    hdr.magic        = inkpack::MAGIC;
    hdr.version      = inkpack::VERSION;
    hdr.header_bytes = sizeof(inkpack::InkPackHeader);
    hdr.flags        = ((awq_auto || awq_alpha > 0.0f) ? 1u : 0u) | (fuse_qgr ? 2u : 0u) | 4u;
    hdr.n_embd       = u32("inkling2_loop.embedding_length");
    hdr.n_ff         = (uint32_t) target_n_ff;
    hdr.n_head       = 24;
    hdr.n_head_kv    = 8;
    hdr.head_dim     = 128;
    hdr.n_phys       = u32("inkling2_loop.block_count");
    hdr.core_start   = u32("inkling2_loop.loop.start");
    hdr.core_end     = u32("inkling2_loop.loop.end");
    hdr.n_passes     = u32("inkling2_loop.loop.count");
    hdr.n_used       = 8;
    hdr.n_vocab_pad  = u32("inkling2_loop.vocab_size");
    hdr.n_vocab      = u32("inkling2_loop.vocab_size_unpadded");
    hdr.log_floor    = u32("inkling2_loop.attention.log_scale_floor");
    hdr.rel_extent   = u32("inkling2_loop.attention.relative_extent");
    hdr.eps          = f32("inkling2_loop.attention.layer_norm_rms_epsilon");
    hdr.qk_clip      = f32("inkling2_loop.attention.qk_clip");
    hdr.rel_clip     = f32("inkling2_loop.attention.relative_clip");
    hdr.log_alpha    = f32("inkling2_loop.attention.log_scale_alpha");
    hdr.situ_beta    = f32("inkling2_loop.activation.situ_beta");
    hdr.situ_lambda  = f32("inkling2_loop.activation.situ_linear_beta");
    hdr.w_scale      = f32("inkling2_loop.expert_weights_scale");
    hdr.softcap      = f32("inkling2_loop.final_logit_softcapping");

    bool swa[24] = {};
    {
        const bool * pat = (const bool *) gguf_get_arr_data(g, gguf_find_key(g, "inkling2_loop.attention.sliding_window_pattern"));
        for (int il = 0; il < 24; ++il) {
            swa[il] = pat[il];
            if (swa[il]) hdr.swa_mask |= (1u << il);
            const bool is_core = (il >= (int) hdr.core_start && il < (int) hdr.core_end);
            if (fuse_qgr && swa[il] && !is_core) hdr.qgr_has_kv_mask |= (1u << il);
        }
    }

    const uint64_t data_off = gguf_get_data_offset(g);
    std::map<std::string, SrcTensor> src_map;
    for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        SrcTensor st;
        st.name   = t->name;
        st.type   = t->type;
        for (int d = 0; d < 4; ++d) st.ne[d] = t->ne[d];
        st.foff   = data_off + gguf_get_tensor_offset(g, gguf_find_tensor(g, t->name));
        st.nbytes = ggml_nbytes(t);
        src_map[t->name] = st;
    }

    int fd_in = open(gguf_path.c_str(), O_RDONLY);
    if (fd_in < 0) { fprintf(stderr, "pack: cannot open %s\n", gguf_path.c_str()); return 1; }
    fcntl(fd_in, F_NOCACHE, 1);

    int fd_out = open(out_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd_out < 0) { fprintf(stderr, "pack: cannot create %s\n", out_path.c_str()); close(fd_in); return 1; }

    // Pre-compute AWQ scales per layer & output
    std::vector<std::vector<float>> awq_q(24), awq_k(24), awq_v(24), awq_f(24);
    for (int ip = 0; ip < 24; ++ip) {
        awq_q[ip] = compute_awq_scales(&cal.attn_q_sq[(size_t) ip * 2304], cal.attn_q_cnt[ip], 2304, awq_dense);
        awq_k[ip] = swa[ip] ? awq_q[ip] : compute_awq_scales(&cal.attn_k_sq[(size_t) ip * 2304], cal.attn_k_cnt[ip], 2304, awq_dense);
        awq_v[ip] = swa[ip] ? awq_q[ip] : compute_awq_scales(&cal.attn_v_sq[(size_t) ip * 2304], cal.attn_v_cnt[ip], 2304, awq_dense);
        if (awq_auto && cal.ffn_in_cnt[ip] > 0) {
            // Grid-search optimal AWQ alpha for this layer's MoE gate_up quant type (never hurts IQ1_S!)
            const inkpack::MoeDtype gu_dt = parse_moe_dtype(gu_dt_str, ip);
            const SrcTensor & st_gu = src_map[bn(ip, "ffn_gate_up_exps.weight")];
            const size_t src_row_b = ggml_row_size(st_gu.type, 2304);
            const size_t src_gu_b  = src_row_b * 2304;
            const int sample_rows  = 64;
            const int sample_e     = plans[ip].surv_orig[0];
            std::vector<uint8_t> raw_s((size_t) sample_rows * src_row_b);
            std::vector<float>   f_s((size_t) sample_rows * 2304);
            pread_all(fd_in, raw_s.data(), raw_s.size(), st_gu.foff + (uint64_t) sample_e * src_gu_b);
            ggml_get_type_traits(st_gu.type)->to_float(raw_s.data(), f_s.data(), (int64_t) sample_rows * 2304);

            const double inv_cnt = 1.0 / (double) cal.ffn_in_cnt[ip];
            const float cands[5] = {0.0f, 0.20f, 0.35f, 0.50f, 0.70f};
            float best_a = 0.0f;
            double best_mse = 1e300;
            std::vector<float> row_s(2304), dec(2304), imp(2304), eval_w(2304);
            for (int c = 0; c < 2304; ++c) eval_w[c] = (float)(cal.ffn_in_sq[(size_t) ip * 2304 + c] * inv_cnt);
            normalize_clamp_imp(eval_w.data(), 2304, 0.25f, 16.0f);
            std::vector<uint8_t> qbuf(inkpack::moe_row_bytes(gu_dt, 2304));
            for (float ca : cands) {
                auto sc = compute_awq_scales(&cal.ffn_in_sq[(size_t) ip * 2304], cal.ffn_in_cnt[ip], 2304, ca);
                for (int c = 0; c < 2304; ++c) imp[c] = eval_w[c] / (sc[c] * sc[c]);
                normalize_clamp_imp(imp.data(), 2304, 0.25f, 16.0f);
                double mse = 0.0;
                for (int r = 0; r < sample_rows; ++r) {
                    const float * orig = f_s.data() + (size_t) r * 2304;
                    for (int c = 0; c < 2304; ++c) row_s[c] = orig[c] * sc[c];
                    quantize_q2l_row(gu_dt, row_s.data(), imp.data(), 2304, qbuf.data());
                    if (gu_dt == inkpack::DTYPE_Q2L64)
                        inkpack::dequantize_q2l64_row((const inkpack::blk_q2l64 *) qbuf.data(), 2304, dec.data());
                    else
                        inkpack::dequantize_q2l128_row((const inkpack::blk_q2l128 *) qbuf.data(), 2304, dec.data());
                    for (int c = 0; c < 2304; ++c) {
                        const double diff = (double) orig[c] - (double)(dec[c] / sc[c]);
                        mse += (double) eval_w[c] * diff * diff;
                    }
                }
                if (mse < best_mse) { best_mse = mse; best_a = ca; }
            }
            awq_f[ip] = compute_awq_scales(&cal.ffn_in_sq[(size_t) ip * 2304], cal.ffn_in_cnt[ip], 2304, best_a);
            fprintf(stderr, "pack: L%02d auto AWQ ffn_alpha = %.2f\n", ip, best_a);
        } else {
            awq_f[ip] = compute_awq_scales(&cal.ffn_in_sq[(size_t) ip * 2304], cal.ffn_in_cnt[ip], 2304, awq_alpha);
        }
    }
    auto awq_o = compute_awq_scales(cal.out_in_sq.data(), cal.out_in_cnt, 2304, awq_lm ? awq_alpha : 0.0f);

    const ggml_type attn_dt      = parse_dense_dtype(attn_dt_str);
    const ggml_type core_attn_dt = parse_dense_dtype(core_attn_dt_str);
    const ggml_type router_dt    = parse_dense_dtype(router_dt_str);
    const ggml_type lm_dt        = parse_dense_dtype(lm_dt_str);

    // -------------------------------------------------------------- Region 1: RESIDENT_DENSE
    // Reserve space for: Header (4096) + TensorDir (up to 768 * 120 = 92160) + SecDir (64 * 24 = 1536) -> aligned to 16 KiB = 114688 (7 pages)
    static constexpr uint64_t DIR_RESERVED_END = 7u * inkpack::PAGE_ALIGN; // 114,688 B (fits 896 tensors + 64 sections!)
    hdr.tensor_dir_off = sizeof(inkpack::InkPackHeader);
    hdr.res_off        = DIR_RESERVED_END;

    std::vector<inkpack::TensorEntry> tdir;
    uint64_t res_cursor = 0;

    auto emit_res = [&](const std::string & name, ggml_type dt, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                        const void * data, size_t nbytes) {
        res_cursor = inkpack::align_up(res_cursor, inkpack::TENSOR_ALIGN);
        inkpack::TensorEntry te = {};
        strncpy(te.name, name.c_str(), sizeof(te.name) - 1);
        te.ggml_type = (uint32_t) dt;
        te.ne[0] = ne0; te.ne[1] = ne1; te.ne[2] = ne2; te.ne[3] = ne3;
        te.ndim = (ne3 > 1) ? 4 : ((ne2 > 1) ? 3 : ((ne1 > 1) ? 2 : 1));
        te.off = res_cursor;
        te.nbytes = nbytes;
        if (!pwrite_all(fd_out, data, nbytes, hdr.res_off + res_cursor)) {
            fprintf(stderr, "pack: write failed for %s\n", name.c_str()); abort();
        }
        res_cursor += nbytes;
        tdir.push_back(te);
    };

    auto load_f32_scaled = [&](const std::string & name, const std::vector<float> * col_scale,
                               bool inv_1d, int64_t & ne0, int64_t & ne1) -> std::vector<float> {
        auto it = src_map.find(name);
        if (it == src_map.end()) { fprintf(stderr, "pack: missing %s\n", name.c_str()); abort(); }
        const SrcTensor & st = it->second;
        ne0 = st.ne[0]; ne1 = st.ne[1];
        std::vector<float> w;
        dequant_tensor_f32(fd_in, st.foff, st.nbytes, st.type, ne0 * ne1 * st.ne[2] * st.ne[3], w);
        if (col_scale) {
            if (inv_1d) {
                for (int64_t j = 0; j < ne0; ++j) w[j] /= (*col_scale)[j];
            } else {
                scale_cols(w, ne1, ne0, *col_scale);
            }
        }
        return w;
    };

    auto emit_quant_mat = [&](const std::string & name, ggml_type dst_t, const std::vector<float> & w,
                              int64_t ne0, int64_t ne1, const std::vector<float> * imat) {
        const size_t nbytes = (dst_t == GGML_TYPE_F32) ? (size_t) ne0 * ne1 * 4
                            : (dst_t == GGML_TYPE_F16) ? (size_t) ne0 * ne1 * 2
                            : ggml_row_size(dst_t, ne0) * (size_t) ne1;
        std::vector<uint8_t> buf(nbytes);
        quantize_matrix_mt(dst_t, w.data(), buf.data(), ne1, ne0, imat ? imat->data() : nullptr, n_threads);
        emit_res(name, dst_t, ne0, ne1, 1, 1, buf.data(), nbytes);
    };

    fprintf(stderr, "pack: encoding RESIDENT_DENSE (awq_dense=%.2f, dense_imatrix=%d, awq_ffn=%s, attn=%s, core_attn=%s, router=%s, fuse_qgr=%d)...\n",
            awq_dense, (int) dense_imatrix, awq_auto ? "auto" : "fixed", attn_dt_str.c_str(), core_attn_dt_str.c_str(), router_dt_str.c_str(), (int) fuse_qgr);

    // Non-block norms & output_res_query
    {
        int64_t ne0, ne1;
        auto tn = load_f32_scaled("token_embd_norm.weight", nullptr, false, ne0, ne1);
        emit_res("token_embd_norm.weight", GGML_TYPE_F32, ne0, ne1, 1, 1, tn.data(), tn.size() * 4);
        auto on = load_f32_scaled("output_norm.weight", &awq_o, true, ne0, ne1);
        emit_res("output_norm.weight", GGML_TYPE_F32, ne0, ne1, 1, 1, on.data(), on.size() * 4);
        auto oq = load_f32_scaled("output_res_query.weight", nullptr, false, ne0, ne1);
        emit_res("output_res_query.weight", GGML_TYPE_F32, ne0, ne1, 1, 1, oq.data(), oq.size() * 4);
    }

    const char * ctrl_names[4] = {"q", "k", "v", "ffn"};

    for (int il = 0; il < 24; ++il) {
        const bool is_core = (il >= (int) hdr.core_start && il < (int) hdr.core_end);
        const ggml_type l_attn_dt = is_core ? core_attn_dt : attn_dt;
        auto im_q = compute_imatrix(&cal.attn_q_sq[(size_t) il * 2304], cal.attn_q_cnt[il], &awq_q[il], 2304);
        auto im_k = swa[il] ? im_q : compute_imatrix(&cal.attn_k_sq[(size_t) il * 2304], cal.attn_k_cnt[il], &awq_k[il], 2304);
        auto im_v = swa[il] ? im_q : compute_imatrix(&cal.attn_v_sq[(size_t) il * 2304], cal.attn_v_cnt[il], &awq_v[il], 2304);
        auto im_o = compute_imatrix(&cal.attn_o_sq[(size_t) il * 3072], cal.attn_o_cnt[il], nullptr, 3072);
        auto im_f = compute_imatrix(&cal.ffn_in_sq[(size_t) il * 2304], cal.ffn_in_cnt[il], &awq_f[il], 2304);

        int64_t ne0, ne1;
        // Attention norms (AWQ 1/s folded!)
        if (swa[il]) {
            auto w = load_f32_scaled(bn(il, "attn_norm.weight"), &awq_q[il], true, ne0, ne1);
            emit_res(bn(il, "attn_norm.weight"), GGML_TYPE_F32, ne0, ne1, 1, 1, w.data(), w.size() * 4);
        } else {
            auto wq = load_f32_scaled(bn(il, "attn_q_inp_norm.weight"), &awq_q[il], true, ne0, ne1);
            emit_res(bn(il, "attn_q_inp_norm.weight"), GGML_TYPE_F32, ne0, ne1, 1, 1, wq.data(), wq.size() * 4);
            auto wk = load_f32_scaled(bn(il, "attn_k_inp_norm.weight"), &awq_k[il], true, ne0, ne1);
            emit_res(bn(il, "attn_k_inp_norm.weight"), GGML_TYPE_F32, ne0, ne1, 1, 1, wk.data(), wk.size() * 4);
            auto wv = load_f32_scaled(bn(il, "attn_v_inp_norm.weight"), &awq_v[il], true, ne0, ne1);
            emit_res(bn(il, "attn_v_inp_norm.weight"), GGML_TYPE_F32, ne0, ne1, 1, 1, wv.data(), wv.size() * 4);
        }

        // Q/Gate/Rel (+ optional K/V fused into attn_qgr!)
        auto wq    = load_f32_scaled(bn(il, "attn_q.weight"),    &awq_q[il], false, ne0, ne1);
        auto wgate = load_f32_scaled(bn(il, "attn_gate.weight"), &awq_q[il], false, ne0, ne1);
        auto wrel  = load_f32_scaled(bn(il, "attn_rel.weight"),  &awq_q[il], false, ne0, ne1);
        auto wk    = load_f32_scaled(bn(il, "attn_k.weight"),    &awq_k[il], false, ne0, ne1);
        auto wv    = load_f32_scaled(bn(il, "attn_v.weight"),    &awq_v[il], false, ne0, ne1);

        const std::vector<float> * p_im_q = dense_imatrix ? &im_q : nullptr;
        const std::vector<float> * p_im_k = dense_imatrix ? &im_k : nullptr;
        const std::vector<float> * p_im_v = dense_imatrix ? &im_v : nullptr;
        const std::vector<float> * p_im_o = dense_imatrix ? &im_o : nullptr;

        if (fuse_qgr) {
            const bool has_kv = (hdr.qgr_has_kv_mask & (1u << il)) != 0;
            const int64_t rows = has_kv ? (3072 + 3072 + 384 + 1024 + 1024) : (3072 + 3072 + 384);
            std::vector<float> qgr;
            qgr.reserve((size_t) rows * 2304);
            qgr.insert(qgr.end(), wq.begin(), wq.end());
            qgr.insert(qgr.end(), wgate.begin(), wgate.end());
            qgr.insert(qgr.end(), wrel.begin(), wrel.end());
            if (has_kv) {
                qgr.insert(qgr.end(), wk.begin(), wk.end());
                qgr.insert(qgr.end(), wv.begin(), wv.end());
            }
            emit_quant_mat(bn(il, "attn_qgr.weight"), l_attn_dt, qgr, 2304, rows, p_im_q);
            if (il == 0) {
                // Round-trip sanity check on L00 attn_qgr first 64 rows
                const auto & te = tdir.back();
                const size_t rb = ggml_row_size(l_attn_dt, 2304);
                std::vector<uint8_t> qb(64 * rb);
                std::vector<float> dec(64 * 2304);
                pread_all(fd_out, qb.data(), qb.size(), hdr.res_off + te.off);
                ggml_get_type_traits(l_attn_dt)->to_float(qb.data(), dec.data(), 64LL * 2304LL);
                double num = 0, den = 0;
                for (size_t i = 0; i < dec.size(); ++i) { double e = dec[i] - qgr[i]; num += e*e; den += (double)qgr[i]*qgr[i]; }
                fprintf(stderr, "pack: L00 attn_qgr (%s) round-trip rel_rmse = %.4f\n", ggml_type_name(l_attn_dt), sqrt(num / std::max(den, 1e-30)));
            }
            if (!has_kv) {
                emit_quant_mat(bn(il, "attn_k.weight"), l_attn_dt, wk, 2304, 1024, p_im_k);
                emit_quant_mat(bn(il, "attn_v.weight"), l_attn_dt, wv, 2304, 1024, p_im_v);
            }
        } else {
            emit_quant_mat(bn(il, "attn_q.weight"),    l_attn_dt, wq,    2304, 3072, p_im_q);
            emit_quant_mat(bn(il, "attn_gate.weight"), l_attn_dt, wgate, 2304, 3072, p_im_q);
            emit_quant_mat(bn(il, "attn_rel.weight"),  l_attn_dt, wrel,  2304, 384,  p_im_q);
            emit_quant_mat(bn(il, "attn_k.weight"),    l_attn_dt, wk,    2304, 1024, p_im_k);
            emit_quant_mat(bn(il, "attn_v.weight"),    l_attn_dt, wv,    2304, 1024, p_im_v);
        }

        // attn_output (3072 -> 2304)
        auto wo = load_f32_scaled(bn(il, "attn_output.weight"), nullptr, false, ne0, ne1);
        emit_quant_mat(bn(il, "attn_output.weight"), l_attn_dt, wo, ne0, ne1, p_im_o);

        // Small AWQ-scaled projections (F16)
        auto sp = load_f32_scaled(bn(il, "attn_sink_proj.weight"), &awq_q[il], false, ne0, ne1);
        emit_quant_mat(bn(il, "attn_sink_proj.weight"), GGML_TYPE_F16, sp, ne0, ne1, nullptr);
        if (!swa[il]) {
            auto kcp = load_f32_scaled(bn(il, "attn_k_conv_proj.weight"), &awq_k[il], false, ne0, ne1);
            emit_quant_mat(bn(il, "attn_k_conv_proj.weight"), GGML_TYPE_F16, kcp, ne0, ne1, nullptr);
            auto vcp = load_f32_scaled(bn(il, "attn_v_conv_proj.weight"), &awq_v[il], false, ne0, ne1);
            emit_quant_mat(bn(il, "attn_v_conv_proj.weight"), GGML_TYPE_F16, vcp, ne0, ne1, nullptr);
        }

        // Clips, convs, biases, queries (F32)
        const char * f32_names[] = {
            "attn_q_clip.weight", "attn_rel_bias.weight", "attn_rel_clip.weight",
            "attn_k_conv.weight", "attn_v_conv.weight", "attn_post_conv.weight",
            "ffn_post_conv.weight", "ffn_res_query.weight"
        };
        for (const char * fn : f32_names) {
            auto w = load_f32_scaled(bn(il, fn), nullptr, false, ne0, ne1);
            const auto & st = src_map[bn(il, fn)];
            emit_res(bn(il, fn), GGML_TYPE_F32, st.ne[0], st.ne[1], st.ne[2], st.ne[3], w.data(), w.size() * 4);
        }
        if (il > 0) {
            auto w = load_f32_scaled(bn(il, "attn_res_query.weight"), nullptr, false, ne0, ne1);
            const auto & st = src_map[bn(il, "attn_res_query.weight")];
            emit_res(bn(il, "attn_res_query.weight"), GGML_TYPE_F32, st.ne[0], st.ne[1], st.ne[2], st.ne[3], w.data(), w.size() * 4);
        }

        // FFN norm (AWQ 1/s folded!)
        {
            auto w = load_f32_scaled(bn(il, "ffn_norm.weight"), &awq_f[il], true, ne0, ne1);
            emit_res(bn(il, "ffn_norm.weight"), GGML_TYPE_F32, ne0, ne1, 1, 1, w.data(), w.size() * 4);
        }

        // Remapped router (surviving experts [0..N_e-1], AWQ-scaled!) + remapped probs_b
        {
            const auto & pl = plans[il];
            auto full_r = load_f32_scaled(bn(il, "ffn_gate_inp.weight"), &awq_f[il], false, ne0, ne1);
            std::vector<float> pruned_r((size_t) pl.n_keep * 2304);
            for (int k = 0; k < pl.n_keep; ++k) {
                memcpy(pruned_r.data() + (size_t) k * 2304, full_r.data() + (size_t) pl.surv_orig[k] * 2304, 2304 * 4);
            }
            emit_quant_mat(bn(il, "ffn_gate_inp.weight"), router_dt, pruned_r, 2304, pl.n_keep, &im_f);

            std::vector<float> pruned_b(pl.n_keep, 0.0f);
            if (src_map.count(bn(il, "exp_probs_b.bias"))) {
                auto full_b = load_f32_scaled(bn(il, "exp_probs_b.bias"), nullptr, false, ne0, ne1);
                for (int k = 0; k < pl.n_keep; ++k) pruned_b[k] = full_b[pl.surv_orig[k]];
            }
            emit_res(bn(il, "exp_probs_b.bias"), GGML_TYPE_F32, pl.n_keep, 1, 1, 1, pruned_b.data(), pruned_b.size() * 4);
        }

        // Loop controls (Core layers: Q8_0 for ctrl_down/gain/forget, F32 for msg_query)
        if (is_core) {
            auto mq = load_f32_scaled(bn(il, "loop_msg_query.weight"), nullptr, false, ne0, ne1);
            const auto & st = src_map[bn(il, "loop_msg_query.weight")];
            emit_res(bn(il, "loop_msg_query.weight"), GGML_TYPE_F32, st.ne[0], st.ne[1], st.ne[2], st.ne[3], mq.data(), mq.size() * 4);
            for (int c = 0; c < 4; ++c) {
                const std::string pfx = std::string("loop_") + ctrl_names[c] + "_ctrl_";
                for (const char * sub : {"down.weight", "gain.weight", "forget.weight"}) {
                    auto w = load_f32_scaled(bn(il, pfx + sub), nullptr, false, ne0, ne1);
                    emit_quant_mat(bn(il, pfx + sub), GGML_TYPE_Q8_0, w, ne0, ne1, nullptr);
                }
            }
        }
    }
    hdr.res_size = inkpack::align_up(res_cursor, inkpack::PAGE_ALIGN);
    fprintf(stderr, "pack: RESIDENT_DENSE = %.2f MiB (%zu tensors) in %.2f s\n",
            hdr.res_size / 1048576.0, tdir.size(), now_s() - t0);

    // -------------------------------------------------------------- Region 2: MOE_BANK (streaming, <250 MiB RAM!)
    hdr.moe_off = hdr.res_off + hdr.res_size;
    uint64_t moe_cursor = 0;
    inkpack::EmapSection emap;
    for (int ip = 0; ip < 24; ++ip)
        for (int e = 0; e < 128; ++e) emap.orig_id[ip][e] = -1;

    bool checked_q2_exact = false;
    int total_surv = 0;
    const double t_moe0 = now_s();

    for (int ip = 0; ip < 24; ++ip) {
        const auto & pl = plans[ip];
        const int n_keep = pl.n_keep;
        total_surv += n_keep;
        const inkpack::MoeDtype gu_dt = parse_moe_dtype(gu_dt_str, ip);
        const inkpack::MoeDtype dn_dt = parse_moe_dtype(dn_dt_str, ip);

        hdr.n_experts[ip] = (uint16_t) n_keep;
        hdr.gu_dtype[ip]  = (uint8_t) gu_dt;
        hdr.dn_dtype[ip]  = (uint8_t) dn_dt;
        hdr.gu_stride[ip] = inkpack::align_up(inkpack::moe_expert_bytes(gu_dt, 2304, 2 * target_n_ff), inkpack::TENSOR_ALIGN);
        hdr.dn_stride[ip] = inkpack::align_up(inkpack::moe_expert_bytes(dn_dt, target_n_ff, 2304), inkpack::TENSOR_ALIGN);

        for (int k = 0; k < n_keep; ++k) emap.orig_id[ip][k] = (int16_t) pl.surv_orig[k];

        // Load expert scales (default 1.0f on L20..23)
        std::vector<float> gu_sc(128, 1.0f), dn_sc(128, 1.0f);
        int64_t ne0, ne1;
        if (src_map.count(bn(ip, "ffn_gate_up_exps.scale"))) gu_sc = load_f32_scaled(bn(ip, "ffn_gate_up_exps.scale"), nullptr, false, ne0, ne1);
        if (src_map.count(bn(ip, "ffn_down_exps.scale")))    dn_sc = load_f32_scaled(bn(ip, "ffn_down_exps.scale"), nullptr, false, ne0, ne1);

        const SrcTensor & st_gu = src_map[bn(ip, "ffn_gate_up_exps.weight")];
        const SrcTensor & st_dn = src_map[bn(ip, "ffn_down_exps.weight")];
        const size_t src_gu_bytes = ggml_row_size(st_gu.type, 2304) * 2304;
        const size_t src_dn_bytes = ggml_row_size(st_dn.type, 1152) * 2304;

        // Pre-compute layer-average x_sq & h_sq for smoothing per-expert importance
        std::vector<float> layer_x_avg(2304, 1.0f), layer_h_avg(1152, 1.0f);
        {
            const double inv_xc = 1.0 / std::max<uint64_t>(1, cal.ffn_in_cnt[ip]);
            for (int c = 0; c < 2304; ++c) layer_x_avg[c] = (float)(cal.ffn_in_sq[(size_t) ip * 2304 + c] * inv_xc);
            double hsum[1152] = {};
            uint64_t hcnt = 0;
            for (int e = 0; e < 128; ++e) {
                hcnt += cal.exp_count[(size_t) ip * 128 + e];
                const float * eh = &cal.exp_h_sq[((size_t) ip * 128 + e) * 1152];
                for (int c = 0; c < 1152; ++c) hsum[c] += eh[c];
            }
            const double inv_hc = 1.0 / std::max<uint64_t>(1, hcnt);
            for (int c = 0; c < 1152; ++c) layer_h_avg[c] = (float)(hsum[c] * inv_hc);
        }

        // Reserve file offsets for this layer's gate_up and down banks
        moe_cursor = inkpack::align_up(moe_cursor, inkpack::TENSOR_ALIGN);
        hdr.gu_off[ip] = moe_cursor;
        moe_cursor += (uint64_t) n_keep * hdr.gu_stride[ip];
        moe_cursor = inkpack::align_up(moe_cursor, inkpack::TENSOR_ALIGN);
        hdr.dn_off[ip] = moe_cursor;
        moe_cursor += (uint64_t) n_keep * hdr.dn_stride[ip];

        // Parallel repack of the n_keep experts in this layer (each thread uses ~24 MiB RAM!)
        std::atomic<int> next_k{0};
        const size_t gu_row_b = inkpack::moe_row_bytes(gu_dt, 2304);
        const size_t dn_row_b = inkpack::moe_row_bytes(dn_dt, target_n_ff);
        const auto & s_f = awq_f[ip];

        auto worker = [&]() {
            std::vector<uint8_t> raw_gu(src_gu_bytes), raw_dn(src_dn_bytes);
            std::vector<float> f_gu(2304 * 2304), f_dn(2304 * 1152);
            std::vector<uint8_t> out_gu(hdr.gu_stride[ip]), out_dn(hdr.dn_stride[ip]);
            std::vector<float> imp_x(2304), imp_h(1152), imp_h_kept(target_n_ff), dn_row_buf(target_n_ff);
            std::vector<int> keep_n(target_n_ff);

            for (;;) {
                const int k = next_k.fetch_add(1);
                if (k >= n_keep) break;
                const int orig_e = pl.surv_orig[k];
                const uint64_t ec = std::max<uint64_t>(1, cal.exp_count[(size_t) ip * 128 + orig_e]);
                const float gsc = gu_sc[orig_e];
                const float dsc = dn_sc[orig_e];

                if (!pread_all(fd_in, raw_gu.data(), src_gu_bytes, st_gu.foff + (uint64_t) orig_e * src_gu_bytes)) abort();
                if (!pread_all(fd_in, raw_dn.data(), src_dn_bytes, st_dn.foff + (uint64_t) orig_e * src_dn_bytes)) abort();

                // Optional per-expert structured hidden-neuron pruning (1152 -> target_n_ff)
                bool dn_dequantized = false;
                if (target_n_ff < 1152) {
                    ggml_get_type_traits(st_dn.type)->to_float(raw_dn.data(), f_dn.data(), 2304LL * 1152LL);
                    dn_dequantized = true;
                    const float * ex_h = &cal.exp_h_sq[((size_t) ip * 128 + orig_e) * 1152];
                    float n_score[1152];
                    int n_ord[1152];
                    double col_sq[1152] = {};
                    for (int r = 0; r < 2304; ++r) {
                        const float * dr = f_dn.data() + (size_t) r * 1152;
                        for (int c = 0; c < 1152; ++c) col_sq[c] += (double) dr[c] * (double) dr[c];
                    }
                    for (int c = 0; c < 1152; ++c) {
                        n_ord[c] = c;
                        n_score[c] = sqrtf((float)(ex_h[c] / (float) ec + 0.01f * layer_h_avg[c])) * (float) sqrt(col_sq[c]);
                    }
                    std::nth_element(n_ord, n_ord + target_n_ff, n_ord + 1152, [&](int a, int b) { return n_score[a] > n_score[b]; });
                    keep_n.assign(n_ord, n_ord + target_n_ff);
                    std::sort(keep_n.begin(), keep_n.end());
                } else {
                    for (int j = 0; j < 1152; ++j) keep_n[j] = j;
                }

                // --- 1. gate_up: dequant -> fold gu_scale & AWQ -> pair-interleave [g_r, u_r] -> quantize INK_Q2L
                ggml_get_type_traits(st_gu.type)->to_float(raw_gu.data(), f_gu.data(), 2304LL * 2304LL);

                const float * ex_x = &cal.exp_x_sq[((size_t) ip * 128 + orig_e) * 2304];
                for (int c = 0; c < 2304; ++c) {
                    const float sj = s_f[c];
                    imp_x[c] = (ex_x[c] / (float) ec + 0.20f * layer_x_avg[c]) / (sj * sj);
                }
                normalize_clamp_imp(imp_x.data(), 2304, 0.25f, 16.0f);

                memset(out_gu.data(), 0, out_gu.size());
                for (int j = 0; j < target_n_ff; ++j) {
                    const int r = keep_n[j];
                    // Gate row r -> output row 2*j
                    float * g_row = f_gu.data() + (size_t) r * 2304;
                    for (int c = 0; c < 2304; ++c) g_row[c] *= (gsc * s_f[c]);
                    quantize_q2l_row(gu_dt, g_row, imp_x.data(), 2304, out_gu.data() + (size_t)(2 * j) * gu_row_b);
                    // Up row (1152 + r) -> output row 2*j + 1
                    float * u_row = f_gu.data() + (size_t)(1152 + r) * 2304;
                    for (int c = 0; c < 2304; ++c) u_row[c] *= (gsc * s_f[c]);
                    quantize_q2l_row(gu_dt, u_row, imp_x.data(), 2304, out_gu.data() + (size_t)(2 * j + 1) * gu_row_b);
                }
                if (ip == 0 && k == 0) {
                    std::vector<float> dec(2304);
                    double num = 0, den = 0;
                    float mx_gu = 0.0f;
                    for (int j = 0; j < std::min(64, target_n_ff); ++j) {
                        const int r = keep_n[j];
                        if (gu_dt == inkpack::DTYPE_Q2L64)
                            inkpack::dequantize_q2l64_row((const inkpack::blk_q2l64 *)(out_gu.data() + (size_t)(2 * j) * gu_row_b), 2304, dec.data());
                        else
                            inkpack::dequantize_q2l128_row((const inkpack::blk_q2l128 *)(out_gu.data() + (size_t)(2 * j) * gu_row_b), 2304, dec.data());
                        const float * g_row = f_gu.data() + (size_t) r * 2304;
                        for (int c = 0; c < 2304; ++c) {
                            mx_gu = std::max(mx_gu, fabsf(g_row[c]));
                            double e = dec[c] - g_row[c]; num += e*e; den += (double)g_row[c]*g_row[c];
                        }
                    }
                    fprintf(stderr, "pack: L00 e%d gate_up (%s, gsc=%.3e, dsc=%.3e, max_gu=%.3e) round-trip rel_rmse = %.4f\n",
                            orig_e, gu_dt == inkpack::DTYPE_Q2L64 ? "Q2L64" : "Q2L128", gsc, dsc, mx_gu, sqrt(num / std::max(den, 1e-30)));
                }
                if (!pwrite_all(fd_out, out_gu.data(), out_gu.size(), hdr.moe_off + hdr.gu_off[ip] + (uint64_t) k * hdr.gu_stride[ip])) abort();

                // --- 2. down: bit-exact fast path if Q2_0 -> Q2L64 & full n_ff=1152, else weighted quantize
                memset(out_dn.data(), 0, out_dn.size());
                if (target_n_ff == 1152 && st_dn.type == GGML_TYPE_Q2_0 && dn_dt == inkpack::DTYPE_Q2L64) {
                    convert_q2_0_expert_to_q2l64(raw_dn.data(), 2304, 1152, dsc, out_dn.data());
                    if (!checked_q2_exact && k == 0) {
                        checked_q2_exact = true;
                        ggml_get_type_traits(st_dn.type)->to_float(raw_dn.data(), f_dn.data(), 2304LL * 1152LL);
                        std::vector<float> dec(1152);
                        float mx = 0.0f, mx_dn = 0.0f;
                        for (int r = 0; r < 2304; ++r) {
                            inkpack::dequantize_q2l64_row((const inkpack::blk_q2l64 *)(out_dn.data() + (size_t) r * dn_row_b), 1152, dec.data());
                            for (int c = 0; c < 1152; ++c) {
                                const float ref = f_dn[(size_t) r * 1152 + c] * dsc;
                                mx_dn = std::max(mx_dn, fabsf(ref));
                                mx = std::max(mx, fabsf(dec[c] - ref));
                            }
                        }
                        fprintf(stderr, "pack: Q2_0 -> INK_Q2L64 exact self-check L%02d e%d: max_abs_err = %.2e (max_dn=%.3e) %s\n",
                                ip, orig_e, mx, mx_dn, mx < std::max(5e-3f, mx_dn * 5e-3f) ? "PASS" : "FAIL");
                        if (mx >= std::max(5e-3f, mx_dn * 5e-3f)) abort();
                    }
                } else {
                    if (!dn_dequantized) ggml_get_type_traits(st_dn.type)->to_float(raw_dn.data(), f_dn.data(), 2304LL * 1152LL);
                    const float * ex_h = &cal.exp_h_sq[((size_t) ip * 128 + orig_e) * 1152];
                    for (int c = 0; c < 1152; ++c) imp_h[c] = ex_h[c] / (float) ec + 0.20f * layer_h_avg[c];
                    for (int j = 0; j < target_n_ff; ++j) imp_h_kept[j] = imp_h[keep_n[j]];
                    normalize_clamp_imp(imp_h_kept.data(), target_n_ff, 0.25f, 16.0f);
                    for (int r = 0; r < 2304; ++r) {
                        const float * d_row = f_dn.data() + (size_t) r * 1152;
                        for (int j = 0; j < target_n_ff; ++j) dn_row_buf[j] = d_row[keep_n[j]] * dsc;
                        quantize_q2l_row(dn_dt, dn_row_buf.data(), imp_h_kept.data(), target_n_ff, out_dn.data() + (size_t) r * dn_row_b);
                    }
                }
                if (!pwrite_all(fd_out, out_dn.data(), out_dn.size(), hdr.moe_off + hdr.dn_off[ip] + (uint64_t) k * hdr.dn_stride[ip])) abort();
            }
        };

        std::vector<std::thread> th;
        for (int t = 0; t < n_threads; ++t) th.emplace_back(worker);
        for (auto & x : th) x.join();
        fprintf(stderr, "pack: L%02d %3d/128 experts (retE %.1f%%, gu=%s, dn=%s) [%.1f s]\n",
                ip, n_keep, 100.0 * pl.retained_energy,
                gu_dt == inkpack::DTYPE_Q2L64 ? "Q2L64" : "Q2L128",
                dn_dt == inkpack::DTYPE_Q2L64 ? "Q2L64" : "Q2L128",
                now_s() - t_moe0);
    }
    hdr.moe_size = inkpack::align_up(moe_cursor, inkpack::PAGE_ALIGN);
    fprintf(stderr, "pack: MOE_BANK = %.2f MiB (%d experts) in %.2f s\n",
            hdr.moe_size / 1048576.0, total_surv, now_s() - t_moe0);

    // -------------------------------------------------------------- Region 3: LM_HEAD (streamed in chunks of 8192 rows!)
    hdr.lm_off       = hdr.moe_off + hdr.moe_size;
    hdr.lm_ggml_type = (uint32_t) lm_dt;
    hdr.lm_row_bytes = (uint32_t) ggml_row_size(lm_dt, 2304);
    {
        const double t_lm0 = now_s();
        const SrcTensor & st_lm = src_map["output.weight"];
        const size_t src_row = ggml_row_size(st_lm.type, 2304);
        const int64_t nrows  = st_lm.ne[1];
        auto im_lm = compute_imatrix(cal.out_in_sq.data(), cal.out_in_cnt, &awq_o, 2304);
        const int64_t blk_rows = 8192;
        std::vector<uint8_t> raw_chunk((size_t) blk_rows * src_row);
        std::vector<float>   f_chunk((size_t) blk_rows * 2304);
        std::vector<uint8_t> q_chunk((size_t) blk_rows * hdr.lm_row_bytes);
        for (int64_t r0 = 0; r0 < nrows; r0 += blk_rows) {
            const int64_t nr = std::min(blk_rows, nrows - r0);
            if (!pread_all(fd_in, raw_chunk.data(), (size_t) nr * src_row, st_lm.foff + (uint64_t) r0 * src_row)) abort();
            ggml_get_type_traits(st_lm.type)->to_float(raw_chunk.data(), f_chunk.data(), nr * 2304LL);
            scale_cols(f_chunk, nr, 2304, awq_o);
            quantize_matrix_mt(lm_dt, f_chunk.data(), q_chunk.data(), nr, 2304, lm_imatrix ? im_lm.data() : nullptr, n_threads);
            if (!pwrite_all(fd_out, q_chunk.data(), (size_t) nr * hdr.lm_row_bytes, hdr.lm_off + (uint64_t) r0 * hdr.lm_row_bytes)) abort();
        }
        hdr.lm_size = inkpack::align_up((uint64_t) nrows * hdr.lm_row_bytes, inkpack::PAGE_ALIGN);
        fprintf(stderr, "pack: LM_HEAD (%s) = %.2f MiB in %.2f s\n", ggml_type_name(lm_dt), hdr.lm_size / 1048576.0, now_s() - t_lm0);
    }

    // -------------------------------------------------------------- Region 4: TOKEN_EMBD (verbatim streaming copy)
    hdr.emb_off = hdr.lm_off + hdr.lm_size;
    {
        const SrcTensor & st_emb = src_map["token_embd.weight"];
        hdr.emb_ggml_type = (uint32_t) st_emb.type;
        hdr.emb_row_bytes = (uint32_t) ggml_row_size(st_emb.type, st_emb.ne[0]);
        const size_t buf_sz = 4u << 20;
        std::vector<uint8_t> buf(buf_sz);
        size_t done = 0;
        while (done < st_emb.nbytes) {
            const size_t n = std::min(buf_sz, st_emb.nbytes - done);
            if (!pread_all(fd_in, buf.data(), n, st_emb.foff + done)) abort();
            if (!pwrite_all(fd_out, buf.data(), n, hdr.emb_off + done)) abort();
            done += n;
        }
        hdr.emb_size = inkpack::align_up(st_emb.nbytes, inkpack::PAGE_ALIGN);
        fprintf(stderr, "pack: TOKEN_EMBD (%s) = %.2f MiB (mmap page-cached, 0 wired RAM)\n",
                ggml_type_name(st_emb.type), hdr.emb_size / 1048576.0);
    }

    // -------------------------------------------------------------- Region 5: Extensible Sections (EMAP)
    uint64_t sec_cursor = hdr.emb_off + hdr.emb_size;
    std::vector<inkpack::SectionEntry> sdir;
    {
        inkpack::SectionEntry se = {};
        se.tag  = inkpack::TAG_EMAP;
        se.flags = 0;
        se.off  = sec_cursor;
        se.size = sizeof(emap);
        if (!pwrite_all(fd_out, &emap, sizeof(emap), se.off)) abort();
        sec_cursor = inkpack::align_up(sec_cursor + sizeof(emap), inkpack::PAGE_ALIGN);
        sdir.push_back(se);
    }

    // Write tensor directory + section directory + header
    hdr.n_tensors  = (uint32_t) tdir.size();
    hdr.sec_dir_off = inkpack::align_up(hdr.tensor_dir_off + (uint64_t) tdir.size() * sizeof(inkpack::TensorEntry), 64);
    hdr.n_sections = (uint32_t) sdir.size();
    hdr.total_file_bytes = sec_cursor;

    if (hdr.sec_dir_off + 64u * sizeof(inkpack::SectionEntry) > DIR_RESERVED_END) {
        fprintf(stderr, "pack: directory overflow (%llu > %llu)\n",
                (unsigned long long)(hdr.sec_dir_off + 64u * sizeof(inkpack::SectionEntry)),
                (unsigned long long) DIR_RESERVED_END);
        return 1;
    }
    if (ftruncate(fd_out, (off_t) hdr.total_file_bytes) != 0) { fprintf(stderr, "pack: ftruncate failed\n"); return 1; }
    if (!pwrite_all(fd_out, tdir.data(), tdir.size() * sizeof(inkpack::TensorEntry), hdr.tensor_dir_off)) return 1;
    if (!pwrite_all(fd_out, sdir.data(), sdir.size() * sizeof(inkpack::SectionEntry), hdr.sec_dir_off)) return 1;
    if (!pwrite_all(fd_out, &hdr, sizeof(hdr), 0)) return 1;

    close(fd_out);
    close(fd_in);
    gguf_free(g);
    ggml_free(meta);

    const double wired_gib = (hdr.res_size + hdr.moe_size + hdr.lm_size) / 1073741824.0;
    const double file_gib  = hdr.total_file_bytes / 1073741824.0;
    fprintf(stderr, "pack: DONE %s in %.2f s | wired RAM = %.3f GiB (res %.1f + moe %.1f + lm %.1f MiB) | file = %.3f GiB (+emb %.1f MiB)\n",
            out_path.c_str(), now_s() - t0, wired_gib,
            hdr.res_size / 1048576.0, hdr.moe_size / 1048576.0, hdr.lm_size / 1048576.0,
            file_gib, hdr.emb_size / 1048576.0);
    return 0;
}

// ------------------------------------------------------------------ Subcommand 4: attach
static uint32_t parse_tag4(const char * s) {
    if (strlen(s) != 4) { fprintf(stderr, "attach: TAG must be 4 chars (SHRT/VCFG/DRFT/EMAP)\n"); exit(1); }
    return (uint32_t)(uint8_t)s[0] | ((uint32_t)(uint8_t)s[1] << 8) |
           ((uint32_t)(uint8_t)s[2] << 16) | ((uint32_t)(uint8_t)s[3] << 24);
}

static int cmd_attach(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: ink-repack attach MODEL.inkpack TAG PAYLOAD.bin\n");
        return 1;
    }
    const std::string pack_path = argv[2];
    const uint32_t tag = parse_tag4(argv[3]);
    const std::string pay_path = argv[4];

    FILE * pf = fopen(pay_path.c_str(), "rb");
    if (!pf) { fprintf(stderr, "attach: cannot open %s\n", pay_path.c_str()); return 1; }
    fseek(pf, 0, SEEK_END);
    const size_t pay_sz = (size_t) ftell(pf);
    fseek(pf, 0, SEEK_SET);
    std::vector<uint8_t> payload(pay_sz);
    if (pay_sz > 0 && fread(payload.data(), 1, pay_sz, pf) != pay_sz) { fclose(pf); return 1; }
    fclose(pf);

    int fd = open(pack_path.c_str(), O_RDWR);
    if (fd < 0) { fprintf(stderr, "attach: cannot open %s\n", pack_path.c_str()); return 1; }
    inkpack::InkPackHeader hdr = {};
    if (!pread_all(fd, &hdr, sizeof(hdr), 0) || hdr.magic != inkpack::MAGIC) {
        fprintf(stderr, "attach: invalid .inkpack header\n"); close(fd); return 1;
    }
    std::vector<inkpack::SectionEntry> sdir(hdr.n_sections);
    if (hdr.n_sections > 0 && !pread_all(fd, sdir.data(), sdir.size() * sizeof(inkpack::SectionEntry), hdr.sec_dir_off)) {
        close(fd); return 1;
    }

    int idx = -1;
    for (size_t i = 0; i < sdir.size(); ++i) if (sdir[i].tag == tag) { idx = (int) i; break; }

    uint64_t write_off = 0;
    if (idx >= 0 && inkpack::align_up(pay_sz, inkpack::PAGE_ALIGN) <= inkpack::align_up(sdir[idx].size, inkpack::PAGE_ALIGN)) {
        write_off = sdir[idx].off;
        sdir[idx].size = pay_sz;
    } else {
        write_off = inkpack::align_up(hdr.total_file_bytes, inkpack::PAGE_ALIGN);
        inkpack::SectionEntry se = {tag, 0, write_off, pay_sz};
        if (idx >= 0) sdir[idx] = se;
        else {
            if (sdir.size() >= 64) { fprintf(stderr, "attach: section table full (64)\n"); close(fd); return 1; }
            sdir.push_back(se);
            hdr.n_sections = (uint32_t) sdir.size();
        }
        hdr.total_file_bytes = inkpack::align_up(write_off + pay_sz, inkpack::PAGE_ALIGN);
        if (ftruncate(fd, (off_t) hdr.total_file_bytes) != 0) { close(fd); return 1; }
    }
    if (pay_sz > 0 && !pwrite_all(fd, payload.data(), pay_sz, write_off)) { close(fd); return 1; }
    if (!pwrite_all(fd, sdir.data(), sdir.size() * sizeof(inkpack::SectionEntry), hdr.sec_dir_off)) { close(fd); return 1; }
    if (!pwrite_all(fd, &hdr, sizeof(hdr), 0)) { close(fd); return 1; }
    close(fd);
    fprintf(stderr, "attach: wrote section '%s' (%zu B at off %llu) -> %s (total %.3f GiB)\n",
            argv[3], pay_sz, (unsigned long long) write_off, pack_path.c_str(), hdr.total_file_bytes / 1073741824.0);
    return 0;
}

// ------------------------------------------------------------------ Subcommand 5: verify-moe
// Fast (~3s on M1) diagnostic separating:
//   (A) Static expert pruning error (GGUF-EMAP vs GGUF-Full)
//   (B) Exact PACK.inkpack bytes error (router + AWQ + gate_up + down read back from disk)
//   (C) gate_up vs down error split, plus candidate zero-LUT quantizer ablations (Q2L128/Q2L64/Q2K128/Q2L32/Q3L64)
static inline float vm_situ(float g, float u, float beta, float lambda) {
    return beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g))) * lambda * tanhf(u / lambda);
}

// Simulate zero-LUT linear N-bit block quantization (n_levels = 4 for 2-bit, 8 for 3-bit) with block size B
static void sim_quant_linear_row(const float * src, int n, int B, int n_levels, float * dst) {
    const float inv_max = 1.0f / (float)(n_levels - 1);
    for (int i = 0; i < n; i += B) {
        float mn = src[i], mx = src[i];
        for (int j = 1; j < B; ++j) {
            if (src[i + j] < mn) mn = src[i + j];
            if (src[i + j] > mx) mx = src[i + j];
        }
        float d = (mx - mn) * inv_max;
        float m = mn;
        if (d > 1e-30f) {
            for (int it = 0; it < 2; ++it) {
                double sq = 0, sq2 = 0, sw = 0, sqw = 0;
                const float inv_d = 1.0f / d;
                for (int j = 0; j < B; ++j) {
                    int q = (int) lrintf((src[i + j] - m) * inv_d);
                    if (q < 0) q = 0; else if (q >= n_levels) q = n_levels - 1;
                    sq += q; sq2 += (double)q * q; sw += src[i + j]; sqw += (double)q * src[i + j];
                }
                double det = (double)B * sq2 - sq * sq;
                if (det > 1e-12) {
                    float nd = (float)(((double)B * sqw - sq * sw) / det);
                    float nm = (float)((sw - nd * sq) / (double)B);
                    if (nd > 1e-30f) { d = nd; m = nm; }
                }
            }
        }
        const float dh = inkpack::fp16_bits_to_f32(inkpack::f32_to_fp16_bits(d));
        const float mh = inkpack::fp16_bits_to_f32(inkpack::f32_to_fp16_bits(m));
        const float inv_dh = dh > 1e-30f ? 1.0f / dh : 0.0f;
        for (int j = 0; j < B; ++j) {
            int q = dh > 1e-30f ? (int) lrintf((src[i + j] - mh) * inv_dh) : 0;
            if (q < 0) q = 0; else if (q >= n_levels) q = n_levels - 1;
            dst[i + j] = dh * (float) q + mh;
        }
    }
}

// Simulate zero-LUT Q2K128 (40 B / 128 w = 2.50 bpw): FP16 superblock (D, M) + 4x 4-bit (sc, mn) sub-scales per 32 weights
static void sim_quant_q2k128_row(const float * src, int n, float * dst) {
    for (int i = 0; i < n; i += 128) {
        float sub_d[4], sub_m[4];
        float max_d = 0.0f, max_neg_m = 0.0f;
        for (int s = 0; s < 4; ++s) {
            const float * p = src + i + s * 32;
            float mn = p[0], mx = p[0];
            for (int j = 1; j < 32; ++j) { if (p[j] < mn) mn = p[j]; if (p[j] > mx) mx = p[j]; }
            sub_d[s] = (mx - mn) / 3.0f;
            sub_m[s] = -mn; // store -min >= 0 (if mn > 0, clamp to 0 and let d cover)
            if (sub_m[s] < 0.0f) { sub_m[s] = 0.0f; sub_d[s] = mx / 3.0f; }
            if (sub_d[s] > max_d) max_d = sub_d[s];
            if (sub_m[s] > max_neg_m) max_neg_m = sub_m[s];
        }
        const float D = inkpack::fp16_bits_to_f32(inkpack::f32_to_fp16_bits(max_d / 15.0f));
        const float M = inkpack::fp16_bits_to_f32(inkpack::f32_to_fp16_bits(max_neg_m / 15.0f));
        for (int s = 0; s < 4; ++s) {
            int qs_d = D > 1e-30f ? std::min(15, std::max(0, (int) lrintf(sub_d[s] / D))) : 0;
            int qs_m = M > 1e-30f ? std::min(15, std::max(0, (int) lrintf(sub_m[s] / M))) : 0;
            const float dl = D * (float) qs_d;
            const float ml = -M * (float) qs_m;
            const float inv_dl = dl > 1e-30f ? 1.0f / dl : 0.0f;
            const float * p = src + i + s * 32;
            float * o = dst + i + s * 32;
            for (int j = 0; j < 32; ++j) {
                int q = dl > 1e-30f ? std::min(3, std::max(0, (int) lrintf((p[j] - ml) * inv_dl))) : 0;
                o[j] = dl * (float) q + ml;
            }
        }
    }
}

static int cmd_verify_moe(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: ink-repack verify-moe MODEL.gguf CALIB.bin PACK.inkpack [--tokens 16]\n");
        return 1;
    }
    const std::string gguf_path  = argv[2];
    const std::string calib_path = argv[3];
    const std::string pack_path  = argv[4];
    int n_tok = 16;
    for (int i = 5; i < argc; ++i) {
        if (!strcmp(argv[i], "--tokens") && i + 1 < argc) n_tok = atoi(argv[++i]);
    }

    ink::CalibData cal;
    if (!cal.load(calib_path)) { fprintf(stderr, "verify-moe: failed to load %s\n", calib_path.c_str()); return 1; }

    // Open GGUF
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * g = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!g) { fprintf(stderr, "verify-moe: cannot open gguf %s\n", gguf_path.c_str()); return 1; }
    const uint64_t data_off = (uint64_t) gguf_get_data_offset(g);
    int fd_in = open(gguf_path.c_str(), O_RDONLY);
    if (fd_in < 0) return 1;

    auto gf32 = [&](const char * k) { int id = gguf_find_key(g, k); return id >= 0 ? gguf_get_val_f32(g, id) : 0.0f; };
    const float situ_beta   = gf32("inkling2_loop.activation.situ_beta");
    const float situ_lambda = gf32("inkling2_loop.activation.situ_linear_beta");
    const float w_scale     = gf32("inkling2_loop.expert_weights_scale");

    std::map<std::string, SrcTensor> src_map;
    for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        SrcTensor st;
        st.name = t->name; st.type = t->type;
        for (int d = 0; d < 4; ++d) st.ne[d] = t->ne[d];
        st.foff = data_off + (uint64_t) gguf_get_tensor_offset(g, gguf_find_tensor(g, t->name));
        st.nbytes = ggml_nbytes(t);
        src_map[t->name] = st;
    }

    // Open PACK.inkpack
    int fd_pk = open(pack_path.c_str(), O_RDONLY);
    if (fd_pk < 0) { fprintf(stderr, "verify-moe: cannot open pack %s\n", pack_path.c_str()); return 1; }
    inkpack::InkPackHeader hdr = {};
    if (!pread_all(fd_pk, &hdr, sizeof(hdr), 0) || hdr.magic != inkpack::MAGIC) {
        fprintf(stderr, "verify-moe: invalid pack header\n"); return 1;
    }
    std::vector<inkpack::TensorEntry> tdir(hdr.n_tensors);
    if (!pread_all(fd_pk, tdir.data(), tdir.size() * sizeof(inkpack::TensorEntry), hdr.tensor_dir_off)) return 1;
    std::map<std::string, inkpack::TensorEntry> pmap;
    for (const auto & te : tdir) pmap[te.name] = te;

    std::vector<inkpack::SectionEntry> sdir(hdr.n_sections);
    if (hdr.n_sections > 0 && !pread_all(fd_pk, sdir.data(), sdir.size() * sizeof(inkpack::SectionEntry), hdr.sec_dir_off)) return 1;
    inkpack::EmapSection emap = {};
    bool has_emap = false;
    for (const auto & se : sdir) {
        if (se.tag == inkpack::TAG_EMAP && se.size >= sizeof(inkpack::EmapSection)) {
            has_emap = pread_all(fd_pk, &emap, sizeof(emap), se.off);
            break;
        }
    }
    if (!has_emap) { fprintf(stderr, "verify-moe: PACK has no EMAP section!\n"); return 1; }

    fprintf(stderr, "verify-moe: PACK n_ff=%u situ=(%.2f, %.2f) w_scale=%.4f tokens=%d\n",
            hdr.n_ff, situ_beta, situ_lambda, w_scale, n_tok);

    const int n_ff = (int) hdr.n_ff;
    const int test_layers[] = {0, 5, 7, 9};
    for (int ip : test_layers) {
        const int ne_keep = (int) hdr.n_experts[ip];
        std::vector<int> surv(ne_keep);
        std::vector<int> orig_to_k(128, -1);
        for (int k = 0; k < ne_keep; ++k) {
            surv[k] = emap.orig_id[ip][k];
            if (surv[k] >= 0 && surv[k] < 128) orig_to_k[surv[k]] = k;
        }

        // Load ffn_norm from GGUF & PACK to recover exact AWQ s_f stored in PACK
        auto load_gguf_f32 = [&](const std::string & name) {
            const auto & st = src_map[name];
            std::vector<float> v;
            dequant_tensor_f32(fd_in, st.foff, st.nbytes, st.type, st.ne[0]*st.ne[1]*st.ne[2]*st.ne[3], v);
            return v;
        };
        auto load_pack_f32 = [&](const std::string & name) {
            const auto & te = pmap[name];
            std::vector<float> v;
            dequant_tensor_f32(fd_pk, hdr.res_off + te.off, te.nbytes, (ggml_type) te.ggml_type,
                               te.ne[0]*te.ne[1]*te.ne[2]*te.ne[3], v);
            return v;
        };

        auto norm_g = load_gguf_f32(bn(ip, "ffn_norm.weight"));
        auto norm_p = load_pack_f32(bn(ip, "ffn_norm.weight"));
        std::vector<float> s_f(2304, 1.0f);
        float sf_min = 1e9f, sf_max = 0.0f;
        for (int c = 0; c < 2304; ++c) {
            s_f[c] = fabsf(norm_p[c]) > 1e-12f ? (norm_g[c] / norm_p[c]) : 1.0f;
            sf_min = std::min(sf_min, s_f[c]); sf_max = std::max(sf_max, s_f[c]);
        }

        // Synthesize N_TOK RMS-matched input vectors from calib ffn_in_sq
        std::mt19937 rng(1234 + ip);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> rms_c(2304, 1.0f);
        const double inv_cnt = 1.0 / std::max<uint64_t>(1, cal.ffn_in_cnt[ip]);
        for (int c = 0; c < 2304; ++c) rms_c[c] = sqrtf((float)(cal.ffn_in_sq[(size_t) ip * 2304 + c] * inv_cnt));
        std::vector<std::vector<float>> X(n_tok, std::vector<float>(2304));
        std::vector<std::vector<float>> X_pk(n_tok, std::vector<float>(2304));
        for (int t = 0; t < n_tok; ++t) {
            for (int c = 0; c < 2304; ++c) {
                X[t][c] = nd(rng) * rms_c[c];
                X_pk[t][c] = X[t][c] / s_f[c];
            }
        }

        // Router check: GGUF F32 vs PACK (Q8_0/F16)
        auto r_g = load_gguf_f32(bn(ip, "ffn_gate_inp.weight"));
        auto r_p = load_pack_f32(bn(ip, "ffn_gate_inp.weight"));
        std::vector<float> b_g(128, 0.0f), b_p(ne_keep, 0.0f);
        if (src_map.count(bn(ip, "exp_probs_b.bias"))) b_g = load_gguf_f32(bn(ip, "exp_probs_b.bias"));
        if (pmap.count(bn(ip, "exp_probs_b.bias")))    b_p = load_pack_f32(bn(ip, "exp_probs_b.bias"));

        double r_num = 0, r_den = 0; float r_max = 0;
        int overlap_pk_emap = 0, overlap_emap_full = 0;
        double mass_kept = 0, mass_full = 0;
        std::vector<std::vector<int>> top_full(n_tok, std::vector<int>(8));
        std::vector<std::vector<float>> wt_full(n_tok, std::vector<float>(8));
        std::vector<std::vector<int>> top_emap(n_tok, std::vector<int>(8));
        std::vector<std::vector<float>> wt_emap(n_tok, std::vector<float>(8));
        std::vector<std::vector<int>> top_pk(n_tok, std::vector<int>(8));
        std::vector<std::vector<float>> wt_pk(n_tok, std::vector<float>(8));

        for (int t = 0; t < n_tok; ++t) {
            float lg_g[128], pr_g[128], sl_g[128];
            int ord_g[128];
            for (int e = 0; e < 128; ++e) {
                double s = 0;
                const float * rw = r_g.data() + (size_t) e * 2304;
                for (int c = 0; c < 2304; ++c) s += (double) rw[c] * X[t][c];
                lg_g[e] = (float) s;
                pr_g[e] = 1.0f / (1.0f + expf(-lg_g[e]));
                sl_g[e] = pr_g[e] + b_g[e];
                ord_g[e] = e;
            }
            std::partial_sort(ord_g, ord_g + 8, ord_g + 128, [&](int a, int b){ return sl_g[a] > sl_g[b]; });
            float ws_f = 0;
            for (int k = 0; k < 8; ++k) { top_full[t][k] = ord_g[k]; ws_f += pr_g[ord_g[k]]; mass_full += pr_g[ord_g[k]]; }
            for (int k = 0; k < 8; ++k) {
                wt_full[t][k] = pr_g[ord_g[k]] / (ws_f + 1e-20f) * w_scale;
                if (orig_to_k[ord_g[k]] >= 0) { overlap_emap_full++; mass_kept += pr_g[ord_g[k]]; }
            }

            // GGUF restricted to EMAP
            int ord_m[128];
            for (int k = 0; k < ne_keep; ++k) ord_m[k] = surv[k];
            std::partial_sort(ord_m, ord_m + 8, ord_m + ne_keep, [&](int a, int b){ return sl_g[a] > sl_g[b]; });
            float ws_m = 0;
            for (int k = 0; k < 8; ++k) { top_emap[t][k] = ord_m[k]; ws_m += pr_g[ord_m[k]]; }
            for (int k = 0; k < 8; ++k) wt_emap[t][k] = pr_g[ord_m[k]] / (ws_m + 1e-20f) * w_scale;

            // PACK router
            std::vector<float> pr_p(ne_keep), sl_p(ne_keep);
            std::vector<int> ord_p(ne_keep);
            for (int k = 0; k < ne_keep; ++k) {
                double s = 0;
                const float * rw = r_p.data() + (size_t) k * 2304;
                for (int c = 0; c < 2304; ++c) s += (double) rw[c] * X_pk[t][c];
                float lg = (float) s;
                double diff = lg - lg_g[surv[k]];
                r_num += diff * diff; r_den += (double) lg_g[surv[k]] * lg_g[surv[k]];
                r_max = std::max(r_max, fabsf((float) diff));
                pr_p[k] = 1.0f / (1.0f + expf(-lg));
                sl_p[k] = pr_p[k] + b_p[k];
                ord_p[k] = k;
            }
            std::partial_sort(ord_p.begin(), ord_p.begin() + 8, ord_p.end(), [&](int a, int b){ return sl_p[a] > sl_p[b]; });
            float ws_p = 0;
            for (int k = 0; k < 8; ++k) { top_pk[t][k] = ord_p[k]; ws_p += pr_p[ord_p[k]]; }
            for (int k = 0; k < 8; ++k) wt_pk[t][k] = pr_p[ord_p[k]] / (ws_p + 1e-20f) * w_scale;
            for (int k = 0; k < 8; ++k)
                for (int j = 0; j < 8; ++j)
                    if (surv[top_pk[t][k]] == top_emap[t][j]) overlap_pk_emap++;
        }

        // Collect all unique experts needed for this layer
        std::vector<char> need_orig(128, 0);
        for (int t = 0; t < n_tok; ++t) {
            for (int k = 0; k < 8; ++k) {
                need_orig[top_full[t][k]] = 1;
                need_orig[top_emap[t][k]] = 1;
                need_orig[surv[top_pk[t][k]]] = 1;
            }
        }
        std::vector<float> gu_sc(128, 1.0f), dn_sc(128, 1.0f);
        if (src_map.count(bn(ip, "ffn_gate_up_exps.scale"))) gu_sc = load_gguf_f32(bn(ip, "ffn_gate_up_exps.scale"));
        if (src_map.count(bn(ip, "ffn_down_exps.scale")))    dn_sc = load_gguf_f32(bn(ip, "ffn_down_exps.scale"));

        const SrcTensor & st_gu = src_map[bn(ip, "ffn_gate_up_exps.weight")];
        const SrcTensor & st_dn = src_map[bn(ip, "ffn_down_exps.weight")];
        const size_t src_gu_b = ggml_row_size(st_gu.type, 2304) * 2304;
        const size_t src_dn_b = ggml_row_size(st_dn.type, 1152) * 2304;
        const size_t pk_gu_rb = inkpack::moe_row_bytes((inkpack::MoeDtype) hdr.gu_dtype[ip], 2304);
        const size_t pk_dn_rb = inkpack::moe_row_bytes((inkpack::MoeDtype) hdr.dn_dtype[ip], n_ff);

        // Accumulate outputs for all modes
        enum Mode { M_FULL=0, M_EMAP, M_PACK, M_PKGU_GDN, M_GGU_PKDN, M_Q2L128, M_Q2L64, M_Q2K128, M_Q2L32, M_Q3L64, M_CNT };
        std::vector<std::vector<double>> Y(M_CNT, std::vector<double>((size_t) n_tok * 2304, 0.0));

        std::vector<uint8_t> raw_gu(src_gu_b), raw_dn(src_dn_b);
        std::vector<float> f_gu(2304 * 2304), f_dn(2304 * 1152);
        std::vector<uint8_t> pk_gu(hdr.gu_stride[ip]), pk_dn(hdr.dn_stride[ip]);
        std::vector<float> dec_pk_gu(2 * n_ff * 2304), dec_pk_dn(2304 * n_ff);

        auto eval_expert = [&](const float * Wg, const float * Wu, int gu_stride_row,
                               const float * Wd, int nf, const float * xvec, float wt, double * yout) {
            std::vector<float> h(nf);
            for (int r = 0; r < nf; ++r) {
                const float * gr = Wg + (size_t) r * gu_stride_row;
                const float * ur = Wu + (size_t) r * gu_stride_row;
                float g = 0, u = 0;
                for (int c = 0; c < 2304; ++c) { g += gr[c] * xvec[c]; u += ur[c] * xvec[c]; }
                h[r] = vm_situ(g, u, situ_beta, situ_lambda);
            }
            for (int r = 0; r < 2304; ++r) {
                const float * dr = Wd + (size_t) r * nf;
                float s = 0;
                for (int c = 0; c < nf; ++c) s += dr[c] * h[c];
                yout[r] += (double)(wt * s);
            }
        };

        for (int orig_e = 0; orig_e < 128; ++orig_e) {
            if (!need_orig[orig_e]) continue;
            // Find which tokens use this expert under FULL, EMAP, PACK
            std::vector<std::pair<int,float>> use_full, use_emap, use_pk;
            for (int t = 0; t < n_tok; ++t) {
                for (int k = 0; k < 8; ++k) {
                    if (top_full[t][k] == orig_e) use_full.push_back({t, wt_full[t][k]});
                    if (top_emap[t][k] == orig_e) use_emap.push_back({t, wt_emap[t][k]});
                    if (surv[top_pk[t][k]] == orig_e) use_pk.push_back({t, wt_pk[t][k]});
                }
            }
            if (!pread_all(fd_in, raw_gu.data(), src_gu_b, st_gu.foff + (uint64_t) orig_e * src_gu_b)) abort();
            if (!pread_all(fd_in, raw_dn.data(), src_dn_b, st_dn.foff + (uint64_t) orig_e * src_dn_b)) abort();
            ggml_get_type_traits(st_gu.type)->to_float(raw_gu.data(), f_gu.data(), 2304LL * 2304LL);
            ggml_get_type_traits(st_dn.type)->to_float(raw_dn.data(), f_dn.data(), 2304LL * 1152LL);
            const float gsc = gu_sc[orig_e], dsc = dn_sc[orig_e];
            for (float & v : f_gu) v *= gsc;
            for (float & v : f_dn) v *= dsc;

            for (auto [t, w] : use_full)
                eval_expert(f_gu.data(), f_gu.data() + 1152 * 2304, 2304, f_dn.data(), 1152, X[t].data(), w, &Y[M_FULL][(size_t) t * 2304]);
            for (auto [t, w] : use_emap)
                eval_expert(f_gu.data(), f_gu.data() + 1152 * 2304, 2304, f_dn.data(), 1152, X[t].data(), w, &Y[M_EMAP][(size_t) t * 2304]);

            const int pk_k = orig_to_k[orig_e];
            if (pk_k >= 0 && (!use_pk.empty() || !use_emap.empty())) {
                if (!pread_all(fd_pk, pk_gu.data(), hdr.gu_stride[ip], hdr.moe_off + hdr.gu_off[ip] + (uint64_t) pk_k * hdr.gu_stride[ip])) abort();
                if (!pread_all(fd_pk, pk_dn.data(), hdr.dn_stride[ip], hdr.moe_off + hdr.dn_off[ip] + (uint64_t) pk_k * hdr.dn_stride[ip])) abort();
                for (int r = 0; r < 2 * n_ff; ++r) {
                    if (hdr.gu_dtype[ip] == inkpack::DTYPE_Q2L64)
                        inkpack::dequantize_q2l64_row((const inkpack::blk_q2l64 *)(pk_gu.data() + (size_t) r * pk_gu_rb), 2304, dec_pk_gu.data() + (size_t) r * 2304);
                    else
                        inkpack::dequantize_q2l128_row((const inkpack::blk_q2l128 *)(pk_gu.data() + (size_t) r * pk_gu_rb), 2304, dec_pk_gu.data() + (size_t) r * 2304);
                }
                for (int r = 0; r < 2304; ++r) {
                    if (hdr.dn_dtype[ip] == inkpack::DTYPE_Q2L64)
                        inkpack::dequantize_q2l64_row((const inkpack::blk_q2l64 *)(pk_dn.data() + (size_t) r * pk_dn_rb), n_ff, dec_pk_dn.data() + (size_t) r * n_ff);
                    else
                        inkpack::dequantize_q2l128_row((const inkpack::blk_q2l128 *)(pk_dn.data() + (size_t) r * pk_dn_rb), n_ff, dec_pk_dn.data() + (size_t) r * n_ff);
                }
                // De-interleave dec_pk_gu [2*r, 2*r+1] into gate[r], up[r]
                std::vector<float> pg((size_t) n_ff * 2304), pu((size_t) n_ff * 2304);
                for (int r = 0; r < n_ff; ++r) {
                    memcpy(pg.data() + (size_t) r * 2304, dec_pk_gu.data() + (size_t)(2 * r) * 2304, 2304 * 4);
                    memcpy(pu.data() + (size_t) r * 2304, dec_pk_gu.data() + (size_t)(2 * r + 1) * 2304, 2304 * 4);
                }
                for (auto [t, w] : use_pk)
                    eval_expert(pg.data(), pu.data(), 2304, dec_pk_dn.data(), n_ff, X_pk[t].data(), w, &Y[M_PACK][(size_t) t * 2304]);
                if (n_ff == 1152) {
                    for (auto [t, w] : use_emap) {
                        eval_expert(pg.data(), pu.data(), 2304, f_dn.data(), 1152, X_pk[t].data(), w, &Y[M_PKGU_GDN][(size_t) t * 2304]);
                        eval_expert(f_gu.data(), f_gu.data() + 1152 * 2304, 2304, dec_pk_dn.data(), 1152, X[t].data(), w, &Y[M_GGU_PKDN][(size_t) t * 2304]);
                    }
                }
            }

            // Candidate gate_up quantizers (with exact GGUF down, alpha=0, unweighted) on EMAP experts
            if (!use_emap.empty()) {
                std::vector<float> qgu(2304 * 2304);
                auto run_cand = [&](Mode md, auto && qfn) {
                    for (int r = 0; r < 2304; ++r) qfn(f_gu.data() + (size_t) r * 2304, qgu.data() + (size_t) r * 2304);
                    for (auto [t, w] : use_emap)
                        eval_expert(qgu.data(), qgu.data() + 1152 * 2304, 2304, f_dn.data(), 1152, X[t].data(), w, &Y[md][(size_t) t * 2304]);
                };
                run_cand(M_Q2L128, [](const float * s, float * d){ sim_quant_linear_row(s, 2304, 128, 4, d); });
                run_cand(M_Q2L64,  [](const float * s, float * d){ sim_quant_linear_row(s, 2304,  64, 4, d); });
                run_cand(M_Q2K128, [](const float * s, float * d){ sim_quant_q2k128_row(s, 2304, d); });
                run_cand(M_Q2L32,  [](const float * s, float * d){ sim_quant_linear_row(s, 2304,  32, 4, d); });
                run_cand(M_Q3L64,  [](const float * s, float * d){ sim_quant_linear_row(s, 2304,  64, 8, d); });
            }
        }

        auto rel_l2 = [&](Mode a, Mode b) {
            double num = 0, den = 0;
            for (size_t i = 0; i < Y[a].size(); ++i) {
                double e = Y[a][i] - Y[b][i]; num += e * e; den += Y[b][i] * Y[b][i];
            }
            return 100.0 * sqrt(num / std::max(den, 1e-30));
        };

        fprintf(stderr,
                "\n=== L%02d (%s + %s, kept %d/128, awq_sf=[%.3f,%.3f]) ===\n"
                "  Router PACK vs GGUF-EMAP : rel_rmse=%.4f%% max_abs=%.4f top8_overlap=%d/%d (%.1f%%)\n"
                "  Pruning EMAP vs Full128  : top8_survived=%d/%d (%.1f%%) mass_kept=%.1f%% | MoE rel_L2 = %.2f%%\n"
                "  PACK bytes vs Full128    : MoE rel_L2 = %.2f%%\n"
                "  PACK bytes vs GGUF-EMAP  : MoE rel_L2 = %.2f%%  (gu_only=%.2f%%, dn_only=%.2f%%)\n"
                "  Candidate gate_up vs EMAP: Q2L128(2.25)=%.2f%% | Q2L64(2.50)=%.2f%% | Q2K128(2.50,bs32)=%.2f%% | Q2L32(3.00)=%.2f%% | Q3L64(3.50)=%.2f%%\n",
                ip, ggml_type_name(st_gu.type), ggml_type_name(st_dn.type), ne_keep, sf_min, sf_max,
                100.0 * sqrt(r_num / std::max(r_den, 1e-30)), r_max, overlap_pk_emap, n_tok * 8, 100.0 * overlap_pk_emap / (n_tok * 8),
                overlap_emap_full, n_tok * 8, 100.0 * overlap_emap_full / (n_tok * 8), 100.0 * mass_kept / std::max(mass_full, 1e-30), rel_l2(M_EMAP, M_FULL),
                rel_l2(M_PACK, M_FULL),
                rel_l2(M_PACK, M_EMAP), rel_l2(M_PKGU_GDN, M_EMAP), rel_l2(M_GGU_PKDN, M_EMAP),
                rel_l2(M_Q2L128, M_EMAP), rel_l2(M_Q2L64, M_EMAP), rel_l2(M_Q2K128, M_EMAP), rel_l2(M_Q2L32, M_EMAP), rel_l2(M_Q3L64, M_EMAP));
    }

    close(fd_pk); close(fd_in);
    gguf_free(g); ggml_free(meta);
    return 0;
}

// ------------------------------------------------------------------ Subcommand 6: pack-contig
// Zero-pruning (ALL 3,072 experts, 0% expert deletion), zero-MoE-requantization-loss (.inkpack v1 + FLAG_CONTIG_LOSSLESS):
//   - Copies ALL 3,072 experts bit-for-bit in their native GGUF dtypes (IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S + Q2_0/NVFP4)
//   - Packs each expert contiguously as [gu_e | dn_e] so every SSD read fetches both in ONE sequential syscall
//   - Optional --sort-experts 1 (default): exact algebraic permutation of 0..127 per layer by calib energy descending
//     (updates router, probs_b, gu_scale, dn_scale, EMAP, and [gu_e|dn_e] in lockstep -> 0.000% error, hot experts at offset 0!)
//   - Pre-quantizes & fuses RESIDENT_DENSE (attn_qgr Q4_K, optional --core-attn-dtype q3_k, ctrl Q8_0, router Q8_0) + LM_HEAD Q3_K
//   - Streams in <128 MiB RAM; verifies L00/L09 expert bytes bit-for-bit via memcmp == 0!
static int cmd_pack_contig(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr,
            "usage: ink-repack pack-contig MODEL.gguf CALIB.bin OUT.inkpack [options]\n"
            "  (CALIB.bin may be '-' if --sort-experts 0)\n"
            "  --attn-dtype q4_k|q4_0         (default q4_k)\n"
            "  --core-attn-dtype q4_k|q3_k    (default q4_k; q3_k saves ~55 MiB RAM & -170 MiB/tok Core BW)\n"
            "  --router-dtype q8_0|f16        (default q8_0; -40 MiB/tok decode BW, 100%% top-8 overlap)\n"
            "  --lm-dtype q3_k|q4_k|q4_0      (default q3_k)\n"
            "  --fuse-qgr 1|0                 (default 1)\n"
            "  --sort-experts 1|0             (default 1: exact permutation placing hottest experts first)\n"
            "  --threads N                    (default 4)\n");
        return 1;
    }
    const std::string gguf_path  = argv[2];
    const std::string calib_path = argv[3];
    const std::string out_path   = argv[4];

    std::string attn_dt_str = "q4_k", core_attn_dt_str = "q4_k", router_dt_str = "q8_0", lm_dt_str = "q3_k";
    bool fuse_qgr = true, sort_experts = true;
    int n_threads = 4;

    for (int i = 5; i < argc; ++i) {
        if (!strcmp(argv[i], "--attn-dtype") && i + 1 < argc)           attn_dt_str = argv[++i];
        else if (!strcmp(argv[i], "--core-attn-dtype") && i + 1 < argc) core_attn_dt_str = argv[++i];
        else if (!strcmp(argv[i], "--router-dtype") && i + 1 < argc)    router_dt_str = argv[++i];
        else if (!strcmp(argv[i], "--lm-dtype") && i + 1 < argc)        lm_dt_str = argv[++i];
        else if (!strcmp(argv[i], "--fuse-qgr") && i + 1 < argc)        fuse_qgr = atoi(argv[++i]) != 0;
        else if (!strcmp(argv[i], "--sort-experts") && i + 1 < argc)    sort_experts = atoi(argv[++i]) != 0;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc)         n_threads = std::max(1, atoi(argv[++i]));
    }

    ink::CalibData cal;
    bool have_cal = false;
    if (sort_experts && calib_path != "-") {
        if (!cal.load(calib_path)) { fprintf(stderr, "pack-contig: failed to load %s\n", calib_path.c_str()); return 1; }
        have_cal = true;
    }

    const double t0 = now_s();
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * g = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!g) { fprintf(stderr, "pack-contig: cannot open %s\n", gguf_path.c_str()); return 1; }

    auto u32 = [&](const char * k) { int id = gguf_find_key(g, k); return id >= 0 ? gguf_get_val_u32(g, id) : 0u; };
    auto f32 = [&](const char * k) { int id = gguf_find_key(g, k); return id >= 0 ? gguf_get_val_f32(g, id) : 0.0f; };

    inkpack::InkPackHeader hdr = {};
    hdr.magic        = inkpack::MAGIC;
    hdr.version      = inkpack::VERSION;
    hdr.header_bytes = sizeof(inkpack::InkPackHeader);
    hdr.flags        = (fuse_qgr ? inkpack::FLAG_QGR_FUSED : 0u) | inkpack::FLAG_CONTIG_LOSSLESS;
    hdr.n_embd       = u32("inkling2_loop.embedding_length");
    hdr.n_ff         = u32("inkling2_loop.expert_feed_forward_length");
    hdr.n_head       = u32("inkling2_loop.attention.head_count");
    hdr.n_head_kv    = u32("inkling2_loop.attention.head_count_kv");
    hdr.head_dim     = u32("inkling2_loop.attention.key_length");
    hdr.n_phys       = u32("inkling2_loop.block_count");
    hdr.core_start   = u32("inkling2_loop.loop.core_start");
    hdr.core_end     = u32("inkling2_loop.loop.core_end");
    hdr.n_passes     = u32("inkling2_loop.loop.num_passes");
    hdr.n_used       = u32("inkling2_loop.expert_used_count");
    hdr.n_vocab      = u32("inkling2_loop.vocab_size_unpadded");
    hdr.n_vocab_pad  = u32("inkling2_loop.vocab_size");
    hdr.log_floor    = u32("inkling2_loop.attention.log_scale_floor");
    hdr.rel_extent   = u32("inkling2_loop.attention.relative_extent");
    hdr.eps          = f32("inkling2_loop.attention.layer_norm_rms_epsilon");
    hdr.qk_clip      = f32("inkling2_loop.attention.qk_clip");
    hdr.rel_clip     = f32("inkling2_loop.attention.relative_clip");
    hdr.log_alpha    = f32("inkling2_loop.attention.log_scale_alpha");
    hdr.situ_beta    = f32("inkling2_loop.activation.situ_beta");
    hdr.situ_lambda  = f32("inkling2_loop.activation.situ_linear_beta");
    hdr.w_scale      = f32("inkling2_loop.expert_weights_scale");
    hdr.softcap      = f32("inkling2_loop.final_logit_softcapping");

    bool swa[24];
    {
        const int kid = gguf_find_key(g, "inkling2_loop.attention.sliding_window_pattern");
        const uint8_t * pat = kid >= 0 ? (const uint8_t *) gguf_get_arr_data(g, kid) : nullptr;
        for (int il = 0; il < 24; ++il) {
            swa[il] = pat ? (pat[il] != 0) : true;
            if (swa[il]) hdr.swa_mask |= (1u << il);
            const bool is_core = (il >= (int) hdr.core_start && il < (int) hdr.core_end);
            if (fuse_qgr && swa[il] && !is_core) hdr.qgr_has_kv_mask |= (1u << il);
        }
    }

    const uint64_t data_off = (uint64_t) gguf_get_data_offset(g);
    std::map<std::string, SrcTensor> src_map;
    for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        SrcTensor st;
        st.name = t->name; st.type = t->type;
        for (int d = 0; d < 4; ++d) st.ne[d] = t->ne[d];
        st.foff = data_off + (uint64_t) gguf_get_tensor_offset(g, gguf_find_tensor(g, t->name));
        st.nbytes = ggml_nbytes(t);
        src_map[t->name] = st;
    }

    int fd_in = open(gguf_path.c_str(), O_RDONLY);
    if (fd_in < 0) { fprintf(stderr, "pack-contig: cannot open %s\n", gguf_path.c_str()); return 1; }
    fcntl(fd_in, F_NOCACHE, 1);
    int fd_out = open(out_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd_out < 0) { fprintf(stderr, "pack-contig: cannot create %s\n", out_path.c_str()); close(fd_in); return 1; }

    // Exact per-layer permutation perm[ip][new_k] = orig_e (sorted by calib energy descending if enabled)
    int perm[24][128];
    inkpack::EmapSection emap = {};
    for (int ip = 0; ip < 24; ++ip) {
        for (int e = 0; e < 128; ++e) perm[ip][e] = e;
        if (have_cal) {
            std::sort(perm[ip], perm[ip] + 128, [&](int a, int b) {
                return cal.exp_energy[(size_t) ip * 128 + a] > cal.exp_energy[(size_t) ip * 128 + b];
            });
        }
        for (int k = 0; k < 128; ++k) emap.orig_id[ip][k] = (int16_t) perm[ip][k];
    }

    const ggml_type attn_dt      = parse_dense_dtype(attn_dt_str);
    const ggml_type core_attn_dt = parse_dense_dtype(core_attn_dt_str);
    const ggml_type router_dt    = parse_dense_dtype(router_dt_str);
    const ggml_type lm_dt        = parse_dense_dtype(lm_dt_str);

    // -------------------------------------------------------------- Region 1: RESIDENT_DENSE
    static constexpr uint64_t DIR_RESERVED_END = 7u * inkpack::PAGE_ALIGN;
    hdr.tensor_dir_off = sizeof(inkpack::InkPackHeader);
    hdr.res_off        = DIR_RESERVED_END;

    std::vector<inkpack::TensorEntry> tdir;
    uint64_t res_cursor = 0;

    auto emit_res = [&](const std::string & name, ggml_type dt, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                        const void * data, size_t nbytes) {
        res_cursor = inkpack::align_up(res_cursor, inkpack::TENSOR_ALIGN);
        inkpack::TensorEntry te = {};
        strncpy(te.name, name.c_str(), sizeof(te.name) - 1);
        te.ggml_type = (uint32_t) dt;
        te.ne[0] = ne0; te.ne[1] = ne1; te.ne[2] = ne2; te.ne[3] = ne3;
        te.ndim = (ne3 > 1) ? 4 : ((ne2 > 1) ? 3 : ((ne1 > 1) ? 2 : 1));
        te.off = res_cursor;
        te.nbytes = nbytes;
        if (!pwrite_all(fd_out, data, nbytes, hdr.res_off + res_cursor)) {
            fprintf(stderr, "pack-contig: write failed for %s\n", name.c_str()); abort();
        }
        res_cursor += nbytes;
        tdir.push_back(te);
    };

    auto load_f32 = [&](const std::string & name, int64_t & ne0, int64_t & ne1) -> std::vector<float> {
        auto it = src_map.find(name);
        if (it == src_map.end()) { fprintf(stderr, "pack-contig: missing %s\n", name.c_str()); abort(); }
        const SrcTensor & st = it->second;
        ne0 = st.ne[0]; ne1 = st.ne[1];
        std::vector<float> w;
        dequant_tensor_f32(fd_in, st.foff, st.nbytes, st.type, ne0 * ne1 * st.ne[2] * st.ne[3], w);
        return w;
    };

    auto emit_quant_mat = [&](const std::string & name, ggml_type dst_t, const std::vector<float> & w,
                              int64_t ne0, int64_t ne1) {
        const size_t nbytes = (dst_t == GGML_TYPE_F32) ? (size_t) ne0 * ne1 * 4
                            : (dst_t == GGML_TYPE_F16) ? (size_t) ne0 * ne1 * 2
                            : ggml_row_size(dst_t, ne0) * (size_t) ne1;
        std::vector<uint8_t> buf(nbytes);
        quantize_matrix_mt(dst_t, w.data(), buf.data(), ne1, ne0, nullptr, n_threads);
        emit_res(name, dst_t, ne0, ne1, 1, 1, buf.data(), nbytes);
    };

    fprintf(stderr, "pack-contig: RESIDENT_DENSE (attn=%s, core_attn=%s, router=%s, lm=%s, fuse_qgr=%d, sort=%d)...\n",
            attn_dt_str.c_str(), core_attn_dt_str.c_str(), router_dt_str.c_str(), lm_dt_str.c_str(), (int) fuse_qgr, (int) have_cal);

    {
        int64_t ne0, ne1;
        auto tn = load_f32("token_embd_norm.weight", ne0, ne1);
        emit_res("token_embd_norm.weight", GGML_TYPE_F32, ne0, ne1, 1, 1, tn.data(), tn.size() * 4);
        auto on = load_f32("output_norm.weight", ne0, ne1);
        emit_res("output_norm.weight", GGML_TYPE_F32, ne0, ne1, 1, 1, on.data(), on.size() * 4);
        auto oq = load_f32("output_res_query.weight", ne0, ne1);
        emit_res("output_res_query.weight", GGML_TYPE_F32, ne0, ne1, 1, 1, oq.data(), oq.size() * 4);
    }

    const char * ctrl_names[4] = {"q", "k", "v", "ffn"};
    for (int il = 0; il < 24; ++il) {
        const bool is_core = (il >= (int) hdr.core_start && il < (int) hdr.core_end);
        const ggml_type l_attn_dt = is_core ? core_attn_dt : attn_dt;
        int64_t ne0, ne1;

        if (swa[il]) {
            auto w = load_f32(bn(il, "attn_norm.weight"), ne0, ne1);
            emit_res(bn(il, "attn_norm.weight"), GGML_TYPE_F32, ne0, ne1, 1, 1, w.data(), w.size() * 4);
        } else {
            for (const char * nm : {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"}) {
                auto w = load_f32(bn(il, nm), ne0, ne1);
                emit_res(bn(il, nm), GGML_TYPE_F32, ne0, ne1, 1, 1, w.data(), w.size() * 4);
            }
        }

        auto wq    = load_f32(bn(il, "attn_q.weight"),    ne0, ne1);
        auto wgate = load_f32(bn(il, "attn_gate.weight"), ne0, ne1);
        auto wrel  = load_f32(bn(il, "attn_rel.weight"),  ne0, ne1);
        auto wk    = load_f32(bn(il, "attn_k.weight"),    ne0, ne1);
        auto wv    = load_f32(bn(il, "attn_v.weight"),    ne0, ne1);

        if (fuse_qgr) {
            const bool has_kv = (hdr.qgr_has_kv_mask & (1u << il)) != 0;
            const int64_t rows = has_kv ? (3072 + 3072 + 384 + 1024 + 1024) : (3072 + 3072 + 384);
            std::vector<float> qgr;
            qgr.reserve((size_t) rows * 2304);
            qgr.insert(qgr.end(), wq.begin(), wq.end());
            qgr.insert(qgr.end(), wgate.begin(), wgate.end());
            qgr.insert(qgr.end(), wrel.begin(), wrel.end());
            if (has_kv) { qgr.insert(qgr.end(), wk.begin(), wk.end()); qgr.insert(qgr.end(), wv.begin(), wv.end()); }
            emit_quant_mat(bn(il, "attn_qgr.weight"), l_attn_dt, qgr, 2304, rows);
            if (!has_kv) {
                emit_quant_mat(bn(il, "attn_k.weight"), l_attn_dt, wk, 2304, 1024);
                emit_quant_mat(bn(il, "attn_v.weight"), l_attn_dt, wv, 2304, 1024);
            }
        } else {
            emit_quant_mat(bn(il, "attn_q.weight"),    l_attn_dt, wq,    2304, 3072);
            emit_quant_mat(bn(il, "attn_gate.weight"), l_attn_dt, wgate, 2304, 3072);
            emit_quant_mat(bn(il, "attn_rel.weight"),  l_attn_dt, wrel,  2304, 384);
            emit_quant_mat(bn(il, "attn_k.weight"),    l_attn_dt, wk,    2304, 1024);
            emit_quant_mat(bn(il, "attn_v.weight"),    l_attn_dt, wv,    2304, 1024);
        }

        auto wo = load_f32(bn(il, "attn_output.weight"), ne0, ne1);
        emit_quant_mat(bn(il, "attn_output.weight"), l_attn_dt, wo, ne0, ne1);

        auto sp = load_f32(bn(il, "attn_sink_proj.weight"), ne0, ne1);
        emit_quant_mat(bn(il, "attn_sink_proj.weight"), GGML_TYPE_F16, sp, ne0, ne1);
        if (!swa[il]) {
            auto kcp = load_f32(bn(il, "attn_k_conv_proj.weight"), ne0, ne1);
            emit_quant_mat(bn(il, "attn_k_conv_proj.weight"), GGML_TYPE_F16, kcp, ne0, ne1);
            auto vcp = load_f32(bn(il, "attn_v_conv_proj.weight"), ne0, ne1);
            emit_quant_mat(bn(il, "attn_v_conv_proj.weight"), GGML_TYPE_F16, vcp, ne0, ne1);
        }

        const char * f32_names[] = {
            "attn_q_clip.weight", "attn_rel_bias.weight", "attn_rel_clip.weight",
            "attn_k_conv.weight", "attn_v_conv.weight", "attn_post_conv.weight",
            "ffn_post_conv.weight", "ffn_res_query.weight", "ffn_norm.weight"
        };
        for (const char * fn : f32_names) {
            auto w = load_f32(bn(il, fn), ne0, ne1);
            const auto & st = src_map[bn(il, fn)];
            emit_res(bn(il, fn), GGML_TYPE_F32, st.ne[0], st.ne[1], st.ne[2], st.ne[3], w.data(), w.size() * 4);
        }
        if (il > 0) {
            auto w = load_f32(bn(il, "attn_res_query.weight"), ne0, ne1);
            const auto & st = src_map[bn(il, "attn_res_query.weight")];
            emit_res(bn(il, "attn_res_query.weight"), GGML_TYPE_F32, st.ne[0], st.ne[1], st.ne[2], st.ne[3], w.data(), w.size() * 4);
        }

        // Permuted router, probs_b, and native expert scales (100% exact algebraic identity!)
        {
            auto full_r = load_f32(bn(il, "ffn_gate_inp.weight"), ne0, ne1);
            std::vector<float> perm_r((size_t) 128 * 2304);
            for (int k = 0; k < 128; ++k)
                memcpy(perm_r.data() + (size_t) k * 2304, full_r.data() + (size_t) perm[il][k] * 2304, 2304 * 4);
            emit_quant_mat(bn(il, "ffn_gate_inp.weight"), router_dt, perm_r, 2304, 128);

            std::vector<float> perm_b(128, 0.0f);
            if (src_map.count(bn(il, "exp_probs_b.bias"))) {
                auto full_b = load_f32(bn(il, "exp_probs_b.bias"), ne0, ne1);
                for (int k = 0; k < 128; ++k) perm_b[k] = full_b[perm[il][k]];
            }
            emit_res(bn(il, "exp_probs_b.bias"), GGML_TYPE_F32, 128, 1, 1, 1, perm_b.data(), perm_b.size() * 4);

            std::vector<float> perm_gs(128, 1.0f), perm_ds(128, 1.0f);
            if (src_map.count(bn(il, "ffn_gate_up_exps.scale"))) {
                auto gs = load_f32(bn(il, "ffn_gate_up_exps.scale"), ne0, ne1);
                for (int k = 0; k < 128; ++k) perm_gs[k] = gs[perm[il][k]];
            }
            if (src_map.count(bn(il, "ffn_down_exps.scale"))) {
                auto ds = load_f32(bn(il, "ffn_down_exps.scale"), ne0, ne1);
                for (int k = 0; k < 128; ++k) perm_ds[k] = ds[perm[il][k]];
            }
            emit_res(bn(il, "ffn_gate_up_exps.scale"), GGML_TYPE_F32, 128, 1, 1, 1, perm_gs.data(), perm_gs.size() * 4);
            emit_res(bn(il, "ffn_down_exps.scale"),    GGML_TYPE_F32, 128, 1, 1, 1, perm_ds.data(), perm_ds.size() * 4);
        }

        if (is_core) {
            auto mq = load_f32(bn(il, "loop_msg_query.weight"), ne0, ne1);
            const auto & st = src_map[bn(il, "loop_msg_query.weight")];
            emit_res(bn(il, "loop_msg_query.weight"), GGML_TYPE_F32, st.ne[0], st.ne[1], st.ne[2], st.ne[3], mq.data(), mq.size() * 4);
            for (int c = 0; c < 4; ++c) {
                const std::string pfx = std::string("loop_") + ctrl_names[c] + "_ctrl_";
                for (const char * sub : {"down.weight", "gain.weight", "forget.weight"}) {
                    auto w = load_f32(bn(il, pfx + sub), ne0, ne1);
                    emit_quant_mat(bn(il, pfx + sub), GGML_TYPE_Q8_0, w, ne0, ne1);
                }
            }
        }
    }
    hdr.res_size = inkpack::align_up(res_cursor, inkpack::PAGE_ALIGN);
    fprintf(stderr, "pack-contig: RESIDENT_DENSE = %.2f MiB (%zu tensors) in %.2f s\n",
            hdr.res_size / 1048576.0, tdir.size(), now_s() - t0);

    // -------------------------------------------------------------- Region 2: MOE_BANK (ALL 3,072 lossless contiguous [gu_e | dn_e])
    hdr.moe_off = hdr.res_off + hdr.res_size;
    uint64_t moe_cursor = 0;
    const double t_moe0 = now_s();
    uint64_t core_bytes = 0, pre_bytes = 0, coda_bytes = 0;

    for (int ip = 0; ip < 24; ++ip) {
        const SrcTensor & st_gu = src_map[bn(ip, "ffn_gate_up_exps.weight")];
        const SrcTensor & st_dn = src_map[bn(ip, "ffn_down_exps.weight")];
        const size_t src_gu_b = ggml_row_size(st_gu.type, 2304) * 2304;
        const size_t src_dn_b = ggml_row_size(st_dn.type, 1152) * 2304;
        const size_t gu_pad   = inkpack::align_up(src_gu_b, inkpack::TENSOR_ALIGN);
        const size_t dn_pad   = inkpack::align_up(src_dn_b, inkpack::TENSOR_ALIGN);
        const size_t rec_str  = gu_pad + dn_pad;

        moe_cursor = inkpack::align_up(moe_cursor, inkpack::PAGE_ALIGN);
        hdr.n_experts[ip] = 128;
        hdr.gu_dtype[ip]  = (uint8_t) st_gu.type;
        hdr.dn_dtype[ip]  = (uint8_t) st_dn.type;
        hdr.gu_off[ip]    = moe_cursor;
        hdr.dn_off[ip]    = gu_pad;    // offset of dn inside each [gu_e | dn_e] record!
        hdr.gu_stride[ip] = gu_pad;
        hdr.dn_stride[ip] = dn_pad;

        const uint64_t lay_bytes = 128ull * rec_str;
        if (ip < (int) hdr.core_start) pre_bytes += lay_bytes;
        else if (ip < (int) hdr.core_end) core_bytes += lay_bytes;
        else coda_bytes += lay_bytes;

        std::vector<uint8_t> rec(rec_str, 0);
        for (int k = 0; k < 128; ++k) {
            const int orig_e = perm[ip][k];
            memset(rec.data(), 0, rec_str);
            if (!pread_all(fd_in, rec.data(), src_gu_b, st_gu.foff + (uint64_t) orig_e * src_gu_b)) abort();
            if (!pread_all(fd_in, rec.data() + gu_pad, src_dn_b, st_dn.foff + (uint64_t) orig_e * src_dn_b)) abort();
            if (!pwrite_all(fd_out, rec.data(), rec_str, hdr.moe_off + moe_cursor + (uint64_t) k * rec_str)) abort();
        }
        // Bit-exact self-check on L00 & L09 k=0
        if (ip == 0 || ip == 9) {
            std::vector<uint8_t> chk(rec_str), ref_gu(src_gu_b), ref_dn(src_dn_b);
            const int orig_e = perm[ip][0];
            if (!pread_all(fd_out, chk.data(), rec_str, hdr.moe_off + moe_cursor)) abort();
            if (!pread_all(fd_in, ref_gu.data(), src_gu_b, st_gu.foff + (uint64_t) orig_e * src_gu_b)) abort();
            if (!pread_all(fd_in, ref_dn.data(), src_dn_b, st_dn.foff + (uint64_t) orig_e * src_dn_b)) abort();
            const bool ok = (memcmp(chk.data(), ref_gu.data(), src_gu_b) == 0) &&
                            (memcmp(chk.data() + gu_pad, ref_dn.data(), src_dn_b) == 0);
            fprintf(stderr, "pack-contig: L%02d k=0 (orig e%d, %s+%s, rec=%.2f MiB) bit-exact check: %s\n",
                    ip, orig_e, ggml_type_name(st_gu.type), ggml_type_name(st_dn.type),
                    rec_str / 1048576.0, ok ? "PASS" : "FAIL");
            if (!ok) abort();
        }
        moe_cursor += lay_bytes;
    }
    hdr.moe_size = inkpack::align_up(moe_cursor, inkpack::PAGE_ALIGN);
    fprintf(stderr, "pack-contig: MOE_BANK = %.3f GiB (3072 lossless experts: pre %.2f + core %.2f + coda %.2f GiB) in %.2f s\n",
            hdr.moe_size / 1073741824.0, pre_bytes / 1073741824.0, core_bytes / 1073741824.0, coda_bytes / 1073741824.0,
            now_s() - t_moe0);

    // -------------------------------------------------------------- Region 3: LM_HEAD (streamed in 8192-row chunks)
    hdr.lm_off = hdr.moe_off + hdr.moe_size;
    {
        const SrcTensor & st_lm = src_map["output.weight"];
        const int64_t n_rows = st_lm.ne[1], n_cols = st_lm.ne[0];
        const size_t src_row = ggml_row_size(st_lm.type, n_cols);
        const size_t dst_row = (lm_dt == GGML_TYPE_F16) ? (size_t) n_cols * 2 : ggml_row_size(lm_dt, n_cols);
        hdr.lm_ggml_type = (uint32_t) lm_dt;
        hdr.lm_row_bytes = (uint32_t) dst_row;
        const int64_t chunk_rows = 8192;
        std::vector<uint8_t> raw_chunk((size_t) chunk_rows * src_row);
        std::vector<float>   f_chunk((size_t) chunk_rows * n_cols);
        std::vector<uint8_t> out_chunk((size_t) chunk_rows * dst_row);
        for (int64_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
            const int64_t nr = std::min(chunk_rows, n_rows - r0);
            if (!pread_all(fd_in, raw_chunk.data(), (size_t) nr * src_row, st_lm.foff + (uint64_t) r0 * src_row)) abort();
            ggml_get_type_traits(st_lm.type)->to_float(raw_chunk.data(), f_chunk.data(), nr * n_cols);
            quantize_matrix_mt(lm_dt, f_chunk.data(), out_chunk.data(), nr, n_cols, nullptr, n_threads);
            if (!pwrite_all(fd_out, out_chunk.data(), (size_t) nr * dst_row, hdr.lm_off + (uint64_t) r0 * dst_row)) abort();
        }
        hdr.lm_size = inkpack::align_up((uint64_t) n_rows * dst_row, inkpack::PAGE_ALIGN);
    }

    // -------------------------------------------------------------- Region 4: TOKEN_EMBD (raw IQ4_XS copy)
    hdr.emb_off = hdr.lm_off + hdr.lm_size;
    {
        const SrcTensor & st_emb = src_map["token_embd.weight"];
        hdr.emb_ggml_type = (uint32_t) st_emb.type;
        hdr.emb_row_bytes = (uint32_t) ggml_row_size(st_emb.type, st_emb.ne[0]);
        std::vector<uint8_t> buf(4u << 20);
        uint64_t done = 0;
        while (done < st_emb.nbytes) {
            const size_t n = (size_t) std::min<uint64_t>(buf.size(), st_emb.nbytes - done);
            if (!pread_all(fd_in, buf.data(), n, st_emb.foff + done)) abort();
            if (!pwrite_all(fd_out, buf.data(), n, hdr.emb_off + done)) abort();
            done += n;
        }
        hdr.emb_size = inkpack::align_up(st_emb.nbytes, inkpack::PAGE_ALIGN);
    }

    // -------------------------------------------------------------- Region 5: EMAP section + Directories + Header
    uint64_t sec_cursor = hdr.emb_off + hdr.emb_size;
    std::vector<inkpack::SectionEntry> sdir;
    {
        inkpack::SectionEntry se = {inkpack::TAG_EMAP, 0, sec_cursor, sizeof(inkpack::EmapSection)};
        if (!pwrite_all(fd_out, &emap, sizeof(emap), sec_cursor)) abort();
        sdir.push_back(se);
        sec_cursor = inkpack::align_up(sec_cursor + sizeof(emap), inkpack::PAGE_ALIGN);
    }
    hdr.n_tensors = (uint32_t) tdir.size();
    hdr.sec_dir_off = inkpack::align_up(hdr.tensor_dir_off + tdir.size() * sizeof(inkpack::TensorEntry), 64u);
    hdr.n_sections = (uint32_t) sdir.size();
    hdr.total_file_bytes = sec_cursor;
    if (hdr.sec_dir_off + 64u * sizeof(inkpack::SectionEntry) > DIR_RESERVED_END) {
        fprintf(stderr, "pack-contig: directory overflow\n"); return 1;
    }
    if (ftruncate(fd_out, (off_t) hdr.total_file_bytes) != 0) return 1;
    if (!pwrite_all(fd_out, tdir.data(), tdir.size() * sizeof(inkpack::TensorEntry), hdr.tensor_dir_off)) return 1;
    if (!pwrite_all(fd_out, sdir.data(), sdir.size() * sizeof(inkpack::SectionEntry), hdr.sec_dir_off)) return 1;
    if (!pwrite_all(fd_out, &hdr, sizeof(hdr), 0)) return 1;

    close(fd_out); close(fd_in);
    gguf_free(g); ggml_free(meta);
    fprintf(stderr, "pack-contig: DONE %s in %.2f s | file = %.3f GiB (res %.1f MiB, moe %.3f GiB [core %.2f GiB], lm %.1f MiB, emb %.1f MiB)\n",
            out_path.c_str(), now_s() - t0, hdr.total_file_bytes / 1073741824.0,
            hdr.res_size / 1048576.0, hdr.moe_size / 1073741824.0, core_bytes / 1073741824.0,
            hdr.lm_size / 1048576.0, hdr.emb_size / 1048576.0);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: ink-repack calib|inspect|pack|pack-contig|attach|verify-moe ...\n");
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "calib")       return cmd_calib(argc, argv);
    if (cmd == "inspect")     return cmd_inspect(argc, argv);
    if (cmd == "pack")        return cmd_pack(argc, argv);
    if (cmd == "pack-contig") return cmd_pack_contig(argc, argv);
    if (cmd == "attach")      return cmd_attach(argc, argv);
    if (cmd == "verify-moe")  return cmd_verify_moe(argc, argv);
    fprintf(stderr, "unknown command '%s'\n", cmd.c_str());
    return 1;
}
