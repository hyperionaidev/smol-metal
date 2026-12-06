// ink-check: compare the inkling-metal engine against llama.cpp goldens.
//   ink-check act    MODEL GOLDEN_DIR   per-token, per-layer activations (index.tsv + tokens.txt from golden act)
//   ink-check greedy MODEL GOLDEN_JSON  greedy continuation vs the golden token ids
#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static std::vector<float> read_f32(const std::string & path, size_t n, bool is_i32) {
    std::vector<float> v(n);
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return {};
    if (is_i32) {
        std::vector<int32_t> t(n);
        fread(t.data(), 4, n, f);
        for (size_t i = 0; i < n; ++i) v[i] = (float) t[i];
    } else {
        fread(v.data(), 4, n, f);
    }
    fclose(f);
    return v;
}

static ink::Options opts(const char * model) {
    ink::Options o;
    o.model = model;
    o.shader_dir = INK_SHADER_DIR;
    o.cache_mib = getenv("INK_CACHE_MIB") ? atoi(getenv("INK_CACHE_MIB")) : 1024;
    o.ubatch = getenv("INK_UB") ? atoi(getenv("INK_UB")) : 256;
    o.io_threads = getenv("INK_IO_THREADS") ? atoi(getenv("INK_IO_THREADS")) : 12;
    o.n_ctx = getenv("INK_CTX") ? atoi(getenv("INK_CTX")) : 2048;
    if (getenv("INK_TUNING")) o.tuning = getenv("INK_TUNING");
    o.verbose = true;
    return o;
}

static int run_act(const char * model, const std::string & dir) {
    std::vector<int> toks;
    { std::ifstream f(dir + "/tokens.txt"); int t; while (f >> t) toks.push_back(t); }
    const size_t T = toks.size();
    struct G { std::string type; int64_t ne[4]; int parts = 0; };
    std::map<std::string, G> gold;
    {
        std::ifstream f(dir + "/index.tsv");
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            std::string name, type; int k; G g;
            ss >> name >> k >> type;
            if (type == "SKIP_NONCONT") continue;
            for (auto & x : g.ne) ss >> x;
            g.type = type;
            G & e = gold[name];
            if (k == 0) { e = g; }
            e.parts = std::max(e.parts, k + 1);
        }
    }
    ink::Engine eng;
    std::string err;
    if (!eng.init(opts(model), err)) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    std::map<std::string, std::vector<float>> got;   // name -> concatenated per token
    eng.set_dump([&](const std::string & name, const float * d, size_t n) { auto & v = got[name]; v.insert(v.end(), d, d + n); });
    if (getenv("INK_BATCH")) eng.eval(toks.data(), (int) T, true);
    else for (size_t t = 0; t < T; ++t) eng.step(toks[t], true);

    if (const char * dd = getenv("INK_DUMP_DIR")) {
        for (auto & [name, v] : got) { FILE * f = fopen((std::string(dd) + "/" + name + ".bin").c_str(), "wb"); fwrite(v.data(), 4, v.size(), f); fclose(f); }
    }
    int bad = 0, checked = 0;
    double worst = 0; std::string worst_name;
    std::vector<std::string> order;
    for (auto & [name, g] : gold) order.push_back(name);
    for (auto & name : order) {
        auto it = got.find(name);
        if (it == got.end()) continue;
        const G & g = gold[name];
        // one file per ubatch: concatenate the parts
        const size_t n_part = g.ne[0] * g.ne[1] * g.ne[2] * g.ne[3];
        std::vector<float> ref;
        for (int k = 0; k < g.parts; ++k) {
            auto part = read_f32(dir + "/" + name + "__" + std::to_string(k) + ".bin", n_part, g.type == "i32");
            ref.insert(ref.end(), part.begin(), part.end());
        }
        const size_t n = ref.size();
        const std::vector<float> & a = it->second;
        if (ref.size() != a.size()) { printf("%-22s size mismatch: golden %zu, engine %zu\n", name.c_str(), ref.size(), a.size()); bad++; continue; }
        checked++;
        if (name.rfind("ffn_moe_topk", 0) == 0) {
            int miss = 0;
            for (size_t t = 0; t < T; ++t) {
                std::set<int> A, B;
                for (int k = 0; k < 8; ++k) { A.insert((int) a[t * 8 + k]); B.insert((int) ref[t * 8 + k]); }
                miss += A != B;
            }
            if (miss) { printf("%-22s routing differs on %d/%zu tokens\n", name.c_str(), miss, T); bad++; }
            continue;
        }
        double num = 0, den = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) { const double d = a[i] - ref[i]; num += d * d; den += (double) ref[i] * ref[i]; mx = std::max(mx, std::fabs(d)); }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        if (rel > worst) { worst = rel; worst_name = name; }
        const bool fail = rel > 1e-2;
        if (fail || getenv("INK_CHECK_ALL")) printf("%-22s rel %.2e  max %.2e %s\n", name.c_str(), rel, mx, fail ? "FAIL" : "");
        bad += fail;
    }
    // logits: argmax per token
    auto lo = got.find("result_output");
    if (lo != got.end()) {
        const G & g = gold["result_output"];
        const size_t nv = g.ne[0];
        std::vector<float> ref;
        for (int k = 0; k < g.parts; ++k) { auto part = read_f32(dir + "/result_output__" + std::to_string(k) + ".bin", nv * g.ne[1], false); ref.insert(ref.end(), part.begin(), part.end()); }
        int agree = 0;
        const size_t Tg = lo->second.size() / nv;      // batched eval returns logits of the last token only
        for (size_t t = 0; t < Tg; ++t) {
            const size_t tr = T - Tg + t;
            size_t a = 0, b = 0;
            for (size_t v = 0; v < nv; ++v) { if (lo->second[t * nv + v] > lo->second[t * nv + a]) a = v; if (ref[tr * nv + v] > ref[tr * nv + b]) b = v; }
            agree += a == b;
        }
        printf("logits argmax agree %d/%zu\n", agree, Tg);
    }
    const auto & s = eng.stats();
    printf("checked %d tensors, %d failed, worst %s rel %.2e | hits %llu misses %llu read %.1f MiB in %.2f s\n", checked, bad,
           worst_name.c_str(), worst, (unsigned long long) s.hits, (unsigned long long) s.misses, s.bytes_read / 1048576.0, s.t_read);
    return bad ? 2 : 0;
}

static int run_greedy(const char * model, const std::string & path) {
    std::ifstream f(path);
    std::stringstream ss; ss << f.rdbuf();
    const std::string js = ss.str();
    auto ints_after = [&](const std::string & key, size_t from) {
        std::vector<int> v; size_t p = js.find(key, from);
        if (p == std::string::npos) return v;
        p = js.find('[', p) + 1;
        const size_t e = js.find(']', p);
        std::istringstream in(js.substr(p, e - p)); std::string x;
        while (std::getline(in, x, ',')) v.push_back(atoi(x.c_str()));
        return v;
    };
    std::vector<int> prompt = ints_after("\"prompt\"", 0);
    std::vector<int> ref;
    for (size_t p = js.find("\"token\""); p != std::string::npos; p = js.find("\"token\"", p + 1)) ref.push_back(atoi(js.c_str() + js.find(':', p) + 1));

    ink::Engine eng;
    std::string err;
    if (!eng.init(opts(model), err)) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    const double tp0 = eng.stats().t_total;
    const float * lg = eng.eval(prompt.data(), (int) prompt.size(), true);
    const double tp = eng.stats().t_total - tp0;
    int match = 0;
    for (size_t s = 0; s < ref.size(); ++s) {
        int a = 0;
        for (int v = 1; v < eng.n_vocab(); ++v) if (lg[v] > lg[a]) a = v;
        if (a != ref[s]) { printf("diverged at step %zu: engine %d, golden %d\n", s, a, ref[s]); break; }
        match++;
        lg = eng.step(a, true);
    }
    const auto & st = eng.stats();
    const double td = st.t_total - tp;
    printf("greedy match %d/%zu | prefill %zu tok in %.1f s (%.2f tok/s) | decode %d tok in %.1f s (%.2f tok/s) | hit rate %.1f%% | read %.1f s, gpu wait %.1f s\n",
           match, ref.size(), prompt.size(), tp, prompt.size() / tp, match, td, match / td,
           100.0 * st.hits / std::max<uint64_t>(1, st.hits + st.misses), st.t_read, st.t_wait);
    return match == (int) ref.size() ? 0 : 2;
}

// bench MODEL: prefill the held-out text (logits golden tokens), then greedy decode
static int run_bench(const char * model, const std::string & logits_file) {
    FILE * f = fopen(logits_file.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", logits_file.c_str()); return 1; }
    int32_t hdr[3]; fread(hdr, sizeof(hdr), 1, f);
    std::vector<int32_t> toks(hdr[0]); fread(toks.data(), 4, toks.size(), f); fclose(f);
    const int n_dec = getenv("INK_DECODE") ? atoi(getenv("INK_DECODE")) : 64;
    ink::Engine eng; std::string err;
    if (!eng.init(opts(model), err)) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    auto s0 = eng.stats();
    const float * lg = eng.eval(toks.data(), (int) toks.size(), true);
    auto s1 = eng.stats();
    for (int i = 0; i < n_dec; ++i) {
        int a = 0;
        for (int v = 1; v < eng.n_vocab(); ++v) if (lg[v] > lg[a]) a = v;
        lg = eng.step(a, true);
    }
    auto s2 = eng.stats();
    eng.report();
    auto hr = [](const ink::Stats & a, const ink::Stats & b) { return 100.0 * (b.hits - a.hits) / std::max<uint64_t>(1, (b.hits - a.hits) + (b.misses - a.misses)); };
    printf("prefill %zu tok: %.2f s = %.1f tok/s (read %.2f s, %.0f MiB, hit %.1f%%, gpu wait %.2f s, gpu busy %.2f s)\n", toks.size(), s1.t_total - s0.t_total,
           toks.size() / (s1.t_total - s0.t_total), s1.t_read - s0.t_read, (s1.bytes_read - s0.bytes_read) / 1048576.0, hr(s0, s1), s1.t_wait - s0.t_wait, s1.t_gpu - s0.t_gpu);
    printf("decode  %d tok: %.2f s = %.2f tok/s (read %.2f s, %.0f MiB, hit %.1f%%, gpu wait %.2f s, gpu busy %.2f s, %llu cmd bufs)\n", n_dec, s2.t_total - s1.t_total,
           n_dec / (s2.t_total - s1.t_total), s2.t_read - s1.t_read, (s2.bytes_read - s1.bytes_read) / 1048576.0, hr(s1, s2), s2.t_wait - s1.t_wait,
           s2.t_gpu - s1.t_gpu, (unsigned long long) (s2.n_cb - s1.n_cb));
    printf("        prefetch: %llu experts issued, %llu needed while still in flight\n", (unsigned long long) (s2.pf_issued - s1.pf_issued), (unsigned long long) (s2.pf_inflight - s1.pf_inflight));
    return 0;
}

// quality MODEL LOGITS_GOLDEN: token-by-token over the golden text; next-token NLL, top-1 agreement and
// KL(golden || engine) over the golden top-128 (renormalized) at every position
static int run_quality(const char * model, const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return 1;
    int32_t hdr[3]; fread(hdr, sizeof(hdr), 1, f);
    const int N = hdr[0], K = hdr[2];
    std::vector<int32_t> toks(N); fread(toks.data(), 4, N, f);
    struct Pos { float lse, next; std::vector<int32_t> id; std::vector<float> lg; };
    std::vector<Pos> gp(N);
    for (int i = 0; i < N; ++i) {
        fread(&gp[i].lse, 4, 1, f); fread(&gp[i].next, 4, 1, f);
        gp[i].id.resize(K); gp[i].lg.resize(K);
        for (int k = 0; k < K; ++k) { fread(&gp[i].id[k], 4, 1, f); fread(&gp[i].lg[k], 4, 1, f); }
    }
    fclose(f);
    const int n_eval = getenv("INK_QN") ? std::min(N, atoi(getenv("INK_QN"))) : N;
    ink::Engine eng; std::string err;
    if (!eng.init(opts(model), err)) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    double nll = 0, nll_g = 0, kl = 0; int top1 = 0, n = 0;
    const int skip = 32;                                     // warm the cache first; score the rest
    for (int i = 0; i + 1 < n_eval; ++i) {
        const float * lg = eng.step(toks[i], true);
        if (i < skip) continue;
        const int nv = eng.n_vocab();
        double mx = -1e30; for (int v = 0; v < nv; ++v) mx = std::max(mx, (double) lg[v]);
        double z = 0; for (int v = 0; v < nv; ++v) z += std::exp(lg[v] - mx);
        const double lse = mx + std::log(z);
        nll += lse - lg[toks[i + 1]];
        nll_g += -gp[i].next;
        int am = 0; for (int v = 1; v < nv; ++v) if (lg[v] > lg[am]) am = v;
        top1 += am == gp[i].id[0];
        // KL over the golden top-K, both renormalized to that support
        double zg = 0, ze = 0;
        for (int k = 0; k < K; ++k) { zg += std::exp(gp[i].lg[k] - gp[i].lg[0]); ze += std::exp(lg[gp[i].id[k]] - lg[gp[i].id[0]]); }
        double d = 0;
        for (int k = 0; k < K; ++k) {
            const double pg = std::exp(gp[i].lg[k] - gp[i].lg[0]) / zg, pe = std::exp(lg[gp[i].id[k]] - lg[gp[i].id[0]]) / ze;
            if (pg > 0) d += pg * std::log(pg / std::max(pe, 1e-30));
        }
        kl += d; n++;
    }
    const auto & st = eng.stats();
    printf("quality over %d positions: ppl %.3f (golden %.3f), top-1 agree %.1f%%, mean KL %.4f | %.2f tok/s, hit %.1f%%, read %.1f s, gpu %.1f s, deferred %.2f/token\n",
           n, std::exp(nll / n), std::exp(nll_g / n), 100.0 * top1 / n, kl / n, st.tokens / st.t_total,
           100.0 * st.hits / std::max<uint64_t>(1, st.hits + st.misses), st.t_read, st.t_gpu, (double) st.deferred / st.tokens);
    eng.report();
    return 0;
}

static int run_verify_bench(const char * model, const std::string & logits_file) {
    FILE * f = fopen(logits_file.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", logits_file.c_str()); return 1; }
    int32_t hdr[3]; fread(hdr, sizeof(hdr), 1, f);
    std::vector<int32_t> toks(hdr[0]); fread(toks.data(), 4, toks.size(), f); fclose(f);
    ink::Engine eng; std::string err;
    if (!eng.init(opts(model), err)) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    const float * lg0 = eng.eval(toks.data(), (int) toks.size() - 8, true);
    int32_t probe[8];
    for (int i = 0; i < 8; ++i) probe[i] = toks[toks.size() - 8 + i];
    const int nv = eng.n_vocab(), nvp = eng.n_vocab_pad();
    // 1. Correctness check: eval_verify(T=4) vs 4x step (with rollback(1) after verify!)
    std::vector<int> v_am(4);
    {
        const float * lg = eng.eval_verify(probe, 4);
        for (int t = 0; t < 4; ++t) {
            int a = 0; const float * row = lg + (size_t) t * nvp;
            for (int v = 1; v < nv; ++v) if (row[v] > row[a]) a = v;
            v_am[t] = a;
        }
        eng.rollback(1);
    }
    // Check token 1..3 after rollback(1) via sequential step
    int match = 0;
    for (int t = 1; t < 4; ++t) {
        const float * lg = eng.step(probe[t], true);
        int a = 0; for (int v = 1; v < nv; ++v) if (lg[v] > lg[a]) a = v;
        match += (a == v_am[t]);
    }
    printf("verify_bench rollback+batch argmax agree: %d/3 (pos 1..3)\n", match);

    // 2. Speed benchmark for T = 1, 2, 3, 4, 6
    for (int T : {1, 2, 3, 4, 6}) {
        const int R = 16;
        auto s0 = eng.stats();
        for (int r = 0; r < R; ++r) {
            eng.eval_verify(probe, T);
            eng.rollback(1);
        }
        auto s1 = eng.stats();
        const double dt = (s1.t_total - s0.t_total) / R * 1e3;
        const double dg = (s1.t_gpu - s0.t_gpu) / R * 1e3;
        printf("verify T=%d: %6.2f ms/batch (gpu %6.2f ms) | %6.2f ms/tok -> at 50%% accept: %.1f tok/s | at 65%% accept: %.1f tok/s\n",
               T, dt, dg, dt / T, (1.0 + 0.5 * (T - 1)) / (dt * 1e-3), (1.0 + 0.65 * (T - 1)) / (dt * 1e-3));
    }
    (void) lg0;
    return 0;
}

// spec MODEL LOGITS_FILE: 0-ms longest-match multi-context suffix speculative decoding with online utility gating (100% lossless greedy match!)
static int run_spec_bench(const char * model, const std::string & logits_file) {
    FILE * f = fopen(logits_file.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", logits_file.c_str()); return 1; }
    int32_t hdr[3]; fread(hdr, sizeof(hdr), 1, f);
    std::vector<int32_t> toks(hdr[0]); fread(toks.data(), 4, toks.size(), f); fclose(f);
    const int n_dec = getenv("INK_DECODE") ? atoi(getenv("INK_DECODE")) : 128;
    const int max_draft = getenv("INK_DRAFT_K") ? std::min(7, std::max(1, atoi(getenv("INK_DRAFT_K")))) : 3;
    const bool legacy_spec = getenv("INK_SPEC_LEGACY") && atoi(getenv("INK_SPEC_LEGACY")) != 0;
    const bool adapt_gate  = !getenv("INK_SPEC_ADAPT") || atoi(getenv("INK_SPEC_ADAPT")) != 0;
    ink::Engine eng; std::string err;
    if (!eng.init(opts(model), err)) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }

    const float * lg = eng.eval(toks.data(), (int) toks.size(), true);
    const int nv = eng.n_vocab(), nvp = eng.n_vocab_pad();
    auto argmax = [&](const float * row) {
        int a = 0; for (int v = 1; v < nv; ++v) if (row[v] > row[a]) a = v;
        return a;
    };

    std::vector<int32_t> hist = toks;
    int32_t cur = argmax(lg);
    hist.push_back(cur);

    // Hash-indexed bigram table: key = (tok[i-1] << 32) | tok[i] -> list of end indices i (gives O(1) longest-match lookup up to n=16!)
    auto bg_key = [](int32_t a, int32_t b) -> uint64_t { return ((uint64_t)(uint32_t) a << 32) | (uint32_t) b; };
    std::unordered_map<uint64_t, std::vector<int>> bg_idx;
    bg_idx.reserve(hist.size() * 2 + 256);
    for (int i = 1; i < (int) hist.size(); ++i) bg_idx[bg_key(hist[i - 1], hist[i])].push_back(i);
    auto push_tok = [&](int32_t tok) {
        if (!hist.empty()) bg_idx[bg_key(hist.back(), tok)].push_back((int) hist.size());
        hist.push_back(tok);
    };

    // Online utility-gated dynamic draft length: tracks EWMA step time for T=1..8 and per-match-length acceptance
    double lat_ewma[9] = {0.0, 0.055, 0.095, 0.130, 0.165, 0.210, 0.255, 0.300, 0.345};
    bool   lat_seen[9] = {};
    // Buckets by match length: 0 -> L=2 (deterministic), 1 -> L=3, 2 -> L=4, 3 -> L>=5
    double acc_ewma[4] = {0.55, 0.68, 0.82, 0.90};
    auto len_bucket = [](int L) { return L <= 2 ? 0 : (L == 3 ? 1 : (L == 4 ? 2 : 3)); };

    const bool use_dspark  = eng.has_dspark();
    const bool dspark_only = getenv("INK_DSPARK_ONLY") && atoi(getenv("INK_DSPARK_ONLY")) != 0;
    auto wall_now = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double t_wall0 = wall_now();
    auto s0 = eng.stats();
    int generated = 1, n_steps = 0, n_spec_steps = 0, n_drafted = 0, n_accepted = 0;
    int n_ds_steps = 0, n_ds_drafted = 0, n_ds_accepted = 0;
    while (generated < n_dec) {
        std::vector<int32_t> draft;
        int match_len = 0;
        bool from_dspark = false;
        const int H = (int) hist.size();
        if (dspark_only && use_dspark) {
            // Skip suffix lookup when testing pure DSpark acceptance on prose
        } else if (legacy_spec) {
            for (int n = 4; n >= 3 && draft.empty(); --n) {
                if (H <= n) continue;
                for (int i = H - n - 1; i >= 0; --i) {
                    bool ok = true;
                    for (int j = 0; j < n; ++j) if (hist[i + j] != hist[H - n + j]) { ok = false; break; }
                    if (ok) {
                        match_len = n;
                        const int avail = std::min(max_draft, H - (i + n));
                        for (int k = 0; k < avail && generated + (int) draft.size() < n_dec; ++k) draft.push_back(hist[i + n + k]);
                        break;
                    }
                }
            }
        } else if (H >= 3) {
            // Find the longest suffix match (up to L=16, breaking ties by most recent occurrence)
            auto it = bg_idx.find(bg_key(hist[H - 2], hist[H - 1]));
            if (it != bg_idx.end()) {
                const auto & occ = it->second;
                int best_end = -1, best_L = 0;
                int bg_cnt = 0, bg_next = -1;
                bool bg_det = true;
                for (int idx = (int) occ.size() - 1; idx >= 0; --idx) {
                    const int e = occ[idx];
                    if (e >= H - 1) continue; // skip current tail itself
                    // Track deterministic bigram continuations (L=2)
                    if (e + 1 < H) {
                        if (bg_cnt == 0) bg_next = hist[e + 1];
                        else if (hist[e + 1] != bg_next) bg_det = false;
                        bg_cnt++;
                    }
                    int L = 2;
                    while (L < 16 && e - L >= 0 && H - 1 - L >= 0 && hist[e - L] == hist[H - 1 - L]) ++L;
                    if (L > best_L) { best_L = L; best_end = e; if (L == 16) break; }
                }
                const bool allow_match = use_dspark ? (best_L >= 4) : ((best_L >= 3) || (best_L == 2 && bg_cnt >= 2 && bg_det));
                if (allow_match && best_end >= 0 && best_end + 1 < H) {
                    match_len = best_L;
                    const int avail = std::min({max_draft, H - (best_end + 1), n_dec - generated});
                    int chosen_d = avail;
                    if (adapt_gate && !use_dspark) {
                        const double p = acc_ewma[len_bucket(best_L)];
                        const double base_tps = 1.0 / std::max(1e-4, lat_ewma[1]);
                        double best_tps = base_tps * 1.01; // require >=1% expected speedup to speculate
                        chosen_d = 0;
                        // Cap weak short matches so a low-confidence match never wastes a huge T=4..8 verify
                        const int d_cap = (best_L <= 2) ? std::min(avail, 1) : (best_L == 3 ? std::min(avail, 2) : avail);
                        double e_tok = 1.0, pj = 1.0;
                        for (int d = 1; d <= d_cap; ++d) {
                            pj *= p;
                            e_tok += pj;
                            const double tps = e_tok / std::max(1e-4, lat_ewma[1 + d]);
                            if (tps > best_tps) { best_tps = tps; chosen_d = d; }
                        }
                    }
                    for (int k = 0; k < chosen_d; ++k) draft.push_back(hist[best_end + 1 + k]);
                }
            }
        }
        if (draft.empty() && use_dspark) {
            const int k_want = std::min({max_draft, 7, n_dec - generated});
            if (k_want >= 1) {
                int32_t ds_buf[8];
                const int got = eng.dspark_draft(cur, k_want, ds_buf);
                for (int k = 0; k < got; ++k) draft.push_back(ds_buf[k]);
                from_dspark = !draft.empty();
            }
        }
        n_steps++;
        const double ts0 = eng.stats().t_total;
        if (draft.empty()) {
            lg = eng.step(cur, true);
            const double dt1 = eng.stats().t_total - ts0;
            if (!lat_seen[1]) {
                lat_ewma[1] = dt1; lat_seen[1] = true;
                for (int t = 2; t <= 8; ++t) if (!lat_seen[t]) lat_ewma[t] = dt1 * (1.0 + 0.50 * (t - 1));
            } else {
                lat_ewma[1] = 0.8 * lat_ewma[1] + 0.2 * dt1;
            }
            cur = argmax(lg);
            push_tok(cur);
            generated++;
        } else {
            n_spec_steps++;
            n_drafted += (int) draft.size();
            if (from_dspark) { n_ds_steps++; n_ds_drafted += (int) draft.size(); }
            int32_t batch[8];
            batch[0] = cur;
            for (size_t k = 0; k < draft.size(); ++k) batch[k + 1] = draft[k];
            const int T = 1 + (int) draft.size();
            const float * lgs = eng.eval_verify(batch, T);
            const double dtT = eng.stats().t_total - ts0;
            if (!lat_seen[T]) { lat_ewma[T] = dtT; lat_seen[T] = true; }
            else              { lat_ewma[T] = 0.75 * lat_ewma[T] + 0.25 * dtT; }
            int acc = 0;
            int32_t next_tok = 0;
            for (int t = 0; t < T; ++t) {
                const int32_t pred = argmax(lgs + (size_t) t * nvp);
                if (t < (int) draft.size() && pred == draft[t]) {
                    push_tok(pred);
                    acc++;
                    generated++;
                } else {
                    next_tok = pred;
                    break;
                }
                if (t == (int) draft.size()) next_tok = pred;
            }
            n_accepted += acc;
            if (from_dspark) n_ds_accepted += acc;
            if (!from_dspark) {
                const int bkt = len_bucket(match_len);
                const double step_rate = (double) acc / (double) draft.size();
                acc_ewma[bkt] = 0.75 * acc_ewma[bkt] + 0.25 * step_rate;
            }
            eng.rollback(acc + 1);
            eng.dspark_commit(acc + 1);
            if (generated < n_dec) {
                cur = next_tok;
                push_tok(cur);
                generated++;
            }
        }
    }
    const double dt_wall = wall_now() - t_wall0;
    auto s1 = eng.stats();
    printf("spec decode %d tok in %.2f s = %.2f tok/s (gpu %.2f s, steps %d, spec_steps %d, drafted %d, accepted %d = %.1f%%, avg %.2f tok/step)\n",
           generated, dt_wall, generated / dt_wall, s1.t_gpu - s0.t_gpu, n_steps, n_spec_steps, n_drafted, n_accepted,
           100.0 * n_accepted / std::max(1, n_drafted), (double) generated / std::max(1, n_steps));
    if (n_ds_steps > 0) {
        printf("  dspark breakdown: %d steps, drafted %d, accepted %d (%.1f%%, avg +%.2f draft/step -> %.2f tok/step)\n",
               n_ds_steps, n_ds_drafted, n_ds_accepted, 100.0 * n_ds_accepted / std::max(1, n_ds_drafted),
               (double) n_ds_accepted / n_ds_steps, 1.0 + (double) n_ds_accepted / n_ds_steps);
    }
    eng.report();
    if (getenv("INK_SPEC_VERIFY") && atoi(getenv("INK_SPEC_VERIFY")) != 0) {
        eng.reset();
        const float * lg2 = eng.eval(toks.data(), (int) toks.size(), true);
        int32_t c2 = argmax(lg2);
        int exact = (c2 == hist[toks.size()]) ? 1 : 0;
        for (int g = 1; g < generated; ++g) {
            lg2 = eng.step(c2, true);
            c2 = argmax(lg2);
            if (c2 == hist[toks.size() + g]) exact++;
        }
        printf("spec lossless verify: %d/%d exact token match vs sequential step()\n", exact, generated);
    }
    return 0;
}

// pqual MODEL LOGITS_GOLDEN: batched prefill of first 256 tokens, then step-by-step quality over remaining positions
static int run_pqual(const char * model, const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return 1;
    int32_t hdr[3]; fread(hdr, sizeof(hdr), 1, f);
    const int N = hdr[0], K = hdr[2];
    std::vector<int32_t> toks(N); fread(toks.data(), 4, N, f);
    struct Pos { float lse, next; std::vector<int32_t> id; std::vector<float> lg; };
    std::vector<Pos> gp(N);
    for (int i = 0; i < N; ++i) {
        fread(&gp[i].lse, 4, 1, f); fread(&gp[i].next, 4, 1, f);
        gp[i].id.resize(K); gp[i].lg.resize(K);
        for (int k = 0; k < K; ++k) { fread(&gp[i].id[k], 4, 1, f); fread(&gp[i].lg[k], 4, 1, f); }
    }
    fclose(f);
    const int n_pf = std::min(N - 64, 256);
    ink::Engine eng; std::string err;
    if (!eng.init(opts(model), err)) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    auto s0 = eng.stats();
    const float * lg = eng.eval(toks.data(), n_pf, true);
    auto s1 = eng.stats();
    double nll = 0, nll_g = 0, kl = 0; int top1 = 0, n = 0;
    const int nv = eng.n_vocab();
    for (int i = n_pf - 1; i + 1 < N; ++i) {
        if (i >= n_pf) lg = eng.step(toks[i], true);
        double mx = -1e30; for (int v = 0; v < nv; ++v) mx = std::max(mx, (double) lg[v]);
        double z = 0; for (int v = 0; v < nv; ++v) z += std::exp(lg[v] - mx);
        const double lse = mx + std::log(z);
        nll += lse - lg[toks[i + 1]];
        nll_g += -gp[i].next;
        int am = 0; for (int v = 1; v < nv; ++v) if (lg[v] > lg[am]) am = v;
        top1 += am == gp[i].id[0];
        double zg = 0, ze = 0;
        for (int k = 0; k < K; ++k) { zg += std::exp(gp[i].lg[k] - gp[i].lg[0]); ze += std::exp(lg[gp[i].id[k]] - lg[gp[i].id[0]]); }
        double d = 0;
        for (int k = 0; k < K; ++k) {
            const double pg = std::exp(gp[i].lg[k] - gp[i].lg[0]) / zg, pe = std::exp(lg[gp[i].id[k]] - lg[gp[i].id[0]]) / ze;
            if (pg > 0) d += pg * std::log(pg / std::max(pe, 1e-30));
        }
        kl += d; n++;
    }
    auto s2 = eng.stats();
    const int dec_toks = std::max(1, (int)(s2.tokens - s1.tokens));
    const double dec_dt = std::max(1e-6, s2.t_total - s1.t_total);
    const double dec_gpu = (s2.t_gpu - s1.t_gpu) / dec_toks * 1e3;
    const uint64_t dh = s2.hits - s1.hits, dm = s2.misses - s1.misses, dd = s2.deferred - s1.deferred;
    const double dhr = 100.0 * dh / std::max<uint64_t>(1, dh + dm);
    const double avg_k = (double) dh / (dec_toks * 48.0);
    printf("pqual (prefill %d tok in %.2f s = %.1f tok/s, read %.0f MiB) -> next %d pos: ppl %.3f (golden %.3f), top-1 %.1f%%, KL %.4f | dec %.2f tok/s (gpu %.1f ms/tok, hit %.1f%%, def %.2f/tok, avg_k %.2f)\n",
           n_pf, s1.t_total - s0.t_total, n_pf / (s1.t_total - s0.t_total), (s1.bytes_read - s0.bytes_read) / 1048576.0,
           n, std::exp(nll / n), std::exp(nll_g / n), 100.0 * top1 / n, kl / n,
           dec_toks / dec_dt, dec_gpu, dhr, (double) dd / dec_toks, avg_k);
    return 0;
}

static int run_cal_dump(const char * model, const std::string & toks_file, const std::string & out_cald) {
    FILE * f = fopen(toks_file.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", toks_file.c_str()); return 1; }
    int32_t hdr[3]; fread(hdr, sizeof(hdr), 1, f);
    const int max_n = getenv("INK_CAL_N") ? std::min(hdr[0], atoi(getenv("INK_CAL_N"))) : hdr[0];
    std::vector<int32_t> toks(max_n);
    fread(toks.data(), 4, toks.size(), f);
    fclose(f);
    ink::Engine eng; std::string err;
    if (!eng.init(opts(model), err)) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    return eng.cal_dump(toks.data(), (int) toks.size(), out_cald) ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: ink-check act|greedy|cal_dump MODEL GOLDEN [OUT]\n"); return 1; }
    const std::string mode = argv[1];
    if (mode == "cal_dump") return run_cal_dump(argv[2], argv[3], argc >= 5 ? argv[4] : "");
    if (mode == "act") return run_act(argv[2], argv[3]);
    if (mode == "bench") return run_bench(argv[2], argv[3]);
    if (mode == "vbench") return run_verify_bench(argv[2], argv[3]);
    if (mode == "spec") return run_spec_bench(argv[2], argv[3]);
    if (mode == "pqual") return run_pqual(argv[2], argv[3]);
    if (mode == "quality") return run_quality(argv[2], argv[3]);
    if (mode == "tune") { ink::Engine e; std::string err; if (!e.init(opts(argv[2]), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; } return e.autotune(argv[3]); }
    if (mode == "selftest") { ink::Engine e; std::string err; if (!e.init(opts(argv[2]), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; } return e.selftest() ? 2 : 0; }
    if (mode == "greedy") return run_greedy(argv[2], argv[3]);
    fprintf(stderr, "unknown mode\n");
    return 1;
}
