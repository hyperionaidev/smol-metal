// smol-check: unified benchmark & smoke-test harness for smol-metal (Qwen4-35B-A3B & Inkling-2-Mini).
#import <Foundation/Foundation.h>
#include "smol/engine.h"
#include "smol/registry.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#ifndef SMOL_SHADER_DIR
#define SMOL_SHADER_DIR "./shaders"
#endif

static double wall_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: smol-check MODEL.gguf [--ctx N] [--ubatch N] [--cache-mib N] [--prompt-tok N] [--decode N]\n");
        return 1;
    }
    smol::Options opt;
    opt.model      = argv[1];
    opt.shader_dir = getenv("SMOL_SHADER_DIR") ? getenv("SMOL_SHADER_DIR") : SMOL_SHADER_DIR;
    opt.verbose    = true;
    int n_prompt   = 128;
    int n_decode   = 32;
    std::vector<int32_t> custom_tokens;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc)        opt.n_ctx     = atoi(argv[++i]);
        else if (a == "--ubatch" && i + 1 < argc) opt.ubatch    = atoi(argv[++i]);
        else if (a == "--cache-mib" && i + 1 < argc) opt.cache_mib = (size_t) atoi(argv[++i]);
        else if (a == "--prompt-tok" && i + 1 < argc) n_prompt  = atoi(argv[++i]);
        else if (a == "--decode" && i + 1 < argc)     n_decode  = atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) custom_tokens.push_back(atoi(tok.c_str()));
        }
    }

    // Load vocab strings from GGUF for human-readable output
    std::vector<std::string> vocab;
    {
        gguf_init_params gp = { true, nullptr };
        gguf_context * gctx = gguf_init_from_file(opt.model.c_str(), gp);
        if (gctx) {
            int64_t kid = gguf_find_key(gctx, "tokenizer.ggml.tokens");
            if (kid >= 0) {
                size_t nv = gguf_get_arr_n(gctx, kid);
                vocab.resize(nv);
                for (size_t i = 0; i < nv; ++i) vocab[i] = gguf_get_arr_str(gctx, kid, i);
            }
            gguf_free(gctx);
        }
    }

    smol::Engine eng;
    std::string err;
    const double t_init0 = wall_s();
    if (!eng.init(opt, err)) {
        fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }
    printf("smol-check: loaded arch=%s n_vocab=%d in %.2f s\n",
           eng.arch_name().c_str(), eng.n_vocab(), wall_s() - t_init0);

    std::vector<int32_t> prompt;
    if (!custom_tokens.empty()) {
        prompt = custom_tokens;
        n_prompt = (int) prompt.size();
    } else {
        prompt.resize(n_prompt);
        for (int i = 0; i < n_prompt; ++i) prompt[i] = 100 + (i % 5000);
    }

    const double tp0 = wall_s();
    const float * lg = eng.eval(prompt.data(), n_prompt, true);
    const double tp1 = wall_s();
    printf("prefill %d tok: %.2f s = %.1f tok/s\n", n_prompt, tp1 - tp0, n_prompt / std::max(1e-6, tp1 - tp0));

    int32_t next_tok = (int32_t) (std::max_element(lg, lg + eng.n_vocab()) - lg);
    if (!custom_tokens.empty()) printf("output: ");
    const double td0 = wall_s();
    for (int i = 0; i < n_decode; ++i) {
        if (!custom_tokens.empty()) {
            std::string piece = (next_tok >= 0 && next_tok < (int32_t) vocab.size()) ? vocab[next_tok] : "?";
            printf("[%d:%s] ", next_tok, piece.c_str());
            fflush(stdout);
        }
        lg = eng.step(next_tok, true);
        next_tok = (int32_t) (std::max_element(lg, lg + eng.n_vocab()) - lg);
    }
    if (!custom_tokens.empty()) printf("\n");
    const double td1 = wall_s();
    const auto & s = eng.stats();
    const double hit_pct = (s.hits + s.misses) > 0 ? 100.0 * s.hits / (s.hits + s.misses) : 0.0;
    printf("decode  %d tok: %.2f s = %.2f tok/s (hit %.1f%%, read %.0f MiB, ple_reads %llu)\n",
           n_decode, td1 - td0, n_decode / std::max(1e-6, td1 - td0),
           hit_pct, s.bytes_read / 1048576.0, (unsigned long long) s.ple_reads);
    return 0;
}
