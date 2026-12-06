// golden: reference outputs from llama.cpp for the inkling-metal engine.
//   GOLDEN_MODE=act    GOLDEN_OUT=dir   [GOLDEN_FILTER=regex]  dump named F32/I32 graph tensors of one forward pass
//   GOLDEN_MODE=greedy GOLDEN_OUT=file  [GOLDEN_N=128]         greedy continuation: token ids + top-5 logits per step
//   GOLDEN_MODE=logits GOLDEN_OUT=file                         per position: logsumexp, next-token logprob, top-128 logits
// The prompt comes from the usual -p / -f flags; GOLDEN_CHAT=1 wraps it as one user turn with the model's chat template.
// All other flags are llama.cpp's (model, -c, -ub, -cmoe, --moe-cache-mib ...).
#include "arg.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <regex>
#include <string>
#include <vector>

static std::string env(const char * k, const char * d) { const char * v = getenv(k); return v ? v : d; }

struct dump_ctx {
    std::string dir;
    std::regex  filter;
    std::map<std::string, int> seen;
    FILE * index = nullptr;
    std::vector<uint8_t> buf;
};

static bool dump_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * d = (dump_ctx *) ud;
    const bool want = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32) && std::regex_match(t->name, d->filter);
    if (ask) {
        return want;
    }
    if (!want) {
        return true;
    }
    const int k = d->seen[t->name]++;
    if (!ggml_is_contiguous(t)) {
        fprintf(d->index, "%s\t%d\tSKIP_NONCONT\n", t->name, k);
        return true;
    }
    d->buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, d->buf.data(), 0, d->buf.size());
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s__%d.bin", d->dir.c_str(), t->name, k);
    FILE * f = fopen(path, "wb");
    fwrite(d->buf.data(), 1, d->buf.size(), f);
    fclose(f);
    fprintf(d->index, "%s\t%d\t%s\t%lld\t%lld\t%lld\t%lld\n", t->name, k, ggml_type_name(t->type),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    return true;
}

static std::vector<llama_token> make_prompt(llama_context * ctx, const llama_model * model, const std::string & text) {
    std::string s = text;
    if (env("GOLDEN_CHAT", "0") == "1") {
        auto tmpls = common_chat_templates_init(model, "");
        common_chat_templates_inputs in;
        common_chat_msg m;
        m.role = "user";
        m.content = text;
        in.messages = {m};
        in.add_generation_prompt = true;
        s = common_chat_templates_apply(tmpls.get(), in).prompt.str();
    }
    return common_tokenize(ctx, s, false, true);
}

// processes tokens from position pos0 in batches of n_batch; marks every token as output if all_out
static bool process(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, bool all_out, int n_batch) {
    for (size_t i = 0; i < toks.size(); i += n_batch) {
        common_batch b(ctx);
        const size_t n = std::min<size_t>(n_batch, toks.size() - i);
        for (size_t j = 0; j < n; ++j) {
            b.add(toks[i + j], pos0 + (int) (i + j), 0, all_out || i + j + 1 == toks.size());
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            return false;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    const std::string mode = env("GOLDEN_MODE", "act");
    const std::string out  = env("GOLDEN_OUT", "golden-out");

    dump_ctx dc;
    if (mode == "act") {
        dc.dir    = out;
        dc.filter = std::regex(env("GOLDEN_FILTER",
            "(l_out|attn_out|ffn_inp|ffn_out|Qcur|Kcur|Vcur|Rcur|ffn_moe_topk|ffn_moe_weights_scaled|ffn_moe_logits|ffn_moe_out)-[0-9]+|result_norm|result_output"));
        dc.index  = fopen((out + "/index.tsv").c_str(), "w");
        if (!dc.index) {
            fprintf(stderr, "cannot write %s/index.tsv\n", out.c_str());
            return 1;
        }
        params.cb_eval = dump_cb;
        params.cb_eval_user_data = &dc;
    }
    params.warmup = false;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) {
        fprintf(stderr, "init failed\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_batch = params.n_batch;

    std::vector<llama_token> toks = make_prompt(ctx, model, params.prompt);
    fprintf(stderr, "golden: mode=%s, %zu prompt tokens, n_vocab=%d\n", mode.c_str(), toks.size(), n_vocab);

    if (mode == "act") {
        FILE * f = fopen((out + "/tokens.txt").c_str(), "w");
        for (auto t : toks) fprintf(f, "%d\n", t);
        fclose(f);
        if (!process(ctx, toks, 0, true, n_batch)) return 1;
        fclose(dc.index);
    } else if (mode == "logits") {
        if (!process(ctx, toks, 0, true, n_batch)) return 1;
        FILE * f = fopen(out.c_str(), "wb");
        const int K = 128;
        const int32_t hdr[3] = {(int32_t) toks.size(), n_vocab, K};
        fwrite(hdr, sizeof(hdr), 1, f);
        fwrite(toks.data(), sizeof(llama_token), toks.size(), f);
        std::vector<int> idx(n_vocab);
        for (size_t i = 0; i < toks.size(); ++i) {
            const float * lg = llama_get_logits_ith(ctx, (int32_t) i);
            double mx = -INFINITY;
            for (int v = 0; v < n_vocab; ++v) mx = std::max(mx, (double) lg[v]);
            double s = 0;
            for (int v = 0; v < n_vocab; ++v) s += std::exp(lg[v] - mx);
            const float lse = (float) (mx + std::log(s));
            const float next = i + 1 < toks.size() ? lg[toks[i + 1]] - lse : 0.0f;
            for (int v = 0; v < n_vocab; ++v) idx[v] = v;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
            fwrite(&lse, 4, 1, f);
            fwrite(&next, 4, 1, f);
            for (int k = 0; k < K; ++k) { fwrite(&idx[k], 4, 1, f); fwrite(&lg[idx[k]], 4, 1, f); }
        }
        fclose(f);
    } else if (mode == "greedy") {
        const int N = atoi(env("GOLDEN_N", "128").c_str());
        if (!process(ctx, toks, 0, false, n_batch)) return 1;
        FILE * f = fopen(out.c_str(), "w");
        fprintf(f, "{\"prompt\": [");
        for (size_t i = 0; i < toks.size(); ++i) fprintf(f, "%s%d", i ? "," : "", toks[i]);
        fprintf(f, "], \"steps\": [\n");
        int pos = (int) toks.size();
        std::vector<int> idx(n_vocab);
        for (int s = 0; s < N; ++s) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            for (int v = 0; v < n_vocab; ++v) idx[v] = v;
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
            const llama_token t = idx[0];
            fprintf(f, "%s{\"token\": %d, \"top5\": [", s ? ",\n" : "", t);
            for (int k = 0; k < 5; ++k) fprintf(f, "%s[%d, %.6f]", k ? "," : "", idx[k], lg[idx[k]]);
            fprintf(f, "]}");
            fflush(f);
            if (llama_vocab_is_eog(vocab, t)) break;
            if (!process(ctx, {t}, pos++, false, n_batch)) return 1;
        }
        fprintf(f, "\n]}\n");
        fclose(f);
    } else {
        fprintf(stderr, "unknown GOLDEN_MODE %s\n", mode.c_str());
        return 1;
    }
    llama_backend_free();
    fprintf(stderr, "golden: done\n");
    return 0;
}
