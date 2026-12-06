// ink-tok: Tokenize one or more clean text files with a GGUF model's tokenizer into a binary int32 token file.
// Usage: ink-tok MODEL.gguf OUT_TOKS.bin MAX_TOKENS FILE1 [FILE2 ...]
#include "common.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: ink-tok MODEL.gguf OUT_TOKS.bin MAX_TOKENS FILE1 [FILE2 ...]\n");
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string out_path   = argv[2];
    const int max_toks           = atoi(argv[3]);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "ink-tok: failed to load vocab from %s\n", model_path.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<int32_t> all_toks;
    all_toks.reserve((size_t) max_toks + 1024);
    for (int fi = 4; fi < argc && (int) all_toks.size() < max_toks; ++fi) {
        std::ifstream f(argv[fi]);
        if (!f) { fprintf(stderr, "ink-tok: warning: cannot open %s\n", argv[fi]); continue; }
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();
        if (text.empty()) continue;
        std::vector<llama_token> t(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), t.data(), (int32_t) t.size(), false, true);
        if (n < 0) {
            t.resize((size_t) -n);
            n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), t.data(), (int32_t) t.size(), false, true);
        }
        if (n > 0) {
            const int take = std::min(n, max_toks - (int) all_toks.size());
            all_toks.insert(all_toks.end(), t.begin(), t.begin() + take);
        }
    }
    llama_model_free(model);
    llama_backend_free();

    FILE * out = fopen(out_path.c_str(), "wb");
    if (!out) { fprintf(stderr, "ink-tok: cannot write %s\n", out_path.c_str()); return 1; }
    int32_t hdr[3] = {(int32_t) all_toks.size(), 0, 0};
    fwrite(hdr, sizeof(hdr), 1, out);
    fwrite(all_toks.data(), sizeof(int32_t), all_toks.size(), out);
    fclose(out);
    printf("ink-tok: wrote %zu tokens to %s\n", all_toks.size(), out_path.c_str());
    return 0;
}
