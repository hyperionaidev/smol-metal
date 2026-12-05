// smol-inspect: inspect any GGUF model and report Apple Silicon RAM / SSD budget breakdown.
#include "core/gguf_utils.h"
#include "smol/registry.h"

#include <cstdio>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: smol-inspect MODEL.gguf\n");
        return 1;
    }
    smol::GGUFFile gf;
    std::string err;
    if (!gf.open(argv[1], err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const std::string arch = gf.get_str("general.architecture", "unknown");
    const std::string name = gf.get_str("general.name", "unnamed");
    size_t tot_bytes = 0, exp_bytes = 0, ple_bytes = 0, emb_bytes = 0, res_bytes = 0;
    for (const auto & [tname, ti] : gf.tensors) {
        tot_bytes += ti.nbytes;
        if (tname.find("_exps.weight") != std::string::npos) {
            exp_bytes += ti.nbytes;
        } else if (tname.find("per_layer_token_embd") != std::string::npos) {
            ple_bytes += ti.nbytes;
        } else if (tname == "token_embd.weight") {
            emb_bytes += ti.nbytes;
        } else {
            res_bytes += ti.nbytes;
        }
    }

    printf("Model:          %s\n", name.c_str());
    printf("Architecture:   %s\n", arch.c_str());
    printf("Total tensors:  %zu (%.2f GiB)\n", gf.tensors.size(), tot_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  Resident:     %.1f MiB (dense attn/SSM/HC/router/shared/LM-head)\n", res_bytes / 1048576.0);
    printf("  MoE experts:  %.2f GiB (streamed via ExpertCache + MTLIOCommandQueue)\n", exp_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  Token embd:   %.1f MiB (lazy SSD pread)\n", emb_bytes / 1048576.0);
    if (ple_bytes > 0) {
        printf("  Engram/PLE:   %.2f GiB (0 MiB wired RAM, lazy SSD n-gram lookup)\n", ple_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    bool supported = false;
    for (const auto & a : smol::supported_archs()) if (a == arch) supported = true;
    printf("smol-metal:     %s\n", supported ? "SUPPORTED" : "not yet supported");
    return 0;
}
