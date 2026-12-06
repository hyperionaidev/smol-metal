// ink-vcfg-gen: Generate calibrated 592-byte VcfgSection presets exploiting the M1 48-visit sensitivity audit
// (P1 L07-10 & P2 L07-10 have low moe_rel 0.21-0.29 / cos_io 0.955-0.970).
// Usage: ink-vcfg-gen OUT_DIR
#include "inkpack_spec.h"

#include <cstdio>
#include <cstring>
#include <string>

static bool write_vcfg(const std::string & path, const ink_spec::VcfgSection & v) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); return false; }
    fwrite(&v, sizeof(v), 1, f);
    fclose(f);
    printf("wrote %s (%zu B)\n", path.c_str(), sizeof(v));
    return true;
}

static ink_spec::VcfgSection make_preset(int pre_tk, int pre_mk, float pre_tp,
                                         int p0_tk,  int p0_mk,  float p0_tp,
                                         int p1_tk,  int p1_mk,  float p1_tp,
                                         int p1lo_tk,int p1lo_mk,float p1lo_tp,
                                         int p2_tk,  int p2_mk,  float p2_tp,
                                         int p2lo_tk,int p2lo_mk,float p2lo_tp,
                                         int coda_tk,int coda_mk,float coda_tp) {
    ink_spec::VcfgSection v{};
    v.magic    = ink_spec::TAG_VCFG;
    v.version  = 1;
    v.n_visits = 48;
    v.flags    = 1; // res_top_p
    for (int il = 0; il < 48; ++il) {
        if (il < 6) { // Prelude L00..05
            v.topk[il] = pre_tk; v.min_k[il] = pre_mk; v.top_p[il] = pre_tp;
        } else if (il < 18) { // Core Pass 0 L06..17
            v.topk[il] = p0_tk; v.min_k[il] = p0_mk; v.top_p[il] = p0_tp;
        } else if (il < 24) { // Coda L18..23
            v.topk[il] = coda_tk; v.min_k[il] = coda_mk; v.top_p[il] = coda_tp;
        } else if (il < 36) { // Core Pass 1 L06..17 (il 25..28 = L07..10)
            const bool low = (il >= 25 && il <= 28);
            v.topk[il] = low ? p1lo_tk : p1_tk;
            v.min_k[il] = low ? p1lo_mk : p1_mk;
            v.top_p[il] = low ? p1lo_tp : p1_tp;
        } else { // Core Pass 2 L06..17 (il 37..40 = L07..10)
            const bool low = (il >= 37 && il <= 40);
            v.topk[il] = low ? p2lo_tk : p2_tk;
            v.min_k[il] = low ? p2lo_mk : p2_mk;
            v.top_p[il] = low ? p2lo_tp : p2_tp;
        }
    }
    return v;
}

int main(int argc, char ** argv) {
    const std::string dir = argc >= 2 ? argv[1] : ".";
    // Qual (~avg_k 6.6): ultra-safe >=93.5-94% top-1 preset (full Prelude/Coda, trims only low-delta P1/P2 L07-10)
    auto qual = make_preset(8, 7, 0.97f,  8, 5, 0.92f,  7, 4, 0.88f,  5, 3, 0.82f,  7, 4, 0.88f,  5, 2, 0.78f,  8, 7, 0.97f);
    // Mild (~avg_k 5.8): targets >=92.5-93.5% top-1 with ~25% less MoE compute/DRAM on BOTH prefill and decode
    auto mild = make_preset(8, 6, 0.94f,  7, 4, 0.88f,  6, 3, 0.85f,  5, 2, 0.78f,  6, 3, 0.84f,  4, 2, 0.72f,  8, 6, 0.94f);
    // Fast (~avg_k 4.8): targets >=90.5-92% top-1 with ~38% less MoE compute/DRAM on BOTH prefill and decode
    auto fast = make_preset(7, 5, 0.90f,  6, 3, 0.84f,  5, 3, 0.80f,  4, 2, 0.70f,  5, 2, 0.78f,  3, 1, 0.65f,  7, 5, 0.90f);
    write_vcfg(dir + "/vcfg_qual.bin", qual);
    write_vcfg(dir + "/vcfg_mild.bin", mild);
    write_vcfg(dir + "/vcfg_fast.bin", fast);
    return 0;
}
