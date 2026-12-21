// smol-repack: Repack MoE experts from a GGUF model + disjoint calibration table into a contiguous
// popularity-sorted .q4pack file for Apple Silicon NVMe streaming.
//
// Usage:
//   smol-repack MODEL.gguf --calib calib_disjoint.bin --out Qwen4-35B-A3B-IQ1_M-hot128.q4pack [--top-k 128]

#include "core/gguf_utils.h"
#include "smol/q4pack.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

static uint64_t align4096(uint64_t v) { return (v + 4095ull) & ~4095ull; }
static double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: smol-repack MODEL.gguf --out OUT.q4pack [--calib CALIB.bin] [--top-k N]\n");
        return 1;
    }
    std::string model_path = argv[1];
    std::string calib_path;
    std::string out_path;
    int top_k = 256;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--calib" && i + 1 < argc)      calib_path = argv[++i];
        else if (a == "--out" && i + 1 < argc)   out_path   = argv[++i];
        else if (a == "--top-k" && i + 1 < argc) top_k      = atoi(argv[++i]);
    }
    if (out_path.empty()) {
        fprintf(stderr, "smol-repack: --out is required\n");
        return 1;
    }

    smol::GGUFFile gguf;
    std::string err;
    if (!gguf.open(model_path, err)) {
        fprintf(stderr, "smol-repack: %s\n", err.c_str());
        return 1;
    }

    const std::string arch = gguf.get_str("general.architecture", "qwen4exp");
    auto k = [&](const std::string & s) { return arch + "." + s; };
    const int block_count  = (int) gguf.get_u32(k("block_count"), 40);
    const int nextn_layers = (int) gguf.get_u32(k("nextn_predict_layers"), 0);
    const int n_layer      = (block_count - nextn_layers > 0) ? (block_count - nextn_layers) : block_count;
    const int n_expert     = (int) gguf.get_u32(k("expert_count"), 256);
    const int k_pack       = std::clamp(top_k, 1, n_expert);

    std::vector<float> mass((size_t) n_layer * n_expert, 1.0f);
    bool has_calib = false;
    if (!calib_path.empty()) {
        FILE * fc = fopen(calib_path.c_str(), "rb");
        if (!fc) {
            fprintf(stderr, "smol-repack: cannot open calib file %s\n", calib_path.c_str());
            return 1;
        }
        int32_t hdr[2] = {0, 0};
        if (fread(hdr, sizeof(int32_t), 2, fc) != 2 || hdr[0] != n_layer || hdr[1] != n_expert ||
            fread(mass.data(), sizeof(float), mass.size(), fc) != mass.size()) {
            fprintf(stderr, "smol-repack: invalid calib file %s (got %dx%d, expected %dx%d)\n",
                    calib_path.c_str(), hdr[0], hdr[1], n_layer, n_expert);
            fclose(fc);
            return 1;
        }
        fclose(fc);
        has_calib = true;
    }

    struct SrcLayer {
        uint64_t gu_off = 0, up_off = 0, dn_off = 0;
        uint64_t gu_bytes = 0, up_bytes = 0, dn_bytes = 0;
        ggml_type gu_type = GGML_TYPE_COUNT, up_type = GGML_TYPE_COUNT, dn_type = GGML_TYPE_COUNT;
        bool split_gu = false;
        bool ok = false;
    };
    std::vector<SrcLayer> src(n_layer);
    std::vector<smol::Q4PackLayerMeta> meta(n_layer);
    std::vector<int32_t> expert_rank((size_t) n_layer * n_expert, -1);
    std::vector<int32_t> rank_to_expert((size_t) n_layer * n_expert, -1);

    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const auto * t_gu = gguf.find(p + "ffn_gate_up_exps.weight");
        const auto * t_g  = gguf.find(p + "ffn_gate_exps.weight");
        const auto * t_u  = gguf.find(p + "ffn_up_exps.weight");
        const auto * t_dn = gguf.find(p + "ffn_down_exps.weight");
        if (!t_dn || (!t_gu && !(t_g && t_u))) continue;

        auto & s = src[il];
        s.ok       = true;
        s.dn_type  = t_dn->type;
        s.dn_off   = t_dn->file_off;
        s.dn_bytes = t_dn->nbytes / (uint64_t) n_expert;
        if (t_gu) {
            s.split_gu = false;
            s.gu_type  = t_gu->type;
            s.gu_off   = t_gu->file_off;
            s.gu_bytes = t_gu->nbytes / (uint64_t) n_expert;
        } else {
            s.split_gu = true;
            s.gu_type  = t_g->type;
            s.up_type  = t_u->type;
            s.gu_off   = t_g->file_off;
            s.up_off   = t_u->file_off;
            s.gu_bytes = t_g->nbytes / (uint64_t) n_expert;
            s.up_bytes = t_u->nbytes / (uint64_t) n_expert;
        }

        // Sort experts in descending popularity order for this layer
        std::vector<int> ord(n_expert);
        std::iota(ord.begin(), ord.end(), 0);
        if (has_calib) {
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                return mass[(size_t) il * n_expert + a] > mass[(size_t) il * n_expert + b];
            });
        }
        for (int r = 0; r < k_pack; ++r) {
            const int ex = ord[r];
            expert_rank[(size_t) il * n_expert + ex]   = r;
            rank_to_expert[(size_t) il * n_expert + r] = ex;
        }

        auto & m = meta[il];
        m.count    = (uint32_t) k_pack;
        m.split_gu = s.split_gu ? 1u : 0u;
        m.gu_type  = (uint32_t) s.gu_type;
        m.up_type  = (uint32_t) s.up_type;
        m.dn_type  = (uint32_t) s.dn_type;
        m.gu_bytes = s.gu_bytes;
        m.up_bytes = s.up_bytes;
        m.dn_bytes = s.dn_bytes;
    }

    // Compute 4096-byte aligned file layout
    smol::Q4PackHeader hdr{};
    memcpy(hdr.magic, smol::Q4PACK_MAGIC, 4);
    hdr.version      = smol::Q4PACK_VERSION;
    hdr.n_layers     = (uint32_t) n_layer;
    hdr.n_experts    = (uint32_t) n_expert;
    hdr.n_packed_max = (uint32_t) k_pack;
    hdr.flags        = has_calib ? 1u : 0u;

    uint64_t cur_off = sizeof(hdr)
                     + meta.size() * sizeof(smol::Q4PackLayerMeta)
                     + expert_rank.size() * sizeof(int32_t)
                     + rank_to_expert.size() * sizeof(int32_t)
                     + mass.size() * sizeof(float);
    cur_off = align4096(cur_off);

    uint64_t total_payload = 0;
    for (int il = 0; il < n_layer; ++il) {
        if (!src[il].ok) continue;
        meta[il].data_off = cur_off;
        const uint64_t stride = meta[il].gu_bytes + meta[il].up_bytes + meta[il].dn_bytes;
        const uint64_t lbytes = (uint64_t) meta[il].count * stride;
        total_payload += lbytes;
        cur_off = align4096(cur_off + lbytes);
    }

    FILE * fout = fopen(out_path.c_str(), "wb");
    if (!fout) {
        fprintf(stderr, "smol-repack: cannot create %s\n", out_path.c_str());
        return 1;
    }
    const double t0 = now_s();
    fprintf(stderr, "smol-repack: packing %d layers x top-%d/%d experts -> %s (%.2f GiB, calib=%s)\n",
            n_layer, k_pack, n_expert, out_path.c_str(),
            (double) cur_off / (1024.0 * 1024.0 * 1024.0),
            has_calib ? calib_path.c_str() : "none");

    fwrite(&hdr, sizeof(hdr), 1, fout);
    fwrite(meta.data(), sizeof(smol::Q4PackLayerMeta), meta.size(), fout);
    fwrite(expert_rank.data(), sizeof(int32_t), expert_rank.size(), fout);
    fwrite(rank_to_expert.data(), sizeof(int32_t), rank_to_expert.size(), fout);
    fwrite(mass.data(), sizeof(float), mass.size(), fout);

    std::vector<uint8_t> pad(4096, 0);
    std::vector<uint8_t> buf;
    for (int il = 0; il < n_layer; ++il) {
        if (!src[il].ok) continue;
        const auto & s = src[il];
        const auto & m = meta[il];
        const uint64_t pos_now = (uint64_t) ftello(fout);
        if (m.data_off > pos_now) {
            fwrite(pad.data(), 1, (size_t) (m.data_off - pos_now), fout);
        }
        const uint64_t stride = m.gu_bytes + m.up_bytes + m.dn_bytes;
        buf.resize((size_t) stride);
        for (uint32_t r = 0; r < m.count; ++r) {
            const int ex = rank_to_expert[(size_t) il * n_expert + r];
            uint8_t * dst = buf.data();
            if (pread(gguf.fd_nocache, dst, m.gu_bytes, (off_t) (s.gu_off + (uint64_t) ex * m.gu_bytes)) != (ssize_t) m.gu_bytes) {
                fprintf(stderr, "smol-repack: pread gate failed L%d E%d\n", il, ex); return 1;
            }
            dst += m.gu_bytes;
            if (s.split_gu) {
                if (pread(gguf.fd_nocache, dst, m.up_bytes, (off_t) (s.up_off + (uint64_t) ex * m.up_bytes)) != (ssize_t) m.up_bytes) {
                    fprintf(stderr, "smol-repack: pread up failed L%d E%d\n", il, ex); return 1;
                }
                dst += m.up_bytes;
            }
            if (pread(gguf.fd_nocache, dst, m.dn_bytes, (off_t) (s.dn_off + (uint64_t) ex * m.dn_bytes)) != (ssize_t) m.dn_bytes) {
                fprintf(stderr, "smol-repack: pread down failed L%d E%d\n", il, ex); return 1;
            }
            if (fwrite(buf.data(), 1, (size_t) stride, fout) != (size_t) stride) {
                fprintf(stderr, "smol-repack: fwrite failed L%d r%u\n", il, r); return 1;
            }
        }
    }
    fclose(fout);
    const double dt = now_s() - t0;
    fprintf(stderr, "smol-repack: wrote %.2f GiB in %.2f s (%.1f MiB/s)\n",
            (double) total_payload / (1024.0 * 1024.0 * 1024.0), dt,
            (double) total_payload / (1048576.0 * std::max(dt, 1e-6)));
    return 0;
}
