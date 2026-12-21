// Generalized RAM + SSD MoE Expert Cache for Apple Silicon (Metal + MTLIOCommandQueue + Aged-LFU).
// Supports any number of layers, any expert count (e.g. 128 or 256), and mixed quant groups.
#pragma once

#include "core/metal_runtime.h"
#include "core/gguf_utils.h"
#include "smol/engine.h"
#include "smol/q4pack.h"

#include <dispatch/dispatch.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace smol {

struct ExpertLayerDesc {
    int       group = 0;
    uint64_t  gu_off = 0, dn_off = 0; // or gate_off/up_off if split
    uint64_t  up_off = 0;             // non-zero if ffn_gate_exps & ffn_up_exps are separate tensors
    size_t    gu_bytes = 0, up_bytes = 0, dn_bytes = 0;
    ggml_type gu_type = GGML_TYPE_Q4_K;
    ggml_type up_type = GGML_TYPE_Q4_K;
    ggml_type dn_type = GGML_TYPE_Q4_K;
};

struct ExpertGroup {
    ggml_type gu_type = GGML_TYPE_Q4_K;
    ggml_type up_type = GGML_TYPE_Q4_K;
    ggml_type dn_type = GGML_TYPE_Q4_K;
    bool      split_gu = false;       // true when gate & up are separate tensors
    size_t    gu_bytes = 0, up_bytes = 0, dn_bytes = 0, stride = 0;
    int       n_slots = 0;

    id<MTLBuffer> gu_bank = nil;      // [n_slots * gu_bytes]
    id<MTLBuffer> up_bank = nil;      // [n_slots * up_bytes] if split_gu
    id<MTLBuffer> dn_bank = nil;      // [n_slots * dn_bytes]

    std::unordered_map<int64_t, int> slot_of; // key = layer * n_experts + ex -> slot
    std::vector<int64_t>             key_of;
    std::unique_ptr<std::atomic<int>[]> pending;
    std::list<int>                   lru;
    std::vector<std::list<int>::iterator> pos;
    std::vector<float>               lfu_score;
    int                              next_run = 0;
};

class ExpertCache {
public:
    int n_layers = 0;
    int n_experts = 0;
    std::vector<ExpertLayerDesc> layers;
    std::vector<ExpertGroup>     groups;
    id<MTLBuffer>                slot_map = nil; // [n_layers * n_experts] int32_t (>=0 slot, -1 SSD)

    // Optional contiguous popularity-sorted .q4pack sidecar (1-read misses + sequential startup pre-warm!)
    int                          pack_fd = -1;
    Q4PackHeader                 pack_hdr{};
    std::vector<Q4PackLayerMeta> pack_meta;
    std::vector<int32_t>         pack_rank; // [n_layers * n_experts] -> 0..count-1 or -1
    std::vector<int32_t>         pack_r2e;  // [n_layers * n_experts] -> expert id
    std::vector<float>           pack_mass; // [n_layers * n_experts]

    ~ExpertCache() {
        if (pack_fd >= 0) { close(pack_fd); pack_fd = -1; }
    }

    int32_t * slot_map_ptr() const { return slot_map ? (int32_t *) slot_map.contents : nullptr; }

    bool attach_pack(const std::string & path, bool verbose) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
#if defined(__APPLE__)
        fcntl(fd, F_NOCACHE, 1);
#endif
        Q4PackHeader hdr{};
        if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t) sizeof(hdr) ||
            memcmp(hdr.magic, Q4PACK_MAGIC, 4) != 0 || hdr.version != Q4PACK_VERSION ||
            (int) hdr.n_layers != n_layers || (int) hdr.n_experts != n_experts) {
            close(fd);
            return false;
        }
        std::vector<Q4PackLayerMeta> meta(n_layers);
        std::vector<int32_t> rank((size_t) n_layers * n_experts);
        std::vector<int32_t> r2e((size_t) n_layers * n_experts);
        std::vector<float>   mass((size_t) n_layers * n_experts);
        off_t off = (off_t) sizeof(hdr);
        auto rd = [&](void * dst, size_t n) -> bool {
            if (pread(fd, dst, n, off) != (ssize_t) n) return false;
            off += (off_t) n;
            return true;
        };
        if (!rd(meta.data(), meta.size() * sizeof(Q4PackLayerMeta)) ||
            !rd(rank.data(), rank.size() * sizeof(int32_t)) ||
            !rd(r2e.data(),  r2e.size()  * sizeof(int32_t)) ||
            !rd(mass.data(), mass.size() * sizeof(float))) {
            close(fd);
            return false;
        }
        // Validate per-layer byte sizes & types match GGUF
        for (int il = 0; il < n_layers; ++il) {
            if (meta[il].count == 0) continue;
            const auto & d = layers[il];
            if (meta[il].gu_bytes != d.gu_bytes || meta[il].up_bytes != d.up_bytes ||
                meta[il].dn_bytes != d.dn_bytes || (ggml_type) meta[il].gu_type != d.gu_type ||
                (ggml_type) meta[il].dn_type != d.dn_type) {
                close(fd);
                return false;
            }
        }
        if (pack_fd >= 0) close(pack_fd);
        pack_fd   = fd;
        pack_hdr  = hdr;
        pack_meta = std::move(meta);
        pack_rank = std::move(rank);
        pack_r2e  = std::move(r2e);
        pack_mass = std::move(mass);
        if (verbose) {
            fprintf(stderr, "smol: attached contiguous .q4pack %s (top-%u/%d experts/layer)\n",
                    path.c_str(), pack_hdr.n_packed_max, n_experts);
        }
        return true;
    }

    // Sequential multi-MB burst pre-warming directly from .q4pack (2.5-3x faster cold start, <=32 MiB staging!)
    bool warm_from_pack(int warm_pct, bool verbose) {
        if (pack_fd < 0 || pack_mass.empty()) return false;
        const double tw0 = now_s();
        const int pct_use = std::clamp(warm_pct, 10, 98);
        std::vector<int> layer_take(n_layers, 0);
        for (size_t g = 0; g < groups.size(); ++g) {
            const int n_slots = groups[g].n_slots;
            std::vector<std::pair<float, std::pair<int, int>>> cands;
            for (int il = 0; il < n_layers; ++il) {
                if (layers[il].group != (int) g || pack_meta[il].count == 0) continue;
                float lsum = 0.0f;
                for (int e = 0; e < n_experts; ++e) lsum += pack_mass[(size_t) il * n_experts + e];
                const float inv = lsum > 0.0f ? (1.0f / lsum) : 1.0f;
                for (uint32_t r = 0; r < pack_meta[il].count; ++r) {
                    const int ex = pack_r2e[(size_t) il * n_experts + r];
                    cands.push_back({pack_mass[(size_t) il * n_experts + ex] * inv, {il, (int) r}});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            const int take = std::min((int) cands.size(), std::max(1, (n_slots * pct_use) / 100));
            for (int i = 0; i < take; ++i) {
                const int il = cands[i].second.first;
                const int r  = cands[i].second.second;
                if (r + 1 > layer_take[il]) layer_take[il] = r + 1;
            }
        }

        // Pre-assign contiguous cache slots per layer
        struct WarmLayerJob { int il; int count; std::vector<int> slots; };
        std::vector<WarmLayerJob> wjobs;
        int32_t * smp = slot_map_ptr();
        size_t total_warm = 0;
        size_t total_bytes = 0;
        for (int il = 0; il < n_layers; ++il) {
            const int cnt = std::min(layer_take[il], (int) pack_meta[il].count);
            if (cnt <= 0) continue;
            auto & gr = groups[layers[il].group];
            WarmLayerJob wj;
            wj.il = il; wj.count = cnt; wj.slots.resize(cnt);
            for (int r = 0; r < cnt; ++r) {
                const int ex = pack_r2e[(size_t) il * n_experts + r];
                const int64_t key = (int64_t) il * n_experts + ex;
                const int vic = gr.lru.front();
                if (gr.key_of[vic] >= 0) {
                    gr.slot_of.erase(gr.key_of[vic]);
                    if (smp) smp[gr.key_of[vic]] = -1;
                }
                gr.key_of[vic] = key;
                gr.slot_of[key] = vic;
                if (smp) smp[key] = vic;
                gr.lfu_score[vic] = 0.25f;
                gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[vic]);
                wj.slots[r] = vic;
            }
            total_warm  += (size_t) cnt;
            total_bytes += (size_t) cnt * gr.stride;
            wjobs.push_back(std::move(wj));
        }

        // Sequential 16-expert (~10.5 MiB) burst reads across 2 concurrent threads -> full NVMe bandwidth, ~21 MiB peak RAM!
        const int fd = pack_fd;
        dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            std::vector<uint8_t> stage;
            for (size_t wi = tid; wi < wjobs.size(); wi += 2) {
                const auto & wj = wjobs[wi];
                const auto & m  = pack_meta[wj.il];
                const auto & gr = groups[layers[wj.il].group];
                const size_t stride = gr.stride;
                const int chunk = 16;
                stage.resize((size_t) chunk * stride);
                for (int r0 = 0; r0 < wj.count; r0 += chunk) {
                    const int n = std::min(chunk, wj.count - r0);
                    const size_t nbytes = (size_t) n * stride;
                    const off_t foff = (off_t) (m.data_off + (uint64_t) r0 * stride);
                    if (pread(fd, stage.data(), nbytes, foff) != (ssize_t) nbytes) continue;
                    for (int j = 0; j < n; ++j) {
                        const int sl = wj.slots[r0 + j];
                        const uint8_t * p = stage.data() + (size_t) j * stride;
                        memcpy((uint8_t *) gr.gu_bank.contents + (size_t) sl * gr.gu_bytes, p, gr.gu_bytes);
                        p += gr.gu_bytes;
                        if (gr.split_gu) {
                            memcpy((uint8_t *) gr.up_bank.contents + (size_t) sl * gr.up_bytes, p, gr.up_bytes);
                            p += gr.up_bytes;
                        }
                        memcpy((uint8_t *) gr.dn_bank.contents + (size_t) sl * gr.dn_bytes, p, gr.dn_bytes);
                    }
                }
            }
        });

        if (verbose) {
            const double dt = now_s() - tw0;
            fprintf(stderr, "smol: sequentially pre-warmed %zu experts from .q4pack in %.2f s (%.1f MiB, %.0f MiB/s)\n",
                    total_warm, dt, total_bytes / 1048576.0, (total_bytes / 1048576.0) / std::max(dt, 1e-6));
        }
        return true;
    }

    // Read a single expert from .q4pack (1 contiguous pread) if present; returns false if caller should fall back to GGUF.
    bool read_expert_from_pack(int il, int ex, uint8_t * gu_dst, uint8_t * up_dst, uint8_t * dn_dst) const {
        if (pack_fd < 0) return false;
        const int32_t r = pack_rank[(size_t) il * n_experts + ex];
        if (r < 0) return false;
        const auto & m = pack_meta[il];
        const size_t stride = (size_t) (m.gu_bytes + m.up_bytes + m.dn_bytes);
        std::vector<uint8_t> tmp(stride);
        const off_t foff = (off_t) (m.data_off + (uint64_t) r * stride);
        if (pread(pack_fd, tmp.data(), stride, foff) != (ssize_t) stride) return false;
        const uint8_t * p = tmp.data();
        memcpy(gu_dst, p, (size_t) m.gu_bytes); p += m.gu_bytes;
        if (m.split_gu && up_dst) { memcpy(up_dst, p, (size_t) m.up_bytes); p += m.up_bytes; }
        memcpy(dn_dst, p, (size_t) m.dn_bytes);
        return true;
    }

    bool init(MetalRuntime & rt, int n_l, int n_e, const std::vector<ExpertLayerDesc> & descs,
              size_t cache_mib, bool verbose, std::string & err) {
        n_layers = n_l;
        n_experts = n_e;
        layers = descs;
        slot_map = rt.buf((size_t) n_layers * (size_t) n_experts * sizeof(int32_t));
        if (!slot_map) { err = "failed to allocate GPU slot_map"; return false; }
        int32_t * smp = (int32_t *) slot_map.contents;
        for (int i = 0; i < n_layers * n_experts; ++i) smp[i] = -1;

        // Group layers with identical (gu_type, dn_type, gu_bytes, up_bytes, dn_bytes)
        std::vector<int> layer_counts;
        for (int il = 0; il < n_layers; ++il) {
            auto & d = layers[il];
            int found = -1;
            for (size_t g = 0; g < groups.size(); ++g) {
                if (groups[g].gu_type == d.gu_type && groups[g].up_type == d.up_type && groups[g].dn_type == d.dn_type &&
                    groups[g].gu_bytes == d.gu_bytes && groups[g].up_bytes == d.up_bytes &&
                    groups[g].dn_bytes == d.dn_bytes) {
                    found = (int) g;
                    break;
                }
            }
            if (found < 0) {
                ExpertGroup gr;
                gr.gu_type  = d.gu_type;
                gr.up_type  = d.up_type;
                gr.dn_type  = d.dn_type;
                gr.split_gu = (d.up_bytes > 0);
                gr.gu_bytes = d.gu_bytes;
                gr.up_bytes = d.up_bytes;
                gr.dn_bytes = d.dn_bytes;
                gr.stride   = d.gu_bytes + d.up_bytes + d.dn_bytes;
                found = (int) groups.size();
                groups.push_back(std::move(gr));
                layer_counts.push_back(0);
            }
            d.group = found;
            layer_counts[found]++;
        }

        const size_t budget = cache_mib << 20;
        size_t total_model_exp = 0;
        for (size_t g = 0; g < groups.size(); ++g) {
            total_model_exp += (size_t) layer_counts[g] * (size_t) n_experts * groups[g].stride;
        }

        size_t used = 0;
        for (size_t g = 0; g < groups.size(); ++g) {
            auto & gr = groups[g];
            const size_t full_bytes = (size_t) layer_counts[g] * (size_t) n_experts * gr.stride;
            const double share = total_model_exp > 0 ? (double) full_bytes / (double) total_model_exp : 1.0;
            const size_t g_budget = std::min(full_bytes, (size_t) ((double) budget * share));
            gr.n_slots = std::max(std::min(n_experts, 32), (int) (g_budget / std::max<size_t>(1, gr.stride)));
            gr.n_slots = std::min(gr.n_slots, layer_counts[g] * n_experts);

            // Only mlock expert cache when small (<=2048 MiB); on 8 GB Macs wiring >3.5 GB triggers swap throttling!
            const bool pin_exp = (cache_mib <= 2048);
            gr.gu_bank = rt.buf_vm((size_t) gr.n_slots * gr.gu_bytes, pin_exp);
            if (gr.split_gu) gr.up_bank = rt.buf_vm((size_t) gr.n_slots * gr.up_bytes, pin_exp);
            gr.dn_bank = rt.buf_vm((size_t) gr.n_slots * gr.dn_bytes, pin_exp);
            if (!gr.gu_bank || !gr.dn_bank || (gr.split_gu && !gr.up_bank)) {
                err = "failed to allocate Metal expert cache banks";
                return false;
            }
            gr.key_of.assign(gr.n_slots, -1);
            gr.pending.reset(new std::atomic<int>[gr.n_slots]);
            for (int s = 0; s < gr.n_slots; ++s) gr.pending[s] = 0;
            gr.pos.resize(gr.n_slots);
            gr.lfu_score.assign(gr.n_slots, 0.0f);
            for (int s = 0; s < gr.n_slots; ++s) gr.pos[s] = gr.lru.insert(gr.lru.end(), s);
            used += (size_t) gr.n_slots * gr.stride;

            if (verbose) {
                fprintf(stderr, "smol: expert group %zu (%s+%s, %d layers): %d/%d slots (%.1f MiB)\n",
                        g, ggml_type_name(gr.gu_type), ggml_type_name(gr.dn_type),
                        layer_counts[g], gr.n_slots, layer_counts[g] * n_experts,
                        (double) gr.n_slots * gr.stride / 1048576.0);
            }
        }
        if (verbose) {
            fprintf(stderr, "smol: total expert cache %.1f MiB / %.1f MiB on disk\n",
                    used / 1048576.0, total_model_exp / 1048576.0);
        }
        return true;
    }

    // Fetch experts ex[0..n) for layer il into RAM banks; supports zero-CPU MTLIOCommandQueue -> MTLSharedEvent!
    void fetch(MetalRuntime & rt, IOPool & io, int fd_nocache, int il,
               const int * ex, int n, int32_t * slots, Stats & st,
               uint64_t * out_io_ev = nullptr, id<MTLIOCommandBuffer> * out_iocb = nullptr) {
        if (out_io_ev) *out_io_ev = 0;
        if (out_iocb)  *out_iocb  = nil;

        const auto & d = layers[il];
        auto & gr = groups[d.group];
        std::vector<char> pinned(gr.n_slots, 0);
        std::vector<int> miss;
        for (int i = 0; i < n; ++i) {
            const int64_t key = (int64_t) il * n_experts + ex[i];
            auto it = gr.slot_of.find(key);
            if (it != gr.slot_of.end()) {
                slots[i] = it->second;
                pinned[slots[i]] = 1;
                gr.lfu_score[slots[i]] = gr.lfu_score[slots[i]] * 0.995f + 1.0f;
                gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[slots[i]]);
                st.hits++;
            } else {
                slots[i] = -1;
                miss.push_back(i);
            }
        }
        if (miss.empty()) return;

        struct MtlIOJob { uint64_t off; size_t len; id<MTLBuffer> buf; size_t dst_off; };
        std::vector<MtlIOJob> mjobs;
        std::vector<IOPool::Job> jobs;

        // macOS MTLIOCommandQueue shines for small decode batches (<=8 misses -> zero-CPU SharedEvent),
        // while sorted multi-threaded pread (IOPool, USER_INITIATED) handles large prefill batches!
        // Optional override: SMOL_PF_IO=1 forces MTLIO for prefill too; SMOL_PF_IO=2 uses fd_cached (OS page cache).
        static const int pf_io_mode = getenv("SMOL_PF_IO") ? atoi(getenv("SMOL_PF_IO")) : 0;
        const bool use_mtlio_batch = rt.use_mtlio && rt.io_queue && rt.io_file &&
                                     (((int) miss.size() <= 8) || pf_io_mode == 1);

        struct PackJob { int il, ex, vic; uint64_t off; size_t stride; };
        std::vector<PackJob> pjobs;
        for (int idx : miss) {
            // Pick victim: lowest Aged-LFU among unpinned slots (fast scan of LRU front 32 entries)
            int vic = -1;
            float best_sc = 1e30f;
            int scanned = 0;
            for (int s : gr.lru) {
                if (pinned[s]) continue;
                if (gr.lfu_score[s] < best_sc) { best_sc = gr.lfu_score[s]; vic = s; }
                if (++scanned >= 32) break;
            }
            if (vic < 0) {
                for (int s : gr.lru) if (!pinned[s]) { vic = s; break; }
            }
            if (vic < 0) vic = 0;

            const int64_t key = (int64_t) il * n_experts + ex[idx];
            int32_t * smp = slot_map_ptr();
            if (gr.key_of[vic] >= 0) {
                gr.slot_of.erase(gr.key_of[vic]);
                if (smp) smp[gr.key_of[vic]] = -1;
            }
            gr.key_of[vic] = key;
            gr.slot_of[key] = vic;
            if (smp) smp[key] = vic;
            gr.lfu_score[vic] = 1.0f;
            gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[vic]);
            pinned[vic] = 1;
            slots[idx] = vic;
            st.misses++;
            st.bytes_read += gr.stride;

            const int32_t pr = (pack_fd >= 0) ? pack_rank[key] : -1;
            if (pr >= 0) {
                pjobs.push_back({il, ex[idx], vic, pack_meta[il].data_off + (uint64_t) pr * gr.stride, gr.stride});
                continue;
            }

            auto enqueue = [&](uint64_t off, size_t len, id<MTLBuffer> b, size_t dst_off) {
                if (use_mtlio_batch) {
                    mjobs.push_back({off, len, b, dst_off});
                } else {
                    jobs.push_back({fd_nocache, off, len, (uint8_t *) b.contents + dst_off, nullptr});
                }
            };
            enqueue(d.gu_off + (uint64_t) ex[idx] * d.gu_bytes, d.gu_bytes, gr.gu_bank, (size_t) vic * gr.gu_bytes);
            if (gr.split_gu) {
                enqueue(d.up_off + (uint64_t) ex[idx] * d.up_bytes, d.up_bytes, gr.up_bank, (size_t) vic * gr.up_bytes);
            }
            enqueue(d.dn_off + (uint64_t) ex[idx] * d.dn_bytes, d.dn_bytes, gr.dn_bank, (size_t) vic * gr.dn_bytes);
        }

        const double t0 = now_s();
        if (!pjobs.empty()) {
            std::sort(pjobs.begin(), pjobs.end(), [](const PackJob & a, const PackJob & b) { return a.off < b.off; });
            const int fd = pack_fd;
            const size_t nt = std::min<size_t>(4, pjobs.size());
            dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
                std::vector<uint8_t> tmp(gr.stride);
                for (size_t i = tid; i < pjobs.size(); i += nt) {
                    const auto & pj = pjobs[i];
                    if (pread(fd, tmp.data(), pj.stride, (off_t) pj.off) != (ssize_t) pj.stride) continue;
                    const uint8_t * p = tmp.data();
                    memcpy((uint8_t *) gr.gu_bank.contents + (size_t) pj.vic * gr.gu_bytes, p, gr.gu_bytes); p += gr.gu_bytes;
                    if (gr.split_gu) {
                        memcpy((uint8_t *) gr.up_bank.contents + (size_t) pj.vic * gr.up_bytes, p, gr.up_bytes); p += gr.up_bytes;
                    }
                    memcpy((uint8_t *) gr.dn_bank.contents + (size_t) pj.vic * gr.dn_bytes, p, gr.dn_bytes);
                }
            });
        }
        if (use_mtlio_batch && !mjobs.empty()) {
            std::sort(mjobs.begin(), mjobs.end(), [](const MtlIOJob & a, const MtlIOJob & b) { return a.off < b.off; });
            if (@available(macOS 13.0, *)) {
                id<MTLIOCommandBuffer> iocb = [rt.io_queue commandBuffer];
                for (const auto & mj : mjobs) {
                    [iocb loadBuffer:mj.buf offset:mj.dst_off size:mj.len
                        sourceHandle:rt.io_file sourceHandleOffset:mj.off];
                }
                if (rt.use_mtlio_event && out_io_ev && rt.ev_io) {
                    const uint64_t seq = ++rt.ev_io_seq;
                    [iocb signalEvent:rt.ev_io value:seq];
                    [iocb commit];
                    *out_io_ev = seq;
                    if (out_iocb) *out_iocb = iocb;
                } else {
                    [iocb commit];
                    [iocb waitUntilCompleted];
                }
            }
        } else if (!jobs.empty()) {
            std::sort(jobs.begin(), jobs.end(), [](const IOPool::Job & a, const IOPool::Job & b) { return a.off < b.off; });
            io.run_all(jobs);
        }
        st.t_read += now_s() - t0;
    }

    // Fetch multiple (layer, expert) pairs across all layers in ONE sorted parallel NVMe burst!
    // Used by Speculative 1-CB Exact-Dominant Decode (SMOL_GPU_ROUTE=3) on dominant-miss retry.
    void fetch_multi(MetalRuntime & rt, IOPool & io, int fd_nocache,
                     const std::vector<std::pair<int, int>> & pairs, Stats & st) {
        if (pairs.empty()) return;
        std::vector<std::vector<char>> pinned(groups.size());
        for (size_t g = 0; g < groups.size(); ++g) pinned[g].assign(groups[g].n_slots, 0);

        struct MtlIOJob { uint64_t off; size_t len; id<MTLBuffer> buf; size_t dst_off; };
        std::vector<MtlIOJob> mjobs;
        std::vector<IOPool::Job> jobs;
        std::vector<std::pair<int, int>> misses;
        misses.reserve(pairs.size());

        for (const auto & [il, ex] : pairs) {
            const auto & d = layers[il];
            auto & gr = groups[d.group];
            const int64_t key = (int64_t) il * n_experts + ex;
            auto it = gr.slot_of.find(key);
            if (it != gr.slot_of.end()) {
                pinned[d.group][it->second] = 1;
            } else {
                misses.push_back({il, ex});
            }
        }
        if (misses.empty()) return;

        // Deduplicate (il, ex) pairs
        std::sort(misses.begin(), misses.end());
        misses.erase(std::unique(misses.begin(), misses.end()), misses.end());

        const bool use_mtlio_batch = rt.use_mtlio && rt.io_queue && rt.io_file && ((int) misses.size() <= 8);
        int32_t * smp = slot_map_ptr();

        for (const auto & [il, ex] : misses) {
            const auto & d = layers[il];
            auto & gr = groups[d.group];
            auto & pin = pinned[d.group];
            const int64_t key = (int64_t) il * n_experts + ex;
            if (gr.slot_of.count(key)) continue;

            int vic = -1;
            float best_sc = 1e30f;
            int scanned = 0;
            for (int s : gr.lru) {
                if (pin[s]) continue;
                if (gr.lfu_score[s] < best_sc) { best_sc = gr.lfu_score[s]; vic = s; }
                if (++scanned >= 32) break;
            }
            if (vic < 0) {
                for (int s : gr.lru) if (!pin[s]) { vic = s; break; }
            }
            if (vic < 0) vic = 0;

            if (gr.key_of[vic] >= 0) {
                gr.slot_of.erase(gr.key_of[vic]);
                if (smp) smp[gr.key_of[vic]] = -1;
            }
            gr.key_of[vic] = key;
            gr.slot_of[key] = vic;
            if (smp) smp[key] = vic;
            gr.lfu_score[vic] = 1.0f;
            gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[vic]);
            pin[vic] = 1;
            st.misses++;
            st.bytes_read += gr.stride;

            auto enqueue = [&](uint64_t off, size_t len, id<MTLBuffer> b, size_t dst_off) {
                if (use_mtlio_batch) {
                    mjobs.push_back({off, len, b, dst_off});
                } else {
                    jobs.push_back({fd_nocache, off, len, (uint8_t *) b.contents + dst_off, nullptr});
                }
            };
            enqueue(d.gu_off + (uint64_t) ex * d.gu_bytes, d.gu_bytes, gr.gu_bank, (size_t) vic * gr.gu_bytes);
            if (gr.split_gu) {
                enqueue(d.up_off + (uint64_t) ex * d.up_bytes, d.up_bytes, gr.up_bank, (size_t) vic * gr.up_bytes);
            }
            enqueue(d.dn_off + (uint64_t) ex * d.dn_bytes, d.dn_bytes, gr.dn_bank, (size_t) vic * gr.dn_bytes);
        }

        const double t0 = now_s();
        if (use_mtlio_batch && !mjobs.empty()) {
            std::sort(mjobs.begin(), mjobs.end(), [](const MtlIOJob & a, const MtlIOJob & b) { return a.off < b.off; });
            if (@available(macOS 13.0, *)) {
                id<MTLIOCommandBuffer> iocb = [rt.io_queue commandBuffer];
                for (const auto & mj : mjobs) {
                    [iocb loadBuffer:mj.buf offset:mj.dst_off size:mj.len
                        sourceHandle:rt.io_file sourceHandleOffset:mj.off];
                }
                [iocb commit];
                [iocb waitUntilCompleted];
            }
        } else if (!jobs.empty()) {
            std::sort(jobs.begin(), jobs.end(), [](const IOPool::Job & a, const IOPool::Job & b) { return a.off < b.off; });
            io.run_all(jobs);
        }
        st.t_read += now_s() - t0;
    }

    // Update LFU/LRU for an expert hit recorded by GPU-side routing
    void touch_hit(int il, int ex) {
        auto & gr = groups[layers[il].group];
        const int64_t key = (int64_t) il * n_experts + ex;
        auto it = gr.slot_of.find(key);
        if (it == gr.slot_of.end()) return;
        const int s = it->second;
        gr.lfu_score[s] = gr.lfu_score[s] * 0.995f + 1.0f;
        gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[s]);
    }

    // Install a pre-read expert from CPU staging memory into an evicted cache slot (called while GPU is idle)
    void install_staged(int il, int ex, const uint8_t * gu_src, const uint8_t * up_src, const uint8_t * dn_src) {
        auto & gr = groups[layers[il].group];
        const int64_t key = (int64_t) il * n_experts + ex;
        if (gr.slot_of.count(key)) return; // already cached
        int vic = -1;
        float best_sc = 1e30f;
        int scanned = 0;
        for (int s : gr.lru) {
            if (gr.lfu_score[s] < best_sc) { best_sc = gr.lfu_score[s]; vic = s; }
            if (++scanned >= 32) break;
        }
        if (vic < 0) vic = gr.lru.front();
        int32_t * smp = slot_map_ptr();
        if (gr.key_of[vic] >= 0) {
            gr.slot_of.erase(gr.key_of[vic]);
            if (smp) smp[gr.key_of[vic]] = -1;
        }
        memcpy((uint8_t *) gr.gu_bank.contents + (size_t) vic * gr.gu_bytes, gu_src, gr.gu_bytes);
        if (gr.split_gu && up_src) {
            memcpy((uint8_t *) gr.up_bank.contents + (size_t) vic * gr.up_bytes, up_src, gr.up_bytes);
        }
        memcpy((uint8_t *) gr.dn_bank.contents + (size_t) vic * gr.dn_bytes, dn_src, gr.dn_bytes);
        gr.key_of[vic] = key;
        gr.slot_of[key] = vic;
        if (smp) smp[key] = vic;
        gr.lfu_score[vic] = 1.0f;
        gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[vic]);
    }
};

} // namespace smol
