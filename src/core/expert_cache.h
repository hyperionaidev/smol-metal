// Generalized RAM + SSD MoE Expert Cache for Apple Silicon (Metal + MTLIOCommandQueue + Aged-LFU).
// Supports any number of layers, any expert count (e.g. 128 or 256), and mixed quant groups.
#pragma once

#include "core/metal_runtime.h"
#include "core/gguf_utils.h"
#include "smol/engine.h"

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

    int32_t * slot_map_ptr() const { return slot_map ? (int32_t *) slot_map.contents : nullptr; }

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
