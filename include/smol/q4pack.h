// Contiguous Popularity-Sorted MoE Expert Pack (.q4pack) format for Apple Silicon SSD streaming.
// Packs each expert's [gate | up | down] contiguously in descending calibration popularity order,
// turning 3 scattered NVMe reads per miss into 1 contiguous read and 11,568 cold-warm reads into 40 sequential bursts.
#pragma once

#include <cstdint>

namespace smol {

static constexpr char     Q4PACK_MAGIC[4] = {'Q', '4', 'P', 'K'};
static constexpr uint32_t Q4PACK_VERSION  = 1;

struct Q4PackHeader {
    char     magic[4];       // "Q4PK"
    uint32_t version;        // Q4PACK_VERSION (1)
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t n_packed_max;   // max packed experts per layer (e.g. 96, 128, or 256)
    uint32_t flags;          // bit 0: has popularity mass table
};

struct Q4PackLayerMeta {
    uint64_t data_off;       // 4096-byte aligned file offset of this layer's contiguous experts
    uint32_t count;          // number of experts packed in this layer (<= n_experts)
    uint32_t split_gu;       // 1 if [gate | up | down], 0 if [gate_up | down]
    uint32_t gu_type;        // ggml_type
    uint32_t up_type;        // ggml_type
    uint32_t dn_type;        // ggml_type
    uint32_t pad;
    uint64_t gu_bytes;       // bytes per expert gate (or fused gate_up)
    uint64_t up_bytes;       // bytes per expert up (0 if !split_gu)
    uint64_t dn_bytes;       // bytes per expert down
};

} // namespace smol
