// Clean GGUF metadata utilities & lazy SSD row reader (token_embd + Qwen4 20.5B Engram/PLE table).
#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace smol {

struct TensorInfo {
    std::string name;
    ggml_type   type = GGML_TYPE_F32;
    int64_t     ne[4] = {1, 1, 1, 1};
    uint64_t    file_off = 0; // byte offset in GGUF file
    size_t      nbytes = 0;
    size_t      row_bytes = 0;
    size_t      buf_off = 0;  // offset inside resident Metal buffer (if resident)
    bool        resident = false;

    bool ok() const { return nbytes > 0; }
};

struct GGUFFile {
    gguf_context * ctx = nullptr;
    ggml_context * meta = nullptr;
    uint64_t       data_off = 0;
    int            fd_nocache = -1;
    int            fd_cached = -1;
    std::unordered_map<std::string, TensorInfo> tensors;

    ~GGUFFile() {
        if (meta) ggml_free(meta);
        if (ctx)  gguf_free(ctx);
        if (fd_nocache >= 0) close(fd_nocache);
        if (fd_cached >= 0)  close(fd_cached);
    }

    bool open(const std::string & path, std::string & err) {
        gguf_init_params gp = { /*no_alloc=*/true, &meta };
        ctx = gguf_init_from_file(path.c_str(), gp);
        if (!ctx) { err = "failed to parse GGUF: " + path; return false; }
        data_off = gguf_get_data_offset(ctx);

        fd_nocache = ::open(path.c_str(), O_RDONLY);
        fd_cached  = ::open(path.c_str(), O_RDONLY);
        if (fd_nocache < 0 || fd_cached < 0) {
            err = "failed to open GGUF file descriptor: " + path;
            return false;
        }
#if defined(F_NOCACHE)
        fcntl(fd_nocache, F_NOCACHE, 1);
#endif
        const int64_t nt = gguf_get_n_tensors(ctx);
        tensors.reserve((size_t) nt * 2);
        for (int64_t i = 0; i < nt; ++i) {
            const char * name = gguf_get_tensor_name(ctx, i);
            ggml_tensor * t = ggml_get_tensor(meta, name);
            if (!t) continue;
            TensorInfo ti;
            ti.name = name;
            ti.type = t->type;
            for (int d = 0; d < 4; ++d) ti.ne[d] = t->ne[d];
            ti.file_off  = data_off + gguf_get_tensor_offset(ctx, i);
            ti.nbytes    = ggml_nbytes(t);
            ti.row_bytes = ggml_row_size(t->type, t->ne[0]);
            tensors[ti.name] = ti;
        }
        return true;
    }

    const TensorInfo * find(const std::string & name) const {
        auto it = tensors.find(name);
        return it != tensors.end() ? &it->second : nullptr;
    }

    std::string get_str(const std::string & key, const std::string & def = "") const {
        int64_t id = gguf_find_key(ctx, key.c_str());
        return id >= 0 ? std::string(gguf_get_val_str(ctx, id)) : def;
    }

    uint32_t get_u32(const std::string & key, uint32_t def = 0) const {
        int64_t id = gguf_find_key(ctx, key.c_str());
        if (id < 0) return def;
        switch (gguf_get_kv_type(ctx, id)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
            case GGUF_TYPE_INT32:  return (uint32_t) gguf_get_val_i32(ctx, id);
            case GGUF_TYPE_UINT64: return (uint32_t) gguf_get_val_u64(ctx, id);
            default:               return def;
        }
    }

    float get_f32(const std::string & key, float def = 0.0f) const {
        int64_t id = gguf_find_key(ctx, key.c_str());
        return id >= 0 ? gguf_get_val_f32(ctx, id) : def;
    }

    std::vector<uint32_t> get_u32_arr(const std::string & key) const {
        std::vector<uint32_t> out;
        int64_t id = gguf_find_key(ctx, key.c_str());
        if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return out;
        const size_t n = gguf_get_arr_n(ctx, id);
        const gguf_type et = gguf_get_arr_type(ctx, id);
        const void * d = gguf_get_arr_data(ctx, id);
        out.resize(n);
        if (et == GGUF_TYPE_UINT32) {
            memcpy(out.data(), d, n * sizeof(uint32_t));
        } else if (et == GGUF_TYPE_INT32) {
            const int32_t * p = (const int32_t *) d;
            for (size_t i = 0; i < n; ++i) out[i] = (uint32_t) p[i];
        } else if (et == GGUF_TYPE_UINT64) {
            const uint64_t * p = (const uint64_t *) d;
            for (size_t i = 0; i < n; ++i) out[i] = (uint32_t) p[i];
        }
        return out;
    }

    std::vector<uint64_t> get_u64_arr(const std::string & key) const {
        std::vector<uint64_t> out;
        int64_t id = gguf_find_key(ctx, key.c_str());
        if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return out;
        const size_t n = gguf_get_arr_n(ctx, id);
        const gguf_type et = gguf_get_arr_type(ctx, id);
        const void * d = gguf_get_arr_data(ctx, id);
        out.resize(n);
        if (et == GGUF_TYPE_UINT64) {
            memcpy(out.data(), d, n * sizeof(uint64_t));
        } else if (et == GGUF_TYPE_INT64) {
            const int64_t * p = (const int64_t *) d;
            for (size_t i = 0; i < n; ++i) out[i] = (uint64_t) p[i];
        } else if (et == GGUF_TYPE_UINT32) {
            const uint32_t * p = (const uint32_t *) d;
            for (size_t i = 0; i < n; ++i) out[i] = (uint64_t) p[i];
        }
        return out;
    }

    // Lazy SSD row reader + dequantizer to FP32 (for token_embd and Qwen4's 20.5B Engram/PLE table!).
    bool read_rows_f32(const TensorInfo & ti, const int32_t * row_ids, int n_rows,
                       float * dst_f32, float scale = 1.0f, uint64_t * bytes_out = nullptr) const {
        const int64_t row_elems = ti.ne[0];
        const size_t  rb = ti.row_bytes;
        std::vector<uint8_t> raw(rb);
        const auto to_f = ggml_get_type_traits(ti.type)->to_float;
        for (int i = 0; i < n_rows; ++i) {
            int64_t r = row_ids[i];
            if (r < 0 || r >= ti.ne[1]) r = 0;
            const off_t off = (off_t) (ti.file_off + (uint64_t) r * rb);
            if (pread(fd_cached, raw.data(), rb, off) != (ssize_t) rb) return false;
            float * out = dst_f32 + (size_t) i * (size_t) row_elems;
            if (ti.type == GGML_TYPE_F32) memcpy(out, raw.data(), rb);
            else if (to_f)                to_f(raw.data(), out, row_elems);
            else                          memset(out, 0, (size_t) row_elems * sizeof(float));
            if (scale != 1.0f) {
                for (int64_t c = 0; c < row_elems; ++c) out[c] *= scale;
            }
            if (bytes_out) *bytes_out += rb;
        }
        return true;
    }

    // Parallel lazy SSD row reader + dequantizer to FP32 (for Qwen4's 16-head Engram/PLE table!).
    template <typename PoolT>
    bool read_rows_f32_parallel(PoolT & pool, const TensorInfo & ti, const int32_t * row_ids, int n_rows,
                                float * dst_f32, float scale = 1.0f, uint64_t * bytes_out = nullptr) const {
        if (n_rows <= 2) return read_rows_f32(ti, row_ids, n_rows, dst_f32, scale, bytes_out);
        const int64_t row_elems = ti.ne[0];
        const size_t  rb = ti.row_bytes;
        std::vector<uint8_t> raw((size_t) n_rows * rb);
        std::vector<typename PoolT::Job> jobs;
        jobs.reserve((size_t) n_rows);
        for (int i = 0; i < n_rows; ++i) {
            int64_t r = row_ids[i];
            if (r < 0 || r >= ti.ne[1]) r = 0;
            jobs.push_back({fd_cached, ti.file_off + (uint64_t) r * rb, rb, raw.data() + (size_t) i * rb, nullptr});
        }
        if (!pool.run_all(jobs)) return false;
        const auto to_f = ggml_get_type_traits(ti.type)->to_float;
        for (int i = 0; i < n_rows; ++i) {
            const uint8_t * src = raw.data() + (size_t) i * rb;
            float * out = dst_f32 + (size_t) i * (size_t) row_elems;
            if (ti.type == GGML_TYPE_F32) memcpy(out, src, rb);
            else if (to_f)                to_f(src, out, row_elems);
            else                          memset(out, 0, (size_t) row_elems * sizeof(float));
            if (scale != 1.0f) {
                for (int64_t c = 0; c < row_elems; ++c) out[c] *= scale;
            }
        }
        if (bytes_out) *bytes_out += (uint64_t) n_rows * rb;
        return true;
    }
};

} // namespace smol
