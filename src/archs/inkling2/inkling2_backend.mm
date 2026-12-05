// Inkling-2-Mini (inkling2_loop) ArchBackend adapter for smol-metal.
#include "smol/arch.h"
#include "ink_engine.h"
#include <cstring>

namespace smol {

namespace {

class Inkling2Backend final : public ArchBackend {
public:
    ink::Engine  eng;
    mutable Stats st_cache;
    ink::KVState  tmp_kv;

    std::string arch_name() const override { return "inkling2_loop"; }

    bool init(const Options & opt, std::string & err) override {
        ink::Options io;
        io.model      = opt.model;
        io.shader_dir = opt.shader_dir;
        io.n_ctx      = opt.n_ctx;
        io.ubatch     = opt.ubatch;
        io.cache_mib  = opt.cache_mib;
        io.io_threads = opt.io_threads;
        io.mlock      = opt.mlock;
        io.verbose    = opt.verbose;
        io.tuning     = opt.tuning;
        return eng.init(io, err);
    }

    void reset() override { eng.reset(); }

    void save_state(StateSnapshot & out) const override {
        ink::KVState kv;
        eng.save_kv_state(kv);
        out.arch = "inkling2_loop";
        out.n_past = kv.n_past;
        // Pack header + vectors into opaque payload
        const uint32_t sz_prev = (uint32_t) kv.prev_top0.size();
        const uint32_t sz_hist = (uint32_t) kv.hist_bytes.size();
        const uint32_t sz_slot = (uint32_t) kv.slot_bytes.size();
        const uint64_t sz_kv   = (uint64_t) kv.kv_blob.size();
        const uint64_t sz_ds   = (uint64_t) kv.ds_kv_blob.size();
        const size_t tot = sizeof(int) * 2 + sizeof(uint32_t) * 3 + sizeof(uint64_t) * 2 +
                           sz_prev * sizeof(int) + sz_hist + sz_slot * sizeof(size_t) + sz_kv + sz_ds;
        out.payload.resize(tot);
        uint8_t * p = out.payload.data();
        auto wr = [&](const void * src, size_t n) { if (n > 0) { memcpy(p, src, n); p += n; } };
        wr(&kv.n_past, sizeof(int)); wr(&kv.ds_pos, sizeof(int));
        wr(&sz_prev, sizeof(sz_prev)); wr(&sz_hist, sizeof(sz_hist)); wr(&sz_slot, sizeof(sz_slot));
        wr(&sz_kv, sizeof(sz_kv)); wr(&sz_ds, sizeof(sz_ds));
        wr(kv.prev_top0.data(), sz_prev * sizeof(int));
        wr(kv.hist_bytes.data(), sz_hist);
        wr(kv.slot_bytes.data(), sz_slot * sizeof(size_t));
        wr(kv.kv_blob.data(), sz_kv);
        wr(kv.ds_kv_blob.data(), sz_ds);
    }

    void restore_state(const StateSnapshot & in) override {
        if (in.arch != "inkling2_loop" || in.payload.size() < 36) return;
        ink::KVState kv;
        const uint8_t * p = in.payload.data();
        auto rd = [&](void * dst, size_t n) { if (n > 0) { memcpy(dst, p, n); p += n; } };
        uint32_t sz_prev = 0, sz_hist = 0, sz_slot = 0;
        uint64_t sz_kv = 0, sz_ds = 0;
        rd(&kv.n_past, sizeof(int)); rd(&kv.ds_pos, sizeof(int));
        rd(&sz_prev, sizeof(sz_prev)); rd(&sz_hist, sizeof(sz_hist)); rd(&sz_slot, sizeof(sz_slot));
        rd(&sz_kv, sizeof(sz_kv)); rd(&sz_ds, sizeof(sz_ds));
        kv.prev_top0.resize(sz_prev);  rd(kv.prev_top0.data(), sz_prev * sizeof(int));
        kv.hist_bytes.resize(sz_hist); rd(kv.hist_bytes.data(), sz_hist);
        kv.slot_bytes.resize(sz_slot); rd(kv.slot_bytes.data(), sz_slot * sizeof(size_t));
        kv.kv_blob.resize(sz_kv);      rd(kv.kv_blob.data(), sz_kv);
        kv.ds_kv_blob.resize(sz_ds);   rd(kv.ds_kv_blob.data(), sz_ds);
        eng.restore_kv_state(kv);
    }

    const float * eval(const int32_t * tokens, int n, bool want_logits) override {
        return eng.eval(tokens, n, want_logits);
    }
    const float * eval_verify(const int32_t * tokens, int T) override {
        return eng.eval_verify(tokens, T);
    }
    void rollback(int n_keep) override { eng.rollback(n_keep); }
    int n_vocab() const override { return eng.n_vocab(); }
    int n_vocab_pad() const override { return eng.n_vocab_pad(); }
    int pos() const override { return eng.pos(); }
    void set_dump(DumpFn fn) override { eng.set_dump(std::move(fn)); }

    const Stats & stats() const override {
        const auto & s = eng.stats();
        st_cache.tokens      = s.tokens;
        st_cache.hits        = s.hits;
        st_cache.misses      = s.misses;
        st_cache.bytes_read  = s.bytes_read;
        st_cache.t_read      = s.t_read;
        st_cache.t_wait      = s.t_wait;
        st_cache.t_total     = s.t_total;
        st_cache.t_gpu       = s.t_gpu;
        st_cache.n_cb        = s.n_cb;
        st_cache.n_disp      = s.n_disp;
        st_cache.pf_issued   = s.pf_issued;
        st_cache.pf_inflight = s.pf_inflight;
        st_cache.deferred    = s.deferred;
        return st_cache;
    }
};

} // namespace

std::unique_ptr<ArchBackend> create_inkling2_backend() {
    return std::make_unique<Inkling2Backend>();
}

} // namespace smol
