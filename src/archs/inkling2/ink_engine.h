// inkling-metal: a Metal inference engine for Inkling-2-Mini (llama.cpp arch inkling2_loop) on Apple silicon.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ink {

struct CalibData;

struct Options {
    std::string model;               // GGUF path
    std::string shader_dir;          // dir with ggml_mv.metal and inkling.metal
    int         n_ctx        = 8192;
    int         ubatch       = 256;   // tokens per batched forward (prefill)
    size_t      cache_mib    = 2048;  // expert cache budget
    int         io_threads   = 8;
    bool        mlock        = true;
    bool        verbose      = false;
    std::string tuning;               // tuning file from ink-check tune (type nr0 nsg per line); empty = ggml defaults
};

// debug: called with (name, data, n floats) for named intermediates when set (forces syncs, slow)
using DumpFn = std::function<void(const std::string & name, const float * data, size_t n)>;

struct Stats {
    uint64_t tokens = 0, hits = 0, misses = 0, bytes_read = 0;
    double   t_read = 0, t_wait = 0, t_total = 0, t_gpu = 0;   // t_gpu: GPU busy time (command buffer start..end)
    uint64_t n_cb = 0, n_disp = 0;
    uint64_t pf_issued = 0, pf_inflight = 0, deferred = 0;      // prefetch: experts read speculatively; needed while still in flight
};

struct KVState {
    int n_past = 0;
    int ds_pos = 0;
    std::vector<int> prev_top0;
    std::vector<uint8_t> hist_bytes;
    std::vector<size_t> slot_bytes;
    std::vector<uint8_t> kv_blob;
    std::vector<uint8_t> ds_kv_blob;
};

class Engine {
public:
    Engine();
    ~Engine();
    bool init(const Options & opt, std::string & err);
    void reset();                              // clear KV / conv state, position 0
    void save_kv_state(KVState & out) const;   // transient CPU snapshot of KV + conv state
    void restore_kv_state(const KVState & in); // bit-exact restore of KV + conv state
    // run n tokens from the current position (batched in ubatches); returns the last token's logits when want_logits
    const float * eval(const int32_t * tokens, int n, bool want_logits);
    const float * step(int32_t token, bool want_logits) { return eval(&token, 1, want_logits); }
    const float * eval_verify(const int32_t * tokens, int T);
    void rollback(int n_keep);
    bool has_dspark() const;
    int  dspark_draft(int32_t anchor_tok, int K_draft, int32_t * out_tokens);
    void dspark_commit(int n_accepted);
    int n_vocab_pad() const;
    int  n_vocab() const;                      // unpadded vocabulary (200058)
    int  pos() const;
    void set_dump(DumpFn fn);
    void set_calib(CalibData * c);
    int  selftest();
    void report();                             // print optional study counters
    int  autotune(const std::string & out);    // kernel autotuning on real shapes; writes the tuning file                           // mat-mat vs mat-vec for every expert layout; returns failures
    bool cal_dump(const int32_t * tokens, int n, const std::string & out_cald_path); // 48-visit sensitivity audit + FP16 calibration state dump
    const Stats & stats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> p;
};

} // namespace ink
