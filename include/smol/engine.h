// smol-metal: Generalized Apple Silicon Metal + NEON + AMX SSD-streaming MoE inference engine.
// Supports Qwen4-35B-A3B (qwen4exp) and Inkling-2-Mini (inkling2_loop) via pluggable ArchBackend.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace smol {

struct Options {
    std::string model;               // GGUF path
    std::string shader_dir;          // dir containing ggml_mv.metal, smol_common.metal, qwen4exp.metal, inkling2.metal
    int         n_ctx        = 16384;
    int         ubatch       = 512;  // tokens per batched forward (prefill)
    size_t      cache_mib    = 3584; // RAM budget for SSD-streamed MoE experts
    int         io_threads   = 12;   // E-core IOPool threads
    bool        mlock        = true;
    bool        verbose      = false;
    std::string tuning;              // optional kernel tuning file
};

using DumpFn = std::function<void(const std::string & name, const float * data, size_t n)>;

struct Stats {
    uint64_t tokens = 0, hits = 0, misses = 0, bytes_read = 0;
    double   t_read = 0, t_wait = 0, t_total = 0, t_gpu = 0;
    uint64_t n_cb = 0, n_disp = 0;
    uint64_t pf_issued = 0, pf_inflight = 0, deferred = 0;
    uint64_t ple_reads = 0, ple_bytes = 0; // Engram / PLE SSD lookups (qwen4exp)
};

// Opaque, architecture-agnostic transient CPU state snapshot (Q8_0 KV + recurrent/DeltaNet + conv states).
struct StateSnapshot {
    std::string          arch;
    int                  n_past = 0;
    std::vector<uint8_t> payload;
};

class Engine {
public:
    Engine();
    ~Engine();

    bool init(const Options & opt, std::string & err);
    void reset();

    void save_state(StateSnapshot & out) const;
    void restore_state(const StateSnapshot & in);

    // Evaluate n tokens from current position; returns last token logits [n_vocab_pad] when want_logits is true.
    const float * eval(const int32_t * tokens, int n, bool want_logits);
    const float * step(int32_t token, bool want_logits) { return eval(&token, 1, want_logits); }

    // Batched speculative verification (T <= 8) + exact state rollback.
    const float * eval_verify(const int32_t * tokens, int T);
    void rollback(int n_keep);

    // Optional native draft model (e.g., DFlash2 block-8 parallel drafter)
    bool init_draft(const std::string & path, std::string & err);
    bool has_draft() const;
    std::vector<int32_t> draft_tokens(int32_t anchor_tok, int max_draft, float p_min = 0.0f);

    std::string arch_name() const;
    int         n_vocab() const;
    int         n_vocab_pad() const;
    int         pos() const;
    void        set_dump(DumpFn fn);
    const Stats & stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p;
};

} // namespace smol
