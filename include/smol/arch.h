// Pluggable architecture backend interface for smol-metal.
#pragma once

#include "smol/engine.h"
#include <memory>
#include <string>

namespace smol {

class ArchBackend {
public:
    virtual ~ArchBackend() = default;

    virtual std::string arch_name() const = 0;
    virtual bool init(const Options & opt, std::string & err) = 0;
    virtual void reset() = 0;

    virtual void save_state(StateSnapshot & out) const = 0;
    virtual void restore_state(const StateSnapshot & in) = 0;

    virtual const float * eval(const int32_t * tokens, int n, bool want_logits) = 0;
    virtual const float * eval_verify(const int32_t * tokens, int T) = 0;
    virtual void rollback(int n_keep) = 0;

    // Optional native draft model (e.g., DFlash2 block-8 parallel drafter)
    virtual bool init_draft(const std::string & /*path*/, std::string & err) {
        err = "draft model not supported by this backend";
        return false;
    }
    virtual bool has_draft() const { return false; }
    virtual std::vector<int32_t> draft_tokens(int32_t /*anchor_tok*/, int /*max_draft*/, float /*p_min*/ = 0.0f) {
        return {};
    }

    virtual int  n_vocab() const = 0;
    virtual int  n_vocab_pad() const = 0;
    virtual int  pos() const = 0;
    virtual void set_dump(DumpFn fn) = 0;
    virtual const Stats & stats() const = 0;
};

// Architecture backend factories
std::unique_ptr<ArchBackend> create_qwen4exp_backend();
std::unique_ptr<ArchBackend> create_inkling2_backend();

} // namespace smol
