// Unified smol-metal Engine dispatcher and GGUF architecture registry.
#import <Foundation/Foundation.h>

#include "smol/engine.h"
#include "smol/arch.h"
#include "smol/registry.h"
#include "gguf.h"

namespace smol {

std::vector<std::string> supported_archs() {
    return { "qwen4exp", "qwen4_moe", "inkling2_loop" };
}

bool detect_gguf_arch(const std::string & gguf_path, std::string & out_arch, std::string & err) {
    gguf_init_params gp = { /*no_alloc=*/true, nullptr };
    gguf_context * ctx = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!ctx) {
        err = "cannot open GGUF file: " + gguf_path;
        return false;
    }
    const int64_t kid = gguf_find_key(ctx, "general.architecture");
    if (kid < 0) {
        gguf_free(ctx);
        err = "GGUF missing general.architecture metadata key: " + gguf_path;
        return false;
    }
    out_arch = gguf_get_val_str(ctx, kid);
    gguf_free(ctx);
    return true;
}

std::unique_ptr<ArchBackend> create_backend_for_arch(const std::string & arch, std::string & err) {
    if (arch == "qwen4exp" || arch == "qwen4_moe") {
        return create_qwen4exp_backend();
    }
    if (arch == "inkling2_loop") {
        return create_inkling2_backend();
    }
    err = "unsupported GGUF architecture '" + arch + "' (supported: qwen4exp, qwen4_moe, inkling2_loop)";
    return nullptr;
}

struct Engine::Impl {
    std::unique_ptr<ArchBackend> backend;
    Stats empty_stats;
};

Engine::Engine() : p(std::make_unique<Impl>()) {}
Engine::~Engine() = default;

bool Engine::init(const Options & opt, std::string & err) {
    std::string arch;
    if (!detect_gguf_arch(opt.model, arch, err)) return false;
    p->backend = create_backend_for_arch(arch, err);
    if (!p->backend) return false;
    return p->backend->init(opt, err);
}

void Engine::reset() { if (p->backend) p->backend->reset(); }
void Engine::save_state(StateSnapshot & out) const { if (p->backend) p->backend->save_state(out); }
void Engine::restore_state(const StateSnapshot & in) { if (p->backend) p->backend->restore_state(in); }
const float * Engine::eval(const int32_t * tokens, int n, bool want_logits) {
    return p->backend ? p->backend->eval(tokens, n, want_logits) : nullptr;
}
const float * Engine::eval_verify(const int32_t * tokens, int T) {
    return p->backend ? p->backend->eval_verify(tokens, T) : nullptr;
}
void Engine::rollback(int n_keep) { if (p->backend) p->backend->rollback(n_keep); }
bool Engine::init_draft(const std::string & path, std::string & err) {
    if (!p->backend) { err = "engine not initialized"; return false; }
    return p->backend->init_draft(path, err);
}
bool Engine::has_draft() const { return p->backend ? p->backend->has_draft() : false; }
std::vector<int32_t> Engine::draft_tokens(int32_t anchor_tok, int max_draft, float p_min) {
    return p->backend ? p->backend->draft_tokens(anchor_tok, max_draft, p_min) : std::vector<int32_t>{};
}
std::string Engine::arch_name() const { return p->backend ? p->backend->arch_name() : ""; }
int Engine::n_vocab() const { return p->backend ? p->backend->n_vocab() : 0; }
int Engine::n_vocab_pad() const { return p->backend ? p->backend->n_vocab_pad() : 0; }
int Engine::pos() const { return p->backend ? p->backend->pos() : 0; }
void Engine::set_dump(DumpFn fn) { if (p->backend) p->backend->set_dump(std::move(fn)); }
const Stats & Engine::stats() const { return p->backend ? p->backend->stats() : p->empty_stats; }

} // namespace smol
