// Shared Apple Silicon Metal + MTLIOCommandQueue + E-core IOPool runtime for smol-metal.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>

#include "ggml.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace smol {

static inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// Persistent E-core SSD I/O pool (F_NOCACHE pread, never preempts Firestorm P-cores).
class IOPool {
public:
    struct Job {
        int                fd = -1;
        uint64_t           off = 0;
        size_t             len = 0;
        uint8_t *          dst = nullptr;
        std::atomic<int> * counter = nullptr;
    };

    void start(int n) {
        if (!th.empty()) return;
        for (int i = 0; i < n; ++i) th.emplace_back([this] { run(); });
    }

    ~IOPool() {
        { std::lock_guard<std::mutex> l(m); quit = true; }
        cv.notify_all();
        for (auto & t : th) if (t.joinable()) t.join();
    }

    void submit(const Job & j, bool urgent) {
        {
            std::lock_guard<std::mutex> l(m);
            if (urgent) q.push_front(j); else q.push_back(j);
        }
        cv.notify_one();
    }

    void submit_batch(const std::vector<Job> & jobs, bool urgent) {
        if (jobs.empty()) return;
        {
            std::lock_guard<std::mutex> l(m);
            if (urgent) q.insert(q.begin(), jobs.begin(), jobs.end());
            else        q.insert(q.end(), jobs.begin(), jobs.end());
        }
        cv.notify_all();
    }

    void wait(std::atomic<int> * c) {
        if (!c || c->load() <= 0) return;
        std::unique_lock<std::mutex> l(m);
        cv_done.wait(l, [&] { return c->load() <= 0; });
    }

    void notify_done() {
        { std::lock_guard<std::mutex> l(m); }
        cv_done.notify_all();
    }

    bool run_all(std::vector<Job> & jobs) {
        if (jobs.empty()) return true;
        std::atomic<int> c((int) jobs.size());
        for (auto & j : jobs) j.counter = &c;
        submit_batch(jobs, true);
        wait(&c);
        return !failed;
    }

    bool failed = false;

private:
    void run() {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [&] { return quit || !q.empty(); });
                if (quit) return;
                j = q.front();
                q.pop_front();
            }
            size_t got = 0;
            while (got < j.len) {
                const ssize_t r = pread(j.fd, j.dst + got, j.len - got, (off_t) (j.off + got));
                if (r <= 0) { failed = true; break; }
                got += (size_t) r;
            }
            {
                std::lock_guard<std::mutex> l(m);
                if (j.counter) j.counter->fetch_sub(1);
            }
            cv_done.notify_all();
        }
    }

    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv, cv_done;
    std::deque<Job> q;
    bool quit = false;
};

// Shared Metal + MTLIOCommandQueue + MTLSharedEvent runtime wrapper.
struct MetalRuntime {
    id<MTLDevice>         dev = nil;
    id<MTLCommandQueue>   queue = nil;
    id<MTLLibrary>        lib = nil;
    id<MTLIOCommandQueue> io_queue = nil;
    id<MTLIOFileHandle>   io_file = nil;
    id<MTLSharedEvent>    ev_io = nil;
    uint64_t              ev_io_seq = 0;

    bool use_mtlio       = !getenv("SMOL_MTLIO")       || atoi(getenv("SMOL_MTLIO")) != 0;
    bool use_mtlio_event = !getenv("SMOL_MTLIO_EVENT") || atoi(getenv("SMOL_MTLIO_EVENT")) != 0;
    bool use_concurrent  = !getenv("SMOL_SERIAL")      || atoi(getenv("SMOL_SERIAL")) == 0;
    bool do_mlock        = true;

    std::unordered_map<std::string, id<MTLComputePipelineState>> pso;
    std::vector<std::pair<void *, size_t>> vm_allocs;

    ~MetalRuntime() {
        for (auto & [ptr, sz] : vm_allocs) {
            if (ptr) munmap(ptr, sz);
        }
    }

    bool init(const std::string & model_path, const std::vector<std::string> & shader_paths,
              bool mlock_flag, bool verbose, std::string & err) {
        do_mlock = mlock_flag;
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { err = "no Metal device available"; return false; }
        queue = [dev newCommandQueue];
        if (!queue) { err = "failed to create Metal command queue"; return false; }

        ev_io = [dev newSharedEvent];
        ev_io.signaledValue = 0;

        if (use_mtlio && !model_path.empty()) {
            if (@available(macOS 13.0, *)) {
                NSError * ioe = nil;
                MTLIOCommandQueueDescriptor * iod = [MTLIOCommandQueueDescriptor new];
                iod.type = MTLIOCommandQueueTypeConcurrent;
                iod.priority = MTLIOPriorityHigh;
                io_queue = [dev newIOCommandQueueWithDescriptor:iod error:&ioe];
                if (io_queue) {
                    NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:model_path.c_str()]];
                    io_file = [dev newIOFileHandleWithURL:url error:&ioe];
                }
                if (!io_queue || !io_file) {
                    io_queue = nil; io_file = nil; use_mtlio = false;
                } else if (verbose) {
                    fprintf(stderr, "smol: MTLIOCommandQueue active (concurrent, high priority, SharedEvent=%d)\n",
                            use_mtlio_event ? 1 : 0);
                }
            } else {
                use_mtlio = false;
            }
        }

        // Concatenate and compile Metal shaders
        std::string src;
        NSError * e = nil;
        for (const auto & sp : shader_paths) {
            NSString * s = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:sp.c_str()]
                                                     encoding:NSUTF8StringEncoding error:&e];
            if (!s) { err = "cannot read Metal shader: " + sp; return false; }
            src += s.UTF8String;
            src += "\n";
        }
        const double t0 = now_s();
        MTLCompileOptions * copts = [MTLCompileOptions new];
        copts.fastMathEnabled = YES;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:copts error:&e];
        if (!lib) {
            err = std::string("Metal shader compile failed: ") + (e ? e.localizedDescription.UTF8String : "unknown");
            return false;
        }
        if (verbose) fprintf(stderr, "smol: compiled %zu shaders in %.2f s\n", shader_paths.size(), now_s() - t0);
        return true;
    }

    id<MTLBuffer> buf(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 16);
        return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> buf_vm(size_t bytes, bool pin) {
        const size_t ps = (size_t) getpagesize();
        const size_t sz = (std::max<size_t>(bytes, ps) + ps - 1) & ~(ps - 1);
        void * p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) return nil;
        if (pin && do_mlock) mlock(p, sz);
        vm_allocs.push_back({p, sz});
        return [dev newBufferWithBytesNoCopy:p length:sz options:MTLResourceStorageModeShared deallocator:nil];
    }

    id<MTLComputePipelineState> pipe(const std::string & name) {
        auto it = pso.find(name);
        if (it != pso.end()) return it->second;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        if (!fn) {
            fprintf(stderr, "smol: missing Metal kernel '%s'\n", name.c_str());
            abort();
        }
        NSError * e = nil;
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
        if (!ps) {
            fprintf(stderr, "smol: pipeline build failed for '%s': %s\n",
                    name.c_str(), e ? e.localizedDescription.UTF8String : "unknown");
            abort();
        }
        pso[name] = ps;
        return ps;
    }

    // ggml flattened mat-vec / mat-mat kernel name helper (matches ggml_mv.metal)
    static const char * ggml_mv_name(ggml_type t) {
        switch (t) {
            case GGML_TYPE_F32:     return "kernel_mul_mv_f32_f32";
            case GGML_TYPE_F16:     return "kernel_mul_mv_f16_f32";
            case GGML_TYPE_BF16:    return "kernel_mul_mv_bf16_f32";
            case GGML_TYPE_Q4_0:    return "kernel_mul_mv_q4_0_f32";
            case GGML_TYPE_Q4_1:    return "kernel_mul_mv_q4_1_f32";
            case GGML_TYPE_Q5_0:    return "kernel_mul_mv_q5_0_f32";
            case GGML_TYPE_Q5_1:    return "kernel_mul_mv_q5_1_f32";
            case GGML_TYPE_Q8_0:    return "kernel_mul_mv_q8_0_f32";
            case GGML_TYPE_Q2_K:    return "kernel_mul_mv_q2_K_f32";
            case GGML_TYPE_Q3_K:    return "kernel_mul_mv_q3_K_f32";
            case GGML_TYPE_Q4_K:    return "kernel_mul_mv_q4_K_f32";
            case GGML_TYPE_Q5_K:    return "kernel_mul_mv_q5_K_f32";
            case GGML_TYPE_Q6_K:    return "kernel_mul_mv_q6_K_f32";
            case GGML_TYPE_IQ2_XXS: return "kernel_mul_mv_iq2_xxs_f32";
            case GGML_TYPE_IQ2_XS:  return "kernel_mul_mv_iq2_xs_f32";
            case GGML_TYPE_IQ3_XXS: return "kernel_mul_mv_iq3_xxs_f32";
            case GGML_TYPE_IQ1_S:   return "kernel_mul_mv_iq1_s_f32";
            case GGML_TYPE_IQ4_NL:  return "kernel_mul_mv_iq4_nl_f32";
            case GGML_TYPE_IQ3_S:   return "kernel_mul_mv_iq3_s_f32";
            case GGML_TYPE_IQ2_S:   return "kernel_mul_mv_iq2_s_f32";
            case GGML_TYPE_IQ4_XS:  return "kernel_mul_mv_iq4_xs_f32";
            case GGML_TYPE_IQ1_M:   return "kernel_mul_mv_iq1_m_f32";
            default:                return nullptr;
        }
    }
};

} // namespace smol
