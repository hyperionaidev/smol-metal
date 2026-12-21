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
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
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
            if (j.counter && j.counter->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> l(m);
                cv_done.notify_all();
            }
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
        copts.preprocessorMacros = @{@"GGML_METAL_EMBED_LIBRARY": @"1"};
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

    static constexpr int FC_MUL_MV = 600;
    static constexpr int FC_MUL_MM = 700;

    struct MVParams { int nsg, nr0; size_t smem; bool row_grid; const char * suffix; };

    static MVParams mv_params(ggml_type t, int64_t ne00) {
        switch (t) {
            case GGML_TYPE_F32:     return {std::min(4, (int) (ne00 + 127) / 128), 2, 32 * 4 * 2, true,  (ne00 % 4 == 0) ? "_4" : ""};
            case GGML_TYPE_F16:     return {std::min(4, (int) (ne00 + 127) / 128), 2, 32 * 4 * 2, true,  (ne00 % 4 == 0) ? "_4" : ""};
            case GGML_TYPE_BF16:    return {std::min(4, (int) (ne00 + 127) / 128), 2, 32 * 4 * 2, true,  ""};
            case GGML_TYPE_Q8_0:    return {4, 2, 32 * 4 * 2, true,  ""};
            case GGML_TYPE_Q4_0:    return {2, 4, 0,          false, ""};
            case GGML_TYPE_Q4_1:    return {2, 4, 0,          false, ""};
            case GGML_TYPE_Q5_0:    return {2, 4, 0,          false, ""};
            case GGML_TYPE_Q5_1:    return {2, 4, 0,          false, ""};
            case GGML_TYPE_Q2_0:    return {2, 8, 0,          false, ""};
            case GGML_TYPE_Q2_K:    return {2, 4, 0,          false, ""};
            case GGML_TYPE_Q3_K:    return {2, 2, 0,          false, ""};
            case GGML_TYPE_Q4_K:    return {2, 2, 0,          false, ""};
            case GGML_TYPE_Q5_K:    return {2, 1, 0,          false, ""};
            case GGML_TYPE_Q6_K:    return {2, 2, 0,          false, ""};
            case GGML_TYPE_IQ1_S:   return {2, 4, 0,          false, ""};
            case GGML_TYPE_IQ1_M:   return {2, 4, 0,          false, ""};
            case GGML_TYPE_IQ2_XXS: return {2, 4, 256 * 8 + 128, false, ""};
            case GGML_TYPE_IQ2_XS:  return {2, 4, 512 * 8 + 128, false, ""};
            case GGML_TYPE_IQ2_S:   return {2, 4, 0,          false, ""};
            case GGML_TYPE_IQ3_XXS: return {2, 4, 256 * 4 + 128, false, ""};
            case GGML_TYPE_IQ3_S:   return {2, 4, 512 * 4,    false, ""};
            case GGML_TYPE_IQ4_NL:  return {2, 2, 32 * 4,     false, ""};
            case GGML_TYPE_IQ4_XS:  return {2, 2, 32 * 4,     false, ""};
            default:
                fprintf(stderr, "smol: unsupported ggml_type %s for mat-vec\n", ggml_type_name(t));
                abort();
        }
    }

    id<MTLComputePipelineState> pipe_mv_named(const std::string & fn, int nsg, bool split = false) {
        const std::string key = fn + "|mv|" + std::to_string(nsg) + "|" + (split ? "1" : "0");
        auto it = pso.find(key);
        if (it != pso.end()) return it->second;
        MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
        int16_t v_nsg = (int16_t) nsg, one = 1;
        bool v_split = split;
        [cv setConstantValue:&v_nsg   type:MTLDataTypeShort atIndex:FC_MUL_MV + 0];
        [cv setConstantValue:&one     type:MTLDataTypeShort atIndex:FC_MUL_MV + 2];
        [cv setConstantValue:&one     type:MTLDataTypeShort atIndex:FC_MUL_MV + 3];
        [cv setConstantValue:&one     type:MTLDataTypeShort atIndex:FC_MUL_MV + 4];
        [cv setConstantValue:&v_split type:MTLDataTypeBool  atIndex:FC_MUL_MV + 5];
        NSError * e = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn.c_str()] constantValues:cv error:&e];
        if (!f) {
            fprintf(stderr, "smol: missing MV kernel '%s': %s\n", fn.c_str(), e ? e.localizedDescription.UTF8String : "");
            abort();
        }
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&e];
        if (!ps) {
            fprintf(stderr, "smol: MV pipeline '%s' failed: %s\n", fn.c_str(), e ? e.localizedDescription.UTF8String : "");
            abort();
        }
        pso[key] = ps;
        return ps;
    }

    id<MTLComputePipelineState> fast_mv_pso[GGML_TYPE_COUNT] = {};

    id<MTLComputePipelineState> pipe_mv(ggml_type t, int nsg, const char * suffix) {
        if (suffix[0] == '\0' && (int) t < (int) GGML_TYPE_COUNT && !mv_params(t, 2048).row_grid) {
            if (!fast_mv_pso[t]) {
                const std::string fn = std::string("kernel_mul_mv_") + ggml_type_name(t) + "_f32";
                fast_mv_pso[t] = pipe_mv_named(fn, nsg);
            }
            return fast_mv_pso[t];
        }
        const std::string fn = std::string("kernel_mul_mv_") + ggml_type_name(t) + "_f32" + suffix;
        return pipe_mv_named(fn, nsg);
    }

    id<MTLComputePipelineState> pipe_mm(ggml_type t, bool bci, bool bco) {
        const std::string fn = std::string("kernel_mul_mm_") + ggml_type_name(t) + "_f32";
        const std::string key = fn + "|mm|" + (bci ? "1" : "0") + (bco ? "1" : "0");
        auto it = pso.find(key);
        if (it != pso.end()) return it->second;
        MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
        int16_t one = 1;
        [cv setConstantValue:&bci type:MTLDataTypeBool  atIndex:FC_MUL_MM + 0];
        [cv setConstantValue:&bco type:MTLDataTypeBool  atIndex:FC_MUL_MM + 1];
        for (int i = 2; i <= 5; ++i) [cv setConstantValue:&one type:MTLDataTypeShort atIndex:FC_MUL_MM + i];
        NSError * e = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn.c_str()] constantValues:cv error:&e];
        if (!f) return nil; // caller falls back to batched mv
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&e];
        if (!ps) return nil;
        pso[key] = ps;
        return ps;
    }

    // Unified ggml Metal mat-vec (T==1 or small) / mat-mat (T>=8) dispatcher.
    void proj_ggml(id<MTLComputeCommandEncoder> enc, ggml_type t, int64_t ne00, int64_t ne01,
                   id<MTLBuffer> wb, size_t woff, id<MTLBuffer> xb, size_t xoff,
                   int T, id<MTLBuffer> yb, size_t yoff) {
        const size_t row = ggml_row_size(t, ne00);
        if ((T >= 8 || ((t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS) && T >= 5)) && ne01 >= 64) {
            const bool bci = (ne00 % 32) != 0;
            const bool bco = (ne01 % 64) != 0 || (T % 32) != 0;
            id<MTLComputePipelineState> ps_mm = pipe_mm(t, bci, bco);
            if (ps_mm) {
                struct {
                    int32_t ne00, ne02; uint64_t nb01, nb02, nb03;
                    int32_t ne12; uint64_t nb10, nb11, nb12, nb13;
                    int32_t ne0, ne1; int16_t r2, r3;
                } a = {
                    (int32_t) ne00, 1, row, row * (size_t) ne01, row * (size_t) ne01,
                    1, 4, (uint64_t) ne00 * 4, (uint64_t) ne00 * T * 4, (uint64_t) ne00 * T * 4,
                    (int32_t) ne01, T, 1, 1
                };
                [enc setComputePipelineState:ps_mm];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:wb offset:woff atIndex:1];
                [enc setBuffer:xb offset:xoff atIndex:2];
                [enc setBuffer:yb offset:yoff atIndex:3];
                [enc setThreadgroupMemoryLength:(bco ? 8192 : 6144) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((T + 31) / 32, (ne01 + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                return;
            }
        }
        const MVParams p = mv_params(t, ne00);
        struct {
            int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03;
            int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
            int32_t ne0, ne1, nr0; int16_t r2, r3;
        } a = {
            (int32_t) ne00, (int32_t) ne01, 1, ggml_type_size(t), row, row * (size_t) ne01, row * (size_t) ne01,
            (int32_t) ne00, T, 1, 4, (uint64_t) ne00 * 4, (uint64_t) ne00 * T * 4, (uint64_t) ne00 * T * 4,
            (int32_t) ne01, T, p.nr0, 1, 1
        };
        [enc setComputePipelineState:pipe_mv(t, p.nsg, p.suffix)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBuffer:wb offset:woff atIndex:1];
        [enc setBuffer:xb offset:xoff atIndex:2];
        [enc setBuffer:yb offset:yoff atIndex:3];
        if (p.smem) [enc setThreadgroupMemoryLength:((p.smem + 15u) & ~15u) atIndex:0];
        const int64_t ng = p.row_grid ? (ne01 + p.nr0 - 1) / p.nr0 : (ne01 + p.nr0 * p.nsg - 1) / (p.nr0 * p.nsg);
        [enc dispatchThreadgroups:MTLSizeMake(ng, T, 1) threadsPerThreadgroup:MTLSizeMake(32, p.nsg, 1)];
    }
};

} // namespace smol
