// ioprobe FILE - uncached (F_NOCACHE) read latency/throughput for expert-sized reads on this SSD.
// 1) latency of ONE expert (~2 MB) read, split into c parallel chunks (c threads)  -> decode critical path
// 2) throughput of many experts at queue depth qd, one read vs two reads per expert -> prefill / repack question
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: ioprobe FILE\n"); return 1; }
    const int fd = open(argv[1], O_RDONLY);
    fcntl(fd, F_NOCACHE, 1);
    struct stat sb; fstat(fd, &sb);
    const uint64_t size = sb.st_size;
    const size_t EXP = 2 * 1024 * 1024;
    uint8_t * buf; posix_memalign((void **) &buf, 16384, 64 * EXP);
    std::mt19937_64 rng(42);
    auto rnd_off = [&](size_t len) { return (rng() % (size - len - 16384)) & ~(uint64_t) 16383; };

    printf("== single-expert latency (2 MiB, split into c parallel reads)\n%6s %10s %10s\n", "chunks", "ms/expert", "MB/s");
    for (int c : {1, 2, 4, 8, 16, 32}) {
        const int N = 60;
        double tot = 0;
        for (int it = 0; it < N; ++it) {
            const uint64_t off = rnd_off(EXP);
            const size_t ch = EXP / c;
            const double t0 = now();
            std::vector<std::thread> th;
            for (int k = 0; k < c; ++k) th.emplace_back([&, k] { pread(fd, buf + k * ch, ch, (off_t) (off + k * ch)); });
            for (auto & t : th) t.join();
            tot += now() - t0;
        }
        printf("%6d %10.2f %10.0f\n", c, tot / N * 1e3, EXP * N / tot / 1e6);
    }

    printf("== many experts (2 MiB each), qd threads, 1 vs 2 reads per expert\n%6s %12s %12s\n", "qd", "1 read MB/s", "2 reads MB/s");
    for (int qd : {1, 4, 8, 16}) {
        double r[2];
        for (int mode = 0; mode < 2; ++mode) {
            const int N = 160;
            std::vector<uint64_t> offs(N), offs2(N);
            for (int i = 0; i < N; ++i) { offs[i] = rnd_off(EXP); offs2[i] = rnd_off(EXP / 3); }
            std::atomic<int> next{0};
            const double t0 = now();
            std::vector<std::thread> th;
            for (int t = 0; t < qd; ++t) th.emplace_back([&, t] {
                for (int i; (i = next.fetch_add(1)) < N; ) {
                    if (mode == 0) pread(fd, buf + t * EXP, EXP, (off_t) offs[i]);
                    else { pread(fd, buf + t * EXP, EXP * 2 / 3, (off_t) offs[i]); pread(fd, buf + t * EXP, EXP / 3, (off_t) offs2[i]); }
                }
            });
            for (auto & x : th) x.join();
            r[mode] = (double) N * EXP / (now() - t0) / 1e6;
        }
        printf("%6d %12.0f %12.0f\n", qd, r[0], r[1]);
    }
    return 0;
}
