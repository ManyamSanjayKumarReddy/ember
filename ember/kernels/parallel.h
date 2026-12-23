// Threads for the C++ kernels (BUILD_LOG Step 116). They use the OpenMP library PyTorch has loaded, given by its functions' addresses:
// linking one of our own would start a second team of threads beside PyTorch's.
#pragma once
#include <cstdint>

using GompParallel = void (*)(void (*)(void*), void*, unsigned, unsigned);
using OmpInt = int (*)();

extern GompParallel gomp_parallel;                      // null: everything on the calling thread
extern OmpInt omp_threads, omp_id, omp_most;

// f(from, to) over [0, n) in equal parts, at least `grain` each: what at::parallel_for does.
template <class F>
void parallel_for(int64_t n, int64_t grain, const F& f) {
    if (n <= 0) return;
    if (!gomp_parallel || n <= grain || omp_most() == 1) return f(0, n);
    struct Job { const F* f; int64_t n, grain; } job{&f, n, grain};
    gomp_parallel([](void* p) {
        const Job& j = *static_cast<Job*>(p);
        int64_t threads = omp_threads();
        const int64_t most = (j.n + j.grain - 1) / j.grain;
        if (threads > most) threads = most;
        const int64_t part = (j.n + threads - 1) / threads, from = omp_id() * part;
        if (from < j.n) (*j.f)(from, from + part < j.n ? from + part : j.n);
    }, &job, 0, 0);
}
