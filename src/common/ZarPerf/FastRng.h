// Fast thread-local RNG for hot paths (no shared cache line contention).
#ifndef ZARPERF_FASTRNG_H
#define ZARPERF_FASTRNG_H

#include <cstdint>
#if defined(_MSC_VER)
#include <xmmintrin.h>
#endif

namespace ZarPerf {

// xorshift32, thread-local state. Fast, no atomics, no shared writes.
// Seed mixing: per-thread unique via thread id hash + time.
inline uint32_t &TlsState()
{
    thread_local uint32_t s = 0;
    if (s == 0)
    {
        // Poor man's per-thread seed: address of tls + time.
        uint64_t addr = (uint64_t)&s;
        uint32_t t = (uint32_t)(addr ^ (addr >> 16));
        // Jenkins mix with fixed salt.
        t += 0x9e3779b9u;
        t ^= t >> 16;
        t *= 0x21f0aaadu;
        t ^= t >> 15;
        t *= 0x735a2d97u;
        t ^= t >> 15;
        if (t == 0) t = 0x12345678u;
        s = t;
    }
    return s;
}

inline uint32_t NextU32()
{
    uint32_t &x = TlsState();
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

inline bool Chance(int n, unsigned d)
{
    if (n <= 0) return false;
    if ((unsigned)n >= d) return true;
    return (NextU32() % d) < (unsigned)n;
}

inline int Between(int lo, int hi)
{
    uint32_t r = NextU32();
    return lo + (int)(r % (unsigned)(hi - lo + 1));
}

inline float Uniform01()
{
    return (NextU32() & 0xFFFFFFu) / (float)0x1000000;
}

inline void Prefetch(const void *p)
{
#if defined(_MSC_VER)
    _mm_prefetch((const char*)p, _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

} // namespace ZarPerf

#endif
