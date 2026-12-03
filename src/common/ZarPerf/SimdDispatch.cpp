// SIMD CPU capability detection + runtime selection.
#include "SimdDispatch.h"

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
#define ZAR_X86 1
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64)
#define ZAR_ARM 1
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
#include <sys/auxv.h>
#endif
#endif

#include <atomic>
#include <cstdint>
#include <cstring>

namespace ZarPerf {

namespace {
std::atomic<int> g_requested{ 0 };
}

const char *SimdLevelName(SimdLevel l)
{
    switch (l)
    {
    case SimdLevel::Auto: return "Auto";
    case SimdLevel::Scalar: return "Scalar";
    case SimdLevel::SSE2: return "SSE2";
    case SimdLevel::SSE3: return "SSE3";
    case SimdLevel::SSSE3: return "SSSE3";
    case SimdLevel::SSE41: return "SSE4.1";
    case SimdLevel::SSE42: return "SSE4.2";
    case SimdLevel::AVX: return "AVX";
    case SimdLevel::AVX2: return "AVX2";
    case SimdLevel::AVX512F: return "AVX512";
    case SimdLevel::NEON: return "NEON";
    default: return "Unknown";
    }
}

SimdLevel SimdLevelFromInt(int v)
{
    if (v < 0 || v > 10)
        return SimdLevel::Auto;
    return static_cast<SimdLevel>(v);
}

int SimdLevelToInt(SimdLevel l) { return static_cast<int>(l); }

#if ZAR_X86
static void Cpuid(int leaf, int sub, int out[4])
{
#if defined(_MSC_VER)
    __cpuidex(out, leaf, sub);
#elif defined(__GNUC__) || defined(__clang__)
    __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
#else
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

static bool OsSupportsAvx()
{
#if defined(_MSC_VER)
    // Check XCR0 via _xgetbv.
    unsigned long long xcr = _xgetbv(0);
    return (xcr & 0x6) == 0x6;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int a, b, c, d;
    __get_cpuid(1, &a, &b, &c, &d);
    bool osxsave = (c & (1u << 27)) != 0;
    bool avxbit = (c & (1u << 28)) != 0;
    if (!osxsave || !avxbit)
        return false;
    unsigned int lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    unsigned long long xcr = (static_cast<unsigned long long>(hi) << 32) | lo;
    return (xcr & 0x6) == 0x6;
#else
    return false;
#endif
}

static bool OsSupportsAvx512()
{
    if (!OsSupportsAvx())
        return false;
#if defined(_MSC_VER)
    unsigned long long xcr = _xgetbv(0);
    return (xcr & 0xE6) == 0xE6;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    unsigned long long xcr = (static_cast<unsigned long long>(hi) << 32) | lo;
    return (xcr & 0xE6) == 0xE6;
#else
    return false;
#endif
}
#endif

SimdLevel DetectHostSimd()
{
#if ZAR_ARM
    return SimdLevel::NEON;
#elif ZAR_X86
    int out[4] = { 0, 0, 0, 0 };
    Cpuid(0, 0, out);
    int maxLeaf = out[0];
    if (maxLeaf < 1)
        return SimdLevel::Scalar;
    Cpuid(1, 0, out);
    bool sse2 = (out[3] & (1 << 26)) != 0;
    bool sse3 = (out[2] & (1 << 0)) != 0;
    bool ssse3 = (out[2] & (1 << 9)) != 0;
    bool sse41 = (out[2] & (1 << 19)) != 0;
    bool sse42 = (out[2] & (1 << 20)) != 0;
    bool avx = (out[2] & (1 << 28)) != 0;
    if (!sse2)
        return SimdLevel::Scalar;
    SimdLevel best = SimdLevel::SSE2;
    if (sse3) best = SimdLevel::SSE3;
    if (ssse3) best = SimdLevel::SSSE3;
    if (sse41) best = SimdLevel::SSE41;
    if (sse42) best = SimdLevel::SSE42;
    if (avx && OsSupportsAvx())
    {
        best = SimdLevel::AVX;
        Cpuid(7, 0, out);
        bool avx2 = (out[1] & (1 << 5)) != 0;
        bool avx512f = (out[1] & (1 << 16)) != 0;
        if (avx2)
            best = SimdLevel::AVX2;
        if (avx512f && OsSupportsAvx512())
            best = SimdLevel::AVX512F;
    }
    return best;
#else
    return SimdLevel::Scalar;
#endif
}

bool IsSimdCompiled(SimdLevel l)
{
    switch (l)
    {
    case SimdLevel::Auto:
    case SimdLevel::Scalar:
        return true;
#if ZAR_X86
    case SimdLevel::SSE2:
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP) || defined(_M_AMD64)
        return true;
#else
        return true; // baseline on x86_64
#endif
    case SimdLevel::SSE3:
    case SimdLevel::SSSE3:
    case SimdLevel::SSE41:
    case SimdLevel::SSE42:
        return true;
    case SimdLevel::AVX:
    case SimdLevel::AVX2:
    case SimdLevel::AVX512F:
        // Separate TUs compiled with matching /arch or -m flags.
        return true;
#else
    case SimdLevel::SSE2:
    case SimdLevel::SSE3:
    case SimdLevel::SSSE3:
    case SimdLevel::SSE41:
    case SimdLevel::SSE42:
    case SimdLevel::AVX:
    case SimdLevel::AVX2:
    case SimdLevel::AVX512F:
        return false;
#endif
#if ZAR_ARM
    case SimdLevel::NEON:
        return true;
#else
    case SimdLevel::NEON:
        return false;
#endif
    default:
        return false;
    }
}

bool IsSimdAvailable(SimdLevel l)
{
    if (l == SimdLevel::Auto)
        return true;
    if (!IsSimdCompiled(l))
        return false;
    SimdLevel host = DetectHostSimd();
    auto rank = [](SimdLevel v) -> int {
        switch (v)
        {
        case SimdLevel::Scalar: return 1;
        case SimdLevel::SSE2: return 2;
        case SimdLevel::SSE3: return 3;
        case SimdLevel::SSSE3: return 4;
        case SimdLevel::SSE41: return 5;
        case SimdLevel::SSE42: return 6;
        case SimdLevel::AVX: return 7;
        case SimdLevel::AVX2: return 8;
        case SimdLevel::AVX512F: return 9;
        case SimdLevel::NEON: return 8;
        default: return 0;
        }
    };
    if (l == SimdLevel::NEON)
    {
#if ZAR_ARM
        return true;
#else
        return false;
#endif
    }
    return rank(l) <= rank(host);
}

SimdLevel GetRequestedSimd() { return SimdLevelFromInt(g_requested.load(std::memory_order_relaxed)); }

SimdLevel GetActiveSimd()
{
    SimdLevel req = GetRequestedSimd();
    if (req == SimdLevel::Auto)
        return DetectHostSimd();
    if (IsSimdAvailable(req))
        return req;
    // Fallback to host best.
    return DetectHostSimd();
}

void SetSimdLevel(SimdLevel l) { g_requested.store(SimdLevelToInt(l), std::memory_order_relaxed); }

int SimdWidthFor(SimdLevel l)
{
    switch (l)
    {
    case SimdLevel::AVX512F: return 16;
    case SimdLevel::AVX:
    case SimdLevel::AVX2: return 8;
    case SimdLevel::SSE2:
    case SimdLevel::SSE3:
    case SimdLevel::SSSE3:
    case SimdLevel::SSE41:
    case SimdLevel::SSE42: return 4;
    case SimdLevel::NEON: return 4;
    default: return 1;
    }
}

int SimdWidthFloats() { return SimdWidthFor(GetActiveSimd()); }

void InitSimdDispatch()
{
    // Touch detection once at startup.
    (void)DetectHostSimd();
}

} // namespace ZarPerf
