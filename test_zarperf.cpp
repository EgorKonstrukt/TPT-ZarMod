// ZarMod self-test: ThreadPool + SIMD kernels verification.
// Build: cl /std:c++17 /EHsc test_zarperf.cpp + ZarPerf sources
// Run: test_zarperf.exe (headless, no SDL)
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstring>
#include <chrono>
#include <mutex>
#include <atomic>
#include "src/common/ZarPerf/ThreadPool.h"
#include "src/common/ZarPerf/SimdDispatch.h"
#include "src/common/ZarPerf/SimdKernels.h"
#include "src/common/ZarPerf/Parallel.h"
#include "src/common/ZarPerf/PerfConfig.h"
// PT_* ids for the SPRK conduction table test (generated header).
#define ELEMENT_NUMBERS_ENUMERATE
#include "ElementNumbers.h"
#include "src/simulation/SPRKConduct.h"

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); ++failures; } else { printf("PASS: %s\n", msg); } } while (0)

int main()
{
    printf("[ZarMod self-test]\n");
    ZarPerf::InitPerf(0, 0);
    printf("Host SIMD: %s\n", ZarPerf::SimdLevelName(ZarPerf::DetectHostSimd()));
    printf("Active SIMD: %s\n", ZarPerf::SimdLevelName(ZarPerf::GetActiveSimd()));
    printf("Threads: %u\n", ZarPerf::GetNumThreads());

    // SIMD levels must be detectable.
    CHECK(ZarPerf::IsSimdCompiled(ZarPerf::SimdLevel::Scalar), "Scalar compiled");
    CHECK(ZarPerf::IsSimdCompiled(ZarPerf::SimdLevel::SSE2), "SSE2 compiled");
    CHECK(ZarPerf::SimdWidthFor(ZarPerf::SimdLevel::SSE2) == 4, "SSE2 width 4");
    CHECK(ZarPerf::SimdWidthFor(ZarPerf::SimdLevel::AVX2) == 8, "AVX2 width 8");
    CHECK(ZarPerf::SimdWidthFor(ZarPerf::SimdLevel::AVX512F) == 16, "AVX512 width 16");

    // AVX512 codegen honesty: true only if the AVX512 TU saw __AVX512F__.
    printf("AVX512 codegen: %s\n", ZarPerf::Avx512CodegenActive() ? "REAL (zmm)" : "fallback (scalar)");
#ifdef ZAR_REQUIRE_AVX512_CODEGEN
    CHECK(ZarPerf::Avx512CodegenActive(), "AVX512 real codegen required");
#endif

    // SPRK conduction table (mirrors Element_SPRK_update sender+receiver switches).
    static_assert(SPRKConduct::Query(PT_INST, PT_SICN) == SPRKConduct::Yes, "INST->SICN conducts");
    static_assert(SPRKConduct::Query(PT_INST, PT_METL) == SPRKConduct::No, "INST->METL blocked");
    static_assert(SPRKConduct::Query(PT_METL, PT_PSCN) == SPRKConduct::Yes, "METL->PSCN conducts");
    static_assert(SPRKConduct::Query(PT_NSCN, PT_PSCN) == SPRKConduct::No, "NSCN->PSCN blocked");
    static_assert(SPRKConduct::Query(PT_PSCN, PT_LEAD) == SPRKConduct::No, "PSCN->LEAD blocked");
    static_assert(SPRKConduct::Query(PT_METL, PT_LEAD) == SPRKConduct::Yes, "METL->LEAD conducts");
    static_assert(SPRKConduct::Query(PT_SWCH, PT_PSCN) == SPRKConduct::No, "SWCH->PSCN blocked");
    static_assert(SPRKConduct::Query(PT_ETRD, PT_METL) == SPRKConduct::Yes, "ETRD->METL conducts");
    static_assert(SPRKConduct::Query(PT_NTCT, PT_NSCN) == SPRKConduct::Dynamic, "NTCT->NSCN temp-gated");
    static_assert(SPRKConduct::Query(PT_PSCN, PT_NTCT) == SPRKConduct::Dynamic, "PSCN->NTCT temp-gated");
    static_assert(SPRKConduct::Query(PT_METL, PT_QRTZ) == SPRKConduct::Dynamic, "METL->QRTZ temp/pv-gated");
    static_assert(SPRKConduct::Query(PT_METL, PT_NBLE) == SPRKConduct::Dynamic, "METL->NBLE tmp-gated");
    static_assert(SPRKConduct::Query(PT_SPRK, PT_SPRK) == SPRKConduct::Yes, "SPRK self conducts");
    CHECK(SPRKConduct::Query(PT_INST, PT_SICN) == SPRKConduct::Yes, "table INST->SICN");
    CHECK(SPRKConduct::Query(PT_INST, PT_METL) == SPRKConduct::No, "table INST->METL");
    CHECK(SPRKConduct::Query(PT_METL, PT_PSCN) == SPRKConduct::Yes, "table METL->PSCN");
    CHECK(SPRKConduct::Query(PT_NSCN, PT_PSCN) == SPRKConduct::No, "table NSCN->PSCN");
    CHECK(SPRKConduct::Query(PT_PSCN, PT_LEAD) == SPRKConduct::No, "table PSCN->LEAD");
    CHECK(SPRKConduct::Query(PT_METL, PT_LEAD) == SPRKConduct::Yes, "table METL->LEAD");
    CHECK(SPRKConduct::Query(PT_SWCH, PT_PSCN) == SPRKConduct::No, "table SWCH->PSCN");
    CHECK(SPRKConduct::Query(PT_ETRD, PT_METL) == SPRKConduct::Yes, "table ETRD->METL");
    CHECK(SPRKConduct::Query(PT_NTCT, PT_NSCN) == SPRKConduct::Dynamic, "table NTCT->NSCN dynamic");
    CHECK(SPRKConduct::Query(PT_PSCN, PT_NTCT) == SPRKConduct::Dynamic, "table PSCN->NTCT dynamic");
    CHECK(SPRKConduct::Query(PT_METL, PT_QRTZ) == SPRKConduct::Dynamic, "table METL->QRTZ dynamic");
    CHECK(SPRKConduct::Query(PT_METL, PT_NBLE) == SPRKConduct::Dynamic, "table METL->NBLE dynamic");
    CHECK(SPRKConduct::Query(PT_JUNC, PT_PSCN) == SPRKConduct::Yes, "table JUNC->PSCN (positional prefilter inline)");
    CHECK(SPRKConduct::Query(PT_WIRE, PT_METL) == SPRKConduct::Yes, "table WIRE->METL conducts");

    const std::size_t N = 1024;
    std::vector<float> a(N), b(N), c(N), ref(N);
    for (std::size_t i = 0; i < N; ++i) { a[i] = (float)i * 0.5f; b[i] = (float)i * 0.25f + 1.0f; }

    // Test each SIMD level explicitly.
    int levels[] = { 1, 2, 7, 8, 9, 10, 0 };
    for (int li = 0; levels[li] != 0 || li == 6; ++li)
    {
        int lv = levels[li];
        if (li == 6) lv = 0;
        ZarPerf::SetSimdLevel(ZarPerf::SimdLevelFromInt(lv));
        if (!ZarPerf::IsSimdAvailable(ZarPerf::GetActiveSimd()) && lv != 0 && lv != 1)
        {
            printf("SKIP level %d (%s) not available on host\n", lv, ZarPerf::SimdLevelName(ZarPerf::SimdLevelFromInt(lv)));
            if (li == 6) break;
            continue;
        }
        // Fill
        ZarPerf::Kernels::FillFloat(c.data(), 3.25f, N);
        bool ok = true;
        for (auto v : c) if (v != 3.25f) { ok = false; break; }
        CHECK(ok, "FillFloat");
        // Copy
        ZarPerf::Kernels::CopyFloat(c.data(), a.data(), N);
        CHECK(0 == std::memcmp(c.data(), a.data(), N * sizeof(float)), "CopyFloat");
        // Scale
        c = a;
        ZarPerf::Kernels::ScaleFloat(c.data(), 2.0f, N);
        ok = true;
        for (std::size_t i = 0; i < N; ++i) if (std::fabs(c[i] - a[i] * 2.0f) > 1e-5f) { ok = false; break; }
        CHECK(ok, "ScaleFloat");
        // Add
        ZarPerf::Kernels::AddArrays(c.data(), a.data(), b.data(), N);
        ok = true;
        for (std::size_t i = 0; i < N; ++i) if (std::fabs(c[i] - (a[i] + b[i])) > 1e-5f) { ok = false; break; }
        CHECK(ok, "AddArrays");
        // AddScaled
        c = a;
        ZarPerf::Kernels::AddScaled(c.data(), b.data(), 0.5f, N);
        ok = true;
        for (std::size_t i = 0; i < N; ++i) if (std::fabs(c[i] - (a[i] + b[i] * 0.5f)) > 1e-5f) { ok = false; break; }
        CHECK(ok, "AddScaled");
        // Clamp
        c = a;
        ZarPerf::Kernels::ClampFloat(c.data(), 10.0f, 20.0f, N);
        ok = true;
        for (std::size_t i = 0; i < N; ++i)
        {
            float e = a[i] < 10.0f ? 10.0f : (a[i] > 20.0f ? 20.0f : a[i]);
            if (std::fabs(c[i] - e) > 1e-5f) { ok = false; break; }
        }
        CHECK(ok, "ClampFloat");
        if (li == 6) break;
    }

    // ThreadPool ParallelFor correctness.
    ZarPerf::SetSimdLevel(ZarPerf::SimdLevel::Auto);
    ZarPerf::SetGlobalThreadCount(4);
    CHECK(ZarPerf::GetGlobalThreadCount() == 4, "ThreadCount 4");
    std::vector<int> seen(N, 0);
    ZarPerf::ParallelFor((std::size_t)0, N, [&](std::size_t i) { seen[i] = (int)i * 2; });
    bool ok = true;
    for (std::size_t i = 0; i < N; ++i) if (seen[i] != (int)i * 2) { ok = false; break; }
    CHECK(ok, "ParallelFor 0..N");
    // ParallelRows
    std::atomic<int> sum{0};
    ZarPerf::ParallelRows(96, [&](int y) { sum.fetch_add(y, std::memory_order_relaxed); });
    CHECK(sum.load() == 96 * 95 / 2, "ParallelRows");

    // Pressure/velocity helpers.
    std::vector<float> pv(N, 1.0f), vxL(N, 0.5f), vxC(N, 0.25f), vyT(N, 0.1f), vyC(N, 0.05f);
    ZarPerf::Kernels::PressureUpdate(pv.data(), vxL.data(), vxC.data(), vyT.data(), vyC.data(), 0.999f, 0.3f, N);
    ok = true;
    for (std::size_t i = 0; i < N; ++i)
    {
        float e = 1.0f * 0.999f + ((0.5f - 0.25f) + (0.1f - 0.05f)) * 0.3f;
        if (std::fabs(pv[i] - e) > 1e-5f) { ok = false; break; }
    }
    CHECK(ok, "PressureUpdate");

    // MT benchmark: DUST-like workload (200k particles, pmap swap + heat + freelist mutex).
    {
        const int N = 200000;
        std::vector<int> pmap(N, 0);
        std::vector<float> temp(N, 295.0f);
        std::vector<int> freelist;
        std::mutex allocM;
        for (int i = N-1; i >= 0; --i) freelist.push_back(i);
        auto work = [&](int i) {
            // Simulate DUST fall: check below, swap pmap
            int below = i + 612;
            if (below < N && pmap[below] == 0 && pmap[i] != 0) {
                pmap[below] = pmap[i];
                pmap[i] = 0;
            }
            // Heat conduction: 5-point stencil average (mirrors the real
            // heat loop: self + 4 neighbours with weights).
            float t = temp[i] * 0.5f;
            if (i > 0) t += temp[i-1] * 0.125f;
            if (i+1 < N) t += temp[i+1] * 0.125f;
            if (below < N) t += temp[below] * 0.125f;
            int above = i - 612;
            if (above >= 0) t += temp[above] * 0.125f;
            temp[i] = t;
            // Rare alloc/free (1/10000) with mutex
            if ((i % 10000) == 0) {
                std::lock_guard<std::mutex> l(allocM);
                if (!freelist.empty()) { int id = freelist.back(); freelist.pop_back(); (void)id; }
            }
        };
        for (int i = 0; i < N; ++i) pmap[i] = (i % 3) ? 1 : 0;
        auto bench = [&](const char *name, unsigned threads) {
            ZarPerf::SetGlobalThreadCount(threads);
            for (int i = 0; i < N; ++i) pmap[i] = (i % 3) ? 1 : 0;
            auto t0 = std::chrono::high_resolution_clock::now();
            if (threads <= 1) {
                for (int i = 0; i < N; ++i) work(i);
            } else {
                ZarPerf::GlobalPool().ParallelFor(0, N, [&](int i) { work(i); });
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            printf("BENCH %s threads=%u: %.2f ms\n", name, threads, ms);
            return ms;
        };
        double single = bench("dust-like", 1);
        double multi = bench("dust-like", 12);
        double speedup = single / (multi > 0 ? multi : 1);
        printf("SPEEDUP: %.2fx\n", speedup);
        CHECK(speedup > 2.0, "MT speedup >2x");
    }

    if (failures == 0)
        printf("ALL TESTS PASSED\n");
    else
        printf("%d FAILURES\n", failures);
    return failures == 0 ? 0 : 1;
}
