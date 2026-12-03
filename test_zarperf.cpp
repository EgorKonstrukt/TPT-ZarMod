// ZarMod self-test: ThreadPool + SIMD kernels verification.
// Build: cl /std:c++17 /EHsc test_zarperf.cpp + ZarPerf sources
// Run: test_zarperf.exe (headless, no SDL)
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstring>
#include "../src/common/ZarPerf/ThreadPool.h"
#include "../src/common/ZarPerf/SimdDispatch.h"
#include "../src/common/ZarPerf/SimdKernels.h"
#include "../src/common/ZarPerf/Parallel.h"
#include "../src/common/ZarPerf/PerfConfig.h"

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

    if (failures == 0)
        printf("ALL TESTS PASSED\n");
    else
        printf("%d FAILURES\n", failures);
    return failures == 0 ? 0 : 1;
}
