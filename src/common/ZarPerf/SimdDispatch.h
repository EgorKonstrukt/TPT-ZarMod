// SIMD runtime dispatch: SSE2/AVX/AVX2/AVX512/NEON with UI selection.
#ifndef ZARPERF_SIMDDISPATCH_H
#define ZARPERF_SIMDDISPATCH_H

namespace ZarPerf {

// True when this binary was built with real AVX512 codegen for the AVX512
// kernels (meson -Dzar_avx512=true): the AVX512 TU then saw __AVX512F__ and
// emits zmm instructions instead of the scalar fallback.
bool Avx512CodegenActive();

enum class SimdLevel : int {
    Auto = 0,
    Scalar = 1,
    SSE2 = 2,
    SSE3 = 3,
    SSSE3 = 4,
    SSE41 = 5,
    SSE42 = 6,
    AVX = 7,
    AVX2 = 8,
    AVX512F = 9,
    NEON = 10
};

const char *SimdLevelName(SimdLevel l);
SimdLevel SimdLevelFromInt(int v);
int SimdLevelToInt(SimdLevel l);

// Host capability detection.
SimdLevel DetectHostSimd();
bool IsSimdAvailable(SimdLevel l);
bool IsSimdCompiled(SimdLevel l);

// Active selection (Auto resolves to host best).
SimdLevel GetActiveSimd();
SimdLevel GetRequestedSimd();
void SetSimdLevel(SimdLevel l);

// Number of floats processed per vector for active level.
int SimdWidthFloats();
int SimdWidthFor(SimdLevel l);

void InitSimdDispatch();

} // namespace ZarPerf

#endif
