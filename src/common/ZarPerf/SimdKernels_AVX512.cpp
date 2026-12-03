// AVX512 kernels (compiled with -mavx512f / /arch:AVX512 when available).
#include "SimdKernels.h"
#include <algorithm>
#include <cstring>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ZarPerf {
namespace Kernels {

void Avx512Fill(float *d, float v, std::size_t n)
{
#if defined(__AVX512F__)
    __m512 vv = _mm512_set1_ps(v);
    std::size_t i = 0, n16 = n & ~std::size_t(15);
    for (; i < n16; i += 16) _mm512_storeu_ps(d + i, vv);
    for (; i < n; ++i) d[i] = v;
#else
    std::fill(d, d + n, v);
#endif
}
void Avx512Copy(float *d, const float *s, std::size_t n)
{
#if defined(__AVX512F__)
    std::size_t i = 0, n16 = n & ~std::size_t(15);
    for (; i < n16; i += 16) _mm512_storeu_ps(d + i, _mm512_loadu_ps(s + i));
    for (; i < n; ++i) d[i] = s[i];
#else
    std::memcpy(d, s, n * sizeof(float));
#endif
}
void Avx512Scale(float *d, float s, std::size_t n)
{
#if defined(__AVX512F__)
    __m512 ss = _mm512_set1_ps(s);
    std::size_t i = 0, n16 = n & ~std::size_t(15);
    for (; i < n16; i += 16) _mm512_storeu_ps(d + i, _mm512_mul_ps(_mm512_loadu_ps(d + i), ss));
    for (; i < n; ++i) d[i] *= s;
#else
    for (std::size_t i = 0; i < n; ++i) d[i] *= s;
#endif
}
void Avx512AddScaled(float *d, const float *s, float f, std::size_t n)
{
#if defined(__AVX512F__)
    __m512 ff = _mm512_set1_ps(f);
    std::size_t i = 0, n16 = n & ~std::size_t(15);
    for (; i < n16; i += 16)
    {
        __m512 dv = _mm512_loadu_ps(d + i);
        __m512 sv = _mm512_loadu_ps(s + i);
#if defined(__FMA__)
        _mm512_storeu_ps(d + i, _mm512_fmadd_ps(sv, ff, dv));
#else
        _mm512_storeu_ps(d + i, _mm512_add_ps(dv, _mm512_mul_ps(sv, ff)));
#endif
    }
    for (; i < n; ++i) d[i] += s[i] * f;
#else
    for (std::size_t i = 0; i < n; ++i) d[i] += s[i] * f;
#endif
}
void Avx512Add(float *d, const float *a, const float *b, std::size_t n)
{
#if defined(__AVX512F__)
    std::size_t i = 0, n16 = n & ~std::size_t(15);
    for (; i < n16; i += 16) _mm512_storeu_ps(d + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    for (; i < n; ++i) d[i] = a[i] + b[i];
#else
    for (std::size_t i = 0; i < n; ++i) d[i] = a[i] + b[i];
#endif
}
void Avx512Clamp(float *d, float lo, float hi, std::size_t n)
{
#if defined(__AVX512F__)
    __m512 vlo = _mm512_set1_ps(lo), vhi = _mm512_set1_ps(hi);
    std::size_t i = 0, n16 = n & ~std::size_t(15);
    for (; i < n16; i += 16)
    {
        __m512 v = _mm512_loadu_ps(d + i);
        v = _mm512_max_ps(v, vlo);
        v = _mm512_min_ps(v, vhi);
        _mm512_storeu_ps(d + i, v);
    }
    for (; i < n; ++i)
    {
        float v = d[i];
        if (v < lo) v = lo;
        else if (v > hi) v = hi;
        d[i] = v;
    }
#else
    for (std::size_t i = 0; i < n; ++i)
    {
        float v = d[i];
        if (v < lo) v = lo;
        else if (v > hi) v = hi;
        d[i] = v;
    }
#endif
}

} // namespace Kernels

// Ground truth for this binary: true only if THIS translation unit was
// compiled with real AVX512 codegen (__AVX512F__), i.e. meson
// -Dzar_avx512=true on a capable toolchain. Declared in SimdDispatch.h.
bool Avx512CodegenActive()
{
#if defined(__AVX512F__)
    return true;
#else
    return false;
#endif
}

} // namespace ZarPerf
