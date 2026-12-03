// AVX2 kernels (compiled with -mavx2 / /arch:AVX2 when available).
#include "SimdKernels.h"
#include <algorithm>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ZarPerf {
namespace Kernels {

void Avx2Fill(float *d, float v, std::size_t n)
{
#if defined(__AVX2__)
    __m256 vv = _mm256_set1_ps(v);
    std::size_t i = 0, n8 = n & ~std::size_t(7);
    // Unroll 2x for higher throughput.
    std::size_t n16 = n & ~std::size_t(15);
    for (; i < n16; i += 16)
    {
        _mm256_storeu_ps(d + i, vv);
        _mm256_storeu_ps(d + i + 8, vv);
    }
    for (; i < n8; i += 8) _mm256_storeu_ps(d + i, vv);
    for (; i < n; ++i) d[i] = v;
#else
    std::fill(d, d + n, v);
#endif
}
void Avx2Copy(float *d, const float *s, std::size_t n)
{
#if defined(__AVX2__)
    std::size_t i = 0, n16 = n & ~std::size_t(15), n8 = n & ~std::size_t(7);
    for (; i < n16; i += 16)
    {
        _mm256_storeu_ps(d + i, _mm256_loadu_ps(s + i));
        _mm256_storeu_ps(d + i + 8, _mm256_loadu_ps(s + i + 8));
    }
    for (; i < n8; i += 8) _mm256_storeu_ps(d + i, _mm256_loadu_ps(s + i));
    for (; i < n; ++i) d[i] = s[i];
#else
    std::memcpy(d, s, n * sizeof(float));
#endif
}
void Avx2Scale(float *d, float s, std::size_t n)
{
#if defined(__AVX2__)
    __m256 ss = _mm256_set1_ps(s);
    std::size_t i = 0, n8 = n & ~std::size_t(7);
    for (; i < n8; i += 8) _mm256_storeu_ps(d + i, _mm256_mul_ps(_mm256_loadu_ps(d + i), ss));
    for (; i < n; ++i) d[i] *= s;
#else
    for (std::size_t i = 0; i < n; ++i) d[i] *= s;
#endif
}
void Avx2AddScaled(float *d, const float *s, float f, std::size_t n)
{
#if defined(__AVX2__)
    __m256 ff = _mm256_set1_ps(f);
    std::size_t i = 0, n8 = n & ~std::size_t(7);
    for (; i < n8; i += 8)
    {
        __m256 dv = _mm256_loadu_ps(d + i);
        __m256 sv = _mm256_loadu_ps(s + i);
#if defined(__FMA__)
        _mm256_storeu_ps(d + i, _mm256_fmadd_ps(sv, ff, dv));
#else
        _mm256_storeu_ps(d + i, _mm256_add_ps(dv, _mm256_mul_ps(sv, ff)));
#endif
    }
    for (; i < n; ++i) d[i] += s[i] * f;
#else
    for (std::size_t i = 0; i < n; ++i) d[i] += s[i] * f;
#endif
}
void Avx2Add(float *d, const float *a, const float *b, std::size_t n)
{
#if defined(__AVX2__)
    std::size_t i = 0, n8 = n & ~std::size_t(7);
    for (; i < n8; i += 8) _mm256_storeu_ps(d + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    for (; i < n; ++i) d[i] = a[i] + b[i];
#else
    for (std::size_t i = 0; i < n; ++i) d[i] = a[i] + b[i];
#endif
}
void Avx2Clamp(float *d, float lo, float hi, std::size_t n)
{
#if defined(__AVX2__)
    __m256 vlo = _mm256_set1_ps(lo), vhi = _mm256_set1_ps(hi);
    std::size_t i = 0, n8 = n & ~std::size_t(7);
    for (; i < n8; i += 8)
    {
        __m256 v = _mm256_loadu_ps(d + i);
        v = _mm256_max_ps(v, vlo);
        v = _mm256_min_ps(v, vhi);
        _mm256_storeu_ps(d + i, v);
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
} // namespace ZarPerf
