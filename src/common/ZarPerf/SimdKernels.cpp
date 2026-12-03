// Scalar + SSE2 kernels + runtime dispatch.
#include "SimdKernels.h"
#include "SimdDispatch.h"

#include <algorithm>
#include <cstring>

#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
#define ZAR_HAVE_SSE2 1
#include <emmintrin.h>
#else
#define ZAR_HAVE_SSE2 0
#endif

namespace ZarPerf {
namespace Kernels {
namespace {

// ---- scalar fallbacks ----
void sFill(float *d, float v, std::size_t n) { std::fill(d, d + n, v); }
void sCopy(float *d, const float *s, std::size_t n) { std::memcpy(d, s, n * sizeof(float)); }
void sScale(float *d, float s, std::size_t n) { for (std::size_t i = 0; i < n; ++i) d[i] *= s; }
void sAddScaled(float *d, const float *s, float f, std::size_t n) { for (std::size_t i = 0; i < n; ++i) d[i] += s[i] * f; }
void sAdd(float *d, const float *a, const float *b, std::size_t n) { for (std::size_t i = 0; i < n; ++i) d[i] = a[i] + b[i]; }
void sClamp(float *d, float lo, float hi, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        float v = d[i];
        if (v < lo) v = lo;
        else if (v > hi) v = hi;
        d[i] = v;
    }
}

#if ZAR_HAVE_SSE2
void sse2Fill(float *d, float v, std::size_t n)
{
    __m128 vv = _mm_set1_ps(v);
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4) _mm_storeu_ps(d + i, vv);
    for (; i < n; ++i) d[i] = v;
}
void sse2Copy(float *d, const float *s, std::size_t n)
{
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4) _mm_storeu_ps(d + i, _mm_loadu_ps(s + i));
    for (; i < n; ++i) d[i] = s[i];
}
void sse2Scale(float *d, float s, std::size_t n)
{
    __m128 ss = _mm_set1_ps(s);
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4) _mm_storeu_ps(d + i, _mm_mul_ps(_mm_loadu_ps(d + i), ss));
    for (; i < n; ++i) d[i] *= s;
}
void sse2AddScaled(float *d, const float *s, float f, std::size_t n)
{
    __m128 ff = _mm_set1_ps(f);
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4)
    {
        __m128 dv = _mm_loadu_ps(d + i);
        __m128 sv = _mm_loadu_ps(s + i);
        _mm_storeu_ps(d + i, _mm_add_ps(dv, _mm_mul_ps(sv, ff)));
    }
    for (; i < n; ++i) d[i] += s[i] * f;
}
void sse2Add(float *d, const float *a, const float *b, std::size_t n)
{
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4) _mm_storeu_ps(d + i, _mm_add_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    for (; i < n; ++i) d[i] = a[i] + b[i];
}
void sse2Clamp(float *d, float lo, float hi, std::size_t n)
{
    __m128 vlo = _mm_set1_ps(lo), vhi = _mm_set1_ps(hi);
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4)
    {
        __m128 v = _mm_loadu_ps(d + i);
        v = _mm_max_ps(v, vlo);
        v = _mm_min_ps(v, vhi);
        _mm_storeu_ps(d + i, v);
    }
    for (; i < n; ++i)
    {
        float v = d[i];
        if (v < lo) v = lo;
        else if (v > hi) v = hi;
        d[i] = v;
    }
}
#endif

} // namespace

// Forward decls for wider ISA TUs.
void AvxFill(float *, float, std::size_t);
void AvxCopy(float *, const float *, std::size_t);
void AvxScale(float *, float, std::size_t);
void AvxAddScaled(float *, const float *, float, std::size_t);
void AvxAdd(float *, const float *, const float *, std::size_t);
void AvxClamp(float *, float, float, std::size_t);
void Avx2Fill(float *, float, std::size_t);
void Avx2Copy(float *, const float *, std::size_t);
void Avx2Scale(float *, float, std::size_t);
void Avx2AddScaled(float *, const float *, float, std::size_t);
void Avx2Add(float *, const float *, const float *, std::size_t);
void Avx2Clamp(float *, float, float, std::size_t);
void Avx512Fill(float *, float, std::size_t);
void Avx512Copy(float *, const float *, std::size_t);
void Avx512Scale(float *, float, std::size_t);
void Avx512AddScaled(float *, const float *, float, std::size_t);
void Avx512Add(float *, const float *, const float *, std::size_t);
void Avx512Clamp(float *, float, float, std::size_t);
void NeonFill(float *, float, std::size_t);
void NeonCopy(float *, const float *, std::size_t);
void NeonScale(float *, float, std::size_t);
void NeonAddScaled(float *, const float *, float, std::size_t);
void NeonAdd(float *, const float *, const float *, std::size_t);
void NeonClamp(float *, float, float, std::size_t);

static bool UseSse2()
{
    SimdLevel a = GetActiveSimd();
    return a == SimdLevel::SSE2 || a == SimdLevel::SSE3 || a == SimdLevel::SSSE3 ||
           a == SimdLevel::SSE41 || a == SimdLevel::SSE42;
}

void FillFloat(float *d, float v, std::size_t n)
{
    if (n == 0) return;
    SimdLevel a = GetActiveSimd();
    switch (a)
    {
    case SimdLevel::AVX: AvxFill(d, v, n); return;
    case SimdLevel::AVX2: Avx2Fill(d, v, n); return;
    case SimdLevel::AVX512F: Avx512Fill(d, v, n); return;
    case SimdLevel::NEON: NeonFill(d, v, n); return;
    default: break;
    }
#if ZAR_HAVE_SSE2
    if (UseSse2() || a == SimdLevel::Auto) { sse2Fill(d, v, n); return; }
#endif
    sFill(d, v, n);
}

void CopyFloat(float *d, const float *s, std::size_t n)
{
    if (n == 0 || d == s) return;
    SimdLevel a = GetActiveSimd();
    switch (a)
    {
    case SimdLevel::AVX: AvxCopy(d, s, n); return;
    case SimdLevel::AVX2: Avx2Copy(d, s, n); return;
    case SimdLevel::AVX512F: Avx512Copy(d, s, n); return;
    case SimdLevel::NEON: NeonCopy(d, s, n); return;
    default: break;
    }
#if ZAR_HAVE_SSE2
    if (UseSse2() || a == SimdLevel::Auto) { sse2Copy(d, s, n); return; }
#endif
    sCopy(d, s, n);
}

void ScaleFloat(float *d, float s, std::size_t n)
{
    if (n == 0) return;
    SimdLevel a = GetActiveSimd();
    switch (a)
    {
    case SimdLevel::AVX: AvxScale(d, s, n); return;
    case SimdLevel::AVX2: Avx2Scale(d, s, n); return;
    case SimdLevel::AVX512F: Avx512Scale(d, s, n); return;
    case SimdLevel::NEON: NeonScale(d, s, n); return;
    default: break;
    }
#if ZAR_HAVE_SSE2
    if (UseSse2() || a == SimdLevel::Auto) { sse2Scale(d, s, n); return; }
#endif
    sScale(d, s, n);
}

void AddScaled(float *d, const float *s, float f, std::size_t n)
{
    if (n == 0) return;
    SimdLevel a = GetActiveSimd();
    switch (a)
    {
    case SimdLevel::AVX: AvxAddScaled(d, s, f, n); return;
    case SimdLevel::AVX2: Avx2AddScaled(d, s, f, n); return;
    case SimdLevel::AVX512F: Avx512AddScaled(d, s, f, n); return;
    case SimdLevel::NEON: NeonAddScaled(d, s, f, n); return;
    default: break;
    }
#if ZAR_HAVE_SSE2
    if (UseSse2() || a == SimdLevel::Auto) { sse2AddScaled(d, s, f, n); return; }
#endif
    sAddScaled(d, s, f, n);
}

void AddArrays(float *d, const float *a, const float *b, std::size_t n)
{
    if (n == 0) return;
    SimdLevel active = GetActiveSimd();
    switch (active)
    {
    case SimdLevel::AVX: AvxAdd(d, a, b, n); return;
    case SimdLevel::AVX2: Avx2Add(d, a, b, n); return;
    case SimdLevel::AVX512F: Avx512Add(d, a, b, n); return;
    case SimdLevel::NEON: NeonAdd(d, a, b, n); return;
    default: break;
    }
#if ZAR_HAVE_SSE2
    if (UseSse2() || active == SimdLevel::Auto) { sse2Add(d, a, b, n); return; }
#endif
    sAdd(d, a, b, n);
}

void ClampFloat(float *d, float lo, float hi, std::size_t n)
{
    if (n == 0) return;
    SimdLevel a = GetActiveSimd();
    switch (a)
    {
    case SimdLevel::AVX: AvxClamp(d, lo, hi, n); return;
    case SimdLevel::AVX2: Avx2Clamp(d, lo, hi, n); return;
    case SimdLevel::AVX512F: Avx512Clamp(d, lo, hi, n); return;
    case SimdLevel::NEON: NeonClamp(d, lo, hi, n); return;
    default: break;
    }
#if ZAR_HAVE_SSE2
    if (UseSse2() || a == SimdLevel::Auto) { sse2Clamp(d, lo, hi, n); return; }
#endif
    sClamp(d, lo, hi, n);
}

void PressureUpdate(float *pv, const float *vxL, const float *vxC,
                    const float *vyT, const float *vyC,
                    float loss, float step, std::size_t n)
{
    // Scalar fused loop; auto-vectorized by compiler, dispatched width varies.
    for (std::size_t i = 0; i < n; ++i)
    {
        float dp = (vxL[i] - vxC[i]) + (vyT[i] - vyC[i]);
        pv[i] = pv[i] * loss + dp * step;
    }
}

void VelocityUpdate(float *vx, float *vy, const float *pv,
                    const float *pvX1, const float *pvY1,
                    float vloss, float tstep, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        float dx = pv[i] - pvX1[i];
        float dy = pv[i] - pvY1[i];
        vx[i] = vx[i] * vloss + dx * tstep;
        vy[i] = vy[i] * vloss + dy * tstep;
    }
}

} // namespace Kernels
} // namespace ZarPerf
