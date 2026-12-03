// NEON kernels (ARM only, scalar fallback on x86).
#include "SimdKernels.h"
#include <algorithm>
#include <cstring>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace ZarPerf {
namespace Kernels {

void NeonFill(float *d, float v, std::size_t n)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t vv = vdupq_n_f32(v);
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4) vst1q_f32(d + i, vv);
    for (; i < n; ++i) d[i] = v;
#else
    std::fill(d, d + n, v);
#endif
}
void NeonCopy(float *d, const float *s, std::size_t n)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4) vst1q_f32(d + i, vld1q_f32(s + i));
    for (; i < n; ++i) d[i] = s[i];
#else
    std::memcpy(d, s, n * sizeof(float));
#endif
}
void NeonScale(float *d, float s, std::size_t n)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t ss = vdupq_n_f32(s);
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4) vst1q_f32(d + i, vmulq_f32(vld1q_f32(d + i), ss));
    for (; i < n; ++i) d[i] *= s;
#else
    for (std::size_t i = 0; i < n; ++i) d[i] *= s;
#endif
}
void NeonAddScaled(float *d, const float *s, float f, std::size_t n)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t ff = vdupq_n_f32(f);
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4)
    {
        float32x4_t dv = vld1q_f32(d + i);
        float32x4_t sv = vld1q_f32(s + i);
        vst1q_f32(d + i, vmlaq_f32(dv, sv, ff));
    }
    for (; i < n; ++i) d[i] += s[i] * f;
#else
    for (std::size_t i = 0; i < n; ++i) d[i] += s[i] * f;
#endif
}
void NeonAdd(float *d, const float *a, const float *b, std::size_t n)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4) vst1q_f32(d + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    for (; i < n; ++i) d[i] = a[i] + b[i];
#else
    for (std::size_t i = 0; i < n; ++i) d[i] = a[i] + b[i];
#endif
}
void NeonClamp(float *d, float lo, float hi, std::size_t n)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t vlo = vdupq_n_f32(lo), vhi = vdupq_n_f32(hi);
    std::size_t i = 0, n4 = n & ~std::size_t(3);
    for (; i < n4; i += 4)
    {
        float32x4_t v = vld1q_f32(d + i);
        v = vmaxq_f32(v, vlo);
        v = vminq_f32(v, vhi);
        vst1q_f32(d + i, v);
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
