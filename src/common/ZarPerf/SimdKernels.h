// Vector kernels with runtime SIMD dispatch.
#ifndef ZARPERF_SIMDKERNELS_H
#define ZARPERF_SIMDKERNELS_H

#include <cstddef>

namespace ZarPerf {
namespace Kernels {

void FillFloat(float *dst, float v, std::size_t n);
void CopyFloat(float *dst, const float *src, std::size_t n);
void ScaleFloat(float *dst, float s, std::size_t n);
void AddScaled(float *dst, const float *src, float s, std::size_t n);
void AddArrays(float *dst, const float *a, const float *b, std::size_t n);
void ClampFloat(float *dst, float lo, float hi, std::size_t n);
// Air helpers: pv *= loss; pv += dp * step  (fused for pressure update)
void PressureUpdate(float *pv, const float *vxL, const float *vxC,
                    const float *vyT, const float *vyC,
                    float loss, float step, std::size_t n);
// Velocity update: vx *= vloss; vx += dx * tstep
void VelocityUpdate(float *vx, float *vy, const float *pv,
                    const float *pvX1, const float *pvY1,
                    float vloss, float tstep, std::size_t n);

} // namespace Kernels
} // namespace ZarPerf

#endif
