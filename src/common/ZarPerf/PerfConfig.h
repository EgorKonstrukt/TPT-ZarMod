// Global performance configuration.
#ifndef ZARPERF_PERFCONFIG_H
#define ZARPERF_PERFCONFIG_H

#include "SimdDispatch.h"
#include <cstddef>

namespace ZarPerf {

void InitPerf(unsigned int numThreads, int simdLevel);
unsigned int GetNumThreads();
void SetNumThreads(unsigned int n);

} // namespace ZarPerf

#endif
