// Perf config implementation.
#include "PerfConfig.h"
#include "SimdDispatch.h"
#include "ThreadPool.h"

namespace ZarPerf {

void InitPerf(unsigned int numThreads, int simdLevel)
{
    InitSimdDispatch();
    if (numThreads == 0)
        numThreads = ThreadPool::HardwareThreads();
    SetGlobalThreadCount(numThreads);
    SetSimdLevel(SimdLevelFromInt(simdLevel));
}

unsigned int GetNumThreads()
{
    return static_cast<unsigned int>(GetGlobalThreadCount());
}

void SetNumThreads(unsigned int n)
{
    SetGlobalThreadCount(n ? n : ThreadPool::HardwareThreads());
}

} // namespace ZarPerf
