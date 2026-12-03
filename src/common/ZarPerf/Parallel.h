// Parallel helpers built on ThreadPool.
#ifndef ZARPERF_PARALLEL_H
#define ZARPERF_PARALLEL_H

#include "ThreadPool.h"
#include <cstddef>

namespace ZarPerf {

// Parallel for over integer range [begin, end).
template <class Index, class Func>
inline void ParallelFor(Index begin, Index end, Func &&func)
{
    if (end <= begin)
        return;
    std::size_t total = static_cast<std::size_t>(end - begin);
    std::size_t threads = GetGlobalThreadCount();
    // Small workloads run inline to avoid ThreadPool overhead (critical at 700+ FPS).
    // Grids (96/153 rows) stay single-threaded; particles/renderer use own 4096 thresholds via GlobalPool directly.
    if (threads <= 1 || total < 512)
    {
        for (Index i = begin; i < end; ++i)
            func(i);
        return;
    }
    GlobalPool().ParallelFor(begin, end, std::forward<Func>(func), 1);
}

// Parallel rows helper: func(y) for y in [0, rows).
template <class Func>
inline void ParallelRows(int rows, Func &&func)
{
    ParallelFor(0, rows, std::forward<Func>(func));
}

} // namespace ZarPerf

#endif
