// Global thread pool instance.
#include "ThreadPool.h"
#include <memory>
#include <mutex>

namespace ZarPerf {

namespace {
std::unique_ptr<ThreadPool> g_pool;
std::mutex g_poolMutex;
std::size_t g_threadCount = 0;
}

ThreadPool &GlobalPool()
{
    std::lock_guard<std::mutex> lock(g_poolMutex);
    if (!g_pool)
    {
        std::size_t n = g_threadCount ? g_threadCount : ThreadPool::HardwareThreads();
        g_pool.reset(new ThreadPool(n));
    }
    return *g_pool;
}

void SetGlobalThreadCount(std::size_t n)
{
    std::lock_guard<std::mutex> lock(g_poolMutex);
    if (n == 0)
        n = ThreadPool::HardwareThreads();
    if (n > 64)
        n = 64;
    g_threadCount = n;
    g_pool.reset(new ThreadPool(n));
}

std::size_t GetGlobalThreadCount()
{
    std::lock_guard<std::mutex> lock(g_poolMutex);
    if (g_pool)
        return g_pool->ThreadCount();
    return g_threadCount ? g_threadCount : ThreadPool::HardwareThreads();
}

} // namespace ZarPerf
