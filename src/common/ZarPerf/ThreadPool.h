// ZarPerf ThreadPool - lightweight fixed thread pool for TPT-ZarMod.
// Minimal professional implementation, C++17, no external dependencies.
#ifndef ZARPERF_THREADPOOL_H
#define ZARPERF_THREADPOOL_H

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace ZarPerf {

class ThreadPool {
public:
    explicit ThreadPool(std::size_t numThreads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;

    // Enqueue a task, returns future.
    template <class F>
    auto Enqueue(F &&f) -> std::future<decltype(f())>;

    // Parallel for over [begin, end). Splits into blocks.
    template <class Index, class Func>
    void ParallelFor(Index begin, Index end, Func &&func, std::size_t minChunk = 1);

    std::size_t ThreadCount() const { return workers_.size(); }
    void WaitIdle();

    static unsigned int HardwareThreads();

private:
    void WorkerLoop();

    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> queue_;
    mutable std::mutex queueMutex_;
    std::condition_variable queueCv_;
    std::condition_variable idleCv_;
    std::atomic<std::size_t> busy_{ 0 };
    std::atomic<bool> stop_{ false };
};

inline unsigned int ThreadPool::HardwareThreads()
{
    unsigned int n = std::thread::hardware_concurrency();
    if (n == 0)
        n = 4;
    if (n > 64)
        n = 64;
    return n;
}

inline ThreadPool::ThreadPool(std::size_t numThreads)
{
    if (numThreads == 0)
        numThreads = HardwareThreads();
    if (numThreads > 64)
        numThreads = 64;
    if (numThreads == 0)
        numThreads = 1;
    workers_.reserve(numThreads);
    for (std::size_t i = 0; i < numThreads; ++i)
        workers_.emplace_back([this]() { WorkerLoop(); });
}

inline ThreadPool::~ThreadPool()
{
    stop_.store(true, std::memory_order_release);
    queueCv_.notify_all();
    for (auto &t : workers_)
        if (t.joinable())
            t.join();
}

inline void ThreadPool::WorkerLoop()
{
    for (;;)
    {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(queueMutex_);
            queueCv_.wait(lock, [this]() { return stop_.load(std::memory_order_acquire) || !queue_.empty(); });
            if (stop_.load(std::memory_order_acquire) && queue_.empty())
                return;
            task = std::move(queue_.front());
            queue_.pop();
            ++busy_;
        }
        task();
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            --busy_;
            if (queue_.empty() && busy_.load(std::memory_order_acquire) == 0)
                idleCv_.notify_all();
        }
    }
}

inline void ThreadPool::WaitIdle()
{
    std::unique_lock<std::mutex> lock(queueMutex_);
    idleCv_.wait(lock, [this]() { return queue_.empty() && busy_.load(std::memory_order_acquire) == 0; });
}

template <class F>
inline auto ThreadPool::Enqueue(F &&f) -> std::future<decltype(f())>
{
    using Ret = decltype(f());
    auto task = std::make_shared<std::packaged_task<Ret()>>(std::forward<F>(f));
    std::future<Ret> fut = task->get_future();
    {
        std::lock_guard<std::mutex> lock(queueMutex_);
        if (stop_.load(std::memory_order_acquire))
            throw std::runtime_error("ThreadPool stopped");
        queue_.emplace([task]() { (*task)(); });
    }
    queueCv_.notify_one();
    return fut;
}

template <class Index, class Func>
inline void ThreadPool::ParallelFor(Index begin, Index end, Func &&func, std::size_t minChunk)
{
    if (end <= begin)
        return;
    const std::size_t nThreads = workers_.size();
    if (nThreads <= 1)
    {
        for (Index i = begin; i < end; ++i)
            func(i);
        return;
    }
    std::size_t total = static_cast<std::size_t>(end - begin);
    std::size_t chunks = nThreads * 4;
    if (chunks == 0)
        chunks = 1;
    std::size_t chunk = (total + chunks - 1) / chunks;
    if (chunk < minChunk)
        chunk = minChunk;
    if (chunk > total)
        chunk = total;

    std::atomic<Index> next(begin);
    std::vector<std::future<void>> futs;
    futs.reserve(nThreads);
    for (std::size_t t = 0; t < nThreads; ++t)
    {
        futs.emplace_back(Enqueue([&, chunk]() {
            for (;;)
            {
                Index s = next.fetch_add(static_cast<Index>(chunk), std::memory_order_relaxed);
                if (s >= end)
                    break;
                Index e = s + static_cast<Index>(chunk);
                if (e > end)
                    e = end;
                for (Index i = s; i < e; ++i)
                    func(i);
            }
        }));
    }
    for (auto &f : futs)
        f.get();
}

// Global pool accessor.
ThreadPool &GlobalPool();
void SetGlobalThreadCount(std::size_t n);
std::size_t GetGlobalThreadCount();

} // namespace ZarPerf

#endif
