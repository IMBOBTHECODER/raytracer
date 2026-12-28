// Shared by bvh.cpp and tracer.cpp: exports, errors and a small thread pool.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#ifdef _WIN32
#define RT_API extern "C" __declspec(dllexport)
#else
#define RT_API extern "C" __attribute__((visibility("default")))
#endif

// C++ exceptions must not reach Python. Exported functions store the message here
// and return an error value instead. Defined in bvh.cpp.
void set_error(const char* message);

// Worker threads that live as long as this object. Kept local to one exported call:
// a global pool would have to be shut down while Windows unloads the library, which can hang.
class Pool {
public:
    explicit Pool(int threads) {
        if (threads <= 0) threads = (int)std::thread::hardware_concurrency();
        size_ = threads > 0 ? threads : 1;
        try {
            for (int i = 1; i < size_; i++) workers_.emplace_back([this] { work(); });
        } catch (const std::system_error&) {
            // The system is out of threads: carry on with the ones we have
        }
    }

    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : workers_) t.join();
    }

    int size() const { return size_; }

    // Call fn(i) for every i in 0..count, `grain` at a time. fn must not throw.
    void run(int64_t count, int64_t grain, const std::function<void(int64_t)>& fn) {
        if (grain < 1) grain = 1;
        if (workers_.empty() || count <= grain) {
            for (int64_t i = 0; i < count; i++) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            fn_ = &fn;
            count_ = count;
            grain_ = grain;
            next_ = 0;
            busy_ = (int)workers_.size();
            round_++;
        }
        wake_.notify_all();
        take();
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return busy_ == 0; });
    }

private:
    void take() {
        for (;;) {
            int64_t begin = next_.fetch_add(grain_);
            if (begin >= count_) return;
            int64_t end = begin + grain_ < count_ ? begin + grain_ : count_;
            for (int64_t i = begin; i < end; i++) (*fn_)(i);
        }
    }

    void work() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || round_ != seen; });
                if (stop_) return;
                seen = round_;
            }
            take();
            std::lock_guard<std::mutex> lock(mutex_);
            if (--busy_ == 0) done_.notify_one();
        }
    }

    int size_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    const std::function<void(int64_t)>* fn_ = nullptr;
    std::atomic<int64_t> next_{0};
    int64_t count_ = 0, grain_ = 1;
    int busy_ = 0;
    uint64_t round_ = 0;
    bool stop_ = false;
};
