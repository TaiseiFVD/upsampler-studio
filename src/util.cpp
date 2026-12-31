#include "util.h"

#include <atomic>
#include <condition_variable>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace up {

namespace {
std::atomic<std::size_t> g_override_total_ram{0};
std::atomic<std::size_t> g_override_avail_ram{0};

thread_local bool g_in_pool_worker = false;

class PersistentThreadPool {
 public:
  PersistentThreadPool() {
    const int hw = resolve_threads(0);
    const std::size_t n_workers = (hw > 1) ? static_cast<std::size_t>(hw - 1) : 0;
    workers_.reserve(n_workers);
    for (std::size_t i = 0; i < n_workers; ++i) {
      workers_.emplace_back([this, i] { worker_loop(i); });
    }
  }

  ~PersistentThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void run(std::size_t n, int threads, std::size_t min_chunk,
           void (*fn)(void*, std::size_t, std::size_t), void* ctx) {
    const std::size_t max_nt = workers_.size() + 1;
    std::size_t nt = std::min<std::size_t>(static_cast<std::size_t>(std::max(threads, 1)),
                                           std::max<std::size_t>(1, n / std::max<std::size_t>(1, min_chunk)));
    nt = std::min(nt, max_nt);
    if (nt <= 1 || g_in_pool_worker) {
      fn(ctx, 0, n);
      return;
    }

    // Serialize callers (pipeline is single-track sequential, so this lock is uncontended)
    std::unique_lock<std::mutex> call_lk(call_mu_);
    const std::size_t per = (n + nt - 1) / nt;
    std::size_t active_workers = 0;
    for (std::size_t t = 1; t < nt; ++t) {
      if (t * per >= n) break;
      ++active_workers;
    }
    if (active_workers == 0) {
      fn(ctx, 0, n);
      return;
    }

    {
      std::lock_guard<std::mutex> lk(mu_);
      job_fn_ = fn;
      job_ctx_ = ctx;
      job_n_ = n;
      job_per_ = per;
      job_workers_ = active_workers;
      job_err_ = nullptr;
      remaining_.store(active_workers, std::memory_order_release);
      ++gen_;
    }
    cv_start_.notify_all();

    // Main thread executes chunk 0
    std::exception_ptr main_err = nullptr;
    try {
      fn(ctx, 0, std::min(n, per));
    } catch (...) {
      main_err = std::current_exception();
    }

    // Wait for all active workers to finish
    if (remaining_.load(std::memory_order_acquire) != 0) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
    }

    if (main_err) std::rethrow_exception(main_err);
    if (job_err_) std::rethrow_exception(job_err_);
  }

 private:
  void worker_loop(std::size_t worker_idx) {
    g_in_pool_worker = true;
    std::uint64_t seen_gen = 0;
    while (true) {
      void (*fn)(void*, std::size_t, std::size_t) = nullptr;
      void* ctx = nullptr;
      std::size_t n = 0, per = 0, active = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&] { return gen_ != seen_gen; });
        seen_gen = gen_;
        if (stop_) return;
        fn = job_fn_;
        ctx = job_ctx_;
        n = job_n_;
        per = job_per_;
        active = job_workers_;
      }
      if (worker_idx < active) {
        const std::size_t t = worker_idx + 1;
        const std::size_t b = t * per;
        const std::size_t e = std::min(n, b + per);
        try {
          if (b < e) fn(ctx, b, e);
        } catch (...) {
          std::lock_guard<std::mutex> lk(mu_);
          if (!job_err_) job_err_ = std::current_exception();
        }
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lk(mu_);
          cv_done_.notify_one();
        }
      }
    }
  }

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;
  bool stop_ = false;
  std::uint64_t gen_ = 0;
  void (*job_fn_)(void*, std::size_t, std::size_t) = nullptr;
  void* job_ctx_ = nullptr;
  std::size_t job_n_ = 0;
  std::size_t job_per_ = 0;
  std::size_t job_workers_ = 0;
  std::exception_ptr job_err_ = nullptr;
  std::atomic<std::size_t> remaining_{0};
};

PersistentThreadPool& global_pool() {
  static PersistentThreadPool pool;
  return pool;
}

}  // namespace

namespace detail {
void parallel_for_pool(std::size_t n, int threads, std::size_t min_chunk,
                       void (*fn)(void*, std::size_t, std::size_t), void* ctx) {
  global_pool().run(n, threads, min_chunk, fn, ctx);
}
}  // namespace detail

std::size_t next_fast_size(std::size_t n) {
  if (n <= 1) return 1;
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  const std::size_t lim = (n > kMax / 2) ? kMax : (2 * n);
  std::size_t best = kMax;
  for (std::size_t p5 = 1; p5 < lim; ) {
    for (std::size_t p3 = p5; p3 < lim; ) {
      std::size_t v = p3;
      bool ok = true;
      while (v < n) {
        if (v > kMax / 2) {
          ok = false;
          break;
        }
        v *= 2;
      }
      if (ok) best = std::min(best, v);
      if (p3 > (lim - 1) / 3) break;
      p3 *= 3;
    }
    if (p5 > (lim - 1) / 5) break;
    p5 *= 5;
  }
  return best;
}

std::size_t prev_fast_size(std::size_t n) {
  if (n <= 1) return 1;
  std::size_t best = 1;
  for (std::size_t p5 = 1; p5 <= n; ) {
    for (std::size_t p3 = p5; p3 <= n; ) {
      std::size_t v = p3;
      while (v <= n / 2) v *= 2;
      best = std::max(best, v);
      if (p3 > n / 3) break;
      p3 *= 3;
    }
    if (p5 > n / 5) break;
    p5 *= 5;
  }
  return best;
}

std::size_t next_fast_size_mult4(std::size_t n) {
  if (n <= 4) return 4;
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  const std::size_t sub = next_fast_size(n / 4 + ((n % 4 != 0) ? 1 : 0));
  return (sub > kMax / 4) ? kMax : (4 * sub);
}

std::size_t prev_fast_size_mult4(std::size_t n) {
  if (n < 4) return 0;
  return 4 * prev_fast_size(n / 4);
}

void set_system_ram_override(std::size_t total_bytes, std::size_t available_bytes) noexcept {
  g_override_total_ram.store(total_bytes, std::memory_order_relaxed);
  g_override_avail_ram.store(available_bytes, std::memory_order_relaxed);
}

SystemRamInfo query_system_ram() noexcept {
  const std::size_t ov_tot = g_override_total_ram.load(std::memory_order_relaxed);
  const std::size_t ov_av = g_override_avail_ram.load(std::memory_order_relaxed);
  if (ov_tot > 0 || ov_av > 0) {
    return {ov_tot > 0 ? ov_tot : ov_av, ov_av > 0 ? ov_av : ov_tot};
  }
  SystemRamInfo info;
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st)) {
    info.total_bytes = static_cast<std::size_t>(st.ullTotalPhys);
    info.available_bytes = static_cast<std::size_t>(st.ullAvailPhys);
  }
#else
  std::ifstream f("/proc/meminfo");
  std::string line;
  std::size_t mem_free = 0, buffers = 0, cached = 0;
  while (std::getline(f, line)) {
    std::istringstream iss(line);
    std::string key;
    std::size_t kb = 0;
    if (!(iss >> key >> kb)) continue;
    if (key == "MemTotal:") info.total_bytes = sat_mul(kb, 1024);
    else if (key == "MemAvailable:") info.available_bytes = sat_mul(kb, 1024);
    else if (key == "MemFree:") mem_free = sat_mul(kb, 1024);
    else if (key == "Buffers:") buffers = sat_mul(kb, 1024);
    else if (key == "Cached:") cached = sat_mul(kb, 1024);
  }
  if (info.available_bytes == 0 && (mem_free > 0 || buffers > 0 || cached > 0)) {
    info.available_bytes = sat_add(mem_free, sat_add(buffers, cached));
  }
#endif
  return info;
}

}  // namespace up
