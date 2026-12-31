#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

namespace up {

inline int resolve_threads(int t) {
  if (t > 0) return t;
  unsigned n = std::thread::hardware_concurrency();
  return n ? static_cast<int>(n) : 1;
}

namespace detail {
void parallel_for_pool(std::size_t n, int threads, std::size_t min_chunk,
                       void (*fn)(void*, std::size_t, std::size_t), void* ctx);
}  // namespace detail

// Split [0,n) into contiguous ranges and run f(begin,end) on a persistent worker thread pool.
template <class F>
void parallel_for(std::size_t n, int threads, F&& f, std::size_t min_chunk = 1u << 16) {
  if (n == 0) return;
  if (threads <= 1 || n < min_chunk * 2) {
    f(std::size_t(0), n);
    return;
  }
  using Fn = std::remove_reference_t<F>;
  detail::parallel_for_pool(
      n, threads, min_chunk,
      [](void* ctx, std::size_t b, std::size_t e) { (*static_cast<Fn*>(ctx))(b, e); },
      const_cast<void*>(static_cast<const void*>(&f)));
}

// Smallest / largest 2^a 3^b 5^c  (>= n / <= n).
std::size_t next_fast_size(std::size_t n);
std::size_t prev_fast_size(std::size_t n);
// Smallest / largest 4 * (2^a 3^b 5^c)  (>= n / <= n), required for DdRealFft.
std::size_t next_fast_size_mult4(std::size_t n);
std::size_t prev_fast_size_mult4(std::size_t n);

inline double db_to_lin(double db) { return std::pow(10.0, db / 20.0); }
inline double lin_to_db(double x) { return 20.0 * std::log10(x); }

// Deterministic IEEE 754 Round-to-Nearest-Even (ties to even integer), independent of fenv state.
inline double round_nearest_even(double x) noexcept {
  const double fl = std::floor(x);
  const double diff = x - fl;
  if (diff < 0.5) return fl;
  if (diff > 0.5) return fl + 1.0;
  return (std::fmod(fl, 2.0) == 0.0) ? fl : (fl + 1.0);
}

// Overflow-safe saturating 64-bit unsigned size arithmetic for ultra-long tap memory planning.
inline std::size_t sat_add(std::size_t a, std::size_t b) noexcept {
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  return (a > kMax - b) ? kMax : (a + b);
}

inline std::size_t sat_mul(std::size_t a, std::size_t b) noexcept {
  if (a == 0 || b == 0) return 0;
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  return (a > kMax / b) ? kMax : (a * b);
}

struct SystemRamInfo {
  std::size_t total_bytes = 0;
  std::size_t available_bytes = 0;
};

// Queries OS total & available physical RAM in bytes (0 when unavailable).
SystemRamInfo query_system_ram() noexcept;

// Test hook: override detected RAM (pass 0, 0 to restore real OS query).
void set_system_ram_override(std::size_t total_bytes, std::size_t available_bytes) noexcept;

}  // namespace up
