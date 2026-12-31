#pragma once
// Direct Round-to-Nearest-Even (RNE) & TPDF quantization directly from internal precision T
// (double / dd / fp128 / fp256) with zero intermediate double-rounding.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <type_traits>

#include "dd.h"
#include "mp_float.h"
#include "util.h"

namespace up {

namespace detail {

// Exact sign of a multi-precision expansion (-1, 0, +1) inspecting all limbs.
inline int mp_sign(double x) noexcept {
  return (x > 0.0) ? 1 : ((x < 0.0) ? -1 : 0);
}

inline int mp_sign(const dd& x) noexcept {
  if (x.hi > 0.0) return 1;
  if (x.hi < 0.0) return -1;
  if (x.lo > 0.0) return 1;
  if (x.lo < 0.0) return -1;
  return 0;
}

template <int N>
inline int mp_sign(const FpExp<N>& x) noexcept {
  for (int i = 0; i < N; ++i) {
    if (x.v[i] > 0.0) return 1;
    if (x.v[i] < 0.0) return -1;
  }
  return 0;
}

inline std::uint32_t float_bits(float f) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline std::uint64_t double_bits(double d) noexcept {
  std::uint64_t u = 0;
  std::memcpy(&u, &d, sizeof(u));
  return u;
}

// Direct IEEE 754 RNE from internal precision T to binary32 float (zero double-rounding).
template <class T>
inline float rne_to_float(const T& x) noexcept {
  using MT = MpTraits<T>;
  const double h = MT::to_double(x);
  if (!std::isfinite(h) || h == 0.0) return static_cast<float>(h);
  if constexpr (std::is_same_v<T, double>) {
    return static_cast<float>(h);
  } else {
    const float fa = static_cast<float>(h);
    if (!std::isfinite(fa)) return fa;
    const T err = x - MT::from_double(static_cast<double>(fa));
    const int sgn = mp_sign(err);
    if (sgn == 0) return fa;
    const float fb = std::nextafter(
        fa, sgn > 0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
    if (!std::isfinite(fb)) return fa;
    // Exact midpoint between two adjacent float32 values is representable with 0 error in binary64.
    const double mid = 0.5 * (static_cast<double>(fa) + static_cast<double>(fb));
    const int cmp = mp_sign(x - MT::from_double(mid));
    if (sgn > 0) {
      if (cmp < 0) return fa;
      if (cmp > 0) return fb;
      return ((float_bits(fa) & 1u) == 0u) ? fa : fb;
    } else {
      if (cmp > 0) return fa;
      if (cmp < 0) return fb;
      return ((float_bits(fa) & 1u) == 0u) ? fa : fb;
    }
  }
}

// Direct IEEE 754 RNE from internal precision T to binary64 double (zero double-rounding).
template <class T>
inline double rne_to_double(const T& x) noexcept {
  if constexpr (std::is_same_v<T, double>) {
    return x;
  } else if constexpr (std::is_same_v<T, dd>) {
    const double hi = x.hi;
    const double lo = x.lo;
    if (!std::isfinite(hi) || lo == 0.0) return hi;
    const double fb = std::nextafter(
        hi, lo > 0.0 ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity());
    if (!std::isfinite(fb)) return hi;
    const double half_step = 0.5 * (fb - hi);
    const double alo = std::fabs(lo);
    const double ahs = std::fabs(half_step);
    if (alo < ahs) return hi;
    if (alo > ahs) return fb;
    return ((double_bits(hi) & 1ULL) == 0ULL) ? hi : fb;
  } else {
    using MT = MpTraits<T>;
    const double hi = x.v[0];
    if (!std::isfinite(hi)) return hi;
    const T rem = x - MT::from_double(hi);
    const int sgn = mp_sign(rem);
    if (sgn == 0) return hi;
    const double fb = std::nextafter(
        hi, sgn > 0 ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity());
    if (!std::isfinite(fb)) return hi;
    const double half_step = 0.5 * (fb - hi);
    const T diff = rem - MT::from_double(half_step);
    const int cmp = mp_sign(diff);
    if (sgn > 0) {
      if (cmp < 0) return hi;
      if (cmp > 0) return fb;
      return ((double_bits(hi) & 1ULL) == 0ULL) ? hi : fb;
    } else {
      if (cmp > 0) return hi;
      if (cmp < 0) return fb;
      return ((double_bits(hi) & 1ULL) == 0ULL) ? hi : fb;
    }
  }
}

// Direct RNE from internal precision T (already scaled in LSB units) to clamped int32_t.
template <class T>
inline std::int32_t rne_to_int32(const T& x, std::int64_t min_val, std::int64_t max_val) noexcept {
  using MT = MpTraits<T>;
  const double approx = MT::to_double(x);
  if (!std::isfinite(approx)) return 0;
  if (approx <= static_cast<double>(min_val) - 1.0) return static_cast<std::int32_t>(min_val);
  if (approx >= static_cast<double>(max_val) + 1.0) return static_cast<std::int32_t>(max_val);

  if constexpr (std::is_same_v<T, double>) {
    double s = round_nearest_even(x);
    if (s < static_cast<double>(min_val)) s = static_cast<double>(min_val);
    if (s > static_cast<double>(max_val)) s = static_cast<double>(max_val);
    return static_cast<std::int32_t>(s);
  } else {
    std::int64_t n = static_cast<std::int64_t>(std::floor(approx));
    T rem = x - MT::from_int64(n);
    const T one = MT::from_double(1.0);
    const T zero = MT::from_double(0.0);
    while (mp_sign(rem - zero) < 0) {
      --n;
      rem += one;
    }
    while (mp_sign(rem - one) >= 0) {
      ++n;
      rem -= one;
    }
    const T diff = rem - MT::from_double(0.5);
    const int cmp = mp_sign(diff);
    std::int64_t rounded = n;
    if (cmp > 0) {
      rounded = n + 1;
    } else if (cmp == 0) {
      rounded = ((n & 1LL) == 0LL) ? n : (n + 1);
    }
    if (rounded < min_val) rounded = min_val;
    if (rounded > max_val) rounded = max_val;
    return static_cast<std::int32_t>(rounded);
  }
}

}  // namespace detail

template <class T>
class Quantizer {
 public:
  using MT = MpTraits<T>;

  Quantizer(const T& gain, int bit_depth, bool is_float, bool tpdf_dither, std::uint64_t seed = 0x5eed)
      : gain_(gain),
        bit_depth_(bit_depth),
        is_float_(is_float),
        tpdf_((!is_float) && tpdf_dither),
        int_full_(bit_depth == 24 ? 8388608.0 : 2147483648.0),
        int_min_(bit_depth == 24 ? -8388608LL : -2147483648LL),
        int_max_(bit_depth == 24 ? 8388607LL : 2147483647LL),
        scale_int_(gain * MT::from_double(int_full_)),
        rng_(seed) {}

  inline std::int32_t to_int(const T& sample) noexcept {
    T sd = sample * scale_int_;
    if (tpdf_) {
      std::uniform_real_distribution<double> u(0.0, 1.0);
      sd += MT::from_double(u(rng_) - u(rng_));
    }
    return detail::rne_to_int32(sd, int_min_, int_max_);
  }

  // Stateless (thread-safe) direct RNE quantization when TPDF dither is disabled.
  inline std::int32_t to_int_rne(const T& sample) const noexcept {
    return detail::rne_to_int32(sample * scale_int_, int_min_, int_max_);
  }

  inline float to_float32(const T& sample) const noexcept {
    return detail::rne_to_float(sample * gain_);
  }

  inline double to_float64(const T& sample) const noexcept {
    return detail::rne_to_double(sample * gain_);
  }

  inline T scaled(const T& sample) const noexcept { return sample * gain_; }

 private:
  T gain_;
  int bit_depth_;
  bool is_float_;
  bool tpdf_;
  double int_full_;
  std::int64_t int_min_;
  std::int64_t int_max_;
  T scale_int_;
  std::mt19937_64 rng_;
};

}  // namespace up
