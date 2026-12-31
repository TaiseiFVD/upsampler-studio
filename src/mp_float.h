#pragma once
// Multi-precision floating-point expansion arithmetic (C++20, zero external dependencies):
//   - dd    : 107-bit (Double-Double, 2 x double, 106-bit significand, 16 bytes)
//   - fp128 : 128-bit+ (Triple-Double, 3 x double, 159-bit significand, 24 bytes)
//   - fp256 : 256-bit+ (Penta-Double,  5 x double, 265-bit significand, 40 bytes)
//
// Uses Shewchuk's exact error-free Grow-Expansion and Compress algorithms with
// hardware FMA (std::fma). Compile with -ffp-contract=off.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "dd.h"

namespace up {

template <int N>
struct FpExp {
  static_assert(N >= 2 && N <= 8, "FpExp supports 2..8 limbs");
  double v[N] = {};  // Most-significant limb first: |v[0]| >= |v[1]| >= ... >= |v[N-1]|

  constexpr FpExp() = default;
  constexpr explicit FpExp(double x) noexcept {
    v[0] = x;
    for (int i = 1; i < N; ++i) v[i] = 0.0;
  }

  constexpr double hi() const noexcept { return v[0]; }

  constexpr FpExp operator-() const noexcept {
    FpExp r;
    for (int i = 0; i < N; ++i) r.v[i] = -v[i];
    return r;
  }

  static inline FpExp from_int64(std::int64_t x) noexcept {
    const double h = static_cast<double>(x);
    const std::int64_t rem = x - static_cast<std::int64_t>(h);
    FpExp r;
    const dd s = dd::two_sum(h, static_cast<double>(rem));
    r.v[0] = s.hi;
    r.v[1] = s.lo;
    for (int i = 2; i < N; ++i) r.v[i] = 0.0;
    return r;
  }

  // Shewchuk GROW-EXPANSION on ascending array e[0..len-1].
  static inline int grow(double* e, int len, double b) noexcept {
    if (b == 0.0) return len;
    double q = b;
    int out = 0;
    for (int i = 0; i < len; ++i) {
      const dd s = dd::two_sum(q, e[i]);
      q = s.hi;
      if (s.lo != 0.0) e[out++] = s.lo;
    }
    if (q != 0.0 || out == 0) e[out++] = q;
    return out;
  }

  // Shewchuk COMPRESS on ascending array e[0..len-1]; returns new compressed length.
  static inline int compress_asc(double* e, int len) noexcept {
    if (len <= 1) return len;
    // Top-down pass (MSB -> LSB)
    double Q = e[len - 1];
    int bottom = len - 1;
    for (int i = len - 2; i >= 0; --i) {
      const dd s = dd::two_sum(Q, e[i]);
      if (s.lo != 0.0) {
        e[bottom--] = s.hi;
        Q = s.lo;
      } else {
        Q = s.hi;
      }
    }
    e[bottom] = Q;
    // Bottom-up pass (LSB -> MSB)
    int top = 0;
    Q = e[bottom];
    for (int i = bottom + 1; i < len; ++i) {
      const dd s = dd::two_sum(e[i], Q);
      if (s.lo != 0.0) e[top++] = s.lo;
      Q = s.hi;
    }
    e[top++] = Q;
    return top;
  }

  // Keep at most `keep` most-significant limbs in ascending array e[0..len-1].
  static inline int trim_asc(double* e, int len, int keep) noexcept {
    len = compress_asc(e, len);
    if (len <= keep) return len;
    const int drop = len - keep;
    for (int i = 0; i < keep; ++i) e[i] = e[i + drop];
    return keep;
  }

  static inline FpExp from_asc(double* e, int len) noexcept {
    len = compress_asc(e, len);
    FpExp r;
    for (int k = 0; k < N; ++k) {
      const int idx = len - 1 - k;
      r.v[k] = (idx >= 0) ? e[idx] : 0.0;
    }
    return r;
  }

  inline FpExp& operator+=(const FpExp& b) noexcept;
  inline FpExp& operator-=(const FpExp& b) noexcept;
  inline FpExp& operator*=(const FpExp& b) noexcept;
  inline FpExp& operator/=(const FpExp& b) noexcept;
};

template <int N>
inline FpExp<N> operator+(const FpExp<N>& a, const FpExp<N>& b) noexcept {
  double e[2 * N + 2];
  int len = 0;
  for (int i = N - 1; i >= 0; --i) {
    if (a.v[i] != 0.0) e[len++] = a.v[i];
  }
  if (len == 0) e[len++] = 0.0;
  for (int i = N - 1; i >= 0; --i) {
    len = FpExp<N>::grow(e, len, b.v[i]);
  }
  return FpExp<N>::from_asc(e, len);
}

template <int N>
inline FpExp<N> operator+(const FpExp<N>& a, double b) noexcept {
  double e[N + 2];
  int len = 0;
  for (int i = N - 1; i >= 0; --i) {
    if (a.v[i] != 0.0) e[len++] = a.v[i];
  }
  if (len == 0) e[len++] = 0.0;
  len = FpExp<N>::grow(e, len, b);
  return FpExp<N>::from_asc(e, len);
}

template <int N>
inline FpExp<N> operator+(double a, const FpExp<N>& b) noexcept {
  return b + a;
}

template <int N>
inline FpExp<N> operator-(const FpExp<N>& a, const FpExp<N>& b) noexcept {
  return a + (-b);
}

template <int N>
inline FpExp<N> operator-(const FpExp<N>& a, double b) noexcept {
  return a + (-b);
}

template <int N>
inline FpExp<N> operator-(double a, const FpExp<N>& b) noexcept {
  return FpExp<N>(a) - b;
}

template <int N>
inline FpExp<N> operator*(const FpExp<N>& a, double b) noexcept {
  if (b == 0.0) return FpExp<N>(0.0);
  double e[2 * N + 2];
  int len = 0;
  for (int i = N - 1; i >= 0; --i) {
    if (a.v[i] == 0.0) continue;
    const dd p = dd::two_prod(a.v[i], b);
    len = FpExp<N>::grow(e, len, p.lo);
    len = FpExp<N>::grow(e, len, p.hi);
  }
  if (len == 0) return FpExp<N>(0.0);
  return FpExp<N>::from_asc(e, len);
}

template <int N>
inline FpExp<N> operator*(double a, const FpExp<N>& b) noexcept {
  return b * a;
}

template <int N>
inline FpExp<N> operator*(const FpExp<N>& a, const FpExp<N>& b) noexcept {
  constexpr int kCap = 2 * N + 4;
  constexpr int kKeep = N + 2;
  double e[kCap + 4];
  int len = 0;

  // Boundary products (i + j == N): single double multiply suffices for last-limb accuracy.
  for (int i = 1; i < N; ++i) {
    const int j = N - i;
    const double av = a.v[i], bv = b.v[j];
    if (av != 0.0 && bv != 0.0) {
      len = FpExp<N>::grow(e, len, av * bv);
      if (len >= kCap) len = FpExp<N>::trim_asc(e, len, kKeep);
    }
  }
  // Exact two_prod for all pairs with i + j < N (least-significant levels first).
  for (int lvl = N - 1; lvl >= 0; --lvl) {
    for (int i = 0; i <= lvl; ++i) {
      const int j = lvl - i;
      const double av = a.v[i], bv = b.v[j];
      if (av == 0.0 || bv == 0.0) continue;
      const dd p = dd::two_prod(av, bv);
      len = FpExp<N>::grow(e, len, p.lo);
      len = FpExp<N>::grow(e, len, p.hi);
      if (len >= kCap) len = FpExp<N>::trim_asc(e, len, kKeep);
    }
  }
  if (len == 0) return FpExp<N>(0.0);
  return FpExp<N>::from_asc(e, len);
}

template <int N>
inline FpExp<N> operator/(const FpExp<N>& a, const FpExp<N>& b) noexcept {
  FpExp<N> r = a;
  FpExp<N> q(0.0);
  const double bh = b.v[0];
  for (int k = 0; k <= N; ++k) {
    const double qk = r.v[0] / bh;
    q = q + qk;
    if (k < N) r = r - b * qk;
  }
  return q;
}

template <int N>
inline FpExp<N> operator/(const FpExp<N>& a, double b) noexcept {
  return a / FpExp<N>(b);
}

template <int N>
inline FpExp<N> operator/(double a, const FpExp<N>& b) noexcept {
  return FpExp<N>(a) / b;
}

template <int N>
inline FpExp<N>& FpExp<N>::operator+=(const FpExp<N>& b) noexcept {
  return *this = *this + b;
}
template <int N>
inline FpExp<N>& FpExp<N>::operator-=(const FpExp<N>& b) noexcept {
  return *this = *this - b;
}
template <int N>
inline FpExp<N>& FpExp<N>::operator*=(const FpExp<N>& b) noexcept {
  return *this = *this * b;
}
template <int N>
inline FpExp<N>& FpExp<N>::operator/=(const FpExp<N>& b) noexcept {
  return *this = *this / b;
}

template <int N>
inline bool operator==(const FpExp<N>& a, const FpExp<N>& b) noexcept {
  for (int i = 0; i < N; ++i)
    if (a.v[i] != b.v[i]) return false;
  return true;
}

template <int N>
inline bool operator<(const FpExp<N>& a, const FpExp<N>& b) noexcept {
  for (int i = 0; i < N; ++i) {
    if (a.v[i] != b.v[i]) return a.v[i] < b.v[i];
  }
  return false;
}

template <int N>
inline bool operator>(const FpExp<N>& a, const FpExp<N>& b) noexcept {
  return b < a;
}
template <int N>
inline bool operator<=(const FpExp<N>& a, const FpExp<N>& b) noexcept {
  return !(b < a);
}
template <int N>
inline bool operator>=(const FpExp<N>& a, const FpExp<N>& b) noexcept {
  return !(a < b);
}

using fp128 = FpExp<3>;  // 159-bit significand (> 128-bit), 24 bytes
using fp256 = FpExp<5>;  // 265-bit significand (> 256-bit), 40 bytes

// ---- Unified multi-precision math interface for dd, fp128, fp256 ----

template <class T>
struct MpTraits;

template <>
struct MpTraits<dd> {
  static constexpr int kLimbs = 2;
  static constexpr double kEps = 1e-35;
  static inline dd from_double(double x) noexcept { return dd(x); }
  static inline dd from_int64(std::int64_t x) noexcept { return dd::from_int64(x); }
  static inline double to_double(const dd& x) noexcept { return dd_to_double(x); }
  static inline double hi(const dd& x) noexcept { return x.hi; }
  static inline dd abs(const dd& x) noexcept { return dd_abs(x); }
  static inline dd sqrt(const dd& x) noexcept { return dd_sqrt(x); }
  static inline dd pi() noexcept { return dd::pi(); }
  static inline dd half_pi() noexcept { return dd::half_pi(); }
  static inline void sincos_pi(const dd& u, dd& s, dd& c) noexcept { dd_sincos_pi(u, s, c); }
  static inline dd sin_pi(const dd& u) noexcept { return dd_sin_pi(u); }
  static inline dd cos_pi(const dd& u) noexcept {
    dd s, c;
    dd_sincos_pi(u, s, c);
    return c;
  }
  static inline dd db_to_lin(double db) noexcept { return dd_db_to_lin(db); }
  static inline dd bessel_i0(const dd& x) noexcept {
    dd sum(1.0), term(1.0);
    const dd q = x * x * 0.25;
    for (int k = 1; k < 600; ++k) {
      const double dk = static_cast<double>(k);
      term = (term * q) / (dk * dk);
      sum += term;
      if (std::fabs(term.hi) < std::fabs(sum.hi) * 1e-34) break;
    }
    return sum;
  }
};

namespace detail {

template <int N>
inline FpExp<N> atan_recip(int m) noexcept {
  // arctan(1/m) = sum_{k=0}^inf (-1)^k / ((2k+1) * m^(2k+1))
  const double m2 = static_cast<double>(m) * static_cast<double>(m);
  FpExp<N> term = FpExp<N>(1.0) / static_cast<double>(m);
  FpExp<N> sum = term;
  const double tol = (N <= 3) ? 1e-52 : 1e-84;
  for (int k = 1; k < 250; ++k) {
    term = -(term / m2);
    const FpExp<N> add = term / static_cast<double>(2 * k + 1);
    sum += add;
    if (std::fabs(add.hi()) < tol) break;
  }
  return sum;
}

template <int N>
inline FpExp<N> atanh_recip(int m) noexcept {
  // atanh(1/m) = sum_{k=0}^inf 1 / ((2k+1) * m^(2k+1))
  const double m2 = static_cast<double>(m) * static_cast<double>(m);
  FpExp<N> term = FpExp<N>(1.0) / static_cast<double>(m);
  FpExp<N> sum = term;
  const double tol = (N <= 3) ? 1e-52 : 1e-84;
  for (int k = 1; k < 250; ++k) {
    term = term / m2;
    const FpExp<N> add = term / static_cast<double>(2 * k + 1);
    sum += add;
    if (std::fabs(add.hi()) < tol) break;
  }
  return sum;
}

template <int N>
struct MpConsts {
  FpExp<N> pi;
  FpExp<N> half_pi;
  FpExp<N> ln2;
  FpExp<N> ln10;

  MpConsts() {
    // Machin: pi/4 = 4*atan(1/5) - atan(1/239)
    const FpExp<N> pi4 = atan_recip<N>(5) * 4.0 - atan_recip<N>(239);
    pi = pi4 * 4.0;
    half_pi = pi4 * 2.0;
    // ln(2) = 2*atanh(1/3), ln(10) = 3*ln(2) + 2*atanh(1/9)
    ln2 = atanh_recip<N>(3) * 2.0;
    ln10 = ln2 * 3.0 + atanh_recip<N>(9) * 2.0;
  }
};

template <int N>
const MpConsts<N>& mp_consts() {
  static const MpConsts<N> c;
  return c;
}

}  // namespace detail

template <int N>
struct MpTraits<FpExp<N>> {
  using T = FpExp<N>;
  static constexpr int kLimbs = N;
  static constexpr double kEps = (N <= 3) ? 1e-52 : 1e-84;

  static inline T from_double(double x) noexcept { return T(x); }
  static inline T from_int64(std::int64_t x) noexcept { return T::from_int64(x); }
  static inline double to_double(const T& x) noexcept {
    double s = 0.0;
    for (int i = N - 1; i >= 0; --i) s += x.v[i];
    return s;
  }
  static inline double hi(const T& x) noexcept { return x.hi(); }
  static inline T abs(const T& x) noexcept { return x.hi() < 0.0 ? -x : x; }

  static inline T sqrt(const T& a) noexcept {
    if (a.hi() <= 0.0) return T(0.0);
    T y(std::sqrt(a.hi()));
    // 53 -> 106 -> 212 -> 424 bits
    const int iters = (N <= 4) ? 2 : 3;
    for (int i = 0; i < iters; ++i) y = (y + a / y) * 0.5;
    return y;
  }

  static inline const T& pi() noexcept { return detail::mp_consts<N>().pi; }
  static inline const T& half_pi() noexcept { return detail::mp_consts<N>().half_pi; }

  static inline void sincos_reduced(const T& t, T& s, T& c) noexcept {
    const T t2 = t * t;
    T cos_sum(1.0), sin_sum = t;
    T cos_term(1.0), sin_term = t;
    const int max_k = (N <= 3) ? 24 : 38;
    for (int k = 1; k <= max_k; ++k) {
      const double d1 = static_cast<double>(2 * k - 1);
      const double d2 = static_cast<double>(2 * k);
      const double d3 = static_cast<double>(2 * k + 1);
      cos_term = -(cos_term * t2) / (d1 * d2);
      cos_sum += cos_term;
      sin_term = -(sin_term * t2) / (d2 * d3);
      sin_sum += sin_term;
      if (std::fabs(cos_term.hi()) < kEps && std::fabs(sin_term.hi()) < kEps) break;
    }
    s = sin_sum;
    c = cos_sum;
  }

  static inline void sincos_pi(const T& u, T& s, T& c) noexcept {
    // Reduce 2*u = q + r with integer q and |r| <= 0.5, limb by limb for zero cancellation.
    T rem = u * 2.0;
    std::int64_t q = 0;
    for (int i = 0; i < N; ++i) {
      const double qi = std::nearbyint(rem.hi());
      if (qi == 0.0) break;
      rem = rem - qi;
      q = (q + static_cast<std::int64_t>(qi)) & 3;
    }
    const T t = rem * half_pi();
    T sr, cr;
    sincos_reduced(t, sr, cr);
    switch (q & 3) {
      case 0: s = sr;  c = cr;  break;
      case 1: s = cr;  c = -sr; break;
      case 2: s = -sr; c = -cr; break;
      default: s = -cr; c = sr; break;
    }
  }

  static inline T sin_pi(const T& u) noexcept {
    T s, c;
    sincos_pi(u, s, c);
    return s;
  }

  static inline T cos_pi(const T& u) noexcept {
    T s, c;
    sincos_pi(u, s, c);
    return c;
  }

  static inline T exp(const T& x) noexcept {
    const T& ln2 = detail::mp_consts<N>().ln2;
    const double kd = std::nearbyint((x / ln2).hi());
    const int k = static_cast<int>(kd);
    const T r = x - ln2 * kd;
    const T rs = r * 0.03125;  // r / 32
    T sum(1.0), term(1.0);
    const int max_n = (N <= 3) ? 26 : 42;
    for (int n = 1; n <= max_n; ++n) {
      term = (term * rs) / static_cast<double>(n);
      sum += term;
      if (std::fabs(term.hi()) < kEps) break;
    }
    for (int i = 0; i < 5; ++i) sum = sum * sum;
    for (int i = 0; i < N; ++i) sum.v[i] = std::ldexp(sum.v[i], k);
    return sum;
  }

  static inline T db_to_lin(double db) noexcept {
    return exp((T(db) / 20.0) * detail::mp_consts<N>().ln10);
  }

  static inline T bessel_i0(const T& x) noexcept {
    T sum(1.0), term(1.0);
    const T q = x * x * 0.25;
    for (int k = 1; k < 800; ++k) {
      const double dk = static_cast<double>(k);
      term = (term * q) / (dk * dk);
      sum += term;
      if (std::fabs(term.hi()) < std::fabs(sum.hi()) * kEps) break;
    }
    return sum;
  }
};

template <>
struct MpTraits<double> {
  static inline double from_double(double x) noexcept { return x; }
  static inline double from_int64(std::int64_t x) noexcept { return static_cast<double>(x); }
  static inline double to_double(double x) noexcept { return x; }
  static inline double abs(double x) noexcept { return std::fabs(x); }
  static inline double sqrt(double x) noexcept { return std::sqrt(x); }
  static inline double pi() noexcept { return 3.14159265358979323846264338327950288; }
  static inline void sincos_pi(double u, double& s, double& c) noexcept {
    const double rad = pi() * u;
    s = std::sin(rad);
    c = std::cos(rad);
  }
  static inline double db_to_lin(double db) noexcept { return std::pow(10.0, db / 20.0); }
};

// Generic complex scalar for double, dd, fp128, fp256.
template <class T>
struct MpComplex {
  T re;
  T im;

  constexpr MpComplex() = default;
  constexpr MpComplex(const T& r, const T& i) : re(r), im(i) {}
};

template <class T>
inline MpComplex<T> operator+(const MpComplex<T>& a, const MpComplex<T>& b) noexcept {
  return {a.re + b.re, a.im + b.im};
}
template <class T>
inline MpComplex<T> operator-(const MpComplex<T>& a, const MpComplex<T>& b) noexcept {
  return {a.re - b.re, a.im - b.im};
}
template <class T>
inline MpComplex<T> operator*(const MpComplex<T>& a, const MpComplex<T>& b) noexcept {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
template <class T>
inline MpComplex<T> operator*(const MpComplex<T>& a, const T& s) noexcept {
  return {a.re * s, a.im * s};
}
template <class T>
  requires(!std::is_same_v<T, double>)
inline MpComplex<T> operator*(const MpComplex<T>& a, double s) noexcept {
  return {a.re * s, a.im * s};
}
template <class T>
inline MpComplex<T> mp_conj(const MpComplex<T>& a) noexcept {
  return {a.re, -a.im};
}

}  // namespace up
