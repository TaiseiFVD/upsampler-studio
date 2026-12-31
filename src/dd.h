#pragma once
// 107-bit (53 + 53 = 106 explicit significand bits, ~31-32 decimal digits)
// Double-Double floating-point arithmetic using IEEE-754 binary64 pairs + FMA.
//
// Compile translation units using this header with -ffp-contract=off (or
// #pragma STDC FP_CONTRACT OFF) so the compiler never breaks TwoSum/QuickTwoSum,
// while explicit std::fma() still emits single-cycle hardware FMA instructions.

#include <cmath>
#include <cstdint>

namespace up {

struct dd {
  double hi = 0.0;
  double lo = 0.0;

  constexpr dd() = default;
  constexpr dd(double h) : hi(h), lo(0.0) {}
  constexpr dd(double h, double l) : hi(h), lo(l) {}

  static inline dd quick_two_sum(double a, double b) noexcept {
    const double s = a + b;
    const double e = b - (s - a);
    return {s, e};
  }

  static inline dd two_sum(double a, double b) noexcept {
    const double s = a + b;
    const double v = s - a;
    const double e = (a - (s - v)) + (b - v);
    return {s, e};
  }

  static inline dd two_prod(double a, double b) noexcept {
    const double p = a * b;
    const double e = std::fma(a, b, -p);
    return {p, e};
  }

  static inline dd from_int64(std::int64_t v) noexcept {
    const double h = static_cast<double>(v);
    const std::int64_t rem = v - static_cast<std::int64_t>(h);
    return {h, static_cast<double>(rem)};
  }

  static constexpr dd pi() noexcept {
    return {3.141592653589793115997963468544185161590576171875,
            1.22464679914735320717376402945839660462569212467758e-16};
  }

  static constexpr dd two_pi() noexcept {
    return {6.28318530717958623199592693708837032318115234375,
            2.44929359829470641434752805891679320925138424935516e-16};
  }

  static constexpr dd half_pi() noexcept {
    return {1.5707963267948965579989817342720925807952880859375,
            6.1232339957367660358688201472919830231284606233879e-17};
  }

  static constexpr dd ln2() noexcept {
    return {0.69314718055994528622676398299518041312694549560547,
            2.3190468138462995584177713065625620776294132056001e-17};
  }

  static constexpr dd ln10() noexcept {
    return {2.30258509299404590109361379290930926799774169921875,
            -2.1707562233822493507807944089355913065770419081421e-16};
  }

  constexpr dd operator-() const noexcept { return {-hi, -lo}; }

  inline dd& operator+=(const dd& b) noexcept;
  inline dd& operator-=(const dd& b) noexcept;
  inline dd& operator*=(const dd& b) noexcept;
  inline dd& operator/=(const dd& b) noexcept;
};

// IEEE-accurate Double-Double addition (full 106-bit accuracy even with cancellation).
inline dd operator+(const dd& a, const dd& b) noexcept {
  dd s = dd::two_sum(a.hi, b.hi);
  const dd t = dd::two_sum(a.lo, b.lo);
  s.lo += t.hi;
  s = dd::quick_two_sum(s.hi, s.lo);
  s.lo += t.lo;
  return dd::quick_two_sum(s.hi, s.lo);
}

inline dd operator+(const dd& a, double b) noexcept {
  const dd s = dd::two_sum(a.hi, b);
  return dd::quick_two_sum(s.hi, s.lo + a.lo);
}

inline dd operator+(double a, const dd& b) noexcept { return b + a; }

inline dd operator-(const dd& a, const dd& b) noexcept { return a + (-b); }
inline dd operator-(const dd& a, double b) noexcept { return a + (-b); }
inline dd operator-(double a, const dd& b) noexcept { return dd(a) - b; }

inline dd operator*(const dd& a, const dd& b) noexcept {
  dd p = dd::two_prod(a.hi, b.hi);
  p.lo += std::fma(a.hi, b.lo, a.lo * b.hi);
  return dd::quick_two_sum(p.hi, p.lo);
}

inline dd operator*(const dd& a, double b) noexcept {
  const dd p = dd::two_prod(a.hi, b);
  return dd::quick_two_sum(p.hi, std::fma(a.lo, b, p.lo));
}

inline dd operator*(double a, const dd& b) noexcept { return b * a; }

inline dd operator/(const dd& a, const dd& b) noexcept {
  const double q1 = a.hi / b.hi;
  dd r = a - b * q1;
  const double q2 = r.hi / b.hi;
  r = r - b * q2;
  const double q3 = r.hi / b.hi;
  const dd q = dd::quick_two_sum(q1, q2);
  return q + q3;
}

inline dd operator/(const dd& a, double b) noexcept {
  const double q1 = a.hi / b;
  const dd p1 = dd::two_prod(q1, b);
  const dd r = a - p1;
  const double q2 = r.hi / b;
  const dd p2 = dd::two_prod(q2, b);
  const dd r2 = r - p2;
  const double q3 = r2.hi / b;
  const dd q = dd::quick_two_sum(q1, q2);
  return q + q3;
}

inline dd operator/(double a, const dd& b) noexcept { return dd(a) / b; }

inline dd& dd::operator+=(const dd& b) noexcept { return *this = *this + b; }
inline dd& dd::operator-=(const dd& b) noexcept { return *this = *this - b; }
inline dd& dd::operator*=(const dd& b) noexcept { return *this = *this * b; }
inline dd& dd::operator/=(const dd& b) noexcept { return *this = *this / b; }

inline bool operator==(const dd& a, const dd& b) noexcept { return a.hi == b.hi && a.lo == b.lo; }
inline bool operator<(const dd& a, const dd& b) noexcept {
  return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}
inline bool operator>(const dd& a, const dd& b) noexcept { return b < a; }
inline bool operator<=(const dd& a, const dd& b) noexcept { return !(b < a); }
inline bool operator>=(const dd& a, const dd& b) noexcept { return !(a < b); }

inline dd dd_abs(const dd& a) noexcept { return a.hi < 0.0 ? -a : a; }

inline dd dd_sqrt(const dd& a) noexcept {
  if (a.hi <= 0.0) return dd(0.0);
  const dd y(std::sqrt(a.hi));
  return (y + a / y) * 0.5;
}

// Compute sin(t) and cos(t) for |t| <= pi/4 to full 106-bit accuracy via Taylor series.
inline void dd_sincos_reduced(const dd& t, dd& s, dd& c) noexcept {
  const dd t2 = t * t;
  // cos(t) = 1 - t^2/2! + t^4/4! - ...
  // sin(t) = t - t^3/3! + t^5/5! - ...
  dd cos_sum(1.0), sin_sum = t;
  dd cos_term(1.0), sin_term = t;
  for (int k = 1; k <= 16; ++k) {
    const double d1 = static_cast<double>(2 * k - 1);
    const double d2 = static_cast<double>(2 * k);
    const double d3 = static_cast<double>(2 * k + 1);
    cos_term = -(cos_term * t2) / (d1 * d2);
    cos_sum += cos_term;
    sin_term = -(sin_term * t2) / (d2 * d3);
    sin_sum += sin_term;
    if (std::fabs(cos_term.hi) < 1e-35 && std::fabs(sin_term.hi) < 1e-35) break;
  }
  s = sin_sum;
  c = cos_sum;
}

// Exact 106-bit sin(pi * u) and cos(pi * u) without phase cancellation for large u.
inline void dd_sincos_pi(const dd& u, dd& s, dd& c) noexcept {
  // Reduce 2*u = q + r with integer q and |r| <= 0.5.
  const dd two_u = u * 2.0;
  const double q_hi = std::nearbyint(two_u.hi);
  const dd rem1 = two_u - q_hi;
  const double q_lo = std::nearbyint(rem1.hi);
  const dd r = rem1 - q_lo;  // |r| <= 0.5
  const std::int64_t q = (static_cast<std::int64_t>(q_hi) + static_cast<std::int64_t>(q_lo)) & 3;

  const dd t = r * dd::half_pi();  // |t| <= pi/4
  dd sr, cr;
  dd_sincos_reduced(t, sr, cr);
  switch (q) {
    case 0: s = sr;  c = cr;  break;
    case 1: s = cr;  c = -sr; break;
    case 2: s = -sr; c = -cr; break;
    default: s = -cr; c = sr; break;
  }
}

inline dd dd_sin_pi(const dd& u) noexcept {
  dd s, c;
  dd_sincos_pi(u, s, c);
  return s;
}

inline dd dd_exp(const dd& x) noexcept {
  const double k_d = std::nearbyint((x / dd::ln2()).hi);
  const int k = static_cast<int>(k_d);
  const dd r = x - dd::ln2() * k_d;  // |r| <= ln(2)/2
  // Scale down by 2^4 = 16 so Taylor converges in ~14 terms
  const dd r_s = r * 0.0625;
  dd sum(1.0), term(1.0);
  for (int n = 1; n <= 18; ++n) {
    term = (term * r_s) / static_cast<double>(n);
    sum += term;
    if (std::fabs(term.hi) < 1e-35) break;
  }
  // Square 4 times: exp(r) = exp(r/16)^16
  for (int i = 0; i < 4; ++i) sum = sum * sum;
  return {std::ldexp(sum.hi, k), std::ldexp(sum.lo, k)};
}

inline dd dd_db_to_lin(double db) noexcept {
  return dd_exp((dd(db) / 20.0) * dd::ln10());
}

inline double dd_to_double(const dd& a) noexcept { return a.hi + a.lo; }

// Complex Double-Double (32 bytes).
struct ddc {
  dd re;
  dd im;

  constexpr ddc() = default;
  constexpr ddc(const dd& r, const dd& i) : re(r), im(i) {}
  constexpr ddc(double r, double i) : re(r), im(i) {}
};

inline ddc operator+(const ddc& a, const ddc& b) noexcept { return {a.re + b.re, a.im + b.im}; }
inline ddc operator-(const ddc& a, const ddc& b) noexcept { return {a.re - b.re, a.im - b.im}; }
inline ddc operator*(const ddc& a, const ddc& b) noexcept {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
inline ddc operator*(const ddc& a, const dd& s) noexcept { return {a.re * s, a.im * s}; }
inline ddc operator*(const ddc& a, double s) noexcept { return {a.re * s, a.im * s}; }
inline ddc ddc_conj(const ddc& a) noexcept { return {a.re, -a.im}; }

}  // namespace up
