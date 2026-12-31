#include "kernel.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "util.h"

namespace up {

double kaiser_beta(double a) {
  if (a > 50.0) return 0.1102 * (a - 8.7);
  if (a >= 21.0) return 0.5842 * std::pow(a - 21.0, 0.4) + 0.07886 * (a - 21.0);
  return 0.0;
}

double bessel_i0(double x) {
  double sum = 1.0, term = 1.0;
  const double q = x * x * 0.25;
  for (int k = 1; k < 500; ++k) {
    term *= q / (static_cast<double>(k) * k);
    sum += term;
    if (term < sum * 1e-18) break;
  }
  return sum;
}

dd bessel_i0_dd(const dd& x) {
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

std::int64_t kaiser_taps(double a, double transition_norm) {
  std::int64_t n = static_cast<std::int64_t>(std::ceil((a - 7.95) / (14.36 * transition_norm))) + 1;
  if (n % 2 == 0) ++n;
  return n;
}

namespace {

inline std::int64_t slepian_offdiag(std::int64_t M, std::int64_t k) noexcept {
  // Off-diagonal e_{M+k} = ((M + k + 1) * (M - k)) / 2 for k = 0 .. M-1.
  // Since (M + k + 1) + (M - k) = 2*M + 1 is odd, the numerator is always even.
  return ((M + k + 1) * (M - k)) / 2;
}

double resolve_dpss_w(const KernelSpec& s) noexcept {
  if (s.dpss_bandwidth > 0.0 && s.dpss_bandwidth < 0.5) return s.dpss_bandwidth;
  if (s.half <= 0) return 0.25;
  const double pi = std::acos(-1.0);
  // Fallback from Kaiser beta: c = pi * N * W ~ sqrt(beta^2 + pi^2) => W ~ sqrt((beta/pi)^2 + 1) / (2*half)
  const double bp = s.beta / pi;
  const double w = std::sqrt(bp * bp + 1.0) / static_cast<double>(2 * s.half);
  return std::min(0.499999, std::max(1e-9, w));
}

}  // namespace

void compute_dpss_half(std::int64_t half, double W, double* u_out) {
  if (half <= 0) {
    u_out[0] = 1.0;
    return;
  }
  const double w_clamped = std::min(0.5 - 1e-9, std::max(1e-9, W));
  const double pi = std::acos(-1.0);
  const double gamma = std::cos(2.0 * pi * w_clamped);
  const std::int64_t M = half;
  const std::size_t n = static_cast<std::size_t>(M + 1);

  std::vector<double> beta2(static_cast<std::size_t>(M));
  const double m0 = static_cast<double>(M) * static_cast<double>(M + 1);
  beta2[0] = 0.5 * m0 * m0;
  for (std::int64_t k = 1; k < M; ++k) {
    const double ek = static_cast<double>(slepian_offdiag(M, k));
    beta2[static_cast<std::size_t>(k)] = ek * ek;
  }

  // Sturm sequence on (mu*I - S): counts even-symmetric eigenvalues strictly greater than mu.
  auto count_gt = [&](double mu) -> int {
    int cnt = 0;
    double q = mu;  // alpha_0 == 0
    if (q < 0.0) ++cnt;
    if (q == 0.0) q = -1e-300;
    for (std::int64_t k = 1; k <= M; ++k) {
      const double ak = static_cast<double>(k * k) * gamma;
      q = (mu - ak) - beta2[static_cast<std::size_t>(k - 1)] / q;
      if (q < 0.0) ++cnt;
      if (q == 0.0) q = -1e-300;
    }
    return cnt;
  };

  const double gersh = static_cast<double>(M) * static_cast<double>(M) + m0 + 2.0;
  double lo = -gersh, hi = gersh;
  for (int it = 0; it < 64; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (count_gt(mid) >= 1) lo = mid;
    else hi = mid;
  }

  // Solve SPD tridiagonal system (mu*I - T_even) * y = u with mu slightly above theta_0 = hi.
  double shift = 1e-11 * (1.0 + std::fabs(hi));
  while (count_gt(hi + shift) > 0) shift *= 2.0;
  const double mu = hi + shift;

  std::vector<double> u(n, 1.0), cp(static_cast<std::size_t>(M)), rp(n);
  for (int iter = 0; iter < 3; ++iter) {
    // Row 0: mu * y_0 - M*(M+1) * y_1 = u_0
    double piv = mu;
    cp[0] = -m0 / piv;
    rp[0] = u[0] / piv;
    for (std::int64_t k = 1; k <= M; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      const double a = -static_cast<double>(slepian_offdiag(M, k - 1));
      const double d = mu - static_cast<double>(k * k) * gamma;
      piv = d - a * cp[uk - 1];
      if (k < M) {
        const double c = -static_cast<double>(slepian_offdiag(M, k));
        cp[uk] = c / piv;
      }
      rp[uk] = (u[uk] - a * rp[uk - 1]) / piv;
    }
    u[n - 1] = rp[n - 1];
    for (std::int64_t k = M - 1; k >= 0; --k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      u[uk] = rp[uk] - cp[uk] * u[uk + 1];
    }
    const double inv0 = 1.0 / u[0];
    for (std::size_t k = 0; k < n; ++k) u[k] = std::fabs(u[k] * inv0);
    u[0] = 1.0;
  }

  std::copy(u.begin(), u.end(), u_out);
}

template <class T>
void compute_dpss_half_t(std::int64_t half, double W, T* u_out) {
  using MT = MpTraits<T>;
  if (half <= 0) {
    u_out[0] = MT::from_double(1.0);
    return;
  }
  const double w_clamped = std::min(0.5 - 1e-9, std::max(1e-9, W));
  const std::int64_t M = half;
  const std::size_t n = static_cast<std::size_t>(M + 1);

  // Seed with 53-bit double solution.
  std::vector<double> ud(n);
  compute_dpss_half(half, w_clamped, ud.data());

  std::vector<T> u(n);
  for (std::size_t k = 0; k < n; ++k) u[k] = MT::from_double(ud[k]);

  const T gamma = MT::cos_pi(MT::from_double(w_clamped) * 2.0);
  const T m0 = MT::from_int64(M) * MT::from_int64(M + 1);

  auto rayleigh = [&]() -> T {
    // Inner product on full symmetric vector: <u, v>_even = u_0*v_0 + 2 * sum_{k>=1} u_k*v_k
    const T tu0 = m0 * u[1];
    T num = u[0] * tu0;
    T den = u[0] * u[0];
    for (std::int64_t k = 1; k <= M; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      const T e_left = MT::from_int64(slepian_offdiag(M, k - 1));
      const T diag = MT::from_int64(k * k) * gamma;
      T tuk = e_left * u[uk - 1] + diag * u[uk];
      if (k < M) {
        const T e_right = MT::from_int64(slepian_offdiag(M, k));
        tuk += e_right * u[uk + 1];
      }
      num += (u[uk] * tuk) * 2.0;
      den += (u[uk] * u[uk]) * 2.0;
    }
    return num / den;
  };

  std::vector<T> cp(static_cast<std::size_t>(M)), rp(n), y(n);
  auto try_solve_spd = [&](const T& mu) -> bool {
    if (MT::hi(mu) <= 0.0) return false;
    T piv = mu;
    cp[0] = (-m0) / piv;
    rp[0] = u[0] / piv;
    for (std::int64_t k = 1; k <= M; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      const T a = -MT::from_int64(slepian_offdiag(M, k - 1));
      const T d = mu - MT::from_int64(k * k) * gamma;
      piv = d - a * cp[uk - 1];
      if (MT::hi(piv) <= 0.0) return false;
      if (k < M) {
        const T c = -MT::from_int64(slepian_offdiag(M, k));
        cp[uk] = c / piv;
      }
      rp[uk] = (u[uk] - a * rp[uk - 1]) / piv;
    }
    y[n - 1] = rp[n - 1];
    for (std::int64_t k = M - 1; k >= 0; --k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      y[uk] = rp[uk] - cp[uk] * y[uk + 1];
    }
    const T inv0 = MT::from_double(1.0) / y[0];
    for (std::size_t k = 0; k < n; ++k) u[k] = MT::abs(y[k] * inv0);
    u[0] = MT::from_double(1.0);
    return true;
  };

  const double target_shifts[] = {1e-26, 1e-48, 1e-76};
  const double min_shift = std::max(1e-78, MT::kEps * 64.0);
  for (double raw_shift : target_shifts) {
    const double s_rel = std::max(raw_shift, min_shift);
    const T theta = rayleigh();
    const double scale = 1.0 + std::fabs(MT::hi(theta));
    double delta = s_rel * scale;
    for (int attempt = 0; attempt < 16; ++attempt) {
      if (try_solve_spd(theta + MT::from_double(delta))) break;
      delta *= 4.0;
    }
    if (raw_shift <= min_shift) break;
  }

  std::copy(u.begin(), u.end(), u_out);
}

void fill_kernel(const KernelSpec& s, double* dst, int threads) {
  const std::int64_t half = s.half;
  const std::size_t M = static_cast<std::size_t>(2 * half + 1);
  const double two_fc = 2.0 * s.fc;
  const double pi = std::acos(-1.0);

  std::vector<double> dpss_u;
  double i0b = 1.0;
  if (s.window == WindowType::Dpss && half > 0) {
    dpss_u.resize(static_cast<std::size_t>(half + 1));
    compute_dpss_half(half, resolve_dpss_w(s), dpss_u.data());
  } else {
    i0b = bessel_i0(s.beta);
  }

  // dst[j], j in [0, half]  (d = half - j >= 0); mirrored afterwards.
  parallel_for(static_cast<std::size_t>(half) + 1, threads, [&](std::size_t b, std::size_t e) {
    for (std::size_t j = b; j < e; ++j) {
      const std::int64_t di = half - static_cast<std::int64_t>(j);
      const double d = static_cast<double>(di);
      double sinc;
      if (di == 0) {
        sinc = two_fc;
      } else {
        sinc = std::sin(pi * two_fc * d) / (pi * d);
      }
      double w = 1.0;
      if (half > 0) {
        if (!dpss_u.empty()) {
          w = dpss_u[static_cast<std::size_t>(di)];
        } else {
          const double r = d / static_cast<double>(half);
          w = bessel_i0(s.beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / i0b;
        }
      }
      dst[j] = sinc * w;
    }
  });

  // Deterministic block-parallel sum for fast ultra-long tap normalization.
  const std::size_t n_half = static_cast<std::size_t>(half);
  long double sum = dst[half];
  if (n_half > 0) {
    constexpr std::size_t kBlock = 1u << 16;
    const std::size_t n_blk = (n_half + kBlock - 1) / kBlock;
    std::vector<long double> partials(n_blk, 0.0L);
    parallel_for(n_blk, threads, [&](std::size_t b, std::size_t e) {
      for (std::size_t bi = b; bi < e; ++bi) {
        const std::size_t j0 = bi * kBlock;
        const std::size_t j1 = std::min(n_half, j0 + kBlock);
        long double loc = 0.0L;
        for (std::size_t j = j0; j < j1; ++j) loc += 2.0L * dst[j];
        partials[bi] = loc;
      }
    }, 1);
    for (long double p : partials) sum += p;
  }

  const double target_gain = s.use_gain_db ? db_to_lin(s.gain_db) : s.gain;
  const double scale = static_cast<double>(static_cast<long double>(target_gain) / sum);
  parallel_for(static_cast<std::size_t>(half) + 1, threads, [&](std::size_t b, std::size_t e) {
    for (std::size_t j = b; j < e; ++j) {
      const double v = dst[j] * scale;
      dst[j] = v;
      dst[M - 1 - j] = v;
    }
  });
}

template <class T>
void fill_kernel_t(const KernelSpec& s, T* dst, int threads) {
  using MT = MpTraits<T>;
  const std::int64_t half = s.half;
  const std::size_t M = static_cast<std::size_t>(2 * half + 1);
  const T beta = MT::from_double(s.beta);
  const T two_fc = MT::from_double(s.fc) * 2.0;
  const T pi = MT::pi();
  const T inv_half = half > 0 ? (MT::from_double(1.0) / MT::from_int64(half)) : MT::from_double(0.0);

  std::vector<T> dpss_u;
  T i0b = MT::from_double(1.0);
  if (s.window == WindowType::Dpss && half > 0) {
    dpss_u.resize(static_cast<std::size_t>(half + 1));
    compute_dpss_half_t<T>(half, resolve_dpss_w(s), dpss_u.data());
  } else {
    i0b = MT::bessel_i0(beta);
  }

  parallel_for(static_cast<std::size_t>(half) + 1, threads, [&](std::size_t b, std::size_t e) {
    for (std::size_t j = b; j < e; ++j) {
      const std::int64_t di = half - static_cast<std::int64_t>(j);
      T sinc;
      if (di == 0) {
        sinc = two_fc;
      } else {
        const T d = MT::from_int64(di);
        sinc = MT::sin_pi(two_fc * d) / (pi * d);
      }
      T w = MT::from_double(1.0);
      if (half > 0) {
        if (!dpss_u.empty()) {
          w = dpss_u[static_cast<std::size_t>(di)];
        } else {
          const T r = MT::from_int64(di) * inv_half;
          const T one_m_r2 = MT::from_double(1.0) - r * r;
          const T root = MT::hi(one_m_r2) > 0.0 ? MT::sqrt(one_m_r2) : MT::from_double(0.0);
          w = MT::bessel_i0(beta * root) / i0b;
        }
      }
      dst[j] = sinc * w;
    }
  });

  const std::size_t n_half = static_cast<std::size_t>(half);
  T sum = dst[half];
  if (n_half > 0) {
    constexpr std::size_t kBlock = 1u << 15;
    const std::size_t n_blk = (n_half + kBlock - 1) / kBlock;
    std::vector<T> partials(n_blk, MT::from_double(0.0));
    parallel_for(n_blk, threads, [&](std::size_t b, std::size_t e) {
      for (std::size_t bi = b; bi < e; ++bi) {
        const std::size_t j0 = bi * kBlock;
        const std::size_t j1 = std::min(n_half, j0 + kBlock);
        T loc = MT::from_double(0.0);
        for (std::size_t j = j0; j < j1; ++j) loc += dst[j] * 2.0;
        partials[bi] = loc;
      }
    }, 1);
    for (const T& p : partials) sum += p;
  }

  const T target_gain = s.use_gain_db ? MT::db_to_lin(s.gain_db) : MT::from_double(s.gain);
  const T scale = target_gain / sum;

  parallel_for(static_cast<std::size_t>(half) + 1, threads, [&](std::size_t b, std::size_t e) {
    for (std::size_t j = b; j < e; ++j) {
      const T v = dst[j] * scale;
      dst[j] = v;
      dst[M - 1 - j] = v;
    }
  });
}

void fill_kernel_dd(const KernelSpec& s, dd* dst, int threads) { fill_kernel_t<dd>(s, dst, threads); }

template void compute_dpss_half_t<dd>(std::int64_t, double, dd*);
template void compute_dpss_half_t<fp128>(std::int64_t, double, fp128*);
template void compute_dpss_half_t<fp256>(std::int64_t, double, fp256*);

template void fill_kernel_t<dd>(const KernelSpec&, dd*, int);
template void fill_kernel_t<fp128>(const KernelSpec&, fp128*, int);
template void fill_kernel_t<fp256>(const KernelSpec&, fp256*, int);

}  // namespace up
