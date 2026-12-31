#include "adaptive_filter.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "dd_fft.h"
#include "util.h"

namespace up {

namespace {
constexpr double kPi = 3.14159265358979323846;

int make_odd_at_least(int n, int min_odd) {
  if (n < min_odd) n = min_odd;
  if ((n & 1) == 0) ++n;
  return n;
}

inline dd cos_dd_pi(const dd& u) {
  dd s, c;
  dd_sincos_pi(u, s, c);
  return c;
}
}  // namespace

AdaptiveFilterSpec design_adaptive_filters(const Config& cfg, int in_rate, int L) {
  if (in_rate <= 0 || L < 2) {
    throw std::runtime_error("design_adaptive_filters: invalid in_rate or upsampling ratio L");
  }
  AdaptiveFilterSpec s;
  s.in_rate = in_rate;
  s.L = L;
  s.out_rate = in_rate * L;
  s.a_eff_db = std::max(cfg.stopband_db, 150.0);
  s.trans_rolloff = cfg.adaptive.trans_rolloff;
  s.nyquist_p0_opt = (s.trans_rolloff == "nyquist_20k");

  const double fs_in = static_cast<double>(in_rate);
  const double fs_out = static_cast<double>(s.out_rate);
  const double nyq = 0.5 * fs_in;

  // Passband upper limit with 20 kHz lower-bound guarantee (trans_passband_hz == 0 disables floor)
  const double ratio_fp = 0.340 * fs_in;
  double fp_trans = (cfg.adaptive.trans_passband_hz > 0.0)
                        ? std::max(ratio_fp, cfg.adaptive.trans_passband_hz)
                        : ratio_fp;
  if (fp_trans >= 0.495 * fs_in) {
    throw std::runtime_error("dsp.adaptive.trans_passband_hz is too close to or exceeds input Nyquist");
  }
  s.trans_passband_hz = fp_trans;

  // Transition width and cutoff for H_trans
  double df_trans = 0.0;
  double fc_trans_hz = 0.0;
  if (s.nyquist_p0_opt) {
    // nyquist_20k: symmetric rolloff around 0.5 * fs_in; stopband starts at fs_in - fp_trans
    df_trans = fs_in - 2.0 * fp_trans;
    fc_trans_hz = nyq;
  } else {
    // strict: full stopband for f >= 0.5 * fs_in; transition band [fp_trans, 0.5 * fs_in]
    df_trans = nyq - fp_trans;
    fc_trans_hz = 0.5 * (fp_trans + nyq);
  }
  if (df_trans <= 0.0) {
    throw std::runtime_error("design_adaptive_filters: invalid H_trans transition width");
  }

  const int auto_trans_taps = static_cast<int>(kaiser_taps(s.a_eff_db, df_trans / fs_in));
  s.trans_poly_taps = (cfg.adaptive.trans_poly_taps > 0)
                          ? make_odd_at_least(cfg.adaptive.trans_poly_taps, 9)
                          : make_odd_at_least(auto_trans_taps, 9);
  s.R_trans = (s.trans_poly_taps - 1) / 2;

  // H_stat: default 1025 input-rate taps, lower-bounded by 2 * N_poly_trans + 1
  const int min_stat_taps = 2 * s.trans_poly_taps + 1;
  s.stat_poly_taps = make_odd_at_least(cfg.adaptive.stat_poly_taps, min_stat_taps);
  s.R_stat = (s.stat_poly_taps - 1) / 2;

  const std::int64_t M_trans = s.R_trans * L;
  const std::int64_t M_stat = s.R_stat * L;

  // H_trans kernel: Phase 2c DPSS optimal window (strictly preserves Nyquist-L p=0 zero-tap
  // condition and improves stopband peak attenuation by +1.7..+7.7 dB at identical tap length).
  s.trans_kernel.half = M_trans;
  s.trans_kernel.fc = fc_trans_hz / fs_out;
  s.trans_kernel.beta = kaiser_beta(s.a_eff_db);
  s.trans_kernel.gain = static_cast<double>(L);
  if (s.trans_kernel.half <= kDpssAutoMaxHalf) {
    s.trans_kernel.window = WindowType::Dpss;
    s.trans_kernel.dpss_bandwidth = 0.5 * df_trans / fs_out;
  } else {
    s.trans_kernel.window = WindowType::Kaiser;
  }

  // H_stat kernel (DPSS auto-applied when half <= kDpssAutoMaxHalf = 2048)
  const double df_stat = (s.a_eff_db - 7.95) / (14.36 * static_cast<double>(2 * M_stat)) * fs_out;
  if (df_stat >= 0.5 * nyq) {
    throw std::runtime_error("design_adaptive_filters: H_stat tap length too short for stopband_db");
  }
  s.stat_kernel.half = M_stat;
  s.stat_kernel.fc = (nyq - 0.5 * df_stat) / fs_out;
  s.stat_kernel.beta = kaiser_beta(s.a_eff_db);
  s.stat_kernel.gain = static_cast<double>(L);
  if (s.stat_kernel.half <= kDpssAutoMaxHalf) {
    s.stat_kernel.window = WindowType::Dpss;
    s.stat_kernel.dpss_bandwidth = 0.5 * df_stat / fs_out;
  } else {
    s.stat_kernel.window = WindowType::Kaiser;
  }

  s.override_note =
      "adaptive mode uses stat_poly_taps=" + std::to_string(s.stat_poly_taps) +
      " and trans_poly_taps=" + std::to_string(s.trans_poly_taps) +
      " (" + s.trans_rolloff + ", A_eff=" + std::to_string(static_cast<int>(std::llround(s.a_eff_db))) +
      " dB) instead of dsp.tap_length=" + std::to_string(cfg.tap_length);
  return s;
}

template <class T>
PolyphaseTransFilter<T>::PolyphaseTransFilter(const AdaptiveFilterSpec& spec, bool enable_p0_opt)
    : L_(spec.L), R_(spec.R_trans), p0_opt_(spec.nyquist_p0_opt && enable_p0_opt) {
  using MT = MpTraits<T>;
  const std::size_t M = static_cast<std::size_t>(spec.trans_kernel.half);
  const std::size_t full_len = 2 * M + 1;
  std::vector<T> full(full_len);
  if constexpr (std::is_same_v<T, double>) {
    fill_kernel(spec.trans_kernel, full.data(), 1);
  } else {
    fill_kernel_t<T>(spec.trans_kernel, full.data(), 1);
  }

  h0_ = full[M];
  // For exact Nyquist-L (nyquist_20k), enforce exact mathematical zero at non-zero multiples of L
  // so p=0 single-multiply is bit-identical to full-tap evaluation even at 256-bit precision.
  if (spec.nyquist_p0_opt) {
    h0_ = MT::from_double(1.0);
    full[M] = h0_;
    for (std::int64_t d = -R_; d <= R_; ++d) {
      if (d != 0) full[static_cast<std::size_t>(d * L_ + static_cast<std::int64_t>(M))] = MT::from_double(0.0);
    }
  }

  branch_.resize(static_cast<std::size_t>(L_));
  for (int p = 0; p < L_; ++p) {
    const std::int64_t d_max = (p == 0) ? R_ : (R_ - 1);
    auto& br = branch_[static_cast<std::size_t>(p)];
    br.resize(static_cast<std::size_t>(d_max + R_ + 1));
    for (std::int64_t d = -R_; d <= d_max; ++d) {
      const std::int64_t k = d * L_ + p;
      br[static_cast<std::size_t>(d + R_)] = full[static_cast<std::size_t>(k + static_cast<std::int64_t>(M))];
    }
  }
}

template <class T>
void PolyphaseTransFilter<T>::eval_chunk(const double* ext, std::size_t in_center_start, T* out,
                                         std::size_t n_out, const double* alpha_mask, int threads) const {
  using MT = MpTraits<T>;
  const std::size_t L = static_cast<std::size_t>(L_);
  const std::int64_t R = R_;
  const int nt = resolve_threads(threads);

  auto eval_one = [&](std::size_t out_i) {
    const std::size_t i = out_i / L;
    const std::size_t p = out_i % L;
    const std::int64_t center = static_cast<std::int64_t>(in_center_start + i);
    if (p == 0 && p0_opt_) {
      out[out_i] = MT::from_double(ext[static_cast<std::size_t>(center)]);
      return;
    }
    const auto& br = branch_[p];
    const std::size_t len = br.size();
    T acc = MT::from_double(0.0);
    // d = idx - R  =>  input index = center - d = center + R - idx
    const double* x_base = ext + static_cast<std::size_t>(center + R);
    for (std::size_t idx = 0; idx < len; ++idx) {
      acc = acc + br[idx] * MT::from_double(x_base[-static_cast<std::ptrdiff_t>(idx)]);
    }
    out[out_i] = acc;
  };

  if (alpha_mask != nullptr) {
    // Collect active sample indices (alpha > 0.0) so work is perfectly load-balanced across threads
    // even when transients are localized within a small fraction of a 5-second chunk.
    std::vector<std::size_t> active;
    active.reserve(std::min<std::size_t>(n_out, 65536));
    for (std::size_t k = 0; k < n_out; ++k) {
      if (alpha_mask[k] > 0.0) active.push_back(k);
    }
    if (active.empty()) return;
    parallel_for(
        active.size(), nt,
        [&](std::size_t b, std::size_t e) {
          for (std::size_t idx = b; idx < e; ++idx) eval_one(active[idx]);
        },
        /*min_chunk=*/256);
    return;
  }

  parallel_for(
      n_out, nt,
      [&](std::size_t b, std::size_t e) {
        for (std::size_t out_i = b; out_i < e; ++out_i) eval_one(out_i);
      },
      /*min_chunk=*/1024);
}

template class PolyphaseTransFilter<double>;
template class PolyphaseTransFilter<dd>;
template class PolyphaseTransFilter<fp128>;
template class PolyphaseTransFilter<fp256>;

std::vector<dd> design_remez_lowpass_dd(std::int64_t half, double fp_norm, double fs_norm, double gain,
                                        bool enforce_nyquist_l, int L) {
  if (half <= 0 || fp_norm <= 0.0 || fs_norm >= 0.5 || fp_norm >= fs_norm) {
    throw std::runtime_error("design_remez_lowpass_dd: invalid band edges or half-length");
  }
  const std::size_t M = static_cast<std::size_t>(half);
  const std::size_t r = M + 1;          // number of cosine basis terms
  const std::size_t n_ext = r + 1;      // number of extremal frequencies

  // Build dense frequency grid on [0, fp] U [fs, 0.5]
  const std::size_t grid_per_band_min = std::max<std::size_t>(512, 8 * r);
  const double bw_p = fp_norm;
  const double bw_s = 0.5 - fs_norm;
  const double bw_tot = bw_p + bw_s;
  const std::size_t np = std::max<std::size_t>(16, static_cast<std::size_t>(std::llround(grid_per_band_min * 2.0 * (bw_p / bw_tot))));
  const std::size_t ns = std::max<std::size_t>(16, static_cast<std::size_t>(std::llround(grid_per_band_min * 2.0 * (bw_s / bw_tot))));

  std::vector<double> grid_f;
  std::vector<double> grid_d;
  std::vector<dd> grid_x;
  grid_f.reserve(np + ns);
  grid_d.reserve(np + ns);
  grid_x.reserve(np + ns);

  for (std::size_t i = 0; i < np; ++i) {
    const double f = fp_norm * static_cast<double>(i) / static_cast<double>(np - 1);
    grid_f.push_back(f);
    grid_d.push_back(1.0);
    grid_x.push_back(cos_dd_pi(dd(2.0 * f)));
  }
  for (std::size_t i = 0; i < ns; ++i) {
    const double f = fs_norm + (0.5 - fs_norm) * static_cast<double>(i) / static_cast<double>(ns - 1);
    grid_f.push_back(f);
    grid_d.push_back(0.0);
    grid_x.push_back(cos_dd_pi(dd(2.0 * f)));
  }
  const std::size_t ng = grid_f.size();

  // Initial extremal indices evenly spaced across grid
  std::vector<std::size_t> ext(n_ext);
  for (std::size_t k = 0; k < n_ext; ++k) {
    ext[k] = (k * (ng - 1)) / (n_ext - 1);
  }

  std::vector<dd> xk(n_ext), bk(n_ext), yk(n_ext);
  std::vector<double> err(ng, 0.0);
  dd delta = dd(0.0);

  auto eval_bary = [&](const dd& x) -> dd {
    dd num = dd(0.0);
    dd den = dd(0.0);
    for (std::size_t k = 0; k < n_ext; ++k) {
      const dd dx = x - xk[k];
      if (std::fabs(dd_to_double(dx)) < 1e-28) return yk[k];
      const dd term = bk[k] / dx;
      num = num + term * yk[k];
      den = den + term;
    }
    return num / den;
  };

  for (int iter = 0; iter < 40; ++iter) {
    for (std::size_t k = 0; k < n_ext; ++k) xk[k] = grid_x[ext[k]];

    // Compute barycentric weights in dd with log-scale normalization to avoid overflow/underflow
    std::vector<double> log_abs(n_ext, 0.0);
    std::vector<int> sign_w(n_ext, 1);
    for (std::size_t k = 0; k < n_ext; ++k) {
      double ls = 0.0;
      int sg = 1;
      for (std::size_t j = 0; j < n_ext; ++j) {
        if (j == k) continue;
        const double d = dd_to_double(xk[k] - xk[j]);
        if (d < 0.0) sg = -sg;
        ls += std::log(std::max(std::fabs(d), 1e-300));
      }
      log_abs[k] = ls;
      sign_w[k] = sg;
    }
    const double min_log = *std::min_element(log_abs.begin(), log_abs.end());
    for (std::size_t k = 0; k < n_ext; ++k) {
      // Exact dd product scaled by exp(-min_log / (n_ext - 1)) per factor
      const double per_factor = std::exp(-min_log / static_cast<double>(n_ext - 1));
      dd prod = dd(1.0);
      for (std::size_t j = 0; j < n_ext; ++j) {
        if (j == k) continue;
        prod = prod * ((xk[k] - xk[j]) * dd(per_factor));
      }
      bk[k] = dd(1.0) / prod;
    }

    dd num_d = dd(0.0), den_d = dd(0.0);
    for (std::size_t k = 0; k < n_ext; ++k) {
      num_d = num_d + bk[k] * dd(grid_d[ext[k]]);
      const dd sgn = (k & 1) ? dd(-1.0) : dd(1.0);
      den_d = den_d + bk[k] * sgn;
    }
    delta = num_d / den_d;
    for (std::size_t k = 0; k < n_ext; ++k) {
      const dd sgn = (k & 1) ? dd(-1.0) : dd(1.0);
      yk[k] = dd(grid_d[ext[k]]) - sgn * delta;
    }

    // Evaluate error on dense grid
    double max_abs_e = 0.0;
    for (std::size_t i = 0; i < ng; ++i) {
      const dd a = eval_bary(grid_x[i]);
      const double e = grid_d[i] - dd_to_double(a);
      err[i] = e;
      max_abs_e = std::max(max_abs_e, std::fabs(e));
    }

    // Collect local extrema (including band edges 0, np-1, np, ng-1)
    std::vector<std::size_t> cand;
    cand.reserve(n_ext + 16);
    for (std::size_t i = 0; i < ng; ++i) {
      const bool is_edge = (i == 0 || i == np - 1 || i == np || i == ng - 1);
      bool is_peak = false;
      if (is_edge) {
        if (i == 0 || i == np) {
          is_peak = (std::fabs(err[i]) >= std::fabs(err[i + 1]));
        } else {
          is_peak = (std::fabs(err[i]) >= std::fabs(err[i - 1]));
        }
      } else {
        const double ae = std::fabs(err[i]);
        if (ae >= std::fabs(err[i - 1]) && ae >= std::fabs(err[i + 1]) &&
            (ae > std::fabs(err[i - 1]) || ae > std::fabs(err[i + 1]))) {
          is_peak = true;
        }
      }
      if (is_peak) {
        if (!cand.empty() && ((err[cand.back()] >= 0.0) == (err[i] >= 0.0))) {
          if (std::fabs(err[i]) > std::fabs(err[cand.back()])) cand.back() = i;
        } else {
          cand.push_back(i);
        }
      }
    }

    // Trim excess extrema while preserving alternation
    while (cand.size() > n_ext) {
      if (std::fabs(err[cand.front()]) <= std::fabs(err[cand.back()])) {
        cand.erase(cand.begin());
      } else {
        cand.pop_back();
      }
    }
    if (cand.size() != n_ext) break;

    const double d_abs = std::fabs(dd_to_double(delta));
    const bool converged = (cand == ext) || (d_abs > 0.0 && (max_abs_e - d_abs) / d_abs < 1e-6);
    ext = cand;
    if (converged) break;
  }

  // Recover impulse response via Type-I DCT on M+1 Chebyshev-like uniform angle samples
  // A(k * pi / M) = c[0] + 2 * sum_{n=1}^{M-1} c[n] cos(pi * n * k / M) + c[M] * (-1)^k
  std::vector<dd> A_val(M + 1);
  for (std::size_t k = 0; k <= M; ++k) {
    const dd x = cos_dd_pi(dd(static_cast<double>(k)) / dd(static_cast<double>(M)));
    A_val[k] = eval_bary(x);
  }

  std::vector<dd> h(2 * M + 1, dd(0.0));
  const dd inv_2M = dd(1.0) / dd(static_cast<double>(2 * M));
  for (std::size_t n = 0; n <= M; ++n) {
    dd sum = (A_val[0] + ((n & 1) ? -A_val[M] : A_val[M])) * dd(0.5);
    for (std::size_t k = 1; k < M; ++k) {
      const dd u = dd(static_cast<double>(n * k)) / dd(static_cast<double>(M));
      sum = sum + A_val[k] * cos_dd_pi(u);
    }
    const dd tap = sum * dd(2.0) * inv_2M;
    h[M + n] = tap;
    h[M - n] = tap;
  }

  // Normalize sum(h) == gain
  dd s = dd(0.0);
  for (const auto& v : h) s = s + v;
  const dd scale = dd(gain) / s;
  for (auto& v : h) v = v * scale;

  if (enforce_nyquist_l && L > 1) {
    h[M] = dd(1.0);
    for (std::int64_t d = 1; d * L <= half; ++d) {
      h[M + static_cast<std::size_t>(d * L)] = dd(0.0);
      h[M - static_cast<std::size_t>(d * L)] = dd(0.0);
    }
  }
  return h;
}

TransDesignMetrics evaluate_trans_design(const Config& cfg, int in_rate, int L, TransDesignMethod method) {
  AdaptiveFilterSpec sp = design_adaptive_filters(cfg, in_rate, L);
  TransDesignMetrics m;
  m.method = method;
  m.poly_taps = sp.trans_poly_taps;

  const std::size_t M_trans = static_cast<std::size_t>(sp.trans_kernel.half);
  const std::size_t M_stat = static_cast<std::size_t>(sp.stat_kernel.half);
  std::vector<dd> h_stat(2 * M_stat + 1);
  fill_kernel_t<dd>(sp.stat_kernel, h_stat.data(), 1);

  std::vector<dd> h_trans(2 * M_trans + 1);
  const double fs_in = static_cast<double>(in_rate);
  const double fs_out = static_cast<double>(in_rate * L);
  const double fp_hz = sp.trans_passband_hz;
  const double fs_hz = sp.nyquist_p0_opt ? (fs_in - fp_hz) : (0.5 * fs_in);
  const double df_hz = fs_hz - fp_hz;

  if (method == TransDesignMethod::Kaiser) {
    KernelSpec ks = sp.trans_kernel;
    ks.window = WindowType::Kaiser;
    fill_kernel_t<dd>(ks, h_trans.data(), 1);
  } else if (method == TransDesignMethod::Dpss) {
    KernelSpec ks = sp.trans_kernel;
    ks.window = WindowType::Dpss;
    ks.dpss_bandwidth = 0.5 * df_hz / fs_out;
    fill_kernel_t<dd>(ks, h_trans.data(), 1);
  } else {
    h_trans = design_remez_lowpass_dd(sp.trans_kernel.half, fp_hz / fs_out, fs_hz / fs_out,
                                      static_cast<double>(L), /*enforce_nyquist_l=*/false, L);
  }

  // Measure p=0 zero-tap error before any hard-zeroing
  double max_p0_err = 0.0;
  for (std::int64_t d = 1; d <= sp.R_trans; ++d) {
    const double v = std::fabs(dd_to_double(h_trans[M_trans + static_cast<std::size_t>(d * L)]));
    if (v > max_p0_err) max_p0_err = v;
  }
  m.p0_zero_err_db = 20.0 * std::log10(max_p0_err + 1e-300);

  // Measure pre-ringing width (furthest input-rate sample with |h| > 1e-6 * |h[0]| = -120 dB)
  const double h0_ref = std::max(1e-30, std::fabs(dd_to_double(h_trans[M_trans])));
  int max_in_dist = 0;
  for (std::size_t k = 1; k <= M_trans; ++k) {
    if (std::fabs(dd_to_double(h_trans[M_trans + k])) > 1e-6 * h0_ref) {
      max_in_dist = std::max(max_in_dist, static_cast<int>((k + static_cast<std::size_t>(L) - 1) / static_cast<std::size_t>(L)));
    }
  }
  m.prering_120db_samples = max_in_dist;

  // Zero-phase 65536-pt FFT response
  const std::size_t nfft = 65536;
  std::vector<double> buf_s(nfft, 0.0), buf_t(nfft, 0.0);
  for (std::size_t k = 0; k < h_stat.size(); ++k) {
    const std::ptrdiff_t rel = static_cast<std::ptrdiff_t>(k) - static_cast<std::ptrdiff_t>(M_stat);
    const std::size_t idx = static_cast<std::size_t>((rel + static_cast<std::ptrdiff_t>(nfft)) % static_cast<std::ptrdiff_t>(nfft));
    buf_s[idx] = dd_to_double(h_stat[k]) / static_cast<double>(L);
  }
  for (std::size_t k = 0; k < h_trans.size(); ++k) {
    const std::ptrdiff_t rel = static_cast<std::ptrdiff_t>(k) - static_cast<std::ptrdiff_t>(M_trans);
    const std::size_t idx = static_cast<std::size_t>((rel + static_cast<std::ptrdiff_t>(nfft)) % static_cast<std::ptrdiff_t>(nfft));
    buf_t[idx] = dd_to_double(h_trans[k]) / static_cast<double>(L);
  }
  RealFftT<double> fft(nfft, 1);
  std::vector<MpComplex<double>> fs_out_c(nfft / 2 + 1), ft_out_c(nfft / 2 + 1);
  fft.forward(buf_s.data(), fs_out_c.data());
  fft.forward(buf_t.data(), ft_out_c.data());

  double max_sb = 0.0;
  double sb_energy = 0.0;
  double pb_energy = 0.0;
  double max_pb_rip = 0.0;
  double max_diff = 0.0;

  for (std::size_t b = 0; b <= nfft / 2; ++b) {
    const double f = static_cast<double>(b) * fs_out / static_cast<double>(nfft);
    const double mag_t = std::hypot(ft_out_c[b].re, ft_out_c[b].im);
    if (f >= 20.0 && f <= fp_hz) {
      pb_energy += mag_t * mag_t;
      max_pb_rip = std::max(max_pb_rip, std::fabs(mag_t - 1.0));
      const double dr = ft_out_c[b].re - fs_out_c[b].re;
      const double di = ft_out_c[b].im - fs_out_c[b].im;
      max_diff = std::max(max_diff, std::hypot(dr, di));
    } else if (f >= fs_hz) {
      max_sb = std::max(max_sb, mag_t);
      sb_energy += mag_t * mag_t;
    }
  }
  m.stopband_peak_db = 20.0 * std::log10(max_sb + 1e-300);
  m.stopband_energy_db = 10.0 * std::log10(sb_energy / std::max(pb_energy, 1e-300) + 1e-300);
  m.passband_ripple_db = 20.0 * std::log10(max_pb_rip + 1e-300);
  m.stat_diff_db = 20.0 * std::log10(max_diff + 1e-300);
  return m;
}

PrCrossoverFilter::PrCrossoverFilter(int in_rate, double crossover_hz, int taps) : xo_hz_(crossover_hz) {
  const int odd_taps = make_odd_at_least(taps, 17);
  half_ = static_cast<std::size_t>((odd_taps - 1) / 2);
  const double fc = std::clamp(crossover_hz / static_cast<double>(in_rate), 0.005, 0.45);
  KernelSpec ks;
  ks.half = static_cast<std::int64_t>(half_);
  ks.fc = fc;
  ks.beta = kaiser_beta(60.0);
  ks.gain = 1.0;
  ks.window = WindowType::Dpss;
  // Gentle transition bandwidth (~0.04 * fs_in) keeps crossover impulse super compact (< 0.7 ms)
  ks.dpss_bandwidth = std::min(0.04, 0.5 * fc);
  h_low_.resize(static_cast<std::size_t>(odd_taps));
  fill_kernel(ks, h_low_.data(), 1);
}

void PrCrossoverFilter::split(const double* ext, std::size_t in_start, std::size_t len, double* out_low,
                              double* out_high) const {
  const std::size_t H = half_;
  const std::size_t nt = h_low_.size();
  const double* h = h_low_.data();
  for (std::size_t i = 0; i < len; ++i) {
    const double* x = ext + (in_start + i - H);
    double acc = 0.0;
    for (std::size_t k = 0; k < nt; ++k) {
      acc += h[k] * x[k];
    }
    const double center = ext[in_start + i];
    out_low[i] = acc;
    out_high[i] = center - acc;  // Exact complementary PR: out_low[i] + out_high[i] == center
  }
}

}  // namespace up
