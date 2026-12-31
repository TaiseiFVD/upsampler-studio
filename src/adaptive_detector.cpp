#include "adaptive_detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

#include "audio_io.h"
#include "dd_fft.h"

namespace up {

namespace {

constexpr double kPi = 3.14159265358979323846;

std::size_t analysis_window_for_rate(int in_rate) {
  std::size_t w = 256;
  int r = in_rate;
  while (r > 64000 && w < 4096) {
    w *= 2;
    r /= 2;
  }
  return w;
}

inline double smoothstep(double x, double lo, double hi) noexcept {
  if (x <= lo) return 0.0;
  if (x >= hi) return 1.0;
  const double u = (x - lo) / (hi - lo);
  return u * u * (3.0 - 2.0 * u);
}

struct ModeThresholds {
  double flux_lo = 8.0;
  double flux_hi = 14.0;
  double ratio_lo = 6.0;
  double ratio_hi = 12.0;
  double coh_lo = 0.25;
  double coh_hi = 0.50;
};

ModeThresholds thresholds_for_mode(const Config& cfg) {
  ModeThresholds t;
  if (cfg.adaptive_mode == "conservative") {
    t = {11.0, 18.0, 9.0, 15.0, 0.375, 0.625};
  } else if (cfg.adaptive_mode == "sensitive") {
    t = {5.5, 10.5, 4.0, 9.0, 0.125, 0.375};
  } else {
    // balanced (default)
    t = {8.0, 14.0, 6.0, 12.0, 0.25, 0.50};
  }
  if (cfg.adaptive.flux_threshold_override >= 0.0) {
    t.flux_lo = cfg.adaptive.flux_threshold_override;
    t.flux_hi = t.flux_lo + 6.0;
  }
  if (cfg.adaptive.ratio_threshold_override >= 0.0) {
    t.ratio_lo = cfg.adaptive.ratio_threshold_override;
    t.ratio_hi = t.ratio_lo + 6.0;
  }
  if (cfg.adaptive.coherence_threshold_override >= 0.0) {
    t.coh_lo = std::clamp(cfg.adaptive.coherence_threshold_override, 0.0, 0.95);
    t.coh_hi = std::min(1.0, t.coh_lo + 0.25);
  }
  return t;
}

}  // namespace

std::size_t adaptive_detector_halo_samples(int in_rate) noexcept {
  if (in_rate <= 0) return 0;
  return static_cast<std::size_t>(std::ceil(0.500 * static_cast<double>(in_rate)));
}

std::array<SubbandRange, 8> build_adaptive_subbands(int in_rate, std::size_t n_win) {
  const std::size_t max_bin = n_win / 2;
  const double df = static_cast<double>(in_rate) / static_cast<double>(n_win);
  const std::size_t b_min = std::max<std::size_t>(1, static_cast<std::size_t>(std::floor(100.0 / df)));
  const double f_top = std::min(20000.0, 0.46 * static_cast<double>(in_rate));
  const std::size_t b_max = std::min(max_bin - 1, std::max<std::size_t>(b_min + 8, static_cast<std::size_t>(std::ceil(f_top / df))));

  std::array<SubbandRange, 8> bands{};
  const double log_lo = std::log(static_cast<double>(b_min));
  const double log_hi = std::log(static_cast<double>(b_max + 1));

  std::size_t prev_end = b_min - 1;
  for (std::size_t b = 0; b < 8; ++b) {
    const double frac_hi = static_cast<double>(b + 1) / 8.0;
    std::size_t lo = prev_end + 1;
    std::size_t hi = (b == 7) ? b_max : static_cast<std::size_t>(std::floor(std::exp(log_lo + frac_hi * (log_hi - log_lo)))) - 1;
    // Guarantee every subband is non-empty and leaves room for remaining subbands
    const std::size_t remaining = 7 - b;
    if (hi < lo) hi = lo;
    if (hi + remaining > b_max) hi = b_max - remaining;
    if (lo > hi) lo = hi;
    bands[b] = {lo, hi};
    prev_end = hi;
  }
  bands[7].b_hi = std::max(bands[7].b_lo, b_max);
  return bands;
}

namespace {
double interp_alpha_vec(const std::vector<double>& vals, std::int64_t first_sample, std::size_t hop_size,
                        std::size_t out_idx, int L) noexcept {
  if (vals.empty() || hop_size == 0 || L <= 0) return 0.0;
  const double in_pos = static_cast<double>(out_idx) / static_cast<double>(L);
  const double m = (in_pos - static_cast<double>(first_sample)) / static_cast<double>(hop_size);
  if (m <= 0.0) return vals.front();
  const std::size_t last = vals.size() - 1;
  if (m >= static_cast<double>(last)) return vals.back();
  const std::size_t i0 = static_cast<std::size_t>(m);
  const double frac = m - static_cast<double>(i0);
  const double a0 = vals[i0];
  const double a1 = vals[i0 + 1];
  if (a0 == 0.0 && a1 == 0.0) return 0.0;
  return a0 + frac * (a1 - a0);
}

double max_alpha_vec(const std::vector<double>& vals, double cached_max, std::int64_t first_sample,
                     std::size_t hop_size, std::size_t q0_out, std::size_t cnt, int L) noexcept {
  if (vals.empty() || cnt == 0 || hop_size == 0 || L <= 0 || cached_max == 0.0) return 0.0;
  const double in_start = static_cast<double>(q0_out) / static_cast<double>(L);
  const double in_end = static_cast<double>(q0_out + cnt - 1) / static_cast<double>(L);
  const double m0 = (in_start - static_cast<double>(first_sample)) / static_cast<double>(hop_size);
  const double m1 = (in_end - static_cast<double>(first_sample)) / static_cast<double>(hop_size);
  const std::size_t last = vals.size() - 1;
  const std::size_t i0 = (m0 <= 0.0) ? 0 : std::min(last, static_cast<std::size_t>(std::floor(m0)));
  const std::size_t i1 = (m1 <= 0.0) ? 0 : std::min(last, static_cast<std::size_t>(std::ceil(m1)));
  double mx = 0.0;
  for (std::size_t i = i0; i <= i1; ++i) {
    if (vals[i] > mx) mx = vals[i];
  }
  return mx;
}
}  // namespace

double AlphaTrack::at_output_sample(std::size_t out_idx, int L) const noexcept {
  return interp_alpha_vec(values, first_sample, hop_size, out_idx, L);
}

double AlphaTrack::at_output_sample_low(std::size_t out_idx, int L) const noexcept {
  return interp_alpha_vec(values_low, first_sample, hop_size, out_idx, L);
}

double AlphaTrack::at_output_sample_high(std::size_t out_idx, int L) const noexcept {
  return interp_alpha_vec(values_high, first_sample, hop_size, out_idx, L);
}

double AlphaTrack::max_for_output_range(std::size_t q0_out, std::size_t cnt, int L) const noexcept {
  return max_alpha_vec(values, max_alpha, first_sample, hop_size, q0_out, cnt, L);
}

double AlphaTrack::max_low_for_output_range(std::size_t q0_out, std::size_t cnt, int L) const noexcept {
  return max_alpha_vec(values_low, max_alpha_low, first_sample, hop_size, q0_out, cnt, L);
}

double AlphaTrack::max_high_for_output_range(std::size_t q0_out, std::size_t cnt, int L) const noexcept {
  return max_alpha_vec(values_high, max_alpha_high, first_sample, hop_size, q0_out, cnt, L);
}

namespace {

AlphaTrack finalize_alpha_from_subbands(const Config& cfg, int in_rate, std::size_t n_in, std::size_t n_win,
                                        std::size_t hop, std::size_t halo_req, std::size_t first_ext_center,
                                        const std::array<SubbandRange, 8>& bands,
                                        const std::vector<std::array<double, 8>>& sub_e,
                                        const std::vector<double>& tot_e,
                                        AdaptiveDetectorDiagnostics* diag_out = nullptr) {
  AlphaTrack out;
  out.in_rate = in_rate;
  out.n_in = n_in;
  out.hop_size = hop;
  if (diag_out) *diag_out = AdaptiveDetectorDiagnostics{};
  const std::size_t n_hops_ext = sub_e.size();
  if (n_hops_ext == 0) return out;

  // Stage 1b & Stage 2: Causal pre-attack baseline (~50 ms) + subband flux + instant jump + coherence soft-AND
  const double fs_ctrl = static_cast<double>(in_rate) / static_cast<double>(hop);
  const std::size_t bg_hops = std::max<std::size_t>(4, static_cast<std::size_t>(std::llround(0.050 * fs_ctrl)));
  const ModeThresholds thr = thresholds_for_mode(cfg);
  // Window-scaled noise floor (~ -60 dBFS per subband, ~ -55 dBFS broadband) so gentle fade-ins
  // from digital silence do not trigger false flux spikes.
  const double win_scale = static_cast<double>(n_win) * static_cast<double>(n_win) * 0.25;
  const double kSubFloor = win_scale * 1e-6;
  const double kTotFloor = win_scale * 3e-6;

  const bool do_mb = cfg.adaptive.multiband;
  out.multiband = do_mb;
  out.crossover_hz = cfg.adaptive.crossover_hz;
  const double df_hz = static_cast<double>(in_rate) / static_cast<double>(n_win);
  // Partition the 8 subbands into low (< crossover_hz) and high (>= crossover_hz), ensuring >= 2 bands each.
  std::size_t split_b = 4;
  for (std::size_t b = 0; b < 8; ++b) {
    const double f_mid = 0.5 * static_cast<double>(bands[b].b_lo + bands[b].b_hi) * df_hz;
    if (f_mid >= cfg.adaptive.crossover_hz) {
      split_b = std::clamp<std::size_t>(b, 2, 6);
      break;
    }
  }

  std::vector<double> a_raw(n_hops_ext, 0.0);
  std::vector<double> a_raw_low(do_mb ? n_hops_ext : 0, 0.0);
  std::vector<double> a_raw_high(do_mb ? n_hops_ext : 0, 0.0);
  // Optional per-hop diagnostics flags (only allocated when diag_out != nullptr)
  std::vector<std::uint8_t> diag_gate_flags(diag_out ? n_hops_ext : 0, 0);
  std::vector<std::uint8_t> diag_band_mask(diag_out ? n_hops_ext : 0, 0);
  for (std::size_t m = 2; m < n_hops_ext; ++m) {
    const std::size_t bg_end = m - 1;  // exclude current frame m and immediate pre-frame m-1
    const std::size_t bg_start = (bg_end > bg_hops) ? (bg_end - bg_hops) : 0;
    const double inv_cnt = 1.0 / static_cast<double>(std::max<std::size_t>(1, bg_end - bg_start));

    std::array<double, 8> flux_b{};
    std::array<double, 8> inst_b{};
    int active_bands = 0;
    std::uint8_t active_mask = 0;
    double bg_tot = 0.0;
    for (std::size_t b = 0; b < 8; ++b) {
      double bg = 0.0;
      for (std::size_t j = bg_start; j < bg_end; ++j) bg += sub_e[j][b];
      bg *= inv_cnt;
      bg_tot += bg;
      const double ratio = sub_e[m][b] / (bg + kSubFloor);
      const double fdb = (ratio > 1.0) ? (10.0 * std::log10(ratio)) : 0.0;
      flux_b[b] = fdb;
      const double prev_b = std::max(sub_e[m - 2][b], bg);
      const double iratio = sub_e[m][b] / (prev_b + kSubFloor);
      const double idb = (iratio > 1.0) ? (10.0 * std::log10(iratio)) : 0.0;
      inst_b[b] = idb;
      if (fdb >= 6.0 && idb >= 4.5) {
        ++active_bands;
        active_mask |= static_cast<std::uint8_t>(1u << b);
      }
    }

    std::array<double, 8> sorted_f = flux_b;
    std::sort(sorted_f.begin(), sorted_f.end(), std::greater<double>());
    const double flux_top3 = (sorted_f[0] + sorted_f[1] + sorted_f[2]) / 3.0;

    std::array<double, 8> sorted_i = inst_b;
    std::sort(sorted_i.begin(), sorted_i.end(), std::greater<double>());
    const double inst_top3 = (sorted_i[0] + sorted_i[1] + sorted_i[2]) / 3.0;
    const double prev_e = std::max(tot_e[m - 2], bg_tot);
    const double jump_ratio = tot_e[m] / (prev_e + kTotFloor);
    const double jump_db = std::max(inst_top3, (jump_ratio > 1.0) ? (10.0 * std::log10(jump_ratio)) : 0.0);

    const double coh = static_cast<double>(active_bands) / 8.0;

    const double g_flux = smoothstep(flux_top3, thr.flux_lo, thr.flux_hi);
    const double g_ratio = smoothstep(jump_db, thr.ratio_lo, thr.ratio_hi);
    const double g_coh = smoothstep(coh, thr.coh_lo, thr.coh_hi);
    a_raw[m] = g_flux * g_ratio * g_coh;

    if (diag_out) {
      std::uint8_t gf = 0;
      if (g_flux > 0.0) gf |= 1u;
      if (g_ratio > 0.0) gf |= 2u;
      if (g_coh > 0.0) gf |= 4u;
      diag_gate_flags[m] = gf;
      diag_band_mask[m] = active_mask;
    }

    if (do_mb) {
      auto band_alpha = [&](std::size_t b0, std::size_t b1) -> double {
        const std::size_t nb = b1 - b0;
        std::vector<double> sf, si;
        sf.reserve(nb);
        si.reserve(nb);
        int act = 0;
        for (std::size_t b = b0; b < b1; ++b) {
          sf.push_back(flux_b[b]);
          si.push_back(inst_b[b]);
          if (flux_b[b] >= 6.0 && inst_b[b] >= 4.5) ++act;
        }
        std::sort(sf.begin(), sf.end(), std::greater<double>());
        std::sort(si.begin(), si.end(), std::greater<double>());
        const double f_top2 = (sf.size() >= 2) ? (0.5 * (sf[0] + sf[1])) : sf[0];
        const double i_top2 = (si.size() >= 2) ? (0.5 * (si[0] + si[1])) : si[0];
        const double c_band = static_cast<double>(act) / static_cast<double>(nb);
        return smoothstep(f_top2, thr.flux_lo, thr.flux_hi) *
               smoothstep(i_top2, thr.ratio_lo, thr.ratio_hi) *
               smoothstep(c_band, thr.coh_lo, thr.coh_hi);
      };
      a_raw_low[m] = band_alpha(0, split_b);
      a_raw_high[m] = band_alpha(split_b, 8);
    }
  }

  // Stage 3 & Stage 4 envelope shaping helper
  const std::size_t n_pre = static_cast<std::size_t>(std::ceil(cfg.adaptive.pre_attack_ms * 1e-3 * fs_ctrl));
  const std::size_t n_rel = static_cast<std::size_t>(std::ceil(cfg.adaptive.release_ms * 1e-3 * fs_ctrl));
  const std::size_t sm_half =
      std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(0.5 * fs_ctrl / cfg.adaptive.smooth_hz)));
  const std::size_t n_hold = sm_half + 1;

  std::vector<double> sm_k(2 * sm_half + 1);
  double sm_sum = 0.0;
  for (std::size_t k = 0; k < sm_k.size(); ++k) {
    const double w = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(k + 1) / static_cast<double>(sm_k.size() + 1));
    sm_k[k] = w;
    sm_sum += w;
  }
  for (double& v : sm_k) v /= sm_sum;

  auto shape_envelope = [&](const std::vector<double>& raw) -> std::vector<double> {
    std::vector<double> dil(n_hops_ext, 0.0);
    for (std::size_t m = 0; m < n_hops_ext; ++m) {
      const std::size_t lo = (m > n_hold) ? (m - n_hold) : 0;
      const std::size_t hi = std::min(n_hops_ext - 1, m + n_pre);
      double mx = raw[m];
      for (std::size_t k = lo; k <= hi; ++k) {
        if (raw[k] > mx) mx = raw[k];
      }
      dil[m] = mx;
    }
    std::vector<double> env(n_hops_ext, 0.0);
    if (n_rel == 0) {
      env = dil;
    } else {
      const double decay = 1.0 / static_cast<double>(n_rel);
      double cur = 0.0;
      for (std::size_t m = 0; m < n_hops_ext; ++m) {
        cur = std::max(dil[m], std::max(0.0, cur - decay));
        env[m] = cur;
      }
    }
    std::vector<double> sm(n_hops_ext, 0.0);
    for (std::size_t m = 0; m < n_hops_ext; ++m) {
      double acc = 0.0;
      for (std::size_t k = 0; k < sm_k.size(); ++k) {
        const std::int64_t idx = static_cast<std::int64_t>(m) + static_cast<std::int64_t>(k) - static_cast<std::int64_t>(sm_half);
        const std::size_t cl = static_cast<std::size_t>(std::clamp<std::int64_t>(idx, 0, static_cast<std::int64_t>(n_hops_ext - 1)));
        acc += sm_k[k] * env[cl];
      }
      if (acc < 1e-6) acc = 0.0;
      else if (acc > 1.0) acc = 1.0;
      sm[m] = acc;
    }
    return sm;
  };

  const std::vector<double> a_smooth = shape_envelope(a_raw);

  // Crop strictly to the hop range covering track samples [0, n_in) (with 1-hop margin on each side for interpolation)
  const std::int64_t first_tr_sample = static_cast<std::int64_t>(first_ext_center) - static_cast<std::int64_t>(halo_req);
  std::size_t keep_lo = 0;
  while (keep_lo + 1 < n_hops_ext && first_tr_sample + static_cast<std::int64_t>((keep_lo + 1) * hop) <= 0) {
    ++keep_lo;
  }
  std::size_t keep_hi = keep_lo;
  while (keep_hi + 1 < n_hops_ext && first_tr_sample + static_cast<std::int64_t>(keep_hi * hop) < static_cast<std::int64_t>(n_in)) {
    ++keep_hi;
  }

  out.first_sample = first_tr_sample + static_cast<std::int64_t>(keep_lo * hop);
  out.values.assign(a_smooth.begin() + static_cast<std::ptrdiff_t>(keep_lo),
                    a_smooth.begin() + static_cast<std::ptrdiff_t>(keep_hi + 1));

  if (do_mb) {
    const std::vector<double> a_sm_low = shape_envelope(a_raw_low);
    const std::vector<double> a_sm_high = shape_envelope(a_raw_high);
    out.values_low.assign(a_sm_low.begin() + static_cast<std::ptrdiff_t>(keep_lo),
                          a_sm_low.begin() + static_cast<std::ptrdiff_t>(keep_hi + 1));
    out.values_high.assign(a_sm_high.begin() + static_cast<std::ptrdiff_t>(keep_lo),
                           a_sm_high.begin() + static_cast<std::ptrdiff_t>(keep_hi + 1));
    for (double v : out.values_low) if (v > out.max_alpha_low) out.max_alpha_low = v;
    for (double v : out.values_high) if (v > out.max_alpha_high) out.max_alpha_high = v;
  }

  double sum_a = 0.0;
  std::size_t active_cnt = 0;
  for (double v : out.values) {
    if (v > out.max_alpha) out.max_alpha = v;
    sum_a += v;
    if (v > 0.0) ++active_cnt;
  }
  if (!out.values.empty()) {
    out.mean_alpha = sum_a / static_cast<double>(out.values.size());
    out.active_ratio = static_cast<double>(active_cnt) / static_cast<double>(out.values.size());
  }

  if (diag_out && keep_hi >= keep_lo && keep_hi < n_hops_ext) {
    const std::size_t n_tr = keep_hi - keep_lo + 1;
    diag_out->track_hops = n_tr;
    std::size_t c_flux = 0, c_jump = 0, c_coh = 0, c_all = 0;
    std::size_t c_blk_jump = 0, c_blk_coh = 0;
    std::array<std::size_t, 8> c_band{};
    for (std::size_t m = keep_lo; m <= keep_hi; ++m) {
      const std::uint8_t gf = diag_gate_flags[m];
      const bool pf = (gf & 1u) != 0;
      const bool pj = (gf & 2u) != 0;
      const bool pc = (gf & 4u) != 0;
      if (pf) ++c_flux;
      if (pj) ++c_jump;
      if (pc) ++c_coh;
      if (pf && pj && pc) ++c_all;
      if (pf && !pj) ++c_blk_jump;
      if (pf && !pc) ++c_blk_coh;
      const std::uint8_t bm = diag_band_mask[m];
      for (std::size_t b = 0; b < 8; ++b) {
        if ((bm & static_cast<std::uint8_t>(1u << b)) != 0) ++c_band[b];
      }
    }
    const double inv_n = 1.0 / static_cast<double>(std::max<std::size_t>(1, n_tr));
    diag_out->flux_gate_pass_ratio = static_cast<double>(c_flux) * inv_n;
    diag_out->jump_gate_pass_ratio = static_cast<double>(c_jump) * inv_n;
    diag_out->coherence_gate_pass_ratio = static_cast<double>(c_coh) * inv_n;
    diag_out->all_gates_pass_ratio = static_cast<double>(c_all) * inv_n;
    diag_out->flux_blocked_by_jump_ratio = static_cast<double>(c_blk_jump) * inv_n;
    diag_out->flux_blocked_by_coherence_ratio = static_cast<double>(c_blk_coh) * inv_n;
    for (std::size_t b = 0; b < 8; ++b) {
      diag_out->subbands[b].lo_hz = static_cast<double>(bands[b].b_lo) * df_hz;
      diag_out->subbands[b].hi_hz = static_cast<double>(bands[b].b_hi) * df_hz;
      diag_out->subbands[b].active_ratio = static_cast<double>(c_band[b]) * inv_n;
    }
  }
  return out;
}

}  // namespace

AlphaTrack detect_transients_adaptive(const Config& cfg, int in_rate,
                                      const std::vector<std::vector<double>>& channels,
                                      const std::vector<std::vector<double>>* left_halo,
                                      const std::vector<std::vector<double>>* right_halo,
                                      std::uint64_t global_start_frame,
                                      AdaptiveDetectorDiagnostics* diag_out) {
  AlphaTrack empty;
  empty.in_rate = in_rate;
  if (diag_out) *diag_out = AdaptiveDetectorDiagnostics{};
  if (channels.empty() || channels[0].empty() || in_rate <= 0) return empty;

  const std::size_t C = channels.size();
  const std::size_t n_in = channels[0].size();
  const std::size_t n_win = analysis_window_for_rate(in_rate);
  const std::size_t hop = n_win / 4;
  const std::size_t halo_req = adaptive_detector_halo_samples(in_rate);
  const std::size_t ext_len = n_in + 2 * halo_req;

  const std::int64_t global_ext0 = static_cast<std::int64_t>(global_start_frame) - static_cast<std::int64_t>(halo_req);
  std::int64_t rem = global_ext0 % static_cast<std::int64_t>(hop);
  if (rem < 0) rem += static_cast<std::int64_t>(hop);
  const std::size_t first_ext_center = (rem == 0) ? 0 : (hop - static_cast<std::size_t>(rem));

  if (first_ext_center >= ext_len) return empty;
  const std::size_t n_hops_ext = (ext_len - 1 - first_ext_center) / hop + 1;

  std::vector<double> win(n_win);
  for (std::size_t i = 0; i < n_win; ++i) {
    win[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n_win));
  }
  const auto bands = build_adaptive_subbands(in_rate, n_win);

  RealFftT<double> fft(n_win, 1);
  std::vector<double> fft_in(n_win);
  std::vector<MpComplex<double>> fft_out(fft.half_complex_size());

  auto sample_at = [&](std::size_t c, std::int64_t ext_idx) -> double {
    if (ext_idx < 0 || static_cast<std::size_t>(ext_idx) >= ext_len) return 0.0;
    const std::size_t e = static_cast<std::size_t>(ext_idx);
    if (e < halo_req) {
      if (left_halo && c < left_halo->size()) {
        const auto& lh = (*left_halo)[c];
        const std::size_t take = std::min(lh.size(), halo_req);
        const std::size_t start = halo_req - take;
        if (e >= start) return lh[lh.size() - take + (e - start)];
      }
      return 0.0;
    }
    const std::size_t ti = e - halo_req;
    if (ti < n_in) return channels[c][ti];
    const std::size_t ri = ti - n_in;
    if (right_halo && c < right_halo->size()) {
      const auto& rh = (*right_halo)[c];
      if (ri < rh.size()) return rh[ri];
    }
    return 0.0;
  };

  std::vector<std::array<double, 8>> sub_e(n_hops_ext);
  std::vector<double> tot_e(n_hops_ext, 0.0);
  const std::int64_t half_win = static_cast<std::int64_t>(n_win / 2);

  for (std::size_t m = 0; m < n_hops_ext; ++m) {
    const std::int64_t center = static_cast<std::int64_t>(first_ext_center + m * hop);
    std::array<double, 8> max_b{};
    for (std::size_t c = 0; c < C; ++c) {
      for (std::size_t k = 0; k < n_win; ++k) {
        fft_in[k] = sample_at(c, center - half_win + static_cast<std::int64_t>(k)) * win[k];
      }
      fft.forward(fft_in.data(), fft_out.data());
      for (std::size_t b = 0; b < 8; ++b) {
        double eb = 0.0;
        for (std::size_t bin = bands[b].b_lo; bin <= bands[b].b_hi; ++bin) {
          eb += fft_out[bin].re * fft_out[bin].re + fft_out[bin].im * fft_out[bin].im;
        }
        if (eb > max_b[b]) max_b[b] = eb;
      }
    }
    sub_e[m] = max_b;
    double sum_e = 0.0;
    for (std::size_t b = 0; b < 8; ++b) sum_e += max_b[b];
    tot_e[m] = sum_e;
  }

  return finalize_alpha_from_subbands(cfg, in_rate, n_in, n_win, hop, halo_req, first_ext_center, bands, sub_e, tot_e,
                                      diag_out);
}

AlphaTrack detect_transients_adaptive_stream(const Config& cfg, AudioStreamReader& reader,
                                             std::uint64_t n_in_expected,
                                             const std::vector<std::vector<double>>* left_halo,
                                             const std::vector<std::vector<double>>* right_halo,
                                             std::uint64_t global_start_frame,
                                             std::vector<std::vector<double>>* tail_out,
                                             std::size_t tail_keep,
                                             AdaptiveDetectorDiagnostics* diag_out) {
  const int in_rate = reader.rate();
  const std::size_t C = static_cast<std::size_t>(std::max(0, reader.channels()));
  AlphaTrack empty;
  empty.in_rate = in_rate;
  if (diag_out) *diag_out = AdaptiveDetectorDiagnostics{};
  if (!reader.is_open() || C == 0 || in_rate <= 0) return empty;

  const std::size_t n_win = analysis_window_for_rate(in_rate);
  const std::size_t hop = n_win / 4;
  const std::size_t halo_req = adaptive_detector_halo_samples(in_rate);

  const std::int64_t global_ext0 = static_cast<std::int64_t>(global_start_frame) - static_cast<std::int64_t>(halo_req);
  std::int64_t rem = global_ext0 % static_cast<std::int64_t>(hop);
  if (rem < 0) rem += static_cast<std::int64_t>(hop);
  const std::size_t first_ext_center = (rem == 0) ? 0 : (hop - static_cast<std::size_t>(rem));

  std::vector<double> win(n_win);
  for (std::size_t i = 0; i < n_win; ++i) {
    win[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n_win));
  }
  const auto bands = build_adaptive_subbands(in_rate, n_win);

  RealFftT<double> fft(n_win, 1);
  std::vector<double> fft_in(n_win);
  std::vector<MpComplex<double>> fft_out(fft.half_complex_size());

  // Sliding buffer `buf[c]` holds extended indices [buf_start, buf_start + buf[0].size()).
  // Preload left halo [0, halo_req) first.
  std::vector<std::vector<double>> buf(C);
  std::size_t buf_start = 0;
  for (std::size_t c = 0; c < C; ++c) {
    buf[c].assign(halo_req, 0.0);
    if (left_halo && c < left_halo->size()) {
      const auto& lh = (*left_halo)[c];
      const std::size_t take = std::min(lh.size(), halo_req);
      std::copy(lh.end() - static_cast<std::ptrdiff_t>(take), lh.end(),
                buf[c].begin() + static_cast<std::ptrdiff_t>(halo_req - take));
    }
  }

  std::vector<std::vector<double>> tail_ring;
  if (tail_out && tail_keep > 0) {
    tail_ring.assign(C, {});
    for (auto& v : tail_ring) v.reserve(tail_keep + 65536);
  }

  bool reader_eof = false;
  bool right_appended = false;
  std::size_t n_in_actual = 0;
  std::size_t ext_len = 0;  // finalized once reader hits EOF
  std::vector<std::vector<double>> rd_tmp(C);

  auto ensure_up_to = [&](std::size_t need_ext_end) {
    constexpr std::size_t kChunk = 65536;
    while (!reader_eof && (buf_start + buf[0].size()) < need_ext_end) {
      const std::size_t got = reader.read_frames(rd_tmp, kChunk);
      if (got == 0) {
        reader_eof = true;
        ext_len = n_in_actual + 2 * halo_req;
        break;
      }
      n_in_actual += got;
      for (std::size_t c = 0; c < C; ++c) {
        buf[c].insert(buf[c].end(), rd_tmp[c].begin(), rd_tmp[c].end());
        if (tail_out && tail_keep > 0) {
          auto& tr = tail_ring[c];
          if (got >= tail_keep) {
            tr.assign(rd_tmp[c].end() - static_cast<std::ptrdiff_t>(tail_keep), rd_tmp[c].end());
          } else {
            tr.insert(tr.end(), rd_tmp[c].begin(), rd_tmp[c].end());
            if (tr.size() > tail_keep) {
              tr.erase(tr.begin(), tr.end() - static_cast<std::ptrdiff_t>(tail_keep));
            }
          }
        }
      }
    }
    if (reader_eof && !right_appended) {
      right_appended = true;
      for (std::size_t c = 0; c < C; ++c) {
        const std::size_t old_sz = buf[c].size();
        buf[c].resize(old_sz + halo_req, 0.0);
        if (right_halo && c < right_halo->size()) {
          const auto& rh = (*right_halo)[c];
          const std::size_t take = std::min(rh.size(), halo_req);
          std::copy(rh.begin(), rh.begin() + static_cast<std::ptrdiff_t>(take),
                    buf[c].begin() + static_cast<std::ptrdiff_t>(old_sz));
        }
      }
    }
  };

  std::vector<std::array<double, 8>> sub_e;
  std::vector<double> tot_e;
  if (n_in_expected > 0) {
    const std::size_t est_hops = (static_cast<std::size_t>(n_in_expected) + 2 * halo_req) / hop + 2;
    sub_e.reserve(est_hops);
    tot_e.reserve(est_hops);
  }

  const std::int64_t half_win = static_cast<std::int64_t>(n_win / 2);
  for (std::size_t m = 0;; ++m) {
    const std::size_t center_u = first_ext_center + m * hop;
    const std::size_t need_end = center_u + static_cast<std::size_t>(half_win);
    ensure_up_to(need_end);
    if (reader_eof && center_u >= ext_len) break;

    const std::int64_t center = static_cast<std::int64_t>(center_u);
    std::array<double, 8> max_b{};
    for (std::size_t c = 0; c < C; ++c) {
      const auto& bc = buf[c];
      const std::size_t bsz = bc.size();
      for (std::size_t k = 0; k < n_win; ++k) {
        const std::int64_t e = center - half_win + static_cast<std::int64_t>(k);
        double v = 0.0;
        if (e >= static_cast<std::int64_t>(buf_start)) {
          const std::size_t rel = static_cast<std::size_t>(e) - buf_start;
          if (rel < bsz && (!reader_eof || static_cast<std::size_t>(e) < ext_len)) {
            v = bc[rel];
          }
        }
        fft_in[k] = v * win[k];
      }
      fft.forward(fft_in.data(), fft_out.data());
      for (std::size_t b = 0; b < 8; ++b) {
        double eb = 0.0;
        for (std::size_t bin = bands[b].b_lo; bin <= bands[b].b_hi; ++bin) {
          eb += fft_out[bin].re * fft_out[bin].re + fft_out[bin].im * fft_out[bin].im;
        }
        if (eb > max_b[b]) max_b[b] = eb;
      }
    }
    sub_e.push_back(max_b);
    double sum_e = 0.0;
    for (std::size_t b = 0; b < 8; ++b) sum_e += max_b[b];
    tot_e.push_back(sum_e);

    // Compact sliding buffer periodically to keep input-side RAM bounded (~1 MiB)
    const std::int64_t next_lo = static_cast<std::int64_t>(first_ext_center + (m + 1) * hop) - half_win;
    if (next_lo > static_cast<std::int64_t>(buf_start + 65536)) {
      const std::size_t drop = static_cast<std::size_t>(next_lo) - buf_start;
      for (std::size_t c = 0; c < C; ++c) {
        buf[c].erase(buf[c].begin(), buf[c].begin() + static_cast<std::ptrdiff_t>(std::min(drop, buf[c].size())));
      }
      buf_start += drop;
    }
  }

  if (tail_out) {
    if (tail_keep > 0) *tail_out = std::move(tail_ring);
    else tail_out->clear();
  }
  if (n_in_actual == 0) return empty;
  return finalize_alpha_from_subbands(cfg, in_rate, n_in_actual, n_win, hop, halo_req, first_ext_center, bands, sub_e,
                                      tot_e, diag_out);
}

void write_alpha_csv(const fs::path& path, const AlphaTrack& alpha) {
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot write alpha dump: " + path.string());
  f << "time_sec,input_sample,alpha\n";
  f << std::fixed << std::setprecision(6);
  for (std::size_t m = 0; m < alpha.values.size(); ++m) {
    const std::int64_t s = alpha.first_sample + static_cast<std::int64_t>(m * alpha.hop_size);
    const double t = alpha.in_rate > 0 ? static_cast<double>(s) / static_cast<double>(alpha.in_rate) : 0.0;
    f << t << "," << s << "," << alpha.values[m] << "\n";
  }
}

}  // namespace up
