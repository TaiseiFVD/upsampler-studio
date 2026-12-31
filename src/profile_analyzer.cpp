#include "profile_analyzer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "dd_fft.h"

namespace up {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kEps = 1e-12;

double percentile_sorted(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted[0];
  const double clamped = std::clamp(p, 0.0, 100.0);
  const double pos = (clamped / 100.0) * static_cast<double>(sorted.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
  const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
  const double frac = pos - static_cast<double>(lo);
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

double percentile_copy(std::vector<double> vals, double p) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  return percentile_sorted(vals, p);
}

std::string fmt_mmss(double sec) {
  if (!std::isfinite(sec) || sec < 0.0) sec = 0.0;
  const int m = static_cast<int>(sec / 60.0);
  const double s = sec - static_cast<double>(m) * 60.0;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%02d:%05.2f", m, s);
  return std::string(buf);
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

std::string jstr(const std::string& s) { return "\"" + json_escape(s) + "\""; }

std::string jnum(double v, int digits = 3) {
  if (!std::isfinite(v)) return "null";
  // Avoid "-0.000"
  const double scale = std::pow(10.0, static_cast<double>(digits));
  double r = std::round(v * scale) / scale;
  if (r == 0.0) r = 0.0;
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(digits) << r;
  return oss.str();
}

struct AggStats {
  bool valid = false;
  double mean = 0.0;
  double min = 0.0;
  double max = 0.0;
  double std_dev = 0.0;
};

AggStats compute_agg(const std::vector<double>& vals) {
  AggStats a;
  if (vals.empty()) return a;
  a.valid = true;
  double sum = 0.0;
  double mn = vals[0];
  double mx = vals[0];
  for (double v : vals) {
    sum += v;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  const double mean = sum / static_cast<double>(vals.size());
  double var = 0.0;
  for (double v : vals) {
    const double d = v - mean;
    var += d * d;
  }
  var /= static_cast<double>(vals.size());
  a.mean = mean;
  a.min = mn;
  a.max = mx;
  a.std_dev = std::sqrt(std::max(0.0, var));
  return a;
}

void write_agg(std::ostream& out, const AggStats& a) {
  if (!a.valid) {
    out << "null";
    return;
  }
  out << "{ \"mean\": " << jnum(a.mean, 3)
      << ", \"min\": " << jnum(a.min, 3)
      << ", \"max\": " << jnum(a.max, 3)
      << ", \"std\": " << jnum(a.std_dev, 3) << " }";
}

std::vector<std::pair<std::size_t, std::size_t>> extract_segments(const std::vector<double>& a, double thresh,
                                                                  bool strict_gt) {
  std::vector<std::pair<std::size_t, std::size_t>> segs;
  const std::size_t n = a.size();
  bool in_seg = false;
  std::size_t start = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const bool hit = strict_gt ? (a[i] > thresh) : (a[i] >= thresh);
    if (hit && !in_seg) {
      in_seg = true;
      start = i;
    } else if (!hit && in_seg) {
      in_seg = false;
      segs.emplace_back(start, i);
    }
  }
  if (in_seg) segs.emplace_back(start, n);
  return segs;
}

AlphaEventStats compute_event_stats(const std::vector<std::pair<std::size_t, std::size_t>>& segs, double hop_sec,
                                    double duration_min) {
  AlphaEventStats st;
  st.count = segs.size();
  if (segs.empty()) return st;
  st.per_min = static_cast<double>(segs.size()) / std::max(duration_min, 1e-6);
  std::vector<double> durs_ms;
  durs_ms.reserve(segs.size());
  for (const auto& [s, e] : segs) {
    durs_ms.push_back(static_cast<double>(e - s) * hop_sec * 1000.0);
  }
  std::sort(durs_ms.begin(), durs_ms.end());
  st.median_ms = percentile_sorted(durs_ms, 50.0);
  st.p95_ms = percentile_sorted(durs_ms, 95.0);
  st.max_ms = durs_ms.back();

  if (segs.size() > 1) {
    st.has_gaps = true;
    std::vector<double> gaps_ms;
    gaps_ms.reserve(segs.size() - 1);
    for (std::size_t i = 0; i + 1 < segs.size(); ++i) {
      gaps_ms.push_back(static_cast<double>(segs[i + 1].first - segs[i].second) * hop_sec * 1000.0);
    }
    std::sort(gaps_ms.begin(), gaps_ms.end());
    st.inter_event_gap_p10_ms = percentile_sorted(gaps_ms, 10.0);
    st.inter_event_gap_median_ms = percentile_sorted(gaps_ms, 50.0);
  }
  return st;
}

BandAlphaBrief compute_band_brief(const std::vector<double>& vals, double hop_sec, double duration_min) {
  BandAlphaBrief b;
  if (vals.empty()) return b;
  std::size_t z = 0, st = 0;
  double sum = 0.0, mx = 0.0;
  for (double v : vals) {
    if (v == 0.0) ++z;
    if (v >= 0.5) ++st;
    sum += v;
    if (v > mx) mx = v;
  }
  const double inv_n = 1.0 / static_cast<double>(vals.size());
  b.zero_ratio = static_cast<double>(z) * inv_n;
  b.strong_ratio_ge_0p5 = static_cast<double>(st) * inv_n;
  b.mean_alpha = sum * inv_n;
  b.max_alpha = mx;
  const auto strong_segs = extract_segments(vals, 0.5, false);
  b.strong_events_per_min = static_cast<double>(strong_segs.size()) / std::max(duration_min, 1e-6);
  (void)hop_sec;
  return b;
}

void write_event_stats_json(std::ostream& out, const AlphaEventStats& s, const std::string& ind) {
  out << "{\n"
      << ind << "  \"count\": " << s.count << ",\n"
      << ind << "  \"per_min\": " << jnum(s.per_min, 2) << ",\n"
      << ind << "  \"median_ms\": " << jnum(s.median_ms, 2) << ",\n"
      << ind << "  \"p95_ms\": " << jnum(s.p95_ms, 2) << ",\n"
      << ind << "  \"max_ms\": " << jnum(s.max_ms, 2);
  if (s.has_gaps) {
    out << ",\n"
        << ind << "  \"inter_event_gap_p10_ms\": " << jnum(s.inter_event_gap_p10_ms, 2) << ",\n"
        << ind << "  \"inter_event_gap_median_ms\": " << jnum(s.inter_event_gap_median_ms, 2);
  }
  out << "\n" << ind << "}";
}

}  // namespace

AudioSignalSummary analyze_audio_signal_stream(AudioStreamReader& reader, double crossover_hz) {
  AudioSignalSummary out;
  out.crossover_hz = crossover_hz;
  if (!reader.is_open() || reader.rate() <= 0 || reader.channels() <= 0) {
    out.error = "reader_not_open_or_invalid";
    return out;
  }

  const int sr = reader.rate();
  const std::size_t C = static_cast<std::size_t>(reader.channels());

  // STFT parameters (~23 ms window at 44.1k, 50% overlap)
  const std::size_t n_fft = (sr <= 48000) ? 1024 : ((sr <= 96000) ? 2048 : 4096);
  const std::size_t hop = n_fft / 2;
  const std::size_t n_bins = n_fft / 2 + 1;

  std::vector<double> win(n_fft);
  for (std::size_t i = 0; i < n_fft; ++i) {
    win[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n_fft - 1));
  }

  const double df = static_cast<double>(sr) / static_cast<double>(n_fft);
  std::vector<std::size_t> mid_bins, low_bins, high_bins, hf_16_20_bins, edge_bins;
  const double hi_top = std::min(20000.0, 0.49 * static_cast<double>(sr));
  const double hf_top = std::min(20000.0, 0.495 * static_cast<double>(sr));
  const double nyq = 0.5 * static_cast<double>(sr);
  for (std::size_t b = 0; b < n_bins; ++b) {
    const double f = static_cast<double>(b) * df;
    if (f >= 1000.0 && f < 4000.0) mid_bins.push_back(b);
    if (f >= 40.0 && f < crossover_hz) low_bins.push_back(b);
    if (f >= crossover_hz && f < hi_top) high_bins.push_back(b);
    if (f >= 16000.0 && f < hf_top) hf_16_20_bins.push_back(b);
    if (f >= 20000.0 && f <= nyq + 1e-6) edge_bins.push_back(b);
  }

  RealFftT<double> fft(n_fft, 1);
  std::vector<double> fft_in(n_fft);
  std::vector<MpComplex<double>> fft_out(n_bins);

  double sum_sq = 0.0;
  std::uint64_t total_samples = 0;
  double peak_lin = 0.0;

  // Short-term 400 ms RMS / peak windows
  const std::size_t st_win_samples = std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(0.4 * sr)));
  double st_buf_sq = 0.0;
  std::size_t st_buf_cnt = 0;
  double st_cur_peak = 0.0;
  std::vector<double> st_rms_list;
  std::vector<double> st_peak_list;

  // Spectral flux & band energy histories
  bool has_prev_spec = false;
  std::vector<double> prev_log_low(low_bins.size(), 0.0);
  std::vector<double> prev_log_high(high_bins.size(), 0.0);
  std::vector<double> cur_log_low(low_bins.size(), 0.0);
  std::vector<double> cur_log_high(high_bins.size(), 0.0);
  std::vector<double> flux_low_list;
  std::vector<double> flux_high_list;

  double mid_e_sum = 0.0;
  std::vector<double> hf_16_20_frames;
  std::vector<double> edge_frames;
  std::size_t n_frames = 0;

  std::vector<double> mono_buf;
  mono_buf.reserve(65536 + n_fft);
  std::vector<std::vector<double>> chunk(C);
  constexpr std::size_t kChunkFrames = 65536;
  const double inv_c = 1.0 / static_cast<double>(C);

  while (true) {
    const std::size_t got = reader.read_frames(chunk, kChunkFrames);
    if (got == 0) break;

    const std::size_t mono_off = mono_buf.size();
    mono_buf.resize(mono_off + got);

    for (std::size_t i = 0; i < got; ++i) {
      double m = 0.0;
      double ch_sq = 0.0;
      for (std::size_t c = 0; c < C; ++c) {
        const double v = chunk[c][i];
        const double av = std::abs(v);
        if (av > peak_lin) peak_lin = av;
        ch_sq += v * v;
        m += v;
      }
      m *= inv_c;
      mono_buf[mono_off + i] = m;
      sum_sq += ch_sq * inv_c;

      st_buf_sq += m * m;
      const double am = std::abs(m);
      if (am > st_cur_peak) st_cur_peak = am;
      ++st_buf_cnt;
      if (st_buf_cnt >= st_win_samples) {
        st_rms_list.push_back(std::sqrt(st_buf_sq / static_cast<double>(st_buf_cnt)));
        st_peak_list.push_back(st_cur_peak);
        st_buf_sq = 0.0;
        st_buf_cnt = 0;
        st_cur_peak = 0.0;
      }
    }
    total_samples += got;

    std::size_t pos = 0;
    while (pos + n_fft <= mono_buf.size()) {
      for (std::size_t k = 0; k < n_fft; ++k) {
        fft_in[k] = mono_buf[pos + k] * win[k];
      }
      fft.forward(fft_in.data(), fft_out.data());

      if (!mid_bins.empty()) {
        double s = 0.0;
        for (std::size_t b : mid_bins) {
          s += fft_out[b].re * fft_out[b].re + fft_out[b].im * fft_out[b].im;
        }
        mid_e_sum += s / static_cast<double>(mid_bins.size());
      }
      if (!hf_16_20_bins.empty()) {
        double s = 0.0;
        for (std::size_t b : hf_16_20_bins) {
          s += fft_out[b].re * fft_out[b].re + fft_out[b].im * fft_out[b].im;
        }
        hf_16_20_frames.push_back(s / static_cast<double>(hf_16_20_bins.size()));
      }
      if (!edge_bins.empty()) {
        double s = 0.0;
        for (std::size_t b : edge_bins) {
          s += fft_out[b].re * fft_out[b].re + fft_out[b].im * fft_out[b].im;
        }
        edge_frames.push_back(s / static_cast<double>(edge_bins.size()));
      }

      for (std::size_t idx = 0; idx < low_bins.size(); ++idx) {
        const std::size_t b = low_bins[idx];
        const double mag = std::hypot(fft_out[b].re, fft_out[b].im);
        cur_log_low[idx] = std::log1p(mag * 10.0);
      }
      for (std::size_t idx = 0; idx < high_bins.size(); ++idx) {
        const std::size_t b = high_bins[idx];
        const double mag = std::hypot(fft_out[b].re, fft_out[b].im);
        cur_log_high[idx] = std::log1p(mag * 10.0);
      }

      if (has_prev_spec) {
        double fl = 0.0;
        if (!low_bins.empty()) {
          for (std::size_t idx = 0; idx < low_bins.size(); ++idx) {
            const double d = cur_log_low[idx] - prev_log_low[idx];
            if (d > 0.0) fl += d;
          }
          fl /= static_cast<double>(low_bins.size());
        }
        double fh = 0.0;
        if (!high_bins.empty()) {
          for (std::size_t idx = 0; idx < high_bins.size(); ++idx) {
            const double d = cur_log_high[idx] - prev_log_high[idx];
            if (d > 0.0) fh += d;
          }
          fh /= static_cast<double>(high_bins.size());
        }
        flux_low_list.push_back(fl);
        flux_high_list.push_back(fh);
      }
      prev_log_low.swap(cur_log_low);
      prev_log_high.swap(cur_log_high);
      has_prev_spec = true;
      ++n_frames;
      pos += hop;
    }

    if (pos > 0) {
      mono_buf.erase(mono_buf.begin(), mono_buf.begin() + static_cast<std::ptrdiff_t>(pos));
    }
  }

  if (total_samples == 0) {
    out.error = "no_audio_samples";
    return out;
  }

  out.valid = true;
  const double duration_min = std::max((static_cast<double>(total_samples) / static_cast<double>(sr)) / 60.0, 1e-6);
  const double rms_lin = std::sqrt(sum_sq / static_cast<double>(total_samples));
  out.rms_dbfs = 20.0 * std::log10(std::max(rms_lin, kEps));
  out.peak_dbfs = 20.0 * std::log10(std::max(peak_lin, kEps));
  out.crest_factor_db = out.peak_dbfs - out.rms_dbfs;

  // Dynamic range: 400 ms RMS p95 - p10 excluding near-silence < -70 dBFS
  std::vector<double> audible_db;
  audible_db.reserve(st_rms_list.size());
  for (double r : st_rms_list) {
    const double db = 20.0 * std::log10(std::max(r, kEps));
    if (db > -70.0) audible_db.push_back(db);
  }
  if (audible_db.size() >= 5) {
    std::sort(audible_db.begin(), audible_db.end());
    out.dynamic_range_p95_p10_db = percentile_sorted(audible_db, 95.0) - percentile_sorted(audible_db, 10.0);
  }

  // Peak density: 400 ms windows within 3 dB of track peak
  const double hot_thresh = peak_lin * std::pow(10.0, -3.0 / 20.0);
  std::size_t hot_windows = 0;
  for (double p : st_peak_list) {
    if (p >= hot_thresh) ++hot_windows;
  }
  out.near_peak_window_ratio_3db =
      static_cast<double>(hot_windows) / static_cast<double>(std::max<std::size_t>(1, st_peak_list.size()));
  out.near_peak_windows_per_min = static_cast<double>(hot_windows) / duration_min;

  // Band-wise transient asynchrony (low vs high spectral flux)
  if (flux_low_list.size() >= 10 && flux_low_list.size() == flux_high_list.size()) {
    out.has_band_transients = true;
    const AggStats al = compute_agg(flux_low_list);
    const AggStats ah = compute_agg(flux_high_list);
    const double med_l = percentile_copy(flux_low_list, 50.0);
    const double med_h = percentile_copy(flux_high_list, 50.0);
    const double tl = std::max(med_l + 2.5 * al.std_dev, 1e-6);
    const double th = std::max(med_h + 2.5 * ah.std_dev, 1e-6);

    std::size_t low_only = 0, high_only = 0, both = 0, n_any = 0;
    double cov = 0.0;
    for (std::size_t i = 0; i < flux_low_list.size(); ++i) {
      const bool lh = flux_low_list[i] > tl;
      const bool hh = flux_high_list[i] > th;
      if (lh || hh) ++n_any;
      if (lh && !hh) ++low_only;
      else if (hh && !lh) ++high_only;
      else if (lh && hh) ++both;
      cov += (flux_low_list[i] - al.mean) * (flux_high_list[i] - ah.mean);
    }
    const double denom_corr = static_cast<double>(flux_low_list.size()) * al.std_dev * ah.std_dev;
    out.low_high_flux_corr = (denom_corr > 0.0) ? std::clamp(cov / denom_corr, -1.0, 1.0) : 0.0;
    const double inv_any = 1.0 / static_cast<double>(std::max<std::size_t>(1, n_any));
    out.low_only_ratio = static_cast<double>(low_only) * inv_any;
    out.high_only_ratio = static_cast<double>(high_only) * inv_any;
    out.simultaneous_ratio = static_cast<double>(both) * inv_any;
    out.async_ratio = static_cast<double>(low_only + high_only) * inv_any;
  }

  // High-frequency & Nyquist-edge energy relative to 1-4 kHz mid-band
  const double mid_mean = mid_e_sum / static_cast<double>(std::max<std::size_t>(1, n_frames));
  if (!hf_16_20_frames.empty()) {
    out.has_hf_16_20 = true;
    const double hf_mean =
        std::accumulate(hf_16_20_frames.begin(), hf_16_20_frames.end(), 0.0) / static_cast<double>(hf_16_20_frames.size());
    const double hf_p10 = percentile_copy(hf_16_20_frames, 10.0);
    out.band_16k_20k_rel_mid_db = 10.0 * std::log10(std::max(hf_mean, kEps) / std::max(mid_mean, kEps));
    out.band_16k_20k_p10_floor_rel_mid_db = 10.0 * std::log10(std::max(hf_p10, kEps) / std::max(mid_mean, kEps));
  }
  if (!edge_frames.empty()) {
    out.has_edge_20k = true;
    const double ed_mean =
        std::accumulate(edge_frames.begin(), edge_frames.end(), 0.0) / static_cast<double>(edge_frames.size());
    const double ed_p95 = percentile_copy(edge_frames, 95.0);
    out.band_20k_nyquist_rel_mid_db = 10.0 * std::log10(std::max(ed_mean, kEps) / std::max(mid_mean, kEps));
    out.band_20k_nyquist_p95_rel_mid_db = 10.0 * std::log10(std::max(ed_p95, kEps) / std::max(mid_mean, kEps));
  }

  return out;
}

AlphaSummary summarize_alpha_track(const AlphaTrack& alpha, const AdaptiveDetectorDiagnostics* diag) {
  AlphaSummary out;
  if (alpha.values.empty() || alpha.in_rate <= 0 || alpha.hop_size == 0) return out;
  out.valid = true;

  const auto& a = alpha.values;
  const std::size_t n = a.size();
  const double hop_sec = static_cast<double>(alpha.hop_size) / static_cast<double>(alpha.in_rate);
  const double duration_sec =
      std::max((alpha.n_in > 0) ? (static_cast<double>(alpha.n_in) / static_cast<double>(alpha.in_rate))
                                : (static_cast<double>(n) * hop_sec),
               1e-6);
  const double duration_min = duration_sec / 60.0;

  out.hop_ms = hop_sec * 1000.0;
  std::size_t c_zero = 0, c_micro = 0, c_mid = 0, c_strong = 0;
  double sum = 0.0, mx = 0.0;
  for (double v : a) {
    if (v == 0.0) ++c_zero;
    else if (v < 0.1) ++c_micro;
    else if (v < 0.5) ++c_mid;
    else ++c_strong;
    sum += v;
    if (v > mx) mx = v;
  }
  const double inv_n = 1.0 / static_cast<double>(n);
  out.zero_ratio = static_cast<double>(c_zero) * inv_n;
  out.micro_ratio_0_to_0p1 = static_cast<double>(c_micro) * inv_n;
  out.mid_ratio_0p1_to_0p5 = static_cast<double>(c_mid) * inv_n;
  out.strong_ratio_ge_0p5 = static_cast<double>(c_strong) * inv_n;
  out.mean_alpha = sum * inv_n;
  out.p95_alpha = percentile_copy(a, 95.0);
  out.max_alpha = mx;

  const auto active_segs = extract_segments(a, 0.0, true);
  const auto strong_segs = extract_segments(a, 0.5, false);
  out.active_events_gt_0 = compute_event_stats(active_segs, hop_sec, duration_min);
  out.strong_events_ge_0p5 = compute_event_stats(strong_segs, hop_sec, duration_min);

  // Pick up to 5 well-spaced notable events for A/B listening timestamps
  struct RankedSeg {
    std::size_t s;
    std::size_t e;
    double peak;
    std::size_t peak_idx;
  };
  std::vector<RankedSeg> ranked;
  ranked.reserve(active_segs.size());
  for (const auto& [s, e] : active_segs) {
    double pk = -1.0;
    std::size_t pi = s;
    for (std::size_t i = s; i < e; ++i) {
      if (a[i] > pk) {
        pk = a[i];
        pi = i;
      }
    }
    ranked.push_back({s, e, pk, pi});
  }
  std::sort(ranked.begin(), ranked.end(), [](const RankedSeg& x, const RankedSeg& y) {
    if (x.peak != y.peak) return x.peak > y.peak;
    return (x.e - x.s) > (y.e - y.s);
  });

  const double min_sep_sec = std::max(5.0, duration_sec / 20.0);
  for (const auto& rs : ranked) {
    const std::int64_t sample_idx = alpha.first_sample + static_cast<std::int64_t>(rs.peak_idx * alpha.hop_size);
    const double t_sec = std::max(0.0, static_cast<double>(sample_idx) / static_cast<double>(alpha.in_rate));
    bool too_close = false;
    for (const auto& prev : out.notable_timestamps) {
      if (std::abs(t_sec - prev.time_sec) < min_sep_sec) {
        too_close = true;
        break;
      }
    }
    if (too_close) continue;
    out.notable_timestamps.push_back(
        {t_sec, fmt_mmss(t_sec), rs.peak, static_cast<double>(rs.e - rs.s) * hop_sec * 1000.0});
    if (out.notable_timestamps.size() >= 5) break;
  }
  std::sort(out.notable_timestamps.begin(), out.notable_timestamps.end(),
            [](const NotableTimestamp& x, const NotableTimestamp& y) { return x.time_sec < y.time_sec; });

  if (alpha.multiband && !alpha.values_low.empty() && !alpha.values_high.empty()) {
    out.multiband = true;
    out.crossover_hz = alpha.crossover_hz;
    out.low_band = compute_band_brief(alpha.values_low, hop_sec, duration_min);
    out.high_band = compute_band_brief(alpha.values_high, hop_sec, duration_min);
  }

  if (diag && diag->track_hops > 0) {
    out.has_diagnostics = true;
    out.diagnostics = *diag;
  }

  return out;
}

void write_profile_analysis_json(const Config& cfg, const std::string& input_str,
                                 const std::vector<TrackProfileEntry>& tracks, std::ostream& out) {
  std::vector<double> zeros, micros, strong_epm, crests, drs, asyncs, edges;
  std::size_t pcm_cnt = 0, dsd_cnt = 0;
  for (const auto& tr : tracks) {
    if (tr.is_dsd) {
      ++dsd_cnt;
    } else {
      ++pcm_cnt;
    }
    if (tr.alpha && tr.alpha->valid) {
      zeros.push_back(tr.alpha->zero_ratio);
      micros.push_back(tr.alpha->micro_ratio_0_to_0p1);
      strong_epm.push_back(tr.alpha->strong_events_ge_0p5.per_min);
    }
    if (tr.audio && tr.audio->valid) {
      crests.push_back(tr.audio->crest_factor_db);
      drs.push_back(tr.audio->dynamic_range_p95_p10_db);
      if (tr.audio->has_band_transients) asyncs.push_back(tr.audio->async_ratio);
      if (tr.audio->has_edge_20k) edges.push_back(tr.audio->band_20k_nyquist_rel_mid_db);
    }
  }

  const AggStats agg_zero = compute_agg(zeros);
  const AggStats agg_micro = compute_agg(micros);
  const AggStats agg_strong = compute_agg(strong_epm);
  const AggStats agg_crest = compute_agg(crests);
  const AggStats agg_dr = compute_agg(drs);
  const AggStats agg_async = compute_agg(asyncs);
  const AggStats agg_edge = compute_agg(edges);

  std::string consistency = "single_track";
  if (pcm_cnt > 1) {
    const double crest_std = (crests.size() > 1) ? agg_crest.std_dev : 0.0;
    const double zero_std = (zeros.size() > 1) ? agg_zero.std_dev : 0.0;
    consistency = (crest_std < 3.0 && zero_std < 0.15) ? "uniform" : "mixed";
  }

  out << "{\n";
  out << "  \"schema_version\": 2,\n";
  out << "  \"source\": \"upsampler_native\",\n";
  out << "  \"input\": " << jstr(input_str) << ",\n";
  out << "  \"config\": {\n";
  out << "    \"adaptive_mode\": " << jstr(cfg.adaptive_mode) << ",\n";
  out << "    \"multiband\": " << (cfg.adaptive.multiband ? "true" : "false") << ",\n";
  out << "    \"crossover_hz\": " << jnum(cfg.adaptive.crossover_hz, 1) << ",\n";
  out << "    \"pre_attack_ms\": " << jnum(cfg.adaptive.pre_attack_ms, 2) << ",\n";
  out << "    \"release_ms\": " << jnum(cfg.adaptive.release_ms, 2) << ",\n";
  out << "    \"smooth_hz\": " << jnum(cfg.adaptive.smooth_hz, 1) << ",\n";
  out << "    \"gapless\": " << (cfg.gapless ? "true" : "false") << "\n";
  out << "  },\n";

  out << "  \"album_summary\": {\n";
  out << "    \"track_count\": " << tracks.size() << ",\n";
  out << "    \"analyzed_pcm_tracks\": " << pcm_cnt << ",\n";
  out << "    \"skipped_dsd_tracks\": " << dsd_cnt << ",\n";
  out << "    \"album_consistency\": " << jstr(consistency) << ",\n";
  out << "    \"alpha_zero_ratio\": "; write_agg(out, agg_zero); out << ",\n";
  out << "    \"alpha_micro_ratio\": "; write_agg(out, agg_micro); out << ",\n";
  out << "    \"strong_events_per_min\": "; write_agg(out, agg_strong); out << ",\n";
  out << "    \"crest_factor_db\": "; write_agg(out, agg_crest); out << ",\n";
  out << "    \"dynamic_range_p95_p10_db\": "; write_agg(out, agg_dr); out << ",\n";
  out << "    \"low_high_async_ratio\": "; write_agg(out, agg_async); out << ",\n";
  out << "    \"edge_20k_nyquist_rel_mid_db\": "; write_agg(out, agg_edge); out << "\n";
  out << "  },\n";

  out << "  \"tracks\": [\n";
  for (std::size_t i = 0; i < tracks.size(); ++i) {
    const auto& tr = tracks[i];
    out << "    {\n";
    out << "      \"index\": " << tr.index << ",\n";
    out << "      \"meta\": {\n";
    out << "        \"filename\": " << jstr(tr.filename) << ",\n";
    out << "        \"sample_rate\": " << tr.sample_rate << ",\n";
    out << "        \"channels\": " << tr.channels << ",\n";
    out << "        \"frames\": " << tr.frames << ",\n";
    out << "        \"duration_sec\": " << jnum(tr.duration_sec, 2) << ",\n";
    out << "        \"is_dsd\": " << (tr.is_dsd ? "true" : "false") << ",\n";
    out << "        \"tags\": {\n";
    out << "          \"artist\": " << jstr(tr.artist) << ",\n";
    out << "          \"album\": " << jstr(tr.album) << ",\n";
    out << "          \"title\": " << jstr(tr.title) << ",\n";
    out << "          \"genre\": " << jstr(tr.genre) << ",\n";
    out << "          \"date\": " << jstr(tr.date) << "\n";
    out << "        }\n";
    out << "      }";

    if (!tr.skipped_reason.empty()) {
      out << ",\n      \"skipped_reason\": " << jstr(tr.skipped_reason);
    }

    if (tr.audio && tr.audio->valid) {
      const auto& au = *tr.audio;
      out << ",\n      \"audio\": {\n";
      out << "        \"rms_dbfs\": " << jnum(au.rms_dbfs, 2) << ",\n";
      out << "        \"peak_dbfs\": " << jnum(au.peak_dbfs, 2) << ",\n";
      out << "        \"crest_factor_db\": " << jnum(au.crest_factor_db, 2) << ",\n";
      out << "        \"dynamic_range_p95_p10_db\": " << jnum(au.dynamic_range_p95_p10_db, 2) << ",\n";
      out << "        \"near_peak_window_ratio_3db\": " << jnum(au.near_peak_window_ratio_3db, 4) << ",\n";
      out << "        \"near_peak_windows_per_min\": " << jnum(au.near_peak_windows_per_min, 2) << ",\n";
      out << "        \"band_transients\": {\n";
      out << "          \"crossover_hz\": " << jnum(au.crossover_hz, 1);
      if (au.has_band_transients) {
        out << ",\n          \"low_high_flux_corr\": " << jnum(au.low_high_flux_corr, 3)
            << ",\n          \"low_only_ratio\": " << jnum(au.low_only_ratio, 3)
            << ",\n          \"high_only_ratio\": " << jnum(au.high_only_ratio, 3)
            << ",\n          \"simultaneous_ratio\": " << jnum(au.simultaneous_ratio, 3)
            << ",\n          \"async_ratio\": " << jnum(au.async_ratio, 3);
      }
      out << "\n        },\n";
      out << "        \"high_frequency_profile\": {";
      bool hf_first = true;
      if (au.has_hf_16_20) {
        out << "\n          \"band_16k_20k_rel_mid_db\": " << jnum(au.band_16k_20k_rel_mid_db, 1)
            << ",\n          \"band_16k_20k_p10_floor_rel_mid_db\": " << jnum(au.band_16k_20k_p10_floor_rel_mid_db, 1);
        hf_first = false;
      }
      if (au.has_edge_20k) {
        if (!hf_first) out << ",";
        out << "\n          \"band_20k_nyquist_rel_mid_db\": " << jnum(au.band_20k_nyquist_rel_mid_db, 1)
            << ",\n          \"band_20k_nyquist_p95_rel_mid_db\": " << jnum(au.band_20k_nyquist_p95_rel_mid_db, 1);
        hf_first = false;
      }
      if (!hf_first) out << "\n        ";
      out << "}\n";
      out << "      }";
    }

    if (tr.alpha && tr.alpha->valid) {
      const auto& al = *tr.alpha;
      out << ",\n      \"alpha\": {\n";
      out << "        \"hop_ms\": " << jnum(al.hop_ms, 3) << ",\n";
      out << "        \"zero_ratio\": " << jnum(al.zero_ratio, 4) << ",\n";
      out << "        \"micro_ratio_0_to_0p1\": " << jnum(al.micro_ratio_0_to_0p1, 4) << ",\n";
      out << "        \"mid_ratio_0p1_to_0p5\": " << jnum(al.mid_ratio_0p1_to_0p5, 4) << ",\n";
      out << "        \"strong_ratio_ge_0p5\": " << jnum(al.strong_ratio_ge_0p5, 4) << ",\n";
      out << "        \"mean_alpha\": " << jnum(al.mean_alpha, 4) << ",\n";
      out << "        \"p95_alpha\": " << jnum(al.p95_alpha, 4) << ",\n";
      out << "        \"max_alpha\": " << jnum(al.max_alpha, 4) << ",\n";
      out << "        \"active_events_gt_0\": ";
      write_event_stats_json(out, al.active_events_gt_0, "        ");
      out << ",\n";
      out << "        \"strong_events_ge_0p5\": ";
      write_event_stats_json(out, al.strong_events_ge_0p5, "        ");
      out << ",\n";

      out << "        \"notable_timestamps\": [";
      if (!al.notable_timestamps.empty()) {
        out << "\n";
        for (std::size_t k = 0; k < al.notable_timestamps.size(); ++k) {
          const auto& nt = al.notable_timestamps[k];
          out << "          { \"time_sec\": " << jnum(nt.time_sec, 2)
              << ", \"time_mmss\": " << jstr(nt.time_mmss)
              << ", \"peak_alpha\": " << jnum(nt.peak_alpha, 3)
              << ", \"duration_ms\": " << jnum(nt.duration_ms, 1) << " }";
          if (k + 1 < al.notable_timestamps.size()) out << ",";
          out << "\n";
        }
        out << "        ";
      }
      out << "]";

      if (al.multiband) {
        out << ",\n        \"multiband_alpha\": {\n"
            << "          \"crossover_hz\": " << jnum(al.crossover_hz, 1) << ",\n"
            << "          \"low\": { \"zero_ratio\": " << jnum(al.low_band.zero_ratio, 4)
            << ", \"strong_ratio_ge_0p5\": " << jnum(al.low_band.strong_ratio_ge_0p5, 4)
            << ", \"mean_alpha\": " << jnum(al.low_band.mean_alpha, 4)
            << ", \"max_alpha\": " << jnum(al.low_band.max_alpha, 4)
            << ", \"strong_events_per_min\": " << jnum(al.low_band.strong_events_per_min, 2) << " },\n"
            << "          \"high\": { \"zero_ratio\": " << jnum(al.high_band.zero_ratio, 4)
            << ", \"strong_ratio_ge_0p5\": " << jnum(al.high_band.strong_ratio_ge_0p5, 4)
            << ", \"mean_alpha\": " << jnum(al.high_band.mean_alpha, 4)
            << ", \"max_alpha\": " << jnum(al.high_band.max_alpha, 4)
            << ", \"strong_events_per_min\": " << jnum(al.high_band.strong_events_per_min, 2) << " }\n"
            << "        }";
      }

      if (al.has_diagnostics) {
        const auto& d = al.diagnostics;
        out << ",\n        \"detector_diagnostics\": {\n"
            << "          \"flux_gate_pass_ratio\": " << jnum(d.flux_gate_pass_ratio, 4) << ",\n"
            << "          \"jump_gate_pass_ratio\": " << jnum(d.jump_gate_pass_ratio, 4) << ",\n"
            << "          \"coherence_gate_pass_ratio\": " << jnum(d.coherence_gate_pass_ratio, 4) << ",\n"
            << "          \"all_gates_pass_ratio\": " << jnum(d.all_gates_pass_ratio, 4) << ",\n"
            << "          \"flux_blocked_by_jump_ratio\": " << jnum(d.flux_blocked_by_jump_ratio, 4) << ",\n"
            << "          \"flux_blocked_by_coherence_ratio\": " << jnum(d.flux_blocked_by_coherence_ratio, 4) << ",\n"
            << "          \"subband_active_ratios\": [\n";
        for (std::size_t b = 0; b < 8; ++b) {
          out << "            { \"band\": " << b
              << ", \"lo_hz\": " << jnum(d.subbands[b].lo_hz, 1)
              << ", \"hi_hz\": " << jnum(d.subbands[b].hi_hz, 1)
              << ", \"active_ratio\": " << jnum(d.subbands[b].active_ratio, 4) << " }";
          if (b + 1 < 8) out << ",";
          out << "\n";
        }
        out << "          ]\n";
        out << "        }";
      }

      out << "\n      }";
    }

    out << "\n    }";
    if (i + 1 < tracks.size()) out << ",";
    out << "\n";
  }
  out << "  ]\n";
  out << "}\n";
}

}  // namespace up
