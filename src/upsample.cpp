#include "upsample.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "fir_engine.h"
#include "upols_backend.h"
#include "util.h"

namespace up {

namespace {
constexpr std::size_t kMinTargetFft = std::size_t(1) << 20;  // 2^20 = 1,048,576 points
constexpr std::size_t kFftCap = std::size_t(1) << 40;        // 1T points safety ceiling
// Auto-switch from OverlapSaveBackend to PolyphaseUpolsBackend when single-FFT
// Overlap-Save would require N_fft >= 8*M > 16,777,216 (M > 2,097,152 ->
// tap_length > 1,048,576 at 4x, > 524,288 at 8x, > 262,144 at 16x).
constexpr std::size_t kUpolsAutoMaxM = std::size_t(1) << 21;  // 2,097,152
}  // namespace

std::size_t output_storage_bytes_for(const Config& cfg) {
  if (cfg.output_format == "wav" && cfg.sample_format == "float" && cfg.bit_depth == 64) return 8;
  return 4;  // int32 / float32 interleaved buffer (flac, wav int/f32, wv int/f32)
}

Precision parse_precision(const std::string& s) {
  if (s == "double") return Precision::Double;
  if (s == "dd107") return Precision::Dd107;
  if (s == "fp128") return Precision::Fp128;
  if (s == "fp256") return Precision::Fp256;
  throw std::runtime_error("unsupported precision: " + s);
}

std::size_t scalar_bytes(Precision p) {
  switch (p) {
    case Precision::Double: return sizeof(double);
    case Precision::Dd107:  return sizeof(dd);
    case Precision::Fp128:  return sizeof(fp128);
    case Precision::Fp256:  return sizeof(fp256);
  }
  return sizeof(double);
}

std::size_t bytes_per_fft_point(Precision p) {
  // RealFftT<T> (all precisions): tw(0.5*S) + buf_a(1*S) + buf_b(1*S) + kern(1*S) = 3.5 * S bytes/pt
  return (7 * scalar_bytes(p)) / 2;
}

FftChoice choose_fft(std::size_t S, std::size_t half, Precision /*prec*/, std::size_t L,
                     std::size_t fft_size_override) {
  auto next_sz = [&](std::size_t n) { return next_fast_size_mult4(n); };

  const std::size_t min_valid = sat_add(sat_mul(2, half), std::max<std::size_t>(1, L));

  FftChoice c;
  if (fft_size_override > 0) {
    const std::size_t ov = next_sz(fft_size_override);
    if (ov < min_valid || ov > kFftCap) {
      throw std::runtime_error(
          "FFT size override does not satisfy overlap-save constraint (N_fft >= 2*M + L)");
    }
    const std::size_t nw = next_sz(S);
    if (nw <= ov) {
      c.chunked = false;
      c.nfft = nw;
    } else {
      c.chunked = true;
      c.nfft = ov;
    }
    return c;
  }

  // Phase 2a: production path ALWAYS uses OverlapSaveBackend with deterministic N_fft = max(2^20, next_smooth(8*M)).
  const std::size_t n_target = std::max(kMinTargetFft, next_sz(sat_mul(8, half)));
  c.chunked = true;
  c.nfft = n_target;
  if (c.nfft < min_valid || c.nfft > kFftCap) {
    throw std::runtime_error(
        "FFT size does not satisfy overlap-save constraint (N_fft >= 2*M + L)");
  }
  return c;
}

int target_rate_for(const Config& cfg, int rate) {
  if (rate <= 0) throw std::runtime_error("invalid sample rate");
  if (44100 % rate == 0 || rate % 44100 == 0) return cfg.target_rate_44k;
  if (48000 % rate == 0 || rate % 48000 == 0) return cfg.target_rate_48k;
  throw std::runtime_error("unsupported sample rate family: " + std::to_string(rate));
}

UpsamplePlan plan_upsample(const Config& cfg, int rate, std::size_t n_in, int ch,
                           std::size_t fft_size_override, bool force_upols) {
  if (cfg.tap_length < 0 || (cfg.tap_length > 0 && cfg.tap_length < 3)) {
    throw std::runtime_error(
        "tap_length must be 0 (full-track length) or an integer >= 3 (input-rate equivalent; default: 16384)");
  }

  UpsamplePlan p;
  p.precision = parse_precision(cfg.precision);
  const std::size_t bpp = bytes_per_fft_point(p.precision);
  const std::size_t out_elem = scalar_bytes(p.precision);
  const std::size_t pcm_elem = output_storage_bytes_for(cfg);
  const std::size_t C = static_cast<std::size_t>(std::max(ch, 1));

  p.in_rate = rate;
  p.n_in = n_in;
  p.channels = ch;
  p.out_rate = target_rate_for(cfg, rate);
  if (rate == p.out_rate || (rate > p.out_rate && !cfg.allow_downsample)) {
    p.skip = true;
    p.is_downsample = false;
    p.out_rate = rate;
    p.chunked = true;
    p.chunk_out_frames = std::min<std::size_t>(std::max<std::size_t>(n_in, 1), std::size_t(1) << 18);
    p.chunk_count = n_in > 0 ? (n_in + p.chunk_out_frames - 1) / p.chunk_out_frames : 0;
    p.estimated_dsp_bytes = sat_mul(sat_add(out_elem, pcm_elem), sat_mul(p.chunk_out_frames, C));
    // Streaming input chunk buffer (independent of track duration!)
    const std::size_t in_chunk_bytes = sat_mul(8, sat_mul(p.chunk_out_frames, C));
    p.estimated_bytes = sat_add(in_chunk_bytes, p.estimated_dsp_bytes);
    return p;
  }

  // Opt-in integer-ratio PCM downsampling (e.g. 384 -> 192 kHz, 352.8 -> 176.4 kHz, 768 -> 192 kHz):
  // Single-stage zero-phase anti-aliasing LPF at input rate (L = 1, gain = 1.0) followed by decimation by D.
  if (rate > p.out_rate) {
    if (rate % p.out_rate != 0)
      throw std::runtime_error("non-integer downsampling ratio " + std::to_string(rate) + " -> " +
                               std::to_string(p.out_rate));
    p.skip = false;
    p.is_downsample = true;
    p.is_adaptive = false;  // adaptive dual-FIR is upsampling-only; downsampling uses zero-phase AA LPF
    p.L = 1;
    p.D = rate / p.out_rate;
    const std::size_t D = static_cast<std::size_t>(p.D);
    const std::size_t n_out = (n_in == 0) ? 0 : ((n_in + D - 1) / D);

    // Output-rate equivalent half-length R, scaled to input-rate half-length M = D * R.
    const std::size_t R = (cfg.tap_length == 0)
                              ? std::max<std::size_t>(1, n_out)
                              : std::max<std::size_t>(1, static_cast<std::size_t>(cfg.tap_length / 2));
    const std::size_t M = sat_mul(R, D);
    constexpr std::size_t kMaxInt64AsSize =
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max() / 2 - 2);
    if (M > kMaxInt64AsSize) {
      throw std::runtime_error("requested tap_length overflows 64-bit downsample tap index");
    }

    const std::size_t ext_in = sat_add(n_in, sat_mul(2, M));
    const FftChoice fc = choose_fft(ext_in, M, p.precision, /*L=*/1, fft_size_override);
    const std::size_t off = sat_mul(2, M);
    const std::size_t b_eff_in = fc.chunked ? (((fc.nfft - off) / D) * D) : n_in;
    if (fc.chunked && b_eff_in == 0) {
      throw std::runtime_error("FFT size too small for downsampling factor D=" + std::to_string(p.D));
    }
    const std::size_t b_eff_out = fc.chunked ? (b_eff_in / D) : n_out;
    const std::size_t n_chunks = (n_out > 0 && b_eff_out > 0) ? (n_out + b_eff_out - 1) / b_eff_out : 0;

    // Constant output/DSP working RAM:
    //   FFT workspace (bpp * N_fft) + 1-channel input-rate filtered buffer (out_elem * b_eff_in)
    //   + synchronized decimated chunk planar T buffer (out_elem * b_eff_out * C)
    //   + chunk interleaved output buffer (pcm_elem * b_eff_out * C) + gapless halos (16 * M * C).
    std::size_t dsp_bytes = sat_mul(bpp, fc.nfft);
    dsp_bytes = sat_add(dsp_bytes, sat_mul(out_elem, b_eff_in));
    dsp_bytes = sat_add(dsp_bytes, sat_mul(out_elem, sat_mul(b_eff_out, C)));
    dsp_bytes = sat_add(dsp_bytes, sat_mul(pcm_elem, sat_mul(b_eff_out, C)));
    dsp_bytes = sat_add(dsp_bytes, sat_mul(16, sat_mul(M, C)));

    const std::size_t win_in_est = sat_add(b_eff_in, sat_mul(2, M));
    const std::size_t in_bytes = sat_add(sat_mul(8, sat_mul(win_in_est, C)), sat_mul(8, win_in_est));

    p.backend = "overlap_save";
    p.H = static_cast<std::int64_t>(M);
    p.taps = static_cast<std::int64_t>(2 * M + 1);
    p.chunked = fc.chunked;
    p.nfft = fc.nfft;
    p.upols_partitions = 0;
    p.upols_block_in = 0;
    p.chunk_out_frames = b_eff_out;
    p.chunk_count = n_chunks;
    p.estimated_dsp_bytes = dsp_bytes;
    p.estimated_bytes = sat_add(in_bytes, dsp_bytes);

    // Zero-phase anti-aliasing LPF at input rate Fi = rate, stopband at target Nyquist nyq_out = out_rate / 2.
    const double Fi = static_cast<double>(rate);
    const double nyq_out = static_cast<double>(p.out_rate) / 2.0;
    const double dk = (cfg.stopband_db - 7.95) / (14.36 * static_cast<double>(2 * M)) * Fi;
    double delta = dk;
    if (cfg.filter_profile == "apodizing") {
      delta = std::max(dk, nyq_out * (1.0 - 20000.0 / 22050.0));
    }
    if (delta >= 0.5 * nyq_out) {
      throw std::runtime_error("filter too short for the requested stopband attenuation");
    }
    p.kernel.half = static_cast<std::int64_t>(M);
    p.kernel.fc = (nyq_out - 0.5 * delta) / Fi;
    p.kernel.beta = kaiser_beta(cfg.stopband_db);
    p.kernel.gain = 1.0;
    if (p.kernel.half <= kDpssAutoMaxHalf) {
      p.kernel.window = WindowType::Dpss;
      p.kernel.dpss_bandwidth = 0.5 * delta / Fi;
    } else {
      p.kernel.window = WindowType::Kaiser;
    }
    return p;
  }
  if (p.out_rate % rate != 0)
    throw std::runtime_error("non-integer upsampling ratio " + std::to_string(rate) + " -> " +
                             std::to_string(p.out_rate));
  p.skip = false;
  p.L = p.out_rate / rate;
  const std::size_t L = static_cast<std::size_t>(p.L);
  const std::size_t n_out = sat_mul(n_in, L);

  // V2 input-rate equivalent tap_length (or adaptive stat_poly_taps override):
  //   R = floor(tap_length / 2), M = L * R, N_tap,out = 2 * M + 1.
  std::size_t R = 0;
  std::size_t M = 0;
  if (cfg.filter_profile == "adaptive") {
    p.is_adaptive = true;
    p.adaptive_spec = design_adaptive_filters(cfg, rate, p.L);
    R = static_cast<std::size_t>(p.adaptive_spec.R_stat);
    M = static_cast<std::size_t>(p.adaptive_spec.stat_kernel.half);
  } else if (cfg.tap_length == 0) {
    // Step 2: per-track full-coverage tap length (tap_in = 2*n_in, R = n_in, output taps = 2*L*n_in + 1).
    R = std::max<std::size_t>(1, n_in);
    M = sat_mul(R, L);
  } else {
    R = std::max<std::size_t>(1, static_cast<std::size_t>(cfg.tap_length / 2));
    M = sat_mul(R, L);
  }
  constexpr std::size_t kMaxInt64AsSize = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max() / 2 - 2);
  if (M > kMaxInt64AsSize) {
    throw std::runtime_error("requested tap_length overflows 64-bit output tap index");
  }

  const bool use_upols = !p.is_adaptive && fft_size_override == 0 && (force_upols || M > kUpolsAutoMaxM);
  if (use_upols) {
    const std::size_t P = choose_upols_partitions(R);
    const std::size_t n_poly = sat_add(sat_mul(2, R), 1);
    const std::size_t b_in = (n_poly + P - 1) / P;
    const std::size_t nfft_in = upols_fft_size(R, P, p.precision == Precision::Double);
    const std::size_t nbins = nfft_in / 2 + 1;
    const std::size_t b_eff = sat_mul(b_in, L);
    const std::size_t n_chunks = (n_out > 0 && b_eff > 0) ? (n_out + b_eff - 1) / b_eff : 0;

    // Polyphase UPOLS constant working RAM (independent of track duration):
    //   H_spec (2*out_elem * L * P * nbins) + per-channel FDL (2*out_elem * C * P * nbins)
    //   + FFT workspace (bpp * nfft_in + 3*out_elem * nfft_in)
    //   + synchronized chunk buffers ((out_elem + pcm_elem) * b_eff * C) + halos (16 * R * C)
    const std::size_t h_spec_bytes = sat_mul(sat_mul(2, out_elem), sat_mul(sat_mul(L, P), nbins));
    const std::size_t fdl_bytes = sat_mul(sat_mul(2, out_elem), sat_mul(sat_mul(C, P), nbins));
    const std::size_t fft_work_bytes = sat_add(sat_mul(bpp, nfft_in), sat_mul(sat_mul(3, out_elem), nfft_in));
    const std::size_t chunk_buf_bytes = sat_mul(sat_add(out_elem, pcm_elem), sat_mul(b_eff, C));
    const std::size_t halo_bytes = sat_mul(16, sat_mul(R, C));
    std::size_t dsp_bytes = sat_add(h_spec_bytes, fdl_bytes);
    dsp_bytes = sat_add(dsp_bytes, fft_work_bytes);
    dsp_bytes = sat_add(dsp_bytes, chunk_buf_bytes);
    dsp_bytes = sat_add(dsp_bytes, halo_bytes);

    const std::size_t win_in_est = sat_add(b_in, sat_mul(2, R));
    const std::size_t in_bytes =
        sat_add(sat_mul(8, sat_mul(win_in_est, C)), sat_mul(8, win_in_est));

    p.backend = "polyphase_upols";
    p.H = static_cast<std::int64_t>(R);
    p.taps = static_cast<std::int64_t>(2 * M + 1);
    p.chunked = true;
    p.nfft = nfft_in;
    p.upols_partitions = P;
    p.upols_block_in = b_in;
    p.chunk_out_frames = b_eff;
    p.chunk_count = n_chunks;
    p.estimated_dsp_bytes = dsp_bytes;
    p.estimated_bytes = sat_add(in_bytes, dsp_bytes);
  } else {
    const std::size_t ext_out = sat_mul(sat_add(n_in, sat_mul(2, R)), L);
    const FftChoice fc = choose_fft(ext_out, M, p.precision, L, fft_size_override);

    // L-multiple phase-aligned effective output chunk size: B_eff = floor((N_fft - 2*M) / L) * L
    const std::size_t off = sat_mul(2, M);
    const std::size_t b_eff = fc.chunked ? (((fc.nfft - off) / L) * L) : n_out;
    const std::size_t n_chunks = (n_out > 0 && b_eff > 0) ? (n_out + b_eff - 1) / b_eff : 0;

    // Phase 2a constant output-side DSP working RAM (independent of track duration!):
    //   FFT workspace (bpp * N_fft) + synchronized chunk planar T buffer (out_elem * B_eff * C)
    //   + chunk interleaved output buffer (pcm_elem * B_eff * C) + gapless halos (16 * R * C)
    //   + adaptive H_trans 1-channel chunk buffer (out_elem * B_eff) when adaptive is active.
    std::size_t dsp_bytes = sat_mul(bpp, fc.nfft);
    dsp_bytes = sat_add(dsp_bytes, sat_mul(out_elem, sat_mul(b_eff, C)));
    dsp_bytes = sat_add(dsp_bytes, sat_mul(pcm_elem, sat_mul(b_eff, C)));
    dsp_bytes = sat_add(dsp_bytes, sat_mul(16, sat_mul(R, C)));
    if (p.is_adaptive) {
      dsp_bytes = sat_add(dsp_bytes, sat_mul(out_elem, b_eff));
      if (cfg.adaptive.multiband) {
        // 2-band PR crossover temporary buffers: y_low_stat + y_low_trans + y_high_trans (1 channel each)
        dsp_bytes = sat_add(dsp_bytes, sat_mul(sat_mul(3, out_elem), b_eff));
      }
    }

    // Phase 2 ext: Streaming input-side sliding window RAM (independent of track duration!):
    //   ring buffer (8 * (Q_eff + 2*R) * C) + 1-channel working slice (8 * (Q_eff + 2*R)).
    const std::size_t q_eff_est = b_eff / L;
    const std::size_t win_in_est = sat_add(q_eff_est, sat_mul(2, R));
    const std::size_t in_bytes =
        sat_add(sat_mul(8, sat_mul(win_in_est, C)), sat_mul(8, win_in_est));

    p.backend = "overlap_save";
    p.H = static_cast<std::int64_t>(R);
    p.taps = static_cast<std::int64_t>(2 * M + 1);
    p.chunked = fc.chunked;
    p.nfft = fc.nfft;
    p.upols_partitions = 0;
    p.upols_block_in = 0;
    p.chunk_out_frames = b_eff;
    p.chunk_count = n_chunks;
    p.estimated_dsp_bytes = dsp_bytes;
    p.estimated_bytes = sat_add(in_bytes, dsp_bytes);
  }

  if (p.is_adaptive) {
    p.kernel = p.adaptive_spec.stat_kernel;
    return p;
  }

  // Filter design: stopband starts at the input Nyquist; transition width is set by the
  // filter length (linear_sharp) or at least ~2 kHz-equivalent (apodizing).
  // Because M = L * R and Fo = L * rate, dk = (A - 7.95) / (28.72 * R) * rate is strictly
  // invariant across upsampling ratios L in {2, 4, 8, 16}.
  const double Fo = p.out_rate;
  const double nyq = rate / 2.0;
  const double dk = (cfg.stopband_db - 7.95) / (14.36 * static_cast<double>(2 * M)) * Fo;
  double delta = dk;
  if (cfg.filter_profile == "apodizing") delta = std::max(dk, nyq * (1.0 - 20000.0 / 22050.0));
  if (delta >= 0.5 * nyq)
    throw std::runtime_error("filter too short for the requested stopband attenuation");
  p.kernel.half = static_cast<std::int64_t>(M);
  p.kernel.fc = (nyq - 0.5 * delta) / Fo;
  p.kernel.beta = kaiser_beta(cfg.stopband_db);
  p.kernel.gain = static_cast<double>(p.L);
  if (p.kernel.half <= kDpssAutoMaxHalf) {
    p.kernel.window = WindowType::Dpss;
    p.kernel.dpss_bandwidth = 0.5 * delta / Fo;
  } else {
    p.kernel.window = WindowType::Kaiser;
  }
  return p;
}

template <class T>
std::size_t run_upsample_t(const Config& cfg, const UpsamplePlan& plan,
                           const std::vector<std::vector<double>>& chans, const Halo* halo,
                           const ChannelSinkT<T>& sink, const ChannelProgressCb& progress) {
  using MT = MpTraits<T>;
  const std::size_t n = plan.n_in;
  const int total_ch = static_cast<int>(chans.size());
  if (plan.skip) {
    std::vector<T> out(n);
    for (std::size_t c = 0; c < chans.size(); ++c) {
      for (std::size_t i = 0; i < n; ++i) out[i] = MT::from_double(chans[c][i]);
      sink(static_cast<int>(c), out.data(), n);
      if (progress) progress(static_cast<int>(c), total_ch, 1, 1);
    }
    return 0;
  }
  const std::size_t H = static_cast<std::size_t>(plan.H);
  const std::size_t nExt = n + 2 * H;
  const std::size_t nFilt = plan.is_downsample ? n : (n * static_cast<std::size_t>(plan.L));
  MpFirEngine<T> eng(plan.kernel, plan.L, nExt, nFilt, plan.chunked, plan.nfft, cfg.threads);
  std::vector<double> ext(nExt);
  std::vector<T> out(nFilt);
  std::vector<T> dec;
  const std::size_t D = static_cast<std::size_t>(plan.D > 0 ? plan.D : 1);
  const std::size_t nOut = plan.out_frames();
  if (plan.is_downsample) dec.resize(nOut);
  std::size_t blocks = 0;
  for (std::size_t c = 0; c < chans.size(); ++c) {
    std::fill(ext.begin(), ext.end(), 0.0);
    if (halo && c < halo->left.size()) {
      const auto& l = halo->left[c];
      const std::size_t take = std::min(l.size(), H);
      std::copy(l.end() - static_cast<std::ptrdiff_t>(take), l.end(),
                ext.begin() + static_cast<std::ptrdiff_t>(H - take));
    }
    std::copy(chans[c].begin(), chans[c].begin() + static_cast<std::ptrdiff_t>(n),
              ext.begin() + static_cast<std::ptrdiff_t>(H));
    if (halo && c < halo->right.size()) {
      const auto& r = halo->right[c];
      const std::size_t take = std::min(r.size(), H);
      std::copy(r.begin(), r.begin() + static_cast<std::ptrdiff_t>(take),
                ext.begin() + static_cast<std::ptrdiff_t>(H + n));
    }
    eng.run(ext.data(), out.data(),
            progress ? FirEngine::BlockProgressCb([&](std::size_t done, std::size_t total) {
              progress(static_cast<int>(c), total_ch, done, total);
            })
                     : FirEngine::BlockProgressCb{});
    blocks = eng.chunk_count();
    if (plan.is_downsample) {
      for (std::size_t k = 0; k < nOut; ++k) dec[k] = out[k * D];
      sink(static_cast<int>(c), dec.data(), nOut);
    } else {
      sink(static_cast<int>(c), out.data(), nFilt);
    }
  }
  return blocks;
}

template std::size_t run_upsample_t<dd>(const Config&, const UpsamplePlan&,
                                        const std::vector<std::vector<double>>&, const Halo*,
                                        const ChannelSinkT<dd>&, const ChannelProgressCb&);
template std::size_t run_upsample_t<fp128>(const Config&, const UpsamplePlan&,
                                           const std::vector<std::vector<double>>&, const Halo*,
                                           const ChannelSinkT<fp128>&, const ChannelProgressCb&);
template std::size_t run_upsample_t<fp256>(const Config&, const UpsamplePlan&,
                                           const std::vector<std::vector<double>>&, const Halo*,
                                           const ChannelSinkT<fp256>&, const ChannelProgressCb&);

std::size_t run_upsample(const Config& cfg, const UpsamplePlan& plan,
                         const std::vector<std::vector<double>>& chans, const Halo* halo,
                         const ChannelSink& sink, const ChannelProgressCb& progress) {
  auto bridge = [&]<class T>() -> std::size_t {
    std::vector<double> tmp;
    return run_upsample_t<T>(
        cfg, plan, chans, halo,
        [&](int c, const T* d, std::size_t n) {
          tmp.resize(n);
          for (std::size_t i = 0; i < n; ++i) tmp[i] = MpTraits<T>::to_double(d[i]);
          sink(c, tmp.data(), n);
        },
        progress);
  };
  switch (plan.precision) {
    case Precision::Dd107: return bridge.template operator()<dd>();
    case Precision::Fp128: return bridge.template operator()<fp128>();
    case Precision::Fp256: return bridge.template operator()<fp256>();
    case Precision::Double: break;
  }
  const std::size_t n = plan.n_in;
  const int total_ch = static_cast<int>(chans.size());
  if (plan.skip) {
    for (std::size_t c = 0; c < chans.size(); ++c) {
      sink(static_cast<int>(c), chans[c].data(), n);
      if (progress) progress(static_cast<int>(c), total_ch, 1, 1);
    }
    return 0;
  }
  const std::size_t H = static_cast<std::size_t>(plan.H);
  const std::size_t nExt = n + 2 * H;
  const std::size_t nFilt = plan.is_downsample ? n : (n * static_cast<std::size_t>(plan.L));
  FirEngine eng(plan.kernel, plan.L, nExt, nFilt, plan.chunked, plan.nfft, cfg.threads);
  std::vector<double> ext(nExt), out(nFilt);
  std::vector<double> dec;
  const std::size_t D = static_cast<std::size_t>(plan.D > 0 ? plan.D : 1);
  const std::size_t nOut = plan.out_frames();
  if (plan.is_downsample) dec.resize(nOut);
  std::size_t blocks = 0;
  for (std::size_t c = 0; c < chans.size(); ++c) {
    std::fill(ext.begin(), ext.end(), 0.0);
    if (halo && c < halo->left.size()) {
      const auto& l = halo->left[c];
      const std::size_t take = std::min(l.size(), H);
      std::copy(l.end() - static_cast<std::ptrdiff_t>(take), l.end(),
                ext.begin() + static_cast<std::ptrdiff_t>(H - take));
    }
    std::copy(chans[c].begin(), chans[c].begin() + static_cast<std::ptrdiff_t>(n),
              ext.begin() + static_cast<std::ptrdiff_t>(H));
    if (halo && c < halo->right.size()) {
      const auto& r = halo->right[c];
      const std::size_t take = std::min(r.size(), H);
      std::copy(r.begin(), r.begin() + static_cast<std::ptrdiff_t>(take),
                ext.begin() + static_cast<std::ptrdiff_t>(H + n));
    }
    eng.run(ext.data(), out.data(),
            progress ? FirEngine::BlockProgressCb([&](std::size_t done, std::size_t total) {
              progress(static_cast<int>(c), total_ch, done, total);
            })
                     : FirEngine::BlockProgressCb{});
    blocks = eng.chunk_count();
    if (plan.is_downsample) {
      for (std::size_t k = 0; k < nOut; ++k) dec[k] = out[k * D];
      sink(static_cast<int>(c), dec.data(), nOut);
    } else {
      sink(static_cast<int>(c), out.data(), nFilt);
    }
  }
  return blocks;
}

template <class T>
std::unique_ptr<ConvolutionBackend<T>> create_convolution_backend(const UpsamplePlan& plan, int threads) {
  if (plan.backend == "polyphase_upols") {
    return std::make_unique<PolyphaseUpolsBackend<T>>(plan.kernel, plan.L, plan.upols_partitions, threads);
  }
  return std::make_unique<OverlapSaveBackend<T>>(plan.kernel, plan.L, plan.nfft, threads);
}

template std::unique_ptr<ConvolutionBackend<double>> create_convolution_backend<double>(const UpsamplePlan&, int);
template std::unique_ptr<ConvolutionBackend<dd>> create_convolution_backend<dd>(const UpsamplePlan&, int);
template std::unique_ptr<ConvolutionBackend<fp128>> create_convolution_backend<fp128>(const UpsamplePlan&, int);
template std::unique_ptr<ConvolutionBackend<fp256>> create_convolution_backend<fp256>(const UpsamplePlan&, int);

template <class T>
std::size_t stream_upsample_t(const Config& cfg, const UpsamplePlan& plan,
                              const std::vector<std::vector<double>>& chans, const Halo* halo,
                              const ChunkSinkT<T>& sink, ConvolutionBackend<T>* reuse_backend,
                              const AlphaTrack* alpha, const PolyphaseTransFilter<T>* reuse_trans,
                              std::size_t* sparse_skipped_chunks) {
  using MT = MpTraits<T>;
  if (sparse_skipped_chunks) *sparse_skipped_chunks = 0;
  const std::size_t C = chans.size();
  const std::size_t n = plan.n_in;
  if (C == 0 || n == 0) return 0;

  if (plan.skip) {
    const std::size_t b_eff = std::max<std::size_t>(1, plan.chunk_out_frames);
    const std::size_t total_chunks = (n + b_eff - 1) / b_eff;
    std::vector<std::vector<T>> chunk_planar(C);
    std::size_t done = 0;
    for (std::size_t q0 = 0; q0 < n; q0 += b_eff) {
      const std::size_t cnt = std::min(b_eff, n - q0);
      for (std::size_t c = 0; c < C; ++c) {
        chunk_planar[c].resize(cnt);
        for (std::size_t i = 0; i < cnt; ++i) {
          chunk_planar[c][i] = MT::from_double(chans[c][q0 + i]);
        }
      }
      ++done;
      sink(chunk_planar, cnt, done, total_chunks);
    }
    return done;
  }

  std::unique_ptr<ConvolutionBackend<T>> owned_backend;
  ConvolutionBackend<T>* backend = reuse_backend;
  if (!backend) {
    owned_backend = create_convolution_backend<T>(plan, cfg.threads);
    backend = owned_backend.get();
  }
  backend->reset_state();

  const bool do_adaptive = plan.is_adaptive && alpha != nullptr;
  const bool do_multiband = do_adaptive && alpha->multiband &&
                            !alpha->values_low.empty() && !alpha->values_high.empty();
  std::unique_ptr<PolyphaseTransFilter<T>> owned_trans;
  const PolyphaseTransFilter<T>* trans_filter = reuse_trans;
  if (do_adaptive && !trans_filter) {
    owned_trans = std::make_unique<PolyphaseTransFilter<T>>(plan.adaptive_spec, /*enable_p0_opt=*/true);
    trans_filter = owned_trans.get();
  }
  std::unique_ptr<PrCrossoverFilter> xo_filter;
  if (do_multiband) {
    xo_filter = std::make_unique<PrCrossoverFilter>(plan.in_rate, alpha->crossover_hz, /*taps=*/65);
  }

  const std::size_t H = static_cast<std::size_t>(plan.H);
  const std::size_t L = static_cast<std::size_t>(plan.L);
  const std::size_t D = static_cast<std::size_t>(plan.D > 0 ? plan.D : 1);
  const std::size_t n_ext = n + 2 * H;
  const std::size_t n_out = plan.out_frames();
  const std::size_t b_eff_raw = backend->chunk_out_frames();
  const std::size_t b_eff_in = plan.is_downsample ? ((b_eff_raw / D) * D) : 0;
  const std::size_t b_eff = plan.is_downsample ? (b_eff_in / D) : b_eff_raw;
  const std::size_t total_chunks =
      plan.is_downsample ? ((n_out > 0 && b_eff > 0) ? (n_out + b_eff - 1) / b_eff : 0) : backend->chunk_count(n_out);

  // Build per-channel extended view helper (1 channel extended buffer reused per channel inside each chunk)
  // Only input samples in [q0_in, q0_in + q_eff + 2*H) are needed for each chunk.
  const std::size_t q_eff = plan.is_downsample ? b_eff_in : (b_eff / L);
  const std::size_t win_in = q_eff + 2 * H;
  std::vector<double> ext_win(win_in);
  std::vector<std::vector<T>> chunk_planar(C, std::vector<T>(b_eff));
  std::vector<T> filt_buf;
  if (plan.is_downsample) filt_buf.resize(b_eff_in);
  std::vector<T> trans_buf;
  std::vector<double> alpha_chunk;
  std::vector<double> alpha_low_chunk, alpha_high_chunk;
  std::vector<double> ext_padded, ext_low, ext_high;
  std::vector<T> y_low_stat, y_low_trans, y_high_trans;
  if (do_adaptive) {
    trans_buf.resize(b_eff);
    alpha_chunk.resize(b_eff);
  }
  if (do_multiband) {
    const std::size_t H_xo = xo_filter->half();
    ext_padded.resize(win_in + 2 * H_xo);
    ext_low.resize(win_in);
    ext_high.resize(win_in);
    alpha_low_chunk.resize(b_eff);
    alpha_high_chunk.resize(b_eff);
    y_low_stat.resize(b_eff);
    y_low_trans.resize(b_eff);
    y_high_trans.resize(b_eff);
  }

  auto sample_ext_at = [&](std::size_t c, std::int64_t idx) -> double {
    if (idx < 0 || static_cast<std::size_t>(idx) >= n_ext) return 0.0;
    const std::size_t u = static_cast<std::size_t>(idx);
    if (u < H) {
      if (halo && c < halo->left.size()) {
        const auto& left = halo->left[c];
        const std::size_t l_take = std::min(left.size(), H);
        const std::size_t l_start = H - l_take;
        if (u >= l_start) return left[left.size() - l_take + (u - l_start)];
      }
      return 0.0;
    }
    if (u < H + n) return chans[c][u - H];
    if (halo && c < halo->right.size()) {
      const auto& right = halo->right[c];
      const std::size_t r_idx = u - (H + n);
      if (r_idx < std::min(right.size(), H)) return right[r_idx];
    }
    return 0.0;
  };

  auto fill_ext_window = [&](std::size_t c, std::size_t q0_in, std::size_t win_len) {
    for (std::size_t k = 0; k < win_len; ++k) {
      ext_win[k] = sample_ext_at(c, static_cast<std::int64_t>(q0_in + k));
    }
  };

  std::size_t done = 0;
  for (std::size_t q0_out = 0; q0_out < n_out; q0_out += b_eff) {
    const std::size_t cnt = std::min(b_eff, n_out - q0_out);
    const std::size_t q0_in = plan.is_downsample ? (q0_out * D) : (q0_out / L);
    const std::size_t cnt_in = plan.is_downsample ? std::min(cnt * D, n - q0_in) : 0;
    const std::size_t cur_win = plan.is_downsample ? std::min(cnt_in + 2 * H, n_ext - q0_in) : std::min(win_in, n_ext - q0_in);

    bool blend_this_chunk = false;
    bool mb_low_active = false;
    bool mb_high_active = false;
    if (do_multiband) {
      const double amax_lo = alpha->max_low_for_output_range(q0_out, cnt, plan.L);
      const double amax_hi = alpha->max_high_for_output_range(q0_out, cnt, plan.L);
      mb_low_active = (amax_lo > 0.0);
      mb_high_active = (amax_hi > 0.0);
      if (mb_low_active || mb_high_active) {
        blend_this_chunk = true;
        for (std::size_t k = 0; k < cnt; ++k) {
          alpha_low_chunk[k] = mb_low_active ? alpha->at_output_sample_low(q0_out + k, plan.L) : 0.0;
          alpha_high_chunk[k] = mb_high_active ? alpha->at_output_sample_high(q0_out + k, plan.L) : 0.0;
        }
      } else if (sparse_skipped_chunks) {
        ++(*sparse_skipped_chunks);
      }
    } else if (do_adaptive) {
      const double chunk_amax = alpha->max_for_output_range(q0_out, cnt, plan.L);
      if (chunk_amax > 0.0) {
        blend_this_chunk = true;
        for (std::size_t k = 0; k < cnt; ++k) {
          alpha_chunk[k] = alpha->at_output_sample(q0_out + k, plan.L);
        }
      } else if (sparse_skipped_chunks) {
        ++(*sparse_skipped_chunks);
      }
    }

    for (std::size_t c = 0; c < C; ++c) {
      fill_ext_window(c, q0_in, cur_win);
      if (plan.is_downsample) {
        backend->process_chunk(ext_win.data(), cur_win, /*q0_out=*/0, cnt_in, filt_buf.data(), c);
        T* dst = chunk_planar[c].data();
        for (std::size_t k = 0; k < cnt; ++k) dst[k] = filt_buf[k * D];
        continue;
      }
      // Local q0_out = 0 relative to ext_win starting at q0_in!
      backend->process_chunk(ext_win.data(), cur_win, /*q0_out=*/0, cnt, chunk_planar[c].data(), c);
      if (blend_this_chunk && do_multiband) {
        const std::size_t H_xo = xo_filter->half();
        for (std::size_t k = 0; k < cur_win + 2 * H_xo; ++k) {
          const std::int64_t idx =
              static_cast<std::int64_t>(q0_in) + static_cast<std::int64_t>(k) - static_cast<std::int64_t>(H_xo);
          ext_padded[k] = sample_ext_at(c, idx);
        }
        xo_filter->split(ext_padded.data(), H_xo, cur_win, ext_low.data(), ext_high.data());
        backend->process_chunk(ext_low.data(), cur_win, /*q0_out=*/0, cnt, y_low_stat.data(), c);
        if (mb_low_active) {
          trans_filter->eval_chunk(ext_low.data(), /*in_center_start=*/H, y_low_trans.data(), cnt,
                                   alpha_low_chunk.data(), cfg.threads);
        }
        if (mb_high_active) {
          trans_filter->eval_chunk(ext_high.data(), /*in_center_start=*/H, y_high_trans.data(), cnt,
                                   alpha_high_chunk.data(), cfg.threads);
        }
        T* dst = chunk_planar[c].data();
        for (std::size_t k = 0; k < cnt; ++k) {
          const double al = alpha_low_chunk[k];
          const double ah = alpha_high_chunk[k];
          if (al == 0.0 && ah == 0.0) continue;
          const T y_stat_k = dst[k];
          T out_k = y_stat_k;
          if (al > 0.0) {
            out_k = out_k + MT::from_double(al) * (y_low_trans[k] - y_low_stat[k]);
          }
          if (ah > 0.0) {
            const T y_hi_stat_k = y_stat_k - y_low_stat[k];
            out_k = out_k + MT::from_double(ah) * (y_high_trans[k] - y_hi_stat_k);
          }
          dst[k] = out_k;
        }
      } else if (blend_this_chunk) {
        trans_filter->eval_chunk(ext_win.data(), /*in_center_start=*/H, trans_buf.data(), cnt,
                                 alpha_chunk.data(), cfg.threads);
        T* dst = chunk_planar[c].data();
        for (std::size_t k = 0; k < cnt; ++k) {
          const double a_d = alpha_chunk[k];
          if (a_d > 0.0) {
            if (a_d >= 1.0) {
              dst[k] = trans_buf[k];
            } else {
              const T a_t = MT::from_double(a_d);
              const T one_m_a = MT::from_double(1.0 - a_d);
              dst[k] = one_m_a * dst[k] + a_t * trans_buf[k];
            }
          }
        }
      }
    }
    ++done;
    sink(chunk_planar, cnt, done, total_chunks);
  }
  return done;
}

template std::size_t stream_upsample_t<double>(const Config&, const UpsamplePlan&,
                                               const std::vector<std::vector<double>>&, const Halo*,
                                               const ChunkSinkT<double>&, ConvolutionBackend<double>*,
                                               const AlphaTrack*, const PolyphaseTransFilter<double>*,
                                               std::size_t*);
template std::size_t stream_upsample_t<dd>(const Config&, const UpsamplePlan&,
                                           const std::vector<std::vector<double>>&, const Halo*,
                                           const ChunkSinkT<dd>&, ConvolutionBackend<dd>*,
                                           const AlphaTrack*, const PolyphaseTransFilter<dd>*,
                                           std::size_t*);
template std::size_t stream_upsample_t<fp128>(const Config&, const UpsamplePlan&,
                                              const std::vector<std::vector<double>>&, const Halo*,
                                              const ChunkSinkT<fp128>&, ConvolutionBackend<fp128>*,
                                              const AlphaTrack*, const PolyphaseTransFilter<fp128>*,
                                              std::size_t*);
template std::size_t stream_upsample_t<fp256>(const Config&, const UpsamplePlan&,
                                              const std::vector<std::vector<double>>&, const Halo*,
                                              const ChunkSinkT<fp256>&, ConvolutionBackend<fp256>*,
                                              const AlphaTrack*, const PolyphaseTransFilter<fp256>*,
                                              std::size_t*);

template <class T>
std::size_t stream_upsample_reader_t(const Config& cfg, const UpsamplePlan& plan,
                                     AudioStreamReader& reader, const Halo* halo,
                                     const ChunkSinkT<T>& sink, ConvolutionBackend<T>* reuse_backend,
                                     const AlphaTrack* alpha, const PolyphaseTransFilter<T>* reuse_trans,
                                     std::vector<std::vector<double>>* tail_out, std::size_t tail_keep,
                                     std::size_t* sparse_skipped_chunks) {
  using MT = MpTraits<T>;
  if (sparse_skipped_chunks) *sparse_skipped_chunks = 0;
  const std::size_t C = static_cast<std::size_t>(std::max(0, reader.channels()));
  const std::size_t n = plan.n_in;
  if (!reader.is_open() || C == 0 || n == 0) {
    if (tail_out) tail_out->clear();
    return 0;
  }

  std::vector<std::vector<double>> tail_ring;
  if (tail_out && tail_keep > 0) {
    tail_ring.assign(C, {});
    for (auto& v : tail_ring) v.reserve(tail_keep + 65536);
  }
  auto record_tail = [&](const std::vector<std::vector<double>>& blk, std::size_t got) {
    if (!tail_out || tail_keep == 0 || got == 0) return;
    for (std::size_t c = 0; c < C; ++c) {
      auto& tr = tail_ring[c];
      if (got >= tail_keep) {
        tr.assign(blk[c].end() - static_cast<std::ptrdiff_t>(tail_keep), blk[c].end());
      } else {
        tr.insert(tr.end(), blk[c].begin(), blk[c].end());
        if (tr.size() > tail_keep) {
          tr.erase(tr.begin(), tr.end() - static_cast<std::ptrdiff_t>(tail_keep));
        }
      }
    }
  };

  if (plan.skip) {
    const std::size_t b_eff = std::max<std::size_t>(1, plan.chunk_out_frames);
    const std::size_t total_chunks = (n + b_eff - 1) / b_eff;
    std::vector<std::vector<double>> rd_buf(C);
    std::vector<std::vector<T>> chunk_planar(C);
    std::size_t done = 0;
    std::size_t rem = n;
    while (rem > 0) {
      const std::size_t ask = std::min(b_eff, rem);
      const std::size_t got = reader.read_frames(rd_buf, ask);
      if (got == 0) break;
      record_tail(rd_buf, got);
      for (std::size_t c = 0; c < C; ++c) {
        chunk_planar[c].resize(got);
        for (std::size_t i = 0; i < got; ++i) {
          chunk_planar[c][i] = MT::from_double(rd_buf[c][i]);
        }
      }
      ++done;
      rem -= got;
      sink(chunk_planar, got, done, total_chunks);
    }
    if (tail_out) {
      if (tail_keep > 0) *tail_out = std::move(tail_ring);
      else tail_out->clear();
    }
    return done;
  }

  std::unique_ptr<ConvolutionBackend<T>> owned_backend;
  ConvolutionBackend<T>* backend = reuse_backend;
  if (!backend) {
    owned_backend = create_convolution_backend<T>(plan, cfg.threads);
    backend = owned_backend.get();
  }
  backend->reset_state();

  const bool do_adaptive = plan.is_adaptive && alpha != nullptr;
  const bool do_multiband = do_adaptive && alpha->multiband &&
                            !alpha->values_low.empty() && !alpha->values_high.empty();
  std::unique_ptr<PolyphaseTransFilter<T>> owned_trans;
  const PolyphaseTransFilter<T>* trans_filter = reuse_trans;
  if (do_adaptive && !trans_filter) {
    owned_trans = std::make_unique<PolyphaseTransFilter<T>>(plan.adaptive_spec, /*enable_p0_opt=*/true);
    trans_filter = owned_trans.get();
  }
  std::unique_ptr<PrCrossoverFilter> xo_filter;
  std::size_t H_xo = 0;
  if (do_multiband) {
    xo_filter = std::make_unique<PrCrossoverFilter>(plan.in_rate, alpha->crossover_hz, /*taps=*/65);
    H_xo = xo_filter->half();
  }

  const std::size_t H = static_cast<std::size_t>(plan.H);
  const std::size_t L = static_cast<std::size_t>(plan.L);
  const std::size_t D = static_cast<std::size_t>(plan.D > 0 ? plan.D : 1);
  const std::size_t n_ext = n + 2 * H;
  const std::size_t n_out = plan.out_frames();
  const std::size_t b_eff_raw = backend->chunk_out_frames();
  const std::size_t b_eff_in = plan.is_downsample ? ((b_eff_raw / D) * D) : 0;
  const std::size_t b_eff = plan.is_downsample ? (b_eff_in / D) : b_eff_raw;
  const std::size_t total_chunks =
      plan.is_downsample ? ((n_out > 0 && b_eff > 0) ? (n_out + b_eff - 1) / b_eff : 0) : backend->chunk_count(n_out);

  const std::size_t q_eff = plan.is_downsample ? b_eff_in : (b_eff / L);
  const std::size_t win_in = q_eff + 2 * H;

  // Bounded sliding ring buffer `ring[c]` holding extended indices [ring_start, ring_start + ring[0].size()).
  // Preload left halo [0, H).
  std::vector<std::vector<double>> ring(C);
  std::size_t ring_start = 0;
  for (std::size_t c = 0; c < C; ++c) {
    ring[c].reserve(win_in + 2 * H_xo + 65536);
    ring[c].assign(H, 0.0);
    if (halo && c < halo->left.size()) {
      const auto& left = halo->left[c];
      const std::size_t l_take = std::min(left.size(), H);
      std::copy(left.end() - static_cast<std::ptrdiff_t>(l_take), left.end(),
                ring[c].begin() + static_cast<std::ptrdiff_t>(H - l_take));
    }
  }

  std::size_t read_in_total = 0;
  bool right_appended = false;
  std::vector<std::vector<double>> rd_tmp(C);

  auto ensure_ring_end = [&](std::size_t target_end) {
    const std::size_t clamped_target = std::min(target_end, n_ext);
    while (read_in_total < n && (ring_start + ring[0].size()) < clamped_target) {
      const std::size_t need_track = std::min<std::size_t>(n - read_in_total,
                                                           std::max<std::size_t>(65536, clamped_target - (ring_start + ring[0].size())));
      const std::size_t got = reader.read_frames(rd_tmp, need_track);
      if (got == 0) {
        // Track shorter than header reported: pad remaining track frames with zero
        const std::size_t pad = n - read_in_total;
        for (std::size_t c = 0; c < C; ++c) ring[c].resize(ring[c].size() + pad, 0.0);
        read_in_total = n;
        break;
      }
      record_tail(rd_tmp, got);
      for (std::size_t c = 0; c < C; ++c) {
        ring[c].insert(ring[c].end(), rd_tmp[c].begin(), rd_tmp[c].end());
      }
      read_in_total += got;
    }
    if (read_in_total >= n && !right_appended && (ring_start + ring[0].size()) < clamped_target) {
      right_appended = true;
      for (std::size_t c = 0; c < C; ++c) {
        const std::size_t old_sz = ring[c].size();
        ring[c].resize(old_sz + H, 0.0);
        if (halo && c < halo->right.size()) {
          const auto& right = halo->right[c];
          const std::size_t r_take = std::min(right.size(), H);
          std::copy(right.begin(), right.begin() + static_cast<std::ptrdiff_t>(r_take),
                    ring[c].begin() + static_cast<std::ptrdiff_t>(old_sz));
        }
      }
    }
  };

  std::vector<double> ext_win(win_in);
  std::vector<std::vector<T>> chunk_planar(C, std::vector<T>(b_eff));
  std::vector<T> filt_buf;
  if (plan.is_downsample) filt_buf.resize(b_eff_in);
  std::vector<T> trans_buf;
  std::vector<double> alpha_chunk;
  std::vector<double> alpha_low_chunk, alpha_high_chunk;
  std::vector<double> ext_padded, ext_low, ext_high;
  std::vector<T> y_low_stat, y_low_trans, y_high_trans;
  if (do_adaptive) {
    trans_buf.resize(b_eff);
    alpha_chunk.resize(b_eff);
  }
  if (do_multiband) {
    ext_padded.resize(win_in + 2 * H_xo);
    ext_low.resize(win_in);
    ext_high.resize(win_in);
    alpha_low_chunk.resize(b_eff);
    alpha_high_chunk.resize(b_eff);
    y_low_stat.resize(b_eff);
    y_low_trans.resize(b_eff);
    y_high_trans.resize(b_eff);
  }

  auto ring_sample_at = [&](std::size_t c, std::int64_t idx) -> double {
    if (idx < 0 || static_cast<std::size_t>(idx) >= n_ext) return 0.0;
    const std::size_t u = static_cast<std::size_t>(idx);
    if (u < ring_start) return 0.0;
    const std::size_t rel = u - ring_start;
    return (rel < ring[c].size()) ? ring[c][rel] : 0.0;
  };

  std::size_t done = 0;
  for (std::size_t q0_out = 0; q0_out < n_out; q0_out += b_eff) {
    const std::size_t cnt = std::min(b_eff, n_out - q0_out);
    const std::size_t q0_in = plan.is_downsample ? (q0_out * D) : (q0_out / L);
    const std::size_t cnt_in = plan.is_downsample ? std::min(cnt * D, n - q0_in) : 0;
    const std::size_t cur_win = plan.is_downsample ? std::min(cnt_in + 2 * H, n_ext - q0_in) : std::min(win_in, n_ext - q0_in);
    ensure_ring_end(q0_in + cur_win + H_xo);

    bool blend_this_chunk = false;
    bool mb_low_active = false;
    bool mb_high_active = false;
    if (do_multiband) {
      const double amax_lo = alpha->max_low_for_output_range(q0_out, cnt, plan.L);
      const double amax_hi = alpha->max_high_for_output_range(q0_out, cnt, plan.L);
      mb_low_active = (amax_lo > 0.0);
      mb_high_active = (amax_hi > 0.0);
      if (mb_low_active || mb_high_active) {
        blend_this_chunk = true;
        for (std::size_t k = 0; k < cnt; ++k) {
          alpha_low_chunk[k] = mb_low_active ? alpha->at_output_sample_low(q0_out + k, plan.L) : 0.0;
          alpha_high_chunk[k] = mb_high_active ? alpha->at_output_sample_high(q0_out + k, plan.L) : 0.0;
        }
      } else if (sparse_skipped_chunks) {
        ++(*sparse_skipped_chunks);
      }
    } else if (do_adaptive) {
      const double chunk_amax = alpha->max_for_output_range(q0_out, cnt, plan.L);
      if (chunk_amax > 0.0) {
        blend_this_chunk = true;
        for (std::size_t k = 0; k < cnt; ++k) {
          alpha_chunk[k] = alpha->at_output_sample(q0_out + k, plan.L);
        }
      } else if (sparse_skipped_chunks) {
        ++(*sparse_skipped_chunks);
      }
    }

    for (std::size_t c = 0; c < C; ++c) {
      const std::size_t off = q0_in - ring_start;
      std::copy(ring[c].begin() + static_cast<std::ptrdiff_t>(off),
                ring[c].begin() + static_cast<std::ptrdiff_t>(off + cur_win), ext_win.begin());
      if (plan.is_downsample) {
        backend->process_chunk(ext_win.data(), cur_win, /*q0_out=*/0, cnt_in, filt_buf.data(), c);
        T* dst = chunk_planar[c].data();
        for (std::size_t k = 0; k < cnt; ++k) dst[k] = filt_buf[k * D];
        continue;
      }
      backend->process_chunk(ext_win.data(), cur_win, /*q0_out=*/0, cnt, chunk_planar[c].data(), c);
      if (blend_this_chunk && do_multiband) {
        for (std::size_t k = 0; k < cur_win + 2 * H_xo; ++k) {
          const std::int64_t idx =
              static_cast<std::int64_t>(q0_in) + static_cast<std::int64_t>(k) - static_cast<std::int64_t>(H_xo);
          ext_padded[k] = ring_sample_at(c, idx);
        }
        xo_filter->split(ext_padded.data(), H_xo, cur_win, ext_low.data(), ext_high.data());
        backend->process_chunk(ext_low.data(), cur_win, /*q0_out=*/0, cnt, y_low_stat.data(), c);
        if (mb_low_active) {
          trans_filter->eval_chunk(ext_low.data(), /*in_center_start=*/H, y_low_trans.data(), cnt,
                                   alpha_low_chunk.data(), cfg.threads);
        }
        if (mb_high_active) {
          trans_filter->eval_chunk(ext_high.data(), /*in_center_start=*/H, y_high_trans.data(), cnt,
                                   alpha_high_chunk.data(), cfg.threads);
        }
        T* dst = chunk_planar[c].data();
        for (std::size_t k = 0; k < cnt; ++k) {
          const double al = alpha_low_chunk[k];
          const double ah = alpha_high_chunk[k];
          if (al == 0.0 && ah == 0.0) continue;
          const T y_stat_k = dst[k];
          T out_k = y_stat_k;
          if (al > 0.0) out_k = out_k + MT::from_double(al) * (y_low_trans[k] - y_low_stat[k]);
          if (ah > 0.0) {
            const T y_hi_stat_k = y_stat_k - y_low_stat[k];
            out_k = out_k + MT::from_double(ah) * (y_high_trans[k] - y_hi_stat_k);
          }
          dst[k] = out_k;
        }
      } else if (blend_this_chunk) {
        trans_filter->eval_chunk(ext_win.data(), /*in_center_start=*/H, trans_buf.data(), cnt,
                                 alpha_chunk.data(), cfg.threads);
        T* dst = chunk_planar[c].data();
        for (std::size_t k = 0; k < cnt; ++k) {
          const double a_d = alpha_chunk[k];
          if (a_d > 0.0) {
            if (a_d >= 1.0) {
              dst[k] = trans_buf[k];
            } else {
              const T a_t = MT::from_double(a_d);
              const T one_m_a = MT::from_double(1.0 - a_d);
              dst[k] = one_m_a * dst[k] + a_t * trans_buf[k];
            }
          }
        }
      }
    }
    ++done;
    sink(chunk_planar, cnt, done, total_chunks);

    // Slide ring buffer forward: discard samples strictly before next chunk's needed start
    const std::size_t next_q0_in = plan.is_downsample ? ((q0_out + b_eff) * D) : ((q0_out + b_eff) / L);
    const std::size_t next_need_lo = (next_q0_in > H_xo) ? (next_q0_in - H_xo) : 0;
    if (next_need_lo > ring_start) {
      const std::size_t drop = std::min(next_need_lo - ring_start, ring[0].size());
      for (std::size_t c = 0; c < C; ++c) {
        ring[c].erase(ring[c].begin(), ring[c].begin() + static_cast<std::ptrdiff_t>(drop));
      }
      ring_start += drop;
    }
  }

  // Drain any unread frames only if needed for tail_out (in normal case read_in_total == n already)
  if (tail_out) {
    if (tail_keep > 0) *tail_out = std::move(tail_ring);
    else tail_out->clear();
  }
  return done;
}

template std::size_t stream_upsample_reader_t<double>(const Config&, const UpsamplePlan&, AudioStreamReader&,
                                                      const Halo*, const ChunkSinkT<double>&,
                                                      ConvolutionBackend<double>*, const AlphaTrack*,
                                                      const PolyphaseTransFilter<double>*,
                                                      std::vector<std::vector<double>>*, std::size_t, std::size_t*);
template std::size_t stream_upsample_reader_t<dd>(const Config&, const UpsamplePlan&, AudioStreamReader&,
                                                  const Halo*, const ChunkSinkT<dd>&, ConvolutionBackend<dd>*,
                                                  const AlphaTrack*, const PolyphaseTransFilter<dd>*,
                                                  std::vector<std::vector<double>>*, std::size_t, std::size_t*);
template std::size_t stream_upsample_reader_t<fp128>(const Config&, const UpsamplePlan&, AudioStreamReader&,
                                                     const Halo*, const ChunkSinkT<fp128>&,
                                                     ConvolutionBackend<fp128>*, const AlphaTrack*,
                                                     const PolyphaseTransFilter<fp128>*,
                                                     std::vector<std::vector<double>>*, std::size_t, std::size_t*);
template std::size_t stream_upsample_reader_t<fp256>(const Config&, const UpsamplePlan&, AudioStreamReader&,
                                                     const Halo*, const ChunkSinkT<fp256>&,
                                                     ConvolutionBackend<fp256>*, const AlphaTrack*,
                                                     const PolyphaseTransFilter<fp256>*,
                                                     std::vector<std::vector<double>>*, std::size_t, std::size_t*);

}  // namespace up
