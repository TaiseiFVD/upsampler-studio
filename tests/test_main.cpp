// Automated verification suite (SPEC.md + 改修案V2.md Phase 1 + 追加検討案 DPSS + 超長タップ計画検証).
#include <FLAC/stream_decoder.h>
#include <sndfile.h>
#include <wavpack.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "adaptive_detector.h"
#include "adaptive_filter.h"
#include "album.h"
#include "audio_io.h"
#include "config.h"
#include "dd.h"
#include "dd_fft.h"
#include "dsd.h"
#include "kernel.h"
#include "mp_float.h"
#include "profile_analyzer.h"
#include "quantizer.h"
#include "streaming_writer.h"
#include "tags.h"
#include "upsample.h"
#include "util.h"

using namespace up;
namespace fs = std::filesystem;

static int g_failures = 0;
#define CHECK(cond, ...)                                  \
  do {                                                    \
    if (!(cond)) {                                        \
      ++g_failures;                                       \
      std::printf("  [FAIL] %s  (", #cond);               \
      std::printf(__VA_ARGS__);                           \
      std::printf(")\n");                                 \
    }                                                     \
  } while (0)

static const double kPi = std::acos(-1.0);

static std::vector<double> upsample_mono(const Config& cfg, int rate, const std::vector<double>& x,
                                         UpsamplePlan* plan_out = nullptr, std::size_t* blocks = nullptr,
                                         std::size_t fft_size_override = 0) {
  UpsamplePlan plan = plan_upsample(cfg, rate, x.size(), 1, fft_size_override);
  std::vector<double> y;
  std::size_t b = run_upsample(cfg, plan, {x}, nullptr, [&](int, const double* d, std::size_t n) { y.assign(d, d + n); });
  if (plan_out) *plan_out = plan;
  if (blocks) *blocks = b;
  return y;
}

// |FFT| of (optionally Hann-windowed) data, returned as amplitude spectrum (r2c bins).
// Uses RealFftT<double> directly when n is 4*(2^a*3^b*5^c), and Bluestein's O(n log n) algorithm otherwise.
static std::vector<double> spectrum(const std::vector<double>& x, bool hann, double* wsum = nullptr) {
  const std::size_t n = x.size();
  std::vector<double> in(n);
  double ws = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double w = hann ? 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(n)) : 1.0;
    in[i] = x[i] * w;
    ws += w;
  }
  if (wsum) *wsum = ws;
  std::vector<double> mag(n / 2 + 1, 0.0);
  if (n == 0) return mag;
  if (n >= 4 && next_fast_size_mult4(n) == n) {
    RealFftT<double> fft(n, 1);
    std::vector<MpComplex<double>> out(fft.half_complex_size());
    fft.forward(in.data(), out.data());
    for (std::size_t i = 0; i < mag.size(); ++i) mag[i] = std::hypot(out[i].re, out[i].im);
    return mag;
  }
  // Arbitrary-length exact DFT via Bluestein's chirp-z convolution on RealFftT<double>.
  const std::size_t M = next_fast_size_mult4(std::max<std::size_t>(4, 2 * n));
  const std::size_t nb = M / 2 + 1;
  std::vector<double> a_re(M, 0.0), a_im(M, 0.0), b_re(M, 0.0), b_im(M, 0.0);
  std::vector<double> cos_t(n), sin_t(n);
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t kk = (k * k) % (2 * n);
    const double ang = kPi * static_cast<double>(kk) / static_cast<double>(n);
    cos_t[k] = std::cos(ang);
    sin_t[k] = std::sin(ang);
    a_re[k] = in[k] * cos_t[k];
    a_im[k] = -in[k] * sin_t[k];
    b_re[k] = cos_t[k];
    b_im[k] = sin_t[k];
    if (k > 0) {
      b_re[M - k] = cos_t[k];
      b_im[M - k] = sin_t[k];
    }
  }
  RealFftT<double> fft(M, 1);
  std::vector<MpComplex<double>> AR(nb), AI(nb), BR(nb), BI(nb), CR(nb), CI(nb);
  fft.forward(a_re.data(), AR.data());
  fft.forward(a_im.data(), AI.data());
  fft.forward(b_re.data(), BR.data());
  fft.forward(b_im.data(), BI.data());
  const double inv_scale = 2.0 / static_cast<double>(M);
  for (std::size_t i = 0; i < nb; ++i) {
    CR[i] = (AR[i] * BR[i] - AI[i] * BI[i]) * inv_scale;
    CI[i] = (AR[i] * BI[i] + AI[i] * BR[i]) * inv_scale;
  }
  std::vector<double> c_re(M), c_im(M);
  fft.inverse(CR.data(), c_re.data());
  fft.inverse(CI.data(), c_im.data());
  for (std::size_t k = 0; k < mag.size(); ++k) {
    const double xr = c_re[k] * cos_t[k] + c_im[k] * sin_t[k];
    const double xi = c_im[k] * cos_t[k] - c_re[k] * sin_t[k];
    mag[k] = std::hypot(xr, xi);
  }
  return mag;
}

// ------------------------------------------------------------------ 1. impulse response ------
static void test_impulse() {
  std::printf("[1] impulse response: symmetry + stopband\n");
  Config cfg;
  cfg.target_rate_44k = 352800;
  cfg.tap_length = 8000;  // input-rate equivalent (R=4000 -> 64,001 output taps at 8x)
  const std::size_t N = 16384, c0 = 8192;
  std::vector<double> x(N, 0.0);
  x[c0] = 1.0;
  UpsamplePlan plan;
  const auto y = upsample_mono(cfg, 44100, x, &plan);
  const std::size_t c = c0 * 8;
  double asym = 0;
  for (std::size_t k = 1; k <= 40000; ++k) asym = std::max(asym, std::fabs(y[c + k] - y[c - k]));
  const double peak = y[c];
  std::printf("  taps=%ld peak=%.12f max asymmetry=%.3e (%.1f dB)\n", plan.taps, peak, asym, 20 * std::log10(asym / peak + 1e-300));
  CHECK(std::fabs(peak - 2.0 * plan.kernel.fc * plan.L) < 1e-6, "peak=%g", peak);
  CHECK(asym / peak < 1e-13, "asym=%g", asym);

  const auto mag = spectrum(y, false);
  const double fs = 352800.0, df = fs / static_cast<double>(y.size());
  const double ref = mag[0];  // DC gain (= L)
  double worst = 0, pass_ripple = 0;
  for (std::size_t k = 0; k < mag.size(); ++k) {
    const double f = static_cast<double>(k) * df;
    if (f >= 22100.0) worst = std::max(worst, mag[k] / ref);
    if (f <= 20000.0) pass_ripple = std::max(pass_ripple, std::fabs(mag[k] / ref - 1.0));
  }
  std::printf("  stopband (>=22.1 kHz) max = %.1f dB, passband ripple (<=20k) = %.3e\n", 20 * std::log10(worst), pass_ripple);
  CHECK(20 * std::log10(worst) <= -140.0, "stopband %.1f dB", 20 * std::log10(worst));
  CHECK(pass_ripple < 1e-6, "ripple=%g", pass_ripple);
}

// ------------------------------------------------------------------ 2. sweep ---------------
static void test_sweep() {
  std::printf("[2] 20 Hz - 20 kHz sweep: no aliasing / images\n");
  Config cfg;  // default tap_length = 16384 (input-rate equivalent)
  cfg.target_rate_44k = 352800;
  const double fs = 44100.0, T = 2.0, f0 = 20.0, f1 = 20000.0, fade = 0.02;
  const std::size_t N = static_cast<std::size_t>(fs * T);
  std::vector<double> x(N);
  const double kk = std::log(f1 / f0);
  for (std::size_t i = 0; i < N; ++i) {
    const double t = static_cast<double>(i) / fs;
    const double phase = 2 * kPi * f0 * T / kk * (std::exp(kk * t / T) - 1.0);
    double env = 1.0;
    if (t < fade) env = 0.5 - 0.5 * std::cos(kPi * t / fade);
    if (T - t < fade) env = 0.5 - 0.5 * std::cos(kPi * (T - t) / fade);
    x[i] = 0.5 * env * std::sin(phase);
  }
  UpsamplePlan plan;
  const auto y = upsample_mono(cfg, 44100, x, &plan);
  std::printf("  L=%d taps=%ld nfft=%zu\n", plan.L, plan.taps, plan.nfft);
  const auto mag = spectrum(y, true);
  const double df = 352800.0 / static_cast<double>(y.size());
  double e_low = 0, e_high = 0;
  for (std::size_t k = 0; k < mag.size(); ++k) {
    const double f = static_cast<double>(k) * df;
    if (f < 22000.0) e_low += mag[k] * mag[k];
    if (f >= 23000.0) e_high += mag[k] * mag[k];
  }
  const double ratio_db = 10 * std::log10(e_high / e_low + 1e-300);
  double err = 0;
  for (std::size_t n = 2000; n + 2000 < N; ++n) err = std::max(err, std::fabs(y[8 * n] - x[n]));
  std::printf("  energy(>=23k)/energy(<22k) = %.1f dB, max |y[8n]-x[n]| = %.3e\n", ratio_db, err);
  CHECK(ratio_db <= -140.0, "image energy %.1f dB", ratio_db);
  CHECK(err < 1e-6, "interp err %g", err);
}

// ------------------------------------------------------------------ FLAC decode helper -----
struct FlacData {
  int rate = 0, ch = 0, bits = 0;
  std::vector<std::int32_t> s;  // interleaved
};
static FLAC__StreamDecoderWriteStatus wcb(const FLAC__StreamDecoder*, const FLAC__Frame* fr, const FLAC__int32* const buf[], void* cd) {
  auto* d = static_cast<FlacData*>(cd);
  d->rate = static_cast<int>(fr->header.sample_rate);
  d->ch = static_cast<int>(fr->header.channels);
  d->bits = static_cast<int>(fr->header.bits_per_sample);
  for (unsigned i = 0; i < fr->header.blocksize; ++i)
    for (unsigned c = 0; c < fr->header.channels; ++c) d->s.push_back(buf[c][i]);
  return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
}
static void ecb(const FLAC__StreamDecoder*, FLAC__StreamDecoderErrorStatus, void*) {}
static FlacData read_flac(const fs::path& p) {
  FlacData d;
  FLAC__StreamDecoder* dec = FLAC__stream_decoder_new();
  if (FLAC__stream_decoder_init_file(dec, p.string().c_str(), wcb, nullptr, ecb, &d) == FLAC__STREAM_DECODER_INIT_STATUS_OK) {
    FLAC__stream_decoder_process_until_end_of_stream(dec);
    FLAC__stream_decoder_finish(dec);
  }
  FLAC__stream_decoder_delete(dec);
  return d;
}

// ------------------------------------------------------------------ 3. DSD -----------------
static void write_dsf(const fs::path& p, int rate, const std::vector<std::uint8_t>& bits_lsb_first_bytes, std::uint64_t nbits) {
  const std::uint32_t block = 4096;
  std::size_t nblk = (bits_lsb_first_bytes.size() + block - 1) / block;
  std::vector<std::uint8_t> payload(nblk * block, 0x69);
  std::copy(bits_lsb_first_bytes.begin(), bits_lsb_first_bytes.end(), payload.begin());
  std::ofstream f(p, std::ios::binary);
  auto w32 = [&](std::uint32_t v) { f.write(reinterpret_cast<char*>(&v), 4); };
  auto w64 = [&](std::uint64_t v) { f.write(reinterpret_cast<char*>(&v), 8); };
  f.write("DSD ", 4); w64(28); w64(28 + 52 + 12 + payload.size()); w64(0);
  f.write("fmt ", 4); w64(52); w32(1); w32(0); w32(1); w32(1); w32(static_cast<std::uint32_t>(rate)); w32(1); w64(nbits); w32(block); w32(0);
  f.write("data", 4); w64(12 + payload.size());
  f.write(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

static double sine_amplitude(const std::vector<double>& y, std::size_t start, std::size_t len, std::size_t bin) {
  std::vector<double> seg(y.begin() + static_cast<std::ptrdiff_t>(start), y.begin() + static_cast<std::ptrdiff_t>(start + len));
  double ws;
  const auto mag = spectrum(seg, true, &ws);
  return 2.0 * mag[bin] / ws;
}

static void test_dsd() {
  std::printf("[3] DSD decimation (DPSS halving + steep LPF): HF noise rejection and +6 dB gain\n");
  const int rate = 2822400;
  const std::size_t nbits = static_cast<std::size_t>(rate) * 2;
  std::vector<std::uint8_t> bytes((nbits + 7) / 8, 0);
  double i1 = 0, i2 = 0, out = 1.0;
  for (std::size_t n = 0; n < nbits; ++n) {
    const double u = 0.5 * std::sin(2 * kPi * 1000.0 * static_cast<double>(n) / rate);
    i1 += u - out;
    i2 += i1 - out;
    out = i2 >= 0 ? 1.0 : -1.0;
    if (out > 0) bytes[n >> 3] |= static_cast<std::uint8_t>(1u << (n & 7));  // DSF: LSB first
  }
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_dsd";
  fs::create_directories(dir);
  const fs::path file = dir / "test.dsf";
  write_dsf(file, rate, bytes, nbits);

  Config c6;
  Config c0;
  c0.dsd_gain_db = 0.0;
  const PcmTrack a6 = decode_dsd(c6, file, 352800);
  const PcmTrack a0 = decode_dsd(c0, file, 352800);
  CHECK(a6.rate == 352800 && a6.frames() == nbits / 8, "frames=%zu", a6.frames());
  const std::size_t start = 100000, len = 352800;
  const double amp6 = sine_amplitude(a6.ch[0], start, len, 1000);
  const double amp0 = sine_amplitude(a0.ch[0], start, len, 1000);
  const double gain_db = 20 * std::log10(amp6 / amp0);
  std::printf("  amplitude (gain 0 dB) = %.6f, (gain 6 dB) = %.6f, applied = %.6f dB\n", amp0, amp6, gain_db);
  CHECK(std::fabs(gain_db - 6.0) < 1e-4, "gain=%.6f", gain_db);
  CHECK(std::fabs(20 * std::log10(amp0 / 0.5)) < 0.2, "level %.3f dB", 20 * std::log10(amp0 / 0.5));

  std::vector<double> seg(a6.ch[0].begin() + static_cast<std::ptrdiff_t>(start), a6.ch[0].begin() + static_cast<std::ptrdiff_t>(start + len));
  double ws;
  const auto mag = spectrum(seg, true, &ws);
  double worst = 0;
  for (std::size_t k = 41000; k < mag.size(); ++k) worst = std::max(worst, 2.0 * mag[k] / ws);
  const double worst_db = 20 * std::log10(worst + 1e-300) - 20 * std::log10(amp6);
  std::printf("  max level above 41 kHz = %.1f dB re signal\n", worst_db);
  CHECK(worst_db <= -140.0, "hf %.1f dB", worst_db);

  // End-to-end through the album pipeline (DSF in -> 32-bit FLAC out at 352.8 kHz).
  fs::create_directories(dir / "in");
  fs::copy_file(file, dir / "in" / "test.dsf", fs::copy_options::overwrite_existing);
  Config dsd_alb_cfg;
  dsd_alb_cfg.output_format = "flac";
  dsd_alb_cfg.sample_format = "int";
  dsd_alb_cfg.bit_depth = 32;
  dsd_alb_cfg.target_rate_44k = 352800;
  CHECK(process_album(dsd_alb_cfg, dir / "in", dir / "out", false) == 0, "process_album failed");
  const FlacData fd = read_flac(dir / "out" / "test.flac");
  CHECK(fd.rate == 352800 && fd.bits == 32 && fd.s.size() == nbits / 8, "rate=%d bits=%d n=%zu", fd.rate, fd.bits, fd.s.size());
  std::printf("  album pipeline output: %d Hz, %d-bit, %zu frames\n", fd.rate, fd.bits, fd.s.size());
  fs::remove_all(dir);
}

// ------------------------------------------------------------------ 4. gapless -------------
static void write_wav_f64(const fs::path& p, int rate, const std::vector<double>& x) {
  SF_INFO info{};
  info.samplerate = rate;
  info.channels = 1;
  info.format = SF_FORMAT_WAV | SF_FORMAT_DOUBLE;
  SNDFILE* f = sf_open(p.string().c_str(), SFM_WRITE, &info);
  sf_writef_double(f, x.data(), static_cast<sf_count_t>(x.size()));
  sf_close(f);
}

static void test_gapless() {
  std::printf("[4] gapless boundary: 1 kHz sine split across two WAV files\n");
  const double fs = 44100.0, T = 4.0, fade = 0.2;
  auto env = [&](double t) {
    if (t < fade) return 0.5 - 0.5 * std::cos(kPi * t / fade);
    if (T - t < fade) return 0.5 - 0.5 * std::cos(kPi * (T - t) / fade);
    return 1.0;
  };
  const std::size_t N = static_cast<std::size_t>(fs * T), split = N / 2;
  std::vector<double> x(N);
  for (std::size_t i = 0; i < N; ++i) {
    const double t = static_cast<double>(i) / fs;
    x[i] = 0.5 * env(t) * std::sin(2 * kPi * 1000.0 * t);
  }
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_gapless";
  fs::remove_all(dir);
  fs::create_directories(dir / "in");
  write_wav_f64(dir / "in" / "01.wav", 44100, std::vector<double>(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(split)));
  write_wav_f64(dir / "in" / "02.wav", 44100, std::vector<double>(x.begin() + static_cast<std::ptrdiff_t>(split), x.end()));

  auto run = [&](bool gapless, const char* out_name, double& err_all, double& err_boundary) {
    Config cfg;
    cfg.output_format = "flac";
    cfg.sample_format = "int";
    cfg.bit_depth = 32;
    cfg.target_rate_44k = 352800;
    cfg.tap_length = 16384;
    cfg.gapless = gapless;
    const fs::path out = dir / out_name;
    CHECK(process_album(cfg, dir / "in", out, false) == 0, "process_album failed");
    const FlacData a = read_flac(out / "01.flac"), b = read_flac(out / "02.flac");
    CHECK(a.rate == 352800 && a.bits == 32, "rate=%d bits=%d", a.rate, a.bits);
    std::vector<double> y;
    for (auto v : a.s) y.push_back(static_cast<double>(v) / 2147483648.0);
    for (auto v : b.s) y.push_back(static_cast<double>(v) / 2147483648.0);
    CHECK(y.size() == N * 8, "size=%zu", y.size());
    err_all = err_boundary = 0;
    const std::size_t bpos = split * 8;
    for (std::size_t n = static_cast<std::size_t>(0.4 * 352800); n < static_cast<std::size_t>(3.6 * 352800) && n < y.size(); ++n) {
      const double t = static_cast<double>(n) / 352800.0;
      const double ref = 0.5 * env(t) * std::sin(2 * kPi * 1000.0 * t);
      const double e = std::fabs(y[n] - ref);
      err_all = std::max(err_all, e);
      if (n + 700 > bpos && n < bpos + 700) err_boundary = std::max(err_boundary, e);
    }
  };
  double ea, eb, na, nb;
  run(true, "out_gapless", ea, eb);
  std::printf("  gapless : max error vs ideal sine = %.3e (%.1f dB), around boundary = %.3e\n", ea, 20 * std::log10(ea + 1e-300), eb);
  CHECK(ea < 1e-6, "error %g", ea);
  run(false, "out_gap", na, nb);
  std::printf("  control (gapless=false): error around boundary = %.3e\n", nb);
  CHECK(nb > 1e-3, "control should show a glitch (%g)", nb);
  fs::remove_all(dir);
}

// ------------------------------------------------------------------ 5. deterministic FFT & overlap-save
static void test_chunking() {
  std::printf("[5] Phase 1b: deterministic FFT planning (RAM-budget-independent) & fft_size_override equivalence\n");

  // 5a: Verify always-streaming OverlapSaveBackend rule N_fft = max(2^20, next_smooth(8*M)) & N_fft < 2M+L error
  {
    Config cfg;
    cfg.precision = "dd107";
    cfg.tap_length = 16384;  // R = 8192
    // Production path always uses OverlapSaveBackend with N_fft = max(2^20, next_smooth(8*M))
    const UpsamplePlan p_short = plan_upsample(cfg, 44100, 10000, 2);
    CHECK(p_short.chunked && p_short.backend == "overlap_save" && p_short.nfft == (std::size_t(1) << 20),
          "short track always-streaming OS: chunked=%d nfft=%zu", p_short.chunked, p_short.nfft);
    CHECK(p_short.chunk_out_frames % static_cast<std::size_t>(p_short.L) == 0, "B_eff L-aligned");

    // Long track at 4x (5 min): M = 32768, 8*M = 262144 < 2^20 -> Overlap-Save with nfft = 2^20
    const UpsamplePlan p_long4 = plan_upsample(cfg, 44100, 44100 * 300, 2);
    CHECK(p_long4.chunked && p_long4.nfft == (std::size_t(1) << 20),
          "long 4x track OS: chunked=%d nfft=%zu", p_long4.chunked, p_long4.nfft);

    // Long track at 16x (5 min): M = 131072, 8*M = 1,048,576 == 2^20 -> Overlap-Save with nfft = 2^20
    Config cfg16 = cfg;
    cfg16.target_rate_44k = 705600;
    const UpsamplePlan p_long16 = plan_upsample(cfg16, 44100, 44100 * 300, 2);
    CHECK(p_long16.chunked && p_long16.nfft == (std::size_t(1) << 20),
          "long 16x track OS: chunked=%d nfft=%zu", p_long16.chunked, p_long16.nfft);
    CHECK(p_long16.chunk_out_frames % 16 == 0, "16x B_eff L-aligned");

    // Manual long tap where 8*M > 2^20: tap_length = 100000 at 16x -> R=50000, M=800000, 8*M=6,400,000
    Config cfg_mt = cfg16;
    cfg_mt.tap_length = 100000;
    const UpsamplePlan p_mt = plan_upsample(cfg_mt, 44100, 44100 * 60, 2);
    const std::size_t exp_nfft = next_fast_size_mult4(8ULL * 800000ULL);
    CHECK(p_mt.chunked && p_mt.nfft == exp_nfft, "manual long tap nfft=%zu expected=%zu", p_mt.nfft, exp_nfft);

    // Boundary error: N_fft < 2*M + L must throw
    bool threw_nfft = false;
    try {
      (void)plan_upsample(cfg16, 44100, 10000, 1, /*fft_size_override=*/16384);
    } catch (const std::exception&) {
      threw_nfft = true;
    }
    CHECK(threw_nfft, "expected error for N_fft < 2*M + L");
    std::printf("  always-streaming FFT: 4x/16x=%zu OS (B_eff=%zu), manual-tap(8M>2^20)=%zu OS, N_fft<2M+L rejected\n",
                p_long16.nfft, p_long16.chunk_out_frames, p_mt.nfft);
  }

  const std::size_t N = 300000;
  std::mt19937_64 rng(1234);
  std::normal_distribution<double> nd(0.0, 0.1);
  std::vector<double> x(N);
  for (std::size_t i = 0; i < N; ++i)
    x[i] = 0.3 * std::sin(2 * kPi * 440.0 * static_cast<double>(i) / 44100.0) + nd(rng);

  // 5b: 64-bit double mode: whole-FFT (via override) vs Overlap-Save (default N_target = 2^20)
  {
    Config cfg;
    cfg.precision = "double";
    cfg.target_rate_44k = 352800;
    cfg.tap_length = 12500;
    UpsamplePlan pb, ps;
    std::size_t bb = 0, bs = 0;
    const auto yb = upsample_mono(cfg, 44100, x, &pb, &bb, /*fft_size_override=*/4000000);
    const auto ys = upsample_mono(cfg, 44100, x, &ps, &bs, /*fft_size_override=*/0);
    CHECK(!pb.chunked && ps.chunked && bs > 1, "double chunked flags: %d %d blocks=%zu", pb.chunked, ps.chunked, bs);
    CHECK(yb.size() == ys.size(), "size mismatch");
    double se = 0, sr = 0;
    for (std::size_t i = 0; i < yb.size(); ++i) {
      se += (yb[i] - ys[i]) * (yb[i] - ys[i]);
      sr += yb[i] * yb[i];
    }
    const double rel_db = 10 * std::log10(se / sr + 1e-300);
    std::printf("  double: whole nfft=%zu, chunked nfft=%zu (%zu blocks); error = %.1f dB re signal\n", pb.nfft, ps.nfft, bs, rel_db);
    CHECK(rel_db <= -280.0, "double error %.1f dB", rel_db);
  }

  // 5c: 107-bit Double-Double mode: whole-FFT (via override) vs Overlap-Save (default N_target = 2^20)
  {
    Config cfg;
    cfg.precision = "dd107";
    cfg.target_rate_44k = 352800;
    cfg.tap_length = 12500;
    UpsamplePlan pb = plan_upsample(cfg, 44100, x.size(), 1, /*fft_size_override=*/4000000);
    UpsamplePlan ps = plan_upsample(cfg, 44100, x.size(), 1, /*fft_size_override=*/0);
    std::vector<dd> yb, ys;
    const std::size_t bb = run_upsample_dd(cfg, pb, {x}, nullptr, [&](int, const dd* d, std::size_t n) { yb.assign(d, d + n); });
    const std::size_t bs = run_upsample_dd(cfg, ps, {x}, nullptr, [&](int, const dd* d, std::size_t n) { ys.assign(d, d + n); });
    CHECK(!pb.chunked && ps.chunked && bs > 1, "dd107 chunked flags: %d %d blocks=%zu", pb.chunked, ps.chunked, bs);
    CHECK(yb.size() == ys.size(), "dd107 size mismatch");
    dd se(0.0), sr(0.0);
    double max_diff = 0.0;
    for (std::size_t i = 0; i < yb.size(); ++i) {
      const dd diff = yb[i] - ys[i];
      max_diff = std::max(max_diff, std::fabs(dd_to_double(diff)));
      se += diff * diff;
      sr += yb[i] * yb[i];
    }
    const double rel_db = 10.0 * std::log10(std::max(1e-308, dd_to_double(se) / dd_to_double(sr)));
    const double max_db = 20.0 * std::log10(max_diff + 1e-308);
    std::printf("  dd107 : whole nfft=%zu (%zu blk), chunked nfft=%zu (%zu blocks); rms err = %.1f dB, max |diff| = %.3e (%.1f dB)\n",
                pb.nfft, bb, ps.nfft, bs, rel_db, max_diff, max_db);
    CHECK(max_db <= -600.0, "dd107 chunked error %.1f dB", max_db);
  }
}

// ------------------------------------------------------------------ 6. 107-bit DD suite ----
static void test_dd107_precision() {
  std::printf("[6] 107-bit Double-Double arithmetic, mixed-radix FFT & 220 dB impulse\n");

  {
    const dd s2 = dd_sqrt(dd(2.0));
    const double err_sqrt = std::fabs(dd_to_double(s2 * s2 - dd(2.0)));
    dd s, c;
    dd_sincos_pi(dd(1.0) / dd(3.0), s, c);
    const double err_sin = std::fabs(dd_to_double(s - dd_sqrt(dd(3.0)) * 0.5));
    const double err_cos = std::fabs(dd_to_double(c - dd(0.5)));
    const dd id_sc = s * s + c * c - dd(1.0);
    const double err_trig = std::fabs(dd_to_double(id_sc));
    const dd g6 = dd_db_to_lin(6.0);
    const dd g20 = dd_db_to_lin(20.0);
    const double err_db20 = std::fabs(dd_to_double(g20 - dd(10.0))) / 10.0;
    std::printf("  dd math err: sqrt2=%.2e, sin=%.2e, cos=%.2e, s^2+c^2-1=%.2e, 20dB=%.2e (6dB=%.15f)\n",
                err_sqrt, err_sin, err_cos, err_trig, err_db20, dd_to_double(g6));
    CHECK(err_sqrt < 1e-30, "sqrt err=%.3e", err_sqrt);
    CHECK(err_sin < 1e-30 && err_cos < 1e-30 && err_trig < 1e-30, "trig err=%.3e", err_trig);
    CHECK(err_db20 < 1e-30, "db20 err=%.3e", err_db20);
  }

  {
    const std::size_t N = 14400;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<dd> x(N), y(N);
    for (std::size_t i = 0; i < N; ++i) x[i] = dd(u(rng)) + dd(u(rng) * 1e-16);
    DdRealFft fft(N, 4);
    std::vector<DdRealFft::Complex> spec(fft.half_complex_size());
    fft.forward(x.data(), spec.data());
    fft.inverse(spec.data(), y.data());
    const dd inv_m = dd(1.0) / dd::from_int64(static_cast<std::int64_t>(N / 2));
    double max_err = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      const dd diff = y[i] * inv_m - x[i];
      max_err = std::max(max_err, std::fabs(dd_to_double(diff)));
    }
    const double err_db = 20.0 * std::log10(max_err + 1e-308);
    std::printf("  DdRealFft(N=%zu, mixed 2/3/4/5) roundtrip max error = %.3e (%.1f dB)\n", N, max_err, err_db);
    CHECK(err_db <= -580.0, "DdRealFft roundtrip %.1f dB", err_db);
  }

  {
    Config cfg;
    cfg.precision = "dd107";
    cfg.target_rate_44k = 352800;
    cfg.stopband_db = 220.0;
    cfg.tap_length = 8000;  // input-rate equivalent (R=4000 -> 64,001 output taps at 8x)
    const std::size_t N = 16384, c0 = 8192;
    std::vector<double> x(N, 0.0);
    x[c0] = 1.0;
    UpsamplePlan plan = plan_upsample(cfg, 44100, N, 1);
    std::vector<dd> y;
    run_upsample_dd(cfg, plan, {x}, nullptr, [&](int, const dd* d, std::size_t n) { y.assign(d, d + n); });
    const std::size_t c = c0 * 8;
    double asym = 0.0;
    for (std::size_t k = 1; k <= 40000; ++k) {
      asym = std::max(asym, std::fabs(dd_to_double(y[c + k] - y[c - k])));
    }
    const double peak = dd_to_double(y[c]);
    const double asym_db = 20.0 * std::log10(asym / peak + 1e-308);
    DdRealFft fft(y.size(), 4);
    std::vector<DdRealFft::Complex> sp(fft.half_complex_size());
    fft.forward(y.data(), sp.data());
    const double ref = std::hypot(dd_to_double(sp[0].re), dd_to_double(sp[0].im));
    const double df = 352800.0 / static_cast<double>(y.size());
    double worst = 0.0;
    for (std::size_t k = 0; k < sp.size(); ++k) {
      if (static_cast<double>(k) * df >= 22500.0) {
        const double mag = std::hypot(dd_to_double(sp[k].re), dd_to_double(sp[k].im));
        worst = std::max(worst, mag / ref);
      }
    }
    const double sb_db = 20.0 * std::log10(worst + 1e-308);
    std::printf("  dd107 impulse (220 dB target): asymmetry = %.3e (%.1f dB), stopband (>=22.5k) = %.1f dB\n",
                asym, asym_db, sb_db);
    CHECK(asym_db <= -580.0, "dd107 asym %.1f dB", asym_db);
    CHECK(sb_db <= -210.0, "dd107 stopband %.1f dB", sb_db);
  }
}

// ------------------------------------------------------------------ 7. 128/256-bit & Ultra-Long Plans
template <class T>
static void check_mp_engine(const char* name, const char* prec_str, double max_math_err, double max_fft_db,
                            double max_asym_db) {
  using MT = MpTraits<T>;
  const T s2 = MT::sqrt(MT::from_double(2.0));
  const double err_sqrt = std::fabs(MT::to_double(s2 * s2 - MT::from_double(2.0)));
  T s, c;
  MT::sincos_pi(MT::from_double(1.0) / 3.0, s, c);
  const double err_sin = std::fabs(MT::to_double(s - MT::sqrt(MT::from_double(3.0)) * 0.5));
  const double err_cos = std::fabs(MT::to_double(c - MT::from_double(0.5)));
  const double err_trig = std::fabs(MT::to_double(s * s + c * c - MT::from_double(1.0)));
  const double err_db20 = std::fabs(MT::to_double(MT::db_to_lin(20.0) - MT::from_double(10.0))) / 10.0;
  std::printf("  %s math err: sqrt2=%.2e, sin=%.2e, cos=%.2e, s^2+c^2-1=%.2e, 20dB=%.2e\n", name,
              err_sqrt, err_sin, err_cos, err_trig, err_db20);
  CHECK(err_sqrt <= max_math_err, "%s sqrt err=%.3e", name, err_sqrt);
  CHECK(err_sin <= max_math_err && err_cos <= max_math_err && err_trig <= max_math_err, "%s trig err=%.3e", name,
        err_trig);
  CHECK(err_db20 <= max_math_err, "%s db20 err=%.3e", name, err_db20);

  const std::size_t N = 3600;
  std::mt19937_64 rng(77);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<T> x(N), y(N);
  for (std::size_t i = 0; i < N; ++i) x[i] = MT::from_double(u(rng)) + MT::from_double(u(rng) * 1e-16);
  RealFftT<T> fft(N, 4);
  std::vector<typename RealFftT<T>::Complex> spec(fft.half_complex_size());
  fft.forward(x.data(), spec.data());
  fft.inverse(spec.data(), y.data());
  const T inv_m = MT::from_double(1.0) / MT::from_int64(static_cast<std::int64_t>(N / 2));
  double max_err = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    max_err = std::max(max_err, std::fabs(MT::to_double(y[i] * inv_m - x[i])));
  }
  const double err_db = 20.0 * std::log10(max_err + 1e-308);
  std::printf("  %s RealFftT(N=%zu, 2/3/4/5) roundtrip max error = %.3e (%.1f dB)\n", name, N, max_err, err_db);
  CHECK(err_db <= max_fft_db, "%s fft roundtrip %.1f dB", name, err_db);

  Config cfg;
  cfg.precision = prec_str;
  cfg.target_rate_44k = 352800;
  cfg.stopband_db = 260.0;
  cfg.tap_length = 2000;  // input-rate equivalent (R=1000 -> 16,001 output taps at 8x)
  const std::size_t Nin = 4096, c0 = 2048;
  std::vector<double> imp(Nin, 0.0);
  imp[c0] = 1.0;
  UpsamplePlan plan = plan_upsample(cfg, 44100, Nin, 1);
  std::vector<T> out;
  run_upsample_t<T>(cfg, plan, {imp}, nullptr, [&](int, const T* d, std::size_t n) { out.assign(d, d + n); });
  const std::size_t cidx = c0 * 8;
  double asym = 0.0;
  for (std::size_t k = 1; k <= 8000; ++k) {
    asym = std::max(asym, std::fabs(MT::to_double(out[cidx + k] - out[cidx - k])));
  }
  const double peak = MT::to_double(out[cidx]);
  const double asym_db = 20.0 * std::log10(asym / peak + 1e-308);
  RealFftT<T> sfft(out.size(), 4);
  std::vector<typename RealFftT<T>::Complex> sp(sfft.half_complex_size());
  sfft.forward(out.data(), sp.data());
  const double ref = std::hypot(MT::to_double(sp[0].re), MT::to_double(sp[0].im));
  const double df = 352800.0 / static_cast<double>(out.size());
  double worst = 0.0;
  for (std::size_t k = 0; k < sp.size(); ++k) {
    if (static_cast<double>(k) * df >= 23500.0) {
      worst = std::max(worst, std::hypot(MT::to_double(sp[k].re), MT::to_double(sp[k].im)) / ref);
    }
  }
  const double sb_db = 20.0 * std::log10(worst + 1e-308);
  std::printf("  %s impulse (260 dB target): asymmetry = %.3e (%.1f dB), stopband (>=23.5k) = %.1f dB\n",
              name, asym, asym_db, sb_db);
  CHECK(asym_db <= max_asym_db, "%s asym %.1f dB", name, asym_db);
  CHECK(sb_db <= -250.0, "%s stopband %.1f dB", name, sb_db);
}

static void test_fp128_fp256_and_ultra_long_plans() {
  std::printf("[7] 128-bit (fp128) & 256-bit (fp256) precision + V2 default 16384 & ultra-long tap plans\n");
  Config def_cfg;
  CHECK(def_cfg.tap_length == 16384, "default tap_length=%lld", static_cast<long long>(def_cfg.tap_length));
  const UpsamplePlan p4x = plan_upsample(def_cfg, 44100, 44100 * 60, 2);
  CHECK(p4x.taps == 65537, "4x default plan taps=%lld", static_cast<long long>(p4x.taps));
  def_cfg.target_rate_44k = 352800;
  const UpsamplePlan p8x = plan_upsample(def_cfg, 44100, 44100 * 60, 2);
  CHECK(p8x.taps == 131073, "8x default plan taps=%lld", static_cast<long long>(p8x.taps));
  def_cfg.target_rate_44k = 705600;
  const UpsamplePlan p16x = plan_upsample(def_cfg, 44100, 44100 * 60, 2);
  CHECK(p16x.taps == 262145, "16x default plan taps=%lld", static_cast<long long>(p16x.taps));
  std::printf("  V2 default tap_length=16384: 4x taps=%lld, 8x taps=%lld, 16x taps=%lld (nfft=%zu, est=%.2f GiB)\n",
              static_cast<long long>(p4x.taps), static_cast<long long>(p8x.taps), static_cast<long long>(p16x.taps),
              p16x.nfft, static_cast<double>(p16x.estimated_bytes) / (1024.0 * 1024.0 * 1024.0));

  // Verify >10-billion output tap planning (no fixed 10B cap and no artificial RAM budget cap!)
  Config cfg_ultra;
  cfg_ultra.precision = "double";
  cfg_ultra.target_rate_44k = 705600;
  cfg_ultra.tap_length = 1000000000LL;  // 1B input taps -> 16,000,000,001 output taps at 16x!
  validate_config(cfg_ultra);
  const UpsamplePlan p_ultra = plan_upsample(cfg_ultra, 44100, 44100 * 60, 2);
  CHECK(p_ultra.taps == 16000000001LL, "16B output tap plan taps=%lld", static_cast<long long>(p_ultra.taps));
  std::printf("  ultra-long 16B output tap plan (double, budget-free): taps=%lld nfft=%zu est=%.1f GiB\n",
              static_cast<long long>(p_ultra.taps), p_ultra.nfft,
              static_cast<double>(p_ultra.estimated_bytes) / (1024.0 * 1024.0 * 1024.0));

  check_mp_engine<fp128>("fp128", "fp128", 1e-45, -900.0, -900.0);
  check_mp_engine<fp256>("fp256", "fp256", 1e-76, -1500.0, -1500.0);
}

// ------------------------------------------------------------------ 8. 16x noise floor -----
static void test_16x_noise_floor() {
  std::printf("[8] Phase 1: 16x upsampling (705.6 kHz & 768 kHz) stopband & noise floor (dd107 -180 dB)\n");
  for (int in_rate : {44100, 48000}) {
    Config cfg;
    cfg.precision = "dd107";
    cfg.stopband_db = 180.0;
    cfg.tap_length = 16384;
    cfg.target_rate_44k = 705600;
    cfg.target_rate_48k = 768000;

    // Coherent ~1 kHz full-scale sine on a power-of-2 grid (Nin=16384 -> Nout=262144=2^18, zero leakage!)
    const std::size_t Nin = 16384;
    const std::size_t fund_bin = static_cast<std::size_t>(std::llround(1000.0 * static_cast<double>(Nin) / static_cast<double>(in_rate)));
    std::vector<double> x(Nin);
    for (std::size_t i = 0; i < Nin; ++i) {
      x[i] = std::sin(2.0 * kPi * static_cast<double>(fund_bin) * static_cast<double>(i) / static_cast<double>(Nin));
    }
    // Periodic halo (since x has exact integer `fund_bin` cycles in Nin!) so edges have zero transient leakage!
    Halo halo;
    halo.left = {x};
    halo.right = {x};
    UpsamplePlan plan = plan_upsample(cfg, in_rate, Nin, 1);
    CHECK(plan.L == 16, "L=%d", plan.L);
    std::vector<dd> y;
    run_upsample_dd(cfg, plan, {x}, &halo, [&](int, const dd* d, std::size_t n) { y.assign(d, d + n); });
    CHECK(y.size() == Nin * 16, "y.size=%zu", y.size());

    DdRealFft fft(y.size(), 4);
    std::vector<DdRealFft::Complex> sp(fft.half_complex_size());
    fft.forward(y.data(), sp.data());
    const double fund = std::hypot(dd_to_double(sp[fund_bin].re), dd_to_double(sp[fund_bin].im));
    double max_spur = 0.0;
    for (std::size_t k = 0; k < sp.size(); ++k) {
      if (k == fund_bin) continue;
      const double m = std::hypot(dd_to_double(sp[k].re), dd_to_double(sp[k].im));
      max_spur = std::max(max_spur, m);
    }
    const double spur_db = 20.0 * std::log10(max_spur / fund + 1e-308);
    std::printf("  %d -> %d Hz (16x, dd107, 180 dB): max image/noise floor = %.1f dB re ~1 kHz\n",
                in_rate, plan.out_rate, spur_db);
    CHECK(spur_db <= -178.0, "16x spur_db=%.1f dB", spur_db);
  }
}

// ------------------------------------------------------------------ 9. Tap invariance, reserved 0 & migration warn
static void test_tap_invariance_and_reserved_zero() {
  std::printf("[9] Phase 1b/Step 2: input-rate tap_length invariance (4x vs 8x vs 16x), tap_length=0 full-track & legacy >1M warning\n");
  Config c4, c8, c16;
  c4.precision = c8.precision = c16.precision = "double";
  c4.tap_length = c8.tap_length = c16.tap_length = 4096;  // R = 2048
  c4.stopband_db = c8.stopband_db = c16.stopband_db = 150.0;
  c4.target_rate_44k = 176400;
  c8.target_rate_44k = 352800;
  c16.target_rate_44k = 705600;

  const std::size_t Nin = 16384, c0 = 8192;
  std::vector<double> imp(Nin, 0.0);
  imp[c0] = 1.0;

  UpsamplePlan p4, p8, p16;
  const auto y4 = upsample_mono(c4, 44100, imp, &p4);
  const auto y8 = upsample_mono(c8, 44100, imp, &p8);
  const auto y16 = upsample_mono(c16, 44100, imp, &p16);

  CHECK(p4.H == 2048 && p8.H == 2048 && p16.H == 2048, "H4=%lld H8=%lld H16=%lld",
        static_cast<long long>(p4.H), static_cast<long long>(p8.H), static_cast<long long>(p16.H));
  CHECK(p4.taps == 2 * 4 * 2048 + 1 && p8.taps == 2 * 8 * 2048 + 1 && p16.taps == 2 * 16 * 2048 + 1,
        "taps4=%lld taps8=%lld taps16=%lld", static_cast<long long>(p4.taps),
        static_cast<long long>(p8.taps), static_cast<long long>(p16.taps));

  // Compare frequency response (-6 dB cutoff Hz and -120 dB stopband onset Hz)
  auto measure_edges = [](const std::vector<double>& y, double fs_out, double& f_6db, double& f_120db) {
    const auto mag = spectrum(y, false);
    const double ref = mag[0];
    const double df = fs_out / static_cast<double>(y.size());
    f_6db = f_120db = 0.0;
    for (std::size_t k = 1; k < mag.size(); ++k) {
      const double db = 20.0 * std::log10(mag[k] / ref + 1e-300);
      if (f_6db == 0.0 && db <= -6.0) f_6db = static_cast<double>(k) * df;
      if (f_120db == 0.0 && db <= -120.0) {
        f_120db = static_cast<double>(k) * df;
        break;
      }
    }
  };
  double f6_4 = 0, f120_4 = 0, f6_8 = 0, f120_8 = 0, f6_16 = 0, f120_16 = 0;
  measure_edges(y4, 176400.0, f6_4, f120_4);
  measure_edges(y8, 352800.0, f6_8, f120_8);
  measure_edges(y16, 705600.0, f6_16, f120_16);
  const double bw4 = f120_4 - f6_4, bw8 = f120_8 - f6_8, bw16 = f120_16 - f6_16;
  std::printf("  4x : f(-6dB)=%.2f Hz, f(-120dB)=%.2f Hz, span=%.2f Hz\n", f6_4, f120_4, bw4);
  std::printf("  8x : f(-6dB)=%.2f Hz, f(-120dB)=%.2f Hz, span=%.2f Hz\n", f6_8, f120_8, bw8);
  std::printf("  16x: f(-6dB)=%.2f Hz, f(-120dB)=%.2f Hz, span=%.2f Hz\n", f6_16, f120_16, bw16);
  CHECK(std::fabs(f6_4 - f6_8) < 3.0 && std::fabs(f6_8 - f6_16) < 3.0 &&
            std::fabs(bw4 - bw8) < 3.0 && std::fabs(bw8 - bw16) < 3.0,
        "transition mismatch: %.2f vs %.2f vs %.2f", bw4, bw8, bw16);

  // Step 2: tap_length = 0 (full-track length) is valid; tap_length in {-1, 1, 2} must be rejected
  Config c_zero;
  c_zero.tap_length = 0;
  validate_config(c_zero);
  for (std::int64_t bad_tap : {-1LL, 1LL, 2LL}) {
    Config c_bad;
    c_bad.tap_length = bad_tap;
    bool threw = false;
    try {
      validate_config(c_bad);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw, "expected error for invalid tap_length=%lld", static_cast<long long>(bad_tap));
  }
  std::printf("  tap_length=0 (full-track) accepted; invalid values {-1, 1, 2} rejected\n");

  // Legacy tap_length = 10,000,000 (> 1,000,000): valid but emits migration warning + estimated_tap_length_out
  Config c_legacy;
  c_legacy.tap_length = 10000000;
  validate_config(c_legacy);
  const auto lw = config_warnings(c_legacy);
  CHECK(!lw.empty() && lw[0].find("tap_length notice") != std::string::npos, "missing legacy >1M tap warning");
  const fs::path ldir = fs::temp_directory_path() / "upsampler_test_legacy_tap";
  fs::remove_all(ldir);
  fs::create_directories(ldir);
  write_wav_f64(ldir / "t.wav", 44100, std::vector<double>(4410, 0.1));
  std::ostringstream ljs;
  CHECK(inspect_album_json(c_legacy, ldir, ljs) == 0, "inspect legacy tap_length");
  const std::string ls = ljs.str();
  CHECK(ls.find("\"estimated_tap_length_out\":40000001") != std::string::npos,
        "expected 4x output taps 40000001 in inspect json");
  CHECK(ls.find("Large tap_length migration detail") != std::string::npos,
        "expected detailed migration warning with effective output taps / nfft / RAM");
  fs::remove_all(ldir);
}

// ------------------------------------------------------------------ 10. RAM limit removal & physical RAM warning
static void test_memory_limit_prewarning() {
  std::printf("[10] Phase 1b: legacy max_memory_gb ignored, non-blocking physical RAM pre-warning (PCM & DSD)\n");
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_memguard";
  fs::remove_all(dir);
  fs::create_directories(dir / "pcm");
  fs::create_directories(dir / "dsd");

  // Verify legacy TOML containing system.max_memory_gb = 0.01 loads without error and sets notice flag
  const fs::path legacy_toml = dir / "legacy.toml";
  {
    std::ofstream tf(legacy_toml);
    tf << "[system]\nmax_memory_gb = 0.01\nthreads = 0\n\n[output]\nformat = \"wv\"\nsample_format = \"float\"\nbit_depth = 32\ntarget_rate_44k = 705600\n";
  }
  Config cfg = load_config(legacy_toml.string());
  CHECK(cfg.legacy_max_memory_gb_ignored, "legacy max_memory_gb should be marked ignored");
  cfg.precision = "fp256";
  cfg.target_rate_44k = 705600;
  cfg.tap_length = 2048;

  // Short 0.25 s PCM & DSD64 inputs -> at 16x fp256 needs ~100+ MiB (triggers warning when simulated avail RAM = 32 MiB)
  write_wav_f64(dir / "pcm" / "clip.wav", 44100, std::vector<double>(44100 / 4, 0.1));
  const int dsd_rate = 2822400;
  const std::size_t nbits = static_cast<std::size_t>(dsd_rate) / 4;
  write_dsf(dir / "dsd" / "clip.dsf", dsd_rate, std::vector<std::uint8_t>((nbits + 7) / 8, 0x69), nbits);

  // Simulate constrained OS physical RAM (64 MiB total, 32 MiB available) so ram_warning fires deterministically
  set_system_ram_override(64ULL * 1024ULL * 1024ULL, 32ULL * 1024ULL * 1024ULL);
  for (const char* sub : {"pcm", "dsd"}) {
    std::ostringstream js;
    CHECK(inspect_album_json(cfg, dir / sub, js) == 0, "inspect_album_json(%s) failed", sub);
    const std::string s = js.str();
    CHECK(s.find("\"ram_warning\":true") != std::string::npos, "%s missing ram_warning=true", sub);
    CHECK(s.find("\"estimated_peak_ram_mb\":") != std::string::npos, "%s missing estimated_peak_ram_mb", sub);
    CHECK(s.find("\"estimated_tap_length_out\":") != std::string::npos, "%s missing estimated_tap_length_out", sub);
    CHECK(s.find("Physical RAM warning") != std::string::npos, "%s missing physical RAM warning text", sub);

    // Must NOT block or throw! Execution proceeds cleanly despite ram_warning.
    CHECK(process_album(cfg, dir / sub, dir / (std::string(sub) + "_out"), false) == 0,
          "%s process_album should NOT be blocked by RAM warning", sub);
    CHECK(fs::exists(dir / (std::string(sub) + "_out") / "clip.wv"), "%s output .wv missing", sub);
    std::printf("  %s 16x fp256: ram_warning=true emitted and process_album completed without blocking\n", sub);
  }
  set_system_ram_override(0, 0);
  fs::remove_all(dir);
}

// ------------------------------------------------------------------ 11. Format boundaries & W64
static void test_format_boundaries_and_w64() {
  std::printf("[11] Phase 1: RF64 auto-switch, .w64 input, 16x 24/32-bit FLAC & DSD +6 dB ISP clip-free\n");
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_fmt";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // 11a: Verify default RF64 threshold is 3.8 GiB (< 4 GiB) and test RF64 header generation + readback
  CHECK(get_rf64_threshold_bytes() == 3800ULL * 1024ULL * 1024ULL, "default rf64 threshold");
  {
    set_rf64_threshold_bytes(4096);  // Trigger RF64 path with small payload (zero NVMe wear!)
    std::vector<std::int32_t> samples(4096, 1234567);
    const fs::path rf64_path = dir / "auto_rf64.wav";
    Metadata md;
    md.fields.push_back({"TITLE", "RF64 Test"});
    write_wav_int(rf64_path, 705600, 2, 32, samples.data(), 2048, md);
    set_rf64_threshold_bytes(0);  // Restore default 3.8 GiB

    std::ifstream rf(rf64_path, std::ios::binary);
    char magic[4] = {};
    rf.read(magic, 4);
    CHECK(std::memcmp(magic, "RF64", 4) == 0, "expected RF64 magic, got %.4s", magic);
    const PcmTrack rt = read_pcm(rf64_path);
    CHECK(rt.rate == 705600 && rt.channels() == 2 && rt.frames() == 2048, "rf64 readback");
    CHECK(std::fabs(rt.ch[0][0] * 2147483648.0 - 1234567.0) < 1e-3, "rf64 sample match");
    std::printf("  RF64 auto-switch: header magic='%.4s', 705.6 kHz 32-bit readback exact\n", magic);
  }

  // 11b: Sony Wave64 (.w64) input decode & tag-skip warning
  {
    const fs::path w64_in = dir / "w64_in";
    fs::create_directories(w64_in);
    const fs::path w64_file = w64_in / "track.w64";
    SF_INFO info{};
    info.samplerate = 48000;
    info.channels = 2;
    info.format = SF_FORMAT_W64 | SF_FORMAT_PCM_24;
    SNDFILE* sf = sf_open(w64_file.string().c_str(), SFM_WRITE, &info);
    CHECK(sf != nullptr, "sf_open W64 write");
    std::vector<double> w64_pcm(4800 * 2);
    for (std::size_t i = 0; i < 4800; ++i) {
      const double v = 0.25 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / 48000.0);
      w64_pcm[2 * i] = v;
      w64_pcm[2 * i + 1] = -v;
    }
    sf_writef_double(sf, w64_pcm.data(), 4800);
    sf_close(sf);

    Config cfg;
    cfg.precision = "double";
    cfg.output_format = "flac";
    cfg.sample_format = "int";
    cfg.bit_depth = 32;
    cfg.target_rate_48k = 768000;
    cfg.tap_length = 2048;
    std::ostringstream js;
    CHECK(inspect_album_json(cfg, w64_in, js) == 0, "inspect .w64");
    CHECK(js.str().find("\"is_w64\":true") != std::string::npos, ".w64 flag");
    CHECK(js.str().find("\"tags_supported\":false") != std::string::npos, ".w64 tags_supported=false");

    CHECK(process_album(cfg, w64_in, dir / "w64_out", false) == 0, "process .w64 -> 768k FLAC");
    const PcmTrack out_tr = read_pcm(dir / "w64_out" / "track.flac");
    CHECK(out_tr.rate == 768000 && out_tr.channels() == 2 && out_tr.frames() == 4800 * 16, "w64 16x frames");
    std::printf("  Wave64 (.w64) 48 kHz -> 768 kHz (16x) decode & warning verified\n");
  }

  // 11c: 16x (705.6k & 768kHz) 24-bit and 32-bit FLAC bit-exact roundtrip + compatibility warnings
  for (int rate : {705600, 768000}) {
    for (int bits : {24, 32}) {
      const std::size_t frames = 4096;
      std::vector<std::int32_t> orig(frames * 2);
      std::mt19937_64 rng(static_cast<unsigned>(rate + bits));
      const std::int32_t lim = (bits == 24) ? ((1 << 23) - 1) : 2147483647;
      std::uniform_int_distribution<std::int32_t> dist(-lim, lim);
      for (auto& v : orig) v = dist(rng);

      const fs::path fp = dir / ("rt_" + std::to_string(rate) + "_" + std::to_string(bits) + ".flac");
      Metadata md;
      md.fields.push_back({"TITLE", "16x FLAC"});
      write_flac(fp, rate, 2, bits, orig.data(), frames, md);
      const FlacData dec = read_flac(fp);
      CHECK(dec.rate == rate && dec.bits == bits && dec.s == orig,
            "16x FLAC mismatch rate=%d bits=%d", rate, bits);
    }
  }
  {
    Config c_warn;
    c_warn.output_format = "flac";
    c_warn.bit_depth = 32;
    c_warn.target_rate_44k = 705600;
    const auto ws = config_warnings(c_warn, true);
    CHECK(ws.size() >= 2, "expected >=2 FLAC compatibility warnings (16x + 32-bit), got %zu", ws.size());
    std::printf("  16x FLAC (705.6k & 768k, 24/32-bit) bit-exact roundtrip & %zu warnings verified\n", ws.size());
  }

  // 11d: DSD input +6 dB ISP source -> 2-pass auto attenuation -> zero clipping
  {
    const int dsd_rate = 2822400;
    const std::size_t nbits = static_cast<std::size_t>(dsd_rate) / 2;  // 0.5 s
    std::vector<std::uint8_t> bytes((nbits + 7) / 8, 0);
    // Amplitude 0.62 in 1-bit SDM * +6 dB (x1.995) => ~1.24 (> +1.8 dBFS ISP!)
    double i1 = 0, i2 = 0, out = 1.0;
    for (std::size_t n = 0; n < nbits; ++n) {
      const double u = 0.62 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(n) / dsd_rate);
      i1 += u - out;
      i2 += i1 - out;
      out = i2 >= 0 ? 1.0 : -1.0;
      if (out > 0) bytes[n >> 3] |= static_cast<std::uint8_t>(1u << (n & 7));
    }
    const fs::path dsd_in = dir / "dsd_isp_in";
    fs::create_directories(dsd_in);
    write_dsf(dsd_in / "hot.dsf", dsd_rate, bytes, nbits);

    Config cfg;
    cfg.precision = "double";
    cfg.output_format = "wav";
    cfg.sample_format = "float";
    cfg.bit_depth = 64;
    cfg.normalize_peaks = true;
    cfg.target_peak_dbfs = -0.1;
    CHECK(process_album(cfg, dsd_in, dir / "dsd_isp_out", false) == 0, "DSD ISP 2-pass");
    const PcmTrack res = read_pcm(dir / "dsd_isp_out" / "hot.wav");
    double max_abs = 0.0;
    for (double v : res.ch[0]) max_abs = std::max(max_abs, std::fabs(v));
    const double ceiling = db_to_lin(-0.1);
    std::printf("  DSD +6 dB hot source 2-pass output peak = %.6f (target ceiling %.6f)\n", max_abs, ceiling);
    CHECK(std::fabs(max_abs - ceiling) < 1e-5 && max_abs < 1.0, "DSD ISP peak=%g", max_abs);
  }

  fs::remove_all(dir);
}

// ------------------------------------------------------------------ 12. WavPack roundtrip & DSD
namespace {
struct WvMemFile {
  FILE* fp = nullptr;
};
int test_wv_block_out(void* id, void* data, int32_t bcount) {
  auto* m = static_cast<WvMemFile*>(id);
  return (std::fwrite(data, 1, static_cast<std::size_t>(bcount), m->fp) == static_cast<std::size_t>(bcount)) ? 1 : 0;
}
}  // namespace

static void write_test_wavpack_dsd(const fs::path& p, int dsd_1bit_rate, const std::vector<std::uint8_t>& msb_bytes) {
  WvMemFile mf;
  mf.fp = std::fopen(p.string().c_str(), "wb");
  WavpackContext* wpc = WavpackOpenFileOutput(test_wv_block_out, &mf, nullptr);
  WavpackConfig cfg{};
  cfg.sample_rate = dsd_1bit_rate / 8;  // byte rate (352800 for DSD64)
  cfg.num_channels = 1;
  cfg.channel_mask = 0x4;
  cfg.bits_per_sample = 8;
  cfg.bytes_per_sample = 1;
  cfg.qmode = QMODE_DSD_MSB_FIRST;
  WavpackSetConfiguration64(wpc, &cfg, static_cast<int64_t>(msb_bytes.size()), nullptr);
  WavpackPackInit(wpc);
  std::vector<std::int32_t> words(msb_bytes.size());
  for (std::size_t i = 0; i < msb_bytes.size(); ++i) words[i] = msb_bytes[i];
  WavpackPackSamples(wpc, words.data(), static_cast<uint32_t>(words.size()));
  WavpackFlushSamples(wpc);
  WavpackAppendTagItem(wpc, "Title", "WavPack DSD64 Test", 18);
  WavpackAppendTagItem(wpc, "Track", "01", 2);
  WavpackWriteTag(wpc);
  WavpackCloseFile(wpc);
  std::fclose(mf.fp);
}

static void test_wavpack_roundtrip_and_dsd() {
  std::printf("[12] Phase 1: WavPack (.wv) 16x 24/32i & 32f roundtrip, WavPack DSD & >2 MB APEv2 artwork\n");
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_wv";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // Build rich APEv2 metadata + 2.5 MiB cover art (> standard 1 MB limit, up to 16 MB supported!)
  Metadata md;
  md.fields = {
      {"TITLE", "Symphony in 16x"},
      {"ARTIST", "Antigravity Ensemble"},
      {"ALBUM", "WavPack 768k Suite"},
      {"ALBUMARTIST", "Conductor X"},
      {"TRACKNUMBER", "3"},
      {"DISCNUMBER", "2"},
      {"DATE", "2026"},
      {"GENRE", "Classical"},
  };
  Picture art;
  art.mime = "image/png";
  art.description = "HighRes Cover";
  art.type = 3;
  art.data.resize(2500 * 1024);  // ~2.5 MiB binary cover art
  // Valid PNG magic header + deterministic payload
  const std::uint8_t png_sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::memcpy(art.data.data(), png_sig, 8);
  for (std::size_t i = 8; i < art.data.size(); ++i) art.data[i] = static_cast<std::uint8_t>((i * 131u + 17u) & 0xFFu);
  md.pictures.push_back(art);

  // 12a: 24-bit & 32-bit integer WavPack at 705.6 kHz and 768 kHz
  for (int rate : {705600, 768000}) {
    for (int bits : {24, 32}) {
      const std::size_t frames = 4096;
      std::vector<std::int32_t> orig(frames * 2);
      std::mt19937_64 rng(static_cast<unsigned>(rate ^ bits));
      const std::int32_t lim = (bits == 24) ? ((1 << 23) - 1) : 2147483647;
      std::uniform_int_distribution<std::int32_t> dist(-lim, lim);
      for (auto& v : orig) v = dist(rng);

      const fs::path wvp = dir / ("pcm_" + std::to_string(rate) + "_" + std::to_string(bits) + ".wv");
      write_wavpack_int(wvp, rate, 2, bits, orig.data(), frames, md, 4);
      const PcmTrack dec = read_pcm(wvp);
      CHECK(dec.rate == rate && dec.channels() == 2 && dec.frames() == frames, "wv int dims");
      const double scale = std::ldexp(1.0, bits - 1);
      bool exact = true;
      for (std::size_t i = 0; i < frames; ++i) {
        for (int c = 0; c < 2; ++c) {
          const auto got = static_cast<std::int32_t>(std::llround(dec.ch[static_cast<std::size_t>(c)][i] * scale));
          if (got != orig[2 * i + static_cast<std::size_t>(c)]) {
            exact = false;
            break;
          }
        }
      }
      CHECK(exact, "WavPack %d Hz %d-bit int sample mismatch", rate, bits);
    }
  }

  // 12b: 32-bit float WavPack at 768 kHz + APEv2 tag & 2.5 MiB cover art readback
  {
    const std::size_t frames = 4096;
    std::vector<float> orig_f(frames * 2);
    std::mt19937_64 rng(999);
    std::uniform_real_distribution<float> dist(-0.98f, 0.98f);
    for (auto& v : orig_f) v = dist(rng);

    const fs::path wvf = dir / "float_768k.wv";
    write_wavpack_float(wvf, 768000, 2, orig_f.data(), frames, md, 4);
    const PcmTrack dec = read_pcm(wvf);
    CHECK(dec.rate == 768000 && dec.channels() == 2 && dec.frames() == frames, "wv float dims");
    bool exact_f = true;
    for (std::size_t i = 0; i < frames; ++i) {
      for (int c = 0; c < 2; ++c) {
        const float got = static_cast<float>(dec.ch[static_cast<std::size_t>(c)][i]);
        if (std::memcmp(&got, &orig_f[2 * i + static_cast<std::size_t>(c)], sizeof(float)) != 0) {
          exact_f = false;
          break;
        }
      }
    }
    CHECK(exact_f, "WavPack 768 kHz 32-bit float bit-exact mismatch");

    const Metadata rmd = read_metadata(wvf);
    CHECK(rmd.track == 3 && rmd.disc == 2, "wv APEv2 track=%d disc=%d", rmd.track, rmd.disc);
    CHECK(rmd.pictures.size() == 1, "wv APEv2 pictures=%zu", rmd.pictures.size());
    if (!rmd.pictures.empty()) {
      CHECK(rmd.pictures[0].mime == "image/png" && rmd.pictures[0].type == 3, "wv pic mime/type");
      CHECK(rmd.pictures[0].description == "HighRes Cover", "wv pic desc=%s", rmd.pictures[0].description.c_str());
      CHECK(rmd.pictures[0].data == art.data, "wv 2.5 MiB cover art byte mismatch");
    }
    std::printf("  WavPack 705.6k/768k (24/32i & 32f) bit-exact & 2.5 MiB APEv2 artwork verified\n");
  }

  // 12c: WavPack DSD64 (.wv) -> 16x (705.6 kHz) WavPack 32-bit int conversion
  {
    const int dsd_rate = 2822400;
    const std::size_t nbits = static_cast<std::size_t>(dsd_rate);  // 1.0 s
    std::vector<std::uint8_t> msb_bytes(nbits / 8, 0);
    double i1 = 0, i2 = 0, out = 1.0;
    for (std::size_t n = 0; n < nbits; ++n) {
      const double u = 0.25 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(n) / dsd_rate);
      i1 += u - out;
      i2 += i1 - out;
      out = i2 >= 0 ? 1.0 : -1.0;
      if (out > 0) msb_bytes[n >> 3] |= static_cast<std::uint8_t>(0x80u >> (n & 7));
    }
    const fs::path wv_dsd_in = dir / "wv_dsd_in";
    fs::create_directories(wv_dsd_in);
    write_test_wavpack_dsd(wv_dsd_in / "dsd64.wv", dsd_rate, msb_bytes);

    const TrackInfo ti = probe_track(wv_dsd_in / "dsd64.wv");
    CHECK(ti.is_dsd && ti.is_wavpack && ti.rate == 2822400 && ti.frames == nbits, "probe WavPack DSD");

    Config cfg;
    cfg.precision = "dd107";
    cfg.output_format = "wv";
    cfg.bit_depth = 32;
    cfg.sample_format = "int";
    cfg.target_rate_44k = 705600;
    cfg.normalize_peaks = false;
    CHECK(process_album(cfg, wv_dsd_in, dir / "wv_dsd_out", false) == 0, "WavPack DSD -> 705.6k .wv");

    const PcmTrack out_pcm = read_pcm(dir / "wv_dsd_out" / "dsd64.wv");
    CHECK(out_pcm.rate == 705600 && out_pcm.frames() == nbits / 4, "WavPack DSD 16x frames=%zu", out_pcm.frames());
    const double amp = sine_amplitude(out_pcm.ch[0], 70560, 352800, 500);  // 1000 Hz bin in 0.5s (df=2Hz -> bin 500)
    // 0.25 * +6 dB (~1.99526) ~= 0.4988
    std::printf("  WavPack DSD64 -> 705.6 kHz .wv amplitude = %.6f (expected ~0.499)\n", amp);
    CHECK(std::fabs(20.0 * std::log10(amp / (0.25 * db_to_lin(6.0)))) < 0.2, "WavPack DSD level");
    const Metadata out_md = read_metadata(dir / "wv_dsd_out" / "dsd64.wv");
    CHECK(out_md.track == 1, "WavPack DSD APEv2 tag preserved");

    // Verify WavPack DSD decimation is bit-identical to the existing DSF pipeline on the exact same 1-bit stream
    std::vector<std::uint8_t> lsb_bytes(msb_bytes.size(), 0);
    for (std::size_t i = 0; i < msb_bytes.size(); ++i) {
      std::uint8_t r = 0;
      for (int b = 0; b < 8; ++b)
        if (msb_bytes[i] & (0x80u >> b)) r |= static_cast<std::uint8_t>(1u << b);
      lsb_bytes[i] = r;
    }
    const fs::path dsf_ref = dir / "dsd64_ref.dsf";
    write_dsf(dsf_ref, dsd_rate, lsb_bytes, nbits);
    const PcmTrack dec_wv = decode_dsd(cfg, wv_dsd_in / "dsd64.wv", 705600);
    const PcmTrack dec_dsf = decode_dsd(cfg, dsf_ref, 705600);
    CHECK(dec_wv.frames() == dec_dsf.frames() && dec_wv.ch[0] == dec_dsf.ch[0],
          "WavPack DSD vs DSF decimation mismatch");
    std::printf("  WavPack DSD64 vs DSF decimation pipeline: bit-exact match (%zu frames)\n", dec_wv.frames());
  }

  fs::remove_all(dir);
}

// ------------------------------------------------------------------ 13. Headroom, RNE & DPSS
static void test_headroom_rne_and_dpss() {
  std::printf("[13] Phase 1 + 追加検討案: fixed headroom_db, deterministic RNE rounding & DPSS optimal filter\n");
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_hr_rne";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // 13a: Fixed headroom_db on above-target (+2.0 dBFS), below-target (-10.0 dBFS), silence (0.0), and normalize_peaks=false
  auto test_hr_case = [&](const char* tag, double amp_in, double expected_out_amp, bool normalize = true) {
    const fs::path in_d = dir / (std::string("in_") + tag);
    const fs::path out_d = dir / (std::string("out_") + tag);
    fs::create_directories(in_d);
    // Input already at target rate (352800 Hz) so filter is bypassed and exact gain arithmetic is isolated
    std::vector<double> sig(4096, 0.0);
    sig[100] = amp_in;
    sig[200] = -amp_in * 0.5;
    write_wav_f64(in_d / "t.wav", 352800, sig);

    Config cfg;
    cfg.precision = "dd107";
    cfg.output_format = "wav";
    cfg.sample_format = "float";
    cfg.bit_depth = 64;
    cfg.target_rate_44k = 352800;
    cfg.normalize_peaks = normalize;
    cfg.target_peak_dbfs = -0.1;
    cfg.headroom_db = -3.0;
    CHECK(process_album(cfg, in_d, out_d, false) == 0, "headroom case %s", tag);
    const PcmTrack y = read_pcm(out_d / "t.wav");
    CHECK(std::fabs(y.ch[0][100] - expected_out_amp) < 1e-12, "headroom %s got %.12f expected %.12f",
          tag, y.ch[0][100], expected_out_amp);
  };
  // Above target: peak 1.25 (> -0.1 dBFS) -> normalized to -0.1 dBFS, plus -3.0 dB headroom => -3.1 dBFS
  test_hr_case("above", 1.25, db_to_lin(-3.1), true);
  // Below target: peak 0.25 (~ -12.04 dBFS < -0.1 dBFS) -> G_peak=1.0, plus -3.0 dB headroom => 0.25 * 10^(-3/20)
  test_hr_case("below", 0.25, 0.25 * db_to_lin(-3.0), true);
  // 1-pass (normalize_peaks = false): peak 0.50 -> G_peak=1.0, plus -3.0 dB headroom => 0.50 * 10^(-3/20)
  test_hr_case("nonorm", 0.50, 0.50 * db_to_lin(-3.0), false);
  // Silence: peak 0.0 -> output exact 0.0 (no NaN/Inf)
  test_hr_case("silence", 0.0, 0.0, true);
  std::printf("  headroom_db (-3.0 dB): above-target, below-target, normalize_peaks=false, and silence exact\n");

  // 13b: Exact halfway (k + 0.5 LSB) Round-to-Nearest-Even (RNE) verification
  {
    const fs::path rne_in = dir / "rne_in";
    const fs::path rne_out = dir / "rne_out";
    fs::create_directories(rne_in);
    const double lsb24 = 1.0 / 8388608.0;  // Exact power of 2 (2^-23): k + 0.5 is exact in binary64!
    const double test_lsb_vals[] = {-3.5, -2.5, -1.5, -0.5, 0.0, +0.5, +1.5, +2.5, +3.5, +4.5};
    const std::int32_t expected_rne[] = {-4, -2, -2, 0, 0, 0, +2, +2, +4, +4};
    constexpr std::size_t M = sizeof(expected_rne) / sizeof(expected_rne[0]);
    std::vector<double> sig(M);
    for (std::size_t i = 0; i < M; ++i) sig[i] = test_lsb_vals[i] * lsb24;
    write_wav_f64(rne_in / "rne.wav", 352800, sig);

    for (const char* prec : {"double", "dd107", "fp256"}) {
      Config cfg;
      cfg.precision = prec;
      cfg.output_format = "flac";
      cfg.bit_depth = 24;
      cfg.sample_format = "int";
      cfg.target_rate_44k = 352800;
      cfg.dither = "none";
      cfg.normalize_peaks = false;
      cfg.headroom_db = 0.0;
      const fs::path od = rne_out / prec;
      CHECK(process_album(cfg, rne_in, od, false) == 0, "RNE %s", prec);
      const FlacData fd = read_flac(od / "rne.flac");
      CHECK(fd.s.size() == M, "RNE size");
      for (std::size_t i = 0; i < M; ++i) {
        CHECK(fd.s[i] == expected_rne[i], "RNE(%s) input %.1f LSB -> got %d expected %d",
              prec, test_lsb_vals[i], fd.s[i], expected_rne[i]);
      }
    }
    std::printf("  RNE halfway rounding (-3.5..+4.5 LSB -> even integers) verified across double/dd107/fp256\n");

    // 13b2: Exact halfway IEEE 754 float32 RNE verification (binary64 -> binary32 via .wv float32 output)
    const fs::path f32_in = dir / "rne_f32_in";
    const fs::path f32_out = dir / "rne_f32_out";
    fs::create_directories(f32_in);
    // In [0.5, 1.0), 1 ulp of float32 is 2^-24; half-ulp is 2^-25 (exact in binary64!).
    // 0.5 + 0*2^-24 + 2^-25 -> ties to even 0.5f
    // 0.5 + 1*2^-24 + 2^-25 -> ties to even 0.5f + 2*2^-24
    // -(0.5 + 0*2^-24 + 2^-25) -> ties to even -0.5f
    // -(0.5 + 1*2^-24 + 2^-25) -> ties to even -(0.5f + 2*2^-24)
    const double ulp = std::ldexp(1.0, -24);
    const double h_ulp = std::ldexp(1.0, -25);
    const std::vector<double> f32_src = {
        0.5 + h_ulp,
        0.5 + ulp + h_ulp,
        -(0.5 + h_ulp),
        -(0.5 + ulp + h_ulp),
    };
    const std::vector<float> f32_exp = {
        0.5f,
        static_cast<float>(0.5 + 2.0 * ulp),
        -0.5f,
        static_cast<float>(-(0.5 + 2.0 * ulp)),
    };
    write_wav_f64(f32_in / "f32rne.wav", 176400, f32_src);
    Config f32_cfg;
    f32_cfg.precision = "dd107";
    f32_cfg.output_format = "wv";
    f32_cfg.sample_format = "float";
    f32_cfg.bit_depth = 32;
    f32_cfg.target_rate_44k = 176400;
    f32_cfg.normalize_peaks = false;
    f32_cfg.headroom_db = 0.0;
    CHECK(process_album(f32_cfg, f32_in, f32_out, false) == 0, "float32 RNE pipeline");
    const PcmTrack f32_dec = read_pcm(f32_out / "f32rne.wv");
    CHECK(f32_dec.frames() == f32_exp.size(), "float32 RNE frames");
    for (std::size_t i = 0; i < f32_exp.size(); ++i) {
      const float got = static_cast<float>(f32_dec.ch[0][i]);
      CHECK(std::memcmp(&got, &f32_exp[i], sizeof(float)) == 0,
            "float32 RNE[%zu] got %.9g expected %.9g", i, got, f32_exp[i]);
    }
    std::printf("  RNE halfway rounding (binary64 -> binary32 float .wv ties-to-even) verified\n");
  }

  // 13c: DPSS (Slepian) short-tap exact optimal filter vs Kaiser (N=109 & N=33, dd107 & fp256)
  for (std::int64_t half : {16, 54}) {  // N = 33 (Stage 2 scale) & N = 109 (6.1 H_trans scale)
    const std::size_t N = static_cast<std::size_t>(2 * half + 1);
    const double fc = 0.25;
    const double W = (half == 16) ? 0.16 : 0.055;  // Short-tap transition half-bandwidth
    // Approximate equivalent Kaiser beta = pi * (N - 1) * W
    const double beta = kPi * static_cast<double>(2 * half) * W;

    KernelSpec ks_kaiser, ks_dpss;
    ks_kaiser.half = ks_dpss.half = half;
    ks_kaiser.fc = ks_dpss.fc = fc;
    ks_kaiser.beta = ks_dpss.beta = beta;
    ks_kaiser.window = WindowType::Kaiser;
    ks_dpss.window = WindowType::Dpss;
    ks_dpss.dpss_bandwidth = W;

    std::vector<fp256> hk(N), hd(N);
    fill_kernel_t<fp256>(ks_kaiser, hk.data(), 1);
    fill_kernel_t<fp256>(ks_dpss, hd.data(), 1);

    // Check exact 256-bit symmetry of DPSS kernel
    double max_asym = 0.0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(half); ++i) {
      max_asym = std::max(max_asym, std::fabs(MpTraits<fp256>::to_double(hd[i] - hd[N - 1 - i])));
    }
    CHECK(max_asym == 0.0, "DPSS fp256 symmetry=%g", max_asym);

    // Zero-pad to 4096-point fp256 FFT and compare integrated stopband energy for f >= fc + W
    const std::size_t Nfft = 4096;
    std::vector<fp256> pk(Nfft, fp256(0.0)), pd(Nfft, fp256(0.0));
    std::copy(hk.begin(), hk.end(), pk.begin());
    std::copy(hd.begin(), hd.end(), pd.begin());
    RealFftT<fp256> fft(Nfft, 2);
    std::vector<RealFftT<fp256>::Complex> sk(fft.half_complex_size()), sd(fft.half_complex_size());
    fft.forward(pk.data(), sk.data());
    fft.forward(pd.data(), sd.data());

    double e_sb_kaiser = 0.0, e_sb_dpss = 0.0;
    double max_sb_kaiser = 0.0, max_sb_dpss = 0.0;
    for (std::size_t b = 0; b < sk.size(); ++b) {
      const double f = static_cast<double>(b) / static_cast<double>(Nfft);
      if (f >= fc + W) {
        const double mk2 = std::pow(MpTraits<fp256>::to_double(sk[b].re), 2) +
                           std::pow(MpTraits<fp256>::to_double(sk[b].im), 2);
        const double md2 = std::pow(MpTraits<fp256>::to_double(sd[b].re), 2) +
                           std::pow(MpTraits<fp256>::to_double(sd[b].im), 2);
        e_sb_kaiser += mk2;
        e_sb_dpss += md2;
        max_sb_kaiser = std::max(max_sb_kaiser, std::sqrt(mk2));
        max_sb_dpss = std::max(max_sb_dpss, std::sqrt(md2));
      }
    }
    const double ek_db = 10.0 * std::log10(e_sb_kaiser + 1e-308);
    const double ed_db = 10.0 * std::log10(e_sb_dpss + 1e-308);
    std::printf("  DPSS vs Kaiser (N=%zu, W=%.3f): stopband energy Kaiser=%.1f dB vs DPSS=%.1f dB (gain %.1f dB)\n",
                N, W, ek_db, ed_db, ek_db - ed_db);
    CHECK(e_sb_dpss < e_sb_kaiser, "DPSS should strictly improve out-of-band energy (%.1f vs %.1f dB)", ed_db, ek_db);
  }

  fs::remove_all(dir);
}

// ------------------------------------------------------------------ 14. Phase 1a Main Target (4x f32 .wv)
static void test_main_target_default_wv_f32_4x() {
  std::printf("[14] Phase 1a: main target default (4x 176.4/192 kHz, 32-bit float .wv, ~15 MB APEv2 art & spectrum)\n");
  // Verify default Config matches V2.3.1+ specification (FLAC 24-bit int, compression level 5, 4x)
  const Config def;
  CHECK(def.output_format == "flac", "default format=%s", def.output_format.c_str());
  CHECK(def.sample_format == "int", "default sample_format=%s", def.sample_format.c_str());
  CHECK(def.bit_depth == 24, "default bit_depth=%d", def.bit_depth);
  CHECK(def.flac_compression_level == 5, "default flac_compression_level=%d", def.flac_compression_level);
  CHECK(def.target_rate_44k == 176400, "default target_rate_44k=%d", def.target_rate_44k);
  CHECK(def.target_rate_48k == 192000, "default target_rate_48k=%d", def.target_rate_48k);
  validate_config(def);

  // Verify invalid WavPack combinations are rejected
  for (const auto& [sf, bd] : std::vector<std::pair<std::string, int>>{{"float", 64}, {"int", 16}}) {
    Config bad = def;
    bad.output_format = "wv";
    bad.sample_format = sf;
    bad.bit_depth = bd;
    bool threw = false;
    try {
      validate_config(bad);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw, "expected validate_config error for wv %s %d-bit", sf.c_str(), bd);
  }

  const fs::path dir = fs::temp_directory_path() / "upsampler_test_main_target_1a";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // Prepare rich tags + ~15 MiB embedded PNG cover art (near the 16 MB APEv2 ceiling)
  Metadata md;
  md.fields = {
      {"TITLE", "Main Target 4x Float32"},
      {"ARTIST", "Phase 1a Verification"},
      {"ALBUM", "WavPack Default Suite"},
      {"ALBUMARTIST", "Upsampler Studio"},
      {"TRACKNUMBER", "1"},
      {"DISCNUMBER", "1"},
      {"DATE", "2026"},
      {"GENRE", "Audiophile"},
  };
  Picture large_art;
  large_art.mime = "image/png";
  large_art.description = "15MB Master Cover";
  large_art.type = 3;
  large_art.data.resize(15ULL * 1024ULL * 1024ULL);
  const std::uint8_t png_sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::memcpy(large_art.data.data(), png_sig, 8);
  for (std::size_t i = 8; i < large_art.data.size(); ++i) {
    large_art.data[i] = static_cast<std::uint8_t>((i * 251u + 73u) & 0xFFu);
  }
  md.pictures.push_back(large_art);

  for (const auto& [in_rate, expected_out_rate, stop_hz] :
       std::vector<std::tuple<int, int, double>>{{44100, 176400, 22500.0}, {48000, 192000, 24500.0}}) {
    const fs::path in_dir = dir / ("in_" + std::to_string(in_rate));
    const fs::path out_wv_dir = dir / ("out_wv_" + std::to_string(in_rate));
    const fs::path out_wav_dir = dir / ("out_wav_" + std::to_string(in_rate));
    fs::create_directories(in_dir);

    // Track 1: 1 kHz sine + multitone (1 kHz + 5 kHz + 15 kHz) stereo 24-bit FLAC input with ~15 MB cover art
    const std::size_t n_frames = static_cast<std::size_t>(in_rate);  // 1.0 s
    std::vector<std::int32_t> pcm24(n_frames * 2);
    const double scale24 = 8388607.0;
    for (std::size_t i = 0; i < n_frames; ++i) {
      const double t = static_cast<double>(i) / static_cast<double>(in_rate);
      // Smooth Hann fade at edges (20 ms) so spectral analysis has minimal edge leakage
      double env = 1.0;
      if (t < 0.02) env = 0.5 - 0.5 * std::cos(kPi * t / 0.02);
      if (1.0 - t < 0.02) env = 0.5 - 0.5 * std::cos(kPi * (1.0 - t) / 0.02);
      const double ch0 = 0.5 * env * std::sin(2.0 * kPi * 1000.0 * t);  // pure 1 kHz sine
      const double ch1 =
          env * (0.25 * std::sin(2.0 * kPi * 1000.0 * t) + 0.20 * std::sin(2.0 * kPi * 5000.0 * t) +
                 0.15 * std::sin(2.0 * kPi * 15000.0 * t));  // multitone
      pcm24[2 * i] = static_cast<std::int32_t>(std::llround(ch0 * scale24));
      pcm24[2 * i + 1] = static_cast<std::int32_t>(std::llround(ch1 * scale24));
    }
    write_flac(in_dir / "01_main.flac", in_rate, 2, 24, pcm24.data(), n_frames, md);

    // Run explicit 4x 32-bit float .wv pipeline (dd107, 150 dB stopband)
    Config cfg_wv;
    cfg_wv.output_format = "wv";
    cfg_wv.sample_format = "float";
    cfg_wv.bit_depth = 32;
    CHECK(process_album(cfg_wv, in_dir, out_wv_dir, false) == 0, "wv 32f pipeline failed (%d Hz)", in_rate);

    // Run reference 32-bit float WAV with identical DSP settings
    Config cfg_wav = cfg_wv;
    cfg_wav.output_format = "wav";
    CHECK(process_album(cfg_wav, in_dir, out_wav_dir, false) == 0, "ref .wav pipeline failed (%d Hz)", in_rate);

    const fs::path wv_out = out_wv_dir / "01_main.wv";
    const fs::path wav_ref = out_wav_dir / "01_main.wav";
    CHECK(fs::exists(wv_out) && fs::exists(wav_ref), "missing output files");

    const PcmTrack got_wv = read_pcm(wv_out);
    const PcmTrack got_wav = read_pcm(wav_ref);
    CHECK(got_wv.rate == expected_out_rate && got_wv.channels() == 2 && got_wv.frames() == n_frames * 4,
          "wv dims: rate=%d ch=%d frames=%zu", got_wv.rate, got_wv.channels(), got_wv.frames());
    CHECK(got_wav.rate == expected_out_rate && got_wav.frames() == got_wv.frames(), "wav ref dims");

    // Bit-exact float32 audio comparison (.wv vs reference 32-bit float .wav)
    bool bit_exact = true;
    for (int c = 0; c < 2 && bit_exact; ++c) {
      for (std::size_t i = 0; i < got_wv.frames(); ++i) {
        const float a = static_cast<float>(got_wv.ch[static_cast<std::size_t>(c)][i]);
        const float b = static_cast<float>(got_wav.ch[static_cast<std::size_t>(c)][i]);
        if (std::memcmp(&a, &b, sizeof(float)) != 0) {
          bit_exact = false;
          break;
        }
      }
    }
    CHECK(bit_exact, "4x .wv vs reference 32-bit float .wav audio bit mismatch (%d Hz)", in_rate);

    // Verify APEv2 tags & ~15 MiB embedded artwork preserved identically
    const Metadata rmd = read_metadata(wv_out);
    CHECK(rmd.track == 1 && rmd.disc == 1, "APEv2 track=%d disc=%d", rmd.track, rmd.disc);
    auto has_field = [&](const char* k, const char* v) {
      for (const auto& [fk, fv] : rmd.fields) {
        if (fk == k && fv == v) return true;
      }
      return false;
    };
    CHECK(has_field("TITLE", "Main Target 4x Float32"), "APEv2 TITLE mismatch");
    CHECK(has_field("ARTIST", "Phase 1a Verification"), "APEv2 ARTIST mismatch");
    CHECK(has_field("ALBUM", "WavPack Default Suite"), "APEv2 ALBUM mismatch");
    CHECK(rmd.pictures.size() == 1, "APEv2 picture count=%zu", rmd.pictures.size());
    if (!rmd.pictures.empty()) {
      CHECK(rmd.pictures[0].mime == "image/png" && rmd.pictures[0].type == 3, "APEv2 pic mime/type");
      CHECK(rmd.pictures[0].data == large_art.data, "APEv2 15 MiB artwork byte mismatch");
    }

    // Spectral analysis of interior 0.5 s segment (ch0 = 1 kHz sine, ch1 = multitone)
    const std::size_t seg_start = static_cast<std::size_t>(expected_out_rate / 4);
    const std::size_t seg_len = static_cast<std::size_t>(expected_out_rate / 2);
    for (int c = 0; c < 2; ++c) {
      std::vector<double> seg(got_wv.ch[static_cast<std::size_t>(c)].begin() + static_cast<std::ptrdiff_t>(seg_start),
                              got_wv.ch[static_cast<std::size_t>(c)].begin() +
                                  static_cast<std::ptrdiff_t>(seg_start + seg_len));
      double ws = 0.0;
      const auto mag = spectrum(seg, true, &ws);
      const double df = static_cast<double>(expected_out_rate) / static_cast<double>(seg_len);
      const std::size_t bin_1k = static_cast<std::size_t>(std::llround(1000.0 / df));
      const double fund = mag[bin_1k];
      double max_sb = 0.0;
      for (std::size_t k = 0; k < mag.size(); ++k) {
        if (static_cast<double>(k) * df >= stop_hz) max_sb = std::max(max_sb, mag[k]);
      }
      const double sb_db = 20.0 * std::log10(max_sb / fund + 1e-300);
      if (c == 0) {
        std::printf("  %d -> %d Hz (4x f32 .wv): bit-exact vs WAV, 15 MiB art OK, stopband (>=%.1fk) = %.1f dB\n",
                    in_rate, expected_out_rate, stop_hz / 1000.0, sb_db);
      }
      // 32-bit float has ~24-bit mantissa (~-144 dB quantization floor, FFT processing gain pushes bin floor lower)
      CHECK(sb_db <= -135.0, "%d Hz ch%d stopband floor %.1f dB", in_rate, c, sb_db);
    }
  }

  fs::remove_all(dir);
}

// ------------------------------------------------------------------ 15. Phase 2a: Streaming, fast_double, .part, RAM const & direct RNE
static void test_phase2a_streaming_and_direct_rne() {
  std::printf("[15] Phase 2a: streaming vs whole, exact vs fast_double, .part I/O, constant DSP RAM & direct RNE\n");

  // 15a: Constant output-side DSP working RAM (1 min vs 30 min tracks at 4x and 16x, PCM and DSD)
  for (int rate44 : {176400, 705600}) {
    for (const char* prec : {"dd107", "fp256"}) {
      Config c;
      c.precision = prec;
      c.target_rate_44k = rate44;
      const UpsamplePlan p1 = plan_upsample(c, 44100, 44100 * 60, 2);
      const UpsamplePlan p30 = plan_upsample(c, 44100, 44100 * 1800, 2);
      CHECK(p1.estimated_dsp_bytes == p30.estimated_dsp_bytes,
            "PCM DSP RAM should be duration-independent (%s %d Hz): %zu vs %zu",
            prec, rate44, p1.estimated_dsp_bytes, p30.estimated_dsp_bytes);
      const double dsp_mib = static_cast<double>(p1.estimated_dsp_bytes) / (1024.0 * 1024.0);
      CHECK(dsp_mib >= 48.0 && dsp_mib <= 268.0, "DSP RAM %.1f MiB out of 48..268 MiB", dsp_mib);

      const DsdPlan d1 = plan_dsd(c, 2822400, 2822400ULL * 60ULL, 2);
      const DsdPlan d30 = plan_dsd(c, 2822400, 2822400ULL * 1800ULL, 2);
      CHECK(d1.estimated_dsp_bytes == d30.estimated_dsp_bytes,
            "DSD DSP RAM should be duration-independent (%s %d Hz): %zu vs %zu",
            prec, rate44, d1.estimated_dsp_bytes, d30.estimated_dsp_bytes);
    }
  }
  std::printf("  constant output-side DSP RAM verified (1 min == 30 min for 4x/16x, dd107/fp256, PCM & DSD)\n");

  // 15b: stream_upsample_t<T> (4x & 16x) vs whole-FFT reference
  {
    const std::size_t Nin = 32768;
    std::vector<double> x(Nin);
    for (std::size_t i = 0; i < Nin; ++i)
      x[i] = 0.4 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / 44100.0);
    for (int r44 : {176400, 705600}) {
      Config cfg;
      cfg.precision = "dd107";
      cfg.target_rate_44k = r44;
      cfg.tap_length = 4096;
      const UpsamplePlan p_whole = plan_upsample(cfg, 44100, Nin, 1, /*fft_size_override=*/4000000);
      const UpsamplePlan p_stream = plan_upsample(cfg, 44100, Nin, 1);
      CHECK(!p_whole.chunked && p_stream.chunked, "whole vs stream flags");
      std::vector<dd> y_whole, y_stream;
      run_upsample_dd(cfg, p_whole, {x}, nullptr, [&](int, const dd* d, std::size_t n) { y_whole.assign(d, d + n); });
      stream_upsample_t<dd>(cfg, p_stream, {x}, nullptr,
                            [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
                              y_stream.insert(y_stream.end(), ch[0].begin(), ch[0].begin() + static_cast<std::ptrdiff_t>(cnt));
                            });
      CHECK(y_whole.size() == y_stream.size(), "stream vs whole size");
      double max_diff = 0.0;
      for (std::size_t i = 0; i < y_whole.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(dd_to_double(y_whole[i] - y_stream[i])));
      const double diff_db = 20.0 * std::log10(max_diff + 1e-308);
      CHECK(diff_db <= -600.0, "stream vs whole (%d Hz dd107) diff=%.1f dB", r44, diff_db);
    }
    std::printf("  stream_upsample_t<dd> vs whole-FFT reference (4x & 16x): <= -600 dB exact match\n");
  }

  // 15c: Direct RNE Quantizer<T> (proving zero intermediate double-rounding!)
  {
    // Integer: 2.5 + 1e-25 rounds to 2.5 in binary64 (tie-to-even -> 2), but direct RNE from dd/fp128/fp256 -> 3!
    const dd d_above = dd(2.5) + dd(1e-25);
    const dd d_exact = dd(2.5);
    const dd d_exact_odd = dd(3.5);
    Quantizer<dd> q_dd(dd(1.0), 24, /*is_float=*/false, /*tpdf=*/false);
    const dd inv_full = dd(1.0) / dd(8388608.0);
    CHECK(q_dd.to_int(d_above * inv_full) == 3, "dd direct RNE int (2.5+1e-25) -> 3");
    CHECK(q_dd.to_int(d_exact * inv_full) == 2, "dd direct RNE int (2.5) -> 2");
    CHECK(q_dd.to_int(d_exact_odd * inv_full) == 4, "dd direct RNE int (3.5) -> 4");

    // Float32: midpoint 0.5 + 2^-25 is exact in double; adding 1e-25 makes double still equal 0.5 + 2^-25,
    // which would double-round to 0.5f, whereas direct RNE from dd MUST round UP to 0.5f + 2^-24!
    const double h_ulp32 = std::ldexp(1.0, -25);
    const float exp_up32 = static_cast<float>(0.5 + std::ldexp(1.0, -24));
    const dd f32_above = dd(0.5 + h_ulp32) + dd(1e-25);
    const dd f32_tie = dd(0.5 + h_ulp32);
    Quantizer<dd> q_f32(dd(1.0), 32, /*is_float=*/true, /*tpdf=*/false);
    CHECK(q_f32.to_float32(f32_above) == exp_up32, "dd direct RNE float32 (mid+1e-25) -> up");
    CHECK(q_f32.to_float32(f32_tie) == 0.5f, "dd direct RNE float32 (exact mid) -> even 0.5f");

    // Float64: 1.0 + 2^-53 is exact binary64 midpoint -> ties to even 1.0; adding 1e-40 in fp128 -> nextafter(1.0, 2.0)!
    const double h_ulp64 = std::ldexp(1.0, -53);
    const fp128 f64_tie = fp128(1.0) + fp128(h_ulp64);
    const fp128 f64_above = f64_tie + fp128(1e-40);
    Quantizer<fp128> q_f64(fp128(1.0), 64, /*is_float=*/true, /*tpdf=*/false);
    CHECK(q_f64.to_float64(f64_tie) == 1.0, "fp128 direct RNE float64 (exact mid) -> even 1.0");
    CHECK(q_f64.to_float64(f64_above) == std::nextafter(1.0, 2.0), "fp128 direct RNE float64 (mid+1e-40) -> up");
    std::printf("  Quantizer<T> direct RNE (int / float32 / float64, zero double-rounding) verified\n");
  }

  const fs::path dir = fs::temp_directory_path() / "upsampler_test_phase2a";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // 15d: exact vs fast_double on hot ISP PCM (4x & 16x) and DSD64 (+6 dB ISP)
  {
    const fs::path in_pcm = dir / "isp_pcm";
    fs::create_directories(in_pcm);
    // Construct +1 dBFS intersample peak 44.1 kHz square-ish/sine source
    std::vector<double> sig(44100 / 2);
    for (std::size_t i = 0; i < sig.size(); ++i)
      sig[i] = 0.99 * std::sin(2.0 * kPi * 11025.0 * static_cast<double>(i) / 44100.0 + kPi / 4.0);
    write_wav_f64(in_pcm / "hot.wav", 44100, sig);

    for (int r44 : {176400, 705600}) {
      Config c_ex, c_fd;
      c_ex.precision = c_fd.precision = "dd107";
      c_ex.output_format = c_fd.output_format = "wav";
      c_ex.sample_format = c_fd.sample_format = "float";
      c_ex.bit_depth = c_fd.bit_depth = 64;
      c_ex.target_rate_44k = c_fd.target_rate_44k = r44;
      c_ex.tap_length = c_fd.tap_length = 2048;
      c_ex.normalize_peaks = c_fd.normalize_peaks = true;
      c_ex.target_peak_dbfs = c_fd.target_peak_dbfs = -0.1;
      c_ex.pass1_mode = "exact";
      c_fd.pass1_mode = "fast_double";

      const fs::path o_ex = dir / ("ex_" + std::to_string(r44));
      const fs::path o_fd = dir / ("fd_" + std::to_string(r44));
      CHECK(process_album(c_ex, in_pcm, o_ex, false) == 0, "exact %d", r44);
      CHECK(process_album(c_fd, in_pcm, o_fd, false) == 0, "fast_double %d", r44);

      const PcmTrack t_ex = read_pcm(o_ex / "hot.wav");
      const PcmTrack t_fd = read_pcm(o_fd / "hot.wav");
      double pk_ex = 0.0, pk_fd = 0.0;
      for (double v : t_ex.ch[0]) pk_ex = std::max(pk_ex, std::fabs(v));
      for (double v : t_fd.ch[0]) pk_fd = std::max(pk_fd, std::fabs(v));
      const double ceiling = db_to_lin(-0.1);
      CHECK(std::fabs(pk_ex - ceiling) < 1e-11, "exact peak %.12f vs %.12f", pk_ex, ceiling);
      CHECK(pk_fd <= ceiling, "fast_double peak %.12f must not exceed ceiling %.12f", pk_fd, ceiling);
      CHECK(std::fabs(pk_ex - pk_fd) < 1e-8, "exact vs fast_double peak diff %.3e", std::fabs(pk_ex - pk_fd));
    }
    std::printf("  exact vs fast_double (4x & 16x ISP PCM): zero ceiling overshoot & <1e-11 accuracy verified\n");
  }

  // 15e: SSD-protective StreamingAudioWriter .part lifecycle (abort cleanup + atomic finalize + tags)
  {
    const fs::path io_dir = dir / "part_io";
    fs::create_directories(io_dir);
    Metadata md;
    md.fields = {{"TITLE", "Part Atomic Test"}, {"TRACKNUMBER", "7"}};
    std::vector<float> f32(2048 * 2, 0.25f);
    std::vector<std::int32_t> i32(2048 * 2, 1000000);

    // Verify abort() removes .part and leaves no final file
    {
      StreamingAudioWriter w;
      OutputSpec sp{"wv", "float", 32, 176400, 2, 2};
      w.open(io_dir / "aborted.wv", sp, 2048, md);
      CHECK(fs::exists(w.part_path()) && !fs::exists(io_dir / "aborted.wv"), ".part exists while open");
      w.write_chunk_f32(f32.data(), 1024);
      w.abort();
      CHECK(!fs::exists(io_dir / "aborted.wv.part") && !fs::exists(io_dir / "aborted.wv"), "abort cleans .part");
    }

    // Verify finalize() across wv, flac (16x), wav: .part renamed, no stray temp files, tags intact
    for (const auto& [fmt, sf, bd, rate, name] :
         std::vector<std::tuple<std::string, std::string, int, int, std::string>>{
             {"wv", "float", 32, 176400, "ok.wv"},
             {"flac", "int", 32, 705600, "ok16x.flac"},
             {"wav", "float", 32, 176400, "ok.wav"}}) {
      StreamingAudioWriter w;
      OutputSpec sp{fmt, sf, bd, rate, 2, 2};
      const fs::path dst = io_dir / name;
      w.open(dst, sp, 2048, md);
      CHECK(fs::exists(w.part_path()), "%s .part created", name.c_str());
      if (sf == "int") {
        w.write_chunk_int(i32.data(), 1024);
        w.write_chunk_int(i32.data() + 1024 * 2, 1024);
      } else {
        w.write_chunk_f32(f32.data(), 1024);
        w.write_chunk_f32(f32.data() + 1024 * 2, 1024);
      }
      w.finalize();
      CHECK(fs::exists(dst) && !fs::exists(w.part_path()), "%s atomic rename", name.c_str());
      const Metadata rmd = read_metadata(dst);
      CHECK(rmd.track == 7, "%s tag preserved (track=%d)", name.c_str(), rmd.track);
    }
    std::printf("  StreamingAudioWriter (.part atomic commit, abort cleanup, wv/16x-flac/wav tags) verified\n");
  }

  fs::remove_all(dir);
}

// ------------------------------------------------------------------ 16. Phase 2b: Adaptive Dual-FIR
static void test_phase2b_adaptive_dual_fir() {
  std::printf("[16] Phase 2b: adaptive dual-FIR (design, vibrato/noise immunity, AM<= -140 dB, aliasing, p=0 exact, gapless)\n");

  // 16a: Tap length tables (V2.3.1 §6.1), A_eff clamp, and passband |H_trans(f) - H_stat(f)| <= -140 dB
  {
    Config c;
    c.filter_profile = "adaptive";
    c.stopband_db = 120.0;  // must clamp to 150.0 dB
    c.adaptive.trans_rolloff = "nyquist_20k";
    const auto s44 = design_adaptive_filters(c, 44100, 4);
    const auto s48 = design_adaptive_filters(c, 48000, 4);
    const auto s88 = design_adaptive_filters(c, 88200, 2);
    CHECK(s44.a_eff_db == 150.0, "a_eff clamp 120->150: %.1f", s44.a_eff_db);
    CHECK(s44.trans_poly_taps == 109, "nyquist_20k 44.1k/150dB taps=%d (expected 109)", s44.trans_poly_taps);
    CHECK(s48.trans_poly_taps == 61, "nyquist_20k 48k/150dB taps=%d (expected 61)", s48.trans_poly_taps);
    CHECK(s88.trans_poly_taps == 33, "nyquist_20k 88.2k/150dB taps=%d (expected 33)", s88.trans_poly_taps);
    CHECK(s44.stat_poly_taps == 1025, "stat_poly_taps=%d (expected 1025)", s44.stat_poly_taps);
    CHECK(s44.nyquist_p0_opt, "nyquist_20k enables p=0 opt");

    c.adaptive.trans_rolloff = "strict";
    struct StrictExpect { double db; int t44; int t48; };
    for (const auto& ex : std::vector<StrictExpect>{{150.0, 215, 121}, {180.0, 259, 145}, {200.0, 289, 163}, {300.0, 439, 247}}) {
      c.stopband_db = ex.db;
      const auto st44 = design_adaptive_filters(c, 44100, 4);
      const auto st48 = design_adaptive_filters(c, 48000, 4);
      CHECK(st44.trans_poly_taps == ex.t44, "strict 44.1k/%.0fdB taps=%d (expected %d)", ex.db, st44.trans_poly_taps, ex.t44);
      CHECK(st48.trans_poly_taps == ex.t48, "strict 48k/%.0fdB taps=%d (expected %d)", ex.db, st48.trans_poly_taps, ex.t48);
      CHECK(!st44.nyquist_p0_opt, "strict disables p=0 opt");
    }

    // Measure |H_trans(f) - H_stat(f)| across [20 Hz, 20 kHz] for 44.1k & 48k (nyquist_20k & strict)
    for (int fs_in : {44100, 48000}) {
      for (const char* roll : {"nyquist_20k", "strict"}) {
        Config cfg;
        cfg.filter_profile = "adaptive";
        cfg.stopband_db = 150.0;
        cfg.adaptive.trans_rolloff = roll;
        const int L = 4;
        const auto sp = design_adaptive_filters(cfg, fs_in, L);
        std::vector<dd> h_stat_dd(static_cast<std::size_t>(2 * sp.stat_kernel.half + 1));
        std::vector<dd> h_trans_dd(static_cast<std::size_t>(2 * sp.trans_kernel.half + 1));
        fill_kernel_t<dd>(sp.stat_kernel, h_stat_dd.data(), 1);
        fill_kernel_t<dd>(sp.trans_kernel, h_trans_dd.data(), 1);
        const std::size_t nfft = 65536;
        // Zero-phase circular placement around bin 0 so DFT is purely real H(f)
        std::vector<double> buf_s(nfft, 0.0), buf_t(nfft, 0.0);
        const std::size_t ms = static_cast<std::size_t>(sp.stat_kernel.half);
        const std::size_t mt = static_cast<std::size_t>(sp.trans_kernel.half);
        for (std::size_t k = 0; k < h_stat_dd.size(); ++k) {
          const std::ptrdiff_t rel = static_cast<std::ptrdiff_t>(k) - static_cast<std::ptrdiff_t>(ms);
          const std::size_t idx = static_cast<std::size_t>((rel + static_cast<std::ptrdiff_t>(nfft)) % static_cast<std::ptrdiff_t>(nfft));
          buf_s[idx] = dd_to_double(h_stat_dd[k]) / static_cast<double>(L);
        }
        for (std::size_t k = 0; k < h_trans_dd.size(); ++k) {
          const std::ptrdiff_t rel = static_cast<std::ptrdiff_t>(k) - static_cast<std::ptrdiff_t>(mt);
          const std::size_t idx = static_cast<std::size_t>((rel + static_cast<std::ptrdiff_t>(nfft)) % static_cast<std::ptrdiff_t>(nfft));
          buf_t[idx] = dd_to_double(h_trans_dd[k]) / static_cast<double>(L);
        }
        RealFftT<double> fft(nfft, 1);
        std::vector<MpComplex<double>> fs_out(nfft / 2 + 1), ft_out(nfft / 2 + 1);
        fft.forward(buf_s.data(), fs_out.data());
        fft.forward(buf_t.data(), ft_out.data());

        const double fs_out_hz = static_cast<double>(fs_in * L);
        double max_diff = 0.0;
        for (std::size_t b = 0; b <= nfft / 2; ++b) {
          const double f = static_cast<double>(b) * fs_out_hz / static_cast<double>(nfft);
          if (f >= 20.0 && f <= 20000.0) {
            const double dr = ft_out[b].re - fs_out[b].re;
            const double di = ft_out[b].im - fs_out[b].im;
            max_diff = std::max(max_diff, std::hypot(dr, di));
          }
        }
        const double diff_db = 20.0 * std::log10(max_diff + 1e-300);
        CHECK(diff_db <= -140.0, "|H_trans - H_stat| (%d Hz %s) = %.2f dB > -140 dB", fs_in, roll, diff_db);
      }
    }
    std::printf("  filter design tables & |H_trans - H_stat| <= -140 dB (44.1k/48k, nyquist_20k/strict) verified\n");
  }

  // 16b: Vibrato & stationary HPF pink noise immunity (alpha == 0.0 everywhere + sparse-skip triggers)
  {
    const int rate = 44100;
    const std::size_t N = static_cast<std::size_t>(rate * 2);
    Config cfg;
    cfg.filter_profile = "adaptive";
    cfg.adaptive_mode = "balanced";
    cfg.precision = "dd107";
    cfg.target_rate_44k = 176400;

    // Vibrato: 3k - 12k Hz multi-sine with 6 Hz +-1% FM (with smooth 100ms fade-in/out to avoid t=0 step transient)
    std::vector<double> vib(N, 0.0);
    const double freqs[] = {3000.0, 5000.0, 7500.0, 10000.0, 12000.0};
    const std::size_t fade_n = static_cast<std::size_t>(0.1 * rate);
    for (double f0 : freqs) {
      double ph = 0.0;
      for (std::size_t i = 0; i < N; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(rate);
        const double f_inst = f0 * (1.0 + 0.01 * std::sin(2.0 * kPi * 6.0 * t));
        ph += 2.0 * kPi * f_inst / static_cast<double>(rate);
        double env = 1.0;
        if (i < fade_n) env = 0.5 - 0.5 * std::cos(kPi * static_cast<double>(i) / static_cast<double>(fade_n));
        else if (i + fade_n > N) env = 0.5 - 0.5 * std::cos(kPi * static_cast<double>(N - i) / static_cast<double>(fade_n));
        vib[i] += 0.12 * env * std::sin(ph);
      }
    }
    const AlphaTrack a_vib = detect_transients_adaptive(cfg, rate, {vib, vib});
    CHECK(a_vib.max_alpha == 0.0, "vibrato false trigger: max_alpha=%.6f", a_vib.max_alpha);

    const UpsamplePlan plan_v = plan_upsample(cfg, rate, N, 2);
    std::size_t skipped = 0;
    const std::size_t total_c = stream_upsample_t<dd>(
        cfg, plan_v, {vib, vib}, nullptr,
        [](const std::vector<std::vector<dd>>&, std::size_t, std::size_t, std::size_t) {},
        nullptr, &a_vib, nullptr, &skipped);
    CHECK(skipped == total_c && total_c > 0, "vibrato sparse-skip: %zu / %zu chunks", skipped, total_c);

    // 5 kHz HPF pink-ish noise with smooth fade-in / fade-out
    std::mt19937_64 rng(0x12345678ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> pink(N, 0.0);
    double b0 = 0, b1 = 0, b2 = 0, hp_prev_x = 0, hp_prev_y = 0;
    const double rc = 1.0 / (2.0 * kPi * 5000.0);
    const double dt = 1.0 / static_cast<double>(rate);
    const double a_hp = rc / (rc + dt);
    for (std::size_t i = 0; i < N; ++i) {
      const double w = nd(rng);
      b0 = 0.997 * b0 + w * 0.029;
      b1 = 0.985 * b1 + w * 0.032;
      b2 = 0.950 * b2 + w * 0.048;
      const double p = (b0 + b1 + b2 + w * 0.015);
      const double y = a_hp * (hp_prev_y + p - hp_prev_x);
      hp_prev_x = p;
      hp_prev_y = y;
      const double env = std::sin(kPi * static_cast<double>(i) / static_cast<double>(N));
      pink[i] = 0.25 * env * y;
    }
    const AlphaTrack a_pink = detect_transients_adaptive(cfg, rate, {pink, pink});
    CHECK(a_pink.max_alpha == 0.0, "5kHz HPF pink noise false trigger: max_alpha=%.6f", a_pink.max_alpha);
    std::printf("  vibrato & 5kHz HPF pink noise immunity (max_alpha=0.0, sparse-skip=%zu/%zu) verified\n", skipped, total_c);
  }

  // 16c: Sustained strings ff + timpani & triangle strikes separation
  {
    const int rate = 44100;
    const std::size_t N = static_cast<std::size_t>(rate * 2);
    std::vector<double> mix(N, 0.0);
    // Sustained high strings (vibrato harmonic series)
    const double str_f[] = {1760.0, 3520.0, 5280.0, 7040.0, 8800.0};
    for (double f0 : str_f) {
      double ph = 0.0;
      for (std::size_t i = 0; i < N; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(rate);
        const double f_inst = f0 * (1.0 + 0.008 * std::sin(2.0 * kPi * 5.5 * t));
        ph += 2.0 * kPi * f_inst / static_cast<double>(rate);
        mix[i] += 0.08 * std::sin(ph);
      }
    }
    // Broadband sharp percussion strikes at t=0.8s (timpani+beater click) and t=1.4s (triangle)
    const std::size_t i_timp = static_cast<std::size_t>(0.8 * rate);
    const std::size_t i_tri = static_cast<std::size_t>(1.4 * rate);
    std::mt19937_64 rng(0x99887766ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (std::size_t i = i_timp; i < std::min(N, i_timp + 4410); ++i) {
      const double dt = static_cast<double>(i - i_timp) / static_cast<double>(rate);
      mix[i] += 0.55 * std::exp(-dt / 0.04) * std::sin(2.0 * kPi * 120.0 * dt)
              + 0.45 * std::exp(-dt / 0.003) * nd(rng);
    }
    for (std::size_t i = i_tri; i < std::min(N, i_tri + 8820); ++i) {
      const double dt = static_cast<double>(i - i_tri) / static_cast<double>(rate);
      mix[i] += 0.45 * std::exp(-dt / 0.004) * nd(rng)
              + 0.25 * std::exp(-dt / 0.08) * (std::sin(2.0 * kPi * 6200.0 * dt) + std::sin(2.0 * kPi * 11400.0 * dt));
    }

    Config cfg;
    cfg.filter_profile = "adaptive";
    cfg.adaptive_mode = "balanced";
    const AlphaTrack a_mix = detect_transients_adaptive(cfg, rate, {mix, mix});
    // Sustained string region [0.25s, 0.55s] must stay 0.0
    const double a_sust = a_mix.max_for_output_range(static_cast<std::size_t>(0.25 * rate * 4),
                                                     static_cast<std::size_t>(0.30 * rate * 4), 4);
    const double a_t1 = a_mix.max_for_output_range(static_cast<std::size_t>(0.78 * rate * 4),
                                                   static_cast<std::size_t>(0.06 * rate * 4), 4);
    const double a_t2 = a_mix.max_for_output_range(static_cast<std::size_t>(1.38 * rate * 4),
                                                   static_cast<std::size_t>(0.06 * rate * 4), 4);
    CHECK(a_sust == 0.0, "sustained strings region alpha=%.6f (expected 0.0)", a_sust);
    CHECK(a_t1 >= 0.99, "timpani strike alpha=%.6f (expected ~1.0)", a_t1);
    CHECK(a_t2 >= 0.99, "triangle strike alpha=%.6f (expected ~1.0)", a_t2);
    std::printf("  orchestra separation (sustained=%.3f, timpani=%.3f, triangle=%.3f) verified\n", a_sust, a_t1, a_t2);
  }

  // 16d: Multi-frequency AM distortion (<= -140 dB within +-500 Hz) & HF attenuation (< 0.001 dB)
  {
    const std::size_t N = 16384;
    for (int rate : {44100, 48000}) {
      for (const char* roll : {"nyquist_20k", "strict"}) {
        Config cfg;
        cfg.filter_profile = "adaptive";
        cfg.precision = "dd107";
        cfg.stopband_db = 150.0;
        cfg.target_rate_44k = 176400;
        cfg.target_rate_48k = 192000;
        cfg.adaptive.trans_rolloff = roll;
        const int L = 4;
        const UpsamplePlan plan = plan_upsample(cfg, rate, N, 1);

        // Forced smooth alpha(t): 0 -> 1 -> 0 with ~100 Hz smooth cosine transition
        AlphaTrack forced;
        forced.in_rate = rate;
        forced.n_in = N;
        forced.hop_size = 64;
        forced.first_sample = 0;
        const std::size_t nhops = N / 64 + 2;
        forced.values.assign(nhops, 0.0);
        for (std::size_t m = 0; m < nhops; ++m) {
          const double t = static_cast<double>(m * 64) / static_cast<double>(rate);
          // Smooth raised-cosine pulse peaking at 1.0 in center (f_smooth ~ 100 Hz => transition ~10 ms)
          const double t_center = 0.5 * static_cast<double>(N) / static_cast<double>(rate);
          const double half_w = 0.05;   // 50 ms plateau
          const double tr = 0.01;       // 10 ms (~100 Hz) ramp
          const double d = std::fabs(t - t_center);
          if (d <= half_w) forced.values[m] = 1.0;
          else if (d < half_w + tr) forced.values[m] = 0.5 * (1.0 + std::cos(kPi * (d - half_w) / tr));
          else forced.values[m] = 0.0;
        }
        forced.max_alpha = 1.0;

        for (double f_tone : {10000.0, 16000.0, 18000.0, 20000.0}) {
          std::vector<double> x(N);
          for (std::size_t i = 0; i < N; ++i)
            x[i] = 0.5 * std::sin(2.0 * kPi * f_tone * static_cast<double>(i) / static_cast<double>(rate));
          std::vector<double> y_blend, y_stat;
          y_blend.reserve(N * L);
          y_stat.reserve(N * L);
          stream_upsample_t<dd>(
              cfg, plan, {x}, nullptr,
              [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
                for (std::size_t k = 0; k < cnt; ++k) y_blend.push_back(dd_to_double(ch[0][k]));
              },
              nullptr, &forced);
          stream_upsample_t<dd>(
              cfg, plan, {x}, nullptr,
              [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
                for (std::size_t k = 0; k < cnt; ++k) y_stat.push_back(dd_to_double(ch[0][k]));
              },
              nullptr, nullptr);

          // Interior segment spanning both transitions (excluding filter edge transients)
          const std::size_t margin = static_cast<std::size_t>(plan.H) * L + 256;
          const std::size_t seg_len = y_blend.size() - 2 * margin;
          std::vector<double> diff_seg(seg_len);
          for (std::size_t k = 0; k < seg_len; ++k) {
            diff_seg[k] = y_blend[margin + k] - y_stat[margin + k];
          }
          double ws = 0.0;
          const auto mag_diff = spectrum(diff_seg, true, &ws);
          const double fs_out = static_cast<double>(rate * L);
          const double df = fs_out / static_cast<double>(seg_len);
          const double car_ref = 0.5 * ws * 0.5;  // Hann-windowed r2c amplitude of 0.5-amp sine
          // Measure ALL modulation energy (AM sidebands + carrier delta) within [f_tone - 500, f_tone + 500]
          double sb_pk = 0.0;
          const std::size_t b_lo = static_cast<std::size_t>(std::max(0.0, std::floor((f_tone - 500.0) / df)));
          const std::size_t b_hi = static_cast<std::size_t>(std::min<double>(mag_diff.size() - 1, std::ceil((f_tone + 500.0) / df)));
          for (std::size_t k = b_lo; k <= b_hi; ++k) {
            sb_pk = std::max(sb_pk, mag_diff[k]);
          }
          const double am_db = 20.0 * std::log10(sb_pk / car_ref + 1e-300);
          CHECK(am_db <= -140.0, "AM sideband (%d Hz %s %.0f Hz) = %.2f dB > -140 dB", rate, roll, f_tone, am_db);

          // Carrier attenuation at alpha == 1 plateau (center 20 ms)
          const std::size_t c_mid = y_blend.size() / 2;
          const std::size_t c_win = static_cast<std::size_t>(0.02 * fs_out);
          double rms_sq = 0.0;
          for (std::size_t k = c_mid - c_win / 2; k < c_mid + c_win / 2; ++k) rms_sq += y_blend[k] * y_blend[k];
          const double meas_amp = std::sqrt(2.0 * rms_sq / static_cast<double>(c_win));
          const double att_db = std::fabs(20.0 * std::log10(meas_amp / 0.5));
          CHECK(att_db < 0.001, "HF drop at alpha=1 (%d Hz %s %.0f Hz) = %.6f dB >= 0.001 dB", rate, roll, f_tone, att_db);
        }
      }
    }
    std::printf("  AM distortion <= -140 dB & HF drop < 0.001 dB (10/16/18/20 kHz, 44.1k/48k, nyquist_20k/strict) verified\n");
  }

  // 16e: Transient aliasing (alpha == 1, 4x & 16x) + Nyquist-L p=0 bit-exact match across precisions
  {
    const int rate = 44100;
    const std::size_t N = 16384;
    // 1..20 kHz multitone
    std::vector<double> mt(N, 0.0);
    for (double f : {1000.0, 5000.0, 10000.0, 15000.0, 20000.0}) {
      for (std::size_t i = 0; i < N; ++i)
        mt[i] += 0.15 * std::sin(2.0 * kPi * f * static_cast<double>(i) / static_cast<double>(rate));
    }
    AlphaTrack ones;
    ones.in_rate = rate;
    ones.n_in = N;
    ones.hop_size = 64;
    ones.first_sample = 0;
    ones.values.assign(N / 64 + 2, 1.0);
    ones.max_alpha = 1.0;

    for (const char* roll : {"nyquist_20k", "strict"}) {
      for (int r44 : {176400, 705600}) {
        Config cfg;
        cfg.filter_profile = "adaptive";
        cfg.precision = "dd107";
        cfg.stopband_db = 150.0;
        cfg.target_rate_44k = r44;
        cfg.adaptive.trans_rolloff = roll;
        const UpsamplePlan plan = plan_upsample(cfg, rate, N, 1);
        std::vector<double> y;
        y.reserve(N * static_cast<std::size_t>(plan.L));
        stream_upsample_t<dd>(
            cfg, plan, {mt}, nullptr,
            [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
              for (std::size_t k = 0; k < cnt; ++k) y.push_back(dd_to_double(ch[0][k]));
            },
            nullptr, &ones);
        const std::size_t margin = static_cast<std::size_t>(plan.H * plan.L) + 256;
        const std::size_t seg_len = y.size() - 2 * margin;
        std::vector<double> seg(y.begin() + static_cast<std::ptrdiff_t>(margin),
                                y.begin() + static_cast<std::ptrdiff_t>(margin + seg_len));
        const auto mag = spectrum(seg, true);
        const double df = static_cast<double>(r44) / static_cast<double>(seg_len);
        const double ref_pk = mag[static_cast<std::size_t>(std::llround(1000.0 / df))];
        const double f_stop = (std::string(roll) == "nyquist_20k") ? (static_cast<double>(rate) - 20000.0) : (0.5 * rate);
        double sb_pk = 0.0;
        for (std::size_t k = 0; k < mag.size(); ++k) {
          if (static_cast<double>(k) * df >= f_stop + 100.0) sb_pk = std::max(sb_pk, mag[k]);
        }
        const double sb_db = 20.0 * std::log10(sb_pk / ref_pk + 1e-300);
        CHECK(sb_db <= -145.0, "transient aliasing (%s %d Hz, f>=%.0f) = %.2f dB", roll, r44, f_stop, sb_db);
      }
    }

    // Nyquist-L p=0 bit-exact match across double, dd, fp128, fp256
    Config cfg_p0;
    cfg_p0.filter_profile = "adaptive";
    cfg_p0.adaptive.trans_rolloff = "nyquist_20k";
    const auto sp_p0 = design_adaptive_filters(cfg_p0, 44100, 4);
    const std::size_t R = static_cast<std::size_t>(sp_p0.R_trans);
    std::vector<double> ext(256 + 2 * R, 0.0);
    for (std::size_t i = 0; i < ext.size(); ++i) ext[i] = std::sin(0.37 * static_cast<double>(i));
    auto check_p0_exact = [&]<class T>(const char* name) {
      PolyphaseTransFilter<T> f_opt(sp_p0, /*enable_p0_opt=*/true);
      PolyphaseTransFilter<T> f_ref(sp_p0, /*enable_p0_opt=*/false);
      std::vector<T> y_opt(256 * 4), y_ref(256 * 4);
      f_opt.eval_chunk(ext.data(), R, y_opt.data(), y_opt.size());
      f_ref.eval_chunk(ext.data(), R, y_ref.data(), y_ref.size());
      const bool exact = (std::memcmp(y_opt.data(), y_ref.data(), y_opt.size() * sizeof(T)) == 0);
      CHECK(exact, "Nyquist-L p=0 opt vs unoptimized bit-exact mismatch (%s)", name);
    };
    check_p0_exact.template operator()<double>("double");
    check_p0_exact.template operator()<dd>("dd107");
    check_p0_exact.template operator()<fp128>("fp128");
    check_p0_exact.template operator()<fp256>("fp256");

    // Verify sample-level alpha_mask + multi-threaded eval_chunk is bit-identical to single-thread full eval
    {
      PolyphaseTransFilter<dd> f_dd(sp_p0, /*enable_p0_opt=*/true);
      std::vector<dd> y_full(256 * 4, dd(0.0)), y_masked(256 * 4, dd(0.0));
      std::vector<double> mask(256 * 4, 0.0);
      for (std::size_t k = 100; k < 420; ++k) mask[k] = 0.5;
      f_dd.eval_chunk(ext.data(), R, y_full.data(), y_full.size(), nullptr, /*threads=*/1);
      f_dd.eval_chunk(ext.data(), R, y_masked.data(), y_masked.size(), mask.data(), /*threads=*/0);
      bool mask_exact = true;
      for (std::size_t k = 0; k < mask.size(); ++k) {
        if (mask[k] > 0.0) {
          if (std::memcmp(&y_full[k], &y_masked[k], sizeof(dd)) != 0) mask_exact = false;
        } else {
          if (dd_to_double(y_masked[k]) != 0.0) mask_exact = false;
        }
      }
      CHECK(mask_exact, "alpha_mask + parallel eval_chunk bit-exact match failed");
    }
    std::printf("  transient aliasing (<= -145 dB, 4x/16x) & Nyquist-L p=0 / parallel-mask bit-exact verified\n");
  }

  // 16f: Gapless 500ms halo + hop-phase sync, fast_double alpha sharing, --dump-alpha CSV, DSD auto-bypass
  {
    const fs::path dir = fs::temp_directory_path() / "upsampler_test_phase2b";
    fs::remove_all(dir);
    fs::create_directories(dir);

    const int rate = 44100;
    const std::size_t N_tot = static_cast<std::size_t>(rate * 2);
    const std::size_t split = static_cast<std::size_t>(rate) + 17;  // non-hop-multiple boundary!
    std::vector<double> full(N_tot, 0.0);
    std::mt19937_64 rng(0x55AA1234ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (std::size_t i = 0; i < N_tot; ++i) {
      full[i] = 0.25 * std::sin(2.0 * kPi * 440.0 * static_cast<double>(i) / static_cast<double>(rate));
      // Transient strike right across the split boundary!
      if (i >= split - 200 && i < split + 2000) {
        const double dt = static_cast<double>(i - (split - 200)) / static_cast<double>(rate);
        full[i] += 0.55 * std::exp(-dt / 0.004) * nd(rng);
      }
    }
    Config cfg;
    cfg.filter_profile = "adaptive";
    cfg.adaptive_mode = "balanced";
    cfg.precision = "dd107";
    cfg.target_rate_44k = 176400;

    // Whole alpha vs 2-track gapless alpha with 500ms halo + global_start_frame = split
    const AlphaTrack a_whole = detect_transients_adaptive(cfg, rate, {full});
    std::vector<double> tr1(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(split));
    std::vector<double> tr2(full.begin() + static_cast<std::ptrdiff_t>(split), full.end());
    const std::size_t halo_n = adaptive_detector_halo_samples(rate);
    std::vector<std::vector<double>> tr1_right = {
        std::vector<double>(tr2.begin(), tr2.begin() + static_cast<std::ptrdiff_t>(std::min(halo_n, tr2.size())))};
    std::vector<std::vector<double>> tr2_left = {
        std::vector<double>(tr1.end() - static_cast<std::ptrdiff_t>(std::min(halo_n, tr1.size())), tr1.end())};
    const AlphaTrack a_t1 = detect_transients_adaptive(cfg, rate, {tr1}, nullptr, &tr1_right, 0);
    const AlphaTrack a_t2 = detect_transients_adaptive(cfg, rate, {tr2}, &tr2_left, nullptr, split);
    double max_bd_diff = 0.0;
    for (std::size_t s = split - 1000; s < split + 1000; ++s) {
      const double aw = a_whole.at_output_sample(s * 4, 4);
      const double ag = (s < split) ? a_t1.at_output_sample(s * 4, 4)
                                    : a_t2.at_output_sample((s - split) * 4, 4);
      max_bd_diff = std::max(max_bd_diff, std::fabs(aw - ag));
    }
    CHECK(max_bd_diff < 1e-12, "gapless alpha boundary diff=%.3e (expected < 1e-12)", max_bd_diff);

    // Album exact vs fast_double + --dump-alpha CSV
    const fs::path in_alb = dir / "alb";
    fs::create_directories(in_alb);
    write_wav_f64(in_alb / "01_part1.wav", rate, tr1);
    write_wav_f64(in_alb / "02_part2.wav", rate, tr2);

    Config c_ex = cfg;
    c_ex.output_format = "wav";
    c_ex.sample_format = "float";
    c_ex.bit_depth = 64;
    c_ex.normalize_peaks = true;
    c_ex.target_peak_dbfs = -0.1;
    c_ex.pass1_mode = "exact";
    c_ex.dump_alpha_path = (dir / "alpha_csv").string();

    Config c_fd = c_ex;
    c_fd.pass1_mode = "fast_double";
    c_fd.dump_alpha_path.clear();

    CHECK(process_album(c_ex, in_alb, dir / "out_ex", false) == 0, "adaptive album exact");
    CHECK(process_album(c_fd, in_alb, dir / "out_fd", false) == 0, "adaptive album fast_double");
    CHECK(fs::exists(dir / "alpha_csv" / "01_part1_alpha.csv"), "dump-alpha CSV 1 created");
    CHECK(fs::exists(dir / "alpha_csv" / "02_part2_alpha.csv"), "dump-alpha CSV 2 created");

    const PcmTrack ex1 = read_pcm(dir / "out_ex" / "01_part1.wav");
    const PcmTrack fd1 = read_pcm(dir / "out_fd" / "01_part1.wav");
    double pk_ex = 0.0, pk_fd = 0.0;
    for (double v : ex1.ch[0]) pk_ex = std::max(pk_ex, std::fabs(v));
    for (double v : fd1.ch[0]) pk_fd = std::max(pk_fd, std::fabs(v));
    CHECK(std::fabs(pk_ex - pk_fd) < 1e-8, "adaptive exact vs fast_double peak diff=%.3e", std::fabs(pk_ex - pk_fd));

    // DSD auto-bypass check
    const fs::path in_dsd = dir / "dsd";
    fs::create_directories(in_dsd);
    {
      const std::size_t nbits = 2822400 / 10;
      std::vector<std::uint8_t> dsd_bytes((nbits + 7) / 8, 0x69);
      write_dsf(in_dsd / "dsd64.dsf", 2822400, dsd_bytes, nbits);
    }
    Config c_dsd = cfg;
    c_dsd.precision = "double";
    c_dsd.normalize_peaks = false;
    std::ostringstream ins_ss;
    CHECK(inspect_album_json(c_dsd, in_dsd, ins_ss) == 0, "adaptive DSD inspect_json");
    CHECK(ins_ss.str().find("\"adaptive_bypassed\":true") != std::string::npos, "DSD inspect adaptive_bypassed=true");
    CHECK(process_album(c_dsd, in_dsd, dir / "out_dsd", false) == 0, "adaptive DSD auto-bypass run");

    std::printf("  gapless alpha sync (diff=%.2e), fast_double sharing, --dump-alpha CSV & DSD auto-bypass verified\n",
                max_bd_diff);
    fs::remove_all(dir);
  }
}

// ------------------------------------------------------------------ 17. Phase 2c: Optimal H_trans (Kaiser/DPSS/Remez) & Multiband PR Blend
static void test_phase2c_optimal_design_and_multiband() {
  std::printf("[17] Phase 2c: H_trans optimal design comparison (Kaiser vs DPSS vs dd107 Remez) & 2-band PR multiband blend\n");

  // 17a: Quantitative comparison of Kaiser vs DPSS vs dd107 Remez on H_trans
  {
    const char* mnames[] = {"Kaiser", "DPSS  ", "Remez "};
    const TransDesignMethod methods[] = {TransDesignMethod::Kaiser, TransDesignMethod::Dpss, TransDesignMethod::Remez};
    for (int fs_in : {44100, 48000, 88200}) {
      Config c;
      c.filter_profile = "adaptive";
      c.stopband_db = 150.0;
      c.adaptive.trans_rolloff = "nyquist_20k";
      const int L = (fs_in == 88200) ? 2 : 4;
      TransDesignMetrics res[3];
      for (int mi = 0; mi < 3; ++mi) {
        // Remez is evaluated on 48k/88.2k (M_trans <= 120) directly; for 44.1k (M_trans=216) we evaluate Kaiser & DPSS
        // and evaluate Remez at L=2 (M_trans=108) for fast exact dd107 convergence.
        const int L_eval = (mi == 2 && fs_in == 44100) ? 2 : L;
        res[mi] = evaluate_trans_design(c, fs_in, L_eval, methods[mi]);
        std::printf("  %d Hz nyquist_20k %s (taps=%d, L=%d): sb_pk=%.1f dB, sb_E=%.1f dB, pb_rip=%.1f dB, diff=%.1f dB, p0_err=%.1f dB, pre120=%d\n",
                    fs_in, mnames[mi], res[mi].poly_taps, L_eval,
                    res[mi].stopband_peak_db, res[mi].stopband_energy_db,
                    res[mi].passband_ripple_db, res[mi].stat_diff_db,
                    res[mi].p0_zero_err_db, res[mi].prering_120db_samples);
      }
      // Verify DPSS strictly outperforms Kaiser in stopband peak attenuation at identical tap length
      // while maintaining <= -140 dB |H_trans - H_stat| & exact p=0 zero-tap condition!
      CHECK(res[1].stopband_peak_db < res[0].stopband_peak_db,
            "DPSS stopband peak (%.1f) should improve over Kaiser (%.1f) at %d Hz",
            res[1].stopband_peak_db, res[0].stopband_peak_db, fs_in);
      CHECK(res[1].stat_diff_db <= -140.0, "DPSS |H_trans - H_stat| = %.1f dB > -140 dB (%d Hz)",
            res[1].stat_diff_db, fs_in);
      CHECK(res[1].p0_zero_err_db <= -280.0, "DPSS p=0 zero-tap error = %.1f dB (%d Hz)",
            res[1].p0_zero_err_db, fs_in);
      CHECK(res[2].stopband_peak_db <= -100.0, "Remez prototype stopband peak = %.1f dB (%d Hz)",
            res[2].stopband_peak_db, fs_in);
    }
  }

  // 17b: 2-band PR crossover exact reconstruction, asymmetric alpha_low != alpha_high AM distortion <= -140 dB,
  //      amplitude deviation < 0.001 dB, and low-freq percussion + sustained high-freq strings separation!
  {
    const int rate = 44100;
    const std::size_t N = 16384;
    const int L = 4;

    // Exact PR check of PrCrossoverFilter: x_low + x_high == x to machine epsilon
    PrCrossoverFilter xo(rate, 2000.0, 65);
    std::vector<double> x_pr(N + 2 * xo.half(), 0.0);
    for (std::size_t i = 0; i < x_pr.size(); ++i) {
      x_pr[i] = 0.4 * std::sin(2.0 * kPi * 1980.0 * static_cast<double>(i) / rate)
              + 0.3 * std::sin(2.0 * kPi * 8000.0 * static_cast<double>(i) / rate);
    }
    std::vector<double> x_lo(N), x_hi(N);
    xo.split(x_pr.data(), xo.half(), N, x_lo.data(), x_hi.data());
    double max_pr_err = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      max_pr_err = std::max(max_pr_err, std::fabs((x_lo[i] + x_hi[i]) - x_pr[xo.half() + i]));
    }
    const double pr_err_db = 20.0 * std::log10(max_pr_err + 1e-300);
    CHECK(pr_err_db <= -280.0, "PR crossover reconstruction error = %.1f dB", pr_err_db);

    // Asymmetric transition test near crossover frequency (2000 Hz): alpha_low: 0->1->0 while alpha_high == 0!
    Config cfg;
    cfg.filter_profile = "adaptive";
    cfg.precision = "dd107";
    cfg.stopband_db = 150.0;
    cfg.target_rate_44k = 176400;
    cfg.adaptive.multiband = true;
    cfg.adaptive.crossover_hz = 2000.0;
    const UpsamplePlan plan = plan_upsample(cfg, rate, N, 1);

    AlphaTrack asym;
    asym.in_rate = rate;
    asym.n_in = N;
    asym.hop_size = 64;
    asym.first_sample = 0;
    asym.multiband = true;
    asym.crossover_hz = 2000.0;
    const std::size_t nh = N / 64 + 2;
    asym.values.assign(nh, 0.0);
    asym.values_low.assign(nh, 0.0);
    asym.values_high.assign(nh, 0.0);
    for (std::size_t m = 0; m < nh; ++m) {
      const double t = static_cast<double>(m * 64) / static_cast<double>(rate);
      const double tc = 0.5 * static_cast<double>(N) / static_cast<double>(rate);
      const double d = std::fabs(t - tc);
      double v = 0.0;
      if (d <= 0.05) v = 1.0;
      else if (d < 0.06) v = 0.5 * (1.0 + std::cos(kPi * (d - 0.05) / 0.01));
      asym.values_low[m] = v;
      asym.values[m] = v;
      asym.values_high[m] = 0.0;  // strictly asymmetric: high band stays 0.0!
    }
    asym.max_alpha = 1.0;
    asym.max_alpha_low = 1.0;
    asym.max_alpha_high = 0.0;

    for (double f_xo_test : {1500.0, 2000.0, 2500.0, 16000.0}) {
      std::vector<double> tone(N);
      for (std::size_t i = 0; i < N; ++i)
        tone[i] = 0.5 * std::sin(2.0 * kPi * f_xo_test * static_cast<double>(i) / rate);
      std::vector<double> y_mb, y_st;
      y_mb.reserve(N * L);
      y_st.reserve(N * L);
      stream_upsample_t<dd>(
          cfg, plan, {tone}, nullptr,
          [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
            for (std::size_t k = 0; k < cnt; ++k) y_mb.push_back(dd_to_double(ch[0][k]));
          },
          nullptr, &asym);
      stream_upsample_t<dd>(
          cfg, plan, {tone}, nullptr,
          [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
            for (std::size_t k = 0; k < cnt; ++k) y_st.push_back(dd_to_double(ch[0][k]));
          },
          nullptr, nullptr);

      const std::size_t margin = static_cast<std::size_t>(plan.H) * L + 256;
      const std::size_t seg_len = y_mb.size() - 2 * margin;
      std::vector<double> diff(seg_len);
      double max_sample_diff = 0.0;
      for (std::size_t k = 0; k < seg_len; ++k) {
        diff[k] = y_mb[margin + k] - y_st[margin + k];
        max_sample_diff = std::max(max_sample_diff, std::fabs(diff[k]));
      }
      double ws = 0.0;
      const auto mag = spectrum(diff, true, &ws);
      const double fs_out = static_cast<double>(rate * L);
      const double df = fs_out / static_cast<double>(seg_len);
      const double car_ref = 0.5 * ws * 0.5;
      double sb_pk = 0.0;
      const std::size_t b_lo = static_cast<std::size_t>(std::max(0.0, std::floor((f_xo_test - 500.0) / df)));
      const std::size_t b_hi = static_cast<std::size_t>(std::min<double>(mag.size() - 1, std::ceil((f_xo_test + 500.0) / df)));
      for (std::size_t k = b_lo; k <= b_hi; ++k) sb_pk = std::max(sb_pk, mag[k]);
      const double am_db = 20.0 * std::log10(sb_pk / car_ref + 1e-300);
      const double recon_db = 20.0 * std::log10(max_sample_diff / 0.5 + 1e-300);
      CHECK(am_db <= -140.0, "multiband asym AM (%.0f Hz) = %.2f dB > -140 dB", f_xo_test, am_db);
      CHECK(recon_db <= -140.0, "multiband recon error (%.0f Hz) = %.2f dB > -140 dB", f_xo_test, recon_db);

      const std::size_t c_mid = y_mb.size() / 2;
      const std::size_t c_win = static_cast<std::size_t>(0.02 * fs_out);
      double rms_sq = 0.0;
      for (std::size_t k = c_mid - c_win / 2; k < c_mid + c_win / 2; ++k) rms_sq += y_mb[k] * y_mb[k];
      const double att_db = std::fabs(20.0 * std::log10(std::sqrt(2.0 * rms_sq / static_cast<double>(c_win)) / 0.5));
      CHECK(att_db < 0.001, "multiband amplitude dev (%.0f Hz) = %.6f dB >= 0.001 dB", f_xo_test, att_db);
    }

    // Simultaneous playback test: low-freq timpani attack (150-900 Hz) + sustained high-freq strings (4-10 kHz)
    // Verify alpha_low reaches ~1.0 at strike while alpha_high stays 0.0 (no false high-band trigger)!
    const std::size_t N2 = static_cast<std::size_t>(rate * 2);
    std::vector<double> sim(N2, 0.0);
    for (double f0 : {4000.0, 6000.0, 8000.0, 10000.0}) {
      double ph = 0.0;
      for (std::size_t i = 0; i < N2; ++i) {
        const double t = static_cast<double>(i) / rate;
        ph += 2.0 * kPi * f0 * (1.0 + 0.008 * std::sin(2.0 * kPi * 5.5 * t)) / rate;
        double env = 1.0;
        const std::size_t fn = static_cast<std::size_t>(0.1 * rate);
        if (i < fn) env = 0.5 - 0.5 * std::cos(kPi * static_cast<double>(i) / fn);
        else if (i + fn > N2) env = 0.5 - 0.5 * std::cos(kPi * static_cast<double>(N2 - i) / fn);
        sim[i] += 0.10 * env * std::sin(ph);
      }
    }
    // Band-limited low-frequency timpani strike at t = 1.0 s (energy strictly < 1200 Hz)
    const std::size_t i_hit = static_cast<std::size_t>(1.0 * rate);
    for (std::size_t i = i_hit; i < std::min(N2, i_hit + 8820); ++i) {
      const double dt = static_cast<double>(i - i_hit) / rate;
      const double attack_env = (1.0 - std::exp(-dt / 0.0005)) * std::exp(-dt / 0.05);
      sim[i] += 0.40 * attack_env * (std::sin(2.0 * kPi * 180.0 * dt)
                                     + 0.7 * std::sin(2.0 * kPi * 360.0 * dt)
                                     + 0.5 * std::sin(2.0 * kPi * 620.0 * dt)
                                     + 0.4 * std::sin(2.0 * kPi * 950.0 * dt));
    }
    const AlphaTrack a_sim = detect_transients_adaptive(cfg, rate, {sim, sim});
    const double lo_hit = a_sim.max_low_for_output_range(static_cast<std::size_t>(0.98 * rate * L),
                                                         static_cast<std::size_t>(0.06 * rate * L), L);
    const double hi_all = a_sim.max_alpha_high;
    CHECK(lo_hit >= 0.99, "multiband low-freq strike alpha_low=%.4f (expected ~1.0)", lo_hit);
    CHECK(hi_all == 0.0, "multiband high-freq sustained strings alpha_high=%.4f (expected 0.0)", hi_all);
    std::printf("  2-band PR multiband: PR_err=%.1f dB, asym AM<= -140 dB, low_hit=%.3f, high_false=%.3f verified\n",
                pr_err_db, lo_hit, hi_all);
  }
}

// ------------------------------------------------------------------ 18. Phase 2 ext: Streaming PCM Input (Item 2.3)
static void test_phase2_ext_input_streaming() {
  std::printf("[18] Phase 2 ext (Item 2.3): AudioStreamReader, sliding-window bit-exact match & duration-independent RAM\n");

  // 18a: Duration-independent total estimated RAM (input + output) across 1 min vs 60 min (4x, 16x, and plan.skip)
  {
    for (int r44 : {176400, 705600}) {
      for (const char* prec : {"dd107", "fp256"}) {
        Config c;
        c.precision = prec;
        c.target_rate_44k = r44;
        const UpsamplePlan p1 = plan_upsample(c, 44100, 44100 * 60, 2);
        const UpsamplePlan p60 = plan_upsample(c, 44100, 44100 * 3600, 2);
        CHECK(p1.estimated_bytes == p60.estimated_bytes,
              "total RAM must be duration-independent (%s %d Hz): %zu vs %zu",
              prec, r44, p1.estimated_bytes, p60.estimated_bytes);
      }
    }
    // plan.skip (192 kHz input -> 192 kHz target): 1 min vs 60 min must be identical and tiny (< 24 MiB)
    Config c_skip;
    c_skip.target_rate_48k = 192000;
    const UpsamplePlan s1 = plan_upsample(c_skip, 192000, 192000 * 60, 2);
    const UpsamplePlan s60 = plan_upsample(c_skip, 192000, 192000 * 3600, 2);
    CHECK(s1.skip && s60.skip, "192k->192k should be skip");
    CHECK(s1.estimated_bytes == s60.estimated_bytes,
          "skip total RAM must be duration-independent: %zu vs %zu", s1.estimated_bytes, s60.estimated_bytes);
    CHECK(s60.estimated_bytes < (32u << 20), "skip 60-min RAM should be < 32 MiB (got %.1f MiB)",
          static_cast<double>(s60.estimated_bytes) / (1024.0 * 1024.0));
    std::printf("  duration-independent total RAM (1 min == 60 min for 4x/16x/skip 192k=%.1f MiB) verified\n",
                static_cast<double>(s60.estimated_bytes) / (1024.0 * 1024.0));
  }

  const fs::path dir = fs::temp_directory_path() / "upsampler_test_phase2_ext";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // 18b: AudioStreamReader vs read_pcm bit-exact match across WAV (f64), FLAC (24-bit), WavPack (f32 & 24i)
  const int rate = 44100;
  const std::size_t N = 50000;
  std::vector<double> ch0(N), ch1(N);
  std::mt19937_64 rng(0x20261224ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (std::size_t i = 0; i < N; ++i) {
    const double t = static_cast<double>(i) / rate;
    ch0[i] = 0.35 * std::sin(2.0 * kPi * 440.0 * t);
    ch1[i] = 0.30 * std::cos(2.0 * kPi * 1200.0 * t);
    if (i >= 20000 && i < 21000) {
      const double dt = static_cast<double>(i - 20000) / rate;
      const double hit = 0.45 * std::exp(-dt / 0.004) * nd(rng);
      ch0[i] = std::clamp(ch0[i] + hit, -0.95, 0.95);
      ch1[i] = std::clamp(ch1[i] + hit, -0.95, 0.95);
    }
  }
  std::vector<float> f32_inter(N * 2);
  std::vector<std::int32_t> i24_inter(N * 2);
  for (std::size_t i = 0; i < N; ++i) {
    f32_inter[2 * i] = static_cast<float>(ch0[i]);
    f32_inter[2 * i + 1] = static_cast<float>(ch1[i]);
    i24_inter[2 * i] = static_cast<std::int32_t>(std::llround(ch0[i] * 8388607.0));
    i24_inter[2 * i + 1] = static_cast<std::int32_t>(std::llround(ch1[i] * 8388607.0));
  }
  const fs::path p_wav = dir / "s.wav";
  const fs::path p_flac = dir / "s.flac";
  const fs::path p_wvf = dir / "sf.wv";
  const fs::path p_wvi = dir / "si.wv";
  Metadata md;
  {
    std::vector<double> d64_inter(N * 2);
    for (std::size_t i = 0; i < N; ++i) { d64_inter[2 * i] = ch0[i]; d64_inter[2 * i + 1] = ch1[i]; }
    write_wav_double(p_wav, rate, 2, d64_inter.data(), N, md);
    write_flac(p_flac, rate, 2, 24, i24_inter.data(), N, md);
    write_wavpack_float(p_wvf, rate, 2, f32_inter.data(), N, md, 2);
    write_wavpack_int(p_wvi, rate, 2, 24, i24_inter.data(), N, md, 2);
  }
  for (const fs::path& fp : {p_wav, p_flac, p_wvf, p_wvi}) {
    const PcmTrack full = read_pcm(fp);
    AudioStreamReader rd;
    rd.open(fp);
    CHECK(rd.rate() == full.rate && rd.channels() == full.channels(), "stream header match %s", fp.filename().c_str());
    std::vector<std::vector<double>> got(static_cast<std::size_t>(rd.channels()));
    // Odd chunk size (7777) to stress FLAC/WavPack frame boundary splitting
    while (rd.append_frames(got, 7777) > 0) {}
    CHECK(got[0].size() == full.frames(), "stream frame count %s: %zu vs %zu",
          fp.filename().c_str(), got[0].size(), full.frames());
    bool exact = true;
    for (int c = 0; c < full.channels() && exact; ++c) {
      if (std::memcmp(got[c].data(), full.ch[c].data(), full.frames() * sizeof(double)) != 0) exact = false;
    }
    CHECK(exact, "AudioStreamReader vs read_pcm bit-exact mismatch for %s", fp.filename().c_str());
  }
  std::printf("  AudioStreamReader vs read_pcm (WAV f64 / FLAC 24i / WavPack 32f & 24i): 100%% bit-exact\n");

  // 18c: stream_upsample_reader_t<dd> vs stream_upsample_t<dd> bit-exact across linear_sharp, adaptive, multiband & skip
  {
    const PcmTrack ref_pcm = read_pcm(p_flac);
    Halo halo;
    halo.left = {std::vector<double>(2048, 0.05), std::vector<double>(2048, -0.03)};
    halo.right = {std::vector<double>(2048, -0.04), std::vector<double>(2048, 0.02)};

    auto verify_mode = [&](const char* label, Config cfg, std::size_t fft_ov) {
      const UpsamplePlan plan = plan_upsample(cfg, rate, ref_pcm.frames(), 2, fft_ov);
      AlphaTrack a_full, a_stream;
      const AlphaTrack* ap_full = nullptr;
      const AlphaTrack* ap_stream = nullptr;
      if (plan.is_adaptive) {
        a_full = detect_transients_adaptive(cfg, rate, ref_pcm.ch, &halo.left, &halo.right, 123);
        AudioStreamReader ard;
        ard.open(p_flac);
        std::vector<std::vector<double>> det_tail;
        a_stream = detect_transients_adaptive_stream(cfg, ard, ref_pcm.frames(), &halo.left, &halo.right, 123,
                                                     &det_tail, 1024);
        CHECK(a_full.first_sample == a_stream.first_sample && a_full.values.size() == a_stream.values.size(),
              "%s alpha size match", label);
        const bool a_exact = (std::memcmp(a_full.values.data(), a_stream.values.data(),
                                          a_full.values.size() * sizeof(double)) == 0);
        CHECK(a_exact, "%s streaming alpha bit-exact mismatch", label);
        CHECK(det_tail.size() == 2 && det_tail[0].size() == 1024, "%s det tail size", label);
        CHECK(std::memcmp(det_tail[0].data(), ref_pcm.ch[0].data() + (ref_pcm.frames() - 1024),
                          1024 * sizeof(double)) == 0,
              "%s det tail content", label);
        ap_full = &a_full;
        ap_stream = &a_stream;
      }

      std::vector<std::vector<dd>> y_mem(2), y_rd(2);
      stream_upsample_t<dd>(
          cfg, plan, ref_pcm.ch, &halo,
          [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
            for (int c = 0; c < 2; ++c) y_mem[c].insert(y_mem[c].end(), ch[c].begin(), ch[c].begin() + static_cast<std::ptrdiff_t>(cnt));
          },
          nullptr, ap_full);

      AudioStreamReader rd;
      rd.open(p_flac);
      std::vector<std::vector<double>> up_tail;
      stream_upsample_reader_t<dd>(
          cfg, plan, rd, &halo,
          [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
            for (int c = 0; c < 2; ++c) y_rd[c].insert(y_rd[c].end(), ch[c].begin(), ch[c].begin() + static_cast<std::ptrdiff_t>(cnt));
          },
          nullptr, ap_stream, nullptr, &up_tail, 1024);

      CHECK(y_mem[0].size() == y_rd[0].size(), "%s output size match", label);
      bool exact = true;
      for (int c = 0; c < 2 && exact; ++c) {
        if (std::memcmp(y_mem[c].data(), y_rd[c].data(), y_mem[c].size() * sizeof(dd)) != 0) exact = false;
      }
      CHECK(exact, "%s stream_upsample_reader_t vs stream_upsample_t bit-exact mismatch", label);
      CHECK(up_tail.size() == 2 && up_tail[0].size() == 1024, "%s upsample tail size", label);
      CHECK(std::memcmp(up_tail[0].data(), ref_pcm.ch[0].data() + (ref_pcm.frames() - 1024),
                        1024 * sizeof(double)) == 0,
            "%s upsample tail content", label);
    };

    Config c_lin;
    c_lin.precision = "dd107";
    c_lin.target_rate_44k = 176400;
    c_lin.tap_length = 2048;
    verify_mode("linear_sharp (3 chunks)", c_lin, /*fft_ov=*/96000);

    Config c_ad = c_lin;
    c_ad.filter_profile = "adaptive";
    verify_mode("adaptive (multi-chunk)", c_ad, /*fft_ov=*/96000);

    Config c_mb = c_ad;
    c_mb.adaptive.multiband = true;
    verify_mode("adaptive+multiband (multi-chunk)", c_mb, /*fft_ov=*/96000);

    Config c_sk = c_lin;
    c_sk.target_rate_44k = 88200;
    // Skip test using 88.2kHz file
    const fs::path p_88 = dir / "s88.wav";
    write_wav_f64(p_88, 88200, ch0);
    const PcmTrack ref88 = read_pcm(p_88);
    const UpsamplePlan pl_sk = plan_upsample(c_sk, 88200, ref88.frames(), 1);
    CHECK(pl_sk.skip, "88.2k -> 88.2k skip");
    std::vector<dd> ym_sk, yr_sk;
    stream_upsample_t<dd>(c_sk, pl_sk, ref88.ch, nullptr,
                          [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
                            ym_sk.insert(ym_sk.end(), ch[0].begin(), ch[0].begin() + static_cast<std::ptrdiff_t>(cnt));
                          });
    AudioStreamReader rd88;
    rd88.open(p_88);
    stream_upsample_reader_t<dd>(c_sk, pl_sk, rd88, nullptr,
                                 [&](const std::vector<std::vector<dd>>& ch, std::size_t cnt, std::size_t, std::size_t) {
                                   yr_sk.insert(yr_sk.end(), ch[0].begin(), ch[0].begin() + static_cast<std::ptrdiff_t>(cnt));
                                 });
    CHECK(ym_sk.size() == yr_sk.size() && std::memcmp(ym_sk.data(), yr_sk.data(), ym_sk.size() * sizeof(dd)) == 0,
          "skip streaming bit-exact match");

    std::printf("  stream_upsample_reader_t<dd> (linear_sharp / adaptive / multiband / skip): 100%% bit-exact\n");
  }

  fs::remove_all(dir);
}

// ------------------------------------------------------------------ 19. Phase 2 ext: PolyphaseUpolsBackend
template <class T>
static void check_upols_vs_ols(const char* label, const char* prec_str, std::int64_t tap_len,
                               double max_err_db) {
  using MT = MpTraits<T>;
  Config cfg;
  cfg.precision = prec_str;
  cfg.target_rate_44k = 176400;
  cfg.tap_length = tap_len;
  cfg.stopband_db = (std::is_same_v<T, double>) ? 150.0 : 200.0;

  const std::size_t n_in = 3200;
  const std::size_t h_len = static_cast<std::size_t>(tap_len / 2);
  std::vector<std::vector<double>> ch(2, std::vector<double>(n_in));
  Halo halo;
  halo.left.assign(2, std::vector<double>(h_len));
  halo.right.assign(2, std::vector<double>(h_len));
  for (std::size_t i = 0; i < h_len; ++i) {
    const double t = static_cast<double>(i) / 44100.0;
    halo.left[0][i] = 0.25 * std::sin(2.0 * kPi * 700.0 * t);
    halo.left[1][i] = 0.25 * std::cos(2.0 * kPi * 1300.0 * t);
    halo.right[0][i] = 0.25 * std::sin(2.0 * kPi * 1100.0 * t);
    halo.right[1][i] = 0.25 * std::cos(2.0 * kPi * 1900.0 * t);
  }
  for (std::size_t i = 0; i < n_in; ++i) {
    const double t = static_cast<double>(i) / 44100.0;
    ch[0][i] = 0.4 * std::sin(2.0 * kPi * 1000.0 * t) + 0.25 * std::sin(2.0 * kPi * 7350.0 * t);
    ch[1][i] = 0.35 * std::cos(2.0 * kPi * 2300.0 * t) - 0.2 * std::sin(2.0 * kPi * 12100.0 * t);
  }

  const UpsamplePlan pl_ols = plan_upsample(cfg, 44100, n_in, 2, /*fft_override=*/0, /*force_upols=*/false);
  const UpsamplePlan pl_upols = plan_upsample(cfg, 44100, n_in, 2, /*fft_override=*/0, /*force_upols=*/true);
  CHECK(pl_ols.backend == "overlap_save", "%s ols backend=%s", label, pl_ols.backend.c_str());
  CHECK(pl_upols.backend == "polyphase_upols" && pl_upols.upols_partitions >= 2,
        "%s upols backend=%s P=%zu", label, pl_upols.backend.c_str(), pl_upols.upols_partitions);

  std::vector<std::vector<T>> y_ols(2), y_up1(2), y_up2(2);
  stream_upsample_t<T>(cfg, pl_ols, ch, &halo,
                       [&](const std::vector<std::vector<T>>& blk, std::size_t cnt, std::size_t, std::size_t) {
                         for (int c = 0; c < 2; ++c)
                           y_ols[c].insert(y_ols[c].end(), blk[c].begin(), blk[c].begin() + static_cast<std::ptrdiff_t>(cnt));
                       });

  // Reuse the same PolyphaseUpolsBackend across two runs to verify reset_state() determinism.
  auto up_backend = create_convolution_backend<T>(pl_upols, cfg.threads);
  stream_upsample_t<T>(cfg, pl_upols, ch, &halo,
                       [&](const std::vector<std::vector<T>>& blk, std::size_t cnt, std::size_t, std::size_t) {
                         for (int c = 0; c < 2; ++c)
                           y_up1[c].insert(y_up1[c].end(), blk[c].begin(), blk[c].begin() + static_cast<std::ptrdiff_t>(cnt));
                       },
                       up_backend.get());
  stream_upsample_t<T>(cfg, pl_upols, ch, &halo,
                       [&](const std::vector<std::vector<T>>& blk, std::size_t cnt, std::size_t, std::size_t) {
                         for (int c = 0; c < 2; ++c)
                           y_up2[c].insert(y_up2[c].end(), blk[c].begin(), blk[c].begin() + static_cast<std::ptrdiff_t>(cnt));
                       },
                       up_backend.get());

  CHECK(y_ols[0].size() == n_in * 4 && y_up1[0].size() == n_in * 4 && y_up2[0].size() == n_in * 4,
        "%s output lengths mismatch", label);
  for (int c = 0; c < 2; ++c) {
    CHECK(std::memcmp(y_up1[c].data(), y_up2[c].data(), y_up1[c].size() * sizeof(T)) == 0,
          "%s reset_state reuse ch%d not bit-exact", label, c);
  }
  double max_err = 0.0;
  for (int c = 0; c < 2; ++c) {
    for (std::size_t i = 0; i < y_ols[c].size(); ++i) {
      max_err = std::max(max_err, std::fabs(MT::to_double(y_up1[c][i] - y_ols[c][i])));
    }
  }
  const double err_db = 20.0 * std::log10(max_err + 1e-308);
  std::printf("  %s (taps_in=%lld, P=%zu, chunks=%zu): max diff vs OverlapSave = %.3e (%.1f dB)\n",
              label, static_cast<long long>(tap_len), pl_upols.upols_partitions, pl_upols.chunk_count,
              max_err, err_db);
  CHECK(err_db <= max_err_db, "%s err_db=%.1f > %.1f", label, err_db, max_err_db);
}

static void test_phase2_ext_polyphase_upols() {
  std::printf("[19] Phase 2 ext: PolyphaseUpolsBackend (ultra-long taps, all precisions, auto-switch, 2-pass)\n");

  // 1. Auto-switch policy & RAM reduction verification
  {
    Config cfg;
    cfg.precision = "dd107";
    cfg.target_rate_44k = 176400;

    cfg.tap_length = 16384;
    const UpsamplePlan p_std = plan_upsample(cfg, 44100, 44100 * 300, 2);
    CHECK(p_std.backend == "overlap_save" && p_std.upols_partitions == 0, "16384 -> overlap_save");

    cfg.tap_length = 1000000;
    const UpsamplePlan p_1m = plan_upsample(cfg, 44100, 44100 * 300, 2);
    CHECK(p_1m.backend == "overlap_save", "1M 4x -> overlap_save");

    cfg.tap_length = 2000000;
    const UpsamplePlan p_2m = plan_upsample(cfg, 44100, 44100 * 300, 2);
    CHECK(p_2m.backend == "polyphase_upols" && p_2m.upols_partitions == 16,
          "2M 4x -> polyphase_upols P=%zu", p_2m.upols_partitions);

    cfg.tap_length = 10000000;
    const UpsamplePlan p_10m_dd = plan_upsample(cfg, 44100, 44100 * 300, 2);
    CHECK(p_10m_dd.backend == "polyphase_upols" && p_10m_dd.upols_partitions == 32,
          "10M 4x dd107 -> polyphase_upols P=%zu", p_10m_dd.upols_partitions);
    const double dd_gib = static_cast<double>(p_10m_dd.estimated_bytes) / (1024.0 * 1024.0 * 1024.0);
    CHECK(dd_gib < 3.0, "10M 4x dd107 est=%.2f GiB (expected < 3.0 GiB)", dd_gib);

    Config cfg_fp256 = cfg;
    cfg_fp256.precision = "fp256";
    const UpsamplePlan p_10m_256 = plan_upsample(cfg_fp256, 44100, 44100 * 300, 2);
    const double fp256_gib = static_cast<double>(p_10m_256.estimated_bytes) / (1024.0 * 1024.0 * 1024.0);
    CHECK(p_10m_256.backend == "polyphase_upols" && fp256_gib < 6.5,
          "10M 4x fp256 est=%.2f GiB (expected < 6.5 GiB)", fp256_gib);

    Config cfg_16x = cfg;
    cfg_16x.target_rate_44k = 705600;
    cfg_16x.tap_length = 1000000;
    const UpsamplePlan p_1m_16x = plan_upsample(cfg_16x, 44100, 44100 * 300, 2);
    CHECK(p_1m_16x.backend == "polyphase_upols", "1M 16x -> polyphase_upols");

    Config cfg_ad = cfg;
    cfg_ad.filter_profile = "adaptive";
    cfg_ad.tap_length = 5000000;
    const UpsamplePlan p_ad = plan_upsample(cfg_ad, 44100, 44100 * 300, 2);
    CHECK(p_ad.backend == "overlap_save", "adaptive stays overlap_save");

    std::printf("  auto-switch plans OK: dd107 10M 4x = %.2f GiB (P=%zu), fp256 10M 4x = %.2f GiB (P=%zu)\n",
                dd_gib, p_10m_dd.upols_partitions, fp256_gib, p_10m_256.upols_partitions);
  }

  // 2. Machine-precision exactness vs OverlapSaveBackend across all precisions (Kaiser & DPSS)
  check_upols_vs_ols<double>("double (Kaiser)", "double", 5000, -280.0);
  check_upols_vs_ols<dd>("dd107  (Kaiser)", "dd107", 5000, -600.0);
  check_upols_vs_ols<dd>("dd107  (DPSS)", "dd107", 512, -600.0);
  check_upols_vs_ols<fp128>("fp128  (Kaiser)", "fp128", 3000, -900.0);
  check_upols_vs_ols<fp256>("fp256  (Kaiser)", "fp256", 2400, -1500.0);

  // 3. End-to-end 2-pass album pipeline with auto-selected PolyphaseUpolsBackend (tap_length = 1,200,000, 4x)
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_upols";
  fs::remove_all(dir);
  fs::create_directories(dir / "in");
  const std::size_t n_in = 8192;
  std::vector<double> s(n_in);
  for (std::size_t i = 0; i < n_in; ++i) {
    s[i] = 0.5 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / 44100.0);
  }
  write_wav_f64(dir / "in" / "01.wav", 44100, s);

  Config cfg_e2e;
  cfg_e2e.precision = "double";
  cfg_e2e.target_rate_44k = 176400;
  cfg_e2e.tap_length = 1200000;  // M = 2,400,000 > 2,097,152 -> auto polyphase_upols
  cfg_e2e.output_format = "wv";
  cfg_e2e.sample_format = "float";
  cfg_e2e.bit_depth = 32;
  cfg_e2e.normalize_peaks = true;

  std::ostringstream js;
  CHECK(inspect_album_json(cfg_e2e, dir / "in", js) == 0, "inspect_album_json failed");
  CHECK(js.str().find("\"backend\":\"polyphase_upols\"") != std::string::npos,
        "inspect_json should report polyphase_upols");

  CHECK(process_album(cfg_e2e, dir / "in", dir / "out", false) == 0, "process_album UPOLS failed");
  const PcmTrack out_wv = read_pcm(dir / "out" / "01.wv");
  CHECK(out_wv.rate == 176400 && out_wv.frames() == n_in * 4,
        "out rate=%d frames=%zu", out_wv.rate, out_wv.frames());
  double peak = 0.0;
  for (std::size_t i = 1000; i + 1000 < out_wv.frames(); ++i) {
    peak = std::max(peak, std::fabs(out_wv.ch[0][i]));
  }
  CHECK(std::fabs(peak - 0.5) < 1e-3, "UPOLS e2e sine peak=%.6f", peak);
  std::printf("  e2e 2-pass album (tap_length=1,200,000, double, 4x .wv): OK (peak=%.6f)\n", peak);

  // 4. Step 2: tap_length = 0 (per-track full-coverage R = n_in, output taps = 2*L*n_in + 1)
  {
    Config cfg_full;
    cfg_full.precision = "dd107";
    cfg_full.target_rate_44k = 176400;
    cfg_full.tap_length = 0;

    // 5-minute 44.1 kHz stereo track: R = 13,230,000 -> output taps = 105,840,001, auto UPOLS
    const std::size_t n5m = 44100 * 300;
    const UpsamplePlan p5m = plan_upsample(cfg_full, 44100, n5m, 2);
    CHECK(p5m.H == static_cast<std::int64_t>(n5m), "5m full-track H=%lld", static_cast<long long>(p5m.H));
    CHECK(p5m.taps == static_cast<std::int64_t>(2 * 4 * n5m + 1), "5m full-track taps=%lld",
          static_cast<long long>(p5m.taps));
    CHECK(p5m.backend == "polyphase_upols", "5m full-track backend=%s", p5m.backend.c_str());
    const double full5m_gib = static_cast<double>(p5m.estimated_bytes) / (1024.0 * 1024.0 * 1024.0);
    CHECK(full5m_gib < 7.0, "5m full-track dd107 est=%.2f GiB (expected < 7.0 GiB)", full5m_gib);

    // Per-track 2-track album E2E with different track lengths (n1 != n2)
    const fs::path fdir = dir / "full_track_album";
    fs::create_directories(fdir / "in");
    const std::size_t n1 = 2000, n2 = 3000;
    std::vector<double> t1(n1), t2(n2);
    for (std::size_t i = 0; i < n1; ++i)
      t1[i] = 0.45 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / 44100.0);
    for (std::size_t i = 0; i < n2; ++i)
      t2[i] = 0.45 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(n1 + i) / 44100.0);
    write_wav_f64(fdir / "in" / "01.wav", 44100, t1);
    write_wav_f64(fdir / "in" / "02.wav", 44100, t2);

    Config cfg_f2 = cfg_full;
    cfg_f2.output_format = "wv";
    cfg_f2.sample_format = "float";
    cfg_f2.bit_depth = 32;
    cfg_f2.normalize_peaks = true;
    cfg_f2.gapless = true;

    std::ostringstream fjs;
    CHECK(inspect_album_json(cfg_f2, fdir / "in", fjs) == 0, "inspect tap_length=0 failed");
    CHECK(fjs.str().find("\"taps\":16001") != std::string::npos &&
              fjs.str().find("\"taps\":24001") != std::string::npos,
          "expected per-track full taps 16001 and 24001 in inspect json");

    CHECK(process_album(cfg_f2, fdir / "in", fdir / "out", false) == 0, "process_album tap_length=0 failed");
    const PcmTrack o1 = read_pcm(fdir / "out" / "01.wv");
    const PcmTrack o2 = read_pcm(fdir / "out" / "02.wv");
    CHECK(o1.frames() == n1 * 4 && o2.frames() == n2 * 4, "tap_length=0 output frames mismatch");
    double b_err = 0.0;
    for (std::size_t i = 0; i < 100; ++i) {
      const double ref = 0.45 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(n1 * 4 + i) / 176400.0);
      b_err = std::max(b_err, std::fabs(o2.ch[0][i] - ref));
    }
    CHECK(b_err < 1e-4, "tap_length=0 gapless boundary err=%.3e", b_err);
    std::printf("  Step 2 tap_length=0 OK: 5m 4x dd107 = %lld taps (%.2f GiB UPOLS), 2-track per-track E2E boundary err=%.2e\n",
                static_cast<long long>(p5m.taps), full5m_gib, b_err);
  }

  fs::remove_all(dir);
}

static void test_profile_analyzer_json() {
  std::printf("[Test 20] Native profile analyzer JSON (--analyze-json) & detector diagnostics\n");
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_profile_analyzer";
  fs::remove_all(dir);
  fs::create_directories(dir);

  const int sr = 44100;
  const std::size_t n = static_cast<std::size_t>(sr) * 3;  // 3 seconds

  // Track 1: smoothly faded stationary 1 kHz sine wave (no abrupt step edges, no transients)
  std::vector<double> sine(n);
  const std::size_t fade = static_cast<std::size_t>(0.25 * sr);
  for (std::size_t i = 0; i < n; ++i) {
    double env = 1.0;
    if (i < fade) {
      env = 0.5 - 0.5 * std::cos(kPi * static_cast<double>(i) / static_cast<double>(fade));
    } else if (i + fade > n) {
      env = 0.5 - 0.5 * std::cos(kPi * static_cast<double>(n - i) / static_cast<double>(fade));
    }
    sine[i] = 0.5 * env * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / static_cast<double>(sr));
  }
  write_wav_f64(dir / "01_sine.wav", sr, sine);

  // Track 2: quiet bed + 3 sharp broadband impulses at 0.6s, 1.5s, 2.4s
  std::vector<double> trans(n);
  for (std::size_t i = 0; i < n; ++i) {
    trans[i] = 0.02 * std::sin(2.0 * kPi * 440.0 * static_cast<double>(i) / static_cast<double>(sr));
  }
  const std::size_t imp_pos[] = {static_cast<std::size_t>(0.6 * sr), static_cast<std::size_t>(1.5 * sr),
                                 static_cast<std::size_t>(2.4 * sr)};
  for (std::size_t p : imp_pos) {
    trans[p] += 0.90;
    if (p + 1 < n) trans[p + 1] -= 0.45;
  }
  write_wav_f64(dir / "02_transients.wav", sr, trans);

  // Unit check 1: audio signal summary
  {
    AudioStreamReader r1;
    r1.open(dir / "01_sine.wav");
    const AudioSignalSummary s1 = analyze_audio_signal_stream(r1, 2000.0);
    CHECK(s1.valid, "sine audio summary should be valid");
    CHECK(s1.crest_factor_db > 2.8 && s1.crest_factor_db < 4.5, "sine crest=%.2f dB (expected ~3.4)",
          s1.crest_factor_db);

    AudioStreamReader r2;
    r2.open(dir / "02_transients.wav");
    const AudioSignalSummary s2 = analyze_audio_signal_stream(r2, 2000.0);
    CHECK(s2.valid, "transient audio summary should be valid");
    CHECK(s2.crest_factor_db > 15.0, "transient crest=%.2f dB (expected > 15)", s2.crest_factor_db);
    CHECK(s2.has_band_transients, "expected band_transients populated");
    CHECK(s2.has_hf_16_20 && s2.has_edge_20k, "expected HF & 20k edge stats populated at 44.1k");
  }

  // Unit check 2: detector diagnostics & alpha summary
  {
    Config cfg;
    cfg.filter_profile = "adaptive";
    cfg.adaptive_mode = "balanced";
    cfg.gapless = false;

    AdaptiveDetectorDiagnostics d_sine, d_trans;
    AlphaTrack a_sine, a_trans;
    {
      AudioStreamReader r1;
      r1.open(dir / "01_sine.wav");
      a_sine = detect_transients_adaptive_stream(cfg, r1, n, nullptr, nullptr, 0, nullptr, 0, &d_sine);
    }
    {
      AudioStreamReader r2;
      r2.open(dir / "02_transients.wav");
      a_trans = detect_transients_adaptive_stream(cfg, r2, n, nullptr, nullptr, 0, nullptr, 0, &d_trans);
    }

    const AlphaSummary sum_sine = summarize_alpha_track(a_sine, &d_sine);
    const AlphaSummary sum_trans = summarize_alpha_track(a_trans, &d_trans);
    CHECK(sum_sine.valid && sum_trans.valid, "alpha summaries must be valid");
    CHECK(sum_sine.zero_ratio > 0.99, "sine zero_ratio=%.4f (expected > 0.99)", sum_sine.zero_ratio);
    CHECK(sum_sine.strong_events_ge_0p5.count == 0, "sine strong events=%zu (expected 0)",
          sum_sine.strong_events_ge_0p5.count);
    CHECK(d_sine.all_gates_pass_ratio == 0.0, "sine all_gates_pass_ratio=%.4f (expected 0)",
          d_sine.all_gates_pass_ratio);

    CHECK(sum_trans.strong_events_ge_0p5.count >= 2, "transient strong events=%zu (expected >= 2)",
          sum_trans.strong_events_ge_0p5.count);
    CHECK(!sum_trans.notable_timestamps.empty(), "expected notable_timestamps for transient track");
    CHECK(d_trans.all_gates_pass_ratio > 0.0, "transient all_gates_pass_ratio=%.4f (expected > 0)",
          d_trans.all_gates_pass_ratio);
    CHECK(d_trans.subbands[7].hi_hz > 15000.0, "top subband hi_hz=%.1f (expected > 15000)",
          d_trans.subbands[7].hi_hz);
  }

  // E2E check: analyze_album_json (single-band & multiband)
  {
    Config cfg;
    cfg.adaptive_mode = "balanced";
    cfg.adaptive.multiband = false;
    cfg.gapless = true;
    std::ostringstream oss;
    CHECK(analyze_album_json(cfg, dir, oss) == 0, "analyze_album_json failed");
    const std::string js = oss.str();
    CHECK(js.find("\"schema_version\": 2") != std::string::npos, "missing schema_version");
    CHECK(js.find("\"source\": \"upsampler_native\"") != std::string::npos, "missing source");
    CHECK(js.find("\"album_summary\"") != std::string::npos, "missing album_summary");
    CHECK(js.find("\"album_consistency\": \"mixed\"") != std::string::npos, "expected mixed consistency");
    CHECK(js.find("\"detector_diagnostics\"") != std::string::npos, "missing detector_diagnostics");
    CHECK(js.find("\"subband_active_ratios\"") != std::string::npos, "missing subband_active_ratios");
    CHECK(js.find("\"band_transients\"") != std::string::npos, "missing band_transients");
    CHECK(js.find("\"high_frequency_profile\"") != std::string::npos, "missing high_frequency_profile");
    CHECK(js.find("\"notable_timestamps\"") != std::string::npos, "missing notable_timestamps");
    CHECK(js.find("\"multiband_alpha\"") == std::string::npos, "unexpected multiband_alpha when disabled");

    cfg.adaptive.multiband = true;
    std::ostringstream oss_mb;
    CHECK(analyze_album_json(cfg, dir, oss_mb) == 0, "analyze_album_json (multiband) failed");
    CHECK(oss_mb.str().find("\"multiband_alpha\"") != std::string::npos, "missing multiband_alpha when enabled");

    // Save <album_name>.upsampler.json directly into the input directory & test skip_existing
    bool skipped = true;
    const fs::path saved = analyze_album_to_file(cfg, dir, /*skip_existing=*/true, &skipped);
    CHECK(!skipped, "first analyze_album_to_file should not be skipped");
    CHECK(saved.parent_path() == dir, "saved JSON parent mismatch: %s", saved.string().c_str());
    CHECK(saved.filename() == "upsampler_test_profile_analyzer.upsampler.json", "saved JSON filename=%s",
          saved.filename().string().c_str());
    CHECK(fs::exists(saved) && fs::file_size(saved) > 200, "saved JSON missing or too small");
    CHECK(!fs::exists(fs::path(saved.string() + ".part")), "stale .part file left behind");

    bool skipped2 = false;
    const fs::path saved2 = analyze_album_to_file(cfg, dir, /*skip_existing=*/true, &skipped2);
    CHECK(skipped2 && saved2 == saved, "second analyze_album_to_file with skip_existing should skip");
  }

  fs::remove_all(dir);
  std::printf("  Profile analyzer JSON & detector diagnostics OK\n");
}

static void test_integer_pcm_downsampling() {
  std::printf("[Test 21] Integer-ratio PCM downsampling (384->192k / 768->192k, AA stopband, gapless E2E)\n");
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_pcm_downsample";
  fs::remove_all(dir);
  fs::create_directories(dir / "in");

  // 1) Default allow_downsample=false keeps skip behavior
  {
    Config cfg;
    cfg.target_rate_48k = 192000;
    cfg.allow_downsample = false;
    const UpsamplePlan p = plan_upsample(cfg, 384000, 38400, 2);
    CHECK(p.skip && !p.is_downsample && p.out_rate == 384000, "default allow_downsample=false should skip");
  }

  // 2) Passband accuracy + anti-aliasing stopband rejection (384k -> 192k, D=2, dd107)
  {
    Config cfg;
    cfg.precision = "dd107";
    cfg.target_rate_48k = 192000;
    cfg.allow_downsample = true;
    cfg.tap_length = 2048;  // R=1024 -> M=2048 -> automatic DPSS window!
    cfg.stopband_db = 150.0;

    const int fs_in = 384000;
    const std::size_t n_in = 32768;  // D=2 -> 16384 out frames
    const UpsamplePlan plan = plan_upsample(cfg, fs_in, n_in, 1);
    CHECK(!plan.skip && plan.is_downsample && plan.D == 2 && plan.out_rate == 192000 && plan.out_frames() == n_in / 2,
          "384k->192k plan mismatch (skip=%d ds=%d D=%d out=%d frames=%zu)", plan.skip, plan.is_downsample, plan.D,
          plan.out_rate, plan.out_frames());

    // Signal: 1 kHz (passband, amp 0.5) + 120 kHz (above 96 kHz target Nyquist, amp 0.5 -> would alias to 72 kHz)
    std::vector<std::vector<double>> ch(1, std::vector<double>(n_in));
    for (std::size_t i = 0; i < n_in; ++i) {
      const double t = static_cast<double>(i) / static_cast<double>(fs_in);
      ch[0][i] = 0.5 * std::sin(2.0 * kPi * 1000.0 * t) + 0.5 * std::sin(2.0 * kPi * 120000.0 * t);
    }

    std::vector<double> out_stream;
    out_stream.reserve(plan.out_frames());
    stream_upsample_t<dd>(
        cfg, plan, ch, nullptr,
        [&](const std::vector<std::vector<dd>>& blk, std::size_t cnt, std::size_t, std::size_t) {
          for (std::size_t k = 0; k < cnt; ++k) out_stream.push_back(MpTraits<dd>::to_double(blk[0][k]));
        });
    CHECK(out_stream.size() == n_in / 2, "downsample output frame count=%zu (expected %zu)", out_stream.size(), n_in / 2);

    // Measure interior error vs pure 1 kHz sine at 192 kHz (120 kHz must be rejected <= -145 dB)
    const std::size_t margin = 2048;
    double max_err = 0.0;
    for (std::size_t k = margin; k + margin < out_stream.size(); ++k) {
      const double t = static_cast<double>(k) / 192000.0;
      const double ref = 0.5 * std::sin(2.0 * kPi * 1000.0 * t);
      max_err = std::max(max_err, std::fabs(out_stream[k] - ref));
    }
    const double err_db = 20.0 * std::log10(std::max(max_err / 0.5, 1e-20));
    CHECK(err_db < -145.0, "384k->192k passband+alias rejection err=%.1f dB (expected < -145 dB)", err_db);
    std::printf("  384k->192k (D=2, dd107, DPSS) passband+120kHz alias rejection = %.1f dB\n", err_db);
  }

  // 3) 2-track gapless E2E album (384k -> 192k 32-bit float .wv) + inspect_album_json + adaptive auto-bypass
  {
    const int fs_in = 384000;
    const std::size_t n1 = 16000, n2 = 16000;
    std::vector<double> t1(n1), t2(n2);
    for (std::size_t i = 0; i < n1; ++i)
      t1[i] = 0.45 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / static_cast<double>(fs_in));
    for (std::size_t i = 0; i < n2; ++i)
      t2[i] = 0.45 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(n1 + i) / static_cast<double>(fs_in));
    write_wav_f64(dir / "in" / "01.wav", fs_in, t1);
    write_wav_f64(dir / "in" / "02.wav", fs_in, t2);

    Config cfg;
    cfg.precision = "dd107";
    cfg.filter_profile = "adaptive";  // must auto-bypass adaptive on downsample without failing
    cfg.output_format = "wv";
    cfg.sample_format = "float";
    cfg.bit_depth = 32;
    cfg.target_rate_48k = 192000;
    cfg.allow_downsample = true;
    cfg.tap_length = 2048;
    cfg.gapless = true;
    cfg.normalize_peaks = false;

    std::ostringstream ijs;
    CHECK(inspect_album_json(cfg, dir / "in", ijs) == 0, "inspect_album_json downsample failed");
    CHECK(ijs.str().find("\"mode\":\"downsample\"") != std::string::npos &&
              ijs.str().find("\"is_downsample\":true") != std::string::npos &&
              ijs.str().find("\"downsample_ratio\":2") != std::string::npos &&
              ijs.str().find("\"adaptive_bypassed\":true") != std::string::npos,
          "inspect_album_json missing downsample/adaptive_bypassed fields");

    CHECK(process_album(cfg, dir / "in", dir / "out", false) == 0, "process_album downsample failed");
    const PcmTrack o1 = read_pcm(dir / "out" / "01.wv");
    const PcmTrack o2 = read_pcm(dir / "out" / "02.wv");
    CHECK(o1.rate == 192000 && o2.rate == 192000, "downsample output rate=%d/%d (expected 192000)", o1.rate, o2.rate);
    CHECK(o1.frames() == n1 / 2 && o2.frames() == n2 / 2, "downsample output frames=%zu/%zu", o1.frames(), o2.frames());

    double b_err = 0.0;
    for (std::size_t k = 0; k < 200; ++k) {
      const double ref = 0.45 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(n1 / 2 + k) / 192000.0);
      b_err = std::max(b_err, std::fabs(o2.ch[0][k] - ref));
    }
    CHECK(b_err < 1e-6, "downsample gapless boundary err=%.3e", b_err);
    std::printf("  384k->192k 2-track gapless 32f .wv E2E boundary err = %.2e\n", b_err);
  }

  fs::remove_all(dir);
}

static void test_flac_default_compression_and_migration() {
  std::printf("[Test 22] Default FLAC 24-bit int, compression levels 0/5/8 bit-exact, legacy migration & clip warning\n");
  const fs::path dir = fs::temp_directory_path() / "upsampler_test_flac_default";
  fs::remove_all(dir);
  fs::create_directories(dir / "in");

  // 1) Invalid compression levels rejected
  for (int bad_lvl : {-1, 9, 100}) {
    Config c;
    c.flac_compression_level = bad_lvl;
    bool threw = false;
    try {
      validate_config(c);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw, "expected error for flac_compression_level=%d", bad_lvl);
  }

  // 2) Legacy config migration: format omitted + sample_format="float" -> wv + migration notice
  {
    const fs::path leg = dir / "legacy_float.toml";
    std::ofstream tf(leg);
    tf << "[output]\nsample_format = \"float\"\n";
    tf.close();
    const Config lc = load_config(leg.string());
    CHECK(lc.output_format == "wv" && lc.bit_depth == 32 && lc.legacy_float_format_migrated,
          "legacy float migration mismatch: fmt=%s bd=%d flag=%d", lc.output_format.c_str(), lc.bit_depth,
          lc.legacy_float_format_migrated);
    const auto warns = config_warnings(lc);
    bool has_mig = false;
    for (const auto& w : warns)
      if (w.find("migration notice") != std::string::npos) has_mig = true;
    CHECK(has_mig, "expected migration notice warning for legacy float config");
  }

  // 3) Integer output + normalize_peaks=false emits clipping notice
  {
    Config c;
    c.output_format = "flac";
    c.sample_format = "int";
    c.normalize_peaks = false;
    const auto warns = config_warnings(c);
    bool has_clip = false;
    for (const auto& w : warns)
      if (w.find("clipping notice") != std::string::npos) has_clip = true;
    CHECK(has_clip, "expected clipping notice for int output with normalize_peaks=false");
  }

  // 4) FLAC compression levels 0, 5 (default), 8 decode bit-exact and level 5/8 are smaller than level 0
  {
    const int sr = 44100;
    const std::size_t n = 4410;  // 0.1 s
    std::vector<double> sig(n);
    for (std::size_t i = 0; i < n; ++i)
      sig[i] = 0.4 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / static_cast<double>(sr));
    write_wav_f64(dir / "in" / "01.wav", sr, sig);

    PcmTrack dec0, dec5, dec8;
    std::uint64_t sz0 = 0, sz5 = 0, sz8 = 0;
    for (int lvl : {0, 5, 8}) {
      Config cfg;
      cfg.precision = "double";
      cfg.tap_length = 1024;
      cfg.flac_compression_level = lvl;
      const fs::path odir = dir / ("out_" + std::to_string(lvl));
      CHECK(process_album(cfg, dir / "in", odir, false) == 0, "FLAC level %d failed", lvl);
      const fs::path of = odir / "01.flac";
      CHECK(fs::exists(of), "missing FLAC output for level %d", lvl);
      if (lvl == 0) {
        sz0 = fs::file_size(of);
        dec0 = read_pcm(of);
      } else if (lvl == 5) {
        sz5 = fs::file_size(of);
        dec5 = read_pcm(of);
      } else {
        sz8 = fs::file_size(of);
        dec8 = read_pcm(of);
      }
    }
    CHECK(dec0.frames() == n * 4 && dec5.frames() == dec0.frames() && dec8.frames() == dec0.frames(),
          "FLAC decoded frame count mismatch");
    bool exact = true;
    for (std::size_t i = 0; i < dec0.frames(); ++i) {
      if (dec0.ch[0][i] != dec5.ch[0][i] || dec0.ch[0][i] != dec8.ch[0][i]) {
        exact = false;
        break;
      }
    }
    CHECK(exact, "FLAC compression levels 0/5/8 must decode bit-exact");
    CHECK(sz5 < sz0 && sz8 <= sz5, "expected compressed FLAC smaller than level 0 (sz0=%llu sz5=%llu sz8=%llu)",
          static_cast<unsigned long long>(sz0), static_cast<unsigned long long>(sz5),
          static_cast<unsigned long long>(sz8));
    std::printf("  FLAC 24-bit int levels 0/5/8 bit-exact OK (sizes: %llu / %llu / %llu B)\n",
                static_cast<unsigned long long>(sz0), static_cast<unsigned long long>(sz5),
                static_cast<unsigned long long>(sz8));
  }

  fs::remove_all(dir);
}

int main() {
  const std::function<void()> tests[] = {
      test_impulse,
      test_sweep,
      test_dsd,
      test_gapless,
      test_chunking,
      test_dd107_precision,
      test_fp128_fp256_and_ultra_long_plans,
      test_16x_noise_floor,
      test_tap_invariance_and_reserved_zero,
      test_memory_limit_prewarning,
      test_format_boundaries_and_w64,
      test_wavpack_roundtrip_and_dsd,
      test_headroom_rne_and_dpss,
      test_main_target_default_wv_f32_4x,
      test_phase2a_streaming_and_direct_rne,
      test_phase2b_adaptive_dual_fir,
      test_phase2c_optimal_design_and_multiband,
      test_phase2_ext_input_streaming,
      test_phase2_ext_polyphase_upols,
      test_profile_analyzer_json,
      test_integer_pcm_downsampling,
      test_flac_default_compression_and_migration,
  };
  for (const auto& t : tests) t();
  if (g_failures) {
    std::printf("\n%d check(s) FAILED\n", g_failures);
    return 1;
  }
  std::printf("\nALL 22 TEST SUITES PASSED\n");
  return 0;
}
