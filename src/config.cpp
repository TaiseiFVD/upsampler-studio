#include "config.h"

#include <cmath>
#include <stdexcept>
#include <toml++/toml.hpp>

namespace up {

Config load_config(const std::string& path) {
  toml::table t;
  try {
    t = toml::parse_file(path);
  } catch (const toml::parse_error& e) {
    throw std::runtime_error("config parse error: " + std::string(e.description()));
  }
  Config c;
  if (t["system"]["max_memory_gb"]) {
    // system.max_memory_gb was removed in V2.3.1 (FFT planning is now deterministic & RAM-budget-independent).
    // Ignore legacy values without failing so older config.toml files continue to load cleanly.
    c.legacy_max_memory_gb_ignored = true;
  }
  c.threads = t["system"]["threads"].value_or(c.threads);

  const bool has_format = static_cast<bool>(t["output"]["format"]);
  const bool has_bit_depth = static_cast<bool>(t["output"]["bit_depth"]);
  const bool has_sample_format = static_cast<bool>(t["output"]["sample_format"]);
  c.output_format = t["output"]["format"].value_or(c.output_format);
  c.bit_depth = t["output"]["bit_depth"].value_or(c.bit_depth);
  c.sample_format = t["output"]["sample_format"].value_or(c.sample_format);
  if (!has_format && has_sample_format && c.sample_format == "float") {
    // Legacy config migration: older default was WavPack 32-bit float; keep float intent as WavPack with notice.
    c.output_format = "wv";
    if (!has_bit_depth) c.bit_depth = 32;
    c.legacy_float_format_migrated = true;
  }
  if (auto flc = t["output"]["flac_compression_level"]) {
    if (!flc.is_integer()) {
      throw std::runtime_error("output.flac_compression_level must be an integer within 0..8");
    }
    c.flac_compression_level = static_cast<int>(flc.value_or(c.flac_compression_level));
  }
  c.target_rate_44k = t["output"]["target_rate_44k"].value_or(c.target_rate_44k);
  c.target_rate_48k = t["output"]["target_rate_48k"].value_or(c.target_rate_48k);
  c.allow_downsample = t["output"]["allow_downsample"].value_or(c.allow_downsample);
  c.dither = t["output"]["dither"].value_or(c.dither);

  c.precision = t["dsp"]["precision"].value_or(c.precision);
  c.filter_profile = t["dsp"]["filter_profile"].value_or(c.filter_profile);
  c.adaptive_mode = t["dsp"]["adaptive_mode"].value_or(c.adaptive_mode);
  c.tap_length = t["dsp"]["tap_length"].value_or(c.tap_length);
  c.stopband_db = t["dsp"]["stopband_db"].value_or(c.stopband_db);

  c.adaptive.trans_rolloff = t["dsp"]["adaptive"]["trans_rolloff"].value_or(c.adaptive.trans_rolloff);
  c.adaptive.trans_passband_hz = t["dsp"]["adaptive"]["trans_passband_hz"].value_or(c.adaptive.trans_passband_hz);
  c.adaptive.stat_poly_taps = t["dsp"]["adaptive"]["stat_poly_taps"].value_or(c.adaptive.stat_poly_taps);
  c.adaptive.trans_poly_taps = t["dsp"]["adaptive"]["trans_poly_taps"].value_or(c.adaptive.trans_poly_taps);
  c.adaptive.pre_attack_ms = t["dsp"]["adaptive"]["pre_attack_ms"].value_or(c.adaptive.pre_attack_ms);
  c.adaptive.release_ms = t["dsp"]["adaptive"]["release_ms"].value_or(c.adaptive.release_ms);
  c.adaptive.smooth_hz = t["dsp"]["adaptive"]["smooth_hz"].value_or(c.adaptive.smooth_hz);
  c.adaptive.flux_threshold_override =
      t["dsp"]["adaptive"]["flux_threshold_override"].value_or(c.adaptive.flux_threshold_override);
  c.adaptive.ratio_threshold_override =
      t["dsp"]["adaptive"]["ratio_threshold_override"].value_or(c.adaptive.ratio_threshold_override);
  c.adaptive.coherence_threshold_override =
      t["dsp"]["adaptive"]["coherence_threshold_override"].value_or(c.adaptive.coherence_threshold_override);
  c.adaptive.multiband = t["dsp"]["adaptive"]["multiband"].value_or(c.adaptive.multiband);
  c.adaptive.crossover_hz = t["dsp"]["adaptive"]["crossover_hz"].value_or(c.adaptive.crossover_hz);

  c.dsd_gain_db = t["dsd"]["gain_db"].value_or(c.dsd_gain_db);
  c.dsd_lowpass_hz = t["dsd"]["lowpass_hz"].value_or(c.dsd_lowpass_hz);
  c.dsd_transition_hz = t["dsd"]["transition_hz"].value_or(c.dsd_transition_hz);

  c.gapless = t["album"]["gapless"].value_or(c.gapless);
  c.normalize_peaks = t["album"]["normalize_peaks"].value_or(c.normalize_peaks);
  c.pass1_mode = t["album"]["pass1_mode"].value_or(c.pass1_mode);
  c.target_peak_dbfs = t["album"]["target_peak_dbfs"].value_or(c.target_peak_dbfs);
  c.headroom_db = t["album"]["headroom_db"].value_or(c.headroom_db);
  c.copy_artwork_files = t["album"]["copy_artwork_files"].value_or(c.copy_artwork_files);
  validate_config(c);
  return c;
}

void validate_config(const Config& c) {
  auto in = [](int v, std::initializer_list<int> l) {
    for (int x : l) if (x == v) return true;
    return false;
  };
  if (c.threads < 0) throw std::runtime_error("threads must be >= 0");
  if (c.output_format != "flac" && c.output_format != "wav" && c.output_format != "wv")
    throw std::runtime_error("output.format must be \"flac\", \"wav\", or \"wv\"");
  if (c.sample_format != "int" && c.sample_format != "float")
    throw std::runtime_error("output.sample_format must be \"int\" or \"float\"");
  if (c.output_format == "flac") {
    if (c.sample_format != "int")
      throw std::runtime_error("FLAC format only supports integer samples (use format = \"wav\" or \"wv\" for float)");
    if (!in(c.bit_depth, {24, 32}))
      throw std::runtime_error("FLAC bit_depth must be 24 or 32");
  } else if (c.output_format == "wv") {
    if (c.sample_format == "int" && !in(c.bit_depth, {24, 32}))
      throw std::runtime_error("WavPack integer bit_depth must be 24 or 32");
    if (c.sample_format == "float" && c.bit_depth != 32)
      throw std::runtime_error("WavPack float bit_depth must be 32 (64-bit float is only supported by format = \"wav\")");
  } else {
    if (c.sample_format == "int" && !in(c.bit_depth, {24, 32}))
      throw std::runtime_error("WAV integer bit_depth must be 24 or 32");
    if (c.sample_format == "float" && !in(c.bit_depth, {32, 64}))
      throw std::runtime_error("WAV float bit_depth must be 32 or 64");
  }
  if (c.flac_compression_level < 0 || c.flac_compression_level > 8)
    throw std::runtime_error("output.flac_compression_level must be within 0..8");
  if (!in(c.target_rate_44k, {88200, 176400, 352800, 705600}))
    throw std::runtime_error("target_rate_44k must be 88200 / 176400 / 352800 / 705600");
  if (!in(c.target_rate_48k, {96000, 192000, 384000, 768000}))
    throw std::runtime_error("target_rate_48k must be 96000 / 192000 / 384000 / 768000");
  if (c.dither != "none" && c.dither != "tpdf")
    throw std::runtime_error("dither must be \"none\" or \"tpdf\"");
  if (c.precision != "double" && c.precision != "dd107" && c.precision != "fp128" && c.precision != "fp256")
    throw std::runtime_error("precision must be \"double\", \"dd107\", \"fp128\" or \"fp256\"");
  if (c.filter_profile != "linear_sharp" && c.filter_profile != "apodizing" && c.filter_profile != "adaptive")
    throw std::runtime_error("filter_profile must be \"linear_sharp\", \"apodizing\", or \"adaptive\"");
  if (c.adaptive_mode != "balanced" && c.adaptive_mode != "conservative" && c.adaptive_mode != "sensitive")
    throw std::runtime_error("dsp.adaptive_mode must be \"balanced\", \"conservative\", or \"sensitive\"");
  if (c.adaptive.trans_rolloff != "nyquist_20k" && c.adaptive.trans_rolloff != "strict")
    throw std::runtime_error("dsp.adaptive.trans_rolloff must be \"nyquist_20k\" or \"strict\"");
  if (!std::isfinite(c.adaptive.trans_passband_hz) || c.adaptive.trans_passband_hz < 0.0)
    throw std::runtime_error("dsp.adaptive.trans_passband_hz must be >= 0.0");
  if (c.adaptive.stat_poly_taps < 17)
    throw std::runtime_error("dsp.adaptive.stat_poly_taps must be >= 17");
  if (c.adaptive.trans_poly_taps < 0 || (c.adaptive.trans_poly_taps > 0 && c.adaptive.trans_poly_taps < 9))
    throw std::runtime_error("dsp.adaptive.trans_poly_taps must be 0 (auto) or >= 9");
  if (!std::isfinite(c.adaptive.pre_attack_ms) || c.adaptive.pre_attack_ms < 0.0 ||
      !std::isfinite(c.adaptive.release_ms) || c.adaptive.release_ms < 0.0 ||
      !std::isfinite(c.adaptive.smooth_hz) || c.adaptive.smooth_hz <= 0.0)
    throw std::runtime_error("invalid dsp.adaptive envelope parameters (pre_attack_ms / release_ms / smooth_hz)");
  if (!std::isfinite(c.adaptive.crossover_hz) || c.adaptive.crossover_hz < 200.0 || c.adaptive.crossover_hz > 16000.0)
    throw std::runtime_error("dsp.adaptive.crossover_hz must be in [200, 16000] Hz");
  if (c.tap_length < 0 || (c.tap_length > 0 && c.tap_length < 3))
    throw std::runtime_error(
        "tap_length must be 0 (full-track length) or an integer >= 3 (input-rate equivalent; default: 16384)");
  if (!std::isfinite(c.stopband_db) || c.stopband_db < 60 || c.stopband_db > 300)
    throw std::runtime_error("stopband_db must be within 60..300");
  if (!std::isfinite(c.dsd_gain_db))
    throw std::runtime_error("invalid dsd gain_db");
  if (!std::isfinite(c.dsd_lowpass_hz) || !std::isfinite(c.dsd_transition_hz) ||
      c.dsd_lowpass_hz <= 0 || c.dsd_transition_hz <= 0 || c.dsd_transition_hz >= c.dsd_lowpass_hz)
    throw std::runtime_error("invalid dsd lowpass_hz / transition_hz");
  if (c.pass1_mode != "exact" && c.pass1_mode != "fast_double")
    throw std::runtime_error("album.pass1_mode must be \"exact\" or \"fast_double\"");
  if (!std::isfinite(c.target_peak_dbfs) || c.target_peak_dbfs > 0)
    throw std::runtime_error("target_peak_dbfs must be <= 0");
  if (!std::isfinite(c.headroom_db) || c.headroom_db > 0.0)
    throw std::runtime_error("headroom_db must be <= 0.0");
}

std::vector<std::string> config_warnings(const Config& c, bool has_over_655k_output) {
  std::vector<std::string> w;
  if (c.output_format == "flac") {
    const bool rate_cfg_16x =
        has_over_655k_output || (c.target_rate_44k > kFlacSubsetMaxRate) || (c.target_rate_48k > kFlacSubsetMaxRate);
    if (rate_cfg_16x) {
      w.emplace_back(
          "FLAC compatibility warning: sample rates above 655,350 Hz (705.6/768 kHz, 16x) use non-Subset "
          "STREAMINFO sample rate coding (RFC 9639 / libFLAC 1.4+) and may not play on older decoders or "
          "hardware players; WavPack (format = \"wv\") is recommended for wide 16x compatibility.");
    }
    if (c.bit_depth == 32) {
      w.emplace_back(
          "FLAC compatibility warning: 32-bit integer FLAC requires libFLAC 1.4+ and may be unsupported by "
          "some hardware players; consider 24-bit FLAC or WavPack (format = \"wv\") if hardware compatibility is needed.");
    }
  }
  if (c.legacy_max_memory_gb_ignored) {
    w.emplace_back(
        "config notice: system.max_memory_gb was removed in V2.3.1 (FFT planning is now deterministic and "
        "RAM-budget-independent with OS physical RAM pre-warning); the legacy value was ignored.");
  }
  if (c.legacy_float_format_migrated) {
    w.emplace_back(
        "config migration notice: output.format was omitted while output.sample_format = \"float\" was set. "
        "Since the default output format changed to 24-bit int FLAC, output.format was treated as \"wv\" "
        "(WavPack float) for compatibility; please set output.format explicitly.");
  }
  if (c.sample_format == "int" && !c.normalize_peaks) {
    w.emplace_back(
        "clipping notice: integer PCM output with album.normalize_peaks = false may clip if inter-sample peaks "
        "exceed 0 dBFS; enable normalize_peaks, set negative headroom_db, or use 32-bit float WavPack/WAV.");
  }
  if (c.filter_profile == "adaptive") {
    if (c.stopband_db < 150.0) {
      w.emplace_back(
          "adaptive notice: dsp.stopband_db (< 150 dB) is clamped to A_eff = 150.0 dB in adaptive mode to guarantee "
          "<= -140 dB passband response difference between H_stat and H_trans.");
    }
    if (c.tap_length != kDefaultTapLength) {
      w.emplace_back(
          "adaptive notice: dsp.tap_length is superseded by dsp.adaptive.stat_poly_taps (default 1025) and "
          "trans_poly_taps when filter_profile = \"adaptive\".");
    }
  }
  if (c.tap_length > kLegacyLargeTapWarn) {
    w.emplace_back(
        "tap_length notice: V2 defines dsp.tap_length as input-rate equivalent (output taps = 2*L*floor(tap_length/2)+1). "
        "Large values (> 1,000,000, e.g. legacy V1 10000000) scale by L and greatly increase RAM/time; "
        "use 16384 for standard operation or divide legacy output-rate tap counts by L.");
  }
  return w;
}

}  // namespace up
