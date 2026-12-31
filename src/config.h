#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace up {

constexpr std::int64_t kDefaultTapLength = 16384;         // Input-rate equivalent taps (R = 8192)
constexpr std::int64_t kLegacyLargeTapWarn = 1000000LL;   // Threshold to emit V1->V2 input-rate migration hint
constexpr int kFlacSubsetMaxRate = 655350;                // RFC 9639 Subset sample rate ceiling

struct AdaptiveConfig {
  std::string trans_rolloff = "nyquist_20k";   // nyquist_20k | strict
  double trans_passband_hz = 20000.0;          // 0 = ratio-only (0.340 * fs_in)
  int stat_poly_taps = 1025;                   // input-rate taps for H_stat (auto-clamped >= 2*N_poly_trans + 1)
  int trans_poly_taps = 0;                     // 0 = auto from rolloff/passband/A_eff
  double pre_attack_ms = 2.5;
  double release_ms = 12.0;
  double smooth_hz = 100.0;
  double flux_threshold_override = -1.0;       // < 0 = use adaptive_mode preset
  double ratio_threshold_override = -1.0;      // < 0 = use adaptive_mode preset
  double coherence_threshold_override = -1.0;  // < 0 = use adaptive_mode preset
  bool multiband = false;                      // opt-in 2-band PR crossover independent alpha_low / alpha_high
  double crossover_hz = 2000.0;                // crossover frequency (Hz) when multiband = true
};

struct Config {
  // [system]
  int threads = 0;
  bool legacy_max_memory_gb_ignored = false;  // set when an older TOML still specifies system.max_memory_gb
  bool legacy_float_format_migrated = false;  // set when older TOML omits output.format with sample_format="float"
  // [output]
  std::string output_format = "flac";   // flac (default) | wv (WavPack) | wav (auto RF64 > 3.8 GiB)
  int bit_depth = 24;                   // int: 24 (default) | 32, float: wv 32, wav 32|64
  std::string sample_format = "int";    // int (default for flac) | float
  int flac_compression_level = 5;       // 0..8 (FLAC only; default 5; ignored for wv/wav)
  int target_rate_44k = 176400;         // 88200 | 176400 (4x default) | 352800 | 705600
  int target_rate_48k = 192000;         // 96000 | 192000 (4x default) | 384000 | 768000
  bool allow_downsample = false;        // opt-in integer-ratio PCM downsampling when in_rate > target_rate
  std::string dither = "none";          // none (RNE) | tpdf (integer output only)
  // [dsp]
  std::string precision = "dd107";              // double | dd107 | fp128 | fp256
  std::string filter_profile = "linear_sharp";  // linear_sharp | apodizing | adaptive
  std::string adaptive_mode = "balanced";       // balanced | conservative | sensitive
  AdaptiveConfig adaptive;
  std::int64_t tap_length = kDefaultTapLength;  // input-rate equivalent taps (0 = full-track length: R = n_in, output taps = 2*L*n_in + 1)
  double stopband_db = 150.0;
  // [dsd]
  double dsd_gain_db = 6.0;
  double dsd_lowpass_hz = 40000.0;     // stopband start
  double dsd_transition_hz = 4000.0;   // transition width
  // [album]
  bool gapless = true;
  bool normalize_peaks = true;
  std::string pass1_mode = "exact";    // exact (default) | fast_double
  double target_peak_dbfs = -0.1;
  double headroom_db = 0.0;            // fixed additional headroom attenuation (<= 0.0 dB)
  bool copy_artwork_files = true;
  // Debug / diagnostics (CLI-only)
  std::string dump_alpha_path;
};

Config load_config(const std::string& path);
void validate_config(const Config& c);  // throws std::runtime_error

// Returns non-fatal advisory warnings (e.g. >655,350 Hz / 32-bit FLAC player compatibility,
// or legacy V1 large output-rate tap_length migration guidance).
std::vector<std::string> config_warnings(const Config& c, bool has_over_655k_output = false);

}  // namespace up
