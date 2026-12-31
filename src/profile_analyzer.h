#pragma once
// Compact JSON profile analyzer for AI-assisted adaptive filter tuning.
// Summarizes audio dynamics, band-wise transient asynchrony, high-frequency profile,
// alpha_ctrl(m) event statistics, and internal 8-subband soft-AND gate diagnostics.

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

#include "adaptive_detector.h"
#include "audio_io.h"
#include "config.h"
#include "tags.h"

namespace up {

struct AudioSignalSummary {
  bool valid = false;
  std::string error;

  double rms_dbfs = -240.0;
  double peak_dbfs = -240.0;
  double crest_factor_db = 0.0;
  double dynamic_range_p95_p10_db = 0.0;
  double near_peak_window_ratio_3db = 0.0;
  double near_peak_windows_per_min = 0.0;

  double crossover_hz = 2000.0;
  bool has_band_transients = false;
  double low_high_flux_corr = 0.0;
  double low_only_ratio = 0.0;
  double high_only_ratio = 0.0;
  double simultaneous_ratio = 0.0;
  double async_ratio = 0.0;

  bool has_hf_16_20 = false;
  double band_16k_20k_rel_mid_db = 0.0;
  double band_16k_20k_p10_floor_rel_mid_db = 0.0;

  bool has_edge_20k = false;
  double band_20k_nyquist_rel_mid_db = 0.0;
  double band_20k_nyquist_p95_rel_mid_db = 0.0;
};

struct AlphaEventStats {
  std::size_t count = 0;
  double per_min = 0.0;
  double median_ms = 0.0;
  double p95_ms = 0.0;
  double max_ms = 0.0;
  bool has_gaps = false;
  double inter_event_gap_p10_ms = 0.0;
  double inter_event_gap_median_ms = 0.0;
};

struct NotableTimestamp {
  double time_sec = 0.0;
  std::string time_mmss;
  double peak_alpha = 0.0;
  double duration_ms = 0.0;
};

struct BandAlphaBrief {
  double zero_ratio = 0.0;
  double strong_ratio_ge_0p5 = 0.0;
  double mean_alpha = 0.0;
  double max_alpha = 0.0;
  double strong_events_per_min = 0.0;
};

struct AlphaSummary {
  bool valid = false;
  double hop_ms = 0.0;
  double zero_ratio = 0.0;
  double micro_ratio_0_to_0p1 = 0.0;
  double mid_ratio_0p1_to_0p5 = 0.0;
  double strong_ratio_ge_0p5 = 0.0;
  double mean_alpha = 0.0;
  double p95_alpha = 0.0;
  double max_alpha = 0.0;
  AlphaEventStats active_events_gt_0;
  AlphaEventStats strong_events_ge_0p5;
  std::vector<NotableTimestamp> notable_timestamps;

  bool multiband = false;
  double crossover_hz = 2000.0;
  BandAlphaBrief low_band;
  BandAlphaBrief high_band;

  bool has_diagnostics = false;
  AdaptiveDetectorDiagnostics diagnostics;
};

struct TrackProfileEntry {
  std::size_t index = 0;
  std::string filename;
  int sample_rate = 0;
  int channels = 0;
  std::uint64_t frames = 0;
  double duration_sec = 0.0;
  bool is_dsd = false;
  std::string skipped_reason;

  std::string artist;
  std::string album;
  std::string title;
  std::string genre;
  std::string date;

  std::optional<AudioSignalSummary> audio;
  std::optional<AlphaSummary> alpha;
};

// Stream-analyze input PCM dynamics, low/high transient asynchrony, and HF/Nyquist-edge profile.
AudioSignalSummary analyze_audio_signal_stream(AudioStreamReader& reader, double crossover_hz = 2000.0);

// Summarize an AlphaTrack (and optional internal detector diagnostics) into compact event/distribution stats.
AlphaSummary summarize_alpha_track(const AlphaTrack& alpha, const AdaptiveDetectorDiagnostics* diag = nullptr);

// Serialize album & per-track profile analysis as pretty-printed JSON.
void write_profile_analysis_json(const Config& cfg, const std::string& input_str,
                                 const std::vector<TrackProfileEntry>& tracks, std::ostream& out);

}  // namespace up
