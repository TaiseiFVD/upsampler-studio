#pragma once
// 4-stage non-causal FP64 transient detector for adaptive dual-FIR upsampling (V2.3.1 §6.1).
//
// Features:
//  - 8 non-empty log-spaced subbands (44.1k / 48k families)
//  - Multiplicative soft-AND gate (subband flux x broadband jump x cross-band coherence)
//  - Non-causal pre-attack dilation + release envelope + zero-phase LPF smoothing
//  - Strict zero deadband (enables sparse-skip optimization on stationary chunks)
//  - Gapless 500 ms halo & global hop-phase synchronization across album tracks

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <utility>
#include <vector>

#include "config.h"

namespace up {

namespace fs = std::filesystem;

class AudioStreamReader;

struct SubbandRange {
  std::size_t b_lo = 0;  // inclusive FFT bin index
  std::size_t b_hi = 0;  // inclusive FFT bin index
};

struct SubbandActivity {
  double lo_hz = 0.0;
  double hi_hz = 0.0;
  double active_ratio = 0.0;  // fraction of track hops where subband flux & instant jump both fired
};

struct AdaptiveDetectorDiagnostics {
  std::size_t track_hops = 0;
  double flux_gate_pass_ratio = 0.0;
  double jump_gate_pass_ratio = 0.0;
  double coherence_gate_pass_ratio = 0.0;
  double all_gates_pass_ratio = 0.0;
  double flux_blocked_by_jump_ratio = 0.0;
  double flux_blocked_by_coherence_ratio = 0.0;
  std::array<SubbandActivity, 8> subbands{};
};

struct AlphaTrack {
  int in_rate = 0;
  std::size_t n_in = 0;
  std::size_t hop_size = 64;
  std::size_t phase_offset = 0;     // input sample offset of alpha[0] relative to track start (<= 0 stored as lead)
  std::int64_t first_sample = 0;    // input sample index corresponding to values[0] (may be <= 0 for phase sync)
  std::vector<double> values;       // alpha_ctrl(m) in [0.0, 1.0] (full-band)
  double max_alpha = 0.0;
  double mean_alpha = 0.0;
  double active_ratio = 0.0;        // fraction of hops with alpha > 0.0

  // Optional 2-band PR crossover independent alpha envelopes (populated when cfg.adaptive.multiband == true)
  bool multiband = false;
  double crossover_hz = 2000.0;
  std::vector<double> values_low;   // alpha_low(m) in [0.0, 1.0]
  std::vector<double> values_high;  // alpha_high(m) in [0.0, 1.0]
  double max_alpha_low = 0.0;
  double max_alpha_high = 0.0;

  // Linearly interpolate alpha at output sample `out_idx` (input fractional sample = out_idx / L).
  double at_output_sample(std::size_t out_idx, int L) const noexcept;
  double at_output_sample_low(std::size_t out_idx, int L) const noexcept;
  double at_output_sample_high(std::size_t out_idx, int L) const noexcept;

  // Maximum alpha_ctrl over the hop range referenced by output samples [q0_out, q0_out + cnt).
  // When strictly 0.0, H_trans convolution and alpha interpolation can be completely skipped!
  double max_for_output_range(std::size_t q0_out, std::size_t cnt, int L) const noexcept;
  double max_low_for_output_range(std::size_t q0_out, std::size_t cnt, int L) const noexcept;
  double max_high_for_output_range(std::size_t q0_out, std::size_t cnt, int L) const noexcept;
};

// Required input-rate halo for adaptive detector (at least 500 ms).
std::size_t adaptive_detector_halo_samples(int in_rate) noexcept;

// Build 8 non-empty log-spaced subbands for a given sample rate & FFT window size.
std::array<SubbandRange, 8> build_adaptive_subbands(int in_rate, std::size_t n_win);

// Run 4-stage non-causal FP64 transient detection on a track (with optional gapless halos).
// `global_start_frame` anchors the hop grid across consecutive album tracks for zero boundary discontinuity.
AlphaTrack detect_transients_adaptive(const Config& cfg, int in_rate,
                                      const std::vector<std::vector<double>>& channels,
                                      const std::vector<std::vector<double>>* left_halo = nullptr,
                                      const std::vector<std::vector<double>>* right_halo = nullptr,
                                      std::uint64_t global_start_frame = 0,
                                      AdaptiveDetectorDiagnostics* diag_out = nullptr);

// Streaming FP64 transient detection directly from an AudioStreamReader (constant input-side RAM).
// Bit-identical to detect_transients_adaptive(); optionally returns trailing `tail_keep` track samples
// in `tail_out` for zero-redecode gapless left-halo handoff to the next track.
AlphaTrack detect_transients_adaptive_stream(const Config& cfg, AudioStreamReader& reader,
                                             std::uint64_t n_in_expected,
                                             const std::vector<std::vector<double>>* left_halo = nullptr,
                                             const std::vector<std::vector<double>>* right_halo = nullptr,
                                             std::uint64_t global_start_frame = 0,
                                             std::vector<std::vector<double>>* tail_out = nullptr,
                                             std::size_t tail_keep = 0,
                                             AdaptiveDetectorDiagnostics* diag_out = nullptr);

// Dump alpha_ctrl(m) to CSV (time_sec,input_sample,alpha) for --dump-alpha diagnostics.
void write_alpha_csv(const fs::path& path, const AlphaTrack& alpha);

}  // namespace up
