#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "adaptive_detector.h"
#include "adaptive_filter.h"
#include "audio_io.h"
#include "config.h"
#include "convolution_backend.h"
#include "kernel.h"
#include "mp_float.h"

namespace up {

enum class Precision {
  Double,  // 64-bit IEEE binary64 (53-bit significand, RealFftT<double>)
  Dd107,   // 107-bit Double-Double (2 x double, 106-bit significand)
  Fp128,   // 128-bit+ Triple-Double (3 x double, 159-bit significand)
  Fp256,   // 256-bit+ Penta-Double  (5 x double, 265-bit significand)
};

Precision parse_precision(const std::string& s);
std::size_t bytes_per_fft_point(Precision p);
std::size_t scalar_bytes(Precision p);
std::size_t output_storage_bytes_for(const Config& cfg);

struct FftChoice {
  bool chunked = false;
  std::size_t nfft = 0;
};

// Deterministic RAM-budget-independent FFT planning (V2.3.1 §2.1):
//   N_target = max(2^20, next_smooth(8 * half))
//   If next_smooth(S) <= N_target -> whole-signal FFT (nfft = next_smooth(S))
//   Else                          -> Overlap-Save (nfft = N_target)
// `fft_size_override` (> 0) is an internal/test hook to force a specific FFT size ceiling.
FftChoice choose_fft(std::size_t S, std::size_t half, Precision prec = Precision::Double,
                     std::size_t L = 1, std::size_t fft_size_override = 0);

// Output sample rate for an input rate (44.1k / 48k family-aware). Throws for unsupported families.
int target_rate_for(const Config& cfg, int rate);

struct UpsamplePlan {
  bool skip = true;  // input == target (or input > target when allow_downsample == false): no filtering
  bool is_downsample = false;  // true when allow_downsample && in_rate > out_rate (integer D = in_rate / out_rate)
  Precision precision = Precision::Dd107;
  std::string backend = "overlap_save";
  int L = 1;
  int D = 1;              // integer downsampling factor (1 for upsampling / skip; >= 2 for downsampling)
  std::int64_t H = 0;     // input-rate half-length halo (upsample: R = floor(tap_length/2); downsample: M = D*R)
  std::int64_t taps = 1;  // filter total taps = 2*M + 1 (upsample: output-rate; downsample: input-rate)
  std::size_t n_in = 0;
  int channels = 0;
  int in_rate = 0;
  int out_rate = 0;
  bool chunked = true;
  std::size_t nfft = 0;
  std::size_t upols_partitions = 0;      // P > 0 when backend == "polyphase_upols"
  std::size_t upols_block_in = 0;        // B_in = ceil((2*R + 1) / P) when backend == "polyphase_upols"
  std::size_t chunk_out_frames = 0;      // output frames per chunk
  std::size_t chunk_count = 0;
  std::size_t estimated_dsp_bytes = 0;   // track-length-independent output/DSP working RAM
  std::size_t estimated_bytes = 0;       // total peak RAM (input PCM + extended copy + DSP working RAM)
  KernelSpec kernel;
  bool is_adaptive = false;
  AdaptiveFilterSpec adaptive_spec;

  std::size_t out_frames() const noexcept {
    if (skip) return n_in;
    if (is_downsample) {
      const std::size_t d = static_cast<std::size_t>(D > 0 ? D : 1);
      return (n_in == 0) ? 0 : ((n_in + d - 1) / d);
    }
    return n_in * static_cast<std::size_t>(L > 0 ? L : 1);
  }
};

// Plans single-stage integer-ratio upsampling using OverlapSaveBackend or PolyphaseUpolsBackend
// (automatically selected for ultra-long taps where 8*M > 16M points).
// `fft_size_override` (> 0) is a test hook (e.g. whole-FFT reference or custom Overlap-Save block size).
// `force_upols` is a test hook to force PolyphaseUpolsBackend on shorter taps for exactness tests.
UpsamplePlan plan_upsample(const Config& cfg, int rate, std::size_t n_in, int channels,
                           std::size_t fft_size_override = 0, bool force_upols = false);

// Creates the planned convolution backend (OverlapSaveBackend<T> or PolyphaseUpolsBackend<T>).
template <class T>
std::unique_ptr<ConvolutionBackend<T>> create_convolution_backend(const UpsamplePlan& plan, int threads);

// Neighbouring samples for gapless processing (per channel; may be shorter than H or empty).
struct Halo {
  std::vector<std::vector<double>> left, right;
};

using ChannelSink = std::function<void(int channel, const double* data, std::size_t n)>;
template <class T>
using ChannelSinkT = std::function<void(int channel, const T* data, std::size_t n)>;
using ChannelSinkDd = ChannelSinkT<dd>;
using ChannelProgressCb =
    std::function<void(int channel, int total_channels, std::size_t done_blocks, std::size_t total_blocks)>;

// Synchronous multi-channel chunk callback for streaming pipeline (constant output-side RAM).
template <class T>
using ChunkSinkT = std::function<void(const std::vector<std::vector<T>>& chunk_planar, std::size_t valid_frames,
                                      std::size_t done_chunks, std::size_t total_chunks)>;

// Always-streaming Overlap-Save upsampling delivering synchronized all-channel chunks.
// If `reuse_backend` is non-null, reuses its precomputed kernel and FFT plan (Pass 1 -> Pass 2 exact sharing).
// When `plan.is_adaptive` is true and `alpha` is non-null, blends H_stat and H_trans with sparse-skip.
template <class T>
std::size_t stream_upsample_t(const Config& cfg, const UpsamplePlan& plan,
                              const std::vector<std::vector<double>>& channels, const Halo* halo,
                              const ChunkSinkT<T>& sink, ConvolutionBackend<T>* reuse_backend = nullptr,
                              const AlphaTrack* alpha = nullptr,
                              const PolyphaseTransFilter<T>* reuse_trans = nullptr,
                              std::size_t* sparse_skipped_chunks = nullptr);

// Streaming-input Overlap-Save upsampling reading PCM sequentially from `reader` via a bounded sliding window
// (both input and output working RAM are strictly independent of track duration).
// Bit-identical to stream_upsample_t<T>(); optionally returns trailing `tail_keep` input samples in `tail_out`
// for zero-redecode gapless left-halo handoff to the next track.
template <class T>
std::size_t stream_upsample_reader_t(const Config& cfg, const UpsamplePlan& plan,
                                     AudioStreamReader& reader, const Halo* halo,
                                     const ChunkSinkT<T>& sink, ConvolutionBackend<T>* reuse_backend = nullptr,
                                     const AlphaTrack* alpha = nullptr,
                                     const PolyphaseTransFilter<T>* reuse_trans = nullptr,
                                     std::vector<std::vector<double>>* tail_out = nullptr,
                                     std::size_t tail_keep = 0,
                                     std::size_t* sparse_skipped_chunks = nullptr);

// Returns number of FFT blocks used (0 when skipped).
std::size_t run_upsample(const Config& cfg, const UpsamplePlan& plan,
                         const std::vector<std::vector<double>>& channels, const Halo* halo,
                         const ChannelSink& sink, const ChannelProgressCb& progress = nullptr);

// Multi-precision path (dd / fp128 / fp256) delivering full-precision T samples to `sink`.
template <class T>
std::size_t run_upsample_t(const Config& cfg, const UpsamplePlan& plan,
                           const std::vector<std::vector<double>>& channels, const Halo* halo,
                           const ChannelSinkT<T>& sink, const ChannelProgressCb& progress = nullptr);

inline std::size_t run_upsample_dd(const Config& cfg, const UpsamplePlan& plan,
                                   const std::vector<std::vector<double>>& channels, const Halo* halo,
                                   const ChannelSinkDd& sink, const ChannelProgressCb& progress = nullptr) {
  return run_upsample_t<dd>(cfg, plan, channels, halo, sink, progress);
}

}  // namespace up
