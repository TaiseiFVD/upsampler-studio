#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "audio_io.h"
#include "config.h"
#include "mp_float.h"
#include "upsample.h"

namespace up {

template <class T>
struct MpTrack {
  int rate = 0;
  std::vector<std::vector<T>> ch;  // planar multi-precision
  std::size_t frames() const { return ch.empty() ? 0 : ch[0].size(); }
  int channels() const { return static_cast<int>(ch.size()); }
};

using DdTrack = MpTrack<dd>;

// DSF / DFF (DSDIFF, uncompressed) / WavPack DSD (.wv) reader.
// Bytes are returned MSB-first (first sample = bit 7).
class DsdReader {
 public:
  explicit DsdReader(const fs::path& p);
  ~DsdReader();
  DsdReader(const DsdReader&) = delete;
  DsdReader& operator=(const DsdReader&) = delete;

  int rate() const { return rate_; }
  int channels() const { return channels_; }
  std::uint64_t bits_per_channel() const { return bits_; }
  const std::vector<std::uint8_t>& id3() const { return id3_; }
  bool is_wavpack() const { return wv_ != nullptr; }

  // Reads up to max_bytes per channel; returns the number of bytes per channel (0 = EOF).
  std::size_t read(std::vector<std::vector<std::uint8_t>>& out, std::size_t max_bytes);

 private:
  void open_dsf();
  void open_dff();
  void open_wavpack(const fs::path& p);
  std::ifstream f_;
  void* wv_ = nullptr;  // WavpackContext* when reading WavPack DSD
  bool dsf_ = true;
  bool lsb_first_ = false;
  int rate_ = 0, channels_ = 0;
  std::uint64_t bits_ = 0;
  std::uint64_t bytes_per_ch_ = 0, bytes_done_ = 0;
  std::uint32_t block_size_ = 0;
  std::uint64_t data_pos_ = 0;
  std::vector<std::uint8_t> id3_;
};

struct DsdPlan {
  Precision precision = Precision::Dd107;
  std::string backend = "overlap_save";
  int in_rate = 0;
  int out_rate = 0;
  int ratio = 1;
  int channels = 0;
  std::size_t out_frames = 0;
  std::int64_t final_taps = 0;
  bool chunked = true;
  std::size_t nfft = 0;
  std::size_t chunk_out_frames = 0;
  std::size_t chunk_count = 0;
  std::size_t estimated_dsp_bytes = 0;
  std::size_t estimated_bytes = 0;
};

DsdPlan plan_dsd(const Config& cfg, int dsd_rate, std::uint64_t dsd_bits, int channels);

// Streaming decimation of a 1-bit DSD stream to `target_rate` PCM (constant output-side RAM).
// Delivers synchronized all-channel chunks in internal precision T (double / dd / fp128 / fp256).
template <class T>
std::size_t stream_dsd_t(const Config& cfg, const fs::path& path, int target_rate,
                         const ChunkSinkT<T>& sink);

// Streaming decimation of a 1-bit stream to `target_rate` PCM (multi-stage DPSS halving followed by
// a steep linear-phase low-pass), with the DSD reference gain applied.
PcmTrack decode_dsd(const Config& cfg, const fs::path& path, int target_rate);

template <class T>
MpTrack<T> decode_dsd_t(const Config& cfg, const fs::path& path, int target_rate);

inline DdTrack decode_dsd_dd(const Config& cfg, const fs::path& path, int target_rate) {
  return decode_dsd_t<dd>(cfg, path, target_rate);
}

// Streaming zero-delay decimate-by-2 FIR (helper, exposed for testing).
class Decimator2 {
 public:
  explicit Decimator2(const std::vector<double>& h);  // h.size() == 4m+1
  void push(const double* x, std::size_t n, std::vector<double>& out, int threads = 1);
  void flush(std::vector<double>& out);

 private:
  const std::vector<double>& h_;
  std::size_t q_;
  std::vector<double> hist_;
  std::uint64_t t_abs_ = 0, emitted_ = 0, cap_;
  std::vector<double> tmp_;
};

// Multi-precision (dd / fp128 / fp256) streaming zero-delay decimate-by-2 FIR.
template <class T>
class Decimator2T {
 public:
  explicit Decimator2T(const std::vector<T>& h);  // h.size() == 4m+1
  void push(const T* x, std::size_t n, std::vector<T>& out, int threads = 1);
  void flush(std::vector<T>& out);

 private:
  const std::vector<T>& h_;
  std::size_t q_;
  std::vector<T> hist_;
  std::uint64_t t_abs_ = 0, emitted_ = 0, cap_;
  std::vector<T> tmp_;
};

using Decimator2Dd = Decimator2T<dd>;

}  // namespace up
