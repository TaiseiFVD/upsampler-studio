#pragma once
// Unified 1-pass streaming audio writer with SSD-protective I/O and atomic .part commit.
// Supports WavPack (.wv), FLAC (.flac, uncompressed level 0, 16x), and WAV / RF64 (.wav).

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "tags.h"

namespace up {

namespace fs = std::filesystem;

struct OutputSpec {
  std::string format = "flac";       // "flac" | "wv" | "wav"
  std::string sample_format = "int"; // "int" | "float"
  int bit_depth = 24;                // int: 24|32, float: wv 32, wav 32|64
  int flac_compression_level = 5;    // 0..8 (FLAC only)
  int sample_rate = 176400;
  int channels = 2;
  int threads = 0;
};

class StreamingAudioWriter {
 public:
  StreamingAudioWriter();
  ~StreamingAudioWriter();
  StreamingAudioWriter(const StreamingAudioWriter&) = delete;
  StreamingAudioWriter& operator=(const StreamingAudioWriter&) = delete;

  // Opens `<final_path>.part` in the same directory for single-pass sequential chunk writing.
  void open(const fs::path& final_path, const OutputSpec& spec, std::uint64_t total_frames,
            const Metadata& md);

  void write_chunk_int(const std::int32_t* interleaved, std::size_t frames);
  void write_chunk_f32(const float* interleaved, std::size_t frames);
  void write_chunk_f64(const double* interleaved, std::size_t frames);

  // Flushes, writes trailing metadata (APEv2 / ID3v2 on .part), closes, and atomically renames to final_path.
  void finalize();

  // Closes and immediately removes `<final_path>.part` (safe to call multiple times or on error/cancel).
  void abort() noexcept;

  const fs::path& part_path() const noexcept;
  bool is_open() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace up
