#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace up {

namespace fs = std::filesystem;

struct TrackInfo {
  fs::path path;
  bool is_dsd = false;
  bool is_w64 = false;
  bool is_wavpack = false;
  int rate = 0;            // sample rate (DSD: 1-bit rate, e.g. 2822400)
  int channels = 0;
  std::uint64_t frames = 0;  // PCM frames, or DSD bits per channel
};

struct PcmTrack {
  int rate = 0;
  std::vector<std::vector<double>> ch;  // planar
  std::size_t frames() const { return ch.empty() ? 0 : ch[0].size(); }
  int channels() const { return static_cast<int>(ch.size()); }
};

// Streaming PCM decoder for WAV / RF64 / W64 / FLAC / WavPack (normalised double in [-1, 1]).
// Decodes sequentially in bounded chunks without loading the entire track into RAM.
// For 2-pass processing, reopen the file rather than seeking to guarantee exact container-agnostic determinism.
class AudioStreamReader {
 public:
  AudioStreamReader();
  ~AudioStreamReader();
  AudioStreamReader(const AudioStreamReader&) = delete;
  AudioStreamReader& operator=(const AudioStreamReader&) = delete;
  AudioStreamReader(AudioStreamReader&&) noexcept;
  AudioStreamReader& operator=(AudioStreamReader&&) noexcept;

  void open(const fs::path& p);
  void close() noexcept;
  bool is_open() const noexcept;

  int rate() const noexcept;
  int channels() const noexcept;
  std::uint64_t total_frames() const noexcept;
  std::uint64_t frames_read() const noexcept;

  // Read up to `max_frames` into planar `dst[c][0..got)` (resized to `got`). Returns frames read (0 on EOF).
  std::size_t read_frames(std::vector<std::vector<double>>& dst, std::size_t max_frames);

  // Append up to `max_frames` onto planar `dst[c]`. Returns frames appended (0 on EOF).
  std::size_t append_frames(std::vector<std::vector<double>>& dst, std::size_t max_frames);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

bool is_audio_file(const fs::path& p);
bool is_dsd_file(const fs::path& p);
bool is_w64_file(const fs::path& p);
bool is_wavpack_file(const fs::path& p);
TrackInfo probe_track(const fs::path& p);   // throws on error
PcmTrack read_pcm(const fs::path& p);       // WAV / RF64 / W64 / FLAC / WavPack PCM (normalised doubles)

}  // namespace up
