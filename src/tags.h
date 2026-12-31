#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace up {

namespace fs = std::filesystem;

struct Picture {
  std::string mime;
  std::string description;
  int type = 3;  // FLAC/ID3 picture type, 3 = front cover, 4 = back cover
  std::vector<std::uint8_t> data;
};

struct Metadata {
  std::vector<std::pair<std::string, std::string>> fields;  // Vorbis-comment style KEY, value
  std::vector<Picture> pictures;
  int disc = 0;
  int track = 0;
};

// Reads tags + embedded artwork from WAV / FLAC / WavPack (.wv, APEv2 up to 16 MB) / DSF / DFF.
// Note: Wave64 (.w64) is unsupported by TagLib and returns empty Metadata by specification.
// Never throws (returns empty on error).
Metadata read_metadata(const fs::path& p);

// Writes an uncompressed FLAC (compression level 0, 24-bit or 32-bit integer) with tags and pictures.
// `data` is interleaved, right-aligned signed samples ([-2^(bps-1), 2^(bps-1)-1]).
// Throws std::runtime_error on failure.
void write_flac(const fs::path& path, int rate, int channels, int bits_per_sample,
                const std::int32_t* data, std::uint64_t frames, const Metadata& md);

// Writes WAV (or RF64 automatically if > 3.8 GiB) integer PCM (24-bit or 32-bit) with ID3v2 tags.
// `data` is interleaved right-aligned signed samples ([-2^(bps-1), 2^(bps-1)-1]).
void write_wav_int(const fs::path& path, int rate, int channels, int bits_per_sample,
                   const std::int32_t* data, std::uint64_t frames, const Metadata& md);

// Writes WAV (or RF64 automatically if > 3.8 GiB) 32-bit IEEE float PCM with ID3v2 tags.
void write_wav_float(const fs::path& path, int rate, int channels, const float* data,
                     std::uint64_t frames, const Metadata& md);

// Writes WAV (or RF64 automatically if > 3.8 GiB) 64-bit IEEE double PCM with ID3v2 tags.
void write_wav_double(const fs::path& path, int rate, int channels, const double* data,
                      std::uint64_t frames, const Metadata& md);

// Query / override the WAV->RF64 automatic switch threshold (default: 3800 MiB; override for fast SSD-safe tests).
std::uint64_t get_rf64_threshold_bytes() noexcept;
void set_rf64_threshold_bytes(std::uint64_t bytes) noexcept;

// Writes lossless WavPack (.wv) integer PCM (24-bit or 32-bit) with APEv2 tags & cover art (up to 16 MB).
void write_wavpack_int(const fs::path& path, int rate, int channels, int bits_per_sample,
                       const std::int32_t* data, std::uint64_t frames, const Metadata& md,
                       int threads = 0);

// Writes lossless WavPack (.wv) 32-bit IEEE float PCM with APEv2 tags & cover art (up to 16 MB).
void write_wavpack_float(const fs::path& path, int rate, int channels, const float* data,
                         std::uint64_t frames, const Metadata& md, int threads = 0);

}  // namespace up
