#pragma once
#include <filesystem>
#include <iosfwd>

#include "config.h"

namespace up {

// Processes a single audio file or a directory (= one album, sorted by disc/track number).
// Writes 32-bit FLAC files into `output_dir`. Returns 0 on success.
int process_album(const Config& cfg, const std::filesystem::path& input,
                  const std::filesystem::path& output_dir, bool verbose = true,
                  bool progress_json = false);

// Inspects a single audio file or album directory and writes a JSON summary (tracks,
// metadata, artwork, upsampling plans and memory estimates) to `out`. Returns 0 on success.
int inspect_album_json(const Config& cfg, const std::filesystem::path& input, std::ostream& out);

// Runs streaming adaptive transient detection + audio signal dynamics/band analysis on a single
// file or album directory (without upsampling output) and writes a compact AI-ready JSON summary
// to `out`. Returns 0 on success.
int analyze_album_json(const Config& cfg, const std::filesystem::path& input, std::ostream& out);

// Same as analyze_album_json(), but writes `<album_name>.upsampler.json` atomically into the same
// directory as the input audio files and returns the written file path.
// When `skip_existing` is true and the target file already exists (non-empty), skips analysis and
// sets `*skipped_out = true` if provided.
std::filesystem::path analyze_album_to_file(const Config& cfg, const std::filesystem::path& input,
                                            bool skip_existing = false, bool* skipped_out = nullptr);

}  // namespace up
