#include <CLI/CLI.hpp>
#include <clocale>
#include <exception>
#include <iostream>
#include <string>

#include "album.h"
#include "config.h"

namespace {
std::string escape_json_msg(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c >= 0x20) out.push_back(static_cast<char>(c));
  }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  std::setlocale(LC_CTYPE, ".UTF-8");
#endif
  CLI::App app{"Offline hi-res audio upsampler (linear-phase sinc/DPSS, up to 16x & 256-bit, gapless album mode)"};
  std::string input, output, config_path;
  app.add_option("input", input, "Input file or album directory")->required();
  app.add_option("output", output, "Output directory (required unless --inspect-json, --analyze-json, or --analyze-save)");
  app.add_option("-c,--config", config_path, "TOML configuration file")->check(CLI::ExistingFile);
  std::int64_t taps = -1;
  int threads = -1;
  int bit_depth = -1;
  int flac_comp_level = -1;
  int rate_44k = -1;
  int rate_48k = -1;
  double headroom_db = 0.0;
  double crossover_hz = -1.0;
  std::string dither, profile, adaptive_mode, precision, out_format, sample_format, pass1_mode, dump_alpha;
  bool no_gapless = false, no_norm = false, quiet = false, multiband_flag = false, allow_downsample = false;
  bool inspect_json = false, analyze_json = false, analyze_save = false, skip_existing = false, progress_json = false;
  app.add_option("--threads", threads, "Override system.threads");
  auto* opt_taps = app.add_option(
      "--tap-length", taps,
      "Override dsp.tap_length (0 = full-track length R=n_in, or input-rate equivalent >= 3, default 16384)");
  app.add_option("--format", out_format,
                 "Override output.format (flac [default, libFLAC>=1.4]|wv [WavPack]|wav [auto RF64 >3.8GiB])");
  app.add_option("--bit-depth", bit_depth, "Override output.bit_depth (int: 24 [default]|32, float: wv 32, wav 32|64)");
  app.add_option("--sample-format", sample_format, "Override output.sample_format (int [default]|float)");
  auto* opt_flac_comp = app.add_option(
      "--flac-compression-level", flac_comp_level,
      "Override output.flac_compression_level (0..8, default 5; lossless FLAC only, ignored for wv/wav)");
  app.add_option(
      "--target-rate-44k", rate_44k,
      "Override output.target_rate_44k (88200|176400 [default]|352800|705600; 16x Phase 1 guide on 24GB RAM: ~25m dd107 / ~12m fp256)");
  app.add_option(
      "--target-rate-48k", rate_48k,
      "Override output.target_rate_48k (96000|192000 [default]|384000|768000; 16x Phase 1 guide on 24GB RAM: ~25m dd107 / ~12m fp256)");
  app.add_flag("--allow-downsample", allow_downsample,
               "Enable output.allow_downsample (integer-ratio PCM downsampling when input rate > target rate)");
  app.add_option("--dither", dither,
                 "Override output.dither (none [IEEE754 RNE]|tpdf [+-1 LSB flat TPDF, int only; float always RNE])");
  app.add_option("--profile", profile, "Override dsp.filter_profile (linear_sharp|apodizing|adaptive)");
  app.add_option("--adaptive-mode", adaptive_mode,
                 "Override dsp.adaptive_mode (balanced [default]|conservative|sensitive)");
  app.add_flag("--multiband", multiband_flag, "Enable dsp.adaptive.multiband (2-band crossover alpha)");
  auto* opt_crossover = app.add_option("--crossover-hz", crossover_hz,
                                       "Override dsp.adaptive.crossover_hz (Hz, default 2000.0)");
  app.add_option("--dump-alpha", dump_alpha,
                 "Write adaptive blend alpha(m) CSV/data for each track to this directory or file");
  app.add_option("--precision", precision, "Override dsp.precision (double|dd107|fp128|fp256)");
  auto* opt_headroom = app.add_option(
      "--headroom-db", headroom_db,
      "Override album.headroom_db (fixed additional attenuation <= 0.0 dB, e.g. -3.0)");
  app.add_option("--pass1-mode", pass1_mode,
                 "Override album.pass1_mode (exact [default]|fast_double)");
  app.add_flag("--no-gapless", no_gapless, "Disable gapless boundary convolution");
  app.add_flag("--no-normalize", no_norm, "Disable album peak normalisation");
  app.add_flag("-q,--quiet", quiet, "Less output");
  app.add_flag("--inspect-json", inspect_json, "Inspect input tracks/plans and print JSON to stdout");
  app.add_flag("--analyze-json", analyze_json,
               "Analyze adaptive transient/audio profile (for AI tuning) and print summary JSON to stdout");
  app.add_flag("--analyze-save", analyze_save,
               "Analyze adaptive transient/audio profile and save <album_name>.upsampler.json into the input directory");
  app.add_flag("--skip-existing", skip_existing,
               "With --analyze-save, skip analysis when <album_name>.upsampler.json already exists");
  app.add_flag("--progress-json", progress_json, "Emit structured JSON progress lines on stderr");
  CLI11_PARSE(app, argc, argv);

  try {
    up::Config cfg;
    if (!config_path.empty()) cfg = up::load_config(config_path);
    if (threads >= 0) cfg.threads = threads;
    if (opt_taps->count() > 0) cfg.tap_length = taps;
    if (!out_format.empty()) cfg.output_format = out_format;
    if (bit_depth > 0) cfg.bit_depth = bit_depth;
    if (!sample_format.empty()) cfg.sample_format = sample_format;
    if (opt_flac_comp->count() > 0) cfg.flac_compression_level = flac_comp_level;
    if (rate_44k > 0) cfg.target_rate_44k = rate_44k;
    if (rate_48k > 0) cfg.target_rate_48k = rate_48k;
    if (allow_downsample) cfg.allow_downsample = true;
    if (!dither.empty()) cfg.dither = dither;
    if (!profile.empty()) cfg.filter_profile = profile;
    if (!adaptive_mode.empty()) cfg.adaptive_mode = adaptive_mode;
    if (multiband_flag) cfg.adaptive.multiband = true;
    if (opt_crossover->count() > 0) cfg.adaptive.crossover_hz = crossover_hz;
    if (!dump_alpha.empty()) cfg.dump_alpha_path = dump_alpha;
    if (!precision.empty()) cfg.precision = precision;
    if (opt_headroom->count() > 0) cfg.headroom_db = headroom_db;
    if (!pass1_mode.empty()) cfg.pass1_mode = pass1_mode;
    if (no_gapless) cfg.gapless = false;
    if (no_norm) cfg.normalize_peaks = false;
    up::validate_config(cfg);
    if (inspect_json) return up::inspect_album_json(cfg, input, std::cout);
    if (analyze_json) return up::analyze_album_json(cfg, input, std::cout);
    if (analyze_save) {
      bool skipped = false;
      const auto written = up::analyze_album_to_file(cfg, input, skip_existing, &skipped);
      if (progress_json) {
        std::cerr << "{\"event\":\"analyze_saved\",\"path\":\"" << escape_json_msg(written.string())
                  << "\",\"skipped\":" << (skipped ? "true" : "false") << "}\n"
                  << std::flush;
      } else if (!quiet) {
        if (skipped) std::cout << "skipped: " << written.string() << "\n";
        else std::cout << written.string() << "\n";
      }
      return 0;
    }
    if (output.empty()) {
      throw std::runtime_error("output directory is required");
    }
    return up::process_album(cfg, input, output, !quiet, progress_json);
  } catch (const std::exception& e) {
    if (progress_json) {
      std::cerr << "{\"event\":\"error\",\"message\":\"" << escape_json_msg(e.what()) << "\"}\n" << std::flush;
    } else {
      std::cerr << "error: " << e.what() << "\n";
    }
    return 1;
  }
}
