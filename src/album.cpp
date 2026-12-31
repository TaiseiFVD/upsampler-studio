#include "album.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "adaptive_detector.h"
#include "adaptive_filter.h"
#include "audio_io.h"
#include "convolution_backend.h"
#include "dsd.h"
#include "mp_float.h"
#include "profile_analyzer.h"
#include "quantizer.h"
#include "streaming_writer.h"
#include "tags.h"
#include "upsample.h"
#include "util.h"

namespace up {

namespace fs = std::filesystem;

namespace {

// Bounded asynchronous writer pipeline for Pass 2: overlaps single-threaded audio encoding & disk I/O
// (e.g. libFLAC compression) with multithreaded DSP convolution of the next chunk, preserving exact
// chunk ordering and bit-identical output.
class AsyncChunkWriter {
 public:
  explicit AsyncChunkWriter(StreamingAudioWriter& writer, std::size_t max_queued = 2)
      : writer_(writer), max_queued_(std::max<std::size_t>(1, max_queued)) {
    worker_ = std::thread([this] { run(); });
  }

  ~AsyncChunkWriter() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      abort_ = true;
      closing_ = true;
    }
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  AsyncChunkWriter(const AsyncChunkWriter&) = delete;
  AsyncChunkWriter& operator=(const AsyncChunkWriter&) = delete;

  std::vector<std::int32_t> acquire_int(std::size_t n) {
    std::vector<std::int32_t> buf;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!free_int_.empty()) {
        buf = std::move(free_int_.back());
        free_int_.pop_back();
      }
    }
    buf.resize(n);
    return buf;
  }

  std::vector<float> acquire_f32(std::size_t n) {
    std::vector<float> buf;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!free_f32_.empty()) {
        buf = std::move(free_f32_.back());
        free_f32_.pop_back();
      }
    }
    buf.resize(n);
    return buf;
  }

  std::vector<double> acquire_f64(std::size_t n) {
    std::vector<double> buf;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!free_f64_.empty()) {
        buf = std::move(free_f64_.back());
        free_f64_.pop_back();
      }
    }
    buf.resize(n);
    return buf;
  }

  void submit_int(std::vector<std::int32_t>&& buf, std::size_t frames) {
    Item it;
    it.kind = Kind::Int;
    it.frames = frames;
    it.i32 = std::move(buf);
    enqueue(std::move(it));
  }

  void submit_f32(std::vector<float>&& buf, std::size_t frames) {
    Item it;
    it.kind = Kind::F32;
    it.frames = frames;
    it.f32 = std::move(buf);
    enqueue(std::move(it));
  }

  void submit_f64(std::vector<double>&& buf, std::size_t frames) {
    Item it;
    it.kind = Kind::F64;
    it.frames = frames;
    it.f64 = std::move(buf);
    enqueue(std::move(it));
  }

  void finish() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      closing_ = true;
    }
    cv_not_empty_.notify_all();
    if (worker_.joinable()) worker_.join();
    if (err_) {
      std::exception_ptr e = err_;
      err_ = nullptr;
      std::rethrow_exception(e);
    }
  }

 private:
  enum class Kind { Int, F32, F64 };
  struct Item {
    Kind kind = Kind::Int;
    std::size_t frames = 0;
    std::vector<std::int32_t> i32;
    std::vector<float> f32;
    std::vector<double> f64;
  };

  void enqueue(Item&& it) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_not_full_.wait(lk, [&] { return queue_.size() < max_queued_ || err_ != nullptr || abort_; });
    if (err_) {
      std::exception_ptr e = err_;
      err_ = nullptr;
      lk.unlock();
      std::rethrow_exception(e);
    }
    queue_.push_back(std::move(it));
    lk.unlock();
    cv_not_empty_.notify_one();
  }

  void run() {
    for (;;) {
      Item it;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_not_empty_.wait(lk, [&] { return !queue_.empty() || closing_ || abort_; });
        if (abort_ || (queue_.empty() && closing_)) break;
        it = std::move(queue_.front());
        queue_.pop_front();
      }
      cv_not_full_.notify_one();

      try {
        if (it.kind == Kind::Int) {
          writer_.write_chunk_int(it.i32.data(), it.frames);
        } else if (it.kind == Kind::F32) {
          writer_.write_chunk_f32(it.f32.data(), it.frames);
        } else {
          writer_.write_chunk_f64(it.f64.data(), it.frames);
        }
      } catch (...) {
        {
          std::lock_guard<std::mutex> lk(mu_);
          err_ = std::current_exception();
          abort_ = true;
        }
        cv_not_full_.notify_all();
        break;
      }

      std::lock_guard<std::mutex> lk(mu_);
      if (it.kind == Kind::Int && free_int_.size() < max_queued_ + 1) {
        free_int_.push_back(std::move(it.i32));
      } else if (it.kind == Kind::F32 && free_f32_.size() < max_queued_ + 1) {
        free_f32_.push_back(std::move(it.f32));
      } else if (it.kind == Kind::F64 && free_f64_.size() < max_queued_ + 1) {
        free_f64_.push_back(std::move(it.f64));
      }
    }
  }

  StreamingAudioWriter& writer_;
  std::size_t max_queued_ = 2;
  std::mutex mu_;
  std::condition_variable cv_not_empty_;
  std::condition_variable cv_not_full_;
  std::deque<Item> queue_;
  std::vector<std::vector<std::int32_t>> free_int_;
  std::vector<std::vector<float>> free_f32_;
  std::vector<std::vector<double>> free_f64_;
  bool closing_ = false;
  bool abort_ = false;
  std::exception_ptr err_;
  std::thread worker_;
};

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

std::string json_str(const std::string& s) { return "\"" + json_escape(s) + "\""; }

std::string json_num(double v) {
  if (!std::isfinite(v)) return "0";
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(6) << v;
  return oss.str();
}

std::string format_gib(std::size_t bytes) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
  return oss.str();
}

std::string base64_encode(const std::vector<std::uint8_t>& data) {
  static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((data.size() + 2) / 3) * 4);
  std::size_t i = 0;
  while (i + 3 <= data.size()) {
    const std::uint32_t v = (static_cast<std::uint32_t>(data[i]) << 16) |
                            (static_cast<std::uint32_t>(data[i + 1]) << 8) |
                            static_cast<std::uint32_t>(data[i + 2]);
    out.push_back(kTbl[(v >> 18) & 63]);
    out.push_back(kTbl[(v >> 12) & 63]);
    out.push_back(kTbl[(v >> 6) & 63]);
    out.push_back(kTbl[v & 63]);
    i += 3;
  }
  const std::size_t rem = data.size() - i;
  if (rem == 1) {
    const std::uint32_t v = static_cast<std::uint32_t>(data[i]) << 16;
    out.push_back(kTbl[(v >> 18) & 63]);
    out.push_back(kTbl[(v >> 12) & 63]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2) {
    const std::uint32_t v =
        (static_cast<std::uint32_t>(data[i]) << 16) | (static_cast<std::uint32_t>(data[i + 1]) << 8);
    out.push_back(kTbl[(v >> 18) & 63]);
    out.push_back(kTbl[(v >> 12) & 63]);
    out.push_back(kTbl[(v >> 6) & 63]);
    out.push_back('=');
  }
  return out;
}

std::string find_tag(const Metadata& md, const std::string& key) {
  for (const auto& [k, v] : md.fields) {
    if (k == key && !v.empty()) return v;
  }
  return {};
}

std::string sanitize_filename(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (unsigned char c : raw) {
    if (c < 0x20 || c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
        c == '"' || c == '<' || c == '>' || c == '|') {
      out.push_back('_');
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  // Trim leading/trailing spaces and trailing dots
  while (!out.empty() && (out.front() == ' ' || out.front() == '\t')) out.erase(out.begin());
  while (!out.empty() && (out.back() == ' ' || out.back() == '\t' || out.back() == '.')) out.pop_back();
  if (out.empty()) out = "album";
  if (out.size() > 180) out.resize(180);
  return out;
}

std::string output_ext_for(const Config& cfg) {
  if (cfg.output_format == "wav") return ".wav";
  if (cfg.output_format == "wv") return ".wv";
  return ".flac";
}

struct Track {
  fs::path path;
  TrackInfo info;
  Metadata meta;
};

bool natural_less(const std::string& a, const std::string& b) {
  std::size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (std::isdigit(static_cast<unsigned char>(a[i])) && std::isdigit(static_cast<unsigned char>(b[j]))) {
      std::size_t i2 = i, j2 = j;
      while (i2 < a.size() && std::isdigit(static_cast<unsigned char>(a[i2]))) ++i2;
      while (j2 < b.size() && std::isdigit(static_cast<unsigned char>(b[j2]))) ++j2;
      std::string da = a.substr(i, i2 - i), db = b.substr(j, j2 - j);
      da.erase(0, std::min(da.find_first_not_of('0'), da.size()));
      db.erase(0, std::min(db.find_first_not_of('0'), db.size()));
      if (da.size() != db.size()) return da.size() < db.size();
      if (da != db) return da < db;
      i = i2;
      j = j2;
    } else {
      const int ca = std::tolower(static_cast<unsigned char>(a[i]));
      const int cb = std::tolower(static_cast<unsigned char>(b[j]));
      if (ca != cb) return ca < cb;
      ++i;
      ++j;
    }
  }
  return (a.size() - i) < (b.size() - j);
}

bool is_artwork_file(const fs::path& p) {
  std::string stem = p.stem().string(), ext = p.extension().string();
  std::transform(stem.begin(), stem.end(), stem.begin(), [](unsigned char c) { return std::tolower(c); });
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
  if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".webp" && ext != ".bmp") return false;
  static const char* names[] = {"cover", "folder", "front", "albumart", "album", "artwork", "back"};
  for (const char* n : names)
    if (stem == n) return true;
  return false;
}

class AlbumProcessor {
 public:
  AlbumProcessor(const Config& cfg, bool verbose, bool progress_json)
      : cfg_(cfg), verbose_(verbose), progress_json_(progress_json) {}

  int inspect_json(const fs::path& input, std::ostream& out) {
    collect(input);
    const bool is_dir = fs::is_directory(input);
    std::vector<fs::path> ext_arts;
    if (is_dir) {
      for (const auto& e : fs::directory_iterator(input))
        if (e.is_regular_file() && is_artwork_file(e.path())) ext_arts.push_back(e.path());
      std::sort(ext_arts.begin(), ext_arts.end(),
                [](const fs::path& a, const fs::path& b) { return natural_less(a.filename().string(), b.filename().string()); });
    }

    std::string album_name, artist_name, date_str, genre_str;
    const Picture* best_pic = nullptr;
    for (const auto& t : tracks_) {
      if (album_name.empty()) album_name = find_tag(t.meta, "ALBUM");
      if (artist_name.empty()) artist_name = find_tag(t.meta, "ALBUMARTIST");
      if (artist_name.empty()) artist_name = find_tag(t.meta, "ARTIST");
      if (date_str.empty()) date_str = find_tag(t.meta, "DATE");
      if (genre_str.empty()) genre_str = find_tag(t.meta, "GENRE");
      if (!best_pic && !t.meta.pictures.empty()) {
        for (const auto& p : t.meta.pictures) {
          if (p.type == 3 && !p.data.empty()) {
            best_pic = &p;
            break;
          }
        }
        if (!best_pic && !t.meta.pictures[0].data.empty()) best_pic = &t.meta.pictures[0];
      }
    }
    if (album_name.empty()) album_name = is_dir ? input.filename().string() : input.stem().string();

    const SystemRamInfo ram = query_system_ram();
    const std::size_t ref_ram_bytes = (ram.available_bytes > 0) ? ram.available_bytes : ram.total_bytes;
    const std::size_t warn_ram_bytes =
        static_cast<std::size_t>(static_cast<double>(ref_ram_bytes) * 0.85);
    double total_dur = 0.0;
    std::size_t max_est_bytes = 0;
    std::size_t max_dsp_bytes = 0;
    std::int64_t max_taps = 0;
    std::size_t max_nfft = 0;
    bool any_ram_warn = false;
    bool any_over_655k_out = false;
    bool any_w64 = false;
    bool any_dsd_adaptive_bypass = false;
    std::string adaptive_album_note;

    std::ostringstream tracks_json;
    tracks_json << "[";
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      if (i > 0) tracks_json << ",";
      const Track& t = tracks_[i];
      const double dur = t.info.rate > 0 ? static_cast<double>(t.info.frames) / static_cast<double>(t.info.rate) : 0.0;
      total_dur += dur;
      if (t.info.is_w64) any_w64 = true;

      std::string mode = "skip";
      std::string backend_name = "overlap_save";
      std::string err;
      int out_rate = t.info.rate;
      int ratio = 1;
      bool is_downsample = false;
      int downsample_ratio = 1;
      std::int64_t taps = 1;
      std::size_t nfft = 0;
      std::size_t upols_partitions = 0;
      std::size_t chunk_out_frames = 0;
      std::size_t chunk_cnt = 0;
      bool chunked = true;
      std::size_t est_bytes = 0;
      std::size_t est_dsp_bytes = 0;
      bool ram_warn = false;
      bool adaptive_bypassed = false;
      int adaptive_stat_taps = 0;
      int adaptive_trans_taps = 0;
      double adaptive_a_eff_db = 0.0;
      std::string adaptive_rolloff;
      std::string adaptive_override_note;
      std::vector<std::string> tr_warnings;

      try {
        if (t.info.is_dsd) {
          DsdPlan dp = plan_dsd(cfg_, t.info.rate, t.info.frames, t.info.channels);
          backend_name = dp.backend;
          out_rate = dp.out_rate;
          ratio = dp.ratio;
          taps = dp.final_taps;
          nfft = dp.nfft;
          chunk_out_frames = dp.chunk_out_frames;
          chunk_cnt = dp.chunk_count;
          chunked = dp.chunked;
          est_dsp_bytes = dp.estimated_dsp_bytes;
          est_bytes = dp.estimated_bytes;
          mode = "dsd";
          if (cfg_.filter_profile == "adaptive") {
            adaptive_bypassed = true;
            any_dsd_adaptive_bypass = true;
            tr_warnings.emplace_back(
                "DSD input automatically bypasses filter_profile = \"adaptive\" and uses standard multi-stage DSD decimation.");
          }
        } else {
          UpsamplePlan plan = plan_upsample(cfg_, t.info.rate, static_cast<std::size_t>(t.info.frames),
                                            t.info.channels);
          backend_name = plan.backend;
          out_rate = plan.out_rate;
          ratio = plan.L;
          is_downsample = plan.is_downsample;
          downsample_ratio = plan.D;
          taps = plan.taps;
          nfft = plan.nfft;
          upols_partitions = plan.upols_partitions;
          chunk_out_frames = plan.chunk_out_frames;
          chunk_cnt = plan.chunk_count;
          chunked = plan.chunked;
          est_dsp_bytes = plan.estimated_dsp_bytes;
          est_bytes = plan.estimated_bytes;
          mode = plan.skip ? "skip" : (plan.is_downsample ? "downsample" : "chunked");
          if (plan.is_downsample && cfg_.filter_profile == "adaptive") {
            adaptive_bypassed = true;
            tr_warnings.emplace_back(
                "Downsampling track automatically bypasses filter_profile = \"adaptive\" and uses zero-phase anti-aliasing LPF.");
          }
          if (plan.is_adaptive && !plan.skip) {
            adaptive_stat_taps = plan.adaptive_spec.stat_poly_taps;
            adaptive_trans_taps = plan.adaptive_spec.trans_poly_taps;
            adaptive_a_eff_db = plan.adaptive_spec.a_eff_db;
            adaptive_rolloff = plan.adaptive_spec.trans_rolloff;
            adaptive_override_note = plan.adaptive_spec.override_note;
            if (adaptive_album_note.empty()) adaptive_album_note = adaptive_override_note;
          }
        }
      } catch (const std::exception& e) {
        mode = "error";
        err = e.what();
      }

      if (out_rate > kFlacSubsetMaxRate) any_over_655k_out = true;
      if (ref_ram_bytes > 0 && est_bytes >= warn_ram_bytes) {
        ram_warn = true;
        any_ram_warn = true;
        tr_warnings.push_back(
            "Estimated peak RAM (" + format_gib(est_bytes) + " GiB) approaches or exceeds available physical RAM (" +
            format_gib(ref_ram_bytes) +
            " GiB). Execution is not blocked, but consider 4x output rate or dd107 precision to avoid swapping/OOM.");
      }
      if (t.info.is_w64) {
        tr_warnings.emplace_back("Wave64 (.w64) input: embedded tags/artwork are not inherited (TagLib unsupported).");
      }
      max_est_bytes = std::max(max_est_bytes, est_bytes);
      max_dsp_bytes = std::max(max_dsp_bytes, est_dsp_bytes);
      max_taps = std::max(max_taps, taps);
      max_nfft = std::max(max_nfft, nfft);

      const double est_ram_mb = static_cast<double>(est_bytes) / (1024.0 * 1024.0);
      const double est_dsp_mb = static_cast<double>(est_dsp_bytes) / (1024.0 * 1024.0);
      std::string title = find_tag(t.meta, "TITLE");
      if (title.empty()) title = t.path.stem().string();
      std::string tr_artist = find_tag(t.meta, "ARTIST");
      std::string tr_album = find_tag(t.meta, "ALBUM");

      tracks_json << "{"
                  << "\"index\":" << i
                  << ",\"path\":" << json_str(t.path.string())
                  << ",\"filename\":" << json_str(t.path.filename().string())
                  << ",\"title\":" << json_str(title)
                  << ",\"artist\":" << json_str(tr_artist)
                  << ",\"album\":" << json_str(tr_album)
                  << ",\"disc\":" << t.meta.disc
                  << ",\"track\":" << t.meta.track
                  << ",\"is_dsd\":" << (t.info.is_dsd ? "true" : "false")
                  << ",\"is_w64\":" << (t.info.is_w64 ? "true" : "false")
                  << ",\"tags_supported\":" << (!t.info.is_w64 ? "true" : "false")
                  << ",\"in_rate\":" << t.info.rate
                  << ",\"out_rate\":" << out_rate
                  << ",\"channels\":" << t.info.channels
                  << ",\"frames\":" << t.info.frames
                  << ",\"duration_sec\":" << json_num(dur)
                  << ",\"mode\":" << json_str(mode)
                  << ",\"backend\":" << json_str(backend_name)
                  << ",\"error\":" << json_str(err)
                  << ",\"ratio\":" << ratio
                  << ",\"is_downsample\":" << (is_downsample ? "true" : "false")
                  << ",\"downsample_ratio\":" << downsample_ratio
                  << ",\"taps\":" << taps
                  << ",\"estimated_tap_length_out\":" << taps
                  << ",\"nfft\":" << nfft
                  << ",\"fft_size\":" << nfft
                  << ",\"upols_partitions\":" << upols_partitions
                  << ",\"chunk_out_frames\":" << chunk_out_frames
                  << ",\"chunk_count\":" << chunk_cnt
                  << ",\"chunked\":" << (chunked ? "true" : "false")
                  << ",\"estimated_bytes\":" << est_bytes
                  << ",\"estimated_dsp_ram_mb\":" << json_num(est_dsp_mb)
                  << ",\"estimated_peak_ram_mb\":" << json_num(est_ram_mb)
                  << ",\"ram_warning\":" << (ram_warn ? "true" : "false")
                  << ",\"adaptive_bypassed\":" << (adaptive_bypassed ? "true" : "false")
                  << ",\"adaptive_stat_poly_taps\":" << adaptive_stat_taps
                  << ",\"adaptive_trans_poly_taps\":" << adaptive_trans_taps
                  << ",\"adaptive_a_eff_db\":" << json_num(adaptive_a_eff_db)
                  << ",\"adaptive_trans_rolloff\":" << json_str(adaptive_rolloff)
                  << ",\"adaptive_override_note\":" << json_str(adaptive_override_note)
                  << ",\"warnings\":[";
      for (std::size_t wi = 0; wi < tr_warnings.size(); ++wi) {
        if (wi > 0) tracks_json << ",";
        tracks_json << json_str(tr_warnings[wi]);
      }
      tracks_json << "]}";
    }
    tracks_json << "]";

    std::vector<std::string> album_warnings = config_warnings(cfg_, any_over_655k_out);
    if (cfg_.tap_length > kLegacyLargeTapWarn && max_taps > 1) {
      album_warnings.push_back(
          "Large tap_length migration detail: effective output taps = " + std::to_string(max_taps) +
          ", estimated N_fft = " + std::to_string(max_nfft) + ", estimated peak RAM = " +
          format_gib(max_est_bytes) + " GiB.");
    }
    if (any_ram_warn) {
      album_warnings.insert(
          album_warnings.begin(),
          "Physical RAM warning: estimated peak RAM (" + format_gib(max_est_bytes) +
              " GiB) approaches or exceeds available physical RAM (" + format_gib(ref_ram_bytes) +
              " GiB). Execution is not blocked, but consider 4x output rate or dd107 precision.");
    }
    if (any_w64) {
      album_warnings.emplace_back(
          "Wave64 (.w64) input detected: audio PCM will be decoded via libsndfile, without embedded tag/artwork inheritance.");
    }
    if (any_dsd_adaptive_bypass) {
      album_warnings.emplace_back(
          "DSD input detected with filter_profile = \"adaptive\": DSD tracks automatically bypass adaptive filtering and use standard multi-stage DSD decimation.");
    }
    if (!adaptive_album_note.empty()) {
      album_warnings.push_back(adaptive_album_note);
    }

    const std::string eff_pass1 =
        !cfg_.normalize_peaks ? "none" : (cfg_.precision == "double" ? "exact" : cfg_.pass1_mode);
    const double max_ram_mb = static_cast<double>(max_est_bytes) / (1024.0 * 1024.0);
    const double max_dsp_mb = static_cast<double>(max_dsp_bytes) / (1024.0 * 1024.0);
    out << "{"
        << "\"input\":" << json_str(input.string())
        << ",\"is_directory\":" << (is_dir ? "true" : "false")
        << ",\"precision\":" << json_str(cfg_.precision)
        << ",\"output_format\":" << json_str(cfg_.output_format)
        << ",\"sample_format\":" << json_str(cfg_.sample_format)
        << ",\"bit_depth\":" << cfg_.bit_depth
        << ",\"flac_compression_level\":" << cfg_.flac_compression_level
        << ",\"filter_profile\":" << json_str(cfg_.filter_profile)
        << ",\"adaptive_mode\":" << json_str(cfg_.adaptive_mode)
        << ",\"pass1_mode\":" << json_str(eff_pass1)
        << ",\"album\":" << json_str(album_name)
        << ",\"artist\":" << json_str(artist_name)
        << ",\"date\":" << json_str(date_str)
        << ",\"genre\":" << json_str(genre_str)
        << ",\"track_count\":" << tracks_.size()
        << ",\"total_duration_sec\":" << json_num(total_dur)
        << ",\"total_ram_bytes\":" << ram.total_bytes
        << ",\"available_ram_bytes\":" << ram.available_bytes
        << ",\"max_estimated_bytes\":" << max_est_bytes
        << ",\"estimated_dsp_ram_mb\":" << json_num(max_dsp_mb)
        << ",\"estimated_peak_ram_mb\":" << json_num(max_ram_mb)
        << ",\"estimated_tap_length_out\":" << max_taps
        << ",\"ram_warning\":" << (any_ram_warn ? "true" : "false")
        << ",\"normalize_peaks\":" << (cfg_.normalize_peaks ? "true" : "false")
        << ",\"target_peak_dbfs\":" << json_num(cfg_.target_peak_dbfs)
        << ",\"headroom_db\":" << json_num(cfg_.headroom_db)
        << ",\"warnings\":[";
    for (std::size_t wi = 0; wi < album_warnings.size(); ++wi) {
      if (wi > 0) out << ",";
      out << json_str(album_warnings[wi]);
    }
    out << "],\"artwork\":{";
    if (!ext_arts.empty()) {
      out << "\"source\":\"file\",\"path\":" << json_str(ext_arts[0].string())
          << ",\"mime\":\"\",\"data_base64\":\"\"";
    } else if (best_pic && best_pic->data.size() <= (16u << 20)) {
      out << "\"source\":\"embedded\",\"path\":\"\",\"mime\":" << json_str(best_pic->mime)
          << ",\"data_base64\":" << json_str(base64_encode(best_pic->data));
    } else {
      out << "\"source\":\"none\",\"path\":\"\",\"mime\":\"\",\"data_base64\":\"\"";
    }
    out << "},\"external_artworks\":[";
    for (std::size_t i = 0; i < ext_arts.size(); ++i) {
      if (i > 0) out << ",";
      out << json_str(ext_arts[i].filename().string());
    }
    out << "],\"tracks\":" << tracks_json.str() << "}\n";
    return 0;
  }

  int analyze_json(const fs::path& input, std::ostream& out) {
    collect(input);
    return analyze_collected_json(input, out);
  }

  fs::path analyze_to_file(const fs::path& input, bool skip_existing, bool* skipped_out) {
    if (skipped_out) *skipped_out = false;
    collect(input);
    if (tracks_.empty()) {
      throw std::runtime_error("no supported audio files found in " + input.string());
    }
    const bool is_dir = fs::is_directory(input);
    std::string album_name;
    for (const auto& t : tracks_) {
      if (album_name.empty()) album_name = find_tag(t.meta, "ALBUM");
    }
    if (album_name.empty()) {
      album_name = is_dir ? input.filename().string() : input.stem().string();
    }
    const fs::path target_dir = is_dir ? input : input.parent_path();
    const fs::path final_path = target_dir / (sanitize_filename(album_name) + ".upsampler.json");

    if (skip_existing) {
      std::error_code ec;
      if (fs::is_regular_file(final_path, ec) && fs::file_size(final_path, ec) > 0) {
        if (skipped_out) *skipped_out = true;
        return final_path;
      }
    }

    fs::path part_path = final_path;
    part_path += ".part";

    {
      std::ofstream ofs(part_path, std::ios::binary | std::ios::trunc);
      if (!ofs) throw std::runtime_error("cannot write analysis JSON: " + part_path.string());
      analyze_collected_json(input, ofs);
      ofs.flush();
      if (!ofs) {
        std::error_code ec;
        fs::remove(part_path, ec);
        throw std::runtime_error("failed writing analysis JSON: " + part_path.string());
      }
    }
    std::error_code ec;
    fs::rename(part_path, final_path, ec);
    if (ec) {
      fs::remove(part_path, ec);
      throw std::runtime_error("cannot commit analysis JSON: " + final_path.string());
    }
    return final_path;
  }

  int analyze_collected_json(const fs::path& input, std::ostream& out) {
    if (tracks_.empty()) {
      throw std::runtime_error("no supported audio files found in " + input.string());
    }

    std::vector<TrackProfileEntry> entries;
    entries.reserve(tracks_.size());

    std::uint64_t global_frame = 0;
    int prev_rate = -1;
    int prev_ch = -1;
    std::vector<std::vector<double>> prev_tail;
    std::size_t pcm_count = 0;
    for (const auto& t : tracks_) {
      if (!t.info.is_dsd) ++pcm_count;
    }
    std::set<std::string> used_alpha_names;

    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      const Track& t = tracks_[i];
      TrackProfileEntry entry;
      entry.index = i;
      entry.filename = t.path.filename().string();
      entry.sample_rate = t.info.rate;
      entry.channels = t.info.channels;
      entry.frames = t.info.frames;
      entry.duration_sec =
          t.info.rate > 0 ? static_cast<double>(t.info.frames) / static_cast<double>(t.info.rate) : 0.0;
      entry.is_dsd = t.info.is_dsd;

      entry.artist = find_tag(t.meta, "ALBUMARTIST");
      if (entry.artist.empty()) entry.artist = find_tag(t.meta, "ARTIST");
      entry.album = find_tag(t.meta, "ALBUM");
      entry.title = find_tag(t.meta, "TITLE");
      if (entry.title.empty()) entry.title = t.path.stem().string();
      entry.genre = find_tag(t.meta, "GENRE");
      entry.date = find_tag(t.meta, "DATE");

      if (t.info.is_dsd) {
        entry.skipped_reason = "dsd_bypasses_adaptive";
        global_frame = 0;
        prev_rate = -1;
        prev_ch = -1;
        prev_tail.clear();
        entries.push_back(std::move(entry));
        continue;
      }

      if (!cfg_.gapless || t.info.rate != prev_rate || t.info.channels != prev_ch) {
        global_frame = 0;
        prev_tail.clear();
      }

      const std::size_t need = adaptive_detector_halo_samples(t.info.rate);
      std::vector<std::vector<double>> right_h;
      const std::vector<std::vector<double>>* lp = nullptr;
      const std::vector<std::vector<double>>* rp = nullptr;
      if (cfg_.gapless) {
        if (!prev_tail.empty()) lp = &prev_tail;
        gather_right_stream(i, need, t.info.rate, t.info.channels, right_h);
        rp = &right_h;
      }

      AdaptiveDetectorDiagnostics diag;
      std::vector<std::vector<double>> cur_tail;
      AlphaTrack alpha_tr;
      {
        AudioStreamReader reader;
        reader.open(t.path);
        alpha_tr = detect_transients_adaptive_stream(
            cfg_, reader, t.info.frames, lp, rp, global_frame,
            cfg_.gapless ? &cur_tail : nullptr, cfg_.gapless ? need : 0, &diag);
      }

      global_frame += static_cast<std::uint64_t>(alpha_tr.n_in);
      if (cfg_.gapless) append_tail_history(prev_tail, cur_tail, need);
      prev_rate = t.info.rate;
      prev_ch = t.info.channels;

      if (!cfg_.dump_alpha_path.empty()) {
        const fs::path target(cfg_.dump_alpha_path);
        std::string ext = target.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
        fs::path csv_path;
        if (ext == ".csv" && pcm_count <= 1) {
          csv_path = target;
        } else {
          fs::create_directories(target);
          std::string aname = t.path.stem().string() + "_alpha.csv";
          if (!used_alpha_names.insert(aname).second) {
            aname = t.path.filename().string() + "_alpha.csv";
            used_alpha_names.insert(aname);
          }
          csv_path = target / aname;
        }
        write_alpha_csv(csv_path, alpha_tr);
      }

      entry.alpha = summarize_alpha_track(alpha_tr, &diag);

      {
        AudioStreamReader reader;
        reader.open(t.path);
        entry.audio = analyze_audio_signal_stream(reader, cfg_.adaptive.crossover_hz);
      }

      entries.push_back(std::move(entry));
    }

    write_profile_analysis_json(cfg_, input.string(), entries, out);
    return 0;
  }

  int run(const fs::path& input, const fs::path& out_dir) {
    const auto t0 = std::chrono::steady_clock::now();
    collect(input);
    if (tracks_.empty()) {
      if (progress_json_) {
        emit_json("{\"event\":\"error\",\"message\":" + json_str("no supported audio files found in " + input.string()) + "}");
      } else {
        std::cerr << "no supported audio files found in " << input << "\n";
      }
      return 1;
    }

    // Pre-flight plan validation & non-blocking physical RAM pre-warning across all tracks.
    const SystemRamInfo ram = query_system_ram();
    const std::size_t ref_ram_bytes = (ram.available_bytes > 0) ? ram.available_bytes : ram.total_bytes;
    const std::size_t warn_ram_bytes =
        static_cast<std::size_t>(static_cast<double>(ref_ram_bytes) * 0.85);
    bool any_over_655k_out = false;
    bool any_w64 = false;
    bool any_dsd_adaptive_bypass = false;
    std::string adaptive_album_note;
    std::size_t max_est_bytes = 0;
    std::int64_t max_taps = 0;
    std::size_t max_nfft = 0;
    for (const auto& t : tracks_) {
      if (t.info.is_w64) any_w64 = true;
      if (t.info.is_dsd) {
        DsdPlan dp = plan_dsd(cfg_, t.info.rate, t.info.frames, t.info.channels);
        if (dp.out_rate > kFlacSubsetMaxRate) any_over_655k_out = true;
        max_est_bytes = std::max(max_est_bytes, dp.estimated_bytes);
        max_taps = std::max(max_taps, dp.final_taps);
        max_nfft = std::max(max_nfft, dp.nfft);
        if (cfg_.filter_profile == "adaptive") any_dsd_adaptive_bypass = true;
      } else {
        UpsamplePlan up = plan_upsample(cfg_, t.info.rate, static_cast<std::size_t>(t.info.frames),
                                        t.info.channels);
        if (up.out_rate > kFlacSubsetMaxRate) any_over_655k_out = true;
        max_est_bytes = std::max(max_est_bytes, up.estimated_bytes);
        max_taps = std::max(max_taps, up.taps);
        max_nfft = std::max(max_nfft, up.nfft);
        if (up.is_adaptive && !up.skip && adaptive_album_note.empty()) {
          adaptive_album_note = up.adaptive_spec.override_note;
        }
      }
    }

    std::vector<std::string> warnings = config_warnings(cfg_, any_over_655k_out);
    if (cfg_.tap_length > kLegacyLargeTapWarn && max_taps > 1) {
      warnings.push_back(
          "Large tap_length migration detail: effective output taps = " + std::to_string(max_taps) +
          ", estimated N_fft = " + std::to_string(max_nfft) + ", estimated peak RAM = " +
          format_gib(max_est_bytes) + " GiB.");
    }
    if (ref_ram_bytes > 0 && max_est_bytes >= warn_ram_bytes) {
      warnings.push_back(
          "Physical RAM warning: estimated peak RAM (" + format_gib(max_est_bytes) +
          " GiB) approaches or exceeds available physical RAM (" + format_gib(ref_ram_bytes) +
          " GiB). Proceeding without blocking; consider 4x output rate or dd107 precision if memory is tight.");
    }
    if (any_w64) {
      warnings.emplace_back(
          "Wave64 (.w64) input detected: embedded tags/artwork inheritance is skipped (TagLib unsupported).");
    }
    if (any_dsd_adaptive_bypass) {
      warnings.emplace_back(
          "DSD input detected with filter_profile = \"adaptive\": DSD tracks automatically bypass adaptive filtering and use standard multi-stage DSD decimation.");
    }
    if (!adaptive_album_note.empty()) {
      warnings.push_back(adaptive_album_note);
    }
    for (const auto& w : warnings) {
      if (progress_json_) {
        emit_json("{\"event\":\"warning\",\"message\":" + json_str(w) + "}");
      } else if (verbose_) {
        std::cerr << "warning: " << w << "\n";
      }
    }

    fs::create_directories(out_dir);

    const int passes = cfg_.normalize_peaks ? 2 : 1;
    const std::size_t n_tracks = tracks_.size();
    const double total_steps = static_cast<double>(passes) * static_cast<double>(n_tracks);

    const std::string eff_pass1 =
        !cfg_.normalize_peaks ? "none" : (cfg_.precision == "double" ? "exact" : cfg_.pass1_mode);

    if (progress_json_) {
      emit_json("{\"event\":\"start\",\"tracks\":" + std::to_string(n_tracks) +
                ",\"passes\":" + std::to_string(passes) +
                ",\"normalize_peaks\":" + (cfg_.normalize_peaks ? "true" : "false") +
                ",\"pass1_mode\":" + json_str(eff_pass1) +
                ",\"headroom_db\":" + json_num(cfg_.headroom_db) + "}");
    }

    auto emit_chunk_progress = [&](int pass_idx, std::size_t track_idx, std::size_t done_chunks,
                                   std::size_t total_chunks) {
      if (!progress_json_) return;
      const double chunk_frac =
          total_chunks > 0 ? static_cast<double>(done_chunks) / static_cast<double>(total_chunks) : 1.0;
      const double step_base =
          static_cast<double>(pass_idx - 1) * static_cast<double>(n_tracks) + static_cast<double>(track_idx);
      const double overall = std::min(1.0, std::max(0.0, (step_base + chunk_frac) / total_steps));
      emit_json("{\"event\":\"track_progress\",\"pass\":" + std::to_string(pass_idx) +
                ",\"passes\":" + std::to_string(passes) +
                ",\"track_index\":" + std::to_string(track_idx) +
                ",\"tracks\":" + std::to_string(n_tracks) +
                ",\"chunk\":" + std::to_string(done_chunks) +
                ",\"chunks\":" + std::to_string(total_chunks) +
                ",\"block\":" + std::to_string(done_chunks) +
                ",\"blocks\":" + std::to_string(total_chunks) +
                ",\"overall_progress\":" + json_num(overall) + "}");
    };

    const Precision prec = parse_precision(cfg_.precision);
    double peak_db = -999.0;
    double gain_db = 0.0;

    // Adaptive dual-FIR: precompute alpha_ctrl(m) once per PCM track via streaming FP64 reader
    // (constant input-side RAM, 500 ms gapless halos with zero full-track neighbor re-decoding,
    // and global hop-phase synchronization across consecutive same-rate PCM tracks).
    // Unconditionally shared between Pass 1 (both exact and fast_double) and Pass 2.
    std::vector<std::optional<AlphaTrack>> alpha_tracks(n_tracks);
    if (cfg_.filter_profile == "adaptive") {
      std::uint64_t global_frame = 0;
      int prev_rate = -1;
      int prev_ch = -1;
      std::vector<std::vector<double>> prev_tail;
      std::size_t adaptive_pcm_count = 0;
      for (const auto& t : tracks_) {
        if (!t.info.is_dsd) {
          UpsamplePlan p = plan_upsample(cfg_, t.info.rate, static_cast<std::size_t>(t.info.frames), t.info.channels);
          if (!p.skip && p.is_adaptive) ++adaptive_pcm_count;
        }
      }
      std::set<std::string> used_alpha_names;
      for (std::size_t i = 0; i < n_tracks; ++i) {
        const Track& t = tracks_[i];
        if (t.info.is_dsd) {
          global_frame = 0;
          prev_rate = -1;
          prev_ch = -1;
          prev_tail.clear();
          continue;
        }
        UpsamplePlan plan = plan_upsample(cfg_, t.info.rate, static_cast<std::size_t>(t.info.frames), t.info.channels);
        if (plan.skip || !plan.is_adaptive) {
          global_frame = 0;
          prev_rate = -1;
          prev_ch = -1;
          prev_tail.clear();
          continue;
        }
        if (!cfg_.gapless || t.info.rate != prev_rate || t.info.channels != prev_ch) {
          global_frame = 0;
          prev_tail.clear();
        }
        const std::size_t need = adaptive_detector_halo_samples(t.info.rate);
        std::vector<std::vector<double>> right_h;
        const std::vector<std::vector<double>>* lp = nullptr;
        const std::vector<std::vector<double>>* rp = nullptr;
        if (cfg_.gapless) {
          if (!prev_tail.empty()) lp = &prev_tail;
          gather_right_stream(i, need, t.info.rate, t.info.channels, right_h);
          rp = &right_h;
        }
        AudioStreamReader reader;
        reader.open(t.path);
        std::vector<std::vector<double>> cur_tail;
        alpha_tracks[i] = detect_transients_adaptive_stream(
            cfg_, reader, t.info.frames, lp, rp, global_frame,
            cfg_.gapless ? &cur_tail : nullptr, cfg_.gapless ? need : 0);
        global_frame += static_cast<std::uint64_t>(alpha_tracks[i]->n_in);
        if (cfg_.gapless) append_tail_history(prev_tail, cur_tail, need);
        prev_rate = t.info.rate;
        prev_ch = t.info.channels;

        if (!cfg_.dump_alpha_path.empty()) {
          const fs::path target(cfg_.dump_alpha_path);
          std::string ext = target.extension().string();
          std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
          fs::path csv_path;
          if (ext == ".csv" && adaptive_pcm_count <= 1) {
            csv_path = target;
          } else {
            fs::create_directories(target);
            std::string aname = t.path.stem().string() + "_alpha.csv";
            if (!used_alpha_names.insert(aname).second) {
              aname = t.path.filename().string() + "_alpha.csv";
              used_alpha_names.insert(aname);
            }
            csv_path = target / aname;
          }
          write_alpha_csv(csv_path, *alpha_tracks[i]);
        }
      }
    }

    auto run_streaming_pipeline = [&]<class T>() {
      using MT = MpTraits<T>;
      // Reuse ConvolutionBackend<T> (OverlapSaveBackend or PolyphaseUpolsBackend) and
      // PolyphaseTransFilter<T> instances across Pass 1 and Pass 2 for identical
      // (in_rate, L, H, nfft, upols_partitions) so kernel spectra and FFT plans are strictly shared.
      // For per-track full-length mode (tap_length == 0), evict stale entries when switching tracks
      // so multi-track albums never accumulate multiple multi-GB UPOLS backends in RAM.
      using BackendKey = std::tuple<int, int, int, std::int64_t, std::size_t, std::size_t>;
      std::map<BackendKey, std::unique_ptr<ConvolutionBackend<T>>> backend_cache;
      std::map<BackendKey, std::unique_ptr<PolyphaseTransFilter<T>>> trans_cache;
      auto get_backend = [&](const UpsamplePlan& plan) -> ConvolutionBackend<T>* {
        if (plan.skip) return nullptr;
        const BackendKey key{plan.in_rate, plan.out_rate, plan.L, plan.H, plan.nfft, plan.upols_partitions};
        auto it = backend_cache.find(key);
        if (it == backend_cache.end()) {
          if (cfg_.tap_length == 0 && !backend_cache.empty()) backend_cache.clear();
          it = backend_cache
                   .emplace(key, create_convolution_backend<T>(plan, cfg_.threads))
                   .first;
        }
        return it->second.get();
      };
      auto get_trans = [&](const UpsamplePlan& plan) -> const PolyphaseTransFilter<T>* {
        if (plan.skip || !plan.is_adaptive) return nullptr;
        const BackendKey key{plan.in_rate, plan.out_rate, plan.L, plan.H, plan.nfft, plan.upols_partitions};
        auto it = trans_cache.find(key);
        if (it == trans_cache.end()) {
          it = trans_cache
                   .emplace(key, std::make_unique<PolyphaseTransFilter<T>>(plan.adaptive_spec, /*enable_p0_opt=*/true))
                   .first;
        }
        return it->second.get();
      };

      const bool use_fast_double_pass1 =
          cfg_.normalize_peaks && !std::is_same_v<T, double> && (cfg_.pass1_mode == "fast_double");

      T peak_mp = MT::from_double(0.0);
      if (cfg_.normalize_peaks) {
        if (use_fast_double_pass1) {
          // Pass 1 (fast_double): measure peak in FP64 (RealFftT<double>) and apply 10^-9 safety guard.
          Config fast_cfg = cfg_;
          fast_cfg.precision = "double";
          std::map<BackendKey, std::unique_ptr<ConvolutionBackend<double>>> fast_cache;
          std::map<BackendKey, std::unique_ptr<PolyphaseTransFilter<double>>> fast_trans_cache;
          double peak_d = 0.0;
          int prev_rate = -1, prev_ch = -1;
          std::vector<std::vector<double>> prev_tail;
          for (std::size_t i = 0; i < n_tracks; ++i) {
            log("[pass 1/2 fast_double] peak scan: " + tracks_[i].path.filename().string());
            if (progress_json_) {
              emit_json("{\"event\":\"track_start\",\"pass\":1,\"passes\":2,\"track_index\":" +
                        std::to_string(i) + ",\"tracks\":" + std::to_string(n_tracks) +
                        ",\"filename\":" + json_str(tracks_[i].path.filename().string()) +
                        ",\"overall_progress\":" + json_num(static_cast<double>(i) / total_steps) + "}");
            }
            double tp = 0.0;
            auto on_chunk_d = [&](const std::vector<std::vector<double>>& ch_buf, std::size_t cnt,
                                  std::size_t done_c, std::size_t total_c) {
              for (const auto& chv : ch_buf) {
                for (std::size_t k = 0; k < cnt; ++k) tp = std::max(tp, std::fabs(chv[k]));
              }
              emit_chunk_progress(1, i, done_c, total_c);
            };
            const Track& t = tracks_[i];
            if (t.info.is_dsd) {
              prev_rate = -1;
              prev_ch = -1;
              prev_tail.clear();
              stream_dsd_t<double>(fast_cfg, t.path, target_rate_for(fast_cfg, t.info.rate), on_chunk_d);
            } else {
              if (!fast_cfg.gapless || t.info.rate != prev_rate || t.info.channels != prev_ch) {
                prev_tail.clear();
              }
              AudioStreamReader reader;
              reader.open(t.path);
              UpsamplePlan plan =
                  plan_upsample(fast_cfg, t.info.rate, static_cast<std::size_t>(t.info.frames), t.info.channels);
              Halo halo;
              const Halo* hp = nullptr;
              const std::size_t h_need = plan.skip ? 0 : static_cast<std::size_t>(plan.H);
              if (!plan.skip && fast_cfg.gapless) {
                halo.left = prev_tail;
                gather_right_stream(i, h_need, t.info.rate, t.info.channels, halo.right);
                hp = &halo;
              }
              ConvolutionBackend<double>* fb = nullptr;
              const PolyphaseTransFilter<double>* ft = nullptr;
              if (!plan.skip) {
                const BackendKey key{plan.in_rate, plan.out_rate, plan.L, plan.H, plan.nfft, plan.upols_partitions};
                auto it = fast_cache.find(key);
                if (it == fast_cache.end()) {
                  if (fast_cfg.tap_length == 0 && !fast_cache.empty()) fast_cache.clear();
                  it = fast_cache
                           .emplace(key, create_convolution_backend<double>(plan, fast_cfg.threads))
                           .first;
                }
                fb = it->second.get();
                if (plan.is_adaptive) {
                  auto tit = fast_trans_cache.find(key);
                  if (tit == fast_trans_cache.end()) {
                    tit = fast_trans_cache
                              .emplace(key, std::make_unique<PolyphaseTransFilter<double>>(plan.adaptive_spec,
                                                                                           /*enable_p0_opt=*/true))
                              .first;
                  }
                  ft = tit->second.get();
                }
              }
              const AlphaTrack* ap = alpha_tracks[i].has_value() ? &(*alpha_tracks[i]) : nullptr;
              std::vector<std::vector<double>> cur_tail;
              const std::size_t keep = fast_cfg.gapless ? h_need : 0;
              stream_upsample_reader_t<double>(fast_cfg, plan, reader, hp, on_chunk_d, fb, ap, ft,
                                               keep > 0 ? &cur_tail : nullptr, keep);
              if (keep > 0) append_tail_history(prev_tail, cur_tail, keep);
              else prev_tail.clear();
              prev_rate = t.info.rate;
              prev_ch = t.info.channels;
            }
            peak_d = std::max(peak_d, tp);
            if (progress_json_) {
              emit_json("{\"event\":\"track_done\",\"pass\":1,\"passes\":2,\"track_index\":" +
                        std::to_string(i) + ",\"tracks\":" + std::to_string(n_tracks) +
                        ",\"filename\":" + json_str(tracks_[i].path.filename().string()) +
                        ",\"overall_progress\":" + json_num(static_cast<double>(i + 1) / total_steps) + "}");
            }
          }
          peak_mp = MT::from_double(peak_d);
        } else {
          // Pass 1 (exact, default): full internal precision T, reusing exact OverlapSaveBackend<T>.
          int prev_rate = -1, prev_ch = -1;
          std::vector<std::vector<double>> prev_tail;
          for (std::size_t i = 0; i < n_tracks; ++i) {
            log("[pass 1/2] peak scan: " + tracks_[i].path.filename().string());
            if (progress_json_) {
              emit_json("{\"event\":\"track_start\",\"pass\":1,\"passes\":2,\"track_index\":" +
                        std::to_string(i) + ",\"tracks\":" + std::to_string(n_tracks) +
                        ",\"filename\":" + json_str(tracks_[i].path.filename().string()) +
                        ",\"overall_progress\":" + json_num(static_cast<double>(i) / total_steps) + "}");
            }
            T tp = MT::from_double(0.0);
            auto on_chunk = [&](const std::vector<std::vector<T>>& ch_buf, std::size_t cnt, std::size_t done_c,
                                std::size_t total_c) {
              for (const auto& chv : ch_buf) {
                for (std::size_t k = 0; k < cnt; ++k) {
                  const T a = MT::abs(chv[k]);
                  if (a > tp) tp = a;
                }
              }
              emit_chunk_progress(1, i, done_c, total_c);
            };
            const Track& t = tracks_[i];
            if (t.info.is_dsd) {
              prev_rate = -1;
              prev_ch = -1;
              prev_tail.clear();
              stream_dsd_t<T>(cfg_, t.path, target_rate_for(cfg_, t.info.rate), on_chunk);
            } else {
              if (!cfg_.gapless || t.info.rate != prev_rate || t.info.channels != prev_ch) {
                prev_tail.clear();
              }
              AudioStreamReader reader;
              reader.open(t.path);
              UpsamplePlan plan =
                  plan_upsample(cfg_, t.info.rate, static_cast<std::size_t>(t.info.frames), t.info.channels);
              Halo halo;
              const Halo* hp = nullptr;
              const std::size_t h_need = plan.skip ? 0 : static_cast<std::size_t>(plan.H);
              if (!plan.skip && cfg_.gapless) {
                halo.left = prev_tail;
                gather_right_stream(i, h_need, t.info.rate, t.info.channels, halo.right);
                hp = &halo;
              }
              const AlphaTrack* ap = alpha_tracks[i].has_value() ? &(*alpha_tracks[i]) : nullptr;
              std::vector<std::vector<double>> cur_tail;
              const std::size_t keep = cfg_.gapless ? h_need : 0;
              stream_upsample_reader_t<T>(cfg_, plan, reader, hp, on_chunk, get_backend(plan), ap, get_trans(plan),
                                          keep > 0 ? &cur_tail : nullptr, keep);
              if (keep > 0) append_tail_history(prev_tail, cur_tail, keep);
              else prev_tail.clear();
              prev_rate = t.info.rate;
              prev_ch = t.info.channels;
            }
            if (tp > peak_mp) peak_mp = tp;
            if (progress_json_) {
              emit_json("{\"event\":\"track_done\",\"pass\":1,\"passes\":2,\"track_index\":" +
                        std::to_string(i) + ",\"tracks\":" + std::to_string(n_tracks) +
                        ",\"filename\":" + json_str(tracks_[i].path.filename().string()) +
                        ",\"overall_progress\":" + json_num(static_cast<double>(i + 1) / total_steps) + "}");
            }
          }
        }
      }

      // V2 §3.4: G_album = G_peak * 10^(headroom_db / 20)
      T gain_peak_mp = MT::from_double(1.0);
      const T ceiling_mp = MT::db_to_lin(cfg_.target_peak_dbfs);
      const T effective_peak_mp =
          use_fast_double_pass1 ? (peak_mp * MT::from_double(1.0 + 1e-9)) : peak_mp;
      if (cfg_.normalize_peaks && effective_peak_mp > ceiling_mp) {
        gain_peak_mp = ceiling_mp / effective_peak_mp;
      }
      const T headroom_mp = (cfg_.headroom_db < 0.0) ? MT::db_to_lin(cfg_.headroom_db) : MT::from_double(1.0);
      const T gain_mp = gain_peak_mp * headroom_mp;
      const T monitor_ceiling_mp = ceiling_mp * headroom_mp;

      const double peak = MT::to_double(peak_mp);
      const double gain = MT::to_double(gain_mp);
      peak_db = peak > 0 ? lin_to_db(peak) : -999.0;
      gain_db = lin_to_db(gain);
      if (progress_json_) {
        emit_json("{\"event\":\"album_peak\",\"peak_dbfs\":" + json_num(peak_db) +
                  ",\"gain_db\":" + json_num(gain_db) + "}");
      } else if (verbose_) {
        std::cerr << "album peak: " << peak_db << " dBFS, gain: " << gain_db << " dB\n";
      }

      // Pass 2 (or 1-pass): Streaming chunk render -> direct RNE Quantizer<T> -> StreamingAudioWriter (.part)
      const int render_pass = passes;
      std::set<std::string> used_names;
      const std::string out_ext = output_ext_for(cfg_);
      const bool is_float = (cfg_.sample_format == "float");
      const bool tpdf = (!is_float) && (cfg_.dither == "tpdf");
      bool fast_double_exceed_warned = false;
      int p2_prev_rate = -1, p2_prev_ch = -1;
      std::vector<std::vector<double>> p2_prev_tail;

      for (std::size_t i = 0; i < n_tracks; ++i) {
        const Track& t = tracks_[i];
        log("[pass " + std::to_string(render_pass) + "/" + std::to_string(passes) + "] rendering: " +
            t.path.filename().string());
        const double step_base =
            static_cast<double>(render_pass - 1) * static_cast<double>(n_tracks) + static_cast<double>(i);
        if (progress_json_) {
          emit_json("{\"event\":\"track_start\",\"pass\":" + std::to_string(render_pass) +
                    ",\"passes\":" + std::to_string(passes) +
                    ",\"track_index\":" + std::to_string(i) +
                    ",\"tracks\":" + std::to_string(n_tracks) +
                    ",\"filename\":" + json_str(t.path.filename().string()) +
                    ",\"overall_progress\":" + json_num(step_base / total_steps) + "}");
        }

        std::string name = t.path.stem().string() + out_ext;
        if (!used_names.insert(name).second) {
          name = t.path.filename().string() + out_ext;
          used_names.insert(name);
        }
        const fs::path out_file = out_dir / name;

        int out_rate = t.info.rate;
        std::uint64_t total_out_frames = 0;
        const int C = channels_of(t);
        if (t.info.is_dsd) {
          DsdPlan dp = plan_dsd(cfg_, t.info.rate, t.info.frames, C);
          out_rate = dp.out_rate;
          total_out_frames = dp.out_frames;
        } else {
          UpsamplePlan up = plan_upsample(cfg_, t.info.rate, static_cast<std::size_t>(t.info.frames), C);
          out_rate = up.out_rate;
          total_out_frames = static_cast<std::uint64_t>(up.out_frames());
        }

        OutputSpec ospec;
        ospec.format = cfg_.output_format;
        ospec.sample_format = cfg_.sample_format;
        ospec.bit_depth = cfg_.bit_depth;
        ospec.flac_compression_level = cfg_.flac_compression_level;
        ospec.sample_rate = out_rate;
        ospec.channels = C;
        ospec.threads = cfg_.threads;

        StreamingAudioWriter writer;
        writer.open(out_file, ospec, total_out_frames, t.meta);

        // Per-channel Quantizer<T> (direct RNE from internal precision T, deterministic seed per channel)
        std::vector<Quantizer<T>> quantizers;
        quantizers.reserve(static_cast<std::size_t>(C));
        for (int c = 0; c < C; ++c) {
          quantizers.emplace_back(gain_mp, cfg_.bit_depth, is_float, tpdf,
                                  0x5eedULL + static_cast<std::uint64_t>(c));
        }

        const int q_threads = resolve_threads(cfg_.threads);
        AsyncChunkWriter async_writer(writer, 2);

        auto on_render_chunk = [&](const std::vector<std::vector<T>>& ch_buf, std::size_t cnt, std::size_t done_c,
                                   std::size_t total_c) {
          const std::size_t Cs = static_cast<std::size_t>(C);
          if (use_fast_double_pass1 && !fast_double_exceed_warned) {
            for (std::size_t c = 0; c < Cs; ++c) {
              for (std::size_t k = 0; k < cnt; ++k) {
                const T a = MT::abs(quantizers[c].scaled(ch_buf[c][k]));
                if (a > monitor_ceiling_mp) {
                  fast_double_exceed_warned = true;
                  const std::string wmsg =
                      "fast_double Pass 2 monitor: actual post-gain peak slightly exceeded target ceiling (" +
                      std::to_string(lin_to_db(MT::to_double(a))) + " dBFS); consider pass1_mode = \"exact\".";
                  if (progress_json_) {
                    emit_json("{\"event\":\"warning\",\"message\":" + json_str(wmsg) + "}");
                  } else if (verbose_) {
                    std::cerr << "warning: " << wmsg << "\n";
                  }
                  break;
                }
              }
              if (fast_double_exceed_warned) break;
            }
          }

          if (!is_float) {
            auto chunk_int = async_writer.acquire_int(cnt * Cs);
            if (!tpdf) {
              // Stateless RNE quantization: parallelize across samples for bit-exact output.
              parallel_for(
                  cnt, q_threads,
                  [&](std::size_t b, std::size_t e) {
                    for (std::size_t k = b; k < e; ++k) {
                      std::int32_t* dst = chunk_int.data() + k * Cs;
                      for (std::size_t c = 0; c < Cs; ++c) {
                        dst[c] = quantizers[c].to_int_rne(ch_buf[c][k]);
                      }
                    }
                  },
                  4096);
            } else {
              // TPDF dither: keep per-channel PRNG order strictly sequential (parallel across channels).
              parallel_for(
                  Cs, q_threads,
                  [&](std::size_t cb, std::size_t ce) {
                    for (std::size_t c = cb; c < ce; ++c) {
                      auto& q = quantizers[c];
                      const T* src = ch_buf[c].data();
                      for (std::size_t k = 0; k < cnt; ++k) {
                        chunk_int[k * Cs + c] = q.to_int(src[k]);
                      }
                    }
                  },
                  1);
            }
            async_writer.submit_int(std::move(chunk_int), cnt);
          } else if (cfg_.bit_depth == 32) {
            auto chunk_f32 = async_writer.acquire_f32(cnt * Cs);
            parallel_for(
                cnt, q_threads,
                [&](std::size_t b, std::size_t e) {
                  for (std::size_t k = b; k < e; ++k) {
                    float* dst = chunk_f32.data() + k * Cs;
                    for (std::size_t c = 0; c < Cs; ++c) {
                      dst[c] = quantizers[c].to_float32(ch_buf[c][k]);
                    }
                  }
                },
                4096);
            async_writer.submit_f32(std::move(chunk_f32), cnt);
          } else {
            auto chunk_f64 = async_writer.acquire_f64(cnt * Cs);
            parallel_for(
                cnt, q_threads,
                [&](std::size_t b, std::size_t e) {
                  for (std::size_t k = b; k < e; ++k) {
                    double* dst = chunk_f64.data() + k * Cs;
                    for (std::size_t c = 0; c < Cs; ++c) {
                      dst[c] = quantizers[c].to_float64(ch_buf[c][k]);
                    }
                  }
                },
                4096);
            async_writer.submit_f64(std::move(chunk_f64), cnt);
          }
          emit_chunk_progress(render_pass, i, done_c, total_c);
        };

        if (t.info.is_dsd) {
          p2_prev_rate = -1;
          p2_prev_ch = -1;
          p2_prev_tail.clear();
          stream_dsd_t<T>(cfg_, t.path, out_rate, on_render_chunk);
        } else {
          if (!cfg_.gapless || t.info.rate != p2_prev_rate || t.info.channels != p2_prev_ch) {
            p2_prev_tail.clear();
          }
          AudioStreamReader reader;
          reader.open(t.path);
          UpsamplePlan plan =
              plan_upsample(cfg_, t.info.rate, static_cast<std::size_t>(t.info.frames), t.info.channels);
          Halo halo;
          const Halo* hp = nullptr;
          const std::size_t h_need = plan.skip ? 0 : static_cast<std::size_t>(plan.H);
          if (!plan.skip && cfg_.gapless) {
            halo.left = p2_prev_tail;
            gather_right_stream(i, h_need, t.info.rate, t.info.channels, halo.right);
            hp = &halo;
          }
          const AlphaTrack* ap = alpha_tracks[i].has_value() ? &(*alpha_tracks[i]) : nullptr;
          std::vector<std::vector<double>> cur_tail;
          const std::size_t keep = cfg_.gapless ? h_need : 0;
          stream_upsample_reader_t<T>(cfg_, plan, reader, hp, on_render_chunk, get_backend(plan), ap, get_trans(plan),
                                      keep > 0 ? &cur_tail : nullptr, keep);
          if (keep > 0) append_tail_history(p2_prev_tail, cur_tail, keep);
          else p2_prev_tail.clear();
          p2_prev_rate = t.info.rate;
          p2_prev_ch = t.info.channels;
        }

        async_writer.finish();

        if (progress_json_) {
          emit_json("{\"event\":\"write_flac\",\"track_index\":" + std::to_string(i) +
                    ",\"tracks\":" + std::to_string(n_tracks) +
                    ",\"filename\":" + json_str(name) +
                    ",\"format\":" + json_str(cfg_.output_format) +
                    ",\"output_path\":" + json_str(out_file.string()) + "}");
        }
        writer.finalize();
        if (progress_json_) {
          emit_json("{\"event\":\"track_done\",\"pass\":" + std::to_string(render_pass) +
                    ",\"passes\":" + std::to_string(passes) +
                    ",\"track_index\":" + std::to_string(i) +
                    ",\"tracks\":" + std::to_string(n_tracks) +
                    ",\"filename\":" + json_str(t.path.filename().string()) +
                    ",\"overall_progress\":" + json_num((step_base + 1.0) / total_steps) + "}");
        }
      }
    };

    if (prec == Precision::Double) {
      run_streaming_pipeline.template operator()<double>();
    } else if (prec == Precision::Dd107) {
      run_streaming_pipeline.template operator()<dd>();
    } else if (prec == Precision::Fp128) {
      run_streaming_pipeline.template operator()<fp128>();
    } else {
      run_streaming_pipeline.template operator()<fp256>();
    }

    if (cfg_.copy_artwork_files && fs::is_directory(input)) {
      for (const auto& e : fs::directory_iterator(input))
        if (e.is_regular_file() && is_artwork_file(e.path())) {
          fs::copy_file(e.path(), out_dir / e.path().filename(), fs::copy_options::overwrite_existing);
          if (progress_json_) {
            emit_json("{\"event\":\"artwork_copied\",\"filename\":" + json_str(e.path().filename().string()) + "}");
          }
        }
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (progress_json_) {
      emit_json("{\"event\":\"done\",\"tracks\":" + std::to_string(n_tracks) +
                ",\"elapsed_sec\":" + json_num(elapsed) +
                ",\"peak_dbfs\":" + json_num(peak_db) +
                ",\"gain_db\":" + json_num(gain_db) +
                ",\"overall_progress\":1.0}");
    }
    return 0;
  }

 private:
  void log(const std::string& s) const {
    if (verbose_ && !progress_json_) std::cerr << s << "\n";
  }

  void emit_json(const std::string& line) const {
    std::cerr << line << "\n" << std::flush;
  }

  static int channels_of(const Track& t) { return t.info.channels; }

  void collect(const fs::path& input) {
    std::vector<fs::path> files;
    if (fs::is_directory(input)) {
      for (const auto& e : fs::directory_iterator(input))
        if (e.is_regular_file() && is_audio_file(e.path())) files.push_back(e.path());
    } else if (fs::is_regular_file(input)) {
      files.push_back(input);
    } else {
      throw std::runtime_error("input not found: " + input.string());
    }
    for (const auto& f : files) {
      Track t;
      t.path = f;
      t.info = probe_track(f);
      t.meta = read_metadata(f);
      tracks_.push_back(std::move(t));
    }
    const bool all_numbered = std::all_of(tracks_.begin(), tracks_.end(), [](const Track& t) { return t.meta.track > 0; });
    std::sort(tracks_.begin(), tracks_.end(), [&](const Track& a, const Track& b) {
      if (all_numbered) {
        if (a.meta.disc != b.meta.disc) return a.meta.disc < b.meta.disc;
        if (a.meta.track != b.meta.track) return a.meta.track < b.meta.track;
      }
      return natural_less(a.path.filename().string(), b.path.filename().string());
    });
  }

  // Maintain rolling left-halo history across consecutive same-rate PCM tracks (up to `max_keep` samples).
  static void append_tail_history(std::vector<std::vector<double>>& history,
                                  const std::vector<std::vector<double>>& cur_tail, std::size_t max_keep) {
    if (max_keep == 0 || cur_tail.empty()) {
      history.clear();
      return;
    }
    const std::size_t C = cur_tail.size();
    if (history.size() != C) history.assign(C, {});
    for (std::size_t c = 0; c < C; ++c) {
      auto& h = history[c];
      const auto& t = cur_tail[c];
      if (t.size() >= max_keep) {
        h.assign(t.end() - static_cast<std::ptrdiff_t>(max_keep), t.end());
      } else {
        h.insert(h.end(), t.begin(), t.end());
        if (h.size() > max_keep) {
          h.erase(h.begin(), h.end() - static_cast<std::ptrdiff_t>(max_keep));
        }
      }
    }
  }

  // Sequentially reads ONLY the leading `need` samples from following same-rate/channel PCM tracks
  // (never decodes full neighbor tracks into RAM).
  void gather_right_stream(std::size_t idx, std::size_t need, int rate, int channels,
                           std::vector<std::vector<double>>& out) const {
    const std::size_t C = static_cast<std::size_t>(std::max(0, channels));
    out.assign(C, {});
    for (auto& v : out) v.reserve(need);
    std::size_t j = idx + 1;
    while (need > 0 && j < tracks_.size()) {
      const Track& nb = tracks_[j];
      if (nb.info.is_dsd || nb.info.rate != rate || nb.info.channels != channels) break;
      AudioStreamReader rd;
      rd.open(nb.path);
      const std::size_t got = rd.append_frames(out, need);
      need -= got;
      ++j;
    }
  }

  Config cfg_;
  bool verbose_;
  bool progress_json_;
  std::vector<Track> tracks_;
};

}  // namespace

int process_album(const Config& cfg, const fs::path& input, const fs::path& output_dir, bool verbose,
                  bool progress_json) {
  AlbumProcessor p(cfg, verbose, progress_json);
  return p.run(input, output_dir);
}

int inspect_album_json(const Config& cfg, const fs::path& input, std::ostream& out) {
  AlbumProcessor p(cfg, false, false);
  return p.inspect_json(input, out);
}

int analyze_album_json(const Config& cfg, const fs::path& input, std::ostream& out) {
  AlbumProcessor p(cfg, false, false);
  return p.analyze_json(input, out);
}

fs::path analyze_album_to_file(const Config& cfg, const fs::path& input, bool skip_existing, bool* skipped_out) {
  AlbumProcessor p(cfg, false, false);
  return p.analyze_to_file(input, skip_existing, skipped_out);
}

}  // namespace up
