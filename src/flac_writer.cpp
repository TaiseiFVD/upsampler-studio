#include <FLAC/metadata.h>
#include <FLAC/stream_encoder.h>
#include <sndfile.h>
#include <taglib/attachedpictureframe.h>
#include <taglib/id3v2tag.h>
#include <taglib/tbytevector.h>
#include <taglib/tpropertymap.h>
#include <taglib/wavfile.h>
#include <wavpack.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "streaming_writer.h"
#include "tags.h"
#include "util.h"

namespace up {

namespace {

constexpr std::uint64_t kDefaultRf64ThresholdBytes = 3800ULL * 1024ULL * 1024ULL;  // ~3.8 GiB
std::uint64_t g_rf64_threshold_bytes = kDefaultRf64ThresholdBytes;

void write_wav_tags(const fs::path& path, const Metadata& md, bool is_rf64) {
  if (is_rf64 || (md.fields.empty() && md.pictures.empty())) return;
  try {
    TagLib::RIFF::WAV::File wf(path.string().c_str(), false);
    if (!wf.isValid()) return;
    if (!md.fields.empty()) {
      TagLib::PropertyMap props;
      for (const auto& [k, v] : md.fields) {
        props.insert(TagLib::String(k, TagLib::String::UTF8),
                     TagLib::StringList(TagLib::String(v, TagLib::String::UTF8)));
      }
      wf.setProperties(props);
    }
    if (!md.pictures.empty()) {
      if (auto* tag = wf.ID3v2Tag()) {
        for (const auto& pic : md.pictures) {
          auto* frame = new TagLib::ID3v2::AttachedPictureFrame();
          const std::string mime = pic.mime.empty() ? "image/jpeg" : pic.mime;
          frame->setMimeType(TagLib::String(mime, TagLib::String::UTF8));
          frame->setDescription(TagLib::String(pic.description, TagLib::String::UTF8));
          frame->setType(static_cast<TagLib::ID3v2::AttachedPictureFrame::Type>(pic.type));
          frame->setPicture(TagLib::ByteVector(reinterpret_cast<const char*>(pic.data.data()),
                                               static_cast<unsigned int>(pic.data.size())));
          tag->addFrame(frame);
        }
      }
    }
    wf.save();
  } catch (...) {
    // Non-fatal: keep written WAV audio intact if metadata write fails.
  }
}

struct WvOutState {
  FILE* fp = nullptr;
  std::vector<std::uint8_t> first_block;
  bool ok = true;
};

int wv_block_output(void* id, void* data, int32_t bcount) {
  auto* st = static_cast<WvOutState*>(id);
  if (!st || !st->fp || bcount <= 0) return 0;
  if (st->first_block.empty()) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    st->first_block.assign(p, p + bcount);
  }
  const std::size_t n = std::fwrite(data, 1, static_cast<std::size_t>(bcount), st->fp);
  if (n != static_cast<std::size_t>(bcount)) {
    st->ok = false;
    return 0;
  }
  return 1;
}

std::string vorbis_key_to_ape(const std::string& key) {
  std::string u = key;
  for (char& c : u) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (u == "TITLE") return "Title";
  if (u == "ARTIST") return "Artist";
  if (u == "ALBUM") return "Album";
  if (u == "ALBUMARTIST" || u == "ALBUM ARTIST") return "Album Artist";
  if (u == "TRACKNUMBER" || u == "TRACK") return "Track";
  if (u == "DISCNUMBER" || u == "DISC") return "Disc";
  if (u == "DATE" || u == "YEAR") return "Year";
  if (u == "GENRE") return "Genre";
  if (u == "COMMENT") return "Comment";

  // Sanitize APEv2 key (printable ASCII 0x20..0x7E)
  std::string out;
  out.reserve(key.size());
  for (unsigned char c : key) {
    if (c >= 0x20 && c <= 0x7E) out.push_back(static_cast<char>(c));
  }
  return out.size() >= 2 ? out : std::string{};
}

std::string ext_for_mime(const std::string& mime) {
  std::string m = mime;
  for (char& c : m) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (m.find("png") != std::string::npos) return ".png";
  if (m.find("webp") != std::string::npos) return ".webp";
  if (m.find("bmp") != std::string::npos) return ".bmp";
  if (m.find("gif") != std::string::npos) return ".gif";
  return ".jpg";
}

void append_wavpack_ape_tags(WavpackContext* wpc, const Metadata& md) {
  if (!md.fields.empty()) {
    // Coalesce duplicate APEv2 keys while preserving order.
    std::vector<std::pair<std::string, std::string>> merged;
    for (const auto& [k, v] : md.fields) {
      if (v.empty()) continue;
      const std::string ak = vorbis_key_to_ape(k);
      if (ak.empty()) continue;
      auto it = std::find_if(merged.begin(), merged.end(), [&](const auto& p) {
        if (p.first.size() != ak.size()) return false;
        for (std::size_t i = 0; i < ak.size(); ++i) {
          if (std::tolower(static_cast<unsigned char>(p.first[i])) !=
              std::tolower(static_cast<unsigned char>(ak[i])))
            return false;
        }
        return true;
      });
      if (it == merged.end()) {
        merged.emplace_back(ak, v);
      } else if (it->second != v) {
        it->second += "; " + v;
      }
    }
    for (const auto& [ak, av] : merged) {
      WavpackAppendTagItem(wpc, ak.c_str(), av.data(), static_cast<int>(av.size()));
    }
  }

  if (!md.pictures.empty()) {
    std::set<std::string> used_keys;
    int other_idx = 1;
    for (const auto& pic : md.pictures) {
      if (pic.data.empty()) continue;
      std::string item_key;
      if (pic.type == 4 && !used_keys.count("Cover Art (Back)")) {
        item_key = "Cover Art (Back)";
      } else if ((pic.type == 3 || md.pictures.size() == 1) && !used_keys.count("Cover Art (Front)")) {
        item_key = "Cover Art (Front)";
      } else if (!used_keys.count("Cover Art (Other)")) {
        item_key = "Cover Art (Other)";
      } else {
        item_key = "Cover Art (" + std::to_string(++other_idx) + ")";
      }
      used_keys.insert(item_key);

      const std::string ext = ext_for_mime(pic.mime);
      std::string fname = pic.description.empty() ? ("cover" + ext) : (pic.description + ext);
      for (char& c : fname) {
        if (c == '\0' || c == '/' || c == '\\') c = '_';
      }

      std::vector<char> payload;
      payload.reserve(fname.size() + 1 + pic.data.size());
      payload.insert(payload.end(), fname.begin(), fname.end());
      payload.push_back('\0');
      payload.insert(payload.end(), reinterpret_cast<const char*>(pic.data.data()),
                     reinterpret_cast<const char*>(pic.data.data()) + pic.data.size());

      if (!WavpackAppendBinaryTagItem(wpc, item_key.c_str(), payload.data(),
                                      static_cast<int>(payload.size()))) {
        throw std::runtime_error("WavPack APEv2 binary artwork append failed: " +
                                 std::string(WavpackGetErrorMessage(wpc)));
      }
    }
  }

  if (!md.fields.empty() || !md.pictures.empty()) {
    if (!WavpackWriteTag(wpc)) {
      throw std::runtime_error("WavPack APEv2 tag write failed: " + std::string(WavpackGetErrorMessage(wpc)));
    }
  }
}

std::int32_t default_channel_mask(int channels) {
  if (channels == 1) return 0x4;   // Front Center
  if (channels == 2) return 0x3;   // Front Left + Front Right
  if (channels > 0 && channels <= 18) return (1 << channels) - 1;
  return 0;
}

}  // namespace

void write_flac(const fs::path& path, int rate, int channels, int bits_per_sample,
                const std::int32_t* data, std::uint64_t frames, const Metadata& md) {
  if (bits_per_sample != 24 && bits_per_sample != 32) {
    throw std::runtime_error("write_flac: bits_per_sample must be 24 or 32");
  }
  std::vector<FLAC__StreamMetadata*> blocks;
  auto cleanup = [&] {
    for (auto* b : blocks) FLAC__metadata_object_delete(b);
    blocks.clear();
  };

  FLAC__StreamMetadata* vc = FLAC__metadata_object_new(FLAC__METADATA_TYPE_VORBIS_COMMENT);
  if (!vc) throw std::runtime_error("out of memory");
  blocks.push_back(vc);
  for (const auto& kv : md.fields) {
    FLAC__StreamMetadata_VorbisComment_Entry e;
    if (FLAC__metadata_object_vorbiscomment_entry_from_name_value_pair(&e, kv.first.c_str(), kv.second.c_str()))
      FLAC__metadata_object_vorbiscomment_append_comment(vc, e, false);
  }
  for (const auto& pic : md.pictures) {
    FLAC__StreamMetadata* pm = FLAC__metadata_object_new(FLAC__METADATA_TYPE_PICTURE);
    if (!pm) continue;
    pm->data.picture.type = static_cast<FLAC__StreamMetadata_Picture_Type>(pic.type);
    const std::string mime = pic.mime.empty() ? "image/jpeg" : pic.mime;
    const char* err = nullptr;
    bool ok = FLAC__metadata_object_picture_set_mime_type(pm, const_cast<char*>(mime.c_str()), true) &&
              FLAC__metadata_object_picture_set_description(
                  pm, reinterpret_cast<FLAC__byte*>(const_cast<char*>(pic.description.c_str())), true) &&
              FLAC__metadata_object_picture_set_data(pm, const_cast<FLAC__byte*>(pic.data.data()),
                                                     static_cast<FLAC__uint32>(pic.data.size()), true) &&
              FLAC__format_picture_is_legal(&pm->data.picture, &err);
    if (ok) blocks.push_back(pm);
    else FLAC__metadata_object_delete(pm);
  }

  FLAC__StreamEncoder* enc = FLAC__stream_encoder_new();
  if (!enc) {
    cleanup();
    throw std::runtime_error("cannot create FLAC encoder");
  }
  FLAC__stream_encoder_set_channels(enc, static_cast<unsigned>(channels));
  FLAC__stream_encoder_set_bits_per_sample(enc, static_cast<unsigned>(bits_per_sample));
  FLAC__stream_encoder_set_sample_rate(enc, static_cast<unsigned>(rate));
  FLAC__stream_encoder_set_compression_level(enc, 0);
  // RFC 9639 / libFLAC >= 1.4.0: non-Subset encoding enables sample rates up to FLAC__MAX_SAMPLE_RATE
  // (1,048,575 Hz via 20-bit STREAMINFO, covering 16x 705.6/768 kHz) and 32-bit integer PCM.
  FLAC__stream_encoder_set_streamable_subset(enc, false);
  FLAC__stream_encoder_set_verify(enc, false);
  FLAC__stream_encoder_set_total_samples_estimate(enc, frames);
  FLAC__stream_encoder_set_metadata(enc, blocks.data(), static_cast<unsigned>(blocks.size()));
  const auto st = FLAC__stream_encoder_init_file(enc, path.string().c_str(), nullptr, nullptr);
  if (st != FLAC__STREAM_ENCODER_INIT_STATUS_OK) {
    std::string msg = FLAC__StreamEncoderInitStatusString[st];
    FLAC__stream_encoder_delete(enc);
    cleanup();
    throw std::runtime_error("FLAC encoder init failed: " + msg);
  }
  bool ok = true;
  const std::uint64_t kBlock = 65536;
  static_assert(sizeof(FLAC__int32) == sizeof(std::int32_t));
  for (std::uint64_t off = 0; off < frames && ok; off += kBlock) {
    const unsigned n = static_cast<unsigned>(std::min<std::uint64_t>(kBlock, frames - off));
    ok = FLAC__stream_encoder_process_interleaved(
        enc, reinterpret_cast<const FLAC__int32*>(data) + off * static_cast<std::uint64_t>(channels), n);
  }
  ok = FLAC__stream_encoder_finish(enc) && ok;
  FLAC__stream_encoder_delete(enc);
  cleanup();
  if (!ok) throw std::runtime_error("FLAC encoding failed: " + path.string());
}

void write_wav_int(const fs::path& path, int rate, int channels, int bits_per_sample,
                   const std::int32_t* data, std::uint64_t frames, const Metadata& md) {
  if (bits_per_sample != 24 && bits_per_sample != 32) {
    throw std::runtime_error("write_wav_int: bits_per_sample must be 24 or 32");
  }
  const std::uint64_t data_bytes =
      frames * static_cast<std::uint64_t>(channels) * static_cast<std::uint64_t>(bits_per_sample / 8);
  const bool is_rf64 = data_bytes > g_rf64_threshold_bytes;

  SF_INFO info{};
  info.samplerate = rate;
  info.channels = channels;
  info.format = (is_rf64 ? SF_FORMAT_RF64 : SF_FORMAT_WAV) |
                (bits_per_sample == 24 ? SF_FORMAT_PCM_24 : SF_FORMAT_PCM_32);
  SNDFILE* f = sf_open(path.string().c_str(), SFM_WRITE, &info);
  if (!f) throw std::runtime_error("WAV open failed: " + path.string() + ": " + sf_strerror(nullptr));

  constexpr std::uint64_t kBlock = 65536;
  std::vector<int> shifted;
  if (bits_per_sample == 24) shifted.resize(static_cast<std::size_t>(kBlock) * static_cast<std::size_t>(channels));

  std::uint64_t off = 0;
  bool ok = true;
  while (off < frames && ok) {
    const std::uint64_t n = std::min<std::uint64_t>(kBlock, frames - off);
    const std::size_t total = static_cast<std::size_t>(n) * static_cast<std::size_t>(channels);
    const std::int32_t* src = data + off * static_cast<std::uint64_t>(channels);
    sf_count_t written = 0;
    if (bits_per_sample == 24) {
      // libsndfile sf_writef_int expects 24-bit PCM samples left-aligned in the upper 24 bits of int32.
      for (std::size_t i = 0; i < total; ++i) {
        shifted[i] = static_cast<int>(static_cast<std::uint32_t>(src[i]) << 8);
      }
      written = sf_writef_int(f, shifted.data(), static_cast<sf_count_t>(n));
    } else {
      static_assert(sizeof(int) == sizeof(std::int32_t));
      written = sf_writef_int(f, reinterpret_cast<const int*>(src), static_cast<sf_count_t>(n));
    }
    ok = (written == static_cast<sf_count_t>(n));
    off += n;
  }
  sf_close(f);
  if (!ok) throw std::runtime_error("WAV write failed: " + path.string());
  write_wav_tags(path, md, is_rf64);
}

void write_wav_float(const fs::path& path, int rate, int channels, const float* data,
                     std::uint64_t frames, const Metadata& md) {
  const std::uint64_t data_bytes = frames * static_cast<std::uint64_t>(channels) * sizeof(float);
  const bool is_rf64 = data_bytes > g_rf64_threshold_bytes;

  SF_INFO info{};
  info.samplerate = rate;
  info.channels = channels;
  info.format = (is_rf64 ? SF_FORMAT_RF64 : SF_FORMAT_WAV) | SF_FORMAT_FLOAT;
  SNDFILE* f = sf_open(path.string().c_str(), SFM_WRITE, &info);
  if (!f) throw std::runtime_error("WAV open failed: " + path.string() + ": " + sf_strerror(nullptr));

  constexpr std::uint64_t kBlock = 65536;
  std::uint64_t off = 0;
  bool ok = true;
  while (off < frames && ok) {
    const std::uint64_t n = std::min<std::uint64_t>(kBlock, frames - off);
    const sf_count_t written =
        sf_writef_float(f, data + off * static_cast<std::uint64_t>(channels), static_cast<sf_count_t>(n));
    ok = (written == static_cast<sf_count_t>(n));
    off += n;
  }
  sf_close(f);
  if (!ok) throw std::runtime_error("WAV float write failed: " + path.string());
  write_wav_tags(path, md, is_rf64);
}

void write_wav_double(const fs::path& path, int rate, int channels, const double* data,
                      std::uint64_t frames, const Metadata& md) {
  const std::uint64_t data_bytes = frames * static_cast<std::uint64_t>(channels) * sizeof(double);
  const bool is_rf64 = data_bytes > g_rf64_threshold_bytes;

  SF_INFO info{};
  info.samplerate = rate;
  info.channels = channels;
  info.format = (is_rf64 ? SF_FORMAT_RF64 : SF_FORMAT_WAV) | SF_FORMAT_DOUBLE;
  SNDFILE* f = sf_open(path.string().c_str(), SFM_WRITE, &info);
  if (!f) throw std::runtime_error("WAV open failed: " + path.string() + ": " + sf_strerror(nullptr));

  constexpr std::uint64_t kBlock = 65536;
  std::uint64_t off = 0;
  bool ok = true;
  while (off < frames && ok) {
    const std::uint64_t n = std::min<std::uint64_t>(kBlock, frames - off);
    const sf_count_t written =
        sf_writef_double(f, data + off * static_cast<std::uint64_t>(channels), static_cast<sf_count_t>(n));
    ok = (written == static_cast<sf_count_t>(n));
    off += n;
  }
  sf_close(f);
  if (!ok) throw std::runtime_error("WAV double write failed: " + path.string());
  write_wav_tags(path, md, is_rf64);
}

std::uint64_t get_rf64_threshold_bytes() noexcept { return g_rf64_threshold_bytes; }
void set_rf64_threshold_bytes(std::uint64_t bytes) noexcept {
  g_rf64_threshold_bytes = (bytes == 0) ? kDefaultRf64ThresholdBytes : bytes;
}

void write_wavpack_int(const fs::path& path, int rate, int channels, int bits_per_sample,
                       const std::int32_t* data, std::uint64_t frames, const Metadata& md, int threads) {
  if (bits_per_sample != 24 && bits_per_sample != 32) {
    throw std::runtime_error("write_wavpack_int: bits_per_sample must be 24 or 32");
  }
  WvOutState st;
  st.fp = std::fopen(path.string().c_str(), "wb");
  if (!st.fp) throw std::runtime_error("WavPack open failed: " + path.string());
  auto close_fp = [&] {
    if (st.fp) {
      std::fclose(st.fp);
      st.fp = nullptr;
    }
  };

  std::unique_ptr<WavpackContext, decltype(&WavpackCloseFile)> wpc(
      WavpackOpenFileOutput(wv_block_output, &st, nullptr), &WavpackCloseFile);
  if (!wpc) {
    close_fp();
    throw std::runtime_error("cannot create WavPack encoder");
  }

  WavpackConfig cfg{};
  cfg.sample_rate = rate;
  cfg.num_channels = channels;
  cfg.channel_mask = default_channel_mask(channels);
  cfg.bits_per_sample = bits_per_sample;
  cfg.bytes_per_sample = bits_per_sample / 8;
  cfg.worker_threads = std::clamp(resolve_threads(threads) - 1, 0, 15);
  cfg.flags |= CONFIG_FAST_FLAG;  // -f (lowest lossless compression, fastest encode/decode)
  if (bits_per_sample == 32) cfg.flags |= CONFIG_OPTIMIZE_32BIT;

  const int64_t total_samples = frames > 0 ? static_cast<int64_t>(frames) : -1;
  if (!WavpackSetConfiguration64(wpc.get(), &cfg, total_samples, nullptr) || !WavpackPackInit(wpc.get())) {
    std::string msg = WavpackGetErrorMessage(wpc.get());
    wpc.reset();
    close_fp();
    throw std::runtime_error("WavPack encoder init failed: " + msg);
  }

  constexpr std::uint64_t kBlock = 65536;
  std::vector<std::int32_t> chunk(static_cast<std::size_t>(kBlock) * static_cast<std::size_t>(channels));
  for (std::uint64_t off = 0; off < frames; off += kBlock) {
    const std::uint64_t n = std::min<std::uint64_t>(kBlock, frames - off);
    const std::size_t cnt = static_cast<std::size_t>(n) * static_cast<std::size_t>(channels);
    std::memcpy(chunk.data(), data + off * static_cast<std::uint64_t>(channels), cnt * sizeof(std::int32_t));
    if (!WavpackPackSamples(wpc.get(), chunk.data(), static_cast<uint32_t>(n)) || !st.ok) {
      std::string msg = WavpackGetErrorMessage(wpc.get());
      wpc.reset();
      close_fp();
      throw std::runtime_error("WavPack encode failed: " + msg);
    }
  }

  if (!WavpackFlushSamples(wpc.get()) || !st.ok) {
    std::string msg = WavpackGetErrorMessage(wpc.get());
    wpc.reset();
    close_fp();
    throw std::runtime_error("WavPack flush failed: " + msg);
  }

  try {
    append_wavpack_ape_tags(wpc.get(), md);
  } catch (...) {
    wpc.reset();
    close_fp();
    throw;
  }

  if (frames == 0 && !st.first_block.empty()) {
    WavpackUpdateNumSamples(wpc.get(), st.first_block.data());
    std::fseek(st.fp, 0, SEEK_SET);
    std::fwrite(st.first_block.data(), 1, st.first_block.size(), st.fp);
  }

  wpc.reset();
  close_fp();
  if (!st.ok) throw std::runtime_error("WavPack file write error: " + path.string());
}

void write_wavpack_float(const fs::path& path, int rate, int channels, const float* data,
                         std::uint64_t frames, const Metadata& md, int threads) {
  WvOutState st;
  st.fp = std::fopen(path.string().c_str(), "wb");
  if (!st.fp) throw std::runtime_error("WavPack open failed: " + path.string());
  auto close_fp = [&] {
    if (st.fp) {
      std::fclose(st.fp);
      st.fp = nullptr;
    }
  };

  std::unique_ptr<WavpackContext, decltype(&WavpackCloseFile)> wpc(
      WavpackOpenFileOutput(wv_block_output, &st, nullptr), &WavpackCloseFile);
  if (!wpc) {
    close_fp();
    throw std::runtime_error("cannot create WavPack encoder");
  }

  WavpackConfig cfg{};
  cfg.sample_rate = rate;
  cfg.num_channels = channels;
  cfg.channel_mask = default_channel_mask(channels);
  cfg.bits_per_sample = 32;
  cfg.bytes_per_sample = 4;
  cfg.float_norm_exp = 127;  // IEEE 754 float32 normalized in [-1.0, +1.0]
  cfg.worker_threads = std::clamp(resolve_threads(threads) - 1, 0, 15);
  cfg.flags |= CONFIG_FAST_FLAG;  // -f (lowest lossless compression, fastest encode/decode)

  const int64_t total_samples = frames > 0 ? static_cast<int64_t>(frames) : -1;
  if (!WavpackSetConfiguration64(wpc.get(), &cfg, total_samples, nullptr) || !WavpackPackInit(wpc.get())) {
    std::string msg = WavpackGetErrorMessage(wpc.get());
    wpc.reset();
    close_fp();
    throw std::runtime_error("WavPack float encoder init failed: " + msg);
  }

  constexpr std::uint64_t kBlock = 65536;
  static_assert(sizeof(float) == sizeof(std::int32_t));
  std::vector<std::int32_t> chunk(static_cast<std::size_t>(kBlock) * static_cast<std::size_t>(channels));
  for (std::uint64_t off = 0; off < frames; off += kBlock) {
    const std::uint64_t n = std::min<std::uint64_t>(kBlock, frames - off);
    const std::size_t cnt = static_cast<std::size_t>(n) * static_cast<std::size_t>(channels);
    std::memcpy(chunk.data(), data + off * static_cast<std::uint64_t>(channels), cnt * sizeof(float));
    if (!WavpackPackSamples(wpc.get(), chunk.data(), static_cast<uint32_t>(n)) || !st.ok) {
      std::string msg = WavpackGetErrorMessage(wpc.get());
      wpc.reset();
      close_fp();
      throw std::runtime_error("WavPack float encode failed: " + msg);
    }
  }

  if (!WavpackFlushSamples(wpc.get()) || !st.ok) {
    std::string msg = WavpackGetErrorMessage(wpc.get());
    wpc.reset();
    close_fp();
    throw std::runtime_error("WavPack float flush failed: " + msg);
  }

  try {
    append_wavpack_ape_tags(wpc.get(), md);
  } catch (...) {
    wpc.reset();
    close_fp();
    throw;
  }

  if (frames == 0 && !st.first_block.empty()) {
    WavpackUpdateNumSamples(wpc.get(), st.first_block.data());
    std::fseek(st.fp, 0, SEEK_SET);
    std::fwrite(st.first_block.data(), 1, st.first_block.size(), st.fp);
  }

  wpc.reset();
  close_fp();
  if (!st.ok) throw std::runtime_error("WavPack float file write error: " + path.string());
}

// ------------------------------------------------------------------ StreamingAudioWriter -----

struct StreamingAudioWriter::Impl {
  fs::path final_path;
  fs::path part_path;
  OutputSpec spec;
  Metadata md;
  std::uint64_t total_frames = 0;
  std::uint64_t written_frames = 0;
  bool opened = false;
  bool finalized = false;
  bool is_rf64 = false;

  // FLAC state
  FLAC__StreamEncoder* flac_enc = nullptr;
  std::vector<FLAC__StreamMetadata*> flac_meta;

  // WAV / RF64 state
  SNDFILE* sf = nullptr;
  std::vector<int> wav24_buf;

  // WavPack state
  WvOutState wv_st;
  WavpackContext* wpc = nullptr;
  std::vector<std::int32_t> wv_chunk;

  void cleanup_handles() noexcept {
    if (flac_enc) {
      FLAC__stream_encoder_delete(flac_enc);
      flac_enc = nullptr;
    }
    for (auto* b : flac_meta) FLAC__metadata_object_delete(b);
    flac_meta.clear();
    if (sf) {
      sf_close(sf);
      sf = nullptr;
    }
    if (wpc) {
      WavpackCloseFile(wpc);
      wpc = nullptr;
    }
    if (wv_st.fp) {
      std::fclose(wv_st.fp);
      wv_st.fp = nullptr;
    }
  }
};

StreamingAudioWriter::StreamingAudioWriter() : impl_(std::make_unique<Impl>()) {}
StreamingAudioWriter::~StreamingAudioWriter() { abort(); }

const fs::path& StreamingAudioWriter::part_path() const noexcept { return impl_->part_path; }
bool StreamingAudioWriter::is_open() const noexcept { return impl_->opened && !impl_->finalized; }

void StreamingAudioWriter::abort() noexcept {
  if (!impl_) return;
  impl_->cleanup_handles();
  if (impl_->opened && !impl_->finalized && !impl_->part_path.empty()) {
    std::error_code ec;
    fs::remove(impl_->part_path, ec);
  }
  impl_->opened = false;
}

void StreamingAudioWriter::open(const fs::path& final_path, const OutputSpec& spec, std::uint64_t total_frames,
                                const Metadata& md) {
  abort();
  impl_->final_path = final_path;
  impl_->part_path = final_path;
  impl_->part_path += ".part";
  impl_->spec = spec;
  impl_->md = md;
  impl_->total_frames = total_frames;
  impl_->written_frames = 0;
  impl_->finalized = false;
  impl_->is_rf64 = false;
  impl_->wv_st = WvOutState{};

  if (final_path.has_parent_path()) {
    fs::create_directories(final_path.parent_path());
  }

  try {
    if (spec.format == "flac") {
      if (spec.sample_format != "int" || (spec.bit_depth != 24 && spec.bit_depth != 32)) {
        throw std::runtime_error("StreamingAudioWriter(flac): only 24/32-bit integer is supported");
      }
      FLAC__StreamMetadata* vc = FLAC__metadata_object_new(FLAC__METADATA_TYPE_VORBIS_COMMENT);
      if (!vc) throw std::runtime_error("out of memory");
      impl_->flac_meta.push_back(vc);
      for (const auto& kv : md.fields) {
        FLAC__StreamMetadata_VorbisComment_Entry e;
        if (FLAC__metadata_object_vorbiscomment_entry_from_name_value_pair(&e, kv.first.c_str(), kv.second.c_str()))
          FLAC__metadata_object_vorbiscomment_append_comment(vc, e, false);
      }
      for (const auto& pic : md.pictures) {
        FLAC__StreamMetadata* pm = FLAC__metadata_object_new(FLAC__METADATA_TYPE_PICTURE);
        if (!pm) continue;
        pm->data.picture.type = static_cast<FLAC__StreamMetadata_Picture_Type>(pic.type);
        const std::string mime = pic.mime.empty() ? "image/jpeg" : pic.mime;
        const char* err = nullptr;
        bool ok = FLAC__metadata_object_picture_set_mime_type(pm, const_cast<char*>(mime.c_str()), true) &&
                  FLAC__metadata_object_picture_set_description(
                      pm, reinterpret_cast<FLAC__byte*>(const_cast<char*>(pic.description.c_str())), true) &&
                  FLAC__metadata_object_picture_set_data(pm, const_cast<FLAC__byte*>(pic.data.data()),
                                                         static_cast<FLAC__uint32>(pic.data.size()), true) &&
                  FLAC__format_picture_is_legal(&pm->data.picture, &err);
        if (ok) impl_->flac_meta.push_back(pm);
        else FLAC__metadata_object_delete(pm);
      }
      impl_->flac_enc = FLAC__stream_encoder_new();
      if (!impl_->flac_enc) throw std::runtime_error("cannot create FLAC encoder");
      FLAC__stream_encoder_set_channels(impl_->flac_enc, static_cast<unsigned>(spec.channels));
      FLAC__stream_encoder_set_bits_per_sample(impl_->flac_enc, static_cast<unsigned>(spec.bit_depth));
      FLAC__stream_encoder_set_sample_rate(impl_->flac_enc, static_cast<unsigned>(spec.sample_rate));
      FLAC__stream_encoder_set_compression_level(
          impl_->flac_enc, static_cast<unsigned>(std::clamp(spec.flac_compression_level, 0, 8)));
      FLAC__stream_encoder_set_streamable_subset(impl_->flac_enc, false);
      FLAC__stream_encoder_set_verify(impl_->flac_enc, false);
      FLAC__stream_encoder_set_total_samples_estimate(impl_->flac_enc, total_frames);
      FLAC__stream_encoder_set_metadata(impl_->flac_enc, impl_->flac_meta.data(),
                                        static_cast<unsigned>(impl_->flac_meta.size()));
      const auto st =
          FLAC__stream_encoder_init_file(impl_->flac_enc, impl_->part_path.string().c_str(), nullptr, nullptr);
      if (st != FLAC__STREAM_ENCODER_INIT_STATUS_OK) {
        throw std::runtime_error("FLAC encoder init failed: " + std::string(FLAC__StreamEncoderInitStatusString[st]));
      }
    } else if (spec.format == "wv") {
      impl_->wv_st.fp = std::fopen(impl_->part_path.string().c_str(), "wb");
      if (!impl_->wv_st.fp) throw std::runtime_error("WavPack open failed: " + impl_->part_path.string());
      impl_->wpc = WavpackOpenFileOutput(wv_block_output, &impl_->wv_st, nullptr);
      if (!impl_->wpc) throw std::runtime_error("cannot create WavPack encoder");

      WavpackConfig cfg{};
      cfg.sample_rate = spec.sample_rate;
      cfg.num_channels = spec.channels;
      cfg.channel_mask = default_channel_mask(spec.channels);
      cfg.worker_threads = std::clamp(resolve_threads(spec.threads) - 1, 0, 15);
      cfg.flags |= CONFIG_FAST_FLAG;  // -f (lowest lossless compression, fastest encode/decode)
      if (spec.sample_format == "float") {
        if (spec.bit_depth != 32) throw std::runtime_error("WavPack float only supports 32-bit");
        cfg.bits_per_sample = 32;
        cfg.bytes_per_sample = 4;
        cfg.float_norm_exp = 127;
      } else {
        if (spec.bit_depth != 24 && spec.bit_depth != 32)
          throw std::runtime_error("WavPack int only supports 24/32-bit");
        cfg.bits_per_sample = spec.bit_depth;
        cfg.bytes_per_sample = spec.bit_depth / 8;
        if (spec.bit_depth == 32) cfg.flags |= CONFIG_OPTIMIZE_32BIT;
      }
      const int64_t total_samples = total_frames > 0 ? static_cast<int64_t>(total_frames) : -1;
      if (!WavpackSetConfiguration64(impl_->wpc, &cfg, total_samples, nullptr) || !WavpackPackInit(impl_->wpc)) {
        throw std::runtime_error("WavPack encoder init failed: " + std::string(WavpackGetErrorMessage(impl_->wpc)));
      }
    } else if (spec.format == "wav") {
      const std::uint64_t bps_bytes = static_cast<std::uint64_t>(spec.bit_depth / 8);
      const std::uint64_t data_bytes = total_frames * static_cast<std::uint64_t>(spec.channels) * bps_bytes;
      impl_->is_rf64 = data_bytes > g_rf64_threshold_bytes;
      SF_INFO info{};
      info.samplerate = spec.sample_rate;
      info.channels = spec.channels;
      int sub = SF_FORMAT_PCM_32;
      if (spec.sample_format == "float") {
        sub = (spec.bit_depth == 64) ? SF_FORMAT_DOUBLE : SF_FORMAT_FLOAT;
      } else {
        sub = (spec.bit_depth == 24) ? SF_FORMAT_PCM_24 : SF_FORMAT_PCM_32;
      }
      info.format = (impl_->is_rf64 ? SF_FORMAT_RF64 : SF_FORMAT_WAV) | sub;
      impl_->sf = sf_open(impl_->part_path.string().c_str(), SFM_WRITE, &info);
      if (!impl_->sf) {
        throw std::runtime_error("WAV open failed: " + impl_->part_path.string() + ": " + sf_strerror(nullptr));
      }
    } else {
      throw std::runtime_error("StreamingAudioWriter: unsupported format: " + spec.format);
    }
    impl_->opened = true;
  } catch (...) {
    impl_->opened = true;  // ensure abort() removes any partially created .part file
    abort();
    throw;
  }
}

void StreamingAudioWriter::write_chunk_int(const std::int32_t* interleaved, std::size_t frames) {
  if (!is_open() || frames == 0) return;
  const std::size_t ch = static_cast<std::size_t>(impl_->spec.channels);
  constexpr std::size_t kBlock = 65536;
  if (impl_->spec.format == "flac") {
    for (std::size_t off = 0; off < frames; off += kBlock) {
      const unsigned n = static_cast<unsigned>(std::min(kBlock, frames - off));
      if (!FLAC__stream_encoder_process_interleaved(
              impl_->flac_enc, reinterpret_cast<const FLAC__int32*>(interleaved) + off * ch, n)) {
        throw std::runtime_error("FLAC chunk encoding failed");
      }
    }
  } else if (impl_->spec.format == "wv") {
    for (std::size_t off = 0; off < frames; off += kBlock) {
      const std::size_t n = std::min(kBlock, frames - off);
      const std::size_t cnt = n * ch;
      impl_->wv_chunk.resize(cnt);
      std::memcpy(impl_->wv_chunk.data(), interleaved + off * ch, cnt * sizeof(std::int32_t));
      if (!WavpackPackSamples(impl_->wpc, impl_->wv_chunk.data(), static_cast<uint32_t>(n)) || !impl_->wv_st.ok) {
        throw std::runtime_error("WavPack chunk encode failed: " + std::string(WavpackGetErrorMessage(impl_->wpc)));
      }
    }
  } else {
    for (std::size_t off = 0; off < frames; off += kBlock) {
      const std::size_t n = std::min(kBlock, frames - off);
      const std::size_t cnt = n * ch;
      const std::int32_t* src = interleaved + off * ch;
      sf_count_t written = 0;
      if (impl_->spec.bit_depth == 24) {
        impl_->wav24_buf.resize(cnt);
        for (std::size_t i = 0; i < cnt; ++i) {
          impl_->wav24_buf[i] = static_cast<int>(static_cast<std::uint32_t>(src[i]) << 8);
        }
        written = sf_writef_int(impl_->sf, impl_->wav24_buf.data(), static_cast<sf_count_t>(n));
      } else {
        written = sf_writef_int(impl_->sf, reinterpret_cast<const int*>(src), static_cast<sf_count_t>(n));
      }
      if (written != static_cast<sf_count_t>(n)) throw std::runtime_error("WAV int chunk write failed");
    }
  }
  impl_->written_frames += frames;
}

void StreamingAudioWriter::write_chunk_f32(const float* interleaved, std::size_t frames) {
  if (!is_open() || frames == 0) return;
  const std::size_t ch = static_cast<std::size_t>(impl_->spec.channels);
  constexpr std::size_t kBlock = 65536;
  if (impl_->spec.format == "wv") {
    static_assert(sizeof(float) == sizeof(std::int32_t));
    for (std::size_t off = 0; off < frames; off += kBlock) {
      const std::size_t n = std::min(kBlock, frames - off);
      const std::size_t cnt = n * ch;
      impl_->wv_chunk.resize(cnt);
      std::memcpy(impl_->wv_chunk.data(), interleaved + off * ch, cnt * sizeof(float));
      if (!WavpackPackSamples(impl_->wpc, impl_->wv_chunk.data(), static_cast<uint32_t>(n)) || !impl_->wv_st.ok) {
        throw std::runtime_error("WavPack float chunk encode failed: " +
                                 std::string(WavpackGetErrorMessage(impl_->wpc)));
      }
    }
  } else if (impl_->spec.format == "wav") {
    for (std::size_t off = 0; off < frames; off += kBlock) {
      const std::size_t n = std::min(kBlock, frames - off);
      const sf_count_t written = sf_writef_float(impl_->sf, interleaved + off * ch, static_cast<sf_count_t>(n));
      if (written != static_cast<sf_count_t>(n)) throw std::runtime_error("WAV float chunk write failed");
    }
  } else {
    throw std::runtime_error("StreamingAudioWriter: float32 unsupported for format " + impl_->spec.format);
  }
  impl_->written_frames += frames;
}

void StreamingAudioWriter::write_chunk_f64(const double* interleaved, std::size_t frames) {
  if (!is_open() || frames == 0) return;
  if (impl_->spec.format != "wav") {
    throw std::runtime_error("StreamingAudioWriter: float64 only supported for WAV");
  }
  const std::size_t ch = static_cast<std::size_t>(impl_->spec.channels);
  constexpr std::size_t kBlock = 65536;
  for (std::size_t off = 0; off < frames; off += kBlock) {
    const std::size_t n = std::min(kBlock, frames - off);
    const sf_count_t written = sf_writef_double(impl_->sf, interleaved + off * ch, static_cast<sf_count_t>(n));
    if (written != static_cast<sf_count_t>(n)) throw std::runtime_error("WAV double chunk write failed");
  }
  impl_->written_frames += frames;
}

void StreamingAudioWriter::finalize() {
  if (!is_open()) return;
  try {
    if (impl_->spec.format == "flac") {
      const bool ok = FLAC__stream_encoder_finish(impl_->flac_enc) != 0;
      impl_->cleanup_handles();
      if (!ok) throw std::runtime_error("FLAC finish failed: " + impl_->part_path.string());
    } else if (impl_->spec.format == "wv") {
      if (!WavpackFlushSamples(impl_->wpc) || !impl_->wv_st.ok) {
        throw std::runtime_error("WavPack flush failed: " + std::string(WavpackGetErrorMessage(impl_->wpc)));
      }
      append_wavpack_ape_tags(impl_->wpc, impl_->md);
      if (impl_->total_frames == 0 && !impl_->wv_st.first_block.empty()) {
        WavpackUpdateNumSamples(impl_->wpc, impl_->wv_st.first_block.data());
        std::fseek(impl_->wv_st.fp, 0, SEEK_SET);
        std::fwrite(impl_->wv_st.first_block.data(), 1, impl_->wv_st.first_block.size(), impl_->wv_st.fp);
      }
      impl_->cleanup_handles();
      if (!impl_->wv_st.ok) throw std::runtime_error("WavPack write error: " + impl_->part_path.string());
    } else if (impl_->spec.format == "wav") {
      impl_->cleanup_handles();
      // TagLib::RIFF::WAV::File operates directly on the .part path (no FileRef extension sniffing).
      write_wav_tags(impl_->part_path, impl_->md, impl_->is_rf64);
    }
    fs::rename(impl_->part_path, impl_->final_path);
    impl_->finalized = true;
    impl_->opened = false;
  } catch (...) {
    abort();
    throw;
  }
}

}  // namespace up
