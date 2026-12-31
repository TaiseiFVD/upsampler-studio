#include "audio_io.h"

#include <FLAC/metadata.h>
#include <FLAC/stream_decoder.h>
#ifdef _WIN32
#define ENABLE_SNDFILE_WINDOWS_PROTOTYPES 1
#include <windows.h>
#endif
#include <sndfile.h>
#include <wavpack.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "dsd.h"

namespace up {

namespace {
SNDFILE* open_sndfile_path(const fs::path& p, int mode, SF_INFO* info) {
#ifdef _WIN32
  return sf_wchar_open(p.c_str(), mode, info);
#else
  return sf_open(p.c_str(), mode, info);
#endif
}

std::string lower_ext(const fs::path& p) {
  std::string e = p.extension().string();
  std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return std::tolower(c); });
  return e;
}

bool is_flac_file(const fs::path& p) { return lower_ext(p) == ".flac"; }

struct FlacDecodeState {
  PcmTrack track;
  std::uint64_t expected_frames = 0;
  std::string error;
};

void flac_meta_cb(const FLAC__StreamDecoder*, const FLAC__StreamMetadata* metadata, void* client_data) {
  if (metadata->type != FLAC__METADATA_TYPE_STREAMINFO) return;
  auto* st = static_cast<FlacDecodeState*>(client_data);
  const auto& si = metadata->data.stream_info;
  st->track.rate = static_cast<int>(si.sample_rate);
  st->expected_frames = si.total_samples;
  st->track.ch.assign(si.channels, {});
  if (si.total_samples > 0) {
    for (auto& v : st->track.ch) v.reserve(static_cast<std::size_t>(si.total_samples));
  }
}

FLAC__StreamDecoderWriteStatus flac_write_cb(const FLAC__StreamDecoder*, const FLAC__Frame* frame,
                                             const FLAC__int32* const buffer[], void* client_data) {
  auto* st = static_cast<FlacDecodeState*>(client_data);
  const unsigned ch = frame->header.channels;
  const unsigned n = frame->header.blocksize;
  const unsigned bps = frame->header.bits_per_sample;
  if (bps < 4 || bps > 32) {
    st->error = "unsupported FLAC bit depth: " + std::to_string(bps);
    return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
  }
  if (st->track.rate == 0) st->track.rate = static_cast<int>(frame->header.sample_rate);
  if (st->track.ch.size() != ch) {
    if (st->track.ch.empty()) {
      st->track.ch.assign(ch, {});
    } else {
      st->error = "FLAC channel count changed mid-stream";
      return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }
  }
  const double scale = std::ldexp(1.0, -(static_cast<int>(bps) - 1));
  for (unsigned c = 0; c < ch; ++c) {
    auto& dst = st->track.ch[c];
    const std::size_t old_size = dst.size();
    dst.resize(old_size + n);
    const FLAC__int32* src = buffer[c];
    for (unsigned i = 0; i < n; ++i) {
      dst[old_size + i] = static_cast<double>(src[i]) * scale;
    }
  }
  return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
}

void flac_error_cb(const FLAC__StreamDecoder*, FLAC__StreamDecoderErrorStatus status, void* client_data) {
  auto* st = static_cast<FlacDecodeState*>(client_data);
  if (st->error.empty()) {
    st->error = FLAC__StreamDecoderErrorStatusString[status];
  }
}

bool probe_flac(const fs::path& p, TrackInfo& out) {
  FLAC__StreamMetadata si{};
  if (!FLAC__metadata_get_streaminfo(p.string().c_str(), &si)) return false;
  if (si.type != FLAC__METADATA_TYPE_STREAMINFO) return false;
  const auto& info = si.data.stream_info;
  if (info.sample_rate == 0 || info.channels == 0) return false;
  out.rate = static_cast<int>(info.sample_rate);
  out.channels = static_cast<int>(info.channels);
  out.frames = static_cast<std::uint64_t>(info.total_samples);
  return out.frames > 0;
}

PcmTrack read_flac_pcm(const fs::path& p) {
  std::unique_ptr<FLAC__StreamDecoder, decltype(&FLAC__stream_decoder_delete)> dec(
      FLAC__stream_decoder_new(), &FLAC__stream_decoder_delete);
  if (!dec) throw std::runtime_error(p.string() + ": failed to create FLAC decoder");

  FlacDecodeState st;
  const auto init = FLAC__stream_decoder_init_file(dec.get(), p.string().c_str(), flac_write_cb,
                                                   flac_meta_cb, flac_error_cb, &st);
  if (init != FLAC__STREAM_DECODER_INIT_STATUS_OK) {
    throw std::runtime_error(p.string() + ": FLAC decoder init failed: " +
                             FLAC__StreamDecoderInitStatusString[init]);
  }
  const bool ok = FLAC__stream_decoder_process_until_end_of_stream(dec.get()) != 0;
  FLAC__stream_decoder_finish(dec.get());
  if (!ok || !st.error.empty()) {
    throw std::runtime_error(p.string() + ": FLAC decode error: " +
                             (st.error.empty() ? "stream decode failed" : st.error));
  }
  if (st.track.rate <= 0 || st.track.ch.empty()) {
    throw std::runtime_error(p.string() + ": empty or invalid FLAC stream");
  }
  return st.track;
}

TrackInfo probe_wavpack(const fs::path& p) {
  char err[128] = {};
  std::unique_ptr<WavpackContext, decltype(&WavpackCloseFile)> wpc(
      WavpackOpenFileInput(p.string().c_str(), err,
                           OPEN_WVC | OPEN_DSD_NATIVE | OPEN_NORMALIZE | OPEN_FILE_UTF8, 0),
      &WavpackCloseFile);
  if (!wpc) {
    throw std::runtime_error(p.string() + ": WavPack open failed: " + std::string(err));
  }
  const int mode = WavpackGetMode(wpc.get());
  if (!(mode & MODE_LOSSLESS)) {
    throw std::runtime_error(p.string() + ": lossy WavPack files (without .wvc correction) are not supported");
  }
  const int qmode = WavpackGetQualifyMode(wpc.get());
  const int ch = WavpackGetNumChannels(wpc.get());
  const uint32_t srate = WavpackGetSampleRate(wpc.get());
  const int64_t nsamples = WavpackGetNumSamples64(wpc.get());
  if (ch <= 0 || srate == 0 || nsamples < 0) {
    throw std::runtime_error(p.string() + ": invalid WavPack stream header");
  }
  TrackInfo t;
  t.path = p;
  t.is_wavpack = true;
  t.channels = ch;
  if (qmode & QMODE_DSD_AUDIO) {
    t.is_dsd = true;
    t.rate = static_cast<int>(srate) * 8;
    t.frames = static_cast<std::uint64_t>(nsamples) * 8ULL;
  } else {
    t.is_dsd = false;
    t.rate = static_cast<int>(srate);
    t.frames = static_cast<std::uint64_t>(nsamples);
  }
  return t;
}

PcmTrack read_wavpack_pcm(const fs::path& p) {
  char err[128] = {};
  const int flags = OPEN_WVC | OPEN_NORMALIZE | OPEN_FILE_UTF8 | (4 << OPEN_THREADS_SHFT);
  std::unique_ptr<WavpackContext, decltype(&WavpackCloseFile)> wpc(
      WavpackOpenFileInput(p.string().c_str(), err, flags, 0), &WavpackCloseFile);
  if (!wpc) {
    throw std::runtime_error(p.string() + ": WavPack open failed: " + std::string(err));
  }
  const int mode = WavpackGetMode(wpc.get());
  if (!(mode & MODE_LOSSLESS)) {
    throw std::runtime_error(p.string() + ": lossy WavPack files (without .wvc correction) are not supported");
  }
  const int qmode = WavpackGetQualifyMode(wpc.get());
  if (qmode & QMODE_DSD_AUDIO) {
    throw std::runtime_error(p.string() + ": WavPack DSD stream must be decoded via DSD decimation pipeline");
  }
  const int ch = WavpackGetNumChannels(wpc.get());
  const uint32_t srate = WavpackGetSampleRate(wpc.get());
  const int bps = WavpackGetBitsPerSample(wpc.get());
  const int64_t total = WavpackGetNumSamples64(wpc.get());
  if (ch <= 0 || srate == 0) {
    throw std::runtime_error(p.string() + ": invalid WavPack PCM stream");
  }
  const bool is_float = (mode & MODE_FLOAT) != 0;
  if (!is_float && (bps < 4 || bps > 32)) {
    throw std::runtime_error(p.string() + ": unsupported WavPack bit depth: " + std::to_string(bps));
  }

  PcmTrack t;
  t.rate = static_cast<int>(srate);
  const std::size_t C = static_cast<std::size_t>(ch);
  t.ch.assign(C, {});
  if (total > 0) {
    for (auto& v : t.ch) v.reserve(static_cast<std::size_t>(total));
  }

  constexpr uint32_t kBlock = 1u << 16;
  std::vector<std::int32_t> buf(static_cast<std::size_t>(kBlock) * C);
  const double int_scale = is_float ? 1.0 : std::ldexp(1.0, -(bps - 1));

  while (true) {
    const uint32_t got = WavpackUnpackSamples(wpc.get(), buf.data(), kBlock);
    if (got == 0) break;
    for (std::size_t c = 0; c < C; ++c) {
      auto& dst = t.ch[c];
      const std::size_t old_sz = dst.size();
      dst.resize(old_sz + got);
      if (is_float) {
        for (uint32_t i = 0; i < got; ++i) {
          float fv = 0.0f;
          std::memcpy(&fv, &buf[static_cast<std::size_t>(i) * C + c], sizeof(float));
          dst[old_sz + i] = static_cast<double>(fv);
        }
      } else {
        for (uint32_t i = 0; i < got; ++i) {
          dst[old_sz + i] = static_cast<double>(buf[static_cast<std::size_t>(i) * C + c]) * int_scale;
        }
      }
    }
  }

  if (WavpackGetNumErrors(wpc.get()) > 0) {
    throw std::runtime_error(p.string() + ": WavPack CRC / decode error encountered");
  }
  return t;
}
}  // namespace

bool is_dsd_file(const fs::path& p) {
  const auto e = lower_ext(p);
  return e == ".dsf" || e == ".dff";
}

bool is_w64_file(const fs::path& p) {
  return lower_ext(p) == ".w64";
}

bool is_wavpack_file(const fs::path& p) {
  return lower_ext(p) == ".wv";
}

bool is_audio_file(const fs::path& p) {
  const auto e = lower_ext(p);
  return e == ".wav" || e == ".flac" || e == ".rf64" || e == ".w64" || e == ".wv" || e == ".mp3" || is_dsd_file(p);
}

TrackInfo probe_track(const fs::path& p) {
  TrackInfo t;
  t.path = p;
  t.is_w64 = is_w64_file(p);
  if (is_wavpack_file(p)) {
    return probe_wavpack(p);
  }
  if (is_dsd_file(p)) {
    DsdReader r(p);
    t.is_dsd = true;
    t.rate = r.rate();
    t.channels = r.channels();
    t.frames = r.bits_per_channel();
    return t;
  }
  if (is_flac_file(p)) {
    if (probe_flac(p, t)) return t;
    // Fallback for FLAC without total_samples in STREAMINFO (e.g. streamed FLAC)
    try {
      const PcmTrack decoded = read_flac_pcm(p);
      t.rate = decoded.rate;
      t.channels = decoded.channels();
      t.frames = static_cast<std::uint64_t>(decoded.frames());
      return t;
    } catch (...) {
      // Fall through to libsndfile (e.g. Ogg-FLAC)
    }
  }
  SF_INFO info{};
  SNDFILE* f = open_sndfile_path(p, SFM_READ, &info);
  if (!f) throw std::runtime_error(p.string() + ": " + sf_strerror(nullptr));
  std::uint64_t nframes = (info.frames > 0 && info.frames != SF_COUNT_MAX)
                              ? static_cast<std::uint64_t>(info.frames)
                              : 0;
  if (nframes == 0 && info.channels > 0) {
    // Fallback for headerless VBR MP3 or unknown-length streams: count decoded frames sequentially.
    constexpr sf_count_t kBlock = 1 << 15;
    std::vector<double> tmp(static_cast<std::size_t>(kBlock) * static_cast<std::size_t>(info.channels));
    while (true) {
      const sf_count_t got = sf_readf_double(f, tmp.data(), kBlock);
      if (got <= 0) break;
      nframes += static_cast<std::uint64_t>(got);
    }
  }
  sf_close(f);
  t.rate = info.samplerate;
  t.channels = info.channels;
  t.frames = nframes;
  return t;
}

PcmTrack read_pcm(const fs::path& p) {
  if (is_wavpack_file(p)) {
    return read_wavpack_pcm(p);
  }
  if (is_flac_file(p)) {
    try {
      return read_flac_pcm(p);
    } catch (const std::exception&) {
      // Fall back to libsndfile only if libsndfile can open it (e.g. Ogg-FLAC)
      SF_INFO probe_info{};
      SNDFILE* pf = open_sndfile_path(p, SFM_READ, &probe_info);
      if (!pf) throw;
      sf_close(pf);
    }
  }
  SF_INFO info{};
  SNDFILE* f = open_sndfile_path(p, SFM_READ, &info);
  if (!f) throw std::runtime_error(p.string() + ": " + sf_strerror(nullptr));
  sf_command(f, SFC_SET_NORM_DOUBLE, nullptr, SF_TRUE);
  PcmTrack t;
  t.rate = info.samplerate;
  const std::size_t C = static_cast<std::size_t>(info.channels);
  t.ch.assign(C, std::vector<double>(static_cast<std::size_t>(info.frames)));
  constexpr sf_count_t kBlock = 1 << 16;
  std::vector<double> buf(static_cast<std::size_t>(kBlock) * C);
  sf_count_t done = 0;
  while (done < info.frames) {
    const sf_count_t got = sf_readf_double(f, buf.data(), std::min<sf_count_t>(kBlock, info.frames - done));
    if (got <= 0) break;
    for (sf_count_t i = 0; i < got; ++i)
      for (std::size_t c = 0; c < C; ++c)
        t.ch[c][static_cast<std::size_t>(done + i)] = buf[static_cast<std::size_t>(i) * C + c];
    done += got;
  }
  sf_close(f);
  if (done < info.frames)
    for (auto& v : t.ch) v.resize(static_cast<std::size_t>(done));
  return t;
}

// ------------------------------------------------------------------ AudioStreamReader --------

struct AudioStreamReader::Impl {
  enum class Kind { None, Flac, WavPack, Sndfile };
  Kind kind = Kind::None;
  fs::path path;
  int rate = 0;
  int channels = 0;
  std::uint64_t total_frames = 0;
  std::uint64_t frames_read = 0;
  bool eof = false;

  // FLAC state
  FLAC__StreamDecoder* flac_dec = nullptr;
  std::vector<std::vector<double>> flac_pending;
  std::size_t flac_pending_pos = 0;
  std::string flac_error;

  // WavPack state
  WavpackContext* wpc = nullptr;
  bool wv_is_float = false;
  double wv_int_scale = 1.0;
  std::vector<std::int32_t> wv_buf;

  // libsndfile state
  SNDFILE* sf = nullptr;
  std::vector<double> sf_buf;

  void close() noexcept {
    if (flac_dec) {
      FLAC__stream_decoder_finish(flac_dec);
      FLAC__stream_decoder_delete(flac_dec);
      flac_dec = nullptr;
    }
    flac_pending.clear();
    flac_pending_pos = 0;
    flac_error.clear();
    if (wpc) {
      WavpackCloseFile(wpc);
      wpc = nullptr;
    }
    wv_buf.clear();
    if (sf) {
      sf_close(sf);
      sf = nullptr;
    }
    sf_buf.clear();
    kind = Kind::None;
    rate = 0;
    channels = 0;
    total_frames = 0;
    frames_read = 0;
    eof = false;
  }

  static void flac_s_meta_cb(const FLAC__StreamDecoder*, const FLAC__StreamMetadata* metadata, void* client_data) {
    if (metadata->type != FLAC__METADATA_TYPE_STREAMINFO) return;
    auto* self = static_cast<Impl*>(client_data);
    const auto& si = metadata->data.stream_info;
    self->rate = static_cast<int>(si.sample_rate);
    self->channels = static_cast<int>(si.channels);
    self->total_frames = static_cast<std::uint64_t>(si.total_samples);
    self->flac_pending.assign(static_cast<std::size_t>(std::max(0, self->channels)), {});
    self->flac_pending_pos = 0;
  }

  static FLAC__StreamDecoderWriteStatus flac_s_write_cb(const FLAC__StreamDecoder*, const FLAC__Frame* frame,
                                                        const FLAC__int32* const buffer[], void* client_data) {
    auto* self = static_cast<Impl*>(client_data);
    const unsigned ch = frame->header.channels;
    const unsigned n = frame->header.blocksize;
    const unsigned bps = frame->header.bits_per_sample;
    if (bps < 4 || bps > 32) {
      self->flac_error = "unsupported FLAC bit depth: " + std::to_string(bps);
      return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }
    if (self->rate == 0) self->rate = static_cast<int>(frame->header.sample_rate);
    if (self->channels == 0) {
      self->channels = static_cast<int>(ch);
      self->flac_pending.assign(ch, {});
      self->flac_pending_pos = 0;
    } else if (static_cast<unsigned>(self->channels) != ch) {
      self->flac_error = "FLAC channel count changed mid-stream";
      return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }
    const double scale = std::ldexp(1.0, -(static_cast<int>(bps) - 1));
    for (unsigned c = 0; c < ch; ++c) {
      auto& dst = self->flac_pending[c];
      const std::size_t old_sz = dst.size();
      dst.resize(old_sz + n);
      const FLAC__int32* src = buffer[c];
      for (unsigned i = 0; i < n; ++i) {
        dst[old_sz + i] = static_cast<double>(src[i]) * scale;
      }
    }
    return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
  }

  static void flac_s_error_cb(const FLAC__StreamDecoder*, FLAC__StreamDecoderErrorStatus status, void* client_data) {
    auto* self = static_cast<Impl*>(client_data);
    if (self->flac_error.empty()) {
      self->flac_error = FLAC__StreamDecoderErrorStatusString[status];
    }
  }

  bool try_open_flac(const fs::path& p) {
    flac_dec = FLAC__stream_decoder_new();
    if (!flac_dec) throw std::runtime_error(p.string() + ": failed to create FLAC decoder");
    const auto init = FLAC__stream_decoder_init_file(flac_dec, p.string().c_str(), flac_s_write_cb, flac_s_meta_cb,
                                                     flac_s_error_cb, this);
    if (init != FLAC__STREAM_DECODER_INIT_STATUS_OK) {
      close();
      return false;
    }
    if (!FLAC__stream_decoder_process_until_end_of_metadata(flac_dec) || !flac_error.empty()) {
      close();
      return false;
    }
    if (rate <= 0 || channels <= 0) {
      // Decode first frame if STREAMINFO was missing
      if (!FLAC__stream_decoder_process_single(flac_dec) || !flac_error.empty() || rate <= 0 || channels <= 0) {
        close();
        return false;
      }
    }
    kind = Kind::Flac;
    return true;
  }

  void open_wavpack(const fs::path& p) {
    char err[128] = {};
    const int flags = OPEN_WVC | OPEN_NORMALIZE | OPEN_FILE_UTF8 | (4 << OPEN_THREADS_SHFT);
    wpc = WavpackOpenFileInput(p.string().c_str(), err, flags, 0);
    if (!wpc) {
      throw std::runtime_error(p.string() + ": WavPack open failed: " + std::string(err));
    }
    const int mode = WavpackGetMode(wpc);
    if (!(mode & MODE_LOSSLESS)) {
      close();
      throw std::runtime_error(p.string() + ": lossy WavPack files (without .wvc correction) are not supported");
    }
    const int qmode = WavpackGetQualifyMode(wpc);
    if (qmode & QMODE_DSD_AUDIO) {
      close();
      throw std::runtime_error(p.string() + ": WavPack DSD stream must be decoded via DSD decimation pipeline");
    }
    channels = WavpackGetNumChannels(wpc);
    rate = static_cast<int>(WavpackGetSampleRate(wpc));
    const int bps = WavpackGetBitsPerSample(wpc);
    const int64_t total = WavpackGetNumSamples64(wpc);
    if (channels <= 0 || rate <= 0) {
      close();
      throw std::runtime_error(p.string() + ": invalid WavPack PCM stream");
    }
    wv_is_float = (mode & MODE_FLOAT) != 0;
    if (!wv_is_float && (bps < 4 || bps > 32)) {
      close();
      throw std::runtime_error(p.string() + ": unsupported WavPack bit depth: " + std::to_string(bps));
    }
    wv_int_scale = wv_is_float ? 1.0 : std::ldexp(1.0, -(bps - 1));
    total_frames = total > 0 ? static_cast<std::uint64_t>(total) : 0;
    kind = Kind::WavPack;
  }

  void open_sndfile(const fs::path& p) {
    SF_INFO info{};
    sf = open_sndfile_path(p, SFM_READ, &info);
    if (!sf) throw std::runtime_error(p.string() + ": " + sf_strerror(nullptr));
    sf_command(sf, SFC_SET_NORM_DOUBLE, nullptr, SF_TRUE);
    rate = info.samplerate;
    channels = info.channels;
    total_frames = info.frames > 0 ? static_cast<std::uint64_t>(info.frames) : 0;
    kind = Kind::Sndfile;
  }
};

AudioStreamReader::AudioStreamReader() : impl_(std::make_unique<Impl>()) {}
AudioStreamReader::~AudioStreamReader() { close(); }
AudioStreamReader::AudioStreamReader(AudioStreamReader&&) noexcept = default;
AudioStreamReader& AudioStreamReader::operator=(AudioStreamReader&&) noexcept = default;

void AudioStreamReader::open(const fs::path& p) {
  close();
  impl_->path = p;
  if (is_wavpack_file(p)) {
    impl_->open_wavpack(p);
    return;
  }
  if (is_flac_file(p)) {
    if (impl_->try_open_flac(p)) return;
    // Fallback to libsndfile (e.g. Ogg-FLAC)
  }
  impl_->open_sndfile(p);
}

void AudioStreamReader::close() noexcept {
  if (impl_) impl_->close();
}

bool AudioStreamReader::is_open() const noexcept { return impl_ && impl_->kind != Impl::Kind::None; }
int AudioStreamReader::rate() const noexcept { return impl_ ? impl_->rate : 0; }
int AudioStreamReader::channels() const noexcept { return impl_ ? impl_->channels : 0; }
std::uint64_t AudioStreamReader::total_frames() const noexcept { return impl_ ? impl_->total_frames : 0; }
std::uint64_t AudioStreamReader::frames_read() const noexcept { return impl_ ? impl_->frames_read : 0; }

std::size_t AudioStreamReader::read_frames(std::vector<std::vector<double>>& dst, std::size_t max_frames) {
  if (!is_open()) return 0;
  const std::size_t C = static_cast<std::size_t>(impl_->channels);
  if (dst.size() != C) dst.assign(C, {});
  else for (auto& v : dst) v.clear();
  return append_frames(dst, max_frames);
}

std::size_t AudioStreamReader::append_frames(std::vector<std::vector<double>>& dst, std::size_t max_frames) {
  if (!is_open() || max_frames == 0 || impl_->eof) return 0;
  const std::size_t C = static_cast<std::size_t>(impl_->channels);
  if (dst.size() != C) dst.resize(C);

  std::size_t appended = 0;
  if (impl_->kind == Impl::Kind::Flac) {
    while (appended < max_frames) {
      const std::size_t avail =
          impl_->flac_pending.empty() ? 0 : (impl_->flac_pending[0].size() - impl_->flac_pending_pos);
      if (avail > 0) {
        const std::size_t take = std::min(avail, max_frames - appended);
        for (std::size_t c = 0; c < C; ++c) {
          auto& d = dst[c];
          const auto& s = impl_->flac_pending[c];
          d.insert(d.end(), s.begin() + static_cast<std::ptrdiff_t>(impl_->flac_pending_pos),
                   s.begin() + static_cast<std::ptrdiff_t>(impl_->flac_pending_pos + take));
        }
        impl_->flac_pending_pos += take;
        appended += take;
        if (impl_->flac_pending_pos >= impl_->flac_pending[0].size()) {
          for (auto& s : impl_->flac_pending) s.clear();
          impl_->flac_pending_pos = 0;
        }
        continue;
      }
      const auto st = FLAC__stream_decoder_get_state(impl_->flac_dec);
      if (st == FLAC__STREAM_DECODER_END_OF_STREAM) {
        impl_->eof = true;
        break;
      }
      const bool ok = FLAC__stream_decoder_process_single(impl_->flac_dec) != 0;
      if (!ok || !impl_->flac_error.empty()) {
        throw std::runtime_error(impl_->path.string() + ": FLAC decode error: " +
                                 (impl_->flac_error.empty() ? "stream decode failed" : impl_->flac_error));
      }
      if (impl_->flac_pending[0].empty() &&
          FLAC__stream_decoder_get_state(impl_->flac_dec) == FLAC__STREAM_DECODER_END_OF_STREAM) {
        impl_->eof = true;
        break;
      }
    }
  } else if (impl_->kind == Impl::Kind::WavPack) {
    constexpr std::size_t kBlock = 1u << 16;
    while (appended < max_frames) {
      const std::size_t ask = std::min(kBlock, max_frames - appended);
      impl_->wv_buf.resize(ask * C);
      const uint32_t got = WavpackUnpackSamples(impl_->wpc, impl_->wv_buf.data(), static_cast<uint32_t>(ask));
      if (got == 0) {
        impl_->eof = true;
        if (WavpackGetNumErrors(impl_->wpc) > 0) {
          throw std::runtime_error(impl_->path.string() + ": WavPack CRC / decode error encountered");
        }
        break;
      }
      for (std::size_t c = 0; c < C; ++c) {
        auto& d = dst[c];
        const std::size_t old_sz = d.size();
        d.resize(old_sz + got);
        if (impl_->wv_is_float) {
          for (uint32_t i = 0; i < got; ++i) {
            float fv = 0.0f;
            std::memcpy(&fv, &impl_->wv_buf[static_cast<std::size_t>(i) * C + c], sizeof(float));
            d[old_sz + i] = static_cast<double>(fv);
          }
        } else {
          for (uint32_t i = 0; i < got; ++i) {
            d[old_sz + i] = static_cast<double>(impl_->wv_buf[static_cast<std::size_t>(i) * C + c]) * impl_->wv_int_scale;
          }
        }
      }
      appended += got;
    }
  } else if (impl_->kind == Impl::Kind::Sndfile) {
    constexpr std::size_t kBlock = 1u << 16;
    while (appended < max_frames) {
      const std::size_t ask = std::min(kBlock, max_frames - appended);
      impl_->sf_buf.resize(ask * C);
      const sf_count_t got = sf_readf_double(impl_->sf, impl_->sf_buf.data(), static_cast<sf_count_t>(ask));
      if (got <= 0) {
        impl_->eof = true;
        break;
      }
      const std::size_t g = static_cast<std::size_t>(got);
      for (std::size_t c = 0; c < C; ++c) {
        auto& d = dst[c];
        const std::size_t old_sz = d.size();
        d.resize(old_sz + g);
        for (std::size_t i = 0; i < g; ++i) {
          d[old_sz + i] = impl_->sf_buf[i * C + c];
        }
      }
      appended += g;
    }
  }

  impl_->frames_read += appended;
  return appended;
}

}  // namespace up
