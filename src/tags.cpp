#include <taglib/attachedpictureframe.h>
#include <taglib/fileref.h>
#include <taglib/flacfile.h>
#include <taglib/flacpicture.h>
#include <taglib/id3v2framefactory.h>
#include <taglib/id3v2tag.h>
#include <taglib/mpegfile.h>
#include <taglib/tbytevectorstream.h>
#include <taglib/tfile.h>
#include <taglib/tpropertymap.h>
#include <taglib/wavfile.h>
#include <wavpack.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "audio_io.h"
#include "dsd.h"
#include "tags.h"

namespace up {

namespace {

int parse_int_prefix(const std::string& s) {
  const char* p = s.c_str();
  while (*p && !std::isdigit(static_cast<unsigned char>(*p))) ++p;
  return *p ? std::atoi(p) : 0;
}

std::string to_upper_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string ape_key_to_vorbis(const std::string& key) {
  const std::string u = to_upper_ascii(key);
  if (u == "ALBUM ARTIST" || u == "ALBUMARTIST") return "ALBUMARTIST";
  if (u == "TRACK" || u == "TRACKNUMBER") return "TRACKNUMBER";
  if (u == "DISC" || u == "DISCNUMBER" || u == "MEDIA") return "DISCNUMBER";
  if (u == "YEAR" || u == "DATE") return "DATE";
  return u;
}

std::string sniff_image_mime(const std::uint8_t* data, std::size_t size, const std::string& name_hint) {
  if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) return "image/jpeg";
  if (size >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') return "image/png";
  if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0)
    return "image/webp";
  if (size >= 2 && data[0] == 'B' && data[1] == 'M') return "image/bmp";
  if (size >= 4 && std::memcmp(data, "GIF8", 4) == 0) return "image/gif";
  const std::string low = to_lower_ascii(name_hint);
  if (low.size() >= 4 && low.substr(low.size() - 4) == ".png") return "image/png";
  if (low.size() >= 5 && low.substr(low.size() - 5) == ".webp") return "image/webp";
  if (low.size() >= 4 && low.substr(low.size() - 4) == ".bmp") return "image/bmp";
  if (low.size() >= 4 && low.substr(low.size() - 4) == ".gif") return "image/gif";
  return "image/jpeg";
}

std::string strip_synthetic_cover_name(const std::string& desc) {
  const std::string low = to_lower_ascii(desc);
  if (low == "cover.jpg" || low == "cover.jpeg" || low == "cover.png" ||
      low == "cover.webp" || low == "cover.bmp" || low == "cover.gif") {
    return {};
  }
  for (const char* ext : {".jpeg", ".webp", ".jpg", ".png", ".bmp", ".gif"}) {
    const std::size_t elen = std::strlen(ext);
    if (low.size() > elen && low.compare(low.size() - elen, elen, ext) == 0) {
      return desc.substr(0, desc.size() - elen);
    }
  }
  return desc;
}

Metadata read_wavpack_metadata(const fs::path& p) {
  Metadata md;
  char err[128] = {};
  std::unique_ptr<WavpackContext, decltype(&WavpackCloseFile)> wpc(
      WavpackOpenFileInput(p.string().c_str(), err,
                           OPEN_TAGS | OPEN_DSD_NATIVE | OPEN_FILE_UTF8, 0),
      &WavpackCloseFile);
  if (!wpc) return md;

  const int n_txt = WavpackGetNumTagItems(wpc.get());
  for (int i = 0; i < n_txt; ++i) {
    const int klen = WavpackGetTagItemIndexed(wpc.get(), i, nullptr, 0);
    if (klen <= 0) continue;
    std::string key(static_cast<std::size_t>(klen) + 1, '\0');
    WavpackGetTagItemIndexed(wpc.get(), i, key.data(), klen + 1);
    key.resize(std::strlen(key.c_str()));

    const int vlen = WavpackGetTagItem(wpc.get(), key.c_str(), nullptr, 0);
    if (vlen <= 0) continue;
    std::string val(static_cast<std::size_t>(vlen) + 1, '\0');
    WavpackGetTagItem(wpc.get(), key.c_str(), val.data(), vlen + 1);
    val.resize(std::strlen(val.c_str()));

    // Multi-value APEv2 text items may contain embedded NUL separators; split into individual fields.
    // Note: WavpackGetTagItem copies `vlen` bytes before adding trailing NUL.
    std::string norm_key = ape_key_to_vorbis(key);
    if (norm_key == "TRACKNUMBER" && md.track == 0) md.track = parse_int_prefix(val);
    if (norm_key == "DISCNUMBER" && md.disc == 0) md.disc = parse_int_prefix(val);
    md.fields.emplace_back(std::move(norm_key), std::move(val));
  }

  const int n_bin = WavpackGetNumBinaryTagItems(wpc.get());
  for (int i = 0; i < n_bin; ++i) {
    const int klen = WavpackGetBinaryTagItemIndexed(wpc.get(), i, nullptr, 0);
    if (klen <= 0) continue;
    std::string key(static_cast<std::size_t>(klen) + 1, '\0');
    WavpackGetBinaryTagItemIndexed(wpc.get(), i, key.data(), klen + 1);
    key.resize(std::strlen(key.c_str()));

    const int vlen = WavpackGetBinaryTagItem(wpc.get(), key.c_str(), nullptr, 0);
    if (vlen <= 0) continue;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(vlen));
    if (WavpackGetBinaryTagItem(wpc.get(), key.c_str(), reinterpret_cast<char*>(raw.data()), vlen) != vlen)
      continue;

    const std::string key_low = to_lower_ascii(key);
    if (key_low.find("cover") == std::string::npos && key_low.find("art") == std::string::npos) continue;

    // APEv2 binary cover art format: <null-terminated filename/description>\0<raw image bytes>
    auto nul_it = std::find(raw.begin(), raw.end(), std::uint8_t(0));
    std::string name_part;
    std::size_t img_off = 0;
    if (nul_it != raw.end() && static_cast<std::size_t>(nul_it - raw.begin()) < 512) {
      name_part.assign(reinterpret_cast<const char*>(raw.data()),
                       static_cast<std::size_t>(nul_it - raw.begin()));
      img_off = static_cast<std::size_t>(nul_it - raw.begin()) + 1;
    }
    if (img_off >= raw.size()) continue;

    Picture pic;
    pic.data.assign(raw.begin() + static_cast<std::ptrdiff_t>(img_off), raw.end());
    pic.mime = sniff_image_mime(pic.data.data(), pic.data.size(), name_part);
    pic.description = strip_synthetic_cover_name(name_part);
    if (key_low.find("back") != std::string::npos) {
      pic.type = 4;
    } else if (key_low.find("front") != std::string::npos) {
      pic.type = 3;
    } else {
      pic.type = 0;
    }
    md.pictures.push_back(std::move(pic));
  }
  return md;
}

void extract_fields(TagLib::File& f, Metadata& md) {
  const TagLib::PropertyMap props = f.properties();
  for (auto it = props.begin(); it != props.end(); ++it)
    for (const auto& v : it->second) {
      std::string key = it->first.to8Bit(true), val = v.to8Bit(true);
      if (key == "TRACKNUMBER") md.track = parse_int_prefix(val);
      if (key == "DISCNUMBER") md.disc = parse_int_prefix(val);
      md.fields.emplace_back(std::move(key), std::move(val));
    }
}

void add_id3_pictures(TagLib::ID3v2::Tag* tag, Metadata& md) {
  if (!tag) return;
  const auto& map = tag->frameListMap();
  auto it = map.find("APIC");
  if (it == map.end()) return;
  for (auto* fr : it->second) {
    auto* ap = dynamic_cast<TagLib::ID3v2::AttachedPictureFrame*>(fr);
    if (!ap) continue;
    const TagLib::ByteVector bv = ap->picture();
    if (bv.isEmpty()) continue;
    Picture p;
    p.mime = ap->mimeType().to8Bit(true);
    p.description = ap->description().to8Bit(true);
    p.type = static_cast<int>(ap->type());
    p.data.assign(bv.begin(), bv.end());
    md.pictures.push_back(std::move(p));
  }
}

}  // namespace

Metadata read_metadata(const fs::path& p) {
  Metadata md;
  try {
    std::string ext = p.extension().string();
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".w64") {
      // TagLib does not support Sony Wave64 (.w64); tag inheritance is skipped by specification.
      return md;
    }
    if (ext == ".wv") {
      return read_wavpack_metadata(p);
    }
    if (is_dsd_file(p)) {
      DsdReader r(p);
      if (r.id3().empty()) return md;
      TagLib::ByteVector bv(reinterpret_cast<const char*>(r.id3().data()),
                            static_cast<unsigned int>(r.id3().size()));
      TagLib::ByteVectorStream stream(bv);
      TagLib::MPEG::File f(&stream, TagLib::ID3v2::FrameFactory::instance(), false);
      if (!f.isValid()) return md;
      extract_fields(f, md);
      add_id3_pictures(f.ID3v2Tag(false), md);
      return md;
    }
    if (ext == ".flac") {
      TagLib::FLAC::File flacf(p.c_str(), false);
      if (!flacf.isValid()) return md;
      auto* flac = &flacf;
      for (auto* pic : flac->pictureList()) {
        Picture q;
        q.mime = pic->mimeType().to8Bit(true);
        q.description = pic->description().to8Bit(true);
        q.type = static_cast<int>(pic->type());
        { const TagLib::ByteVector bv = pic->data(); q.data.assign(bv.begin(), bv.end()); }
        md.pictures.push_back(std::move(q));
      }
      extract_fields(flacf, md);
      return md;
    }
    if (ext == ".mp3") {
      TagLib::MPEG::File mp3f(p.c_str(), false);
      if (!mp3f.isValid()) return md;
      extract_fields(mp3f, md);
      add_id3_pictures(mp3f.ID3v2Tag(false), md);
      return md;
    }
    TagLib::FileRef ref(p.c_str(), false);
    if (ref.isNull() || !ref.file()) return md;
    extract_fields(*ref.file(), md);
    if (auto* flac = dynamic_cast<TagLib::FLAC::File*>(ref.file())) {
      for (auto* pic : flac->pictureList()) {
        Picture q;
        q.mime = pic->mimeType().to8Bit(true);
        q.description = pic->description().to8Bit(true);
        q.type = static_cast<int>(pic->type());
        { const TagLib::ByteVector bv = pic->data(); q.data.assign(bv.begin(), bv.end()); }
        md.pictures.push_back(std::move(q));
      }
    } else if (auto* wav = dynamic_cast<TagLib::RIFF::WAV::File*>(ref.file())) {
      if (wav->hasID3v2Tag()) add_id3_pictures(wav->ID3v2Tag(), md);
    }
  } catch (...) {
  }
  return md;
}

}  // namespace up
