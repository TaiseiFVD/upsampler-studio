#include "dsd.h"

#include <wavpack.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "convolution_backend.h"
#include "fir_engine.h"
#include "kernel.h"
#include "upsample.h"
#include "util.h"

namespace up {

namespace {

std::uint64_t le(const std::uint8_t* p, int n) {
  std::uint64_t v = 0;
  for (int i = n - 1; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}
std::uint64_t be(const std::uint8_t* p, int n) {
  std::uint64_t v = 0;
  for (int i = 0; i < n; ++i) v = (v << 8) | p[i];
  return v;
}

std::array<std::uint8_t, 256> make_reverse_table() {
  std::array<std::uint8_t, 256> t{};
  for (int i = 0; i < 256; ++i) {
    std::uint8_t r = 0;
    for (int b = 0; b < 8; ++b)
      if (i & (1 << b)) r |= static_cast<std::uint8_t>(0x80 >> b);
    t[static_cast<std::size_t>(i)] = r;
  }
  return t;
}

std::string lower_ext_dsd(const fs::path& p) {
  std::string e = p.extension().string();
  std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return std::tolower(c); });
  return e;
}

}  // namespace

DsdReader::DsdReader(const fs::path& p) {
  if (lower_ext_dsd(p) == ".wv") {
    open_wavpack(p);
    return;
  }
  f_.open(p, std::ios::binary);
  if (!f_) throw std::runtime_error("cannot open " + p.string());
  char id[4];
  f_.read(id, 4);
  if (!f_) throw std::runtime_error("truncated DSD file: " + p.string());
  if (std::memcmp(id, "DSD ", 4) == 0) {
    dsf_ = true;
    open_dsf();
  } else if (std::memcmp(id, "FRM8", 4) == 0) {
    dsf_ = false;
    open_dff();
  } else if (std::memcmp(id, "wvpk", 4) == 0) {
    f_.close();
    open_wavpack(p);
    return;
  } else {
    throw std::runtime_error("not a DSF/DFF/WavPack-DSD file: " + p.string());
  }
  if (channels_ < 1 || channels_ > 8 || rate_ <= 0)
    throw std::runtime_error("invalid DSD header: " + p.string());
  f_.clear();
  f_.seekg(static_cast<std::streamoff>(data_pos_));
}

DsdReader::~DsdReader() {
  if (wv_) {
    WavpackCloseFile(static_cast<WavpackContext*>(wv_));
    wv_ = nullptr;
  }
}

void DsdReader::open_wavpack(const fs::path& p) {
  char err[128] = {};
  WavpackContext* wpc =
      WavpackOpenFileInput(p.string().c_str(), err, OPEN_WVC | OPEN_DSD_NATIVE | OPEN_FILE_UTF8, 0);
  if (!wpc) {
    throw std::runtime_error(p.string() + ": WavPack open failed: " + std::string(err));
  }
  const int mode = WavpackGetMode(wpc);
  const int qmode = WavpackGetQualifyMode(wpc);
  if (!(qmode & QMODE_DSD_AUDIO)) {
    WavpackCloseFile(wpc);
    throw std::runtime_error(p.string() + ": WavPack file does not contain DSD audio");
  }
  if (!(mode & MODE_LOSSLESS)) {
    WavpackCloseFile(wpc);
    throw std::runtime_error(p.string() + ": lossy WavPack stream is not supported");
  }
  const int ch = WavpackGetNumChannels(wpc);
  const uint32_t byte_rate = WavpackGetSampleRate(wpc);
  const int64_t byte_samples = WavpackGetNumSamples64(wpc);
  if (ch < 1 || ch > 8 || byte_rate == 0 || byte_samples <= 0) {
    WavpackCloseFile(wpc);
    throw std::runtime_error(p.string() + ": invalid WavPack DSD stream parameters");
  }
  wv_ = wpc;
  channels_ = ch;
  rate_ = static_cast<int>(byte_rate) * 8;
  bytes_per_ch_ = static_cast<std::uint64_t>(byte_samples);
  bits_ = bytes_per_ch_ * 8ULL;
  lsb_first_ = false;  // libwavpack always delivers DSD bytes MSB-first
}

void DsdReader::open_dsf() {
  std::uint8_t h[28 + 52 + 12];
  f_.seekg(0);
  f_.read(reinterpret_cast<char*>(h), sizeof h);
  if (!f_) throw std::runtime_error("truncated DSF header");
  const std::uint64_t meta_ptr = le(h + 20, 8);
  if (std::memcmp(h + 28, "fmt ", 4) != 0) throw std::runtime_error("DSF: fmt chunk missing");
  const std::uint8_t* fm = h + 28;
  const std::uint64_t fmt_id = le(fm + 16, 4);
  if (fmt_id != 0) throw std::runtime_error("DSF: unsupported format id (only raw DSD)");
  channels_ = static_cast<int>(le(fm + 24, 4));
  rate_ = static_cast<int>(le(fm + 28, 4));
  const std::uint64_t bps = le(fm + 32, 4);
  lsb_first_ = (bps == 1);
  bits_ = le(fm + 36, 8);
  block_size_ = static_cast<std::uint32_t>(le(fm + 44, 4));
  if (std::memcmp(h + 80, "data", 4) != 0) throw std::runtime_error("DSF: data chunk missing");
  data_pos_ = 92;
  bytes_per_ch_ = (bits_ + 7) / 8;
  if (block_size_ == 0) throw std::runtime_error("DSF: invalid block size");
  if (meta_ptr > 0) {
    f_.clear();
    f_.seekg(0, std::ios::end);
    const std::uint64_t size = static_cast<std::uint64_t>(f_.tellg());
    if (meta_ptr < size) {
      id3_.resize(static_cast<std::size_t>(size - meta_ptr));
      f_.seekg(static_cast<std::streamoff>(meta_ptr));
      f_.read(reinterpret_cast<char*>(id3_.data()), static_cast<std::streamsize>(id3_.size()));
    }
  }
}

void DsdReader::open_dff() {
  std::uint8_t b[12];
  f_.read(reinterpret_cast<char*>(b), 12);  // size(8) + form type(4)
  if (!f_ || std::memcmp(b + 8, "DSD ", 4) != 0) throw std::runtime_error("DFF: bad form type");
  std::uint64_t data_size = 0;
  bool have_data = false;
  while (true) {
    std::uint8_t hd[12];
    f_.read(reinterpret_cast<char*>(hd), 12);
    if (!f_) break;
    const std::uint64_t sz = be(hd + 4, 8);
    const std::streamoff start = f_.tellg();
    if (std::memcmp(hd, "PROP", 4) == 0) {
      char type[4];
      f_.read(type, 4);
      std::streamoff pos = start + 4;
      const std::streamoff end = start + static_cast<std::streamoff>(sz);
      while (pos + 12 <= end) {
        std::uint8_t sh[12];
        f_.seekg(pos);
        f_.read(reinterpret_cast<char*>(sh), 12);
        const std::uint64_t ssz = be(sh + 4, 8);
        std::vector<std::uint8_t> body(static_cast<std::size_t>(std::min<std::uint64_t>(ssz, 1024)));
        f_.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(body.size()));
        if (std::memcmp(sh, "FS  ", 4) == 0 && body.size() >= 4) rate_ = static_cast<int>(be(body.data(), 4));
        if (std::memcmp(sh, "CHNL", 4) == 0 && body.size() >= 2) channels_ = static_cast<int>(be(body.data(), 2));
        if (std::memcmp(sh, "CMPR", 4) == 0 && body.size() >= 4 && std::memcmp(body.data(), "DSD ", 4) != 0)
          throw std::runtime_error("DFF: compressed (DST) streams are not supported");
        pos += 12 + static_cast<std::streamoff>(ssz + (ssz & 1));
      }
    } else if (std::memcmp(hd, "DSD ", 4) == 0) {
      data_pos_ = static_cast<std::uint64_t>(start);
      data_size = sz;
      have_data = true;
    } else if (std::memcmp(hd, "ID3 ", 4) == 0) {
      id3_.resize(static_cast<std::size_t>(sz));
      f_.read(reinterpret_cast<char*>(id3_.data()), static_cast<std::streamsize>(sz));
    }
    f_.clear();
    f_.seekg(start + static_cast<std::streamoff>(sz + (sz & 1)));
  }
  if (!have_data || channels_ < 1) throw std::runtime_error("DFF: missing DSD data / properties");
  bytes_per_ch_ = data_size / static_cast<std::uint64_t>(channels_);
  bits_ = bytes_per_ch_ * 8;
  block_size_ = 0;
}

std::size_t DsdReader::read(std::vector<std::vector<std::uint8_t>>& out, std::size_t max_bytes) {
  static const auto rev = make_reverse_table();
  const std::size_t C = static_cast<std::size_t>(channels_);
  out.assign(C, {});
  if (bytes_done_ >= bytes_per_ch_) return 0;

  if (wv_) {
    const std::size_t want = static_cast<std::size_t>(std::min<std::uint64_t>(max_bytes, bytes_per_ch_ - bytes_done_));
    std::vector<std::int32_t> buf(want * C);
    const std::uint32_t got =
        WavpackUnpackSamples(static_cast<WavpackContext*>(wv_), buf.data(), static_cast<std::uint32_t>(want));
    for (std::size_t c = 0; c < C; ++c) {
      out[c].resize(got);
      for (std::uint32_t i = 0; i < got; ++i) {
        out[c][i] = static_cast<std::uint8_t>(buf[static_cast<std::size_t>(i) * C + c] & 0xFF);
      }
    }
    bytes_done_ += got;
    return got;
  }

  std::size_t got = 0;
  if (dsf_) {
    const std::uint64_t rem_bytes = bytes_per_ch_ - bytes_done_;
    const std::size_t max_blks = std::max<std::size_t>(1, max_bytes / block_size_);
    const std::size_t rem_blks = static_cast<std::size_t>((rem_bytes + block_size_ - 1) / block_size_);
    const std::size_t nblk = std::min(max_blks, rem_blks);
    const std::size_t blk_stride = C * block_size_;
    const std::size_t total_raw = nblk * blk_stride;
    std::vector<std::uint8_t> buf(total_raw);
    std::size_t rd_got = 0;
    if (f_) {
      f_.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(total_raw));
      rd_got = static_cast<std::size_t>(f_.gcount());
    }
    if (rd_got < total_raw) {
      std::memset(buf.data() + rd_got, 0x69, total_raw - rd_got);
    }
    const std::size_t total_take = static_cast<std::size_t>(std::min<std::uint64_t>(nblk * block_size_, rem_bytes));
    for (std::size_t c = 0; c < C; ++c) out[c].resize(total_take);
    std::size_t dst_off = 0;
    for (std::size_t k = 0; k < nblk && dst_off < total_take; ++k) {
      const std::size_t take = std::min<std::size_t>(block_size_, total_take - dst_off);
      const std::uint8_t* blk_base = buf.data() + k * blk_stride;
      for (std::size_t c = 0; c < C; ++c) {
        const std::uint8_t* s = blk_base + c * block_size_;
        std::uint8_t* d = out[c].data() + dst_off;
        if (lsb_first_) {
          for (std::size_t i = 0; i < take; ++i) d[i] = rev[s[i]];
        } else {
          std::memcpy(d, s, take);
        }
      }
      dst_off += take;
    }
    bytes_done_ += total_take;
    got = total_take;
  } else {
    const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(max_bytes, bytes_per_ch_ - bytes_done_));
    std::vector<std::uint8_t> buf(n * C);
    f_.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    for (std::size_t c = 0; c < C; ++c) {
      out[c].resize(n);
      for (std::size_t i = 0; i < n; ++i) out[c][i] = buf[i * C + c];
    }
    bytes_done_ += n;
    got = n;
  }
  return got;
}

// ---------------------------------------------------------------------------------------------

DsdPlan plan_dsd(const Config& cfg, int dsd_rate, std::uint64_t dsd_bits, int channels) {
  DsdPlan p;
  p.precision = parse_precision(cfg.precision);
  p.in_rate = dsd_rate;
  p.channels = channels;
  p.out_rate = target_rate_for(cfg, dsd_rate);
  if (dsd_rate % p.out_rate != 0)
    throw std::runtime_error("DSD rate is not an integer multiple of the target rate");
  const std::size_t D = static_cast<std::size_t>(dsd_rate / p.out_rate);
  if (D < 2 || (D & (D - 1)) != 0)
    throw std::runtime_error("DSD decimation ratio must be a power of two >= 2");
  p.ratio = static_cast<int>(D);

  const double lp = cfg.dsd_lowpass_hz;
  const double Fo = static_cast<double>(p.out_rate);
  if (lp >= 0.5 * Fo) throw std::runtime_error("dsd lowpass_hz must be below the target Nyquist frequency");
  if (2.0 * lp >= Fo) throw std::runtime_error("target rate too low for the DSD low-pass");

  p.out_frames = static_cast<std::size_t>(dsd_bits / D);
  p.final_taps = kaiser_taps(cfg.stopband_db, cfg.dsd_transition_hz / Fo);
  const std::size_t half = static_cast<std::size_t>((p.final_taps - 1) / 2);
  const std::size_t n = p.out_frames;
  const std::size_t n_ext = sat_add(n, sat_mul(2, half));
  const std::size_t C = static_cast<std::size_t>(std::max(channels, 1));

  const std::size_t elem = scalar_bytes(p.precision);
  const std::size_t bpp = bytes_per_fft_point(p.precision);
  const std::size_t pcm_elem = output_storage_bytes_for(cfg);

  // Deterministic FFT sizing (RAM-budget-independent, L = 1 for final DSD LPF)
  const FftChoice fc = choose_fft(n_ext, half, p.precision, /*L=*/1);
  p.chunked = fc.chunked;
  p.nfft = fc.nfft;
  const std::size_t off = sat_mul(2, half);
  p.chunk_out_frames = (p.nfft > off) ? (p.nfft - off) : n;
  p.chunk_count = (n > 0 && p.chunk_out_frames > 0) ? (n + p.chunk_out_frames - 1) / p.chunk_out_frames : 0;

  // Phase 2a constant streaming DSD RAM (independent of track duration!):
  //   raw DSD chunk (256 KiB * C) + rolling FIFO (elem * N_fft * C) + chunk planar T (elem * B_eff * C)
  //   + chunk interleaved output (pcm_elem * B_eff * C) + FFT workspace (bpp * N_fft).
  const std::size_t raw_chunk = sat_mul(std::size_t(1) << 18, C);
  std::size_t dsp_bytes = sat_mul(bpp, p.nfft);
  dsp_bytes = sat_add(dsp_bytes, sat_mul(elem, sat_mul(p.nfft, C)));
  dsp_bytes = sat_add(dsp_bytes, sat_mul(elem, sat_mul(p.chunk_out_frames, C)));
  dsp_bytes = sat_add(dsp_bytes, sat_mul(pcm_elem, sat_mul(p.chunk_out_frames, C)));
  p.estimated_dsp_bytes = dsp_bytes;
  p.estimated_bytes = sat_add(raw_chunk, dsp_bytes);
  return p;
}

// ---------------------------------------------------------------------------------------------

Decimator2::Decimator2(const std::vector<double>& h)
    : h_(h), q_((h.size() - 1) / 2), hist_(h.size() - 1, 0.0), cap_(UINT64_MAX) {
  if ((h.size() - 1) % 4 != 0) throw std::runtime_error("Decimator2: taps must be 4m+1");
}

void Decimator2::push(const double* x, std::size_t n, std::vector<double>& out, int threads) {
  if (n == 0) return;
  const std::size_t N = h_.size();
  const std::size_t m = (N - 1) / 2;
  tmp_.assign(hist_.begin(), hist_.end());
  tmp_.insert(tmp_.end(), x, x + n);
  const double* h = h_.data();

  std::uint64_t t_min = std::max<std::uint64_t>(t_abs_, q_);
  if (t_min & 1u) ++t_min;
  const std::uint64_t t_max = t_abs_ + n - 1;
  if (t_min <= t_max && emitted_ < cap_) {
    const std::uint64_t avail = (t_max - t_min) / 2 + 1;
    const std::size_t cnt = static_cast<std::size_t>(std::min<std::uint64_t>(avail, cap_ - emitted_));
    const std::size_t base_out = out.size();
    out.resize(base_out + cnt);
    const std::size_t i0 = static_cast<std::size_t>(t_min - t_abs_);
    const double* tmp_ptr = tmp_.data();
    double* out_ptr = out.data() + base_out;
    auto run_range = [&](std::size_t b, std::size_t e) {
      for (std::size_t k = b; k < e; ++k) {
        const double* a = tmp_ptr + (i0 + 2 * k);
        double acc = h[m] * a[m];
        for (std::size_t j = 0; j < m; ++j) acc += h[j] * (a[j] + a[N - 1 - j]);
        out_ptr[k] = acc;
      }
    };
    if (threads > 1 && cnt >= 1024) {
      parallel_for(cnt, threads, run_range, 256);
    } else {
      run_range(0, cnt);
    }
    emitted_ += cnt;
  }
  hist_.assign(tmp_.end() - static_cast<std::ptrdiff_t>(N - 1), tmp_.end());
  t_abs_ += n;
}

void Decimator2::flush(std::vector<double>& out) {
  cap_ = t_abs_ / 2;
  std::vector<double> zeros(q_ + 2, 0.0);
  push(zeros.data(), zeros.size(), out, 1);
}

template <class T>
Decimator2T<T>::Decimator2T(const std::vector<T>& h)
    : h_(h), q_((h.size() - 1) / 2), hist_(h.size() - 1, MpTraits<T>::from_double(0.0)), cap_(UINT64_MAX) {
  if ((h.size() - 1) % 4 != 0) throw std::runtime_error("Decimator2T: taps must be 4m+1");
}

template <class T>
void Decimator2T<T>::push(const T* x, std::size_t n, std::vector<T>& out, int threads) {
  if (n == 0) return;
  const std::size_t N = h_.size();
  const std::size_t m = (N - 1) / 2;
  tmp_.assign(hist_.begin(), hist_.end());
  tmp_.insert(tmp_.end(), x, x + n);
  const T* h = h_.data();

  std::uint64_t t_min = std::max<std::uint64_t>(t_abs_, q_);
  if (t_min & 1u) ++t_min;
  const std::uint64_t t_max = t_abs_ + n - 1;
  if (t_min <= t_max && emitted_ < cap_) {
    const std::uint64_t avail = (t_max - t_min) / 2 + 1;
    const std::size_t cnt = static_cast<std::size_t>(std::min<std::uint64_t>(avail, cap_ - emitted_));
    const std::size_t base_out = out.size();
    out.resize(base_out + cnt);
    const std::size_t i0 = static_cast<std::size_t>(t_min - t_abs_);
    const T* tmp_ptr = tmp_.data();
    T* out_ptr = out.data() + base_out;
    auto run_range = [&](std::size_t b, std::size_t e) {
      for (std::size_t k = b; k < e; ++k) {
        const T* a = tmp_ptr + (i0 + 2 * k);
        T acc = h[m] * a[m];
        for (std::size_t j = 0; j < m; ++j) acc += h[j] * (a[j] + a[N - 1 - j]);
        out_ptr[k] = acc;
      }
    };
    if (threads > 1 && cnt >= 512) {
      parallel_for(cnt, threads, run_range, 128);
    } else {
      run_range(0, cnt);
    }
    emitted_ += cnt;
  }
  hist_.assign(tmp_.end() - static_cast<std::ptrdiff_t>(N - 1), tmp_.end());
  t_abs_ += n;
}

template <class T>
void Decimator2T<T>::flush(std::vector<T>& out) {
  cap_ = t_abs_ / 2;
  std::vector<T> zeros(q_ + 2, MpTraits<T>::from_double(0.0));
  push(zeros.data(), zeros.size(), out, 1);
}

namespace {

// Exact 8-bit byte-LUT Stage-0 decimate-by-2 FIR for 1-bit MSB-first DSD streams.
// Precomputes 256-entry signed coefficient sums in full internal precision T for each of the
// 4 even bit-alignment phases {0, 2, 4, 6}, eliminating bit-unpacking and multiplications on
// the 99.999%+ interior samples while using exact scalar zero-padded evaluation at track edges.
template <class T>
class BitDecimator2Lut {
 public:
  explicit BitDecimator2Lut(const std::vector<T>& h)
      : h_(h), n_taps_(h.size()), q_((h.size() - 1) / 2) {
    if ((n_taps_ - 1) % 4 != 0) throw std::runtime_error("BitDecimator2Lut: taps must be 4m+1");
    using MT = MpTraits<T>;
    for (std::size_t phase = 0; phase < 4; ++phase) {
      const std::size_t bit_off = phase * 2;
      const std::size_t ng = (bit_off + n_taps_ + 7) / 8;
      n_groups_[phase] = ng;
      lut_[phase].assign(ng * 256, MT::from_double(0.0));
      for (std::size_t g = 0; g < ng; ++g) {
        T* tbl = lut_[phase].data() + g * 256;
        for (std::size_t bv = 0; bv < 256; ++bv) {
          T acc = MT::from_double(0.0);
          for (std::size_t bit = 0; bit < 8; ++bit) {
            const std::int64_t r =
                static_cast<std::int64_t>(g * 8 + bit) - static_cast<std::int64_t>(bit_off);
            if (r >= 0 && static_cast<std::size_t>(r) < n_taps_) {
              const bool one = ((bv >> (7 - bit)) & 1u) != 0;
              if (one) acc = acc + h_[static_cast<std::size_t>(r)];
              else acc = acc - h_[static_cast<std::size_t>(r)];
            }
          }
          tbl[bv] = acc;
        }
      }
    }
  }

  void push_bytes(const std::uint8_t* bytes, std::size_t n_bytes, std::size_t nbits,
                  std::vector<T>& out, int threads) {
    if (nbits == 0) return;
    buf_.insert(buf_.end(), bytes, bytes + n_bytes);
    total_bits_ += nbits;
    if (total_bits_ <= q_) return;
    const std::uint64_t target_end = (total_bits_ - 1 - q_) / 2 + 1;
    emit_up_to(target_end, out, threads);
    compact_buffer();
  }

  void flush(std::vector<T>& out, int threads) {
    const std::uint64_t target_end = total_bits_ / 2;
    emit_up_to(target_end, out, threads);
    compact_buffer();
  }

 private:
  T eval_edge_scalar(std::int64_t win_lo) const {
    using MT = MpTraits<T>;
    T acc = MT::from_double(0.0);
    const std::uint8_t* bp = buf_.data();
    const std::int64_t total_i = static_cast<std::int64_t>(total_bits_);
    const std::int64_t start_i = static_cast<std::int64_t>(buf_bit_start_);
    for (std::size_t r = 0; r < n_taps_; ++r) {
      const std::int64_t gb = win_lo + static_cast<std::int64_t>(r);
      if (gb < 0 || gb >= total_i) continue;
      const std::size_t rel = static_cast<std::size_t>(gb - start_i);
      const bool one = ((bp[rel >> 3] >> (7 - (rel & 7))) & 1u) != 0;
      if (one) acc = acc + h_[r];
      else acc = acc - h_[r];
    }
    return acc;
  }

  void emit_up_to(std::uint64_t target_end, std::vector<T>& out, int threads) {
    if (target_end <= emitted_) return;
    const std::size_t cnt = static_cast<std::size_t>(target_end - emitted_);
    const std::size_t base_out = out.size();
    out.resize(base_out + cnt);
    const std::uint64_t k0 = emitted_;
    const std::int64_t q_i = static_cast<std::int64_t>(q_);
    const std::int64_t total_i = static_cast<std::int64_t>(total_bits_);
    const std::int64_t start_i = static_cast<std::int64_t>(buf_bit_start_);
    const std::uint8_t* bp = buf_.data();
    T* out_ptr = out.data() + base_out;

    auto run_range = [&](std::size_t b, std::size_t e) {
      for (std::size_t idx = b; idx < e; ++idx) {
        const std::uint64_t k = k0 + idx;
        const std::int64_t win_lo = static_cast<std::int64_t>(2 * k) - q_i;
        const std::int64_t win_hi = static_cast<std::int64_t>(2 * k) + q_i;
        if (win_lo >= 0 && win_hi < total_i) {
          const std::size_t rel_lo = static_cast<std::size_t>(win_lo - start_i);
          const std::size_t base_byte = rel_lo >> 3;
          const std::size_t phase = (rel_lo & 7u) >> 1;
          const std::size_t ng = n_groups_[phase];
          const T* lut_p = lut_[phase].data();
          T acc = lut_p[bp[base_byte]];
          for (std::size_t g = 1; g < ng; ++g) {
            acc = acc + lut_p[g * 256 + bp[base_byte + g]];
          }
          out_ptr[idx] = acc;
        } else {
          out_ptr[idx] = eval_edge_scalar(win_lo);
        }
      }
    };

    if (threads > 1 && cnt >= 1024) {
      parallel_for(cnt, threads, run_range, 256);
    } else {
      run_range(0, cnt);
    }
    emitted_ = target_end;
  }

  void compact_buffer() {
    const std::int64_t next_win_lo = static_cast<std::int64_t>(2 * emitted_) - static_cast<std::int64_t>(q_);
    if (next_win_lo > static_cast<std::int64_t>(buf_bit_start_)) {
      const std::size_t drop_bytes =
          static_cast<std::size_t>(next_win_lo - static_cast<std::int64_t>(buf_bit_start_)) / 8;
      if (drop_bytes > 0) {
        const std::size_t actual = std::min(drop_bytes, buf_.size());
        buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(actual));
        buf_bit_start_ += static_cast<std::uint64_t>(actual) * 8;
      }
    }
  }

  const std::vector<T>& h_;
  std::size_t n_taps_ = 0;
  std::size_t q_ = 0;
  std::array<std::size_t, 4> n_groups_{};
  std::array<std::vector<T>, 4> lut_;
  std::vector<std::uint8_t> buf_;
  std::uint64_t buf_bit_start_ = 0;
  std::uint64_t total_bits_ = 0;
  std::uint64_t emitted_ = 0;
};

}  // namespace

// ---------------------------------------------------------------------------------------------

template <class T>
std::size_t stream_dsd_t(const Config& cfg, const fs::path& path, int target_rate, const ChunkSinkT<T>& sink) {
  using MT = MpTraits<T>;
  DsdReader r(path);
  if (r.rate() % target_rate != 0) throw std::runtime_error("DSD rate is not an integer multiple of the target rate");
  const std::size_t D = static_cast<std::size_t>(r.rate() / target_rate);
  if (D < 2 || (D & (D - 1)) != 0)
    throw std::runtime_error("DSD decimation ratio must be a power of two >= 2");
  int stages = 0;
  while ((std::size_t(1) << stages) < D) ++stages;

  const double A = cfg.stopband_db;
  const double beta = kaiser_beta(A);
  const double lp = cfg.dsd_lowpass_hz;
  const double Fo = target_rate;
  if (lp >= 0.5 * Fo) throw std::runtime_error("dsd lowpass_hz must be below the target Nyquist frequency");
  if (2.0 * lp >= Fo) throw std::runtime_error("target rate too low for the DSD low-pass");

  const Precision prec = std::is_same_v<T, double> ? Precision::Double
                         : (std::is_same_v<T, dd> ? Precision::Dd107
                            : (std::is_same_v<T, fp128> ? Precision::Fp128 : Precision::Fp256));
  const std::size_t C = static_cast<std::size_t>(r.channels());
  const std::size_t total_out = static_cast<std::size_t>(r.bits_per_channel() / D);
  if (C == 0 || total_out == 0) return 0;

  // Build intermediate 2x DPSS halving stages
  std::vector<std::vector<T>> stage_h(static_cast<std::size_t>(stages));
  for (int s = 0; s < stages; ++s) {
    const double Rin = static_cast<double>(r.rate()) / static_cast<double>(std::size_t(1) << s);
    const double Ro = Rin / 2.0;
    const double fp = lp, fs = Ro - lp;
    if (fs <= fp) throw std::runtime_error("target rate too low for the DSD low-pass");
    std::int64_t N = kaiser_taps(A, (fs - fp) / Rin);
    while ((N - 1) % 4 != 0) N += 2;
    KernelSpec ks;
    ks.half = (N - 1) / 2;
    ks.fc = 0.5 * (fp + fs) / Rin;
    ks.beta = beta;
    ks.gain = 1.0;
    if (ks.half <= kDpssAutoMaxHalf) {
      ks.window = WindowType::Dpss;
      ks.dpss_bandwidth = 0.5 * (fs - fp) / Rin;
    }
    stage_h[static_cast<std::size_t>(s)].resize(static_cast<std::size_t>(N));
    if constexpr (std::is_same_v<T, double>) {
      fill_kernel(ks, stage_h[static_cast<std::size_t>(s)].data(), 1);
    } else {
      fill_kernel_t<T>(ks, stage_h[static_cast<std::size_t>(s)].data(), 1);
    }
  }

  // Final steep LPF at target_rate (zero-delay linear phase + DSD reference gain) via OverlapSaveBackend<T>
  KernelSpec final_ks;
  const double fs_edge = lp, fp_edge = lp - cfg.dsd_transition_hz;
  final_ks.half = (kaiser_taps(A, cfg.dsd_transition_hz / Fo) - 1) / 2;
  final_ks.fc = 0.5 * (fs_edge + fp_edge) / Fo;
  final_ks.beta = beta;
  final_ks.gain = db_to_lin(cfg.dsd_gain_db);
  if constexpr (!std::is_same_v<T, double>) {
    final_ks.use_gain_db = true;
    final_ks.gain_db = cfg.dsd_gain_db;
  }
  if (final_ks.half <= kDpssAutoMaxHalf) {
    final_ks.window = WindowType::Dpss;
    final_ks.dpss_bandwidth = 0.5 * cfg.dsd_transition_hz / Fo;
  }
  const std::size_t half = static_cast<std::size_t>(final_ks.half);
  const std::size_t n_ext_total = total_out + 2 * half;
  const FftChoice fc = choose_fft(n_ext_total, half, prec, /*L=*/1);
  OverlapSaveBackend<T> backend(final_ks, /*L=*/1, fc.nfft, cfg.threads);
  const std::size_t b_eff = backend.chunk_out_frames();
  const std::size_t total_chunks = backend.chunk_count(total_out);

  using DecimType = std::conditional_t<std::is_same_v<T, double>, Decimator2, Decimator2T<T>>;
  // Stage 0 uses exact 8-bit byte-LUT 1-bit decimator; stages 1..(stages-1) use parallel Decimator2/Decimator2T.
  std::vector<BitDecimator2Lut<T>> stage0;
  stage0.reserve(C);
  for (std::size_t c = 0; c < C; ++c) stage0.emplace_back(stage_h[0]);

  std::vector<std::vector<DecimType>> chain(C);
  for (auto& c : chain)
    for (int s = 1; s < stages; ++s) c.emplace_back(stage_h[static_cast<std::size_t>(s)]);

  // Rolling FIFO per channel, pre-seeded with `half` leading zeros for zero-delay linear phase
  std::vector<std::vector<T>> fifo(C, std::vector<T>(half, MT::from_double(0.0)));
  std::vector<std::vector<T>> chunk_planar(C, std::vector<T>(b_eff));
  std::size_t emitted = 0;
  std::size_t done_chunks = 0;

  auto drain_ready_chunks = [&](bool final_flush) {
    while (emitted < total_out) {
      const std::size_t remain = total_out - emitted;
      const std::size_t need_out = std::min(b_eff, remain);
      const std::size_t need_in = need_out + 2 * half;
      if (!final_flush && fifo[0].size() < fc.nfft) break;
      if (fifo[0].size() < need_in) {
        if (!final_flush) break;
        for (std::size_t c = 0; c < C; ++c) {
          fifo[c].resize(need_in, MT::from_double(0.0));
        }
      }
      for (std::size_t c = 0; c < C; ++c) {
        backend.process_chunk_mp(fifo[c].data(), fifo[c].size(), /*q0_out=*/0, need_out, chunk_planar[c].data());
        fifo[c].erase(fifo[c].begin(), fifo[c].begin() + static_cast<std::ptrdiff_t>(need_out));
      }
      emitted += need_out;
      ++done_chunks;
      sink(chunk_planar, need_out, done_chunks, total_chunks);
    }
  };

  const int threads = resolve_threads(cfg.threads);
  std::uint64_t bits_left = r.bits_per_channel();
  std::vector<std::vector<std::uint8_t>> raw;
  constexpr std::size_t kChunkBytes = 1 << 18;  // 256 KiB/ch = 2,097,152 bits/ch for full-core time-domain parallelism
  std::vector<T> cur, nxt;
  while (bits_left > 0) {
    const std::size_t n = r.read(raw, kChunkBytes);
    if (n == 0) break;
    const std::size_t nbits = static_cast<std::size_t>(std::min<std::uint64_t>(bits_left, n * 8));
    for (std::size_t c = 0; c < C; ++c) {
      cur.clear();
      stage0[c].push_bytes(raw[c].data(), n, nbits, cur, threads);
      for (int s = 1; s < stages; ++s) {
        nxt.clear();
        chain[c][static_cast<std::size_t>(s - 1)].push(cur.data(), cur.size(), nxt, threads);
        cur.swap(nxt);
      }
      fifo[c].insert(fifo[c].end(), cur.begin(), cur.end());
    }
    bits_left -= nbits;
    drain_ready_chunks(false);
  }

  // Flush decimator stages and append `half` trailing zeros for zero-delay linear phase
  for (std::size_t c = 0; c < C; ++c) {
    {
      std::vector<T> data;
      stage0[c].flush(data, threads);
      for (int j = 1; j < stages; ++j) {
        std::vector<T> next_d;
        chain[c][static_cast<std::size_t>(j - 1)].push(data.data(), data.size(), next_d, threads);
        data.swap(next_d);
      }
      fifo[c].insert(fifo[c].end(), data.begin(), data.end());
    }
    for (int s = 1; s < stages; ++s) {
      std::vector<T> data;
      chain[c][static_cast<std::size_t>(s - 1)].flush(data);
      for (int j = s + 1; j < stages; ++j) {
        std::vector<T> next_d;
        chain[c][static_cast<std::size_t>(j - 1)].push(data.data(), data.size(), next_d, threads);
        data.swap(next_d);
      }
      fifo[c].insert(fifo[c].end(), data.begin(), data.end());
    }
    fifo[c].insert(fifo[c].end(), half, MT::from_double(0.0));
  }
  drain_ready_chunks(true);
  return done_chunks;
}

template std::size_t stream_dsd_t<double>(const Config&, const fs::path&, int, const ChunkSinkT<double>&);
template std::size_t stream_dsd_t<dd>(const Config&, const fs::path&, int, const ChunkSinkT<dd>&);
template std::size_t stream_dsd_t<fp128>(const Config&, const fs::path&, int, const ChunkSinkT<fp128>&);
template std::size_t stream_dsd_t<fp256>(const Config&, const fs::path&, int, const ChunkSinkT<fp256>&);

template <class T>
MpTrack<T> decode_dsd_t(const Config& cfg, const fs::path& path, int target_rate) {
  MpTrack<T> t;
  t.rate = target_rate;
  stream_dsd_t<T>(cfg, path, target_rate,
                  [&](const std::vector<std::vector<T>>& ch, std::size_t cnt, std::size_t, std::size_t) {
                    if (t.ch.empty()) t.ch.resize(ch.size());
                    for (std::size_t c = 0; c < ch.size(); ++c) {
                      t.ch[c].insert(t.ch[c].end(), ch[c].begin(), ch[c].begin() + static_cast<std::ptrdiff_t>(cnt));
                    }
                  });
  return t;
}

template class Decimator2T<dd>;
template class Decimator2T<fp128>;
template class Decimator2T<fp256>;

template MpTrack<dd> decode_dsd_t<dd>(const Config&, const fs::path&, int);
template MpTrack<fp128> decode_dsd_t<fp128>(const Config&, const fs::path&, int);
template MpTrack<fp256> decode_dsd_t<fp256>(const Config&, const fs::path&, int);

PcmTrack decode_dsd(const Config& cfg, const fs::path& path, int target_rate) {
  auto to_pcm = [&]<class T>() -> PcmTrack {
    const MpTrack<T> d = decode_dsd_t<T>(cfg, path, target_rate);
    PcmTrack t;
    t.rate = d.rate;
    t.ch.resize(d.ch.size());
    for (std::size_t c = 0; c < d.ch.size(); ++c) {
      t.ch[c].resize(d.ch[c].size());
      for (std::size_t i = 0; i < d.ch[c].size(); ++i) t.ch[c][i] = MpTraits<T>::to_double(d.ch[c][i]);
    }
    return t;
  };
  switch (parse_precision(cfg.precision)) {
    case Precision::Dd107: return to_pcm.template operator()<dd>();
    case Precision::Fp128: return to_pcm.template operator()<fp128>();
    case Precision::Fp256: return to_pcm.template operator()<fp256>();
    case Precision::Double: break;
  }
  PcmTrack t;
  t.rate = target_rate;
  stream_dsd_t<double>(
      cfg, path, target_rate,
      [&](const std::vector<std::vector<double>>& ch, std::size_t cnt, std::size_t, std::size_t) {
        if (t.ch.empty()) t.ch.resize(ch.size());
        for (std::size_t c = 0; c < ch.size(); ++c) {
          t.ch[c].insert(t.ch[c].end(), ch[c].begin(), ch[c].begin() + static_cast<std::ptrdiff_t>(cnt));
        }
      });
  return t;
}

}  // namespace up
