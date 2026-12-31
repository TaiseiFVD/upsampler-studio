#include "fir_engine.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "util.h"

namespace up {

// ------------------------------------------------------------ MpFirEngine (64/107/128/256) --

template <class T>
MpFirEngine<T>::MpFirEngine(const KernelSpec& k, int L, std::size_t n_ext, std::size_t n_out,
                            bool chunked, std::size_t nfft, int threads)
    : spec_(k),
      L_(L),
      n_ext_(n_ext),
      n_out_(n_out),
      chunked_(chunked),
      nfft_(nfft),
      threads_(resolve_threads(threads)),
      fft_(nfft, threads_),
      kern_(fft_.half_complex_size()) {
  using MT = MpTraits<T>;
  const std::size_t M = static_cast<std::size_t>(2 * k.half + 1);
  if (M > nfft_) throw std::runtime_error("MpFirEngine: kernel longer than FFT size");
  if (chunked_ && nfft_ <= static_cast<std::size_t>(2 * k.half))
    throw std::runtime_error("MpFirEngine: FFT size too small for overlap-save");

  static_assert(sizeof(Complex) == 2 * sizeof(T));
  static_assert(alignof(Complex) == alignof(T));
  T* kreal = reinterpret_cast<T*>(fft_.packed_buffer());
  if constexpr (std::is_same_v<T, double>) {
    fill_kernel(spec_, kreal, threads_);
  } else {
    fill_kernel_t<T>(spec_, kreal, threads_);
  }
  if (M < nfft_) {
    parallel_for(nfft_ - M, threads_, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = M + b; i < M + e; ++i) kreal[i] = MT::from_double(0.0);
    });
  }
  fft_.forward_from_packed(kern_.data());

  const T inv_m = MT::from_double(1.0) / MT::from_int64(static_cast<std::int64_t>(nfft_ / 2));
  parallel_for(kern_.size(), threads_, [&](std::size_t b, std::size_t e) {
    for (std::size_t i = b; i < e; ++i) kern_[i] = kern_[i] * inv_m;
  });
}

template <class T>
template <class InT>
void MpFirEngine<T>::fill_packed(const InT* ext, std::size_t n_ext, std::size_t q0) {
  using MT = MpTraits<T>;
  T* buf = reinterpret_cast<T*>(fft_.packed_buffer());
  parallel_for(nfft_, threads_, [&](std::size_t b, std::size_t e) {
    for (std::size_t i = b; i < e; ++i) buf[i] = MT::from_double(0.0);
  });
  const std::size_t L = static_cast<std::size_t>(L_);
  const std::size_t first = (q0 + L - 1) / L;
  const std::size_t last = std::min(n_ext, (q0 + nfft_ + L - 1) / L);
  if (first >= last) return;
  parallel_for(last - first, threads_, [&](std::size_t b, std::size_t e) {
    for (std::size_t i = first + b; i < first + e; ++i) {
      const std::size_t k = i * L;
      if (k >= q0 && k - q0 < nfft_) {
        if constexpr (std::is_same_v<InT, T>) {
          buf[k - q0] = ext[i];
        } else {
          buf[k - q0] = MT::from_double(ext[i]);
        }
      }
    }
  });
}

template <class T>
void MpFirEngine<T>::extract_packed(T* dst, std::size_t off, std::size_t cnt) const {
  const T* buf = reinterpret_cast<const T*>(fft_.packed_buffer());
  parallel_for(cnt, threads_, [&](std::size_t b, std::size_t e) {
    std::copy(buf + off + b, buf + off + e, dst + b);
  });
}

template <class T>
void MpFirEngine<T>::process_block(const double* ext, std::size_t n_ext, std::size_t q0_out, T* out_chunk,
                                   std::size_t cnt) {
  const std::size_t off = static_cast<std::size_t>(2 * spec_.half);
  fill_packed(ext, n_ext, q0_out);
  fft_.convolve_packed(kern_.data());
  extract_packed(out_chunk, off, cnt);
}

template <class T>
void MpFirEngine<T>::process_block_mp(const T* ext, std::size_t n_ext, std::size_t q0_out, T* out_chunk,
                                      std::size_t cnt) {
  const std::size_t off = static_cast<std::size_t>(2 * spec_.half);
  fill_packed(ext, n_ext, q0_out);
  fft_.convolve_packed(kern_.data());
  extract_packed(out_chunk, off, cnt);
}

template <class T>
template <class InT>
void MpFirEngine<T>::run_impl(const InT* ext, T* out, const BlockProgressCb& progress) {
  const std::size_t off = static_cast<std::size_t>(2 * spec_.half);
  chunks_ = 0;
  if (!chunked_) {
    fill_packed(ext, n_ext_, 0);
    fft_.convolve_packed(kern_.data());
    ++chunks_;
    extract_packed(out, off, n_out_);
    if (progress) progress(1, 1);
    return;
  }
  const std::size_t L = static_cast<std::size_t>(std::max(L_, 1));
  const std::size_t V = ((nfft_ - off) / L) * L;
  const std::size_t total = (n_out_ + V - 1) / V;
  for (std::size_t q0 = 0; q0 < n_out_; q0 += V) {
    fill_packed(ext, n_ext_, q0);
    fft_.convolve_packed(kern_.data());
    ++chunks_;
    const std::size_t cnt = std::min(V, n_out_ - q0);
    extract_packed(out + q0, off, cnt);
    if (progress) progress(chunks_, total);
  }
}

template <class T>
void MpFirEngine<T>::run(const double* ext, T* out, const BlockProgressCb& progress) {
  run_impl(ext, out, progress);
}

template <class T>
void MpFirEngine<T>::run_mp(const T* ext, T* out, const BlockProgressCb& progress) {
  run_impl(ext, out, progress);
}

template class MpFirEngine<double>;
template class MpFirEngine<dd>;
template class MpFirEngine<fp128>;
template class MpFirEngine<fp256>;

}  // namespace up
