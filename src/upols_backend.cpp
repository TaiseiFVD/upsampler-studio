#include "upols_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "util.h"

namespace up {

std::size_t choose_upols_partitions(std::size_t R) {
  const std::size_t n_poly = sat_add(sat_mul(2, R), 1);
  std::size_t P = 16;
  if (n_poly / 16 > 524288) P = 32;
  if (n_poly / 32 > 2097152) P = 64;
  return std::max<std::size_t>(1, std::min(P, n_poly));
}

std::size_t upols_fft_size(std::size_t R, std::size_t P, bool /*is_double*/) {
  const std::size_t n_poly = sat_add(sat_mul(2, R), 1);
  const std::size_t p_safe = std::max<std::size_t>(1, std::min(P, n_poly));
  const std::size_t b_in = (n_poly + p_safe - 1) / p_safe;
  const std::size_t min_fft = std::max<std::size_t>(4, sat_mul(2, b_in));
  return next_fast_size_mult4(min_fft);
}

template <class T>
PolyphaseUpolsBackend<T>::PolyphaseUpolsBackend(const KernelSpec& k, int L, std::size_t partitions, int threads)
    : L_(L), threads_(resolve_threads(threads)) {
  if (L_ <= 0) {
    throw std::runtime_error("PolyphaseUpolsBackend: upsampling ratio L must be > 0");
  }
  if (k.half <= 0 || (k.half % L_) != 0) {
    throw std::runtime_error("PolyphaseUpolsBackend: kernel.half must be a positive multiple of L");
  }
  R_ = static_cast<std::size_t>(k.half / L_);
  N_poly_ = 2 * R_ + 1;
  P_ = partitions > 0 ? std::min(partitions, N_poly_) : choose_upols_partitions(R_);
  if (P_ == 0) P_ = 1;
  B_in_ = (N_poly_ + P_ - 1) / P_;
  b_eff_ = B_in_ * static_cast<std::size_t>(L_);
  nfft_in_ = upols_fft_size(R_, P_, std::is_same_v<T, double>);
  nbins_ = nfft_in_ / 2 + 1;

  fft_ = std::make_unique<RealFftT<T>>(nfft_in_, threads_);

  time_buf_.assign(nfft_in_, MpTraits<T>::from_double(0.0));
  acc_spec_.resize(nbins_);
  h_spec_.resize(static_cast<std::size_t>(L_) * P_ * nbins_);

  build_filter_spectra(k);
}

template <class T>
PolyphaseUpolsBackend<T>::~PolyphaseUpolsBackend() = default;

template <class T>
void PolyphaseUpolsBackend<T>::forward_fft(const T* time_in, MpComplex<T>* spec_out) {
  fft_->forward(time_in, spec_out);
}

template <class T>
void PolyphaseUpolsBackend<T>::inverse_fft(const MpComplex<T>* spec_in, T* time_out) {
  fft_->inverse(spec_in, time_out);
}

template <class T>
void PolyphaseUpolsBackend<T>::build_filter_spectra(const KernelSpec& k) {
  using MT = MpTraits<T>;
  const std::int64_t half = k.half;
  const std::size_t M_full = static_cast<std::size_t>(2 * half + 1);
  const std::size_t L = static_cast<std::size_t>(L_);

  // Pre-scale filter spectra so inverse_fft directly produces the normalized convolution output:
  //   RealFftT::inverse is scaled by nfft_in_/2 -> inv_norm = 2 / nfft_in_
  const T inv_norm = MT::from_double(1.0) / MT::from_int64(static_cast<std::int64_t>(nfft_in_ / 2));

  auto finish_partition = [&](std::size_t p, std::size_t part) {
    const T zero = MT::from_double(0.0);
    std::fill(time_buf_.begin() + static_cast<std::ptrdiff_t>(B_in_), time_buf_.end(), zero);
    MpComplex<T>* dst = h_spec_.data() + (p * P_ + part) * nbins_;
    forward_fft(time_buf_.data(), dst);
    parallel_for(nbins_, threads_, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        dst[i].re = dst[i].re * inv_norm;
        dst[i].im = dst[i].im * inv_norm;
      }
    });
  };

  // Small DPSS kernels (half <= 2048): build directly with fill_kernel_t<T> (tiny memory).
  if (k.window == WindowType::Dpss) {
    std::vector<T> full_h(M_full);
    if constexpr (std::is_same_v<T, double>) {
      fill_kernel(k, full_h.data(), threads_);
    } else {
      fill_kernel_t<T>(k, full_h.data(), threads_);
    }
    const T zero = MT::from_double(0.0);
    for (std::size_t p = 0; p < L; ++p) {
      for (std::size_t part = 0; part < P_; ++part) {
        const std::size_t j_base = part * B_in_;
        for (std::size_t t = 0; t < B_in_; ++t) {
          const std::size_t tap_idx = (j_base + t) * L + p;
          time_buf_[t] = (tap_idx < M_full) ? full_h[tap_idx] : zero;
        }
        finish_partition(p, part);
      }
    }
    return;
  }

  // Kaiser window (ultra-long taps): compute on-the-fly with O(1) extra memory (no full 2*M+1 array).
  if constexpr (std::is_same_v<T, double>) {
    const double two_fc = 2.0 * k.fc;
    const double pi = std::acos(-1.0);
    const double i0b = bessel_i0(k.beta);
    const double inv_half = half > 0 ? (1.0 / static_cast<double>(half)) : 0.0;

    auto eval_raw = [&](std::int64_t di) -> double {
      const double d = static_cast<double>(di);
      const double sinc = (di == 0) ? two_fc : (std::sin(pi * two_fc * d) / (pi * d));
      double w = 1.0;
      if (half > 0) {
        const double r = d * inv_half;
        w = bessel_i0(k.beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / i0b;
      }
      return sinc * w;
    };

    // Pass 1: deterministic block-parallel sum matching fill_kernel().
    const std::size_t n_half = static_cast<std::size_t>(half);
    long double sum = eval_raw(0);
    if (n_half > 0) {
      constexpr std::size_t kBlock = 1u << 16;
      const std::size_t n_blk = (n_half + kBlock - 1) / kBlock;
      std::vector<long double> partials(n_blk, 0.0L);
      parallel_for(n_blk, threads_, [&](std::size_t b, std::size_t e) {
        for (std::size_t bi = b; bi < e; ++bi) {
          const std::size_t j0 = bi * kBlock;
          const std::size_t j1 = std::min(n_half, j0 + kBlock);
          long double loc = 0.0L;
          for (std::size_t j = j0; j < j1; ++j) {
            const std::int64_t di = half - static_cast<std::int64_t>(j);
            loc += 2.0L * eval_raw(di);
          }
          partials[bi] = loc;
        }
      }, 1);
      for (long double pv : partials) sum += pv;
    }
    const double target_gain = k.use_gain_db ? db_to_lin(k.gain_db) : k.gain;
    const double scale = static_cast<double>(static_cast<long double>(target_gain) / sum);

    // Pass 2: fill each polyphase partition directly and FFT.
    for (std::size_t p = 0; p < L; ++p) {
      for (std::size_t part = 0; part < P_; ++part) {
        const std::size_t j_base = part * B_in_;
        parallel_for(B_in_, threads_, [&](std::size_t b, std::size_t e) {
          for (std::size_t t = b; t < e; ++t) {
            const std::size_t tap_idx = (j_base + t) * L + p;
            if (tap_idx < M_full) {
              const std::int64_t di = std::llabs(half - static_cast<std::int64_t>(tap_idx));
              time_buf_[t] = eval_raw(di) * scale;
            } else {
              time_buf_[t] = 0.0;
            }
          }
        });
        finish_partition(p, part);
      }
    }
  } else {
    const T beta = MT::from_double(k.beta);
    const T two_fc = MT::from_double(k.fc) * 2.0;
    const T pi = MT::pi();
    const T inv_half = half > 0 ? (MT::from_double(1.0) / MT::from_int64(half)) : MT::from_double(0.0);
    const T i0b = MT::bessel_i0(beta);
    const T zero = MT::from_double(0.0);

    auto eval_raw = [&](std::int64_t di) -> T {
      T sinc;
      if (di == 0) {
        sinc = two_fc;
      } else {
        const T d = MT::from_int64(di);
        sinc = MT::sin_pi(two_fc * d) / (pi * d);
      }
      T w = MT::from_double(1.0);
      if (half > 0) {
        const T r = MT::from_int64(di) * inv_half;
        const T one_m_r2 = MT::from_double(1.0) - r * r;
        const T root = MT::hi(one_m_r2) > 0.0 ? MT::sqrt(one_m_r2) : zero;
        w = MT::bessel_i0(beta * root) / i0b;
      }
      return sinc * w;
    };

    // Pass 1: deterministic block-parallel sum matching fill_kernel_t<T>().
    const std::size_t n_half = static_cast<std::size_t>(half);
    T sum = eval_raw(0);
    if (n_half > 0) {
      constexpr std::size_t kBlock = 1u << 15;
      const std::size_t n_blk = (n_half + kBlock - 1) / kBlock;
      std::vector<T> partials(n_blk, zero);
      parallel_for(n_blk, threads_, [&](std::size_t b, std::size_t e) {
        for (std::size_t bi = b; bi < e; ++bi) {
          const std::size_t j0 = bi * kBlock;
          const std::size_t j1 = std::min(n_half, j0 + kBlock);
          T loc = zero;
          for (std::size_t j = j0; j < j1; ++j) {
            const std::int64_t di = half - static_cast<std::int64_t>(j);
            loc += eval_raw(di) * 2.0;
          }
          partials[bi] = loc;
        }
      }, 1);
      for (const T& pv : partials) sum += pv;
    }
    const T target_gain = k.use_gain_db ? MT::db_to_lin(k.gain_db) : MT::from_double(k.gain);
    const T scale = target_gain / sum;

    // Pass 2: fill each polyphase partition directly and FFT.
    for (std::size_t p = 0; p < L; ++p) {
      for (std::size_t part = 0; part < P_; ++part) {
        const std::size_t j_base = part * B_in_;
        parallel_for(B_in_, threads_, [&](std::size_t b, std::size_t e) {
          for (std::size_t t = b; t < e; ++t) {
            const std::size_t tap_idx = (j_base + t) * L + p;
            if (tap_idx < M_full) {
              const std::int64_t di = std::llabs(half - static_cast<std::int64_t>(tap_idx));
              time_buf_[t] = eval_raw(di) * scale;
            } else {
              time_buf_[t] = zero;
            }
          }
        });
        finish_partition(p, part);
      }
    }
  }
}

template <class T>
void PolyphaseUpolsBackend<T>::ensure_channel(std::size_t channel) {
  if (channel < fdl_.size()) return;
  const std::size_t new_n = channel + 1;
  fdl_.resize(new_n);
  fdl_nonzero_.resize(new_n);
  fdl_head_.resize(new_n, 0);
  fdl_primed_.resize(new_n, false);
  for (std::size_t c = 0; c < new_n; ++c) {
    if (fdl_[c].empty()) {
      fdl_[c].resize(P_ * nbins_);
      fdl_nonzero_[c].assign(P_, 0);
    }
  }
}

template <class T>
void PolyphaseUpolsBackend<T>::reset_state() noexcept {
  std::fill(fdl_head_.begin(), fdl_head_.end(), 0);
  std::fill(fdl_primed_.begin(), fdl_primed_.end(), false);
  for (auto& nz : fdl_nonzero_) std::fill(nz.begin(), nz.end(), 0);
}

template <class T>
template <class InT>
std::size_t PolyphaseUpolsBackend<T>::process_chunk_impl(const InT* ext, std::size_t n_ext, std::size_t q0_out,
                                                         std::size_t n_out_total, T* out_chunk,
                                                         std::size_t channel) {
  using MT = MpTraits<T>;
  if (q0_out >= n_out_total) return 0;
  const std::size_t L = static_cast<std::size_t>(L_);
  if ((q0_out % L) != 0) {
    throw std::runtime_error("PolyphaseUpolsBackend: q0_out must be aligned to L");
  }
  const std::size_t cnt = std::min(b_eff_, n_out_total - q0_out);
  const std::size_t q0_in = q0_out / L;
  const T zero = MT::from_double(0.0);

  ensure_channel(channel);
  auto& fdl_ch = fdl_[channel];
  auto& nz_ch = fdl_nonzero_[channel];
  std::size_t& head = fdl_head_[channel];

  auto read_ext = [&](std::int64_t idx) -> T {
    if (idx < 0 || static_cast<std::size_t>(idx) >= n_ext) return zero;
    if constexpr (std::is_same_v<InT, T>) {
      return ext[static_cast<std::size_t>(idx)];
    } else {
      return MT::from_double(ext[static_cast<std::size_t>(idx)]);
    }
  };

  auto fill_and_fft_slot = [&](std::int64_t start_idx, MpComplex<T>* slot_dst, std::uint8_t& slot_nz) {
    const std::size_t n_copy = 2 * B_in_;
    bool any_nz = false;
    for (std::size_t t = 0; t < n_copy; ++t) {
      const T v = read_ext(start_idx + static_cast<std::int64_t>(t));
      time_buf_[t] = v;
      if (MT::to_double(v) != 0.0) any_nz = true;
    }
    if (!any_nz) {
      slot_nz = 0;
      return;
    }
    std::fill(time_buf_.begin() + static_cast<std::ptrdiff_t>(n_copy), time_buf_.end(), zero);
    forward_fft(time_buf_.data(), slot_dst);
    slot_nz = 1;
  };

  const std::int64_t center_end = static_cast<std::int64_t>(q0_in) + static_cast<std::int64_t>(2 * R_);

  if (!fdl_primed_[channel]) {
    // First chunk of track/stream: prime all P FDL slots from the left halo + first block.
    head = 0;
    for (std::size_t part = 0; part < P_; ++part) {
      const std::int64_t start_idx =
          center_end - static_cast<std::int64_t>((part + 1) * B_in_);
      fill_and_fft_slot(start_idx, fdl_ch.data() + part * nbins_, nz_ch[part]);
    }
    fdl_primed_[channel] = true;
  } else {
    // Sequential chunk: shift FDL ring by 1 and compute only 1 new input FFT.
    head = (head + P_ - 1) % P_;
    const std::int64_t start_idx = center_end - static_cast<std::int64_t>(B_in_);
    fill_and_fft_slot(start_idx, fdl_ch.data() + head * nbins_, nz_ch[head]);
  }

  // Gather active (non-zero) FDL slots in partition order part = 0 .. P_-1.
  struct ActivePart {
    std::size_t part;
    const MpComplex<T>* x_ptr;
  };
  std::vector<ActivePart> active_parts;
  active_parts.reserve(P_);
  for (std::size_t part = 0; part < P_; ++part) {
    const std::size_t slot = (head + part) % P_;
    if (nz_ch[slot]) {
      active_parts.push_back(ActivePart{part, fdl_ch.data() + slot * nbins_});
    }
  }

  if (active_parts.empty()) {
    std::fill(out_chunk, out_chunk + cnt, zero);
    return cnt;
  }

  // For each polyphase branch p = 0 .. L-1: frequency-domain MAC across active partitions, then IFFT.
  for (std::size_t p = 0; p < L; ++p) {
    const MpComplex<T>* h_phase_base = h_spec_.data() + (p * P_) * nbins_;
    parallel_for(nbins_, threads_, [&](std::size_t b, std::size_t e) {
      for (std::size_t bin = b; bin < e; ++bin) {
        T acc_re = zero;
        T acc_im = zero;
        for (const auto& ap : active_parts) {
          const MpComplex<T>& X = ap.x_ptr[bin];
          const MpComplex<T>& H = h_phase_base[ap.part * nbins_ + bin];
          acc_re = acc_re + (X.re * H.re - X.im * H.im);
          acc_im = acc_im + (X.re * H.im + X.im * H.re);
        }
        acc_spec_[bin].re = acc_re;
        acc_spec_[bin].im = acc_im;
      }
    });

    inverse_fft(acc_spec_.data(), time_buf_.data());

    // Valid linear-convolution samples are in time_buf_[B_in_ .. 2*B_in_ - 1].
    const std::size_t max_i = (cnt > p) ? ((cnt - 1 - p) / L + 1) : 0;
    const T* valid = time_buf_.data() + B_in_;
    for (std::size_t i = 0; i < max_i; ++i) {
      out_chunk[i * L + p] = valid[i];
    }
  }

  return cnt;
}

template <class T>
std::size_t PolyphaseUpolsBackend<T>::process_chunk(const double* ext, std::size_t n_ext, std::size_t q0_out,
                                                    std::size_t n_out_total, T* out_chunk, std::size_t channel) {
  return process_chunk_impl<double>(ext, n_ext, q0_out, n_out_total, out_chunk, channel);
}

template <class T>
std::size_t PolyphaseUpolsBackend<T>::process_chunk_mp(const T* ext, std::size_t n_ext, std::size_t q0_out,
                                                       std::size_t n_out_total, T* out_chunk, std::size_t channel) {
  return process_chunk_impl<T>(ext, n_ext, q0_out, n_out_total, out_chunk, channel);
}

template class PolyphaseUpolsBackend<double>;
template class PolyphaseUpolsBackend<dd>;
template class PolyphaseUpolsBackend<fp128>;
template class PolyphaseUpolsBackend<fp256>;

}  // namespace up
