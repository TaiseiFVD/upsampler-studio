#include "dd_fft.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "util.h"

namespace up {

namespace {

template <class T>
struct RadixConstsT {
  T sqrt3_2;
  T c5_1, c5_2, s5_1, s5_2;

  RadixConstsT() {
    using MT = MpTraits<T>;
    sqrt3_2 = MT::sqrt(MT::from_double(3.0)) * 0.5;
    const T s5 = MT::sqrt(MT::from_double(5.0));
    c5_1 = (s5 - 1.0) * 0.25;
    c5_2 = -(s5 + 1.0) * 0.25;
    s5_1 = MT::sqrt(MT::from_double(10.0) + s5 * 2.0) * 0.25;
    s5_2 = MT::sqrt(MT::from_double(10.0) - s5 * 2.0) * 0.25;
  }
};

template <class T>
const RadixConstsT<T>& radix_consts() {
  static const RadixConstsT<T> rc;
  return rc;
}

template <class T>
inline MpComplex<T> mul_neg_i(const MpComplex<T>& z) noexcept {
  return {z.im, -z.re};
}

template <class T>
inline MpComplex<T> mul_pos_i(const MpComplex<T>& z) noexcept {
  return {-z.im, z.re};
}

}  // namespace

template <class T>
RealFftT<T>::RealFftT(std::size_t nfft, int threads)
    : nfft_(nfft), m_(nfft / 2), q_(nfft / 4), threads_(resolve_threads(threads)) {
  using MT = MpTraits<T>;
  if (nfft_ < 4 || (nfft_ % 4) != 0) {
    throw std::runtime_error("RealFftT: nfft must be a multiple of 4 (got " + std::to_string(nfft_) + ")");
  }
  std::size_t rem = m_;
  while (rem % 4 == 0) {
    factors_.push_back(4);
    rem /= 4;
  }
  while (rem % 2 == 0) {
    factors_.push_back(2);
    rem /= 2;
  }
  while (rem % 3 == 0) {
    factors_.push_back(3);
    rem /= 3;
  }
  while (rem % 5 == 0) {
    factors_.push_back(5);
    rem /= 5;
  }
  if (rem != 1) {
    throw std::runtime_error("RealFftT: nfft/2 must be 2^a * 3^b * 5^c (got nfft=" + std::to_string(nfft_) + ")");
  }

  // Ensure radix constants and pi/ln tables are initialized before parallel regions.
  (void)radix_consts<T>();
  (void)MT::pi();

  // Quarter-circle twiddle table: W[k] = exp(-i * 2*pi*k / nfft_) for k in [0, q_].
  tw_.resize(q_ + 1);
  const T inv_half_n = MT::from_double(1.0) / MT::from_int64(static_cast<std::int64_t>(m_));
  parallel_for(q_ + 1, threads_, [&](std::size_t b, std::size_t e) {
    for (std::size_t k = b; k < e; ++k) {
      const T u = MT::from_int64(static_cast<std::int64_t>(k)) * inv_half_n;
      T s, c;
      MT::sincos_pi(u, s, c);
      tw_[k] = {c, -s};
    }
  });

  buf_a_.resize(m_);
  buf_b_.resize(m_);
}

template <class T>
inline typename RealFftT<T>::Complex RealFftT<T>::twiddle(std::size_t p) const noexcept {
  const std::size_t quad = p / q_;
  const std::size_t r = p - quad * q_;
  const Complex w = tw_[r];
  switch (quad & 3u) {
    case 0: return w;
    case 1: return {w.im, -w.re};
    case 2: return {-w.re, -w.im};
    default: return {-w.im, w.re};
  }
}

template <class T>
inline typename RealFftT<T>::Complex RealFftT<T>::twiddle_inv(std::size_t p) const noexcept {
  const Complex w = twiddle(p);
  return {w.re, -w.im};
}

template <class T>
void RealFftT<T>::cfft(Complex* in, Complex* out, bool inverse) {
  const auto& rc = radix_consts<T>();
  std::size_t m = 1;
  Complex* src = in;
  Complex* dst = out;

  for (int r : factors_) {
    const std::size_t q = m_ / (static_cast<std::size_t>(r) * m);
    const std::size_t tw_step = 2 * q;

    auto run_range_k = [&](std::size_t kb, std::size_t ke) {
      if (r == 2) {
        for (std::size_t k = kb; k < ke; ++k) {
          const Complex* in0 = src + k * m;
          const Complex* in1 = src + (q + k) * m;
          Complex* out0 = dst + (k * 2) * m;
          Complex* out1 = dst + (k * 2 + 1) * m;
          for (std::size_t j = 0; j < m; ++j) {
            const Complex a0 = in0[j];
            const Complex w = inverse ? twiddle_inv(tw_step * j) : twiddle(tw_step * j);
            const Complex b1 = in1[j] * w;
            out0[j] = a0 + b1;
            out1[j] = a0 - b1;
          }
        }
      } else if (r == 4) {
        for (std::size_t k = kb; k < ke; ++k) {
          const Complex* in0 = src + k * m;
          const Complex* in1 = src + (q + k) * m;
          const Complex* in2 = src + (2 * q + k) * m;
          const Complex* in3 = src + (3 * q + k) * m;
          Complex* out0 = dst + (k * 4) * m;
          Complex* out1 = dst + (k * 4 + 1) * m;
          Complex* out2 = dst + (k * 4 + 2) * m;
          Complex* out3 = dst + (k * 4 + 3) * m;
          for (std::size_t j = 0; j < m; ++j) {
            const std::size_t p1 = tw_step * j;
            const Complex w1 = inverse ? twiddle_inv(p1) : twiddle(p1);
            const Complex w2 = inverse ? twiddle_inv(p1 * 2) : twiddle(p1 * 2);
            const Complex w3 = inverse ? twiddle_inv(p1 * 3) : twiddle(p1 * 3);
            const Complex b0 = in0[j];
            const Complex b1 = in1[j] * w1;
            const Complex b2 = in2[j] * w2;
            const Complex b3 = in3[j] * w3;
            const Complex t0 = b0 + b2;
            const Complex t1 = b0 - b2;
            const Complex t2 = b1 + b3;
            const Complex t3 = b1 - b3;
            const Complex t3r = inverse ? mul_pos_i(t3) : mul_neg_i(t3);
            out0[j] = t0 + t2;
            out2[j] = t0 - t2;
            out1[j] = t1 + t3r;
            out3[j] = t1 - t3r;
          }
        }
      } else if (r == 3) {
        for (std::size_t k = kb; k < ke; ++k) {
          const Complex* in0 = src + k * m;
          const Complex* in1 = src + (q + k) * m;
          const Complex* in2 = src + (2 * q + k) * m;
          Complex* out0 = dst + (k * 3) * m;
          Complex* out1 = dst + (k * 3 + 1) * m;
          Complex* out2 = dst + (k * 3 + 2) * m;
          for (std::size_t j = 0; j < m; ++j) {
            const std::size_t p1 = tw_step * j;
            const Complex w1 = inverse ? twiddle_inv(p1) : twiddle(p1);
            const Complex w2 = inverse ? twiddle_inv(p1 * 2) : twiddle(p1 * 2);
            const Complex b0 = in0[j];
            const Complex b1 = in1[j] * w1;
            const Complex b2 = in2[j] * w2;
            const Complex t1 = b1 + b2;
            const Complex t2 = b0 - t1 * 0.5;
            const Complex d = (b1 - b2) * rc.sqrt3_2;
            const Complex dr = inverse ? mul_pos_i(d) : mul_neg_i(d);
            out0[j] = b0 + t1;
            out1[j] = t2 + dr;
            out2[j] = t2 - dr;
          }
        }
      } else {
        for (std::size_t k = kb; k < ke; ++k) {
          const Complex* in0 = src + k * m;
          const Complex* in1 = src + (q + k) * m;
          const Complex* in2 = src + (2 * q + k) * m;
          const Complex* in3 = src + (3 * q + k) * m;
          const Complex* in4 = src + (4 * q + k) * m;
          Complex* out0 = dst + (k * 5) * m;
          Complex* out1 = dst + (k * 5 + 1) * m;
          Complex* out2 = dst + (k * 5 + 2) * m;
          Complex* out3 = dst + (k * 5 + 3) * m;
          Complex* out4 = dst + (k * 5 + 4) * m;
          for (std::size_t j = 0; j < m; ++j) {
            const std::size_t p1 = tw_step * j;
            const Complex w1 = inverse ? twiddle_inv(p1) : twiddle(p1);
            const Complex w2 = inverse ? twiddle_inv(p1 * 2) : twiddle(p1 * 2);
            const Complex w3 = inverse ? twiddle_inv(p1 * 3) : twiddle(p1 * 3);
            const Complex w4 = inverse ? twiddle_inv(p1 * 4) : twiddle(p1 * 4);
            const Complex b0 = in0[j];
            const Complex b1 = in1[j] * w1;
            const Complex b2 = in2[j] * w2;
            const Complex b3 = in3[j] * w3;
            const Complex b4 = in4[j] * w4;
            const Complex t1 = b1 + b4;
            const Complex t2 = b2 + b3;
            const Complex t3 = b1 - b4;
            const Complex t4 = b2 - b3;
            const Complex m1 = b0 + t1 * rc.c5_1 + t2 * rc.c5_2;
            const Complex m2 = b0 + t1 * rc.c5_2 + t2 * rc.c5_1;
            const Complex d1 = t3 * rc.s5_1 + t4 * rc.s5_2;
            const Complex d2 = t3 * rc.s5_2 - t4 * rc.s5_1;
            const Complex u1 = inverse ? mul_pos_i(d1) : mul_neg_i(d1);
            const Complex u2 = inverse ? mul_pos_i(d2) : mul_neg_i(d2);
            out0[j] = b0 + t1 + t2;
            out1[j] = m1 + u1;
            out4[j] = m1 - u1;
            out2[j] = m2 + u2;
            out3[j] = m2 - u2;
          }
        }
      }
    };

    auto run_range_j = [&](std::size_t jb, std::size_t je) {
      for (std::size_t k = 0; k < q; ++k) {
        if (r == 2) {
          const Complex* in0 = src + k * m;
          const Complex* in1 = src + (q + k) * m;
          Complex* out0 = dst + (k * 2) * m;
          Complex* out1 = dst + (k * 2 + 1) * m;
          for (std::size_t j = jb; j < je; ++j) {
            const Complex a0 = in0[j];
            const Complex w = inverse ? twiddle_inv(tw_step * j) : twiddle(tw_step * j);
            const Complex b1 = in1[j] * w;
            out0[j] = a0 + b1;
            out1[j] = a0 - b1;
          }
        } else if (r == 4) {
          const Complex* in0 = src + k * m;
          const Complex* in1 = src + (q + k) * m;
          const Complex* in2 = src + (2 * q + k) * m;
          const Complex* in3 = src + (3 * q + k) * m;
          Complex* out0 = dst + (k * 4) * m;
          Complex* out1 = dst + (k * 4 + 1) * m;
          Complex* out2 = dst + (k * 4 + 2) * m;
          Complex* out3 = dst + (k * 4 + 3) * m;
          for (std::size_t j = jb; j < je; ++j) {
            const std::size_t p1 = tw_step * j;
            const Complex w1 = inverse ? twiddle_inv(p1) : twiddle(p1);
            const Complex w2 = inverse ? twiddle_inv(p1 * 2) : twiddle(p1 * 2);
            const Complex w3 = inverse ? twiddle_inv(p1 * 3) : twiddle(p1 * 3);
            const Complex b0 = in0[j];
            const Complex b1 = in1[j] * w1;
            const Complex b2 = in2[j] * w2;
            const Complex b3 = in3[j] * w3;
            const Complex t0 = b0 + b2;
            const Complex t1 = b0 - b2;
            const Complex t2 = b1 + b3;
            const Complex t3 = b1 - b3;
            const Complex t3r = inverse ? mul_pos_i(t3) : mul_neg_i(t3);
            out0[j] = t0 + t2;
            out2[j] = t0 - t2;
            out1[j] = t1 + t3r;
            out3[j] = t1 - t3r;
          }
        } else if (r == 3) {
          const Complex* in0 = src + k * m;
          const Complex* in1 = src + (q + k) * m;
          const Complex* in2 = src + (2 * q + k) * m;
          Complex* out0 = dst + (k * 3) * m;
          Complex* out1 = dst + (k * 3 + 1) * m;
          Complex* out2 = dst + (k * 3 + 2) * m;
          for (std::size_t j = jb; j < je; ++j) {
            const std::size_t p1 = tw_step * j;
            const Complex w1 = inverse ? twiddle_inv(p1) : twiddle(p1);
            const Complex w2 = inverse ? twiddle_inv(p1 * 2) : twiddle(p1 * 2);
            const Complex b0 = in0[j];
            const Complex b1 = in1[j] * w1;
            const Complex b2 = in2[j] * w2;
            const Complex t1 = b1 + b2;
            const Complex t2 = b0 - t1 * 0.5;
            const Complex d = (b1 - b2) * rc.sqrt3_2;
            const Complex dr = inverse ? mul_pos_i(d) : mul_neg_i(d);
            out0[j] = b0 + t1;
            out1[j] = t2 + dr;
            out2[j] = t2 - dr;
          }
        } else {
          const Complex* in0 = src + k * m;
          const Complex* in1 = src + (q + k) * m;
          const Complex* in2 = src + (2 * q + k) * m;
          const Complex* in3 = src + (3 * q + k) * m;
          const Complex* in4 = src + (4 * q + k) * m;
          Complex* out0 = dst + (k * 5) * m;
          Complex* out1 = dst + (k * 5 + 1) * m;
          Complex* out2 = dst + (k * 5 + 2) * m;
          Complex* out3 = dst + (k * 5 + 3) * m;
          Complex* out4 = dst + (k * 5 + 4) * m;
          for (std::size_t j = jb; j < je; ++j) {
            const std::size_t p1 = tw_step * j;
            const Complex w1 = inverse ? twiddle_inv(p1) : twiddle(p1);
            const Complex w2 = inverse ? twiddle_inv(p1 * 2) : twiddle(p1 * 2);
            const Complex w3 = inverse ? twiddle_inv(p1 * 3) : twiddle(p1 * 3);
            const Complex w4 = inverse ? twiddle_inv(p1 * 4) : twiddle(p1 * 4);
            const Complex b0 = in0[j];
            const Complex b1 = in1[j] * w1;
            const Complex b2 = in2[j] * w2;
            const Complex b3 = in3[j] * w3;
            const Complex b4 = in4[j] * w4;
            const Complex t1 = b1 + b4;
            const Complex t2 = b2 + b3;
            const Complex t3 = b1 - b4;
            const Complex t4 = b2 - b3;
            const Complex m1 = b0 + t1 * rc.c5_1 + t2 * rc.c5_2;
            const Complex m2 = b0 + t1 * rc.c5_2 + t2 * rc.c5_1;
            const Complex d1 = t3 * rc.s5_1 + t4 * rc.s5_2;
            const Complex d2 = t3 * rc.s5_2 - t4 * rc.s5_1;
            const Complex u1 = inverse ? mul_pos_i(d1) : mul_neg_i(d1);
            const Complex u2 = inverse ? mul_pos_i(d2) : mul_neg_i(d2);
            out0[j] = b0 + t1 + t2;
            out1[j] = m1 + u1;
            out4[j] = m1 - u1;
            out2[j] = m2 + u2;
            out3[j] = m2 - u2;
          }
        }
      }
    };

    if (m_ < 1024 || threads_ <= 1) {
      run_range_k(0, q);
    } else if (q >= static_cast<std::size_t>(threads_) * 2) {
      parallel_for(q, threads_, run_range_k, 1);
    } else {
      parallel_for(m, threads_, run_range_j, 256);
    }

    std::swap(src, dst);
    m *= static_cast<std::size_t>(r);
  }

  if (src != out) {
    parallel_for(m_, threads_, [&](std::size_t b, std::size_t e) {
      std::copy(src + b, src + e, out + b);
    });
  }
}

template <class T>
void RealFftT<T>::forward_from_packed(Complex* spec_out) {
  cfft(buf_a_.data(), buf_b_.data(), false);

  const Complex z0 = buf_b_[0];
  spec_out[0] = {z0.re + z0.im, MpTraits<T>::from_double(0.0)};
  spec_out[m_] = {z0.re - z0.im, MpTraits<T>::from_double(0.0)};
  spec_out[q_] = mp_conj(buf_b_[q_]);

  if (q_ > 1) {
    parallel_for(q_ - 1, threads_, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        const std::size_t k = i + 1;
        const Complex a = buf_b_[k];
        const Complex c = mp_conj(buf_b_[m_ - k]);
        const Complex even = (a + c) * 0.5;
        const Complex odd = mul_neg_i((a - c) * 0.5);
        const Complex w_odd = tw_[k] * odd;
        spec_out[k] = even + w_odd;
        spec_out[m_ - k] = mp_conj(even - w_odd);
      }
    });
  }
}

template <class T>
void RealFftT<T>::convolve_packed(const Complex* kern_spec) {
  cfft(buf_a_.data(), buf_b_.data(), false);

  const Complex z0 = buf_b_[0];
  buf_a_[0] = Complex{z0.re + z0.im, MpTraits<T>::from_double(0.0)} * kern_spec[0];
  const Complex spec_m = Complex{z0.re - z0.im, MpTraits<T>::from_double(0.0)} * kern_spec[m_];
  buf_a_[q_] = mp_conj(buf_b_[q_]) * kern_spec[q_];

  if (q_ > 1) {
    parallel_for(q_ - 1, threads_, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        const std::size_t k = i + 1;
        const Complex a = buf_b_[k];
        const Complex c = mp_conj(buf_b_[m_ - k]);
        const Complex even = (a + c) * 0.5;
        const Complex odd = mul_neg_i((a - c) * 0.5);
        const Complex w_odd = tw_[k] * odd;
        buf_a_[k] = (even + w_odd) * kern_spec[k];
        buf_a_[m_ - k] = mp_conj(even - w_odd) * kern_spec[m_ - k];
      }
    });
  }

  const T x0 = buf_a_[0].re;
  const T xm = spec_m.re;
  buf_b_[0] = {(x0 + xm) * 0.5, (x0 - xm) * 0.5};
  buf_b_[q_] = mp_conj(buf_a_[q_]);

  if (q_ > 1) {
    parallel_for(q_ - 1, threads_, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        const std::size_t k = i + 1;
        const Complex a = buf_a_[k];
        const Complex c = mp_conj(buf_a_[m_ - k]);
        const Complex even = (a + c) * 0.5;
        const Complex diff = (a - c) * 0.5;
        const Complex w_inv = mp_conj(tw_[k]);
        const Complex odd = w_inv * diff;
        const Complex i_odd = mul_pos_i(odd);
        buf_b_[k] = even + i_odd;
        buf_b_[m_ - k] = mp_conj(even - i_odd);
      }
    });
  }

  cfft(buf_b_.data(), buf_a_.data(), true);
}

template <class T>
void RealFftT<T>::forward(const T* real_in, Complex* spec_out) {
  parallel_for(m_, threads_, [&](std::size_t b, std::size_t e) {
    for (std::size_t k = b; k < e; ++k) {
      buf_a_[k] = {real_in[2 * k], real_in[2 * k + 1]};
    }
  });
  forward_from_packed(spec_out);
}

template <class T>
void RealFftT<T>::inverse(const Complex* spec_in, T* real_out) {
  const T x0 = spec_in[0].re;
  const T xm = spec_in[m_].re;
  buf_a_[0] = {(x0 + xm) * 0.5, (x0 - xm) * 0.5};
  buf_a_[q_] = mp_conj(spec_in[q_]);

  if (q_ > 1) {
    parallel_for(q_ - 1, threads_, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        const std::size_t k = i + 1;
        const Complex a = spec_in[k];
        const Complex c = mp_conj(spec_in[m_ - k]);
        const Complex even = (a + c) * 0.5;
        const Complex diff = (a - c) * 0.5;
        const Complex w_inv = mp_conj(tw_[k]);
        const Complex odd = w_inv * diff;
        const Complex i_odd = mul_pos_i(odd);
        buf_a_[k] = even + i_odd;
        buf_a_[m_ - k] = mp_conj(even - i_odd);
      }
    });
  }

  cfft(buf_a_.data(), buf_b_.data(), true);

  parallel_for(m_, threads_, [&](std::size_t b, std::size_t e) {
    for (std::size_t k = b; k < e; ++k) {
      real_out[2 * k] = buf_b_[k].re;
      real_out[2 * k + 1] = buf_b_[k].im;
    }
  });
}

template class RealFftT<double>;
template class RealFftT<dd>;
template class RealFftT<fp128>;
template class RealFftT<fp256>;

}  // namespace up
