#pragma once
#include <cstddef>
#include <vector>

#include "mp_float.h"

namespace up {

// Multithreaded multi-precision mixed-radix (2, 3, 4, 5) Real-to-Complex and Complex-to-Real
// Stockham FFT for any smooth length N divisible by 4 (N = 2^a * 3^b * 5^c, a >= 2).
//
// Supported scalar types (explicitly instantiated in dd_fft.cpp):
//   - double (64-bit IEEE binary64, 8 bytes  ->  28*N total FIR RAM)
//   - dd     (107-bit Double-Double, 16 bytes ->  56*N total FIR RAM)
//   - fp128  (128-bit+ Triple-Double, 24 bytes ->  84*N total FIR RAM)
//   - fp256  (256-bit+ Penta-Double,  40 bytes -> 140*N total FIR RAM)
template <class T>
class RealFftT {
 public:
  using Scalar = T;
  using Complex = MpComplex<T>;

  RealFftT(std::size_t nfft, int threads);

  std::size_t size() const noexcept { return nfft_; }
  std::size_t half_complex_size() const noexcept { return nfft_ / 2 + 1; }

  // Forward R2C: real[0..nfft-1] -> spec[0..nfft/2] (unnormalized).
  void forward(const T* real_in, Complex* spec_out);

  // Inverse C2R: spec[0..nfft/2] -> real[0..nfft-1] (scaled by nfft/2).
  void inverse(const Complex* spec_in, T* real_out);

  // Zero-extra-buffer convolution helpers used by MpFirEngine:
  Complex* packed_buffer() noexcept { return buf_a_.data(); }
  const Complex* packed_buffer() const noexcept { return buf_a_.data(); }

  void forward_from_packed(Complex* spec_out);
  void convolve_packed(const Complex* kern_spec);

 private:
  void cfft(Complex* in, Complex* out, bool inverse);
  inline Complex twiddle(std::size_t p) const noexcept;
  inline Complex twiddle_inv(std::size_t p) const noexcept;

  std::size_t nfft_ = 0;
  std::size_t m_ = 0;  // nfft_ / 2
  std::size_t q_ = 0;  // nfft_ / 4
  int threads_ = 1;
  std::vector<int> factors_;
  std::vector<Complex> tw_;  // quarter-circle table: exp(-i * 2*pi*k / nfft_), k = 0..q_
  std::vector<Complex> buf_a_;
  std::vector<Complex> buf_b_;
};

using DdRealFft = RealFftT<dd>;
using Fp128RealFft = RealFftT<fp128>;
using Fp256RealFft = RealFftT<fp256>;

}  // namespace up
