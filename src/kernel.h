#pragma once
#include <cstddef>
#include <cstdint>

#include "mp_float.h"

namespace up {

enum class WindowType {
  Kaiser,  // Classic I0-sinh approximation (O(N) embarrassingly parallel, ideal for ultra-long taps)
  Dpss,    // Exact 0th-order Discrete Prolate Spheroidal Sequence (Slepian window, optimal out-of-band energy)
};

// Maximum half-length (M = 2048 -> N = 4097 taps) for automatic DPSS window upgrade on short-tap filters.
constexpr std::int64_t kDpssAutoMaxHalf = 2048;

// Symmetric zero-phase low-pass FIR specification, length N = 2*half+1.
// fc is the (-6 dB) cutoff in cycles/sample at the rate the kernel runs at.
// The taps are normalised so that sum(h) == gain (or 10^(gain_db/20) when use_gain_db).
struct KernelSpec {
  std::int64_t half = 0;
  double fc = 0.25;
  double beta = 0.0;
  double gain = 1.0;
  bool use_gain_db = false;
  double gain_db = 0.0;
  WindowType window = WindowType::Kaiser;
  double dpss_bandwidth = 0.0;  // Slepian half-bandwidth W in cycles/sample (0 < W < 0.5), typically delta_f / (2*Fs)
};

double kaiser_beta(double stopband_db);
double bessel_i0(double x);
dd bessel_i0_dd(const dd& x);
// Required (odd) number of taps for a given attenuation / transition width (cycles per sample).
std::int64_t kaiser_taps(double stopband_db, double transition_norm);

// Computes the positive even-symmetric half [0..half] of the 0th-order DPSS (Slepian) window
// v^(0)(2*half+1, W), normalized so that u_out[0] (center tap, d=0) == 1.0.
void compute_dpss_half(std::int64_t half, double W, double* u_out);

template <class T>
void compute_dpss_half_t(std::int64_t half, double W, T* u_out);

void fill_kernel(const KernelSpec& spec, double* dst, int threads);
void fill_kernel_dd(const KernelSpec& spec, dd* dst, int threads);

template <class T>
void fill_kernel_t(const KernelSpec& spec, T* dst, int threads);

}  // namespace up
