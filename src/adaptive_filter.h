#pragma once
// Dual linear-phase FIR design (H_stat + H_trans) and polyphase evaluator with
// Nyquist-L p=0 single-multiply optimization (V2.3.1 §6.1).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "config.h"
#include "kernel.h"
#include "mp_float.h"

namespace up {

enum class TransDesignMethod {
  Kaiser,  // Classic Kaiser window (Phase 2b baseline)
  Dpss,    // Exact 0th-order DPSS (Slepian) window (optimal out-of-band energy, exact p=0 zero-tap)
  Remez,   // Multi-precision Parks-McClellan (equiripple minimax, dd107 arithmetic)
};

struct TransDesignMetrics {
  TransDesignMethod method = TransDesignMethod::Kaiser;
  int poly_taps = 0;
  double stopband_peak_db = 0.0;      // worst-case stopband magnitude (dB)
  double stopband_energy_db = 0.0;    // integrated stopband energy relative to passband (dB)
  double passband_ripple_db = 0.0;    // max passband deviation [20 Hz, 20 kHz] (dB)
  double stat_diff_db = 0.0;          // max |H_trans(f) - H_stat(f)| in [20 Hz, 20 kHz] (dB)
  double p0_zero_err_db = -300.0;     // max |h[m*L]| for m != 0 (dB)
  int prering_120db_samples = 0;      // furthest input-rate sample from center with |h| > -120 dB
};

struct AdaptiveFilterSpec {
  int in_rate = 0;
  int out_rate = 0;
  int L = 1;
  double a_eff_db = 150.0;            // max(stopband_db, 150.0)
  double trans_passband_hz = 20000.0; // effective f_{p,trans}
  std::string trans_rolloff = "nyquist_20k";
  bool nyquist_p0_opt = true;         // true for nyquist_20k (h[m*L] == 0 for m != 0, h[0] == 1)
  int trans_poly_taps = 109;          // odd N_{poly,trans}
  int stat_poly_taps = 1025;          // odd N_{poly,stat} (>= 2*N_{poly,trans} + 1)
  std::int64_t R_trans = 54;          // (trans_poly_taps - 1) / 2
  std::int64_t R_stat = 512;          // (stat_poly_taps - 1) / 2
  KernelSpec stat_kernel;             // H_stat kernel spec (output rate)
  KernelSpec trans_kernel;            // H_trans kernel spec (output rate)
  std::string override_note;          // Explicit notice for --inspect-json / logs / GUI
};

// Compute H_stat and H_trans filter specs for adaptive mode at (in_rate, L).
AdaptiveFilterSpec design_adaptive_filters(const Config& cfg, int in_rate, int L);

// Multi-precision (dd107) Parks-McClellan (Remez exchange) Type I symmetric lowpass FIR design.
// Returns 2*half + 1 taps normalized so sum(h) == gain.
// When enforce_nyquist_l is true, enforces h[m*L] == 0 (m != 0) and h[0] == 1.0 after exchange.
std::vector<dd> design_remez_lowpass_dd(std::int64_t half, double fp_norm, double fs_norm, double gain,
                                        bool enforce_nyquist_l = false, int L = 1);

// Quantitative comparison of Kaiser / DPSS / Remez for H_trans at identical tap length.
TransDesignMetrics evaluate_trans_design(const Config& cfg, int in_rate, int L, TransDesignMethod method);

// 2-band Perfect-Reconstruction (PR) complementary linear-phase FIR crossover at input rate.
//   x_low[n]  = (h_xo * x)[n]
//   x_high[n] = x[n] - x_low[n]   ==>   x_low[n] + x_high[n] == x[n] (exact PR, 0-sample delay)
class PrCrossoverFilter {
 public:
  explicit PrCrossoverFilter(int in_rate, double crossover_hz = 2000.0, int taps = 65);

  std::size_t half() const noexcept { return half_; }
  double crossover_hz() const noexcept { return xo_hz_; }

  // Split ext[in_start - half .. in_start + len - 1 + half] into low and high bands of length `len`.
  void split(const double* ext, std::size_t in_start, std::size_t len, double* out_low, double* out_high) const;

 private:
  std::size_t half_ = 32;
  double xo_hz_ = 2000.0;
  std::vector<double> h_low_;
};

// Direct time-domain polyphase FIR evaluator for short-tap H_trans in precision T.
// Guarantees strictly 0-sample group delay difference against H_stat (OverlapSaveBackend<T>).
template <class T>
class PolyphaseTransFilter {
 public:
  explicit PolyphaseTransFilter(const AdaptiveFilterSpec& spec, bool enable_p0_opt = true);

  // Evaluate H_trans for `n_out` output samples starting at input index `in_center_start`
  // inside `ext` (where ext[in_center_start - R_trans .. in_center_start + n_out/L + R_trans] is valid).
  // When `alpha_mask` is non-null, skips samples where `alpha_mask[k] <= 0.0` (bit-exact sample-level sparse-skip).
  // `threads` <= 0 uses all logical CPU cores via parallel_for.
  void eval_chunk(const double* ext, std::size_t in_center_start, T* out, std::size_t n_out,
                  const double* alpha_mask = nullptr, int threads = 1) const;

  std::int64_t half_in() const noexcept { return R_; }
  int ratio() const noexcept { return L_; }
  bool p0_optimized() const noexcept { return p0_opt_; }

 private:
  int L_ = 1;
  std::int64_t R_ = 0;
  bool p0_opt_ = false;
  T h0_;  // center tap h[0] (strictly 1.0 for nyquist_20k)
  // branch_[p] holds h[d*L + p] for d = -R .. (p==0 ? R : R-1)
  std::vector<std::vector<T>> branch_;
};

}  // namespace up
