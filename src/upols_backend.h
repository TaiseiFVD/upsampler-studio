#pragma once
// Polyphase Uniformly Partitioned Overlap-Save (UPOLS) convolution backend.
//
// Designed for ultra-long FIR taps (e.g., 1M - 10M+ input-rate equivalent taps) where
// single-FFT Overlap-Save would require N_fft >= 8*M (14-55+ GiB). By decomposing the
// zero-phase kernel into L polyphase branches at the input sample rate and partitioning
// each branch into P uniform blocks of length B_in = ceil((2*R + 1) / P), Polyphase UPOLS
// runs all FFTs at length N_fft,in = next_smooth(2 * B_in), cutting peak working RAM by ~7x
// while delivering bit-/machine-precision identical results to OverlapSaveBackend<T>.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "convolution_backend.h"
#include "dd_fft.h"
#include "kernel.h"
#include "mp_float.h"

namespace up {

// Selects partition count P for Polyphase UPOLS given input-rate half-length R.
std::size_t choose_upols_partitions(std::size_t R);

// Returns the input-rate FFT size N_fft,in for Polyphase UPOLS given R, P, and precision.
std::size_t upols_fft_size(std::size_t R, std::size_t P, bool is_double);

template <class T>
class PolyphaseUpolsBackend final : public ConvolutionBackend<T> {
 public:
  PolyphaseUpolsBackend(const KernelSpec& k, int L, std::size_t partitions, int threads);
  ~PolyphaseUpolsBackend() override;
  PolyphaseUpolsBackend(const PolyphaseUpolsBackend&) = delete;
  PolyphaseUpolsBackend& operator=(const PolyphaseUpolsBackend&) = delete;

  std::string name() const override { return "polyphase_upols"; }
  std::size_t fft_size() const override { return nfft_in_; }
  std::size_t chunk_out_frames() const override { return b_eff_; }
  std::size_t chunk_count(std::size_t n_out) const override {
    if (n_out == 0) return 0;
    return (n_out + b_eff_ - 1) / b_eff_;
  }
  std::size_t partitions() const noexcept { return P_; }
  std::size_t block_in_frames() const noexcept { return B_in_; }

  std::size_t process_chunk(const double* ext, std::size_t n_ext, std::size_t q0_out,
                            std::size_t n_out_total, T* out_chunk, std::size_t channel = 0) override;

  std::size_t process_chunk_mp(const T* ext, std::size_t n_ext, std::size_t q0_out,
                               std::size_t n_out_total, T* out_chunk, std::size_t channel = 0) override;

  void reset_state() noexcept override;

 private:
  template <class InT>
  std::size_t process_chunk_impl(const InT* ext, std::size_t n_ext, std::size_t q0_out,
                                 std::size_t n_out_total, T* out_chunk, std::size_t channel);

  void build_filter_spectra(const KernelSpec& k);
  void forward_fft(const T* time_in, MpComplex<T>* spec_out);
  void inverse_fft(const MpComplex<T>* spec_in, T* time_out);

  void ensure_channel(std::size_t channel);

  int L_ = 1;
  int threads_ = 1;
  std::size_t R_ = 0;        // input-rate half-length (k.half / L)
  std::size_t N_poly_ = 0;   // 2 * R_ + 1
  std::size_t P_ = 1;        // number of uniform partitions
  std::size_t B_in_ = 0;     // input samples per partition / chunk
  std::size_t b_eff_ = 0;    // output samples per chunk (B_in_ * L_)
  std::size_t nfft_in_ = 0;  // input-rate FFT size (>= 2 * B_in_)
  std::size_t nbins_ = 0;    // nfft_in_ / 2 + 1

  // Filter spectra: layout [(p * P_ + part) * nbins_ + bin], pre-scaled by inverse FFT norm.
  std::vector<MpComplex<T>> h_spec_;

  // Per-channel Frequency-Domain Delay Line (FDL):
  //   fdl_[ch] has P_ * nbins_ complex bins (ring buffer indexed by fdl_head_[ch]).
  //   fdl_nonzero_[ch][slot] == 0 when the slot is identically zero (skips FFT & MAC).
  std::vector<std::vector<MpComplex<T>>> fdl_;
  std::vector<std::vector<std::uint8_t>> fdl_nonzero_;
  std::vector<std::size_t> fdl_head_;
  std::vector<bool> fdl_primed_;

  // Reusable scratch buffers for single-chunk execution.
  std::vector<T> time_buf_;
  std::vector<MpComplex<T>> acc_spec_;

  // Underlying FFT engine: multithreaded Stockham RealFftT<T> for all precisions.
  std::unique_ptr<RealFftT<T>> fft_;
};

}  // namespace up
