#pragma once
// Abstract ConvolutionBackend interface and OverlapSaveBackend<T> production implementation.
// Separates streaming pipeline orchestration from the underlying FFT convolution engine
// (preparing for future PolyphaseUpolsBackend in Phase 3+).

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "fir_engine.h"
#include "kernel.h"
#include "mp_float.h"

namespace up {

template <class T>
class ConvolutionBackend {
 public:
  virtual ~ConvolutionBackend() = default;
  virtual std::string name() const = 0;
  virtual std::size_t fft_size() const = 0;
  virtual std::size_t chunk_out_frames() const = 0;
  virtual std::size_t chunk_count(std::size_t n_out) const = 0;

  // Processes one chunk starting at output sample q0_out (strictly aligned to L so input phase p=0).
  // `channel` identifies the channel stream for stateful partitioned backends (FDL per channel).
  // Returns number of valid output samples written to `out_chunk`.
  virtual std::size_t process_chunk(const double* ext, std::size_t n_ext, std::size_t q0_out,
                                    std::size_t n_out_total, T* out_chunk, std::size_t channel = 0) = 0;

  // Multi-precision input overload (used by DSD streaming final LPF where L=1 and input is T).
  virtual std::size_t process_chunk_mp(const T* ext, std::size_t n_ext, std::size_t q0_out,
                                       std::size_t n_out_total, T* out_chunk, std::size_t channel = 0) = 0;

  // Optional hook to reset stateful per-channel delay lines between tracks/passes.
  virtual void reset_state() noexcept {}
};

template <class T>
class OverlapSaveBackend final : public ConvolutionBackend<T> {
 public:
  OverlapSaveBackend(const KernelSpec& k, int L, std::size_t nfft, int threads)
      : L_(L), nfft_(nfft) {
    const std::size_t off = static_cast<std::size_t>(2 * k.half);
    if (L <= 0 || nfft < off + static_cast<std::size_t>(L)) {
      throw std::runtime_error(
          "OverlapSaveBackend: N_fft must satisfy N_fft >= 2*M + L");
    }
    const std::size_t q_eff = (nfft - off) / static_cast<std::size_t>(L);
    b_eff_ = q_eff * static_cast<std::size_t>(L);
    if constexpr (std::is_same_v<T, double>) {
      eng_ = std::make_unique<FirEngine>(k, L, /*n_ext=*/0, /*n_out=*/0, /*chunked=*/true, nfft, threads);
    } else {
      eng_ = std::make_unique<MpFirEngine<T>>(k, L, /*n_ext=*/0, /*n_out=*/0, /*chunked=*/true, nfft, threads);
    }
  }

  std::string name() const override { return "overlap_save"; }
  std::size_t fft_size() const override { return nfft_; }
  std::size_t chunk_out_frames() const override { return b_eff_; }
  std::size_t chunk_count(std::size_t n_out) const override {
    if (n_out == 0) return 0;
    return (n_out + b_eff_ - 1) / b_eff_;
  }

  std::size_t process_chunk(const double* ext, std::size_t n_ext, std::size_t q0_out,
                            std::size_t n_out_total, T* out_chunk, std::size_t /*channel*/ = 0) override {
    if (q0_out >= n_out_total) return 0;
    const std::size_t cnt = std::min(b_eff_, n_out_total - q0_out);
    eng_->process_block(ext, n_ext, q0_out, out_chunk, cnt);
    return cnt;
  }

  std::size_t process_chunk_mp(const T* ext, std::size_t n_ext, std::size_t q0_out,
                               std::size_t n_out_total, T* out_chunk, std::size_t /*channel*/ = 0) override {
    if (q0_out >= n_out_total) return 0;
    const std::size_t cnt = std::min(b_eff_, n_out_total - q0_out);
    if constexpr (std::is_same_v<T, double>) {
      eng_->process_block(ext, n_ext, q0_out, out_chunk, cnt);
    } else {
      eng_->process_block_mp(ext, n_ext, q0_out, out_chunk, cnt);
    }
    return cnt;
  }

 private:
  using EngineType = std::conditional_t<std::is_same_v<T, double>, FirEngine, MpFirEngine<T>>;
  int L_ = 1;
  std::size_t nfft_ = 0;
  std::size_t b_eff_ = 0;
  std::unique_ptr<EngineType> eng_;
};

}  // namespace up
