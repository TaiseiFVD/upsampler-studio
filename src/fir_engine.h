#pragma once
#include <cstddef>
#include <functional>
#include <vector>

#include "dd_fft.h"
#include "kernel.h"
#include "mp_float.h"

namespace up {

// Zero-delay linear-phase FIR engine (64-bit double / 107-bit dd / 128-bit+ fp128 / 256-bit+ fp256)
// powered by multithreaded mixed-radix Stockham RealFftT<T>.
//
//   ext   : n_ext input samples (track plus `half/L` halo samples on each side)
//   L     : zero-stuffing factor (upsampling ratio); the kernel should have gain L
//   out   : n_out = (n_ext - 2*half/L) * L valid output samples
//
// whole mode  : one FFT of size nfft >= n_ext*L
// chunked mode: overlap-save with nfft-sized blocks (valid part nfft - 2*half each)
template <class T>
class MpFirEngine {
 public:
  using BlockProgressCb = std::function<void(std::size_t done_blocks, std::size_t total_blocks)>;
  using Complex = MpComplex<T>;

  MpFirEngine(const KernelSpec& k, int L, std::size_t n_ext, std::size_t n_out, bool chunked,
              std::size_t nfft, int threads);

  void run(const double* ext, T* out, const BlockProgressCb& progress = nullptr);
  void run_mp(const T* ext, T* out, const BlockProgressCb& progress = nullptr);
  // Single-chunk Overlap-Save execution for OverlapSaveBackend (q0_out aligned to L).
  void process_block(const double* ext, std::size_t n_ext, std::size_t q0_out, T* out_chunk, std::size_t cnt);
  void process_block_mp(const T* ext, std::size_t n_ext, std::size_t q0_out, T* out_chunk, std::size_t cnt);
  std::size_t chunk_count() const { return chunks_; }

 private:
  template <class InT>
  void fill_packed(const InT* ext, std::size_t n_ext, std::size_t q0);
  void extract_packed(T* dst, std::size_t off, std::size_t cnt) const;
  template <class InT>
  void run_impl(const InT* ext, T* out, const BlockProgressCb& progress);

  KernelSpec spec_;
  int L_;
  std::size_t n_ext_, n_out_;
  bool chunked_;
  std::size_t nfft_;
  int threads_;
  std::size_t chunks_ = 0;
  RealFftT<T> fft_;
  std::vector<Complex> kern_;
};

using FirEngine = MpFirEngine<double>;
using DdFirEngine = MpFirEngine<dd>;
using Fp128FirEngine = MpFirEngine<fp128>;
using Fp256FirEngine = MpFirEngine<fp256>;

}  // namespace up
