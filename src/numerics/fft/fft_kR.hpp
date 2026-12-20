/**
 * ==========================================================================
 * CoQuí: Correlated Quantum ínterface
 *
 * Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==========================================================================
 */

#ifndef NUMERICS_FFT_FFT_KR_HPP
#define NUMERICS_FFT_FFT_KR_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <vector>

#include "configuration.hpp"
#include "nda/nda.hpp"
#include "utilities/check.hpp"

#if defined(ENABLE_FFTW)
#include "numerics/fft/fft_define.hpp"
#include "numerics/fft/fftw.h"
#include "numerics/fft/nda.hpp"
#endif

namespace math {
namespace fft {

/**
 * Blocked-FFT replacement for the dense k<->R Fourier-transform gemms used by
 * the LR solvers (gemm(f_Rk, ·) / gemm(f_kR, ·)).
 *
 * Design note (why the existing gemm / plain batched-FFT paths are not reused):
 * the LR arrays are (nk, ncols) row-major with k as the SLOW axis. A batched
 * FFT directly on that layout (stride = ncols) is slower than the gemm
 * (cache-hostile). The measured win (2.4–4.1x over gemm at production shapes)
 * requires transposing blocks
 * of columns into a k-contiguous scratch, FFT-ing there, and scattering back —
 * plus a permutation of the k axis into lexicographic Monkhorst-Pack mesh
 * order, which no existing wrapper provides.
 *
 * Conventions (matching utils::k_to_R_coefficients / R_to_k_coefficients with
 * unit R-weights and the lexicographic R enumeration used throughout the LR
 * code, e.g. phase_ipR in lr_rpa_pi):
 *   k_to_R : out(R, c) = (1/nk) Σ_k e^{-i k·R} in(k, c)   [= gemm(f_Rk,  in)]
 *   k_to_mR: out(R, c) = (1/nk) Σ_k e^{+i k·R} in(k, c)   [= gemm(conj(f_Rk), in)]
 *   R_to_k : out(k, c) =        Σ_R e^{+i k·R} in(R, c)   [= gemm(f_kR,  in)]
 *
 * Works only for a Gamma-centered, uniform, full Monkhorst-Pack mesh.
 * Otherwise the constructor errors.
 */
class fft_kR_t {
public:
  // columns per transpose block (cache tile) unless the constructor is given another
  static constexpr long default_block = 128;

  /**
   * @param kpts_cart - [INPUT] k-points in CARTESIAN coordinates (nk, 3)
   * @param lattv     - [INPUT] lattice vectors as rows (3, 3)
   * @param kp_grid   - [INPUT] MP mesh dimensions (3)
   * @param block     - [INPUT] columns per transpose block (cache tile)
   */
  fft_kR_t(::nda::ArrayOfRank<2> auto const& kpts_cart,
           ::nda::ArrayOfRank<2> auto const& lattv,
           ::nda::ArrayOfRank<1> auto const& kp_grid,
           long block = default_block)
    : _block(block) {
#if defined(ENABLE_FFTW)
    _n[0] = kp_grid(0); _n[1] = kp_grid(1); _n[2] = kp_grid(2);
    _nk = _n[0] * _n[1] * _n[2];
    long nk_in = kpts_cart.shape(0);
    // Preconditions are the caller's responsibility (the LR path forbids
    // symmetry and guards the Γ-only case).
    utils::check(nk_in == _nk,
                 "fft_kR_t: k-point count {} does not match the MP-mesh product {}", nk_in, _nk);
    utils::check(_nk > 1,
                 "fft_kR_t: single-k (Γ-only) grid; the caller must handle this as a do-nothing copy");

    constexpr double tpi = 2.0 * M_PI;
    constexpr double tol = 1e-8;
    _mesh_of_k.resize(_nk);
    std::vector<bool> seen(_nk, false);
    // Build _mesh_of_k and validate the grid: map each input k-point's crystal
    // coords to its lexicographic MP-mesh slot; abort on any off-mesh
    // point or duplicate slot (i.e. shifted / IBZ-reduced / non-mesh grids).
    for (long q = 0; q < _nk; ++q) {
      std::array<long, 3> m;
      for (int i = 0; i < 3; ++i) {
        // crystal coordinate: k·a_i / 2π
        double kcry = (kpts_cart(q, 0) * lattv(i, 0) +
                       kpts_cart(q, 1) * lattv(i, 1) +
                       kpts_cart(q, 2) * lattv(i, 2)) / tpi;
        double md = kcry * _n[i];
        long mi = std::llround(md);
        utils::check(std::abs(md - double(mi)) <= tol,
                     "fft_kR_t: shifted / non-Monkhorst-Pack k-grid not supported "
                     "(LR assumes an unshifted MP mesh; off-mesh crystal coord {})", md);
        mi %= _n[i];
        if (mi < 0) mi += _n[i];
        m[i] = mi;
      }
      long p = (m[0] * _n[1] + m[1]) * _n[2] + m[2];
      utils::check(!seen[p],
                   "fft_kR_t: non-bijective k-grid (symmetry-reduced / IBZ?) not supported; "
                   "the LR path forbids symmetry");
      seen[p] = true;
      _mesh_of_k[q] = p;
    }
    _scratch.resize(_block, _nk);
#else
    (void)kpts_cart; (void)lattv; (void)kp_grid;
    utils::check(false, "fft_kR_t: requires an FFTW build");
#endif
  }

  fft_kR_t(const fft_kR_t&) = delete;
  fft_kR_t& operator=(const fft_kR_t&) = delete;

  ~fft_kR_t() {
#if defined(ENABLE_FFTW)
    for (auto& [w, p] : _plans) impl::host::destroy_plan(p);
#endif
  }

  /// out(R, c) = (1/nk) Σ_k e^{-i k·R} in(k, c)
  void k_to_R(::nda::MemoryArrayOfRank<2> auto const& in,
              ::nda::MemoryArrayOfRank<2> auto&& out) {
    apply(in, out, /*forward=*/true, 1.0 / double(_nk),
          /*perm_in=*/true, /*perm_out=*/false);
  }

  /// out(R, c) = (1/nk) Σ_k e^{+i k·R} in(k, c)
  void k_to_mR(::nda::MemoryArrayOfRank<2> auto const& in,
               ::nda::MemoryArrayOfRank<2> auto&& out) {
    apply(in, out, /*forward=*/false, 1.0 / double(_nk),
          /*perm_in=*/true, /*perm_out=*/false);
  }

  /**
   * out(R, c) = (1/nk) Σ_{k∈BZ} e^{-i k·R} in_full(k, c) for a time-reversal-reduced input.
   * Row i of `in` holds T at k-list index k_of_row(i). If kconj_of_row(i) >= 0, the k-list index
   * kconj_of_row(i) (the time-reversal image −k) holds conj(in(i, c)), so those rows are never computed.
   * Every k-list index must be filled exactly once (checked); a self-conjugate k (TRIM) has kconj_of_row = -1.
   * `in` and `out` may be column sub-ranges of larger arrays; `out` has nk rows.
   * @param in           - [INPUT]  (nrow, nc)
   * @param k_of_row     - [INPUT]  k-list index of each row of `in` (nrow)
   * @param kconj_of_row - [INPUT]  k-list index of the time-reversal image of each row, or -1 (nrow)
   * @param out          - [OUTPUT] (nk, nc)
   */
  void k_to_R_tr(::nda::MemoryArrayOfRank<2> auto const& in,
                 ::nda::ArrayOfRank<1> auto const& k_of_row,
                 ::nda::ArrayOfRank<1> auto const& kconj_of_row,
                 ::nda::MemoryArrayOfRank<2> auto&& out) {
#if defined(ENABLE_FFTW)
    const long nrow = in.shape(0);
    utils::check(k_of_row.shape(0) == nrow && kconj_of_row.shape(0) == nrow,
                 "fft_kR_t::k_to_R_tr: row maps must have nrow={} entries", nrow);
    // 1. every slot of the mesh is filled exactly once
    std::vector<long> slot_of_row(nrow), slot_conj_of_row(nrow, -1);
    std::vector<int> filled(_nk, 0);
    for (long i = 0; i < nrow; ++i) {
      utils::check(k_of_row(i) >= 0 && k_of_row(i) < _nk, "fft_kR_t::k_to_R_tr: k_of_row({}) out of range", i);
      slot_of_row[i] = _mesh_of_k[k_of_row(i)];
      ++filled[slot_of_row[i]];
      if (kconj_of_row(i) >= 0) {
        utils::check(kconj_of_row(i) < _nk, "fft_kR_t::k_to_R_tr: kconj_of_row({}) out of range", i);
        slot_conj_of_row[i] = _mesh_of_k[kconj_of_row(i)];
        ++filled[slot_conj_of_row[i]];
      }
    }
    utils::check(std::all_of(filled.begin(), filled.end(), [](int f) { return f == 1; }),
                 "fft_kR_t::k_to_R_tr: the rows and their time-reversal images must fill every k-point once");
    utils::check(out.shape(0) == _nk && in.shape(1) == out.shape(1),
                 "fft_kR_t::k_to_R_tr: shape mismatch in=({},{}) out=({},{}) nk={}",
                 in.shape(0), in.shape(1), out.shape(0), out.shape(1), _nk);
    // 2. gather into the k-contiguous scratch with the conjugate fill, FFT, scatter with 1/nk
    run_blocks(in.shape(1), _nk, /*forward=*/true, 1.0 / double(_nk), /*perm_out=*/false, out,
               [&](long c0, long b) {
                 for (long i = 0; i < nrow; ++i) {
                   const long p = slot_of_row[i];
                   const long pc = slot_conj_of_row[i];
                   for (long j = 0; j < b; ++j) {
                     const ComplexType v = in(i, c0 + j);
                     _scratch(j, p) = v;
                     if (pc >= 0) _scratch(j, pc) = std::conj(v);
                   }
                 }
               });
#else
    (void)in; (void)k_of_row; (void)kconj_of_row; (void)out;
    utils::check(false, "fft_kR_t::k_to_R_tr: requires an FFTW build");
#endif
  }

  /// out(k, c) = Σ_R e^{+i k·R} in(R, c); out may hold only the first out.shape(0) <= nk k-points
  void R_to_k(::nda::MemoryArrayOfRank<2> auto const& in,
              ::nda::MemoryArrayOfRank<2> auto&& out) {
    apply(in, out, /*forward=*/false, 1.0,
          /*perm_in=*/false, /*perm_out=*/true);
  }

private:
  void apply(::nda::MemoryArrayOfRank<2> auto const& in,
             ::nda::MemoryArrayOfRank<2> auto&& out,
             bool forward, double scale, bool perm_in, bool perm_out) {
#if defined(ENABLE_FFTW)
    // perm_out (R_to_k) may write a prefix of the k rows
    const long nrow_out = out.shape(0);
    utils::check(in.shape(0) == _nk && in.shape(1) == out.shape(1) &&
                 (nrow_out == _nk || (perm_out && nrow_out <= _nk)),
                 "fft_kR_t::apply: shape mismatch in=({},{}) out=({},{}) nk={}",
                 in.shape(0), in.shape(1), out.shape(0), out.shape(1), _nk);
    run_blocks(in.shape(1), nrow_out, forward, scale, perm_out, out,
               [&](long c0, long b) {
                 // gather: _scratch(j, p) = in(r, c0 + j), p = mesh index of row r
                 for (long r = 0; r < _nk; ++r) {
                   const long p = perm_in ? _mesh_of_k[r] : r;
                   for (long j = 0; j < b; ++j) _scratch(j, p) = in(r, c0 + j);
                 }
               });
#else
    (void)in; (void)out; (void)forward; (void)scale; (void)perm_in; (void)perm_out;
    utils::check(false, "fft_kR_t::apply: built without FFTW");
#endif
  }

#if defined(ENABLE_FFTW)
  // Column-blocked transpose + FFT + transpose shared by apply and k_to_R_tr. `gather(c0, b)` fills
  // _scratch(0..b-1, 0..nk-1) with the input columns c0..c0+b-1; the first nrow_out rows are written to out.
  // `out` and the arrays the gather reads may have any strides (a column sub-range of a larger array is fine).
  void run_blocks(long nc, long nrow_out, bool forward, double scale, bool perm_out,
                  ::nda::MemoryArrayOfRank<2> auto&& out, auto&& gather) {
    ComplexType* s = _scratch.data();  // raw buffer for the in-place FFT

    // Process columns in blocks of width <= _block: transpose a block into
    // k-contiguous scratch, FFT in place, then transpose (scatter) back.
    for (long c0 = 0; c0 < nc; c0 += _block) {
      const long b = std::min(_block, nc - c0);
      auto& plan = plan_for_width(b);
      gather(c0, b);
      if (forward) impl::host::fwdfft(plan, s, s);
      else         impl::host::invfft(plan, s, s);
      // scatter (with scale): out(r, c0 + j) = scale * _scratch(j, p)
      for (long r = 0; r < nrow_out; ++r) {
        const long p = perm_out ? _mesh_of_k[r] : r;
        for (long j = 0; j < b; ++j) out(r, c0 + j) = scale * _scratch(j, p);
      }
    }
  }
#endif

#if defined(ENABLE_FFTW)
  // Batched-FFT plan for `width` (<= _block) columns, built on first use and
  // cached. fft_kR_t is reused across LR iterations, so plans are built once.
  fftplan_t& plan_for_width(long width) {
    utils::check(width <= _block, "fft_kR_t: plan width {} exceeds block {}", width, _block);

    // find if plan of desired width already exists
    auto it = _plans.find(width);
    if (it != _plans.end()) return it->second;

    // plan of desired width does not exist, generate one
    // scratch space for FFT, reuse _scratch for all widths
    // (FFT_MEASURE may scribble on it during planning; no live data here)
    auto s4 = ::nda::reshape(_scratch(::nda::range(width), ::nda::range::all),
                             std::array<long, 4>{width, _n[0], _n[1], _n[2]});
    auto plan = create_plan_many(s4, FFT_MEASURE);
    auto [pos, inserted] = _plans.emplace(width, plan);
    return pos->second;
  }
#endif

  // Cache tile for the hand-rolled transpose+FFT+transpose.
  // Columns are processed in groups of _block. Block size 128–256 was empirically optimal.
  long _block = default_block;
  std::array<long, 3> _n = {0, 0, 0};     // MP mesh dimensions (n0, n1, n2)
  long _nk = 0;                           // total k-points = n0*n1*n2
  std::vector<long> _mesh_of_k;           // _mesh_of_k[k] = lexicographic mesh slot of input k-point k
  ::nda::array<ComplexType, 2> _scratch;  // (_block, _nk) k-contiguous transpose buffer for the FFT
#if defined(ENABLE_FFTW)
  // FFT plans keyed by column width; see plan_for_width.
  std::map<long, fftplan_t> _plans;
#endif
};

} // fft
} // math

#endif // NUMERICS_FFT_FFT_KR_HPP
