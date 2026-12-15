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

#include <array>
#include <cmath>
#include <map>
#include <string>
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
  /**
   * @param kpts_cart - [INPUT] k-points in CARTESIAN coordinates (nk, 3)
   * @param lattv     - [INPUT] lattice vectors as rows (3, 3)
   * @param kp_grid   - [INPUT] MP mesh dimensions (3)
   * @param block     - [INPUT] columns per transpose block (cache tile)
   */
  fft_kR_t(::nda::ArrayOfRank<2> auto const& kpts_cart,
           ::nda::ArrayOfRank<2> auto const& lattv,
           ::nda::ArrayOfRank<1> auto const& kp_grid,
           long block = 128)
    : _block(block) {
#if defined(ENABLE_FFTW)
    _n[0] = kp_grid(0); _n[1] = kp_grid(1); _n[2] = kp_grid(2);
    _nk = _n[0] * _n[1] * _n[2];
    // Callers check is_full_mp_mesh or guarantee a full mesh, and handle the Γ-only case.
    utils::check(_nk > 1,
                 "fft_kR_t: single-k (Γ-only) grid; the caller must handle this as a do-nothing copy");

    // Build _mesh_of_k and validate the grid (see validate_mesh).
    const std::string mesh_error = validate_mesh(kpts_cart, lattv, kp_grid, _mesh_of_k);
    utils::check(mesh_error.empty(), "fft_kR_t: {}", mesh_error);
    _scratch.resize(_block, _nk);
#else
    (void)kpts_cart; (void)lattv; (void)kp_grid;
    utils::check(false, "fft_kR_t: requires an FFTW build");
#endif
  }

  /**
   * Can fft_kR_t be built on this k-point set? True iff it is the full Gamma-centered
   * Monkhorst-Pack mesh (every point on the mesh, each mesh slot hit exactly once),
   * i.e. exactly when the constructor does not abort. Never aborts.
   * For MF->kpts() the symmetry class already enforces nkpts == prod(kp_grid) and a
   * regular grid (bz_symmetry.hpp), so this returns false there only for a shifted mesh.
   * @param kpts_cart - [INPUT] k-points in CARTESIAN coordinates (nk, 3)
   * @param lattv     - [INPUT] lattice vectors as rows (3, 3)
   * @param kp_grid   - [INPUT] MP mesh dimensions (3)
   */
  static bool is_full_mp_mesh(::nda::ArrayOfRank<2> auto const& kpts_cart,
                              ::nda::ArrayOfRank<2> auto const& lattv,
                              ::nda::ArrayOfRank<1> auto const& kp_grid) {
    std::vector<long> mesh_of_k;
    return validate_mesh(kpts_cart, lattv, kp_grid, mesh_of_k).empty();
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

  /// out(k, c) = Σ_R e^{+i k·R} in(R, c); out may hold only the first out.shape(0) <= nk k-points
  void R_to_k(::nda::MemoryArrayOfRank<2> auto const& in,
              ::nda::MemoryArrayOfRank<2> auto&& out) {
    apply(in, out, /*forward=*/false, 1.0,
          /*perm_in=*/false, /*perm_out=*/true);
  }

private:
  /**
   * Map each k-point to its lexicographic MP-mesh slot and validate the grid.
   * Called by the constructor (which aborts on an error) and by is_full_mp_mesh.
   * @param mesh_of_k - [OUTPUT] mesh_of_k[k] = mesh slot of k-point k (valid if the result is empty)
   * @return empty string if the points are the full Gamma-centered mesh, else the reason it is not
   */
  static std::string validate_mesh(::nda::ArrayOfRank<2> auto const& kpts_cart,
                                   ::nda::ArrayOfRank<2> auto const& lattv,
                                   ::nda::ArrayOfRank<1> auto const& kp_grid,
                                   std::vector<long>& mesh_of_k) {
    const std::array<long, 3> n = {kp_grid(0), kp_grid(1), kp_grid(2)};
    const long nk = n[0] * n[1] * n[2];
    if (kpts_cart.shape(0) != nk)
      return fmt::format("k-point count {} does not match the MP-mesh product {}",
                         kpts_cart.shape(0), nk);
    constexpr double tpi = 2.0 * M_PI;
    constexpr double tol = 1e-8;
    mesh_of_k.assign(nk, 0);
    std::vector<bool> seen(nk, false);
    for (long q = 0; q < nk; ++q) {
      std::array<long, 3> m;
      for (int i = 0; i < 3; ++i) {
        // crystal coordinate: k·a_i / 2π
        double kcry = (kpts_cart(q, 0) * lattv(i, 0) +
                       kpts_cart(q, 1) * lattv(i, 1) +
                       kpts_cart(q, 2) * lattv(i, 2)) / tpi;
        double md = kcry * n[i];
        long mi = std::llround(md);
        if (std::abs(md - double(mi)) > tol)
          return fmt::format("shifted / non-Monkhorst-Pack k-grid not supported "
                             "(k-point not on the Gamma-centered MP mesh, crystal coord {})", md);
        mi %= n[i];
        if (mi < 0) mi += n[i];
        m[i] = mi;
      }
      long p = (m[0] * n[1] + m[1]) * n[2] + m[2];
      if (seen[p])
        return "k-point set is not the full MP mesh (duplicate mesh slot; symmetry-reduced?)";
      seen[p] = true;
      mesh_of_k[q] = p;
    }
    return "";
  }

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
    utils::check(in.indexmap().is_contiguous() && out.indexmap().is_contiguous(),
                 "fft_kR_t::apply: arrays must be contiguous");
    const long nc = in.shape(1);
    ComplexType* s = _scratch.data();  // raw buffer for the in-place FFT

    // Process columns in blocks of width <= _block: transpose a block into
    // k-contiguous scratch, FFT in place, then transpose (scatter) back.
    for (long c0 = 0; c0 < nc; c0 += _block) {
      const long b = std::min(_block, nc - c0);
      auto& plan = plan_for_width(b);
      // gather: _scratch(j, p) = in(r, c0 + j), p = mesh index of row r
      for (long r = 0; r < _nk; ++r) {
        const long p = perm_in ? _mesh_of_k[r] : r;
        for (long j = 0; j < b; ++j) _scratch(j, p) = in(r, c0 + j);
      }
      if (forward) impl::host::fwdfft(plan, s, s);
      else         impl::host::invfft(plan, s, s);
      // scatter (with scale): out(r, c0 + j) = scale * _scratch(j, p)
      for (long r = 0; r < nrow_out; ++r) {
        const long p = perm_out ? _mesh_of_k[r] : r;
        for (long j = 0; j < b; ++j) out(r, c0 + j) = scale * _scratch(j, p);
      }
    }
#else
    (void)in; (void)out; (void)forward; (void)scale; (void)perm_in; (void)perm_out;
    utils::check(false, "fft_kR_t::apply: built without FFTW");
#endif
  }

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
  long _block = 128;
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
