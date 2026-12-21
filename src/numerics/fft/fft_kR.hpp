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
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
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
 * the LR arrays are (nk, ncols) row-major with k as the SLOW axis, and the k axis
 * is in the mesh order of the k-point list, not in lexicographic Monkhorst-Pack
 * mesh order; no existing wrapper permutes it.
 *  - Strided path (k_to_R_mesh_ordered, R_to_k_clobber: the caller supplies the rows in
 *    mesh order, in place): unnormalized FFTW batched plan with element stride ncols over
 *    blocks of _sblock columns. No transposes.
 *  - Transpose path (k_to_R, k_to_mR, R_to_k): transpose blocks of _block columns into a
 *    k-contiguous scratch, FFT there, scatter back with the row permutation and the scale.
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
    _scratch.resize(_block, _nk + _scratch_pad);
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
    for (auto& [key, p] : _strided_plans) impl::host::destroy_plan(p);
    for (auto& [w, p] : _c2r_plans) impl::host::destroy_plan(p);
    for (auto& [w, p] : _r2c_plans) impl::host::destroy_plan(p);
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

  /// Number of k-points of the mesh.
  long nkpts() const { return _nk; }

  /**
   * k_to_R / k_to_mR / R_to_k on the columns of `runs` only: each run r (members c0, len) is the column range
   * [r.c0, r.c0 + r.len) of (nk, nc); the other columns of `out` are left as they are. For the pivot-pair
   * masked LR kernels, whose active columns are runs of the flattened (P,Q) index.
   */
  template <typename Runs>
  void k_to_R(::nda::MemoryArrayOfRank<2> auto const& in, ::nda::MemoryArrayOfRank<2> auto&& out, Runs const& runs) {
    apply(in, out, /*forward=*/true, 1.0 / double(_nk), /*perm_in=*/true, /*perm_out=*/false, &runs);
  }
  template <typename Runs>
  void k_to_mR(::nda::MemoryArrayOfRank<2> auto const& in, ::nda::MemoryArrayOfRank<2> auto&& out, Runs const& runs) {
    apply(in, out, /*forward=*/false, 1.0 / double(_nk), /*perm_in=*/true, /*perm_out=*/false, &runs);
  }
  template <typename Runs>
  void R_to_k(::nda::MemoryArrayOfRank<2> auto const& in, ::nda::MemoryArrayOfRank<2> auto&& out, Runs const& runs) {
    apply(in, out, /*forward=*/false, 1.0, /*perm_in=*/false, /*perm_out=*/true, &runs);
  }

  /// Number of rows of the half spectrum of the real transforms: n0 n1 (n2/2 + 1).
  long nkpts_half() const { return _n[0] * _n[1] * (_n[2] / 2 + 1); }

  /// Row of the lexicographic mesh slot p in the half spectrum (m0, m1, m2 <= n2/2), or -1 if m2 > n2/2.
  long half_row(long p) const {
    const long m2 = p % _n[2], m01 = p / _n[2];
    return m2 <= _n[2] / 2 ? m01 * (_n[2] / 2 + 1) + m2 : -1;
  }

  /// Mesh slot of -k for the k-point of mesh slot p.
  long minus_slot(long p) const {
    const long m2 = p % _n[2], m1 = (p / _n[2]) % _n[1], m0 = p / (_n[2] * _n[1]);
    return (((_n[0] - m0) % _n[0]) * _n[1] + (_n[1] - m1) % _n[1]) * _n[2] + (_n[2] - m2) % _n[2];
  }

  /**
   * For a real array X(R, c): row and conjugation of every mesh slot s for reading Y(s, c) = Σ_R e^{+i s·R} X(R, c) from the
   * output H of real_to_half: Y(s) = H(half_row(-s)) if -s is in the half spectrum, else conj(H(half_row(s))). Called by
   * the real pair-orbit paths (real_pair_orbits) to unpack the r2c output.
   */
  std::vector<std::pair<long, bool>> real_to_half_read_rows() const {
    std::vector<std::pair<long, bool>> rows(_nk);
    for (long s = 0; s < _nk; ++s) {
      long h = half_row(minus_slot(s));
      rows[s] = h >= 0 ? std::pair<long, bool>{h, false} : std::pair<long, bool>{half_row(s), true};
    }
    return rows;
  }

  /**
   * Complex-to-real transform of a half spectrum: R(r, c) = Σ_s e^{+i s·r} H(s, c), with H(s) of the half-spectrum slots
   * (half_row) given and the others completed by H(-s) = conj H(s), so R is real. For the k -> R transform of a real
   * R(r) = Σ_k e^{-i k·r} X(k) (X(-k) = conj X(k)), row half_row(s) of H holds X(-s), i.e. X of the point whose mesh slot is
   * minus_slot(s). H(nkpts_half, nc) and R(nk, nc) are contiguous, H is not modified. Used by eval_Pi_rpa_perm and
   * eval_Sigma_all_perm for real_pair_orbits; padded scratch as strided_fft.
   */
  void half_to_real(::nda::MemoryArrayOfRank<2> auto const& H, ::nda::MemoryArrayOfRank<2> auto&& R) {
    const long nkh = nkpts_half(), nc = H.shape(1);
    utils::check(H.shape(0) == nkh and R.shape(0) == _nk and R.shape(1) == nc and H.indexmap().is_contiguous() and R.indexmap().is_contiguous(),
                 "fft_kR_t::half_to_real: H must be ({}, nc) and R ({}, nc), both contiguous; got H ({}, {}) R ({}, {})",
                 nkh, _nk, H.shape(0), H.shape(1), R.shape(0), R.shape(1));
    real_strided_fft(const_cast<ComplexType*>(H.data()), R.data(), nc, /*to_real=*/true);   // H is only read when to_real
  }

  /**
   * Real-to-complex R -> k transform on the half spectrum: H(s, c) = Σ_R e^{-i s·R} X(R, c) for the half-spectrum slots s,
   * for real X(nk, nc). The unnormalized k_to_R_mesh_ordered convention, so Σ_R e^{+i s·R} X(R) is read with
   * real_to_half_read_rows. H(nkpts_half, nc) and X(nk, nc) are contiguous, X is not modified.
   */
  void real_to_half(::nda::MemoryArrayOfRank<2> auto const& X, ::nda::MemoryArrayOfRank<2> auto&& H) {
    const long nkh = nkpts_half(), nc = X.shape(1);
    utils::check(H.shape(0) == nkh and X.shape(0) == _nk and H.shape(1) == nc and H.indexmap().is_contiguous() and X.indexmap().is_contiguous(),
                 "fft_kR_t::real_to_half: X must be ({}, nc) and H ({}, nc), both contiguous; got X ({}, {}) H ({}, {})",
                 _nk, nkh, X.shape(0), X.shape(1), H.shape(0), H.shape(1));
    real_strided_fft(H.data(), const_cast<double*>(X.data()), nc, /*to_real=*/false);
  }

  /// Lexicographic mesh slot of input k-point k.
  long mesh_slot(long k) const { return _mesh_of_k[k]; }

  /**
   * In-place k -> R on X(nk, c) whose row mesh_slot(k) holds the data of k-point k, without the 1/nk
   * of k_to_R (the caller folds it into its own scale): X(R, c) = Σ_k e^{-i k·R} X(slot(k), c).
   * No row permutation, no transposes. padded_scratch: see strided_fft.
   */
  void k_to_R_mesh_ordered(::nda::MemoryArrayOfRank<2> auto&& X, bool padded_scratch = false) {
    utils::check(X.shape(0) == _nk && X.indexmap().is_contiguous(),
                 "fft_kR_t::k_to_R_mesh_ordered: X must be contiguous with nk={} rows, got {}", _nk, X.shape(0));
    strided_fft(X.data(), X.shape(1), /*forward=*/true, padded_scratch);
  }

  /**
   * In-place R -> k on X(nk, c), the mirror of k_to_R_mesh_ordered: X(slot(k), c) = Σ_R e^{+i k·R} X(R, c) for every
   * k-point of the mesh (row p of the result is the k-point with mesh slot p). No row permutation, no 1/nk.
   * padded_scratch: see strided_fft.
   */
  void R_to_k_mesh_ordered(::nda::MemoryArrayOfRank<2> auto&& X, bool padded_scratch = false) {
    utils::check(X.shape(0) == _nk && X.indexmap().is_contiguous(),
                 "fft_kR_t::R_to_k_mesh_ordered: X must be contiguous with nk={} rows, got {}", _nk, X.shape(0));
    strided_fft(X.data(), X.shape(1), /*forward=*/false, padded_scratch);
  }

  /**
   * R_to_k that overwrites `in` with its transform and copies out.shape(0) <= nk k rows to `out`:
   * out(k, c) = Σ_R e^{+i k·R} in(R, c). Same result as R_to_k, but the FFT runs in place on `in`
   * (strided, no transposes), so `in` is destroyed and must not alias `out`.
   */
  void R_to_k_clobber(::nda::MemoryArrayOfRank<2> auto&& in, ::nda::MemoryArrayOfRank<2> auto&& out) {
    const long nrow_out = out.shape(0);
    utils::check(in.shape(0) == _nk && in.shape(1) == out.shape(1) && nrow_out <= _nk,
                 "fft_kR_t::R_to_k_clobber: shape mismatch in=({},{}) out=({},{}) nk={}",
                 in.shape(0), in.shape(1), out.shape(0), out.shape(1), _nk);
    utils::check(in.indexmap().is_contiguous() && out.indexmap().is_contiguous(),
                 "fft_kR_t::R_to_k_clobber: arrays must be contiguous");
    // (ranks without columns hold null data pointers)
    utils::check(in.size() == 0 || in.data() != out.data(), "fft_kR_t::R_to_k_clobber: in and out must not alias");
    // 1. strided in-place FFT of `in`: row p of the result is the k-point with mesh slot p
    strided_fft(in.data(), in.shape(1), /*forward=*/false);
    // 2. out(k, :) = in(slot(k), :)
    for (long r = 0; r < nrow_out; ++r) out(r, ::nda::range::all) = in(_mesh_of_k[r], ::nda::range::all);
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

  // Transform of all columns (runs == nullptr) or of the column runs of *runs (members c0, len)
  template <typename Runs = void>
  void apply(::nda::MemoryArrayOfRank<2> auto const& in,
             ::nda::MemoryArrayOfRank<2> auto&& out,
             bool forward, double scale, bool perm_in, bool perm_out, Runs const* runs = nullptr) {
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

    // Process the columns [cbeg, cend) in blocks of width <= _block: transpose a block into
    // k-contiguous scratch, FFT in place, then transpose (scatter) back.
    auto apply_range = [&](long cbeg, long cend) {
      utils::check(cbeg >= 0 && cend <= nc, "fft_kR_t::apply: column range [{}, {}) outside [0, {})", cbeg, cend, nc);
      for (long c0 = cbeg; c0 < cend; c0 += _block) {
        const long b = std::min(_block, cend - c0);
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
    };
    if constexpr (std::is_void_v<Runs>) {
      apply_range(0, nc);
    } else {
      for (auto const& run : *runs) apply_range(run.c0, run.c0 + run.len);
    }
#else
    (void)in; (void)out; (void)forward; (void)scale; (void)perm_in; (void)perm_out; (void)runs;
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
    const int n[3] = {int(_n[0]), int(_n[1]), int(_n[2])};
    const int ld = int(_nk + _scratch_pad);
    ComplexType* s = _scratch.data();
    auto plan = impl::host::create_plan_many<3>(n, int(width), s, nullptr, 1, ld,
                                                s, nullptr, 1, ld, FFT_MEASURE);
    auto [pos, inserted] = _plans.emplace(width, plan);
    return pos->second;
  }
#endif

  /**
   * In-place unnormalized batched 3D FFT of the columns of a (nk, nc) row-major array whose rows
   * are in mesh order. Columns are processed in blocks of _sblock with element stride nc.
   *
   * padded_scratch: each block of _pblock columns is copied to _pscratch, whose rows are _pblock + _scratch_pad
   * long, transformed there and copied back. In place, a row stride nc*16 B with a large power-of-two factor maps
   * the nk rows of a block onto a few cache sets: on the orbit-aligned Pi layout of pivot_permutation (GaP nb118,
   * nk 512, 96 ranks) the k->R FFT took 2.2-3.0x the per-column time of the other blocks for nc = 12288 (2^12 x 3)
   * and 13824 (2^9 x 27), and those ranks set the Pi time. With the scratch every block costs the same per column.
   * The FFT runs on another stride and plan, so the result may differ from the in-place one at round-off (on GaP
   * nb118 the self-energy was bitwise equal). Used by eval_Pi_rpa_perm and eval_Sigma_all_perm (pivot_permutation)
   * only, so that the default path stays bitwise unchanged.
   */
  void strided_fft(ComplexType* X, long nc, bool forward, bool padded_scratch = false) {
    if (padded_scratch) {
      const long ld = _pblock + _scratch_pad;
      if (_pscratch.size() == 0) _pscratch.resize(_nk, ld);
      ComplexType* S = _pscratch.data();
      for (long c0 = 0; c0 < nc; c0 += _pblock) {
        const long b = std::min(_pblock, nc - c0);
        // 1. S(k, 0:b) = X(k, c0:c0+b)
        for (long k = 0; k < _nk; ++k) std::copy_n(X + k * nc + c0, b, S + k * ld);
        // 2. in-place batched FFT of the b columns of S (element stride ld)
        auto& plan = strided_plan(b, ld, S);
        if (forward) impl::host::fwdfft(plan, S, S);
        else         impl::host::invfft(plan, S, S);
        // 3. X(k, c0:c0+b) = S(k, 0:b)
        for (long k = 0; k < _nk; ++k) std::copy_n(S + k * ld, b, X + k * nc + c0);
      }
      return;
    }
    for (long c0 = 0; c0 < nc; c0 += _sblock) {
      const long b = std::min(_sblock, nc - c0);
      ComplexType* blk = X + c0;
      auto& plan = strided_plan(b, nc, blk);
      if (forward) impl::host::fwdfft(plan, blk, blk);
      else         impl::host::invfft(plan, blk, blk);
    }
  }

  /**
   * Batched real 3D transform of the columns of H (nkpts_half, nc) <-> R (nk, nc) through scratch arrays whose rows are
   * _pblock + _scratch_pad long (the padded scratch of strided_fft): to_real: R = c2r(H), H is read only; else H = r2c(R), R is read only.
   * Blocks of _pblock columns are copied to the scratch, transformed there and copied back.
   */
  void real_strided_fft(ComplexType* H, double* R, long nc, bool to_real) {
    const long nkh = nkpts_half(), ld = _pblock + _scratch_pad;
    if (_rscratch_h.size() == 0) { _rscratch_h.resize(nkh, ld); _rscratch_r.resize(_nk, ld); }
    ComplexType* Sh = _rscratch_h.data();
    double* Sr = _rscratch_r.data();
    for (long c0 = 0; c0 < nc; c0 += _pblock) {
      const long b = std::min(_pblock, nc - c0);
      auto& plan = real_plan(b, ld, to_real);
      if (to_real) {
        // 1. Sh(h, 0:b) = H(h, c0:c0+b); 2. Sr = c2r(Sh); 3. R(k, c0:c0+b) = Sr(k, 0:b)
        for (long h = 0; h < nkh; ++h) std::copy_n(H + h * nc + c0, b, Sh + h * ld);
        impl::host::fwdfft(plan, Sh, Sr);
        for (long k = 0; k < _nk; ++k) std::copy_n(Sr + k * ld, b, R + k * nc + c0);
      } else {
        // 1. Sr(k, 0:b) = R(k, c0:c0+b); 2. Sh = r2c(Sr); 3. H(h, c0:c0+b) = Sh(h, 0:b)
        for (long k = 0; k < _nk; ++k) std::copy_n(R + k * nc + c0, b, Sr + k * ld);
        impl::host::fwdfft(plan, Sr, Sh);
        for (long h = 0; h < nkh; ++h) std::copy_n(Sh + h * ld, b, H + h * nc + c0);
      }
    }
  }

  // Plan of the real transform of `width` columns on the real scratch (_rscratch_h, _rscratch_r, both with element stride ld),
  // c2r (to_real) or r2c, built on first use and cached. FFTW planning overwrites the scratch, which holds no live data then.
  fftplan_t& real_plan(long width, long ld, bool to_real) {
    auto& plans = to_real ? _c2r_plans : _r2c_plans;
    auto it = plans.find(width);
    if (it != plans.end()) return it->second;
    const int n[3] = {int(_n[0]), int(_n[1]), int(_n[2])};
    ComplexType* Sh = _rscratch_h.data();
    double* Sr = _rscratch_r.data();
    auto plan = to_real ? impl::host::create_plan_many<3>(n, int(width), Sh, nullptr, int(ld), 1, Sr, nullptr, int(ld), 1, FFT_MEASURE)
                        : impl::host::create_plan_many<3>(n, int(width), Sr, nullptr, int(ld), 1, Sh, nullptr, int(ld), 1, FFT_MEASURE);
    return plans.emplace(width, plan).first->second;
  }

  // In-place strided batched-FFT plan for `width` columns of an (nk, nc) array, cached by (width, nc,
  // 64-byte alignment of the block): fftw_execute_dft requires the planned alignment. FFT_MEASURE
  // overwrites its array, so it plans on a calloc'ed dummy with the actual alignment; only the
  // pages the plan touches become resident.
  fftplan_t& strided_plan(long width, long nc, ComplexType const* blk) {
    const int al = int(reinterpret_cast<std::uintptr_t>(blk) % 64);
    auto key = std::make_tuple(width, nc, al);
    auto it = _strided_plans.find(key);
    if (it != _strided_plans.end()) return it->second;

    const size_t bytes = size_t((_nk - 1) * nc + width) * sizeof(ComplexType) + 128;
    char* raw = static_cast<char*>(std::calloc(bytes, 1));
    utils::check(raw != nullptr, "fft_kR_t: cannot allocate the FFT planning dummy of {} bytes", bytes);
    auto a = reinterpret_cast<std::uintptr_t>(raw);
    ComplexType* dummy = reinterpret_cast<ComplexType*>(raw + (al + 64 - a % 64) % 64);
    const int n[3] = {int(_n[0]), int(_n[1]), int(_n[2])};
    auto plan = impl::host::create_plan_many<3>(n, int(width), dummy, nullptr, int(nc), 1,
                                                dummy, nullptr, int(nc), 1, FFT_MEASURE);
    std::free(raw);
    return _strided_plans.emplace(key, plan).first->second;
  }

  // Cache tile for the hand-rolled transpose+FFT+transpose.
  // Columns are processed in groups of _block. Block size 128–256 was empirically optimal.
  long _block = 128;
  // Column block of the strided path; the GS Pi FFT time was the same for 64 to 1024 (gap113, 96 ranks).
  long _sblock = 512;
  // Column block of the padded-scratch strided path (see strided_fft)
  long _pblock = 64;
  // Padding (in elements) of the scratch row length: a power-of-two row length (nk = 512 -> 8 KiB)
  // maps the transposed writes to one cache set (transposes 1.6-2.6x slower in a micro-benchmark).
  static constexpr long _scratch_pad = 4;
  std::array<long, 3> _n = {0, 0, 0};     // MP mesh dimensions (n0, n1, n2)
  long _nk = 0;                           // total k-points = n0*n1*n2
  std::vector<long> _mesh_of_k;           // _mesh_of_k[k] = lexicographic mesh slot of input k-point k
  ::nda::array<ComplexType, 2> _scratch;  // (_block, _nk + _scratch_pad) k-contiguous transpose buffer for the FFT
  ::nda::array<ComplexType, 2> _pscratch; // (_nk, _pblock + _scratch_pad) buffer of the padded-scratch strided path
  ::nda::array<ComplexType, 2> _rscratch_h; // (nkpts_half, _pblock + _scratch_pad) half-spectrum buffer of the real transforms
  ::nda::array<double, 2> _rscratch_r;      // (_nk, _pblock + _scratch_pad) real-space buffer of the real transforms
#if defined(ENABLE_FFTW)
  // FFT plans keyed by column width; see plan_for_width.
  std::map<long, fftplan_t> _plans;
  // Strided FFT plans keyed by (width, nc, block alignment); see strided_plan.
  std::map<std::tuple<long, long, int>, fftplan_t> _strided_plans;
  // Real-transform plans keyed by column width; see real_plan.
  std::map<long, fftplan_t> _c2r_plans, _r2c_plans;
#endif
};

} // fft
} // math

#endif // NUMERICS_FFT_FFT_KR_HPP
