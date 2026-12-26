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
#include "utilities/kpoint_utils.hpp"

#if defined(ENABLE_FFTW)
#include "numerics/fft/fft_define.hpp"
#include "numerics/fft/fftw.h"
#include "numerics/fft/nda.hpp"
#endif

namespace math {
namespace fft {

/**
 * Blocked-FFT replacement for the dense k<->R Fourier-transform gemms (gemm(f_Rk, ·) / gemm(f_kR, ·)).
 *
 * The arrays are (nk, ncols) row-major with k as the SLOW axis. Main paths:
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
 * Works for a uniform, full Monkhorst-Pack mesh, Gamma-centered or shifted by half a step, k = (n + s/2) / N with
 * s in {0,1}^3; otherwise the constructor errors. The FFT slot of k is n, so on a shifted mesh the complex transforms
 * return Σ_n e^{-+2 pi i n·R/N} X(n) = e^{+-i k0·R} Σ_k e^{-+i k·R} X(k), k0 = s / (2N), with 0 <= R_a < N_a. The phase
 * cancels in the products taken by the complex paths (G W -> Sigma, G conj(G) -> Pi), and every array multiplied by one
 * of these has to come from the same transforms. The real transforms (half_to_real, real_to_half,
 * k_to_q_pair_density) return the true real R-space arrays e^{-i k0·R} X~(R).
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
    // Callers check is_full_mp_mesh or guarantee a full mesh, and handle the Γ-only case.
    utils::check(_nk > 1,
                 "fft_kR_t: single-k (Γ-only) grid; the caller must handle this as a do-nothing copy");

    // Build _mesh_of_k and validate the grid (see validate_mesh).
    const std::string mesh_error = validate_mesh(kpts_cart, lattv, kp_grid, _mesh_of_k, _half_shift);
    utils::check(mesh_error.empty(), "fft_kR_t: {}", mesh_error);
    _scratch.resize(_block, _nk + _scratch_pad);
    // e^{-i k0·R} of the lexicographic R, k0 = s / (2N): takes e^{+i k0·R} X(R) of an FFT over the slots to X(R)
    if (shifted()) {
      _shift_phase.resize(_nk);
      for (long p = 0; p < _nk; ++p) {
        const std::array<long, 3> R = {p / (_n[2] * _n[1]), (p / _n[2]) % _n[1], p % _n[2]};
        double x = 0.0;
        for (int a = 0; a < 3; ++a) x += double(_half_shift[a] * R[a]) / double(_n[a]);
        _shift_phase[p] = ComplexType(std::cos(M_PI * x), -std::sin(M_PI * x));
      }
    }
#else
    (void)kpts_cart; (void)lattv; (void)kp_grid;
    utils::check(false, "fft_kR_t: requires an FFTW build");
#endif
  }

  /**
   * Can fft_kR_t be built on this k-point set? True iff it is the full Monkhorst-Pack mesh, Gamma-centered or shifted
   * by half a step (every point on the mesh, each mesh slot hit exactly once), i.e. exactly when the constructor does
   * not abort. Never aborts.
   * @param kpts_cart - [INPUT] k-points in CARTESIAN coordinates (nk, 3)
   * @param lattv     - [INPUT] lattice vectors as rows (3, 3)
   * @param kp_grid   - [INPUT] MP mesh dimensions (3)
   */
  static bool is_full_mp_mesh(::nda::ArrayOfRank<2> auto const& kpts_cart,
                              ::nda::ArrayOfRank<2> auto const& lattv,
                              ::nda::ArrayOfRank<1> auto const& kp_grid) {
    std::vector<long> mesh_of_k;
    std::array<long, 3> half_shift;
    return validate_mesh(kpts_cart, lattv, kp_grid, mesh_of_k, half_shift).empty();
  }

  /**
   * Lexicographic mesh slot of every point of a list on the full Gamma-centered MP mesh (aborts otherwise, also on a
   * shifted mesh: the callers pass q lists). Gives the output rows of k_to_q_pair_density without building an engine on that list.
   * @param kpts_cart - [INPUT] k-points in CARTESIAN coordinates (nk, 3)
   * @param lattv     - [INPUT] lattice vectors as rows (3, 3)
   * @param kp_grid   - [INPUT] MP mesh dimensions (3)
   */
  static ::nda::array<long, 1> mesh_slots(::nda::ArrayOfRank<2> auto const& kpts_cart,
                                          ::nda::ArrayOfRank<2> auto const& lattv,
                                          ::nda::ArrayOfRank<1> auto const& kp_grid) {
    std::vector<long> mesh_of_k;
    std::array<long, 3> half_shift;
    const std::string mesh_error = validate_mesh(kpts_cart, lattv, kp_grid, mesh_of_k, half_shift);
    utils::check(mesh_error.empty(), "fft_kR_t::mesh_slots: {}", mesh_error);
    utils::check(half_shift == std::array<long, 3>{0, 0, 0}, "fft_kR_t::mesh_slots: the list is a shifted mesh");
    ::nda::array<long, 1> slots(long(mesh_of_k.size()));
    for (long k = 0; k < slots.size(); ++k) slots(k) = mesh_of_k[k];
    return slots;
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

  // On a mesh shifted by half a step, k = k0 + n/N with mesh slot n, the complex transforms (k_to_R, k_to_mR, R_to_k and their
  // runs, mesh_ordered and clobber variants) are FFTs over the slots n, 0 <= R_a < N_a: k_to_R returns e^{+i k0·R} times the
  // sum written below, k_to_mR e^{-i k0·R} times it, and R_to_k takes an input that carries e^{+i k0·R}. The factors cancel in
  // G(R) conj G(R) and in (G(R) W(R)) -> k with W on the q mesh. The real transforms (half_to_real, real_to_half,
  // k_to_q_pair_density) include the factor.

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
   * out(q, c) = Σ_R e^{+i q·R} Z(R, c) with Z(R, c) = T_a(R, c) T_b(R, c) and
   * T_x(R, c) = (1/nk) Σ_{k∈BZ} e^{-i k·R} in_x_full(k, c), for the output k-points whose mesh slots are q_slot.
   * The inputs are Hermitian over the mesh (T(-k) = conj T(k)), so T(R) and Z(R) are real; the build relies on that
   * (see the packing below). Each block of columns goes through k -> R, the pointwise product and R -> q inside the scratch of
   * this object, so the (nk, nc) array of T(R) or Z(R) is never stored. The inputs are time-reversal-reduced: row i holds T at
   * k-list index k_of_row(i), and if kconj_of_row(i) >= 0 the k-list index kconj_of_row(i) (the time-reversal image
   * -k) holds conj(in(i, c)); every k-list index must be filled exactly once (checked), and a self-conjugate k
   * (TRIM) has kconj_of_row = -1 and its row is taken as real (its imaginary part is dropped and recorded, see
   * take_trim_defect). If `in_b` is the same array as `in_a` (same data pointer) then Z = T_a² and the second transform
   * is skipped.
   * Packing (two real columns per complex FFT; the existing complex plans, no r2c/c2r): the columns j = 2m and 2m + 1 of a
   * tile share the scratch row m, which holds the packed field F_{2m} + i F_{2m+1} (store_packed). Both k -> R and R -> q
   * run on the packed rows: after k -> R, T_{2m}(R) = Re and T_{2m+1}(R) = Im of the packed row (T real), the product is
   * packed again as Y_m(R) = Z_{2m}(R) + i Z_{2m+1}(R) with Z_j = T_{a,j} T_{b,j}, and after R -> q
   *   (1)  Z_{2m}(q)   = [Y_m(q) + conj(Y_m(-q))] / 2,
   *        Z_{2m+1}(q) = [Y_m(q) - conj(Y_m(-q))] / (2i),
   * because Z_j(R) is real, so Z_j(-q) = conj(Z_j(q)) and conj(Y_m(-q)) = Z_{2m}(q) - i Z_{2m+1}(q).
   * The result equals that of the complex transforms of the conj-filled full-mesh inputs up to round-off (not bitwise).
   * Called by the ISDF build (thc::get_ZquG_Cquv_fft_shared_memory) for the pair density at the IBZ q. The existing
   * k_to_R + R_to_k pair covers the same transform but needs the full (nk, nc) array of T(R) between the two calls
   * (the largest buffer of the build) and the full-mesh input, i.e. the conjugate images stored. `out` may alias the
   * columns of `in_a` or `in_b`: a block is read before it is written. The output loop is not run_blocks' scatter,
   * because the Hadamard product and the second FFT sit between the first FFT and the scatter.
   * @param in_a, in_b   - [INPUT]  (nrow, nc)
   * @param k_of_row     - [INPUT]  k-list index of each row of the inputs (nrow)
   * @param kconj_of_row - [INPUT]  k-list index of the time-reversal image of each row, or -1 (nrow)
   * @param q_slot       - [INPUT]  mesh slot of output row r (mesh_slots of the output k list), at least out.shape(0) entries
   * @param out          - [OUTPUT] (nq <= nk, nc)
   */
  void k_to_q_pair_density(::nda::MemoryArrayOfRank<2> auto const& in_a,
                           ::nda::MemoryArrayOfRank<2> auto const& in_b,
                           ::nda::ArrayOfRank<1> auto const& k_of_row,
                           ::nda::ArrayOfRank<1> auto const& kconj_of_row,
                           ::nda::ArrayOfRank<1> auto const& q_slot,
                           ::nda::MemoryArrayOfRank<2> auto&& out) {
#if defined(ENABLE_FFTW)
    const long nrow = in_a.shape(0);
    const bool same_leg = (in_b.data() == in_a.data());
    utils::check(in_b.shape(0) == nrow && in_b.shape(1) == in_a.shape(1),
                 "fft_kR_t::k_to_q_pair_density: shape mismatch in_a=({},{}) in_b=({},{})",
                 in_a.shape(0), in_a.shape(1), in_b.shape(0), in_b.shape(1));
    utils::check(out.shape(0) <= _nk && in_a.shape(1) == out.shape(1) && q_slot.shape(0) >= out.shape(0),
                 "fft_kR_t::k_to_q_pair_density: shape mismatch in=({},{}) out=({},{}) nk={} nq_slot={}",
                 in_a.shape(0), in_a.shape(1), out.shape(0), out.shape(1), _nk, q_slot.shape(0));
    // tile t = columns [t * _block, t * _block + b) of the inputs and of out
    const long nc = in_a.shape(1);
    const long ntile = (nc + _block - 1) / _block;
    k_to_q_pair_density(
        ntile, [&](long t) { return std::min(_block, nc - t * _block); }, k_of_row, kconj_of_row, q_slot, out.shape(0),
        same_leg,
        [&](long t, long b, ComplexType* sa, ComplexType* sb, long ld, std::vector<long> const& slot,
            std::vector<long> const& slot_conj) {
          gather_tr(in_a, slot, slot_conj, t * _block, b, sa, ld, 0);
          if (!same_leg) gather_tr(in_b, slot, slot_conj, t * _block, b, sb, ld, 1);
        },
        [&](long t, long b, auto const& z) {
          const long c0 = t * _block;
          for (long r = 0; r < out.shape(0); ++r)
            for (long j = 0; j < b; ++j) out(r, c0 + j) = z(r, j);
        });
#else
    (void)in_a; (void)in_b; (void)k_of_row; (void)kconj_of_row; (void)q_slot; (void)out;
    utils::check(false, "fft_kR_t::k_to_q_pair_density: requires an FFTW build");
#endif
  }

  /**
   * The fused k -> R, T_a T_b, R -> q of the array overload (with its packing of two real columns per FFT), on tiles that
   * `load` builds and `store` consumes, so that the (nrow, nc) input and the (nq, nc) output need not exist as arrays (the
   * ISDF build with isdf_pivot_symmetry computes the columns of a tile from the IBZ data it reads). Tile t < ntile has at
   * most _block columns, in any order of t.
   * Called by the array overload above and by thc::get_ZquG_Cquv_fft_shared_memory (every use_fft_kR build).
   * @param ntile        - [INPUT]  number of tiles this rank handles
   * @param width        - [INPUT]  long(long t): number of columns b <= _block of tile t. It is asked before load(t), because
   *                                the FFT plan of the new width (ceil(b/2) packed rows) is measured on the scratch
   * @param k_of_row, kconj_of_row - [INPUT] as of the array overload: each row of the logical input is the k-list index
   *                                 k_of_row(i), with its time-reversal image kconj_of_row(i) or -1
   * @param q_slot       - [INPUT]  mesh slot of output row r, at least nq entries
   * @param nq           - [INPUT]  number of output rows (<= nk)
   * @param same_leg     - [INPUT]  true: Z = T_a², `load` fills s_a only (s_b == s_a) and the second FFT is skipped
   * @param load         - [INPUT]  void(long t, long b, ComplexType* s_a, ComplexType* s_b, long ld, slot, slot_conj): writes
   *                                 T_x(k, column j of tile t) for every row i and column j < b by
   *                                 store_packed(s_x, ld, j, slot[i], slot_conj[i], value), j ascending within a row i
   * @param store        - [INPUT]  void(long t, long b, z): z(r, j) = Z(q_slot(r), column j of tile t) for r < nq, j < b
   */
  template <class Width, class Load, class Store>
  void k_to_q_pair_density(long ntile, Width&& width, ::nda::ArrayOfRank<1> auto const& k_of_row,
                           ::nda::ArrayOfRank<1> auto const& kconj_of_row,
                           ::nda::ArrayOfRank<1> auto const& q_slot, long nq, bool same_leg, Load&& load,
                           Store&& store) {
#if defined(ENABLE_FFTW)
    utils::check(nq <= _nk && q_slot.shape(0) >= nq,
                 "fft_kR_t::k_to_q_pair_density: nq={} must be <= nk={} and <= the {} entries of q_slot", nq, _nk, q_slot.shape(0));
    for (long r = 0; r < nq; ++r)
      utils::check(q_slot(r) >= 0 && q_slot(r) < _nk, "fft_kR_t::k_to_q_pair_density: q_slot({}) = {} out of range", r, q_slot(r));
    auto [slot_of_row, slot_conj_of_row] = tr_slots(k_of_row.shape(0), k_of_row, kconj_of_row);
    const long ld = _nk + _scratch_pad;
    const double scale = 1.0 / double(_nk);
    ComplexType* sa = _scratch.data();
    ComplexType* sb = same_leg ? sa : second_scratch();
    // mesh slot of -q of every output row, for the unpacking (1)
    std::vector<long> mq_slot(nq);
    for (long r = 0; r < nq; ++r) mq_slot[r] = minus_slot(q_slot(r), _n, {0, 0, 0});   // the q mesh is not shifted
    for (long t = 0; t < ntile; ++t) {
      // 1. T_x(k, c) of the tile, k -> R on the packed rows: scratch(m, R) = T_{2m}(R) + i T_{2m+1}(R), T real
      const long b = width(t);
      const long npair = (b + 1) / 2;
      auto& plan = plan_for_width(npair);
      load(t, b, sa, sb, ld, slot_of_row, slot_conj_of_row);
      impl::host::fwdfft(plan, sa, sa);
      if (!same_leg) impl::host::fwdfft(plan, sb, sb);
      // on a shifted k mesh, e^{-i k0·R} takes the transformed rows back to the real T(R), Z = T_a T_b is periodic in R
      if (shifted())
        for (long m = 0; m < npair; ++m)
          for (long p = 0; p < _nk; ++p) {
            sa[m * ld + p] *= _shift_phase[p];
            if (!same_leg) sb[m * ld + p] *= _shift_phase[p];
          }
      // 2. Y_m(R) = Z_{2m}(R) + i Z_{2m+1}(R), Z_j = T_{a,j} T_{b,j}, in place in the first scratch
      for (long m = 0; m < npair; ++m)
        for (long p = 0; p < _nk; ++p) {
          const ComplexType ta = scale * sa[m * ld + p];
          const ComplexType tb = same_leg ? ta : scale * sb[m * ld + p];
          sa[m * ld + p] = ComplexType(ta.real() * tb.real(), ta.imag() * tb.imag());
        }
      // 3. R -> q of the packed rows: Y_m(q) = Σ_R e^{+iqR} Y_m(R)
      impl::host::invfft(plan, sa, sa);
      // 4. unpack with (1) at q and -q
      store(t, b, [&](long r, long j) {
        const ComplexType y = sa[(j / 2) * ld + q_slot(r)];
        const ComplexType yc = std::conj(sa[(j / 2) * ld + mq_slot[r]]);
        return (j % 2 == 0) ? 0.5 * (y + yc) : ComplexType(0.0, -0.5) * (y - yc);
      });
    }
#else
    (void)ntile; (void)width; (void)k_of_row; (void)kconj_of_row; (void)q_slot; (void)nq; (void)same_leg; (void)load; (void)store;
    utils::check(false, "fft_kR_t::k_to_q_pair_density: requires an FFTW build");
#endif
  }

  /// out(k, c) = Σ_R e^{+i k·R} in(R, c)
  void R_to_k(::nda::MemoryArrayOfRank<2> auto const& in,
              ::nda::MemoryArrayOfRank<2> auto&& out) {
    apply(in, out, /*forward=*/false, 1.0,
          /*perm_in=*/false, /*perm_out=*/true);
  }

  /// Number of k-points of the mesh.
  long nkpts() const { return _nk; }
  /// Width of the column blocks of the scratch: the most columns a k_to_q_pair_density tile has.
  long block_width() const { return _block; }

  /**
   * Writes one value T_j(k) of the tile scratch of k_to_q_pair_density in its packed form: the columns 2m and 2m + 1 share the
   * row m, which holds T_{2m} + i T_{2m+1}; the time-reversal image slot_conj >= 0 gets the conjugate of each field. The
   * even column assigns and the odd column adds, so a loader writes j ascending for each row of T, and every slot of the
   * mesh is assigned by the even column (slot and slot_conj of the rows cover the mesh once). A self-conjugate row
   * (slot_conj < 0, T(k) must be real there) keeps only Re v. For each leg, the largest |Im v| and the largest |v| over the
   * self-conjugate rows are recorded for take_trim_defect.
   * Called by the load callables of k_to_q_pair_density (thc::get_ZquG_Cquv_fft_shared_memory and the array overload).
   * @param s          - [OUTPUT] tile scratch with rows of ld elements
   * @param j          - [INPUT]  column of the tile (0 <= j < b)
   * @param slot       - [INPUT]  mesh slot of the k-point of v
   * @param slot_conj  - [INPUT]  mesh slot of its time-reversal image, or -1 (self-conjugate)
   * @param v          - [INPUT]  T(k) of the column j
   * @param leg        - [INPUT]  0: first leg (a), 1: second leg (b) of the pair density; selects the record of the defect
   */
  void store_packed(ComplexType* s, long ld, long j, long slot, long slot_conj, ComplexType v, int leg) {
    // 1. self-conjugate row: record the defect of the real-field assumption and the scale of this leg there
    if (slot_conj < 0) {
      _trim_im2[leg]  = std::max(_trim_im2[leg], v.imag() * v.imag());
      _trim_abs2[leg] = std::max(_trim_abs2[leg], std::norm(v));
      v = ComplexType(v.real(), 0.0);
    }
    // 2. field j % 2 of the row j / 2, and its conjugate image
    ComplexType* row = s + (j / 2) * ld;
    if (j % 2 == 0) {
      row[slot] = v;
      if (slot_conj >= 0) row[slot_conj] = std::conj(v);
    } else {
      row[slot] += ComplexType(-v.imag(), v.real());
      if (slot_conj >= 0) row[slot_conj] += ComplexType(v.imag(), v.real());
    }
  }

  /**
   * {max|Im T|, max|T|} of leg a, then of leg b, over the self-conjugate rows of the values written by store_packed since the
   * last call, then resets. The caller all-reduces the four numbers over its ranks and compares max|Im T| / max|T| of each leg
   * (0 where max|T| = 0) with its tolerance: the packed transform is exact only if T(k) is real at the self-conjugate k.
   */
  std::array<double, 4> take_trim_defect() {
    std::array<double, 4> d{std::sqrt(_trim_im2[0]), std::sqrt(_trim_abs2[0]), std::sqrt(_trim_im2[1]), std::sqrt(_trim_abs2[1])};
    _trim_im2 = {0.0, 0.0};
    _trim_abs2 = {0.0, 0.0};
    return d;
  }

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

  /// Whether the mesh is shifted by half a step along some direction.
  bool shifted() const { return _half_shift != std::array<long, 3>{0, 0, 0}; }

  /// Mesh slot of -k for the k-point of mesh slot p: (-n - s) mod N.
  long minus_slot(long p) const { return minus_slot(p, _n, _half_shift); }

  /**
   * For a real array X(R, c): row and conjugation of every mesh slot s for reading Y(s, c) = Σ_R e^{+i s·R} X(R, c) from the
   * output H of real_to_half: Y(s) = H(half_row(-s)) if -s is in the half spectrum, else conj(H(half_row(s))). Called by
   * eval_Pi_rpa_perm and eval_Sigma_all_perm to unpack the r2c output.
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
   * eval_Sigma_all_perm; padded scratch as strided_fft.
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
   * R_to_k that overwrites `in` with its transform and copies the nk k rows to `out`:
   * out(k, c) = Σ_R e^{+i k·R} in(R, c). Same result as R_to_k, but the FFT runs in place on `in`
   * (strided, no transposes), so `in` is destroyed and must not alias `out`.
   */
  void R_to_k_clobber(::nda::MemoryArrayOfRank<2> auto&& in,
                      ::nda::MemoryArrayOfRank<2> auto&& out) {
    utils::check(in.shape(0) == _nk && out.shape(0) == _nk && in.shape(1) == out.shape(1),
                 "fft_kR_t::R_to_k_clobber: shape mismatch in=({},{}) out=({},{}) nk={}",
                 in.shape(0), in.shape(1), out.shape(0), out.shape(1), _nk);
    utils::check(in.indexmap().is_contiguous() && out.indexmap().is_contiguous(),
                 "fft_kR_t::R_to_k_clobber: arrays must be contiguous");
    // (ranks without columns hold null data pointers)
    utils::check(in.size() == 0 || in.data() != out.data(), "fft_kR_t::R_to_k_clobber: in and out must not alias");
    // 1. strided in-place FFT of `in`: row p of the result is the k-point with mesh slot p
    strided_fft(in.data(), in.shape(1), /*forward=*/false);
    // 2. out(k, :) = in(slot(k), :)
    for (long r = 0; r < _nk; ++r) out(r, ::nda::range::all) = in(_mesh_of_k[r], ::nda::range::all);
  }

private:
  /**
   * Map each k-point to its lexicographic MP-mesh slot and validate the grid.
   * Called by the constructor (which aborts on an error), by is_full_mp_mesh and by mesh_slots.
   * @param mesh_of_k  - [OUTPUT] mesh_of_k[k] = mesh slot of k-point k (valid if the result is empty)
   * @param half_shift - [OUTPUT] s of k = (n + s/2) / N, read off the first point (valid if the result is empty)
   * @return empty string if the points are the full mesh, Gamma-centered or half shifted, else the reason it is not
   */
  static std::string validate_mesh(::nda::ArrayOfRank<2> auto const& kpts_cart,
                                   ::nda::ArrayOfRank<2> auto const& lattv,
                                   ::nda::ArrayOfRank<1> auto const& kp_grid,
                                   std::vector<long>& mesh_of_k,
                                   std::array<long, 3>& half_shift) {
    half_shift = {0, 0, 0};
    const std::array<long, 3> n = {kp_grid(0), kp_grid(1), kp_grid(2)};
    const long nk = n[0] * n[1] * n[2];
    if (kpts_cart.shape(0) != nk)
      return fmt::format("k-point count {} does not match the MP-mesh product {}",
                         kpts_cart.shape(0), nk);
    constexpr double tpi = 2.0 * M_PI;
    constexpr double tol = 1e-8;
    mesh_of_k.assign(nk, 0);
    std::vector<bool> seen(nk, false);
    // crystal coordinate of the k-point q along the direction i: k·a_i / 2π
    auto crys = [&](long q, int i) {
      return (kpts_cart(q, 0) * lattv(i, 0) + kpts_cart(q, 1) * lattv(i, 1) + kpts_cart(q, 2) * lattv(i, 2)) / tpi;
    };
    // the shift of the mesh, read off the first point
    ::nda::stack_array<double, 3> k0 = {crys(0, 0), crys(0, 1), crys(0, 2)};
    half_shift = utils::half_shift(k0, kp_grid);
    for (long q = 0; q < nk; ++q) {
      std::array<long, 3> m;
      for (int i = 0; i < 3; ++i) {
        double md = crys(q, i) * n[i] - 0.5 * double(half_shift[i]);
        long mi = std::llround(md);
        if (std::abs(md - double(mi)) > tol)
          return fmt::format("non-Monkhorst-Pack k-grid or a shift other than half a step not supported "
                             "(crystal coord times mesh, after the shift of the first point: {})", md);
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
    utils::check(in.shape(0) == _nk && out.shape(0) == _nk &&
                 in.shape(1) == out.shape(1),
                 "fft_kR_t::apply: shape mismatch in=({},{}) out=({},{}) nk={}",
                 in.shape(0), in.shape(1), out.shape(0), out.shape(1), _nk);
    const long nc = in.shape(1);

    // Transform the columns [cbeg, cend)
    auto apply_range = [&](long cbeg, long cend) {
      utils::check(cbeg >= 0 && cend <= nc, "fft_kR_t::apply: column range [{}, {}) outside [0, {})", cbeg, cend, nc);
      run_blocks(cbeg, cend, forward, scale, perm_out, out,
                 [&](long c0, long b) {
                   // gather: _scratch(j, p) = in(r, c0 + j), p = mesh index of row r
                   for (long r = 0; r < _nk; ++r) {
                     const long p = perm_in ? _mesh_of_k[r] : r;
                     for (long j = 0; j < b; ++j) _scratch(j, p) = in(r, c0 + j);
                   }
                 });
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
  // Mesh slots of the rows of a time-reversal-reduced input and of their images (-1: none), for k_to_q_pair_density.
  // Aborts unless every slot of the mesh is filled exactly once.
  auto tr_slots(long nrow, ::nda::ArrayOfRank<1> auto const& k_of_row,
                ::nda::ArrayOfRank<1> auto const& kconj_of_row) const {
    utils::check(k_of_row.shape(0) == nrow && kconj_of_row.shape(0) == nrow,
                 "fft_kR_t: row maps must have nrow={} entries", nrow);
    std::vector<long> slot_of_row(nrow), slot_conj_of_row(nrow, -1);
    std::vector<int> filled(_nk, 0);
    for (long i = 0; i < nrow; ++i) {
      utils::check(k_of_row(i) >= 0 && k_of_row(i) < _nk, "fft_kR_t: k_of_row({}) out of range", i);
      slot_of_row[i] = _mesh_of_k[k_of_row(i)];
      ++filled[slot_of_row[i]];
      if (kconj_of_row(i) >= 0) {
        utils::check(kconj_of_row(i) < _nk, "fft_kR_t: kconj_of_row({}) out of range", i);
        slot_conj_of_row[i] = _mesh_of_k[kconj_of_row(i)];
        ++filled[slot_conj_of_row[i]];
      }
    }
    utils::check(std::all_of(filled.begin(), filled.end(), [](int f) { return f == 1; }),
                 "fft_kR_t: the rows and their time-reversal images must fill every k-point once");
    return std::make_pair(std::move(slot_of_row), std::move(slot_conj_of_row));
  }

  // Packed rows of the tile scratch: s(j / 2, slot_of_row[i]) holds T_{2m}(k) + i T_{2m+1}(k), and the conjugate image the
  // conjugate of each field, for the b columns c0.. of the rows i (s has rows of ld = _nk + _scratch_pad elements)
  void gather_tr(::nda::MemoryArrayOfRank<2> auto const& in, std::vector<long> const& slot_of_row,
                 std::vector<long> const& slot_conj_of_row, long c0, long b, ComplexType* s, long ld, int leg) {
    for (long i = 0; i < in.shape(0); ++i)
      for (long j = 0; j < b; ++j) store_packed(s, ld, j, slot_of_row[i], slot_conj_of_row[i], in(i, c0 + j), leg);
  }

  // Second buffer of k_to_q_pair_density for the packed rows of the second leg (ceil(_block / 2) rows of the layout of
  // _scratch), with the same 64-byte alignment as _scratch (FFTW's new-array execute with the plans made on _scratch
  // requires the planned alignment), allocated on first use.
  ComplexType* second_scratch() {
    const long n = ((_block + 1) / 2) * (_nk + _scratch_pad);
    if (_scratch_b.empty()) _scratch_b.resize(n + 4);
    auto* p = _scratch_b.data();
    while ((reinterpret_cast<std::uintptr_t>(p) - reinterpret_cast<std::uintptr_t>(_scratch.data())) % 64 != 0) ++p;
    return p;
  }
#endif

#if defined(ENABLE_FFTW)
  // Column-blocked transpose + FFT + transpose used by apply, for the columns [cbeg, cend).
  // `gather(c0, b)` fills _scratch(0..b-1, 0..nk-1) with the input columns c0..c0+b-1; the nk rows are
  // written to out. `out` and the arrays the gather reads may have any strides (a column sub-range of a larger
  // array is fine).
  void run_blocks(long cbeg, long cend, bool forward, double scale, bool perm_out,
                  ::nda::MemoryArrayOfRank<2> auto&& out, auto&& gather) {
    ComplexType* s = _scratch.data();  // raw buffer for the in-place FFT
    for (long c0 = cbeg; c0 < cend; c0 += _block) {
      const long b = std::min(_block, cend - c0);
      auto& plan = plan_for_width(b);
      gather(c0, b);
      if (forward) impl::host::fwdfft(plan, s, s);
      else         impl::host::invfft(plan, s, s);
      // scatter (with scale): out(r, c0 + j) = scale * _scratch(j, p)
      for (long r = 0; r < _nk; ++r) {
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
    if (shifted()) { shifted_real_fft(H, R, nc, to_real); return; }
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

  /**
   * real_strided_fft on a shifted mesh, where the FFT over the slots returns e^{+i k0·R} times the real X(R), so c2r/r2c
   * do not apply: two real columns share one complex FFT over all nk slots. to_real: R_a + i R_b = e^{-i k0·R}
   * FFT[X_a + i X_b], X read from H by real_to_half_read_rows. Else Y = e^{+i k0·R}-weighted inverse FFT of X_a + i X_b,
   * Y_a(k) = [Y(k) + conj Y(-k)]/2, Y_b(k) = [Y(k) - conj Y(-k)]/2i, and row half_row(t) of H gets Y(minus_slot(t)).
   * The half-spectrum row set holds k or -k for every k, as on a Gamma-centered mesh.
   * Called by real_strided_fft (half_to_real, real_to_half).
   */
  void shifted_real_fft(ComplexType* H, double* R, long nc, bool to_real) {
    const long nkh = nkpts_half(), ld = _pblock + _scratch_pad;
    if (_pscratch.size() == 0) _pscratch.resize(_nk, ld);
    ComplexType* S = _pscratch.data();
    const auto rows = real_to_half_read_rows();
    std::vector<long> mslot(_nk);
    for (long p = 0; p < _nk; ++p) mslot[p] = minus_slot(p);
    for (long c0 = 0; c0 < nc; c0 += 2 * _pblock) {
      const long b = std::min(2 * _pblock, nc - c0);
      const long npair = (b + 1) / 2;
      auto& plan = strided_plan(npair, ld, S);
      if (to_real) {
        // 1. S(k, m) = X_a(k) + i X_b(k) of the columns a = c0 + 2m, b = a + 1
        for (long p = 0; p < _nk; ++p) {
          const auto [h, cj] = rows[p];
          const ComplexType* x = H + h * nc + c0;
          for (long m = 0; m < npair; ++m) {
            const ComplexType xa = cj ? std::conj(x[2 * m]) : x[2 * m];
            const ComplexType xb = 2 * m + 1 < b ? (cj ? std::conj(x[2 * m + 1]) : x[2 * m + 1]) : ComplexType(0.0);
            S[p * ld + m] = ComplexType(xa.real() - xb.imag(), xa.imag() + xb.real());
          }
        }
        impl::host::fwdfft(plan, S, S);
        // 2. R_a + i R_b = e^{-i k0·R} S(R, m)
        for (long p = 0; p < _nk; ++p)
          for (long m = 0; m < npair; ++m) {
            const ComplexType z = _shift_phase[p] * S[p * ld + m];
            R[p * nc + c0 + 2 * m] = z.real();
            if (2 * m + 1 < b) R[p * nc + c0 + 2 * m + 1] = z.imag();
          }
      } else {
        // 1. S(R, m) = e^{+i k0·R} [X_a(R) + i X_b(R)]
        for (long p = 0; p < _nk; ++p)
          for (long m = 0; m < npair; ++m) {
            const ComplexType x(R[p * nc + c0 + 2 * m], 2 * m + 1 < b ? R[p * nc + c0 + 2 * m + 1] : 0.0);
            S[p * ld + m] = std::conj(_shift_phase[p]) * x;
          }
        // 2. Y(k) = Σ_R e^{+2 pi i n·R/N} S(R)
        impl::host::invfft(plan, S, S);
        // 3. unpack Y_a, Y_b at the points stored in the half spectrum
        for (long t = 0; t < _nk; ++t) {
          const long h = half_row(t);
          if (h < 0) continue;
          const long p = mslot[t];
          for (long m = 0; m < npair; ++m) {
            const ComplexType y = S[p * ld + m], yc = std::conj(S[mslot[p] * ld + m]);
            H[h * nc + c0 + 2 * m] = 0.5 * (y + yc);
            if (2 * m + 1 < b) H[h * nc + c0 + 2 * m + 1] = ComplexType(0.0, -0.5) * (y - yc);
          }
        }
      }
    }
  }

  // Mesh slot of -k for the point of slot p on the mesh N shifted by s/2: (-m - s) mod N.
  static long minus_slot(long p, std::array<long, 3> const& n, std::array<long, 3> const& s) {
    const long m2 = p % n[2], m1 = (p / n[2]) % n[1], m0 = p / (n[2] * n[1]);
    return (((2 * n[0] - m0 - s[0]) % n[0]) * n[1] + (2 * n[1] - m1 - s[1]) % n[1]) * n[2] + (2 * n[2] - m2 - s[2]) % n[2];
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
  long _block = default_block;
  // Column block of the strided path; the GS Pi FFT time was the same for 64 to 1024 (gap113, 96 ranks).
  static constexpr long _sblock = 512;
  // Column block of the padded-scratch strided path (see strided_fft)
  static constexpr long _pblock = 64;
  // Padding (in elements) of the scratch row length: a power-of-two row length (nk = 512 -> 8 KiB)
  // maps the transposed writes to one cache set (transposes 1.6-2.6x slower in a micro-benchmark).
  static constexpr long _scratch_pad = 4;
  std::array<long, 3> _n = {0, 0, 0};     // MP mesh dimensions (n0, n1, n2)
  std::array<long, 3> _half_shift = {0, 0, 0}; // s: the mesh points are (n + s/2) / N
  std::vector<ComplexType> _shift_phase;  // e^{-i k0·R} per lexicographic R, k0 = s / (2N); empty if not shifted
  long _nk = 0;                           // total k-points = n0*n1*n2
  std::vector<long> _mesh_of_k;           // _mesh_of_k[k] = lexicographic mesh slot of input k-point k
  ::nda::array<ComplexType, 2> _scratch;  // (_block, _nk + _scratch_pad) k-contiguous transpose buffer for the FFT
  // squares of the largest |Im v| and |v| over the self-conjugate rows written by store_packed, per leg
  std::array<double, 2> _trim_im2 = {0.0, 0.0}, _trim_abs2 = {0.0, 0.0};
  std::vector<ComplexType> _scratch_b;    // second transpose buffer of k_to_q_pair_density (see second_scratch)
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
