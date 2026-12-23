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


#ifndef COQUI_IAFT_UTILS_HPP
#define COQUI_IAFT_UTILS_HPP

#include <string>
#include <string_view>

#include "configuration.hpp"
#include "h5/h5.hpp"
#include "nda/nda.hpp"
#include "IAFT.hpp"
#include "utilities/check.hpp"

namespace imag_axes_ft {

  class IAFT; // forward declaration

  namespace test_utils {

    /**
     * Construct a Green's function at a given imaginary time with a known analytical form for testing IAFT. 
     * The convention of t is [-1, 1] which maps to the physical imaginary time [0, beta]. 
     */
    nda::matrix<ComplexType> gfun_tau(int norb, double beta, double t, bool ph_sym = false);

    /**
     * Construct a Green's function at a given Matsubara frequency with a known analytical form for testing IAFT.
     * The convention for n is that n = (2k + 1) for fermions and n = 2k for bosons, where k is an integer. 
     */
    nda::matrix<ComplexType> gfun_iw(int norb, double beta, int n, imag_axes_ft::stats_e stat, bool ph_sym = false);

    /**
     * Build Green's function on the imaginary time mesh with a known analytical form for testing IAFT.
     * The convention of t is [-1, 1] which maps to the physical imaginary time [0, beta].
     */
    nda::array<ComplexType, 3> build_g_tau(
      const nda::MemoryArrayOfRank<1> auto &tau_mesh, double beta, int norb, bool ph_sym = false) {

      auto nts = tau_mesh.size();
      // only construct the first half of the tau points for particle-hole symmetry. 
      if (ph_sym) nts = (nts % 2 == 0) ? nts / 2 : nts / 2 + 1; 

      auto G_t_ref = nda::array<ComplexType, 3>(nts, norb, norb);
      for (int it = 0; it < nts; ++it) {
        G_t_ref(it, nda::range::all, nda::range::all) = gfun_tau(norb, beta, tau_mesh(it), ph_sym);
      }

      return G_t_ref;
    }

    nda::array<ComplexType, 3> build_g_iw(
      const nda::MemoryArrayOfRank<1> auto &wn_mesh, double beta, imag_axes_ft::stats_e stat, 
      int norb, bool ph_sym = false) {

      auto nw = wn_mesh.size();
      // only construct positive Matsubara frequencies for particle-hole symmetry. 
      int iw_shift = (ph_sym)? nw / 2 : 0;
      if (ph_sym) nw = (nw % 2 == 0) ? nw / 2 : nw / 2 + 1; 

      auto G_w_ref = nda::array<ComplexType, 3>(nw, norb, norb);
      for (int iw = 0; iw < nw; ++iw) {
        G_w_ref(iw, nda::range::all, nda::range::all) =
          gfun_iw(norb, beta, int(wn_mesh(iw+iw_shift)), stat, ph_sym);
      }

      return G_w_ref;
    }

  } // namespace test_utils

  /**
   * Index of -iω_n on the Matsubara grid of `stats`: wn_mesh(minus_w(n)) = -wn_mesh(n).
   * Used to pair c(iω_n) with c(-iω_n) (the τ-domain conjugate transpose, FT[A(τ)†](iω_n) = A(-iω_n)†),
   * which is representable only if the grid is closed under negation; aborts otherwise.
   *
   * @param FT    - IAFT whose grid is paired
   * @param stats - [INPUT] statistics: fermion or boson
   * @return (nw) index of -iω_n for each node n
   */
  inline nda::array<long, 1> minus_w_indices(IAFT const& FT, stats_e stats) {
    nda::array<long, 1> wn = (stats == fermion) ? nda::array<long, 1>(FT.wn_mesh_f())
                                                : nda::array<long, 1>(FT.wn_mesh_b());
    const long nw = wn.size();
    nda::array<long, 1> minus_w(nw);
    minus_w() = -1;
    // 1. Search the partner of every node; 2. every node must have one
    for (long n = 0; n < nw; ++n)
      for (long m = 0; m < nw; ++m)
        if (wn(m) == -wn(n)) { minus_w(n) = m; break; }
    for (long n = 0; n < nw; ++n)
      utils::check(minus_w(n) >= 0,
                   "minus_w_indices: the Matsubara grid is not closed under negation "
                   "(no partner for index {}, wn = {}), so c(iw) and c(-iw) cannot be paired.",
                   n, wn(n));
    return minus_w;
  }

  /**
   * Fermionic Matsubara sum (1/β) Σ_n c(iω_n) = -c(τ = β⁻) of a function on the fermionic ω grid.
   *
   * The second form is the one computed: c(iω_n) -> c(τ) by w_to_tau (or w_to_tau_w_weighted), then c(β⁻).
   * On a DLR grid the sum over the nw_f nodes is defined only through such a fit. Use `w_weighted = true` for
   * G-like c (decaying as 1/ω): w_to_tau_w_weighted is the fit that forms Dm = -G(β⁻) from G(iω_n)
   * (lr_dyson, compute_Nelec), and the closing is linear in c, so for c(iω_n) = Σ_ij conj(A_ij) B_ij(iω_n)
   * with an ω-independent A it returns Σ_ij conj(A_ij) Dm_ij[B] exactly. On IR the two fits are the same.
   *
   * @param FT         - IAFT whose grid c lives on
   * @param c_w        - [INPUT] (nw_f, 1), already reduced over ranks by the caller
   * @param stats      - [INPUT] statistics: fermion only (tau_to_beta is fermionic); aborts for boson
   * @param w_weighted - [INPUT] use the |ω|-weighted fit w_to_tau_w_weighted instead of w_to_tau
   * @return (1/β) Σ_n c(iω_n)
   */
  inline ComplexType matsubara_sum(IAFT const& FT, nda::array<ComplexType, 2> const& c_w, stats_e stats,
                                   bool w_weighted = false) {
    utils::check(stats == fermion, "matsubara_sum: only the fermionic sum is implemented (tau_to_beta is fermionic).");
    nda::array<ComplexType, 2> c_tau(FT.nt_f(), 1);
    nda::array<ComplexType, 1> c_beta(1);
    // 1. c(iω_n) -> c(τ); 2. -c(β⁻)
    if (w_weighted)
      FT.w_to_tau_w_weighted(c_w, c_tau, stats);
    else
      FT.w_to_tau(c_w, c_tau, stats);
    FT.tau_to_beta(c_tau, c_beta);
    return -c_beta(0);
  }

  /**
   * Reconstruct IAFT object from the metadata in CoQui checkpoint file. A DLR grid is put on the nodes stored in the file,
   * also if this build would select others.
   * @return IAFT
   */
  IAFT read_iaft(std::string scf_file, bool print_meta_log = true);

  /**
   * Compare a mesh stored in a checkpoint against the same mesh of a grid rebuilt from
   * that checkpoint's scalar metadata. 
   *
   * @param label    - mesh name to use in the report
   * @param scf_file - checkpoint path, for the report
   * @param stored   - mesh read back from the checkpoint
   * @param rebuilt  - mesh of the freshly constructed IAFT
   * @param tol      - absolute tolerance on node values
   * @return true when the meshes agree
   */
  bool compare_mesh(std::string_view label, std::string const& scf_file,
                    nda::array<double, 1> const& stored,
                    nda::array<double, 1> const& rebuilt,
                    double tol);

  /**
   * Overload for the integer Matsubara index meshes
   *
   * @param label    - mesh name to use in the report
   * @param scf_file - checkpoint path, for the report
   * @param stored   - mesh read back from the checkpoint
   * @param rebuilt  - mesh of the freshly constructed IAFT
   * @return true when the meshes agree
   */
  bool compare_mesh(std::string_view label, std::string const& scf_file,
                    nda::array<long, 1> const& stored,
                    nda::array<long, 1> const& rebuilt);

  /**
   * Verify that the tau/iwn meshes stored in a checkpoint match those of the IAFT
   * rebuilt from the same checkpoint's metadata, and abort if they do not.
   *
   * read_iaft moves a DLR grid to the stored nodes before this check, so for DLR it fails if the numbers of nodes differ
   * (other poles). An IR grid is rebuilt from (beta, wmax, prec) and has to reproduce the stored one.
   *
   * @param iaft_grp - the checkpoint's "imaginary_fourier_transform" group
   * @param ft       - IAFT rebuilt from that group's scalar metadata
   * @param scf_file - checkpoint path, used in the messages
   */
  void validate_grid_against_checkpoint(h5::group const& iaft_grp, IAFT const& ft,
                                        std::string const& scf_file);


} // imag_axes_ft



#endif //COQUI_IAFT_UTILS_HPP
