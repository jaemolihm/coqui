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


#ifndef COQUI_UNFOLD_BZ_H
#define COQUI_UNFOLD_BZ_H

#include <array>
#include <optional>
#include <vector>
#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/h5.hpp"
#include "h5/h5.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/shared_array/nda.hpp"

#include "IO/app_loggers.h"
#include "utilities/mpi_context.h"
#include "utilities/symmetry.hpp"
#include "mean_field/MF.hpp"

/** Utilities for Brillioun zone unfolding **/

namespace methods {
  using mpi_context_t = utils::mpi_context_t<>;

  /**
   * Unfold mbpt solutions of bdft from IBZ to the full BZ
   * @param context - [INPUT]
   * @param mf - [INPUT] mean-field instance for all the metadata of the system
   * @param scf_output - [INPUT/OUTPUT] h5 file where bdft solutions stored.
   *                     The unfolded solution will be written into the same file.
   */
  void unfold_bz(utils::mpi_context_t<mpi3::communicator> &context, mf::MF &mf, std::string scf_output);
  /**
   * Unfolding BZ implementation details for dyson-type solutions
   * @param iter - [INPUT] which scf iteration for BZ unfolding
   */
  void unfold_dyson_solution(utils::mpi_context_t<mpi3::communicator> &context, mf::MF &mf, std::string filename, long iter);
  /**
   * Unfolding BZ implementation details for quasiparticle-type solutions
   * @param iter - [INPUT] which scf iteration for BZ unfolding
   */
  void unfold_qp_solution(utils::mpi_context_t<mpi3::communicator> &context, mf::MF &mf, std::string filename, long iter);

  /**
   * BZ unfolding for dynamic Hamiltonian, e.g. Green's function and self-energy
   * @param dataset - [INPUT] target dataset in the bdft h5 file
   * @return unfolding dynamic Hamiltonian in a shared-memory array: (t, s, k, i, j)
   */
  auto unfold_dynamic_hamiltonian(utils::mpi_context_t<mpi3::communicator> &context, mf::MF &mf, std::string filename, std::string dataset)
  -> math::shm::shared_array<nda::array_view<ComplexType,5>>;
  /**
   * BZ unfolding for quasiparticle energies
   * @return unfolding qp energies in a shared-memory array: (s, k, i)
   */
  auto unfold_qp_energy(utils::mpi_context_t<mpi3::communicator> &context, mf::MF &mf, std::string filename, long iter)
  -> math::shm::shared_array<nda::array_view<ComplexType,3>>;
  /**
   * BZ unfolding for static Hamiltonian
   * @param dataset - [INPUT] target dataset in the bdft h5 file
   * @param include_H0 - [INPUT] whether to include the non-interacting Hamiltonian in the output
   * @return unfolding static Hamiltonian in a shared-memory array: (s, k, i, j)
   */
  auto unfold_1e_hamiltonian(utils::mpi_context_t<mpi3::communicator> &context, mf::MF &mf,
                             std::string filename, std::string dataset, bool include_H0=false)
  -> math::shm::shared_array<nda::array_view<ComplexType,4>>;

  /**
   * Unfold the wavefunctions of a mf instance w/ symmetry and overwrite the ones of
   * a mf instance w/o symmetry.
   *
   * Restrictions on mf_sym and mf_nosym:
   * 1. the full BZ and the number of spins should be consistent.
   * 2. mf_nosym.nbnd <= mf_sum.nbnd
   *
   * Note that k-points in mf_sym and mf_nosym are allowed to have shifts
   *
   * @param mf_sym   - [INPUT] qe mf system with space-group symmetries
   * @param mf_nosym - [INPUT/OUTPUT] qe mf system without space-group symmetries
   */
  void unfold_wfc(mf::MF& mf_sym, mf::MF& mf_nosym);
  void check_is_G(double ni_d, double nj_d, double nk_d);

} // methods

namespace mf {
  /**
   * Write the unfolded mean field of a symmetry-reduced mean-field system as a bdft h5 file.
   *
   * The file has the k list of mf (same order, unfolded k vectors), the identity as its only symmetry, no time
   * reversal and nkpts_ibz = nkpts. Its orbitals at k are those returned by mf.get_orbital_set('w', is, k, ...),
   * i.e. the IBZ orbitals rotated to k (conjugated at time-reversal k), the orbital gauge in which an IBZ
   * calculation on mf is solved. The local pseudopotential is copied from mf. The nonlocal projectors at k are copied
   * from the group Hamiltonian/<pp_type>/fullbz of the h5 file of mf (written by pw2coqui add_pp_fullbz, or carried
   * from the parent into an augmented h5), which holds
   * the projectors at every full-BZ k_qe: k = k_qe + G0 (G0 a reciprocal lattice vector), and the stored
   * projector at k_qe with Miller index mill_qe is beta(k_qe + mill_qe), so the projector at k has the Miller index
   * mill = mill_qe - G0 = mill_qe - (k - k_qe), so that mill + k = mill_qe + k_qe.
   * k_weight is 1/nkpts at every k. Aborts if the h5 file of mf has no such group, or if a k of mf
   * is not in its k list. Only symmorphic systems (force_symmorphic) and npol = 1 are supported.
   * An augmented mf (basis augmentation, bdft h5) is unfolded with its flags, per-band fit weights and Kohn-Sham
   * matrix Orbitals/H_KS_skij (IBZ k copied to every k of its star, conjugated at time-reversal k). Its full-BZ
   * projectors are the group copied from the pw2coqui h5 of its parent when the basis was written.
   * Called by Python mean_field.unfold_mf (Mf.unfold_mf); the file is the mean field of post_proc.unfold_checkpoint.
   *
   * With store_parent_symmetry the file also carries the point-group operations of mf (group ParentSymmetry/:
   * Cartesian rotations R_cart (nsym, 3, 3), acting on cartesian k and r as x -> R x, and the fractional
   * translations ft (nsym, 3) in crystal coordinates), which the identity-only symmetry of the unfolded mean field
   * has dropped; read_parent_symmetry returns them (the little-group W blocks of run_lr / run_phonon with w_irrep_blocks read them). The other datasets are the same as without it.
   *
   * @param mf       - [INPUT] mean-field instance with nkpts_ibz < nkpts
   * @param filename - [INPUT] name of the output h5 file; load it with make_mf(..., "bdft")
   * @param store_parent_symmetry - [INPUT] also write the ParentSymmetry/ group (default: not written)
   */
  void unfold_mf(MF &mf, std::string filename, bool store_parent_symmetry=false);

  /// Abort unless `mf` can be taken to the full BZ: symmetry-reduced, nbnd_aux = 0, npol = 1 (no spinor rotation is
  /// applied), and Orbitals/H_KS_skij if augmented. Shared by unfold_mf and the in-memory view Mf.full_bz_view;
  /// `caller` starts the message.
  void check_unfoldable(MF const& mf, std::string const& caller);

  /// Point group of the symmetry-reduced mean field that an unfolded mean field was written from (unfold_mf with
  /// store_parent_symmetry): operation i maps cartesian x to R_cart[i] x; ft(i, :) is System/BZ/Symmetries/s{i}/ft as stored (the only consumer uses the operations with ft = 0).
  struct parent_symmetry_t {
    nda::array<double,3> R_cart;  ///< Cartesian rotations (nsym, 3, 3)
    nda::array<double,2> ft;                   ///< fractional translations (nsym, 3), crystal coordinates
  };

  /**
   * Read the ParentSymmetry/ group of the unfolded mean-field file `filename` (written by unfold_mf with
   * store_parent_symmetry). Called by broadcast_parent_symmetry (w_irrep_blocks), on the root rank only; returns std::nullopt if the
   * file has no such group.
   */
  std::optional<parent_symmetry_t> read_parent_symmetry(std::string const& filename);

  /// Collective read for symmetry-aware calculations on an unfolded mesh.
  parent_symmetry_t broadcast_parent_symmetry(boost::mpi3::communicator& comm, MF const& mf);

  /// All parent operations in file order, expressed in the crystal basis.
  std::vector<utils::symm_op> parent_symmetry_ops(parent_symmetry_t const& ps, MF const& mf);
  std::vector<utils::symm_op> parent_symmetry_ops(boost::mpi3::communicator& comm, MF const& mf);

  /// Build an identity-only full-BZ bz_symm preserving exact k-point order of `parent`.
  bz_symm make_identity_bz_symm(MF const& parent);

  /// Kohn-Sham matrix of an augmented `parent` at every k, H_full (nspin, nkpts, nb, nb) with nb <= parent.nbnd():
  /// H_KS(k) = H_KS(kp_to_ibz(k)), conjugated at time-reversal k (the orbital gauge of the unfolded basis). Returns the
  /// stored band count. The calling rank performs the h5 read. Used by unfold_mf and by the parent_unfold_view reader.
  long unfold_hks_matrix(MF const& parent, nda::array_view<ComplexType, 4> H_full);

  /**
   * Velocity matrix v(k) = <m|-i[r_x,H0]|n> of the IBZ mean field `parent` at every full-BZ k, into
   * v0_full (nspin, nkpts, 3, nbnd, nbnd). The orbital at k' = S k is the orbital at k_ibz with its plane-wave
   * coefficients moved from G to G' (conjugated at a time-reversal k'), so (k'+G')_cart = R (k+G)_cart gives
   *   v(k') = R v(k_ibz),   v(k') = -R conj(v(k_ibz)) at a time-reversal k'.
   * Called by unfold_mf, so that the unfolded file carries the v0 that run_lr_efield reads, and by the
   * full-BZ view reader (bdft_readonly::read_v0_from_parent).
   */
  void rotate_v0_to_full_bz(MF const& parent, nda::array_view<ComplexType, 5> v0_full);

  /// Build parent_symmetry_t (R_cart, ft) in memory from `parent` without HDF5 ParentSymmetry.
  parent_symmetry_t parent_symmetry_from_mf(MF const& parent);

  /// Verify Hamiltonian/<pp_type>/fullbz exists in `mf`'s HDF5 file and return pp_type.
  std::string check_full_bz_projectors(MF const& mf);

} // mf


#endif //COQUI_UNFOLD_BZ_H
