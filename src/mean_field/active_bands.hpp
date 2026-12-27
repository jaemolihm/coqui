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

#ifndef MEANFIELD_ACTIVE_BANDS_HPP
#define MEANFIELD_ACTIVE_BANDS_HPP

#include <algorithm>
#include <cmath>
#include <format>
#include <string>
#include <vector>

#include <nda/nda.hpp>
#include <nda/h5.hpp>
#include <h5/h5.hpp>

#include "utilities/check.hpp"
#include "utilities/symmetry.hpp"
#include "IO/app_loggers.h"

namespace mf
{

/**
 * Expands the per-IBZ-k active band counts to the full BZ (nbnd_k(ik) = nbnd_k_ibz(kp_to_ibz(ik))) and zeroes the
 * eigenvalues and occupations of the padded bands [nbnd_k(ik), nbnd). A padded band must be empty.
 * Called by qe_system::set_nbnd_k and bdft_system::set_nbnd_k, which hold the same (nbnd, eigval, occ, kp_to_ibz);
 * nbnd_k_ibz must have one entry per IBZ k-point (max(kp_to_ibz) + 1).
 * Returns nbnd_k over the full BZ.
 */
inline nda::array<int, 1> set_nbnd_k(nda::array<int, 1> const& nbnd_k_ibz,
                                     nda::array<int, 1> const& kp_to_ibz,
                                     int nbnd,
                                     nda::array<double, 3>& eigval,
                                     nda::array<double, 3>& occ)
{
  long nkpts_ibz = *std::max_element(kp_to_ibz.begin(), kp_to_ibz.end()) + 1;
  utils::check(nbnd_k_ibz.extent(0) == nkpts_ibz,
               "set_nbnd_k: nbnd_k has {} entries but the mean field has {} IBZ k-points.",
               nbnd_k_ibz.extent(0), nkpts_ibz);
  long nkpts = kp_to_ibz.extent(0);
  long nspin = eigval.extent(0);
  nda::array<int, 1> nbnd_k(nkpts, nbnd);
  for(long ik = 0; ik < nkpts; ++ik) {
    int nb_k = nbnd_k_ibz(kp_to_ibz(ik));
    utils::check(nb_k >= 1 and nb_k <= nbnd,
                 "set_nbnd_k: invalid nbnd_k({}) = {} (nbnd = {}).", ik, nb_k, nbnd);
    nbnd_k(ik) = nb_k;
    for(long is = 0; is < nspin; ++is)
      for(int ib = nb_k; ib < nbnd; ++ib) {
        utils::check(std::abs(occ(is, ik, ib)) < 1e-8,
                     "set_nbnd_k: refusing to drop occupied band ib={} at ik={} (occ={}).",
                     ib, ik, occ(is, ik, ib));
        eigval(is, ik, ib) = 0.0;
        occ(is, ik, ib) = 0.0;
      }
  }
  return nbnd_k;
}

// True when some k-point has padded bands, nbnd_k(ik) < nbnd.
inline bool has_padded_bands(nda::array<int, 1> const& nbnd_k, int nbnd)
{
  return std::any_of(nbnd_k.begin(), nbnd_k.end(), [nbnd](int nb_k) { return nb_k < nbnd; });
}

// Logs the range of the active band counts and how many IBZ / full-BZ k-points are padded. `label` is the
// prefix of the log line, padded by the caller to align with the other mean-field summary lines.
inline void log_active_bands(nda::array<int, 1> const& nbnd_k, int nbnd, int nkpts_ibz, std::string const& label)
{
  int nmin = *std::min_element(nbnd_k.begin(), nbnd_k.end());
  int nmax = *std::max_element(nbnd_k.begin(), nbnd_k.end());
  long nkpts = nbnd_k.extent(0);
  long n_padded_ibz = std::count_if(nbnd_k.begin(), nbnd_k.begin() + nkpts_ibz, [nbnd](int nb_k) { return nb_k < nbnd; });
  long n_padded_fbz = std::count_if(nbnd_k.begin(), nbnd_k.end(), [nbnd](int nb_k) { return nb_k < nbnd; });
  app_log(1, "{}= [{}, {}] ({}/{} IBZ k, {}/{} full-BZ k padded)",
          label, nmin, nmax, n_padded_ibz, nkpts_ibz, n_padded_fbz, nkpts);
}

// Reads the dataset "nbnd_k" (per-k active band counts) of `grp` or returns an empty array when it is absent, which
// stands for a legacy file with all bands active. Called by the checkpoint and THC load boundaries.
inline nda::array<int, 1> read_stored_nbnd_k(h5::group const& grp)
{
  nda::array<int, 1> nbnd_k_stored;
  if(grp.has_dataset("nbnd_k")) nda::h5_read(grp, "nbnd_k", nbnd_k_stored);
  return nbnd_k_stored;
}

// Compares the band layout stored in a file with the layout nbnd_k_now of the mean field in use. An empty
// nbnd_k_stored is a legacy file written with every band active (nbnd_k = nbnd at every k). Returns "" when the
// layouts agree, else a message naming the first difference. Pure function behind check_nbnd_k_compatible, so
// that the decision is testable without an MPI_Abort.
inline std::string nbnd_k_mismatch(nda::array<int, 1> const& nbnd_k_stored,
                                   nda::array<int, 1> const& nbnd_k_now, int nbnd)
{
  long nkpts = nbnd_k_now.extent(0);
  if(nbnd_k_stored.extent(0) != 0 and nbnd_k_stored.extent(0) != nkpts)
    return std::format("stored nbnd_k has {} entries but the mean field has {} k-points", nbnd_k_stored.extent(0), nkpts);
  for(long ik = 0; ik < nkpts; ++ik) {
    int nb_stored = (nbnd_k_stored.extent(0) == 0) ? nbnd : nbnd_k_stored(ik);
    if(nb_stored != nbnd_k_now(ik))
      return std::format("active band count at ik={} is {} in the file but {} in the mean field", ik, nb_stored, nbnd_k_now(ik));
  }
  return "";
}

// Aborts when the band layout stored with `what` (a checkpoint or THC file name) differs from that of the mean
// field in use, since the stored tensors are zero-padded to the layout they were built with. Called when SCF/QP
// restarts, checkpoint-backed LR and the THC reader load a file; see nbnd_k_mismatch.
inline void check_nbnd_k_compatible(nda::array<int, 1> const& nbnd_k_stored, nda::array<int, 1> const& nbnd_k_now,
                                    int nbnd, std::string const& what)
{
  std::string msg = nbnd_k_mismatch(nbnd_k_stored, nbnd_k_now, nbnd);
  utils::check(msg.empty(), "{}: the band layout (nbnd_k) differs from the mean field in use: {}. "
               "Rebuild it with the same keep_multiplets / nbnd (for an augmented basis also epstol / nbnd_aug / "
               "nbnd_mf).", what, msg);
}

// Given the stored eigenvalues eigval_full(nspin, >=nkpts_ibz, nbnd_file) and a target band count
// nbnd_target <= nbnd_file, returns the per-IBZ-k active band count: nbnd_target, backed up to the nearest
// degenerate-group boundary (utils::degenerate_group_bounds of the spin-0 eigenvalues) at the k-points where
// nbnd_target splits a group. nbnd_active_file(ik), if given, is the number of active bands stored in the file at
// each IBZ k (the rest is zero padding): the scan is capped there, and a cutoff at or beyond it truncates nothing,
// so it is not tested. A boundary at the end of the stored spectrum is not tested either, since the bands above
// it are unknown: drop_nonunitary_top_multiplets tests it with the symmetry rotation.
// Called by read_xml, read_h5 and bdft_system when keep_multiplets is set (nspin = 1 only).
inline nda::array<int, 1>
nbnd_k_from_eigvals(nda::ArrayOfRank<3> auto const& eigval_full, int nkpts_ibz, int nbnd_target,
                    nda::array<int, 1> const& nbnd_active_file = {})
{
  int nbnd_file = eigval_full.extent(2);
  utils::check(nbnd_target >= 1 and nbnd_target <= nbnd_file,
               "nbnd_k_from_eigvals: invalid nbnd_target={} (nbnd_file={}).", nbnd_target, nbnd_file);
  utils::check(nbnd_active_file.extent(0) == 0 or nbnd_active_file.extent(0) >= nkpts_ibz,
               "nbnd_k_from_eigvals: nbnd_active_file has {} entries for {} IBZ k-points.",
               nbnd_active_file.extent(0), nkpts_ibz);
  nda::array<int, 1> nbnd_k_ibz(nkpts_ibz, nbnd_target);

  for(int ik = 0; ik < nkpts_ibz; ++ik) {
    // 1. stored active bands at ik: the cutoff cannot exceed them
    int n_active = (nbnd_active_file.extent(0) == 0) ? nbnd_file : std::min(nbnd_file, nbnd_active_file(ik));
    int n = std::min(nbnd_target, n_active);
    // 2. a cutoff that truncates the active spectrum backs up to the nearest group boundary
    if(n < n_active) {
      auto bounds = utils::degenerate_group_bounds(eigval_full(0, ik, nda::range(n_active)));
      auto it = std::upper_bound(bounds.begin(), bounds.end(), n);
      n = *(it - 1);
      utils::check(n >= 1, "nbnd_k_from_eigvals: no multiplet gap found below nbnd={} at ik={}.", nbnd_target, ik);
    }
    nbnd_k_ibz(ik) = n;
  }
  return nbnd_k_ibz;
}

// Decides how many bands survive dropping the top degenerate groups whose rotation block is not closed.
// bounds are the group boundaries {0, b_1, ..., nb_k} of the active bands (utils::degenerate_group_bounds);
// group_is_closed(ib_begin, ib_end) says whether the rotation block of the groups [ib_begin, ib_end) is unitary.
// The groups are tested from the top, every one including the lowest; returns the end of the highest group kept,
// or 0 when not even the lowest group is closed (the caller aborts). Pure decision behind
// drop_nonunitary_top_multiplets.
template<typename F>
int active_count_after_dropping_open_groups(std::vector<int> const& bounds, F&& group_is_closed)
{
  for(int ig = int(bounds.size()) - 2; ig >= 0; --ig)
    if(group_is_closed(bounds[ig], bounds[ig + 1])) return bounds[ig + 1];
  return 0;
}

// Per-IBZ-k active band count after dropping the non-unitary top multiplets: the degenerate groups of the spin-0
// active bands of each IBZ k-point (utils::degenerate_group_bounds) are tested from the top down, each by max
// |D D^dagger - 1| of its block against utils::multiplet_unitarity_tol for the operations in symms (D from
// utils::rotate_orbitals_to_symmetry_image, the block generate_dmatrix emits), and dropped until one closes, down to
// the lowest group if needed; when even the lowest is open the run aborts. The groups below the first closed one
// are not tested here: generate_dmatrix checks the unitarity of D on all active bands. This catches a multiplet
// cut at the top of the file itself (nbnd_target == nbnd_file, partners never computed), which
// nbnd_k_from_eigvals cannot see. Called by the readonly
// mean-field constructors when keep_multiplets is set (nspin = 1), after nbnd_k from nbnd_k_from_eigvals is
// already in mf.
template<typename MF_t>
nda::array<int, 1> drop_nonunitary_top_multiplets(MF_t &mf, std::vector<utils::symm_op> const& symms)
{
  auto mpi = mf.mpi();
  auto comm = mpi->comm;
  auto const& bz = mf.bz();
  auto const& eigv = mf.get_sys().eigval();
  int nkpts_ibz = bz.nkpts_ibz;
  int nbnd = mf.nbnd();
  int nstot = symms.size();
  nda::array<int, 1> nbnd_k_ibz(nkpts_ibz);
  for(int ik = 0; ik < nkpts_ibz; ++ik) nbnd_k_ibz(ik) = mf.nbnd_k(ik);
  if(nstot <= 1 or not mf.has_wfc_grid())
    return nbnd_k_ibz;

  auto kpts = mf.kpts_crystal();
  auto const& kp_symm = bz.kp_symm;
  auto wfc_g = mf.wfc_truncated_grid();
  memory::unified_array<long,1> Gout(wfc_g->size());

  // max |D D^dagger - 1| of the block of D on the orbitals psi0, over the operations in symms
  auto max_block_unitary_deviation = [&](int ik, nda::array<ComplexType, 2> const& psi0) -> double {
    int nb = psi0.extent(0);
    nda::array<ComplexType, 2> psi1(nb, wfc_g->size());
    nda::array<ComplexType, 2> Dblk(nb, nb);
    double max_err = 0.0;
    for(int is = 1; is < nstot; ++is) {
      int k2 = utils::find_symmetry_image_kpoint(kpts, symms[is], ik);
      if(kp_symm(k2) == is and not bz.kp_trev(k2)) continue; // trivial identity by gauge convention
      utils::rotate_orbitals_to_symmetry_image(bz, symms, kpts, wfc_g, ik, is, k2, psi0, psi1, Gout);
      nda::blas::gemm(ComplexType(1.0), psi1, nda::transpose(psi0), ComplexType(0.0), Dblk);
      max_err = std::max(max_err, utils::max_unitary_deviation(Dblk));
      if(max_err > utils::multiplet_unitarity_tol) return max_err;
    }
    return max_err;
  };

  nda::array<int, 1> result(nkpts_ibz, nbnd);
  for(int ik = comm.rank(); ik < nkpts_ibz; ik += comm.size()) {
    // 1. degenerate groups of the active bands
    auto bounds = utils::degenerate_group_bounds(eigv(0, ik, nda::range(nbnd_k_ibz(ik))));
    // 2. unitarity of D on the top group, then the next one down
    auto group_is_closed = [&](int ib_begin, int ib_end) {
      nda::array<ComplexType, 2> psi0(ib_end - ib_begin, wfc_g->size());
      mf.get_orbital_set('w', 0, ik, {ib_begin, ib_end}, psi0);
      return max_block_unitary_deviation(ik, psi0) <= utils::multiplet_unitarity_tol;
    };
    result(ik) = active_count_after_dropping_open_groups(bounds, group_is_closed);
    utils::check(result(ik) >= 1, "drop_nonunitary_top_multiplets: the rotation of the lowest degenerate group at "
                 "ik={} is not unitary: the band window splits it, or the symmetry rotation is inconsistent "
                 "with the orbitals.", ik);
  }
  comm.all_reduce_in_place_n(result.data(), nkpts_ibz, mpi3::min<>{});
  return result;
}

} // namespace mf

#endif
