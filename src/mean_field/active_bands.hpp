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
#include <string>

#include <nda/nda.hpp>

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
inline bool has_variable_nbnd(nda::array<int, 1> const& nbnd_k, int nbnd)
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

// Given the stored eigenvalues eigval_full(nspin, >=nkpts_ibz, nbnd_file) and a target band count
// nbnd_target <= nbnd_file, returns the per-IBZ-k active band count: nbnd_target, backed up to the highest
// gap below nbnd_target at the k-points where nbnd_target splits a degenerate multiplet
// (|e_n - e_{n-1}| < utils::degenerate_eigval_tol for some spin). A boundary at nbnd_file is not tested here, since
// the bands above the file are unknown: drop_nonunitary_top_multiplets tests it with the symmetry rotation.
// Called by read_xml, read_h5 and bdft_system when drop_split_multiplets is set.
inline nda::array<int, 1>
nbnd_k_from_eigvals(nda::ArrayOfRank<3> auto const& eigval_full, int nkpts_ibz, int nbnd_target)
{
  int nspin = eigval_full.extent(0);
  int nbnd_file = eigval_full.extent(2);
  utils::check(nbnd_target >= 1 and nbnd_target <= nbnd_file,
               "nbnd_k_from_eigvals: invalid nbnd_target={} (nbnd_file={}).", nbnd_target, nbnd_file);
  nda::array<int, 1> nbnd_k_ibz(nkpts_ibz, nbnd_target);

  auto has_gap = [&](int ik, int n) -> bool {
    if(n >= nbnd_file) return true;
    for(int is = 0; is < nspin; ++is)
      if(std::abs(eigval_full(is, ik, n) - eigval_full(is, ik, n - 1)) < utils::degenerate_eigval_tol)
        return false;
    return true;
  };

  for(int ik = 0; ik < nkpts_ibz; ++ik) {
    int n = nbnd_target;
    if(n < nbnd_file and not has_gap(ik, n)) {
      while(n > 1 and not has_gap(ik, n)) --n;
      utils::check(has_gap(ik, n),
                   "nbnd_k_from_eigvals: no multiplet gap found below nbnd={} at ik={}.", nbnd_target, ik);
    }
    nbnd_k_ibz(ik) = n;
  }
  return nbnd_k_ibz;
}

} // namespace mf

#endif
