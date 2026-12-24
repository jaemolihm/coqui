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


#include "bdft_readonly.hpp"
#include "mean_field/MF.hpp"
#include "mean_field/symmetry/unfold_bz.h"

namespace mf::bdft {
namespace detail {

auto make_wfc(bdft_system const &sys) -> grids::truncated_g_grid {
  // read miller_wfc and construct grid based on those indices
  h5::file file = h5::file(sys.filename, 'r');
  h5::group grp(file);
  h5::group ogrp = grp.open_group("Orbitals");
  int ngm = 0;
  double wfc_ecut = 0.0;
  nda::array<int, 1> wfc_mesh(3);
  h5::h5_read(ogrp, "wfc_ecut", wfc_ecut);
  nda::h5_read(ogrp, "wfc_fft_grid", wfc_mesh);
  h5::h5_read(ogrp, "wfc_ngm", ngm);
  nda::array<int, 2> mill(ngm, 3);
  nda::h5_read(ogrp, "miller_wfc", mill);
  // check that R is compatible with mesh
  if (sys.mpi->comm.root())
    wfc_mesh = utils::generate_consistent_fft_mesh(wfc_mesh, sys.bz().symm_list, 1e-6, "bdft_readonly::make_wfc");
  sys.mpi->comm.broadcast_n(wfc_mesh.data(), 3);
  return grids::truncated_g_grid(mill, wfc_ecut, wfc_mesh, sys.recv, true);
}


auto make_ksymms(bz_symm const &bz) -> nda::array<int, 1> {
  long nktot = bz.nkpts - bz.nkpts_trev_pairs;
  std::vector<int> syms(48, -1);
  std::vector<int> unique;
  unique.reserve(48);
  for (auto is: bz.kp_symm(nda::range(nktot))) {
    if (syms[is] < 0) {
      syms[is] = unique.size();
      unique.emplace_back(is);
    }
  }
  nda::array<int, 1> ksymms(unique.size());
  for (auto [i, is]: itertools::enumerate(unique)) ksymms(i) = is;
  utils::check(ksymms[0] == 0, "Error in make_swfc_maps: missing identity operation.");
  return ksymms;
}


} // detail

bdft_readonly::bdft_readonly(std::shared_ptr<mf::MF> parent)
  : sys(*parent, parent->filename(), false),
    h5file(std::nullopt),
    ecut(sys.ecutrho),
    fft_mesh(parent->fft_grid_dim()),
    wfc_g(*parent->wfc_truncated_grid()),
    ksymms(nda::array<int, 1>{0}),
    swfc_maps(*(sys.mpi), std::array<long, 4>{1, 1, 1, 1}),
    _parent(std::move(parent))
{
  sys._symm = mf::make_identity_bz_symm(*_parent);
  sys.k_weight = nda::array<double, 1>(_parent->nkpts(), 1.0 / double(_parent->nkpts()));
  sys.has_v0 = _parent->has_v0();
  // An augmented basis stays one on the view: set_fock then seeds from H_KS (read_hks_matrix) instead of diag(eigval)
  sys.augmented = _parent->is_augmented();
  if (sys.augmented) {
    sys.augment_type = _parent->augment_type();
    sys.aug_band_weight = _parent->augmented_band_weights();  // already over the full BZ
    sys.has_hks_matrix = _parent->has_hks_matrix();
  }
  utils::check(sys._symm.nkpts == _parent->nkpts() && sys._symm.nkpts_ibz == _parent->nkpts(),
               "bdft_readonly(parent): failed to build full-BZ identity bz_symm");
}

long bdft_readonly::read_v0_from_parent(nda::array_view<ComplexType, 5> v0) const {
  mf::rotate_v0_to_full_bz(*_parent, v0);
  return _parent->nbnd();
}

long bdft_readonly::read_hks_from_parent(nda::array_view<ComplexType, 4> H) const {
  return mf::unfold_hks_matrix(*_parent, H);
}

void bdft_readonly::delegate_orbital(char OT, int ispin, int ik, int m,
                                     nda::array_view<ComplexType, 1> Orb, nda::range r) {
  _parent->get_orbital(OT, ispin, ik, m, Orb, r);
}

void bdft_readonly::delegate_orbital_set_2d(char OT, int ispin, int k, nda::range b_rng,
                                            nda::array_view<ComplexType, 2> Orb, nda::range r) {
  _parent->get_orbital_set(OT, ispin, k, b_rng, Orb, r);
}

} // mf::bdft