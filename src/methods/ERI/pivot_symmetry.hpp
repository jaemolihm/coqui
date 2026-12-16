#ifndef COQUI_PIVOT_SYMMETRY_HPP
#define COQUI_PIVOT_SYMMETRY_HPP

#include <algorithm>
#include <vector>

#include "nda/nda.hpp"

#include "configuration.hpp"
#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/symmetry.hpp"
#include "mean_field/MF.hpp"

namespace methods {

/**
 * Permutation and phase of the THC pivot index under the k-point space group, for a pivot set that is closed
 * under the group (every image S r_P of a pivot is a pivot).
 *
 * With closure, the collocation matrix of a full-BZ k-point that is not a time-reversal image is a permutation of
 * the pivot index of the one at its IBZ point times a phase (the orbitals of k are those of k_ibz rotated by the
 * inverse of kp_symm(k) on the pivot grid, see chol_metric_impl_ibz):
 *
 *   X(k)_{P,a} = k_phase(k,P) X(kp_to_ibz(k))_{k_perm(k,P),a},
 *   k_phase(k,P) = exp(i k.r_P) / exp(i k_ibz.r_{k_perm(k,P)}),   r_{k_perm(k,P)} = kp_symm(k)^{-1} r_P.
 *
 * Auxiliary matrices that carry the pivot index on both sides (the lifted G, the screened interaction W) obey
 *
 *   M(k)_{PQ} = k_phase(k,P) conj(k_phase(k,Q)) M(k_ibz)_{k_perm(k,P),k_perm(k,Q)},
 *
 * and likewise W(q) with q_perm, q_phase built from qp_symm, Qpts and qp_to_ibz. Rows of time-reversal images
 * (kp_trev, qp_trev) are not filled: they are the complex conjugate of their partners.
 * Built by make_pivot_symmetry, held by thc_reader_t::pivot_symmetry(), read by the permutation self-energy
 * (gw_t::eval_Sigma_all_kspace_perm).
 */
struct pivot_symmetry_t {
  nda::array<long, 2>        k_perm;    // (nkpts, Np)
  nda::array<ComplexType, 2> k_phase;   // (nkpts, Np)
  nda::array<long, 2>        q_perm;    // (nqpts, Np)
  nda::array<ComplexType, 2> q_phase;   // (nqpts, Np)
};

namespace detail {

/**
 * Index of the pivot r_{S^-1 P} for every pivot P, S = symm_list[op]. Aborts with the number of images that are
 * not pivots if the set is not closed. Called by make_pivot_symmetry once per symmetry operation.
 */
inline nda::array<long, 1> pivot_images(utils::symm_op const& S,
                                        nda::array<long, 1> const& pivots,
                                        nda::array<long, 1> const& mesh,
                                        std::vector<std::pair<long, long>> const& sorted_pivots) {
  long Np = pivots.size();
  // 1. r_img(P) = S^-1 r_P on the FFT grid (transform_r applies .R: swap R and Rinv)
  nda::array<long, 1> img(pivots);
  utils::symm_op Sinv{S.Rinv, S.R, S.ft};
  utils::transform_r(Sinv, nda::array<long, 1>::zeros({3}), mesh, img);
  // 2. position of the image in the pivot list
  long nmissing = 0;
  for (long P = 0; P < Np; ++P) {
    auto it = std::lower_bound(sorted_pivots.begin(), sorted_pivots.end(), std::make_pair(img(P), long(-1)));
    if (it != sorted_pivots.end() and it->first == img(P)) img(P) = it->second;
    else { img(P) = -1; ++nmissing; }
  }
  utils::check(nmissing == 0,
               "pivot_symmetry: the THC pivots are not closed under the space group ({} of {} images are not "
               "pivots). Use pivots selected with orbit closure (pivot_file).", nmissing, Np);
  return img;
}

/**
 * perm(i,P), phase(i,P) for the points `pts` (crystal coordinates, one row per i) with i_ibz(i) their IBZ
 * partner and op(i) the symmetry operation that maps the IBZ point onto it; rows with skip(i) are left at the
 * identity permutation and phase 1. Called by make_pivot_symmetry for the k-points and for the q-points.
 */
inline void fill_pivot_maps(nda::array<double, 2> const& pts,
                            nda::array<int, 1> const& i_ibz, nda::array<int, 1> const& op,
                            nda::array<bool, 1> const& skip,
                            std::vector<utils::symm_op> const& symm_list,
                            nda::array<long, 1> const& pivots, nda::array<long, 1> const& mesh,
                            std::vector<std::pair<long, long>> const& sorted_pivots,
                            nda::array<long, 2> &perm, nda::array<ComplexType, 2> &phase) {
  long n = pts.extent(0), Np = pivots.size();
  perm = nda::array<long, 2>(n, Np);
  phase = nda::array<ComplexType, 2>(n, Np);
  nda::array<ComplexType, 1> ph(Np), ph_ibz(Np);
  std::vector<nda::array<long, 1>> img_of_op(symm_list.size());
  std::vector<bool> img_built(symm_list.size(), false);
  for (long i = 0; i < n; ++i) {
    if (skip(i)) {
      for (long P = 0; P < Np; ++P) { perm(i, P) = P; phase(i, P) = 1.0; }
      continue;
    }
    // 1. perm(i,P) = index of S^-1 r_P
    if (not img_built[op(i)]) {
      img_of_op[op(i)] = pivot_images(symm_list[op(i)], pivots, mesh, sorted_pivots);
      img_built[op(i)] = true;
    }
    auto const& img = img_of_op[op(i)];
    // 2. phase(i,P) = exp(i p_i.r_P) / exp(i p_ibz.r_{perm(i,P)})
    utils::rspace_phase_factor(pts(i, nda::range::all), mesh, pivots, ph);
    utils::rspace_phase_factor(pts(i_ibz(i), nda::range::all), mesh, pivots, ph_ibz);
    for (long P = 0; P < Np; ++P) {
      perm(i, P) = img(P);
      phase(i, P) = ph(P) / ph_ibz(img(P));
    }
  }
}

} // namespace detail

/**
 * Permutation and phase maps of the pivots (see pivot_symmetry_t) of an IBZ MF, from the pivot grid indices and
 * the FFT mesh of the THC. Aborts with the number of pivot images missing from the set if it is not closed under the
 * space group. Called once per THC reader by thc_reader_t::pivot_symmetry().
 */
inline pivot_symmetry_t make_pivot_symmetry(mf::MF const& mf, nda::array<long, 1> const& pivots,
                                            nda::ArrayOfRank<1> auto const& mesh_in) {
  long nkpts = mf.nkpts(), nqpts = mf.nqpts();
  nda::array<long, 1> mesh(mesh_in);
  auto symm_list = mf.symm_list();
  // sorted (grid index, pivot index) for the lookup of images
  std::vector<std::pair<long, long>> sorted_pivots(pivots.size());
  for (long P = 0; P < pivots.size(); ++P) sorted_pivots[P] = {pivots(P), P};
  std::sort(sorted_pivots.begin(), sorted_pivots.end());

  pivot_symmetry_t ps;
  nda::array<int, 1> kop(mf.kp_symm()), kibz(mf.kp_to_ibz()), qop(mf.qp_symm()), qibz(mf.qp_to_ibz());
  nda::array<double, 2> kpts_c(mf.kpts_crystal());
  // Qpts are stored in cartesian coordinates: kcart = recv^T kcrys, so qcrys = (recv^T)^{-1} qcart
  nda::array<double, 2> Qpts_c(nqpts, 3);
  {
    nda::matrix<double> recvT(nda::transpose(mf.recv()));
    nda::inverse3_in_place(recvT);
    auto Qpts_cart = mf.Qpts();
    for (long iq = 0; iq < nqpts; ++iq)
      for (long a = 0; a < 3; ++a)
        Qpts_c(iq, a) = recvT(a, 0)*Qpts_cart(iq, 0) + recvT(a, 1)*Qpts_cart(iq, 1) + recvT(a, 2)*Qpts_cart(iq, 2);
  }
  nda::array<bool, 1> kskip(mf.kp_trev()), qskip(mf.qp_trev());
  detail::fill_pivot_maps(kpts_c, kibz, kop, kskip, symm_list, pivots, mesh, sorted_pivots, ps.k_perm, ps.k_phase);
  detail::fill_pivot_maps(Qpts_c, qibz, qop, qskip, symm_list, pivots, mesh, sorted_pivots, ps.q_perm, ps.q_phase);
  app_log(2, "  Pivot symmetry: {} pivots closed under {} operations ({} k-points, {} q-points)",
          pivots.size(), symm_list.size(), nkpts, nqpts);
  return ps;
}

} // namespace methods

#endif // COQUI_PIVOT_SYMMETRY_HPP
