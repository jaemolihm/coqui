#ifndef COQUI_PIVOT_SYMMETRY_HPP
#define COQUI_PIVOT_SYMMETRY_HPP

#include <algorithm>
#include <cmath>
#include <iterator>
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
 * Closed blocks: block_start lists the first pivot of each smallest index range [block_start[b], block_start[b+1])
 * (last one ending at Np) that k_perm and q_perm map onto itself. With pivots listed orbit by orbit the blocks are
 * the orbits; with orbits interleaved they merge, down to a single block [0, Np). A (P, Q) layout cut at block starts
 * makes every permutation rank-local (pivot_block_cuts).
 * Built by make_pivot_symmetry, held by thc_reader_t::pivot_symmetry(), read by the permutation kernels
 * (gw_t::eval_Sigma_all_kspace_perm, scr_coulomb_t::eval_Pi_rpa_Rspace with pivot_permutation).
 */
struct pivot_symmetry_t {
  nda::array<long, 2>        k_perm;    // (nkpts, Np)
  nda::array<ComplexType, 2> k_phase;   // (nkpts, Np)
  nda::array<long, 2>        q_perm;    // (nqpts, Np)
  nda::array<ComplexType, 2> q_phase;   // (nqpts, Np)
  std::vector<long>          block_start;  // first pivot of each closed block, increasing, block_start[0] = 0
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

/**
 * First pivot of each closed block (pivot_symmetry_t::block_start) from the permutations of the non-trev k and q.
 * Called by make_pivot_symmetry.
 */
inline std::vector<long> closed_block_starts(nda::array<long, 2> const& k_perm, nda::array<bool, 1> const& kskip,
                                             nda::array<long, 2> const& q_perm, nda::array<bool, 1> const& qskip) {
  long Np = k_perm.extent(1);
  // 1. union-find over the edges P - perm(i,P)
  std::vector<long> parent(Np);
  for (long P = 0; P < Np; ++P) parent[P] = P;
  auto find = [&](long P) {
    while (parent[P] != P) { parent[P] = parent[parent[P]]; P = parent[P]; }
    return P;
  };
  auto join = [&](nda::array<long, 2> const& perm, nda::array<bool, 1> const& skip) {
    for (long i = 0; i < perm.extent(0); ++i) {
      if (skip(i)) continue;
      for (long P = 0; P < Np; ++P) {
        long a = find(P), b = find(perm(i, P));
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
      }
    }
  };
  join(k_perm, kskip);
  join(q_perm, qskip);
  // 2. index range [min P, max P] of each component
  std::vector<long> cmax(Np, -1);
  for (long P = 0; P < Np; ++P) { long r = find(P); cmax[r] = std::max(cmax[r], P); }
  // 3. merge overlapping ranges in order of their first index (a root is the smallest index of its component)
  std::vector<long> starts;
  long end = -1;
  for (long P = 0; P < Np; ++P) {
    if (find(P) != P) continue;
    if (P > end) starts.push_back(P);
    end = std::max(end, cmax[P]);
  }
  return starts;
}

} // namespace detail

/**
 * Cut points of the pivot index into n contiguous chunks at closed-block starts (pivot_symmetry_t::block_start),
 * cuts[0] = 0, cuts[n] = Np, with the smallest possible largest chunk (min-max contiguous partition of the blocks):
 *   1. M = the smallest chunk bound for which filling chunks in order, each up to M, needs at most n chunks
 *      (binary search between the largest block and Np);
 *   2. fill in order up to M, cutting early once the blocks left equal the chunks left, so that no chunk is empty.
 * Aborts if there are fewer blocks than chunks (e.g. pivots not listed orbit by orbit). Called by the orbit-aligned
 * tau-side layout of pivot_permutation (scr_coulomb_t::eval_Pi_rpa_Rspace).
 */
inline std::vector<long> pivot_block_cuts(std::vector<long> const& block_start, long Np, long n) {
  long nb = block_start.size();
  utils::check(nb >= n,
               "pivot_permutation: {} closed pivot blocks cannot be cut into {} non-empty chunks. The pivots must be "
               "listed orbit by orbit: relabel the THC file (relabel_thc_orbits.py).", nb, n);
  std::vector<long> size(nb);
  for (long b = 0; b < nb; ++b) size[b] = (b + 1 < nb ? block_start[b + 1] : Np) - block_start[b];
  auto nchunks = [&](long M) {
    long count = 1, cur = 0;
    for (long b = 0; b < nb; ++b) {
      if (cur + size[b] > M) { ++count; cur = 0; }
      cur += size[b];
    }
    return count;
  };
  // 1. smallest feasible bound
  long lo = *std::max_element(size.begin(), size.end()), hi = Np;
  while (lo < hi) {
    long mid = (lo + hi) / 2;
    if (nchunks(mid) <= n) hi = mid; else lo = mid + 1;
  }
  // 2. cuts
  std::vector<long> cuts(n + 1, Np);
  cuts[0] = 0;
  long j = 0, cur = 0;
  for (long b = 0; b < nb; ++b) {
    if (cur > 0 and (cur + size[b] > lo or nb - b == n - 1 - j)) { cuts[++j] = block_start[b]; cur = 0; }
    cur += size[b];
  }
  utils::check(j == n - 1, "pivot_block_cuts: {} chunks instead of {}", j + 1, n);
  return cuts;
}

/**
 * Permutation and phase of a pivot map (k_perm/k_phase or q_perm/q_phase) restricted to one rank's (P, Q) block
 * [P_origin, P_origin + NP) x [Q_origin, Q_origin + NQ), as local indices: perm_P(i, iP) = perm(i, P_origin + iP) -
 * P_origin, phase_P(i, iP) = phase(i, P_origin + iP), and likewise Q with the conjugate phase. Built by
 * make_local_pivot_maps for the orbit-aligned layout of pivot_permutation; read by permute_pivot_rows.
 */
struct local_pivot_maps_t {
  nda::array<long, 2>        perm_P, perm_Q;          // (n, NP), (n, NQ)
  nda::array<ComplexType, 2> phase_P, phase_Q_conj;   // (n, NP), (n, NQ)
};

/**
 * local_pivot_maps_t of the rows i with not skip(i) (the other rows stay zero). Aborts if an image of a local pivot
 * leaves the local block: the (P, Q) layout is not cut at closed blocks (pivot_block_cuts). Called once per call by
 * scr_coulomb_t::eval_Pi_rpa_Rspace (k maps) and gw_t::eval_Sigma_all_kspace_perm (k and q maps).
 */
inline local_pivot_maps_t make_local_pivot_maps(nda::array<long, 2> const& perm,
                                                nda::array<ComplexType, 2> const& phase,
                                                nda::ArrayOfRank<1> auto const& skip,
                                                long P_origin, long NP, long Q_origin, long NQ) {
  long n = perm.extent(0);
  local_pivot_maps_t m{nda::array<long, 2>::zeros({n, NP}), nda::array<long, 2>::zeros({n, NQ}),
                       nda::array<ComplexType, 2>::zeros({n, NP}), nda::array<ComplexType, 2>::zeros({n, NQ})};
  long nout = 0;
  for (long i = 0; i < n; ++i) {
    if (skip(i)) continue;
    for (long iP = 0; iP < NP; ++iP) {
      m.perm_P(i, iP) = perm(i, P_origin + iP) - P_origin;
      m.phase_P(i, iP) = phase(i, P_origin + iP);
      if (m.perm_P(i, iP) < 0 or m.perm_P(i, iP) >= NP) ++nout;
    }
    for (long iQ = 0; iQ < NQ; ++iQ) {
      m.perm_Q(i, iQ) = perm(i, Q_origin + iQ) - Q_origin;
      m.phase_Q_conj(i, iQ) = std::conj(phase(i, Q_origin + iQ));
      if (m.perm_Q(i, iQ) < 0 or m.perm_Q(i, iQ) >= NQ) ++nout;
    }
  }
  utils::check(nout == 0, "pivot_permutation: {} pivot images leave the local (P, Q) block [{}, {}) x [{}, {}): the "
               "layout is not cut at closed pivot blocks.", nout, P_origin, P_origin + NP, Q_origin, Q_origin + NQ);
  return m;
}

/**
 * One row of permute_pivot_rows: out row `out_row` is built from in row `in_row` with the maps of point i, and
 * conjugated if conj (a time-reversal image).
 */
struct pivot_row_t {
  long i, in_row, out_row;
  bool conj;
};

/**
 * Permuted rows of a matrix that carries the pivot index on both sides, on the local (P, Q) block (E2/E4):
 *   1. v = phase_P(i, iP) conj(phase_Q(i, iQ)) in(in_row, perm_P(i, iP), perm_Q(i, iQ))
 *   2. out(out_row, iP, iQ) = v, or conj(v) for a row with conj
 * for every row of `rows`. Called by eval_Pi_rpa_Rspace (G of the IBZ k -> G of all k, FFT mesh rows),
 * eval_Sigma_all_kspace_perm (G of the IBZ k -> non-trev k; W of the IBZ q -> non-trev q).
 */
inline void permute_pivot_rows(nda::ArrayOfRank<3> auto const& in, nda::ArrayOfRank<3> auto&& out,
                               local_pivot_maps_t const& m, std::vector<pivot_row_t> const& rows) {
  long NP = out.extent(1), NQ = out.extent(2);
  utils::check(in.extent(1) == NP and in.extent(2) == NQ and m.perm_P.extent(1) == NP and m.perm_Q.extent(1) == NQ,
               "permute_pivot_rows: block shapes differ");
  for (auto const& r : rows) {
    auto pP = m.perm_P(r.i, nda::range::all);
    auto pQ = m.perm_Q(r.i, nda::range::all);
    auto phP = m.phase_P(r.i, nda::range::all);
    auto phQc = m.phase_Q_conj(r.i, nda::range::all);
    for (long iP = 0; iP < NP; ++iP) {
      auto in_row = in(r.in_row, pP(iP), nda::range::all);
      auto out_row = out(r.out_row, iP, nda::range::all);
      ComplexType ph = phP(iP);
      if (r.conj) {
        for (long iQ = 0; iQ < NQ; ++iQ) out_row(iQ) = std::conj(ph * phQc(iQ) * in_row(pQ(iQ)));
      } else {
        for (long iQ = 0; iQ < NQ; ++iQ) out_row(iQ) = ph * phQc(iQ) * in_row(pQ(iQ));
      }
    }
  }
}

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
  ps.block_start = detail::closed_block_starts(ps.k_perm, kskip, ps.q_perm, qskip);
  app_log(2, "  Pivot symmetry: {} pivots closed under {} operations ({} k-points, {} q-points), {} closed blocks",
          pivots.size(), symm_list.size(), nkpts, nqpts, ps.block_start.size());
  return ps;
}

} // namespace methods

#endif // COQUI_PIVOT_SYMMETRY_HPP
