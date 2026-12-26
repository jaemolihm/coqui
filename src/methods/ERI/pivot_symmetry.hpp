#ifndef COQUI_PIVOT_SYMMETRY_HPP
#define COQUI_PIVOT_SYMMETRY_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "nda/nda.hpp"
#include "mpi3/communicator.hpp"

#include "configuration.hpp"
#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/symmetry.hpp"
#include <functional>
#include "numerics/shared_array/nda.hpp"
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
 *   k_phase(k,P) = exp(i y.r_P) / exp(i k_ibz.r_{k_perm(k,P)}),   r_{k_perm(k,P)} = kp_symm(k)^{-1} r_P,
 *   y = Rinv^T k_ibz with Rinv of kp_symm(k): k up to a reciprocal lattice vector (not the stored coordinate of k when
 *   the stored operation maps k_ibz onto k with an umklapp, since exp(i G.r_P) != 1 on a fractional grid point).
 *
 * Auxiliary matrices that carry the pivot index on both sides (the lifted G, the screened interaction W) obey
 *
 *   M(k)_{PQ} = k_phase(k,P) conj(k_phase(k,Q)) M(k_ibz)_{k_perm(k,P),k_perm(k,Q)},
 *
 * and likewise W(q) with q_perm, q_phase built from qp_symm, Qpts and qp_to_ibz. Rows of time-reversal images
 * (kp_trev, qp_trev) are not filled: they are the complex conjugate of their partners.
 * Closed blocks: block_start lists the first pivot of each smallest index range [block_start[b], block_start[b+1])
 * (last one ending at Np) that op_perm (every operation of the space group, hence k_perm and q_perm) maps onto itself. With pivots listed orbit by orbit the blocks are
 * the orbits; with orbits interleaved they merge, down to a single block [0, Np). A (P, Q) layout cut at block starts
 * makes every permutation rank-local (pivot_block_cuts); the ISDF build also cuts its node ranges and blocks there.
 * op_perm(g, P) = index of Rinv_g r_P for every operation g of the space group (the k_perm of the point mapped by
 * g), with pivots and mesh the pivot grid indices and FFT mesh, so that make_pair_orbit_maps can evaluate the
 * phase exp(i y.r_P) at any crystal point y.
 * Built by make_pivot_symmetry, held by thc_reader_t::pivot_symmetry(), read by the permutation kernels
 * (gw_t::eval_Sigma_all_perm, scr_coulomb_t::eval_Pi_rpa_perm with pivot_permutation) and by the ISDF build
 * (thc::get_ZquG_Cquv_fft_shared_memory, isdf_pivot_symmetry).
 */
struct pivot_symmetry_t {
  nda::array_view<long, 2>        k_perm;    // (nkpts, Np)
  nda::array_view<ComplexType, 2> k_phase;   // (nkpts, Np)
  nda::array_view<long, 2>        q_perm;    // (nqpts, Np)
  nda::array_view<ComplexType, 2> q_phase;   // (nqpts, Np)
  std::vector<std::shared_ptr<void>> table_owner;   // memory behind the four tables: private arrays (adopt) or node-shared windows
  std::vector<long>          block_start;  // first pivot of each closed block, increasing, block_start[0] = 0
  nda::array<long, 2>        op_perm;   // (nsym, Np)
  nda::array<long, 1>        pivots;    // (Np) linearized FFT-grid index of each pivot
  nda::array<long, 1>        mesh;      // (3) FFT mesh

  /// Makes `view` a table with the contents of `a`, owned by this object (and by its copies).
  template <typename T>
  void adopt(nda::array_view<T, 2>& view, nda::array<T, 2> a) {
    auto p = std::make_shared<nda::array<T, 2>>(std::move(a));
    view.rebind(nda::array_view<T, 2>(*p));
    table_owner.push_back(p);
  }
};

namespace detail {

/// (grid index, pivot index) of every pivot, sorted: the lookup table of pivot_images.
inline std::vector<std::pair<long, long>> sorted_pivot_list(nda::array<long, 1> const& pivots) {
  std::vector<std::pair<long, long>> sorted(pivots.size());
  for (long P = 0; P < pivots.size(); ++P) sorted[P] = {pivots(P), P};
  std::sort(sorted.begin(), sorted.end());
  return sorted;
}

/**
 * Index of the pivot r_{S^-1 P} for every pivot P, S = symm_list[op] (-1 where the image is not a pivot), and the number
 * of images that are not pivots. Never aborts. Called by pivot_images_closed (aborting) and by pivots_are_closed.
 */
inline std::pair<nda::array<long, 1>, long> pivot_images(utils::symm_op const& S,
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
  return {std::move(img), nmissing};
}

/**
 * pivot_images of a set of pivots that must be closed: aborts with the number of images that are not pivots.
 * Called by pivot_permutations and by fill_pivot_maps (make_pivot_symmetry and the response_stars star pivot maps).
 */
inline nda::array<long, 1> pivot_images_closed(utils::symm_op const& S,
                                               nda::array<long, 1> const& pivots,
                                               nda::array<long, 1> const& mesh,
                                               std::vector<std::pair<long, long>> const& sorted_pivots) {
  auto [img, nmissing] = pivot_images(S, pivots, mesh, sorted_pivots);
  utils::check(nmissing == 0,
               "pivot_symmetry: the THC pivots are not closed under the space group ({} of {} images are not "
               "pivots). Select the pivots with pivot_selection = 'orbit_closed' (or use a pivot_file made with it).", nmissing, pivots.size());
  return std::move(img);
}

/**
 * op_perm(g, P) = index of the pivot r_{S_g^-1 P} for every operation S_g of ops (pivot_images_closed). Called by
 * make_pivot_symmetry, by the response_stars constructor, by the parent-view constructor of thc_reader_t and by
 * lr_w_irrep_cache (irrep pivot permutations).
 */
inline nda::array<long, 2> pivot_permutations(std::vector<utils::symm_op> const& ops, nda::array<long, 1> const& pivots,
                                              nda::array<long, 1> const& mesh,
                                              std::vector<std::pair<long, long>> const& sorted_pivots) {
  nda::array<long, 2> op_perm(ops.size(), pivots.size());
  for (long g = 0; g < long(ops.size()); ++g)
    op_perm(g, nda::range::all) = pivot_images_closed(ops[g], pivots, mesh, sorted_pivots);
  return op_perm;
}

/**
 * phase(P) = exp(i y.r_P) / exp(i x_from.r_{img(P)}) with img the pivot permutation of S and y = x_to + G0 = Rinv^T x_from,
 * G0 = round(Rinv^T x_from - x_to) (crystal coordinates). Returns the distance of Rinv^T x_from - x_to from the integers;
 * above 1e-6, S does not map x_from onto x_to and the caller aborts. Called by fill_pivot_maps and by response_stars (at Q).
 * @param phase - [OUTPUT] (Np)
 * @param ph_from - [WORK] (Np)
 */
inline double fill_pivot_phase(utils::symm_op const& S, nda::ArrayOfRank<1> auto const& x_from,
                               nda::ArrayOfRank<1> auto const& x_to, nda::ArrayOfRank<1> auto const& img,
                               nda::array<long, 1> const& pivots, nda::array<long, 1> const& mesh,
                               nda::array<ComplexType, 1>& phase, nda::array<ComplexType, 1>& ph_from) {
  nda::array<double, 1> y(3);
  double residual = 0.0;
  for (int a = 0; a < 3; ++a) {
    double d = S.Rinv(0, a) * x_from(0) + S.Rinv(1, a) * x_from(1) + S.Rinv(2, a) * x_from(2) - x_to(a);
    residual = std::max(residual, std::abs(d - std::round(d)));
    y(a) = x_to(a) + std::round(d);
  }
  utils::rspace_phase_factor(y, mesh, pivots, phase);
  utils::rspace_phase_factor(x_from, mesh, pivots, ph_from);
  for (long P = 0; P < pivots.size(); ++P) phase(P) /= ph_from(img(P));
  return residual;
}

/**
 * perm(i,P), phase(i,P) for the points `pts` (crystal coordinates, one row per i) with i_ibz(i) their IBZ
 * partner and op(i) the symmetry operation that maps the IBZ point onto it; rows with skip(i) are left at the
 * identity permutation and phase 1. The phase uses the unwrapped coordinate y_i = Rinv_op^T x_ibz, which is the stored
 * coordinate pts(i) shifted by the reciprocal lattice vector G0 = round(y_i - pts(i)) when the stored operation maps
 * x_ibz onto pts(i) only up to an umklapp; G0 = 0 leaves the stored coordinate bit for bit. Aborts (naming `what`,
 * "k" or "q", the index and the operation) if the stored operation maps x_ibz onto pts(i) only up to a non-integer vector.
 * Only the rows row_first, row_first + row_step, ... are filled, so that the ranks of a node can fill a node-shared table together.
 * Called by make_pivot_symmetry for the k-points and for the q-points, and by response_stars for its stars.
 * @param op_perm - pivot_permutations of symm_list
 * @param perm, phase - [OUTPUT] (n, Np) tables, allocated by the caller
 */
inline void fill_pivot_maps(nda::array<double, 2> const& pts,
                            nda::array<int, 1> const& i_ibz, nda::array<int, 1> const& op,
                            nda::array<bool, 1> const& skip,
                            std::vector<utils::symm_op> const& symm_list,
                            nda::array<long, 1> const& pivots, nda::array<long, 1> const& mesh,
                            nda::array<long, 2> const& op_perm,
                            nda::MemoryArrayOfRank<2> auto &&perm, nda::MemoryArrayOfRank<2> auto &&phase, std::string const& what,
                            long row_first = 0, long row_step = 1) {
  long n = pts.extent(0), Np = pivots.size();
  utils::check(perm.extent(0) == n and perm.extent(1) == Np and phase.extent(0) == n and phase.extent(1) == Np,
               "fill_pivot_maps: the tables must be ({}, {})", n, Np);
  nda::array<ComplexType, 1> ph(Np), ph_ibz(Np);
  for (long i = row_first; i < n; i += row_step) {
    if (skip(i)) {
      for (long P = 0; P < Np; ++P) { perm(i, P) = P; phase(i, P) = 1.0; }
      continue;
    }
    // 1. perm(i,P) = index of S^-1 r_P
    perm(i, nda::range::all) = op_perm(op(i), nda::range::all);
    // 2. phase(i,P), x_from = x_ibz, x_to = pts(i)
    const double d = fill_pivot_phase(symm_list[op(i)], pts(i_ibz(i), nda::range::all), pts(i, nda::range::all),
                                      op_perm(op(i), nda::range::all), pivots, mesh, ph, ph_ibz);
    utils::check(d <= 1e-6,
                 "pivot_symmetry: the stored operation {} of {}-point {} does not map its IBZ point onto it up to a "
                 "reciprocal lattice vector (residual {:.3e}).", op(i), what, i, d);
    phase(i, nda::range::all) = ph;
  }
}

/**
 * First pivot of each closed block (pivot_symmetry_t::block_start) from the permutations of every operation of the space group
 * (op_perm), which contain those of the stored k and q operations and those of the pair orbits (make_pair_orbit_maps).
 * Called by make_pivot_symmetry.
 */
inline std::vector<long> closed_block_starts(nda::array<long, 2> const& op_perm) {
  long Np = op_perm.extent(1);
  // 1. union-find over the edges P - op_perm(g,P)
  std::vector<long> parent(Np);
  for (long P = 0; P < Np; ++P) parent[P] = P;
  auto find = [&](long P) {
    while (parent[P] != P) { parent[P] = parent[parent[P]]; P = parent[P]; }
    return P;
  };
  for (long g = 0; g < op_perm.extent(0); ++g)
    for (long P = 0; P < Np; ++P) {
      long a = find(P), b = find(op_perm(g, P));
      if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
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
 * tau-side layout of pivot_permutation (scr_coulomb_t::eval_Pi_rpa_perm) and by the node ranges of the ISDF build
 * (thc::get_ZquG_Cquv_fft_shared_memory, isdf_pivot_symmetry).
 */
inline std::vector<long> pivot_block_cuts(std::vector<long> const& block_start, long Np, long n) {
  long nb = block_start.size();
  utils::check(nb >= n,
               "pivot_permutation or isdf_pivot_symmetry: {} closed pivot blocks cannot be cut into {} non-empty chunks: either "
               "there are too many ranks along one axis of the (P, Q) grid (or nodes in the ISDF build) for this number of blocks, or the pivots are not listed "
               "orbit by orbit (pivot_selection = 'orbit_closed' lists them so).", nb, n);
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
 * (P_origin, NP, Q_origin, NQ) of the (P, Q) block of rank `rank` on a grid of np_P x np_Q ranks (C order: Q fastest,
 * then P) when the P and Q axes are cut at P_cuts and Q_cuts (pivot_block_cuts): the orbit-aligned layout of
 * pivot_permutation. Called by scr_coulomb_t::Pi_tau_orbit_block and hf_t::thc_hf_Xqindep_perm.
 */
inline std::array<long, 4> pivot_orbit_block(long rank, long np_P, long np_Q,
                                             std::vector<long> const& P_cuts, std::vector<long> const& Q_cuts) {
  long iQ = rank % np_Q;
  long iP = (rank / np_Q) % np_P;
  return {P_cuts[iP], P_cuts[iP + 1] - P_cuts[iP], Q_cuts[iQ], Q_cuts[iQ + 1] - Q_cuts[iQ]};
}

/**
 * Permutation and phase of a pivot map (k_perm/k_phase or q_perm/q_phase) restricted to one rank's (P, Q) block
 * [P_origin, P_origin + NP) x [Q_origin, Q_origin + NQ), as local indices: perm_P(i, iP) = perm(i, P_origin + iP) -
 * P_origin, phase_P(i, iP) = phase(i, P_origin + iP), and likewise Q with the conjugate phase. Built by
 * make_local_pivot_maps for the orbit-aligned layout of pivot_permutation; read by permute_pivot_pairs.
 */
struct local_pivot_maps_t {
  nda::array<long, 2>        perm_P, perm_Q;          // (n, NP), (n, NQ)
  nda::array<ComplexType, 2> phase_P, phase_Q_conj;   // (n, NP), (n, NQ)
};

/**
 * local_pivot_maps_t of the rows i with not skip(i) (the other rows stay zero). Aborts if an image of a local pivot
 * leaves the local block: the (P, Q) layout is not cut at closed blocks (pivot_block_cuts). Called once per call by
 * scr_coulomb_t::eval_Pi_rpa_perm (k maps) gw_t::eval_Sigma_all_perm (k and q maps) and hf_t::thc_hf_Xqindep_perm (k and q maps).
 */
inline local_pivot_maps_t make_local_pivot_maps(nda::ArrayOfRank<2> auto const& perm,
                                                nda::ArrayOfRank<2> auto const& phase,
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
 * One row of permute_pivot_pairs: out row `out_row` is built from in row `in_row` with the maps of point i, and
 * conjugated if conj (a time-reversal image).
 */
struct pivot_row_t {
  long i, in_row, out_row;
  bool conj;
};

/**
 * The rows of `rows` (out_row = mesh slot of the point) that the real k -> R transform fft_kR_t::half_to_real needs, renumbered
 * to the rows of the half spectrum: the point of slot s goes to row half_row(minus_slot(s)) if that is in the half spectrum
 * (R(r) = sum_k e^{-ikr} X(k) = sum_s e^{+isr} X(-s)); the other points are the conjugates of stored ones (real R space). Called by
 * eval_Pi_rpa_perm and eval_Sigma_all_perm for the real R-space path, before permute_pivot_pairs into an (nkpts_half, nrep) array.
 */
inline std::vector<pivot_row_t> half_spectrum_rows(std::vector<pivot_row_t> const& rows, auto const& fft) {
  std::vector<pivot_row_t> half;
  for (auto r : rows) {
    r.out_row = fft.half_row(fft.minus_slot(r.out_row));
    if (r.out_row >= 0) half.push_back(r);
  }
  return half;
}

/**
 * Orientation of the unordered pair orbits {(P, Q), (Q, P)} of the pivot pairs, for a matrix M(x) that is Hermitian in the pivot
 * basis (Pi(q, tau), W(q, tau), G_aux(k, tau), Sigma_aux(k, tau)): M(x)_{QP} = conj(M(x)_{PQ}), so only one of the two blocks
 * (o, o') and (o', o) of closed pivot blocks (pivot_symmetry_t::block_start) is computed, and the other is its conjugate transpose.
 * The pair orbits of the space group never leave their pair of closed blocks, so the orientation is a property of the block pair:
 *   selected(o, o') for o != o': exactly one of (o, o'), (o', o); selected(o, o) = true (the diagonal blocks stay unfolded).
 * The orientation balances the representatives (orbits of pairs) over the tiles (P chunk, Q chunk) of the orbit-aligned layout
 * (pivot_block_cuts): the unordered block pairs by decreasing number of orbits go to the tile with the smaller load, then single
 * block pairs flip to the tile of their transpose while that lowers the larger load of the two tiles, to a fixed point. The input is
 * the pivot symmetry and the cuts only, so every rank obtains the same selection (ties by block pair order, o < o' row-major).
 * Built by make_pair_orbit_selection, read by make_pair_orbit_maps, project_little_group and the W Dyson step of
 * scr_coulomb_t (irrep_tile_entry_lists, fill_hermitian_irrep_blocks) and by the eps^-1 head (eval_eps_inv_q).
 */
struct pair_orbit_selection_t {
  std::vector<long>   block_start;   // (n_blocks + 1) first pivot of each closed block, Np at the end
  std::vector<long>   block_of;      // (Np) closed block of each pivot
  nda::array<bool, 2> selected;      // (n_blocks, n_blocks)
  long n_blocks() const { return long(block_start.size()) - 1; }
  /// true if the pair (P, Q) lies in a selected block pair
  bool operator()(long P, long Q) const { return selected(block_of[P], block_of[Q]); }
  /// (NP, NQ) mask of the pairs of the local block [P0, P0 + NP) x [Q0, Q0 + NQ) in selected block pairs
  nda::array<bool, 2> local_mask(long P0, long NP, long Q0, long NQ) const {
    nda::array<bool, 2> m(NP, NQ);
    for (long iP = 0; iP < NP; ++iP)
      for (long iQ = 0; iQ < NQ; ++iQ) m(iP, iQ) = (*this)(P0 + iP, Q0 + iQ);
    return m;
  }
  /// Local (iP0, nP, iQ0, nQ) of the diagonal blocks (o, o) inside the local block (a tile cut at block starts holds them whole)
  std::vector<std::array<long, 4>> local_diagonal_blocks(long P0, long NP, long Q0, long NQ) const {
    std::vector<std::array<long, 4>> d;
    for (long o = 0; o < n_blocks(); ++o) {
      long a = block_start[o], b = block_start[o + 1];
      if (a >= P0 and b <= P0 + NP and a >= Q0 and b <= Q0 + NQ) d.push_back({a - P0, b - a, a - Q0, b - a});
    }
    return d;
  }
  /// Runs [c0, c1) of local columns of the tile columns [Q0, Q0 + NQ) (cut at block starts) that lie in selected block pairs with the
  /// closed block of the row pivot P
  std::vector<std::array<long, 2>> selected_column_runs(long P, long Q0, long NQ) const {
    std::vector<std::array<long, 2>> runs;
    long o = block_of[P];
    for (long o2 = block_of[Q0]; o2 < n_blocks() and block_start[o2] < Q0 + NQ; ++o2) {
      if (not selected(o, o2)) continue;
      long c0 = block_start[o2] - Q0, c1 = block_start[o2 + 1] - Q0;
      if (not runs.empty() and runs.back()[1] == c0) runs.back()[1] = c1; else runs.push_back({c0, c1});
    }
    return runs;
  }
  /// Rows [row0, row0 + nrow) of the local tile that form one closed block, with the runs of local columns they pair with in selected
  /// block pairs
  struct row_group_t {
    long row0, nrow;
    std::vector<std::array<long, 2>> runs;
  };
  /**
   * The row groups of the local block [P0, P0 + NP) x [Q0, Q0 + NQ): one per closed block o of the rows, with the column runs of the
   * selected block pairs (o, o'). Called by the sub-block lift (primary_to_aux_row_groups) and the sub-block Sigma a2p, which then
   * touch the selected pairs only. The tile rows are cut at block starts (pivot_block_cuts), which is checked.
   */
  std::vector<row_group_t> row_groups(long P0, long NP, long Q0, long NQ) const {
    std::vector<row_group_t> groups;
    if (NP == 0 or NQ == 0) return groups;   // empty tile: nothing to lift or project
    utils::check(block_start[block_of[P0]] == P0 and block_start[block_of[P0 + NP - 1] + 1] == P0 + NP,
                 "pair_orbit_selection_t::row_groups: the tile rows [{}, {}) are not cut at closed block starts", P0, P0 + NP);
    utils::check(block_start[block_of[Q0]] == Q0 and block_start[block_of[Q0 + NQ - 1] + 1] == Q0 + NQ,
                 "pair_orbit_selection_t::row_groups: the tile columns [{}, {}) are not cut at closed block starts", Q0, Q0 + NQ);
    for (long o = block_of[P0]; o <= block_of[P0 + NP - 1]; ++o)
      groups.push_back({block_start[o] - P0, block_start[o + 1] - block_start[o], selected_column_runs(block_start[o], Q0, NQ)});
    return groups;
  }
};

/**
 * pair_orbit_selection_t of the pivot symmetry ps for the tiles cut at P_cuts and Q_cuts (pivot_block_cuts, n + 1 points each):
 *   1. n(o, o') = number of pair orbits (smallest key P*Np + Q of the orbit under op_perm) whose representative lies in the block
 *      pair (o, o'); aborts if an orbit leaves its block pair
 *   2. tile of each block pair (chunk of o in P_cuts, chunk of o' in Q_cuts); the diagonal blocks, and the block pairs of o < o' whose
 *      two orientations lie in one tile, load their tile; the other pairs sorted by decreasing n (ties in row-major order) go to the
 *      tile with the smaller load (ties: the orientation (o, o'))
 *   3. flips of single block pairs that lower the larger load of their two tiles, in the same order, until none does
 * Called once per call by eval_Pi_rpa_perm, eval_Sigma_all_perm and by the W Dyson step, with the cuts of the tile layout.
 */
inline pair_orbit_selection_t make_pair_orbit_selection(pivot_symmetry_t const& ps, std::vector<long> const& P_cuts,
                                                        std::vector<long> const& Q_cuts) {
  long nsym = ps.op_perm.extent(0), Np = ps.op_perm.extent(1), nb = ps.block_start.size();
  for (auto const* cuts : {&P_cuts, &Q_cuts})
    for (size_t j = 0; j + 1 < cuts->size(); ++j)
      utils::check(std::binary_search(ps.block_start.begin(), ps.block_start.end(), (*cuts)[j]),
                   "make_pair_orbit_selection: the tile cut {} is not the start of a closed pivot block", (*cuts)[j]);
  pair_orbit_selection_t s;
  s.block_start = ps.block_start;
  s.block_start.push_back(Np);
  s.block_of.assign(Np, 0);
  for (long o = 0; o < nb; ++o)
    for (long P = s.block_start[o]; P < s.block_start[o + 1]; ++P) s.block_of[P] = o;
  // 1. orbits per block pair
  nda::array<long, 2> n_orb = nda::zeros<long>(nb, nb);
  long nout = 0;
  for (long P = 0; P < Np; ++P)
    for (long Q = 0; Q < Np; ++Q) {
      long key = P * Np + Q;
      bool is_rep = true;
      for (long g = 1; g < nsym and is_rep; ++g) is_rep = ps.op_perm(g, P) * Np + ps.op_perm(g, Q) >= key;
      if (not is_rep) continue;
      long o = s.block_of[P], o2 = s.block_of[Q];
      ++n_orb(o, o2);
      for (long g = 1; g < nsym; ++g)
        if (s.block_of[ps.op_perm(g, P)] != o or s.block_of[ps.op_perm(g, Q)] != o2) ++nout;
    }
  utils::check(nout == 0, "make_pair_orbit_selection: {} pair images leave their pair of closed pivot blocks", nout);
  // 2. tiles and the greedy orientation
  auto chunk_of = [](std::vector<long> const& cuts, long p) { return long(std::upper_bound(cuts.begin(), cuts.end(), p) - cuts.begin()) - 1; };
  long nQ = long(Q_cuts.size()) - 1;
  std::vector<long> row_chunk(nb), col_chunk(nb);
  for (long o = 0; o < nb; ++o) { row_chunk[o] = chunk_of(P_cuts, ps.block_start[o]); col_chunk[o] = chunk_of(Q_cuts, ps.block_start[o]); }
  auto tile = [&](long o, long o2) { return row_chunk[o] * nQ + col_chunk[o2]; };
  std::vector<long> load((P_cuts.size() - 1) * nQ, 0);
  struct pair_t { long o, o2, a, b, w; };   // a, b: tiles of (o, o2) and (o2, o)
  std::vector<pair_t> pairs;
  s.selected = nda::array<bool, 2>(nb, nb);
  s.selected = false;
  for (long o = 0; o < nb; ++o) {
    s.selected(o, o) = true;
    load[tile(o, o)] += n_orb(o, o);
    for (long o2 = o + 1; o2 < nb; ++o2) {
      long a = tile(o, o2), b = tile(o2, o), w = n_orb(o, o2);
      s.selected(o, o2) = true;   // the orientation (o, o2), kept for block pairs without orbits or with both orientations in one tile
      if (a == b) load[a] += w;
      else if (w > 0) pairs.push_back({o, o2, a, b, w});
    }
  }
  std::stable_sort(pairs.begin(), pairs.end(), [](pair_t const& x, pair_t const& y) { return x.w > y.w; });
  std::vector<char> on_a(pairs.size());   // the selected orientation is (o, o2), in tile a
  for (size_t i = 0; i < pairs.size(); ++i) {
    auto const& p = pairs[i];
    on_a[i] = load[p.a] <= load[p.b];
    load[on_a[i] ? p.a : p.b] += p.w;
  }
  // 3. flips
  for (bool changed = true; changed;) {
    changed = false;
    for (size_t i = 0; i < pairs.size(); ++i) {
      auto const& p = pairs[i];
      long from = on_a[i] ? p.a : p.b, to = on_a[i] ? p.b : p.a;
      if (std::max(load[from] - p.w, load[to] + p.w) < std::max(load[from], load[to])) {
        load[from] -= p.w; load[to] += p.w; on_a[i] = !on_a[i]; changed = true;
      }
    }
  }
  for (size_t i = 0; i < pairs.size(); ++i) {
    s.selected(pairs[i].o, pairs[i].o2) = on_a[i];
    s.selected(pairs[i].o2, pairs[i].o) = !on_a[i];
  }
  return s;
}

/**
 * Pair orbits of the local (P, Q) block [P_origin, P_origin + NP) x [Q_origin, Q_origin + NQ) under the space group,
 * (P, Q) -> (pi_g P, pi_g Q) with pi_g = pivot_symmetry_t::op_perm(g, .), and the unpack law of a matrix M(x)_{PQ}
 * that carries the pivot index on both sides (Pi(q_ibz), Sigma_aux(k_ibz)) from the matrix at the points y = R_g^T x:
 *
 *   M(x)_{PQ} = theta_{g,x}(P) conj(theta_{g,x}(Q)) M(y)_{pi_g P, pi_g Q},
 *   theta_{g,x}(P) = exp(i x.r_P) / exp(i y.r_{pi_g P}),   y = R_g^T x  (crystal coordinates, not reduced to the BZ),
 *
 * where M(y) is the stored matrix at the mesh point of y. The representative of an orbit is its pair with the
 * smallest global P*Np + Q; pair (P, Q) is the image of its representative c under g = pair_op, the smallest operation
 * with (pi_g P, pi_g Q) = c (the identity for a representative). Built by make_pair_orbit_maps, read by
 * permute_pivot_pairs and unpack_pair_orbits.
 */
struct pair_orbit_maps_t {
  std::vector<std::pair<long, long>> reps;   // local (iP, iQ) of each representative: the columns of the rep arrays
  nda::array<long, 2>        pair_rep;       // (NP, NQ) column of the representative of the pair's orbit
  nda::array<int, 2>         pair_op;        // (NP, NQ) operation g mapping the pair to its representative
  nda::array<long, 2>        src_slot;       // (nsym, n_x) mesh slot of y = R_g^T x
  nda::array<ComplexType, 3> theta_P;        // (nsym, n_x, NP)
  nda::array<ComplexType, 3> theta_Q_conj;   // (nsym, n_x, NQ)
  // (NP, NQ) pairs that have a column: those in selected block pairs (unordered orbits, Hermitian matrices) or one of each mirror
  // pair (P,Q), (Q,P) (response_pairs); the others are filled from the transposes. Empty: every pair (unfolded)
  nda::array<bool, 2>        selected;
};

/**
 * Crystal coordinates (n, 3) of q-points given in cartesian coordinates (Qpts are stored in cartesian coordinates:
 * kcart = recv^T kcrys, so qcrys = (recv^T)^{-1} qcart). Called by make_pivot_symmetry (all q) and
 * scr_coulomb_t::eval_Pi_rpa_perm (IBZ q), which need the q-points in the coordinates of the pivot phases.
 */
inline nda::array<double, 2> qpts_to_crystal(mf::MF const& mf, nda::ArrayOfRank<2> auto const& Qpts_cart) {
  long n = Qpts_cart.extent(0);
  nda::matrix<double> recvT(nda::transpose(mf.recv()));
  nda::inverse3_in_place(recvT);
  nda::array<double, 2> Qpts_c(n, 3);
  for (long iq = 0; iq < n; ++iq)
    for (long a = 0; a < 3; ++a)
      Qpts_c(iq, a) = recvT(a, 0)*Qpts_cart(iq, 0) + recvT(a, 1)*Qpts_cart(iq, 1) + recvT(a, 2)*Qpts_cart(iq, 2);
  return Qpts_c;
}

/**
 * Phases exp(i y.r_P) at the n pivots P = op_perm(g, origin + i), i in [0, n) (P = origin + i if g < 0).
 * Called by make_pair_orbit_maps and make_little_group_projector, which need the phases only at the pivots of their local (P, Q) block
 * and at the images of those, not at all Np pivots.
 */
inline nda::array<ComplexType, 1> pivot_phases(pivot_symmetry_t const& ps, nda::ArrayOfRank<1> auto const& y, int g, long origin, long n) {
  nda::array<long, 1> pts(n);
  for (long i = 0; i < n; ++i) pts(i) = ps.pivots(g < 0 ? origin + i : ps.op_perm(g, origin + i));
  nda::array<ComplexType, 1> ph(n);
  utils::rspace_phase_factor(y, ps.mesh, pts, ph);
  return ph;
}

/**
 * Logs the number of pair-orbit representatives per rank (min/mean/max and max/mean) over the ranks of `comm`.
 * Collective over `comm`. Called after make_pair_orbit_maps by eval_Pi_rpa_perm, eval_Sigma_all_perm and thc_hf_Xqindep_perm, with the
 * t-pool communicator, to show how balanced the representative columns are.
 */
inline void log_pair_orbit_counts(auto& comm, long nrep) {
  std::vector<long> nrep_all(comm.size());
  comm.all_gather_n(&nrep, 1, nrep_all.data());
  long nrep_sum = 0;
  for (long n : nrep_all) nrep_sum += n;
  long nrep_max = *std::max_element(nrep_all.begin(), nrep_all.end());
  app_log(2, "    - pair orbits: representatives per rank min/mean/max {}/{:.1f}/{}, max/mean {:.3f}",
          *std::min_element(nrep_all.begin(), nrep_all.end()), double(nrep_sum) / nrep_all.size(), nrep_max,
          double(nrep_max) * nrep_all.size() / double(nrep_sum));
}

/**
 * Of the two mirror pairs (P,Q) and (Q,P) of pivots, one is computed: true if it is (P,Q). Both are true if one orbit under the
 * pivot permutations op_perm (|G|, Np) holds them. The answer is the same for all pairs of an orbit, so a selection never splits one.
 */
inline bool mirror_pair_selected(nda::array<long, 2> const& op_perm, long P, long Q) {
  const long Np = op_perm.extent(1);
  long key = P * Np + Q, mirror = Q * Np + P;   // the smallest keys of the two orbits
  for (long g = 1; g < op_perm.extent(0); ++g) {
    const long gP = op_perm(g, P), gQ = op_perm(g, Q);
    key = std::min(key, gP * Np + gQ);
    mirror = std::min(mirror, gQ * Np + gP);
  }
  if (key == mirror) return true;
  // a scrambled parity of the smaller key picks the orientation, which spreads the two evenly over the tiles
  const bool parity = ((std::min(key, mirror) * 2654435761L) >> 13) & 1;
  return (key < mirror) == parity;
}

/// mirror_pair_selected on the block [P_origin, P_origin + NP) x [Q_origin, Q_origin + NQ). Passed to make_pair_orbit_maps by
/// response_pairs (ERI/response_stars.hpp) where the unselected pairs are received as transposes.
inline nda::array<bool, 2> mirror_pair_mask(nda::array<long, 2> const& op_perm, long P_origin, long NP, long Q_origin, long NQ) {
  nda::array<bool, 2> mask(NP, NQ);
  for (long p = 0; p < NP; ++p)
    for (long q = 0; q < NQ; ++q) mask(p, q) = mirror_pair_selected(op_perm, P_origin + p, Q_origin + q);
  return mask;
}

/**
 * pair_orbit_maps_t of the local (P, Q) block for the points x_crys (n_x, 3) (crystal coordinates), on the full
 * Gamma-centered mesh kp_grid. Aborts if an image of a local pivot leaves the block (the layout is not cut at closed
 * pivot blocks) or if R_g^T x is not a mesh point. Called once per call by scr_coulomb_t::eval_Pi_rpa_perm (x = IBZ q),
 * gw_t::eval_Sigma_all_perm (x = IBZ k), hf_t::thc_hf_Xqindep_perm (x = IBZ k) and the LR response_pairs and pair_orbit_reader, so that
 * only one pair per orbit goes through the k<->R FFTs.
 * With a mask `selected` (NP, NQ; empty: every pair) only the orbits of selected pairs get a column and m.selected is the mask: the
 * unselected pairs are transposes of selected ones, which the caller completes (unpack_pair_orbits leaves them unset). The mask is
 * pair_orbit_selection_t::local_mask (Hermitian matrices) or mirror_pair_mask (response_pairs); it must not split an orbit.
 * With local_orbits an image of a local pivot may leave the block: an orbit is then its intersection with the block.
 */
inline pair_orbit_maps_t make_pair_orbit_maps(pivot_symmetry_t const& ps, std::vector<utils::symm_op> const& symm_list,
                                              nda::array<double, 2> const& x_crys,
                                              nda::ArrayOfRank<1> auto const& kp_grid,
                                              long P_origin, long NP, long Q_origin, long NQ,
                                              nda::array<bool, 2> selected = {},
                                              bool local_orbits = false) {
  long nsym = ps.op_perm.extent(0), Np = ps.op_perm.extent(1), nx = x_crys.extent(0);
  utils::check(nsym == long(symm_list.size()), "make_pair_orbit_maps: {} permutations for {} operations",
               nsym, symm_list.size());
  for (long P = 0; P < Np; ++P)
    utils::check(ps.op_perm(0, P) == P, "make_pair_orbit_maps: operation 0 is not the identity on the pivots");
  pair_orbit_maps_t m;

  // 1. representative key (smallest global P*Np+Q of the orbit) and the smallest g reaching it, for every local pair
  nda::array<long, 2> rep_key(NP, NQ);
  m.pair_op = nda::array<int, 2>::zeros({NP, NQ});
  long nout = 0;
  for (long iP = 0; iP < NP; ++iP)
    for (long iQ = 0; iQ < NQ; ++iQ) {
      long P = P_origin + iP, Q = Q_origin + iQ;
      long best = P * Np + Q;
      int g_best = 0;
      for (int g = 1; g < nsym; ++g) {
        long gP = ps.op_perm(g, P), gQ = ps.op_perm(g, Q);
        if (gP < P_origin or gP >= P_origin + NP or gQ < Q_origin or gQ >= Q_origin + NQ) { ++nout; continue; }
        if (gP * Np + gQ < best) { best = gP * Np + gQ; g_best = g; }
      }
      rep_key(iP, iQ) = best;
      m.pair_op(iP, iQ) = g_best;
    }
  // A local orbit is the intersection of a group orbit with this tile.
  // Its minimum is common to all local members, even for a split orbit.
  utils::check(local_orbits || nout == 0, "pivot_permutation: {} pair images leave the local (P, Q) block [{}, {}) x [{}, {}): the "
               "layout is not cut at closed pivot blocks.", nout, P_origin, P_origin + NP, Q_origin, Q_origin + NQ);

  // 2. columns: the pairs that are their own representative, in scan order (with a selection, the selected ones)
  const bool folded = selected.size() > 0;   // true: only the selected pairs get a column
  m.selected = std::move(selected);
  utils::check(not folded or m.selected.shape() == std::array<long, 2>{NP, NQ}, "make_pair_orbit_maps: mask shape");
  nda::array<long, 2> column_of_pair = nda::array<long, 2>::zeros({NP, NQ});   // column of a representative pair
  for (long iP = 0; iP < NP; ++iP)
    for (long iQ = 0; iQ < NQ; ++iQ)
      if (rep_key(iP, iQ) == (P_origin + iP) * Np + Q_origin + iQ and (not folded or m.selected(iP, iQ))) {
        column_of_pair(iP, iQ) = long(m.reps.size());
        m.reps.emplace_back(iP, iQ);
      }
  // every representative lies in the local block (checked in 1.), so its key decodes to local indices; the unselected pairs
  // get column 0 (never read)
  m.pair_rep = nda::array<long, 2>(NP, NQ);
  for (long iP = 0; iP < NP; ++iP)
    for (long iQ = 0; iQ < NQ; ++iQ) {
      const long rP = rep_key(iP, iQ) / Np - P_origin, rQ = rep_key(iP, iQ) % Np - Q_origin;
      utils::check(not folded or m.selected(iP, iQ) == m.selected(rP, rQ), "make_pair_orbit_maps: the selection splits a pair orbit");
      m.pair_rep(iP, iQ) = folded and not m.selected(iP, iQ) ? 0 : column_of_pair(rP, rQ);
    }

  // 3. source slot and theta of every (g, x)
  m.src_slot = nda::array<long, 2>(nsym, nx);
  m.theta_P = nda::array<ComplexType, 3>(nsym, nx, NP);
  m.theta_Q_conj = nda::array<ComplexType, 3>(nsym, nx, NQ);
  nda::array<double, 1> y(3);
  for (long ix = 0; ix < nx; ++ix) {
    auto ph_xP = pivot_phases(ps, x_crys(ix, nda::range::all), -1, P_origin, NP);
    auto ph_xQ = pivot_phases(ps, x_crys(ix, nda::range::all), -1, Q_origin, NQ);
    for (long g = 0; g < nsym; ++g) {
      // y = R_g^T x
      for (int a = 0; a < 3; ++a)
        y(a) = symm_list[g].R(0, a) * x_crys(ix, 0) + symm_list[g].R(1, a) * x_crys(ix, 1) + symm_list[g].R(2, a) * x_crys(ix, 2);
      std::array<long, 3> mi;
      for (int a = 0; a < 3; ++a) {
        double md = y(a) * kp_grid(a);
        mi[a] = std::llround(md);
        utils::check(std::abs(md - double(mi[a])) < 1e-6, "make_pair_orbit_maps: R_g^T x is not a mesh point");
        mi[a] = ((mi[a] % kp_grid(a)) + kp_grid(a)) % kp_grid(a);
      }
      m.src_slot(g, ix) = (mi[0] * kp_grid(1) + mi[1]) * kp_grid(2) + mi[2];
      auto ph_yP = pivot_phases(ps, y, g, P_origin, NP);
      auto ph_yQ = pivot_phases(ps, y, g, Q_origin, NQ);
      for (long iP = 0; iP < NP; ++iP)
        m.theta_P(g, ix, iP) = ph_xP(iP) / ph_yP(iP);
      for (long iQ = 0; iQ < NQ; ++iQ)
        m.theta_Q_conj(g, ix, iQ) = std::conj(ph_xQ(iQ) / ph_yQ(iQ));
    }
  }
  return m;
}

/**
 * Orbit tables of the projection onto the pair law of the little group H_x = {h : R_h^T x = x + G0, G0 a reciprocal lattice
 * vector} at the points x_crys (n_x, 3) (crystal coordinates), for the local block [P_origin, P_origin + NP) x
 * [Q_origin, Q_origin + NQ) of the pivot pairs. With the unwrapped y_h = R_h^T x, theta_{h,x}(P) = exp(i x.r_P) / exp(i y_h.r_{pi_h P})
 * and (T_h M)(x)_{PQ} = theta_{h,x}(P) conj(theta_{h,x}(Q)) M(x)_{pi_h P, pi_h Q}, h -> T_h is a group action, so the
 * projection P_H M = 1/|H_x| sum_h T_h M obeys T_h P_H M = P_H M and is fixed by its values on one pair c of every H_x-orbit
 * of pairs {(pi_h P, pi_h Q)}. With w_e = theta_{h_e,x}(c_P) conj(theta_{h_e,x}(c_Q)) for the element e = pi_{h_e} c of the
 * orbit of c, and S_c = sum_{s in Stab(c)} theta_{s,x}(c_P) conj(theta_{s,x}(c_Q)) (the pair phases of the operations that fix c):
 *   (P_H M)(c) = S_c / |H_x| sum_e w_e M(e),   (P_H M)(e) = conj(w_e) (P_H M)(c),
 * so S_c = 0 (a nontrivial phase on the stabilizer) gives (P_H M)(c) = 0, as in the full sum over H_x.
 * Orbit o of point ix lists its elements e as orbit_pair (flat index iP*NQ + iQ of the local block, the first one is
 * the representative c, found by scanning the block in order) and the operations h_e as orbit_op; elements of
 * orbit_pair[ix] are the NP*NQ pairs of the block, each once.
 * Magnetic little group (time reversal, npol = 1, any nspin: the matrices of a time-reversal image are the complex conjugate of their
 * partners): the antiunitary elements a = h T with R_h^T x = -x + G0 (y_a = R_h^T x unwrapped) act as
 *   (A_a M)(x)_{PQ} = theta_{a,x}(P) conj(theta_{a,x}(Q)) conj(M(x)_{pi_a P, pi_a Q}),  theta_{a,x}(P) = exp(i x.r_P) / exp(i y_a.r_{pi_a P}),
 * the law D_a conj(M) D_a^H of little_group_rep_t. They form a coset a_0 H_x (the phases of the products cancel in D_a conj(M) D_a^H),
 * so the projection onto the magnetic little group is
 *   P_M M = 1/(2|H_x|) (sum_h T_h M + sum_a A_a M) = 1/2 (M' + A_{a_0} M'),   M' = P_H M,
 * the average of the unitary projection and its image under one antiunitary element a_0 (a point with H_x = {identity} and one
 * antiunitary element is projected too). Built once per call by make_little_group_projector, read by project_little_group.
 */
struct little_group_projector_t {
  long NP = 0, NQ = 0;
  std::vector<std::vector<int>>      orbit_ptr;    // [ix] (n_orbits + 1) start of each orbit in orbit_pair; empty if |H_x| = 1
  std::vector<std::vector<int>>      orbit_pair;   // [ix] (NP*NQ) flat local index of the pair, orbit by orbit
  std::vector<std::vector<uint8_t>>  orbit_op;     // [ix] (NP*NQ) operation h_e with pi_{h_e} c = e
  std::vector<std::vector<ComplexType>> orbit_scale;   // [ix] (n_orbits) S_c / |H_x|
  nda::array<ComplexType, 3> theta_P;              // (n_x, nsym, NP) theta_{h,x}(P), h in H_x
  nda::array<ComplexType, 3> theta_Q_conj;         // (n_x, nsym, NQ) conj(theta_{h,x}(Q))
  std::vector<char>          has_anti;             // [ix] the magnetic little group of x has an antiunitary element a_0 (see above)
  nda::array<long, 2>        anti_perm_P, anti_perm_Q;   // (n_x, NP), (n_x, NQ) local index of pi_{a_0} P, pi_{a_0} Q
  nda::array<ComplexType, 2> anti_theta_P, anti_theta_Q_conj;   // (n_x, NP), (n_x, NQ) theta_{a_0,x}(P), conj(theta_{a_0,x}(Q))
  long n_x() const { return long(orbit_ptr.size()); }
  // bytes of the orbit tables, theta tables included
  double bytes() const {
    double b = 16.0 * (theta_P.size() + theta_Q_conj.size() + anti_theta_P.size() + anti_theta_Q_conj.size())
             + 8.0 * (anti_perm_P.size() + anti_perm_Q.size());
    for (long ix = 0; ix < n_x(); ++ix)
      b += 4.0 * orbit_ptr[ix].size() + 4.0 * orbit_pair[ix].size() + orbit_op[ix].size() + 16.0 * orbit_scale[ix].size();
    return b;
  }
};

/**
 * little_group_projector_t of the local block of the pivot pairs at the points x_crys (n_x, 3), from the pivot
 * permutations of all operations; with `magnetic` it also holds the antiunitary element a_0 of the magnetic little group (set for
 * npol = 1, where the stored matrices of a time-reversal image are the conjugates of their partners). The detection of H_x and a_0
 * and their (permutation, theta) repeat little_group_rep_t of make_little_group_rep (little_group_basis.hpp), which holds global
 * permutations of one point; here they are shifted to the local block and tabulated for every point of x_crys, so keep the two laws
 * identical. Aborts if an image of a local pivot leaves the block (the layout is not cut at closed pivot
 * blocks). Called once per call by scr_coulomb_t::eval_Pi_rpa_perm (x = IBZ k) gw_t::eval_Sigma_all_perm (x = IBZ k and x = IBZ q) and hf_t::thc_hf_Xqindep_perm (x = IBZ k and x = IBZ q).
 */
inline little_group_projector_t make_little_group_projector(pivot_symmetry_t const& ps,
                                                            std::vector<utils::symm_op> const& symm_list,
                                                            nda::array<double, 2> const& x_crys,
                                                            long P_origin, long NP, long Q_origin, long NQ,
                                                            bool magnetic = false) {
  long nsym = ps.op_perm.extent(0), nx = x_crys.extent(0);
  utils::check(nsym == long(symm_list.size()) and nsym <= 255, "make_little_group_projector: {} permutations for {} operations",
               nsym, symm_list.size());
  little_group_projector_t m;
  m.NP = NP;
  m.NQ = NQ;
  m.orbit_ptr.resize(nx); m.orbit_pair.resize(nx); m.orbit_op.resize(nx); m.orbit_scale.resize(nx);
  m.theta_P = nda::array<ComplexType, 3>::zeros({nx, nsym, NP});
  m.theta_Q_conj = nda::array<ComplexType, 3>::zeros({nx, nsym, NQ});
  m.has_anti.assign(nx, 0);
  if (magnetic) {   // the antiunitary tables are left empty otherwise
    m.anti_perm_P = nda::array<long, 2>::zeros({nx, NP});
    m.anti_perm_Q = nda::array<long, 2>::zeros({nx, NQ});
    m.anti_theta_P = nda::array<ComplexType, 2>::zeros({nx, NP});
    m.anti_theta_Q_conj = nda::array<ComplexType, 2>::zeros({nx, NQ});
  }
  nda::array<double, 1> y(3);
  utils::check(NP * NQ < long(std::numeric_limits<int>::max()), "make_little_group_projector: the local block ({}, {}) has too many pairs for an int index", NP, NQ);
  std::vector<char> seen(NP * NQ);
  long nout = 0;
  for (long ix = 0; ix < nx; ++ix) {
    auto ph_xP = pivot_phases(ps, x_crys(ix, nda::range::all), -1, P_origin, NP);
    auto ph_xQ = pivot_phases(ps, x_crys(ix, nda::range::all), -1, Q_origin, NQ);
    // 1. H_x = {h : R_h^T x = x + G0} and theta_{h,x} of its operations (the identity, operation 0, is first); the first antiunitary
    //    element a_0 = g T, R_g^T x = -x + G0, and its theta
    std::vector<int> little;
    for (int g = 0; g < nsym; ++g) {
      bool in_little_group = true;
      bool in_anti = magnetic and not m.has_anti[ix];   // a_0 is the first operation that maps x to -x (mod a reciprocal lattice vector)
      for (int a = 0; a < 3; ++a) {
        y(a) = symm_list[g].R(0, a) * x_crys(ix, 0) + symm_list[g].R(1, a) * x_crys(ix, 1) + symm_list[g].R(2, a) * x_crys(ix, 2);
        double d = y(a) - x_crys(ix, a), e = y(a) + x_crys(ix, a);
        if (std::abs(d - std::round(d)) > 1e-6) in_little_group = false;
        if (std::abs(e - std::round(e)) > 1e-6) in_anti = false;
      }
      if (not in_little_group and not in_anti) continue;
      auto ph_yP = pivot_phases(ps, y, g, P_origin, NP);
      auto ph_yQ = pivot_phases(ps, y, g, Q_origin, NQ);
      if (in_anti) {
        m.has_anti[ix] = 1;
        for (long iP = 0; iP < NP; ++iP) {
          long gP = ps.op_perm(g, P_origin + iP) - P_origin;
          if (gP < 0 or gP >= NP) { ++nout; gP = iP; }
          m.anti_perm_P(ix, iP) = gP;
          m.anti_theta_P(ix, iP) = ph_xP(iP) / ph_yP(iP);
        }
        for (long iQ = 0; iQ < NQ; ++iQ) {
          long gQ = ps.op_perm(g, Q_origin + iQ) - Q_origin;
          if (gQ < 0 or gQ >= NQ) { ++nout; gQ = iQ; }
          m.anti_perm_Q(ix, iQ) = gQ;
          m.anti_theta_Q_conj(ix, iQ) = std::conj(ph_xQ(iQ) / ph_yQ(iQ));
        }
      }
      if (not in_little_group) continue;
      little.push_back(g);
      for (long iP = 0; iP < NP; ++iP) m.theta_P(ix, g, iP) = ph_xP(iP) / ph_yP(iP);
      for (long iQ = 0; iQ < NQ; ++iQ) m.theta_Q_conj(ix, g, iQ) = std::conj(ph_xQ(iQ) / ph_yQ(iQ));
    }
    utils::check(little.size() > 0 and little[0] == 0, "make_little_group_projector: operation 0 is not the identity");
    // Nothing to project at a point with H_x = {identity}: every pair is its own orbit and P_H M = M (a_0, if any, is applied in project_little_group)
    if (little.size() == 1) continue;
    // 2. orbits of the pairs of the block under H_x: the representative is the first unseen pair in scan order, element e = pi_h c
    //    for the first h that reaches it; S_c sums the pair phases of the h that fix c
    std::fill(seen.begin(), seen.end(), 0);
    auto& ptr = m.orbit_ptr[ix]; auto& pair = m.orbit_pair[ix]; auto& op = m.orbit_op[ix]; auto& scale = m.orbit_scale[ix];
    pair.reserve(NP * NQ); op.reserve(NP * NQ);
    for (long iP = 0; iP < NP; ++iP)
      for (long iQ = 0; iQ < NQ; ++iQ) {
        if (seen[iP * NQ + iQ]) continue;
        ptr.push_back(int(pair.size()));
        ComplexType stab_sum = 0.0;
        for (int h : little) {
          long gP = ps.op_perm(h, P_origin + iP) - P_origin, gQ = ps.op_perm(h, Q_origin + iQ) - Q_origin;
          if (gP < 0 or gP >= NP or gQ < 0 or gQ >= NQ) { ++nout; continue; }
          if (gP == iP and gQ == iQ) stab_sum += m.theta_P(ix, h, iP) * m.theta_Q_conj(ix, h, iQ);
          if (seen[gP * NQ + gQ]) continue;
          seen[gP * NQ + gQ] = 1;
          pair.push_back(int(gP * NQ + gQ));
          op.push_back(uint8_t(h));
        }
        scale.push_back(stab_sum / double(little.size()));
      }
    ptr.push_back(int(pair.size()));
  }
  utils::check(nout == 0, "pivot_permutation: {} pivot images leave the local (P, Q) block [{}, {}) x [{}, {}): the "
               "layout is not cut at closed pivot blocks.", nout, P_origin, P_origin + NP, Q_origin, Q_origin + NQ);
  return m;
}

/**
 * Projection of M(x)_{PQ} (local block of m, n_x matrices) onto the matrices that obey the pair law under the little group of
 * x, in place: M(x) <- P_H M(x) = 1/|H_x| sum_{h in H_x} T_h M(x) (see little_group_projector_t), evaluated on the orbits:
 *   1. acc = S_c / |H_x| sum_e w_e M(x)_e on every orbit of the pairs (w_e = theta_{h_e}(c_P) conj(theta_{h_e}(c_Q)))
 *   2. M(x)_e = conj(w_e) acc for every element e of the orbit
 *   3. at a point with an antiunitary element (projector built with `magnetic`): M(x) <- (M(x) + A_{a_0} M(x)) / 2 = P_M M(x)
 * With `selected` (the mask of m.selected of the unordered orbits) the pairs outside the selected block pairs are left as they are.
 * The result is invariant under every T_h and is M itself when M obeys the law. Called by scr_coulomb_t::eval_Pi_rpa_perm on
 * G(k_ibz), by gw_t::eval_Sigma_all_perm on G(k_ibz) and W(q_ibz) and by hf_t::thc_hf_Xqindep_perm on Dm(k_ibz) and Z(q_ibz), before the pair orbits: unpack_pair_orbits takes the pair (P, Q)
 * from the representative of its orbit at another point, which equals the pair computed at x only if the data obey this law; the
 * THC data of an IBZ point obey it only to the symmetry accuracy of the orbitals and of the fit, and the self-energy X^H Sigma_aux X
 * is a small residual of the cancellation among the elements of Sigma_aux, which amplifies the violation.
 */
inline void project_little_group(nda::ArrayOfRank<3> auto&& M, little_group_projector_t const& m,
                                 nda::array<bool, 2> const* selected = nullptr) {
  long nx = M.extent(0), NP = m.NP, NQ = m.NQ;
  utils::check(nx == m.n_x() and M.extent(1) == NP and M.extent(2) == NQ,
               "project_little_group: {} matrices of shape ({}, {}) for {} points of block ({}, {})", nx, M.extent(1), M.extent(2),
               m.n_x(), NP, NQ);
  utils::check(M.indexmap().is_contiguous(), "project_little_group: M must be contiguous");
  ComplexType* Md = M.data();
  std::vector<ComplexType> anti_scratch;   // copy of one matrix for step 3
  for (long ix = 0; ix < nx; ++ix) {
    ComplexType* Mx = Md + ix * NP * NQ;
    auto const& ptr = m.orbit_ptr[ix]; auto const& pair = m.orbit_pair[ix]; auto const& op = m.orbit_op[ix];
    for (long o = 0; o + 1 < long(ptr.size()); ++o) {
      long c = pair[ptr[o]], cP = c / NQ, cQ = c % NQ;
      if (selected and not (*selected)(cP, cQ)) continue;   // an orbit stays in its block pair: all its pairs are unselected
      // 1. acc = S_c / |H_x| sum_e w_e M_e
      ComplexType acc = 0.0;
      for (long j = ptr[o]; j < ptr[o + 1]; ++j) acc += m.theta_P(ix, op[j], cP) * m.theta_Q_conj(ix, op[j], cQ) * Mx[pair[j]];
      acc *= m.orbit_scale[ix][o];
      // 2. M_e = conj(w_e) acc
      for (long j = ptr[o]; j < ptr[o + 1]; ++j) Mx[pair[j]] = std::conj(m.theta_P(ix, op[j], cP) * m.theta_Q_conj(ix, op[j], cQ)) * acc;
    }
    // 3. M <- (M + A_{a_0} M) / 2, (A_{a_0} M)_{PQ} = theta_P conj(theta_Q) conj(M_{pi_a P, pi_a Q})
    if (m.has_anti[ix]) {
      anti_scratch.assign(Mx, Mx + NP * NQ);
      for (long iP = 0; iP < NP; ++iP)
        for (long iQ = 0; iQ < NQ; ++iQ) {
          if (selected and not (*selected)(iP, iQ)) continue;
          Mx[iP * NQ + iQ] = 0.5 * (anti_scratch[iP * NQ + iQ] + m.anti_theta_P(ix, iP) * m.anti_theta_Q_conj(ix, iQ)
                                    * std::conj(anti_scratch[m.anti_perm_P(ix, iP) * NQ + m.anti_perm_Q(ix, iQ)]));
        }
    }
  }
}

/**
 * Matrix on the representative columns of the local block at the rows of `rows`, from a matrix on the IBZ points, by
 * the forward law (F1/F2) at the representatives c = (P0, Q0) of m.reps (a time-reversal image conjugates):
 *   1. v = phase_P(i, P0) conj(phase_Q(i, Q0)) in(in_row, perm_P(i, P0), perm_Q(i, Q0))
 *   2. out(out_row, column) = v, or conj(v) for a row with conj
 * Called by scr_coulomb_t::eval_Pi_rpa_perm (G of the IBZ k -> G(k) of every k, FFT mesh rows) and
 * gw_t::eval_Sigma_all_perm (G of the IBZ k -> all k; W of the IBZ q -> all q) and hf_t::thc_hf_Xqindep_perm (Dm, Z), in place of a lift of every pair.
 */
inline void permute_pivot_pairs(nda::ArrayOfRank<3> auto const& in, nda::ArrayOfRank<2> auto&& out,
                                local_pivot_maps_t const& maps, pair_orbit_maps_t const& orbits,
                                std::vector<pivot_row_t> const& rows) {
  long nrep = orbits.reps.size();
  utils::check(out.extent(1) == nrep, "permute_pivot_pairs: {} columns for {} representatives", out.extent(1), nrep);
  utils::check(in.extent(1) == maps.perm_P.extent(1) and in.extent(2) == maps.perm_Q.extent(1),
               "permute_pivot_pairs: input block ({}, {}) differs from the local maps ({}, {})",
               in.extent(1), in.extent(2), maps.perm_P.extent(1), maps.perm_Q.extent(1));
  for (auto const& r : rows) {
    for (long c = 0; c < nrep; ++c) {
      auto [iP, iQ] = orbits.reps[c];
      ComplexType v = maps.phase_P(r.i, iP) * maps.phase_Q_conj(r.i, iQ)
                    * in(r.in_row, maps.perm_P(r.i, iP), maps.perm_Q(r.i, iQ));
      out(r.out_row, c) = r.conj ? std::conj(v) : v;
    }
  }
}

/**
 * Matrix of every pair of the local block at the points x from the matrix on the representative columns (E5):
 *   out(ix, P, Q) = theta_P(g, ix, P) theta_Q_conj(g, ix, Q) rep(src_slot(g, ix), column),  (g, column) of the pair.
 * rep holds the mesh rows (row = lexicographic mesh slot) of the representatives at all mesh points. Called by
 * scr_coulomb_t::eval_Pi_rpa_perm (Pi at the IBZ q), gw_t::eval_Sigma_all_perm (Sigma_aux at the IBZ k) and hf_t::thc_hf_Xqindep_perm (F_aux at the IBZ k).
 * With m.selected set (unordered orbits) only the pairs in selected block pairs are written.
 * With slot_row (real R space, fft_kR_t::real_to_half_read_rows) rep is the half spectrum of a real R-space array and the
 * row and conjugation of every slot are read from it.
 */
inline void unpack_pair_orbits(nda::ArrayOfRank<2> auto const& rep, nda::ArrayOfRank<3> auto&& out,
                               pair_orbit_maps_t const& m,
                               std::vector<std::pair<long, bool>> const* slot_row = nullptr) {
  long nx = out.extent(0), NP = out.extent(1), NQ = out.extent(2);
  utils::check(NP == m.pair_rep.extent(0) and NQ == m.pair_rep.extent(1) and nx == m.src_slot.extent(1),
               "unpack_pair_orbits: block shapes differ");
  bool folded = m.selected.size() > 0;   // true if the maps hold the selected block pairs of the unordered orbits only
  // source_value(slot, column): the entry of rep for the source slot, read from the row of the slot (default) or, for the real R-space path,
  // from its row and conjugation in the half spectrum
  auto fill = [&](auto&& source_value) {
    for (long ix = 0; ix < nx; ++ix)
      for (long iP = 0; iP < NP; ++iP)
        for (long iQ = 0; iQ < NQ; ++iQ) {
          if (folded and not m.selected(iP, iQ)) continue;   // conjugate transpose of a selected pair, not computed
          int g = m.pair_op(iP, iQ);
          out(ix, iP, iQ) = m.theta_P(g, ix, iP) * m.theta_Q_conj(g, ix, iQ) * source_value(m.src_slot(g, ix), m.pair_rep(iP, iQ));
        }
  };
  if (slot_row) {
    // Half spectrum of a real R-space array
    fill([&](long slot, long col) {
      auto [row, cj] = (*slot_row)[slot];
      return cj ? std::conj(rep(row, col)) : ComplexType(rep(row, col));
    });
  } else {
    // Every mesh row
    fill([&](long slot, long col) { return ComplexType(rep(slot, col)); });
  }
}

/**
 * Index M(r) of the FFT grid point that the rotation of S sends r to, for every grid point r (no fractional
 * translation), such that for any coefficients f_G on the grid and scatter_S f the coefficients moved to the rotated
 * G-vectors of transform_k2g(S):
 *
 *   FFT_{G->r}[scatter_S f](r) = FFT_{G->r}[scatter_0 f](M(r)).
 *
 * Called by the ISDF build (get_ZquG_Cquv_fft_shared_memory) to rotate the T(k_ibz,u,r) of an IBZ k-point into the
 * k-point generated by S without a second FFT. M is a view of nnr entries.
 */
inline void fft_grid_rotation_map(utils::symm_op const& S, nda::ArrayOfRank<1> auto const& mesh,
                                  nda::ArrayOfRank<1> auto&& M) {
  for (long r = 0; r < M.size(); ++r) M(r) = r;
  utils::symm_op Sinv{S.Rinv, S.R, S.ft};
  utils::transform_r(Sinv, nda::array<long, 1>::zeros({3}), mesh, M);
}

/**
 * Largest defect of the collocation-matrix relation X(k)_{P,a} = k_phase(k,P) X(k_ibz)_{k_perm(k,P),a} (see
 * pivot_symmetry_t) over the k-points `ks`, the pivots `pivots` and the bands a < na, and the largest |X(k)_{P,a}|
 * over the same set: {max defect, max |X|}. X(k, P, a) returns the collocation matrix of k-point k at pivot P, band a;
 * it must be defined at k_ibz(k) and at k_perm(k, P) for every listed pivot (a set of pivots closed under the
 * permutations of the k-points listed). Called by the ISDF build (get_ZquG_Cquv_fft_shared_memory, the pivots of one
 * block, with X the conjugate of the shared-memory collocation matrix) before the IBZ rows are rotated into the other
 * k-points, and by the unit tests.
 */
inline std::pair<double, double> pivot_symmetry_defect(pivot_symmetry_t const& ps,
                                                       nda::ArrayOfRank<1> auto const& ks,
                                                       nda::ArrayOfRank<1> auto const& k_ibz,
                                                       nda::ArrayOfRank<1> auto const& pivots, long na, auto&& X) {
  double dmax = 0.0, xmax = 0.0;
  for (long ik = 0; ik < ks.size(); ++ik) {
    long k = ks(ik);
    for (long ip = 0; ip < pivots.size(); ++ip) {
      long P = pivots(ip);
      for (long a = 0; a < na; ++a) {
        dmax = std::max(dmax, std::abs(X(k, P, a) - ps.k_phase(k, P) * X(k_ibz(k), ps.k_perm(k, P), a)));
        xmax = std::max(xmax, std::abs(X(k, P, a)));
      }
    }
  }
  return {dmax, xmax};
}

/**
 * The pivots, the FFT mesh and op_perm of the operations `ops` on the THC points of thc; the k and q tables and block_start stay
 * empty. Aborts if the pivots are not closed under ops. Called by response_stars, star_pair_columns (lr_driver) and
 * solvers::lr_w_pivot_symmetry.
 */
inline pivot_symmetry_t make_pivot_permutations(auto& thc, std::vector<utils::symm_op> const& ops) {
  pivot_symmetry_t ps;
  ps.pivots = nda::array<long, 1>(thc.ri());
  ps.mesh = nda::array<long, 1>(thc.rho_g().mesh());
  ps.op_perm = detail::pivot_permutations(ops, ps.pivots, ps.mesh, detail::sorted_pivot_list(ps.pivots));
  return ps;
}

/**
 * Permutation and phase maps of the pivots (see pivot_symmetry_t) of an IBZ MF, from the pivot grid indices and
 * the FFT mesh of the THC. Aborts with the number of pivot images missing from the set if it is not closed under the
 * space group. Called once per THC reader by thc_reader_t::pivot_symmetry(), by thc_reader_t::check_pivot_symmetry_at_build() (collocation-matrix check of build() and build_from_CD()) and by thc::intvec_impl (isdf_pivot_symmetry).
 * With node_comm the four (nk, Np) and (nq, Np) tables (about 120 MB per rank at 1728 k-points and 1479 pivots) are one copy per node,
 * filled by the ranks of the node by rows (collective over node_comm); without it every caller holds private tables.
 */
inline pivot_symmetry_t make_pivot_symmetry(mf::MF const& mf, nda::array<long, 1> const& pivots,
                                            nda::ArrayOfRank<1> auto const& mesh_in,
                                            mpi3::shared_communicator* node_comm = nullptr) {
  long nkpts = mf.nkpts(), nqpts = mf.nqpts();
  nda::array<long, 1> mesh(mesh_in);
  auto symm_list = mf.symm_list();
  const auto sorted_pivots = detail::sorted_pivot_list(pivots);

  pivot_symmetry_t ps;
  nda::array<int, 1> kop(mf.kp_symm()), kibz(mf.kp_to_ibz()), qop(mf.qp_symm()), qibz(mf.qp_to_ibz());
  nda::array<double, 2> kpts_c(mf.kpts_crystal());
  nda::array<double, 2> Qpts_c = qpts_to_crystal(mf, mf.Qpts());
  nda::array<bool, 1> kskip(mf.kp_trev()), qskip(mf.qp_trev());
  // 1. tables k_perm, k_phase, q_perm, q_phase: the rows of the node-shared copy are split over the ranks of the node
  long Np = pivots.size();
  // The table is private (adopted) without node_comm; with it, the node-shared window is returned for the node_sync calls below
  auto make_table = [&]<typename T>(nda::array_view<T, 2>& view, long n) {
    using sa_t = math::shm::shared_array<nda::array_view<T, 2>>;
    if (not node_comm) { ps.adopt(view, nda::array<T, 2>(n, Np)); return std::shared_ptr<sa_t>(); }
    auto sa = std::make_shared<sa_t>(node_comm, std::array<long, 2>{n, Np}, /*zero_init=*/false);
    view.rebind(sa->local());
    ps.table_owner.push_back(sa);
    return sa;
  };
  auto k_perm_sa = make_table(ps.k_perm, nkpts);
  auto k_phase_sa = make_table(ps.k_phase, nkpts);
  auto q_perm_sa = make_table(ps.q_perm, nqpts);
  auto q_phase_sa = make_table(ps.q_phase, nqpts);
  auto node_sync = [&] {
    if (not node_comm) return;
    k_perm_sa->node_sync();
    k_phase_sa->node_sync();
    q_perm_sa->node_sync();
    q_phase_sa->node_sync();
  };
  long row_first = node_comm ? node_comm->rank() : 0, row_step = node_comm ? node_comm->size() : 1;
  node_sync();
  // permutation of every operation (the pair orbits use all of them, not only the stored ones)
  ps.op_perm = detail::pivot_permutations(symm_list, pivots, mesh, sorted_pivots);
  detail::fill_pivot_maps(kpts_c, kibz, kop, kskip, symm_list, pivots, mesh, ps.op_perm, ps.k_perm, ps.k_phase, "k", row_first, row_step);
  detail::fill_pivot_maps(Qpts_c, qibz, qop, qskip, symm_list, pivots, mesh, ps.op_perm, ps.q_perm, ps.q_phase, "q", row_first, row_step);
  // 2. every row is written before any rank reads the tables
  node_sync();
  ps.block_start = detail::closed_block_starts(ps.op_perm);
  ps.pivots = pivots;
  ps.mesh = mesh;
  app_log(2, "  Pivot symmetry: {} pivots closed under {} operations ({} k-points, {} q-points), {} closed blocks",
          pivots.size(), symm_list.size(), nkpts, nqpts, ps.block_start.size());
  return ps;
}

/**
 * True if every image of the pivots under every space-group operation of the MF is a pivot. Called by thc_reader_t::build
 * to decide whether the collocation matrix is checked against the pivot permutation (make_pivot_symmetry aborts if the pivots are not closed).
 */
inline bool pivots_are_closed(mf::MF const& mf, nda::array<long, 1> const& pivots, nda::ArrayOfRank<1> auto const& mesh_in) {
  nda::array<long, 1> mesh(mesh_in);
  const auto sorted_pivots = detail::sorted_pivot_list(pivots);
  for (auto const& S : mf.symm_list()) {
    if (detail::pivot_images(S, pivots, mesh, sorted_pivots).second != 0) return false;
  }
  return true;
}

/// Relative defect of X(k) = phase X(k_ibz)[perm] above which the collocation matrix violates the pivot symmetry
inline constexpr double pivot_collocation_tol = 1e-10;

/**
 * Relative defect max |X(k)_P - X_image(k)_P| / max |X| of the collocation matrix over every k-point, the relation the permutation
 * kernels rely on: X_image = k_phase(k,P) X(kp_to_ibz(k))_{k_perm(k,P)} for a k that is not a time-reversal image, and
 * X_image = conj(X(kp_trev_pair(k))) for a time-reversal image. The k-points are striped over the ranks of comm (collective).
 * Called by thc_reader_t::build() once per THC file, before the file is written; the relation holds when the defect is at most
 * pivot_collocation_tol.
 * @param X_all - [INPUT] (nsp, nkpts, Np, nb) collocation matrix of all k-points
 */
inline double pivot_collocation_defect(mf::MF const& mf, pivot_symmetry_t const& ps,
                                       nda::ArrayOfRank<4> auto const& X_all, mpi3::communicator& comm) {
  double dmax = 0.0, xmax = 0.0;   // squared defect and squared magnitude, as std::norm
  for (long id = 0; id < X_all.extent(0); ++id)
    for (long k = comm.rank(); k < mf.nkpts(); k += comm.size()) {
      auto Xk = X_all(id, k, nda::ellipsis{});
      bool trev = mf.kp_trev(k);   // true if k is the time-reversal image of another k-point
      auto Xi = X_all(id, trev ? mf.kp_trev_pair(k) : mf.kp_to_ibz(k), nda::ellipsis{});
      for (long P = 0; P < Xk.extent(0); ++P)
        for (long a = 0; a < Xk.extent(1); ++a) {
          // 1. the image of X at the partner (time reversal) or at the IBZ point (permutation and phase)
          ComplexType image = trev ? std::conj(Xi(P, a)) : ps.k_phase(k, P) * Xi(ps.k_perm(k, P), a);
          dmax = std::max(dmax, std::norm(Xk(P, a) - image));
          xmax = std::max(xmax, std::norm(Xk(P, a)));
        }
    }
  comm.all_reduce_in_place_n(&dmax, 1, boost::mpi3::max<>{});
  comm.all_reduce_in_place_n(&xmax, 1, boost::mpi3::max<>{});
  return std::sqrt(dmax / xmax);
}

} // namespace methods

#endif // COQUI_PIVOT_SYMMETRY_HPP
