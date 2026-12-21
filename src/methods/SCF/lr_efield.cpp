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

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "itertools/itertools.hpp"
#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"
#include "IO/ptree/ptree_utilities.hpp"
#include "mean_field/MF.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "methods/ERI/mb_eri_context.h"
#include "methods/SCF/lr_driver.hpp"
#include "methods/ERI/lr_field_stars.hpp"
#include "methods/SCF/born_charge_form.hpp"
#include "methods/SCF/lr_hessian.hpp"
#include "methods/SCF/lr_run_inputs.hpp"
#include "methods/SCF/lr_field_W.hpp"
#include "methods/SCF/lr_dyson.hpp"
#include "methods/SCF/simple_dyson.h"
#include "methods/MBPT_drivers.h"
#include "hamiltonian/pseudo/pseudopot.h"
#include "orbitals/eph_vertex.h"
#include "nda/blas.hpp"
#include "utilities/check.hpp"
#include "numerics/imag_axes_ft/iaft_utils.hpp"

// The driver run_lr_efield_calc (declared in MBPT_drivers.h, bound to Python as run_lr_efield) and its band-basis
// building blocks. The LR inputs it shares with run_lr_calc are in lr_run_inputs.hpp.

namespace methods {

namespace {

/**
 * Band-basis building blocks of run_lr_efield_calc, the electronic dielectric tensor from Q = 0 LR solves
 * (note efield_lr.tex, eq:chi2work):
 *
 *   chi2_ab = <G^E_a, V^E_b> + 1/4 Tr[v_a G' v_b G'] + 1/4 Tr[Sigma'' G v_a G v_b G],
 *   V^E_a   = -(i/2) (v_a G B - B G v_a),   B = S - Sigma',   G' = -G B G,
 *
 * with every operator a (nb, nb) matrix per (iω, s, k) of a node-shared (nw_f, ns, nk, nb, nb) array.
 *
 * Why lr_hessian_t's pairing machinery is not reused here: terms 2 and 3 are products of four or five matrices at one
 * (iω, k), not pairings of two stored operands.
 */

using matrix_t = nda::matrix<ComplexType>;
/// Σ_ij A_ij B_ji = tr[A B], e.g. Σ_mn g(m,n) Δρ(n,m)
inline ComplexType trace_of_product(nda::matrix_const_view<ComplexType> A, nda::matrix_const_view<ComplexType> B) {
  ComplexType t = 0.0;
  const long n = A.extent(0);
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j) t += A(i, j) * B(j, i);
  return t;
}

/**
 * Lends the static W_c(iν=0) operand (HSEX preconditioner) of `owner` to `borrower` for the lifetime of the object and
 * returns it at the end. Used by run_lr_efield_calc: the A1 and Σ'' solves on the parent-group stars read their W operands
 * from `borrower`, whose W^R columns are a subset of the owner's, while W_c(iν=0)(q, P, Q) is independent of the stars
 * and is built once, in `owner`.
 */
struct dWc0_loan_t {
  lr_W_operands& owner;
  lr_W_operands& borrower;
  dWc0_loan_t(lr_W_operands& owner_, lr_W_operands& borrower_) : owner(owner_), borrower(borrower_) {
    borrower.dWc0_qPQ = std::move(owner.dWc0_qPQ);
    owner.dWc0_qPQ.reset();
  }
  dWc0_loan_t(dWc0_loan_t const&) = delete;
  dWc0_loan_t& operator=(dWc0_loan_t const&) = delete;
  ~dWc0_loan_t() {
    owner.dWc0_qPQ = std::move(borrower.dWc0_qPQ);
    borrower.dWc0_qPQ.reset();
  }
};

/// Terms 2 and 3 of chi2, (n_field, n_field) complex, unsymmetrized, with the 1/4 and 1/Ω applied.
struct efield_trace_terms {
  nda::array<ComplexType, 2> chi2_vGpvGp;  ///< 1/4 Tr[v_a G' v_b G'] / Ω
  nda::array<ComplexType, 2> chi2_Sigma2;  ///< 1/4 Tr[Σ'' G v_a G v_b G] / Ω
};

/**
 * The effective field sources V^E_α(iω), α = x, y, z:  V^E_α = -(i/2)(v_α G B - B G v_α).
 *
 * Called by run_lr_efield_calc once, after phases A1 and X, as the dynamic source ΔH(iω) of the three G^E_α
 * solves of phase A2. Built from G, B and v of the same grid, so V^E(-iω) = V^E(iω)† holds by construction, which
 * a dynamic source of run_lr needs.
 *
 * @param sG_wskij     - [INPUT] unperturbed G(iω)
 * @param sB_wskij     - [INPUT] B(iω) = S - Σ'
 * @param sv_wskij     - [INPUT] v_α(iω) of the solved field directions (the total one-body term of the v solves)
 * @param sVE_xwskij   - [OUTPUT] V^E (n_field, nw_f, ns, nk, nb, nb), overwritten
 *
 * Collective on the node communicator; every node fills its own copy.
 */
inline void load_G_w(matrix_t& G, auto const& G_loc, ibz_G_map_t const* ibz_map, long n, long is, long ik) {
  decltype(nda::range::all) all;
  if (ibz_map) {
    const long ik_ibz = ibz_map->kp_to_ibz(ik);
    if (ibz_map->kp_trev(ik)) G = nda::transpose(G_loc(n, is, ik_ibz, all, all));
    else G = G_loc(n, is, ik_ibz, all, all);
  } else {
    G = G_loc(n, is, ik, all, all);
  }
}

void build_efield_lr_source(utils::mpi_context_t<mpi3::communicator>& mpi,
                            sArray_t<Array_view_5D_t> const& sG_wskij, sArray_t<Array_view_5D_t> const& sB_wskij,
                            std::vector<sArray_t<Array_view_5D_t> const*> const& sv_wskij,
                            sArray_t<Array_view_6D_t>& sVE_xwskij,
                            lr_field_stars const* stars = nullptr,
                            ibz_G_map_t const* ibz_map = nullptr) {
  decltype(nda::range::all) all;
  const auto shp = sB_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk_resp = shp[2], nb = shp[3];
  const long n_field = sv_wskij.size();
  utils::check(sVE_xwskij.shape() == std::array<long, 6>{n_field, nw, ns, nk_resp, nb, nb},
               "build_efield_lr_source: V^E must have the shape (n_field, nw_f, ns, nk_resp, nb, nb) of B(iw).");
  const ComplexType minus_i_half(0.0, -0.5);
  sVE_xwskij.node_sync();
  matrix_t G(nb, nb), B(nb, nb), v(nb, nb), GB(nb, nb), BG(nb, nb), VE(nb, nb);
  for (long nsk = mpi.node_comm.rank(); nsk < nw * ns * nk_resp; nsk += mpi.node_comm.size()) {
    long n = nsk / (ns * nk_resp), is = (nsk / nk_resp) % ns, slot = nsk % nk_resp;
    long ik = stars ? stars->k.representatives[slot] : slot;
    load_G_w(G, sG_wskij.local(), ibz_map, n, is, ik);
    B = sB_wskij.local()(n, is, slot, all, all);
    // 1. GB = G·B, BG = B·G
    GB = G * B;
    BG = B * G;
    // 2. V^E_α = -(i/2)(v_α·GB - BG·v_α)
    for (long a = 0; a < n_field; ++a) {
      v = sv_wskij[a]->local()(n, is, slot, all, all);
      VE = minus_i_half * (v * GB - BG * v);
      sVE_xwskij.local()(a, n, is, slot, all, all) = VE;
    }
  }
  sVE_xwskij.node_sync();
}

/**
 * The source of the Σ'' solve, 2 B G B (iω).
 *
 * Called by run_lr_efield_calc in phase X. Σ'' = ∂²_μ Σ is the kernel response K[G''] to G'' = G (2 B G B + Σ'') G,
 * so the dynamic source of that solve is 2 B G B, while Σ'' itself is the ΔF + ΔΣ the kernel returns.
 *
 * @param sG_wskij      - [INPUT] unperturbed G(iω) (nw_f, ns, nk, nb, nb)
 * @param sB_wskij      - [INPUT] B(iω) = S - Σ', (nw_f, ns, nk_resp, nb, nb)
 * @param sDeltaH_wskij - [OUTPUT] 2 B G B (nw_f, ns, nk_resp, nb, nb), the dynamic source of the Σ'' solve, overwritten
 *
 * Collective on the node communicator.
 */
void build_sigma2_lr_source(utils::mpi_context_t<mpi3::communicator>& mpi,
                            sArray_t<Array_view_5D_t> const& sG_wskij, sArray_t<Array_view_5D_t> const& sB_wskij,
                            sArray_t<Array_view_5D_t>& sDeltaH_wskij,
                            lr_field_stars const* stars = nullptr,
                            ibz_G_map_t const* ibz_map = nullptr) {
  decltype(nda::range::all) all;
  const auto shp = sB_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk_resp = shp[2], nb = shp[3];
  utils::check(sDeltaH_wskij.shape() == sB_wskij.shape(),
               "build_sigma2_lr_source: the source 2BGB must have the shape (nw_f, ns, nk_resp, nb, nb) "
               "of B(iw).");
  sDeltaH_wskij.node_sync();
  matrix_t G(nb, nb), B(nb, nb), BG(nb, nb), BGB(nb, nb);
  for (long nsk = mpi.node_comm.rank(); nsk < nw * ns * nk_resp; nsk += mpi.node_comm.size()) {
    long n = nsk / (ns * nk_resp), is = (nsk / nk_resp) % ns, slot = nsk % nk_resp;
    long ik = stars ? stars->k.representatives[slot] : slot;
    load_G_w(G, sG_wskij.local(), ibz_map, n, is, ik);
    B = sB_wskij.local()(n, is, slot, all, all);
    // 1. 2 B G B
    BG = B * G;
    BGB = 2.0 * (BG * B);
    sDeltaH_wskij.local()(n, is, slot, all, all) = BGB;
  }
  sDeltaH_wskij.node_sync();
}

/**
 * Terms 2 and 3 of chi2: the two Matsubara traces that are products of four or five band matrices at one (iω, k).
 *
 *   term 2_ab = 1/(4Ω) (1/β) Σ_n  spin Σ_k w_k tr[v_a G' v_b G'](iω_n, k),   G' = -G B G
 *   term 3_ab = 1/(4Ω) (1/β) Σ_n  spin Σ_k w_k tr[Σ'' G v_a G v_b G](iω_n, k)
 *
 * Called by run_lr_efield_calc after phase X, while B, v and Σ'' are alive. The flattened (n, s, k) is striped over
 * the global communicator, the (nw_f, 9) traces are reduced and each column goes through
 * imag_axes_ft::matsubara_sum (fermion, w_weighted) (the same sum the hessian's Tr_ω closes with).
 *
 * @param FT           - [INPUT] IAFT of the run
 * @param sG_wskij    - [INPUT] unperturbed G(iω)
 * @param sB_wskij    - [INPUT] B(iω) = S - Σ'
 * @param sv_wskij    - [INPUT] v_α(iω) of the solved field directions
 * @param sSigma2_wskij - [INPUT] Σ''(iω)
 * @param k_weight    - [INPUT] w_k over the IBZ (= the full BZ here), summing to 1
 * @param spin_factor - [INPUT] 2 for ns = 1, npol = 1, else 1
 * @param volume      - [INPUT] cell volume Ω
 *
 * Collective on the global communicator; every rank returns the same terms.
 */
efield_trace_terms contract_efield_terms(utils::mpi_context_t<mpi3::communicator>& mpi,
                                         imag_axes_ft::IAFT const& FT,
                                         sArray_t<Array_view_5D_t> const& sG_wskij,
                                         sArray_t<Array_view_5D_t> const& sB_wskij,
                                         std::vector<sArray_t<Array_view_5D_t> const*> const& sv_wskij,
                                         sArray_t<Array_view_5D_t> const& sSigma2_wskij,
                                         nda::array<double, 1> const& k_weight_resp, double spin_factor,
                                         double volume,
                                         lr_field_stars const* stars = nullptr,
                                         ibz_G_map_t const* ibz_map = nullptr) {
  decltype(nda::range::all) all;
  const auto shp = sB_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk_resp = shp[2], nb = shp[3];
  // trace_vGpvGp_wab(n, a, b), trace_Sigma2_wab(n, a, b): the (iω_n) trace of each term, summed over this rank's (s,k)
  const long n_field = sv_wskij.size();
  nda::array<ComplexType, 3> trace_vGpvGp_wab(nw, n_field, n_field), trace_Sigma2_wab(nw, n_field, n_field);
  trace_vGpvGp_wab() = 0.0;
  trace_Sigma2_wab() = 0.0;
  matrix_t G(nb, nb), B(nb, nb), Sigma2(nb, nb), GB(nb, nb), Gp(nb, nb), GSigma2(nb, nb), GSigma2G(nb, nb);
  std::vector<matrix_t> v(n_field), vGp(n_field), GSigma2Gv(n_field), Gv(n_field);
  for (long a = 0; a < n_field; ++a) {
    v[a] = matrix_t(nb, nb);
    vGp[a] = matrix_t(nb, nb);
    GSigma2Gv[a] = matrix_t(nb, nb);
    Gv[a] = matrix_t(nb, nb);
  }
  auto [nsk0, nsk1] = itertools::chunk_range(0, nw * ns * nk_resp, long(mpi.comm.size()), long(mpi.comm.rank()));
  for (long nsk = nsk0; nsk < nsk1; ++nsk) {
    long n = nsk / (ns * nk_resp), is = (nsk / nk_resp) % ns, slot = nsk % nk_resp;
    long ik = stars ? stars->k.representatives[slot] : slot;
    const double w = spin_factor * k_weight_resp(slot);
    load_G_w(G, sG_wskij.local(), ibz_map, n, is, ik);
    B = sB_wskij.local()(n, is, slot, all, all);
    Sigma2 = sSigma2_wskij.local()(n, is, slot, all, all);
    // 1. G' = -G B G
    GB = G * B;
    Gp = -1.0 * (GB * G);
    // 2. term 2: vGp_α = v_α G',  trace_vGpvGp_wab += w tr[vGp_a vGp_b] = w tr[v_a G' v_b G']
    // 3. term 3: GSigma2Gv_α = (G Σ'' G) v_α, Gv_β = G v_β,
    //    trace_Sigma2_wab += w tr[GSigma2Gv_a Gv_b] = w tr[Σ'' G v_a G v_b G]
    GSigma2 = G * Sigma2;
    GSigma2G = GSigma2 * G;
    for (long a = 0; a < n_field; ++a) {
      v[a] = sv_wskij[a]->local()(n, is, slot, all, all);
      vGp[a] = v[a] * Gp;
      GSigma2Gv[a] = GSigma2G * v[a];
      Gv[a] = G * v[a];
    }
    for (long a = 0; a < n_field; ++a)
      for (long b = 0; b < n_field; ++b) {
        trace_vGpvGp_wab(n, a, b) += w * trace_of_product(vGp[a], vGp[b]);
        trace_Sigma2_wab(n, a, b) += w * trace_of_product(GSigma2Gv[a], Gv[b]);
      }
  }
  // 4. Σ_{s,k} over the global communicator
  mpi.comm.all_reduce_in_place_n(trace_vGpvGp_wab.data(), trace_vGpvGp_wab.size(), std::plus<>{});
  mpi.comm.all_reduce_in_place_n(trace_Sigma2_wab.data(), trace_Sigma2_wab.size(), std::plus<>{});
  // 5. term = (1/(4Ω)) (1/β) Σ_n trace(iω_n)
  efield_trace_terms terms{nda::array<ComplexType, 2>(n_field, n_field), nda::array<ComplexType, 2>(n_field, n_field)};
  nda::array<ComplexType, 2> trace_w(nw, 1);
  for (long a = 0; a < n_field; ++a)
    for (long b = 0; b < n_field; ++b) {
      trace_w(all, 0) = trace_vGpvGp_wab(all, a, b);
      terms.chi2_vGpvGp(a, b) = imag_axes_ft::matsubara_sum(FT, trace_w, imag_axes_ft::fermion, /*w_weighted=*/true) / (4.0 * volume);
      trace_w(all, 0) = trace_Sigma2_wab(all, a, b);
      terms.chi2_Sigma2(a, b) = imag_axes_ft::matsubara_sum(FT, trace_w, imag_axes_ft::fermion, /*w_weighted=*/true) / (4.0 * volume);
    }
  return terms;
}

/**
 * max_{s,k} |tr G(τ*)|: the trace of G(τ) at the node nearest the middle of the interval, an amplitude (not the thermal
 * occupation). For a gapped system tr G(β/2) ~ n e^{-β|ξ_edge|/2}, ξ_edge the band edge nearest μ, i.e. e^{-βΔ/4} at midgap
 * and the square root of the thermal occupation e^{-β|ξ_edge|}.
 *
 * Called by run_lr_efield_calc on the unperturbed G(τ) for the trace_G_half_beta diagnostic (written as `trace_G_half_beta`).
 * The IR grid cannot interpolate to β/2, so the node of smallest |x| in the reduced coordinate x = 2τ/β - 1 is used;
 * its τ is not exactly β/2.
 */
double max_trace_G_half_beta(imag_axes_ft::IAFT const& FT, sArray_t<Array_view_5D_t> const& sG_tskij) {
  decltype(nda::range::all) all;
  const auto shp = sG_tskij.shape();
  const long nt = shp[0], ns = shp[1], nk = shp[2], nb = shp[3];
  // 1. τ* = the node of smallest |x|, x = 2τ/β - 1 (τ = β/2)
  auto const& tau = FT.tau_mesh_f();
  long it = 0;
  for (long t = 1; t < nt; ++t)
    if (std::abs(tau(t)) < std::abs(tau(it))) it = t;
  // 2. max_{s,k} |tr G(τ*)|
  double max_tr = 0.0;
  for (long is = 0; is < ns; ++is)
    for (long ik = 0; ik < nk; ++ik) {
      ComplexType tr = 0.0;
      for (long i = 0; i < nb; ++i) tr += sG_tskij.local()(it, is, ik, i, i);
      max_tr = std::max(max_tr, std::abs(tr));
    }
  return max_tr;
}

// utils::striped_norm (element_partition.hpp) is not reused: it takes a pre-sliced pair (a, b) and returns √‖a‖², while
// this needs ‖A‖² of a whole node-shared window.
/**
 * Σ_ij |A_ij|² of a node-shared array, striped over the global communicator.
 *
 * Called by run_lr_efield_calc for ‖Σ_GS(τ)‖² (is the ground-state self-energy zero), ‖S‖² and ‖ΔDm‖². Every node holds
 * the full array, so each rank sums one contiguous chunk of the flattened array and the partial sums are reduced.
 *
 * Collective on the global communicator; every rank returns the same value.
 */
template<typename sArray_type>
double striped_norm2(utils::mpi_context_t<mpi3::communicator>& mpi, sArray_type const& sA) {
  // 1. This rank's contiguous chunk of the flattened array
  ComplexType const* data = sA.local().data();
  auto [i0, i1] = itertools::chunk_range(0, long(sA.local().size()), long(mpi.comm.size()), long(mpi.comm.rank()));
  double norm2 = 0.0;
  for (long i = i0; i < i1; ++i) norm2 += std::norm(data[i]);
  // 2. Sum over the ranks
  return mpi.comm.all_reduce_value(norm2);
}

/**
 * B_minus_S_rel = ‖B - S‖ / (√nw ‖S‖), the size of the vertex correction B = S - Σ' relative to S.
 *
 * Called by run_lr_efield_calc after phase A1, as a diagnostic of how far B(iω) is from the static S.
 *
 *   ‖B - S‖² = Σ_{n,s,k,ij} |B_n,s,k,ij - S_s,k,ij|²,    ‖S‖² = S_norm2,   result = √(‖B - S‖² / (nw ‖S‖²))
 *
 * @param sB_wskij - [INPUT] B(iω) (nw_f, ns, nk, nb, nb)
 * @param sS_skij  - [INPUT] S (ns, nk, nb, nb)
 * @param S_norm2  - [INPUT] ‖S‖² = striped_norm2(S)
 *
 * Collective on the global communicator; every rank returns the same value.
 */
double B_minus_S_relative_norm(utils::mpi_context_t<mpi3::communicator>& mpi, sArray_t<Array_view_5D_t> const& sB_wskij,
                               sArray_t<Array_view_4D_t> const& sS_skij, double S_norm2,
                               lr_field_stars const* stars = nullptr) {
  const auto shp = sB_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk_resp = shp[2], nb = shp[3];
  // 1. ‖B - S‖² over (n, s, k, ij), the flattened (n, s, k) striped over the global communicator
  double B_minus_S_norm2 = 0.0;
  auto [nsk0, nsk1] = itertools::chunk_range(0, nw * ns * nk_resp, long(mpi.comm.size()), long(mpi.comm.rank()));
  for (long nsk = nsk0; nsk < nsk1; ++nsk) {
    long n = nsk / (ns * nk_resp), is = (nsk / nk_resp) % ns, slot = nsk % nk_resp;
    long ik = stars ? stars->k.representatives[slot] : slot;
    double w2 = 1.0;
    if (stars) {
      const double w = stars->k.weight[ik];
      w2 = w * w;
    }
    double loc2 = 0.0;
    for (long i = 0; i < nb; ++i)
      for (long j = 0; j < nb; ++j)
        loc2 += std::norm(sB_wskij.local()(n, is, slot, i, j) - sS_skij.local()(is, ik, i, j));
    B_minus_S_norm2 += w2 * loc2;
  }
  B_minus_S_norm2 = mpi.comm.all_reduce_value(B_minus_S_norm2);
  // 2. √(‖B - S‖² / (nw ‖S‖²))
  return std::sqrt(B_minus_S_norm2 / (double(nw) * S_norm2));
}

nda::array<double, 2> norm_S_sk(sArray_t<Array_view_4D_t> const& sS_skij) {
  const auto shp = sS_skij.shape();
  const long ns = shp[0], nk = shp[1], nb = shp[2];
  nda::array<double, 2> S_norm_sk(ns, nk);
  for (long is = 0; is < ns; ++is)
    for (long ik = 0; ik < nk; ++ik) {
      double norm2 = 0.0;
      for (long i = 0; i < nb; ++i)
        for (long j = 0; j < nb; ++j) norm2 += std::norm(sS_skij.local()(is, ik, i, j));
      S_norm_sk(is, ik) = std::sqrt(norm2);
    }
  return S_norm_sk;
}

/**
 * Adds the field direction `a` to the electronic Born charges, Z^el_{κ,aβ} = -Σ_k w_k spin Tr[g^k_{κβ} δρ^{E,k}_a]
 * (note efield_lr.tex, eq:ZE: Z^el = -Ω <δ_{κβ}H0, G^E_a>, static δH0 so the pairing is a density-matrix trace).
 *
 * Called by run_lr_efield_calc on the global root after each phase A2 solve, with ΔDm = δρ^E_a of that solve, when
 * born_charges is set. It reads the bare vertex g (orbitals::bare_eph_vertex, spin 0: nspin = 1 is required) and ΔDm,
 * so the contraction is a root-only loop over (mode, k) with no communication.
 * g^k[m, n] = <φ_m|∂V/∂u|φ_n> and ΔDm^k[n, m] pair as Σ_mn g_mn ΔDm_nm.
 *
 *   1. For each mode m = 3κ + β and each k of g: t(m, k) = Σ_ij g(m,k,i,j) ΔDm(0,k,j,i)
 *   2. Σ_k w_k t over the full BZ: directly, or from the star representatives (sum_vertex_trace_over_stars)
 *   3. Z^el(κ, a, β) = -spin_factor Σ_k w_k t
 *
 * @param g_mkij         - [INPUT] bare vertex (3 n_atom, nk, nb, nb) of spin 0, a view of the root's copy of g; with
 *                         `stars` its k axis is stars->representatives
 * @param sDeltaDm_skij  - [INPUT] ΔDm (ns = 1, nk, nb, nb) of the G^E_a solve, on the full BZ
 * @param k_weight       - [INPUT] k-point weights w_k (nk)
 * @param stars          - [INPUT] k stars of a z field (a = 2), or null: g holds every k
 * @param z_sym          - [INPUT] R and atom maps of the operations of `stars`; not read without `stars`
 * @param spin_factor    - [INPUT] 2 for spin-unpolarized, non-spinor; 1 otherwise
 * @param a              - [INPUT] field direction of the solve
 * @param Z_el_kab       - [OUTPUT] (n_atom, 3, 3) complex, index (κ, a, β); direction a is set on the root
 */
void add_born_charge_direction(nda::array_const_view<ComplexType, 4> g_mkij,
                               sArray_t<Array_view_4D_t> const& sDeltaDm_skij, nda::array<double, 1> const& k_weight,
                               field_stars const* stars, field_symmetry_t const& z_sym, double spin_factor, long a,
                               nda::array<ComplexType, 3>& Z_el_kab) {
  const long n_modes = g_mkij.extent(0), nk_g = g_mkij.extent(1);
  auto dm = sDeltaDm_skij.local();
  decltype(nda::range::all) all;
  // 1. t = Σ_ij g_ij ΔDm_ji at each k of g
  nda::array<ComplexType, 2> t_mk(n_modes, nk_g);
  for (long m = 0; m < n_modes; ++m)
    for (long j = 0; j < nk_g; ++j)
      t_mk(m, j) = trace_of_product(g_mkij(m, j, all, all), dm(0, stars ? stars->representatives[j] : j, all, all));
  // 2. Σ_k w_k t
  nda::array<ComplexType, 1> t_sum = nda::zeros<ComplexType>(n_modes);
  if (stars)
    t_sum = sum_vertex_trace_over_stars(t_mk, *stars, z_sym, k_weight);
  else
    for (long m = 0; m < n_modes; ++m)
      for (long ik = 0; ik < nk_g; ++ik) t_sum(m) += k_weight(ik) * t_mk(m, ik);
  // 3. Z^el = -spin Σ_k w_k t
  for (long kappa = 0; kappa < Z_el_kab.extent(0); ++kappa)
    for (long b = 0; b < 3; ++b) Z_el_kab(kappa, a, b) = -spin_factor * t_sum(3 * kappa + b);
}

/**
 * trace_GE_relative = |ΔN| / (spin Σ_{s,k} w_k ‖S_sk‖ ‖ΔDm_sk‖), the charge response of one G^E_α solve.
 *
 * Called by run_lr_efield_calc after each phase A2 solve. ΔN = Tr[S ΔDm] (`dN`), and the denominator, its
 * Cauchy-Schwarz bound, is the scale that tells a charge response from round-off; 0 if ΔDm = 0.
 *
 *   1. ‖ΔDm_sk‖ at each (s, k)
 *   2. dm_scale = Σ_{s,k} w_k ‖ΔDm_sk‖ ‖S_sk‖
 *   3. result = |ΔN| / (spin_factor dm_scale)
 *
 * @param dN           - [INPUT] ΔN of the solve (driver.dyson().compute_lr_Nelec(ΔDm))
 * @param sDeltaDm_skij- [INPUT] ΔDm (ns, nk, nb, nb)
 * @param S_norm_sk    - [INPUT] norm_S_sk
 * @param k_weight     - [INPUT] k-point weights w_k (nk)
 * @param spin_factor  - [INPUT] 2 for spin-unpolarized, non-spinor; 1 otherwise
 */
double trace_GE_relative(ComplexType dN, sArray_t<Array_view_4D_t> const& sDeltaDm_skij,
                         nda::array<double, 2> const& S_norm_sk, nda::array<double, 1> const& k_weight,
                         double spin_factor) {
  const auto shp = sDeltaDm_skij.shape();
  const long ns = shp[0], nk = shp[1], nb = shp[2];
  // 1.-2. dm_scale = Σ_{s,k} w_k ‖ΔDm_sk‖ ‖S_sk‖ (the spin factor is applied in step 3)
  double dm_scale = 0.0;
  for (long is = 0; is < ns; ++is)
    for (long ik = 0; ik < nk; ++ik) {
      double norm2 = 0.0;
      for (long i = 0; i < nb; ++i)
        for (long j = 0; j < nb; ++j) norm2 += std::norm(sDeltaDm_skij.local()(is, ik, i, j));
      dm_scale += k_weight(ik) * std::sqrt(norm2) * S_norm_sk(is, ik);
    }
  // 3. |ΔN| / (spin scale); ΔDm = 0 has no charge response
  if (dm_scale == 0.0) return 0.0;
  return std::abs(dN) / (spin_factor * dm_scale);
}

/**
 * Point-group data of the mean field for field_from_z: the used operations and, if with_atoms, their atom maps.
 *
 * Called by run_lr_efield_calc before any solve, from the ParentSymmetry/ group of the unfolded mean-field file (unfold_mf
 * with store_parent_symmetry). Aborts unless the operations (fractional translation 0)
 *   1. map ẑ to each of ±x̂, ±ŷ, ±ẑ at least once, and
 *   2. act irreducibly on vectors, so that the only rank-2 tensor invariant under the group is proportional to the
 *      identity (the group average of a test matrix T equals tr(T)/3 times the identity): ε∞ is then isotropic, and
 *      its zz element is all the field solves have to give,
 * and, with_atoms, unless every used operation maps each atom to an atom (R r_κ = r_κ' + lattice vector).
 */
field_symmetry_t make_field_symmetry(mf::parent_symmetry_t const& ps, mf::MF const& mf, bool with_atoms) {
  const double tol = 1e-8;
  // 1. The ParentSymmetry/ group of the file, read on the root and broadcast; the operations without fractional translation
  long nsym = ps.R_cart.extent(0);
  std::vector<nda::array<double, 2>> ops;
  std::vector<long> op_index;  // of each entry of ops in the parent group
  for (long i = 0; i < nsym; ++i)
    if (std::abs(ps.ft(i, 0)) + std::abs(ps.ft(i, 1)) + std::abs(ps.ft(i, 2)) < tol) {
      ops.emplace_back(ps.R_cart(i, nda::ellipsis{}));
      op_index.push_back(i);
    }
  // 2. Irreducibility: (1/|G|) Σ_g R T R^T = tr(T)/3 on a test matrix T
  nda::array<double, 2> T = {{1.0, 0.3, -0.7}, {0.2, 2.0, 0.5}, {-0.4, 0.9, 3.0}};
  nda::array<double, 2> T_avg = nda::zeros<double>(3, 3);
  for (auto const& R : ops)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        for (int c = 0; c < 3; ++c)
          for (int d = 0; d < 3; ++d) T_avg(a, b) += R(a, c) * T(c, d) * R(b, d) / double(ops.size());
  const double trace_third = (T(0, 0) + T(1, 1) + T(2, 2)) / 3.0;
  double dev = 0.0;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) dev = std::max(dev, std::abs(T_avg(a, b) - (a == b ? trace_third : 0.0)));
  utils::check(dev < 1e-6,
               "run_lr_efield_calc: field_from_z needs a point group that acts irreducibly on vectors (cubic), so that ε∞ is "
               "isotropic; the group average of a test tensor deviates from the isotropic one by {:.2e}.", dev);
  // 3. The operations with R ẑ = ± e_axis
  field_symmetry_t sym;
  std::array<bool, 3> axis_found = {false, false, false};
  for (size_t i = 0; i < ops.size(); ++i) {
    auto const& R = ops[i];
    int axis = 0;
    for (int a = 1; a < 3; ++a)
      if (std::abs(R(a, 2)) > std::abs(R(axis, 2))) axis = a;
    if (std::abs(std::abs(R(axis, 2)) - 1.0) > tol) continue;
    sym.op.push_back(op_index[i]);
    sym.R.push_back(R);
    sym.axis.push_back(axis);
    axis_found[axis] = true;
  }
  utils::check(axis_found[0] && axis_found[1] && axis_found[2],
               "run_lr_efield_calc: field_from_z needs operations that map ẑ to ±x̂, ±ŷ and ±ẑ; the point group of the mean "
               "field has none for at least one axis.");
  // 4. Atom maps: the atom at R r_κ, found modulo the lattice
  if (with_atoms) {
    const long n_atom = mf.number_of_atoms();
    nda::array<double, 2> pos(mf.atomic_positions());
    nda::matrix<double> latt_inv(3, 3);
    latt_inv = mf.lattv();
    nda::inverse3_in_place(latt_inv);  // r = Σ_i f_i a_i  <=>  f = r A^{-1}, A(i, :) = a_i
    for (auto const& R : sym.R) {
      std::vector<long> map(n_atom, -1);
      for (long kappa = 0; kappa < n_atom; ++kappa) {
        std::array<double, 3> r_rot = {0.0, 0.0, 0.0};
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) r_rot[a] += R(a, b) * pos(kappa, b);
        for (long k2 = 0; k2 < n_atom && map[kappa] < 0; ++k2) {
          if (mf.atomic_id(k2) != mf.atomic_id(kappa)) continue;
          double miss = 0.0;
          for (int i = 0; i < 3; ++i) {
            double f = 0.0;
            for (int a = 0; a < 3; ++a) f += (r_rot[a] - pos(k2, a)) * latt_inv(a, i);
            miss = std::max(miss, std::abs(f - std::round(f)));
          }
          if (miss < 1e-5) map[kappa] = k2;
        }
        utils::check(map[kappa] >= 0, "run_lr_efield_calc: field_from_z: an operation of the point group does not map atom {} to an atom.", kappa);
      }
      sym.atom_map.push_back(map);
    }
  }
  return sym;
}

/**
 * Born charges of the three field directions from the one of ẑ, with the operations of make_field_symmetry:
 *   Z(g κ, e_axis, β') = sign Σ_β R(β', β) Z(κ, ẑ, β),  averaged over the operations with the same axis.
 *
 * Called by run_lr_efield_calc with field_from_z, on the root, after the ẑ solve; the row (κ, 2, :) of Z_el_kab is
 * the input and the whole of it is overwritten.
 */
void born_charges_from_z(field_symmetry_t const& sym, nda::array<ComplexType, 3>& Z_el_kab) {
  const long n_atom = Z_el_kab.extent(0);
  nda::array<ComplexType, 3> Z_z(Z_el_kab);
  Z_el_kab() = 0.0;
  std::array<long, 3> count = {0, 0, 0};
  for (size_t i = 0; i < sym.R.size(); ++i) {
    count[sym.axis[i]] += 1;
    const double sign = sym.R[i](sym.axis[i], 2) > 0.0 ? 1.0 : -1.0;
    for (long kappa = 0; kappa < n_atom; ++kappa)
      for (int b2 = 0; b2 < 3; ++b2)
        for (int b = 0; b < 3; ++b)
          Z_el_kab(sym.atom_map[i][kappa], sym.axis[i], b2) += sign * sym.R[i](b2, b) * Z_z(kappa, 2, b);
  }
  for (long kappa = 0; kappa < n_atom; ++kappa)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) Z_el_kab(kappa, a, b) /= double(count[a]);
}

/// Warning level of the run_lr_efield_calc diagnostics (trace_G_half_beta, |κ̄| 4π/|ε∞ - 1|, trace_GE_rel, herm_M): a
/// relative size at which the neglected or violated property would show in ε∞; chosen for the warnings, not derived.
/// trace_G_half_beta is an amplitude, the square root of the thermal occupation, so its 1e-6 is an occupation of ~1e-12.
constexpr double efield_diagnostic_tol = 1e-6;

/// The results of run_lr_efield_calc, filled phase by phase; the field names are the names of the h5 datasets.
struct efield_results {
  std::string method, precond_method;  ///< attributes of linear_response_efield/
  double tol = 0.0;
  nda::array<double, 2> eps_inf = nda::zeros<double>(n_dirs, n_dirs);
  nda::array<ComplexType, 2> chi2 = nda::zeros<ComplexType>(n_dirs, n_dirs), chi2_GE_sym = nda::zeros<ComplexType>(n_dirs, n_dirs),
                             chi2_GE_plain = nda::zeros<ComplexType>(n_dirs, n_dirs);
  efield_trace_terms trace_terms;  ///< chi2_vGpvGp, chi2_Sigma2
  lr_hessian_result_t hess;        ///< herm_plain, herm_sym, herm_M
  double eps_inf_imag_max = 0.0, trace_G_half_beta = 0.0, kappa_bar = 0.0, DeltaDm_Gp_rel = 0.0, B_minus_S_rel = 0.0,
         dkappa_dmu = 0.0;
  nda::array<double, 1> trace_GE_rel = nda::zeros<double>(n_dirs);
  nda::array<long, 1> niter = nda::zeros<long>(8);  ///< [A1, v_x, v_y, v_z, Σ'', G^E_x, G^E_y, G^E_z]; 0 for a direction not solved (field_from_z)
  bool field_from_z = false;  ///< only the z field was solved; the other directions follow by the point group
  // Born charges, written only if born_charges is set
  born_charge_form Z_E;    ///< Z_el, Z_star, Z_sum_rule: Z^el = -Re H_plain[(κβ), a], field solves contracted with g
  double Z_el_imag_max = 0.0;  ///< max |Im Z^el| of the complex trace of Z_E
};

/**
 * Writes the results of run_lr_efield_calc to the `linear_response_efield/` group of `out_file` (replaced if present).
 *
 * Called by run_lr_efield_calc once, at its end, on the global root only. The arrays and scalars are the ones
 * named in the Python `run_lr_efield` docstring, written under the same names, plus the attributes method,
 * precond_method and tol.
 */
void write_efield_results(std::string const& out_file, efield_results const& res) {
  // 1. Open the output file, replacing a previous linear_response_efield/
  h5::file file(out_file, std::filesystem::exists(out_file) ? 'a' : 'w');
  h5::group root_grp(file);
  if (root_grp.has_subgroup("linear_response_efield"))
    H5Ldelete(h5::hid_t(root_grp), "linear_response_efield", H5P_DEFAULT);
  auto grp = root_grp.create_group("linear_response_efield");
  // 2. The tensors, the diagnostics and the iteration counts
  nda::h5_write(grp, "eps_inf", res.eps_inf, false);
  nda::h5_write(grp, "chi2", res.chi2, false);
  nda::h5_write(grp, "chi2_GE_sym", res.chi2_GE_sym, false);
  nda::h5_write(grp, "chi2_GE_plain", res.chi2_GE_plain, false);
  nda::h5_write(grp, "chi2_vGpvGp", res.trace_terms.chi2_vGpvGp, false);
  nda::h5_write(grp, "chi2_Sigma2", res.trace_terms.chi2_Sigma2, false);
  h5::h5_write(grp, "herm_plain", res.hess.herm_plain);
  h5::h5_write(grp, "herm_sym", res.hess.herm_sym);
  h5::h5_write(grp, "herm_M", res.hess.herm_M);
  h5::h5_write(grp, "eps_inf_imag_max", res.eps_inf_imag_max);
  h5::h5_write(grp, "trace_G_half_beta", res.trace_G_half_beta);
  h5::h5_write(grp, "kappa_bar", res.kappa_bar);
  h5::h5_write(grp, "DeltaDm_Gp_rel", res.DeltaDm_Gp_rel);
  h5::h5_write(grp, "B_minus_S_rel", res.B_minus_S_rel);
  h5::h5_write(grp, "dkappa_dmu", res.dkappa_dmu);
  nda::h5_write(grp, "trace_GE_rel", res.trace_GE_rel, false);
  nda::h5_write(grp, "niter", res.niter, false);
  // The Born charge form Z_E
  if (res.Z_E.el.size() > 0) {
    write_born_charge_form(grp, "", res.Z_E);
    h5::h5_write(grp, "Z_el_imag_max", res.Z_el_imag_max);
  }
  // 3. The run's settings
  h5::h5_write_attribute(grp, "method", res.method);
  h5::h5_write_attribute(grp, "precond_method", res.precond_method);
  h5::h5_write_attribute(grp, "tol", res.tol);
  h5::h5_write_attribute(grp, "field_from_z", long(res.field_from_z));
  app_log(2, "  - linear_response_efield/ written to {}", out_file);
}

} // namespace

/**
 * Electronic dielectric tensor ε∞ from eight Q = 0 LR solves on one ground state (note efield_lr.tex, eq:chi2work):
 *
 *   ε∞_ab = δ_ab - 4π Re χ̄⁽²⁾_ab,
 *   χ̄⁽²⁾_ab = <G^E_a, V^E_b> + 1/4 Tr[v_a G' v_b G'] + 1/4 Tr[Σ'' G v_a G v_b G]   (symmetrized in ab),
 *   V^E_a = -(i/2)(v_a G B - B G v_a),  B = S - Σ' = S + ΔF + ΔΣ(iω),  G' = -G B G.
 *
 * The three phases (kernel K_a of `method`; K^X = K_a without the Hartree and ΔW rungs, i.e. at fixed W;
 * fix_density = false throughout):
 *   A1  K_a, ΔH0 = S                   -> G', B
 *   X   K^X, v modes (ΔH0 = v0_a) and the Σ'' mode (source 2 B G B)   -> v_a, Σ'', terms 2 and 3
 *   A2  K_a, source V^E_a, hessian     -> G^E_a, term 1 = H_sym[b, a]/Ω
 * For method "GW", K_a is the full kernel K = K^H + K^X + K^W, so the A1 and A2 solves contain K^W; GW0 has K^W = 0.
 * A phase whose kernel has a Σ (GW0, GW) is preconditioned by HSEX (the static kernel {X = V + W_c(iν=0), and H only
 * if the phase kernel has it}: run_lr's precond_method = "HSEX" always carries H; default precond_tol and
 * precond_max_iter) unless iter_alg is DIIS, which cannot take a preconditioner; the preconditioner changes the rate,
 * not the answer.
 * Each phase builds its own lr_driver and destroys it at its end. The W operands (lr_W_operands) are loaded and built once
 * with load_lr_W and build_lr_W_operands, with the user's flags as run_lr does, and the three phases only read them:
 * W_c(t,R) for GW0 and GW, W_full(iω) for GW (kept through phase X, which does not read it), W_c(iν=0) for the
 * HSEX preconditioner. W memory during the phases, in every case (read from file, recompute_W, reuse_W): 1 W for GW0,
 * 2 W for GW; with reuse_W the operands are also kept for the next call, as the same arrays.
 * G(τ) is released after the W load; it is read only by a W recompute.
 *
 * Called by Python `run_lr_efield` (`extra` unset) and by methods::run_phonon_calc, for Python `run_phonon` with
 * efield = True (`extra` set). Writes <output>.mbpt.h5:linear_response_efield/ (replaced if present).
 *
 * Keys read from `pt`:
 *   prefix, output (default prefix), input_type ("scf"), input_iter (-1), h0_source ("compute")
 *   method          "none", "Hartree", "HF", "GW0" or "GW" (required)
 *   max_iter, tol   LR SCF iterations and tolerance of every solve (50, 1e-8)
 *   iter_alg.*      as run_lr
 *   reuse_W, recompute_W, screened_interaction_file   as run_lr (load_lr_W, shared with run_lr_calc): W is read
 *                   from the file or recomputed from G(τ) and kept in the W cache only if reuse_W is set; a W kept by
 *                   an earlier run_lr or run_lr_efield call is reused with reuse_W if it holds the operands this call
 *                   needs, else rebuilt and replaced; without reuse_W it is left as it is.
 *   born_charges    false; if true, also the Born effective charges Z* = Z_κ δ_αβ + Z^el_κ,αβ (note efield_lr.tex,
 *                   eq:Zstar, form eq:ZE) from the same A2 solves: Z^el_κ,αβ = -Σ_k w_k spin Tr[g_κβ δρ^E_α], the
 *                   bare ionic vertex g contracted with ΔDm after each G^E_α solve. Writes Z_el, Z_star
 *                   (n_atom, 3, 3), Z_sum_rule (3, 3) = Σ_κ Z*, Z_el_imag_max. Needs nspin = 1 and the
 *                   vloc_radial/z_valence data of the mean-field h5 (those of Python compute_bare_eph_vertex).
 *   field_from_z    false; if true, only the field along z is solved (four solves instead of eight: A1, v_z, Σ'', G^E_z)
 *                   and the x and y directions follow from the point group of the mean field: ε∞ and every
 *                   field tensor is the isotropic t_zz δ_ab, and the Born charge of the field e_axis is that of ẑ rotated
 *                   by the operations with R ẑ = ±e_axis (averaged over them, atoms mapped). Valid for a point group that acts
 *                   irreducibly on vectors (cubic) and for a head that is invariant under it (div_treatment with the
 *                   "_closed" suffix, or "gygi_average" or "ignore_g0", else the ẑ solve differs from the x and y ones by the head
 *                   asymmetry; checked for method GW, the only one that reads the response head). The error against the eight-solve run is the asymmetry of
 *                   the LR operator under the point group (THC fit). Needs the mean-field file written by unfold_mf with
 *                   store_parent_symmetry; not with the extra modes of run_phonon. The ε∞ off-diagonal elements are
 *                   exactly zero, the diagnostics herm_* are those of the 1 x 1 block, niter and trace_GE_rel are zero
 *                   for the directions not solved; the attribute field_from_z is written.
 *   response_div_treatment  unset; the div_treatment of the head of the response Δε⁻¹ (ΔW rung and the ΔΣ term that multiplies G),
 *                   overriding that of the checkpoint. The equilibrium head (W_c in ΔG·W_c, HSEX) always uses the checkpoint's.
 * The kernel, hessian, fix_density and preconditioner keys of run_lr are driven here and rejected if given.
 *
 * Extra static modes (`extra` set). Phase A2 also solves the n_extra modes of the stack extra->DeltaH0_mskij, in the same
 * hessian batch as the three field modes and after them (modes 0..2 are the fields, 3 + m the extra modes): static
 * source ΔH0 = slice m, no ΔH(iω), the field kernel at fixed μ (no fix_density), as the field solves.
 *   - After each extra-mode solve the driver calls extra->on_solve (m, iteration count, ΔG(τ), ΔDm, ΔF, ΔΣ(τ) and the
 *     solve's lr_efield_solve_labels); the driver itself writes nothing of the extra modes.
 *   - The hessian columns of the extra modes are stationary only if extra->stationary_hessian; the three field columns
 *     always are. The returned hessian covers all 3 + n_extra modes; extra mode m is mode 3 + m.
 *   - Cost: n_extra more full-kernel solves, and the hessian's ΔΣ/ΔG ω stores grow from 3 to 3 + n_extra modes.
 *   - The field outputs (eps_inf and the other linear_response_efield/ datasets of the field-only run) do not depend on
 *     the extra modes: herm_plain, herm_sym, herm_M are those of the 3 x 3 field block.
 *   - Phase A2 runs at fixed μ (no fix_density), as the field solves do.
 * The returned lr_efield_output also carries Z_ion and the field form Z^el when born_charges is set.
 *
 * Requires a full-BZ, npol = 1 mean field with the velocity matrix v0 (pw2coqui add_velocity), and a ground state
 * whose self-energy is that of `method` (Σ = 0 for none/Hartree/HF, the GW Σ for GW0 and GW).
 *
 * @return the hessian of all modes, the extra-mode iteration counts, Z_ion and Z^el of the field solves
 */
template<typename eri_t>
lr_efield_output run_lr_efield_calc(eri_t &eri, ptree const& pt, std::optional<lr_extra_static_modes> const& extra,
                                    std::optional<nda::array_const_view<ComplexType, 4>> const& bare_vertex_mkij,
                                    thc_reader_t* parent_thc) {
  auto& orig_thc = eri.corr_eri->get();
  auto orig_mf = orig_thc.MF();
  auto& mpi = orig_thc.mpi();
  using sArray_5D_t = math::shm::shared_array<Array_view_5D_t>;
  using sArray_6D_t = math::shm::shared_array<Array_view_6D_t>;

  // Wall time of each stage, logged at its end (root rank): the stage laps partition the run between here and the write
  double lap_start = MPI_Wtime();
  auto lap = [&](char const* stage) {
    const double now = MPI_Wtime();
    app_log(2, "run_lr_efield_calc timer: {:<52s} {:9.3f} s", stage, now - lap_start);
    lap_start = now;
  };

  // 1. Parse the input and check it before anything is built
  std::string err = std::string("run_lr_efield_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");
  auto output = io::get_value_with_default<std::string>(pt, "output", prefix);
  auto input_grp = io::get_value_with_default<std::string>(pt, "input_type", "scf");
  auto input_iter = io::get_value_with_default<long>(pt, "input_iter", -1);
  auto h0_source = io::get_value_with_default<std::string>(pt, "h0_source", "compute");
  auto method = io::get_value<std::string>(pt, "method", err + "method");
  auto max_iter = io::get_value_with_default<int>(pt, "max_iter", 50);
  auto tol = io::get_value_with_default<double>(pt, "tol", 1e-8);
  auto reuse_W = io::get_value_with_default<bool>(pt, "reuse_W", false);
  auto recompute_W = io::get_value_with_default<bool>(pt, "recompute_W", false);
  auto screened_interaction_file = io::get_value_with_default<std::string>(pt, "screened_interaction_file", "");
  auto response_div_treatment = io::get_value_with_default<std::string>(pt, "response_div_treatment", "");
  auto born_charges = io::get_value_with_default<bool>(pt, "born_charges", false);
  auto field_from_z = io::get_value_with_default<bool>(pt, "field_from_z", false);
  auto field_ibz = io::get_value_with_default<bool>(pt, "field_ibz", false);
  auto field_tr = io::get_value_with_default<bool>(pt, "field_time_reversal", false);
  auto shared_w = io::get_value_with_default<bool>(pt, "field_shared_w", false);
  auto field_diagnostics = io::get_value_with_default<bool>(pt, "field_symmetry_diagnostics", false);
  utils::check(!field_diagnostics || field_ibz, "field_symmetry_diagnostics requires field_ibz");
  auto w_blocks = io::get_value_with_default<bool>(pt, "w_irrep_blocks", false);
  utils::check(!shared_w || (field_tr && w_blocks && method == "GW"),
               "field_shared_w requires GW, field_time_reversal and w_irrep_blocks");
  auto forward_gib = io::get_value_with_default<long>(pt, "field_forward_cache_gib", 0);
  utils::check(forward_gib >= 0 && forward_gib <= 64, "field_forward_cache_gib must be in [0,64]");
  utils::check(!forward_gib || (field_tr && method == "GW"), "forward ΔG caching requires GW and field_time_reversal");
  utils::check(!field_tr || field_ibz, "field_time_reversal requires field_ibz");
  utils::check(!field_ibz || field_from_z, "field_ibz requires field_from_z");
  const bool with_extra = extra.has_value();  // true only if called by run_phonon_calc (efield = True)
  utils::check(tol >= 0.0, "run_lr_efield_calc: tol must be >= 0, got {}.", tol);
  utils::check(max_iter >= 1, "run_lr_efield_calc: max_iter must be >= 1, got {}.", max_iter);
  utils::check(method == "none" || method == "Hartree" || method == "HF" || method == "GW0" || method == "GW",
               "run_lr_efield_calc: method must be 'none', 'Hartree', 'HF', 'GW0' or 'GW', got '{}'.", method);
  for (auto key : {"fix_density", "lr_hessian", "split_sigma_terms", "precond_method", "precond_tol",
                   "precond_max_iter", "include_xc", "include_hartree", "include_exchange", "gw_mode",
                   "exclude_hartree_head", "div_treatment"})
    utils::check(!io::check_child_exists(pt, key),
                 "run_lr_efield_calc: '{}' is set by the driver (method fixes the kernel, fix_density is off, "
                 "the hessian is always evaluated); remove it.", key);
  utils::check(io::get_value_with_default<std::string>(pt, "unperturbed", "checkpoint") == "checkpoint",
               "run_lr_efield_calc: unperturbed must be 'checkpoint'.");

  // Unfold-free Γ parent path when h_int is already symmetry-reduced (nkpts_ibz < nkpts).
  const bool parent_unfold = (orig_mf->nkpts_ibz() < orig_mf->nkpts());
  std::shared_ptr<mf::MF> full_mf_owner;
  std::optional<thc_reader_t> full_thc_owner;
  lap("1.1 input parse");
  if (parent_unfold) {
    utils::check(parent_thc == nullptr,
                 "run_lr_efield_calc: parent_h_int is redundant when h_int is already symmetry-reduced.");
    utils::check(field_from_z && field_ibz && w_blocks && recompute_W && !reuse_W && !with_extra &&
                 orig_mf->nspin() == 1 && orig_mf->npol() == 1 && !orig_mf->is_augmented() && orig_thc.dZ_incore(),
                 "run_lr_efield_calc: symmetry-reduced parent path requires field_from_z, field_ibz, "
                 "w_irrep_blocks, recompute_W=True, reuse_W=False, nspin=1, npol=1, non-augmented MF, "
                 "incore THC, and no extra phonon modes (nkpts_ibz={} < nkpts={}).",
                 orig_mf->nkpts_ibz(), orig_mf->nkpts());
    solvers::scr_coulomb_t::check_closed_blocks_fit_grid(mpi->comm.size(), orig_thc.pivot_symmetry().block_start.size());   // before any work: the parent W tiles are cut at closed blocks
    for (auto const& op : orig_mf->symm_list())
      utils::check(std::abs(op.ft(0)) + std::abs(op.ft(1)) + std::abs(op.ft(2)) < 1e-12,
                   "run_lr_efield_calc: symmetry-reduced parent path requires symmorphic operations (ft = 0).");
    if (born_charges && !bare_vertex_mkij.has_value())
      mf::check_full_bz_projectors(*orig_mf);
    full_mf_owner = std::make_shared<mf::MF>(mf::bdft::bdft_readonly(orig_mf));
    full_thc_owner.emplace(thc_reader_t::make_parent_unfold_view(full_mf_owner, orig_thc));
    app_log(2, "field_ibz: unfold-free Γ parent view active ({} IBZ -> {} full k/q, zero unfolded HDF5 files)",
            orig_mf->nkpts_ibz(), orig_mf->nkpts());
  }
  auto mf = parent_unfold ? full_mf_owner : orig_mf;
  thc_reader_t& thc = parent_unfold ? *full_thc_owner : orig_thc;
  utils::check(mf->nkpts() == mf->nkpts_ibz(),
               "run_lr_efield_calc: the mean field is symmetry-reduced (nkpts_ibz = {} < nkpts = {}). Unfold it to "
               "the full BZ first (mean_field.unfold_mf and post_proc.unfold_checkpoint).", mf->nkpts_ibz(), mf->nkpts());
  utils::check(mf->npol() == 1, "run_lr_efield_calc: npol = {} is not supported, only npol = 1.", mf->npol());
  utils::check(mf->has_v0(),
               "run_lr_efield_calc: the mean field has no velocity matrix Orbitals/v0_skxij. Regenerate it with "
               "pw2coqui add_velocity = .true.; for an augmented basis, run pw2coqui with coqui_orbitals_file = its "
               "IBZ h5 and copy Orbitals/v0_skxij into that file before unfolding.");
  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file), "run_lr_efield_calc: Input checkpoint {} does not exist!", input_file);
  // "metal" anywhere in the name selects the metallic branch of the head fit (extrapolate_eps_inv_q0), e.g. gygi_closed_metal_order_4
  const auto hf_div_saved = read_hf_div_treatment(*mpi, input_file, input_grp);
  utils::check(hf_div_saved.find("metal") == std::string::npos,
               "run_lr_efield_calc: the hf_div_treatment '{}' selects the metallic branch, which is not supported, ε∞ needs the "
               "gapped treatment.", hf_div_saved);

  utils::check(!born_charges || mf->nspin() == 1,
               "run_lr_efield_calc: born_charges needs nspin = 1 (bare e-ph vertex), got {}.", mf->nspin());
  // Ionic charges Z_κ of the Born charges; the read also checks, before any solve, the pseudopotential
  // requirements of the bare vertex (NCPP, vloc_radial/z_valence, diagonal D)
  nda::array<double, 1> Z_ion;
  if (born_charges) Z_ion = hamilt::valence_charges_of_atoms(mpi->comm, mf->filename());
  utils::check(born_charges || !bare_vertex_mkij.has_value(),
               "run_lr_efield_calc: bare_vertex_mkij is the vertex of Z_E and needs born_charges.");
  utils::check(!bare_vertex_mkij.has_value() || !mpi->comm.root() ||
                   (bare_vertex_mkij->shape() == std::array<long, 4>{3 * Z_ion.size(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd()}),
               "run_lr_efield_calc: bare_vertex_mkij must have the shape (3 n_atom, nk, nb, nb) = ({}, {}, {}, {}).",
               3 * Z_ion.size(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd());
  if (with_extra) {
    auto const shape_extra = extra->DeltaH0_mskij->shape();
    utils::check(shape_extra[1] == mf->nspin() && shape_extra[2] == mf->nkpts_ibz() && shape_extra[3] == mf->nbnd() &&
                     shape_extra[4] == mf->nbnd() && static_cast<bool>(extra->on_solve),
                 "run_lr_efield_calc: the extra modes need a stack (n_extra, {}, {}, {}, {}) and a callback.",
                 mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd());
  }

  utils::check(!field_from_z || !with_extra,
               "run_lr_efield_calc: field_from_z is not supported with the extra modes of run_phonon (efield = True).");
  // Field directions that are solved: x, y, z, or z only (field_from_z: the others follow from the point group)
  const std::vector<long> field_dirs = field_from_z ? std::vector<long>{2} : std::vector<long>{0, 1, 2};
  const long n_field = field_dirs.size();
  // Point-group operations of field_from_z, checked before any solve
  std::optional<field_symmetry_t> field_sym;
  mf::parent_symmetry_t parent_group;
  if (field_from_z) {
    parent_group = parent_unfold ? mf::parent_symmetry_from_mf(*orig_mf)
                                 : mf::broadcast_parent_symmetry(mpi->comm, *mf);
    field_sym = make_field_symmetry(parent_group, *mf, born_charges);
    // The parent stars of the unfold-free path use time reversal and are seeded with the IBZ k and q points
    if (parent_unfold) {
      utils::check(field_tr,
                   "run_lr_efield_calc: the symmetry-reduced parent path uses time reversal in its parent stars and needs "
                   "field_time_reversal = true.");
      auto parent_ops = mf::parent_symmetry_ops(parent_group, *mf);
      auto seeds = [](long n) { std::vector<long> v(n); std::iota(v.begin(), v.end(), 0L); return v; };  // IBZ points 0 .. n-1
      auto kk = two_seeds_in_one_star(nda::array<double, 2>(mf->kpts_crystal()), parent_ops, seeds(orig_mf->nkpts_ibz()), /*time_reversal=*/true);
      utils::check(!kk.has_value(),
                   "run_lr_efield_calc: the symmetry-reduced parent path needs a mean field reduced with time reversal: its "
                   "IBZ k points {} and {} lie in one star of the parent group and time reversal.", kk ? (*kk)[0] : 0, kk ? (*kk)[1] : 0);
      auto qq = two_seeds_in_one_star(qpts_to_crystal(*mf, mf->Qpts()), parent_ops, seeds(orig_mf->nqpts_ibz()), /*time_reversal=*/true);
      utils::check(!qq.has_value(),
                   "run_lr_efield_calc: the symmetry-reduced parent path needs q points reduced with the parent group and time "
                   "reversal (no no_q_sym): its IBZ q points {} and {} lie in one star.", qq ? (*qq)[0] : 0, qq ? (*qq)[1] : 0);
    }
    // Born charges use the atom map of every operation (born_charges_from_z, and the star sum when field_ibz)
    if (born_charges) {
      auto moved = first_atom_moved_by_op(*field_sym);
      if (moved.has_value())
        utils::check(false,
                     "run_lr_efield_calc: the Born charges with field_from_z are untested for operations that map an atom to a "
                     "different atom, but operation {} of the parent group maps atom {} to atom {}. Run with born_charges = "
                     "false (ε∞ only), or with field_from_z = false (and field_ibz = false), which does not use the atom map.", (*moved)[0], (*moved)[1], (*moved)[2]);
    }
  }
  const lr_kernel_spec kernel_a = kernel_spec_from_method(method);
  lr_kernel_spec kernel_x = kernel_a;  // K^X: the Q → 0 limit of χ̄ takes no Hartree rung and no ΔW rung (fixed W)
  kernel_x.hartree = false;
  kernel_x.sigma_G_dW = false;
  const bool has_sigma = kernel_a.has_sigma();

  utils::TimerManager init_timer;
  for (auto& timer : {"LR_INIT_DYSON", "LR_INIT_READ_SCF", "LR_INIT_UPDATE_G", "LR_INIT_LOAD_W"}) init_timer.add(timer);
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));
  const long nw = ft.nw_f(), nt = ft.nt_f(), ns = mf->nspin(), nk = mf->nkpts_ibz(), nb = mf->nbnd();
  const double volume = mf->volume();
  const double spin_factor = (ns == 1 && mf->npol() == 1) ? 2.0 : 1.0;
  nda::array<double, 1> k_weight(mf->k_weight());
  nda::array<double, 1> q_vec = {0.0, 0.0, 0.0};
  const double U_MB = double(nw) * ns * nk * nb * nb * 16.0 / 1e6;

  lap("1.2 checks, parent view and MF/THC setup");
  // 2. Unperturbed state: Dyson solver, G(iω), G(τ), Σ(τ), μ; the ground-state diagnostics
  // On parent_unfold, load directly on *orig_mf (IBZ) so full-BZ 5D G(iw)/G(tau)/Sigma(tau) are never allocated!
  auto state = load_lr_unperturbed_state(*mpi, parent_unfold ? *orig_mf : *mf, ft, h0_source, prefix,
                                         input_grp, input_iter, "checkpoint", init_timer);
  std::optional<simple_dyson> full_dyson_owner;
  if (parent_unfold) {
    auto sH0_full = math::shm::make_shared_array<Array_view_4D_t>(*mpi, {ns, nk, nb, nb}, /*striped=*/true);
    auto sS_full = math::shm::make_shared_array<Array_view_4D_t>(*mpi, {ns, nk, nb, nb}, /*striped=*/true);
    auto kp_to_ibz = orig_mf->kp_to_ibz();
    auto kp_trev = orig_mf->kp_trev();
    auto H0_ibz = state.dyson.sH0_skij().local();
    auto S_ibz = state.dyson.sS_skij().local();
    for (long ik = mpi->node_comm.rank(); ik < nk; ik += mpi->node_comm.size()) {
      const long ik_ibz = kp_to_ibz(ik);
      const bool tr = kp_trev(ik);
      for (long is = 0; is < ns; ++is) {
        if (tr) {
          sH0_full.local()(is, ik, nda::ellipsis{}) = nda::conj(H0_ibz(is, ik_ibz, nda::ellipsis{}));
          sS_full.local()(is, ik, nda::ellipsis{}) = nda::conj(S_ibz(is, ik_ibz, nda::ellipsis{}));
        } else {
          sH0_full.local()(is, ik, nda::ellipsis{}) = H0_ibz(is, ik_ibz, nda::ellipsis{});
          sS_full.local()(is, ik, nda::ellipsis{}) = S_ibz(is, ik_ibz, nda::ellipsis{});
        }
      }
    }
    sH0_full.node_sync();
    sS_full.node_sync();
    full_dyson_owner.emplace(mf.get(), &ft, std::move(sH0_full), std::move(sS_full));
  }
  auto& gs_dyson = parent_unfold ? *full_dyson_owner : state.dyson;
  auto& sG_wskij = state.sG_wskij;
  auto const& sS_skij = gs_dyson.sS_skij();
  app_log(2, "run_lr_efield_calc: LR_INIT timers (s): Dyson {:.3f}, read SCF {:.3f}, update G {:.3f}", init_timer.elapsed("LR_INIT_DYSON"),
          init_timer.elapsed("LR_INIT_READ_SCF"), init_timer.elapsed("LR_INIT_UPDATE_G"));
  lap("2.1 unperturbed state");
  std::optional<lr_field_stars> stars;
  field_symmetry_t z_sym;  // the operations of the stars, R ẑ = ±ẑ
  if (field_ibz) {
    auto parent = mf::parent_symmetry_ops(parent_group, *mf);
    std::vector<utils::symm_op> ops;
    std::vector<double> characters;
    for (size_t i = 0; i < field_sym->R.size(); ++i) {
      if (field_sym->axis[i] != 2) continue;
      ops.push_back(parent[field_sym->op[i]]);
      characters.push_back(std::copysign(1.0, field_sym->R[i](2, 2)));
      z_sym.op.push_back(field_sym->op[i]);
      z_sym.R.push_back(field_sym->R[i]);
      z_sym.axis.push_back(2);
      if (born_charges) z_sym.atom_map.push_back(field_sym->atom_map[i]);
    }
    stars.emplace(mpi->comm, thc, ops, characters, field_tr);
    stars->forward_cache_gib = forward_gib;
    stars->shared_w = shared_w;
    if (field_diagnostics) stars->diag = std::make_shared<field_diag_t>();
    lap("2.2 z-subgroup stars");
    stars->check(mpi->comm, sS_skij.local(), false, "S");
    if (!parent_unfold) {
      stars->check(mpi->comm, state.sF_skij.local(), false, "F");
      stars->check(mpi->comm, state.sSigma_tskij.local(), false, "Sigma");
      stars->check(mpi->comm, sG_wskij.local(), false, "G(iw)");
    }
    lap("2.3 symmetry checks S, F, Sigma, G(iw)");
  }
  { auto released = std::move(state.sF_skij); }  // free F of the ground state: dead after stars->check
  // IBZ compaction of equilibrium sG_wskij (rotated orbital gauge: G(k) = G(k_ibz) or G(k_ibz)^T).
  // On parent_unfold, sG_wskij is already IBZ-sized and ibz_G_map comes directly from orig_mf.
  std::optional<ibz_G_map_t> ibz_G_map;
  if (parent_unfold) {
    ibz_G_map_t m;
    m.nk_ibz = orig_mf->nkpts_ibz();
    m.kp_to_ibz = nda::array<int, 1>(orig_mf->kp_to_ibz());
    m.kp_trev = nda::array<bool, 1>(orig_mf->kp_trev());
    ibz_G_map = std::move(m);
    app_log(2, "field_ibz: using direct parent IBZ G(iw) ({} k, zero full-BZ allocation)", ibz_G_map->nk_ibz);
  } else if (field_from_z && ns == 1 && nk > 1) {
    auto parent_ops = mf::parent_symmetry_ops(parent_group, *mf);
    field_stars pk(nda::array<double, 2>(mf->kpts_crystal()), parent_ops,
                   std::vector<double>(parent_ops.size(), 1.0), /*time_reversal=*/true);
    const long nk_ibz_cand = long(pk.representatives.size());
    if (nk_ibz_cand < nk) {
      std::vector<double> err_k(3 * nk, 0.0);  // [3*ik + 0]: diff_no_tr, [+1]: diff_tr, [+2]: ref_norm2
      auto G_loc = sG_wskij.local();
      auto [lo_k, hi_k] = itertools::chunk_range(0L, nw * ns * nk, long(mpi->comm.size()), long(mpi->comm.rank()));
      for (long idx = lo_k; idx < hi_k; ++idx) {
        const long iw = idx / (ns * nk), is = (idx / nk) % ns, ik = idx % nk;
        const long irep = pk.representatives[pk.slot[ik]];
        double d0 = 0.0, d1 = 0.0, ref2 = 0.0;
        for (long a = 0; a < nb; ++a)
          for (long b = 0; b < nb; ++b) {
            auto g = G_loc(iw, is, ik, a, b);
            d0 += std::norm(g - G_loc(iw, is, irep, a, b));
            d1 += std::norm(g - G_loc(iw, is, irep, b, a));
            ref2 += std::norm(g);
          }
        err_k[3 * ik + 0] += d0;
        err_k[3 * ik + 1] += d1;
        err_k[3 * ik + 2] += ref2;
      }
      mpi->comm.all_reduce_in_place_n(err_k.data(), err_k.size(), std::plus<>{});
      double total_diff = 0.0, total_ref = 0.0;
      ibz_G_map_t m;
      m.nk_ibz = nk_ibz_cand;
      m.kp_to_ibz.resize(nk);
      m.kp_trev.resize(nk);
      for (long ik = 0; ik < nk; ++ik) {
        m.kp_to_ibz(ik) = int(pk.slot[ik]);
        const bool use_tr = (err_k[3 * ik + 1] < err_k[3 * ik + 0]);
        m.kp_trev(ik) = use_tr;
        total_diff += use_tr ? err_k[3 * ik + 1] : err_k[3 * ik + 0];
        total_ref += err_k[3 * ik + 2];
      }
      const double err = std::sqrt(total_diff / std::max(total_ref, 1e-300));
      if (err < 1e-12) {
        auto sG_compact = math::shm::make_shared_array<Array_view_5D_t>(*mpi, {nw, ns, nk_ibz_cand, nb, nb}, /*striped=*/true);
        for (long iw = mpi->node_comm.rank(); iw < nw; iw += mpi->node_comm.size())
          for (long is = 0; is < ns; ++is)
            for (long j = 0; j < nk_ibz_cand; ++j)
              sG_compact.local()(iw, is, j, nda::ellipsis{}) = G_loc(iw, is, pk.representatives[j], nda::ellipsis{});
        sG_compact.node_sync();
        state.sG_wskij = std::move(sG_compact);
        ibz_G_map = std::move(m);
        app_log(2, "field_ibz: compacted equilibrium G(iw) {} -> {} k (rel L2 {:.3e})", nk, nk_ibz_cand, err);
      } else {
        app_log(2, "field_ibz: keeping full equilibrium G(iw) ({} k; rotated-gauge rel L2 {:.3e} >= 1e-12)", nk, err);
      }
    }
  }
  lap("2.4 IBZ compaction of G(iw)");
  const long nk_resp = stars ? long(stars->k.representatives.size()) : nk;
  nda::array<double, 1> k_weight_resp(nk_resp);
  if (stars) {
    for (long slot = 0; slot < nk_resp; ++slot) {
      const long ik = stars->k.representatives[slot];
      const double w = stars->k.weight[ik];
      k_weight_resp(slot) = k_weight(ik) * w * w;
    }
  } else {
    k_weight_resp = k_weight;
  }
  efield_results res;
  res.field_from_z = field_from_z;
  res.method = method;
  res.tol = tol;
  res.trace_G_half_beta = max_trace_G_half_beta(ft, *state.opt_sG_tskij);
  const bool has_sigma_gs = striped_norm2(*mpi, state.sSigma_tskij) > 0.0;  // the checkpoint's ground state carries a GW self-energy
  { auto released = std::move(state.sSigma_tskij); }  // free Σ(τ) of the ground state: nothing below reads it
  utils::check(has_sigma_gs == has_sigma,
               "run_lr_efield_calc: method '{}' needs a ground state {} a self-energy, but the checkpoint {} {}.",
               method, has_sigma ? "with" : "without", input_file,
               has_sigma_gs ? "carries one (use method = 'GW0' or 'GW')" : "has Σ = 0 (use method = 'HF' or lower)");
  // The equilibrium head (ε⁻¹ of W_c, in ΔG·W_c and HSEX) always takes the div_treatment of the checkpoint, read only if the
  // kernel has a W rung since an HF ground state stores none. The response head (Δε⁻¹ in the ΔW rung, G·ΔW) takes the
  // override response_div_treatment if given.
  const std::string equilibrium_div = has_sigma ? read_div_treatment(*mpi, input_file, input_grp) : std::string();
  const std::string response_div = response_div_treatment.empty() ? equilibrium_div : response_div_treatment;
  if (!response_div_treatment.empty())
    app_log(2, "run_lr_efield_calc: response div_treatment '{}' (equilibrium head: '{}' of the checkpoint)", response_div,
            equilibrium_div);
  // The response head Δε⁻¹ enters only through the ΔW rung (sigma_G_dW, GW); the ground-state head of GW0 is one number per iω
  // and isotropic. The head of a z field is the rotation of that of an x field only if it is invariant under the point group
  if (field_from_z && kernel_a.sigma_G_dW) {
    const std::string& div = response_div;
    const bool closed_fit = div.starts_with("gygi_") && div.find("_closed") != std::string::npos &&
                            div.find("gygi_smallest_q") == std::string::npos && div.find("gygi_extrplt") == std::string::npos;
    utils::check(div == "ignore_g0" || (div.find("2d") == std::string::npos && (closed_fit || div == "gygi_average")),
                 "run_lr_efield_calc: field_from_z needs a point-group invariant response head, but its div_treatment is '{}'; "
                 "use the '_closed' suffix (e.g. 'gygi_closed'), 'gygi_average' or 'ignore_g0'.", div);
  }
  app_log(2, "run_lr_efield_calc: method {}, K_a = {{{}}}, K^X = {{{}}}; U = {:.2f} MB, efield arrays ≈ 7U per node "
             "(W: the operands shared by the phases, also the W cache with reuse_W; "
             "lr_driver::lr_setup prints the solver's memory estimate)",
          method, kernel_a.to_string(), kernel_x.to_string(), U_MB);

  // W operands shared by the three phases, loaded as in run_lr_calc: W_c(t,R) for any Σ, W_full(iω) for the ΔW rung of
  // K_a, W_c(iν=0) for the HSEX preconditioner of the phases that have a Σ; G(τ) is read only by a W recompute
  const lr_iter_params iter_params = read_lr_iter_params(pt, /*qp_static_sigma=*/false);
  utils::check(!field_ibz || iter_params.alg == "GCR", "field_ibz requires GCR");
  const bool use_precond = iter_params.alg == "GCR" || iter_params.alg == "damping";  // true unless DIIS, which takes no preconditioner
  const std::string precond_name = has_sigma && use_precond ? "HSEX" : "none";  // precond_method of the A1/X/A2 solves
  if (has_sigma && !use_precond)
    app_log(2, "  - iter_alg DIIS takes no preconditioner: the HSEX preconditioner is dropped");
  const lr_W_needs W_needs{.W_tRPQ = has_sigma, .W_full = kernel_a.sigma_G_dW || (field_ibz && has_sigma), .Wc0 = has_sigma && use_precond};
  if (parent_thc) {
    utils::check(field_ibz && w_blocks && recompute_W && !reuse_W && W_needs.Wc0 && !utils::debug_gemm_ft() && mf->nkpts() > 1,
                 "run_lr_efield_calc: parent_h_int requires field_ibz, w_irrep_blocks, recompute_W=True, "
                 "reuse_W=False, HSEX preconditioner, FFT path, and nkpts > 1.");
  }
  const bool stream = stars && recompute_W && !reuse_W && W_needs.Wc0 && !utils::debug_gemm_ft()
      && (parent_unfold || parent_thc != nullptr || mpi->comm.size() == mpi->node_comm.size() || mpi->comm.size() >= long(stars->operations.size())*(field_tr ? 2 : 1))
      && mf->nkpts()>1
      && (parent_unfold || parent_thc != nullptr || 4*mpi->comm.size() > 5*long(stars->q.representatives.size()))
      && (ft.nt_b()+1)/2 == (ft.nw_b()+1)/2 && (ft.nt_f()+1)/2 == (ft.nt_b()+1)/2;
  // The unfold-free parent path has no full-BZ fallback: G is the compact IBZ array, which only the streamed path reads
  if (parent_unfold)
    utils::check(stream,
                 "run_lr_efield_calc: the symmetry-reduced parent path needs the streamed field W, but a prerequisite fails: "
                 "field_ibz stars {}, W_needs.Wc0 {}, COQUI_DEBUG_GEMM_FT unset {}, nkpts > 1 {}, IAFT half grids equal {} "
                 "(true required for each).", stars.has_value(), W_needs.Wc0, !utils::debug_gemm_ft(), mf->nkpts() > 1,
                 (ft.nt_b()+1)/2 == (ft.nw_b()+1)/2 && (ft.nt_f()+1)/2 == (ft.nt_b()+1)/2);
  // The A1 and Σ'' solves run on the stars of the whole parent group (T_d for GaP) and time reversal if the unfold-free
  // parent path streams the field W and field_time_reversal is true; otherwise on the stars of the z-subgroup
  const bool td_solves = parent_unfold && stream && field_tr;
  // Stars of the parent group and time reversal, seeded with the parent IBZ k and q: the parent stars of the B3 assembly
  // of the streamed field W and, if td_solves, the stars of the A1 and Σ'' solves. Their sources S, B(iω) and 2 B G B are
  // invariant under the parent group, and on the unfold-free view the kernel is covariant under it (X, Z, G and W at
  // every k/q are images of IBZ data). The v_z and A2 solves stay on the stars of the z-subgroup, since v and V^E are z-vectors.
  std::optional<lr_field_stars> scalar_stars;
  lap("2.5 ground-state checks, kernels");
  if (parent_unfold && stream) {
    auto parent_ops = mf::parent_symmetry_ops(parent_group, *mf);
    std::vector<long> seed_k(orig_mf->nkpts_ibz()), seed_q(orig_mf->nqpts_ibz());
    std::iota(seed_k.begin(), seed_k.end(), 0L);
    std::iota(seed_q.begin(), seed_q.end(), 0L);
    scalar_stars.emplace(mpi->comm, thc, parent_ops, std::vector<double>(parent_ops.size(), 1.0),
                         /*time_reversal=*/true, seed_k, seed_q);
    if (td_solves) {
      scalar_stars->forward_cache_gib = forward_gib;
      scalar_stars->shared_w = shared_w;
      scalar_stars->diag = stars->diag;  // the field diagnostics do not depend on the star set
      scalar_stars->check(mpi->comm, sS_skij.local(), false, "S (parent stars)");
      app_log(2, "field_ibz: A1 and Σ'' solves on the parent-group stars ({} / {} k representatives, {} for the z-subgroup)",
              scalar_stars->k.representatives.size(), nk, stars->k.representatives.size());
    }
  }
  lap("2.6 parent-group stars");
  // W block caches of the A2 (and v_z) solves and of the A1 and Σ'' solves: one shared cache unless td_solves. The
  // parent B3 assembly writes W_full(iω) into their frequency layout.
  std::shared_ptr<solvers::lr_w_irrep_cache> blocks;
  if (w_blocks) {
    utils::check(kernel_a.sigma_G_dW, "LR W blocks require method=GW");
    blocks = std::make_shared<solvers::lr_w_irrep_cache>();
  }
  std::shared_ptr<solvers::lr_w_irrep_cache> blocks_sc = blocks;
  if (td_solves && blocks) blocks_sc = std::make_shared<solvers::lr_w_irrep_cache>();
  lr_W_inputs W;
  lr_W_operands W_scalar_ops;  // W operands of the parent-group stars of the A1 and Σ'' solves (td_solves only)
  if (stream) {
    utils::check(!io::check_child_exists(pt,"div_treatment"),"field W must use checkpoint div_treatment");
    W.ops = std::make_shared<lr_W_operands>();
    W.div_treatment = equilibrium_div;
    W.hf_div_treatment = read_hf_div_treatment(*mpi,input_file,input_grp);
  } else W = load_lr_W(*mpi, thc, ft, input_file, input_grp, pt, W_needs, recompute_W, reuse_W,
                     screened_interaction_file, "checkpoint", &*state.opt_sG_tskij, nullptr, init_timer);
  W.response_div_treatment = response_div;  // the equilibrium head is W.div_treatment, that of the checkpoint
  for (std::string const& div : {W.div_treatment, W.response_div_treatment})
    utils::check(div.find("metal") == std::string::npos,
                 "run_lr_efield_calc: the div_treatment '{}' selects the metallic branch, which is not supported, ε∞ needs the "
                 "gapped treatment (note sec:largeDN).", div);
  if (!stream) state.opt_sG_tskij.reset();
  build_lr_W_operands(*mpi, thc, ft, W_needs, W);
  if (stars) {
    // Test the actual auxiliary matrices, including every stabilizer at Γ.
    auto check_aux = [&](std::string const& name, auto visit) {
      auto const& piv = stars->piv;
      double norms[2]{};
      visit([&](long idx, auto const& src, auto const& dst) {
        if (stars->q.operation[idx] == 0 && !stars->q.anti[idx]) return;
        for (long a = 0; a < dst.extent(0); ++a)
          for (long b = 0; b < dst.extent(1); ++b) {
            auto image = piv.q_phase(idx,a) * std::conj(piv.q_phase(idx,b))
                         * (stars->q.anti[idx] ? src(piv.q_perm(idx,b),piv.q_perm(idx,a))
                                               : src(piv.q_perm(idx,a),piv.q_perm(idx,b)));
            norms[0] += std::norm(image - dst(a,b));
            norms[1] += std::norm(dst(a,b));
          }
      });
      mpi->comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
      double err = std::sqrt(norms[0] / std::max(norms[1], 1e-300));
      app_log(2, "field_ibz: {} relative L2 {:.3e}", name, err);
      utils::check(err < 1e-7, "field_ibz: {} violates {} (relative L2 {:.3e})", name,
                   field_tr ? "spatial or time-reversal symmetry" : "spatial symmetry", err);
    };
    long n = stars->q.target.size();
    if (!parent_unfold && !parent_thc && (kernel_a.has_F() || kernel_x.has_F()))
      check_aux("Z", [&](auto compare) {
        // Z is collective: all ranks fetch twice per batch, including the tail.
        for (long base = 0; base < n; base += mpi->comm.size()) {
          long idx = base + mpi->comm.rank();
          long i = idx < n ? stars->q.target[idx] : 0;
          auto src = thc.Z(stars->q.rep(i));
          auto dst = thc.Z(i);
          if (idx < n) compare(idx, src, dst);
        }
      });
    if (stream) {
      init_timer.start("LR_INIT_LOAD_W");
      if (parent_unfold) {
        auto chi = thc.basis_bar_head();
        check_aux("Wc(iw)", [&](auto compare) {
          assemble_field_W_from_parent_B3(
              *mpi, orig_thc, ft, state.opt_sG_tskij->local(), *scalar_stars, *stars, *mf, thc, W,
              [&](long q_full) { return chi(q_full, nda::range::all); },
              compare, td_solves ? &W_scalar_ops : nullptr, blocks.get(), blocks_sc.get());
        });
      } else if (parent_thc) {
        check_aux("Wc(iw)", [&](auto compare) {
          stream_field_W_from_parent(*mpi, thc, *parent_thc, ft, *state.opt_sG_tskij,
                                     *stars, parent_group, W, compare);
        });
      } else {
        check_aux("W(iw)", [&](auto compare) {
          stream_field_W(*mpi,thc,ft,*state.opt_sG_tskij,*stars,W,compare);
        });
      }
      state.opt_sG_tskij.reset();
      if (!td_solves) scalar_stars.reset();  // the parent stars served the B3 assembly only
      init_timer.stop("LR_INIT_LOAD_W");
    } else if (W_needs.W_full)
      check_aux("W(iw)", [&](auto compare) {
        // Only the frequency axis is split so both pivot permutations are local.
        auto& full = *W.ops->dW_full_wqPQ;
        auto dense = math::nda::make_distributed_array<nda::array<ComplexType,4>>(
            mpi->comm, {mpi->comm.size(),1,1,1}, full.global_shape());
        math::nda::redistribute(full, dense);
        auto w = dense.local();
        for (long iw = 0; iw < w.extent(0); ++iw)
          for (long idx = 0; idx < n; ++idx) {
            long i = stars->q.target[idx];
            compare(idx, w(iw,stars->q.rep(i),nda::ellipsis{}), w(iw,i,nda::ellipsis{}));
          }
      });
  }

  app_log(2, "run_lr_efield_calc: LR_INIT_LOAD_W {:.3f} s", init_timer.elapsed("LR_INIT_LOAD_W"));
  lap("2a W operands (field W assembly: B3 solve, packing, bare Z) and aux checks");
  // 3. v0_α into a node-shared (ns, nk, 3, nb, nb) array, read once per node; released right after Phase X step 5.1
  std::optional<sArray_5D_t> opt_sv0_skxij;
  opt_sv0_skxij.emplace(math::shm::make_shared_array<nda::array_view<ComplexType, 5>>(*mpi, {ns, nk, n_dirs, nb, nb}, /*striped=*/true));
  if (mpi->node_comm.root()) mf->read_v0(opt_sv0_skxij->local());
  opt_sv0_skxij->node_sync();
  mpi->comm.barrier();
  lap("3.1 v0 alloc and read");

  // Arrays of the phases. The 5D response arrays are compacted to the representatives of the star set of the phase: the
  // A1 and Σ'' solves run on the stars sc_stars (the parent-group stars if td_solves, else the stars of the z-subgroup),
  // the v_z and A2 solves on the stars of the z-subgroup. The 4D arrays stay full nk.
  lr_field_stars const* sc_stars = td_solves ? &*scalar_stars : stars ? &*stars : nullptr;
  const long nk_sc = sc_stars ? long(sc_stars->k.representatives.size()) : nk;
  auto make_5D = [&](long n_w, long n_k) { return math::shm::make_shared_array<Array_view_5D_t>(*mpi, {n_w, ns, n_k, nb, nb}, /*striped=*/true); };
  auto sDeltaDm_skij = math::shm::make_shared_array<Array_view_4D_t>(*mpi, {ns, nk, nb, nb}, /*striped=*/true);
  auto sDeltaF_skij = math::shm::make_shared_array<Array_view_4D_t>(*mpi, {ns, nk, nb, nb}, /*striped=*/true);
  // ΔG(τ) and ΔΣ(τ) of the A1 and Σ'' solves, on the sc_stars slots
  std::optional<sArray_5D_t> opt_sDeltaG, opt_sDeltaSigma;
  opt_sDeltaG.emplace(make_5D(nt, nk_sc));
  if (has_sigma) opt_sDeltaSigma.emplace(make_5D(nt, nk_sc));
  auto* pDeltaSigma = opt_sDeltaSigma ? &(*opt_sDeltaSigma) : nullptr;

  // The lr_params of one phase; `DeltaH_wskij_source` is a view of its dynamic source (std::nullopt: none), which must
  // stay valid while p is used.
  // W.ops and W_scalar_ops must outlive the lr_driver that p is given to.
  // exclude_hartree_head stays false: at Q = 0 the THC Coulomb has no G = 0 term, so V is already V̄ (lr_hf::build_Uq_PQ).
  // A1 and A2 evaluate ΔW; Σ'' and v_z do not. If td_solves, A1 and A2 each build their W frequency cache (block cache) from
  // the W operands of their star set (W_scalar_ops and blocks_sc for A1); otherwise A2 reuses A1's.
  lr_field_G_pair field_G;
  solvers::lr_hf_U_cache hf_U_cache;
  lr_W_operands* W_ops_sc = td_solves ? &W_scalar_ops : W.ops.get();  // W operands of the A1 and Σ'' solves
  // The q-distributed W_full(iω) of `ops` is dead once the lr_setup of the phase has assigned it to the frequency
  // owners of `cache`. Streamed field W only (the parent B3 assembly writes the cache directly when its layout applies,
  // and leaves no q-distributed copy): a loaded or reuse_W operand is never dropped.
  auto release_q_dist_W = [&](std::shared_ptr<solvers::lr_w_irrep_cache> const& cache, lr_W_operands& ops) {
    if (stream && cache && cache->frequency_W && ops.dW_full_wqPQ) {
      utils::check(cache->frequency_W->global_shape() == ops.dW_full_wqPQ->global_shape(),
                   "field W: frequency cache shape mismatch");
      ops.dW_full_wqPQ.reset();
      app_log(2,"field_ibz: released q-distributed W after frequency cache setup");
    }
  };
  // The lr_params of a phase on the star set `phase_stars` and the W block cache `phase_blocks`
  auto make_params = [&](lr_kernel_spec const& kernel, opt_const_view_5D_t DeltaH_wskij_source,
                         lr_field_stars const* phase_stars, std::shared_ptr<solvers::lr_w_irrep_cache> const& phase_blocks) {
    lr_params p;
    if (phase_stars) p.field_stars = phase_stars;
    if (ibz_G_map) p.ibz_G_map = &*ibz_G_map;
    if (stream && kernel.sigma_G_dW) p.field_G = &field_G;
    if (kernel.sigma_G_dW) p.w_irrep_blocks = phase_blocks;
    p.hf_U_cache = &hf_U_cache;
    fill_lr_kernel_params(p, kernel, W, iter_params, max_iter, tol, /*fix_density=*/false, /*save_DeltaG=*/false);
    if (DeltaH_wskij_source) p.DeltaH_wskij.emplace(*DeltaH_wskij_source);
    if (kernel.has_sigma() && use_precond) {  // HSEX preconditioner, whose K_pc has the Hartree rung only if the kernel has it
      p.precond_kernel = lr_kernel_spec{.hartree = kernel.hartree, .exchange = true};
      p.precond_hsex = true;
    }
    return p;
  };

  std::optional<sArray_5D_t> opt_sB_sc, opt_sSigma2_sc;  // B(iω), Σ''(iω) on the sc_stars slots
  std::optional<sArray_5D_t> opt_sB_wskij, opt_sSigma2_wskij;  // the same on the slots of the stars of the z-subgroup
  std::vector<std::optional<sArray_5D_t>> opt_sv_wskij(n_field);  // v of each solved field direction
  std::vector<sArray_5D_t const*> sv_ptrs;  // pointers to the v above, filled after phase X step 5.1

  // The A1 and Σ'' solves read W_c(iν=0) from W_scalar_ops if td_solves
  std::optional<dWc0_loan_t> dWc0_loan;
  if (td_solves) dWc0_loan.emplace(*W.ops, W_scalar_ops);

  lap("3.2 response arrays, frequency cache setup");
  // 4. Phase A1 on the sc_stars: G' and B = S + ΔF + ΔΣ(iω), from the response to ΔH0 = S
  {
    lr_driver driver(gs_dyson, q_vec);
    auto p = make_params(kernel_a, /*DeltaH_wskij_source=*/std::nullopt, sc_stars, blocks_sc);
    if (sc_stars && sc_stars->diag) sc_stars->diag->arm("A1");
    driver.lr_setup(sG_wskij, thc, W_ops_sc, p);
    // A1 has finished assigning W to its frequency owners. On the stars of the z-subgroup A1 and A2
    // use this same cache, including dense fallback legs.
    release_q_dist_W(blocks_sc, *W_ops_sc);
    // 4.1 ΔH0 = S solve, ΔF and ΔΣ of its final Dyson pass
    res.niter(0) = std::get<0>(driver.lr_solve_one(*opt_sDeltaG, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                                   sS_skij.local(), thc, p));
    // 4.2 B(iω) = S + ΔF + τ->ω ΔΣ(τ)
    opt_sB_sc.emplace(make_5D(nw, nk_sc));
    lr_total_one_body_perturbation_w(*mpi, ft, sS_skij.local(), sDeltaF_skij, pDeltaSigma, *opt_sB_sc, sc_stars);
    // 4.3 κ̄ = ΔN[G']/Ω = -ΔN[ΔG]/Ω (G' = -ΔG);  ‖ΔDm‖/‖S‖;  ‖B - S‖/‖S‖ over (iω, s, k).
    //     κ̄ is real: S = S† and every source obeys ΔH(-iω) = ΔH(iω)†, so ΔDm = ΔDm† and Tr[S ΔDm] is real
    res.kappa_bar = -driver.dyson().compute_lr_Nelec(sDeltaDm_skij).real() / volume;
    const double S_norm2 = striped_norm2(*mpi, sS_skij);
    res.DeltaDm_Gp_rel = std::sqrt(striped_norm2(*mpi, sDeltaDm_skij) / S_norm2);
    res.B_minus_S_rel = B_minus_S_relative_norm(*mpi, *opt_sB_sc, sS_skij, S_norm2, sc_stars);
    mpi->comm.barrier();
  }

  lap("4 phase A1 solve");
  // 4a. Phase Σ'' on the sc_stars: Σ'' = ΔF + ΔΣ(iω) of the solve with ΔH0 = 0 and the source 2 B G B, with K^X
  {
    lr_driver driver(gs_dyson, q_vec);
    auto p = make_params(kernel_x, /*DeltaH_wskij_source=*/std::nullopt, sc_stars, blocks_sc);
    driver.lr_setup(sG_wskij, thc, W_ops_sc, p);
    // 4a.1 The source 2 B G B
    opt_sSigma2_sc.emplace(make_5D(nw, nk_sc));
    build_sigma2_lr_source(*mpi, sG_wskij, *opt_sB_sc, *opt_sSigma2_sc, sc_stars, ibz_G_map ? &*ibz_G_map : nullptr);
    p.DeltaH_wskij.emplace(opt_sSigma2_sc->local());
    if (sc_stars && nk_sc == nk) sc_stars->check(mpi->comm, opt_sSigma2_sc->local(), false, "2 B G B");
    if (sc_stars && sc_stars->diag) sc_stars->diag->arm("Sigma''");
    // 4a.2 Σ'' = ΔF + ΔΣ(iω) of the solve with ΔH0 = 0
    res.niter(4) = std::get<0>(driver.lr_solve_one(*opt_sDeltaG, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                                   /*DeltaH0_skij=*/std::nullopt, thc, p));
    // The solve has finished reading 2 B G B. Drop the view before overwriting the source with Σ''(iω).
    p.DeltaH_wskij.reset();
    lr_total_one_body_perturbation_w(*mpi, ft, /*DeltaH0_skij=*/std::nullopt, sDeltaF_skij, pDeltaSigma,
                                     *opt_sSigma2_sc, sc_stars);
    res.dkappa_dmu = driver.dyson().compute_lr_Nelec(sDeltaDm_skij).real() / volume;
    mpi->comm.barrier();
  }

  lap("4a phase Σ'' solve");
  // 4b. Hand B(iω) and Σ''(iω) to the stars of the z-subgroup, which the v_z and A2 solves run on
  // Rotate the compact array `from` of the parent-group stars into `to`, the one of the z-subgroup stars
  // Rank-0 time of the allocation, expand_to and free of the two arrays
  double t_reseat[3] = {0, 0, 0}, t_mark = MPI_Wtime();
  auto reseat_phase = [&](int i) { const double now = MPI_Wtime(); t_reseat[i] += now - t_mark; t_mark = now; };
  auto reseat = [&](std::optional<sArray_5D_t>& from, std::optional<sArray_5D_t>& to) {
    if (td_solves) {
      t_mark = MPI_Wtime();
      to.emplace(make_5D(nw, nk_resp));
      reseat_phase(0);
      scalar_stars->expand_to(*mpi, stars->k, *from, *to);
      reseat_phase(1);
      from.reset();
      reseat_phase(2);
    } else {
      to = std::move(from);
    }
  };
  reseat(opt_sB_sc, opt_sB_wskij);
  reseat(opt_sSigma2_sc, opt_sSigma2_wskij);
  app_log(2, "run_lr_efield_calc: 4b B, Sigma'' hand-over (rank 0): alloc {:.3f}, expand_to {:.3f}, free {:.3f} s",
          t_reseat[0], t_reseat[1], t_reseat[2]);
  lap("4b.1 B, Sigma'' hand-over");
  if (td_solves) {
    // Every operand of the parent-group stars is dead: W_c(iν=0) goes back to W.ops, the A2 phase builds its own
    // G^R pair, W block cache and W frequency cache on the columns of the z-subgroup stars
    dWc0_loan.reset();
    W_scalar_ops.dW_tRPQ.reset();
    W_scalar_ops.dW_full_wqPQ.reset();
    blocks_sc.reset();
    field_G.data.reset();
    scalar_stars.reset();
  }
  lap("4b.2 free parent-star operands");
  // ΔG(τ) and ΔΣ(τ) of the v_z and A2 solves, on the slots of the stars of the z-subgroup
  if (td_solves) {
    // The parent-star arrays are dead: freed before the z-subgroup ones are allocated
    opt_sDeltaG.reset();
    opt_sDeltaSigma.reset();
    opt_sDeltaG.emplace(make_5D(nt, nk_resp));
    if (has_sigma) opt_sDeltaSigma.emplace(make_5D(nt, nk_resp));
  }
  auto& sDeltaG_tskij = *opt_sDeltaG;
  pDeltaSigma = opt_sDeltaSigma ? &(*opt_sDeltaSigma) : nullptr;

  lap("4b.3 response arrays of the z-subgroup stars");
  // 5. Phase X: v_α (ΔH0 = v0_α) with K^X, then terms 2 and 3
  {
    lr_driver driver(gs_dyson, q_vec);
    auto p = make_params(kernel_x, /*DeltaH_wskij_source=*/std::nullopt, stars ? &*stars : nullptr, blocks);
    driver.lr_setup(sG_wskij, thc, W.ops.get(), p);
    decltype(nda::range::all) all;
    // 5.1 v_α = ΔH0 + ΔF + ΔΣ(iω) of the solve with ΔH0 = v0_α and no dynamic source, for the solved directions
    for (long ia = 0; ia < n_field; ++ia) {
      const long a = field_dirs[ia];
      auto v0_a = opt_sv0_skxij->local()(all, all, a, all, all);
      p.vector_source = true;
      p.tr_odd = true;
      if (stars) stars->check(mpi->comm, v0_a, true, "v_z", true);
      if (stars && stars->diag) stars->diag->arm("v_z (TR-odd)");
      res.niter(1 + a) = std::get<0>(driver.lr_solve_one(sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                                         v0_a, thc, p));
      opt_sv_wskij[ia].emplace(make_5D(nw, nk_resp));
      lr_total_one_body_perturbation_w(*mpi, ft, v0_a, sDeltaF_skij, pDeltaSigma, *opt_sv_wskij[ia],
                                       stars ? &*stars : nullptr);
    }
    opt_sv0_skxij.reset();  // free v0_α immediately after Phase X step 5.1
    for (auto& opt_sv : opt_sv_wskij) sv_ptrs.push_back(&*opt_sv);
    // 5.2 Terms 2 and 3, then Σ'' is not needed any more
    res.trace_terms = contract_efield_terms(*mpi, ft, sG_wskij, *opt_sB_wskij, sv_ptrs, *opt_sSigma2_wskij, k_weight_resp,
                                            spin_factor, volume, stars ? &*stars : nullptr,
                                            ibz_G_map ? &*ibz_G_map : nullptr);
    opt_sSigma2_wskij.reset();
    mpi->comm.barrier();
  }

  lap("5 phase X solve and terms 2, 3");
  // 6. V^E_α = -(i/2)(v_α G B - B G v_α), node-shared and kept through A2; then B and v are not needed any more
  sArray_6D_t sVE_xwskij = math::shm::make_shared_array<Array_view_6D_t>(*mpi, {n_field, nw, ns, nk_resp, nb, nb}, /*striped=*/true);
  build_efield_lr_source(*mpi, sG_wskij, *opt_sB_wskij, sv_ptrs, sVE_xwskij, stars ? &*stars : nullptr,
                         ibz_G_map ? &*ibz_G_map : nullptr);
  opt_sB_wskij.reset();
  for (auto& opt_sv : opt_sv_wskij) opt_sv.reset();

  lap("6 V^E");
  // 7. Phase A2: G^E_α with K_a and the source V^E_α, with the stationary hessian over the three modes
  // Bare ionic vertex g, spin 0 (born_charges needs nspin = 1): the operand of Z_el, read on the root only; the
  // complex Z^el (n_atom, 3, 3) is filled by the A2 solves
  decltype(nda::range::all) all;
  nda::array<ComplexType, 3> Z_el_kab;
  if (born_charges) Z_el_kab = nda::zeros<ComplexType>(Z_ion.size(), n_dirs, n_dirs);
  const long n_extra = with_extra ? extra->DeltaH0_mskij->shape()[0] : 0;  // extra modes of the A2 hessian batch
  const long n_modes = n_field + n_extra;                                  // modes 0..n_field-1: fields, n_field + m: extra modes
  lr_efield_output out;
  out.niter_extra = nda::zeros<long>(n_extra);
  {
    // With field_ibz the vertex computed here covers the star representatives only; the caller's vertex covers every k
    field_stars const* vertex_stars = (stars && !bare_vertex_mkij) ? &stars->k : nullptr;
    std::optional<nda::array_const_view<ComplexType, 4>> opt_g_mkij;  // root only, (3 n_atom, k of the vertex, nb, nb)
    nda::array<ComplexType, 5> g_root_skij;                            // root only, (ns, 3 n_atom, k of the vertex, nb, nb)
    if (born_charges) {
      if (bare_vertex_mkij) {
        // Using the caller's vertex
        if (mpi->comm.root()) opt_g_mkij.emplace(*bare_vertex_mkij);
      } else {
        // Computing the vertex
        g_root_skij = orbitals::bare_eph_vertex(*mf, q_vec, vertex_stars ? vertex_stars->representatives : std::vector<long>{});
        if (mpi->comm.root()) opt_g_mkij.emplace(g_root_skij(0, nda::ellipsis{}));
      }
    }
    lap("7.1 bare e-ph vertex");
    // One source record per mode, used by the mode's solve and by the hessian: field a has ΔH = V^E_a, extra mode m
    // ΔH0 = slice m of the stack
    std::vector<lr_mode_source> modes(n_modes);
    for (long ia = 0; ia < n_field; ++ia) modes[ia].DeltaH.emplace(sVE_xwskij.local()(ia, all, all, all, all, all));
    for (long m = 0; m < n_extra; ++m)
      modes[n_field + m].DeltaH0.emplace(extra->DeltaH0_mskij->local()(m, nda::ellipsis{}));
    lr_driver driver(gs_dyson, q_vec);
    // lr_driver::lr_setup reads only the presence of the dynamic source, here mode 0's
    auto p = make_params(kernel_a, modes[0].DeltaH, stars ? &*stars : nullptr, blocks);
    p.vector_source = true;
    if (stars && nk_resp == nk) stars->check(mpi->comm, *modes[0].DeltaH, true, "electric source");
    p.hessian_nmodes = n_modes;
    p.nmodes_dynamic_source = count_dynamic_modes(modes);
    p.hessian_stationary = true;
    // The hessian stores ΔG of every mode; an extra-mode solve of a Σ-free kernel has no dynamic source to trigger it
    p.save_DeltaG = with_extra;
    driver.lr_setup(sG_wskij, thc, W.ops.get(), p);
    release_q_dist_W(blocks, *W.ops);  // the W frequency cache of the z-subgroup stars is built just now
    lr_hessian_t hessian(mpi, ft, k_weight_resp, spin_factor, n_modes, has_sigma, ns, nk_resp, nb, /*plain_only=*/false,
                         /*has_dynamic_source=*/true, stars ? stars->k.representatives : std::vector<long>{});
    const auto S_norm_sk = norm_S_sk(sS_skij);
    // The solve of mode m with the sources of modes[m]; returns its iteration count
    auto solve_mode = [&](long m) {
      if (modes[m].DeltaH) p.DeltaH_wskij.emplace(*modes[m].DeltaH);
      else p.DeltaH_wskij.reset();
      return std::get<0>(driver.lr_solve_one(sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                             modes[m].DeltaH0, thc, p));
    };
    for (long ia = 0; ia < n_field; ++ia) {
      const long a = field_dirs[ia];
      // 7.1 The source is V^E_a, ΔH0 = 0
      if (stars && stars->diag) stars->diag->arm("A2");
      res.niter(5 + a) = solve_mode(ia);
      // 7.2 trace_GE_rel = |ΔN_a| / (spin Σ_{s,k} w_k ‖S_k‖ ‖ΔDm_a,k‖), the Cauchy-Schwarz scale of ΔN = Tr[S ΔDm]
      res.trace_GE_rel(a) = trace_GE_relative(driver.dyson().compute_lr_Nelec(sDeltaDm_skij), sDeltaDm_skij, S_norm_sk,
                                              k_weight, spin_factor);
      // 7.3 Z^el for the field direction a from δρ^E_a = ΔDm
      if (born_charges && mpi->comm.root())
        add_born_charge_direction(*opt_g_mkij, sDeltaDm_skij, k_weight, vertex_stars, z_sym, spin_factor, a,
                                  Z_el_kab);
      // 7.4 Store the mode for the hessian
      hessian.store_mode(ia, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, &sDeltaG_tskij);
      mpi->comm.barrier();
    }
    const lr_efield_solve_labels labels{.hartree = kernel_a.hartree,
                                        .exchange = kernel_a.exchange,
                                        .gw_mode = kernel_a.sigma_G_dW ? "full" : kernel_a.sigma_dG_W ? "fixed_W" : "none",
                                        .precond_method = precond_name != "none" ? precond_name : std::string()};
    // 7.5 Extra modes 3 + m: static source ΔH0 = slice m, no ΔH(iω); no fix_density, as for the fields
    for (long m = 0; m < n_extra; ++m) {
      out.niter_extra(m) = solve_mode(n_field + m);
      extra->on_solve(m, out.niter_extra(m), sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, labels);
      hessian.store_mode(n_field + m, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, &sDeltaG_tskij);
      mpi->comm.barrier();
    }
    // 7.6 H_plain from the stored modes; H_sym for the field columns, which ε∞ reads, and for the extra
    //     columns too if they are stationary
    res.hess = hessian.evaluate(driver.dyson(), sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, &sDeltaG_tskij, modes,
                                /*fix_density=*/false,
                                /*n_stationary_columns=*/with_extra && extra->stationary_hessian ? n_modes : n_field);
    hessian.print_timers();
    mpi->comm.barrier();
  }

  W.ops.reset();  // the W operands are not read after phase A2 (with reuse_W the cache keeps them)
  thc.release_dZ_cache();

  // The herm_* results are those of the 3 x 3 field block, so that they do not depend on the extra modes (evaluate
  // measures the leading n x n block, all modes with stationary extra columns; those values are in the hessian log)
  {
    const auto field = nda::range(n_field);
    out.hess = res.hess;  // the returned hessian keeps evaluate's values
    res.hess.herm_plain = herm_dev(res.hess.hessian_plain(field, field));
    res.hess.herm_sym = herm_dev(res.hess.hessian_sym(field, field));
    res.hess.herm_M = herm_dev(res.hess.M(field, field));
  }

  lap("7.2 phase A2 solve and stationary hessian");
  // 8. χ̄⁽²⁾ = ½(T + Tᵀ), T = term 1 + term 2 + term 3; ε∞ = δ - 4π Re χ̄⁽²⁾, from the (n_field, n_field) solved block
  auto& eps_inf = res.eps_inf;
  // 8.1 The (3, 3) tensor of a solved block: the block itself, or with field_from_z (zz only) the isotropic
  //     t_zz δ_ab (make_field_symmetry)
  auto expand = [&](nda::array<ComplexType, 2> const& block) {
    nda::array<ComplexType, 2> tensor = nda::zeros<ComplexType>(n_dirs, n_dirs);
    for (long a = 0; a < n_dirs; ++a)
      for (long b = 0; b < n_dirs; ++b) tensor(a, b) = field_from_z ? (a == b ? block(0, 0) : ComplexType(0.0)) : block(a, b);
    return tensor;
  };
  // 8.2 Term 1 = <G^E_a, V^E_b> = H[b, a] / Ω, and T
  nda::array<ComplexType, 2> GE_sym(n_field, n_field), GE_plain(n_field, n_field), T(n_field, n_field), chi2_block(n_field, n_field);
  for (long a = 0; a < n_field; ++a)
    for (long b = 0; b < n_field; ++b) {
      GE_sym(a, b) = res.hess.hessian_sym(b, a) / volume;
      GE_plain(a, b) = res.hess.hessian_plain(b, a) / volume;
      T(a, b) = GE_sym(a, b) + res.trace_terms.chi2_vGpvGp(a, b) + res.trace_terms.chi2_Sigma2(a, b);
    }
  for (long a = 0; a < n_field; ++a)
    for (long b = 0; b < n_field; ++b) chi2_block(a, b) = 0.5 * (T(a, b) + T(b, a));
  // 8.3 The (3, 3) results
  res.chi2_GE_sym = expand(GE_sym);
  res.chi2_GE_plain = expand(GE_plain);
  res.trace_terms = efield_trace_terms{expand(res.trace_terms.chi2_vGpvGp), expand(res.trace_terms.chi2_Sigma2)};
  res.chi2 = expand(chi2_block);
  for (long a = 0; a < n_dirs; ++a)
    for (long b = 0; b < n_dirs; ++b) {
      eps_inf(a, b) = (a == b ? 1.0 : 0.0) - 4.0 * M_PI * res.chi2(a, b).real();
      res.eps_inf_imag_max = std::max(res.eps_inf_imag_max, 4.0 * M_PI * std::abs(res.chi2(a, b).imag()));
    }

  // 8b. Z_E: Z^el(κ, α, β) = Re Z_el_kab(κ, α, β); the sum rule Σ_κ Z*_κ = 0 is a diagnostic
  if (born_charges) {
    // With field_from_z only the ẑ row of Z_el_kab was solved (root): the x and y rows follow by the point group
    if (field_from_z && mpi->comm.root()) born_charges_from_z(*field_sym, Z_el_kab);
    nda::array<double, 3> Z_el = nda::zeros<double>(Z_ion.size(), n_dirs, n_dirs);
    for (long kappa = 0; kappa < Z_ion.size(); ++kappa)
      for (long a = 0; a < n_dirs; ++a)
        for (long b = 0; b < n_dirs; ++b) {
          Z_el(kappa, a, b) = Z_el_kab(kappa, a, b).real();
          res.Z_el_imag_max = std::max(res.Z_el_imag_max, std::abs(Z_el_kab(kappa, a, b).imag()));
        }
    res.Z_E = make_born_charge_form(std::move(Z_el), Z_ion);
    out.Z_ion = Z_ion;
    out.Z_el = res.Z_E.el;
  }

  lap("8 tensors and Z_E");
  // 9. Diagnostics (note sec:diagnostics): one root-rank warning per failed check
  // |κ̄| 4π / |ε∞_xx - 1|; infinite for a vanishing ε∞_xx - 1 unless κ̄ = 0 too
  const double eps_xx_minus_1 = std::abs(eps_inf(0, 0) - 1.0);
  const double kappa_rel = eps_xx_minus_1 > 0.0 ? std::abs(res.kappa_bar) * 4.0 * M_PI / eps_xx_minus_1
                                                : (res.kappa_bar != 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
  if (mpi->comm.root()) {  // every rank holds the same values; one warning is enough
    if (res.trace_G_half_beta > efield_diagnostic_tol)
      app_warning("run_lr_efield_calc: max|tr G(β/2)| = {:.2e} > {:.0e}, the ground state is not gapped at its μ "
                  "(or β is too small); the thermal terms of ε∞ are not included.", res.trace_G_half_beta,
                  efield_diagnostic_tol);
    if (kappa_rel > efield_diagnostic_tol)
      app_warning("run_lr_efield_calc: |κ̄| 4π/|ε∞ - 1| = {:.2e} > {:.0e}, the compressibility ∂N/∂μ is not negligible.",
                  kappa_rel, efield_diagnostic_tol);
    const double trace_GE_rel_max = std::max({res.trace_GE_rel(0), res.trace_GE_rel(1), res.trace_GE_rel(2)});
    if (trace_GE_rel_max > efield_diagnostic_tol)
      app_warning("run_lr_efield_calc: trace_GE_rel = {:.2e} > {:.0e}, G^E carries a charge response.",
                  trace_GE_rel_max, efield_diagnostic_tol);
    if (res.hess.herm_M > efield_diagnostic_tol) {
      if (kernel_a.sigma_G_dW)
        app_warning("run_lr_efield_calc: herm_M = {:.2e} > {:.0e}, the q = 0 ΔW part of the GW kernel is not self-adjoint "
                    "on this grid.", res.hess.herm_M, efield_diagnostic_tol);
      else
        app_warning("run_lr_efield_calc: herm_M = {:.2e} > {:.0e}, the kernel is not self-adjoint on this grid.",
                    res.hess.herm_M, efield_diagnostic_tol);
    }
  }
  app_log(1, "\n  ε∞ (xx, yy, zz) = {:.6f}  {:.6f}  {:.6f}", eps_inf(0, 0), eps_inf(1, 1), eps_inf(2, 2));
  if (born_charges && mpi->comm.root()) {  // Z_el_kab is filled on the root only
    log_born_charge_stars("Z*", res.Z_E);
    app_log(1, "  sum rule max|Σ_κ Z*| = {:.2e}, max|Im Z^el| = {:.2e}", max_abs_sum_rule(res.Z_E), res.Z_el_imag_max);
  }

  lap("9 diagnostics and log");
  // 10. The root writes linear_response_efield/
  res.precond_method = precond_name;
  if (mpi->comm.root()) write_efield_results(output + ".mbpt.h5", res);
  mpi->comm.barrier();
  lap("10 write");
  return out;
}

// run_lr_efield_calc instantiation (THC only, as run_lr_calc)
template lr_efield_output run_lr_efield_calc(mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
                                             ptree const&, std::optional<lr_extra_static_modes> const&,
                                             std::optional<nda::array_const_view<ComplexType, 4>> const&,
                                             thc_reader_t*);

} // namespace methods
