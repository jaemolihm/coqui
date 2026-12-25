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
#include "mean_field/symmetry/irrep_partners.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "methods/ERI/mb_eri_context.h"
#include "methods/SCF/lr_driver.hpp"
#include "methods/ERI/response_stars.hpp"
#include "methods/SCF/born_charge_form.hpp"
#include "methods/SCF/lr_hessian.hpp"
#include "methods/SCF/lr_partners.hpp"
#include "methods/SCF/lr_run_inputs.hpp"
#include "methods/SCF/lr_star_W.hpp"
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

/// Terms 2 and 3 of chi2, (n_field, n_field) complex, unsymmetrized, with the 1/4 and 1/Ω applied.
struct efield_trace_terms {
  nda::array<ComplexType, 2> chi2_vGpvGp;  ///< 1/4 Tr[v_a G' v_b G'] / Ω
  nda::array<ComplexType, 2> chi2_Sigma2;  ///< 1/4 Tr[Σ'' G v_a G v_b G] / Ω
};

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

/**
 * The effective field sources V^E_α(iω), α = x, y, z:  V^E_α = -(i/2)(v_α G B - B G v_α).
 *
 * Called by run_lr_efield_calc once per solved field direction, after phases A1 and X, to build the dynamic source
 * ΔH(iω) of that direction's G^E_α solve of phase A2. Built from G, B and v of the same grid, so
 * V^E(-iω) = V^E(iω)† holds by construction, which a dynamic source of run_lr needs.
 *
 * @param sG_wskij     - [INPUT] unperturbed G(iω)
 * @param sB_wskij     - [INPUT] B(iω) = S - Σ'
 * @param sv_wskij     - [INPUT] v_α(iω) of the direction (the total one-body term of its v solve)
 * @param sVE_wskij    - [OUTPUT] V^E_α (nw_f, ns, nk, nb, nb), overwritten
 *
 * Collective on the node communicator; every node fills its own copy.
 */
void build_efield_lr_source(utils::mpi_context_t<mpi3::communicator>& mpi,
                            sArray_t<Array_view_5D_t> const& sG_wskij, sArray_t<Array_view_5D_t> const& sB_wskij,
                            sArray_t<Array_view_5D_t> const& sv_wskij,
                            sArray_t<Array_view_5D_t>& sVE_wskij,
                            response_stars const* stars = nullptr,
                            ibz_G_map_t const* ibz_map = nullptr) {
  decltype(nda::range::all) all;
  const auto shp = sB_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk_resp = shp[2], nb = shp[3];
  utils::check(sVE_wskij.shape() == sB_wskij.shape(), "build_efield_lr_source: V^E must have the shape of B(iw).");
  const ComplexType minus_i_half(0.0, -0.5);
  sVE_wskij.node_sync();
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
    v = sv_wskij.local()(n, is, slot, all, all);
    VE = minus_i_half * (v * GB - BG * v);
    sVE_wskij.local()(n, is, slot, all, all) = VE;
  }
  sVE_wskij.node_sync();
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
                            response_stars const* stars = nullptr,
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
                                         response_stars const* stars = nullptr,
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

/**
 * Σ_ij |A_ij|² of a node-shared array, striped over the global communicator.
 *
 * Called by run_lr_efield_calc for ‖Σ_GS(τ)‖² (is the ground-state self-energy zero), ‖S‖² and ‖ΔDm‖² (with `stars`, the
 * full-BZ norm of the ΔDm on the representatives, utils::striped_norm_slots). Every node holds the full array, so each rank
 * takes one contiguous chunk of the flattened array and the partial sums are reduced.
 *
 * Collective on the global communicator; every rank returns the same value.
 */
template<typename sArray_type>
double striped_norm2(utils::mpi_context_t<mpi3::communicator>& mpi, sArray_type const& sA,
                     response_stars const* stars = nullptr) {
  auto [i0, i1] = itertools::chunk_range(0, long(sA.local().size()), long(mpi.comm.size()), long(mpi.comm.rank()));
  nda::array_const_view<ComplexType, 1> chunk(std::array<long, 1>{i1 - i0}, sA.local().data() + i0);
  const long nb2 = sA.local().extent(sA.local().rank - 2) * sA.local().extent(sA.local().rank - 1);
  const std::vector<double> weight = stars ? stars->k.slot_weight() : std::vector<double>{};
  utils::check(!stars or sA.local().extent(sA.local().rank - 3) == long(weight.size()),
               "striped_norm2: the slot axis ({}) is not the representatives of the stars ({}).",
               sA.local().extent(sA.local().rank - 3), weight.size());
  const double norm = utils::striped_norm_slots(mpi.comm, chunk, chunk, false, i0, nb2, weight).first;
  return norm * norm;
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
                               response_stars const* stars = nullptr) {
  const auto shp = sB_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk_resp = shp[2], nb = shp[3];
  // 1. ‖B - S‖² over (n, s, k, ij), the flattened (n, s, k) striped over the global communicator
  double B_minus_S_norm2 = 0.0;
  auto [nsk0, nsk1] = itertools::chunk_range(0, nw * ns * nk_resp, long(mpi.comm.size()), long(mpi.comm.rank()));
  for (long nsk = nsk0; nsk < nsk1; ++nsk) {
    long n = nsk / (ns * nk_resp), is = (nsk / nk_resp) % ns, slot = nsk % nk_resp;
    long ik = stars ? stars->k.representatives[slot] : slot;
    const double w2 = stars ? double(stars->k.star_size[ik]) : 1.0;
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

nda::array<double, 2> norm_S_sk(sArray_t<Array_view_4D_t> const& sS_skij, response_stars const* stars = nullptr) {
  const auto shp = sS_skij.shape();
  const long ns = shp[0], nb = shp[2];
  const long nk = stars ? long(stars->k.representatives.size()) : shp[1];   // with stars: the slots of the representatives
  nda::array<double, 2> S_norm_sk(ns, nk);
  for (long is = 0; is < ns; ++is)
    for (long slot = 0; slot < nk; ++slot) {
      const long ik = stars ? stars->k.representatives[slot] : slot;
      double norm2 = 0.0;
      for (long i = 0; i < nb; ++i)
        for (long j = 0; j < nb; ++j) norm2 += std::norm(sS_skij.local()(is, ik, i, j));
      S_norm_sk(is, slot) = std::sqrt(norm2);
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
 * @param sDeltaDm_skij  - [INPUT] ΔDm (ns = 1, nk of g, nb, nb) of the G^E_a solve, on the k of g (with `stars`, its slots)
 * @param k_weight       - [INPUT] k-point weights w_k (nk)
 * @param stars          - [INPUT] k stars of a z field (a = 2), or null: g holds every k
 * @param z_sym          - [INPUT] R and atom maps of the operations of `stars`; not read without `stars`
 * @param spin_factor    - [INPUT] 2 for spin-unpolarized, non-spinor; 1 otherwise
 * @param a              - [INPUT] field direction of the solve
 * @param Z_el_kab       - [OUTPUT] (n_atom, 3, 3) complex, index (κ, a, β); direction a is set on the root
 */
void add_born_charge_direction(nda::array_const_view<ComplexType, 4> g_mkij,
                               sArray_t<Array_view_4D_t> const& sDeltaDm_skij, nda::array<double, 1> const& k_weight,
                               mesh_stars const* stars, field_symmetry_t const& z_sym, double spin_factor, long a,
                               nda::array<ComplexType, 3>& Z_el_kab) {
  const long n_modes = g_mkij.extent(0), nk_g = g_mkij.extent(1);
  auto dm = sDeltaDm_skij.local();
  decltype(nda::range::all) all;
  // 1. t = Σ_ij g_ij ΔDm_ji at each k of g
  nda::array<ComplexType, 2> t_mk(n_modes, nk_g);
  for (long m = 0; m < n_modes; ++m)
    for (long j = 0; j < nk_g; ++j)
      t_mk(m, j) = trace_of_product(g_mkij(m, j, all, all), dm(0, j, all, all));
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
 * @param sDeltaDm_skij- [INPUT] ΔDm (ns, nk_resp, nb, nb)
 * @param S_norm_sk    - [INPUT] norm_S_sk (ns, nk_resp)
 * @param k_weight     - [INPUT] k-point weights w_k (nk_resp); with stars the weights of the slots, star size included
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
 * Why ε∞ of this point group does not follow from the field along ẑ alone, or "" if it does. The operations of the group must
 *   1. act irreducibly on vectors, so that the only rank-2 tensor invariant under the group is proportional to the identity
 *      (the group average of a test matrix T equals tr(T)/3 times the identity): ε∞ is then isotropic, and
 *   2. map ẑ to each of ±x̂, ±ŷ, ±ẑ at least once.
 *
 * Called by make_field_symmetry and by run_lr_efield_calc, which with thc_symmetry chooses between field_ibz and the full-BZ view.
 */
std::string point_group_ineligible_reason(mf::parent_symmetry_t const& ps) {
  // 1. (1/|G|) Σ_g R T R^T = tr(T)/3 on a test matrix T
  const long nsym = ps.R_cart.extent(0);
  nda::array<double, 2> T = {{1.0, 0.3, -0.7}, {0.2, 2.0, 0.5}, {-0.4, 0.9, 3.0}};
  nda::array<double, 2> T_avg = nda::zeros<double>(3, 3);
  for (long i = 0; i < nsym; ++i)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        for (int c = 0; c < 3; ++c)
          for (int d = 0; d < 3; ++d) T_avg(a, b) += ps.R_cart(i, a, c) * T(c, d) * ps.R_cart(i, b, d) / double(nsym);
  const double trace_third = (T(0, 0) + T(1, 1) + T(2, 2)) / 3.0;
  double dev = 0.0;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) dev = std::max(dev, std::abs(T_avg(a, b) - (a == b ? trace_third : 0.0)));
  if (dev >= 1e-6)
    return fmt::format("it needs a point group that acts irreducibly on vectors (cubic), so that ε∞ is isotropic; the group average "
                       "of a test tensor deviates from the isotropic one by {:.2e}", dev);
  // 2. R ẑ = ± e_axis for every axis
  for (int axis = 0; axis < 3; ++axis) {
    bool found = false;
    for (long i = 0; i < nsym; ++i) found = found || std::abs(std::abs(ps.R_cart(i, axis, 2)) - 1.0) <= 1e-8;
    if (!found)
      return "it needs operations that map ẑ to ±x̂, ±ŷ and ±ẑ; the point group of the mean field has none for at least one axis";
  }
  return "";
}

/**
 * Point-group data of the mean field for field_ibz: the operations with R ẑ = ±e_axis and, if with_atoms, their atom maps.
 *
 * Called by run_lr_efield_calc before any solve, with the point group of the symmetry-reduced mean field
 * (mf::parent_symmetry_from_mf). Aborts if point_group_ineligible_reason gives a reason and, with_atoms, unless every used
 * operation maps each atom to an atom (R r_κ = r_κ' + lattice vector).
 */
field_symmetry_t make_field_symmetry(mf::parent_symmetry_t const& ps, mf::MF const& mf, bool with_atoms) {
  const double tol = 1e-8;
  // 1. The point group (all operations without fractional translation, see field_ibz_ineligible_reason)
  const std::string reason = point_group_ineligible_reason(ps);
  utils::check(reason.empty(), "run_lr_efield_calc: field_ibz is not available for this crystal: {}.", reason);
  const long nsym = ps.R_cart.extent(0);
  // 2. The operations with R ẑ = ± e_axis
  field_symmetry_t sym;
  for (long i = 0; i < nsym; ++i) {
    nda::array<double, 2> R(ps.R_cart(i, nda::ellipsis{}));
    int axis = 0;
    for (int a = 1; a < 3; ++a)
      if (std::abs(R(a, 2)) > std::abs(R(axis, 2))) axis = a;
    if (std::abs(std::abs(R(axis, 2)) - 1.0) > tol) continue;
    sym.op.push_back(i);
    sym.R.push_back(R);
    sym.axis.push_back(axis);
  }
  // 3. Atom maps: the atom at R r_κ, found modulo the lattice
  if (with_atoms) {
    nda::array<double, 2> pos(mf.atomic_positions());
    nda::array<int, 1> ids(mf.atomic_id());
    nda::array<double, 2> latt(mf.lattv());
    for (auto const& R : sym.R) {
      auto map = mf::atom_map(R, pos, ids, latt);
      for (long kappa = 0; kappa < long(map.size()); ++kappa)
        utils::check(map[kappa] >= 0,
                     "run_lr_efield_calc: field_ibz: an operation of the point group does not map atom {} to an atom.", kappa);
      sym.atom_map.push_back(std::move(map));
    }
  }
  return sym;
}

/**
 * Born charges of the three field directions from the one of ẑ, with the operations of make_field_symmetry:
 *   Z(g κ, e_axis, β') = sign Σ_β R(β', β) Z(κ, ẑ, β),  averaged over the operations with the same axis.
 *
 * Called by run_lr_efield_calc with field_ibz, on the root, after the ẑ solve; the row (κ, 2, :) of Z_el_kab is
 * the input and the whole of it is overwritten.
 *
 * Returns the symmetrization residual of the ẑ rows, r = ‖Z_z - A_H(Z_z)‖ / ‖Z_el‖, with Z_z(κ, β) the input rows,
 * A_H the average over the operations with axis ẑ (the group H) of Z_z(κ, β) → sign Σ_β R(β', β) Z_z(κ, β) at the atom
 * g κ, and Z_el the output. It is zero for a ẑ row that is covariant under H, as the exact response is.
 */
double born_charges_from_z(field_symmetry_t const& sym, nda::array<ComplexType, 3>& Z_el_kab) {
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
  // The averaged ẑ rows A_H(Z_z) are the output rows (κ, 2, :)
  double dev2 = 0.0, nrm2 = 0.0;
  for (long kappa = 0; kappa < n_atom; ++kappa)
    for (int b = 0; b < 3; ++b) dev2 += std::norm(Z_z(kappa, 2, b) - Z_el_kab(kappa, 2, b));
  for (long kappa = 0; kappa < n_atom; ++kappa)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) nrm2 += std::norm(Z_el_kab(kappa, a, b));
  return std::sqrt(dev2 / nrm2);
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
  /// [A1, v_x, v_y, v_z, Σ'', G^E_x, G^E_y, G^E_z]; 0 for a direction not solved (field_ibz)
  nda::array<long, 1> niter = nda::zeros<long>(8);
  /// only the z field was solved (field_ibz), the other directions follow by the point group; the h5 attribute is "field_from_z"
  bool field_from_z = false;
  // Born charges, written only if born_charges is set
  born_charge_form Z_E;    ///< Z_el, Z_star, Z_sum_rule: Z^el = -Re H_plain[(κβ), a], field solves contracted with g
  double Z_el_imag_max = 0.0;  ///< max |Im Z^el| of the complex trace of Z_E
  double Z_z_sym_rel = 0.0;    ///< field_ibz: ‖Z_z - A_H(Z_z)‖ / ‖Z_el‖ of the ẑ rows before born_charges_from_z (see there)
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
    if (res.field_from_z) h5::h5_write(grp, "Z_z_sym_rel", res.Z_z_sym_rel);
  }
  // 3. The run's settings
  h5::h5_write_attribute(grp, "method", res.method);
  h5::h5_write_attribute(grp, "precond_method", res.precond_method);
  h5::h5_write_attribute(grp, "tol", res.tol);
  h5::h5_write_attribute(grp, "field_from_z", long(res.field_from_z));
  app_log(2, "  - linear_response_efield/ written to {}", out_file);
}

/// The input of run_lr_efield_calc, as given; parse_efield_options checks what needs no mean field
struct efield_options {
  std::string prefix, output, input_grp, h0_source, method, screened_interaction_file, response_div_treatment;
  long input_iter = -1;
  int max_iter = 50;
  double tol = 1e-8;
  bool reuse_W = false, thc_symmetry = false, recompute_W = false, born_charges = false;
  std::optional<bool> field_ibz;  ///< unset: run_lr_efield_thc chooses it under thc_symmetry
};

/// Reads and checks the input keys of run_lr_efield_calc (listed there); called once, by run_lr_efield_thc
efield_options parse_efield_options(ptree const& pt) {
  efield_options o;
  std::string err = std::string("run_lr_efield_calc - Incorrect input - ");
  o.prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");
  o.output = io::get_value_with_default<std::string>(pt, "output", o.prefix);
  o.input_grp = io::get_value_with_default<std::string>(pt, "input_type", "scf");
  o.input_iter = io::get_value_with_default<long>(pt, "input_iter", o.input_iter);
  o.h0_source = io::get_value_with_default<std::string>(pt, "h0_source", "compute");
  o.method = io::get_value<std::string>(pt, "method", err + "method");
  o.max_iter = io::get_value_with_default<int>(pt, "max_iter", o.max_iter);
  o.tol = io::get_value_with_default<double>(pt, "tol", o.tol);
  o.reuse_W = io::get_value_with_default<bool>(pt, "reuse_W", false);
  // true: use the symmetry among the THC points of a symmetry-reduced input
  o.thc_symmetry = io::get_value_with_default<bool>(pt, "thc_symmetry", false);
  o.recompute_W = io::get_value_with_default<bool>(pt, "recompute_W", o.thc_symmetry);
  o.screened_interaction_file = io::get_value_with_default<std::string>(pt, "screened_interaction_file", "");
  o.response_div_treatment = io::tolower_copy(io::get_value_with_default<std::string>(pt, "response_div_treatment", ""));
  o.born_charges = io::get_value_with_default<bool>(pt, "born_charges", false);
  if (io::check_child_exists(pt, "field_ibz")) o.field_ibz = io::get_value<bool>(pt, "field_ibz", err + "field_ibz");
  utils::check(o.tol >= 0.0, "run_lr_efield_calc: tol must be >= 0, got {}.", o.tol);
  utils::check(o.max_iter >= 1, "run_lr_efield_calc: max_iter must be >= 1, got {}.", o.max_iter);
  utils::check(o.method == "none" || o.method == "Hartree" || o.method == "HF" || o.method == "GW0" || o.method == "GW",
               "run_lr_efield_calc: method must be 'none', 'Hartree', 'HF', 'GW0' or 'GW', got '{}'.", o.method);
  for (auto key : {"fix_density", "lr_hessian", "split_sigma_terms", "precond_method", "precond_tol",
                   "precond_max_iter", "include_xc", "include_hartree", "include_exchange", "gw_mode",
                   "exclude_hartree_head", "div_treatment"})
    utils::check(!io::check_child_exists(pt, key),
                 "run_lr_efield_calc: '{}' is set by the driver (method fixes the kernel, fix_density is off, "
                 "the hessian is always evaluated); remove it.", key);
  // Options of earlier versions, which field_ibz now chooses itself
  for (auto key : {"field_from_z", "field_time_reversal", "w_irrep_blocks", "field_shared_w", "field_forward_cache_gib",
                   "field_symmetry_diagnostics", "parent_h_int"})
    utils::check(!io::check_child_exists(pt, key),
                 "run_lr_efield_calc: '{}' was removed; field_ibz=True selects the symmetry-reduced path and chooses its settings.", key);
  utils::check(io::get_value_with_default<std::string>(pt, "unperturbed", "checkpoint") == "checkpoint",
               "run_lr_efield_calc: unperturbed must be 'checkpoint'.");
  return o;
}

using sArray_5D_t = math::shm::shared_array<Array_view_5D_t>;

/// Logs the wall time since its previous call as one stage of run_lr_efield_calc (root rank), so the stages partition the run
struct efield_stage_timer {
  double start = MPI_Wtime();
  void operator()(char const* stage) {
    const double now = MPI_Wtime();
    app_log(2, "run_lr_efield_calc timer: {:<52s} {:9.3f} s", stage, now - start);
    start = now;
  }
};

/// Aborts unless the full-BZ array `a` obeys the symmetry law `character` on the k stars `stars` to round-off
void check_star_symmetry(mpi3::communicator& comm, response_stars const& stars, auto const& a, star_character const& character,
                         std::string const& label) {
  const double err = stars.defect(comm, a, character);
  app_log(2, "field_ibz: {} relative L2 {:.3e}", label, err);
  utils::check(err < 1e-8, "field_ibz: {} violates spatial or time-reversal symmetry (relative L2 {:.3e})", label, err);
}

/// What the phases of the E-field share, set up by run_lr_efield_thc before the first of them
struct efield_run {
  std::decay_t<decltype(std::declval<thc_reader_t&>().mpi())> mpi;
  thc_reader_t& thc;
  mf::MF& mf;
  imag_axes_ft::IAFT const& ft;
  lr_unperturbed_state& state;
  lr_W_inputs const& W;            ///< W.ops is that of the star set of the running phase
  efield_stage_timer& lap;
  response_stars const* stars;     ///< stars of the z-subgroup (field_ibz), else nullptr: every k
  response_stars const* sc_stars;  ///< stars of the A1 and Σ'' solves
  lr_params settings;              ///< what the solves of all phases share
  lr_kernel_spec kernel_a, kernel_x;
  bool use_precond = false;
  std::vector<long> field_dirs;    ///< the solved field directions
  nda::array<double, 1> k_weight, q_vec = {0.0, 0.0, 0.0};
  double spin_factor = 2.0;
  star_character z_vector;         ///< χ(S) = (S ẑ)_z of a z-vector on the operations of `stars`, η = 1
  efield_results res;

  /// The lr_params of a phase with `kernel` on the workspace `ws`; `character` is that of its source (unused without
  /// stars). exclude_hartree_head stays false: at Q = 0 the THC Coulomb has no G = 0 term, so V is already V̄.
  lr_params params(lr_slot_workspace const& ws, lr_kernel_spec const& kernel, star_character const& character) const {
    lr_params p = ws.make_params(settings, kernel, character);
    if (kernel.has_sigma() && use_precond) {  // HSEX preconditioner, whose K_pc has the Hartree rung only if the kernel has it
      p.precond_kernel = lr_kernel_spec{.hartree = kernel.hartree, .exchange = true};
      p.precond_hsex = true;
    }
    return p;
  }
};

/**
 * Phase A1 of the E-field: G' and B = S + ΔF + ΔΣ(iω) from the response to ΔH0 = S, on the slots of `ws` (the stars
 * run.sc_stars), with the diagnostics κ̄, ‖ΔDm‖/‖S‖ and ‖B - S‖/‖S‖. Called first by run_lr_efield_thc; B(iω) is the
 * operand of the later phases.
 */
void efield_phase_A1(efield_run& run, lr_slot_workspace& ws, std::optional<sArray_5D_t>& opt_sB_sc) {
  auto const& mpi = run.mpi;
  auto& thc = run.thc;
  auto const& ft = run.ft;
  auto& gs_dyson = run.state.dyson;
  auto& sG_wskij = run.state.sG_wskij;
  auto const& sS_skij = gs_dyson.sS_skij();
  auto* sc_stars = run.sc_stars;
  const long nw = ft.nw_f();
  const double volume = run.mf.volume();
  const star_character scalar_character = sc_stars ? sc_stars->invariant_character() : star_character{};
  lr_driver driver(gs_dyson, run.q_vec);
  auto p = run.params(ws, run.kernel_a, scalar_character);
  driver.lr_setup(sG_wskij, thc, run.W.ops.get(), p);
  // 4.1 ΔH0 = S solve, ΔF and ΔΣ of its final Dyson pass
  auto sS_slots = slice_at_representatives(*mpi, sS_skij.local(), sc_stars);
  opt_const_view_4D_t S_h0 = sS_skij.local();  // ΔH0 = S on the slots of the solve
  if (sS_slots) S_h0.emplace(sS_slots->local());
  run.res.niter(0) = std::get<0>(driver.lr_solve_one(ws.sDeltaG_tskij, ws.sDeltaDm_skij, ws.sDeltaF_skij, ws.Sigma(),
                                                     S_h0, thc, p));
  // 4.2 B(iω) = S + ΔF + τ->ω ΔΣ(τ)
  opt_sB_sc.emplace(ws.make_5D(nw));
  lr_total_one_body_perturbation_w(*mpi, ft, S_h0, ws.sDeltaF_skij, ws.Sigma(), *opt_sB_sc);
  // 4.3 κ̄ = ΔN[G']/Ω = -ΔN[ΔG]/Ω (G' = -ΔG);  ‖ΔDm‖/‖S‖;  ‖B - S‖/‖S‖ over (iω, s, k).
  //     κ̄ is real: S = S† and every source obeys ΔH(-iω) = ΔH(iω)†, so ΔDm = ΔDm† and Tr[S ΔDm] is real
  run.res.kappa_bar = -driver.dyson().compute_lr_Nelec(ws.sDeltaDm_skij).real() / volume;
  const double S_norm2 = striped_norm2(*mpi, sS_skij);
  run.res.DeltaDm_Gp_rel = std::sqrt(striped_norm2(*mpi, ws.sDeltaDm_skij, sc_stars) / S_norm2);
  run.res.B_minus_S_rel = B_minus_S_relative_norm(*mpi, *opt_sB_sc, sS_skij, S_norm2, sc_stars);
  mpi->comm.barrier();
}

/**
 * Phase Σ'' of the E-field: Σ''(iω) = ΔF + ΔΣ(iω) of the solve with ΔH0 = 0, the source 2 B G B and K^X, on the slots of
 * `ws` (the stars run.sc_stars). Called by run_lr_efield_thc after efield_phase_A1; term 3 of χ̄ contracts Σ''.
 */
void efield_phase_Sigma2(efield_run& run, lr_slot_workspace& ws, sArray_5D_t const& sB_wskij,
                         std::optional<sArray_5D_t>& opt_sSigma2_sc) {
  auto const& mpi = run.mpi;
  auto& thc = run.thc;
  auto const& ft = run.ft;
  auto& gs_dyson = run.state.dyson;
  auto& sG_wskij = run.state.sG_wskij;
  auto* sc_stars = run.sc_stars;
  auto* ibz_G_map = run.settings.ibz_G_map;
  const long nw = ft.nw_f(), nk = run.mf.nkpts_ibz();
  const double volume = run.mf.volume();
  const star_character scalar_character = sc_stars ? sc_stars->invariant_character() : star_character{};
  lr_driver driver(gs_dyson, run.q_vec);
  auto p = run.params(ws, run.kernel_x, scalar_character);
  driver.lr_setup(sG_wskij, thc, run.W.ops.get(), p);
  // 4a.1 The source 2 B G B
  opt_sSigma2_sc.emplace(ws.make_5D(nw));
  build_sigma2_lr_source(*mpi, sG_wskij, sB_wskij, *opt_sSigma2_sc, sc_stars, ibz_G_map);
  p.DeltaH_wskij.emplace(opt_sSigma2_sc->local());
  if (sc_stars && ws.n_slot == nk) check_star_symmetry(mpi->comm, *sc_stars, opt_sSigma2_sc->local(), p.character, "2 B G B");
  // 4a.2 Σ'' = ΔF + ΔΣ(iω) of the solve with ΔH0 = 0
  run.res.niter(4) = std::get<0>(driver.lr_solve_one(ws.sDeltaG_tskij, ws.sDeltaDm_skij, ws.sDeltaF_skij, ws.Sigma(),
                                                     /*DeltaH0_skij=*/std::nullopt, thc, p));
  // The solve has finished reading 2 B G B. Drop the view before overwriting the source with Σ''(iω).
  p.DeltaH_wskij.reset();
  lr_total_one_body_perturbation_w(*mpi, ft, /*DeltaH0_skij=*/std::nullopt, ws.sDeltaF_skij, ws.Sigma(),
                                   *opt_sSigma2_sc);
  run.res.dkappa_dmu = driver.dyson().compute_lr_Nelec(ws.sDeltaDm_skij).real() / volume;
  mpi->comm.barrier();
}

/**
 * Phase X of the E-field: v_α = ΔH0 + ΔF + ΔΣ(iω) of the solve with ΔH0 = v0_α and K^X for every solved direction, then
 * terms 2 and 3 of χ̄. Called by run_lr_efield_thc on the stars of the z-subgroup. Frees v0 and Σ'' when done with them.
 */
void efield_phase_v(efield_run& run, lr_slot_workspace& ws, std::optional<sArray_5D_t>& opt_sv0_skxij,
                    sArray_5D_t const& sB_wskij, std::optional<sArray_5D_t>& opt_sSigma2,
                    std::vector<std::optional<sArray_5D_t>>& opt_sv_wskij) {
  auto const& mpi = run.mpi;
  auto& thc = run.thc;
  auto const& ft = run.ft;
  auto& gs_dyson = run.state.dyson;
  auto& sG_wskij = run.state.sG_wskij;
  auto* stars = run.stars;
  auto* ibz_G_map = run.settings.ibz_G_map;
  auto& sDeltaDm_skij = ws.sDeltaDm_skij;
  auto& sDeltaF_skij = ws.sDeltaF_skij;
  auto& sDeltaG_tskij = ws.sDeltaG_tskij;
  auto* pDeltaSigma = ws.Sigma();
  const long nw = ft.nw_f(), n_field = run.field_dirs.size();
  const double volume = run.mf.volume(), spin_factor = run.spin_factor;
  const star_character z_invariant = stars ? stars->invariant_character() : star_character{};  // p.character is set per direction
  lr_driver driver(gs_dyson, run.q_vec);
  auto p = run.params(ws, run.kernel_x, z_invariant);
  driver.lr_setup(sG_wskij, thc, run.W.ops.get(), p);
  decltype(nda::range::all) all;
  // 5.1 v_α = ΔH0 + ΔF + ΔΣ(iω) of the solve with ΔH0 = v0_α and no dynamic source, for the solved directions
  for (long ia = 0; ia < n_field; ++ia) {
    const long a = run.field_dirs[ia];
    auto v0_a = opt_sv0_skxij->local()(all, all, a, all, all);
    // v is a z-vector and odd under time reversal
    if (stars) {
      p.character = {run.z_vector.chi, /*eta=*/-1};
      check_star_symmetry(mpi->comm, *stars, v0_a, p.character, "v_z");
    }
    auto sv0_slots = slice_at_representatives(*mpi, v0_a, stars);
    opt_const_view_4D_t v0_h0 = v0_a;  // ΔH0 = v0_α on the slots of the solve
    if (sv0_slots) v0_h0.emplace(sv0_slots->local());
    run.res.niter(1 + a) = std::get<0>(driver.lr_solve_one(sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                                           v0_h0, thc, p));
    opt_sv_wskij[ia].emplace(ws.make_5D(nw));
    lr_total_one_body_perturbation_w(*mpi, ft, v0_h0, sDeltaF_skij, pDeltaSigma, *opt_sv_wskij[ia]);
  }
  opt_sv0_skxij.reset();  // free v0_α immediately after Phase X step 5.1
  std::vector<sArray_5D_t const*> sv_ptrs;  // the v of the solved directions
  for (auto& opt_sv : opt_sv_wskij) sv_ptrs.push_back(&*opt_sv);
  // 5.2 Terms 2 and 3, then Σ'' is not needed any more
  run.res.trace_terms = contract_efield_terms(*mpi, ft, sG_wskij, sB_wskij, sv_ptrs, *opt_sSigma2, ws.k_weight,
                                              spin_factor, volume, stars, ibz_G_map);
  opt_sSigma2.reset();
  mpi->comm.barrier();
}

/**
 * Phase A2 of the E-field: builds V^E_α from v_α and B (freed here), solves G^E_α with K_a and the source V^E_α, then
 * the extra static modes, and evaluates their stationary hessian into run.res.hess. Called by run_lr_efield_thc on the
 * stars of the z-subgroup; Z_el_kab (empty without Born charges) takes the contraction of each ΔDm with the bare vertex.
 */
void efield_phase_A2(efield_run& run, lr_slot_workspace& ws, std::optional<sArray_5D_t>& opt_sB_wskij,
                     std::vector<std::optional<sArray_5D_t>>& opt_sv_wskij, std::optional<lr_extra_static_modes> const& extra,
                     std::optional<nda::array_const_view<ComplexType, 4>> const& bare_vertex_mkij,
                     field_symmetry_t const& z_sym, nda::array<ComplexType, 3>& Z_el_kab, lr_efield_output& out) {
  auto const& mpi = run.mpi;
  auto& thc = run.thc;
  auto const& ft = run.ft;
  auto& gs_dyson = run.state.dyson;
  auto& sG_wskij = run.state.sG_wskij;
  auto& mf = run.mf;
  auto* stars = run.stars;
  auto* ibz_G_map = run.settings.ibz_G_map;
  auto const& sS_skij = gs_dyson.sS_skij();
  auto const& kernel_a = run.kernel_a;
  auto const& k_weight = run.k_weight;
  auto& sDeltaDm_skij = ws.sDeltaDm_skij;
  auto& sDeltaF_skij = ws.sDeltaF_skij;
  auto& sDeltaG_tskij = ws.sDeltaG_tskij;
  auto* pDeltaSigma = ws.Sigma();
  const long nw = ft.nw_f(), nk = mf.nkpts_ibz(), nk_resp = ws.n_slot, ns = mf.nspin(), nb = mf.nbnd();
  const long n_field = run.field_dirs.size();
  const bool with_extra = extra.has_value(), born = Z_el_kab.size() > 0;
  const double spin_factor = run.spin_factor;
  const bool has_sigma = kernel_a.has_sigma();
  const std::string precond_name = has_sigma && run.use_precond ? "HSEX" : "none";
  const star_character z_invariant = stars ? stars->invariant_character() : star_character{};  // p.character is set below
  const long n_extra = with_extra ? extra->DeltaH0_mskij->shape()[0] : 0;  // extra modes of the A2 hessian batch
  const long n_modes = n_field + n_extra;                                  // modes 0..n_field-1: fields, n_field + m: extra modes
  out.niter_extra = nda::zeros<long>(n_extra);
  // 6. V^E_α = -(i/2)(v_α G B - B G v_α). The hessian keeps the three directions as striped slices; one node-shared array
  // holds the direction in use, gathered once for its solve and once for the hessian evaluation
  lr_hessian_t hessian(mpi, ft, ws.k_weight, spin_factor, n_modes, has_sigma, ns, nk_resp, nb, /*plain_only=*/false,
                       /*has_dynamic_source=*/true);
  sArray_5D_t sVE_wskij = ws.make_5D(nw);
  for (long ia = 0; ia < n_field; ++ia) {
    build_efield_lr_source(*mpi, sG_wskij, *opt_sB_wskij, *opt_sv_wskij[ia], sVE_wskij, stars, ibz_G_map);
    if (ia == 0 && stars && nk_resp == nk) check_star_symmetry(mpi->comm, *stars, sVE_wskij.local(), run.z_vector, "electric source");
    hessian.store_source(ia, sVE_wskij.local());
    opt_sv_wskij[ia].reset();  // then B and v are not needed any more
  }
  opt_sB_wskij.reset();

  run.lap("6 V^E");
  // 7. Phase A2: G^E_α with K_a and the source V^E_α, with the stationary hessian over the three modes
  // Bare ionic vertex g, spin 0 (born_charges needs nspin = 1): the operand of Z_el, read on the root only; the
  // complex Z^el (n_atom, 3, 3) is filled by the A2 solves
  mesh_stars const* vertex_stars = stars ? &stars->k : nullptr;
  std::optional<nda::array_const_view<ComplexType, 4>> opt_g_mkij;  // root only, (3 n_atom, k of the vertex, nb, nb)
  nda::array<ComplexType, 5> g_root_skij;                            // root only, (ns, 3 n_atom, k of the vertex, nb, nb)
  if (born) {
    if (bare_vertex_mkij) {
      // Using the caller's vertex
      if (mpi->comm.root()) opt_g_mkij.emplace(*bare_vertex_mkij);
    } else {
      // Computing the vertex
      g_root_skij = orbitals::bare_eph_vertex(mf, run.q_vec, vertex_stars ? vertex_stars->representatives : std::vector<long>{});
      if (mpi->comm.root()) opt_g_mkij.emplace(g_root_skij(0, nda::ellipsis{}));
    }
  }
  run.lap("7.1 bare e-ph vertex");
  // One source record per mode, used by the mode's solve and by the hessian: field a has ΔH = V^E_a, extra mode m
  // ΔH0 = slice m of the stack
  std::vector<lr_mode_source> modes(n_modes);
  for (long ia = 0; ia < n_field; ++ia) modes[ia].DeltaH = &sVE_wskij;
  for (long m = 0; m < n_extra; ++m)
    modes[n_field + m].DeltaH0.emplace(extra->DeltaH0_mskij->local()(m, nda::ellipsis{}));
  lr_driver driver(gs_dyson, run.q_vec);
  // lr_driver::lr_setup reads only the presence of the dynamic source, here mode 0's
  auto p = run.params(ws, kernel_a, z_invariant);
  if (stars) p.character = run.z_vector;  // the electric response is a z-vector, even under time reversal
  p.hessian_nmodes = n_modes;
  p.nmodes_dynamic_source = count_dynamic_modes(modes);
  p.dynamic_source_gathered = true;  // the field modes share sVE_wskij, the extra modes have no ΔH(iω)
  p.hessian_stationary = true;
  // The hessian stores ΔG of every mode; an extra-mode solve of a Σ-free kernel has no dynamic source to trigger it
  p.save_DeltaG = with_extra;
  p.DeltaH_wskij.emplace(sVE_wskij.local());
  driver.lr_setup(sG_wskij, thc, run.W.ops.get(), p);
  const auto S_norm_sk = norm_S_sk(sS_skij, stars);
  // The solve of mode m with the sources of modes[m]; returns its iteration count
  auto solve_mode = [&](long m) {
    if (auto DeltaH = hessian.source_of_mode(m, modes[m])) p.DeltaH_wskij.emplace(*DeltaH);
    else p.DeltaH_wskij.reset();
    return std::get<0>(driver.lr_solve_one(sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                           modes[m].DeltaH0, thc, p));
  };
  for (long ia = 0; ia < n_field; ++ia) {
    const long a = run.field_dirs[ia];
    // 7.1 The source is V^E_a, ΔH0 = 0
    run.res.niter(5 + a) = solve_mode(ia);
    // 7.2 trace_GE_rel = |ΔN_a| / (spin Σ_{s,k} w_k ‖S_k‖ ‖ΔDm_a,k‖), the Cauchy-Schwarz scale of ΔN = Tr[S ΔDm]
    run.res.trace_GE_rel(a) = trace_GE_relative(driver.dyson().compute_lr_Nelec(sDeltaDm_skij), sDeltaDm_skij, S_norm_sk,
                                                ws.k_weight, spin_factor);
    // 7.3 Z^el for the field direction a from δρ^E_a = ΔDm
    if (born && mpi->comm.root())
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
  run.res.hess = hessian.evaluate(driver.dyson(), sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, &sDeltaG_tskij, modes,
                                  /*fix_density=*/false,
                                  /*n_stationary_columns=*/with_extra && extra->stationary_hessian ? n_modes : n_field);
  hessian.print_timers();
  mpi->comm.barrier();
}

/**
 * Turns the hessian and trace terms of the phases into the results: the 3 x 3 herm_* diagnostics, χ̄⁽²⁾, ε∞ and, if
 * Z_ion is not empty, Z_E. Called by run_lr_efield_thc after efield_phase_A2.
 */
void finish_efield_results(efield_results& res, lr_efield_output& out, double volume, long n_field, bool field_ibz,
                           std::optional<field_symmetry_t> const& field_sym, nda::array<ComplexType, 3>& Z_el_kab,
                           nda::array<double, 1> const& Z_ion, bool is_root) {
  const bool born = Z_ion.size() > 0;
  // The herm_* results are those of the 3 x 3 field block, so that they do not depend on the extra modes (evaluate
  // measures the leading n x n block, all modes with stationary extra columns; those values are in the hessian log)
  {
    const auto field = nda::range(n_field);
    out.hess = res.hess;  // the returned hessian keeps evaluate's values
    res.hess.herm_plain = herm_dev(res.hess.hessian_plain(field, field));
    res.hess.herm_sym = herm_dev(res.hess.hessian_sym(field, field));
    res.hess.herm_M = herm_dev(res.hess.M(field, field));
  }

  // 8. χ̄⁽²⁾ = ½(T + Tᵀ), T = term 1 + term 2 + term 3; ε∞ = δ - 4π Re χ̄⁽²⁾, from the (n_field, n_field) solved block
  auto& eps_inf = res.eps_inf;
  // 8.1 The (3, 3) tensor of a solved block: the block itself, or with field_ibz (zz only) the isotropic
  //     t_zz δ_ab (make_field_symmetry)
  auto expand = [&](nda::array<ComplexType, 2> const& block) {
    nda::array<ComplexType, 2> tensor = nda::zeros<ComplexType>(n_dirs, n_dirs);
    for (long a = 0; a < n_dirs; ++a)
      for (long b = 0; b < n_dirs; ++b) tensor(a, b) = field_ibz ? (a == b ? block(0, 0) : ComplexType(0.0)) : block(a, b);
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
  if (born) {
    // With field_ibz only the ẑ row of Z_el_kab was solved (root): the x and y rows follow by the point group
    if (field_ibz && is_root) res.Z_z_sym_rel = born_charges_from_z(*field_sym, Z_el_kab);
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
}

/// One root-rank warning per failed check of the results (note sec:diagnostics), then ε∞ and Z* at log level 1; called by
/// run_lr_efield_thc after finish_efield_results.
void log_efield_diagnostics(efield_results const& res, lr_kernel_spec const& kernel_a, bool field_ibz, bool is_root) {
  auto const& eps_inf = res.eps_inf;
  const bool born = res.Z_E.el.size() > 0;
  // 9. Diagnostics (note sec:diagnostics): one root-rank warning per failed check
  // |κ̄| 4π / |ε∞_xx - 1|; infinite for a vanishing ε∞_xx - 1 unless κ̄ = 0 too
  const double eps_xx_minus_1 = std::abs(eps_inf(0, 0) - 1.0);
  const double kappa_rel = eps_xx_minus_1 > 0.0 ? std::abs(res.kappa_bar) * 4.0 * M_PI / eps_xx_minus_1
                                                : (res.kappa_bar != 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
  if (is_root) {  // every rank holds the same values; one warning is enough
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
  if (born && is_root) {  // Z_el_kab is filled on the root only
    log_born_charge_stars("Z*", res.Z_E);
    if (field_ibz)  // Z_z_sym_rel is the check of the atom maps, the only one on a crystal without a dense reference
      app_log(1, "  sum rule max|Σ_κ Z*| = {:.2e}, max|Im Z^el| = {:.2e}, Z_z_sym_rel = {:.2e}", max_abs_sum_rule(res.Z_E),
              res.Z_el_imag_max, res.Z_z_sym_rel);
    else
      app_log(1, "  sum rule max|Σ_κ Z*| = {:.2e}, max|Im Z^el| = {:.2e}", max_abs_sum_rule(res.Z_E), res.Z_el_imag_max);
  }
}

} // namespace

/**
 * Why the input cannot take the field_ibz path, or "" if it can.
 *
 * Called by run_lr_efield_calc at entry, with thc_symmetry to choose the path and with field_ibz before any work, so that an input outside the path aborts with one
 * reason instead of falling back to a dense path or failing inside a kernel. Covers the conditions of the call and of the
 * mean-field/THC data that can be read without building anything; the cubic point group, time-reversal reduction,
 * metallic head and star-covariance conditions are checked at their points of use in run_lr_efield_calc, also before any
 * solve.
 */
inline std::string field_ibz_ineligible_reason(mf::MF const& mf, thc_reader_t& thc, std::string const& method, bool recompute_W,
                                               bool reuse_W, bool with_extra, std::string const& iter_alg) {
  // 1. the call: extra phonon modes, method, the W of the field solves, accelerator
  if (with_extra) return "run_phonon (efield = True) adds extra modes, which the z-response stars do not carry";
  if (method != "GW0" && method != "GW")
    return fmt::format("method '{}' has no screened interaction; field_ibz needs method GW0 or GW", method);
  if (!recompute_W || reuse_W)
    return "the field W is solved from G(tau) on the parent IBZ q points; it needs recompute_W = true and reuse_W = false";
  if (iter_alg != "GCR") return fmt::format("iter_alg '{}': field_ibz needs the GCR accelerator", iter_alg);
  // 2. the mean field and the THC
  if (mf.nspin() != 1 || mf.npol() != 1) return "spin-polarized or noncollinear mean field; field_ibz needs nspin = npol = 1";
  if (!thc.dZ_incore()) return "the THC Coulomb kernel is not in core (storage = incore)";
  for (auto const& op : mf.symm_list())
    if (std::abs(op.ft(0)) + std::abs(op.ft(1)) + std::abs(op.ft(2)) >= 1e-12)
      return "the symmetry operations of the mean field have fractional translations (symmorphic operations only)";
  return "";
}

namespace {

/// run_lr_efield_calc on the THC itself: parse and check, set up the unperturbed state, the stars and W, then the phases
lr_efield_output run_lr_efield_thc(thc_reader_t& orig_thc, ptree const& pt, std::optional<lr_extra_static_modes> const& extra,
                                   std::optional<nda::array_const_view<ComplexType, 4>> const& bare_vertex_mkij) {
  auto orig_mf = orig_thc.MF();
  auto& mpi = orig_thc.mpi();
  efield_stage_timer lap;

  // 1. Parse the input and check it before anything is built
  const efield_options options = parse_efield_options(pt);
  const bool with_extra = extra.has_value();  // true only if called by run_phonon_calc (efield = True)
  utils::check(!options.thc_symmetry || orig_mf->nkpts_ibz() < orig_mf->nkpts(),
               "run_lr_efield_calc: thc_symmetry needs the THC of the symmetry-reduced mean field (nkpts_ibz < nkpts), not its full-BZ "
               "view or an unfolded one; nkpts_ibz = nkpts = {}.", orig_mf->nkpts());
  bool field_ibz = options.field_ibz.value_or(false);
  if (options.thc_symmetry && !options.field_ibz) {
    std::string reason = field_ibz_ineligible_reason(*orig_mf, orig_thc, options.method, options.recompute_W, options.reuse_W,
                                                     with_extra, read_lr_iter_params(pt, /*qp_static_sigma=*/false).alg);
    if (reason.empty()) reason = point_group_ineligible_reason(mf::parent_symmetry_from_mf(*orig_mf));
    field_ibz = reason.empty();
    if (field_ibz) app_log(1, "thc_symmetry: field_ibz, only the field along z is solved.");
    else app_log(1, "thc_symmetry: field_ibz is not available ({}); the three field directions are solved on the full-BZ view.", reason);
  }
  // field_ibz fixes the rest of its path: the field along ẑ only, stars extended by time reversal, and for GW the
  // equilibrium W in little-group irrep blocks (w_blocks)
  const bool w_blocks = field_ibz && options.method == "GW";  // true: irrep-block W cache, whose ΔW rung only GW has

  // field_ibz takes the symmetry-reduced mean field and THC (nkpts_ibz < nkpts) and builds the unfold-free Γ parent view;
  // the full-BZ input without field_ibz is the dense reference
  utils::check(!field_ibz || orig_mf->nkpts_ibz() < orig_mf->nkpts(),
               "run_lr_efield_calc: field_ibz needs a symmetry-reduced mean field and THC (nkpts_ibz < nkpts), but nkpts_ibz = nkpts = {}. "
               "Use the IBZ mean field and its THC, or run without field_ibz on the full-BZ input.", orig_mf->nkpts());
  std::shared_ptr<mf::MF> full_mf_owner;
  std::optional<thc_reader_t> full_thc_owner;
  lap("1.1 input parse");
  if (field_ibz) {
    const std::string reason = field_ibz_ineligible_reason(*orig_mf, orig_thc, options.method, options.recompute_W,
                                                           options.reuse_W, with_extra,
                                                           read_lr_iter_params(pt, /*qp_static_sigma=*/false).alg);
    utils::check(reason.empty(), "run_lr_efield_calc: field_ibz is not available for this input: {}.", reason);
    solvers::scr_coulomb_t::check_closed_blocks_fit_grid(mpi->comm.size(), orig_thc.pivot_symmetry().block_start.size());   // before any work: the parent W tiles are cut at closed blocks
    utils::check(!bare_vertex_mkij.has_value(), "run_lr_efield_calc: bare_vertex_mkij (every k) is not available with field_ibz.");
  }
  if (field_ibz || options.thc_symmetry) {
    if (options.born_charges) mf::check_full_bz_projectors(*orig_mf);
    mf::check_unfoldable(*orig_mf, "run_lr_efield_calc");
    full_mf_owner = std::make_shared<mf::MF>(mf::bdft::bdft_readonly(orig_mf));
    full_thc_owner.emplace(thc_reader_t::make_parent_unfold_view(full_mf_owner, orig_thc));
    app_log(2, "run_lr_efield_calc: unfold-free Γ parent view active ({} IBZ -> {} full k/q, zero unfolded HDF5 files)",
            orig_mf->nkpts_ibz(), orig_mf->nkpts());
  }
  auto mf = full_mf_owner ? full_mf_owner : orig_mf;
  thc_reader_t& thc = full_thc_owner ? *full_thc_owner : orig_thc;
  utils::check(mf->nkpts() == mf->nkpts_ibz(),
               "run_lr_efield_calc: the mean field is symmetry-reduced (nkpts_ibz = {} < nkpts = {}). Pass "
               "thc_symmetry = true, or h_int.full_bz_view(mean_field.full_bz_view()) with recompute_W = true, or unfold "
               "on disk (mean_field.unfold_mf and post_proc.unfold_checkpoint).", mf->nkpts_ibz(), mf->nkpts());
  utils::check(mf->npol() == 1, "run_lr_efield_calc: npol = {} is not supported, only npol = 1.", mf->npol());
  utils::check(mf->has_v0(),
               "run_lr_efield_calc: the mean field has no velocity matrix Orbitals/v0_skxij. Regenerate it with "
               "pw2coqui add_velocity = .true.; for an augmented basis, run pw2coqui with coqui_orbitals_file = its "
               "IBZ h5 and copy Orbitals/v0_skxij into that file before unfolding.");
  std::string input_file = options.prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file), "run_lr_efield_calc: Input checkpoint {} does not exist!", input_file);
  // "metal" anywhere in the name selects the metallic branch of the head fit (extrapolate_eps_inv_q0), e.g. gygi_closed_metal_order_4
  const auto hf_div_saved = read_hf_div_treatment(*mpi, input_file, options.input_grp);
  utils::check(hf_div_saved.find("metal") == std::string::npos,
               "run_lr_efield_calc: the hf_div_treatment '{}' selects the metallic branch, which is not supported, ε∞ needs the "
               "gapped treatment.", hf_div_saved);
  const lr_kernel_spec kernel_a = kernel_spec_from_method(options.method);
  lr_kernel_spec kernel_x = kernel_a;  // K^X: the Q → 0 limit of χ̄ takes no Hartree rung and no ΔW rung (fixed W)
  kernel_x.hartree = false;
  kernel_x.sigma_G_dW = false;
  const bool has_sigma = kernel_a.has_sigma();
  // A full_bz_view input expands the IBZ checkpoint in memory (load_lr_unperturbed_state), but not a stored W
  utils::check(options.recompute_W || !has_sigma || !mf->is_parent_unfold_view() || field_ibz,
               "run_lr_efield_calc: a stored W has the IBZ q points of the ground state and cannot be read on a full_bz_view "
               "mean field; pass recompute_W=True.");

  // The response head Δε⁻¹ (ΔW rung, G·ΔW) takes the override response_div_treatment if given, else the div_treatment of the checkpoint
  // (read after the ground state is checked, see "equilibrium head" below). The checks of the override come first, before any setup.
  // The head Δε⁻¹ enters only through the ΔW rung (sigma_G_dW, GW); the head of a z field is the rotation of that of an x field only
  // if it is invariant under the point group, which field_ibz needs.
  auto check_response_head = [&](std::string const& div) {
    utils::check(div.find("metal") == std::string::npos,
                 "run_lr_efield_calc: the div_treatment '{}' selects the metallic branch, which is not supported, ε∞ needs the "
                 "gapped treatment (note sec:largeDN).", div);
    if (!field_ibz) return;
    const bool closed_fit = div.starts_with("gygi_") && div.find("_closed") != std::string::npos &&
                            div.find("gygi_smallest_q") == std::string::npos && div.find("gygi_extrplt") == std::string::npos;
    utils::check(div == "ignore_g0" || (div.find("2d") == std::string::npos && (closed_fit || div == "gygi_average")),
                 "run_lr_efield_calc: field_ibz needs a point-group invariant response head, but its div_treatment is '{}'; "
                 "set response_div_treatment to a value with the '_closed' suffix (e.g. 'gygi_closed'), 'gygi_average' or 'ignore_g0', or pass "
                 "field_ibz = false to solve the three field directions.", div);
  };
  if (!options.response_div_treatment.empty()) {
    utils::check(kernel_a.sigma_G_dW,
                 "run_lr_efield_calc: response_div_treatment '{}' applies to the ΔW rung, which method '{}' does not have (method = 'GW' "
                 "only).", options.response_div_treatment, options.method);
    solvers::div_utils::check_response_div_treatment(options.response_div_treatment, "run_lr_efield_calc");
    check_response_head(options.response_div_treatment);
  }


  utils::check(!options.born_charges || mf->nspin() == 1,
               "run_lr_efield_calc: born_charges needs nspin = 1 (bare e-ph vertex), got {}.", mf->nspin());
  // Ionic charges Z_κ of the Born charges; the read also checks, before any solve, the pseudopotential
  // requirements of the bare vertex (NCPP, vloc_radial/z_valence, diagonal D)
  nda::array<double, 1> Z_ion;
  if (options.born_charges) Z_ion = hamilt::valence_charges_of_atoms(mpi->comm, mf->filename());
  utils::check(options.born_charges || !bare_vertex_mkij.has_value(),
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

  // Field directions that are solved: x, y, z, or z only (field_ibz: the others follow from the point group)
  const std::vector<long> field_dirs = field_ibz ? std::vector<long>{2} : std::vector<long>{0, 1, 2};
  const long n_field = field_dirs.size();
  // Point-group operations of field_ibz, checked before any solve
  std::optional<field_symmetry_t> field_sym;
  mf::parent_symmetry_t parent_group;
  if (field_ibz) {
    parent_group = mf::parent_symmetry_from_mf(*orig_mf);
    field_sym = make_field_symmetry(parent_group, *mf, options.born_charges);
  }

  utils::TimerManager init_timer;
  for (auto& timer : {"LR_INIT_DYSON", "LR_INIT_READ_SCF", "LR_INIT_UPDATE_G", "LR_INIT_LOAD_W"}) init_timer.add(timer);
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));
  const long nw = ft.nw_f(), nt = ft.nt_f(), ns = mf->nspin(), nk = mf->nkpts_ibz(), nb = mf->nbnd();
  const double volume = mf->volume();
  const double spin_factor = (ns == 1 && mf->npol() == 1) ? 2.0 : 1.0;
  nda::array<double, 1> k_weight(mf->k_weight());
  const double U_MB = double(nw) * ns * nk * nb * nb * 16.0 / 1e6;

  lap("1.2 checks, parent view and MF/THC setup");
  // 2. Unperturbed state: Dyson solver, G(iω), G(τ), Σ(τ), μ; the ground-state diagnostics
  // On field_ibz, G, Sigma, F and Dm stay on the IBZ so full-BZ 5D G(iw)/G(tau)/Sigma(tau) are never allocated!
  auto state = field_ibz ? load_lr_ibz_state(*mpi, *mf, ft, options.h0_source, options.prefix, options.input_grp,
                                             options.input_iter, init_timer)
                         : load_lr_unperturbed_state(*mpi, *mf, ft, options.h0_source, options.prefix, options.input_grp,
                                                     options.input_iter, "checkpoint", init_timer);
  auto& gs_dyson = state.dyson;
  auto const& sS_skij = gs_dyson.sS_skij();
  app_log(2, "run_lr_efield_calc: LR_INIT timers (s): Dyson {:.3f}, read SCF {:.3f}, update G {:.3f}", init_timer.elapsed("LR_INIT_DYSON"),
          init_timer.elapsed("LR_INIT_READ_SCF"), init_timer.elapsed("LR_INIT_UPDATE_G"));
  lap("2.1 unperturbed state");
  std::optional<response_stars> stars;
  field_symmetry_t z_sym;  // the operations of the stars, R ẑ = ±ẑ
  star_character z_vector;  // χ(S) = (S ẑ)_z of a z-vector on the operations of the stars, η = 1
  if (field_ibz) {
    auto parent = mf::parent_symmetry_ops(parent_group, *mf);
    std::vector<utils::symm_op> ops;
    for (size_t i = 0; i < field_sym->R.size(); ++i) {
      if (field_sym->axis[i] != 2) continue;
      ops.push_back(parent[field_sym->op[i]]);
      z_vector.chi.push_back(std::copysign(1.0, field_sym->R[i](2, 2)));
      z_sym.R.push_back(field_sym->R[i]);
      if (options.born_charges) z_sym.atom_map.push_back(field_sym->atom_map[i]);
    }
    stars.emplace(mpi->comm, thc, ops, std::array<double, 3>{0.0, 0.0, 0.0});
    lap("2.2 z-subgroup stars");
    check_star_symmetry(mpi->comm, *stars, sS_skij.local(), stars->invariant_character(), "S");
    lap("2.3 symmetry check S");
  }
  { auto released = std::move(state.sF_skij); }  // free F of the ground state: dead after the symmetry checks
  // IBZ compaction of equilibrium sG_wskij (rotated orbital gauge: G(k) = G(k_ibz) or G(k_ibz)^T).
  // On field_ibz and on a full-BZ view state carries the map (none without a view).
  ibz_G_map_t const* const ibz_G_map = state.ibz_G_map ? &*state.ibz_G_map : nullptr;
  lap("2.4 IBZ map of G(iw)");
  const long nk_resp = stars ? long(stars->k.representatives.size()) : nk;
  efield_results res;
  res.field_from_z = field_ibz;
  res.method = options.method;
  res.tol = options.tol;
  res.trace_G_half_beta = max_trace_G_half_beta(ft, *state.opt_sG_tskij);
  const bool has_sigma_gs = striped_norm2(*mpi, state.sSigma_tskij) > 0.0;  // the checkpoint's ground state carries a GW self-energy
  { auto released = std::move(state.sSigma_tskij); }  // free Σ(τ) of the ground state: nothing below reads it
  utils::check(has_sigma_gs == has_sigma,
               "run_lr_efield_calc: method '{}' needs a ground state {} a self-energy, but the checkpoint {} {}.",
               options.method, has_sigma ? "with" : "without", input_file,
               has_sigma_gs ? "carries one (use method = 'GW0' or 'GW')" : "has Σ = 0 (use method = 'HF' or lower)");
  // The equilibrium head (ε⁻¹ of W_c, in ΔG·W_c and HSEX) always takes the div_treatment of the checkpoint, read only if the
  // kernel has a W rung since an HF ground state stores none; the response head is the override if given (checked at entry).
  const std::string equilibrium_div = has_sigma ? read_div_treatment(*mpi, input_file, options.input_grp) : std::string();
  const std::string response_div = options.response_div_treatment.empty() ? equilibrium_div : options.response_div_treatment;
  if (!options.response_div_treatment.empty())
    app_log(2, "run_lr_efield_calc: response div_treatment '{}' (equilibrium head: '{}' of the checkpoint)", response_div,
            equilibrium_div);
  if (has_sigma) utils::check(equilibrium_div.find("metal") == std::string::npos,
                              "run_lr_efield_calc: the div_treatment '{}' selects the metallic branch, which is not supported, ε∞ needs the "
                              "gapped treatment (note sec:largeDN).", equilibrium_div);
  if (options.response_div_treatment.empty() && kernel_a.sigma_G_dW) check_response_head(equilibrium_div);
  app_log(2, "run_lr_efield_calc: method {}, K_a = {{{}}}, K^X = {{{}}}; U = {:.2f} MB, efield arrays ≈ 5U per node "
             "(W: the operands shared by the phases, also the W cache with reuse_W; "
             "lr_driver::lr_setup prints the solver's memory estimate)",
          options.method, kernel_a.to_string(), kernel_x.to_string(), U_MB);

  // W operands shared by the three phases, loaded as in run_lr_calc: W_c(t,R) for any Σ, W_full(iω) for the ΔW rung of
  // K_a, W_c(iν=0) for the HSEX preconditioner of the phases that have a Σ; G(τ) is read only by a W recompute
  const lr_iter_params iter_params = read_lr_iter_params(pt, /*qp_static_sigma=*/false);
  const bool use_precond = iter_params.alg == "GCR" || iter_params.alg == "damping";  // true unless DIIS, which takes no preconditioner
  const std::string precond_name = has_sigma && use_precond ? "HSEX" : "none";  // precond_method of the A1/X/A2 solves
  if (has_sigma && !use_precond)
    app_log(2, "  - iter_alg DIIS takes no preconditioner: the HSEX preconditioner is dropped");
  const lr_W_needs W_needs{.W_tRPQ = has_sigma, .W_full = kernel_a.sigma_G_dW, .Wc0 = has_sigma && use_precond};
  // field_ibz builds the field W from the parent-IBZ B3 solve; its prerequisites are checked before any work
  if (field_ibz)
    utils::check(W_needs.Wc0 && !utils::debug_gemm_ft() && mf->nkpts() > 1 &&
                     (ft.nt_b()+1)/2 == (ft.nw_b()+1)/2 && (ft.nt_f()+1)/2 == (ft.nt_b()+1)/2,
                 "run_lr_efield_calc: field_ibz needs the parent B3 field W, but a prerequisite fails: "
                 "W_needs.Wc0 {}, COQUI_DEBUG_GEMM_FT unset {}, nkpts > 1 {}, IAFT half grids equal {} "
                 "(true required for each).", W_needs.Wc0, !utils::debug_gemm_ft(), mf->nkpts() > 1,
                 (ft.nt_b()+1)/2 == (ft.nw_b()+1)/2 && (ft.nt_f()+1)/2 == (ft.nt_b()+1)/2);
  // Stars of the parent group (T_d for GaP) and time reversal, seeded with the parent IBZ k and q: the stars of the W builder
  // and of the A1 and Σ'' solves, whose sources S, B(iω) and 2 B G B are invariant under the parent group. The v_z and A2 solves run
  // on the stars of the z-subgroup, since v and V^E are z-vectors.
  std::optional<response_stars> scalar_stars;
  lap("2.5 ground-state checks, kernels");
  if (field_ibz) {
    auto parent_ops = mf::parent_symmetry_ops(parent_group, *mf);
    std::vector<long> seed_k(orig_mf->nkpts_ibz()), seed_q(orig_mf->nqpts_ibz());
    std::iota(seed_k.begin(), seed_k.end(), 0L);
    std::iota(seed_q.begin(), seed_q.end(), 0L);
    scalar_stars.emplace(mpi->comm, thc, parent_ops, std::array<double, 3>{0.0, 0.0, 0.0}, seed_k, seed_q);
    check_star_symmetry(mpi->comm, *scalar_stars, sS_skij.local(), scalar_stars->invariant_character(), "S (parent stars)");
    app_log(2, "field_ibz: A1 and Σ'' solves on the parent-group stars ({} / {} k representatives, {} for the z-subgroup)",
            scalar_stars->k.representatives.size(), nk, stars->k.representatives.size());
  }
  lap("2.6 parent-group stars");
  // W block caches of the A2 solve (blocks) and of the A1 solve (blocks_sc), GW only. star_W_builder::pack writes W_full(iω)
  // into their frequency layout.
  std::shared_ptr<solvers::lr_w_irrep_cache> blocks, blocks_sc;
  if (w_blocks) {
    blocks = std::make_shared<solvers::lr_w_irrep_cache>();
    blocks_sc = std::make_shared<solvers::lr_w_irrep_cache>();
  }
  lr_W_inputs W;
  std::optional<star_W_builder> W_builder;  // field_ibz: the W operands of the parent stars, then of the z-subgroup stars
  if (field_ibz) {
    // Using the W of the parent-IBZ solve (W_builder below, no load_lr_W)
    W.ops = std::make_shared<lr_W_operands>();
    W.div_treatment = equilibrium_div;
    W.hf_div_treatment = read_hf_div_treatment(*mpi,input_file,options.input_grp);
  } else W = load_lr_W(*mpi, thc, ft, input_file, options.input_grp, pt, W_needs, options.recompute_W, options.reuse_W,
                     options.screened_interaction_file, "checkpoint", &*state.opt_sG_tskij, nullptr, init_timer);
  W.response_div_treatment = response_div;  // the equilibrium head is W.div_treatment, that of the checkpoint
  if (!field_ibz) state.opt_sG_tskij.reset();
  build_lr_W_operands(*mpi, thc, ft, W_needs, W);
  if (field_ibz) {
    init_timer.start("LR_INIT_LOAD_W");
    W_builder.emplace(*mpi, orig_thc, thc, ft, state.opt_sG_tskij->local(), equilibrium_div, *scalar_stars, W_needs.W_full);
    state.opt_sG_tskij.reset();
    W_builder->pack(*scalar_stars, blocks_sc.get(), *W.ops, /*last=*/false);
    init_timer.stop("LR_INIT_LOAD_W");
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

  // The response arrays (ΔDm, ΔF, ΔG(τ), ΔΣ(τ)) are compacted to the representatives of the star set of the phase: the A1
  // and Σ'' solves run on the stars sc_stars (the parent-group stars with field_ibz, else the stars of the z-subgroup), the
  // v_z and A2 solves on the stars of the z-subgroup.
  response_stars const* sc_stars = field_ibz ? &*scalar_stars : stars ? &*stars : nullptr;
  efield_run run{.mpi = mpi, .thc = thc, .mf = *mf, .ft = ft, .state = state, .W = W, .lap = lap,
                 .stars = stars ? &*stars : nullptr, .sc_stars = sc_stars, .settings = {}, .kernel_a = kernel_a,
                 .kernel_x = kernel_x, .use_precond = use_precond, .field_dirs = field_dirs, .k_weight = k_weight,
                 .spin_factor = spin_factor, .z_vector = z_vector, .res = std::move(res)};
  solvers::lr_hf_U_cache hf_U_cache;
  run.settings.ibz_G_map = ibz_G_map;
  run.settings.hf_U_cache = &hf_U_cache;
  run.settings.iter_params = iter_params;
  run.settings.max_iter = options.max_iter;
  run.settings.tol = options.tol;
  // Response arrays of the solves: on the sc_stars for A1 and Σ'', then (field_ibz) on the stars of the z-subgroup.
  // A1 and A2 evaluate ΔW; Σ'' and v_z do not. With field_ibz, A1 and A2 read W_full from the frequency layout of their block
  // cache (blocks_sc, blocks), which W_builder filled, or from W.ops when that layout does not apply; the dense run has no
  // block cache and both phases read W_full from the shared W.ops.
  std::optional<lr_slot_workspace> ws;
  ws.emplace(*mpi, sc_stars, k_weight, W, std::move(blocks_sc), ns, nb, nt, has_sigma);
  std::optional<sArray_5D_t> opt_sB_sc, opt_sSigma2_sc;  // B(iω), Σ''(iω) on the sc_stars slots
  std::optional<sArray_5D_t> opt_sB_wskij, opt_sSigma2_wskij;  // the same on the slots of the stars of the z-subgroup
  std::vector<std::optional<sArray_5D_t>> opt_sv_wskij(n_field);  // v of each solved field direction
  lap("3.2 response arrays, frequency cache setup");

  efield_phase_A1(run, *ws, opt_sB_sc);
  // Σ'' (kernel_x, no ΔW rung) reads no W block cache: free the A1 one
  ws->w_blocks.reset();
  lap("4 phase A1 solve");
  efield_phase_Sigma2(run, *ws, *opt_sB_sc, opt_sSigma2_sc);
  lap("4a phase Σ'' solve");

  // 4b. Hand B(iω) and Σ''(iω) to the stars of the z-subgroup, which the v_z and A2 solves run on
  // Rotate the compact array `from` of the parent-group stars into `to`, the one of the z-subgroup stars
  // Rank-0 time of the allocation, expand_to and free of the two arrays
  double t_reseat[3] = {0, 0, 0}, t_mark = MPI_Wtime();
  auto reseat_phase = [&](int i) { const double now = MPI_Wtime(); t_reseat[i] += now - t_mark; t_mark = now; };
  auto reseat = [&](std::optional<sArray_5D_t>& from, std::optional<sArray_5D_t>& to) {
    if (field_ibz) {
      t_mark = MPI_Wtime();
      to.emplace(math::shm::make_shared_array<Array_view_5D_t>(*mpi, {nw, ns, nk_resp, nb, nb}, /*striped=*/true));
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
  if (field_ibz) {
    // The parent-star arrays are dead: freed before the W operands of the z-subgroup stars and their response arrays
    ws.reset();
    W_builder->pack(*stars, blocks.get(), *W.ops, /*last=*/true);
    W_builder.reset();
    scalar_stars.reset();
    lap("4b.2 W operands of the z-subgroup stars");
    ws.emplace(*mpi, &*stars, k_weight, W, std::move(blocks), ns, nb, nt, has_sigma);
  }
  lap("4b.3 response arrays of the z-subgroup stars");

  efield_phase_v(run, *ws, opt_sv0_skxij, *opt_sB_wskij, opt_sSigma2_wskij, opt_sv_wskij);
  lap("5 phase X solve and terms 2, 3");

  nda::array<ComplexType, 3> Z_el_kab;
  if (options.born_charges) Z_el_kab = nda::zeros<ComplexType>(Z_ion.size(), n_dirs, n_dirs);
  lr_efield_output out;
  efield_phase_A2(run, *ws, opt_sB_wskij, opt_sv_wskij, extra, bare_vertex_mkij, z_sym, Z_el_kab, out);
  W.ops.reset();  // the W operands are not read after phase A2 (with reuse_W the cache keeps them)
  thc.release_dZ_cache();
  lap("7.2 phase A2 solve and stationary hessian");

  finish_efield_results(run.res, out, volume, n_field, field_ibz, field_sym, Z_el_kab, Z_ion, mpi->comm.root());
  lap("8 tensors and Z_E");
  log_efield_diagnostics(run.res, kernel_a, field_ibz, mpi->comm.root());
  lap("9 diagnostics and log");
  // 10. The root writes linear_response_efield/
  run.res.precond_method = precond_name;
  if (mpi->comm.root()) write_efield_results(options.output + ".mbpt.h5", run.res);
  mpi->comm.barrier();
  lap("10 write");
  return out;
}

} // namespace

/**
 * Electronic dielectric tensor ε∞ from eight Q = 0 LR solves (four with field_ibz) on one ground state (note efield_lr.tex, eq:chi2work):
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
 *   thc_symmetry    false; true needs the symmetry-reduced mean field and THC. recompute_W then defaults to true and, unless field_ibz
 *                   is given, the path is chosen here: field_ibz if field_ibz_ineligible_reason and point_group_ineligible_reason
 *                   give no reason against it, else the in-memory full-BZ view of the input with the three field directions (the reason
 *                   is logged). The other conditions of field_ibz (invariant response head, reduction with time reversal, closed pivot
 *                   blocks for the rank grid) abort as with an explicit field_ibz; field_ibz = false selects the view.
 *   field_ibz       false; the field_ibz path itself. If true, h_int and the mean field are the symmetry-reduced (IBZ) ones, built
 *                   with closed pivots (the point group is that of the mean field), and the run is chosen to use their symmetry: only the field
 *                   along ẑ is solved (four solves instead of eight: A1, v_z, Σ'', G^E_z) and the x and y directions follow
 *                   from the point group of the mean field (ε∞ and every field tensor is the isotropic t_zz δ_ab, the Born
 *                   charge of the field e_axis is that of ẑ rotated by the operations with R ẑ = ±e_axis, atoms mapped);
 *                   the solves run on the stars of the spatial subgroup (A1 and Σ'': of the parent group) extended by time
 *                   reversal; the equilibrium W is solved on the parent IBZ q points and, for GW, kept in little-group
 *                   irrep blocks; the forward ΔG of the Π leg is reused by Σ and the W transforms share one node window
 *                   if the layout allows and the memory of the node holds them (lr_driver, lr_scr_coulomb_t). Valid for a
 *                   point group that acts irreducibly on vectors (cubic) and for a response head that is invariant under it
 *                   (div_treatment with the "_closed" suffix, or "gygi_average" or "ignore_g0"; checked for GW, the only method that
 *                   reads the response head). The error against the dense (full-BZ, eight-solve) run is the asymmetry of the LR
 *                   operator under the point group (THC fit). Needs method GW0 or GW, recompute_W = true, reuse_W = false, GCR, a
 *                   mean field reduced with time reversal and symmorphic operations, nspin = npol = 1, an
 *                   in-core THC and no extra phonon modes; an input that fails one of them aborts with the reason before any solve.
 *                   The ε∞ off-diagonal elements are exactly zero, the diagnostics herm_* are those of the 1 x 1 block, niter
 *                   and trace_GE_rel are zero for the directions not solved; the attribute field_from_z (only z solved) is written.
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
 * Requires a full-BZ, npol = 1 mean field (a full_bz_view is one: the IBZ checkpoint is expanded in memory, W recomputed)
 * with the velocity matrix v0 (pw2coqui add_velocity), and a ground state whose self-energy is that of `method` (Σ = 0 for none/Hartree/HF, the GW Σ for GW0 and GW).
 *
 * @return the hessian of all modes, the extra-mode iteration counts, Z_ion and Z^el of the field solves
 */
template<typename eri_t>
lr_efield_output run_lr_efield_calc(eri_t &eri, ptree const& pt, std::optional<lr_extra_static_modes> const& extra,
                                    std::optional<nda::array_const_view<ComplexType, 4>> const& bare_vertex_mkij) {
  return run_lr_efield_thc(eri.corr_eri->get(), pt, extra, bare_vertex_mkij);
}

// run_lr_efield_calc instantiation (THC only, as run_lr_calc)
template lr_efield_output run_lr_efield_calc(mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
                                             ptree const&, std::optional<lr_extra_static_modes> const&,
                                             std::optional<nda::array_const_view<ComplexType, 4>> const&);

} // namespace methods
