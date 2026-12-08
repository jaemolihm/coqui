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
#include "methods/ERI/mb_eri_context.h"
#include "methods/SCF/lr_driver.hpp"
#include "methods/SCF/lr_hessian.hpp"
#include "methods/SCF/lr_run_inputs.hpp"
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

/// The number of field directions x, y, z.
constexpr long n_dirs = 3;

using matrix_t = nda::matrix<ComplexType>;
/// Σ_ij A_ij B_ji = tr[A B], e.g. Σ_mn g(m,n) Δρ(n,m)
inline ComplexType trace_of_product(nda::matrix_const_view<ComplexType> A, nda::matrix_const_view<ComplexType> B) {
  ComplexType t = 0.0;
  const long n = A.extent(0);
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j) t += A(i, j) * B(j, i);
  return t;
}

/// Terms 2 and 3 of chi2, (3, 3) complex, unsymmetrized, with the 1/4 and 1/Ω applied.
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
 * @param sv_wskij     - [INPUT] v_α(iω), α = 0..2 (the total one-body term of the v solves)
 * @param sVE_xwskij   - [OUTPUT] V^E (3, nw_f, ns, nk, nb, nb), overwritten
 *
 * Collective on the node communicator; every node fills its own copy.
 */
void build_efield_lr_source(utils::mpi_context_t<mpi3::communicator>& mpi,
                            sArray_t<Array_view_5D_t> const& sG_wskij, sArray_t<Array_view_5D_t> const& sB_wskij,
                            std::array<sArray_t<Array_view_5D_t> const*, n_dirs> sv_wskij,
                            sArray_t<Array_view_6D_t>& sVE_xwskij) {
  decltype(nda::range::all) all;
  const auto shp = sG_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk = shp[2], nb = shp[3];
  utils::check(sVE_xwskij.shape() == std::array<long, 6>{n_dirs, nw, ns, nk, nb, nb},
               "build_efield_lr_source: V^E must have the shape (3, nw_f, ns, nk, nb, nb) of G(iw).");
  const ComplexType minus_i_half(0.0, -0.5);
  sVE_xwskij.node_sync();
  matrix_t G(nb, nb), B(nb, nb), v(nb, nb), GB(nb, nb), BG(nb, nb), VE(nb, nb);
  for (long nsk = mpi.node_comm.rank(); nsk < nw * ns * nk; nsk += mpi.node_comm.size()) {
    long n = nsk / (ns * nk), is = (nsk / nk) % ns, ik = nsk % nk;
    G = sG_wskij.local()(n, is, ik, all, all);
    B = sB_wskij.local()(n, is, ik, all, all);
    // 1. GB = G·B, BG = B·G
    GB = G * B;
    BG = B * G;
    // 2. V^E_α = -(i/2)(v_α·GB - BG·v_α)
    for (long a = 0; a < n_dirs; ++a) {
      v = sv_wskij[a]->local()(n, is, ik, all, all);
      VE = minus_i_half * (v * GB - BG * v);
      sVE_xwskij.local()(a, n, is, ik, all, all) = VE;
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
 * @param sB_wskij      - [INPUT] B(iω) = S - Σ', same shape
 * @param sDeltaH_wskij - [OUTPUT] 2 B G B (nw_f, ns, nk, nb, nb), the dynamic source of the Σ'' solve, overwritten
 *
 * Collective on the node communicator.
 */
void build_sigma2_lr_source(utils::mpi_context_t<mpi3::communicator>& mpi,
                            sArray_t<Array_view_5D_t> const& sG_wskij, sArray_t<Array_view_5D_t> const& sB_wskij,
                            sArray_t<Array_view_5D_t>& sDeltaH_wskij) {
  decltype(nda::range::all) all;
  const auto shp = sG_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk = shp[2], nb = shp[3];
  utils::check(sB_wskij.shape() == sG_wskij.shape() and sDeltaH_wskij.shape() == sG_wskij.shape(),
               "build_sigma2_lr_source: B(iw) and the source 2BGB must have the shape (nw_f, ns, nk, nb, nb) "
               "of G(iw).");
  sDeltaH_wskij.node_sync();
  matrix_t G(nb, nb), B(nb, nb), BG(nb, nb), BGB(nb, nb);
  for (long nsk = mpi.node_comm.rank(); nsk < nw * ns * nk; nsk += mpi.node_comm.size()) {
    long n = nsk / (ns * nk), is = (nsk / nk) % ns, ik = nsk % nk;
    G = sG_wskij.local()(n, is, ik, all, all);
    B = sB_wskij.local()(n, is, ik, all, all);
    // 1. 2 B G B
    BG = B * G;
    BGB = 2.0 * (BG * B);
    sDeltaH_wskij.local()(n, is, ik, all, all) = BGB;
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
 * @param sv_wskij    - [INPUT] v_α(iω), α = 0..2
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
                                         std::array<sArray_t<Array_view_5D_t> const*, n_dirs> sv_wskij,
                                         sArray_t<Array_view_5D_t> const& sSigma2_wskij,
                                         nda::array<double, 1> const& k_weight, double spin_factor,
                                         double volume) {
  decltype(nda::range::all) all;
  const auto shp = sG_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk = shp[2], nb = shp[3];
  // trace_vGpvGp_wab(n, a, b), trace_Sigma2_wab(n, a, b): the (iω_n) trace of each term, summed over this rank's (s,k)
  nda::array<ComplexType, 3> trace_vGpvGp_wab(nw, n_dirs, n_dirs), trace_Sigma2_wab(nw, n_dirs, n_dirs);
  trace_vGpvGp_wab() = 0.0;
  trace_Sigma2_wab() = 0.0;
  matrix_t G(nb, nb), B(nb, nb), Sigma2(nb, nb), GB(nb, nb), Gp(nb, nb), GSigma2(nb, nb), GSigma2G(nb, nb);
  std::array<matrix_t, n_dirs> v, vGp, GSigma2Gv, Gv;
  for (long a = 0; a < n_dirs; ++a) {
    v[a] = matrix_t(nb, nb);
    vGp[a] = matrix_t(nb, nb);
    GSigma2Gv[a] = matrix_t(nb, nb);
    Gv[a] = matrix_t(nb, nb);
  }
  auto [nsk0, nsk1] = itertools::chunk_range(0, nw * ns * nk, long(mpi.comm.size()), long(mpi.comm.rank()));
  for (long nsk = nsk0; nsk < nsk1; ++nsk) {
    long n = nsk / (ns * nk), is = (nsk / nk) % ns, ik = nsk % nk;
    const double w = spin_factor * k_weight(ik);
    G = sG_wskij.local()(n, is, ik, all, all);
    B = sB_wskij.local()(n, is, ik, all, all);
    Sigma2 = sSigma2_wskij.local()(n, is, ik, all, all);
    // 1. G' = -G B G
    GB = G * B;
    Gp = -1.0 * (GB * G);
    // 2. term 2: vGp_α = v_α G',  trace_vGpvGp_wab += w tr[vGp_a vGp_b] = w tr[v_a G' v_b G']
    // 3. term 3: GSigma2Gv_α = (G Σ'' G) v_α, Gv_β = G v_β,
    //    trace_Sigma2_wab += w tr[GSigma2Gv_a Gv_b] = w tr[Σ'' G v_a G v_b G]
    GSigma2 = G * Sigma2;
    GSigma2G = GSigma2 * G;
    for (long a = 0; a < n_dirs; ++a) {
      v[a] = sv_wskij[a]->local()(n, is, ik, all, all);
      vGp[a] = v[a] * Gp;
      GSigma2Gv[a] = GSigma2G * v[a];
      Gv[a] = G * v[a];
    }
    for (long a = 0; a < n_dirs; ++a)
      for (long b = 0; b < n_dirs; ++b) {
        trace_vGpvGp_wab(n, a, b) += w * trace_of_product(vGp[a], vGp[b]);
        trace_Sigma2_wab(n, a, b) += w * trace_of_product(GSigma2Gv[a], Gv[b]);
      }
  }
  // 4. Σ_{s,k} over the global communicator
  mpi.comm.all_reduce_in_place_n(trace_vGpvGp_wab.data(), trace_vGpvGp_wab.size(), std::plus<>{});
  mpi.comm.all_reduce_in_place_n(trace_Sigma2_wab.data(), trace_Sigma2_wab.size(), std::plus<>{});
  // 5. term = (1/(4Ω)) (1/β) Σ_n trace(iω_n)
  efield_trace_terms terms{nda::array<ComplexType, 2>(n_dirs, n_dirs), nda::array<ComplexType, 2>(n_dirs, n_dirs)};
  nda::array<ComplexType, 2> trace_w(nw, 1);
  for (long a = 0; a < n_dirs; ++a)
    for (long b = 0; b < n_dirs; ++b) {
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
                               sArray_t<Array_view_4D_t> const& sS_skij, double S_norm2) {
  const auto shp = sB_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk = shp[2], nb = shp[3];
  // 1. ‖B - S‖² over (n, s, k, ij), the flattened (n, s, k) striped over the global communicator
  double B_minus_S_norm2 = 0.0;
  auto [nsk0, nsk1] = itertools::chunk_range(0, nw * ns * nk, long(mpi.comm.size()), long(mpi.comm.rank()));
  for (long nsk = nsk0; nsk < nsk1; ++nsk) {
    long n = nsk / (ns * nk), is = (nsk / nk) % ns, ik = nsk % nk;
    for (long i = 0; i < nb; ++i)
      for (long j = 0; j < nb; ++j)
        B_minus_S_norm2 += std::norm(sB_wskij.local()(n, is, ik, i, j) - sS_skij.local()(is, ik, i, j));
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
 *   1. For each mode = 3κ + β: t = Σ_k w_k Σ_mn g(mode,k,m,n) ΔDm(0,k,n,m)
 *   2. Z^el(κ, a, β) = -spin_factor t
 *
 * @param g_mkij         - [INPUT] bare vertex (3 n_atom, nk, nb, nb) of spin 0, a view of the root's copy of g
 * @param sDeltaDm_skij  - [INPUT] ΔDm (ns = 1, nk, nb, nb) of the G^E_a solve
 * @param k_weight       - [INPUT] k-point weights w_k (nk)
 * @param spin_factor    - [INPUT] 2 for spin-unpolarized, non-spinor; 1 otherwise
 * @param a              - [INPUT] field direction of the solve
 * @param Z_el_kab       - [OUTPUT] (n_atom, 3, 3) complex, index (κ, a, β); direction a is set on the root
 */
void add_born_charge_direction(nda::array_const_view<ComplexType, 4> g_mkij,
                               sArray_t<Array_view_4D_t> const& sDeltaDm_skij, nda::array<double, 1> const& k_weight,
                               double spin_factor, long a, nda::array<ComplexType, 3>& Z_el_kab) {
  const long nk = g_mkij.extent(1);
  const long n_atom = Z_el_kab.extent(0);
  auto dm = sDeltaDm_skij.local();
  decltype(nda::range::all) all;
  for (long kappa = 0; kappa < n_atom; ++kappa)
    for (long b = 0; b < 3; ++b) {
      // 1. t = Σ_k w_k Σ_mn g_mn ΔDm_nm
      ComplexType t = 0.0;
      for (long ik = 0; ik < nk; ++ik)
        t += k_weight(ik) * trace_of_product(g_mkij(3 * kappa + b, ik, all, all), dm(0, ik, all, all));
      // 2. Z^el = -spin t
      Z_el_kab(kappa, a, b) = -spin_factor * t;
    }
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

/// Warning level of the run_lr_efield_calc diagnostics (trace_G_half_beta, |κ̄| 4π/|ε∞ - 1|, trace_GE_rel, herm_M): a
/// relative size at which the neglected or violated property would show in ε∞; chosen for the warnings, not derived.
/// trace_G_half_beta is an amplitude, the square root of the thermal occupation, so its 1e-6 is an occupation of ~1e-12.
constexpr double efield_diagnostic_tol = 1e-6;

/// One form of the Born charges (eq:Zforms), index (κ, α, β): field direction α, displacement β.
struct born_charge_form {
  nda::array<double, 3> el, star;  ///< (n_atom, 3, 3) Z^el and Z* = Z_κ δ_αβ + Z^el; empty if the form was not computed
  nda::array<double, 2> sum_rule = nda::zeros<double>(n_dirs, n_dirs);  ///< Σ_κ Z*_κ (3, 3), zero for the exact Z*
};

/**
 * The Born charges of one form from its Z^el: Z*(κ, α, β) = Z_κ δ_αβ + Z^el(κ, α, β) and the sum rule Σ_κ Z*_κ.
 *
 * Called by run_lr_efield_calc once for each form it computed (Z_el, Z_ph_el, Z_sym_el), so that the three share one
 * definition of Z* and of the sum-rule diagnostic.
 *
 * @param Z_el  - [INPUT] (n_atom, 3, 3) Z^el of the form
 * @param Z_ion - [INPUT] (n_atom) ionic valence charges Z_κ
 */
born_charge_form make_born_charge_form(nda::array<double, 3> Z_el, nda::array<double, 1> const& Z_ion) {
  born_charge_form form;
  form.el = std::move(Z_el);
  form.star = nda::zeros<double>(form.el.shape());
  for (long kappa = 0; kappa < form.el.extent(0); ++kappa)
    for (long a = 0; a < n_dirs; ++a)
      for (long b = 0; b < n_dirs; ++b) {
        // 1. Z* = Z_κ δ_αβ + Z^el;  2. sum rule Σ_κ Z*
        form.star(kappa, a, b) = (a == b ? Z_ion(kappa) : 0.0) + form.el(kappa, a, b);
        form.sum_rule(a, b) += form.star(kappa, a, b);
      }
  return form;
}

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
  nda::array<long, 1> niter = nda::zeros<long>(8);  ///< [A1, v_x, v_y, v_z, Σ'', G^E_x, G^E_y, G^E_z]
  // Born charges, written only if born_charges (Z_E) or born_charges_phonon (Z_ph, Z_sym) is set
  born_charge_form Z_E;    ///< Z_el, Z_star, Z_sum_rule: Z^el = -Re H_plain[(κβ), a], field solves contracted with g
  born_charge_form Z_ph;   ///< Z_ph_el = -Re H_plain[a, (κβ)] (phonon solves, source g), Z_ph_star, Z_ph_sum_rule
  born_charge_form Z_sym;  ///< Z_sym_el = -Re H_sym[(κβ), a], Z_sym_star, Z_sym_sum_rule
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
  // The Born charge forms; the datasets of form `tag` are Z_<tag>el, Z_<tag>star, Z_<tag>sum_rule
  const std::array<std::pair<std::string, born_charge_form const*>, 3> forms{
      {{"", &res.Z_E}, {"ph_", &res.Z_ph}, {"sym_", &res.Z_sym}}};
  for (auto const& [tag, form] : forms) {
    if (form->el.size() == 0) continue;  // the form was not computed
    nda::h5_write(grp, fmt::format("Z_{}el", tag), form->el, false);
    nda::h5_write(grp, fmt::format("Z_{}star", tag), form->star, false);
    nda::h5_write(grp, fmt::format("Z_{}sum_rule", tag), form->sum_rule, false);
  }
  if (res.Z_E.el.size() > 0) h5::h5_write(grp, "Z_el_imag_max", res.Z_el_imag_max);
  // 3. The run's settings
  h5::h5_write_attribute(grp, "method", res.method);
  h5::h5_write_attribute(grp, "precond_method", res.precond_method);
  h5::h5_write_attribute(grp, "tol", res.tol);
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
 * Called by Python `run_lr_efield`. Writes <output>.mbpt.h5:linear_response_efield/ (replaced if present).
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
 *   born_charges_phonon  false; implies born_charges. Phase A2 also solves the 3 n_atom phonon modes at Γ (static
 *                   source ΔH0 = g_κβ, no ΔH(iω)) in the same hessian batch as the three field modes (modes 0..2 are
 *                   the fields, 3 + 3κ + β the phonons), and writes the other two forms of eq:Zforms next to Z_el:
 *                   Z_ph_el = -Re H_plain[a, (κβ)] = -Re <V^E_a, δ_κβ G> and Z_sym_el = -Re H_sym[(κβ), a]
 *                   (n_atom, a, β), with Z_ph_star, Z_sym_star (+ Z_κ δ_aβ) and Z_ph_sum_rule, Z_sym_sum_rule (3, 3).
 *                   Z_el (= -Re H_plain[(κβ), a], eq:ZE) is the value eq:Zstar gives. Z_sym converges to Z_el
 *                   for any kernel (a converged solve gives H_sym[(κβ), a] = H_plain[(κβ), a]); its error is
 *                   bilinear in the two solve errors when the kernel is self-adjoint and linear in the field-solve
 *                   error for GW. Z_ph equals Z_el only for a self-adjoint kernel (none, Hartree, HF, GW0), not for
 *                   GW (K^W at Q = 0, issue #141), so Z_ph - Z_el is the measure of the kernel asymmetry. Cost:
 *                   3 n_atom more full-kernel solves and extra Dyson solves, the bare vertex held node-shared
 *                   (with born_charges alone it is on the root only), and the hessian's ΔΣ/ΔG ω stores grow from 3
 *                   to 3 + 3 n_atom modes.
 *                   eps_inf and every other output are unchanged.
 * The kernel, hessian, fix_density and preconditioner keys of run_lr are driven here and rejected if given.
 *
 * Requires a full-BZ, npol = 1 mean field with the velocity matrix v0 (pw2coqui add_velocity), and a ground state
 * whose self-energy is that of `method` (Σ = 0 for none/Hartree/HF, the GW Σ for GW0 and GW).
 */
template<typename eri_t>
void run_lr_efield_calc(eri_t &eri, ptree const& pt) {
  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();
  using sArray_5D_t = math::shm::shared_array<Array_view_5D_t>;
  using sArray_6D_t = math::shm::shared_array<Array_view_6D_t>;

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
  auto born_charges = io::get_value_with_default<bool>(pt, "born_charges", false);
  auto born_charges_phonon = io::get_value_with_default<bool>(pt, "born_charges_phonon", false);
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
  utils::check(!read_hf_div_treatment(*mpi, input_file, input_grp).ends_with("_metal"),
               "run_lr_efield_calc: a '*_metal' hf_div_treatment is not supported, ε∞ needs the gapped treatment.");

  born_charges = born_charges || born_charges_phonon;  // the phonon route also writes Z_el, Z_star, Z_sum_rule
  utils::check(!born_charges || mf->nspin() == 1,
               "run_lr_efield_calc: born_charges needs nspin = 1 (bare e-ph vertex), got {}.", mf->nspin());
  // Ionic charges Z_κ of the Born charges; the read also checks, before any solve, the pseudopotential
  // requirements of the bare vertex (NCPP, vloc_radial/z_valence, diagonal D)
  nda::array<double, 1> Z_ion;
  if (born_charges) Z_ion = hamilt::valence_charges_of_atoms(mpi->comm, mf->filename());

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

  // 2. Unperturbed state: Dyson solver, G(iω), G(τ), Σ(τ), μ; the ground-state diagnostics
  auto state = load_lr_unperturbed_state(*mpi, *mf, ft, h0_source, prefix, input_grp, input_iter, "checkpoint",
                                         init_timer);
  auto& gs_dyson = state.dyson;
  auto& sG_wskij = state.sG_wskij;
  auto const& sS_skij = gs_dyson.sS_skij();
  efield_results res;
  res.method = method;
  res.tol = tol;
  res.trace_G_half_beta = max_trace_G_half_beta(ft, *state.opt_sG_tskij);
  const bool has_sigma_gs = striped_norm2(*mpi, state.sSigma_tskij) > 0.0;  // the checkpoint's ground state carries a GW self-energy
  { auto released = std::move(state.sSigma_tskij); }  // free Σ(τ) of the ground state: nothing below reads it
  utils::check(has_sigma_gs == has_sigma,
               "run_lr_efield_calc: method '{}' needs a ground state {} a self-energy, but the checkpoint {} {}.",
               method, has_sigma ? "with" : "without", input_file,
               has_sigma_gs ? "carries one (use method = 'GW0' or 'GW')" : "has Σ = 0 (use method = 'HF' or lower)");
  app_log(2, "run_lr_efield_calc: method {}, K_a = {{{}}}, K^X = {{{}}}; U = {:.2f} MB, efield arrays ≈ 7U per node "
             "(W: the operands shared by the phases, also the W cache with reuse_W; "
             "lr_driver::lr_setup prints the solver's memory estimate)",
          method, kernel_a.to_string(), kernel_x.to_string(), U_MB);

  // W operands shared by the three phases, loaded as in run_lr_calc: W_c(t,R) for any Σ, W_full(iω) for the ΔW rung of
  // K_a, W_c(iν=0) for the HSEX preconditioner of the phases that have a Σ; G(τ) is read only by a W recompute
  const lr_iter_params iter_params = read_lr_iter_params(pt, /*qp_static_sigma=*/false);
  const bool use_precond = iter_params.alg == "GCR" || iter_params.alg == "damping";  // true unless DIIS, which takes no preconditioner
  if (has_sigma && !use_precond)
    app_log(2, "  - iter_alg DIIS takes no preconditioner: the HSEX preconditioner is dropped");
  const lr_W_needs W_needs{.W_tRPQ = has_sigma, .W_full = kernel_a.sigma_G_dW, .Wc0 = has_sigma && use_precond};
  auto W = load_lr_W(*mpi, thc, ft, input_file, input_grp, pt, W_needs, recompute_W, reuse_W,
                     screened_interaction_file, "checkpoint", &*state.opt_sG_tskij, nullptr, init_timer);
  utils::check(!W.div_treatment.ends_with("_metal"),
               "run_lr_efield_calc: a '*_metal' div_treatment ('{}') is not supported, ε∞ needs the gapped "
               "treatment (note sec:largeDN).", W.div_treatment);
  state.opt_sG_tskij.reset();
  build_lr_W_operands(*mpi, thc, ft, W_needs, W);

  // 3. v0_α into a node-shared (ns, nk, 3, nb, nb) array, read once per node
  auto sv0_skxij = math::shm::make_shared_array<nda::array_view<ComplexType, 5>>(*mpi, {ns, nk, n_dirs, nb, nb});
  if (mpi->node_comm.root()) mf->read_v0(sv0_skxij.local());
  sv0_skxij.node_sync();
  mpi->comm.barrier();

  // Arrays shared by every phase
  auto sDeltaG_tskij = math::shm::make_shared_array<Array_view_5D_t>(*mpi, {nt, ns, nk, nb, nb});
  auto sDeltaDm_skij = math::shm::make_shared_array<Array_view_4D_t>(*mpi, {ns, nk, nb, nb});
  auto sDeltaF_skij = math::shm::make_shared_array<Array_view_4D_t>(*mpi, {ns, nk, nb, nb});
  // Dynamic source 2 B G B of the Σ'' solve of phase X
  auto sDeltaH_wskij = math::shm::make_shared_array<Array_view_5D_t>(*mpi, {nw, ns, nk, nb, nb});
  std::optional<sArray_5D_t> opt_sDeltaSigma;
  if (has_sigma) opt_sDeltaSigma.emplace(math::shm::make_shared_array<Array_view_5D_t>(*mpi, {nt, ns, nk, nb, nb}));
  auto* pDeltaSigma = opt_sDeltaSigma ? &(*opt_sDeltaSigma) : nullptr;

  // The lr_params of one phase; `DeltaH_wskij_source` is a view of its dynamic source (std::nullopt: none), which must
  // stay valid while p is used.
  // W.ops must outlive the lr_driver that p is given to.
  // exclude_hartree_head stays false: at Q = 0 the THC Coulomb has no G = 0 term, so V is already V̄ (lr_hf::build_Uq_PQ).
  auto make_params = [&](lr_kernel_spec const& kernel, opt_const_view_5D_t DeltaH_wskij_source) {
    lr_params p;
    fill_lr_kernel_params(p, kernel, W, iter_params, max_iter, tol, /*fix_density=*/false, /*save_DeltaG=*/false);
    if (DeltaH_wskij_source) p.DeltaH_wskij.emplace(*DeltaH_wskij_source);
    if (kernel.has_sigma() && use_precond) {  // HSEX preconditioner, whose K_pc has the Hartree rung only if the kernel has it
      p.precond_kernel = lr_kernel_spec{.hartree = kernel.hartree, .exchange = true};
      p.precond_hsex = true;
    }
    return p;
  };

  std::optional<sArray_5D_t> opt_sB_wskij, opt_sSigma2_wskij;
  std::array<std::optional<sArray_5D_t>, n_dirs> opt_sv_wskij;

  // 4. Phase A1: G' and B = S + ΔF + ΔΣ(iω), from the response to ΔH0 = S
  {
    lr_driver driver(gs_dyson, q_vec);
    auto p = make_params(kernel_a, /*DeltaH_wskij_source=*/std::nullopt);
    driver.lr_setup(sG_wskij, thc, W.ops.get(), p);
    // 4.1 ΔH0 = S solve, ΔF and ΔΣ(τ) of its final Dyson pass
    res.niter(0) = std::get<0>(driver.lr_solve_one(sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                                   sS_skij.local(), thc, p));
    // 4.2 B(iω) = S + ΔF + τ->ω ΔΣ(τ)
    opt_sB_wskij.emplace(math::shm::make_shared_array<Array_view_5D_t>(*mpi, {nw, ns, nk, nb, nb}));
    lr_total_one_body_perturbation_w(*mpi, ft, sS_skij.local(), sDeltaF_skij, pDeltaSigma, *opt_sB_wskij);
    // 4.3 κ̄ = ΔN[G']/Ω = -ΔN[ΔG]/Ω (G' = -ΔG);  ‖ΔDm‖/‖S‖;  ‖B - S‖/‖S‖ over (iω, s, k).
    //     κ̄ is real: S = S† and every source obeys ΔH(-iω) = ΔH(iω)†, so ΔDm = ΔDm† and Tr[S ΔDm] is real
    res.kappa_bar = -driver.dyson().compute_lr_Nelec(sDeltaDm_skij).real() / volume;
    const double S_norm2 = striped_norm2(*mpi, sS_skij);
    res.DeltaDm_Gp_rel = std::sqrt(striped_norm2(*mpi, sDeltaDm_skij) / S_norm2);
    res.B_minus_S_rel = B_minus_S_relative_norm(*mpi, *opt_sB_wskij, sS_skij, S_norm2);
    mpi->comm.barrier();
  }

  // 5. Phase X: v_α (ΔH0 = v0_α) and Σ'' (source 2 B G B) with K^X, then terms 2 and 3
  {
    lr_driver driver(gs_dyson, q_vec);
    auto p = make_params(kernel_x, /*DeltaH_wskij_source=*/std::nullopt);
    driver.lr_setup(sG_wskij, thc, W.ops.get(), p);
    decltype(nda::range::all) all;
    // 5.1 v_α = ΔH0 + ΔF + ΔΣ(iω) of the solve with ΔH0 = v0_α and no dynamic source
    for (long a = 0; a < n_dirs; ++a) {
      auto v0_a = sv0_skxij.local()(all, all, a, all, all);
      res.niter(1 + a) = std::get<0>(driver.lr_solve_one(sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                                         v0_a, thc, p));
      opt_sv_wskij[a].emplace(math::shm::make_shared_array<Array_view_5D_t>(*mpi, {nw, ns, nk, nb, nb}));
      lr_total_one_body_perturbation_w(*mpi, ft, v0_a, sDeltaF_skij, pDeltaSigma, *opt_sv_wskij[a]);
    }
    // 5.2 Σ'' = ΔF + ΔΣ(iω) of the solve with ΔH0 = 0 and the source 2 B G B
    build_sigma2_lr_source(*mpi, sG_wskij, *opt_sB_wskij, sDeltaH_wskij);
    p.DeltaH_wskij.emplace(sDeltaH_wskij.local());
    res.niter(4) = std::get<0>(driver.lr_solve_one(sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                                   /*DeltaH0_skij=*/std::nullopt, thc, p));
    opt_sSigma2_wskij.emplace(math::shm::make_shared_array<Array_view_5D_t>(*mpi, {nw, ns, nk, nb, nb}));
    lr_total_one_body_perturbation_w(*mpi, ft, /*DeltaH0_skij=*/std::nullopt, sDeltaF_skij, pDeltaSigma,
                                     *opt_sSigma2_wskij);
    res.dkappa_dmu = driver.dyson().compute_lr_Nelec(sDeltaDm_skij).real() / volume;
    // 5.3 Terms 2 and 3, then Σ'' is not needed any more
    res.trace_terms = contract_efield_terms(*mpi, ft, sG_wskij, *opt_sB_wskij,
                                        {&*opt_sv_wskij[0], &*opt_sv_wskij[1], &*opt_sv_wskij[2]},
                                        *opt_sSigma2_wskij, k_weight, spin_factor, volume);
    opt_sSigma2_wskij.reset();
    mpi->comm.barrier();
  }

  // 6. V^E_α = -(i/2)(v_α G B - B G v_α), node-shared and kept through A2; then B and v are not needed any more
  sArray_6D_t sVE_xwskij = math::shm::make_shared_array<Array_view_6D_t>(*mpi, {n_dirs, nw, ns, nk, nb, nb});
  build_efield_lr_source(*mpi, sG_wskij, *opt_sB_wskij, {&*opt_sv_wskij[0], &*opt_sv_wskij[1], &*opt_sv_wskij[2]},
                         sVE_xwskij);
  opt_sB_wskij.reset();
  for (auto& opt_sv : opt_sv_wskij) opt_sv.reset();

  // 7. Phase A2: G^E_α with K_a and the source V^E_α, with the stationary hessian over the three modes
  // Bare ionic vertex g, spin 0 (born_charges needs nspin = 1): the operand of Z_el, read on the root only. With
  // born_charges_phonon it is also the node-shared stack (3 n_atom, 1, nk, nb, nb), whose slices are the ΔH0 of the
  // phonon modes; the complex Z^el (n_atom, 3, 3) is filled by the A2 solves
  decltype(nda::range::all) all;
  nda::array<ComplexType, 3> Z_el_kab;
  if (born_charges) Z_el_kab = nda::zeros<ComplexType>(Z_ion.size(), n_dirs, n_dirs);
  const long n_phonon_modes = born_charges_phonon ? 3 * Z_ion.size() : 0;  // phonon modes of the A2 hessian batch
  const long n_modes = n_dirs + n_phonon_modes;                            // modes 0..2: fields, 3 + 3κ + β: phonons
  {
    std::optional<sArray_5D_t> opt_sg_mskij;
    std::optional<nda::array_const_view<ComplexType, 4>> opt_g_mkij;  // root only, (3 n_atom, nk, nb, nb)
    nda::array<ComplexType, 5> g_root_skij;                            // root only, (ns, 3 n_atom, nk, nb, nb)
    if (born_charges) {
      g_root_skij = orbitals::bare_eph_vertex(*mf, q_vec);
      if (born_charges_phonon) {
        // Using the node-shared stack: ns = 1, so the root's array reshapes to (3 n_atom, 1, nk, nb, nb) without a copy
        std::optional<nda::array<ComplexType, 5>> g_mskij_root;
        if (mpi->comm.root())
          g_mskij_root = nda::reshape(std::move(g_root_skij), std::array<long, 5>{3 * Z_ion.size(), ns, nk, nb, nb});
        opt_sg_mskij.emplace(math::shm::make_shared_from_root_input<ComplexType, 5>(*mpi, g_mskij_root));
        g_mskij_root.reset();
        if (mpi->comm.root()) opt_g_mkij.emplace(opt_sg_mskij->local()(all, 0, nda::ellipsis{}));
      } else if (mpi->comm.root()) {
        // Using the root's array alone
        opt_g_mkij.emplace(g_root_skij(0, nda::ellipsis{}));
      }
    }
    // One source record per mode, used by the mode's solve and by the hessian: field a has ΔH = V^E_a, phonon m
    // ΔH0 = g_m
    std::vector<lr_mode_source> modes(n_modes);
    for (long a = 0; a < n_dirs; ++a) modes[a].DeltaH.emplace(sVE_xwskij.local()(a, all, all, all, all, all));
    for (long m = 0; m < n_phonon_modes; ++m)
      modes[n_dirs + m].DeltaH0.emplace(opt_sg_mskij->local()(m, nda::ellipsis{}));
    lr_driver driver(gs_dyson, q_vec);
    // lr_driver::lr_setup reads only the presence of the dynamic source, here mode 0's
    auto p = make_params(kernel_a, modes[0].DeltaH);
    p.hessian_nmodes = n_modes;
    p.hessian_stationary = true;
    // The hessian stores ΔG of every mode; a phonon solve of a Σ-free kernel has no dynamic source to trigger it
    p.save_DeltaG = born_charges_phonon;
    driver.lr_setup(sG_wskij, thc, W.ops.get(), p);
    lr_hessian_t hessian(mpi, ft, k_weight, spin_factor, n_modes, has_sigma, ns, nk, nb, /*plain_only=*/false,
                         /*has_dynamic_source=*/true);
    const auto S_norm_sk = norm_S_sk(sS_skij);
    // The solve of mode m with the sources of modes[m]; returns its iteration count
    auto solve_mode = [&](long m) {
      if (modes[m].DeltaH) p.DeltaH_wskij.emplace(*modes[m].DeltaH);
      else p.DeltaH_wskij.reset();
      return std::get<0>(driver.lr_solve_one(sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                             modes[m].DeltaH0, thc, p));
    };
    for (long a = 0; a < n_dirs; ++a) {
      // 7.1 The source is V^E_a, ΔH0 = 0
      res.niter(5 + a) = solve_mode(a);
      // 7.2 trace_GE_rel = |ΔN_a| / (spin Σ_{s,k} w_k ‖S_k‖ ‖ΔDm_a,k‖), the Cauchy-Schwarz scale of ΔN = Tr[S ΔDm]
      res.trace_GE_rel(a) = trace_GE_relative(driver.dyson().compute_lr_Nelec(sDeltaDm_skij), sDeltaDm_skij, S_norm_sk,
                                              k_weight, spin_factor);
      // 7.3 Z^el for the field direction a from δρ^E_a = ΔDm
      if (born_charges && mpi->comm.root())
        add_born_charge_direction(*opt_g_mkij, sDeltaDm_skij, k_weight, spin_factor, a, Z_el_kab);
      // 7.4 Store the mode for the hessian
      hessian.store_mode(a, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, &sDeltaG_tskij);
      mpi->comm.barrier();
    }
    // 7.5 Phonon modes 3 + m: static source ΔH0 = g_m, no ΔH(iω); no fix_density, as for the fields
    //     (ΔN ∝ e^{-gap/2T} ≈ 0, as for κ̄)
    for (long m = 0; m < n_phonon_modes; ++m) {
      const long niter_phonon = solve_mode(n_dirs + m);
      app_log(1, "  phonon mode {} (atom {}, direction {}): {} iterations", m, m / 3, m % 3, niter_phonon);
      hessian.store_mode(n_dirs + m, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, &sDeltaG_tskij);
      mpi->comm.barrier();
    }
    // 7.6 H_plain, H_sym from the stored modes
    res.hess = hessian.evaluate(driver.dyson(), sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, &sDeltaG_tskij, modes,
                                /*fix_density=*/false);
    hessian.print_timers();
    mpi->comm.barrier();
    // The bare vertex and the records that view it are not read after phase A2
    opt_g_mkij.reset();
    opt_sg_mskij.reset();
  }

  W.ops.reset();  // the W operands are not read after phase A2 (with reuse_W the cache keeps them)
  thc.release_dZ_cache();

  // The herm_* results are those of the 3 x 3 field block (the full-matrix values of a batch with phonon modes are
  // in the hessian log), so that they do not depend on born_charges_phonon
  res.hess.herm_plain = herm_dev(res.hess.hessian_plain(nda::range(n_dirs), nda::range(n_dirs)));
  res.hess.herm_sym = herm_dev(res.hess.hessian_sym(nda::range(n_dirs), nda::range(n_dirs)));
  res.hess.herm_M = herm_dev(res.hess.M(nda::range(n_dirs), nda::range(n_dirs)));

  // 8. χ̄⁽²⁾ = ½(T + Tᵀ), T = term 1 + term 2 + term 3; ε∞ = δ - 4π Re χ̄⁽²⁾
  nda::array<ComplexType, 2> T(n_dirs, n_dirs);
  auto& eps_inf = res.eps_inf;
  auto& chi2 = res.chi2;
  auto& chi2_GE_sym = res.chi2_GE_sym;
  auto& chi2_GE_plain = res.chi2_GE_plain;
  for (long a = 0; a < n_dirs; ++a)
    for (long b = 0; b < n_dirs; ++b) {
      chi2_GE_sym(a, b) = res.hess.hessian_sym(b, a) / volume;      // <G^E_a, V^E_b> = H[b, a] / Ω
      chi2_GE_plain(a, b) = res.hess.hessian_plain(b, a) / volume;
      T(a, b) = chi2_GE_sym(a, b) + res.trace_terms.chi2_vGpvGp(a, b) + res.trace_terms.chi2_Sigma2(a, b);
    }
  for (long a = 0; a < n_dirs; ++a)
    for (long b = 0; b < n_dirs; ++b) {
      chi2(a, b) = 0.5 * (T(a, b) + T(b, a));
      eps_inf(a, b) = (a == b ? 1.0 : 0.0) - 4.0 * M_PI * chi2(a, b).real();
      res.eps_inf_imag_max = std::max(res.eps_inf_imag_max, 4.0 * M_PI * std::abs(chi2(a, b).imag()));
    }

  // 8b. Z_E: Z^el(κ, α, β) = Re Z_el_kab(κ, α, β); the sum rule Σ_κ Z*_κ = 0 is a diagnostic
  if (born_charges) {
    nda::array<double, 3> Z_el = nda::zeros<double>(Z_ion.size(), n_dirs, n_dirs);
    for (long kappa = 0; kappa < Z_ion.size(); ++kappa)
      for (long a = 0; a < n_dirs; ++a)
        for (long b = 0; b < n_dirs; ++b) {
          Z_el(kappa, a, b) = Z_el_kab(kappa, a, b).real();
          res.Z_el_imag_max = std::max(res.Z_el_imag_max, std::abs(Z_el_kab(kappa, a, b).imag()));
        }
    res.Z_E = make_born_charge_form(std::move(Z_el), Z_ion);
  }

  // 8c. Z_ph^el(κ, a, β) = -Re H_plain[a, 3+3κ+β], Z_sym^el(κ, a, β) = -Re H_sym[3+3κ+β, a] (the hessian omits the 1/Ω
  //     of the pairing, as Z_el); Z_E = -Re H_plain[3+3κ+β, a] is checked against Z_el
  double Z_E_identity_max = 0.0, Z_ph_imag_max = 0.0, Z_sym_imag_max = 0.0;
  if (born_charges_phonon) {
    nda::array<double, 3> Z_ph_el = nda::zeros<double>(Z_ion.size(), n_dirs, n_dirs);
    nda::array<double, 3> Z_sym_el = nda::zeros<double>(Z_ion.size(), n_dirs, n_dirs);
    for (long kappa = 0; kappa < Z_ion.size(); ++kappa)
      for (long a = 0; a < n_dirs; ++a)
        for (long b = 0; b < n_dirs; ++b) {
          const long mode = n_dirs + 3 * kappa + b;
          const ComplexType Z_ph = -res.hess.hessian_plain(a, mode), Z_sym = -res.hess.hessian_sym(mode, a);
          Z_ph_el(kappa, a, b) = Z_ph.real();
          Z_sym_el(kappa, a, b) = Z_sym.real();
          Z_E_identity_max = std::max(Z_E_identity_max,
                                      std::abs(res.Z_E.el(kappa, a, b) + res.hess.hessian_plain(mode, a).real()));
          Z_ph_imag_max = std::max(Z_ph_imag_max, std::abs(Z_ph.imag()));
          Z_sym_imag_max = std::max(Z_sym_imag_max, std::abs(Z_sym.imag()));
        }
    res.Z_ph = make_born_charge_form(std::move(Z_ph_el), Z_ion);
    res.Z_sym = make_born_charge_form(std::move(Z_sym_el), Z_ion);
  }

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
    for (long kappa = 0; kappa < res.Z_E.star.extent(0); ++kappa)
      app_log(1, "  Z* atom {} (xx, yy, zz) = {:.6f}  {:.6f}  {:.6f}", kappa, res.Z_E.star(kappa, 0, 0),
              res.Z_E.star(kappa, 1, 1), res.Z_E.star(kappa, 2, 2));
    double sum_rule_max = 0.0;
    for (double z : res.Z_E.sum_rule) sum_rule_max = std::max(sum_rule_max, std::abs(z));
    app_log(1, "  sum rule max|Σ_κ Z*| = {:.2e}, max|Im Z^el| = {:.2e}", sum_rule_max, res.Z_el_imag_max);
  }
  if (born_charges_phonon && mpi->comm.root()) {
    for (long kappa = 0; kappa < res.Z_ph.star.extent(0); ++kappa) {
      app_log(1, "  Z_ph* atom {} (xx, yy, zz) = {:.6f}  {:.6f}  {:.6f}", kappa, res.Z_ph.star(kappa, 0, 0),
              res.Z_ph.star(kappa, 1, 1), res.Z_ph.star(kappa, 2, 2));
      app_log(1, "  Z_sym* atom {} (xx, yy, zz) = {:.6f}  {:.6f}  {:.6f}", kappa, res.Z_sym.star(kappa, 0, 0),
              res.Z_sym.star(kappa, 1, 1), res.Z_sym.star(kappa, 2, 2));
    }
    double ph_sum_max = 0.0, sym_sum_max = 0.0;
    for (double z : res.Z_ph.sum_rule) ph_sum_max = std::max(ph_sum_max, std::abs(z));
    for (double z : res.Z_sym.sum_rule) sym_sum_max = std::max(sym_sum_max, std::abs(z));
    app_log(1, "  sum rule max|Σ_κ Z_ph*| = {:.2e}, max|Σ_κ Z_sym*| = {:.2e}; max|Im Z_ph^el| = {:.2e}, "
               "max|Im Z_sym^el| = {:.2e}; max|Z_el + Re H_plain[(κβ), a]| = {:.2e}", ph_sum_max, sym_sum_max,
            Z_ph_imag_max, Z_sym_imag_max, Z_E_identity_max);
  }

  // 10. The root writes linear_response_efield/
  res.precond_method = has_sigma && use_precond ? "HSEX" : "none";
  if (mpi->comm.root()) write_efield_results(output + ".mbpt.h5", res);
  mpi->comm.barrier();
}

// run_lr_efield_calc instantiation (THC only, as run_lr_calc)
template void run_lr_efield_calc(mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&, ptree const&);

} // namespace methods
