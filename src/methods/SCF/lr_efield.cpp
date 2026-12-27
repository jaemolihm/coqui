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
#include "methods/SCF/lr_efield.hpp"
#include "methods/SCF/lr_hessian.hpp"
#include "methods/SCF/lr_partners.hpp"
#include "methods/SCF/lr_run_inputs.hpp"
#include "methods/SCF/lr_star_W.hpp"
#include "methods/SCF/lr_dyson.hpp"
#include "methods/SCF/simple_dyson.h"
#include "methods/tools/chkpt_utils.h"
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
 * ΔH(iω) of that direction's G^E_α solve of phase A2. With v_α of the source φ_α = Σ_a p_a v0_a (complex p_a on
 * partners), V^E_α(-iω)† is the V^E built from the v of the source conj(p); so V^E_α(-iω) = V^E_α(iω)† only for a real φ_α.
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

/// trace_GE_rel is a charge response that only the LR solve leaves, so that its warning level is this times the LR tol:
/// measured trace_GE_rel / tol is 2e-4 at tol 1e-2 and 1e-5 and 7e-4 at tol 1e-8 (wurtzite AlN, along the polar axis).
constexpr double trace_GE_rel_per_tol = 1e-2;

/// Warning level of the run_lr_efield_calc diagnostics (trace_G_half_beta, |κ̄| 4π/|ε∞ - 1|, herm_M): a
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
  /// [A1, v_x, v_y, v_z, Σ'', G^E_x, G^E_y, G^E_z]; for a direction, the largest count of the partners that enter it
  nda::array<long, 1> niter = nda::zeros<long>(8);
  /// the field was solved on irrep partners; the h5 attribute "perturbation_symmetry"
  bool perturbation_symmetry = false;
  // Born charges, written only if born_charges is set
  born_charge_form Z_E;    ///< Z_el, Z_star, Z_sum_rule: Z^el = -Re H_plain[(κβ), a], field solves contracted with g
  double Z_el_imag_max = 0.0;  ///< max |Im Z^el| of the complex trace of Z_E
  double Z_sym_defect = 0.0;   ///< on partners: the largest vertex_trace_defect of a partner, the check of the atom maps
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
    if (res.perturbation_symmetry) h5::h5_write(grp, "Z_sym_defect", res.Z_sym_defect);
  }
  // 3. The run's settings
  h5::h5_write_attribute(grp, "method", res.method);
  h5::h5_write_attribute(grp, "precond_method", res.precond_method);
  h5::h5_write_attribute(grp, "tol", res.tol);
  h5::h5_write_attribute(grp, "perturbation_symmetry", long(res.perturbation_symmetry));
  app_log(2, "  - linear_response_efield/ written to {}", out_file);
}

/// The input of run_lr_efield_calc, as given; parse_efield_options checks what needs no mean field
struct efield_options {
  std::string prefix, output, input_grp, h0_source, method, screened_interaction_file, response_div_treatment;
  long input_iter = -1;
  int max_iter = 50;
  double tol = 1e-8;
  bool reuse_W = false, thc_symmetry = false, recompute_W = false, born_charges = false;
  std::optional<bool> perturbation_symmetry;  ///< unset: run_lr_efield_calc chooses it under thc_symmetry
};

/// Reads and checks the input keys of run_lr_efield_calc (listed there); called once, by run_lr_efield_calc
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
  if (io::check_child_exists(pt, "perturbation_symmetry"))
    o.perturbation_symmetry = io::get_value<bool>(pt, "perturbation_symmetry", err + "perturbation_symmetry");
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
  // Not options: perturbation_symmetry chooses the path and its settings
  for (auto key : {"field_from_z", "field_time_reversal", "w_irrep_blocks", "field_shared_w", "field_forward_cache_gib",
                   "field_symmetry_diagnostics", "parent_h_int"})
    utils::check(!io::check_child_exists(pt, key),
                 "run_lr_efield_calc: '{}' is not an option; perturbation_symmetry=True selects the symmetry-reduced path "
                 "and chooses its settings.", key);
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
  app_log(2, "perturbation_symmetry: {} relative L2 {:.3e}", label, err);
  utils::check(err < 1e-8, "perturbation_symmetry: {} violates spatial or time-reversal symmetry (relative L2 {:.3e})", label, err);
}

/// The values of one irrep between the first partners of its copies
struct efield_blocks {
  lr_hessian_result_t hess;                             ///< (n_copy, n_copy), stationary columns: the leading ones
  nda::array<ComplexType, 2> chi2_vGpvGp, chi2_Sigma2;  ///< terms 2 and 3, with the 1/4 and 1/Ω; zero for a phonon copy
};

/// The copies of irrep r that are field partners; they come first, the others are phonon (extra) modes
long n_field_copies(lr_partner_set const& set, long r) {
  long n = 0;
  for (long alpha = 0; alpha < set.irreps[r].partner.extent(0); ++alpha)
    n += set.enters(r, alpha, 0) || set.enters(r, alpha, 1) || set.enters(r, alpha, 2);
  return n;
}

/// What the A2 solves of the Born charges read and accumulate
struct efield_born {
  nda::array<ComplexType, 3> D_ph;      ///< (n_g, 3 n_atom, 3 n_atom), the displacements under the operations of the group
  std::optional<nda::array_const_view<ComplexType, 4>> g_mkij;  ///< root only: the bare vertex at the slots of the running star set
  nda::array<ComplexType, 3> Z_el_kab;  ///< root only: (n_atom, a, β), summed over the partners
  double defect = 0.0;                  ///< root only: the largest vertex_trace_defect of a partner
};

/// What the phases of the E-field share, set up by run_lr_efield_calc before the first of them
struct efield_run {
  std::decay_t<decltype(std::declval<thc_reader_t&>().mpi())> mpi;
  thc_reader_t& thc;
  mf::MF& mf;
  imag_axes_ft::IAFT const& ft;
  lr_unperturbed_state& state;
  lr_W_inputs const& W;            ///< W.ops is that of the star set of the running phase
  efield_stage_timer& lap;
  lr_partner_set const& set;       ///< the partners of the velocity matrix; trivial_partners(3) on every k
  sArray_5D_t const& V_mskij;      ///< v0 (3, ns, nk, nb, nb), released after the last phase X
  lr_params settings;              ///< what the solves of all phases share
  lr_kernel_spec kernel_a, kernel_x;
  bool use_precond = false;
  nda::array<double, 1> q_vec = {0.0, 0.0, 0.0};
  double spin_factor = 2.0;
  efield_results res;
  std::vector<lr_phase> phases{};  ///< the K_a solves of the running and later star sets, for the estimate of a K_a driver
  bool output_node = false;        ///< true on the ranks of the node of the global root
  bool keep_responses = false;     ///< true where the phonon partner responses are kept for the per-mode output
  std::vector<lr_partner_irrep_output_t> phonon_outputs{};  ///< irreps cut to their phonon copies and modes
  double kept_bytes = 0.0;

  /// The lr_params of a phase with `kernel` on the workspace `ws`; `character` is that of its source (unused without
  /// stars). exclude_hartree_head stays false: at Q = 0 the THC Coulomb has no G = 0 term, so V is already V̄.
  lr_params params(lr_slot_workspace const& ws, lr_kernel_spec const& kernel, star_character const& character) const {
    lr_params p = ws.make_params(settings, kernel, character);
    add_preconditioner(p);
    return p;
  }

  /// The HSEX preconditioner of a phase with p.kernel; K_pc has the Hartree rung only if the kernel has it
  void add_preconditioner(lr_params& p) const {
    if (p.kernel.has_sigma() && use_precond) {
      p.precond_kernel = lr_kernel_spec{.hartree = p.kernel.hartree, .exchange = true};
      p.precond_hsex = true;
    }
  }

  /// The hessian and dynamic-source settings of the A2 solves of an irrep with n_field field and n_phonon phonon copies
  static void set_A2_batch(lr_params& p, long n_field, long n_phonon) {
    p.hessian_nmodes = n_field + n_phonon;
    p.nmodes_dynamic_source = n_field;  // the field copies have ΔH(iω) = V^E_α, the phonon copies have none
    p.dynamic_source_gathered = true;  // the field modes share one node-shared array
    p.hessian_stationary = true;
    // The hessian stores ΔG of every mode; a phonon solve of a Σ-free kernel has no dynamic source to trigger it
    p.save_DeltaG = n_phonon > 0;
  }

  /// Writes the solve of extra mode m, held by `ws`, to linear_response/mode{m+1} of the output, in the layout of run_lr;
  /// the first call deletes the results of earlier runs if asked. Called by phase_A2 right after that solve. Collective.
  void dump_extra_mode(lr_extra_static_modes const& extra, lr_slot_workspace& ws, long m, long niter) const {
    log_extra_mode(m, niter);
    auto const& output = extra.output;
    if (m == 0 && output.replace_lr_results) chkpt::drop_lr_result_groups(mpi->comm, output.output, ft);
    const math::shm::shared_array<Array_view_5D_t>* no_DeltaSigma2 = nullptr;  // no split-term ΔΣ
    const math::shm::shared_array<Array_view_4D_t>* no_DeltaVcorr = nullptr;   // no IBC correction
    chkpt::dump_lr(mpi->comm, output.output + ".mbpt.h5", q_vec, ws.sDeltaG_tskij, ws.sDeltaDm_skij, ws.sDeltaF_skij,
                   ws.Sigma(), ComplexType(0.0), niter, kernel_a.hartree, kernel_a.exchange, no_DeltaSigma2, no_DeltaVcorr,
                   std::optional<long>(m + 1), extra.save_DeltaG, output.nbnd_save,
                   kernel_a.sigma_G_dW ? "full" : kernel_a.sigma_dG_W ? "fixed_W" : "none",
                   precond_label(), std::nullopt,
                   /*exclude_hartree_head=*/false, output.save_response);
  }

  /**
   * The per-mode datasets of the extra modes from the partner solves, the counterpart of dump_extra_mode on every k.
   * Called by run_lr_efield_calc after the last solve, with the response arrays and W released. Collective.
   *
   * @param niter - [INPUT] iterations of each extra mode, the largest of the partners that enter it
   */
  void write_extra_partner_modes(lr_extra_static_modes const& extra, nda::array<long, 1> const& niter, long nk, long nb) const {
    const long n_extra = niter.size();
    for (long m = 0; m < n_extra; ++m) log_extra_mode(m, niter(m));
    app_log(2, "run_lr_efield_calc: phonon partner responses kept on the root's node: {:.3f} GiB", kept_bytes / double(1L << 30));
    auto options = extra.output;
    options.precond_method = precond_label();
    if (options.replace_lr_results) chkpt::drop_lr_result_groups(mpi->comm, options.output, ft);
    auto p = settings;
    p.kernel = kernel_a;
    p.save_DeltaG = extra.save_DeltaG;
    if (output_node)
      write_partner_modes(*mpi, q_vec, phonon_outputs, niter, nda::zeros<ComplexType>(n_extra), p, options,
                          {mf.nspin(), nk, nb, ft.nt_f()});
    mpi->comm.barrier();
  }

  static void log_extra_mode(long m, long niter) {
    app_log(1, "  phonon mode {} (atom {}, direction {}): {} iterations", m, m / 3, m % 3, niter);
  }
  /// The precond_method that the outputs record
  std::string precond_label() const { return res.precond_method != "none" ? res.precond_method : std::string(); }

  /// The phases, called by run_lr_efield_calc in this order (see the definitions)
  void phase_A1(std::optional<lr_driver>& driver_a, lr_slot_workspace& ws, std::optional<sArray_5D_t>& opt_sB);
  void phase_Sigma2(lr_slot_workspace& ws, sArray_5D_t const& sB_wskij, std::optional<sArray_5D_t>& opt_sSigma2);
  void phase_v(lr_slot_workspace& ws, std::vector<long> const& irreps, sArray_5D_t const* sB_wskij,
               sArray_5D_t const* sSigma2_wskij, std::vector<std::vector<std::optional<sArray_5D_t>>>& opt_sv,
               std::vector<efield_blocks>& blocks);
  void phase_A2(std::optional<lr_driver>& driver_a, lr_slot_workspace& ws, long r, std::optional<sArray_5D_t>* opt_sB_release,
                sArray_5D_t const* sB_wskij, std::vector<std::optional<sArray_5D_t>>& opt_sv,
                std::optional<lr_extra_static_modes> const& extra, efield_born* born, efield_blocks& blocks,
                lr_efield_output& out);
};

/**
 * Phase A1 of the E-field: G' and B = S + ΔF + ΔΣ(iω) from the response to ΔH0 = S, on the slots of `ws` (the stars of the
 * group of the partners, or every k), with the diagnostics κ̄, ‖ΔDm‖/‖S‖ and ‖B - S‖/‖S‖. Called first by
 * run_lr_efield_calc; B(iω) is the operand of the later phases. The K_a driver set up here stays in `driver_a` for the A2
 * solves of this star set.
 */
void efield_run::phase_A1(std::optional<lr_driver>& driver_a, lr_slot_workspace& ws, std::optional<sArray_5D_t>& opt_sB) {
  const star_character scalar_character = ws.stars ? ws.stars->invariant_character() : star_character{};
  driver_a.emplace(state.dyson, q_vec);
  auto p = params(ws, kernel_a, scalar_character);
  const auto& sS_skij = state.dyson.sS_skij();
  driver_a->lr_setup(state.sG_wskij, thc, W.ops.get(), p, phases);
  // 4.1 ΔH0 = S solve, ΔF and ΔΣ of its final Dyson pass
  std::optional<math::shm::shared_array<Array_view_4D_t>> sS_slots;  // S at the representatives of the stars
  opt_const_view_4D_t S_h0 = sS_skij.local();  // ΔH0 = S on the slots of the solve: every k, or the representatives
  if (ws.stars) {
    auto const& reps = ws.stars->k.representatives;
    const long ns = sS_skij.shape()[0], nr = reps.size();
    sS_slots.emplace(ws.make_4D());
    sS_slots->node_sync();
    for (long i = mpi->node_comm.rank(); i < ns * nr; i += mpi->node_comm.size())
      sS_slots->local()(i / nr, i % nr, nda::ellipsis{}) = sS_skij.local()(i / nr, reps[i % nr], nda::ellipsis{});
    sS_slots->node_sync();
    S_h0.emplace(sS_slots->local());
  }
  res.niter(0) = std::get<0>(driver_a->lr_solve_one(ws.sDeltaG_tskij, ws.sDeltaDm_skij, ws.sDeltaF_skij, ws.Sigma(),
                                                    S_h0, thc, p));
  // 4.2 B(iω) = S + ΔF + τ->ω ΔΣ(τ)
  opt_sB.emplace(ws.make_5D(ft.nw_f()));
  lr_total_one_body_perturbation_w(*mpi, ft, S_h0, ws.sDeltaF_skij, ws.Sigma(), *opt_sB);
  // 4.3 κ̄ = ΔN[G']/Ω = -ΔN[ΔG]/Ω (G' = -ΔG);  ‖ΔDm‖/‖S‖;  ‖B - S‖/‖S‖ over (iω, s, k).
  //     κ̄ is real: the source of this solve is ΔH0 = S = S† without a ΔH(iω), so ΔDm = ΔDm† and Tr[S ΔDm] is real
  res.kappa_bar = -driver_a->dyson().compute_lr_Nelec(ws.sDeltaDm_skij).real() / mf.volume();
  const double S_norm2 = striped_norm2(*mpi, sS_skij);
  res.DeltaDm_Gp_rel = std::sqrt(striped_norm2(*mpi, ws.sDeltaDm_skij, ws.stars) / S_norm2);
  res.B_minus_S_rel = B_minus_S_relative_norm(*mpi, *opt_sB, sS_skij, S_norm2, ws.stars);
  mpi->comm.barrier();
}

/**
 * Phase Σ'' of the E-field: Σ''(iω) = ΔF + ΔΣ(iω) of the solve with ΔH0 = 0, the source 2 B G B and K^X, on the slots of
 * `ws` (those of phase A1). Called by run_lr_efield_calc after phase_A1; term 3 of χ̄ contracts Σ''.
 */
void efield_run::phase_Sigma2(lr_slot_workspace& ws, sArray_5D_t const& sB_wskij,
                              std::optional<sArray_5D_t>& opt_sSigma2) {
  const star_character scalar_character = ws.stars ? ws.stars->invariant_character() : star_character{};
  lr_driver driver(state.dyson, q_vec);
  auto p = params(ws, kernel_x, scalar_character);
  driver.lr_setup(state.sG_wskij, thc, W.ops.get(), p);
  // 4a.1 The source 2 B G B
  opt_sSigma2.emplace(ws.make_5D(ft.nw_f()));
  build_sigma2_lr_source(*mpi, state.sG_wskij, sB_wskij, *opt_sSigma2, ws.stars, settings.ibz_G_map);
  p.DeltaH_wskij.emplace(opt_sSigma2->local());
  // 4a.2 Σ'' = ΔF + ΔΣ(iω) of the solve with ΔH0 = 0
  res.niter(4) = std::get<0>(driver.lr_solve_one(ws.sDeltaG_tskij, ws.sDeltaDm_skij, ws.sDeltaF_skij, ws.Sigma(),
                                                 /*DeltaH0_skij=*/std::nullopt, thc, p));
  // The solve has finished reading 2 B G B. Drop the view before overwriting the source with Σ''(iω).
  p.DeltaH_wskij.reset();
  lr_total_one_body_perturbation_w(*mpi, ft, /*DeltaH0_skij=*/std::nullopt, ws.sDeltaF_skij, ws.Sigma(), *opt_sSigma2);
  res.dkappa_dmu = driver.dyson().compute_lr_Nelec(ws.sDeltaDm_skij).real() / mf.volume();
  mpi->comm.barrier();
}

/**
 * Phase X of the E-field on one star set: for every field copy α of every irrep of `irreps`, v_α = ΔH0 + ΔF + ΔΣ(iω) of the
 * solve with ΔH0 = φ_α, the partner of the velocity matrix, and K^X; then terms 2 and 3 of χ̄ between the field copies of
 * each irrep. φ_α is odd under the transpose (η = -1). Without stars (trivial_partners) φ_α is v0 of direction α.
 * Called by run_lr_efield_calc.
 */
void efield_run::phase_v(lr_slot_workspace& ws, std::vector<long> const& irreps, sArray_5D_t const* sB_wskij,
                         sArray_5D_t const* sSigma2_wskij, std::vector<std::vector<std::optional<sArray_5D_t>>>& opt_sv,
                         std::vector<efield_blocks>& blocks) {
  auto* pDeltaSigma = ws.Sigma();
  const long nw = ft.nw_f();
  decltype(nda::range::all) all;
  lr_driver driver(state.dyson, q_vec);
  auto p = params(ws, kernel_x, ws.stars ? ws.stars->invariant_character() : star_character{});  // p.character is set per partner
  driver.lr_setup(state.sG_wskij, thc, W.ops.get(), p);
  std::optional<math::shm::shared_array<Array_view_4D_t>> source;
  if (ws.stars) source.emplace(ws.make_4D());
  const nda::array<double, 2> kpts(mf.kpts_crystal());
  long partner = 0;
  for (long r : irreps) {
    const long n_copy = set.irreps[r].partner.extent(0), n_field = n_field_copies(set, r);
    blocks[r].chi2_vGpvGp = nda::zeros<ComplexType>(n_copy, n_copy);
    blocks[r].chi2_Sigma2 = nda::zeros<ComplexType>(n_copy, n_copy);
    if (n_field == 0) continue;  // phonon copies only
    for (long alpha = 0; alpha < n_field; ++alpha) {
      // 5.1 ΔH0 = φ_α on the slots of the solve
      opt_const_view_4D_t v0_h0;
      if (ws.stars) {
        const auto error = partner_source(*mpi, set, r, set.irreps[r].partner(alpha, nda::range(n_dirs)), -1, *ws.stars,
                                          V_mskij.local(), *source);
        log_source_symmetry_error(error, ++partner, "the velocity matrix", kpts);
        v0_h0.emplace(source->local());
        p.character = {set.irreps[r].chi, -1};
      } else {
        v0_h0.emplace(V_mskij.local()(alpha, nda::ellipsis{}));
      }
      p.tol = set.partner_tol(settings.tol, r, alpha);
      // 5.2 v_α = ΔH0 + ΔF + ΔΣ(iω)
      const long niter = std::get<0>(driver.lr_solve_one(ws.sDeltaG_tskij, ws.sDeltaDm_skij, ws.sDeltaF_skij, pDeltaSigma,
                                                         v0_h0, thc, p));
      for (long a = 0; a < n_dirs; ++a)
        if (set.enters(r, alpha, a)) res.niter(1 + a) = std::max(res.niter(1 + a), niter);
      opt_sv[r][alpha].emplace(ws.make_5D(nw));
      lr_total_one_body_perturbation_w(*mpi, ft, v0_h0, ws.sDeltaF_skij, pDeltaSigma, *opt_sv[r][alpha]);
    }
    // 5.3 Terms 2 and 3 between the field copies
    std::vector<sArray_5D_t const*> sv_ptrs;
    for (auto const& sv : opt_sv[r]) sv_ptrs.push_back(&*sv);
    auto terms = contract_efield_terms(*mpi, ft, state.sG_wskij, *sB_wskij, sv_ptrs, *sSigma2_wskij, ws.k_weight,
                                       spin_factor, mf.volume(), ws.stars, settings.ibz_G_map);
    blocks[r].chi2_vGpvGp(nda::range(n_field), nda::range(n_field)) = terms.chi2_vGpvGp;
    blocks[r].chi2_Sigma2(nda::range(n_field), nda::range(n_field)) = terms.chi2_Sigma2;
  }
  mpi->comm.barrier();
}

/**
 * Phase A2 of the E-field for irrep r. Its field copies come first: builds V^E_α of each from v_α and B and solves G^E_α
 * with K_a, the character χ of the irrep (even under the transpose) and the source V^E_α. Then its phonon copies (the
 * extra modes of run_phonon), with the static source of the partner. Evaluates the hessian of all copies into `blocks`.
 * With born_charges each field ΔDm_α adds its part of Z^el (add_partner_born_charge). Called by run_lr_efield_calc for
 * every irrep of a star set, after phase_v of that set.
 *
 * @param driver_a       - [IN/OUT] the K_a driver of the star set; set up here if phase A1 did not
 * @param opt_sB_release - [IN/OUT] the array holding B if this is its last use (freed after the V^E), else nullptr
 * @param sB_wskij       - [INPUT] B on the slots; nullptr if the irrep has no field copy
 */
void efield_run::phase_A2(std::optional<lr_driver>& driver_a, lr_slot_workspace& ws, long r,
                          std::optional<sArray_5D_t>* opt_sB_release, sArray_5D_t const* sB_wskij,
                          std::vector<std::optional<sArray_5D_t>>& opt_sv, std::optional<lr_extra_static_modes> const& extra,
                          efield_born* born, efield_blocks& blocks, lr_efield_output& out) {
  auto& sDeltaDm_skij = ws.sDeltaDm_skij;
  auto& sDeltaF_skij = ws.sDeltaF_skij;
  auto& sDeltaG_tskij = ws.sDeltaG_tskij;
  auto* pDeltaSigma = ws.Sigma();
  const long nw = ft.nw_f(), ns = mf.nspin(), nb = mf.nbnd();
  auto const& irrep = set.irreps[r];
  const long n_copy = irrep.partner.extent(0), n_field = n_field_copies(set, r), n_phonon = n_copy - n_field;
  const bool has_sigma = kernel_a.has_sigma();
  const star_character character = ws.stars ? star_character{irrep.chi, 1} : star_character{};
  const bool phonon_stationary = n_phonon > 0 && extra->stationary_hessian;  // true: stationary phonon columns too
  // 6. V^E_α = -(i/2)(v_α G B - B G v_α). The hessian keeps them as striped slices; one node-shared array holds the one
  // in use, gathered once for its solve and once for the hessian evaluation
  lr_hessian_t hessian(mpi, ft, ws.k_weight, spin_factor, n_copy, has_sigma, ns, ws.n_slot, nb,
                       /*plain_only=*/n_field == 0 && !phonon_stationary, /*has_dynamic_source=*/n_field > 0);
  std::optional<sArray_5D_t> sVE_wskij;
  if (n_field > 0) sVE_wskij.emplace(ws.make_5D(nw));
  for (long alpha = 0; alpha < n_field; ++alpha) {
    build_efield_lr_source(*mpi, state.sG_wskij, *sB_wskij, *opt_sv[alpha], *sVE_wskij, ws.stars, settings.ibz_G_map);
    hessian.store_source(alpha, sVE_wskij->local());
    opt_sv[alpha].reset();  // then v is not needed any more
  }
  if (opt_sB_release) opt_sB_release->reset();
  lap("6 V^E");
  // 7. The solves with K_a and the stationary hessian over the copies
  // One source record per copy, used by its solve and by the hessian: a field copy has ΔH = V^E_α, a phonon copy
  // ΔH0 = the partner of the bare vertex (on every k: slice m of the stack)
  std::vector<lr_mode_source> modes(n_copy);
  for (long alpha = 0; alpha < n_field; ++alpha) modes[alpha].DeltaH = &*sVE_wskij;
  std::vector<math::shm::shared_array<Array_view_4D_t>> sources;
  const nda::array<double, 2> kpts(mf.kpts_crystal());
  for (long alpha = n_field; alpha < n_copy; ++alpha) {
    auto const& g_mskij = *extra->DeltaH0_mskij;
    if (ws.stars) {
      sources.emplace_back(ws.make_4D());
      const auto error = partner_source(*mpi, set, r, irrep.partner(alpha, nda::range(n_dirs, irrep.partner.extent(1))), 1,
                                        *ws.stars, g_mskij.local(), sources.back());
      log_source_symmetry_error(error, alpha - n_field + 1, "the bare phonon vertex", kpts);
      modes[alpha].DeltaH0.emplace(sources.back().local());
    } else {
      modes[alpha].DeltaH0.emplace(g_mskij.local()(alpha - n_field, nda::ellipsis{}));
    }
  }
  // the rotation of the partner responses into the user modes, built while the stars of this set exist
  const bool keep = ws.stars && n_phonon > 0 && keep_responses;
  if (keep) {
    const auto copies = nda::range(n_field, n_copy), phonons = nda::range(n_dirs, irrep.partner.extent(1));
    auto phonon_irrep = irrep;
    phonon_irrep.partner = nda::array<ComplexType, 2>(irrep.partner(copies, phonons));
    phonon_irrep.C = nda::array<ComplexType, 3>(irrep.C(copies, nda::range::all, phonons));
    phonon_outputs.push_back({std::move(phonon_irrep), make_partner_rotation(set, r, *ws.stars, mpi->node_comm), {}});
    kept_bytes += phonon_outputs.back().rotation.bytes();
  }
  const bool set_up = driver_a.has_value();
  if (!set_up) driver_a.emplace(state.dyson, q_vec);
  auto p = params(ws, kernel_a, character);
  set_A2_batch(p, n_field, n_phonon);
  if (n_field > 0) p.DeltaH_wskij.emplace(sVE_wskij->local());
  // lr_driver::lr_setup reads only the presence of the dynamic source, here mode 0's
  if (!set_up) driver_a->lr_setup(state.sG_wskij, thc, W.ops.get(), p, phases);
  const auto S_norm_sk = norm_S_sk(state.dyson.sS_skij(), ws.stars);
  // The solve of mode m with the sources of modes[m]; returns its iteration count
  auto solve_mode = [&](long m) {
    if (auto DeltaH = hessian.source_of_mode(m, modes[m])) p.DeltaH_wskij.emplace(*DeltaH);
    else p.DeltaH_wskij.reset();
    return std::get<0>(driver_a->lr_solve_one(sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                                              modes[m].DeltaH0, thc, p));
  };
  for (long alpha = 0; alpha < n_copy; ++alpha) {
    // 7.1 ΔH0 = 0 and the source V^E_α for a field copy, ΔH0 alone for a phonon copy; fixed μ
    p.tol = set.partner_tol(settings.tol, r, alpha);
    const long niter = solve_mode(alpha);
    if (alpha < n_field) {
      // 7.2 trace_GE_rel = |ΔN| / (spin Σ_{s,k} w_k ‖S_k‖ ‖ΔDm_k‖), the Cauchy-Schwarz scale of ΔN = Tr[S ΔDm]; it is
      //     zero by symmetry for χ ≠ 1
      const double trace_rel = character.invariant()
          ? trace_GE_relative(driver_a->dyson().compute_lr_Nelec(sDeltaDm_skij), sDeltaDm_skij, S_norm_sk, ws.k_weight,
                              spin_factor)
          : 0.0;
      for (long a = 0; a < n_dirs; ++a)
        if (set.enters(r, alpha, a)) {
          res.niter(5 + a) = std::max(res.niter(5 + a), niter);
          res.trace_GE_rel(a) = std::max(res.trace_GE_rel(a), trace_rel);
        }
      // 7.3 Z^el from δρ^E_α = ΔDm: t_{nα} = Σ_slot w tr[g_n ΔDm_α]
      if (born && mpi->comm.root()) {
        auto const& g = *born->g_mkij;
        const long n_disp = g.extent(0);
        nda::array<ComplexType, 2> t_nr(n_disp, ws.n_slot);
        nda::array<ComplexType, 1> t_n = nda::zeros<ComplexType>(n_disp);
        decltype(nda::range::all) all;
        for (long n = 0; n < n_disp; ++n)
          for (long slot = 0; slot < ws.n_slot; ++slot) {
            t_nr(n, slot) = trace_of_product(g(n, slot, all, all), sDeltaDm_skij.local()(0, slot, all, all));
            t_n(n) += ws.k_weight(slot) * t_nr(n, slot);
          }
        add_partner_born_charge(irrep, alpha, born->D_ph, t_n, spin_factor, born->Z_el_kab);
        if (ws.stars) {
          nda::array<ComplexType, 3> D_H(long(irrep.subgroup.size()), n_disp, n_disp);
          for (long h = 0; h < D_H.extent(0); ++h) D_H(h, nda::ellipsis{}) = born->D_ph(irrep.subgroup[h], nda::ellipsis{});
          born->defect = std::max(born->defect, vertex_trace_defect(ws.stars->k, character, D_H, t_nr, ws.k_weight));
        }
      }
    } else {
      // 7.4 The output of a phonon copy: the mode itself on every k, else kept for write_extra_partner_modes
      for (long m = 0; m < out.niter_extra.size(); ++m)
        if (set.enters(r, alpha, n_dirs + m)) out.niter_extra(m) = std::max(out.niter_extra(m), niter);
      if (!ws.stars) dump_extra_mode(*extra, ws, alpha - n_field, niter);
      else if (keep) {
        auto kept = keep_partner_response(*mpi, ws, extra->output.save_response, extra->save_DeltaG);
        kept_bytes += kept.bytes();
        phonon_outputs.back().partners.push_back(std::move(kept));
      }
    }
    // 7.5 Store the mode for the hessian
    hessian.store_mode(alpha, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, &sDeltaG_tskij);
    mpi->comm.barrier();
  }
  // 7.6 H_plain from the stored modes; H_sym for the field columns, which ε∞ reads, and for the phonon columns too if
  //     they are stationary
  blocks.hess = hessian.evaluate(driver_a->dyson(), sDeltaDm_skij, sDeltaF_skij, pDeltaSigma, &sDeltaG_tskij, modes,
                                 /*fix_density=*/false, /*n_stationary_columns=*/phonon_stationary ? n_copy : n_field);
  hessian.print_timers();
  mpi->comm.barrier();
}

/**
 * Turns the hessians and trace terms between the partners into the results: out.hess over all modes (rebuild_hessian),
 * T = Σ_irreps C† h C of its 3 x 3 field block and of the trace terms, the 3 x 3
 * herm_* diagnostics, χ̄⁽²⁾, ε∞ and, if Z_ion is not empty, Z_E. Called by run_lr_efield_calc after the last solve.
 */
void finish_efield_results(efield_results& res, lr_efield_output& out, lr_partner_set const& set,
                           std::vector<efield_blocks> const& blocks, double volume,
                           nda::array<ComplexType, 3> const& Z_el_kab, nda::array<double, 1> const& Z_ion) {
  // The hessian of all modes, and the 3 x 3 forms of the directions, its leading block
  std::vector<lr_hessian_result_t> hess_blocks;
  for (auto const& b : blocks) hess_blocks.push_back(b.hess);
  out.hess = rebuild_hessian(set, hess_blocks, /*stationary=*/true);
  const auto field = nda::range(n_dirs);
  auto rebuild = [&](auto member) {
    std::vector<nda::array<ComplexType, 2>> h;
    for (auto const& b : blocks) h.push_back(b.*member);
    return nda::array<ComplexType, 2>(rebuild_form(set, h)(field, field));
  };
  const nda::array<ComplexType, 2> H_plain = out.hess.hessian_plain(field, field),
                                   H_sym = out.hess.hessian_sym(field, field), M = out.hess.M(field, field);
  // The herm_* results are those of the 3 x 3 field block, so that they do not depend on the extra modes
  res.hess.herm_plain = herm_dev(H_plain);
  res.hess.herm_sym = herm_dev(H_sym);
  res.hess.herm_M = herm_dev(M);

  // 8. χ̄⁽²⁾ = ½(T + Tᵀ), T = term 1 + term 2 + term 3; ε∞ = δ - 4π Re χ̄⁽²⁾
  res.trace_terms = efield_trace_terms{rebuild(&efield_blocks::chi2_vGpvGp), rebuild(&efield_blocks::chi2_Sigma2)};
  // Term 1 = <G^E_a, V^E_b> = H[b, a] / Ω
  nda::array<ComplexType, 2> T(n_dirs, n_dirs);
  for (long a = 0; a < n_dirs; ++a)
    for (long b = 0; b < n_dirs; ++b) {
      res.chi2_GE_sym(a, b) = H_sym(b, a) / volume;
      res.chi2_GE_plain(a, b) = H_plain(b, a) / volume;
      T(a, b) = res.chi2_GE_sym(a, b) + res.trace_terms.chi2_vGpvGp(a, b) + res.trace_terms.chi2_Sigma2(a, b);
    }
  for (long a = 0; a < n_dirs; ++a)
    for (long b = 0; b < n_dirs; ++b) {
      res.chi2(a, b) = 0.5 * (T(a, b) + T(b, a));
      res.eps_inf(a, b) = (a == b ? 1.0 : 0.0) - 4.0 * M_PI * res.chi2(a, b).real();
      res.eps_inf_imag_max = std::max(res.eps_inf_imag_max, 4.0 * M_PI * std::abs(res.chi2(a, b).imag()));
    }

  // 8b. Z_E: Z^el(κ, α, β) = Re Z_el_kab(κ, α, β) (root); the sum rule Σ_κ Z*_κ = 0 is a diagnostic
  if (Z_ion.size() > 0) {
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
/// run_lr_efield_calc after finish_efield_results.
void log_efield_diagnostics(efield_results const& res, lr_kernel_spec const& kernel_a, bool is_root) {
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
    if (trace_GE_rel_max > trace_GE_rel_per_tol * res.tol)
      app_warning("run_lr_efield_calc: trace_GE_rel = {:.2e} > {:.0e} ({:.0e} * tol), G^E carries a charge response.",
                  trace_GE_rel_max, trace_GE_rel_per_tol * res.tol, trace_GE_rel_per_tol);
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
    if (res.perturbation_symmetry)  // Z_sym_defect is the check of the atom maps, the only one without a dense reference
      app_log(1, "  sum rule max|Σ_κ Z*| = {:.2e}, max|Im Z^el| = {:.2e}, Z_sym_defect = {:.2e}", max_abs_sum_rule(res.Z_E),
              res.Z_el_imag_max, res.Z_sym_defect);
    else
      app_log(1, "  sum rule max|Σ_κ Z*| = {:.2e}, max|Im Z^el| = {:.2e}", max_abs_sum_rule(res.Z_E), res.Z_el_imag_max);
  }
}

} // namespace

efield_trace_terms contract_efield_terms(utils::mpi_context_t<mpi3::communicator>& mpi,
                                         imag_axes_ft::IAFT const& FT,
                                         sArray_t<Array_view_5D_t> const& sG_wskij,
                                         sArray_t<Array_view_5D_t> const& sB_wskij,
                                         std::vector<sArray_t<Array_view_5D_t> const*> const& sv_wskij,
                                         sArray_t<Array_view_5D_t> const& sSigma2_wskij,
                                         nda::array<double, 1> const& k_weight_slot, double spin_factor,
                                         double volume, response_stars const* stars, ibz_G_map_t const* ibz_map) {
  decltype(nda::range::all) all;
  const auto shp = sB_wskij.shape();
  const long nw = shp[0], ns = shp[1], nk_resp = shp[2], nb = shp[3];
  // trace_vGpvGp_wab(n, a, b), trace_Sigma2_wab(n, a, b): the (iω_n) trace of each term, summed over this rank's (s,k)
  const long n_field = sv_wskij.size();
  // v_α*(iω_n) = v_α(-iω_n)†, the v of the bra
  const auto minus_w = imag_axes_ft::minus_w_indices(FT, imag_axes_ft::fermion);
  nda::array<ComplexType, 3> trace_vGpvGp_wab(nw, n_field, n_field), trace_Sigma2_wab(nw, n_field, n_field);
  trace_vGpvGp_wab() = 0.0;
  trace_Sigma2_wab() = 0.0;
  matrix_t G(nb, nb), B(nb, nb), Sigma2(nb, nb), GB(nb, nb), Gp(nb, nb), GSigma2(nb, nb), GSigma2G(nb, nb);
  matrix_t v(nb, nb), v_bra(nb, nb);
  std::vector<matrix_t> vGp(n_field), vGp_bra(n_field), GSigma2Gv(n_field), GSigma2Gv_bra(n_field), Gv(n_field),
      Gv_bra(n_field);
  for (long a = 0; a < n_field; ++a)
    for (auto* m : {&vGp[a], &vGp_bra[a], &GSigma2Gv[a], &GSigma2Gv_bra[a], &Gv[a], &Gv_bra[a]}) *m = matrix_t(nb, nb);
  auto [nsk0, nsk1] = itertools::chunk_range(0, nw * ns * nk_resp, long(mpi.comm.size()), long(mpi.comm.rank()));
  for (long nsk = nsk0; nsk < nsk1; ++nsk) {
    long n = nsk / (ns * nk_resp), is = (nsk / nk_resp) % ns, slot = nsk % nk_resp;
    long ik = stars ? stars->k.representatives[slot] : slot;
    const double w = spin_factor * k_weight_slot(slot);
    load_G_w(G, sG_wskij.local(), ibz_map, n, is, ik);
    B = sB_wskij.local()(n, is, slot, all, all);
    Sigma2 = sSigma2_wskij.local()(n, is, slot, all, all);
    // 1. G' = -G B G
    GB = G * B;
    Gp = -1.0 * (GB * G);
    // 2. term 2: trace_vGpvGp_wab += w tr[v_a* G' v_b G']
    // 3. term 3: with t(x, y) = tr[Σ'' G x G y G] = tr[(G Σ'' G x)(G y)], trace_Sigma2_wab += w/2 {t(v_a*, v_b) + t(v_b, v_a*)};
    //    the second order is the partner of k under the transpose, which exchanges the two vertices
    GSigma2 = G * Sigma2;
    GSigma2G = GSigma2 * G;
    for (long a = 0; a < n_field; ++a) {
      v = sv_wskij[a]->local()(n, is, slot, all, all);
      v_bra = nda::dagger(sv_wskij[a]->local()(minus_w(n), is, slot, all, all));
      vGp[a] = v * Gp;
      vGp_bra[a] = v_bra * Gp;
      GSigma2Gv[a] = GSigma2G * v;
      GSigma2Gv_bra[a] = GSigma2G * v_bra;
      Gv[a] = G * v;
      Gv_bra[a] = G * v_bra;
    }
    for (long a = 0; a < n_field; ++a)
      for (long b = 0; b < n_field; ++b) {
        trace_vGpvGp_wab(n, a, b) += w * trace_of_product(vGp_bra[a], vGp[b]);
        trace_Sigma2_wab(n, a, b) +=
            0.5 * w * (trace_of_product(GSigma2Gv_bra[a], Gv[b]) + trace_of_product(GSigma2Gv[b], Gv_bra[a]));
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
 * Electronic dielectric tensor ε∞ from Q = 0 LR solves on one ground state (note efield_lr.tex, eq:chi2work):
 *
 *   ε∞_ab = δ_ab - 4π Re χ̄⁽²⁾_ab,
 *   χ̄⁽²⁾_ab = <G^E_a, V^E_b> + 1/4 Tr[v_a G' v_b G'] + 1/4 Tr[Σ'' G v_a G v_b G]   (symmetrized in ab),
 *   V^E_a = -(i/2)(v_a G B - B G v_a),  B = S - Σ' = S + ΔF + ΔΣ(iω),  G' = -G B G.
 *
 * The three phases (kernel K_a of `method`; K^X = K_a without the Hartree and ΔW rungs, i.e. at fixed W;
 * fix_density = false throughout):
 *   A1  K_a, ΔH0 = S                                                     -> G', B
 *   X   K^X, v modes (ΔH0 = φ_α) and the Σ'' mode (source 2 B G B)      -> v_α, Σ'', terms 2 and 3
 *   A2  K_a, source V^E_α, hessian                                       -> G^E_α, term 1 = H_sym[b, a]/Ω
 * For method "GW", K_a is the full kernel K = K^H + K^X + K^W, so the A1 and A2 solves contain K^W; GW0 has K^W = 0.
 * A phase whose kernel has a Σ (GW0, GW) is preconditioned by HSEX (the static kernel {X = V + W_c(iν=0), and H only
 * if the phase kernel has it}: run_lr's precond_method = "HSEX" always carries H; default precond_tol and
 * precond_max_iter) unless iter_alg is DIIS, which cannot take a preconditioner; the preconditioner changes the rate,
 * not the answer.
 *
 * The fields φ_α. Without symmetry they are the three velocity matrices v0_a on every k of the full BZ (on a
 * trivial_partners set, one irrep of three copies). On the partner path they are the irrep partners of v0 under the point group of the
 * mean field (find_lr_partners): one complex partner φ_α = Σ_a partner(α, a) v0_a per copy α of each irrep, solved
 * on the k stars of its subgroup H extended by time reversal, and the 3 x 3 tensors follow from the values between the
 * copies by rebuild_form. A1 and Σ'' have invariant sources and run on the stars of the whole group. The irreps with the
 * same H share one star set; the stars of the whole group come first, and B and Σ'' are expanded from them to the others.
 * Each star set has its own W operands (star_W_builder::pack replaces W.ops), response arrays and one K_a driver for A1 and
 * A2. Without the partners the W operands (lr_W_operands) are loaded and built once with load_lr_W and build_lr_W_operands,
 * with the user's flags as run_lr does, and the phases only read them: W_c(t,R) for GW0 and GW, W_full(iω) for GW,
 * W_c(iν=0) for the HSEX preconditioner; W memory 1 W for GW0, 2 W for GW, kept for the next call with reuse_W.
 *
 * Called by Python `run_lr_efield` (`extra` unset) and by methods::run_phonon_calc, for Python `run_phonon` with
 * efield = True (`extra` set). Writes <output>.mbpt.h5:linear_response_efield/ (replaced if present).
 *
 * Keys read from `pt`:
 *   prefix, output (default prefix), input_type ("scf"), input_iter (-1), h0_source ("compute")
 *   method          "none", "Hartree", "HF", "GW0" or "GW" (required)
 *   max_iter, tol   LR SCF iterations and tolerance of every solve (50, 1e-8); a partner is solved to tol / s, s its
 *                   largest weight in a direction
 *   iter_alg.*      as run_lr
 *   reuse_W, recompute_W, screened_interaction_file   as run_lr (load_lr_W, shared with run_lr_calc): W is read
 *                   from the file or recomputed from G(τ) and kept in the W cache only if reuse_W is set; a W kept by
 *                   an earlier run_lr or run_lr_efield call is reused with reuse_W if it holds the operands this call
 *                   needs, else rebuilt and replaced; without reuse_W it is left as it is.
 *   born_charges    false; if true, also the Born effective charges Z* = Z_κ δ_αβ + Z^el_κ,αβ (note efield_lr.tex,
 *                   eq:Zstar, form eq:ZE) from the same A2 solves: Z^el_κ,αβ = -Σ_k w_k spin Tr[g_κβ δρ^E_α], the
 *                   bare ionic vertex g contracted with ΔDm after each G^E_α solve (add_partner_born_charge). Writes Z_el,
 *                   Z_star (n_atom, 3, 3), Z_sum_rule (3, 3) = Σ_κ Z*, Z_el_imag_max, and on the partner path Z_sym_defect.
 *                   Needs nspin = 1 and the vloc_radial/z_valence data of the mean-field h5 (those of Python
 *                   compute_bare_eph_vertex).
 *   thc_symmetry    false; true needs the full-BZ view of the symmetry-reduced mean field and THC (Python takes it from a
 *                   symmetry-reduced h_int). recompute_W then defaults to true and, unless
 *                   perturbation_symmetry is given, so is the path: the partner path if it is available (below), else the
 *                   in-memory full-BZ view of the input with the three directions; the reason is logged.
 *   perturbation_symmetry  unset; true: the partner path, abort if it is not available; false: every k. It takes the
 *                   view of a symmetry-reduced (IBZ) h_int and mean field, made with closed pivots. Available if
 *                   partner_path_ineligible_reason gives no reason (HF, GW0 or GW; GCR; with a W: recompute_W = true;
 *                   nspin = npol = 1; equal divisions where the point group needs them), the group of the
 *                   k mesh has an operation besides the identity and the velocity matrix obeys one of them; with extra
 *                   modes, the bare vertex is even under the transpose.
 *   response_div_treatment  unset; the div_treatment of the head of the response Δε⁻¹ (ΔW rung and the ΔΣ term that multiplies G),
 *                   overriding that of the checkpoint (unset with thc_symmetry and "gygi": "gygi_closed"). The
 *                   equilibrium head (W_c in ΔG·W_c, HSEX) always uses the checkpoint's.
 * The kernel, hessian, fix_density and preconditioner keys of run_lr are driven here and rejected if given.
 *
 * Extra static modes (`extra` set: the phonon modes). Phase A2 also solves the n_extra modes of the stack
 * extra->DeltaH0_mskij, in the same hessian batch as the field modes (modes 0..2 are the fields, 3 + m the extra
 * modes): static source ΔH0 = slice m, no ΔH(iω), the field kernel at fixed μ (no fix_density), as the field solves.
 * On the partner path the field and the extra modes form one partner set (find_field_phonon_partners): the extra modes
 * are further copies of the irreps, solved on the same star sets.
 *   - Each extra mode is written to linear_response/mode{m+1} of extra->output, as run_lr writes a mode: right after
 *     its solve on every k, after the last solve on the partner path.
 *   - The hessian columns of the extra modes are stationary only if extra->stationary_hessian; the three field columns
 *     always are. The returned hessian covers all 3 + n_extra modes; extra mode m is mode 3 + m.
 *   - The field outputs (eps_inf and the other linear_response_efield/ datasets of the field-only run) do not depend on
 *     the extra modes within the solver tolerance: herm_plain, herm_sym, herm_M are those of the 3 x 3 field block.
 * The returned lr_efield_output also carries Z_ion and the field form Z^el when born_charges is set.
 *
 * Requires a full-BZ, npol = 1 mean field (a full_bz_view is one: the IBZ checkpoint is expanded in memory, W recomputed)
 * with the velocity matrix v0 (pw2coqui add_velocity), and a ground state whose self-energy is that of `method` (Σ = 0 for
 * none/Hartree/HF, the GW Σ for GW0 and GW).
 *
 * @return the hessian of the directions (and of the extra modes), the extra-mode iteration counts, Z_ion and Z^el
 */
lr_efield_output run_lr_efield_calc(thc_reader_t& thc, ptree const& pt,
                                    std::optional<lr_extra_static_modes> const& extra) {
  auto mf = thc.MF();
  auto& mpi = thc.mpi();
  efield_stage_timer lap;
  const std::array<double, 3> Q = {0.0, 0.0, 0.0};

  // 1. Parse the input and check it before anything is built
  const efield_options options = parse_efield_options(pt);
  const bool with_extra = extra.has_value();  // true only if called by run_phonon_calc (efield = True)
  bool partner_path = options.perturbation_symmetry.value_or(options.thc_symmetry);  // the partner path is asked for
  const bool partner_path_required = options.perturbation_symmetry.value_or(false);  // true: abort instead of taking every k
  utils::check(!(options.thc_symmetry || partner_path) || mf->is_parent_unfold_view(),
               "run_lr_efield_calc: {} needs a symmetry-reduced mean field and THC (nkpts_ibz < nkpts) or their full-BZ view; "
               "this input is a full BZ of its own (nkpts_ibz = nkpts = {}).",
               partner_path_required ? "perturbation_symmetry" : "thc_symmetry", mf->nkpts());
  if (options.thc_symmetry) thc.check_V_symmetry();
  if (options.born_charges && mf->is_parent_unfold_view()) mf::check_full_bz_projectors(*mf->parent_mf());
  lap("1.1 input parse");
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
  const lr_iter_params iter_params = read_lr_iter_params(pt, /*qp_static_sigma=*/false);

  // The response head Δε⁻¹ (ΔW rung, G·ΔW) takes the override response_div_treatment if given, else the div_treatment of the checkpoint
  // (read after the ground state is checked, see "equilibrium head" below). The checks of the override come first, before any setup.
  // It enters only the solves of invariant sources (lr_driver), so every non-metallic treatment is exact on partners.
  if (!options.response_div_treatment.empty()) {
    utils::check(kernel_a.sigma_G_dW,
                 "run_lr_efield_calc: response_div_treatment '{}' applies to the ΔW rung, which method '{}' does not have (method = 'GW' "
                 "only).", options.response_div_treatment, options.method);
    solvers::div_utils::check_response_div_treatment(options.response_div_treatment, "run_lr_efield_calc");
    utils::check(options.response_div_treatment.find("metal") == std::string::npos,
                 "run_lr_efield_calc: the div_treatment '{}' selects the metallic branch, which is not supported, ε∞ needs the "
                 "gapped treatment (note sec:largeDN).", options.response_div_treatment);
  }
  utils::check(!options.born_charges || mf->nspin() == 1,
               "run_lr_efield_calc: born_charges needs nspin = 1 (bare e-ph vertex), got {}.", mf->nspin());
  // Ionic charges Z_κ of the Born charges; the read also checks, before any solve, the pseudopotential
  // requirements of the bare vertex (NCPP, vloc_radial/z_valence, diagonal D)
  nda::array<double, 1> Z_ion;
  if (options.born_charges) Z_ion = hamilt::valence_charges_of_atoms(mpi->comm, mf->filename());
  if (with_extra) {
    auto const shape_extra = extra->DeltaH0_mskij->shape();
    utils::check(shape_extra[1] == mf->nspin() && shape_extra[2] == mf->nkpts_ibz() && shape_extra[3] == mf->nbnd() &&
                     shape_extra[4] == mf->nbnd() && (!options.born_charges || shape_extra[0] == 3 * Z_ion.size()),
                 "run_lr_efield_calc: the extra modes need a stack (n_extra, {}, {}, {}, {}), with born_charges the "
                 "bare vertex, n_extra = 3 n_atom.", mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd());
  }

  utils::TimerManager init_timer;
  for (auto& timer : {"LR_INIT_DYSON", "LR_INIT_READ_SCF", "LR_INIT_UPDATE_G", "LR_INIT_LOAD_W"}) init_timer.add(timer);
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));
  const long nw = ft.nw_f(), nt = ft.nt_f(), ns = mf->nspin(), nk = mf->nkpts_ibz(), nb = mf->nbnd();
  const double volume = mf->volume();
  const double spin_factor = (ns == 1 && mf->npol() == 1) ? 2.0 : 1.0;
  nda::array<double, 1> k_weight(mf->k_weight());
  const double U_MB = double(nw) * ns * nk * nb * nb * 16.0 / 1e6;
  lap("1.2 checks and MF/THC setup");

  // 2. v0 as three sources (a, s, k, nb, nb), node-shared; released after the last phase X
  std::optional<sArray_5D_t> opt_V_mskij;
  opt_V_mskij.emplace(math::shm::make_shared_array<Array_view_5D_t>(*mpi, {n_dirs, ns, nk, nb, nb}, /*striped=*/true));
  {
    if (mpi->node_comm.root()) {
      nda::array<ComplexType, 5> v0(ns, nk, n_dirs, nb, nb);
      mf->read_v0(v0());
      decltype(nda::range::all) all;
      for (long a = 0; a < n_dirs; ++a) opt_V_mskij->local()(a, all, all, all, all) = v0(all, all, a, all, all);
    }
    opt_V_mskij->node_sync();
    mpi->comm.barrier();
  }
  lap("2.1 v0 alloc and read");

  // 3. The partners of v0 and of the extra modes. Without a reason to do otherwise, on the point group of the
  // symmetry-reduced mean field; the trivial set (every k, one mode each) else
  const long n_extra = extra ? extra->DeltaH0_mskij->shape()[0] : 0;
  lr_partner_set set;
  nda::array<double, 3> R_cart;  // the Cartesian rotations of set.group->operations
  nda::array<double, 2> t_cart;  // their Cartesian fractional translations
  if (partner_path) {
    auto parent_group = mf::parent_symmetry_from_mf(*mf->parent_mf());
    const auto parent_ops = mf::parent_symmetry_ops(parent_group, *mf);
    lr_params path_settings;
    path_settings.kernel = kernel_a;
    path_settings.iter_params = iter_params;
    std::string reason = partner_path_ineligible_reason(thc, Q, path_settings, {.recompute_W = options.recompute_W});
    // C1 (only the identity maps the mesh onto itself): the field is solved on every k. The transpose stars of the partner
    // path would halve the k points and are not used here
    if (reason.empty() && mesh_operations(nda::array<double, 2>(mf->kpts_crystal()), parent_ops, Q).size() == 1)
      reason = "no operation besides the identity maps the k mesh onto itself";
    if (reason.empty()) {
      if (with_extra) {
        set = find_field_phonon_partners(*mpi, thc, parent_ops, opt_V_mskij->local(), extra->DeltaH0_mskij->local());
        if (set.eta == 0) reason = "the bare phonon vertex is not even under the transpose";
      } else {
        set = find_lr_partners(*mpi, thc, parent_ops, Q, opt_V_mskij->local());
        utils::check(set.eta == -1, "run_lr_efield_calc: the velocity matrix must be odd under the transpose, v(-k) = -v(k)^T; "
                                    "its parity is {}.", set.eta);
      }
      if (reason.empty() && set.operations.size() == 1)
        reason = with_extra ? "the velocity matrix and the bare phonon vertex break every operation of the point group"
                            : "the velocity matrix breaks every operation of the point group";
    }
    if (reason.empty()) {
      // S(g)_ab = <v_a|S_g v_b> = Σ_c <v_a|v_c> R_cb(S_g): the finder's representation must be that of the vectors, which
      // the Born charges combine with D^ph(S_g)
      const long n_g = set.group->operations.size();
      R_cart = nda::array<double, 3>(n_g, 3, 3);
      t_cart = nda::zeros<double>(n_g, 3);
      const nda::array<double, 2> latt(mf->lattv());
      for (long g = 0; g < n_g; ++g) {
        R_cart(g, nda::ellipsis{}) = parent_group.R_cart(set.parent_operation[g], nda::ellipsis{});
        // t_cart = Σ_i t_i a_i
        const auto t = parent_ops[set.parent_operation[g]].translation();
        for (int a = 0; a < 3; ++a)
          for (int i = 0; i < 3; ++i) t_cart(g, a) += t(i) * latt(i, a);
      }
      auto const& S = set.overlaps;
      const double norm = nda::frobenius_norm(nda::matrix<ComplexType>(S(0, nda::range(n_dirs), nda::range(n_dirs))));
      for (long g : set.operations) {
        double miss = 0.0;
        for (long a = 0; a < n_dirs; ++a)
          for (long b = 0; b < n_dirs; ++b) {
            ComplexType ref = 0.0;
            for (long c = 0; c < n_dirs; ++c) ref += S(0, a, c) * R_cart(g, c, b);
            miss += std::norm(S(g, a, b) - ref);
          }
        if (reason.empty() && !(std::sqrt(miss) < 1e-4 * norm))
          reason = fmt::format("the velocity matrix does not rotate as a vector under operation {} (relative {:.2e})", g,
                               std::sqrt(miss) / norm);
      }
    }
    utils::check(reason.empty() || !partner_path_required,
                 "run_lr_efield_calc: perturbation_symmetry = true is not available for this input: {}.", reason);
    if (!reason.empty()) {
      partner_path = false;
      app_log(1, "run_lr_efield_calc: the symmetry is not used for the field ({}); the three directions{} are solved on every k.",
              reason, with_extra ? " and the phonon modes" : "");
    }
  }
  if (!partner_path) set = trivial_partners(n_dirs + n_extra);
  else if (options.reuse_W) app_log(2, "run_lr_efield_calc: reuse_W has no effect on the irrep partners (W is solved on the IBZ q points)");
  lap("2.2 partners of v0 (with the parent-group stars)");

  // 4. Unperturbed state: Dyson solver, G(iω), G(τ), Σ(τ), μ; the ground-state diagnostics
  // On the partner path, G, Sigma, F and Dm stay on the IBZ so full-BZ 5D G(iw)/G(tau)/Sigma(tau) are never allocated!
  auto state = partner_path ? load_lr_ibz_state(*mpi, *mf, ft, options.h0_source, options.prefix, options.input_grp,
                                             options.input_iter, "checkpoint", init_timer)
                         : load_lr_unperturbed_state(*mpi, *mf, ft, options.h0_source, options.prefix, options.input_grp,
                                                     options.input_iter, "checkpoint", init_timer);
  auto const& sS_skij = state.dyson.sS_skij();
  app_log(2, "run_lr_efield_calc: LR_INIT timers (s): Dyson {:.3f}, read SCF {:.3f}, update G {:.3f}", init_timer.elapsed("LR_INIT_DYSON"),
          init_timer.elapsed("LR_INIT_READ_SCF"), init_timer.elapsed("LR_INIT_UPDATE_G"));
  lap("2.3 unperturbed state");
  if (partner_path) {
    check_star_symmetry(mpi->comm, *set.group, sS_skij.local(), set.group->invariant_character(), "S");
    lap("2.4 symmetry check S");
  }
  { auto released = std::move(state.sF_skij); }  // free F of the ground state: dead after the symmetry checks
  efield_results res;
  res.perturbation_symmetry = partner_path;
  res.method = options.method;
  res.tol = options.tol;
  res.trace_G_half_beta = max_trace_G_half_beta(ft, *state.opt_sG_tskij);
  const bool has_sigma_gs = striped_norm2(*mpi, state.sSigma_tskij) > 0.0;  // the checkpoint's ground state carries a GW self-energy
  { auto released = std::move(state.sSigma_tskij); }  // free Σ(τ) of the ground state: nothing below reads it
  utils::check(has_sigma_gs == has_sigma,
               "run_lr_efield_calc: method '{}' needs a ground state {} a self-energy, but the checkpoint {} {}.",
               options.method, has_sigma ? "with" : "without", input_file,
               has_sigma_gs ? "carries one (use method = 'GW0' or 'GW')" : "has Σ = 0 (use method = 'HF' or lower)");
  // A full_bz_view input expands the IBZ checkpoint in memory, but not a stored W
  utils::check(options.recompute_W || !has_sigma || !mf->is_parent_unfold_view() || partner_path,
               "run_lr_efield_calc: a stored W has the IBZ q points of the ground state and cannot be read on a full_bz_view "
               "mean field; pass recompute_W=True.");
  // The equilibrium head (ε⁻¹ of W_c, in ΔG·W_c and HSEX) always takes the div_treatment of the checkpoint, read only if the
  // kernel has a W rung since an HF ground state stores none; the response head is the override if given (checked at entry).
  const std::string equilibrium_div = has_sigma ? read_div_treatment(*mpi, input_file, options.input_grp) : std::string();
  if (has_sigma) utils::check(equilibrium_div.find("metal") == std::string::npos,
                              "run_lr_efield_calc: the div_treatment '{}' selects the metallic branch, which is not supported, ε∞ needs the "
                              "gapped treatment (note sec:largeDN).", equilibrium_div);
  const std::string response_choice = kernel_a.sigma_G_dW
      ? resolve_response_div_treatment(options.response_div_treatment, equilibrium_div, options.thc_symmetry, "run_lr_efield_calc")
      : std::string();
  const std::string response_div = response_choice.empty() ? equilibrium_div : response_choice;
  app_log(2, "run_lr_efield_calc: method {}, K_a = {{{}}}, K^X = {{{}}}; U = {:.2f} MB, efield arrays ≈ 5U per node "
             "(W: the operands shared by the phases, also the W cache with reuse_W; "
             "lr_driver::lr_setup prints the solver's memory estimate)",
          options.method, kernel_a.to_string(), kernel_x.to_string(), U_MB);
  const bool use_precond = iter_params.alg == "GCR" || iter_params.alg == "damping";  // true unless DIIS, which takes no preconditioner
  res.precond_method = has_sigma && use_precond ? "HSEX" : "none";  // of the A1/X/A2 solves
  if (has_sigma && !use_precond)
    app_log(2, "  - iter_alg DIIS takes no preconditioner: the HSEX preconditioner is dropped");

  // 5. The star sets: the irreps of each, the stars of the whole group first (they also carry A1 and Σ'', so their irreps,
  // possibly none, are those with H = the group), then the other H by increasing number of k representatives, so that the
  // W builder is released before the response arrays of the largest are allocated. Without symmetry: one set, every k.
  std::vector<std::vector<long>> star_sets(1);
  auto n_representatives = [&](std::vector<long> const& irreps) {
    return long(mesh_stars(nda::array<double, 2>(mf->kpts_crystal()), set.subgroup_operations(irreps.front()), Q)
                    .representatives.size());
  };
  if (partner_path) {
    for (auto const& irreps : set.irreps_by_subgroup()) {
      if (set.irreps[irreps.front()].subgroup.size() == set.group->operations.size()) star_sets.front() = irreps;
      else star_sets.push_back(irreps);
    }
    std::stable_sort(star_sets.begin() + 1, star_sets.end(),
                     [&](auto const& x, auto const& y) { return n_representatives(x) < n_representatives(y); });
    long n_solve = 2;  // A1 and Σ''
    std::string others;
    for (long i = 0; i < long(star_sets.size()); ++i) {
      long n = 0, n_phonon = 0;
      for (long r : star_sets[i]) {
        n += n_field_copies(set, r);
        n_phonon += set.irreps[r].partner.extent(0) - n_field_copies(set, r);
      }
      n_solve += 2 * n + n_phonon;
      if (n + n_phonon > 0)
        others += fmt::format("{}{} k ({} partner{}{})", others.empty() ? "" : " and ",
                              i == 0 ? long(set.group->k.representatives.size()) : n_representatives(star_sets[i]), n,
                              n == 1 ? "" : "s", n_phonon > 0 ? fmt::format(", {} phonon", n_phonon) : std::string());
    }
    app_log(1, "run_lr_efield: {} solves on {} star sets: A1, Sigma'' on {} of {} k; v and G^E on {}", n_solve,
            star_sets.size(), set.group->k.representatives.size(), nk, others);
  } else {
    star_sets.front() = {0};
  }
  // In every set the irreps with a field copy come first: the K_a driver is set up with a dynamic source, and B is
  // released after the last of them. The last set with a field copy releases V, B and Σ''
  long last_field_set = 0;
  for (long i = 0; i < long(star_sets.size()); ++i) {
    auto has_field = [&](long r) { return n_field_copies(set, r) > 0; };
    std::stable_partition(star_sets[i].begin(), star_sets[i].end(), has_field);
    if (std::any_of(star_sets[i].begin(), star_sets[i].end(), has_field)) last_field_set = i;
  }

  // W operands: without symmetry loaded as in run_lr_calc: W_c(t,R) for any Σ, W_full(iω) for the ΔW rung of K_a,
  // W_c(iν=0) for the HSEX preconditioner of the phases that have a Σ; G(τ) is read only by a W recompute
  const lr_W_needs W_needs{.W_tRPQ = has_sigma, .W_full = kernel_a.sigma_G_dW, .Wc0 = has_sigma && use_precond};
  const bool w_blocks_wanted = partner_path && kernel_a.sigma_G_dW;  // the ΔW Dyson of a star set in little-group irrep blocks
  auto make_w_blocks = [&]() {
    return w_blocks_wanted ? std::make_shared<solvers::lr_w_irrep_cache>() : std::shared_ptr<solvers::lr_w_irrep_cache>();
  };
  lr_W_inputs W;
  std::optional<star_W_builder> W_builder;  // on partners: the W Dyson solve on the parent IBZ q, packed per star set
  auto w_blocks = make_w_blocks();
  if (partner_path) {
    W.div_treatment = equilibrium_div;
    W.hf_div_treatment = hf_div_saved;
  } else W = load_lr_W(*mpi, thc, ft, input_file, options.input_grp, pt, W_needs, options.recompute_W, options.reuse_W,
                       options.screened_interaction_file, "checkpoint", &*state.opt_sG_tskij, nullptr, init_timer);
  W.response_div_treatment = response_div;  // the equilibrium head is W.div_treatment, that of the checkpoint
  if (!partner_path) {
    state.opt_sG_tskij.reset();
    build_lr_W_operands(*mpi, thc, ft, W_needs, W);
  } else if (has_sigma) {
    init_timer.start("LR_INIT_LOAD_W");
    W.ops = std::make_shared<lr_W_operands>();
    W_builder.emplace(*mpi, thc.parent_thc(), thc, ft, state.opt_sG_tskij->local(), equilibrium_div, *set.group, W_needs.W_full,
                      *W.ops);
    W_builder->pack(*set.group, w_blocks.get(), *W.ops, /*last=*/star_sets.size() == 1);
    if (star_sets.size() == 1) W_builder.reset();
    init_timer.stop("LR_INIT_LOAD_W");
  }
  state.opt_sG_tskij.reset();
  app_log(2, "run_lr_efield_calc: LR_INIT_LOAD_W {:.3f} s", init_timer.elapsed("LR_INIT_LOAD_W"));
  lap("2a W operands (W assembly: parent IBZ W solve, packing, bare Z) and aux checks");

  efield_run run{.mpi = mpi, .thc = thc, .mf = *mf, .ft = ft, .state = state, .W = W, .lap = lap, .set = set,
                 .V_mskij = *opt_V_mskij, .settings = {}, .kernel_a = kernel_a, .kernel_x = kernel_x,
                 .use_precond = use_precond, .spin_factor = spin_factor, .res = std::move(res)};
  solvers::lr_hf_U_cache hf_U_cache;
  run.settings.ibz_G_map = state.ibz_G_map ? &*state.ibz_G_map : nullptr;
  // G0 stars: the stars of the whole group, with the parent IBZ as representatives; every solve of every phase lifts G on them
  run.settings.parent_stars = partner_path ? set.group.get() : nullptr;
  run.settings.hf_U_cache = &hf_U_cache;
  run.settings.iter_params = iter_params;
  run.settings.max_iter = options.max_iter;
  run.settings.tol = options.tol;

  // The Born charges: D^ph of the operations of the group (the identity without symmetry) and Z^el of the partners
  std::optional<efield_born> born;
  if (options.born_charges) {
    born.emplace();
    const long n_disp = 3 * Z_ion.size();
    if (partner_path) {
      const nda::array<double, 2> latt(mf->lattv());
      born->D_ph = mf::displacement_representation(R_cart, t_cart, nda::array<double, 2>(mf->atomic_positions()),
                                                   nda::array<int, 1>(mf->atomic_id()), latt);
    } else {
      born->D_ph = nda::zeros<ComplexType>(1, n_disp, n_disp);
      for (long n = 0; n < n_disp; ++n) born->D_ph(0, n, n) = 1.0;
    }
    born->Z_el_kab = nda::zeros<ComplexType>(Z_ion.size(), n_dirs, n_dirs);
  }

  lr_efield_output out;
  out.niter_extra = nda::zeros<long>(n_extra);
  if (partner_path && with_extra) {
    int roots_on_node = mpi->comm.root() ? 1 : 0;
    mpi->node_comm.all_reduce_in_place_n(&roots_on_node, 1, std::plus<>{});
    run.output_node = roots_on_node > 0;
    run.keep_responses = run.output_node && (extra->output.save_response || extra->save_DeltaG);
  }
  const long n_sets = star_sets.size();
  // The K_a solves of every star set, its largest phases, so that the memory estimate of each driver covers the largest
  // demand of the run
  std::optional<std::pair<long, double>> orbit_columns;   // of the parent group, on the stars with a Σ
  if (partner_path && has_sigma) orbit_columns = star_pair_columns(*mpi, thc, set.group->operations, nt);
  for (long i = 0; i < n_sets; ++i) {
    lr_slot_sizes slots{.n_k = mf->nkpts(), .n_q = mf->nkpts()};
    if (partner_path)
      slots = star_slot_sizes(*mpi, thc, i == 0 ? set.group->operations : set.subgroup_operations(star_sets[i].front()),
                              orbit_columns, Q, nt);
    slots.w_blocks = w_blocks_wanted;
    long n_field = 0, n_phonon = 0;  // of the A2 batch: the largest of the irreps of the set
    for (long r : star_sets[i]) {
      n_field = std::max(n_field, n_field_copies(set, r));
      n_phonon = std::max(n_phonon, set.irreps[r].partner.extent(0) - n_field_copies(set, r));
    }
    lr_phase phase{run.settings, slots};
    phase.params.kernel = kernel_a;
    run.add_preconditioner(phase.params);
    efield_run::set_A2_batch(phase.params, n_field, n_phonon);
    run.phases.push_back(std::move(phase));
  }
  std::vector<efield_blocks> blocks(set.irreps.size());
  std::optional<response_stars> H_stars;                 // the stars of the running set after the first
  std::optional<lr_slot_workspace> ws;                   // the response arrays of the running set
  std::optional<lr_driver> driver_a;                     // its K_a driver
  std::optional<sArray_5D_t> opt_sB, opt_sSigma2;        // B(iω), Σ''(iω) on the slots of the first set
  std::optional<sArray_5D_t> opt_sB_H, opt_sSigma2_H;    // the same expanded to the slots of the running set
  nda::array<ComplexType, 5> g_root_skij;                // root only: the bare vertex at the slots of the running set
  for (long i = 0; i < n_sets; ++i) {
    auto const& irreps = star_sets[i];
    const bool first = i == 0, last = i + 1 == n_sets;
    const long n_field_irreps = std::count_if(irreps.begin(), irreps.end(), [&](long r) { return n_field_copies(set, r) > 0; });
    if (!first) run.phases = {run.phases.begin() + 1, run.phases.end()};  // the first one is that of this star set
    response_stars* stars = partner_path ? set.group.get() : nullptr;
    if (!first) {
      // the arrays of the previous set are dead: freed before the W operands of these stars replace W.ops
      driver_a.reset();
      ws.reset();
      H_stars.emplace(thc, set.subgroup_operations(irreps.front()), Q);
      stars = &*H_stars;
      w_blocks = make_w_blocks();
      if (W_builder) {
        W_builder->pack(*stars, w_blocks.get(), *W.ops, last);
        if (last) W_builder.reset();
      }
      lap("3 stars and W operands of a star set");
    }
    ws.emplace(*mpi, stars, k_weight, W, std::move(w_blocks), ns, nb, nt, has_sigma);
    if (first) {
      run.phase_A1(driver_a, *ws, opt_sB);
      if (irreps.empty()) {
        driver_a.reset();
        ws->w_blocks.reset();  // Σ'' (kernel_x, no ΔW rung) reads no W block cache
      }
      lap("4 phase A1 solve");
      run.phase_Sigma2(*ws, *opt_sB, opt_sSigma2);
      lap("4a phase Σ'' solve");
    } else if (n_field_irreps > 0) {
      // B and Σ'' are invariant under the whole group: expanded from its stars to those of this set
      auto expand = [&](std::optional<sArray_5D_t>& from, std::optional<sArray_5D_t>& to) {
        to.emplace(ws->make_5D(nw));
        set.group->expand_to(*mpi, stars->k, *from, *to);
        if (i == last_field_set) from.reset();
      };
      expand(opt_sB, opt_sB_H);
      expand(opt_sSigma2, opt_sSigma2_H);
      lap("4b B, Sigma'' hand-over");
    }
    if (irreps.empty()) continue;
    sArray_5D_t const* sB = nullptr;  // B on the slots of this set, for its field copies
    std::vector<std::vector<std::optional<sArray_5D_t>>> opt_sv(set.irreps.size());
    for (long r : irreps) opt_sv[r].resize(n_field_copies(set, r));
    if (n_field_irreps > 0) {
      sB = first ? &*opt_sB : &*opt_sB_H;
    }
    run.phase_v(*ws, irreps, sB, n_field_irreps > 0 ? (first ? &*opt_sSigma2 : &*opt_sSigma2_H) : nullptr, opt_sv, blocks);
    if (n_field_irreps > 0) {
      // Σ'' of this set is not needed any more; that of the first set stays for the expansion to the later ones
      if (!first) opt_sSigma2_H.reset();
      else if (i == last_field_set) opt_sSigma2.reset();
      if (i == last_field_set) opt_V_mskij.reset();
      lap("5 phase X solves and terms 2, 3");

      // The bare ionic vertex g at the slots of this set, spin 0 (born_charges needs nspin = 1), read on the root only
      if (born) {
        if (with_extra) {  // the extra modes are the bare vertex
          auto const& g = *extra->DeltaH0_mskij;
          decltype(nda::range::all) all;
          if (mpi->comm.root()) {
            if (stars) {
              auto const& reps = stars->k.representatives;
              g_root_skij.resize(std::array<long, 5>{1, n_extra, long(reps.size()), nb, nb});
              for (long n = 0; n < n_extra; ++n)
                for (long slot = 0; slot < long(reps.size()); ++slot)
                  g_root_skij(0, n, slot, all, all) = g.local()(n, 0, reps[slot], all, all);
              born->g_mkij.reset();
              born->g_mkij.emplace(g_root_skij(0, nda::ellipsis{}));
            } else born->g_mkij.emplace(g.local()(all, 0, nda::ellipsis{}));
          }
        } else {
          born->g_mkij.reset();
          g_root_skij = orbitals::bare_eph_vertex(*mf, run.q_vec, stars ? stars->k.representatives : std::vector<long>{});
          if (mpi->comm.root()) born->g_mkij.emplace(g_root_skij(0, nda::ellipsis{}));
        }
        lap("5.1 bare e-ph vertex");
      }
    }
    for (long n = 0; n < long(irreps.size()); ++n) {
      const long r = irreps[n];
      // B of this set is dead after the V^E of its last irrep with a field copy, unless later sets expand it
      std::optional<sArray_5D_t>* release = nullptr;
      if (n + 1 == n_field_irreps) release = !first ? &opt_sB_H : (i == last_field_set ? &opt_sB : nullptr);
      run.phase_A2(driver_a, *ws, r, release, sB, opt_sv[r], extra, born ? &*born : nullptr, blocks[r], out);
    }
    lap("6 phase A2 solves and stationary hessians");
  }
  driver_a.reset();
  W.ops.reset();  // the W operands are not read after the last solve (with reuse_W the cache keeps them)
  thc.release_dZ_cache();
  if (partner_path && with_extra) {
    // only the solves read the response arrays, U(R) and G(iω): released before the output
    ws.reset();
    hf_U_cache = {};
    { auto released = std::move(state.sG_wskij); }
    run.write_extra_partner_modes(*extra, out.niter_extra, nk, nb);
    lap("7 per-mode output of the phonon modes");
  }

  if (born) run.res.Z_sym_defect = born->defect;
  finish_efield_results(run.res, out, set, blocks, volume, born ? born->Z_el_kab : nda::array<ComplexType, 3>{}, Z_ion);
  lap("8 tensors and Z_E");
  log_efield_diagnostics(run.res, kernel_a, mpi->comm.root());
  lap("9 diagnostics and log");
  // 10. The root writes linear_response_efield/
  if (mpi->comm.root()) write_efield_results(options.output + ".mbpt.h5", run.res);
  mpi->comm.barrier();
  lap("10 write");
  return out;
}

} // namespace methods
