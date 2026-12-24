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


#ifndef COQUI_SCF_COMMON_HPP
#define COQUI_SCF_COMMON_HPP

#include <algorithm>
#include <array>
#include <optional>
#include <tuple>

#include "configuration.hpp"
#include "utilities/mpi_context.h"
#include "nda/nda.hpp"

#include "mean_field/MF.hpp"
#include "utilities/mpi_context.h"
#include "methods/SCF/qp_params_t.h"
#include "methods/SCF/mb_solver_t.h"
#include "methods/mb_state/mb_state.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "numerics/iter_scf/iter_scf_t.hpp"
#include "numerics/shared_array/nda.hpp"
#include "utilities/proc_grid_partition.hpp"
#include "hamiltonian/pseudo/pseudopot.h"

namespace methods {
  // TODO Put everything in "scf" namespace to isolate using directives

namespace detail {

template<typename eval_t>
auto bracket_mu_root(double old_mu, double delta, eval_t &&eval_f)
  -> std::tuple<double, double, double, double> {
  
  double f_old = eval_f(old_mu);

  if (f_old >= 0.0) {
    double mu_hi = old_mu;
    double mu_lo = old_mu - delta;
    double f_lo = eval_f(mu_lo);
    while (f_lo > 0.0) {
      mu_lo -= delta;
      f_lo = eval_f(mu_lo);
    }
    return {mu_lo, mu_hi, f_lo, f_old};
  }

  double mu_lo = old_mu;
  double mu_hi = old_mu + delta;
  double f_hi = eval_f(mu_hi);
  while (f_hi < 0.0) {
    mu_hi += delta;
    f_hi = eval_f(mu_hi);
  }
  return {mu_lo, mu_hi, f_old, f_hi};
}

template<typename eval_t>
auto update_mu_bisection_impl(double old_mu, double tol, double delta, eval_t &&eval_f)
  -> std::tuple<double, double> {
  
  double f_old = eval_f(old_mu);
  if (std::abs(f_old) < tol) {
    return {old_mu, f_old};
  }

  auto breaket = bracket_mu_root(old_mu, delta, std::forward<eval_t>(eval_f));
  auto mu_lo = std::get<0>(breaket);
  auto mu_hi = std::get<1>(breaket);
  
  double mu_mid = 0.5 * (mu_lo + mu_hi);
  double f_mid = eval_f(mu_mid);
  while (std::abs(f_mid) >= tol) {
    if (f_mid >= 0.0) {
      mu_hi = mu_mid;
    } else {
      mu_lo = mu_mid;
    }
    mu_mid = 0.5 * (mu_lo + mu_hi);
    f_mid = eval_f(mu_mid);
  }
  return {mu_mid, f_mid};
}

template<typename eval_t>
auto update_mu_midpoint_impl(double old_mu, double tol, double delta, eval_t &&eval_f,
                             int max_bisection_iter = 200, double mu_width_tol = 1e-12)
  -> std::tuple<double, double, double, double> {
  
  auto [mu_lo, mu_hi, f_lo, f_hi] = bracket_mu_root(old_mu, delta, std::forward<eval_t>(eval_f));

  // Bisection for right boundary f(mu_right) < +tol
  // by iterating (r_lo, r_hi) while enforcing
  //     f(r_lo) < +tol and f(r_hi) >= +tol.
  double r_lo = mu_lo;
  double r_hi = mu_hi;
  double f_r_hi = f_hi;

  // extend r_hi until f(r_hi) >= tol to ensure that
  // we cover the entire acceptable region for right boundary
  while (f_r_hi < tol) {
    r_lo = r_hi;
    r_hi += delta;
    f_r_hi = eval_f(r_hi);
  }

  for (int it = 0; it < max_bisection_iter and (r_hi - r_lo) > mu_width_tol; ++it) {
    double r_mid = 0.5 * (r_lo + r_hi);
    double f_r_mid = eval_f(r_mid);
    if (f_r_mid < tol) {
      r_lo = r_mid;
    } else {
      r_hi = r_mid;
    }
  }
  double mu_right = r_lo;

  // Bisection for left boundary f(mu_left) > -tol
  // by iterating (l_lo, l_hi) while enforcing
  //     f(l_lo) <= -tol and f(l_hi) > -tol.
  double l_lo = mu_lo;
  double l_hi = mu_hi;
  double f_l_lo = f_lo;

  // extend l_lo until f(l_lo) <= -tol to ensure that
  // we cover the entire acceptable region for left boundary
  while (f_l_lo > -tol) {
    l_hi = l_lo;
    l_lo -= delta;
    f_l_lo = eval_f(l_lo);
  }

  for (int it = 0; it < max_bisection_iter and (l_hi - l_lo) > mu_width_tol; ++it) {
    double l_mid = 0.5 * (l_lo + l_hi);
    double f_l_mid = eval_f(l_mid);
    if (f_l_mid > -tol) {
      l_hi = l_mid;
    } else {
      l_lo = l_mid;
    }
  }
  double mu_left = l_hi;

  double mu = 0.5 * (mu_left + mu_right);
  return {mu, eval_f(mu), mu_left, mu_right};
}

} // namespace detail

template<nda::Array Array_base_t>
using sArray_t = math::shm::shared_array<Array_base_t>;
using Array_view_3D_t = nda::array_view<ComplexType, 3>;
using Array_view_4D_t = nda::array_view<ComplexType, 4>;
using Array_view_5D_t = nda::array_view<ComplexType, 5>;
using Array_view_6D_t = nda::array_view<ComplexType, 6>;
/// A read-only view of node-replicated memory (ΔH0, ΔH(iω)), or std::nullopt for a zero or absent term.
using opt_const_view_4D_t = std::optional<nda::array_const_view<ComplexType, 4>>;
using opt_const_view_5D_t = std::optional<nda::array_const_view<ComplexType, 5>>;

/**
 * Processor grid and block size for the ω-side band-basis arrays of the Dyson
 * equation, Sigma(iw) and G(iw), over the (w, s, k, i, j) axes. Note the pool
 * tolerance is 0.4 here, not the 0.2 used on the tau side.
 *
 * Kept in one place because the up-front SCF distribution report has to agree
 * with what simple_dyson::solve_dyson actually allocates.
 * @return {pgrid, bsize}
 */
inline auto dyson_omega_proc_grid(long nproc, long nw, long nkpts_ibz, int nbnd)
-> std::tuple<std::array<long, 5>, std::array<long, 5>> {
  int np = nproc;
  int nwpools = utils::find_proc_grid_max_npools(np, nw, 0.4);
  np /= nwpools;
  int nkpools = utils::find_proc_grid_max_npools(np, nkpts_ibz, 0.4);
  np /= nkpools;
  int np_i = utils::find_proc_grid_min_diff(np, 1, 1);
  int np_j = np / np_i;

  std::array<long, 5> w_pgrid = {nwpools, 1, nkpools, np_i, np_j};
  long ibsize = std::min({1024, nbnd/np_i, nbnd/np_j});
  std::array<long, 5> w_bsize = {1, 1, 1, ibsize, ibsize};

  return std::make_tuple(w_pgrid, w_bsize);
}

/**
 * Processor grid for the tau-side band-basis arrays over the (w/t, s, k, i, j)
 * axes: the G(iw) redistribute target and G(tau) in simple_dyson::solve_dyson,
 * and the tau->w input array of distributed_tau_to_w below. The redistribute in
 * solve_dyson depends on the two grids agreeing, so both sites derive it here.
 */
inline auto dyson_tau_proc_grid(long nproc, long nkpts_ibz)
-> std::array<long, 5> {
  int np = nproc;
  long nkpools = utils::find_proc_grid_max_npools(np, nkpts_ibz, 0.2);
  np /= nkpools;
  long np_i = utils::find_proc_grid_min_diff(np, 1, 1);
  long np_j = np / np_i;

  return std::array<long, 5>{1, 1, nkpools, np_i, np_j};
}

// check_leakage gates the IAFT leakage diagnostic (small but non-negligible cost). staging: see redistribute_staging_t.
template<math::shm::SharedArray sArr_t>
auto distributed_tau_to_w(mpi3::communicator& comm,
                          const sArr_t& X_tau_shm,
                          const imag_axes_ft::IAFT& FT,
                          std::array<long, 5> w_grid, std::array<long, 5> w_bsize={0},
                          bool check_leakage = true,
                          math::nda::redistribute_staging_t<ComplexType>* staging = nullptr)
  requires( ::nda::get_rank<std::decay_t<sArr_t>> == 5 ) {
  decltype(nda::range::all) all;
  using math::nda::make_distributed_array;
  using Array_5D_t = nda::array<ComplexType, 5>;
  auto [nts, ns, nkpts, nbnd, _] = X_tau_shm.shape();
  auto nw = FT.nw_f();

  auto t_pgrid = dyson_tau_proc_grid(comm.size(), nkpts);

  auto dX_wskij = make_distributed_array<Array_5D_t>(comm, t_pgrid,
                                                     {nw, ns, nkpts, nbnd, nbnd});
  auto [nw_loc, ns_loc, nk_loc, ni_loc, nj_loc] = dX_wskij.local_shape();
  auto k_rng = dX_wskij.local_range(2);
  auto i_rng = dX_wskij.local_range(3);
  auto j_rng = dX_wskij.local_range(4);

  {
    nda::array<ComplexType, 5> X_t_sub(nts, ns, nk_loc, ni_loc, nj_loc);
    X_t_sub = X_tau_shm.local()(all, all, k_rng, i_rng, j_rng);

    // Leakage of this rank's (k,i,j) slab; check_leakage takes the max over comm. Skipped when X is exactly zero
    // on all ranks (static self-energy).
    int is_nonzero = check_leakage and nda::sum(X_t_sub) != ComplexType(0.0);   // true if this slab is nonzero
    comm.all_reduce_in_place_n(&is_nonzero, 1, mpi3::max<>{});
    if (is_nonzero) FT.check_leakage(X_t_sub, imag_axes_ft::fermion, std::addressof(comm), "self-energy");

    auto X_w_loc = dX_wskij.local();
    FT.tau_to_w(X_t_sub, X_w_loc, imag_axes_ft::fermion);
  }

  auto dX_wskij_out = make_distributed_array<Array_5D_t>(
      comm, w_grid, {nw, ns, nkpts, nbnd, nbnd}, w_bsize);
  math::nda::redistribute(dX_wskij, dX_wskij_out, ComplexType(1.0), ComplexType(0.0), staging);
  return dX_wskij_out;
}

/**
 * A_ij <- (A_ij + A_ij^dagger)/2 over the last two axes of A_ij.
 */
template<nda::MemoryArray Array_t>
void hermitize_in_tau(Array_t &&A_ij, std::string name="") {
  constexpr int rank = ::nda::get_rank<Array_t>;
  using value_type = typename std::decay_t<Array_t>::value_type;
  if (name != "")
    app_log(4, "Explicitly make {} Hermitian.", name);
  utils::check(A_ij.shape(rank-1)==A_ij.shape(rank-2),
               "hermitize_in_tau: Incorrect dimensions of {} for the last axes = ({}, {})",
               name, A_ij.shape(rank-2), A_ij.shape(rank-1));
  long nbnd = A_ij.shape(rank-1);
  long dim0 = std::accumulate(A_ij.shape().begin(), A_ij.shape().end()-2, 1, std::multiplies<>{});
  auto A_Iij = nda::reshape(A_ij, std::array<long,3>{dim0,nbnd,nbnd});
  nda::array<value_type, 2> buffer(nbnd, nbnd);
  for (long I=0; I<dim0; ++I) {
    buffer = ( A_Iij(I,nda::ellipsis{}) + nda::conj(nda::transpose(A_Iij(I,nda::ellipsis{}))) ) * 0.5;
    A_Iij(I,nda::ellipsis{}) = buffer;
  }
}

/**
 * hermitize_in_tau of a node-shared array, with the matrices split between the ranks of node_comm (every rank of the
 * node calls it). Called by scf_loop for F, K, Sigma, Dm and G; the matrices are independent, so the result is
 * bitwise that of the serial call.
 */
template<typename sArray>
void hermitize_in_tau_node_parallel(mpi3::shared_communicator &node_comm, sArray &sA, std::string name="") {
  auto shape = sA.shape();
  long dim0 = 1;
  for (size_t i = 0; i + 2 < shape.size(); ++i) dim0 *= shape[i];
  long nbnd = shape[shape.size()-1];
  // 1. This rank's slice [I_begin, I_end) of the leading-axes-flattened matrices
  auto [I_begin, I_end] = itertools::chunk_range(0, dim0, long(node_comm.size()), long(node_comm.rank()));
  auto A_Iij = nda::reshape(sA.local(), std::array<long,3>{dim0, nbnd, nbnd});
  sA.win().fence();
  // 2. A <- (A + A^dagger)/2 on the slice
  hermitize_in_tau(A_Iij(nda::range(I_begin, I_end), nda::ellipsis{}), name);
  sA.win().fence();
}

auto get_mf_MOs(utils::mpi_context_t<mpi3::communicator> &context, mf::MF &mf)
  -> std::tuple<sArray_t<Array_view_4D_t>, sArray_t<Array_view_3D_t> >;

void update_MOs(sArray_t<Array_view_4D_t> &sMO_skij, sArray_t<Array_view_3D_t> &sE_ski,
                const sArray_t<Array_view_4D_t> &sF_skij, const sArray_t<Array_view_4D_t> &sS_skij,
                nda::array_const_view<int, 1> nbnd_k);

void update_Dm(sArray_t<Array_view_4D_t> &sDm_skij,
               const sArray_t<Array_view_4D_t> &sMO_skij, const sArray_t<Array_view_3D_t> &sE_ski,
               const double mu, const double beta);

void update_G(sArray_t<Array_view_5D_t> &sG_tskij,
              const sArray_t<Array_view_4D_t> &sMO_skia, const sArray_t<Array_view_3D_t> &sE_ska,
              double mu, const imag_axes_ft::IAFT &FT);

/**
 * Exact G(iw) = sum_a C_a C_a^dagger / (iw + mu - e_a) = [(iw + mu) S - H_MF]^-1 of a mean field with MOs C and
 * energies e (S-orthonormal), at the Matsubara nodes of FT. Called by run_lr_calc for unperturbed = "mf_dft", so that LR
 * linearizes about the exact G(iw) as in the Dyson path (simple_dyson::solve_dyson, G_w) and not about
 * tau_to_w(G(tau)), which differs from it by the omega -> tau -> omega projection of the IAFT basis (DLR and IR).
 */
void update_G_omega(sArray_t<Array_view_5D_t> &sG_wskij,
                    const sArray_t<Array_view_4D_t> &sMO_skia, const sArray_t<Array_view_3D_t> &sE_ska,
                    double mu, const imag_axes_ft::IAFT &FT);

template<nda::ArrayOfRank<5> Array_base_t>
void compute_G_from_mf(h5::group iter_grp, imag_axes_ft::IAFT &ft, sArray_t<Array_base_t> &sG_tskij);

template<typename X_t>
double update_mu(double old_mu, const mf::MF &mf, const X_t &sE_ski, double beta,
                 double mu_tol=1e-9, std::string mu_update_alg="bisection");

double compute_Nelec(double mu, const mf::MF &mf, const sArray_t<Array_view_3D_t> &sE_ski, double beta);

/**
 * Given a dynamic self-energy, solve the quasi-particle equation and update sE_ska in-place
 * @param sE_ska        - [INPUT] initial qp energies
 *                        [OUTPUT] updated qp energies
 * @param sSigma_tskij  - [INPUT] dynamic self-energy on imaginary-time axis
 * @param sVhf_skij     - [INPUT] Hartree-Fock Hamiltonian (including H0)
 * @param sMO_skia      - [INPUT] MO coefficients
 * @param mu            - [INPUT] chemical potential
 * @param FT            - [INPUT] Fourier transform driver on imaginary axes
 * @param qp_params    - [INPUT] setups for quasiparticle eqn
 * @param nbnd_k        - [INPUT] active band count per k of the tensors (nkpts,); padded bands (a >= nbnd_k(k)) are skipped and keep their input E (0 from update_MOs)
 */
void solve_qp_eqn(sArray_t<Array_view_3D_t> &sE_ska,
                  const sArray_t<Array_view_5D_t> &sSigma_tskij,
                  const sArray_t<Array_view_4D_t> &sVhf_skij,
                  const sArray_t<Array_view_4D_t> &sMO_skia,
                  double mu,
                  const imag_axes_ft::IAFT &FT, qp_params_t &qp_params,
                  nda::array_const_view<int, 1> nbnd_k);

/**
 * Given a dynamic self-energy in the primary basis, return the static approximation (Phys. Rev. Lett. 96, 226402 (2006)) of it
 * (still in the primary basis):
 *     Sigma_tskij -> Sigma_tskab -> Vcorr_skab -> Vcorr_skij
 * mode "qp_energy": off_diagonals are approximated as
 *     V_corr_ab = 0.25 * [ V_corr_ab(e_a) + V_corr_ab(e_b) + V_corr_ba(e_b)* + V_corr_ba(e_a)* ]
 * mode "fermi": off-diagonals are approximated by V_corr(w=0)
 * @param sSigma_tskij - [INPUT] dynamic self-energy
 * @param sMO_skia     - [INPUT] MO coefficients
 * @param sE_ska       - [INPUT] quasi-particle energies
 * @param mu           - [INPUT] chemical potential
 * @param FT           - [INPUT] Fourier transform driver on imaginary axes
 * @param qp_params   - [INPUT] setups for quasi-paritcle eqn, including mode "qp_energy" or mode "fermi"
 * @param nbnd_k       - [INPUT] active band count per k of the tensors (nkpts,); the MO matrix is inverted on the active bands [0, nbnd_k(k)) only
 * @return static approximation to the dynamic self-energy in the primary basis
 */
auto qp_approx(const sArray_t<Array_view_5D_t> &sSigma_tskij,
               const sArray_t<Array_view_4D_t> &sMO_skia,
               const sArray_t<Array_view_3D_t> &sE_ska, double mu,
               const imag_axes_ft::IAFT &FT, qp_params_t &qp_params,
               nda::array_const_view<int, 1> nbnd_k)
  -> sArray_t<Array_view_4D_t>;

/**
 * q-aware linear-response static (QPGW) approximation of a dynamic ΔΣ.
 *
 * Statifies the linear-response self-energy ΔΣ_k(iω), which is a (k+q ← k)
 * block, into a static ΔV_QPGW(k) with the unperturbed (frozen) QP orbitals /
 * energies C, ε, μ. This is the frozen-orbital linearization of qp_approx used
 * by the LR-qpGW driver mode; it reuses qp_approx's AC/Padé core unchanged but
 * needs a distinct basis-transform because the left band index contracts with
 * G(k+q) and the right with G(k):
 *
 *   ΔΣ̃_ab(z)      = [ C(k+q)† · ΔΣ_k(z) · C(k) ]_ab              (a↔k+q, b↔k)
 *   ΔV_ab         = ½[ ΔΣ̃_ab(ε_a(k+q)−μ) + ΔΣ̃_ab(ε_b(k)−μ) ]     ("qp_energy")
 *   ΔV_QPGW_ij(k) = [ (C(k+q)⁻¹)† · [Herm?] ΔV · C(k)⁻¹ ]_ij
 *
 * The explicit Hermitization ½(V+V†) is applied only at q=0 (k+q=k, an intra-k
 * block); for q≠0 (ΔV_{k+q,k})† is the −q block, so it is skipped. The two-energy
 * ½[Σ̃(ζ_a)+Σ̃(ζ_b)] symmetrization applies at all q. Cannot reuse qp_approx
 * verbatim (that uses C(k)/ε(k) on both indices, correct only for a k←k block).
 *
 * @param sDeltaSigma_tskij - [INPUT] LR self-energy ΔΣ_k(τ), (k+q ← k) block
 * @param sMO_skia          - [INPUT] frozen QP MO coefficients C
 * @param sE_ska            - [INPUT] frozen QP energies ε
 * @param mu                - [INPUT] frozen chemical potential
 * @param kpq_map           - [INPUT] k → k+q index map (nkpts,)
 * @param q_is_gamma        - [INPUT] whether q ≈ 0 (enables Hermitization)
 * @param FT                - [INPUT] imaginary-axes Fourier transform driver
 * @param qp_params         - [INPUT] AC/off-diagonal parameters (frozen qpGW run)
 * @param nbnd_k            - [INPUT] active band count per k of the tensors (nkpts,); row a of ΔV(k) is active below nbnd_k(kpq_map(k)), column b below nbnd_k(k)
 * @return static ΔV_QPGW(k) in the primary basis, (ns, nkpts, nb, nb)
 */
auto lr_qp_approx(const sArray_t<Array_view_5D_t> &sDeltaSigma_tskij,
                  const sArray_t<Array_view_4D_t> &sMO_skia,
                  const sArray_t<Array_view_3D_t> &sE_ska, double mu,
                  const nda::array<int, 1> &kpq_map, bool q_is_gamma,
                  const imag_axes_ft::IAFT &FT, const qp_params_t &qp_params,
                  nda::array_const_view<int, 1> nbnd_k)
  -> sArray_t<Array_view_4D_t>;

/**
 * Given a correlated solver, compute the dynamic self-energy and
 * solve the quasi-particle Eqn in the presence of correlated potential V_corr(w) in MO basis
 * Specifically, this functions does the following:
 * 1. compute dynamic self-energy from 'corr_solver'
 * 2. compute diagonals of V_corr(iw) in MO basis
 * 3. solve the quasiparticle equations for e_qp with V_corr(w)
 * 4. compute the new Heff using the new e_qp and MO coefficients
 * 5. update e_qp and Heff in-place
 * @tparam eri_t         - THC-ERI
 * @tparam corr_solver_t - correlated solver
 * @param mb_state       - [INPUT/OUTPUT] many-body state whose contents will be updated 
 * @param mu             - [INPUT] chemical potential
 * @param mb_solver      - [INPUT] many-body solver context
 * @param eri            - [INPUT] THC-ERI instance
 * @param FT             - [INPUT] Fourier transform driver on imaginary axes
 * @param qp_params     - [INPUT] setups for quasi-paritcle eqn
 * @param fixed_w        - [INPUT] whether to keep the screened interactions fixed from mb_state. 
 *                         If false, the dynamically screened interaction will be updated at each iteration.
 */
template<typename eri_t, typename corr_solver_t>
void add_evscf_vcorr(MBState &mb_state,
                     double mu,
                     solvers::mb_solver_t<corr_solver_t> &mb_solver,
                     eri_t &eri,
                     const imag_axes_ft::IAFT &FT,
                     qp_params_t &qp_params, 
                     bool fixed_w=false);
/**
 * Add correlated potential V_corr with static approximation to the effective quasiparticle Hamiltonian
 * The static approximation follows T. Kotani et. al., Phys. Rev. B 76, 165106 (2007) in which
 * mode "qp_energy" (mode A in Kotani's work): off_diagonals are approximated as
 *     V_corr_ab = 0.25 * [ V_corr_ab(e_a) + V_corr_ab(e_b) + V_corr_ba(e_b)* + V_corr_ba(e_a)* ]
 * mode "fermi" (mode B in Kotani's work): off-diagonals are approximated by V_corr(w=0)
 * @tparam keep_W        - whether to keep the screened interactions from corr_solver_t fixed
 * @tparam eri_t         - THC-ERI
 * @tparam corr_solver_t - correlated solver
 * @param mb_state       - [INPUT/OUTPUT] many-body state whose contents will be updated
 * @param corr_solver    - [INPUT] correlated solver instance
 * @param eri            - [INPUT] THC-ERI instance
 * @param FT             - [INPUT] Fourier transform driver on imaginary axes
 * @param mu             - [INPUT] chemical potential
 * @param qp_params     - [INPUT] setups for quasiparitcle eqn
 * @return new qp energies in share memory sE_ska(ns, nkpts, nbnd)
 */
template<typename eri_t, typename corr_solver_t>
void add_qpscf_vcorr(MBState &mb_state,
                     double mu,
                     solvers::mb_solver_t<corr_solver_t> &mb_solver,
                     eri_t &eri,
                     const imag_axes_ft::IAFT &FT,
                     qp_params_t &qp_params);

template<typename function_t>
double qp_eqn_linearized(double Vhf, function_t &Sigma, long I, double mu, double eps_ks, double eta = 0.0);
template<typename function_t>
std::tuple<double,double,bool> qp_eqn_secant(double Vhf, function_t &Sigma, long I, double mu, double eps0, int maxiter = 100, double tol = 1e-6, double eta = 0.0);
template<typename function_t>
std::tuple<double,double> qp_eqn_bisection(double Vhf, function_t &Sigma, long I, double mu, double eps0, double tol = 1e-6, double eta = 0.0);
template<typename function_t>
std::tuple<double,bool> qp_eqn_spectral(double Vhf, function_t &Sigma, long I, double mu, double eps_ks, double tol = 1e-6, double eta = 0.0);


/** Dyson-SCF utilities **/

/**
 * Update Green's function. If G_w is not nullptr, it receives the exact Dyson G(iw) of the same solve
 * (see simple_dyson::solve_dyson).
 */
template<typename dyson_type, typename X_t, typename Xt_t>
void update_G(dyson_type &dyson, const mf::MF &mf, const imag_axes_ft::IAFT &FT,
              X_t & Dm, Xt_t &G, const X_t & F, const Xt_t &Sigma, double &mu,
              bool const_mu = false, sArray_t<Array_view_5D_t>* G_w = nullptr);

/**
 * Update chemical potential (_mu) for current _F and _Sigma
 * Solve f(mu) = nelec(mu) - nelec_target = 0 using bisection method
 */
template<typename dyson_type, typename X_t, typename Xt_t>
double update_mu_bisection(double old_mu, dyson_type& dyson, const mf::MF &mf,
                           const imag_axes_ft::IAFT &FT,
                           const X_t&F, const Xt_t&Sigma);

/**
 * Update chemical potential (_mu) for current _F and _Sigma as 
 * the center of the acceptable mu interval by two bisections:
 *   1) right boundary: nelec(mu_right) - nelec_target < +mu_tol
 *   2) left boundary:  nelec(mu_left)  - nelec_target > -mu_tol
 * Return mu = 0.5 * (mu_left + mu_right)
 */
template<typename dyson_type, typename X_t, typename Xt_t>
double update_mu_midpoint(double old_mu, dyson_type& dyson, const mf::MF &mf,
                          const imag_axes_ft::IAFT &FT,
                          const X_t&F, const Xt_t&Sigma);

/**
 * Dispatch the chemical-potential update using the user-selected Dyson setting.
 */
template<typename dyson_type, typename X_t, typename Xt_t>
double update_mu(double old_mu, dyson_type& dyson, const mf::MF &mf,
                 const imag_axes_ft::IAFT &FT,
                 const X_t&F, const Xt_t&Sigma);

/**
 * Compute the total number of electrons as a function of mu and spectra
 * @param mu - [INPUT] chemical potential
 * @param spectra - [INPUT] eigenvalues of F + Sigma(iwn)
 * @param comm - [INPUT] the Matsubara sum is striped over its ranks (collective: every rank calls with the same mu)
 * @return - Nelec, the value of rank 0 of comm on every rank
 */
double compute_Nelec(double mu, const nda::array<ComplexType, 4> &spectra,
                     const mf::MF &mf, const imag_axes_ft::IAFT &FT, mpi3::communicator &comm);

/**
 * Mixing (damping or DIIS) of the effective quasiparticle Hamiltonian Heff of one qp-SCF
 * iteration, in place. Called by qp_scf_loop once per iteration. Iteration 1 is not mixed; it
 * only stores Heff as the previous accepted state of the next mixing.
 * @param context     - [INPUT] mpi context
 * @param iter_solver - [INPUT] iterative solver; holds the mixing state across iterations
 * @param it          - [INPUT] current iteration
 * @param h5_prefix   - [INPUT] checkpoint prefix, read only when no previous state is in memory
 * @param sHeff_skij  - [IN/OUT] quasiparticle Hamiltonian: the trial on entry, the mixed one on exit
 * @param sS_skij     - [INPUT] overlap matrix
 * @param sDm_skij    - [INPUT] density matrix of the previous accepted Hamiltonian (commutator residual)
 * @return - maximum norm of the SCF error
 */
template<typename comm_t, typename X_t>
double solve_iterative(utils::mpi_context_t<comm_t> &context, iter_scf::iter_scf_t& iter_solver,
                     long it, std::string h5_prefix, X_t &sHeff_skij, const X_t &sS_skij,
                     const X_t &sDm_skij);
/**
 * Mixing (damping or DIIS) of the static and dynamic self-energy (F, Sigma) of one Dyson-SCF
 * iteration, in place. Called by scf_loop once per iteration, between the self-energy solve and
 * the Dyson equation, and by dmft_embed (Dyson path) once per call. Iteration 1 is not mixed;
 * it only stores the state as the previous accepted state of the next mixing.
 * @param context      - [INPUT] mpi context
 * @param iter_solver  - [INPUT] iterative solver; holds the mixing state across iterations
 * @param iteration    - [INPUT] current iteration
 * @param h5_prefix    - [INPUT] checkpoint prefix, read only when no previous state is in memory
 * @param sF_skij      - [IN/OUT] static self-energy: the trial on entry, the mixed one on exit
 * @param sSigma_tskij - [IN/OUT] dynamic self-energy: the trial on entry, the mixed one on exit
 * @param FT           - [INPUT] Fourier transform driver on imaginary axes
 * @param dataset      - [INPUT] checkpoint group and dataset names of F and Sigma
 * @param sG_tskij     - [INPUT] Green's function of the previous iteration; with mu, sS_skij
 *                       and sH0_skij required for DIIS (the commutator residual), unused for damping
 * @param mu           - [INPUT] chemical potential matching sG_tskij
 * @param sS_skij      - [INPUT] overlap matrix (DIIS)
 * @param sH0_skij     - [INPUT] non-interacting Hamiltonian (DIIS)
 * @return - maximum norm of the SCF error for F and Sigma
 */
template<typename comm_t, typename X_t, typename Xt_t>
auto solve_iterative(utils::mpi_context_t<comm_t> &context, iter_scf::iter_scf_t& iter_solver,
                     long iteration, std::string h5_prefix, X_t &sF_skij, Xt_t &sSigma_tskij,
                     const imag_axes_ft::IAFT *FT,
                     std::array<std::string,3> dataset={"scf", "F_skij", "Sigma_tskij"},
                     const Xt_t* sG_tskij = nullptr, double mu = 0.0,
                     const X_t* sS_skij = nullptr, const X_t* sH0_skij = nullptr)
  -> std::tuple<double, double>;

/**
 * Cut the slices of `mix_state` for the arrays sF_skij and *sSigma_tskij, with the parameters
 * of iter_solver. Collective on context.comm. Called once per SCF run (or at the first
 * iteration after a restart) by both solve_iterative, and by dmft_embed at every call.
 * Without sSigma_tskij (null) only F is mixed: the qp SCF Heff and the embedding Vcorr.
 */
template<typename comm_t, typename X_t>
void init_mixing_state(utils::mpi_context_t<comm_t> &context, iter_scf::iter_scf_t& iter_solver,
                       iter_scf::mixing_state& mix_state, X_t &sF_skij,
                       sArray_t<Array_view_5D_t> *sSigma_tskij = nullptr);

/**
 * One element-sliced mixing step (damping or DIIS) of the node-shared windows sF_skij and
 * *sSigma_tskij with `mix_state`: the trial on entry, the accepted state on exit. Without
 * sSigma_tskij (null) only F is mixed.
 * Called by both solve_iterative, and directly by dmft_embed (qp path), which mixes (Vhf, Sigma)
 * and Vcorr with two separate states.
 * When mix_state has no previous accepted state, it is read from
 * {datasets[0]}/iter{iteration-1} of the checkpoint (datasets: group, F, Sigma).
 * @param residual_vec - residual slices of the trial (mix_state.layout), or null when mix_state.needs_residual() was false
 * @return - max|ref - out| for F and Sigma over all ranks, ref the previous accepted state
 *           (damped) or the newest trial (extrapolated)
 */
template<typename comm_t, typename X_t>
auto mix_step(utils::mpi_context_t<comm_t> &context, iter_scf::mixing_state& mix_state,
              std::string const& h5_prefix, std::array<std::string,3> const& datasets,
              long iteration, X_t &sF_skij, iter_scf::hist_vec const* residual_vec,
              sArray_t<Array_view_5D_t> *sSigma_tskij = nullptr)
  -> std::tuple<double, double>;

template<typename comm_t, typename X_t, nda::ArrayOfRank<1> Array1D>
double eval_corr_energy(comm_t& comm, const imag_axes_ft::IAFT &FT,
                        const X_t & G_shm, const X_t & Sigma_shm,
                        Array1D &k_weight);

/**
 * Evaluate the electronic grand potential from the Luttinger-Ward functional 
 * and the derived thermodynamic properties (Helmholtz free energy, entropy, 
 * electron number) using a given Dyson-SCF solution: 
 *
 *     Omega = Phi[G] - Tr[Sigma G] - Tr ln(-G0) - Tr ln(1 - G0 Sigma) , 
 *
 * Derived quantities (spin degeneracy and k-weights included throughout):
 *
 *     Helmholtz free energy  A = Omega + mu N , 
 *     entropy                S = beta (E - A) ,  
 *
 * where N is the electron number and E is the total electronic energy.
 *
 * @param comm           - [INPUT] communicator the (is, ik) and frequency loops are distributed over
 * @param dyson          - [INPUT] dyson object (provides MF, IAFT, H0, S, spectra)
 * @param sF_skij        - [INPUT] Hartree-Fock potential (see F_has_H0)
 * @param sSigma_tskij   - [INPUT] dynamic self-energy in imaginary time
 * @param elec_energies  - [INPUT] electronic energy contributions:
 *                                 [0] one-electron (H0), [1] Hartree-Fock,
 *                                 [2] correlation, [3] total
 * @param Phi_dynamical  - [INPUT] dynamical part of the Luttinger-Ward functional Phi
 * @param mu             - [INPUT] chemical potential
 * @param F_has_H0       - [INPUT] whether sF_skij already includes the non-interacting
 *                                Hamiltonian H0; if false, H0 is added internally
 * @return - thermodynamic observables (Omega, A, S, N)
 */
template<typename comm_t, typename dyson_type, typename X_t, typename Xt_t>
auto eval_thermodynamic_properties(comm_t& comm, dyson_type &dyson, 
                                   const X_t &sF_skij, const Xt_t &sSigma_tskij, 
                                   const std::vector<double> &elec_energies, double Phi_dynamical, 
                                   double mu, bool F_has_H0)
-> thermodynamics_t;

template<typename X_t, nda::ArrayOfRank<1> Array1D>
auto eval_hf_energy(const X_t &sDm_skij, const X_t &sF_skij, const X_t &sH0_skij,
                    Array1D &k_weight, bool F_has_H0=true)
                    -> std::tuple<double, double>;

template<typename dyson_type>
void write_mf_data(mf::MF &mf, const imag_axes_ft::IAFT &ft, dyson_type &dyson,
                   std::string output);
void write_mf_data(mf::MF &mf, const imag_axes_ft::IAFT &ft, hamilt::pseudopot &,
                   std::string output);

/**
 * Read the Green's function of a given iteration from a AIMBES checkpoint file.
 * @param context  - [INPUT] mpi context
 * @param filename - [INPUT] file name of the check file
 * @return std::tuple(iteration_number, Green's function in shared memory)
 */
template<typename MPI_Context_t>
auto read_greens_function(MPI_Context_t &context, mf::MF *mf,
                          std::string filename, long scf_iter=-1, std::string scf_grp = "scf")
-> sArray_t<Array_view_5D_t>;

}
#endif // COQUI_SCF_COMMON_HPP
