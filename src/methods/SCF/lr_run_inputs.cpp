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

#include "methods/SCF/lr_run_inputs.hpp"
#include "methods/ERI/thc_reader_t.hpp"
#include "methods/scr_coulomb/scr_coulomb_t.h"
#include "methods/scr_coulomb/scr_coulomb_fourier_t.h"
#include "methods/SCF/lr_precompute.hpp"
#include "methods/scr_coulomb/lr_rpa_pi.hpp"
#include "numerics/imag_axes_ft/row_interpolation.hpp"
#include "utilities/lr_utils.hpp"

// The inputs run_lr_calc and run_lr_efield_calc share, declared in lr_run_inputs.hpp: the unperturbed state, the
// screened interaction with its process-wide cache, and the lr_params fields taken from them.

namespace methods {

namespace {

/// The W operands kept by the last reuse_W call that built them (one instance per process); release_lr_W_cache() drops
/// it. lr_W_operands holds only arrays whose destructors make no MPI call, so destruction after MPI_Finalize is safe.
std::shared_ptr<lr_W_operands> W_cache;

/**
 * Why the kept W operands cannot serve this call, in words for the log ("" if they can).
 *
 * Called by load_lr_W on every rank under reuse_W. The caller guarantees that the kept operands belong to this call's
 * ground state; this checks only that they hold every operand `needs` asks for and that the shapes and the tiling are
 * those a build of this call would produce (W^loc: the impurity size `n_imp` of this call's projector, read when
 * `needs.Wloc_gs`). The tiling is checked against `comm_size` for dW_tRPQ only; the other operands are checked by shape. The
 * kept distributed arrays point to the communicator of the call that built them, so every reuse_W call must run on
 * that same communicator object, which must stay alive.
 */
std::string lr_W_cache_mismatch(lr_W_operands const& ops, lr_W_needs const& needs, imag_axes_ft::IAFT const& ft,
                                thc_reader_t& thc, long comm_size, long n_imp) {
  // 1. Every needed operand is present
  if (needs.W_tRPQ && !ops.dW_tRPQ) return "kept W lacks W_tRPQ";
  if (needs.W_full && !ops.dW_full_wqPQ) return "kept W lacks W_full";
  if (needs.Wc0 && !ops.dWc0_qPQ) return "kept W lacks W_c(iν=0)";
  if (needs.Wloc_gs && !ops.Wloc_gs_wabcd) return "kept W lacks W^loc";
  // 1b. The I/J/K chain is present iff this call asks for it, with the same counts
  if (needs.has_ijk_chain() != ops.ijk_chain.has_value()) return "kept W has another I/J/K chain setting";
  if (ops.ijk_chain && std::array<long, 3>{ops.ijk_chain->I, ops.ijk_chain->J, ops.ijk_chain->K} != needs.ijk_rows)
    return "kept W has another I/J/K chain";
  // 2. Each present operand has the shape and tiling of a build of this call
  long nkpts = thc.MF()->nkpts(), Np = thc.Np();
  long nt_half = (ft.nt_b() + 1) / 2, nw_half = (ft.nw_b() + 1) / 2;  // PH-symmetric halves of the bosonic axes
  // τ rows of dW_tRPQ and ω rows of W_full: the halves, or with the chain its |U| τ rows and J ω rows
  long nt_rows = ops.ijk_chain ? ops.ijk_chain->n_rows() : nt_half;
  long nw_rows = ops.ijk_chain ? ops.ijk_chain->J : nw_half;
  // τ tiling of dW_tRPQ from the fermionic axis, τ length from the bosonic one, as in the build
  auto [tq_pgrid, tq_bsize] = ops.ijk_chain ? utils::lr_W_q_local_dist(comm_size, nt_rows, Np)
                                            : utils::lr_W_tRPQ_dist(comm_size, ft.nt_f(), Np);
  const bool shapes_match =
      (!ops.dW_tRPQ || (ops.dW_tRPQ->global_shape() == std::array<long, 4>{nt_rows, nkpts, Np, Np} &&
                        ops.dW_tRPQ->grid() == tq_pgrid)) &&
      (!ops.dW_full_wqPQ || ops.dW_full_wqPQ->global_shape() == std::array<long, 4>{nw_rows, nkpts, Np, Np}) &&
      (!ops.dWc0_qPQ || ops.dWc0_qPQ->global_shape() == std::array<long, 3>{nkpts, Np, Np}) &&
      (!needs.Wloc_gs ||
       ops.Wloc_gs_wabcd->shape() == std::array<long, 5>{nw_half, n_imp, n_imp, n_imp, n_imp});
  return shapes_match ? "" : "kept W has another shape";
}

} // namespace

void release_lr_W_cache() { W_cache.reset(); }

lr_iter_params read_lr_iter_params(ptree const& pt, bool qp_static_sigma) {
  lr_iter_params iter_params;
  // 1. alg: GCR by default, DIIS for the qpGW map, whose Padé statification is not affine
  //    (lr_driver::lr_setup rejects GCR there)
  iter_params.alg = io::get_value_with_default<std::string>(
      pt, "iter_alg.alg", qp_static_sigma ? std::string("DIIS") : std::string("GCR"));
  utils::check(iter_params.alg == "damping" || iter_params.alg == "DIIS" ||
               iter_params.alg == "GCR",
               "read_lr_iter_params: unknown iter_alg '{}'. Must be 'damping', 'DIIS' or 'GCR'.",
               iter_params.alg);
  // 2. mixing, subspace size and DIIS warmup
  iter_params.mixing = io::get_value_with_default<double>(pt, "iter_alg.mixing", 1.0);
  // GCR: 0 lets lr_driver::lr_setup pick the capacity from the kernel.
  iter_params.max_subsp_size = static_cast<size_t>(io::get_value_with_default<long>(
      pt, "iter_alg.max_subsp_size", iter_params.alg == "GCR" ? 0 : 10));
  iter_params.diis_warmup = static_cast<size_t>(
      io::get_value_with_default<long>(pt, "iter_alg.diis_warmup", 0));
  return iter_params;
}

lr_unperturbed_state load_lr_unperturbed_state(utils::mpi_context_t<mpi3::communicator>& mpi, mf::MF& mf, imag_axes_ft::IAFT& ft,
                                               std::string const& h0_source, std::string const& prefix,
                                               std::string const& input_grp, long input_iter,
                                               std::string const& unperturbed, utils::TimerManager& init_timer) {
  // 1. Dyson solver with the requested H0 source
  utils::check(h0_source == "compute" || h0_source == "checkpoint",
               "load_lr_unperturbed_state: h0_source must be 'compute' or 'checkpoint', got '{}'", h0_source);
  init_timer.start("LR_INIT_DYSON");
  simple_dyson dyson = make_dyson_with_h0_source(h0_source, &mf, &ft, prefix);
  init_timer.stop("LR_INIT_DYSON");

  utils::memlog("load_lr_unperturbed_state: after simple_dyson ctor");

  // 2. Shared arrays of the unperturbed state
  auto sF_skij = math::shm::make_shared_array<Array_view_4D_t>(
      mpi, {mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()});
  auto sDm_skij = math::shm::make_shared_array<Array_view_4D_t>(
      mpi, {mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()});
  std::optional<math::shm::shared_array<Array_view_5D_t>> opt_sG_tskij;
  opt_sG_tskij.emplace(math::shm::make_shared_array<Array_view_5D_t>(
      mpi, {ft.nt_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()}));
  auto& sG_tskij = *opt_sG_tskij;
  auto sSigma_tskij = math::shm::make_shared_array<Array_view_5D_t>(
      mpi, {ft.nt_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()});

  utils::memlog("load_lr_unperturbed_state: after sF/sDm/sG/sSigma alloc");

  auto sG_wskij = math::shm::make_shared_array<Array_view_5D_t>(
      mpi, {ft.nw_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()});
  utils::memlog("load_lr_unperturbed_state: after sG_wskij alloc");

  // 3. G(τ), Dm, G(iω)
  double mu = 0.0;
  if (unperturbed == "mf_dft") {
    // DFT/KS mean-field reference G0 for one-shot G0W0@DFT LR. Build the MO
    // coefficients / energies from the mean field, set μ to conserve N, and
    // build G0(τ) directly (Σ=0). sF_skij and sSigma_tskij are left unused in
    // this branch. See qp_scf_common::write_mf_data for the same recipe.
    app_log(2, "Building DFT/KS mean-field reference G0 (G0W0@DFT)...");
    init_timer.start("LR_INIT_UPDATE_G");
    auto [sMO_skia, sE_ska] = get_mf_MOs(mpi, mf);
    mu = update_mu(0.0, mf, sE_ska, ft.beta());
    app_log(2, "  DFT reference mu = {:.8f}", mu);
    update_G(sG_tskij, sMO_skia, sE_ska, mu, ft);
    update_Dm(sDm_skij, sMO_skia, sE_ska, mu, ft.beta());
    update_G_omega(sG_wskij, sMO_skia, sE_ska, mu, ft);
    mpi.comm.barrier();
    init_timer.stop("LR_INIT_UPDATE_G");
  } else {
    // Read F and Sigma from checkpoint
    init_timer.start("LR_INIT_READ_SCF");
    chkpt::read_scf(mpi.node_comm, sF_skij, sSigma_tskij, mu,
                    prefix, input_grp, input_iter);
    mpi.comm.barrier();
    init_timer.stop("LR_INIT_READ_SCF");

    // Compute G from F and Sigma via Dyson equation
    app_log(2, "Computing unperturbed Green's function from checkpoint...");
    app_log(2, "  h0_source = {}", h0_source);
    app_log(2, "  mu = {:.8f}", mu);
    init_timer.start("LR_INIT_UPDATE_G");
    update_G(dyson, mf, ft, sDm_skij, sG_tskij, sF_skij, sSigma_tskij, mu, true, &sG_wskij);
    mpi.comm.barrier();
    init_timer.stop("LR_INIT_UPDATE_G");
  }

  return lr_unperturbed_state{std::move(dyson), std::move(sF_skij), std::move(sDm_skij), std::move(opt_sG_tskij),
                              std::move(sSigma_tskij), std::move(sG_wskij), mu};
}

lr_W_inputs load_lr_W(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc, imag_axes_ft::IAFT const& ft,
                      std::string const& input_file, std::string const& input_grp, ptree const& pt,
                      lr_W_needs const& needs, bool recompute_W, bool reuse_W,
                      std::string const& screened_interaction_file, std::string const& unperturbed,
                      sArray_t<Array_view_5D_t>* sG_tskij, MBState* mb_local, utils::TimerManager& init_timer) {
  auto mf = thc.MF();
  lr_W_inputs W;
  // An LR run must reproduce the divergence treatment of the ground state it
  // linearizes: the q→0 head of Σ_GW is the exchange Madelung term screened by
  // ε⁻¹, so the correlation and exchange corrections only cancel (exactly, in a
  // metal) when both are built the way the unperturbed run built them. Hence
  // neither is a free parameter here — both come from the checkpoint. The one
  // exception is unperturbed='mf_dft', where W0 is built fresh from the DFT G0
  // and the mean-field checkpoint carries no ground-state value to inherit.
  utils::check(unperturbed == "mf_dft" or !io::check_child_exists(pt, "div_treatment"),
               "load_lr_W: 'div_treatment' is not accepted for unperturbed='{}'. "
               "The LR run always reuses the ground-state value read from "
               "'{}/div_treatment' in {}, so that ΔΣ matches how Σ was built. "
               "Remove the argument (it is only meaningful for unperturbed='mf_dft').",
               unperturbed, input_grp, input_file);
  // Exchange side: needed whenever ΔF carries exchange, independently of W.
  // Absent on pre-stash checkpoints, in which case this falls back to "gygi".
  W.hf_div_treatment = read_hf_div_treatment(mpi, input_file, input_grp);
  const long n_imp = needs.Wloc_gs ? mb_local->proj_boson.value().nImpOrbs() : 0;  // read only for the W^loc shape check
  if (needs.any()) {
    init_timer.start("LR_INIT_LOAD_W");
    if (unperturbed == "mf_dft") {
      // G0W0@DFT: W0 is the RPA screened interaction built from the DFT G0.
      // The checkpoint holds no scGW W (or div_treatment), so recompute and
      // take div_treatment from params (default matches the C++ default).
      utils::check(screened_interaction_file.empty(),
                   "load_lr_W: unperturbed='mf_dft' builds W0 from G0 (RPA); "
                   "screened_interaction_file must not be set.");
      recompute_W = true;
      W.div_treatment = io::get_value_with_default<std::string>(pt, "div_treatment", "gygi");
    } else {
      W.div_treatment = read_div_treatment(mpi, input_file, input_grp);
    }
    // reuse_W: the caller guarantees that the kept operands belong to this call's ground state and THC. They are
    // used only if every rank keeps a set that holds what this call needs (a release on some ranks rebuilds on all).
    bool reuse_W_done = false;
    if (reuse_W) {
      const bool kept = (W_cache != nullptr);
      std::string mismatch = kept ? lr_W_cache_mismatch(*W_cache, needs, ft, thc, mpi.comm.size(), n_imp) : "";
      int usable = (kept && mismatch.empty()) ? 1 : 0;
      mpi.comm.all_reduce_in_place_n(&usable, 1, std::plus<>{});
      reuse_W_done = (usable == mpi.comm.size());  // reuse is done only if the kept operands serve this call on all ranks
      if (reuse_W_done) {
        app_log(1, "reuse_W: W operands reused");
        W.ops = W_cache;
      } else {
        if (!kept) app_log(1, "reuse_W: building W (nothing kept)");
        else if (!mismatch.empty()) app_log(1, "reuse_W: rebuilding W ({})", mismatch);
        else app_log(1, "reuse_W: rebuilding W (kept W is not usable on every rank)");
      }
    }
    if (!reuse_W_done) {
      // W is not reused from memory, either recompute or read from file
      W.ops = std::make_shared<lr_W_operands>();
      if (reuse_W) W_cache = W.ops;  // replaces any kept set; filled in place by build_lr_W_operands (W^loc by run_lr_calc)
      if (recompute_W) {
        // Recompute W using Green's functions
        app_log(2, "Recomputing W from checkpoint Green's function ({})...",
                mb_local != nullptr ? "GW+EDMFT: RPA + upfolded local polarizabilities" : "RPA");
        utils::check(sG_tskij != nullptr, "load_lr_W: recompute_W needs G(tau)");
        auto [dW, eps_inv, eps_inv_w] = recompute_W_and_eps_inv_head(
            mpi, thc, ft, *sG_tskij, W.div_treatment, mb_local);
        W.opt_dWc_wqPQ.emplace(std::move(dW));
        W.ops->eps_inv_head = std::move(eps_inv);
        W.ops->eps_inv_head_w = std::move(eps_inv_w);
      } else {
        // Read W from disk
        auto [dW, eps_inv, eps_inv_w, div_str] = lr_load_W_omega(
            mpi, thc, ft, input_file, input_grp, screened_interaction_file);
        W.opt_dWc_wqPQ.emplace(std::move(dW));
        W.ops->eps_inv_head = std::move(eps_inv);
        W.ops->eps_inv_head_w = std::move(eps_inv_w);
        // W carries its own stash; a disagreement means the W file and the
        // checkpoint came from different runs, and Σ would mix two treatments.
        // (mf_dft always recomputes W, so this branch reads the checkpoint value.)
        utils::check(div_str == W.div_treatment,
                     "load_lr_W: div_treatment mismatch. The screened interaction "
                     "reports '{}' while '{}/div_treatment' in {} reports '{}'. The two "
                     "must come from the same ground-state run.",
                     div_str, input_grp, input_file, W.div_treatment);
        W.div_treatment = div_str;
      }
    }
    init_timer.stop("LR_INIT_LOAD_W");
  }
  return W;
}

namespace {

/**
 * The I/J/K chain (solvers::ijk_chain_t) of the LR-GW kernel, built from the ground state alone.
 *
 * Called by build_lr_W_operands when `needs.ijk_rows` is set, once per W build and before Z is added to W_c(iν). It
 * exists because the chain needs three ground-state bases (W_c(ν), Π(τ), Σ(τ)) and the rows and matrices derived from
 * them, which no other part of the LR setup holds. Steps:
 *   1. J: basis of W_c(iν) on the half-ν axis, TSQR over the local (q, P, Q) columns of the q-dist array
 *   2. K: basis of Σ(τ) on the 81 fermion τ, TSQR over the (s, k, i, j) columns striped over the ranks
 *   3. I: basis of Π(τ) on the half-τ axis; Π = ½ ΔΠ[G; ΔG = G] (lr_rpa_pi at Q = 0, bilinear in its two G slots) on the
 *      dense G^R cache, redistributed to the τ-undivided FT buffer layout, TSQR
 *   4. rows (pivoted QR) and interpolants E = U_r (U_r[rows])^{-1}, computed on rank 0 and broadcast
 *   5. U = I ∪ K_b, F = Twt[J,:] C_Π (columns scattered to U), D = Ttw[U,:] C_W, M_head = Ttw C_W, C_Σ
 * A step whose count is the full extent is not sampled (rows = all, identity interpolant).
 */
solvers::ijk_chain_t build_ijk_chain(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                     imag_axes_ft::IAFT const& ft, std::array<long, 3> const& counts,
                                     lr_W_operands::dArr_4D_t& dWc_wqPQ,
                                     math::shm::shared_array<nda::array_view<ComplexType, 5>> const& sG_tskij,
                                     math::shm::shared_array<nda::array_view<ComplexType, 5>> const& sSigma_tskij) {
  using local_Array_4D_t = nda::array<ComplexType, 4>;
  auto& comm = mpi.comm;
  solvers::ijk_chain_t chain;
  chain.nt_f = ft.nt_f();
  chain.nt_half = (ft.nt_b() + 1) / 2;
  chain.nw_half = (ft.nw_b() + 1) / 2;
  chain.I = counts[0]; chain.J = counts[1]; chain.K = counts[2];
  utils::check(chain.I >= 1 and chain.I <= chain.nt_half, "ijk_rows: I = {} must be in [1, {}] (half τ points)",
               chain.I, chain.nt_half);
  utils::check(chain.J >= 1 and chain.J <= chain.nw_half, "ijk_rows: J = {} must be in [1, {}] (half ν points)",
               chain.J, chain.nw_half);
  utils::check(chain.K >= 1 and chain.K <= chain.nt_f, "ijk_rows: K = {} must be in [1, {}] (fermion τ points)",
               chain.K, chain.nt_f);
  utils::check(dWc_wqPQ.grid()[0] == 1 and dWc_wqPQ.local_shape()[0] == chain.nw_half,
               "ijk_rows: the raw W_c(iν) must have its ν axis undivided (grid[0] = {})", dWc_wqPQ.grid()[0]);

  // Rows of the leading axis (n points) of the basis U, and the interpolant of rank r; rank 0 computes, all ranks get it
  auto select = [&](nda::matrix<ComplexType> const& U, long r, std::string const& name)
      -> std::pair<std::vector<long>, nda::matrix<ComplexType>> {
    long n = U.extent(0);
    std::vector<long> rows(r);
    nda::matrix<ComplexType> E(n, r);
    double cond = 0.0;
    if (r == n) {
      for (long i = 0; i < n; ++i) rows[i] = i;
      E() = ComplexType(0.0);
      for (long i = 0; i < n; ++i) E(i, i) = ComplexType(1.0);  // every point sampled: no interpolation
    } else {
      if (comm.rank() == 0) {
        rows = imag_axes_ft::pivoted_rows(U, r);
        E = imag_axes_ft::row_interpolant(U, rows, &cond);
      }
      comm.broadcast_n(rows.data(), r, 0);
      comm.broadcast_n(E.data(), E.size(), 0);
      comm.broadcast_n(&cond, 1, 0);
    }
    std::string list;
    for (auto x : rows) list += std::to_string(x) + " ";
    app_log(2, "  ijk_chain {}: {} of {} rows, cond(U_r[rows]) = {:.3e}, rows = {}", name, r, n, cond, list);
    return {std::move(rows), std::move(E)};
  };
  auto log_basis = [&](nda::vector<double> const& s, std::string const& name) {
    utils::check(s.size() >= 3, "ijk_rows: the {} basis has only {} singular values, need at least 3 to log them", name, s.size());
    app_log(2, "  ijk_chain {} basis: singular values s_0 = {:.3e}, s_k/s_0 at the last 3 k = {:.3e} {:.3e} {:.3e}", name,
            s(0), s(s.size() - 3) / s(0), s(s.size() - 2) / s(0), s(s.size() - 1) / s(0));
  };

  // 1. J: W_c(ν), rows = ν points, columns = local (q, P, Q)
  nda::matrix<ComplexType> C_W;
  {
    auto Wloc = dWc_wqPQ.local();
    long ncols = Wloc.size() / chain.nw_half;
    auto X = nda::reshape(Wloc, std::array<long, 2>{chain.nw_half, ncols});
    auto [U, s] = imag_axes_ft::tsqr_left_basis(comm, nda::array_const_view<ComplexType, 2>(X));
    log_basis(s, "J (W_c(ν))");
    std::tie(chain.rows_J, C_W) = select(U, chain.J, "J");
  }

  // 2. K: Σ(τ), rows = fermion τ, columns = (s, k, i, j) striped over the ranks
  nda::matrix<ComplexType> C_Sigma;
  {
    auto Sloc = sSigma_tskij.local();
    long ncols = long(Sloc.size()) / chain.nt_f;
    auto S2 = nda::reshape(Sloc, std::array<long, 2>{chain.nt_f, ncols});
    auto [c0, c1] = itertools::chunk_range(0, ncols, long(comm.size()), long(comm.rank()));
    auto X = nda::array_const_view<ComplexType, 2>(S2(nda::range::all, nda::range(c0, c1)));
    auto [U, s] = imag_axes_ft::tsqr_left_basis(comm, X);
    log_basis(s, "K (Σ(τ))");
    std::tie(chain.rows_K, C_Sigma) = select(U, chain.K, "K");
  }

  // 3. I: Π(τ) = ½ ΔΠ[G; G] at Q = 0, rows = half-τ points
  nda::matrix<ComplexType> C_Pi;
  {
    auto [dG_tsRPQ, dG_mtau_tsRPQ] = lr_precompute_G_R_pair(sG_tskij.local(), thc);
    solvers::lr_rpa_pi pi0(nda::zeros<double>(3));
    auto dPi_tqPQ = pi0.evaluate_lr_Pi(sG_tskij.local(), sG_tskij.local(), thc, dG_tsRPQ, dG_mtau_tsRPQ);
    dG_tsRPQ.reset();
    dG_mtau_tsRPQ.reset();
    // τ-undivided layout for the TSQR
    auto [b_pgrid, b_bsize] = solvers::scr_coulomb_fourier_t::ft_buffer_dist(comm.size(), dPi_tqPQ.global_shape());
    auto Pi_buf = math::nda::make_distributed_array<local_Array_4D_t>(comm, b_pgrid, dPi_tqPQ.global_shape(), b_bsize);
    math::nda::redistribute(dPi_tqPQ, Pi_buf);
    dPi_tqPQ.reset();
    auto Ploc = Pi_buf.local();
    long ncols = Ploc.size() / chain.nt_half;
    auto X = nda::reshape(Ploc, std::array<long, 2>{chain.nt_half, ncols});
    auto [U, s] = imag_axes_ft::tsqr_left_basis(comm, nda::array_const_view<ComplexType, 2>(X));
    log_basis(s, "I (Π(τ))");
    std::tie(chain.rows_I, C_Pi) = select(U, chain.I, "I");
  }

  // 5. U = I ∪ K_b (K_b: the half row that serves a fermion τ)
  std::vector<char> in_U(chain.nt_half, 0);
  for (auto t : chain.rows_I) in_U[t] = 1;
  for (auto t : chain.rows_K) in_U[std::min(t, chain.nt_f - 1 - t)] = 1;
  chain.Sigma_out.assign(chain.nt_f, 0);
  for (auto t : chain.rows_K) chain.Sigma_out[t] = 1;
  // The rows of U in pool blocks of the τ tiling, each pool with about the same I rows and K passes
  {
    std::vector<long> U;
    std::vector<char> in_I(chain.nt_half, 0);
    for (auto t : chain.rows_I) in_I[t] = 1;
    std::vector<char> U_in_I;
    std::vector<int> U_passes;
    for (long t = 0; t < chain.nt_half; ++t) {
      if (not in_U[t]) continue;
      U.push_back(t);
      U_in_I.push_back(in_I[t]);
      // forward pass at fermion τ = t, backward pass at nt_f-1-t (not at the midpoint), as in lr_gw::_eval_sigma_Rspace
      U_passes.push_back(int(chain.Sigma_out[t]) + int(t < chain.nt_f / 2 and chain.Sigma_out[chain.nt_f - 1 - t]));
    }
    long npools = std::get<0>(utils::lr_W_q_local_dist(comm.size(), long(U.size()), thc.Np()))[0];
    chain.t_rows = solvers::balance_rows_over_pools(U, U_in_I, U_passes, npools);
    // I rows (ΔΠ) and K passes (ΔΣ) of each τ pool
    std::vector<long> I_of_t(chain.nt_half, 0), passes_of_t(chain.nt_half, 0);
    for (size_t r = 0; r < U.size(); ++r) {
      I_of_t[U[r]] = U_in_I[r];
      passes_of_t[U[r]] = U_passes[r];
    }
    std::string loads;
    for (long g = 0; g < npools; ++g) {
      auto [r0, r1] = itertools::chunk_range(0, long(U.size()), npools, g);
      long nI = 0, nP = 0;
      for (long r = r0; r < r1; ++r) {
        nI += I_of_t[chain.t_rows[r]];
        nP += passes_of_t[chain.t_rows[r]];
      }
      loads += fmt::format(" {}|{}", nI, nP);
    }
    app_log(1, "  ijk_chain: τ pools ({}), I rows|K passes per pool:{}", npools, loads);
  }
  long nU = chain.t_rows.size();
  std::vector<long> row_of_t(chain.nt_half, -1);  // position of half-τ t in U
  for (long r = 0; r < nU; ++r) row_of_t[chain.t_rows[r]] = r;
  chain.Pi_row.assign(nU, 0);
  for (long r = 0; r < nU; ++r)
    chain.Pi_row[r] = std::binary_search(chain.rows_I.begin(), chain.rows_I.end(), chain.t_rows[r]);

  // F = Twt[J,:] C_Π on the I columns, scattered to the U columns
  auto Twt_pos = ft.Twt_pos_bb();
  auto Ttw_pos = ft.Ttw_pos_bb();
  nda::matrix<ComplexType> Twt_J(chain.J, chain.nt_half), F_JI(chain.J, chain.I);
  for (long j = 0; j < chain.J; ++j)
    for (long t = 0; t < chain.nt_half; ++t) Twt_J(j, t) = Twt_pos(chain.rows_J[j], t);
  nda::blas::gemm(Twt_J, C_Pi, F_JI);
  chain.F_JU = nda::matrix<ComplexType>(chain.J, nU);
  chain.F_JU() = ComplexType(0.0);
  for (long k = 0; k < chain.I; ++k) {
    long r = row_of_t[chain.rows_I[k]];
    for (long j = 0; j < chain.J; ++j) chain.F_JU(j, r) = F_JI(j, k);
  }
  // D = Ttw[U,:] C_W (|U| × J), M_head = Ttw C_W (nt_half × J)
  nda::matrix<ComplexType> Ttw_U(nU, chain.nw_half);
  for (long r = 0; r < nU; ++r)
    for (long w = 0; w < chain.nw_half; ++w) Ttw_U(r, w) = Ttw_pos(chain.t_rows[r], w);
  chain.D_UJ = nda::matrix<ComplexType>(nU, chain.J);
  nda::blas::gemm(Ttw_U, C_W, chain.D_UJ);
  chain.M_head_tJ = nda::matrix<ComplexType>(chain.nt_half, chain.J);
  nda::blas::gemm(Ttw_pos, C_W, chain.M_head_tJ);
  if (chain.K < chain.nt_f) chain.C_Sigma_tK = std::move(C_Sigma);
  app_log(1, "  ijk_chain: I/J/K = {}/{}/{}, |U| = {} half-τ rows", chain.I, chain.J, chain.K, nU);
  return chain;
}

} // namespace

void build_lr_W_operands(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                         imag_axes_ft::IAFT const& ft, lr_W_needs const& needs, lr_W_inputs& W,
                         sArray_t<Array_view_5D_t> const* sG_tskij, sArray_t<Array_view_5D_t> const* sSigma_tskij) {
  if (!W.opt_dWc_wqPQ) return;  // no W is needed, or W.ops came from the reuse_W cache
  auto& ops = *W.ops;
  auto& dWc_wqPQ = *W.opt_dWc_wqPQ;
  utils::TimerManager timer;
  for (auto& v : {"W_TAU", "W_FULL", "W_TRPQ", "WC0", "IJK_CHAIN"}) timer.add(v);
  utils::memlog("build_lr_W_operands: before");

  // 1. W_c(iν=0) for HSEX, taken from the correlation-only W_c (before Z is added in place below)
  if (needs.Wc0) {
    timer.start("WC0");
    ops.dWc0_qPQ.emplace(lr_precompute_Wc_static(dWc_wqPQ));
    // eps_inv_head_w holds ε⁻¹ - 1, q→0 extrapolated, on the PH-symmetric ω half-axis whose index 0 is ν = 0.
    ops.hsex_head_factor = 1.0 + ops.eps_inv_head_w(0).real();
    app_log(1, "  HSEX ε⁻¹(iν=0) = {:.6f}", ops.hsex_head_factor);
    timer.stop("WC0");
  }

  // 1b. The I/J/K chain (approximate derivative), from the raw W_c(iν) before Z is added
  if (needs.has_ijk_chain()) {
    utils::check(needs.W_tRPQ and needs.W_full and sG_tskij != nullptr and sSigma_tskij != nullptr,
                 "build_lr_W_operands: ijk_rows needs W_tRPQ, W_full, G(τ) and Σ(τ)");
    timer.start("IJK_CHAIN");
    ops.ijk_chain.emplace(build_ijk_chain(mpi, thc, ft, needs.ijk_rows, dWc_wqPQ, *sG_tskij, *sSigma_tskij));
    timer.stop("IJK_CHAIN");
  }
  auto const* chain = ops.ijk_chain ? &*ops.ijk_chain : nullptr;

  if (needs.W_tRPQ) {
    // 2. One ω→τ, landing directly on the LR τ tiling (the canonical q-local (t,q,P,Q) tiling every τ-side operand
    //    shares: a W_c on a different tiling makes the fused ΔΣ pairing abort). The ω array survives it only when the
    //    ΔW Dyson needs it as W_full; otherwise the FT releases it before allocating the output.
    timer.start("W_TAU");
    // With the chain only the |U| rows of chain->t_rows are transformed, by the rows of Ttw (all ν, no interpolation)
    auto [tq_pgrid, tq_bsize] = chain ? utils::lr_W_q_local_dist(mpi.comm.size(), chain->n_rows(), thc.Np())
                                      : utils::lr_W_tRPQ_dist(mpi.comm.size(), ft.nt_f(), thc.Np());
    nda::matrix<ComplexType> Ttw_U;
    if (chain) {
      auto Ttw_pos = ft.Ttw_pos_bb();
      Ttw_U = nda::matrix<ComplexType>(chain->n_rows(), Ttw_pos.extent(1));
      for (long r = 0; r < chain->n_rows(); ++r)
        for (long w = 0; w < Ttw_pos.extent(1); ++w) Ttw_U(r, w) = Ttw_pos(chain->t_rows[r], w);
    }
    solvers::scr_coulomb_fourier_t setup_ft(&ft);
    auto dW_tqPQ = setup_ft.w_to_tau(dWc_wqPQ, tq_pgrid, tq_bsize, /*reset_input=*/!needs.W_full,
                                     __app_verbosity__ >= 3, chain ? &Ttw_U : nullptr);
    // 3. W_full(iω) = W_c(iω) + Z(q) in place, only after the τ copy and the ν = 0 slice have been taken
    timer.stop("W_TAU");
    if (needs.W_full) {
      timer.start("W_FULL");
      lr_precompute_W_full(dWc_wqPQ, thc);
      if (chain) {
        // Copy the J rows of W_full(iν) into the same slot (same grid and block size), then drop the dense array
        utils::check(dWc_wqPQ.grid()[0] == 1, "build_lr_W_operands: W_full must have its ν axis undivided for ijk_rows");
        auto gshape = dWc_wqPQ.global_shape();
        gshape[0] = chain->J;
        auto W_J = math::nda::make_distributed_array<nda::array<ComplexType, 4>>(
            mpi.comm, dWc_wqPQ.grid(), gshape, dWc_wqPQ.block_size());
        for (long j = 0; j < chain->J; ++j) W_J.local()(j, nda::ellipsis{}) = dWc_wqPQ.local()(chain->rows_J[j], nda::ellipsis{});
        dWc_wqPQ.reset();
        ops.dW_full_wqPQ.emplace(std::move(W_J));
      } else {
        ops.dW_full_wqPQ.emplace(std::move(dWc_wqPQ));
      }
      timer.stop("W_FULL");
    }

    // 4. q→R in place on the τ copy: W_c(t,R,P,Q)
    timer.start("W_TRPQ");
    ops.dW_tRPQ.emplace(lr_precompute_W_tRPQ(dW_tqPQ, thc));
    timer.stop("W_TRPQ");
  }

  // 5. The raw W_c(iω) is consumed: moved into W_full, released by the ω→τ transform, or only a source of the ν = 0 slice
  W.opt_dWc_wqPQ.reset();
  app_log(2, "  build_lr_W_operands: ω→τ {:.3f} sec, W_full(iω) = W_c + Z {:.3f} sec, W_tRPQ {:.3f} sec, "
          "W_c(iν=0) {:.3f} sec, I/J/K chain {:.3f} sec", timer.elapsed("W_TAU"), timer.elapsed("W_FULL"),
          timer.elapsed("W_TRPQ"), timer.elapsed("WC0"), timer.elapsed("IJK_CHAIN"));
  utils::memlog("build_lr_W_operands: after");
}

void fill_lr_kernel_params(lr_params& p, lr_kernel_spec const& kernel, lr_W_inputs const& W,
                           lr_iter_params const& iter_params, long max_iter, double tol, bool fix_density,
                           bool save_DeltaG) {
  p.kernel           = kernel;
  p.max_iter         = max_iter;
  p.tol              = tol;
  p.fix_density      = fix_density;
  // dump_lr writes sDeltaG_tskij only under save_DeltaG.
  p.save_DeltaG      = save_DeltaG;
  p.iter_params      = iter_params;
  p.eps_inv_head     = W.ops ? &W.ops->eps_inv_head : nullptr;
  p.ijk_chain        = (W.ops && W.ops->ijk_chain) ? &*W.ops->ijk_chain : nullptr;
  p.eps_inv_head_w   = W.ops ? &W.ops->eps_inv_head_w : nullptr;
  p.div_treatment    = W.div_treatment;
  p.hf_div_treatment = W.hf_div_treatment;
}

} // namespace methods
