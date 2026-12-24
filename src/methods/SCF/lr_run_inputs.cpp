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
                                thc_reader_t& thc, long comm_size, long ranks_per_node, long n_imp) {
  // 1. Every needed operand is present
  if (needs.W_tRPQ && !ops.dW_tRPQ) return "kept W lacks W_tRPQ";
  if (needs.W_full && !ops.dW_full_wqPQ) return "kept W lacks W_full";
  if (needs.Wc0 && !ops.dWc0_qPQ) return "kept W lacks W_c(iν=0)";
  if (needs.Wloc_gs && !ops.Wloc_gs_wabcd) return "kept W lacks W^loc";
  // 2. Each present operand has the shape and tiling of a build of this call
  long nkpts = thc.MF()->nkpts(), Np = thc.Np();
  long nt_half = (ft.nt_b() + 1) / 2, nw_half = (ft.nw_b() + 1) / 2;  // PH-symmetric halves of the bosonic axes
  // τ tiling of dW_tRPQ from the fermionic axis, τ length from the bosonic one, as in the build
  auto [tq_pgrid, tq_bsize] = utils::lr_W_tRPQ_dist(comm_size, ft.nt_f(), Np, ranks_per_node);
  const bool shapes_match =
      (!ops.dW_tRPQ || (ops.dW_tRPQ->global_shape() == std::array<long, 4>{nt_half, nkpts, Np, Np} &&
                        ops.dW_tRPQ->grid() == tq_pgrid)) &&
      (!ops.dW_full_wqPQ || ops.dW_full_wqPQ->global_shape() == std::array<long, 4>{nw_half, nkpts, Np, Np}) &&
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
  if (mf.is_parent_unfold_view()) {
    // 0. A full-BZ view: load on the IBZ parent, then expand each array and release the IBZ one
    auto& parent = *mf.parent_mf();
    auto ibz = load_lr_unperturbed_state(mpi, parent, ft, h0_source, prefix, input_grp, input_iter, unperturbed,
                                         init_timer);
    auto expand = [&](auto& sA) {
      auto sA_full = expand_ibz_to_full_bz(mpi, parent, sA);
      { auto released = std::move(sA); }
      return sA_full;
    };
    init_timer.start("LR_INIT_UPDATE_G");
    simple_dyson dyson(&mf, &ft, expand_ibz_to_full_bz(mpi, parent, ibz.dyson.sH0_skij()),
                       expand_ibz_to_full_bz(mpi, parent, ibz.dyson.sS_skij()));
    auto sF_skij = expand(ibz.sF_skij);
    auto sDm_skij = expand(ibz.sDm_skij);
    std::optional<math::shm::shared_array<Array_view_5D_t>> opt_sG_tskij;
    opt_sG_tskij.emplace(expand(*ibz.opt_sG_tskij));
    ibz.opt_sG_tskij.reset();
    auto sSigma_tskij = expand(ibz.sSigma_tskij);
    init_timer.stop("LR_INIT_UPDATE_G");
    app_log(2, "load_lr_unperturbed_state: expanded the IBZ state in memory, G(iω) stays on the IBZ ({} -> {} k points)", parent.nkpts_ibz(),
            mf.nkpts());
    utils::memlog("load_lr_unperturbed_state: after expansion to the full BZ");
    return lr_unperturbed_state{std::move(dyson), std::move(sF_skij), std::move(sDm_skij), std::move(opt_sG_tskij),
                                std::move(sSigma_tskij), std::move(ibz.sG_wskij), ibz.mu, make_ibz_G_map(parent)};
  }

  // 1. Dyson solver with the requested H0 source
  utils::check(h0_source == "compute" || h0_source == "checkpoint",
               "load_lr_unperturbed_state: h0_source must be 'compute' or 'checkpoint', got '{}'", h0_source);
  init_timer.start("LR_INIT_DYSON");
  simple_dyson dyson = make_dyson_with_h0_source(h0_source, &mf, &ft, prefix);
  init_timer.stop("LR_INIT_DYSON");

  utils::memlog("load_lr_unperturbed_state: after simple_dyson ctor");

  // 2. Shared arrays of the unperturbed state; the large ones are striped (first touch in parallel over files, no MPI
  //    window: synchronise with node_sync())
  auto sF_skij = math::shm::make_shared_array<Array_view_4D_t>(
      mpi, {mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()});
  auto sDm_skij = math::shm::make_shared_array<Array_view_4D_t>(
      mpi, {mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()});
  std::optional<math::shm::shared_array<Array_view_5D_t>> opt_sG_tskij;
  opt_sG_tskij.emplace(math::shm::make_shared_array<Array_view_5D_t>(
      mpi, {ft.nt_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()}, /*striped=*/true));
  auto& sG_tskij = *opt_sG_tskij;
  auto sSigma_tskij = math::shm::make_shared_array<Array_view_5D_t>(
      mpi, {ft.nt_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()}, /*striped=*/true);

  utils::memlog("load_lr_unperturbed_state: after sF/sDm/sG/sSigma alloc");

  auto sG_wskij = math::shm::make_shared_array<Array_view_5D_t>(
      mpi, {ft.nw_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()}, /*striped=*/true);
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
    chkpt::check_nbnd_k(mpi.comm, mf, prefix);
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

lr_unperturbed_state load_lr_ibz_state(utils::mpi_context_t<mpi3::communicator>& mpi, mf::MF& view_mf,
                                       imag_axes_ft::IAFT& ft, std::string const& h0_source, std::string const& prefix,
                                       std::string const& input_grp, long input_iter, utils::TimerManager& init_timer) {
  utils::check(view_mf.is_parent_unfold_view(), "load_lr_ibz_state: the mean field must be a full-BZ view of its IBZ parent.");
  auto& parent = *view_mf.parent_mf();
  // 1. F, Sigma, mu from the checkpoint and G, Dm from the Dyson equation, all on the IBZ
  auto state = load_lr_unperturbed_state(mpi, parent, ft, h0_source, prefix, input_grp, input_iter, "checkpoint",
                                         init_timer);
  // 2. H0 and S on every k of the view, for the Dyson solves of the response
  init_timer.start("LR_INIT_UPDATE_G");
  auto sH0_full = expand_ibz_to_full_bz(mpi, parent, state.dyson.sH0_skij());
  auto sS_full = expand_ibz_to_full_bz(mpi, parent, state.dyson.sS_skij());
  state.dyson = simple_dyson(&view_mf, &ft, std::move(sH0_full), std::move(sS_full));
  init_timer.stop("LR_INIT_UPDATE_G");
  // 3. k -> IBZ map of G(iw)
  state.ibz_G_map.emplace(make_ibz_G_map(parent));
  return state;
}

std::optional<math::shm::shared_array<Array_view_4D_t>> slice_at_representatives(
    utils::mpi_context_t<mpi3::communicator>& mpi, nda::array_const_view<ComplexType, 4> full, response_stars const* stars) {
  if (!stars) return std::nullopt;
  const long ns = full.extent(0), nr = stars->k.representatives.size();
  // 1. Each node rank copies its strided share of the (s, slot) matrices
  auto slice = math::shm::make_shared_array<Array_view_4D_t>(mpi, {ns, nr, full.extent(2), full.extent(3)}, /*striped=*/true);
  slice.node_sync();
  for (long i = mpi.node_comm.rank(); i < ns * nr; i += mpi.node_comm.size())
    slice.local()(i / nr, i % nr, nda::ellipsis{}) = full(i / nr, stars->k.representatives[i % nr], nda::ellipsis{});
  slice.node_sync();
  return slice;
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
      std::string mismatch = kept ? lr_W_cache_mismatch(*W_cache, needs, ft, thc, mpi.comm.size(), mpi.ranks_per_node, n_imp) : "";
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

void build_lr_W_operands(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                         imag_axes_ft::IAFT const& ft, lr_W_needs const& needs, lr_W_inputs& W) {
  if (!W.opt_dWc_wqPQ) return;  // no W is needed, or W.ops came from the reuse_W cache
  auto& ops = *W.ops;
  auto& dWc_wqPQ = *W.opt_dWc_wqPQ;
  utils::TimerManager timer;
  for (auto& v : {"W_TAU", "W_FULL", "W_TRPQ", "WC0"}) timer.add(v);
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

  if (needs.W_tRPQ) {
    // 2. One ω→τ, landing directly on the LR τ tiling (the canonical q-local (t,q,P,Q) tiling every τ-side operand
    //    shares: a W_c on a different tiling makes the fused ΔΣ pairing abort). The ω array survives it only when the
    //    ΔW Dyson needs it as W_full; otherwise the FT releases it before allocating the output.
    timer.start("W_TAU");
    auto [tq_pgrid, tq_bsize] = utils::lr_W_tRPQ_dist(mpi.comm.size(), ft.nt_f(), thc.Np(), mpi.ranks_per_node);
    solvers::scr_coulomb_fourier_t setup_ft(&ft);
    auto dW_tqPQ = setup_ft.w_to_tau(dWc_wqPQ, tq_pgrid, tq_bsize, /*reset_input=*/!needs.W_full,
                                     __app_verbosity__ >= 3);
    // 3. W_full(iω) = W_c(iω) + Z(q) in place, only after the τ copy and the ν = 0 slice have been taken
    timer.stop("W_TAU");
    if (needs.W_full) {
      timer.start("W_FULL");
      lr_precompute_W_full(dWc_wqPQ, thc);
      ops.dW_full_wqPQ.emplace(std::move(dWc_wqPQ));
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
          "W_c(iν=0) {:.3f} sec", timer.elapsed("W_TAU"), timer.elapsed("W_FULL"), timer.elapsed("W_TRPQ"),
          timer.elapsed("WC0"));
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
  p.eps_inv_head_w   = W.ops ? &W.ops->eps_inv_head_w : nullptr;
  p.div_treatment    = W.div_treatment;
  p.response_div_treatment = W.response_div_treatment;
  p.hf_div_treatment = W.hf_div_treatment;
}

} // namespace methods
