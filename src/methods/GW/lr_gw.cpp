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
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>

#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "nda/lapack.hpp"
#include "numerics/gemm_guard.hpp"
#include "numerics/hadamard_sum.hpp"
#include "numerics/shared_array/nda.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/nda_functions.hpp"

#include "IO/app_loggers.h"
#include "utilities/mpi_context.h"
#include "utilities/Timer.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/lr_utils.hpp"
#include "utilities/element_partition.hpp"

#include "mean_field/MF.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/ERI/thc_reader_t.hpp"
#include "methods/HF/lr_thc_comm.hpp"
#include "methods/GW/gw_t.h"
#include "methods/GW/lr_gw.hpp"
#include "methods/HF/pivot_pair_mask.hpp"

namespace methods {
  namespace solvers {

    lr_gw::lr_gw(nda::array<double, 1> const& q_pert, std::string div, bool tr_pairing, std::string div_response)
      : _q_pert(q_pert),
        _div_treatment(std::move(div)),
        _div_response(div_response.empty() ? _div_treatment : std::move(div_response)),
        _tr_pairing(tr_pairing),
        _Timer() {

      for (auto& v: {"EVALUATE_SIGMA_R",
                      "SIGMA_ALLOC",
                      "SIGMA_PRIM_TO_AUX", "SIGMA_FT_R",
                      "SIGMA_HADPROD_R", "SIGMA_AUX_TO_PRIM",
                      "SIGMA_FT_COEFF", "SIGMA_W_COPY",
                      "SIGMA_FINAL_REDUCE", "SIGMA_FINAL_WAIT", "SIGMA_PAIR_RECOVER",
                      "SIGMA_DIV_CORR",
                      "SIGMA_A2P_GEMM", "SIGMA_A2P_YREDUCE", "SIGMA_A2P_GEMM_P",
                      "SIGMA_A2P_REDUCE", "SIGMA_A2P_WAIT", "SIGMA_POOL_LOOP"}) {
        _Timer.add(v);
      }
      for (auto v : field_subtimer_names) _Timer.add(v);
    }

    void lr_gw::_init_kpq_map(thc_reader_t& thc) {
      if (_kpq_map_initialized) return;
      auto MF = thc.MF();
      long nkpts = MF->nkpts();
      auto kpts_crys = MF->kpts_crystal();
      _kpq_map.resize(nkpts);
      utils::calculate_kpq_map(kpts_crys, _q_pert, _kpq_map);
      _kpq_map_initialized = true;
    }

    // =========================================================================
    // evaluate_sigma: Both terms fused, ΔΣ = -ΔG ⊙ W_c - G ⊙ ΔW
    // =========================================================================
    void lr_gw::evaluate_sigma(
        sArrv_5D_t& sDeltaSigma_tskij,
        const nda::array_view<ComplexType, 5>& DeltaG_tskij,
        dArr_4D_t const& dW_tRPQ,
        const nda::array_view<ComplexType, 5>& G_tskij,
        dArr_4D_t& dDeltaW_tqPQ,
        thc_reader_t& thc,
        const lr_G_R_cache& dG_tsRPQ,
        const lr_G_R_cache& dG_mtau_tsRPQ,
        const lr_ibc_DeltaX* ibc,
        const nda::array_view<ComplexType, 4>* S_skij,
        const nda::array<ComplexType, 1>* eps_inv_head,
        const nda::array<ComplexType, 1>* delta_eps_inv_head, dArr_4D_t* lift, const lr_G_R_cache* forward,
        const lr_G_R_cache* backward, std::optional<lr_node_W> dW_node) {

      _init_kpq_map(thc);

      app_log(3, "\n  LR-GW self-energy (fused): ΔΣ = -ΔG ⊙ W_c - G ⊙ ΔW (R-space)");
      app_log(3, "    q_pert = ({:.6f}, {:.6f}, {:.6f})", _q_pert(0), _q_pert(1), _q_pert(2));

      sDeltaSigma_tskij.set_zero();
      _eval_sigma_Rspace(sDeltaSigma_tskij, thc, &DeltaG_tskij, &dW_tRPQ, &G_tskij, &dDeltaW_tqPQ,
                         ibc, &dG_tsRPQ, &dG_mtau_tsRPQ, lift, forward, backward, dW_node);

      // Each divergence correction belongs to the term it corrects, so it is
      // applied here rather than by the caller. Both are no-ops under "ignore_g0".
      utils::check((S_skij == nullptr) == (eps_inv_head == nullptr),
                   "lr_gw::evaluate_sigma: S_skij and eps_inv_head must be passed together.");
      if (S_skij) {
        apply_div_correction_DeltaG(sDeltaSigma_tskij, DeltaG_tskij, *S_skij, thc, *eps_inv_head);
        if (delta_eps_inv_head and utils::is_q_gamma(_q_pert))
          apply_div_correction_G(sDeltaSigma_tskij, G_tskij, *S_skij, thc, *delta_eps_inv_head);
      }

      app_log(3, "  LR-GW self-energy (fused) done.\n");
      print_timers(3);  // per-step diagnostics only at verbosity >= 3
    }


    // =========================================================================
    // evaluate_sigma_DeltaG: Term 1, ΔΣ = -ΔG ⊙ W_c
    // =========================================================================
    void lr_gw::evaluate_sigma_DeltaG(
        sArrv_5D_t& sDeltaSigma_tskij,
        const nda::array_view<ComplexType, 5>& DeltaG_tskij,
        dArr_4D_t const& dW_tRPQ,
        thc_reader_t& thc,
        const lr_ibc_DeltaX* ibc,
        const nda::array_view<ComplexType, 4>* S_skij,
        const nda::array<ComplexType, 1>* eps_inv_head) {

      _init_kpq_map(thc);

      app_log(3, "\n  LR-GW self-energy (term 1): ΔΣ = -ΔG ⊙ W_c (R-space)");
      app_log(3, "    q_pert = ({:.6f}, {:.6f}, {:.6f})", _q_pert(0), _q_pert(1), _q_pert(2));

      sDeltaSigma_tskij.set_zero();
      _eval_sigma_Rspace(sDeltaSigma_tskij, thc, &DeltaG_tskij, &dW_tRPQ, nullptr, nullptr,
                         ibc);

      // Term 1 owns its divergence correction; a no-op under "ignore_g0".
      utils::check((S_skij == nullptr) == (eps_inv_head == nullptr),
                   "lr_gw::evaluate_sigma_DeltaG: S_skij and eps_inv_head must be passed together.");
      if (S_skij)
        apply_div_correction_DeltaG(sDeltaSigma_tskij, DeltaG_tskij, *S_skij, thc, *eps_inv_head);

      app_log(3, "  LR-GW self-energy (term 1) done.\n");
      print_timers(3);  // per-step diagnostics only at verbosity >= 3
    }


    // =========================================================================
    // evaluate_sigma_DeltaW: Term 2, ΔΣ = -G ⊙ ΔW
    // =========================================================================
    void lr_gw::evaluate_sigma_DeltaW(
        sArrv_5D_t& sDeltaSigma_tskij,
        const nda::array_view<ComplexType, 5>& G_tskij,
        dArr_4D_t& dDeltaW_tqPQ,
        thc_reader_t& thc,
        const lr_G_R_cache& dG_tsRPQ,
        const lr_G_R_cache& dG_mtau_tsRPQ,
        const nda::array_view<ComplexType, 4>* S_skij,
        const nda::array<ComplexType, 1>* delta_eps_inv_head) {

      _init_kpq_map(thc);

      app_log(3, "\n  LR-GW self-energy (term 2): ΔΣ = -G ⊙ ΔW (R-space)");
      app_log(3, "    q_pert = ({:.6f}, {:.6f}, {:.6f})", _q_pert(0), _q_pert(1), _q_pert(2));

      sDeltaSigma_tskij.set_zero();
      _eval_sigma_Rspace(sDeltaSigma_tskij, thc, nullptr, nullptr, &G_tskij, &dDeltaW_tqPQ,
                         nullptr, &dG_tsRPQ, &dG_mtau_tsRPQ);

      // Term 2 owns its divergence correction; it exists only at q_pert = 0, and
      // is a no-op under "ignore_g0".
      utils::check((S_skij == nullptr) == (delta_eps_inv_head == nullptr),
                   "lr_gw::evaluate_sigma_DeltaW: S_skij and delta_eps_inv_head must be "
                   "passed together.");
      if (S_skij and utils::is_q_gamma(_q_pert))
        apply_div_correction_G(sDeltaSigma_tskij, G_tskij, *S_skij, thc, *delta_eps_inv_head);

      app_log(3, "  LR-GW self-energy (term 2) done.\n");
      print_timers(3);  // per-step diagnostics only at verbosity >= 3
    }


    // =========================================================================
    // apply_div_correction_DeltaG: Term 1 div corr (all q_pert)
    //   ΔΣ += -madelung * eps_inv_head * S(k+q) · ΔG · S(k)
    // =========================================================================
    void lr_gw::apply_div_correction_DeltaG(
        sArrv_5D_t& sDeltaSigma_tskij,
        const nda::array_view<ComplexType, 5>& DeltaG_tskij,
        const nda::array_view<ComplexType, 4>& S_skij,
        thc_reader_t& thc,
        const nda::array<ComplexType, 1>& eps_inv_head) {
      _init_kpq_map(thc);
      app_log(3, "  LR div correction (term 1, ΔG): S(k+q) · ΔG · S(k)");
      _Timer.start("SIGMA_DIV_CORR");
      _sigma_div_correction(sDeltaSigma_tskij, DeltaG_tskij, S_skij, thc, eps_inv_head);
      _Timer.stop("SIGMA_DIV_CORR");
    }


    // =========================================================================
    // apply_div_correction_G: Term 2 div corr (q_pert=0 only)
    //   ΔΣ += -madelung * Δeps_inv_head * S(k) · G · S(k)
    // =========================================================================
    void lr_gw::apply_div_correction_G(
        sArrv_5D_t& sDeltaSigma_tskij,
        const nda::array_view<ComplexType, 5>& G_tskij,
        const nda::array_view<ComplexType, 4>& S_skij,
        thc_reader_t& thc,
        const nda::array<ComplexType, 1>& delta_eps_inv_head) {
      if (delta_eps_inv_head.size() == 0) {
        utils::check(_div_response == "ignore_g0" || (_stars && !_character.invariant()),
                     "apply_div_correction_G: the response head is missing (div_treatment {})", _div_response);
        return;   // Δh is not treated (ignore_g0) or zero by symmetry (response stars, non-invariant perturbation)
      }
      utils::check(utils::is_q_gamma(_q_pert),
                   "apply_div_correction_G: term 2 is only valid at q_pert=0, "
                   "but q_pert = ({}, {}, {})", _q_pert(0), _q_pert(1), _q_pert(2));
      _init_kpq_map(thc);  // identity at q_pert=0
      app_log(3, "  LR div correction (term 2, G): S(k) · G · S(k) [q_pert=0]");
      _Timer.start("SIGMA_DIV_CORR");
      // At q_pert=0, _kpq_map is the identity, so the LR kernel
      // S(k+q)·G·S(k) reduces exactly to gw_t::Sigma_div_correction's
      // S(k)·G·S(k). Route through the node-local LR kernel to avoid the
      // ground-state version's per-call shm window + global all_reduce.
      _sigma_div_correction(sDeltaSigma_tskij, G_tskij, S_skij, thc, delta_eps_inv_head, /*is_unpert_G=*/true);
      _Timer.stop("SIGMA_DIV_CORR");
    }


    // =========================================================================
    // _setup_workspace: build the cached per-run workspace on the first call
    // (tau subcommunicator, shm windows, FT coefficients / FFT objects). The
    // τ-dist is fixed for the solver's lifetime, so a plain _setup_done guard
    // suffices. PQ grid/block parameters are read from dW_ref. The aux-basis
    // work buffers belong to _eval_sigma_Rspace.
    // =========================================================================
    void lr_gw::_setup_workspace(thc_reader_t& thc, dArr_4D_t const& dW_ref,
                                  bool do_term1, bool do_term2,
                                  long ns, long n_resp) {
      auto mpi = thc.mpi();
      auto MF = thc.MF();

      // PQ grid/block from dW_ref (axes 2,3). Both layouts (term1: t,R,P,Q;
      // term2: t,q,P,Q) put τ on axis 0 and the lattice axis on axis 1.
      auto gshape = dW_ref.global_shape();
      auto grid   = dW_ref.grid();
      auto lshape = dW_ref.local_shape();
      auto origin = dW_ref.origin();
      if (do_term1 && _stars) {
        auto const& tile = *_stars->packed_W;
        grid = tile.grid;
        origin = tile.origin;
        lshape = tile.shape;
        gshape[2] = gshape[3] = thc.Np();
      }
      long NP = gshape[2];
      long NP_loc = lshape[2], NQ_loc = lshape[3];
      long nkpts   = gshape[1];
      long t_origin = dW_ref.origin()[0];

      // The k axis of ΔΣ is the whole BZ, or the compact field representatives when _stars is active.
      utils::check(n_resp == nkpts || (_stars && n_resp == long(_stars->k.representatives.size())),
                   "lr_gw::_setup_workspace: n_resp={} != nkpts={}", n_resp, nkpts);

      if (_setup_done) {
        // The cached workspace is specific to the term combination it was built
        // for (term2-only buffers are conditionally allocated); reusing it under
        // different flags would deref an empty optional. Fail loudly instead.
        utils::check(do_term1 == _setup_term1 && do_term2 == _setup_term2,
                     "lr_gw::_setup_workspace: workspace built for (term1={}, term2={}) "
                     "but reused with (term1={}, term2={})",
                     _setup_term1, _setup_term2, do_term1, do_term2);
        return;
      }
      _tau_comm.emplace(mpi->comm.split(t_origin, mpi->comm.rank()));
      _tau_mpi.emplace(utils::make_mpi_context(*_tau_comm));
      {
        // 1 if every τ pool is inside one node (the node_comm of the pool is the whole pool), measured over all pools
        long pools_in_node = _tau_mpi->node_comm.size() == _tau_comm->size();
        mpi->comm.all_reduce_in_place_n(&pools_in_node, 1, mpi3::min<>{});
        app_log(2, "  LR τ pools: {} pools of {} ranks: {}", grid[0], _tau_comm->size(),
                pools_in_node ? "each pool inside one node" : "pools span nodes");

        _sigma_node_t_range = utils::node_tau_range(*mpi, t_origin, dW_ref.local_shape()[0], pools_in_node);
        app_log(2, "  LR ΔΣ final reduce: {}", _sigma_node_t_range ? "allgather of the τ slabs of each node" : "all_reduce of the arrays");
      }

      // Σ is undivided along (s,k) and lives on _tau_comm, so each τ slab of ΔΣ is written only by its pool: the
      // Aux→Primary projection adds its k chunks to the node-shared ΔΣ (_a2p). The end of _eval_sigma_Rspace gathers the
      // slabs of each node when every pool is inside a node (_sigma_node_t_range), else all_reduce_parallel sums a
      // pool's per-node partials.

      // k<->R transforms: blocked FFT by default; COQUI_DEBUG_GEMM_FT=1
      // selects the gemm path with explicit FT coefficients (kept for testing).
      _Timer.start("SIGMA_FT_COEFF");
      const bool use_gemm_ft = utils::debug_gemm_ft();
      if (nkpts != 1 && use_gemm_ft) {
        _sf_Rk.emplace(*_tau_mpi, std::array<long, 2>{nkpts, nkpts});
        _sf_kR.emplace(*_tau_mpi, std::array<long, 2>{nkpts, nkpts});
        utils::k_to_R_coefficients(*_tau_comm, nda::range(nkpts), MF->kpts(), MF->lattv(), MF->kp_grid(), *_sf_Rk);
        utils::R_to_k_coefficients(*_tau_comm, nda::range(nkpts), MF->kpts(), MF->lattv(), MF->kp_grid(), *_sf_kR);
        if (do_term2) {
          _sf_qR.emplace(*_tau_mpi, std::array<long, 2>{nkpts, nkpts});
          utils::k_to_R_coefficients(*_tau_comm, nda::range(nkpts), MF->Qpts(), MF->lattv(), MF->kp_grid(), *_sf_qR);
        }
      }
      // _fft_q is built only for term 2.
      _fft_k.reset();
      _fft_q.reset();
      if (nkpts != 1 && !use_gemm_ft) {
        _fft_k.emplace(MF->kpts(), MF->lattv(), MF->kp_grid());
        if (do_term2)
          _fft_q.emplace(MF->Qpts(), MF->lattv(), MF->kp_grid());
      }
      if (nkpts != 1)
        app_log(3, "    Sigma k<->R transform: {}",
                use_gemm_ft ? "gemm (COQUI_DEBUG_GEMM_FT)" : "FFT");
      _Timer.stop("SIGMA_FT_COEFF");

      if (_stars && _fft_k)
        _spatial.emplace(*_stars, *MF, false, origin[2], NP_loc, origin[3], NQ_loc);
      if (_spatial && do_term1 && utils::is_q_gamma(_q_pert) && !_tr_pairing) {
        // A τ pool may span hosts. Each host independently forms complete batches
        // from its node-replicated ΔG, so the shared window needs no inter-host reduction.
        auto& local_team = _tau_mpi->node_comm;
        const long nr = _stars->k.representatives.size(), width = local_team.size();
        _field_slab.emplace(std::addressof(local_team), std::array<long,3>{width,thc.Np(),thc.Np()}, false, true);
        app_log(2, "response stars: Sigma representative lift {} / {} k, {} matrices per host in pool of {}",
                nr, nkpts, width, _tau_mpi->comm.size());
      }
      if (_tr_pairing) {
        utils::check(ns == 1 && MF->npol() == 1, "lr_gw: tr_pairing requires nspin = npol = 1");
        utils::check(nkpts == 1 || !use_gemm_ft,
                     "lr_gw: tr_pairing needs the FFT k<->R transform (COQUI_DEBUG_GEMM_FT is set)");
        // 1. Pieces of the pivot axis: cut at the (P,Q) tile boundaries of every rank of the τ pool, L pieces per interval
        long P_org = origin[2], Q_org = origin[3];
        std::array<long, 4> my_tile = {P_org, P_org + NP_loc, Q_org, Q_org + NQ_loc};
        std::vector<long> all_tiles(4 * _tau_comm->size());
        _tau_comm->all_gather_n(my_tile.data(), 4, all_tiles.data());
        std::vector<long> cuts(all_tiles.begin(), all_tiles.end());
        const int L = 4;  // pieces per tile interval; L = 4 and 8 are within noise on GaP nk4
        // 2. This rank's active sub-blocks, and the sewing of X(-k) to X(k)
        _pair_mask.emplace(make_pivot_pair_mask(NP, P_org, NP_loc, Q_org, NQ_loc, cuts, L));
        _init_tr_sewing(thc);
        app_log(3, "    tr_pairing: pair mask L = {}, {:.1f}% of the local (P,Q) tile active",
                L, 100.0 * double(_pair_mask->n_active()) / std::max(1.0, double(NP_loc * NQ_loc)));
      }

      _setup_term1 = do_term1;
      _setup_term2 = do_term2;
      _setup_done = true;
    }

    // =========================================================================
    // _init_a2p: the two-stage Aux→Primary projection of the (P,Q) tile
    // =========================================================================
    /**
     * Builds the projection of the tile (np_Q tiles per grid row) and its row groups. Called once, at the first τ of _eval_sigma_Rspace, because
     * the window and the tile are known there; collective on _tau_comm (it splits the P row and the Q column of the pool).
     * The k list is the field representatives, or the whole BZ: X(k+q) = thc.X(kpq_map(kp_map(k))) on the left, X(kp_map(k)) on the right,
     * the aux tile read at k; the window holds the list contiguously (one slot per entry).
     */
    void lr_gw::_init_a2p(thc_reader_t& thc, long np_Q, long P_origin, long Q_origin, long NP_loc, long NQ_loc, long nkpts,
                          sArrv_5D_t const& sDeltaSigma_tskij) {
      // 1. k list of the projection
      auto MF = thc.MF();
      auto const& kp_map = MF->ks_to_k(0);
      std::vector<long> reps;
      if (_stars) reps = _stars->k.representatives;
      else for (long k = 0; k < nkpts; ++k) reps.push_back(k);
      solvers::thc_solver_comm::a2p_k_list_t k_list;
      for (long j = 0; j < long(reps.size()); ++j) {
        const long k = reps[j];
        utils::check(k >= 0 and k < nkpts, "lr_gw::_init_a2p: invalid representative {}", k);
        k_list.k_aux.push_back(_spatial ? j : k);   // with response stars ΔΣ_PQ is in slot order
        k_list.k_right.push_back(kp_map(k));
        k_list.k_left.push_back(_kpq_map(kp_map(k)));
      }
      // 2. k axis of the window: one slot per list entry
      long nk_window = sDeltaSigma_tskij.shape()[2];
      long ns = MF->nspin();
      utils::check(sDeltaSigma_tskij.shape()[1] == ns and nk_window == long(reps.size()),
                   "lr_gw::_init_a2p: the window (s,k) extents ({},{}) differ from ({},{})", sDeltaSigma_tskij.shape()[1], nk_window, ns, reps.size());
      k_list.nk_out = nk_window;
      // 3. row groups of the tile: the active blocks of the pair mask, or the whole tile
      if (_pair_mask) {
        utils::check(_pair_mask->NP_loc == NP_loc and _pair_mask->NQ_loc == NQ_loc and _pair_mask->P_origin == P_origin and
                     _pair_mask->Q_origin == Q_origin, "lr_gw::_init_a2p: the pivot-pair mask does not match the local tile (extent and global origin)");
        _a2p_groups = _pair_mask->a2p_groups();
      } else {
        _a2p_groups = {{0, NP_loc, {{0, NQ_loc}}}};
      }
      _a2p.emplace(*_tau_comm, np_Q, P_origin, Q_origin, NP_loc, ns, MF->nbnd(), std::move(k_list));
    }

    // =========================================================================
    // _eval_sigma_Rspace: unified per-tau R-space convolution workhorse
    // =========================================================================
    void lr_gw::_eval_sigma_Rspace(
        sArrv_5D_t& sDeltaSigma_tskij,
        thc_reader_t& thc,
        const nda::array_view<ComplexType, 5>* DeltaG_tskij,
        dArr_4D_t const* dW_tRPQ,
        const nda::array_view<ComplexType, 5>* G_tskij,
        dArr_4D_t* dDeltaW_tqPQ,
        const lr_ibc_DeltaX* ibc,
        const lr_G_R_cache* dG_tsRPQ,
        const lr_G_R_cache* dG_mtau_tsRPQ, dArr_4D_t* lift, const lr_G_R_cache* forward,
        const lr_G_R_cache* backward, std::optional<lr_node_W> dW_node) {
      _Timer.start("EVALUATE_SIGMA_R");
      _Timer.start("SIGMA_POOL_LOOP");   // up to the wait for the other τ pools

      bool do_term1 = (DeltaG_tskij != nullptr);
      bool do_term2 = (G_tskij != nullptr);
      utils::check(do_term1 || do_term2,
                   "lr_gw::_eval_sigma_Rspace: at least one term must be active");
      utils::check(!do_term1 || dW_tRPQ != nullptr,
                   "lr_gw::_eval_sigma_Rspace: DeltaG requires dW_tRPQ");
      utils::check(!do_term2 || dDeltaW_tqPQ != nullptr,
                   "lr_gw::_eval_sigma_Rspace: G requires dDeltaW_tqPQ");
      // Term 2 always reads the unperturbed G^R from the precomputed cache.
      utils::check(!do_term2 || (dG_tsRPQ != nullptr && dG_mtau_tsRPQ != nullptr),
                   "lr_gw::_eval_sigma_Rspace: term 2 (G ⊙ ΔW) requires the G^R cache");

      auto MF = thc.MF();
      auto mpi = thc.mpi();
      utils::check(MF->nqpts() == MF->nqpts_ibz() and MF->nqpts() == MF->nkpts(),
                   "lr_gw::_eval_sigma_Rspace: Symmetry not allowed. nqpts={}, nqpts_ibz={}, nkpts={}",
                   MF->nqpts(), MF->nqpts_ibz(), MF->nkpts());

      // Get dimensions from whichever G is available
      auto& G_ref = do_term1 ? *DeltaG_tskij : *G_tskij;
      auto ns = G_ref.shape(1);
      auto nt = G_ref.shape(0);
      auto n_resp = do_term1 ? DeltaG_tskij->shape(2) : sDeltaSigma_tskij.shape()[2];

      // Extract tau distribution and array dimensions from whichever W is available.
      // Term 1: dW_tRPQ     has (t,R,P,Q) layout, pgrid (tpools,1,np_P,np_Q).
      // Term 2: dDeltaW_tqPQ has (t,q,P,Q) layout, same pgrid — so a τ-slice of
      // either is one contiguous local block.
      // The PQ grid/block parameters are re-derived from dW_ref inside
      // _setup_workspace; here we only need the local PQ shape for the loop.
      dArr_4D_t const& dW_ref = do_term1 ? *dW_tRPQ : *dDeltaW_tqPQ;
      const bool packed = do_term1 && _stars;
      auto dW_lshape = packed ? _stars->packed_W->shape : dW_ref.local_shape();
      auto origin = packed ? _stars->packed_W->origin : dW_ref.origin();
      auto NP_loc = dW_lshape[2], NQ_loc = dW_lshape[3];

      // Both layouts: axis 0 = t (distributed), axis 1 = R or q (undivided)
      long nt_loc = dW_ref.local_shape()[0];
      long nkpts = dW_ref.global_shape()[1];
      long t_origin = dW_ref.origin()[0];
      utils::check(dW_ref.local_shape()[1] == nkpts,
                   "lr_gw: R/q-axis must be undivided, n_loc={} != nkpts={}",
                   dW_ref.local_shape()[1], nkpts);
      utils::check(dW_ref.grid()[1] == 1,
                   "lr_gw: R/q-axis must be undivided, pgrid[1]={}", dW_ref.grid()[1]);

      // Cross-check term 2 tau distribution and PQ tiling if both terms active
      if (do_term1 && do_term2) {
        utils::check(dDeltaW_tqPQ->local_shape()[0] == nt_loc,
                     "lr_gw: term1 nt_loc={} != term2 nt_loc={}", nt_loc, dDeltaW_tqPQ->local_shape()[0]);
        utils::check(dDeltaW_tqPQ->origin()[0] == t_origin,
                     "lr_gw: term1 t_origin={} != term2 t_origin={}", t_origin, dDeltaW_tqPQ->origin()[0]);
        const long nq = dDeltaW_tqPQ->global_shape()[1];
        const bool compact = _stars && nq == long(_stars->q.representatives.size()) && nq < nkpts;
        utils::check(dDeltaW_tqPQ->grid()[1] == 1 && dDeltaW_tqPQ->origin()[1] == 0 &&
                     dDeltaW_tqPQ->local_shape()[1] == nq && (nq == nkpts || compact),
                     "lr_gw: term2 needs an undivided q axis with full or field-representative rows "
                     "(local {}, global {}, nkpts {})", dDeltaW_tqPQ->local_shape()[1], nq, nkpts);
        utils::check(dDeltaW_tqPQ->local_shape()[2] == NP_loc &&
                     dDeltaW_tqPQ->local_shape()[3] == NQ_loc &&
                     dDeltaW_tqPQ->origin()[2] == origin[2] &&
                     dDeltaW_tqPQ->origin()[3] == origin[3],
                     "lr_gw: term2 PQ tiling mismatch vs term1 "
                     "(local ({},{}) origin ({},{}) vs local ({},{}) origin ({},{}))",
                     dDeltaW_tqPQ->local_shape()[2], dDeltaW_tqPQ->local_shape()[3],
                     dDeltaW_tqPQ->origin()[2], dDeltaW_tqPQ->origin()[3],
                     NP_loc, NQ_loc, origin[2], origin[3]);
      }

      app_log(3, "    nt_loc={}, nkpts={}, t_origin={}, NP_loc={}, NQ_loc={}",
              nt_loc, nkpts, t_origin, NP_loc, NQ_loc);

      // === Steps 0+1: tau subcommunicator and FT coefficients, then the work arrays ===
      // The former are built once and cached across SCF iterations (comm/node
      // splits are collective; shm windows are expensive to recreate).
      _Timer.start("SIGMA_ALLOC");
      _setup_workspace(thc, dW_ref, do_term1, do_term2, ns, n_resp);
      // k extent of the aux-basis Σ: the representatives of the response stars, or all k points
      const long n_aux_k = _spatial ? long(_stars->k.representatives.size()) : nkpts;
      // Aux-basis work arrays of this call; the ΔG buffer is a member, kept with response stars
      std::optional<dArr_loc_4D_t> dSigma_own;
      nda::array<ComplexType, 3> W2_tau_RPQ;
      nda::matrix<ComplexType> ft_buffer;
      {
        using local_Array_4D_t = memory::array<HOST_MEMORY, ComplexType, 4>;
        using math::nda::make_distributed_array;
        const auto grid = packed ? _stars->packed_W->grid : dW_ref.grid();
        const auto bsize = packed ? _stars->packed_W->block : dW_ref.block_size();
        // k axis: with response stars the representative slots, else all k points
        auto make_buffer = [&]() {
          return make_distributed_array<local_Array_4D_t>(*_tau_comm, {1, 1, grid[2], grid[3]}, {ns, n_aux_k, thc.Np(), thc.Np()},
                                                          {1, 1, bsize[2], bsize[3]});
        };
        // The ΔG aux buffer is read by term 1 only.
        if (do_term1 && !lift && !_dG_skPQ) _dG_skPQ.emplace(make_buffer());
        // The field FFT gathers all ΔG inputs into independent packed columns.
        // Its inverse can write Σ into the now unused local ΔG tile, including in X.
        if (!_spatial || !do_term1) dSigma_own.emplace(make_buffer());
        // W2 tau-slice buffer (term 2 only; term 1 uses a contiguous view)
        // Compact field ΔW transforms directly into the pair workspace.
        if (do_term2 && !lift) W2_tau_RPQ.resize(nkpts, NP_loc, NQ_loc);
        if (nkpts != 1 && utils::debug_gemm_ft()) ft_buffer.resize(nkpts, NP_loc * NQ_loc);
      }
      if (lift) {
        int relation = MPI_UNEQUAL;
        MPI_Comm_compare(lift->communicator()->get(), _tau_comm->get(), &relation);
        utils::check(_spatial && do_term1 && do_term2 && !_dG_skPQ &&
                     (relation == MPI_IDENT || relation == MPI_CONGRUENT) &&
                     lift->global_shape() == shape_t<4>{ns,n_aux_k,thc.Np(),thc.Np()} &&
                     lift->local_shape() == shape_t<4>{ns,n_aux_k,NP_loc,NQ_loc} &&
                     lift->origin() == shape_t<4>{0,0,origin[2],origin[3]},
                     "lr_gw: incompatible Π lift workspace");
      } else if (do_term1) {
        utils::check(_dG_skPQ.has_value(), "lr_gw: missing ΔG workspace");
        lift = std::addressof(*_dG_skPQ);
      }
      utils::check(!packed || (_spatial && long(_spatial->cols.size()) == dW_ref.local_shape()[2]),
                   "lr_gw: inconsistent compact W cache");
      if (do_term2)
        for (auto const* c : {dG_tsRPQ, dG_mtau_tsRPQ})
          c->check(t_origin, nt_loc, ns, nkpts, origin[2], NP_loc, origin[3], NQ_loc, _spatial);
      if (_tr_pairing && DeltaG_tskij) _check_tr_even_DeltaG(*DeltaG_tskij);

      if (forward) {
        utils::check(lift && _spatial && _field_slab && !ibc && do_term1 && do_term2 && ns == 1,
                     "forward ΔG requires fused compact field Σ");
        forward->check(t_origin, nt_loc, ns, nkpts, origin[2], NP_loc, origin[3], NQ_loc, _spatial);
      }
      if (backward) {
        utils::check(lift && _spatial && _field_slab && !ibc && do_term1 && do_term2 && ns == 1,
                     "backward ΔG requires fused compact field Σ");
        backward->check(t_origin, nt_loc, ns, nkpts, origin[2], NP_loc, origin[3], NQ_loc, _spatial);
      }
      utils::check(!do_term2 || dDeltaW_tqPQ->global_shape()[1] != nkpts ||
                   W2_tau_RPQ.shape() == std::array<long,3>{nkpts,NP_loc,NQ_loc},
                   "missing dense ΔW scratch");
      // Local aliases so the loop body below reads as before.
      // The Σ buffer is accumulated in R-space (dSigma_sRPQ) and FT'd in place
      // to k-space (aliased dSigma_skPQ) before aux_to_primary.
      auto& dSigma_sRPQ = (_spatial && do_term1) ? *lift : *dSigma_own;
      // gemm-path coefficients; engaged only when the FFT optionals are empty
      auto& opt_sf_Rk = _sf_Rk;
      auto& opt_sf_kR = _sf_kR;
      auto& opt_sf_qR = _sf_qR;
      _Timer.stop("SIGMA_ALLOC");

      // For a split orbit (including pivot exchange under time reversal),
      // expose a single τ slice of representative q matrices to the pool.
      // Closed tiles still read locally without a shared copy.
      // Persistent across iterations to avoid per-call 1.2 GiB shm alloc/fault churn.
      utils::check(!dW_node || (do_term2 && dDeltaW_tqPQ->global_shape()[1] != nkpts),
                   "lr_gw: a node ΔW needs term 2 on the response stars");
      // true: ΔW is gathered from the node's copy of the tiles of the τ pool, filled here
      const bool compact_dW = do_term2 && !dW_node && dDeltaW_tqPQ->global_shape()[1] != nkpts;
      // the tile layout of ΔW is fixed, so the collective test runs once
      if (compact_dW && !_dW_tile_is_local) _dW_tile_is_local = _stars->local_W(*dDeltaW_tqPQ);
      const bool use_w_slab = compact_dW && !*_dW_tile_is_local;
      if (use_w_slab) {
        auto shape = dDeltaW_tqPQ->global_shape();
        std::array<long, 3> slab_shape{shape[1], shape[2], shape[3]};
        if (!_w_slab) {
          _w_slab.emplace(*_tau_mpi, slab_shape, false, true);
          app_log(2, "LR field response: {} representative q, shared single-tau gather", shape[1]);
        } else {
          utils::check(_w_slab->shape() == slab_shape, "lr_gw: compact ΔW slab shape changed");
        }
      }

      // Sub-timers of the field kernels
      field_probe_t probe{&_Timer};

      // === Step 2: Per-tau loop with inner minus_t loop ===
      for (long it_local = 0; it_local < nt_loc; ++it_local) {
        long it_w = t_origin + it_local;  // global W tau index (first half: 0..nt_half-1)

        // --- W slices once per tau (reused for both minus_t passes) ---
        // Term 1's W (dW_tRPQ, (t,R,P,Q)) is a contiguous leading-index slice,
        // taken as a view inside the pass loop. Term 2's ΔW (dDeltaW_tqPQ,
        // (t,q,P,Q)) is transformed q→R out of place into W2_tau_RPQ (or copied
        // there for a single k).
        if (do_term2) {
          if (dDeltaW_tqPQ->global_shape()[1] != nkpts) {
            _Timer.start("SIGMA_FT_R");
            auto& pairs = _spatial.value();
            auto const& q = _stars->q;
            const long p0 = origin[2], q0 = origin[3];
            auto W = dDeltaW_tqPQ->local()(it_local,nda::ellipsis{});
            auto gather = [&](auto const& src, long a0, long b0) {
              probe.start("FIELD_W_GATHER");
              pairs.prepare_lists(pairs.q_lists, q, *_stars, p0, q0, a0, b0, src.extent(2));
              const long nslots = long(q.representatives.size());
              const long trank = _tau_mpi->node_comm.rank();
              for (long s = 0; s < nslots; ++s) {
                const long slot = (trank + s) % nslots;
                pairs.gather_star_members(*_stars, q, _stars->piv.q_phase, pairs.q_lists, slot, _character, *_fft_q,
                                          src(slot, nda::ellipsis{}).data(), pairs.second);
              }
              probe.stop("FIELD_W_GATHER");
            };
            if (dW_node) {
              // ΔW of this τ from the node plane of the W solve
              utils::check(it_w >= dW_node->t0 && it_w < dW_node->t0 + dW_node->q_t_PQ.extent(1) &&
                           dW_node->q_t_PQ.extent(0) == long(q.representatives.size()) && dW_node->q_t_PQ.extent(2) == thc.Np(),
                           "lr_gw: the node ΔW does not hold this τ and these q slots");
              gather(dW_node->q_t_PQ(nda::range::all, it_w - dW_node->t0, nda::ellipsis{}), 0, 0);
            } else if (use_w_slab) {
              // Each (P,Q) has exactly one owner. Synchronize readers before
              // reusing the window, and publish all writes before gathering.
              probe.start("FIELD_W_SLAB");
              bool split = _tau_mpi->node_comm.size() != _tau_comm->size();
              if (split) _w_slab->set_zero();
              else _w_slab->node_sync();
              auto src = _w_slab->local();
              src(nda::range::all,nda::range(p0,p0+NP_loc),nda::range(q0,q0+NQ_loc)) = W;
              if (split) _w_slab->all_reduce_parallel();
              else _w_slab->node_sync();
              probe.stop("FIELD_W_SLAB");
              gather(src,0,0);
            } else {
              gather(W,p0,q0);
            }
            probe.start("FIELD_FFT");
            if (!pairs.cols.empty()) _fft_q->k_to_R_mesh_ordered(pairs.second, pairs.second.extent(1) % 256 == 0);
            probe.stop("FIELD_FFT");
            _Timer.stop("SIGMA_FT_R");
          } else {
            auto W2_in_2D = nda::reshape(dDeltaW_tqPQ->local()(it_local, nda::ellipsis{}),
                                         shape_t<2>{nkpts, NP_loc * NQ_loc});
            auto W2_2D = nda::reshape(W2_tau_RPQ, shape_t<2>{nkpts, NP_loc * NQ_loc});
            if (nkpts == 1) {
              // Single k: R = q, copy
              _Timer.start("SIGMA_W_COPY");
              W2_2D = W2_in_2D;
              _Timer.stop("SIGMA_W_COPY");
            } else if (_fft_q) {
              // Using FFT (out of place: ΔW(q) is not overwritten, so no copy)
              _Timer.start("SIGMA_FT_R");
              if (_spatial) _spatial->transform(*_fft_q, W2_in_2D, _spatial->second);
              else if (_pair_mask) _fft_q->k_to_R(W2_in_2D, W2_2D, _pair_mask->runs);  // active (P,Q) columns only
              else            _fft_q->k_to_R(W2_in_2D, W2_2D);
              _Timer.stop("SIGMA_FT_R");
            } else {
              // Using the gemm path with explicit FT coefficients
              _Timer.start("SIGMA_FT_R");
              math::detail::gemm_guarded(opt_sf_qR->local(), W2_in_2D, W2_2D);
              _Timer.stop("SIGMA_FT_R");
            }
          }
        }

        // --- Inner loop over forward (τ) and backward (β-τ) passes ---
        for (int pass = 0; pass < 2; ++pass) {
          bool minus_t = (pass == 1);

          // For backward pass, skip if at or past midpoint (already written by forward)
          if (minus_t && it_w >= static_cast<long>(nt / 2)) continue;

          long it_g = minus_t ? (nt - 1 - it_w) : it_w;
          long it_out = minus_t ? (nt - 1 - it_w) : it_w;

          // Term 1: ΔG ⊙ W_c
          // Π cached ΔG^R(τ) (forward) and ΔG^R(β-τ) (backward)
          const lr_G_R_cache* cached = minus_t ? backward : forward;
          const bool reuse = cached != nullptr;
          if (do_term1 && !reuse) {
            auto& dG_skPQ = *lift;
            // dG_skPQ needs no zeroing: primary_to_aux closes every (s,k) block
            // with a 3-argument gemm, i.e. β = 0, over the full local P range and
            // all of Q, so the whole local block is assigned before it is read.
            // With the pair mask only its active blocks are assigned; the others are never read
            // (the k->R FFT, the Hadamard product and aux_to_primary run on the same runs).
            _Timer.start("SIGMA_PRIM_TO_AUX");
            auto DeltaG_slice = (*DeltaG_tskij)(it_g, nda::ellipsis{});
            // DeltaX correction: the unperturbed G(τ) view is O_unpert (no copy)
            auto G_tau = unpert_G_slice(ibc, it_g);
            utils::check(!_spatial || (_field_slab && !ibc), "lr_gw: response stars need Q = 0 and no IBC ΔX or tr_pairing");
            if (_spatial)
              lift_response_pairs(*_field_slab, *_stars, *_spatial, *_fft_k, thc, DeltaG_slice,
                                  _spatial->first, origin[2], origin[3], _character, nullptr, nullptr, nullptr, &probe);
            else {
              utils::check(DeltaG_slice.shape(1) == nkpts,
                           "lr_gw: compact DeltaG requires field representative lift");
              lr_thc_comm::primary_to_aux(0, 0, DeltaG_slice, dG_skPQ, thc,
                                        MF->kp_to_ibz(), MF->kp_trev(), _kpq_map,
                                        ibc, G_tau ? &*G_tau : nullptr, _pair_mask ? &*_pair_mask : nullptr);
            }
            _Timer.stop("SIGMA_PRIM_TO_AUX");

            if (nkpts != 1) {
              _Timer.start("SIGMA_FT_R");
              auto G_3D = nda::reshape(dG_skPQ.local(), shape_t<3>{ns, n_aux_k, NP_loc * NQ_loc});
              for (long s = 0; s < ns; ++s) {
                if (_fft_k) {
                  if (_spatial) {
                    // the lift of the response stars left the pair columns in _spatial->first
                    probe.start("FIELD_FFT");
                    if (!_spatial->cols.empty()) _fft_k->k_to_R_mesh_ordered(_spatial->first, _spatial->first.extent(1) % 256 == 0);
                    probe.stop("FIELD_FFT");
                  } else if (_pair_mask) _fft_k->k_to_R(G_3D(s, nda::ellipsis{}), G_3D(s, nda::ellipsis{}), _pair_mask->runs);
                  else            _fft_k->k_to_R(G_3D(s, nda::ellipsis{}), G_3D(s, nda::ellipsis{}));
                } else {
                  auto f_Rk = opt_sf_Rk->local();
                  math::detail::gemm_guarded(f_Rk, G_3D(s, nda::ellipsis{}), ft_buffer);
                  G_3D(s, nda::ellipsis{}) = ft_buffer;
                }
              }
              _Timer.stop("SIGMA_FT_R");
            }

          }

          // ΔΣ^R(s) = -ΔG^R(s) ⊙ W_c^R - G^R(s) ⊙ ΔW^R, both terms in one tiled pass.
          // Term 2 reads the unperturbed G^R from the precomputed cache (τ for the forward pass,
          // β−τ for the backward pass), so the per-τ Primary→Aux + k→R FT are skipped.
          _Timer.start("SIGMA_HADPROD_R");
          for (long s = 0; s < ns; ++s) {
            std::array<math::had_sum_term_t, 2> terms;
            long nterms = 0;
            if (do_term1)
              terms[nterms++] = {lift->local()(s, nda::ellipsis{}).data(),
                                 dW_tRPQ->local()(it_local, nda::ellipsis{}).data()};
            if (do_term2) {
              auto& cache = minus_t ? *dG_mtau_tsRPQ : *dG_tsRPQ;
              terms[nterms++] = {cache.values(it_local, s, nda::ellipsis{}).data(), _spatial ? nullptr : W2_tau_RPQ.data()};
            }
            auto Sigma_RPQ = dSigma_sRPQ.local()(s, nda::ellipsis{});
            if (_spatial) {
              auto& pairs = *_spatial;
              auto dg = reuse ? cached->values(it_local,0,nda::ellipsis{}).data() : pairs.first.data();
              const double inv_nk = 1.0 / double(nkpts);
              for (long r = 0; r < nkpts; ++r)
                for (long j = 0; j < long(pairs.cols.size()); ++j) {
                  long c = r * NP_loc * NQ_loc + pairs.cols[j];
                  ComplexType val = 0.;
                  if (do_term1) val -= dg[r * long(pairs.cols.size()) + j] * terms[0].y[packed ? r * long(pairs.cols.size()) + j : c];
                  if (do_term2) val -= terms[nterms-1].x[r * long(pairs.cols.size()) + j] * pairs.second(r,j);
                  pairs.first(r,j) = val * inv_nk;
                }
            } else if (_pair_mask) {
              // Active (P,Q) runs of every R only, each with its mask weight
              const long ncol = NP_loc * NQ_loc;
              std::array<math::had_sum_term_t, 2> shifted = terms;
              for (long R = 0; R < nkpts; ++R)
                for (auto const& run : _pair_mask->runs) {
                  const long off = R * ncol + run.c0;
                  for (long it = 0; it < nterms; ++it) {
                    shifted[it].x = terms[it].x + off;
                    shifted[it].y = terms[it].y + off;
                  }
                  math::had_sum(Sigma_RPQ.data() + off, shifted.data(), nterms, run.len, -run.weight);
                }
            } else {
              math::had_sum(Sigma_RPQ.data(), terms.data(), nterms, NP_loc * NQ_loc * nkpts, -1.0);
            }
          }
          _Timer.stop("SIGMA_HADPROD_R");

          // --- R→k FFT on accumulated Sigma (once); R-space → k-space alias ---
          if (nkpts != 1) {
            _Timer.start("SIGMA_FT_R");
            auto Sigma_3D = nda::reshape(dSigma_sRPQ.local(), shape_t<3>{ns, n_aux_k, NP_loc * NQ_loc});
            for (long s = 0; s < ns; ++s) {
              if (_fft_k) {
                if (_spatial) _spatial->inverse(*_fft_k, dSigma_sRPQ.local()(s,nda::ellipsis{}), _character, /*packed=*/true, &probe);
                else if (_pair_mask) _fft_k->R_to_k(Sigma_3D(s, nda::ellipsis{}), Sigma_3D(s, nda::ellipsis{}), _pair_mask->runs);
                else            _fft_k->R_to_k(Sigma_3D(s, nda::ellipsis{}), Sigma_3D(s, nda::ellipsis{}));
              } else {
                auto f_kR = opt_sf_kR->local();
                math::detail::gemm_guarded(f_kR, Sigma_3D(s, nda::ellipsis{}), ft_buffer);
                Sigma_3D(s, nda::ellipsis{}) = ft_buffer;
              }
            }
            _Timer.stop("SIGMA_FT_R");
          }
          auto& dSigma_skPQ = dSigma_sRPQ;  // now in k-space after the R→k FT

          // --- aux_to_primary on accumulated Sigma (once), into τ slab it_out ---
          _Timer.start("SIGMA_AUX_TO_PRIM");
          if (!_a2p) _init_a2p(thc, dSigma_skPQ.grid()[3], dSigma_skPQ.origin()[2], dSigma_skPQ.origin()[3], NP_loc, NQ_loc, nkpts, sDeltaSigma_tskij);
          _a2p->project(dSigma_skPQ.local(), thc, _a2p_groups, sDeltaSigma_tskij, it_out, _Timer,
                        "SIGMA_A2P_GEMM", "SIGMA_A2P_YREDUCE", "SIGMA_A2P_GEMM_P", "SIGMA_A2P_REDUCE", "SIGMA_A2P_WAIT");
          _Timer.stop("SIGMA_AUX_TO_PRIM");
        } // pass
      } // it_local

      // Without response stars: free the ΔG buffer and the projection arrays before the next Π and W solve
      if (!_spatial) {
        _dG_skPQ.reset();
        if (_a2p) _a2p->release_buffers();
      }

      _Timer.stop("SIGMA_POOL_LOOP");
      // Synchronize and distribute across all nodes
      _Timer.start("SIGMA_FINAL_REDUCE");
      _Timer.start("SIGMA_FINAL_WAIT");   // the wait for the slowest tau pool, separated from the transfer
      sDeltaSigma_tskij.communicator()->barrier();
      _Timer.stop("SIGMA_FINAL_WAIT");
      if (_sigma_node_t_range) {
        // Gather the slabs of each node, unless the caller does it after its per-τ steps
        if (!_defer_gather) _complete_sigma_over_nodes(sDeltaSigma_tskij);
      } else {
        // Sum the arrays over the nodes
        sDeltaSigma_tskij.all_reduce_parallel();
      }
      _Timer.stop("SIGMA_FINAL_REDUCE");

      // tr_pairing: the node-replicated ΔΣ holds the masked projections A(k); complete it from the partners
      if (_pair_mask) {
        _Timer.start("SIGMA_PAIR_RECOVER");
        _recover_pair_masked_sigma(sDeltaSigma_tskij);
        _Timer.stop("SIGMA_PAIR_RECOVER");
      }

      // Precomputed IBC correction, added once per node after the reduction: every
      // τ slab was written above, and each node holds the full ΔΣ. Striped over the
      // node's ranks, as _sigma_div_correction.
      if (ibc && ibc->sDeltaSigma_ibc_tskij.has_value()) {
        _Timer.start("SIGMA_AUX_TO_PRIM");
        utils::check(ibc->sDeltaSigma_ibc_tskij->shape() == sDeltaSigma_tskij.shape(),
                     "lr_gw::_eval_sigma_Rspace: IBC ΔΣ shape differs from ΔΣ's");
        auto node_comm = sDeltaSigma_tskij.node_comm();
        auto [i0, i1] = itertools::chunk_range(0, long(sDeltaSigma_tskij.size()),
                                               node_comm->size(), node_comm->rank());
        ComplexType* sigma = sDeltaSigma_tskij.local().data();
        const ComplexType* sigma_ibc = ibc->sDeltaSigma_ibc_tskij->local().data();
        sDeltaSigma_tskij.node_sync();
        for (long i = i0; i < i1; ++i) sigma[i] += sigma_ibc[i];
        sDeltaSigma_tskij.node_sync();
        sDeltaSigma_tskij.communicator()->barrier();
        _Timer.stop("SIGMA_AUX_TO_PRIM");
      }

      _Timer.stop("EVALUATE_SIGMA_R");
    }


    // =========================================================================
    // _init_tr_sewing: X(-k) = conj(X(k)) T_k and the k maps of the TR pairing
    // =========================================================================
    void lr_gw::_init_tr_sewing(thc_reader_t& thc) {
      using F_matrix_t = nda::matrix<ComplexType, nda::F_layout>;
      auto MF = thc.MF();
      const long nkpts = MF->nkpts();
      const long nbnd = MF->nbnd();
      const long Np = thc.Np();
      // 1. pairs {k, -k-q_pert} and the map k -> -k
      nda::array<double, 1> zero_q(3);
      zero_q = 0.0;
      _tr_pairs = utils::make_tr_pair_map(MF->kpts_crystal(), _q_pert);
      auto minus_k = utils::make_tr_pair_map(MF->kpts_crystal(), zero_q).partner;
      _tr_sewing_kij.resize(nkpts, nbnd, nbnd);
      _tr_sewing_kij = ComplexType(0.0);
      _tr_sewing_identity.assign(nkpts, 0);
      // 2. T_k = argmin ||conj(X(k)) T - X(-k)||, T_k = 1 where X(-k) = conj(X(k)) holds to round-off;
      //    k split over the ranks of the τ pool and summed below
      double worst = 0.0;
      for (long k = _tau_comm->rank(); k < nkpts; k += _tau_comm->size()) {
        auto Xk = thc.X(0, 0, k);
        auto Xmk = thc.X(0, 0, minus_k(k));
        nda::array<ComplexType, 2> Xm(Xmk);
        const double norm_Xm = nda::frobenius_norm(Xm);
        F_matrix_t A(Np, nbnd);
        A = nda::conj(Xk);
        if (nda::frobenius_norm(nda::array<ComplexType, 2>(A - Xm)) <= 1e-13 * norm_Xm) {
          _tr_sewing_identity[k] = 1;
          for (long i = 0; i < nbnd; ++i) _tr_sewing_kij(k, i, i) = 1.0;
          continue;
        }
        F_matrix_t A_fit(A), B(Np, nbnd);
        B = Xm;
        nda::array<double, 1> S(nbnd);
        int rank = 0;
        long info = nda::lapack::gelss(A_fit, B, S, -1.0, rank);
        utils::check(info == 0, "lr_gw::_init_tr_sewing: gelss failed (info={}) at k={}", info, k);
        nda::array<ComplexType, 2> T(B(nda::range(0, nbnd), nda::range::all));
        // padded bands of k (zero columns of X(k) and X(-k)) do not mix with the active ones: T_k = 1 on them
        for (long i = MF->nbnd_k(int(k)); i < nbnd; ++i) {
          T(i, nda::range::all) = ComplexType(0.0);
          T(nda::range::all, i) = ComplexType(0.0);
          T(i, i) = 1.0;
        }
        nda::array<ComplexType, 2> res(Np, nbnd);
        nda::blas::gemm(ComplexType(1.0), nda::array<ComplexType, 2>(A), T, ComplexType(0.0), res);
        res -= Xm;
        const double rel = nda::frobenius_norm(res) / norm_Xm;
        worst = std::max(worst, rel);
        utils::check(rel < 1e-8,
                     "lr_gw::_init_tr_sewing: X(-k) = conj(X(k)) T_k fails at k={} (relative residual {:.2e} > 1e-8): the "
                     "band window cuts a degenerate multiplet differently at k and -k, tr_pairing is not valid", k, rel);
        // 3. the recovery formula uses T^-1 = T^†: ||T^† T - 1||_F / sqrt(nbnd) < 1e-8
        nda::array<ComplexType, 2> TdT(nbnd, nbnd);
        nda::blas::gemm(ComplexType(1.0), nda::dagger(T), T, ComplexType(0.0), TdT);
        for (long i = 0; i < nbnd; ++i) TdT(i, i) -= 1.0;
        const double unit = nda::frobenius_norm(TdT) / std::sqrt(double(nbnd));
        utils::check(unit < 1e-8, "lr_gw::_init_tr_sewing: the sewing matrix T_k is not unitary at k={} (||T^†T - 1|| = {:.2e})",
                     k, unit);
        _tr_sewing_kij(k, nda::ellipsis{}) = T;
      }
      _tau_comm->all_reduce_in_place_n(_tr_sewing_kij.data(), _tr_sewing_kij.size(), std::plus<>{});
      std::vector<long> identity_l(_tr_sewing_identity.begin(), _tr_sewing_identity.end());
      _tau_comm->all_reduce_in_place_n(identity_l.data(), identity_l.size(), std::plus<>{});
      _tau_comm->all_reduce_in_place_n(&worst, 1, mpi3::max<>{});
      for (long k = 0; k < nkpts; ++k) _tr_sewing_identity[k] = identity_l[k] ? 1 : 0;
      app_log(3, "    tr_pairing: sewing residual max {:.2e}, T_k != 1 at {} of {} k",
              worst, long(nkpts - std::count(_tr_sewing_identity.begin(), _tr_sewing_identity.end(), char(1))), nkpts);
    }


    // =========================================================================
    // _check_tr_even_DeltaG: ΔG(k) = conj(T_{k+q}) ΔG(-k-q)^T T_k^T
    // =========================================================================
    void lr_gw::_check_tr_even_DeltaG(const nda::array_view<ComplexType, 5>& DeltaG_tskij) {
      const long nt = DeltaG_tskij.shape(0);
      // 1. τ slices tested: first and middle; ΔG(τ) of a TR-even source satisfies the sewing relation at every τ
      for (long it : {0L, nt / 2}) {
        double num = 0.0, den = 0.0;
        for (long k = 0; k < long(_tr_sewing_kij.shape(0)); ++k) {
          const long h = _tr_pairs.partner(k), kq = _kpq_map(k);
          // 2. ΔG(k) - conj(T_{k+q}) ΔG(h)^T T_k^T
          nda::matrix<ComplexType> Tkq_conj = nda::conj(_tr_sewing_kij(kq, nda::ellipsis{}));
          nda::matrix<ComplexType> Yt = nda::transpose(DeltaG_tskij(it, 0, h, nda::ellipsis{}));
          nda::matrix<ComplexType> tmp(Yt.shape());
          nda::matrix<ComplexType> pred(Yt.shape());
          nda::blas::gemm(ComplexType(1.0), Tkq_conj, Yt, ComplexType(0.0), tmp);
          nda::blas::gemm(ComplexType(1.0), tmp, nda::transpose(_tr_sewing_kij(k, nda::ellipsis{})), ComplexType(0.0), pred);
          nda::matrix<ComplexType> Xk = DeltaG_tskij(it, 0, k, nda::ellipsis{});
          num += std::pow(nda::frobenius_norm(nda::matrix<ComplexType>(Xk - pred)), 2);
          den += std::pow(nda::frobenius_norm(Xk), 2);
        }
        const double rel = std::sqrt(num / std::max(den, 1e-300));
        utils::check(rel < 1e-4,
                     "lr_gw: tr_pairing needs a time-reversal-even ΔG, but ΔG(τ index {}) violates ΔG(k) = conj(T_(k+q)) "
                     "ΔG(-k-q)^T T_k^T by {:.2e} (relative L2)", it, rel);
      }
    }


    // =========================================================================
    // sigma_tau_points: the τ indices of ΔΣ that this node holds
    // =========================================================================
    std::vector<long> lr_gw::sigma_tau_points(long nt) const {
      std::vector<long> points;
      if (!sigma_gather_deferred()) {
        // ΔΣ is complete: every τ
        points.resize(nt);
        std::iota(points.begin(), points.end(), 0L);
        return points;
      }
      // Deferred: the forward slabs [t0, t1) of the node and the reflected slabs nt-1-it of those with it < nt/2
      auto const [t0, t1] = *_sigma_node_t_range;
      for (long it = t0; it < t1; ++it) points.push_back(it);
      for (long it = std::min(t1, nt / 2) - 1; it >= t0; --it) points.push_back(nt - 1 - it);
      return points;
    }

    // =========================================================================
    // _complete_sigma_over_nodes: ΔΣ(τ) from the τ slabs of each node
    // =========================================================================
    void lr_gw::_complete_sigma_over_nodes(sArrv_5D_t& sDeltaSigma_tskij) {
      auto& inter = *sDeltaSigma_tskij.internode_comm();
      const long n_peers = inter.size();
      const long nt = sDeltaSigma_tskij.shape()[0];
      const long n = sDeltaSigma_tskij.local().size();
      const long n_per_t = n / nt;
      const long nchunks = sDeltaSigma_tskij.node_comm()->size();
      const long my_chunk = sDeltaSigma_tskij.node_comm()->rank();
      const long half = nt / 2;   // the reflected slab nt-1-it is written for it < half
      utils::check(n_peers * sDeltaSigma_tskij.node_comm()->size() == sDeltaSigma_tskij.communicator()->size(),
                   "lr_gw::_complete_sigma_over_nodes: internode communicator does not span the nodes");

      // 1. τ range of the node of every member of the internode communicator
      std::vector<long> t_ranges(2 * n_peers);
      inter.all_gather_n(_sigma_node_t_range->data(), 2, t_ranges.data());

      // 2. Forward and reflected element ranges of each node, of which this rank moves its chunk
      std::vector<long> lo_fwd(n_peers), hi_fwd(n_peers), lo_ref(n_peers), hi_ref(n_peers);
      for (long k = 0; k < n_peers; ++k) {
        const long t0 = t_ranges[2 * k], t1 = t_ranges[2 * k + 1];
        const long t1_ref = std::min(t1, half);   // reflected slabs [nt - t1_ref, nt - t0), empty if t0 >= half
        const long len_fwd = (t1 - t0) * n_per_t, len_ref = std::max(0L, t1_ref - t0) * n_per_t;
        auto [f0, f1] = utils::part_map::slice(len_fwd, nchunks, my_chunk);
        auto [r0, r1] = utils::part_map::slice(len_ref, nchunks, my_chunk);
        lo_fwd[k] = t0 * n_per_t + f0;
        hi_fwd[k] = t0 * n_per_t + f1;
        lo_ref[k] = (nt - t1_ref) * n_per_t + r0;
        hi_ref[k] = (nt - t1_ref) * n_per_t + r1;
      }

      // 3. In-place allgatherv of the two ranges
      sDeltaSigma_tskij.node_sync();
      utils::allgatherv_ranges_in_place(inter, sDeltaSigma_tskij.local().data(), n, lo_fwd, hi_fwd);
      utils::allgatherv_ranges_in_place(inter, sDeltaSigma_tskij.local().data(), n, lo_ref, hi_ref);
      sDeltaSigma_tskij.node_sync();
    }

    // =========================================================================
    // _recover_pair_masked_sigma: ΔΣ(k) = A(k) + conj(T_{k+q}) A(-k-q)^T T_k^T
    // =========================================================================
    void lr_gw::_recover_pair_masked_sigma(sArrv_5D_t& sDeltaSigma_tskij) {
      auto [nts, ns, nkpts, nbnd, nbnd2] = sDeltaSigma_tskij.shape();
      auto node_comm = sDeltaSigma_tskij.node_comm();
      const long node_rank = node_comm->rank(), node_size = node_comm->size();
      const long npairs = long(_tr_pairs.reps.size());
      auto Sigma = sDeltaSigma_tskij.local();
      // F_k(X) = conj(T_{k+q}) X^T T_k^T for the partner block X of k, added to the block of k
      auto add_partner_transposed = [&](long k, nda::matrix<ComplexType> const& X, nda::matrix<ComplexType>& out,
                                        nda::matrix<ComplexType>& tmp) {
        const long kq = _kpq_map(k);
        if (_tr_sewing_identity[k] and _tr_sewing_identity[kq]) {
          // T = 1: out += X^T
          for (long i = 0; i < nbnd; ++i)
            for (long j = 0; j < nbnd; ++j) out(i, j) += X(j, i);
        } else {
          // out += conj(T_{k+q}) X^T T_k^T
          nda::matrix<ComplexType> Tkq_conj = nda::conj(_tr_sewing_kij(kq, nda::ellipsis{}));
          nda::blas::gemm(ComplexType(1.0), Tkq_conj, nda::transpose(X), ComplexType(0.0), tmp);
          nda::blas::gemm(ComplexType(1.0), tmp, nda::transpose(_tr_sewing_kij(k, nda::ellipsis{})), ComplexType(1.0), out);
        }
      };
      nda::matrix<ComplexType> a(nbnd, nbnd), b(nbnd, nbnd), out_a(nbnd, nbnd), out_b(nbnd, nbnd), tmp(nbnd, nbnd);
      sDeltaSigma_tskij.node_sync();
      // 1. every (τ, s, pair {k, h = -k-q}) item: both blocks from the old pair, written back
      for (long item = node_rank; item < nts * ns * npairs; item += node_size) {
        const long it = item / (ns * npairs), is = (item / npairs) % ns, ip = item % npairs;
        const long k = _tr_pairs.reps[ip], h = _tr_pairs.partner(k);
        a = Sigma(it, is, k, nda::ellipsis{});
        out_a = a;
        if (h == k) {
          // 2. fixed point: ΔΣ(k) = A(k) + conj(T_{k+q}) A(k)^T T_k^T
          add_partner_transposed(k, a, out_a, tmp);
        } else {
          // 3. pair: ΔΣ(k) = A(k) + F_k(A(h)), ΔΣ(h) = A(h) + F_h(A(k))
          b = Sigma(it, is, h, nda::ellipsis{});
          out_b = b;
          add_partner_transposed(k, b, out_a, tmp);
          add_partner_transposed(h, a, out_b, tmp);
          Sigma(it, is, h, nda::ellipsis{}) = out_b;
        }
        Sigma(it, is, k, nda::ellipsis{}) = out_a;
      }
      sDeltaSigma_tskij.node_sync();
      sDeltaSigma_tskij.communicator()->barrier();
    }


    // =========================================================================
    // _sigma_div_correction: LR-aware divergence correction
    //   ΔΣ^div_{ij} = factor · S(k+q) · ΔG · S(k)
    //
    // sDeltaSigma_tskij is shared memory, so the full ΔΣ is already replicated
    // on every node. gw_t::Sigma_div_correction splits the work across all
    // ranks into a temp and recombines with an internode all_reduce; profiling
    // showed that all_reduce dominated here. Instead, each node recomputes the
    // full (t,s,k) set (cheap gemms) and accumulates in place — trading
    // redundant flops for zero internode comm.
    // =========================================================================
    void lr_gw::_sigma_div_correction(
        sArrv_5D_t& sDeltaSigma_tskij,
        const nda::array_view<ComplexType, 5>& DeltaG_tskij,
        const nda::array_view<ComplexType, 4>& S_skij,
        thc_reader_t& thc,
        const nda::array<ComplexType, 1>& eps_inv_head,
        bool is_unpert_G) {
      // ΔG with the equilibrium head (term 1), G with the response head (term 2)
      auto div_treatment = is_unpert_G ? _div_response : _div_treatment;
      app_log(3, "  LR divergence correction: {}", div_treatment);

      if (thc.MF()->nqpts_ibz() == 1 and div_treatment != "ignore_g0") {
        app_log(3, "    nqpts_ibz == 1, taking div_treatment = ignore_g0");
        div_treatment = "ignore_g0";
      }

      if (div_treatment == "ignore_g0") {
        return;
      } else if (div_treatment.find("gygi") != std::string::npos) {
        auto MF = thc.MF();
        app_log(3, "    - madelung = {}", MF->madelung());
        auto [nts, ns, nkpts, nbnd, nbnd2] = sDeltaSigma_tskij.shape();
        auto nt_half = (nts % 2 == 0) ? nts / 2 : nts / 2 + 1;

        decltype(nda::range::all) all;

        // ΔΣ^div_{ij} += factor · S(k+q) · ΔG · S(k), accumulated in place.
        // Each node computes the full (t,s,k) set. The calculation is distributed
        // only over node_comm (single node). Avoid inter-node communication.
        auto node_comm = sDeltaSigma_tskij.node_comm();
        size_t node_rank = node_comm->rank();
        size_t node_size = node_comm->size();

        nda::array<ComplexType, 2> buffer_ib(nbnd, nbnd);
        auto Sigma_loc = sDeltaSigma_tskij.local();
        sDeltaSigma_tskij.node_sync();
        // Field expansion follows both head contributions and uses only these k.
        const size_t nout = _stars ? _stars->k.representatives.size() : nkpts;
        const bool compact_sigma = (_stars && sDeltaSigma_tskij.shape()[2] == long(nout) && long(nout) < MF->nkpts());
        const bool use_ibz_G = (is_unpert_G && _ibz_G_map && DeltaG_tskij.shape(2) == _ibz_G_map->nk_ibz);
        const bool compact_G = (!use_ibz_G && _stars && DeltaG_tskij.shape(2) == long(nout) && long(nout) < MF->nkpts());
        // Only the τ of this node if ΔΣ is completed over the nodes later
        const auto taus = sigma_tau_points(nts);
        for (size_t tsk = node_rank; tsk < taus.size() * ns * nout; tsk += node_size) {
          size_t it = taus[tsk / (ns * nout)];
          size_t is = (tsk / nout) % ns;
          size_t slot = tsk % nout;
          size_t ik = _stars ? _stars->k.representatives[slot] : slot;

          size_t it_pos = (it < nt_half) ? it : nts - it - 1;
          // Δε⁻¹ of a non-Hermitian source is complex (term 2); the equilibrium head of term 1 is real up to round-off
          const ComplexType head = is_unpert_G ? eps_inv_head(it_pos) : ComplexType(eps_inv_head(it_pos).real());
          const ComplexType factor = -1.0 * MF->madelung() * head;

          auto Sigma_ij = Sigma_loc(it, is, compact_sigma ? slot : ik, nda::ellipsis{});
          auto S_kq = S_skij(is, _kpq_map(ik), all, all);  // S at k+q
          auto S_k = S_skij(is, ik, all, all);              // S at k
          if (use_ibz_G) {
            const long ik_g = _ibz_G_map->kp_to_ibz(ik);
            if (_ibz_G_map->kp_trev(ik))
              nda::blas::gemm(S_kq, nda::transpose(DeltaG_tskij(it, is, ik_g, nda::ellipsis{})), buffer_ib);
            else
              nda::blas::gemm(S_kq, DeltaG_tskij(it, is, ik_g, nda::ellipsis{}), buffer_ib);
          } else {
            auto DeltaG_ab = DeltaG_tskij(it, is, compact_G ? slot : ik, nda::ellipsis{});
            nda::blas::gemm(S_kq, DeltaG_ab, buffer_ib);
          }
          nda::blas::gemm(factor, buffer_ib, S_k, ComplexType(1.0), Sigma_ij);
        }
        sDeltaSigma_tskij.node_sync();
        sDeltaSigma_tskij.communicator()->barrier();
      } else {
        utils::check(false, "Unsupported divergence treatment: {}", div_treatment);
      }
      app_log(3, "");
    }

  } // solvers
} // methods
