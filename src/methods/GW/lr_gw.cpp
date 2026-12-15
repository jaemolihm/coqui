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


#include <memory>
#include <optional>

#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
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

#include "mean_field/MF.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/ERI/thc_reader_t.hpp"
#include "methods/HF/lr_thc_comm.hpp"
#include "methods/GW/gw_t.h"
#include "methods/GW/lr_gw.hpp"

namespace methods {
  namespace solvers {

    lr_gw::lr_gw(nda::array<double, 1> const& q_pert, std::string div)
      : _q_pert(q_pert),
        _div_treatment(std::move(div)),
        _Timer() {

      for (auto& v: {"EVALUATE_SIGMA_R",
                      "SIGMA_ALLOC",
                      "SIGMA_PRIM_TO_AUX", "SIGMA_FT_R",
                      "SIGMA_HADPROD_R", "SIGMA_AUX_TO_PRIM",
                      "SIGMA_FT_COEFF", "SIGMA_W_COPY",
                      "SIGMA_FINAL_REDUCE", "SIGMA_CHAIN_INTERP",
                      "SIGMA_DIV_CORR",
                      "SIGMA_A2P_ALLOC", "SIGMA_A2P_GEMM",
                      "SIGMA_A2P_REDUCE"}) {
        _Timer.add(v);
      }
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
        const dArr_5D_t& dG_tsRPQ,
        const dArr_5D_t& dG_mtau_tsRPQ,
        const lr_ibc_DeltaX* ibc,
        const nda::array_view<ComplexType, 4>* S_skij,
        const nda::array<ComplexType, 1>* eps_inv_head,
        const nda::array<ComplexType, 1>* delta_eps_inv_head,
        const ijk_chain_t* chain) {

      _init_kpq_map(thc);

      app_log(3, "\n  LR-GW self-energy (fused): ΔΣ = -ΔG ⊙ W_c - G ⊙ ΔW (R-space)");
      app_log(3, "    q_pert = ({:.6f}, {:.6f}, {:.6f})", _q_pert(0), _q_pert(1), _q_pert(2));

      sDeltaSigma_tskij.set_zero();
      _eval_sigma_Rspace(sDeltaSigma_tskij, thc, &DeltaG_tskij, &dW_tRPQ, &G_tskij, &dDeltaW_tqPQ,
                         ibc, &dG_tsRPQ, &dG_mtau_tsRPQ, chain);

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
        const dArr_5D_t& dG_tsRPQ,
        const dArr_5D_t& dG_mtau_tsRPQ,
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
      _sigma_div_correction(sDeltaSigma_tskij, G_tskij, S_skij, thc, delta_eps_inv_head);
      _Timer.stop("SIGMA_DIV_CORR");
    }


    // =========================================================================
    // _setup_workspace: build the cached per-run workspace on the first call
    // (tau subcommunicator, work arrays, shm windows, FT coefficients / FFT
    // objects). The τ-dist is fixed for the solver's lifetime, so a plain
    // _setup_done guard suffices. PQ grid/block parameters are read from dW_ref.
    // =========================================================================
    void lr_gw::_setup_workspace(thc_reader_t& thc, dArr_4D_t const& dW_ref,
                                  bool do_term1, bool do_term2,
                                  long ns, long nk_ibz) {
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
      using local_Array_4D_t = memory::array<HOST_MEMORY, ComplexType, 4>;
      using math::nda::make_distributed_array;

      auto mpi = thc.mpi();
      auto MF = thc.MF();

      // PQ grid/block from dW_ref (axes 2,3). Both layouts (term1: t,R,P,Q;
      // term2: t,q,P,Q) put τ on axis 0 and the lattice axis on axis 1.
      auto gshape = dW_ref.global_shape();
      auto grid   = dW_ref.grid();
      auto bsize  = dW_ref.block_size();
      auto lshape = dW_ref.local_shape();
      long NP = gshape[2], NQ = gshape[3];
      long NP_loc = lshape[2], NQ_loc = lshape[3];
      long np_P = grid[2], np_Q = grid[3];
      long P_bs = bsize[2], Q_bs = bsize[3];
      long nkpts   = gshape[1];
      long t_origin = dW_ref.origin()[0];

      // aux_to_primary flattens (s,k) of the aux and primary operands
      // onto a common leading index, so the two k-axes must have equal extent.
      utils::check(nk_ibz == nkpts,
                   "lr_gw::_setup_workspace: nk_ibz={} != nkpts={}", nk_ibz, nkpts);

      _tau_comm.emplace(mpi->comm.split(t_origin, mpi->comm.rank()));
      _tau_mpi.emplace(utils::make_mpi_context(*_tau_comm));

      // The ΔG aux buffer is read by term 1 only.
      if (do_term1)
        _dG_skPQ.emplace(make_distributed_array<local_Array_4D_t>(
            *_tau_comm, {1, 1, np_P, np_Q}, {ns, nkpts, NP, NQ},
            {1, 1, P_bs, Q_bs}));
      _dSigma_skPQ.emplace(make_distributed_array<local_Array_4D_t>(
          *_tau_comm, {1, 1, np_P, np_Q}, {ns, nkpts, NP, NQ},
          {1, 1, P_bs, Q_bs}));

      // Contract: Σ is undivided along (s,k) and lives on _tau_comm, so each τ slab
      // of ΔΣ is written only by its pool, each rank of _tau_mpi->node_comm adding a
      // disjoint stripe. The all_reduce_parallel that closes _eval_sigma_Rspace sums
      // a pool's per-node partials when the pool spans nodes.

      // W2 tau-slice buffer (term 2 only; term 1 uses a contiguous view)
      if (do_term2) _W2_tau_RPQ.resize(nkpts, NP_loc, NQ_loc);

      // Aux→Primary partial: one (nbnd, nbnd) block per (s,k).
      _A2P_buf_iab.resize(ns * nkpts, MF->nbnd(), MF->nbnd());

      // k<->R transforms: blocked FFT by default; COQUI_DEBUG_GEMM_FT=1
      // selects the gemm path with explicit FT coefficients (kept for testing).
      _Timer.start("SIGMA_FT_COEFF");
      const bool use_gemm_ft = utils::debug_gemm_ft();
      if (nkpts != 1 && use_gemm_ft) {
        _ft_buffer.resize(nkpts, NP_loc * NQ_loc);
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

      _setup_term1 = do_term1;
      _setup_term2 = do_term2;
      _setup_done = true;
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
        const dArr_5D_t* dG_tsRPQ,
        const dArr_5D_t* dG_mtau_tsRPQ,
        const ijk_chain_t* chain) {
      _Timer.start("EVALUATE_SIGMA_R");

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
      auto nk_ibz = G_ref.shape(2);

      // Extract tau distribution and array dimensions from whichever W is available.
      // Term 1: dW_tRPQ     has (t,R,P,Q) layout, pgrid (tpools,1,np_P,np_Q).
      // Term 2: dDeltaW_tqPQ has (t,q,P,Q) layout, same pgrid — so a τ-slice of
      // either is one contiguous local block.
      // The PQ grid/block parameters are re-derived from dW_ref inside
      // _setup_workspace; here we only need the local PQ shape for the loop.
      dArr_4D_t const& dW_ref = do_term1 ? *dW_tRPQ : *dDeltaW_tqPQ;
      auto dW_lshape = dW_ref.local_shape();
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
        utils::check(dDeltaW_tqPQ->local_shape()[1] == nkpts,
                     "lr_gw: term2 q-axis must be undivided, nq_loc={} != nkpts={}",
                     dDeltaW_tqPQ->local_shape()[1], nkpts);
        utils::check(dDeltaW_tqPQ->local_shape()[2] == NP_loc &&
                     dDeltaW_tqPQ->local_shape()[3] == NQ_loc &&
                     dDeltaW_tqPQ->origin()[2] == dW_tRPQ->origin()[2] &&
                     dDeltaW_tqPQ->origin()[3] == dW_tRPQ->origin()[3],
                     "lr_gw: term2 PQ tiling mismatch vs term1 "
                     "(local ({},{}) origin ({},{}) vs local ({},{}) origin ({},{}))",
                     dDeltaW_tqPQ->local_shape()[2], dDeltaW_tqPQ->local_shape()[3],
                     dDeltaW_tqPQ->origin()[2], dDeltaW_tqPQ->origin()[3],
                     NP_loc, NQ_loc, dW_tRPQ->origin()[2], dW_tRPQ->origin()[3]);
      }

      app_log(3, "    nt_loc={}, nkpts={}, t_origin={}, NP_loc={}, NQ_loc={}",
              nt_loc, nkpts, t_origin, NP_loc, NQ_loc);

      // The G^R cache (it,s,R,P,Q) must share this call's τ-dist (hard check).
      if (do_term2) {
        long P_org_W = dW_ref.origin()[2], Q_org_W = dW_ref.origin()[3];
        std::array<long, 5> want_lshape = {nt_loc, ns, nkpts, NP_loc, NQ_loc};
        for (auto const* c : {dG_tsRPQ, dG_mtau_tsRPQ}) {
          utils::check(c->local_shape() == want_lshape && c->origin()[0] == t_origin &&
                       c->origin()[3] == P_org_W && c->origin()[4] == Q_org_W,
                       "lr_gw::_eval_sigma_Rspace: G^R cache layout mismatch vs τ-dist "
                       "(want local_shape (t,s,R,P,Q)=({},{},{},{},{}), origin t/P/Q={}/{}/{}).",
                       nt_loc, ns, nkpts, NP_loc, NQ_loc, t_origin, P_org_W, Q_org_W);
        }
      }

      // === Steps 0+1: tau subcommunicator, work arrays, FT coefficients ===
      // Built once and cached across SCF iterations (comm/node splits are
      // collective; shm windows and distributed buffers are expensive to
      // recreate). Kept out of the kernel for readability.
      _Timer.start("SIGMA_ALLOC");
      _setup_workspace(thc, dW_ref, do_term1, do_term2, ns, nk_ibz);

      // Local aliases so the loop body below reads as before.
      // The Σ buffer is accumulated in R-space (dSigma_sRPQ) and FT'd in place
      // to k-space (aliased dSigma_skPQ) before aux_to_primary.
      auto& dSigma_sRPQ = *_dSigma_skPQ;
      auto& ft_buffer = _ft_buffer;
      auto& W2_tau_RPQ = _W2_tau_RPQ;
      // gemm-path coefficients; engaged only when the FFT optionals are empty
      auto& opt_sf_Rk = _sf_Rk;
      auto& opt_sf_kR = _sf_kR;
      auto& opt_sf_qR = _sf_qR;
      _Timer.stop("SIGMA_ALLOC");

      // === Step 2: Per-tau loop with inner minus_t loop ===
      for (long it_local = 0; it_local < nt_loc; ++it_local) {
        // global W tau index (first half: 0..nt_half-1); with the I/J/K chain the local rows are chain->t_rows
        long it_w = chain ? chain->t_rows[t_origin + it_local] : t_origin + it_local;

        // I/J/K chain: this row serves the passes whose output τ is in K (a pass is also skipped at the midpoint)
        if (chain) {
          bool fwd_needed = chain->Sigma_out[it_w];
          bool bwd_needed = it_w < static_cast<long>(nt / 2) and chain->Sigma_out[nt - 1 - it_w];
          if (not fwd_needed and not bwd_needed) continue;
        }

        // --- W slices once per tau (reused for both minus_t passes) ---
        // Term 1's W (dW_tRPQ, (t,R,P,Q)) is a contiguous leading-index slice,
        // taken as a view inside the pass loop. Term 2's ΔW (dDeltaW_tqPQ,
        // (t,q,P,Q)) is transformed q→R out of place into W2_tau_RPQ (or copied
        // there for a single k).
        if (do_term2) {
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
            _fft_q->k_to_R(W2_in_2D, W2_2D);
            _Timer.stop("SIGMA_FT_R");
          } else {
            // Using the gemm path with explicit FT coefficients
            _Timer.start("SIGMA_FT_R");
            math::detail::gemm_guarded(opt_sf_qR->local(), W2_in_2D, W2_2D);
            _Timer.stop("SIGMA_FT_R");
          }
        }

        // --- Inner loop over forward (τ) and backward (β-τ) passes ---
        for (int pass = 0; pass < 2; ++pass) {
          bool minus_t = (pass == 1);

          // For backward pass, skip if at or past midpoint (already written by forward)
          if (minus_t && it_w >= static_cast<long>(nt / 2)) continue;

          long it_g = minus_t ? (nt - 1 - it_w) : it_w;
          long it_out = minus_t ? (nt - 1 - it_w) : it_w;

          // I/J/K chain: ΔΣ is not computed at this τ
          if (chain and not chain->Sigma_out[it_out]) continue;

          // Term 1: ΔG ⊙ W_c
          if (do_term1) {
            auto& dG_skPQ = *_dG_skPQ;
            // dG_skPQ needs no zeroing: primary_to_aux closes every (s,k) block
            // with a 3-argument gemm, i.e. β = 0, over the full local P range and
            // all of Q, so the whole local block is assigned before it is read.
            _Timer.start("SIGMA_PRIM_TO_AUX");
            auto DeltaG_slice = (*DeltaG_tskij)(it_g, nda::ellipsis{});
            // DeltaX correction: the unperturbed G(τ) view is O_unpert (no copy)
            auto G_tau = unpert_G_slice(ibc, it_g);
            lr_thc_comm::primary_to_aux(0, 0, DeltaG_slice, dG_skPQ, thc,
                                        MF->kp_to_ibz(), MF->kp_trev(), _kpq_map,
                                        ibc, G_tau ? &*G_tau : nullptr);
            _Timer.stop("SIGMA_PRIM_TO_AUX");

            if (nkpts != 1) {
              _Timer.start("SIGMA_FT_R");
              auto G_3D = nda::reshape(dG_skPQ.local(), shape_t<3>{ns, nkpts, NP_loc * NQ_loc});
              for (long s = 0; s < ns; ++s) {
                if (_fft_k) {
                  _fft_k->k_to_R(G_3D(s, nda::ellipsis{}), G_3D(s, nda::ellipsis{}));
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
              terms[nterms++] = {_dG_skPQ->local()(s, nda::ellipsis{}).data(),
                                 dW_tRPQ->local()(it_local, nda::ellipsis{}).data()};
            if (do_term2) {
              auto& cache = minus_t ? *dG_mtau_tsRPQ : *dG_tsRPQ;
              terms[nterms++] = {cache.local()(it_local, s, nda::ellipsis{}).data(), W2_tau_RPQ.data()};
            }
            auto Sigma_RPQ = dSigma_sRPQ.local()(s, nda::ellipsis{});
            math::had_sum(Sigma_RPQ.data(), terms.data(), nterms, NP_loc * NQ_loc * nkpts, -1.0);
          }
          _Timer.stop("SIGMA_HADPROD_R");

          // --- R→k FFT on accumulated Sigma (once); R-space → k-space alias ---
          if (nkpts != 1) {
            _Timer.start("SIGMA_FT_R");
            auto Sigma_3D = nda::reshape(dSigma_sRPQ.local(), shape_t<3>{ns, nkpts, NP_loc * NQ_loc});
            for (long s = 0; s < ns; ++s) {
              if (_fft_k) {
                _fft_k->R_to_k(Sigma_3D(s, nda::ellipsis{}), Sigma_3D(s, nda::ellipsis{}));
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
          long slab = long(sDeltaSigma_tskij.size()) / sDeltaSigma_tskij.shape()[0];
          lr_thc_comm::aux_to_primary(0, 0, ComplexType(1.0), dSigma_skPQ,
                                      sDeltaSigma_tskij, it_out * slab, _tau_mpi->node_comm,
                                      thc, MF->ks_to_k(0), _kpq_map, &_Timer, &_A2P_buf_iab);
          _Timer.stop("SIGMA_AUX_TO_PRIM");
        } // pass
      } // it_local

      // Synchronize and distribute across all nodes
      _Timer.start("SIGMA_FINAL_REDUCE");
      sDeltaSigma_tskij.all_reduce_parallel();
      _Timer.stop("SIGMA_FINAL_REDUCE");

      // I/J/K chain: ΔΣ(τ) = C_Σ ΔΣ(τ_K) on the slabs outside K, in place
      if (chain and chain->sigma_interpolated()) _interpolate_sigma_tau(sDeltaSigma_tskij, *chain);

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
        sDeltaSigma_tskij.win().fence();
        for (long i = i0; i < i1; ++i) sigma[i] += sigma_ibc[i];
        sDeltaSigma_tskij.win().fence();
        sDeltaSigma_tskij.communicator()->barrier();
        _Timer.stop("SIGMA_AUX_TO_PRIM");
      }

      _Timer.stop("EVALUATE_SIGMA_R");
    }


    // =========================================================================
    // _interpolate_sigma_tau: ΔΣ(τ) = C_Σ ΔΣ(τ_K) for the τ outside K (I/J/K chain)
    //
    // sDeltaSigma_tskij is shared memory and already holds the full ΔΣ on the K slabs on every node (all_reduce_parallel
    // ends with a node sync). The (s,k,i,j) columns are cut into chunks of a fixed width, dealt round-robin to the node's
    // ranks; the chunk width, and so the gemm shapes, do not depend on the node size. Every node interpolates its own
    // copy, so only the node-wide window fence closes it: no barrier over all ranks.
    // =========================================================================
    void lr_gw::_interpolate_sigma_tau(sArrv_5D_t& sDeltaSigma_tskij, const ijk_chain_t& chain) {
      _Timer.start("SIGMA_CHAIN_INTERP");
      const long nt_f = sDeltaSigma_tskij.shape()[0];
      const long ncols = long(sDeltaSigma_tskij.size()) / nt_f;
      const long K = chain.K;
      utils::check(chain.C_Sigma_tK.extent(0) == nt_f and chain.C_Sigma_tK.extent(1) == K,
                   "lr_gw::_interpolate_sigma_tau: C_Sigma is {} x {} for nt_f = {}, K = {}",
                   chain.C_Sigma_tK.extent(0), chain.C_Sigma_tK.extent(1), nt_f, K);
      constexpr long chunk = 512;
      auto node_comm = sDeltaSigma_tskij.node_comm();
      ComplexType* sigma = sDeltaSigma_tskij.local().data();
      long ichunk = 0;
      for (long c0 = 0; c0 < ncols; c0 += chunk, ++ichunk) {
        if (ichunk % node_comm->size() != node_comm->rank()) continue;
        long w = std::min(chunk, ncols - c0);
        // 1. ΔΣ(τ_K) on this column chunk
        nda::matrix<ComplexType> S_K(K, w), S_all(nt_f, w);
        for (long k = 0; k < K; ++k)
          for (long j = 0; j < w; ++j) S_K(k, j) = sigma[chain.rows_K[k] * ncols + c0 + j];
        // 2. ΔΣ(τ) = C_Σ ΔΣ(τ_K)
        nda::blas::gemm(chain.C_Sigma_tK, S_K, S_all);
        // 3. written outside K only: the K slabs keep their computed values
        for (long t = 0; t < nt_f; ++t) {
          if (chain.Sigma_out[t]) continue;
          for (long j = 0; j < w; ++j) sigma[t * ncols + c0 + j] = S_all(t, j);
        }
      }
      sDeltaSigma_tskij.win().fence();
      _Timer.stop("SIGMA_CHAIN_INTERP");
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
        const nda::array<ComplexType, 1>& eps_inv_head) {
      auto div_treatment = _div_treatment;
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
        sDeltaSigma_tskij.win().fence();
        for (size_t tsk = node_rank; tsk < nts * ns * nkpts; tsk += node_size) {
          size_t it = tsk / (ns * nkpts);
          size_t is = (tsk / nkpts) % ns;
          size_t ik = tsk % nkpts;

          size_t it_pos = (it < nt_half) ? it : nts - it - 1;
          RealType factor = -1.0 * MF->madelung() * eps_inv_head(it_pos).real();

          auto DeltaG_ab = DeltaG_tskij(it, is, ik, nda::ellipsis{});
          auto Sigma_ij = Sigma_loc(it, is, ik, nda::ellipsis{});
          auto S_kq = S_skij(is, _kpq_map(ik), all, all);  // S at k+q
          auto S_k = S_skij(is, ik, all, all);              // S at k
          nda::blas::gemm(S_kq, DeltaG_ab, buffer_ib);
          nda::blas::gemm(ComplexType(factor), buffer_ib, S_k, ComplexType(1.0), Sigma_ij);
        }
        sDeltaSigma_tskij.win().fence();
        sDeltaSigma_tskij.communicator()->barrier();
      } else {
        utils::check(false, "Unsupported divergence treatment: {}", div_treatment);
      }
      app_log(3, "");
    }

  } // solvers
} // methods
