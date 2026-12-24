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


#include <array>
#include <string>

#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "numerics/shared_array/nda.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/gemm_guard.hpp"
#include "numerics/hadamard_sum.hpp"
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
#include "methods/scr_coulomb/lr_rpa_pi.hpp"

namespace methods {
  namespace solvers {

    lr_rpa_pi::lr_rpa_pi(nda::array<double, 1> const& q_pert, bool tr_pairing)
      : _q_pert(q_pert),
        _tr_pairing(tr_pairing),
        _Timer() {

      for (auto& v: {"EVALUATE_LR_PI", "PI_LR_ALLOC", "PI_LR_PRIM_TO_AUX",
                      "PI_LR_FT_R", "PI_LR_HADPROD"}) {
        _Timer.add(v);
      }
      for (auto v : field_subtimer_names) _Timer.add(v);
    }

    void lr_rpa_pi::_init_kpq_map(thc_reader_t& thc) {
      if (_kpq_map_initialized) return;
      auto MF = thc.MF();
      long nkpts = MF->nkpts();
      auto kpts_crys = MF->kpts_crystal();
      _kpq_map.resize(nkpts);
      utils::calculate_kpq_map(kpts_crys, _q_pert, _kpq_map);
      _kpq_map_initialized = true;
    }

    void lr_rpa_pi::_setup_workspace(thc_reader_t& thc,
                                      dArr_4D_t const& dDeltaPi_tqPQ, long ns,
                                      bool compact_DeltaG) {
      if (_setup_done) return;

      auto mpi = thc.mpi();
      auto MF = thc.MF();
      long nkpts = MF->nkpts();

      // τ-dist parameters read from the output array (single source of truth).
      auto [t_origin, q_origin, P_origin, Q_origin] = dDeltaPi_tqPQ.origin();
      auto [nt_loc, nq_loc, NP_loc, NQ_loc] = dDeltaPi_tqPQ.local_shape();
      long Np = dDeltaPi_tqPQ.global_shape()[2];
      auto tau_pgrid = dDeltaPi_tqPQ.grid();
      long np_P = tau_pgrid[2], np_Q = tau_pgrid[3];

      // k<->R transforms: blocked FFT by default; COQUI_DEBUG_GEMM_FT=1
      // selects the gemm path with explicit FT coefficients (kept for testing).
      const bool use_gemm_ft = utils::debug_gemm_ft();
      if (nkpts != 1 && use_gemm_ft) {
        _sf_Rk.emplace(*mpi, std::array<long, 2>{nkpts, nkpts});
        utils::k_to_R_coefficients(mpi->comm, nda::range(nkpts), MF->kpts(), MF->lattv(), MF->kp_grid(), *_sf_Rk);
        _sf_qR.emplace(*mpi, std::array<long, 2>{nkpts, nkpts});
        utils::R_to_k_coefficients(mpi->comm, nda::range(nkpts), MF->Qpts_ibz(), MF->lattv(), MF->kp_grid(), *_sf_qR);
        // f_minus_Rk for k→(-R) transform in Term 2: conj(e^{-ikR}/Nk) = e^{+ikR}/Nk
        _f_minus_Rk = nda::conj(_sf_Rk->local());
      }
      if (nkpts != 1 && !use_gemm_ft) {
        _fft_k.emplace(MF->kpts(), MF->lattv(), MF->kp_grid());
        _fft_q.emplace(MF->Qpts_ibz(), MF->lattv(), MF->kp_grid());
      }
      if (nkpts != 1)
        app_log(3, "    k<->R transform: {}", use_gemm_ft ? "gemm (COQUI_DEBUG_GEMM_FT)" : "FFT");

      // phase_ipR(iR) = e^{ip·R} where p = _q_pert (crystal coords), R = integer lattice indices
      // p·R = 2π(p[0]*a + p[1]*b + p[2]*c) by biorthogonality of direct/reciprocal lattice
      _phase_ipR.resize(nkpts);
      {
        auto kp_grid = MF->kp_grid();
        long nx = kp_grid(0), ny = kp_grid(1), nz = kp_grid(2);
        for (long iR = 0; iR < nkpts; ++iR) {
          long a = iR / (ny * nz), b = (iR / nz) % ny, c = iR % nz;
          if (a > nx / 2) a -= nx;
          if (b > ny / 2) b -= ny;
          if (c > nz / 2) c -= nz;
          double pR = 2.0 * M_PI * (_q_pert(0) * a + _q_pert(1) * b + _q_pert(2) * c);
          _phase_ipR(iR) = std::exp(ComplexType(0.0, pR));
        }
      }

      // t_intra communicator for rank-4 distributed buffers (collective split).
      _t_intra_comm.emplace(mpi->comm.split(t_origin, mpi->comm.rank()));
      utils::check(_t_intra_comm->size()==np_P*np_Q, "t_intra_comm.size() = {} != np_P*np_Q", _t_intra_comm->size());

      if (_stars && _fft_q)
        _spatial.emplace(*_stars, *MF, true, *_fft_q, P_origin, NP_loc, Q_origin, NQ_loc);
      if (_spatial && utils::is_q_gamma(_q_pert) && !_tr_pairing && _stars->k.representatives.size() < size_t(nkpts)) {
        _tau_mpi.emplace(utils::make_mpi_context(*_t_intra_comm));
        // A τ pool may span hosts. Each host independently forms complete batches
        // from its node-replicated ΔG, so the shared window needs no inter-host reduction.
        auto& local_team = _tau_mpi->node_comm;
        const long nr = _stars->k.representatives.size(), width = local_team.size();
        const long pool = _tau_mpi->comm.size(), batches = (nr + width - 1) / width;
        int eligible = (compact_DeltaG || width == pool || 2 * batches * pool <= nkpts) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &eligible, 1, MPI_INT, MPI_MIN, mpi->comm.get());
        if (eligible) {
          _field_slab.emplace(std::addressof(local_team), std::array<long,3>{width,thc.Np(),thc.Np()}, false, true);
          app_log(2, "field_ibz: Pi representative lift {} / {} k, {} matrices per host in pool of {}",
                  nr, nkpts, width, pool);
        }
      }
      if (_tr_pairing) {
        utils::check(ns == 1 && MF->npol() == 1, "lr_rpa_pi: tr_pairing requires nspin = npol = 1");
        utils::check(nkpts == 1 || !use_gemm_ft,
                     "lr_rpa_pi: tr_pairing needs the FFT k<->R transform (COQUI_DEBUG_GEMM_FT is set)");
        // 1. Pieces of the pivot axis: cut at the (P,Q) tile boundaries of every rank of the t group, L pieces per interval
        std::array<long, 4> my_tile = {P_origin, P_origin + NP_loc, Q_origin, Q_origin + NQ_loc};
        std::vector<long> cuts(4 * _t_intra_comm->size());
        _t_intra_comm->all_gather_n(my_tile.data(), 4, cuts.data());
        const int L = 4;  // pieces per tile interval, as lr_gw
        // 2. This rank's active sub-blocks
        _pair_mask.emplace(make_pivot_pair_mask(Np, P_origin, NP_loc, Q_origin, NQ_loc, cuts, L));
        app_log(3, "    tr_pairing: pair mask L = {}, {:.1f}% of the local (P,Q) tile active",
                L, 100.0 * double(_pair_mask->n_active()) / std::max(1.0, double(NP_loc * NQ_loc)));
      }

      _setup_done = true;
    }

    /**
     * LR Polarization: ΔΠ^q(τ) from ΔG and G (R-space Hadamard product).
     *
     * Adapted from scr_coulomb_t::eval_Pi_rpa_Rspace (rpa_pi.icc:22-180).
     *
     * Π(τ) = G(τ)G(-τ), so ΔΠ = ΔG·G(-) + G·ΔG(-).
     * We use G(β-τ) = -G(-τ), with the sign absorbed into sp_factor.
     * The unperturbed G^R(τ)/G^R(β-τ) factors are supplied precomputed (in the
     * aux basis, from lr_precompute_G_R_pair); only ΔG is transformed per τ.
     * Two terms per τ point (p = q_pert):
     *
     * Term 1: ΔΠ^{(1),R}_{PQ}(τ) = ΔG^R_{PQ}(τ) · conj(G^R_{PQ}(β-τ))
     *   1. ΔG^k_{mn}(τ)   → ΔG^k_{PQ}     lr_thc_comm::primary_to_aux
     *   3. ΔG^k           → ΔG^R          k→R Fourier transform
     *   4. ΔG^R · conj(G^R(β-τ)) → ΔΠ^{(1),R}  Hadamard (G^R from cache, with conj)
     *
     * Term 2: ΔΠ^{(2),R}_{PQ}(τ) = G^R_{PQ}(τ) · e^{ip·R} [ΔG^{-R}(β-τ)]^T_{PQ}
     *   6. ΔG^k_{mn}(β-τ)  → [ΔG^k_{PQ}]^T  lr_thc_comm::primary_to_aux_transposed (dagger + conj)
     *   7. ΔG^k → ΔG^{-R} (conj(f_Rk))                       k→(-R) FT
     *   8. ΔG^{-R} → e^{ip·R} [ΔG^{-R}]^T                    transpose + phase
     *   9. G^R(τ) · phase·[ΔG^{-R}]^T → ΔΠ^{(2),R}           Hadamard (G^R from cache, no conj)
     *
     * With response stars (_spatial; Γ) ΔG obeys ΔG(-k) = η ΔG(k)^T, so term 2 is η G^R(τ) · ΔG^R(β-τ): ΔG(β-τ) takes
     * the path of term 1 (no transpose, k→R), and Σ reads the same array as its backward leg.
     *
     * Combine:
     *  10. sp_factor · (ΔΠ^{(1)} + ΔΠ^{(2)}) → ΔΠ^q          R→q Fourier transform
     *
     * conj(G^R) in term 1 uses G^R Hermiticity: conj(G^R_{PQ}) = G_{QP}(-R).
     * Term 2 cannot use conj(ΔG) since ΔG is NOT Hermitian at q≠0;
     * instead explicitly computes ΔG(-R) and transposes PQ.
     *
     * lr_thc_comm handles ΔG (asymmetric X(k+q)/X(k)).
     */
    dArr_4D_t lr_rpa_pi::evaluate_lr_Pi(
        const nda::array_view<ComplexType, 5>& G_tskij,
        const nda::array_view<ComplexType, 5>& DeltaG_tskij,
        thc_reader_t& thc,
        const lr_G_R_cache& dG_tsRPQ,
        const lr_G_R_cache& dG_mtau_tsRPQ,
        const lr_ibc_DeltaX* ibc, long field_slots, lr_G_R_cache* forward, lr_G_R_cache* backward)
    {
      using local_Array_4D_t = nda::array<ComplexType, 4>;
      using math::nda::make_distributed_array;
      _Timer.start("EVALUATE_LR_PI");
      _init_kpq_map(thc);

      auto mpi = thc.mpi();
      auto MF = thc.MF();

      long nkpts = MF->nkpts();

      long nt_f  = G_tskij.shape(0);
      long ns    = G_tskij.shape(1);
      long Np    = thc.Np();
      long nt_half = (nt_f % 2 == 0)? nt_f / 2 : nt_f / 2 + 1;
      double sp_factor = (ns == 2)? -1.0 : -2.0;

      utils::check(MF->nqpts() == MF->nqpts_ibz() and MF->nqpts() == MF->nkpts(),
                   "lr_rpa_pi::evaluate_lr_Pi: Symmetry not allowed. nqpts={}, nqpts_ibz={}, nkpts={}",
                   MF->nqpts(), MF->nqpts_ibz(), MF->nkpts());

      const bool compact_dG = (_stars && DeltaG_tskij.shape(2) == long(_stars->k.representatives.size()) &&
                               DeltaG_tskij.shape(2) < nkpts);
      utils::check(G_tskij.shape(0) == DeltaG_tskij.shape(0) &&
                   G_tskij.shape(1) == DeltaG_tskij.shape(1) &&
                   G_tskij.shape(3) == DeltaG_tskij.shape(3) &&
                   G_tskij.shape(4) == DeltaG_tskij.shape(4),
                   "lr_rpa_pi::evaluate_lr_Pi: G and DeltaG shape mismatch. G=({},{},{},{},{}), DeltaG=({},{},{},{},{})",
                   G_tskij.shape(0), G_tskij.shape(1), G_tskij.shape(2), G_tskij.shape(3), G_tskij.shape(4),
                   DeltaG_tskij.shape(0), DeltaG_tskij.shape(1), DeltaG_tskij.shape(2), DeltaG_tskij.shape(3), DeltaG_tskij.shape(4));

      // τ-dist: distribute over τ and PQ
      auto [tau_pgrid, tau_bsize] = utils::lr_W_q_local_dist(mpi->comm.size(), nt_half, Np, mpi->ranks_per_node);

      app_log(3, "\n  LR polarization: ΔΠ = ΔG·G + G·ΔG (R-space)");
      app_log(3, "    q_pert = ({:.6f}, {:.6f}, {:.6f})", _q_pert(0), _q_pert(1), _q_pert(2));
      app_log(3, "    processor grid for Pi: (t, q, P, Q) = ({}, {}, {}, {})",
                 tau_pgrid[0], tau_pgrid[1], tau_pgrid[2], tau_pgrid[3]);

      _Timer.start("PI_LR_ALLOC");
      const bool packed = field_slots != 0;
      if (packed)
        utils::check(_stars && !_tr_pairing && !ibc && field_slots == long(_stars->q.representatives.size()) &&
                     field_slots < nkpts && !utils::debug_gemm_ft(), "Invalid compact field polarization");
      auto dDeltaPi_tqPQ = make_distributed_array<local_Array_4D_t>(
          mpi->comm, tau_pgrid, {nt_half, packed ? field_slots : nkpts, Np, Np}, tau_bsize);
      auto [t_origin, q_origin, P_origin, Q_origin] = dDeltaPi_tqPQ.origin();
      auto [nt_loc, nq_loc, NP_loc, NQ_loc] = dDeltaPi_tqPQ.local_shape();

      // One-time setup (comm split, shm FT-coefficient windows, phase array),
      // built lazily on the first call and reused across SCF iterations. Kept
      // out of the kernel for readability.
      _setup_workspace(thc, dDeltaPi_tqPQ, ns, compact_dG);

      // Work buffers, each nkpts·Np² per τ pool. Without response stars (no _spatial) they live for this call only.
      if (!_dDeltaG_skPQ) {   // true in every call without response stars, in the first call with them
        // Aux-basis buffer for the ΔG factor (lr_thc_comm). The unperturbed G
        // factor is supplied precomputed via the G^R cache, so no G buffer here.
        _dDeltaG_skPQ.emplace(make_distributed_array<local_Array_4D_t>(
            *_t_intra_comm, {1, 1, tau_pgrid[2], tau_pgrid[3]}, {ns, nkpts, Np, Np},
            {1, 1, tau_bsize[2], tau_bsize[3]}));
      }
      // Out-of-place FT buffer (term 1 uses it for ΔG^R, term 2 for ΔG^{-R}; the two terms run sequentially, so one
      // buffer suffices) and ΔΠ^R
      nda::matrix<ComplexType> fft_out;
      nda::array<ComplexType, 3> DeltaPi_RPQ;
      if (!_spatial) {
        fft_out.resize(nkpts, NP_loc*NQ_loc);
        DeltaPi_RPQ.resize(nkpts, NP_loc, NQ_loc);
        // tr_pairing: the entries outside the active blocks stay zero (only the active runs are written)
        if (_pair_mask) DeltaPi_RPQ = ComplexType(0.0);
      }

      // Local aliases so the loop body below reads as before
      // gemm-path coefficients (_sf_Rk/_sf_qR/_f_minus_Rk) are dereferenced
      // lazily inside the gemm branches; empty in FFT mode
      auto& f_minus_Rk = _f_minus_Rk;
      auto& phase_ipR = _phase_ipR;
      auto& dDeltaG_skPQ = *_dDeltaG_skPQ;
      _Timer.stop("PI_LR_ALLOC");

      auto DeltaG_skPQ_loc = dDeltaG_skPQ.local();
      auto DeltaPi_tqPQ_loc  = dDeltaPi_tqPQ.local();
      utils::check(!_tr_pairing || ibc == nullptr, "lr_rpa_pi: tr_pairing does not support the IBC ΔX terms");
      // Sub-timers of the field kernels
      field_probe_t probe{&_Timer};
      const pivot_pair_mask_t* mask = _pair_mask ? &*_pair_mask : nullptr;
      if (mask) DeltaPi_tqPQ_loc = ComplexType(0.0);  // the entries outside the active blocks are never written

      // ΔΠ^R(R, c) [+]= factor · x(R, c) · y(R, c) · (y_scale(R)) on the columns c of the active runs of the mask (all columns
      // without a mask), each run with its mask weight; the row R of x, y and out has ncol columns
      auto had_sum_masked = [&](ComplexType* out, const ComplexType* x, const ComplexType* y, long nR, long ncol,
                                bool conj_y, const ComplexType* y_scale_R, double factor, bool accumulate) {
        for (long iR = 0; iR < nR; ++iR)
          for (auto const& run : mask->runs) {
            const long off = iR * ncol + run.c0;
            math::had_sum_term_t term{x + off, y + off, conj_y, y_scale_R != nullptr,
                                      y_scale_R ? y_scale_R[iR] : ComplexType(1.0)};
            math::had_sum(out + off, &term, 1, run.len, factor * run.weight, accumulate);
          }
      };

      // Unperturbed G^R factors are supplied precomputed (constant across SCF
      // iterations; IBC-independent — corrections enter via ΔG): the per-τ G
      // Primary→Aux and k→R FT are skipped and the Hadamard products read the
      // cache slices directly. The cache must share Π's (it,s,R,P,Q) τ-dist.
      for (auto const* c : {&dG_tsRPQ, &dG_mtau_tsRPQ})
        c->check(t_origin, nt_loc, ns, nkpts, P_origin, NP_loc, Q_origin, NQ_loc, _spatial);

      if (forward) {
        utils::check(packed && _field_slab && !ibc && ns == 1, "forward ΔG requires packed field Π");
        forward->check(t_origin, nt_loc, ns, nkpts, P_origin, NP_loc, Q_origin, NQ_loc, _spatial);
      }
      if (backward) {
        utils::check(packed && _field_slab && !ibc && ns == 1, "backward ΔG requires packed field Π");
        backward->check(t_origin, nt_loc, ns, nkpts, P_origin, NP_loc, Q_origin, NQ_loc, _spatial);
      }
      // ============================================
      // Main loop over τ
      // ============================================
      for (long it = 0; it < nt_loc; ++it) {
        long it_global = it + t_origin;
        long it_beta_minus = nt_f - it_global - 1;

        // ============================================
        // Term 1: ΔΠ^{(1),R} = ΔG^R(τ) · conj(G^R(β-τ))
        // ============================================

        // === Step 1: ΔG^k_{mn}(τ) → ΔG^k_{PQ}(τ)  [lr_thc_comm::primary_to_aux] ===
        //     Input: DeltaG_tskij(τ), Output: dDeltaG_skPQ
        _Timer.start("PI_LR_PRIM_TO_AUX");
        auto G_tau = unpert_G_slice(ibc, it_global);
        auto first = [&]() -> nda::array_view<ComplexType,2> {
          if (forward) return forward->values(it,0,nda::ellipsis{});
          return _spatial->first();
        };
        if (_field_slab && !ibc) {
          auto first_view = first();
          lift_response_pairs(*_field_slab, *_stars, *_spatial, *_fft_k, thc, DeltaG_tskij(it_global, nda::ellipsis{}),
                              first_view, P_origin, Q_origin, _character, nullptr, nullptr, nullptr, &probe);
        } else {
          utils::check(!compact_dG, "lr_rpa_pi: compact DeltaG requires field representative lift");
          lr_thc_comm::primary_to_aux(0, 0, DeltaG_tskij(it_global, nda::ellipsis{}),
                                     dDeltaG_skPQ, thc,
                                     MF->kp_to_ibz(), MF->kp_trev(), _kpq_map,
                                     ibc, G_tau ? &*G_tau : nullptr, mask);
        }
        _Timer.stop("PI_LR_PRIM_TO_AUX");

        // === Steps 3+4 fused: k→R FT of ΔG + Hadamard with cached G^R(β-τ) ===
        //     ΔΠ^{(1),R}_{PQ}(τ) = Σ_s ΔG^R(s,τ) · conj(G^R(s,β-τ))
        if (_spatial) {
          _Timer.start("PI_LR_FT_R");
          auto dg = nda::reshape(DeltaG_skPQ_loc, shape_t<2>{nkpts, NP_loc * NQ_loc});
          if (_field_slab && !ibc) {
            auto v = first();
            probe.start("FIELD_FFT");
            if (!_spatial->cols.empty()) _fft_k->k_to_R_mesh_ordered(v, v.extent(1) % 256 == 0);
            probe.stop("FIELD_FFT");
          } else _spatial->transform(*_fft_k, dg, _spatial->first);
          _Timer.stop("PI_LR_FT_R");
        } else if (nkpts != 1) {
          for (long is = 0; is < ns; ++is) {
            auto DeltaG_2D = nda::reshape(DeltaG_skPQ_loc(is, nda::ellipsis{}),
                                           shape_t<2>{nkpts, NP_loc * NQ_loc});
            _Timer.start("PI_LR_FT_R");
            if (_fft_k) {
              if (mask) _fft_k->k_to_R(DeltaG_2D, fft_out, mask->runs);  // active (P,Q) columns only
              else      _fft_k->k_to_R(DeltaG_2D, fft_out);
            } else {
              math::detail::gemm_guarded(_sf_Rk->local(), DeltaG_2D, fft_out);
            }
            _Timer.stop("PI_LR_FT_R");

            // ΔΠ^{(1),R}(s) = sp_factor · ΔG^R(s,τ) · conj(G^R(s,β-τ)), summed over s
            _Timer.start("PI_LR_HADPROD");
            if (mask) {
              had_sum_masked(DeltaPi_RPQ.data(), fft_out.data(), dG_mtau_tsRPQ.values(it, is, nda::ellipsis{}).data(),
                             nkpts, NP_loc * NQ_loc, true, nullptr, sp_factor, is > 0);
            } else {
              math::had_sum_term_t term1{fft_out.data(), dG_mtau_tsRPQ.values(it, is, nda::ellipsis{}).data(), true};
              math::had_sum(DeltaPi_RPQ.data(), &term1, 1, DeltaPi_RPQ.size(), sp_factor, is > 0);
            }
            _Timer.stop("PI_LR_HADPROD");
          }
        } else {
          // nkpts == 1: R = 0 only, no FT; ΔΠ^{(1),R}(s) = sp_factor · ΔG(s,τ) · conj(G(s,β-τ)), summed over s
          _Timer.start("PI_LR_HADPROD");
          for (long s = 0; s < ns; ++s) {
            if (mask) {
              had_sum_masked(DeltaPi_RPQ.data(), DeltaG_skPQ_loc(s, nda::ellipsis{}).data(),
                             dG_mtau_tsRPQ.values(it, s, nda::ellipsis{}).data(), 1, NP_loc * NQ_loc, true, nullptr, sp_factor, s > 0);
            } else {
              math::had_sum_term_t term1{DeltaG_skPQ_loc(s, nda::ellipsis{}).data(),
                                         dG_mtau_tsRPQ.values(it, s, nda::ellipsis{}).data(), true};
              math::had_sum(DeltaPi_RPQ.data(), &term1, 1, DeltaPi_RPQ.size(), sp_factor, s > 0);
            }
          }
          _Timer.stop("PI_LR_HADPROD");
        }

        // ============================================
        // Term 2: ΔΠ^{(2),R} = G^R(τ) · e^{ip·R} [ΔG^{-R}(β-τ)]^T
        // ============================================

        auto G_beta = unpert_G_slice(ibc, it_beta_minus);
        if (_spatial) {
          // With response stars (Γ): e^{ip·R} = 1 and [ΔG^{-R}]^T = η ΔG^R, so ΔΠ^{(2),R} = η G^R(τ) · ΔG^R(β-τ)
          auto& pairs = *_spatial;
          // 1. ΔG^R(β-τ), written into Σ's backward cache if that is kept
          auto second = [&]() -> nda::array_view<ComplexType,2> {
            if (backward) return backward->values(it,0,nda::ellipsis{});
            return pairs.second();
          };
          _Timer.start("PI_LR_PRIM_TO_AUX");
          if (_field_slab && !ibc) {
            auto second_view = second();
            lift_response_pairs(*_field_slab, *_stars, pairs, *_fft_k, thc, DeltaG_tskij(it_beta_minus, nda::ellipsis{}),
                                second_view, P_origin, Q_origin, _character, nullptr, nullptr, nullptr, &probe);
          } else {
            utils::check(!compact_dG, "lr_rpa_pi: compact DeltaG requires field representative lift");
            lr_thc_comm::primary_to_aux(0, 0, DeltaG_tskij(it_beta_minus, nda::ellipsis{}),
                                       dDeltaG_skPQ, thc,
                                       MF->kp_to_ibz(), MF->kp_trev(), _kpq_map,
                                       ibc, G_beta ? &*G_beta : nullptr, mask);
          }
          _Timer.stop("PI_LR_PRIM_TO_AUX");
          _Timer.start("PI_LR_FT_R");
          if (_field_slab && !ibc) {
            auto v = second();
            probe.start("FIELD_FFT");
            if (!pairs.cols.empty()) _fft_k->k_to_R_mesh_ordered(v, v.extent(1) % 256 == 0);
            probe.stop("FIELD_FFT");
          } else pairs.transform(*_fft_k, nda::reshape(DeltaG_skPQ_loc, shape_t<2>{nkpts, NP_loc * NQ_loc}), pairs.second);
          _Timer.stop("PI_LR_FT_R");
          // 2. ΔΠ^R = sp_factor / nk · [ΔG^R(τ) · conj(G^R(β-τ)) + η G^R(τ) · ΔG^R(β-τ)]
          _Timer.start("PI_LR_HADPROD");
          auto lhs = first();
          auto rhs = second();
          auto gm = dG_mtau_tsRPQ.values(it,0,nda::ellipsis{}).data();
          auto gp = dG_tsRPQ.values(it,0,nda::ellipsis{}).data();
          const double pi_scale = sp_factor / double(nkpts), eta = _character.eta;
          for (long r = 0; r < nkpts; ++r)
            for (long j = 0; j < long(pairs.cols.size()); ++j) {
              long c = r * long(pairs.cols.size()) + j;
              pairs.first(r,j) = pi_scale * (lhs(r,j) * std::conj(gm[c]) + eta * gp[c] * rhs(r,j));
            }
          _Timer.stop("PI_LR_HADPROD");
          _Timer.start("PI_LR_FT_R");
          pairs.inverse(*_fft_q, DeltaPi_tqPQ_loc(it,nda::ellipsis{}), _character, packed, &probe);
          _Timer.stop("PI_LR_FT_R");
          continue;
        }

        // === Step 6: ΔG^k_{mn}(β-τ) → [ΔG^k_{PQ}]^T directly ===
        //     Uses identity: [O_PQ]^T = conj(X_R @ O^H @ X_L^H)
        //     Dagger and output conjugation are handled inside primary_to_aux_transposed.
        _Timer.start("PI_LR_PRIM_TO_AUX");
        utils::check(!compact_dG, "lr_rpa_pi: compact DeltaG requires field representative lift");
        lr_thc_comm::primary_to_aux_transposed(0, 0, DeltaG_tskij(it_beta_minus, nda::ellipsis{}),
                                              dDeltaG_skPQ, thc,
                                              MF->kp_to_ibz(), MF->kp_trev(), _kpq_map,
                                              ibc, G_beta ? &*G_beta : nullptr, mask);
        _Timer.stop("PI_LR_PRIM_TO_AUX");

        // === Steps 7+8+9 fused: k→(-R) FT of ΔG + phase + Hadamard with cached G^R(τ) ===
        //     ΔΠ^{(2),R}(τ) += Σ_s G^R(s,τ) · e^{ip·R} [ΔG^{-R}(s,β-τ)]^T
        if (nkpts != 1) {
          for (long is = 0; is < ns; ++is) {
            auto DeltaG_2D = nda::reshape(DeltaG_skPQ_loc(is, nda::ellipsis{}),
                                           shape_t<2>{nkpts, NP_loc * NQ_loc});
            _Timer.start("PI_LR_FT_R");
            if (_fft_k) {
              if (mask) _fft_k->k_to_mR(DeltaG_2D, fft_out, mask->runs);  // active (P,Q) columns only
              else      _fft_k->k_to_mR(DeltaG_2D, fft_out);
            } else {
              math::detail::gemm_guarded(f_minus_Rk, DeltaG_2D, fft_out);
            }
            _Timer.stop("PI_LR_FT_R");

            // ΔΠ^{(2),R}(s) += sp_factor · G^R(s,τ) · e^{ip·R} ΔG^{-R}(s,β-τ)^T, row by row in R for the phase
            _Timer.start("PI_LR_HADPROD");
            const long ncols = NP_loc * NQ_loc;
            const ComplexType* G_cached = dG_tsRPQ.values(it, is, nda::ellipsis{}).data();
            if (mask) {
              had_sum_masked(DeltaPi_RPQ.data(), G_cached, fft_out.data(), nkpts, ncols, false, phase_ipR.data(), sp_factor, true);
            } else {
              for (long iR = 0; iR < nkpts; ++iR) {
                math::had_sum_term_t term2{G_cached + iR*ncols, fft_out.data() + iR*ncols, false, true, phase_ipR(iR)};
                math::had_sum(DeltaPi_RPQ.data() + iR*ncols, &term2, 1, ncols, sp_factor, true);
              }
            }
            _Timer.stop("PI_LR_HADPROD");
          }
        } else {
          // nkpts == 1: R = 0 only, where e^{ip·R} = 1; ΔΠ^{(2),R}(s) += sp_factor · G(s,τ) · ΔG(s,β-τ)^T
          _Timer.start("PI_LR_HADPROD");
          for (long s = 0; s < ns; ++s) {
            if (mask) {
              had_sum_masked(DeltaPi_RPQ.data(), dG_tsRPQ.values(it, s, nda::ellipsis{}).data(),
                             DeltaG_skPQ_loc(s, nda::ellipsis{}).data(), 1, NP_loc * NQ_loc, false, nullptr, sp_factor, true);
            } else {
              math::had_sum_term_t term2{dG_tsRPQ.values(it, s, nda::ellipsis{}).data(),
                                         DeltaG_skPQ_loc(s, nda::ellipsis{}).data()};
              math::had_sum(DeltaPi_RPQ.data(), &term2, 1, DeltaPi_RPQ.size(), sp_factor, true);
            }
          }
          _Timer.stop("PI_LR_HADPROD");
        }

        // === Step 10: ΔΠ^R = ΔΠ^{(1)} + ΔΠ^{(2)} (sp_factor applied inside the Hadamard sums) → ΔΠ^q  [R→q FT] ===
        //     Input: DeltaPi_RPQ. Output: DeltaPi_tqPQ_loc
        if (nkpts != 1) {
          _Timer.start("PI_LR_FT_R");
          auto DeltaPi_tq_2D = nda::reshape(DeltaPi_tqPQ_loc(it, nda::ellipsis{}),
                                              shape_t<2>{nkpts, NP_loc * NQ_loc});
          auto DeltaPi_R_2D = nda::reshape(DeltaPi_RPQ, shape_t<2>{nkpts, NP_loc * NQ_loc});
          // DeltaPi_RPQ is rebuilt for the next tau, so the FFT may overwrite it
          if (_fft_q) {
            if (mask) _fft_q->R_to_k(DeltaPi_R_2D, DeltaPi_tq_2D, mask->runs);  // active (P,Q) columns only; ΔΠ_RPQ is kept
            else      _fft_q->R_to_k_clobber(DeltaPi_R_2D, DeltaPi_tq_2D);
          } else {
            math::detail::gemm_guarded(_sf_qR->local(), DeltaPi_R_2D, DeltaPi_tq_2D);
          }
          _Timer.stop("PI_LR_FT_R");
        } else {
          DeltaPi_tqPQ_loc(it, nda::ellipsis{}) = DeltaPi_RPQ;
        }
      } // it

      // Without response stars: free the ΔG buffer before the W solve. With them it is kept, and Σ borrows it
      // (field_lift_scratch).
      if (!_spatial) _dDeltaG_skPQ.reset();

      _Timer.stop("EVALUATE_LR_PI");

      app_log(3, "  LR polarization done.\n");
      print_timers(3);

      return dDeltaPi_tqPQ;
    }

  } // solvers
} // methods
