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


#ifndef COQUI_LR_PRECOMPUTE_HPP
#define COQUI_LR_PRECOMPUTE_HPP

#include <algorithm>
#include <functional>
#include <optional>

#include "IO/app_loggers.h"
#include "nda/blas.hpp"
#include "numerics/gemm_guard.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/fft/fft_kR.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "numerics/shared_array/nda.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/lr_utils.hpp"
#include "utilities/mpi_context.h"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/ERI/thc_dZ_layout.hpp"
#include "methods/ERI/lr_field_stars.hpp"
#include "methods/HF/thc_solver_comm.hpp"
#include "mean_field/MF.hpp"

namespace methods {

/**
 * @brief Unperturbed G(τ) of the LR kernels: the weighted fit of the exact G(iω), G(τ) = w_to_tau_w_weighted(G(iω)).
 *
 * Called once by lr_driver::lr_setup, which takes the exact Dyson (or mean-field) G(iω) as its only unperturbed G.
 * Deriving G(τ) here makes the τ operand of the kernels (ΔΠ, ΔΣ, G^R, IBC) the fit of the very G(iω) that lr_dyson
 * linearizes about, by the same map as solve_dyson's ω -> τ step, so no caller has to keep two consistent arrays.
 *
 * @param mpi      - [INPUT] MPI context (comm, node_comm)
 * @param sG_wskij - [INPUT] exact unperturbed G(iω), shared (nw, ns, nk, nb, nb)
 * @param FT       - [INPUT] IAFT object
 * @return shared G(τ), (nt, ns, nk, nb, nb)
 */
template<math::shm::SharedArray sArr_t>
auto lr_precompute_G_tau(utils::mpi_context_t<mpi3::communicator>& mpi,
                         const sArr_t& sG_wskij,
                         const imag_axes_ft::IAFT& FT) {
  decltype(nda::range::all) all;
  using Array_view_5D_t = nda::array_view<ComplexType, 5>;
  auto [nw, ns, nk, nb, nb2] = sG_wskij.shape();
  long nt = FT.nt_f();
  auto sG_tskij = math::shm::make_shared_array<Array_view_5D_t>(mpi, {nt, ns, nk, nb, nb}, /*striped=*/true);

  auto G_w_loc = sG_wskij.local();
  auto G_t_loc = sG_tskij.local();
  nda::array<ComplexType, 3> G_w_buf(nw, nb, nb), G_t_buf(nt, nb, nb);
  // Each rank of a node fits its share of the (s, k) slabs into the node's shared G(τ); no inter-node communication
  sG_tskij.node_sync();
  for (long sk = mpi.node_comm.rank(); sk < ns * nk; sk += mpi.node_comm.size()) {
    long is = sk / nk, ik = sk % nk;
    G_w_buf = G_w_loc(all, is, ik, all, all);
    FT.w_to_tau_w_weighted(G_w_buf, G_t_buf, imag_axes_ft::fermion);
    G_t_loc(all, is, ik, all, all) = G_t_buf;
  }
  sG_tskij.node_sync();
  mpi.comm.barrier();
  return sG_tskij;
}

/**
 * @brief In-place q→R Fourier transform of W, (t,q,P,Q) → (t,R,P,Q).
 *
 * Input/output: dW_tqPQ with (t,q,P,Q) layout, pgrid (tpools,1,np_P,np_Q).
 * The input array is MOVED FROM and transformed in place, i.e. the caller's
 * (t,q) copy is consumed and is empty after the call — the returned array is the
 * only handle on that memory. For nkpts == 1 (Gamma-only), q-space == R-space
 * and there is nothing to do.
 *
 * @param dW_tqPQ_in - [INPUT/OUTPUT] W_c in THC basis, shape (nt_half, nkpts, NP, NQ);
 *                     moved from.
 * @param thc      - [INPUT] THC-ERI handler (provides MF for Qpts, lattv, kp_grid)
 * @return dW_tRPQ with (t,R,P,Q) layout
 */
template<nda::MemoryArray Array_4D_t, typename communicator_t>
auto lr_precompute_W_tRPQ(memory::darray_t<Array_4D_t, communicator_t>& dW_tqPQ_in,
                          THC_ERI auto& thc) {
  auto MF = thc.MF();
  auto mpi = thc.mpi();

  auto dW_tqPQ = std::move(dW_tqPQ_in);

  auto [nt_half, nkpts, NP, NQ] = dW_tqPQ.global_shape();
  auto [nt_loc, nk_loc, NP_loc, NQ_loc] = dW_tqPQ.local_shape();

  if (nkpts == 1) {
    app_log(2, "lr_precompute_W_tRPQ: nkpts=1 (Gamma-only), no transform needed");
    return dW_tqPQ;
  }

  app_log(2, "lr_precompute_W_tRPQ: in-place q->R transform on W");
  app_log(2, "  global: ({}, {}, {}, {}), local: ({}, {}, {}, {})",
          nt_half, nkpts, NP, NQ, nt_loc, nk_loc, NP_loc, NQ_loc);

  // W(t, R, c) = (1/nk) Σ_q e^{-i q·R} W(t, q, c) for each local τ slice, c the local (P, Q) columns: an FFT on a full
  // Γ-centred q mesh (unless COQUI_DEBUG_GEMM_FT), else the gemm with f_qR of utils::k_to_R_coefficients (the same
  // convention, fft_kR.hpp)
  if (!utils::debug_gemm_ft() && math::fft::fft_kR_t::is_full_mp_mesh(MF->Qpts(), MF->lattv(), MF->kp_grid())) {
    math::fft::fft_kR_t fft(MF->Qpts(), MF->lattv(), MF->kp_grid());
    for (long it_local = 0; it_local < nt_loc; ++it_local) {
      auto W_2D = nda::reshape(dW_tqPQ.local()(it_local, nda::ellipsis{}), std::array<long, 2>{nkpts, NP_loc * NQ_loc});
      fft.k_to_R(W_2D, W_2D);  // in place: k_to_R reads a whole column block before it writes it
    }
    mpi->comm.barrier();
    app_log(2, "lr_precompute_W_tRPQ: done (FFT)");
    return dW_tqPQ;
  }

  // Compute f_qR Fourier coefficients
  using sArray_2D_t = math::shm::shared_array<nda::array_view<ComplexType, 2>>;
  sArray_2D_t sf_qR(*mpi, {nkpts, nkpts});
  utils::k_to_R_coefficients(mpi->comm, nda::range(nkpts),
                             MF->Qpts(), MF->lattv(), MF->kp_grid(), sf_qR);
  auto f_qR = sf_qR.local();

  // Work buffers
  nda::array<ComplexType, 3> W_buf_qPQ(nkpts, NP_loc, NQ_loc);
  nda::matrix<ComplexType> W_buf_RPQ(nkpts, NP_loc * NQ_loc);

  // Transform each local tau slice in-place
  for (long it_local = 0; it_local < nt_loc; ++it_local) {
    // Copy W(it_local, q, :, :) to contiguous buffer
    for (long iq = 0; iq < nkpts; ++iq)
      W_buf_qPQ(iq, nda::ellipsis{}) = dW_tqPQ.local()(it_local, iq, nda::ellipsis{});

    // gemm: W_RPQ = f_qR @ W_qPQ
    auto W_2D_view = nda::reshape(W_buf_qPQ, std::array<long, 2>{nkpts, NP_loc * NQ_loc});
    math::detail::gemm_guarded(f_qR, W_2D_view, W_buf_RPQ);

    // Copy back to dW from gemm output (now stores W(t,R,P,Q))
    auto W_RPQ_3D = nda::reshape(W_buf_RPQ, std::array<long, 3>{nkpts, NP_loc, NQ_loc});
    for (long iR = 0; iR < nkpts; ++iR)
      dW_tqPQ.local()(it_local, iR, nda::ellipsis{}) = W_RPQ_3D(iR, nda::ellipsis{});
  }

  mpi->comm.barrier();
  app_log(2, "lr_precompute_W_tRPQ: done");
  return dW_tqPQ;
}

/**
 * @brief The ν = 0 bosonic component of W_c, on a caller-chosen (q, P, Q)
 *        processor grid.
 *
 * Index 0 of the PH-symmetric ω-half axis IS ν = 0: tau_to_w_PHsym maps the
 * half-grid index n to iw = nw_b/2 + n, and n = 0 is the self-conjugate node
 * (IAFT.icc:64-69). So no imaginary-axis transform is needed here — never sum
 * over τ instead, the IAFT grids are non-uniform.
 *
 * Only the change of distribution costs anything, and it is not
 * math::nda::redistribute: that requires both arrays to carry the same global
 * shape, which a single-ω target has not. So it goes one q at a time through a
 * replicated (NP, NQ) buffer — setup-time, and one aux-basis matrix.
 *
 * @param dW_wqPQ - [INPUT] W_c on the PH-symmetric ω half-axis, (nw, nq, NP, NQ)
 * @return W_c(iν=0) as (nq, NP, NQ) on utils::lr_aux_kernel_pgrid, the tiling
 *         lr_hf's exchange path fetches its Coulomb kernel on
 */
template<nda::MemoryArray Array_4D_t, typename communicator_t>
auto lr_precompute_Wc_static(memory::darray_t<Array_4D_t, communicator_t> const& dW_wqPQ) {
  using local_Array_3D_t = nda::array<ComplexType, 3>;
  decltype(nda::range::all) all;

  auto* comm = dW_wqPQ.communicator();
  auto [nw, nq, NP, NQ] = dW_wqPQ.global_shape();
  (void)nw;
  auto pgrid = utils::lr_aux_kernel_pgrid(comm->size());

  app_log(2, "lr_precompute_Wc_static: extracting W_c(iν=0) ({}, {}, {})",
          nq, NP, NQ);

  auto dWc0_qPQ = math::nda::make_distributed_array<local_Array_3D_t>(
      *comm, pgrid, {nq, NP, NQ});

  // The ν = 0 plane sits on the ranks whose ω tile starts at 0. Between them
  // they tile (q, P, Q) exactly once, so summing their blocks into a zeroed
  // buffer reconstructs the plane with nothing double-counted and nothing
  // missing; every other rank contributes zeros.
  auto src_q = dW_wqPQ.local_range(1);
  auto src_P = dW_wqPQ.local_range(2);
  auto src_Q = dW_wqPQ.local_range(3);
  const bool holds_nu0 = (dW_wqPQ.origin()[0] == 0);

  auto out_P = dWc0_qPQ.local_range(1);
  auto out_Q = dWc0_qPQ.local_range(2);
  auto out_loc = dWc0_qPQ.local();

  nda::array<ComplexType, 2> buf_PQ(NP, NQ);
  for (long iq = 0; iq < nq; ++iq) {
    buf_PQ() = ComplexType(0.0);
    if (holds_nu0 and src_q.first() <= iq and iq < src_q.last())
      buf_PQ(src_P, src_Q) = dW_wqPQ.local()(0, iq - src_q.first(), all, all);
    comm->all_reduce_in_place_n(buf_PQ.data(), buf_PQ.size(), std::plus<>{});
    out_loc(iq, all, all) = buf_PQ(out_P, out_Q);
  }
  comm->barrier();

  return dWc0_qPQ;
}

/**
 * @brief W_c(iω) → W_full(iω) = W_c(iω) + Z(q), in place: the ΔW Dyson operand.
 *
 * Called by build_lr_W_operands (gw_mode = full) and lr_gw_W_calc. It must run after every consumer of the
 * correlation-only W_c (the ν = 0 slice and the τ copy), since Z is added in place. The Q ≠ Γ (q+Q) operand is built
 * from the result by lr_scr_coulomb_t::build_W_full_operands.
 *
 * @param dW_c_wqPQ - [IN/OUT] W_c(iω) on entry, W_full(iω) on exit; q-dist distribution (scr_coulomb_fourier_t::ft_buffer_dist)
 * @param thc       - [IN] THC-ERI handler (supplies Z(q))
 */
template<nda::MemoryArray Array_4D_t, typename communicator_t>
void lr_precompute_W_full(memory::darray_t<Array_4D_t, communicator_t>& dW_c_wqPQ, THC_ERI auto& thc) {
  auto w_pgrid = dW_c_wqPQ.grid();
  auto [nw_half, nqpts, NP, NQ] = dW_c_wqPQ.global_shape();

  // 1. Local block of each (w, q) slice. PQ may be split across the wq_intra subgroup, so use the sub-block thc.Z
  const long nw_loc = dW_c_wqPQ.local_shape()[0], nq_loc = dW_c_wqPQ.local_shape()[1];
  const long q_origin = dW_c_wqPQ.origin()[1];
  auto P_rng = dW_c_wqPQ.local_range(2);
  auto Q_rng = dW_c_wqPQ.local_range(3);

  // q_intra_comm groups ranks that share the same q-tile (varying w, P, Q). thc.Z's sub-block API uses it to allreduce
  // the full Z across the wq subgrid before slicing to (P_rng, Q_rng).
  mpi3::communicator q_intra_comm = thc.mpi()->comm.split(q_origin, thc.mpi()->comm.rank());
  utils::check((long)q_intra_comm.size() == w_pgrid[0] * w_pgrid[2] * w_pgrid[3],
               "lr_precompute_W_full: q_intra_comm size {} != pgrid[0]*pgrid[2]*pgrid[3] = {}",
               (long)q_intra_comm.size(), w_pgrid[0] * w_pgrid[2] * w_pgrid[3]);

  // q-pool id matches the convention in scr_coulomb_t::dyson_W_in_place: when q tiles are uneven, the leftover
  // q-points sit on the trailing tiles.
  long nq_loc_max = nq_loc;
  thc.mpi()->comm.broadcast_n(&nq_loc_max, 1, 0);
  long qpool_id = (nq_loc == nq_loc_max)
                  ? q_origin / std::max(nq_loc, 1L)
                  : (q_origin - nqpts % w_pgrid[1]) / std::max(nq_loc, 1L);

  // 2. W_full(w, q) = W_c(w, q) + Z(q), with Z(q) of all local q from one redistribute when the w axis is
  //    undivided and Z is in core (dZ_on_wqPQ_layout), else from thc.Z per q
  auto dZ_qPQ = dZ_on_wqPQ_layout(dW_c_wqPQ, thc);
  auto W_c_loc = dW_c_wqPQ.local();
  for (long iq_loc = 0; iq_loc < nq_loc; ++iq_loc) {
    long iq = q_origin + iq_loc;
    nda::array<ComplexType, 2> Z_PQ;
    if (dZ_qPQ)
      Z_PQ = dZ_qPQ->local()(iq_loc, nda::ellipsis{});
    else
      Z_PQ = thc.Z(iq, P_rng, Q_rng, qpool_id, w_pgrid[1], q_intra_comm);
    for (long iw = 0; iw < nw_loc; ++iw) {
      W_c_loc(iw, iq_loc, nda::range::all, nda::range::all) += Z_PQ;
    }
  }
  // 3. Prevent dead block in thc.Z() when q-tiles are uneven (some ranks have fewer local q-points). Same idiom as
  //    scr_coulomb_t::dyson_W_in_place.
  if (!dZ_qPQ)
    for (long iq_loc = nq_loc; iq_loc < nq_loc_max; ++iq_loc) {
      auto Z_PQ = thc.Z(0L, P_rng, Q_rng, qpool_id, w_pgrid[1], q_intra_comm);
      (void)Z_PQ;
    }

  app_log(2, "  lr_precompute_W_full:");
  app_log(2, "    - q-dist pgrid: ({}, {}, {}, {})", w_pgrid[0], w_pgrid[1], w_pgrid[2], w_pgrid[3]);
  app_log(2, "    - W_full shape: ({}, {}, {}, {})", nw_half, nqpts, NP, NQ);
}

/**
 * @brief Precompute the unperturbed G in the THC aux basis, in R-space, for
 *        the (τ, β−τ) pair at every local first-half τ point.
 *
 * G is constant during the LR SCF loop, and evaluate_lr_Pi needs it. This caches
 *   G^R_{PQ}(τ_it)        → dG_tsRPQ  (it, s, R, P, Q)
 *   G^R_{PQ}(β − τ_it)    → dG_mtau_tsRPQ (it, s, R, P, Q)
 * for it in the local τ range of the LR τ-dist (lr_W_q_local_dist), which is
 * the distribution shared by Π, dW_tRPQ and ΔW in the gw_full pipeline.
 * The pair covers all G accesses: Π term 1 uses conj(G^R(β−τ)), Π term 2 uses
 * G^R(τ), Σ term 2 uses G^R(τ) (forward pass) and G^R(β−τ) (backward pass).
 * (β−τ_it lives at grid index nt−1−it: the IAFT τ-grid is symmetric about β/2,
 * so the index reflection x→−x is exactly τ→β−τ.)
 *
 * For nkpts == 1 no k→R FT is applied (k-space == R-space), matching the
 * consumers' Γ-only branches.
 *
 * Memory: 2 · nt_loc · ns · nkpts · NP_loc · NQ_loc complex per rank
 * (≈ 2× the local footprint of ΔΠ).
 *
 * @param G_tskij - [INPUT] Unperturbed G(τ), (nt_f, ns, nkpts_ibz, nbnd, nbnd)
 * @param thc     - [INPUT] THC-ERI handler
 * @param ibz_map - [INPUT] set if G_tskij is on the IBZ of the parent of a full-BZ view (make_ibz_G_map); else the
 *                  k map of thc's mean field
 * @return Two local caches distributed like the τ and pivot axes of W.
 */
template<THC_ERI THC_t>
auto lr_precompute_G_R_pair(const nda::array_view<ComplexType, 5>& G_tskij,
                            THC_t& thc, ibz_G_map_t const* ibz_map = nullptr) {
  using local_Array_4D_t = nda::array<ComplexType, 4>;
  using math::nda::make_distributed_array;
  decltype(nda::range::all) all;

  auto mpi = thc.mpi();
  auto MF = thc.MF();
  long nt_f = G_tskij.shape(0);
  long ns = G_tskij.shape(1);
  long nkpts = MF->nkpts();
  long Np = thc.Np();
  long nt_half = (nt_f % 2 == 0) ? nt_f / 2 : nt_f / 2 + 1;

  auto [tau_pgrid, tau_bsize] = utils::lr_W_q_local_dist(mpi->comm.size(), nt_half, Np, mpi->ranks_per_node);
  auto [tpools, q_dummy, np_P, np_Q] = tau_pgrid;

  app_log(2, "lr_precompute_G_R_pair: caching G^R(τ) / G^R(β−τ) in aux basis");
  app_log(2, "  global: ({}, {}, {}, {}, {}) x2, pgrid: ({}, 1, 1, {}, {})",
          nt_half, ns, nkpts, Np, Np, tpools, np_P, np_Q);

  // The τ block size is one and the two pivot axes vary fastest.
  auto [t_origin,t_end] = itertools::chunk_range(0L, nt_half, tpools, long(mpi->comm.rank()) / (np_P*np_Q));
  long nt_loc = t_end - t_origin;

  // Work buffer in the same PQ tiling, built on the t-intra subgroup
  mpi3::communicator t_intra_comm = mpi->comm.split(t_origin, mpi->comm.rank());
  utils::check(t_intra_comm.size() == np_P * np_Q,
               "lr_precompute_G_R_pair: t_intra_comm.size() = {} != np_P*np_Q",
               t_intra_comm.size());
  auto dG_skPQ = make_distributed_array<local_Array_4D_t>(
      t_intra_comm, {1, 1, np_P, np_Q}, {ns, nkpts, Np, Np},
      {1, 1, tau_bsize[2], tau_bsize[3]});

  // On a k mesh shifted by half a step the FFT of the kernels returns e^{+i k0·R} G(R) (fft_kR_t), and the G^R pair is
  // multiplied by such transforms of ΔG and W: it has to come from the FFT too. Else the gemm with the coefficients.
  std::optional<math::fft::fft_kR_t> fft; // set only on a shifted mesh with FFT kernels
  if (nkpts != 1 and not utils::debug_gemm_ft() and
      math::fft::fft_kR_t::is_full_mp_mesh(MF->kpts(), MF->lattv(), MF->kp_grid())) {
    fft.emplace(MF->kpts(), MF->lattv(), MF->kp_grid());
    if (not fft->shifted()) fft.reset();
  }
  // f_Rk (same transform as Π's term factors and Σ term 2)
  std::optional<math::shm::shared_array<nda::array_view<ComplexType, 2>>> sf_Rk; // gemm only
  if (nkpts != 1 and not fft) {
    sf_Rk.emplace(*mpi, std::array<long, 2>{nkpts, nkpts});
    utils::k_to_R_coefficients(mpi->comm, nda::range(nkpts), MF->kpts(), MF->lattv(), MF->kp_grid(), *sf_Rk);
  }

  auto [ns_loc,nk_loc,NP_loc,NQ_loc] = dG_skPQ.local_shape();
  auto origin = dG_skPQ.origin();
  long nc = NP_loc*NQ_loc;
  auto make_cache = [&] {
    return lr_G_R_cache{nda::array<ComplexType,4>(nt_loc,ns,nkpts,nc),
                        t_origin,origin[2],origin[3],NP_loc,NQ_loc,std::nullopt};
  };
  auto dG_tsRPQ = make_cache(), dG_mtau_tsRPQ = make_cache();
  nda::matrix<ComplexType> ft_out(nkpts,nc);

  // primary_to_aux reads G(k) = G(k_ibz) with the given k map, transposed at the time-reversal images
  auto to_aux = [&](long idx, auto const& kp_to_ibz, auto const& kp_trev) {
    solvers::thc_solver_comm::primary_to_aux(0, 0, G_tskij(idx, nda::ellipsis{}), dG_skPQ, thc, kp_to_ibz, kp_trev);
  };

  for (long it = 0; it < nt_loc; ++it) {
    long it_g = t_origin + it;
    for (int pass = 0; pass < 2; ++pass) {
      long idx = (pass == 0) ? it_g : nt_f - 1 - it_g;
      auto& target = (pass == 0) ? dG_tsRPQ : dG_mtau_tsRPQ;

      if (ibz_map) to_aux(idx, ibz_map->kp_to_ibz, ibz_map->kp_trev);
      else         to_aux(idx, MF->kp_to_ibz(), MF->kp_trev());

      auto G_skPQ_loc = dG_skPQ.local();
      for (long is = 0; is < ns; ++is) {
        auto G_2D = nda::reshape(G_skPQ_loc(is, nda::ellipsis{}),
                                 std::array<long, 2>{nkpts, NP_loc * NQ_loc});
        if (fft) {
          // Using FFT (shifted mesh)
          fft->k_to_R(G_2D, ft_out);
        } else if (nkpts != 1) {
          // Using slow FT via gemm
          math::detail::gemm_guarded(sf_Rk->local(), G_2D, ft_out);
        } else {
          // Single k point
          ft_out() = G_2D;
        }
        target.values(it,is,all,all) = ft_out;
      }
    }
  }
  mpi->comm.barrier();
  app_log(2, "lr_precompute_G_R_pair: done");

  return std::make_pair(std::move(dG_tsRPQ), std::move(dG_mtau_tsRPQ));
}

} // namespace methods

#endif // COQUI_LR_PRECOMPUTE_HPP
