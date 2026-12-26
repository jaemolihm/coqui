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


#include <functional>
#include <limits>

#include "methods/SCF/lr_driver.hpp"
#include "methods/ERI/response_stars.hpp"
#include "methods/embedding/local_projection.hpp"
#include "methods/SCF/lr_precompute.hpp"
#include "methods/SCF/scf_common.hpp"
#include "methods/ERI/thc_reader_t.hpp"
#include "methods/scr_coulomb/scr_coulomb_fourier_t.h"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/fft/fft_kR.hpp"
#include "utilities/check.hpp"
#include "utilities/lr_utils.hpp"
#include "utilities/proc_meminfo.hpp"
#include "methods/GW/g0_div_utils.hpp"
#include "nda/nda.hpp"

namespace methods {

// G^R(τ) and G^R(β-τ) of the ground state on the G0 orbits of the pair columns of this rank's tile, k -> R with the 1/nk
// convention of f_Rk. G(τ) is invariant under the full group G0 at Q = 0: it is given on the k representatives of
// `parent_stars` (Q = 0, χ ≡ 1, η = 1, the IBZ of the parent mean field), lifted with the maps of those stars whatever the
// wavevector of the driver, and is real in R space. The pair columns of H are read through `reader`, that of W(t,R).
static lr_G_R_pair_t build_field_G_pair(
    nda::array_view<ComplexType,5> const& G, thc_reader_t& thc, response_stars::W_tile const& tile,
    response_stars const& parent_stars, std::shared_ptr<pair_orbit_reader const> const& reader) {
  auto mpi = thc.mpi();
  auto mf = thc.MF();
  const auto [nt,nk,np,nq] = tile.shape;
  const auto [t0,r0,p0,q0] = tile.origin;
  const long nr = parent_stars.k.representatives.size();
  const bool full_mesh = math::fft::fft_kR_t::is_full_mp_mesh(mf->kpts(), mf->lattv(), mf->kp_grid());
  utils::check(G.extent(1) == 1 && full_mesh && G.extent(2) == nr && !parent_stars.sewing_left,
               "build_field_G_pair: the field G lift requires nspin = 1 (got {}), a full Monkhorst-Pack mesh (got {}), "
               "Q = 0 parent stars and G on their {} k representatives (G has {})",
               G.extent(1), full_mesh, nr, G.extent(2));

  // Every host in this time pool owns a replica of the band input.
  auto pool = mpi->comm.split(t0, mpi->comm.rank());
  auto ctx = utils::make_mpi_context(pool);
  auto& team = ctx.node_comm;
  const long width = team.size();

  math::fft::fft_kR_t fft(mf->kpts(), mf->lattv(), mf->kp_grid());
  response_pairs pairs(parent_stars, *mf, false, p0, np, q0, nq);
  utils::check(r0 == 0 && nk == mf->nkpts() && pairs.map.reps == reader->orbits,
               "equilibrium G lift: inconsistent pivot tile or k mesh");
  const long no = pairs.cols.size();
  auto make = [&] {
    return lr_G_R_cache{{},t0,p0,q0,np,nq,std::nullopt, lr_star_R{nda::array<double,3>(nt,nk,no),reader}};
  };
  auto first = make(), second = make();
  math::shm::shared_array<nda::array_view<ComplexType,3>> slab(
      std::addressof(team), std::array<long,3>{width,thc.Np(),thc.Np()}, false, true);
  app_log(2, "response stars: equilibrium G compact lift {} / {} k, FFT both legs", nr, nk);
  std::array<double,2> defect{};
  for (long it = 0; it < nt; ++it) {
    // 1. M(k) on the orbit columns -> M(R), 2. keep Re M(R)
    auto lift = [&](long idx, lr_G_R_cache& cache) {
      auto out = pairs.first();
      lift_response_pairs(slab, parent_stars, pairs, fft, thc, G(idx,nda::ellipsis{}), out, p0,q0,
                          parent_stars.invariant_character());
      if (no) {
        fft.k_to_R_mesh_ordered(out, no % 256 == 0);
        out *= (1.0 / double(nk));
      }
      take_real_R(out, cache.orbits->values.data() + it * nk * no, defect);
    };
    const long idx = t0 + it, mirror = G.extent(0) - 1 - idx;
    lift(idx, first);
    if (idx == mirror)
      second.orbits->values(it,nda::ellipsis{}) = first.orbits->values(it,nda::ellipsis{});
    else lift(mirror, second);
  }
  check_real_R(mpi->comm, defect, "G(τ), G(β-τ)");
  return {std::move(first),std::move(second)};
}

// Field GW runs read W_full from the frequency layout of the block cache when star_W_builder wrote it there
// (ops.dW_full_wqPQ is then empty); otherwise from ops.dW_full_wqPQ.
static auto const& active_W(lr_W_operands const& ops, lr_params const& p) {
  if (!ops.dW_full_wqPQ && p.stars && p.w_irrep_blocks)
    return p.w_irrep_blocks->frequency_W;
  return ops.dW_full_wqPQ;
}

lr_driver::lr_driver(simple_dyson& dyson, nda::array<double, 1> const& q_vec)
    : _dyson(dyson),
      _mpi(dyson.mpi()),
      _MF(dyson.MF()),
      _lr_dyson(dyson, q_vec),
      _lr_hf(nullptr),
      _nts(dyson.FT()->nt_f()),
      _ns(_MF->nspin()),
      _nkpts(_MF->nkpts()),
      _nkpts_ibz(_MF->nkpts_ibz()),
      _nbnd(_MF->nbnd()),
      _Timer() {

  app_log(1, "\n"
             "╔═╗╔═╗╔═╗ ╦ ╦╦  ┬  ┬─┐  ┌─┐┌─┐┌─┐\n"
             "║  ║ ║║═╬╗║ ║║  │  ├┬┘──└─┐│  ├┤ \n"
             "╚═╝╚═╝╚═╝╚╚═╝╩  ┴─┘┴└─  └─┘└─┘└  \n");
  app_log(1, "  Linear Response SCF Driver");
  app_log(1, "  q-vector: ({:.6f}, {:.6f}, {:.6f})",
          q_vec(0), q_vec(1), q_vec(2));
  app_log(1, "  q is Gamma point: {}\n", _lr_dyson.is_q_gamma() ? "yes" : "no");

  for (auto& v : {"LR_SCF", "LR_DRIVER_SETUP",
                  "LR_DRIVER_PRESETUP", "LR_DRIVER_SETUP_G_TAU", "LR_DRIVER_SETUP_W", "LR_DRIVER_SETUP_G_R",
                  "LR_DRIVER_SETUP_DELTAMU", "LR_DRIVER_SETUP_ALLOC", "LR_DRIVER_SETUP_IBC", "LR_RESET",
                  "LR_DYSON", "LR_HF", "LR_GW_SIGMA",
                   "LR_GW_SIGMA_LITTLE_GROUP", "LR_GW_PI", "LR_GW_PI_WAIT", "LR_GW_W", "LR_QPGW_STATIC",
                   "LR_ITER_ALG", "LR_PRECOND", "LR_PRECOND_START", "LR_SAVE", "LR_CONVERGENCE",
                   "LR_FINAL_KERNEL"}) {
    _Timer.add(v);
  }
  _mpi->comm.barrier();
}


std::string lr_kernel_spec::to_string() const {
  std::string s;
  auto add = [&](const char* c) { if (!s.empty()) s += ", "; s += c; };
  if (hartree)    add("H");
  if (exchange)   add("X");
  if (sigma_dG_W) add("dGW");
  if (sigma_G_dW) add("GdW");
  return s.empty() ? std::string("-") : s;
}


lr_kernel_spec kernel_spec_from_method(std::string const& name) {
  if (name == "none")    return lr_kernel_spec{};
  if (name == "Hartree") return lr_kernel_spec{true, false, false, false};
  if (name == "HF")      return lr_kernel_spec{true, true,  false, false};
  if (name == "GW0")     return lr_kernel_spec{true, true,  true,  false};
  if (name == "GW")      return lr_kernel_spec{true, true,  true,  true};
  utils::check(false,
               "kernel_spec_from_method: unknown LR method '{}'. Must be one of "
               "'none', 'Hartree', 'HF', 'GW0', 'GW'.", name);
  return lr_kernel_spec{};
}


// Distribution flow through the LR-GW pipeline
// Two distribution patterns:
//   τ-dist (q-local):  pgrid = {tpools, 1, np_P, np_Q}  — q undivided
//   q-dist (τ-local):  pgrid = {1, nqpools, np_P, np_Q}  — tau/omega undivided
//
// Everything on the ω axis lives on q-dist as well
// (scr_coulomb_fourier_t::ft_buffer_dist returns it), which is what lets both
// Fourier transforms write straight into their output with no staging buffer.
//
//   W operands, built by the caller (build_lr_W_operands) from W_c(w,q,P,Q), q-dist (scr_coulomb_fourier_t::ft_buffer_dist):
//     w_to_tau:          q-dist → (t,q,P,Q) straight onto the τ-dist tiling
//     lr_precompute_W_full: + Z(q) in place on the ω copy → W_full(iω)
//     lr_precompute_W_tRPQ: q→R in place on the τ copy → (t,R,P,Q), τ-dist
//
//   evaluate_lr_Pi:      → (t,q,P,Q), τ-dist
//   solve_lr_dyson_W (in-place):
//     tau_to_w:          τ-dist → q-dist
//     lr_dyson_W_in_place: q-dist; SLATE GEMMs per (iw, iq) on the (P, Q)
//                          subgrid; tail-q matrices lent to under-loaded q pools.
//                          For Q≠Γ, gathers W_full(kpq_map(iq)) via Alltoallv on q_pool_comm.
//     w_to_tau:          q-dist → τ-dist
//     output:            τ-dist (overwrites input)
//   evaluate_sigma_*:    τ-dist in (t,q) order, i.e. ΔW is consumed as produced

void lr_driver::lr_setup(
    const sArray_t<Array_view_5D_t>& sG_wskij,
    thc_reader_t& thc,
    const lr_W_operands* W_ops,
    const lr_params& p,
    std::vector<lr_phase> const& run_phases) {

  const lr_kernel_spec& K = p.kernel;
  const bool qp = (p.qp_static != nullptr);

  // G is read with the k map of p.ibz_G_map, or on the full BZ without one
  const long nk_G = p.ibz_G_map ? p.ibz_G_map->nk_ibz : _nkpts;
  utils::check(sG_wskij.shape()[2] == nk_G, "lr_driver::lr_setup: G has {} k points, expected {}.", sG_wskij.shape()[2], nk_G);

  // The count of mode records carrying ΔH(iω) is nonzero iff the run has a dynamic source
  utils::check(p.nmodes_dynamic_source >= 0 && (p.nmodes_dynamic_source > 0) == p.has_dynamic_source(),
               "lr_driver::lr_setup: nmodes_dynamic_source = {} must be > 0 iff the run has a dynamic source ΔH(iω).",
               p.nmodes_dynamic_source);

  // The double counting of a GW+EDMFT ground state needs the plain unsplit ΔΣ (run_lr_calc has already rejected
  // a kernel without Σ).
  if (p.embedding && p.embedding->dc) {
    utils::check(!qp && !p.hessian() && !p.split_sigma_terms,
                 "lr_driver::lr_setup: the double counting of a GW+EDMFT ground state is incompatible with "
                 "qp_static mode, the hessian and split_sigma_terms.");
  }

  // GCR's basis stays valid only while the map is one fixed affine operator. qp
  // mode statifies ΔΣ through a Padé continuation, which is not additive in ΔΣ,
  // so neither w = A z nor the recycled pairs would hold.
  utils::check(p.iter_params.alg != "GCR" || !qp,
               "lr_driver::lr_setup: iter_alg 'GCR' is incompatible with qp_static "
               "mode: the Padé statification of ΔΣ is not additive, so the map "
               "is not affine.");

  // apply_kernel evaluates any Σ on the operator's _lr_gw.
  utils::check(!p.precond_kernel.has_sigma(),
               "lr_driver::lr_setup: the GCR preconditioner kernel ({}) must be "
               "Σ-free.", p.precond_kernel.to_string());

  // A preconditioned solve gathers the ΔΣ part of its residual in ΔG(τ), which only a Σ kernel rewrites in every Dyson pass
  utils::check(p.precond_kernel.empty() || (K.has_sigma() && !qp),
               "lr_driver::lr_setup: a preconditioner needs a kernel with a self-energy and no qp_static mode.");

  // Unperturbed G(τ) of the kernels: the weighted fit of the exact G(iω), the same map as solve_dyson's ω -> τ step.
  // Only needed by the ΔW rung (G^R pair, term-2 div corr) and DeltaX IBC; skipped in Phase X (GW0/HF/etc.).
  if (K.sigma_G_dW || p.has_deltax()) {
    _Timer.start("LR_DRIVER_SETUP_G_TAU");
    _sG_tskij.emplace(lr_precompute_G_tau(*_mpi, sG_wskij, *_dyson.FT()));
    _Timer.stop("LR_DRIVER_SETUP_G_TAU");
    utils::memlog("lr_driver::lr_setup: after G(tau) fit");
  }
  _Timer.start("LR_DRIVER_PRESETUP");

  // Every output downstream, ΔG(τ) included, is produced by the Dyson pass after
  // the loop, so zero iterations return the start of the iteration: with a
  // preconditioner that is its solution of ΔH0 (the preconditioned response),
  // without one ΔF = ΔΣ = 0 (the non-interacting response χ ΔH0).
  utils::check(p.max_iter >= 0,
               "lr_driver::lr_setup: max_iter must be >= 0, got {}.", p.max_iter);
  if (p.split_sigma_terms) {
    utils::check(p.max_iter == 1,
                 "lr_driver::lr_setup: split ΔΣ terms are only meaningful for a "
                 "one-shot solve (max_iter=1), got max_iter={}.", p.max_iter);
    // The one step would scale the total ΔΣ by the mixing but not the stored
    // G·ΔW term.
    utils::check(p.iter_params.mixing >= 1.0,
                 "lr_driver::lr_setup: split ΔΣ terms need mixing >= 1 (undamped), got {}.",
                 p.iter_params.mixing);
    utils::check(!p.has_deltax(),
                 "lr_driver::lr_setup: split ΔΣ terms do not support the DeltaX IBC "
                 "correction (term 2 has no IBC path).");
  }
  if (p.exchange_static_W) {
    // The IBC ΔX correction is built against the bare V_HF in the aux basis
    // (build_lr_ibc's exchange branch); pairing it with a screened exchange
    // kernel would mix two different interactions in one ΔF.
    utils::check(!p.has_deltax(),
                 "lr_driver::lr_setup: exchange_static_W is incompatible with the "
                 "DeltaX (IBC) correction, which is built from the bare-exchange "
                 "V_HF.");
    utils::check(p.DeltaV_qPQ == nullptr,
                 "lr_driver::lr_setup: exchange_static_W is incompatible with the "
                 "DeltaV_qPQ perturbation, whose exchange term contracts the bare "
                 "δV against the unperturbed Dm.");
  }
  utils::check(!_setup_done,
               "lr_driver::lr_setup: called twice on the same driver. One driver "
               "serves one q-vector and one unperturbed state; construct a new "
               "one to change either.");

  app_log(1, "Starting Linear Response SCF loop:");
  app_log(1, "  max_iter = {}", p.max_iter);
  app_log(1, "  tol = {:.2e}", p.tol);
  app_log(1, "  fix_density = {}", p.fix_density ? "true" : "false");
  app_log(1, "  kernel = {}", K.to_string());
  app_log(1, "  include_xc = {}", p.include_xc ? "true" : "false");
  app_log(1, "  exclude_hartree_head = {}", p.exclude_hartree_head ? "true" : "false");
  if (p.exchange_static_W)
    app_log(1, "  exchange kernel = V + W_c(iν=0)  [static screened exchange]");
  if (!p.precond_kernel.empty())
    app_log(1, "  preconditioner kernel = {}{}  (<= {} sweeps to {:.0e} relative)",
            p.precond_kernel.to_string(),
            p.precond_hsex ? " with X = V + W_c(iν=0)" : "",
            p.precond_max_iter, p.precond_tol);
  if (p.tol == 0.0)
    app_log(1, "  tol = 0: no convergence test (runs max_iter iterations)");
  app_log(1, "  qp_static_sigma = {}", qp ? "true" : "false");
  app_log(1, "  iter_alg = {}", p.iter_params.alg);
  app_log(1, "  mixing = {:.2f}", p.iter_params.mixing);
  if (p.iter_params.alg == "DIIS") {
    app_log(1, "  max_subsp_size = {}", p.iter_params.max_subsp_size);
    app_log(1, "  diis_warmup = {}", p.iter_params.diis_warmup);
  }
  // The accelerator (DIIS or GCR), built once: lr_solve_one reset()s it rather
  // than rebuilding it, so the (job-wide, striped) history is allocated exactly
  // once no matter how many perturbations follow. Built here, ahead of the memory
  // report below, which reads its shape off the object. Damping and undamped
  // Picard keep no history: lr_solve_one mixes them elementwise. Neither
  // accelerator is built for an empty kernel, whose solve runs no iteration.
  if (!K.empty()) {
    if (p.iter_params.alg == "GCR") {
      _gcr = std::make_unique<lr_gcr>(gcr_capacity(p));
    } else if (p.iter_params.alg == "DIIS") {
      _diis.emplace(iter_scf::diis_mixer::config{
          p.iter_params.mixing, p.iter_params.max_subsp_size, p.iter_params.diis_warmup,
          /*min_subsp=*/diis_min_subsp, /*log_level=*/3});
    }
  }
  // The preconditioner's inner GCR iterates ΔF alone, so its pairs are tiny.
  if (!p.precond_kernel.empty()) _pc_gcr = std::make_unique<lr_gcr>(50);

  // Both field kernels read the same unitary orbit minima of each τ tile: the pair columns of H, read from the G0 orbits
  // through the reader of W(t,R). The order is verified against the actual Π and Σ workspaces at use.
  std::shared_ptr<pair_orbit_reader const> G_reader;
  long packed_G_elements = -1, packed_dG_elements = 0;
  if (K.sigma_G_dW && p.stars) {
    utils::check(W_ops && W_ops->dW_tR_orbits, "field G cache requires the W(t,R) of the response stars");
    utils::check(p.parent_stars, "lr_driver::lr_setup: response stars need lr_params::parent_stars");
    auto const& stars = *p.stars;
    utils::check(stars.packed_W.has_value(), "field G cache requires the packed W tile of the response stars");
    G_reader = W_ops->dW_tR_orbits->reader;
    const long nt = stars.packed_W->shape[0], nr = stars.packed_W->shape[1];
    long local = nt * _ns * nr * long(G_reader->orbits.size());
    packed_G_elements = _mpi->comm.all_reduce_value(local, std::plus<>{});
    packed_dG_elements = _mpi->comm.all_reduce_value(nt * _ns * nr * long(G_reader->cols.size()), std::plus<>{});
    long node = _mpi->node_comm.all_reduce_value(local, std::plus<>{});
    long largest = _mpi->comm.all_reduce_value(node, mpi3::max<>{});
    constexpr double pair_GiB = 2.0 * sizeof(double) / (1L << 30);
    app_log(2, "response stars: compact G^R pair (real, G0 orbits) {:.3f} GiB global, {:.3f} GiB largest node",
            pair_GiB * packed_G_elements, pair_GiB * largest);
  }

  // Estimate the persistent large-array memory footprint for this path, then
  // summarize the MPI distribution patterns the large arrays use.
  const lr_hist_t inner_hist = history_sizes(p);
  _n_resp = p.stars ? long(p.stars->k.representatives.size()) : _nkpts_ibz;
  {
    // the history is striped over the global comm: n_vec vectors of n_F ΔF (s,k,b,b) and n_Sigma ΔΣ (t,s,k,b,b) over the response k
    const double nF = double(_ns) * _n_resp * _nbnd * _nbnd;
    _accel_hist_bytes_per_rank = double(inner_hist.n_vec) * (inner_hist.n_F * nF + inner_hist.n_Sigma * double(_nts) * nF) *
                                 sizeof(ComplexType) / double(_mpi->comm.size());
  }
  lr_slot_sizes slots{.stars = p.stars != nullptr, .n_k = _n_resp,
                      .n_q = p.stars ? long(p.stars->q.representatives.size()) : _nkpts, .w_blocks = p.w_irrep_blocks != nullptr};
  lr_memory_sizes mem = memory_sizes(p, slots, thc.Np());
  _a2p_bytes_per_rank = mem.a2p_bytes_per_rank;
  // what this run holds or has laid out
  mem.packed_G_elements = packed_G_elements;
  mem.packed_dG_elements = packed_dG_elements;
  if (W_ops && W_ops->dW_tR_orbits) {
    mem.W_tR_elements = _mpi->comm.all_reduce_value(long(W_ops->dW_tR_orbits->values.size()), std::plus<>{});
  } else if (W_ops && W_ops->dW_tRPQ) {
    auto shape = W_ops->dW_tRPQ->global_shape();
    mem.W_tR_elements = shape[0] * shape[1] * shape[2] * shape[3];
  }
  // the caller's W_full is resident also in a phase whose kernel does not read it; with response stars at Q != 0 W_full(q+Q) too
  if (W_ops && W_ops->dW_full_wqPQ) mem.W_full_slots = W_ops->dW_full_wqPQ->global_shape()[1];
  mem.W_full_two_legs = W_ops && W_ops->dW_full_qpQ_wqPQ;
  // with the parent blocks the operands of the response stars hold no W matrix (lr_w_irrep_cache::parent)
  if (p.w_irrep_blocks && p.w_irrep_blocks->parent) mem.W_parent_elements = p.w_irrep_blocks->parent->size();
  if (mem.W_parent_elements > 0 || (W_ops && W_ops->dW_full_wqPQ && W_ops->dW_full_wqPQ->local_shape()[2] == 0)) {
    mem.W_full_slots = 0;
    mem.W_full_two_legs = false;
  }
  // true if the irrep blocks keep a second copy of W_full(q), with one rank per matrix (with tr_pairing the copies of the
  // representatives have the size listed for them; response stars have no copy)
  mem.W_q_copy = K.sigma_G_dW && p.w_irrep_blocks && !p.stars && !p.tr_pairing && active_W(*W_ops,p) &&
      solvers::lr_scr_coulomb_t::w_blocks_need_own_layout(_mpi->comm.size(), active_W(*W_ops,p)->global_shape()[0],
                                                          active_W(*W_ops,p)->global_shape()[1]);
  // Elements of an array on the busiest node, relative to an even split over the nodes; `local` = elements on this rank
  auto busiest_node_share = [&](long local) {
    const long node = _mpi->node_comm.all_reduce_value(local, std::plus<>{});
    const long largest = _mpi->comm.all_reduce_value(node, mpi3::max<>{});
    const long total = _mpi->comm.all_reduce_value(local, std::plus<>{});
    return double(largest) * _mpi->internode_comm.size() / double(total);
  };
  if (W_ops && active_W(*W_ops,p)) {
    // a layout without elements (legs from the parent blocks): the share of the (iω, q) matrices
    auto const& W = *active_W(*W_ops,p);
    mem.q_node_factor = busiest_node_share(W.local_shape()[2] ? long(W.local().size()) : W.local_shape()[0] * W.local_shape()[1]);
  }
  if (W_ops && W_ops->dW_tR_orbits) {
    auto const& W = *W_ops->dW_tR_orbits;
    mem.orbit_node_factor = busiest_node_share(W.values.size());
    mem.t_node_factor = busiest_node_share(W.values.extent(0) * W.values.extent(1) * long(W.reader->cols.size()));
  } else if (W_ops && W_ops->dW_tRPQ) mem.t_node_factor = busiest_node_share(W_ops->dW_tRPQ->local().size());
  mem.planes_nq = mem.planes_nq_node = mem.planes_nt_node = 0;
  if (p.w_irrep_blocks && p.w_irrep_blocks->planes_expected()) {   // true: the W solve runs on the node planes
    auto const& node_q = p.w_irrep_blocks->node_q;
    for (auto const& list : node_q) {
      mem.planes_nq += long(list.size());
      mem.planes_nq_node = std::max(mem.planes_nq_node, long(list.size()));
    }
    const long nth = (_nts + 1) / 2, nodes = long(node_q.size());
    mem.planes_nt_node = nodes > 1 ? (nth + nodes - 1) / nodes : 0;
  }
  print_memory_estimate(p, mem, run_phases);
  _Timer.stop("LR_DRIVER_PRESETUP");

  _Timer.start("LR_DRIVER_SETUP");

  // Solvers. Each latches the perturbation q at construction and caches a
  // workspace, so they are built once here and reused by every lr_solve_one.
  if (K.has_F()) {
    _lr_hf = std::make_unique<solvers::lr_hf>(_mpi, _MF, _lr_dyson.q_vec(), p.hf_div_treatment);
    _lr_hf->set_shared_U_cache(p.hf_U_cache);
    _lr_hf->set_shared_field_cache(&_hf_field);
  }
  // The preconditioner gets its own lr_hf: lr_hf caches U(R) keyed on the
  // exchange kernel it was first built with, and an HSEX preconditioner contracts
  // V + W_c(0) where the operator contracts V.
  if (p.precond_kernel.has_F()) {
    _lr_hf_pc = std::make_unique<solvers::lr_hf>(_mpi, _MF, _lr_dyson.q_vec(), p.hf_div_treatment);
    _lr_hf_pc->set_shared_U_cache(p.hf_U_cache);
    _lr_hf_pc->set_shared_field_cache(&_hf_field);
  }
  if (K.has_sigma()) {
    _lr_gw = std::make_unique<solvers::lr_gw>(_lr_dyson.q_vec(), p.div_treatment, p.tr_pairing, p.response_div_treatment);
    _lr_gw->set_ibz_G_map(p.ibz_G_map);
  }
  // Split-term mode (one-shot G0W0) needs a second lr_gw, for term 2 on the full BZ and for term 1 with response stars:
  // each solver caches a workspace keyed on its (term1,term2) usage.
  if (p.split_sigma_terms) {
    _lr_gw2 = std::make_unique<solvers::lr_gw>(_lr_dyson.q_vec(), p.div_treatment, p.tr_pairing, p.response_div_treatment);
    _lr_gw2->set_ibz_G_map(p.ibz_G_map);
  }
  if (K.sigma_G_dW) {
    _lr_pi = std::make_unique<solvers::lr_rpa_pi>(_lr_dyson.q_vec(), p.tr_pairing);
    _lr_scr = std::make_unique<solvers::lr_scr_coulomb_t>(_dyson.FT(), _lr_dyson.q_vec());
  }

  if (p.stars && _lr_scr) _lr_scr->set_stars(*p.stars);

  // The W operands this kernel reads, built by the caller
  const bool needs_hsex = p.exchange_static_W || p.precond_hsex;
  if (K.has_sigma() || needs_hsex) {
    utils::check(W_ops != nullptr, "lr_driver::lr_setup: the kernel needs W operands (lr_W_operands), got none.");
  }
  if (K.has_sigma()) {
    utils::check(p.stars ? W_ops->dW_tR_orbits.has_value() : W_ops->dW_tRPQ.has_value(),
                 "lr_driver::lr_setup: the kernel has a Σ but lr_W_operands has no W(t,R).");
  }
  if (needs_hsex) {
    utils::check(W_ops->dWc0_qPQ.has_value(), "lr_driver::lr_setup: HSEX needs lr_W_operands::dWc0_qPQ.");
  }
  _W_ops = W_ops;
  if (K.sigma_G_dW) {  // the kernel has the ΔW rung: it needs W_full
    utils::check(active_W(*W_ops,p).has_value(),
                 "lr_driver::lr_setup: the kernel has the ΔW rung but lr_W_operands has no dW_full_wqPQ.");
    // The Q≠Γ Dyson operand W_full(q+Q) and the borrowed W_full rows. With response stars W(q+Q) is the caller's
    // (star_W_builder::pack), else it is built here as W_full(q) permuted by q → q+Q
    _Timer.start("LR_DRIVER_SETUP_W");
    _lr_scr->build_W_full_operands(*active_W(*_W_ops,p), thc, p.tr_pairing, p.w_irrep_blocks,
                                  _mpi->ranks_per_node,
                                  _W_ops->dW_full_qpQ_wqPQ ? &*_W_ops->dW_full_qpQ_wqPQ : nullptr);
    _Timer.stop("LR_DRIVER_SETUP_W");
  }
  // The q count of the W(iω) arrays the FT stages is read from the W_full operand the Dyson and the transforms use
  print_distribution_summary(thc.Np(), K.has_sigma(), K.sigma_G_dW,
                             K.sigma_G_dW ? active_W(*_W_ops,p)->global_shape()[1] : _nkpts, _n_resp);

  // Precompute the unperturbed G^R(τ)/G^R(β−τ) pair in aux basis (constant
  // across SCF iterations and across perturbations; consumed by evaluate_lr_Pi
  // and Σ term 2).
  if (K.sigma_G_dW) {
    _Timer.start("LR_DRIVER_SETUP_G_R");
    utils::memlog("lr_driver::lr_setup: before G^R pair precompute");
    // Field solve (G_reader set): pair on the pivot columns of the star set; otherwise the dense pair
    _G_pair.emplace(G_reader ? build_field_G_pair(_sG_tskij->local(), thc, *p.stars->packed_W, *p.parent_stars, G_reader)
                           : lr_precompute_G_R_pair(_sG_tskij->local(), thc, p.ibz_G_map));
    utils::memlog("lr_driver::lr_setup: after G^R pair precompute");
    _Timer.stop("LR_DRIVER_SETUP_G_R");
  }

  // lr_dyson linearizes about the caller's exact G(iω) (kept alive and unchanged until the last solve); the Δμ
  // response of fix_density at q = 0 is built from it in the same call
  _Timer.start("LR_DRIVER_SETUP_DELTAMU");
  // the Δμ response -S is invariant: on stars, dG/dμ, dDm/dμ and ΔN take the law of an invariant source, whatever p.character
  _lr_dyson.set_stars(p.stars, p.stars ? p.stars->invariant_character() : star_character{});
  _lr_dyson.set_cached_G_omega(&sG_wskij, p.fix_density && _lr_dyson.is_q_gamma(), p.ibz_G_map);
  _Timer.stop("LR_DRIVER_SETUP_DELTAMU");

  _Timer.start("LR_DRIVER_SETUP_ALLOC");
  // _prev_vec (ΔF and ΔΣ, or ΔV_QPGW in qp mode) and _DeltaDm_prev hold the iterate y that entered the
  // current iteration, as this rank's slices of the flattened arrays. apply_kernel (and lr_qp_approx
  // in qp mode) writes g(y) into the same shared ΔF/ΔΣ, and the mixing then writes the next
  // iterate there in place, so y survives only in this copy. The damping uses it as the target,
  // DIIS as g(y) - y (and as the fallback target), GCR as the probe y, and every iteration's
  // norms ‖Δ - Δ_prev‖ read it. _DeltaDm_prev: dyson_pass overwrites ΔDm.
  // ΔΣ is tracked only when the kernel carries a Σ and we are not in qp mode (qp mode
  // tracks the static ΔV_QPGW in its place).
  const long nF = _ns * _n_resp * _nbnd * _nbnd;
  const long nS_k = _ns * _n_resp * _nbnd * _nbnd;
  const auto pmap = utils::make_part_map(*_mpi);
  _hist_layout = iter_scf::hist_vec_layout(
      pmap, nF, qp ? nF : (K.has_sigma() ? _nts * nS_k : 0));
  if (_pc_gcr) _hist_layout_pc = iter_scf::hist_vec_layout(pmap, nF, 0);  // read only by precond_solve
  if (p.stars) {
    // w_S: sqrt of the star size of each slot; the norms and GCR inner products of the compact arrays count slot j w_S[j]^2 times
    const std::vector<double> w_S = p.stars->k.slot_weight();
    if (_gcr) _gcr->set_star_weights(_hist_layout, w_S, _nbnd * _nbnd);
    if (_pc_gcr) _pc_gcr->set_star_weights(_hist_layout_pc, w_S, _nbnd * _nbnd);
    _slot_weight = w_S;
  }
  _prev_vec.F = nda::array<ComplexType, 1>(_hist_layout.F_len());
  _prev_vec.S = nda::array<ComplexType, 1>(_hist_layout.S_len());
  _DeltaDm_prev = nda::array<ComplexType, 1>(_hist_layout.F_len());

  if (!p.precond_kernel.empty()) {
    // Preconditioner: the gathered ΔF residual, the ΔDm of the residual's ΔΣ part (which is gathered in the
    // caller's ΔG(τ)), and the inner iterate with its ΔDm.
    auto make_F = [&]() { return math::shm::make_shared_array<Array_view_4D_t>(
        *_mpi, {_ns, _n_resp, _nbnd, _nbnd}, /*striped=*/true); };
    _sDeltaF_pc_r.emplace(make_F());
    _sDeltaF_pc_y.emplace(make_F());
    _sDeltaDm_pc.emplace(make_F());
    _sDeltaDm_pc_y.emplace(make_F());
  }
  _Timer.stop("LR_DRIVER_SETUP_ALLOC");

  // DeltaX IBC correction setup
  if (p.has_deltax()) {
    _Timer.start("LR_DRIVER_SETUP_IBC");
    app_log(2, "  DeltaX IBC correction: building lr_ibc_DeltaX...");

    utils::memlog("lr_driver::lr_setup: before build_lr_ibc");
    _opt_ibc.emplace(build_lr_ibc(
        *_mpi, _MF, thc,
        p.sDeltaX_left->local(), p.sDeltaX_right->local(),
        _lr_dyson.kpq_map(),
        p.Dm_ab, &(*_sG_tskij),
        K.has_sigma() && _W_ops->dW_tRPQ ? &(*_W_ops->dW_tRPQ) : nullptr,
        K.hartree, K.exchange, K.has_sigma(),
        p.keep_F_PQ));

    app_log(2, "  DeltaX IBC correction: setup complete.");
    utils::memlog("lr_driver::lr_setup: after build_lr_ibc");
    _Timer.stop("LR_DRIVER_SETUP_IBC");
  }
  _Timer.stop("LR_DRIVER_SETUP");
  utils::memlog("lr_driver::lr_setup: end of LR_DRIVER_SETUP");
  print_setup_timers();

  _setup_done = true;
}


/**
 * Allocate the forward and the backward ΔG^R caches of the GW kernel on response stars if they fit in the memory of every node.
 * Called once per phase by apply_kernel_gw in its first call, before Π allocates its own buffers. Σ reads both legs from
 * the caches instead of lifting ΔG again. The decision counts the caches and every array that is allocated after it while
 * they live (ΔΠ, the W solve, Σ's ΔΣ_PQ buffer and Π's and Σ's pair buffers and slabs, Σ's gather of ΔW and projection to the
 * band basis, the rest of the accelerator history), from the extents of this rank's tile, and logs the itemized sum once.
 * Both legs if they fit, else the forward leg alone, else none: Σ then recomputes what is not cached.
 */
void lr_driver::allocate_dG_R_caches(const lr_params& p, long field_slots, long Np) {
  // 1. Bytes per rank of the caches and of the arrays allocated after them, from this rank's tile (t, R, columns) of the G^R pair
  auto const& g = _G_pair->first;
  constexpr double B = sizeof(ComplexType);
  // the ΔG^R caches are complex, on the pair columns of H
  const long nt_loc = g.orbits->values.shape()[0], nR = g.orbits->values.shape()[1], ncols = g.orbits->reader->cols.size();
  const double bytes_leg = double(nt_loc * _ns * nR * ncols) * B;
  const double bytes_dPi = double(nt_loc) * field_slots * g.np * g.nq * B;   // ΔΠ(t, slots, P, Q)
  auto const& blocks = p.w_irrep_blocks;
  const bool one_host = _mpi->node_comm.size() == _mpi->comm.size();
  // true: the W solve will share the node planes (lr_scr_coulomb_t::_solve_lr_dyson_W_on)
  const bool planes = blocks && blocks->planes_expected();
  // the first W solve: the planes not yet allocated (ω plane, on several nodes also the τ plane), or else the two
  // distributed FT copies of ΔΠ, with the redistribute staging of two more if the W blocks have their own layout
  const bool staged = blocks && solvers::lr_scr_coulomb_t::w_blocks_need_own_layout(
      _mpi->comm.size(), (_dyson.FT()->nw_b() + 1) / 2, long(p.stars->q.representatives.size()));
  const double staging_cap = double(math::nda::redistribute_chunk_cap_bytes());   // of each of the two staging buffers of a redistribute
  const double bytes_W = planes ? (blocks->omega_plane ? 0.0 : (one_host ? 1.0 : 2.0) * bytes_dPi)
                                : 2.0 * bytes_dPi + (staged ? 2.0 * std::min(bytes_dPi, staging_cap) : 0.0);
  // W lending (lr_w_irrep_cache::lend_checked): here the legs are read from the parent blocks and none are sent, and on the node planes the
  // guests work in place; without them a node holds at most max_node_bytes of guest ΔΠ buffers
  const bool lending = blocks && blocks->frequency_W;   // true: the frequency layout, whose blocks are shared
  const double bytes_lend = lending && !planes ? double(blocks->max_node_bytes) / double(_mpi->node_comm.size()) : 0.0;
  const double bytes_Sigma_PQ = double(_ns) * _n_resp * g.np * g.nq * B;   // ΔΣ_PQ(s, representatives, P, Q)
  // first and second of the pair buffers of Π and of Σ, and their mirror messages: per output slot of each (q of Π, k of Σ) the
  // pivot pairs of the tile that are sent or received, at most np·nq
  const double bytes_pairs = (2.0 * 2.0 * nR * ncols + double(g.np * g.nq) * double(p.stars->q.representatives.size() + _n_resp)) * B;
  const double bytes_slabs = 2.0 * double(Np) * Np * B;   // the node slabs of Π and Σ, one (Np,Np) matrix per rank
  const double bytes_hist = _accel_hist_bytes_per_rank;   // the accelerator history, allocated as the iteration proceeds
  // Σ's gather of one τ of ΔW, shared by the ranks of a τ pool on a node (lr_gw: _w_slab, not needed if the tiles are closed under the
  // operations); the node planes have none
  const double bytes_gather = planes ? 0.0 : double(field_slots) * Np * Np * B / std::min(double(Np) * Np / double(g.np * g.nq), double(_mpi->node_comm.size()));
  const double bytes_other = bytes_dPi + bytes_W + bytes_lend + bytes_Sigma_PQ + bytes_pairs + bytes_slabs + bytes_gather + _a2p_bytes_per_rank + bytes_hist +
                             _other_phases_bytes_per_rank;
  // 2. Log the sum per node (rank 0's node) once
  const double ranks = double(_mpi->node_comm.size());
  app_log(2, "response stars: arrays allocated after the dG^R caches, GB on this node: dPi {:.1f}, W solve {:.1f}, Sigma_PQ {:.1f}, "
             "pair buffers {:.1f}, slabs {:.1f}, dW gather {:.1f}, Sigma projection {:.1f}, accelerator history {:.1f}, W lending (at most) {:.1f}, other phase of this star set beyond this one {:.1f}; sum {:.1f}",
          ranks * bytes_dPi / 1e9, ranks * bytes_W / 1e9, ranks * bytes_Sigma_PQ / 1e9, ranks * bytes_pairs / 1e9,
          ranks * bytes_slabs / 1e9, ranks * bytes_gather / 1e9, ranks * _a2p_bytes_per_rank / 1e9, ranks * bytes_hist / 1e9, ranks * bytes_lend / 1e9, ranks * _other_phases_bytes_per_rank / 1e9,
          ranks * bytes_other / 1e9);
  auto new_cache = [&] {
    return lr_G_R_cache{nda::array<ComplexType,4>(nt_loc,_ns,nR,ncols),g.t0,g.p0,g.q0,g.np,g.nq,g.orbits->reader->cols};
  };
  // 3. Both legs if they fit, else the forward leg alone, else none
  const bool both = solvers::scr_coulomb_t::fits_in_node_memory(*_mpi, 2.0 * bytes_leg, bytes_other,
      "response stars: forward and backward dG^R caches", "forward leg alone");
  if (both || solvers::scr_coulomb_t::fits_in_node_memory(*_mpi, bytes_leg, bytes_other, "response stars: forward dG^R cache",
                                                        "Sigma recomputes the forward leg"))
    _forward_dG_R.emplace(new_cache());
  if (both) _backward_dG_R.emplace(new_cache());
}

template<typename Array_t>
void lr_driver::average_little_group(Array_t& a, const lr_params& p, std::optional<std::vector<long>> const& lead) {
  // Response stars: remove the numerical error that breaks the little group of k from a kernel output (response_stars::project_little_group)
  if (!p.stars) return;
  double norm = 0.0;
  const double share = p.stars->project_little_group(*_mpi, a, p.character, lead, &norm);
  // The removed part against the largest ΔF (rank 4) or ΔΣ (rank 5) of this solve: the outputs of the later Krylov vectors
  // are as small as the round-off of the kernel, which would be measured against itself
  double& scale = _little_group_scale[nda::get_rank<std::decay_t<decltype(a.local())>> - 4];
  scale = std::max(scale, norm);
  if (scale > 0.0) _little_group_defect = std::max(_little_group_defect, share * norm / scale);
}

solvers::lr_W_tR lr_driver::W_tR() const {
  if (_W_ops->dW_tR_orbits) return {*_W_ops->dW_tR_orbits};
  return {*_W_ops->dW_tRPQ};
}

void lr_driver::apply_kernel_gw(
    sArray_t<Array_view_5D_t>& sSigma_tskij_out,
    const sArray_t<Array_view_5D_t>& sDeltaG_tskij,
    thc_reader_t& thc,
    const lr_params& p,
    sArray_t<Array_view_5D_t>* sDeltaSigma_term2_tskij) {

  solvers::lr_gw& gw_solver = *_lr_gw;
  const lr_ibc_DeltaX* ibc_ptr = _opt_ibc ? &(*_opt_ibc) : nullptr;
  auto& sS_skij = _dyson.sS_skij();
  const auto* dc = (p.embedding && p.embedding->dc) ? &(*p.embedding->dc) : nullptr;
  nda::array<long, 1> kpq_map;  // the k+Q (= q+Q) map; local_projection takes it 64-bit
  if (p.embedding) kpq_map = nda::array<long, 1>(_lr_dyson.kpq_map());
  // ΔΣ(τ) stays on the τ slabs of each node through the per-τ steps (divergence correction, little-group average) and is gathered after them.
  // The upfold of the embedding needs every τ, and the split terms of the full BZ are summed over all τ.
  // true: the two ΔΣ terms are evaluated apart and summed. With response stars the total is the fused call and term 2 is its
  // difference from term 1, so no solver for term 2 alone is needed
  const bool split_apart = p.split_sigma_terms && !p.stars;
  gw_solver.defer_sigma_gather(!p.embedding && !split_apart);
  // The little-group average of ΔΣ on the τ this node holds, then the gather over the nodes
  auto average_and_complete_sigma = [&](solvers::lr_gw& solver, sArray_t<Array_view_5D_t>& sSigma) {
    std::vector<long> lead;   // the leading axes of ΔΣ are (τ, spin)
    for (long it : solver.sigma_tau_points(_nts))
      for (long s = 0; s < _ns; ++s) lead.push_back(it * _ns + s);
    _Timer.start("LR_GW_SIGMA_LITTLE_GROUP");
    average_little_group(sSigma, p, lead);
    _Timer.stop("LR_GW_SIGMA_LITTLE_GROUP");
    solver.complete_sigma(sSigma);
  };
  if (!p.kernel.sigma_G_dW) {
    // Term 1 only: ΔΣ = -ΔG ⊙ W_c
    _Timer.start("LR_GW_SIGMA");
    // The term-1 divergence correction is applied inside the evaluator.
    auto S_loc = sS_skij.local();
    gw_solver.evaluate_sigma_DeltaG(
        sSigma_tskij_out, sDeltaG_tskij.local(), W_tR(), thc, ibc_ptr,
        &S_loc, p.eps_inv_head);
    // up_Σ(δΣ_imp - δΣ_dc[δG^loc, 0]): W is frozen, so δW^loc = 0
    if (dc) {
      auto dGloc_tsIab = local_projection::sum_C_O_Cdag(
          sDeltaG_tskij.local(), p.embedding->C_skIai, p.embedding->W_rng, nullptr, nullptr, &kpq_map, _mpi->comm);
      auto dSigma_dc_tsIab = lr_dc_sigma(dc->Gloc_tsIab, dGloc_tsIab, dc->Wloc_pb, nullptr, dc->cells);
      // ΔΣ_out += up(δΣ_imp - δΣ_dc)
      nda::array<ComplexType, 5> dSigma_imp_tsIab = p.embedding->Sigma_imp_tsIab - dSigma_dc_tsIab;
      local_projection::upfold_accumulate(sSigma_tskij_out, dSigma_imp_tsIab, p.embedding->C_skIai, p.embedding->W_rng,
                                          &kpq_map, ComplexType(1.0));
    }
    average_and_complete_sigma(gw_solver, sSigma_tskij_out);
    _Timer.stop("LR_GW_SIGMA");
    _mpi->comm.barrier();
    return;
  }

  const long field_slots = p.stars && !p.embedding &&
                           p.kernel.sigma_dG_W &&
                           _lr_scr->n_field_slots() < _nkpts ? _lr_scr->n_field_slots() : 0;
  const bool compact = field_slots > 0;
  // Step 3b: ΔP = -ΔG·G - G·ΔG
  _Timer.start("LR_GW_PI");
  // The forward leg is reused by Σ for the compact field layout of full GW, on any node count: the cache is rank-local, and Π, Σ and the
  // G^R pair all cut (τ, R, P, Q) with utils::lr_W_q_local_dist(comm.size(), ...), so a rank holds the same tile in both kernels
  const bool forward_layout = p.stars && p.kernel.sigma_G_dW && compact && !ibc_ptr && _ns == 1;  // true on every rank or none
  if (forward_layout && !_forward_dG_R_decided) {   // true in the first call of the driver (one phase); the caches are then kept for the phase
    allocate_dG_R_caches(p, field_slots, thc.Np());
    _forward_dG_R_decided = true;
  } else if (!forward_layout && !_forward_dG_R_decided && p.stars && p.kernel.sigma_G_dW) {   // true in the first call; logged once
    app_log(2, "response stars: forward dG^R cache unavailable on this layout, Sigma recomputes the forward leg");
    _forward_dG_R_decided = true;
  }
  auto* forward = (forward_layout && _forward_dG_R) ? &*_forward_dG_R : nullptr;   // cached in this phase and valid for this call's layout
  // Σ's backward leg ΔG^R(β-τ), which Π's second term builds: Π stores it, Σ reads it
  auto* backward = (forward_layout && _backward_dG_R) ? &*_backward_dG_R : nullptr;
  auto dDeltaPi_tqPQ = _lr_pi->evaluate_lr_Pi(
      _sG_tskij->local(), sDeltaG_tskij.local(), thc,
      _G_pair->first, _G_pair->second, ibc_ptr, field_slots, forward, backward);
  // ΔΠ += upfold(δΠ_imp - δΠ_dc[δG^loc]), on ΔΠ's own blocks, before the ΔW solve
  nda::array<ComplexType, 5> dGloc_tsIab;
  if (dc) {
    dGloc_tsIab = local_projection::sum_C_O_Cdag(
        sDeltaG_tskij.local(), p.embedding->C_skIai, p.embedding->W_rng, nullptr, nullptr, &kpq_map, _mpi->comm);
    auto dPi_dc_tabcd = lr_dc_pi(dc->Gloc_tsIab, dGloc_tsIab, dc->cells);
    nda::array<ComplexType, 5> dPi_imp_tabcd = p.embedding->Pi_imp_tabcd - dPi_dc_tabcd;
    local_projection::upfold_pi_block(dPi_imp_tabcd, p.embedding->B_qIPab, dDeltaPi_tqPQ, &kpq_map, true);
  }
  _Timer.start("LR_GW_PI_WAIT");   // the wait for the slowest τ pool
  _mpi->comm.barrier();
  _Timer.stop("LR_GW_PI_WAIT");
  _Timer.stop("LR_GW_PI");

  // Step 3c-3d: ΔW_c(τ) via solve_lr_dyson_W (in-place, uses cached W_full)
  _Timer.start("LR_GW_W");
  if (p.stars) app_log(2, "LR field W to Sigma: {}", compact ? "compact" : "expanded");
  const std::string& response_div = p.response_div_treatment.empty() ? p.div_treatment : p.response_div_treatment;
  // With response stars Δh = 0 by symmetry unless the perturbation is invariant: skipped then, and Σ gets no head term
  const bool need_head = response_div != "ignore_g0" && is_q_gamma() && (!p.stars || p.character.invariant());
  // true: ΔW has a reader of the tiles besides Σ, which takes it from the node plane of the W solve where there is one
  const bool fill_tiles = p.embedding || split_apart || need_head;
  _lr_scr->solve_lr_dyson_W(dDeltaPi_tqPQ, *active_W(*_W_ops,p), thc, p.tr_pairing, fill_tiles);  // ΔΠ is pair-masked when tr_pairing
  // dDeltaPi_tqPQ now contains ΔW_c(τ) in q-local distribution, unless !fill_tiles and ΔW is in the plane (plane_dW)
  auto& dDeltaW_tqPQ = dDeltaPi_tqPQ;  // alias for clarity

  // δW^loc = (1/N_q) Σ_q B^{q+Q†} ΔW_c B^q on the blocks of the distributed ΔW_c, kept for the output
  // (overwritten at every call)
  if (p.embedding) {
    _DeltaWloc_tabcd = local_projection::downfold_W_block(
        dDeltaW_tqPQ.local(), dDeltaW_tqPQ.origin(), dDeltaW_tqPQ.global_shape()[0],
        p.embedding->B_qIPab, kpq_map, false, _mpi->comm);
  }

  // Extract Δeps_inv_head from ΔW for divergence correction term 2 (q_pert=0 only)
  nda::array<ComplexType, 1> delta_eps_inv_head;
  if (need_head) {
    auto [delta_eps_inv_q, delta_head] =
        solvers::div_utils::eps_inv_head_t(
            dDeltaW_tqPQ, thc, *thc.MF(), _dyson.FT(), response_div, /*is_lr=*/true,
            compact ? p.stars : nullptr);
    delta_eps_inv_head = std::move(delta_head);
  }

  _mpi->comm.barrier();
  _Timer.stop("LR_GW_W");

  // Step 3e-3f: ΔΣ = -ΔG ⊙ W_c - G ⊙ ΔW.
  // ΔW stays in (t,q,P,Q): the Σ evaluator consumes one τ slice at a time,
  // which is contiguous in this layout and matches term 1's dW_tRPQ.
  _Timer.start("LR_GW_SIGMA");
  if (split_apart) {
    // One-shot G0W0: compute the two terms separately, then store
    //   sDeltaSigma_tskij       = term1 + term2  (total ΔΣ, same as fused)
    //   sDeltaSigma_term2_tskij = term2 (G0·dW0)  [written as DeltaSigma_GdW]
    // term 1 (-ΔG⊙W_c + div) and term 2 (-G⊙ΔW + div) use separate solver
    // instances (gw_solver / _lr_gw2, built once by lr_setup) — the workspace
    // is cached per (term1,term2) combination.
    auto S_loc = sS_skij.local();
    gw_solver.evaluate_sigma_DeltaG(
        sSigma_tskij_out, sDeltaG_tskij.local(), W_tR(), thc, ibc_ptr,
        &S_loc, p.eps_inv_head);
    _lr_gw2->evaluate_sigma_DeltaW(
        *sDeltaSigma_term2_tskij, _sG_tskij->local(), dDeltaW_tqPQ, thc,
        _G_pair->first, _G_pair->second, &S_loc, &delta_eps_inv_head);
    // Accumulate term2 into sSigma_tskij_out so it holds the total ΔΣ.
    // Both arrays are node-replicated shared memory (each solver all_reduced
    // its result), so add once per node on the node root.
    sSigma_tskij_out.node_sync();
    sDeltaSigma_term2_tskij->node_sync();
    if (_mpi->node_comm.root())
      sSigma_tskij_out.local() += sDeltaSigma_term2_tskij->local();
    sSigma_tskij_out.node_sync();
    _mpi->comm.barrier();
  } else {
    // Both terms, fused: ΔΣ = -ΔG ⊙ W_c - G ⊙ ΔW in a single R-space pass.
    auto S_loc = sS_skij.local();
    auto dW_node = _lr_scr->plane_dW();
    if (p.stars) app_log(2, "LR Sigma: ΔW read from {}", dW_node ? "the node planes" : "the tiles");
    gw_solver.evaluate_sigma(
        sSigma_tskij_out, sDeltaG_tskij.local(), W_tR(),
        _sG_tskij->local(), dDeltaW_tqPQ, thc,
        _G_pair->first, _G_pair->second, ibc_ptr,
        &S_loc, p.eps_inv_head, &delta_eps_inv_head,
        forward, backward, dW_node);
  }
  // up_Σ(δΣ_imp - δΣ_dc[δG^loc, δW^loc])
  if (dc) {
    auto dWloc_pb = chemistry_to_product_basis(*_DeltaWloc_tabcd);
    auto dSigma_dc_tsIab = lr_dc_sigma(dc->Gloc_tsIab, dGloc_tsIab, dc->Wloc_pb, &dWloc_pb, dc->cells);
    // ΔΣ_out += up(δΣ_imp - δΣ_dc)
    nda::array<ComplexType, 5> dSigma_imp_tsIab = p.embedding->Sigma_imp_tsIab - dSigma_dc_tsIab;
    local_projection::upfold_accumulate(sSigma_tskij_out, dSigma_imp_tsIab, p.embedding->C_skIai, p.embedding->W_rng,
                                        &kpq_map, ComplexType(1.0));
  }
  average_and_complete_sigma(gw_solver, sSigma_tskij_out);
  if (p.split_sigma_terms && p.stars) {
    // 1. term 1, -ΔG⊙W_c with its divergence correction, into the term-2 array
    auto S_loc = sS_skij.local();
    _lr_gw2->defer_sigma_gather(true);
    _lr_gw2->evaluate_sigma_DeltaG(*sDeltaSigma_term2_tskij, sDeltaG_tskij.local(), W_tR(), thc, ibc_ptr, &S_loc, p.eps_inv_head);
    average_and_complete_sigma(*_lr_gw2, *sDeltaSigma_term2_tskij);
    // 2. term 2 = total - term 1
    sDeltaSigma_term2_tskij->node_sync();
    if (_mpi->node_comm.root())
      sDeltaSigma_term2_tskij->local() = sSigma_tskij_out.local() - sDeltaSigma_term2_tskij->local();
    sDeltaSigma_term2_tskij->node_sync();
  }
  _mpi->comm.barrier();
  _Timer.stop("LR_GW_SIGMA");
}


solvers::lr_hf::hsex_kernel_t lr_driver::hsex_kernel() {
  using hsex_kernel_t = solvers::lr_hf::hsex_kernel_t;
  return hsex_kernel_t{&(*_W_ops->dWc0_qPQ), _W_ops->hsex_head_factor};
}


void lr_driver::apply_kernel(
    bool precond,
    sArray_t<Array_view_4D_t>& sDeltaF_out,
    sArray_t<Array_view_5D_t>* pDeltaSigma_out,
    const sArray_t<Array_view_4D_t>& sDeltaDm_skij,
    const sArray_t<Array_view_5D_t>* pDeltaG_tskij,
    thc_reader_t& thc,
    const lr_params& p,
    sArray_t<Array_view_5D_t>* sDeltaSigma_term2_tskij,
    nda::array<ComplexType, 4>* DeltaF_PQ_out) {

  // The operator alone takes the static inputs and the IBC correction.
  const lr_kernel_spec& terms = precond ? p.precond_kernel : p.kernel;
  if (terms.has_F()) {
    auto hsex = (precond ? p.precond_hsex : p.exchange_static_W) ? std::optional(hsex_kernel()) : std::nullopt;
    _Timer.start("LR_HF");
    (precond ? *_lr_hf_pc : *_lr_hf).evaluate(
        sDeltaF_out, sDeltaDm_skij, thc, _dyson.sS_skij().local(),
        terms.hartree, terms.exchange,
        !precond && _opt_ibc ? &(*_opt_ibc) : nullptr,
        precond ? nullptr : p.DeltaV_qPQ,
        precond ? nullptr : p.Dm_ab,
        DeltaF_PQ_out,
        !precond && p.include_xc,
        hsex ? &(*hsex) : nullptr,
        p.exclude_hartree_head);
    average_little_group(sDeltaF_out, p);
    _Timer.stop("LR_HF");
    _mpi->comm.barrier();
  }

  // K_pc is Σ-free.
  if (terms.has_sigma() && pDeltaSigma_out) {
    utils::check(pDeltaG_tskij != nullptr, "lr_driver::apply_kernel: Σ kernel requires ΔG(τ).");
    apply_kernel_gw(*pDeltaSigma_out, *pDeltaG_tskij, thc, p,
                    sDeltaSigma_term2_tskij);
  }
}


void lr_driver::precond_apply(nda::array<ComplexType, 1> const& r,
                              nda::array<ComplexType, 1>& z,
                              thc_reader_t& thc, const lr_params& p,
                              sArray_t<Array_view_5D_t>& r_S) {
  auto& r_F = *_sDeltaF_pc_r;
  auto F_range = _hist_layout.F_range();
  auto S_range = _hist_layout.S_range();

  // Gather r = (r_F, r_Σ) into shared memory.
  r_F.node_sync();
  r_S.node_sync();
  _hist_layout.F_view_slice(r_F.local()) = r(F_range);
  _hist_layout.S_view_slice(r_S.local()) = r(S_range);
  utils::complete_shared_slices(*_mpi, _hist_layout.pmap(), r_F, r_S);

  // M⁻¹ r is linear in r, so the source ΔH(iω) of the right-hand side is not passed: it enters only the
  // start solve of lr_solve_one, precond_solve(ΔH0, nullptr, ΔH(iω))
  precond_solve(r_F.local(), &r_S, /*DeltaH_wskij=*/std::nullopt, thc, p);

  // z = (r_F + y_F, r_Σ)
  z(F_range) = r(F_range) + _hist_layout.F_view_slice(_sDeltaF_pc_y->local());
  z(S_range) = r(S_range);
}


void lr_driver::precond_solve(opt_const_view_4D_t r_F,
                              const sArray_t<Array_view_5D_t>* r_S,
                              opt_const_view_5D_t DeltaH_wskij,
                              thc_reader_t& thc, const lr_params& p) {
  auto& y_F = *_sDeltaF_pc_y;

  // y_F = 0 serves as the zero ΔF of the ΔDm pass below (ΔH0 = std::nullopt), and as the
  // start of the inner solve.
  y_F.set_zero();
  // The frozen dynamic part of the residual: r_Σ and the source ΔH(iω)
  const bool has_dynamic_part = (r_S != nullptr) or DeltaH_wskij.has_value();
  if (has_dynamic_part) {
    // ΔDm of r_Σ and ΔH(iω) alone, at Δμ = 0: the sweeps' ΔDm-only passes apply the
    // fix_density shift to the sum.
    _Timer.start("LR_DYSON");
    _lr_dyson.solve_lr_dyson(*_sDeltaDm_pc, /*DeltaH0_skij=*/std::nullopt, y_F, r_S, /*fix_density=*/false,
                             static_cast<const sArray_t<Array_view_4D_t>*>(nullptr),
                             DeltaH_wskij);
    _Timer.stop("LR_DYSON");
  }

  // y_F = K_pc[Pχ(r_F + y_F, r_Σ)], from y_F = 0, by the ΔF-only _pc_gcr.
  _pc_gcr->reset_rhs();
  iter_scf::hist_vec y_prev_vec;
  nda::array<ComplexType, 5> empty_sigma;
  double tol_in = 0.0;
  double rn = 0.0;
  _pc_sweeps = 0;
  for (int sweep = 1; sweep <= p.precond_max_iter; ++sweep) {
    y_prev_vec.F = _hist_layout_pc.F_view_slice(y_F.local());
    _Timer.start("LR_DYSON");
    _lr_dyson.solve_lr_dyson_dm_only(*_sDeltaDm_pc_y, r_F, y_F,
                                     has_dynamic_part ? &(*_sDeltaDm_pc) : nullptr, p.fix_density);
    _Timer.stop("LR_DYSON");
    // K_pc is Σ-free and reads no ΔG.
    apply_kernel(/*precond=*/true, y_F, nullptr, *_sDeltaDm_pc_y, nullptr,
                 thc, p);
    // ‖r_in,0‖ = ‖K_pc[Pχ(r_F, r_Σ)]‖, the inner residual at y_F = 0.
    if (sweep == 1)
      tol_in = p.precond_tol * utils::striped_norm_slots(
                       _mpi->comm, _hist_layout_pc.F_view_slice(y_F.local()), y_prev_vec.F, false,
                       _hist_layout_pc.F_startend().first, _nbnd * _nbnd, _slot_weight).first;
    // The last sweep takes any residual as converged, so y_F is left at the
    // inner iterate rather than at its next probe.
    const double tol_s = (sweep == p.precond_max_iter)
                             ? std::numeric_limits<double>::infinity() : tol_in;
    bool conv = false;
    rn = _pc_gcr->step(_mpi->comm, _hist_layout_pc, y_F.local(), empty_sigma, y_prev_vec, tol_s, conv);
    utils::complete_shared_slices(*_mpi, _hist_layout_pc.pmap(), y_F);
    _pc_sweeps = sweep;
    if (conv) break;
  }
  ++_pc_applies;
  if (_pc_sweeps == p.precond_max_iter && rn > tol_in) {
    // The start solve of a max_iter = 0 run is the answer: warn at once. Every
    // other hit is counted and reported after the loop if the run did not converge.
    if (r_S == nullptr && p.max_iter == 0)
      app_log(1, "    [WARNING] preconditioner: inner sweep cap precond_max_iter = {} hit "
                 "with ||r_in|| / tol_in = {:.3e}; the inner error enters the result.",
              p.precond_max_iter, rn / tol_in);
    else
      ++_pc_cap_hits;
  }
}


std::tuple<int, ComplexType> lr_driver::lr_solve_one(
    sArray_t<Array_view_5D_t>& sDeltaG_tskij,
    sArray_t<Array_view_4D_t>& sDeltaDm_skij,
    sArray_t<Array_view_4D_t>& sDeltaF_skij,
    sArray_t<Array_view_5D_t>* sDeltaSigma_tskij,
    opt_const_view_4D_t DeltaH0_skij,
    thc_reader_t& thc,
    const lr_params& p,
    sArray_t<Array_view_5D_t>* sDeltaSigma_term2_tskij,
    sArray_t<Array_view_4D_t>* sDeltaVcorr_skij,
    nda::array<ComplexType, 4>* DeltaF_ibc_out,
    nda::array<ComplexType, 4>* F_PQ_out,
    nda::array<ComplexType, 4>* DeltaF_PQ_out) {

  utils::check(_setup_done, "lr_driver::lr_solve_one: call lr_setup first.");
  if (p.stars) {
    utils::check(p.character.chi.size() == p.stars->operations.size(),
                 "lr_driver::lr_solve_one: {} characters for {} operations of the response stars.",
                 p.character.chi.size(), p.stars->operations.size());
    // ΔΠ(β-τ) = η ΔΠ(τ), and the ΔW solve stores half of the τ mesh as an even function
    utils::check(p.character.eta == 1 || !p.kernel.sigma_G_dW,
                 "lr_driver::lr_solve_one: a perturbation with ΔV(-k-Q) = -ΔV(k)^T has no star path for a kernel with a ΔW rung.");
  }
  _lr_dyson.set_stars(p.stars, p.character);
  if (_lr_hf) _lr_hf->set_stars(p.stars, p.character);
  if (_lr_hf_pc) _lr_hf_pc->set_stars(p.stars, p.character);
  if (_lr_gw) _lr_gw->set_stars(p.stars, p.character);
  if (_lr_gw2) _lr_gw2->set_stars(p.stars, p.character);
  if (_lr_pi) _lr_pi->set_stars(p.stars, p.character);
  _DeltaWloc_tabcd.reset();
  _little_group_scale = {0.0, 0.0};
  const lr_kernel_spec& K = p.kernel;
  const opt_const_view_5D_t& DeltaH_wskij = p.DeltaH_wskij;  // std::nullopt: no dynamic source
  const bool qp = (p.qp_static != nullptr);
  auto& opt_ibc            = _opt_ibc;
  utils::check(!qp || sDeltaVcorr_skij, "lr_driver::lr_solve_one: qp mode needs a ΔV_QPGW array.");
  utils::check(!K.has_sigma() || sDeltaSigma_tskij,
               "lr_driver::lr_solve_one: a kernel with a Σ needs a ΔΣ array.");

  // The ΔΣ the kernel writes and the Dyson RHS reads; qp mode replaces it in the
  // RHS by ΔV_QPGW.
  sArray_t<Array_view_5D_t>* pDeltaSigma = K.has_sigma() ? sDeltaSigma_tskij : nullptr;
  const bool track_sigma = K.has_sigma() && !qp;

  // Reset every quantity carried across SCF iterations, so this solve cannot see
  // the previous perturbation's state. set_zero ends with fence + node_sync.
  // The previous iterates need no reset: ΔF/ΔΣ/ΔV_QPGW are saved at every
  // iteration and ΔDm from iteration 2, each before it is read.
  _Timer.start("LR_RESET");
  sDeltaF_skij.set_zero();
  if (sDeltaSigma_tskij) sDeltaSigma_tskij->set_zero();
  if (qp) sDeltaVcorr_skij->set_zero();
  if (_diis) _diis->reset();
  if (_gcr) _gcr->reset();
  if (_pc_gcr) _pc_gcr->reset();
  _pc_applies = 0;
  _pc_cap_hits = 0;
  // No clock is reset here: the SCF timers and the solvers' sub-clocks both
  // accumulate over every perturbation of the call, so the table printed after
  // the last one is the cost of the whole batch. Each intermediate table is
  // therefore a running total, and one perturbation's cost is the difference
  // between consecutive tables.
  _mpi->comm.barrier();
  _Timer.stop("LR_RESET");

  // ΔF, ΔDm and ΔH0 are on the slots (the k of ΔG(τ)): the IBZ, or with response stars the star representatives
  const std::array<long, 4> shape_resp{_ns, _n_resp, _nbnd, _nbnd};
  utils::check(sDeltaDm_skij.shape() == shape_resp and sDeltaF_skij.shape() == shape_resp and
                   (!DeltaH0_skij or DeltaH0_skij->shape() == shape_resp),
               "lr_driver::lr_solve_one: ΔDm, ΔF and ΔH0 must have the shape (ns, n_resp, nb, nb) = ({}, {}, {}, {}).",
               _ns, _n_resp, _nbnd, _nbnd);

  // dst <- src on the node-replicated shared window.
  auto copy_shm = [&](auto& dst, auto& src) {
    dst.node_sync();
    if (_mpi->node_comm.root()) dst.local() = src.local();
    dst.node_sync();
    _mpi->node_comm.barrier();
  };

  _Timer.start("LR_SCF");

  // With a preconditioner, start at its solution of ΔH0: ΔF = y_F, ΔΣ = 0 (zeroed
  // by the reset above), so that V_0 = ΔH0 + ΔF = M⁻¹ ΔH0.
  if (!p.precond_kernel.empty()) {
    _Timer.start("LR_PRECOND_START");
    precond_solve(DeltaH0_skij, /*r_S=*/nullptr, DeltaH_wskij, thc, p);
    _Timer.stop("LR_PRECOND_START");
    copy_shm(sDeltaF_skij, *_sDeltaF_pc_y);
    app_log(1, "  initial guess: preconditioner solution of ΔH0 ({} sweeps)", _pc_sweeps);
  }

  ComplexType Delta_mu = 0.0;
  int iter = 0;
  // An empty kernel has no feedback: the loop is skipped and the Dyson pass after
  // it is the answer.
  const int max_iter = K.empty() ? 0 : p.max_iter;
  bool converged = K.empty();

  const bool use_gcr = (_gcr != nullptr);
  // The preconditioner map z = M⁻¹ r (GCR direction, damping step), preconditioned runs only.
  std::function<void(nda::array<ComplexType, 1> const&, nda::array<ComplexType, 1>&)> pc_fn;
  if (!p.precond_kernel.empty())
    pc_fn = [&](auto const& r, auto& z) {
      _Timer.start("LR_PRECOND");
      // r_Σ is gathered in ΔG(τ): the kernel of this iteration has read ΔG(τ), and the next Dyson pass, including
      // the final one after the loop, rewrites it before anything else reads it.
      precond_apply(r, z, thc, p, sDeltaG_tskij);
      _Timer.stop("LR_PRECOND");
    };

  // One Dyson pass on the current ΔF/ΔΣ:
  // ΔG = G_{k+q} · [ΔH0 + ΔF + (ΔΣ | ΔV_QPGW) - Δμ·S] · G_k
  // In qp mode the dynamic ΔΣ is dropped from the RHS (skipping its τ→ω) and
  // the static ΔV_QPGW enters as a frequency-independent one-body term.
  // need_G: the pass forms ΔG and replicates ΔG(τ) into sDeltaG_tskij; else only ΔDm (a kernel without Σ reads ΔDm alone).
  auto dyson_pass = [&](bool need_G) {
    if (need_G) {
      // Full pass, ΔG(τ) materialized
      Delta_mu = _lr_dyson.solve_lr_dyson(
          sDeltaDm_skij, DeltaH0_skij,
          sDeltaF_skij, track_sigma ? sDeltaSigma_tskij : nullptr,
          p.fix_density, qp ? sDeltaVcorr_skij : nullptr, DeltaH_wskij);
      _lr_dyson.materialize_DeltaG_tau(sDeltaG_tskij);
    } else {
      // ΔDm-only pass
      Delta_mu = _lr_dyson.solve_lr_dyson_dm_only(
          sDeltaDm_skij, DeltaH0_skij, sDeltaF_skij, nullptr, p.fix_density, DeltaH_wskij);
    }
  };

  const bool log_sigma_col = K.has_sigma();

  // SCF iteration header
  if (log_sigma_col) {
    app_log(1, "\n  iter    ||ΔDm||         ||ΔDm-ΔDm_prev||  ||ΔF||          ||ΔF-ΔF_prev||   ||ΔΣ||          ||ΔΣ-ΔΣ_prev||   Δμ");
    app_log(1, "  " + std::string(120, '-'));
  } else {
    app_log(1, "\n  iter    ||ΔDm||         ||ΔDm-ΔDm_prev||  ||ΔF||          ||ΔF-ΔF_prev||   Δμ");
    app_log(1, "  " + std::string(92, '-'));
  }

  // Stands in for ΔΣ when the kernel has no Σ (the second block of (ΔF, ΔΣ) is then empty).
  nda::array<ComplexType, 5> empty_sigma;

  for (iter = 1; iter <= max_iter; ++iter) {

    // Save the previous iterates, each as this rank's partition slice only.
    _Timer.start("LR_SAVE");
    // The iteration-algorithm step reads the input ΔF/ΔΣ (ΔV_QPGW) of every
    // iteration: at the first, zero or the preconditioner start. ΔDm only enters
    // a difference norm.
    if (qp)
      _hist_layout.store_slice(_prev_vec, sDeltaF_skij.local(), sDeltaVcorr_skij->local());
    else if (track_sigma)
      _hist_layout.store_slice(_prev_vec, sDeltaF_skij.local(), sDeltaSigma_tskij->local());
    else
      _hist_layout.store_slice(_prev_vec, sDeltaF_skij.local(), empty_sigma);
    if (iter > 1)
      _DeltaDm_prev = _hist_layout.F_view_slice(sDeltaDm_skij.local());
    _mpi->comm.barrier();
    _Timer.stop("LR_SAVE");

    // Step 1: Solve LR Dyson equation
    _Timer.start("LR_DYSON");
    dyson_pass(K.has_sigma());
    _Timer.stop("LR_DYSON");
    _mpi->comm.barrier();

    // Compute norms for logging, reduced over the global comm from the slices.
    _Timer.start("LR_CONVERGENCE");
    auto norms_Dm = utils::striped_norm_slots(
        _mpi->comm, _hist_layout.F_view_slice(sDeltaDm_skij.local()), _DeltaDm_prev, iter > 1,
        _hist_layout.F_startend().first, _nbnd * _nbnd, _slot_weight);
    double norm_DeltaDm = norms_Dm.first;
    double norm_DeltaDm_diff = norms_Dm.second;
    _Timer.stop("LR_CONVERGENCE");

    // Steps 2-3: apply the kernel — the ΔF branch, then the ΔΠ -> ΔW -> ΔΣ pipeline.
    apply_kernel(/*precond=*/false, sDeltaF_skij, pDeltaSigma,
                 sDeltaDm_skij, &sDeltaG_tskij, thc, p,
                 sDeltaSigma_term2_tskij);

    // Step 3g (qp mode): statify the dynamic ΔΣ(iω) into the static ΔV_QPGW(k)
    // using the frozen QP orbitals/energies. ΔV_QPGW is the tracked/mixed static
    // quantity and enters the Dyson RHS at the next iteration.
    if (qp) {
      _Timer.start("LR_QPGW_STATIC");
      auto sVcorr = lr_qp_approx(
          *sDeltaSigma_tskij, *p.qp_static->sMO_skia, *p.qp_static->sE_ska,
          p.qp_static->mu, _lr_dyson.kpq_map(), is_q_gamma(),
          *_dyson.FT(), p.qp_static->qp_params, _MF->nbnd_k_ibz());
      copy_shm(*sDeltaVcorr_skij, sVcorr);
      _mpi->comm.barrier();
      _Timer.stop("LR_QPGW_STATIC");
    }

    // Step 4: Apply iteration algorithm (DIIS, damping or GCR) on the combined
    // (ΔF, ΔΣ).
    _Timer.start("LR_ITER_ALG");
    double gcr_rnorm = -1.0;
    bool gcr_converged = false;
    _pc_sweeps = 0;
    // Striped: every rank of the global comm participates, each operating on its
    // slice of the shared ΔF/ΔΣ and writing the mixed result back in place. Pass
    // .local() views directly (in/out); `_prev_vec` already holds this rank's slices.
    //
    // The second quantity mixed alongside ΔF is the dynamic ΔΣ in the standard
    // path, or the static ΔV_QPGW in qp mode; every accelerator takes (ΔF, second quantity).
    auto step = [&](auto F, auto S) {
      if (use_gcr) {
        // GCR
        gcr_rnorm = _gcr->step(_mpi->comm, _hist_layout, F, S, _prev_vec,
                               p.tol, gcr_converged, pc_fn ? &pc_fn : nullptr);
      } else if (_diis) {
        // DIIS: residual g(y) - y, the kernel output in (F, S) minus the iterate y in _prev_vec
        _res_vec.F = _hist_layout.F_view_slice(F) - _prev_vec.F;
        _res_vec.S = _hist_layout.S_view_slice(S) - _prev_vec.S;
        _diis->push(_mpi->comm, _hist_layout, F, S, _res_vec);
        _diis->mix(_hist_layout, F, S, _prev_vec);
      } else {
        // Damping, preconditioned with pc_fn when set
        lr_damping_step(_hist_layout, F, S, _prev_vec, p.iter_params.mixing, pc_fn ? &pc_fn : nullptr);
      }
    };
    if (qp) {
      // qp mode: (ΔF, ΔV_QPGW)
      step(sDeltaF_skij.local(), sDeltaVcorr_skij->local());
      utils::complete_shared_slices(*_mpi, _hist_layout.pmap(), sDeltaF_skij, *sDeltaVcorr_skij);
    } else if (track_sigma) {
      // Kernel with a Σ: (ΔF, ΔΣ)
      step(sDeltaF_skij.local(), sDeltaSigma_tskij->local());
      utils::complete_shared_slices(*_mpi, _hist_layout.pmap(), sDeltaF_skij, *sDeltaSigma_tskij);
    } else {
      // Σ-free kernel: ΔF alone
      step(sDeltaF_skij.local(), empty_sigma);
      utils::complete_shared_slices(*_mpi, _hist_layout.pmap(), sDeltaF_skij);
    }
    // The mixing above writes each rank's slice of the shared ΔF/ΔΣ buffer in
    // place with no trailing collective, so each node holds valid data only for its own
    // contiguous element run until complete_shared_slices (called in each branch above).
    // Each element is mixed exactly once in the whole job.
    _Timer.stop("LR_ITER_ALG");

    // Compute norms of ΔF and ΔF-ΔF_prev for logging. The previous iterates are
    // stored striped, so the norms are reduced over the global comm from the
    // same slices.
    _Timer.start("LR_CONVERGENCE");
    auto norms_F = utils::striped_norm_slots(
        _mpi->comm, _hist_layout.F_view_slice(sDeltaF_skij.local()), _prev_vec.F, iter > 1,
        _hist_layout.F_startend().first, _nbnd * _nbnd, _slot_weight);
    double norm_DeltaF = norms_F.first;
    double norm_DeltaF_diff = norms_F.second;

    // Compute norms of the tracked static second quantity (dynamic ΔΣ in the
    // standard path; static ΔV_QPGW in qp mode) for logging/convergence.
    double norm_DeltaSigma = 0.0;
    double norm_DeltaSigma_diff = 0.0;
    if (qp) {
      auto norms_V = utils::striped_norm(
          _mpi->comm, _hist_layout.S_view_slice(sDeltaVcorr_skij->local()), _prev_vec.S, iter > 1);
      norm_DeltaSigma = norms_V.first;
      norm_DeltaSigma_diff = norms_V.second;
    } else if (track_sigma) {
      auto norms_Sigma = utils::striped_norm(
          _mpi->comm, _hist_layout.S_view_slice(sDeltaSigma_tskij->local()), _prev_vec.S, iter > 1);
      norm_DeltaSigma = norms_Sigma.first;
      norm_DeltaSigma_diff = norms_Sigma.second;
    }
    _Timer.stop("LR_CONVERGENCE");

    // DIIS/damping: all successive-iterate differences below tol. GCR: the honest
    // residual ‖r‖ of the affine problem; the difference norms above remain
    // diagnostics.
    bool dm_converged = norm_DeltaDm_diff < p.tol;
    bool f_converged = !K.has_F() || norm_DeltaF_diff < p.tol;
    bool sigma_converged = !K.has_sigma() || norm_DeltaSigma_diff < p.tol;
    bool conv_std = (iter > 1) && dm_converged && f_converged && sigma_converged;
    bool iter_converged = use_gcr ? gcr_converged : conv_std;

    // Log iteration
    _Timer.start("LR_CONVERGENCE");
    std::string iter_lbl = fmt::format("{}", iter);
    if (iter == 1) {
      if (log_sigma_col) {
        app_log(1, "  {:>4s}    {:.6e}     {:13s}     {:.6e}   {:13s}   {:.6e}   {:13s}   {:.3e}",
                iter_lbl, norm_DeltaDm, "---", norm_DeltaF, "---", norm_DeltaSigma, "---", Delta_mu.real());
      } else {
        app_log(1, "  {:>4s}    {:.6e}     {:13s}     {:.6e}   {:13s}   {:.3e}",
                iter_lbl, norm_DeltaDm, "---", norm_DeltaF, "---", Delta_mu.real());
      }
    } else {
      if (log_sigma_col) {
        app_log(1, "  {:>4s}    {:.6e}     {:.6e}      {:.6e}   {:.6e}    {:.6e}   {:.6e}    {:.3e}",
                iter_lbl, norm_DeltaDm, norm_DeltaDm_diff, norm_DeltaF, norm_DeltaF_diff,
                norm_DeltaSigma, norm_DeltaSigma_diff, Delta_mu.real());
      } else {
        app_log(1, "  {:>4s}    {:.6e}     {:.6e}      {:.6e}   {:.6e}    {:.3e}",
                iter_lbl, norm_DeltaDm, norm_DeltaDm_diff, norm_DeltaF, norm_DeltaF_diff, Delta_mu.real());
      }
    }
    if (!use_gcr && pc_fn)  // with GCR, the sweep count is printed on the [GCR] line below
      app_log(1, "          [precond damping]  precond sweeps {}", _pc_sweeps);
    if (use_gcr) {
      const std::string pc_lbl =
          pc_fn ? fmt::format("  precond sweeps {}", _pc_sweeps) : std::string();
      app_log(1, "          [GCR] ||r|| = {:.6e}  (basis {}){}{}", gcr_rnorm,
              _gcr->basis_size(), _gcr->kicked() ? "  kick" : "", pc_lbl);
      if (_gcr->stagnated())
        app_log(1, "    [WARNING] LR GCR: ||r|| = {:.3e} has not dropped "
                   "below {:.0f}% of its value {} steps ago (tol = {:.3e}), which "
                   "the Krylov kick normally prevents; if it does not converge, "
                   "retry with DIIS or a larger max_subsp_size.",
                gcr_rnorm, 100.0 * lr_gcr::stag_ratio, lr_gcr::stag_steps, p.tol);
    }
    _Timer.stop("LR_CONVERGENCE");

    // Step 5: Check convergence.
    if (iter_converged) {
      converged = true;
      break;
    }

    _mpi->comm.barrier();
  }

  // A run without iterations (max_iter = 0, a kernel with feedback) reports 0.
  if (max_iter == 0 && !K.empty()) iter = 0;

  if (_pc_cap_hits > 0 && !converged)
    app_log(1, "  [WARNING] preconditioner: inner sweep cap precond_max_iter = {} hit in {} "
               "of {} applies; the run did not converge, so the inner error enters the result.",
            p.precond_max_iter, _pc_cap_hits, _pc_applies);

  // Every exit, converged or at max_iter: the step of the last iteration has
  // replaced ΔF (and ΔΣ / ΔV_QPGW) by its next iterate (a DIIS or damping mix, or
  // GCR's x), while ΔDm is the response to that iteration's input. This Dyson
  // pass forms ΔDm at the returned iterate. For an empty kernel it is the only
  // pass. It also forms ΔG where that is read afterwards: with a Σ (the final
  // kernel), by the checkpoint and the local projection of ΔG(τ) (sDeltaG_tskij
  // is reused by the next perturbation, so it must be this one's), and by the
  // hessian's ΔH(iω) term, which contracts ΔG(iω).
  _Timer.start("LR_DYSON");
  dyson_pass(K.has_sigma() || p.save_DeltaG || p.embedding || (p.hessian() && p.has_dynamic_source()));
  _Timer.stop("LR_DYSON");
  _mpi->comm.barrier();

  _Timer.stop("LR_SCF");

  // Hessian: the estimator needs the returned ΔF/ΔΣ to be K of the returned
  // ΔDm/ΔG(τ), but ΔF/ΔΣ are the accelerator's iterate and ΔDm/ΔG(τ) its Dyson
  // response. K of the response to the iterate x is g(x) = x + r (r = GCR's residual of x) once GCR has converged
  // (the returned ΔF/ΔΣ is x); otherwise one kernel evaluation at the returned ΔDm/ΔG(τ) makes the pair exact.
  // The plain hessian reads ΔH0 and ΔDm only, so it needs no such evaluation and
  // keeps ΔF/ΔΣ as the iterate the final Dyson pass was fed.
  if (p.hessian() && p.hessian_stationary) {
    // true if GCR converged and returned x, so that x + r is g(x); a solve that stopped at max_iter (it returns the
    // preconditioned x + M⁻¹r), a kernel-free solve, the ΔΣ term 2 output and the embedding (whose ΔW^loc is a side
    // output of the kernel evaluation) need the kernel evaluation. Hence the embedding's ΔW^loc is at the returned iterate only if the
    // final kernel evaluation runs (lr_hessian="symmetric"); otherwise it is that of the last evaluation, off by about the GCR residual
    const bool image_from_gcr = use_gcr && converged && !K.empty() && !sDeltaSigma_term2_tskij && !p.embedding;
    _Timer.start("LR_FINAL_KERNEL");
    if (image_from_gcr) {
      // g(x) = x + r on (ΔF, ΔΣ), as the iteration algorithm writes its probe
      if (track_sigma) {
        _gcr->image_of_iterate(_hist_layout, sDeltaF_skij.local(), sDeltaSigma_tskij->local());
        utils::complete_shared_slices(*_mpi, _hist_layout.pmap(), sDeltaF_skij, *sDeltaSigma_tskij);
      } else {
        _gcr->image_of_iterate(_hist_layout, sDeltaF_skij.local(), empty_sigma);
        utils::complete_shared_slices(*_mpi, _hist_layout.pmap(), sDeltaF_skij);
      }
    } else {
      apply_kernel(/*precond=*/false, sDeltaF_skij, pDeltaSigma,
                   sDeltaDm_skij, &sDeltaG_tskij, thc, p,
                   sDeltaSigma_term2_tskij);
    }
    _Timer.stop("LR_FINAL_KERNEL");
  }

  // Report results
  if (p.tol == 0.0) {
    app_log(1, "\n  LR SCF: {} iterations (tol = 0, no convergence test).",
            converged ? iter : max_iter);
  } else if (converged) {
    app_log(1, "\n  LR SCF converged in {} iterations!", iter);
  } else if (p.max_iter > 1) {
    app_log(1, "\n  [WARNING] LR SCF did NOT converge after {} iterations.", p.max_iter);
  }
  app_log(1, "  Final Δμ = {:.6e} {:+.6e}i", Delta_mu.real(), Delta_mu.imag());

  // Expose the precomputed IBC aux→primary correction
  //   δX†·F_PQ·X + X†·F_PQ·δX   (= ∂_τ Σ^(δX) in band basis)
  // so callers can persist it for downstream gradient evaluations.
  if (DeltaF_ibc_out && opt_ibc && opt_ibc->DeltaF_ibc_skij.size() > 0) {
    *DeltaF_ibc_out = opt_ibc->DeltaF_ibc_skij;
  }

  // Expose F_PQ (unperturbed) and ΔF_PQ (LR Fock at convergence) in aux basis
  // for the Python phonon post-processors, which build the ΔΔF_ibc T1/T3 terms
  // that have no C++ path.
  //
  // The move empties the IBC object, so a second lr_solve_one would find
  // F_PQ_skij.size() == 0 and quietly write nothing. That is one of the reasons
  // callers must reject IBC together with more than one perturbation; lifting
  // that restriction means copying here instead.
  if (F_PQ_out && opt_ibc && opt_ibc->F_PQ_skij.size() > 0) {
    *F_PQ_out = std::move(opt_ibc->F_PQ_skij);
  }
  if (DeltaF_PQ_out && K.has_F()) {
    // One extra ΔF evaluation on the converged ΔDm just to capture ΔF_PQ. It writes
    // into a scratch ΔF rather than sDeltaF_skij: the converged sDeltaF_skij is the
    // mixed (DIIS/damped) iterate the caller persists, and re-evaluating from ΔDm
    // would replace it with a different matrix, so an output-only flag would change
    // the DeltaF_skij dataset.
    auto sDeltaF_scratch = math::shm::make_shared_array<Array_view_4D_t>(
        *_mpi, {_ns, _n_resp, _nbnd, _nbnd});
    apply_kernel(/*precond=*/false, sDeltaF_scratch, nullptr, sDeltaDm_skij,
                 &sDeltaG_tskij, thc, p, nullptr, DeltaF_PQ_out);
  }

  // Hierarchical timer report for this perturbation (verbosity >= 2). Per-step
  // solver prints inside the loop are gated to verbosity >= 3.
  print_timers(_lr_pi.get(), _lr_scr.get(), _lr_gw.get(), _lr_gw2.get());

  return std::make_tuple(iter, Delta_mu);
}


lr_driver::lr_memory_totals lr_driver::memory_totals(lr_params const& p, lr_memory_sizes const& mem) const {
  const bool any_Sigma = p.kernel.has_sigma(), needs_dW = p.kernel.sigma_G_dW, on_stars = mem.stars;
  const long NP = mem.NP, nk_G = mem.nk_G;
  // Dimensions of the large arrays.
  const long nt   = _nts;                          // # imaginary-time points (full grid)
  const long nw   = _dyson.FT()->nw_f();           // # fermionic Matsubara frequencies (G(iω))
  const long nwb  = _dyson.FT()->nw_b();           // # bosonic Matsubara frequencies (W(iω))
  const long nwbh = (nwb % 2 == 0) ? nwb / 2 : nwb / 2 + 1;      // half bosonic ω-grid (W_full)
  const long nth  = (_nts % 2 == 0) ? _nts / 2 : _nts / 2 + 1;   // half τ-grid (W/Π/G^R)
  const long ns   = _ns;
  const long nki  = _nkpts_ibz;                    // IBZ k-points (equilibrium band-basis arrays)
  const long nkr  = mem.n_resp;                    // response 5D k-points (compact nr_field or IBZ)
  const long nq   = _nkpts;                        // full-BZ q/R points (distributed aux arrays)
  const long nb   = _nbnd;
  const int  n_nodes = std::max(1, _mpi->internode_comm.size());

  const double bytes_per = static_cast<double>(sizeof(ComplexType));
  const double to_GiB = 1.0 / (1024.0 * 1024.0 * 1024.0);

  auto gib = [&](double nelem) { return nelem * bytes_per * to_GiB; };

  lr_memory_totals totals;
  auto& arrays = totals.arrays;
  double caches_per_node_GiB = 0.0;   // the ΔG^R caches of allocate_dG_R_caches, listed at their full size

  auto band5  = [&](long n0) { return double(n0) * ns * nki * nb * nb; };  // (n0,ns,nk_ibz,nb,nb)
  auto resp5  = [&](long n0) { return double(n0) * ns * nkr * nb * nb; };  // (n0,ns,nkr,nb,nb)
  auto aux4   = [&](long n0) { return double(n0) * nq * NP * NP; };        // (n0,nq,NP,NP)
  auto aux5   = [&](long n0) { return double(n0) * ns * nq * NP * NP; };   // (n0,ns,nq,NP,NP)

  auto G5     = [&](long n0) { return double(n0) * ns * nk_G * nb * nb; };  // (n0,ns,nk_G,nb,nb)
  auto shpG   = [&](long n0) { return fmt::format("({},{},{},{},{})", n0, ns, nk_G, nb, nb); };
  auto shp5r = [&](long n0) { return fmt::format("({},{},{},{},{})", n0, ns, nkr, nb, nb); };
  auto shp4a = [&](long n0) { return fmt::format("({},{},{},{})", n0, nq, NP, NP); };
  auto shp5a = [&](long n0) { return fmt::format("({},{},{},{},{})", n0, ns, nq, NP, NP); };

  // --- Persistent, shared (replicated per node), band basis ~ nk·nt·nb² ---
  if (_sG_tskij.has_value())
    arrays.push_back({"sG_tskij",     shpG(nt), G5(nt), false, HELD});
  arrays.push_back({"sDeltaG_tskij",  shp5r(nt), resp5(nt), false, HELD});
  arrays.push_back({"sG_wskij",       shpG(nw), G5(nw), false, HELD});
  if (any_Sigma) {
    arrays.push_back({"sDeltaSigma_tskij", shp5r(nt), resp5(nt), false, HELD});
  }
  // The caller's node-shared ΔH(iω): one slice per mode record that carries a dynamic source, or with a gathered source
  // the one slice refilled per mode.
  const long nmodes_dynamic_source = p.nmodes_dynamic_source;
  const bool source_gathered = p.dynamic_source_gathered;
  if (nmodes_dynamic_source > 0) {
    const long n_held = source_gathered ? 1 : nmodes_dynamic_source;
    arrays.push_back({source_gathered ? "ΔH(iω) gathered" : "ΔH(iω) caller stack",
                      fmt::format("{}x{}", n_held, shp5r(nw)), double(n_held) * resp5(nw), false, HELD});
  }

  // --- Persistent, striped over the global comm (each rank keeps one element
  //     slice of a node-replicated band array) ---
  // Previous iterates for damping/DIIS. ΔF_prev /
  // ΔV_QPGW_prev are ~nb²·nk and negligible next to these; only the ΔΣ-sized
  // ones are worth a row.
  if (any_Sigma && !p.qp_static)
    arrays.push_back({"ΔΣ_prev (striped)", shp5r(nt), resp5(nt), true, PERSIST});

  // Accelerator history (DIIS entries or lr_gcr basis), n_vec vectors counted by
  // lr_setup. It is striped over the global comm, so the whole job stores it once.
  auto push_hist = [&](lr_hist_t const& h, const char* who) {
    if (h.n_vec <= 0 || (h.n_F == 0 && h.n_Sigma == 0)) return;
    const double nelem = h.n_vec * (h.n_F * resp5(1) + h.n_Sigma * resp5(nt));
    arrays.push_back({std::string(who),
                      fmt::format("{}x[{}xΔF + {}xΔΣ]", h.n_vec, h.n_F, h.n_Sigma),
                      nelem, true, PERSIST});
  };
  push_hist(mem.inner_hist, _gcr ? "GCR basis" : "DIIS history");

  // Hessian: the ω stores ΔG_p(iω) (and ΔΣ_λ(iω), stationary only), filled after each mode's solve, so that the
  // solves hold those of the previous modes. The evaluation holds all of them, the ΔH(iω) stores and, stationary,
  // ΔG'(iω). A gathered source is stored before the solves, so its stores are held by the solves too.
  const long hessian_nmodes = p.hessian_nmodes;
  const bool hess_Sigma = any_Sigma && p.hessian_stationary;   // true: ΔΣ(iω) is stored
  if (hessian_nmodes > 0 && (hess_Sigma || nmodes_dynamic_source > 0)) {
    const long n_w = hess_Sigma ? 2 : 1;   // ΔΣ and ΔG, or ΔG alone
    const std::string stored = hess_Sigma ? "(ΔΣ,ΔG)" : "(ΔG)";
    if (hessian_nmodes > 1)
      arrays.push_back({"hessian ω stores " + stored, fmt::format("{}x{}x{}", n_w, hessian_nmodes - 1, shp5r(nw)),
                        double(n_w * (hessian_nmodes - 1)) * resp5(nw), true, PERSIST});
    arrays.push_back({"last ω store " + stored, fmt::format("{}x{}", n_w, shp5r(nw)),
                      double(n_w) * resp5(nw), true, T_HESS});
    if (p.hessian_stationary)
      arrays.push_back({"ΔG'(iω) (hessian)", shp5r(nw), resp5(nw), true, T_HESS});
    if (nmodes_dynamic_source > 0)
      arrays.push_back({"hessian ω stores (ΔH)", fmt::format("{}x{}", nmodes_dynamic_source, shp5r(nw)),
                        double(nmodes_dynamic_source) * resp5(nw), true, source_gathered ? PERSIST : T_HESS});
  }

  // --- Persistent, distributed, band basis ---
  // Pack and unpack buffers of the ΔG(iω)/ΔΣ(iω) redistributes (redistribute_staging_t), kept for the life of lr_dyson.
  // Each of the two is at most the local block of ΔG(iω) and at most the chunk cap of redistribute on every rank.
  const double staging_cap_elements = double(math::nda::redistribute_chunk_cap_bytes() / sizeof(ComplexType)) * _mpi->comm.size();
  arrays.push_back({"redistribute staging (lr_dyson)", "2x min(" + shp5r(nw) + ", cap per rank)",
                    2 * std::min(resp5(nw), staging_cap_elements), true, PERSIST});
  // Partial ΔDm blocks of the dm_only pass (_dm_only_parts): 2 per node rank, one copy per node
  arrays.push_back({"dm_only partial blocks (lr_dyson)", fmt::format("({},{},{})", 2 * _mpi->node_comm.size(), nb, nb),
                    2.0 * _mpi->node_comm.size() * nb * nb, false, PERSIST});

  // dG/dμ(τ) = ∂ΔG(τ)/∂Δμ and the matching ΔDm response. ΔG is affine in Δμ, so
  // fix_density at q=Γ adds Δμ·dG/dμ instead of a second Dyson pass; both are
  // built once from the reference G(iω) and resident for the run. It is exactly one
  // more ΔG(τ) — the largest single distributed array here — so it is listed even
  // though only this one path allocates it.
  if (p.fix_density && _lr_dyson.is_q_gamma()) {
    arrays.push_back({"dG_dmu(τ) = ∂ΔG/∂Δμ (lr_dyson)", shp5r(nt), resp5(nt), true, PERSIST});
    arrays.push_back({"∂Dm/∂μ (lr_dyson)",
                      fmt::format("({},{},{},{})", ns, nki, nb, nb),
                      band5(1), false, PERSIST});
  }

  // --- Persistent, distributed (over global comm), aux basis ~ nk·nt·NP² ---
  if (any_Sigma)
    // nelem counts complex elements: a real array counts half
    arrays.push_back({"dW_tRPQ", on_stars ? "(t,R,G0 orbits) real" : shp4a(nth),
                      double(mem.W_tR_elements) * (on_stars ? 0.5 : 1.0), true, HELD,
                      on_stars ? mem.orbit_node_factor : mem.t_node_factor});
  if (p.exchange_static_W || p.precond_hsex) {
    arrays.push_back({"dWc0_qPQ (HSEX)", fmt::format("({},{},{})", nq, NP, NP),
                      aux4(1), true, HELD});
  }
  // U(R)_PQ arrays the lr_hf objects hold: one per exchange kernel (V or V + W_c(0)) with a shared cache, else one per lr_hf
  const bool op_X = p.kernel.has_F() && p.kernel.exchange, pc_X = p.precond_kernel.has_F() && p.precond_kernel.exchange;
  const bool bare_U = (op_X && !p.exchange_static_W) || (pc_X && !p.precond_hsex);
  const bool hsex_U = (op_X && p.exchange_static_W) || (pc_X && p.precond_hsex);
  const int n_U_RPQ = p.hf_U_cache ? int(bare_U) + int(hsex_U) : int(op_X) + int(pc_X);
  if (n_U_RPQ > 0)
    arrays.push_back({"U(R)_PQ (lr_hf)", fmt::format("{}x({},{},{})", n_U_RPQ, nq, NP, NP), n_U_RPQ * aux4(1), true,
                      p.hf_U_cache && (p.hf_U_cache->U_bare_ready || p.hf_U_cache->U_hsex_ready) ? HELD : PERSIST});   // HELD: filled by an earlier phase
  const long rows = mem.response_slots;   // q rows of ΔΠ/ΔW
  if (mem.W_parent_elements > 0)
    arrays.push_back({"W irrep blocks (parent IBZ q)", "node-shared", double(mem.W_parent_elements), false, HELD});
  if (mem.W_full_slots > 0) {
    const long slots = mem.W_full_slots;
    arrays.push_back({"dW_full_wqPQ", fmt::format("({},{},{},{})",nwbh,slots,NP,NP),
                      double(nwbh)*slots*NP*NP, true, HELD, mem.q_node_factor});
    if (mem.W_full_two_legs)   // response stars at Q != 0, W_full(q+Q) of the slots too
      arrays.push_back({"dW_full_qpQ_wqPQ", fmt::format("({},{},{},{})",nwbh,slots,NP,NP),
                        double(nwbh)*slots*NP*NP, true, HELD, mem.q_node_factor});
    if (needs_dW && mem.w_blocks)   // lr_w_irrep_cache::rows: 0.20 to 0.32 of W_full in SiC and GaP runs, known only once it is built
      arrays.push_back({"W irrep blocks (at most)", mem.W_full_two_legs ? "2/3 of dW_full_wqPQ (two legs)" : "1/3 of dW_full_wqPQ",
                        (mem.W_full_two_legs ? 2.0 : 1.0) * double(nwbh)*slots*NP*NP / 3.0, true, PERSIST, mem.q_node_factor});
  }
  if (needs_dW) {
    const bool on_orbits = mem.packed_G_elements >= 0;
    auto G_shape = on_orbits ? "(t,s,R,G0 orbits) real" : shp5a(nth);
    double G_size = on_orbits ? 0.5 * double(mem.packed_G_elements) : aux5(nth);
    const double G_factor = on_orbits ? mem.orbit_node_factor : mem.t_node_factor;
    arrays.push_back({"dG_tsRPQ",      G_shape, G_size, true, PERSIST, G_factor});
    arrays.push_back({"dG_mtau_tsRPQ", G_shape, G_size, true, PERSIST, G_factor});
    if (on_stars) {
      const double dG_size = double(mem.packed_dG_elements);
      arrays.push_back({"ΔG^R caches (if they fit)", "2x(t,s,R,local columns)", 2.0 * dG_size, true, PERSIST,
                        mem.t_node_factor});
      caches_per_node_GiB = gib(2.0 * dG_size) / n_nodes * mem.t_node_factor;
    }
    if (mem.n_tr_reps > 0) {
      // tr_pairing: compact W_full(rep) and W_full(rep+Q) of the TR-pair representatives, next to the full W_full
      auto aux4r = [&](long n0) { return double(n0) * mem.n_tr_reps * NP * NP; };
      arrays.push_back({"_dW_slots_wqPQ (W(rep))", fmt::format("({},{},{},{})", nwbh, mem.n_tr_reps, NP, NP), aux4r(nwbh), true, PERSIST});
      if (!is_q_gamma())
        arrays.push_back({"_dW_full_qpQ (W(rep+Q))", fmt::format("({},{},{},{})", nwbh, mem.n_tr_reps, NP, NP), aux4r(nwbh), true, PERSIST});
    } else {
      if (mem.W_q_copy)
        arrays.push_back({"_dW_slots_wqPQ (W(q), one rank per matrix)", shp4a(nwbh), aux4(nwbh), true, PERSIST, mem.q_node_factor});
      if (!is_q_gamma() && !on_stars)
        arrays.push_back({"_dW_full_qpQ (W(q+Q))", shp4a(nwbh), aux4(nwbh), true, PERSIST, mem.q_node_factor});
    }
  }

  // Node planes of the W solve (lr_w_irrep_cache::omega_plane, tau_plane), one copy per node, persistent. Per node at
  // most: all τ of its q on the ω plane, and on several nodes all q on the τ plane of its share of the τ points
  const bool node_planes = needs_dW && on_stars && mem.w_blocks && mem.planes_nq_node > 0;
  if (node_planes)
    arrays.push_back({"node planes (W solve)",
                      fmt::format("({},{},{},{})+({},{},{},{})", mem.planes_nq_node, nwbh, NP, NP,
                                  mem.planes_nt_node > 0 ? mem.planes_nq : 0, mem.planes_nt_node, NP, NP),
                      double(mem.planes_nq_node * nwbh + mem.planes_nq * mem.planes_nt_node) * NP * NP, false, PERSIST});

  // --- Per-iteration transients, alive in one step only.
  //  Dyson : ΔG(iω)/ΔΣ(iω) and ΔG(τ) as lr_dyson hands it over, distributed until it is replicated into shared memory
  //  ΔΠ    : ΔΠ(τ) and the Π work buffers
  //  W     : two copies of ΔΠ/ΔW (the input of each transform is released before the next array is allocated) and on
  //          response stars the redistribute staging of up to two more; with the node planes only the tiles
  //  ΔΣ    : ΔW(τ) and the Σ work buffers
  arrays.push_back({"ΔG(iω) (lr_dyson)", shp5r(nw), resp5(nw), true, T_DYSON});
  if (any_Sigma)
    arrays.push_back({"ΔΣ(iω) (lr_dyson)", shp5r(nw), resp5(nw), true, T_DYSON});
  arrays.push_back({"ΔG(τ) pending (lr_dyson)", shp5r(nt), resp5(nt), true, T_DYSON});
  if (needs_dW) {
    auto response_shape = [&](long n) { return fmt::format("({},{},{},{})", n, rows, NP, NP); };
    auto response_size = [&](long n) { return double(n) * rows * NP * NP; };
    arrays.push_back({"ΔΠ(τ)", response_shape(nth), response_size(nth), true, T_PI, mem.t_node_factor});
    arrays.push_back({"ΔW(τ)", response_shape(nth), response_size(nth), true, T_SIGMA, mem.t_node_factor});
    if (mem.n_tr_reps > 0) {
      // Full ΔΠ/ΔW and its compact representatives coexist. Completion of
      // ΔΠ needs a transpose and its destination, plus up to one send and
      // one receive buffer of the same size in redistribute_alltoallv.
      // Expansion of ΔW uses at most as many partner rows as representatives.
      // These buffers are gone before the FT, so count the larger phase.
      const double plane = double(mem.n_tr_reps) * NP * NP;
      const auto shape = fmt::format("({},{},{},{})", nth, mem.n_tr_reps, NP, NP);
      arrays.push_back({"ΔΠ/ΔW(τ)", response_shape(nth), response_size(nth), true, T_W});
      arrays.push_back({"ΔΠ/ΔW reps (τ)", shape, nth * plane, true, T_W});
      // Square grids exchange the transposed tiles directly with their owners.
      auto [grid, block] = utils::lr_W_q_local_dist(_mpi->comm.size(), nth, NP, _mpi->ranks_per_node);
      const int n_buffers = grid[2] == grid[3] && block[2] == block[3] ? 2 : 4;
      const long pair_slices = n_buffers * nth;
      if (pair_slices >= nth + nwbh)
        arrays.push_back({"TR transpose + buffers", fmt::format("{}x{}", n_buffers, shape),
                          pair_slices * plane, true, T_W});
      else
        arrays.push_back({"FT buffers (τ, iω)", fmt::format("({}+{},{},{},{})", nth, nwbh, mem.n_tr_reps, NP, NP),
                          (nth + nwbh) * plane, true, T_W});
    } else if (node_planes) {
      arrays.push_back({"ΔΠ/ΔW tiles (τ)", response_shape(nth), response_size(nth), true, T_W, mem.t_node_factor});
    } else {
      const long n_tw = std::max(nth, nwbh);
      arrays.push_back({"ΔΠ/ΔW copies (τ, iω)", "2x" + response_shape(n_tw), 2 * response_size(n_tw), true, T_W, mem.q_node_factor});
      // the redistribute between the FT layout and the W layout: a send and a receive buffer, each at most the local block
      // and at most the chunk cap on every rank (every rank, so without the uneven-pool factor when the cap applies)
      if (mem.W_redistribute_staged)
        arrays.push_back({"W redistribute staging", "2x min(" + response_shape(n_tw) + ", cap per rank)",
                          2 * std::min(response_size(n_tw), staging_cap_elements), true, T_W,
                          response_size(n_tw) > staging_cap_elements ? 1.0 : mem.q_node_factor});
    }
  }
  // Π and Σ work buffers, nk·NP² arrays on each τ pool, and the Y and C arrays of the Σ projection to the band basis
  // (two_stage_a2p_t) on each rank. Without response stars they are allocated and freed in their step. With response stars Σ's
  // ΔΣ_PQ buffer, the projection arrays and the pair buffers are kept.
  if (any_Sigma) {
    auto [grid, block] = utils::lr_W_q_local_dist(_mpi->comm.size(), nth, NP, _mpi->ranks_per_node);
    const long n_pools = grid[0];
    auto push_workspaces = [&](const char* name, long n_arrays, lr_life_t life) {
      arrays.push_back({name, fmt::format("{}x({},{},{})x{} pools", n_arrays, nq, NP, NP, n_pools),
                        double(n_arrays) * n_pools * aux4(1), true, life});
    };
    if (on_stars) {   // Σ's ΔΣ at the representatives
      arrays.push_back({"ΔΣ_PQ (kept)", fmt::format("{}x({},{},{})x{} pools", ns, mem.n_resp, NP, NP, n_pools),
                        double(ns) * n_pools * mem.n_resp * NP * NP, true, PERSIST});
    } else {
      if (needs_dW) push_workspaces("Π work buffers", ns + 2, T_PI);                        // ΔG, FT buffer, ΔΠ(R)
      push_workspaces("Σ work buffers", needs_dW ? 2 * ns + 1 : 2 * ns, T_SIGMA);          // ΔG, ΔΣ, ΔW(R)
    }
    arrays.push_back({"Σ projection Y, C (a2p)", fmt::format("{:.3f} GiB x{} ranks", mem.a2p_bytes_per_rank * to_GiB, _mpi->comm.size()),
                      mem.a2p_bytes_per_rank / bytes_per * _mpi->comm.size(), true, on_stars ? PERSIST : T_SIGMA});
    // the buffers (R, local columns) of one τ on each rank, two of Π and two of Σ, and the messages of the mirror exchange:
    // pivot pairs, sent or received, for every output slot
    if (mem.packed_G_elements >= 0) {
      arrays.push_back({"pair buffers (Π, Σ)", fmt::format("4x(R,local columns)x{} pools", n_pools),
                        4.0 * n_pools * double(mem.packed_dG_elements) / double(nth * ns), true, PERSIST});
      const long slots = mem.n_resp + (needs_dW ? mem.n_q : 0);
      arrays.push_back({"mirror messages (Π, Σ)", fmt::format("{}x({},{})x{} pools", slots, NP, NP, n_pools),
                        double(n_pools) * slots * NP * NP, true, PERSIST});
    }
    if (on_stars)   // one (NP,NP) matrix per rank in Σ, and with the ΔW rung in Π
      arrays.push_back({"node slabs (Π, Σ)", fmt::format("{}x({},{})x{} ranks", needs_dW ? 2 : 1, NP, NP, _mpi->comm.size()),
                        (needs_dW ? 2.0 : 1.0) * NP * NP * _mpi->comm.size(), true, PERSIST});
  }

  if (mem.W_lending_elements > 0)
    arrays.push_back({"W lending (at most)", "received legs and guest ΔΠ, per node", double(mem.W_lending_elements), false, PERSIST});

  // Persistent totals and the busiest node's share of each step
  for (auto const& a : arrays) {
    const double g = gib(a.nelem);
    const double g_node = a.dist ? g / n_nodes * a.node_factor : g;
    if (a.life == HELD || a.life == PERSIST) {
      if (a.life == PERSIST) totals.later_per_node += g_node;
      (a.dist ? totals.dist : totals.shared) += g;
      if (a.dist) totals.dist_per_node += g_node;
    } else
      totals.step[a.life] += g_node;
  }
  if (p.hessian() && p.hessian_stationary) totals.step[T_HESS] += totals.step[T_DYSON];   // the evaluation runs Dyson solves
  totals.peak_step = std::max_element(totals.step.begin(), totals.step.end()) - totals.step.begin();
  totals.caches_per_node = caches_per_node_GiB;
  return totals;
}

void lr_driver::print_memory_estimate(lr_params const& p, lr_memory_sizes const& mem,
                                      std::vector<lr_phase> const& run_phases) {
  const lr_memory_totals totals = memory_totals(p, mem);
  // The names and lifetimes of the arrays, for the breakdown
  const std::array<const char*, N_LIFE> life_str = {"persistent, in use", "persistent", "Dyson step", "ΔΠ step", "W step",
                                                    "ΔΣ step", "hessian evaluation"};
  const long NP = mem.NP, nb = _nbnd;
  const int n_nodes = std::max(1, _mpi->internode_comm.size());
  const double to_GiB = 1.0 / (1024.0 * 1024.0 * 1024.0);
  auto gib = [&](double nelem) { return nelem * double(sizeof(ComplexType)) * to_GiB; };
  auto pad = [](std::string const& s, size_t w) {
    // Pad to a display width counting UTF-8 code points, not bytes, so rows with Δ/ω/Σ in the name line up with the ASCII ones
    size_t n = 0;
    for (unsigned char c : s) if ((c & 0xC0) != 0x80) ++n;
    return s + std::string(n < w ? w - n : 0, ' ');
  };

  // Level-2 breakdown (printed before the level-1 totals).
  app_log(2, "\n  LR memory estimate (arrays ~ nk·nt·n², n ∈ {{nbnd={}, NP={}}})", nb, NP);
  app_log(2, "  {}", std::string(94, '-'));
  app_log(2, "    {}{}{:>8s}   {}{}", pad("quantity", 26), pad("shape", 26), "GiB",
          pad("location", 14), "lifetime");
  for (auto const& a : totals.arrays)
    app_log(2, "    {}{}{:>8.3f}   {}{}", pad(a.name, 26), pad(a.shape, 26), gib(a.nelem),
            pad(a.dist ? "distributed" : "shared", 14), life_str[a.life]);
  app_log(2, "  {}", std::string(94, '-'));
  app_log(2, "    persistent shared:      {:9.3f} GiB/node  (replicated on each of {} node(s))",
          totals.shared, n_nodes);
  app_log(2, "    persistent distributed: {:9.3f} GiB/node  (busiest of {} node(s); {:.3f} GiB in total)",
          totals.dist_per_node, n_nodes, totals.dist);
  for (int i = PERSIST + 1; i < N_LIFE; ++i)
    if (totals.step[i] > 0.0)
      app_log(2, "    + {}{:9.3f} GiB/node{}", pad(std::string(life_str[i]) + ":", 22), totals.step[i],
              i == totals.peak_step ? "  <- peak" : "");
  if (mem.inner_hist.n_vec > 0)
    app_log(2, "    ({} vectors are allocated as the iteration proceeds: the row is the upper bound at capacity)",
            _gcr ? "GCR" : "DIIS");
  if (mem.q_node_factor > 1.0)
    app_log(2, "    (arrays distributed over q: busiest node holds {:.3f} of an even share)", mem.q_node_factor);
  if (mem.t_node_factor > 1.0)
    app_log(2, "    (arrays on the τ pools: busiest node holds {:.3f} of an even share)", mem.t_node_factor);

  // What the largest phase of the run lists beyond this one, with and without the ΔG^R caches (which are optional)
  double excess = 0.0, excess_no_caches = 0.0;
  _other_phases_bytes_per_rank = 0.0;
  for (size_t i = 0; i < run_phases.size(); ++i) {
    auto const& phase = run_phases[i];
    lr_memory_sizes m = memory_sizes(phase.params, phase.slots, NP);
    m.q_node_factor = mem.q_node_factor;
    if (!phase.slots.stars) m.t_node_factor = mem.t_node_factor;
    if (m.W_full_slots == 0) m.W_parent_elements = mem.W_parent_elements;   // the legs of the parent blocks
    m.W_q_copy = !m.stars && mem.W_q_copy;
    const lr_memory_totals other = memory_totals(phase.params, m);
    const double more = (other.peak() - other.caches_per_node) - (totals.peak() - totals.caches_per_node);
    if (i == 0) _other_phases_bytes_per_rank = std::max(0.0, more) / to_GiB / double(_mpi->node_comm.size());
    excess = std::max(excess, other.peak() - totals.peak());
    excess_no_caches = std::max(excess_no_caches, more);
  }
  if (!run_phases.empty())
    app_log(2, "    the largest of the {} phases of the run lists {:.3f} GiB/node more than this one ({:.3f} without the ΔG^R caches)",
            run_phases.size(), excess, excess_no_caches);

  app_log(1, "  Estimated LR memory (persistent): {:.3f} GiB/node", totals.persistent());
  app_log(1, "  Estimated LR memory (peak):       {:.3f} GiB/node", totals.peak() + excess);
  // What the table does not list (THC, the arrays of the caller, Python, libraries, MPI) is measured: peak = memory in use now + the
  // arrays allocated from here on
  std::array<double, 2> node = {0.0, -1e30};   // GiB in use on the busiest node; -(largest use that every node allows: RAM and limit of the job)
  if (_mpi->node_comm.root()) {
    const auto m = utils::read_proc_mem();
    const auto left = utils::node_memory_left();
    node[0] = double(m.mem_total_kb - m.mem_available_kb) * 1024.0 * to_GiB;
    node[1] = -(node[0] + std::min(left[0], left[1]) * to_GiB);
  }
  _mpi->comm.all_reduce_in_place_n(node.data(), 2, mpi3::max<>{});
  const double needed = totals.later_per_node + totals.step[totals.peak_step] + excess, peak = node[0] + needed;
  const double peak_no_caches = node[0] + totals.later_per_node + totals.step[totals.peak_step] + excess_no_caches - totals.caches_per_node;
  app_log(1, "  Peak with the unlisted memory included:  {:.1f} GiB/node = {:.1f} in use now (measured) + {:.1f} allocated later; the node allows {:.1f}",
          peak, node[0], needed, -node[1]);
  if (totals.caches_per_node > 0.0)
    app_log(1, "  Without the ΔG^R caches, which are allocated only if they fit:  {:.1f} GiB/node", peak_no_caches);
  if (peak_no_caches > -node[1])
    app_warning("LR memory: the estimated peak of {:.1f} GiB/node is above the {:.1f} GiB that the node allows (RAM, memory limit of the job). Use more nodes.",
                peak_no_caches, -node[1]);
  app_log(2, "");
}

lr_hist_t lr_driver::history_sizes(lr_params const& p) {
  lr_kernel_spec const& K = p.kernel;
  const bool qp = p.qp_static != nullptr;
  const long n_Sigma = (K.has_sigma() && !qp) ? 1 : 0;
  lr_hist_t h;
  if (K.empty()) return h;   // no iteration, so no accelerator
  if (p.iter_params.alg == "GCR") {
    // 2M basis vectors plus x, r and the per-step g, y.
    h.depth = static_cast<long>(gcr_capacity(p));
    h.n_vec = 2 * h.depth + 4;
    h.n_F = 1;
    h.n_Sigma = n_Sigma;
  } else if (p.iter_params.alg == "DIIS" && p.iter_params.max_subsp_size >= diis_min_subsp) {
    // DIIS stores max_subsp entries, each a trial vector AND its residual, plus the
    // residual _res_vec filled before each push.
    h.depth = static_cast<long>(p.iter_params.max_subsp_size);
    h.n_vec = 2 * h.depth + 1;
    h.n_F = qp ? 2 : 1;   // ΔF (+ the static ΔV_QPGW in qp mode)
    h.n_Sigma = n_Sigma;
  }
  return h;
}

size_t lr_driver::gcr_capacity(lr_params const& p) {
  // Capacity 0 = default: a ΔF-only pair is tiny, so keep many; with a Σ every pair costs a ΔΣ, as one DIIS depth unit does.
  if (p.iter_params.max_subsp_size != 0) return p.iter_params.max_subsp_size;
  return (p.kernel.has_sigma() && p.qp_static == nullptr) ? 10 : 50;
}

double lr_driver::a2p_bytes(long n_resp, long Np) const {
  // Y: (k, s, P_loc, b); C: the k chunk (s, k, a, b) of the rank's P row. The last P tile takes the remainder
  const auto grid = std::get<0>(utils::lr_W_q_local_dist(_mpi->comm.size(), (_nts + 1) / 2, Np, _mpi->ranks_per_node));
  const long NP_loc = Np - (grid[2] - 1) * (Np / grid[2]), nk_C = (n_resp + grid[3] - 1) / grid[3];
  return double(_ns) * _nbnd * (n_resp * NP_loc + nk_C * _nbnd) * sizeof(ComplexType);
}

lr_memory_sizes lr_driver::memory_sizes(lr_params const& p, lr_slot_sizes const& slots, long NP) const {
  lr_kernel_spec const& K = p.kernel;
  const long nth = (_nts + 1) / 2, nwbh = (_dyson.FT()->nw_b() + 1) / 2;
  const bool field_G = slots.stars && K.sigma_G_dW;   // true: compact G^R pair (lr_setup)
  lr_memory_sizes m;
  m.NP = NP;
  m.nk_G = p.ibz_G_map ? p.ibz_G_map->nk_ibz : _nkpts;
  m.stars = slots.stars;
  m.w_blocks = slots.w_blocks;
  m.n_resp = slots.n_k;
  m.n_q = slots.n_q;
  if (K.has_sigma()) m.a2p_bytes_per_rank = a2p_bytes(slots.n_k, NP);
  m.inner_hist = history_sizes(p);
  if (p.tr_pairing && K.sigma_G_dW) m.n_tr_reps = utils::make_tr_pair_map(_MF->kpts_crystal(), _lr_dyson.q_vec()).reps.size();
  if (field_G) {
    m.packed_G_elements = nth * _ns * _nkpts * slots.orbit_columns;
    m.packed_dG_elements = nth * _ns * _nkpts * slots.pair_columns;
  }
  // as in lr_setup: ΔΠ/ΔW on the q representatives only in the field layout of full GW
  m.response_slots = field_G && K.sigma_dG_W && !p.embedding ? slots.n_q : _nkpts;
  if (K.has_sigma()) m.W_tR_elements = nth * _nkpts * (slots.stars ? slots.orbit_columns : NP * NP);
  // true: the legs of this set are read from the parent blocks (star_W_builder::pack), no W_full
  const bool parent_legs = slots.stars && slots.w_blocks && _mpi->comm.size() <= nwbh * slots.n_q;
  if (K.sigma_G_dW && !parent_legs) m.W_full_slots = slots.n_q;
  m.W_full_two_legs = m.W_full_slots > 0 && slots.stars && !_lr_dyson.is_q_gamma();
  // node planes as star_W_builder::pack and lr_w_irrep_cache::frequency_buffer choose them
  const long nodes = _mpi->internode_comm.size(), nq_node = (slots.n_q + nodes - 1) / nodes;
  if (K.sigma_G_dW && slots.stars && slots.w_blocks && _mpi->ranks_per_node > 0 &&
      solvers::lr_w_irrep_cache::frequency_layout(_mpi->comm.size(), nwbh, slots.n_q) && nq_node < _mpi->ranks_per_node) {
    m.planes_nq = slots.n_q;
    m.planes_nq_node = nq_node;
    m.planes_nt_node = nodes > 1 ? (nth + nodes - 1) / nodes : 0;
  }
  m.W_redistribute_staged = slots.stars && slots.w_blocks &&
      solvers::lr_scr_coulomb_t::w_blocks_need_own_layout(_mpi->comm.size(), nwbh, slots.n_q);
  // W lending on the frequency layout of the block cache: at most max_node_bytes (and all the matrices) of legs and as much of guest ΔΠ on
  // a node. The legs of response stars are read from the parent blocks, and the guests of the node planes work in place.
  const long n_dyson = slots.stars ? slots.n_q : (m.n_tr_reps > 0 ? m.n_tr_reps : _nkpts);   // q slots of the W Dyson
  if (K.sigma_G_dW && slots.w_blocks && solvers::lr_w_irrep_cache::frequency_layout(_mpi->comm.size(), nwbh, n_dyson) &&
      (slots.stars || solvers::lr_scr_coulomb_t::w_blocks_need_own_layout(_mpi->comm.size(), nwbh, n_dyson))) {
    const long matrices = nwbh * n_dyson * NP * NP, cap = solvers::lr_w_irrep_cache{}.max_node_bytes / long(sizeof(ComplexType));
    const long legs = slots.stars ? 0 : std::min(cap, (_lr_dyson.is_q_gamma() ? 1 : 2) * matrices);
    const long guests = m.planes_nq > 0 ? 0 : std::min(cap, matrices);
    m.W_lending_elements = legs + guests;
  }
  if (slots.stars) {
    m.t_node_factor = slots.t_node_factor;
    m.orbit_node_factor = slots.orbit_node_factor;
  }
  return m;
}

std::pair<long, double> star_pair_columns(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                          std::vector<utils::symm_op> const& operations, long nt_f, bool mirrored) {
  auto& mf = *thc.MF();
  pivot_symmetry_t piv;
  piv.pivots = nda::array<long, 1>(thc.ri());
  piv.mesh = nda::array<long, 1>(thc.rho_g().mesh());
  piv.op_perm = detail::pivot_permutations(operations, piv.pivots, piv.mesh, detail::sorted_pivot_list(piv.pivots));
  const long nh = (nt_f + 1) / 2;
  auto const tile = response_stars_W_tile(mpi.comm.size(), mpi.comm.rank(), mpi.ranks_per_node, nh, mf.nkpts(), thc.Np());
  const long local = tile.shape[0] * long(make_pair_orbit_maps(
      piv, operations, nda::array<double, 2>::zeros({1, 3}), mf.kp_grid(), tile.origin[2], tile.shape[2], tile.origin[3],
      tile.shape[3], mirrored ? mirror_pair_mask(piv.op_perm, tile.origin[2], tile.shape[2], tile.origin[3], tile.shape[3])
                              : nda::array<bool, 2>{},
      /*local_orbits=*/true).reps.size());
  // every τ pool holds all (P,Q) tiles
  const long total = mpi.comm.all_reduce_value(local, std::plus<>{});
  const long node = mpi.node_comm.all_reduce_value(local, std::plus<>{});
  return {total / nh, double(mpi.comm.all_reduce_value(node, mpi3::max<>{})) * mpi.internode_comm.size() / double(total)};
}

lr_slot_sizes star_slot_sizes(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                              std::vector<utils::symm_op> const& operations,
                              std::optional<std::pair<long, double>> const& orbit_columns, std::array<double, 3> const& Q,
                              long nt_f) {
  auto& mf = *thc.MF();
  const nda::array<double, 2> kpts(mf.kpts_crystal());
  lr_slot_sizes slots;
  slots.stars = true;
  // 1. Representatives of the k and q meshes (response_stars::k, ::q)
  slots.n_k = long(mesh_stars(kpts, operations, Q).representatives.size());
  slots.n_q = long(mesh_stars(qpts_to_crystal(mf, mf.Qpts()), operations, Q).representatives.size());
  if (!orbit_columns) return slots;
  // 2. The pivot-pair columns of W(t,R): the local orbits under H (ΔG^R, pair buffers) and under G0 (W(t,R), G^R pair)
  std::tie(slots.pair_columns, slots.t_node_factor) = star_pair_columns(mpi, thc, operations, nt_f, /*mirrored=*/true);
  std::tie(slots.orbit_columns, slots.orbit_node_factor) = *orbit_columns;
  return slots;
}

void lr_driver::print_distribution_summary(long NP, bool any_Sigma, bool needs_dW, long nq_W, long n_resp_k) {
  const long nproc = _mpi->comm.size();
  const long nw   = _dyson.FT()->nw_f();
  const long nwb  = _dyson.FT()->nw_b();
  const long nwbh = (nwb % 2 == 0) ? nwb / 2 : nwb / 2 + 1;
  const long nth  = (_nts % 2 == 0) ? _nts / 2 : _nts / 2 + 1;
  const long nkr  = (n_resp_k > 0) ? n_resp_k : _nkpts_ibz;

  // Aux τ-dist (q-local) grid — the same helper the allocators use.
  auto [tau_pg, tau_bs] = utils::lr_W_q_local_dist(nproc, nth, NP, _mpi->ranks_per_node);
  (void)tau_bs;
  if (_mpi->ranks_per_node < 0)  // ranks of a node are not consecutive world ranks
    app_log(1, "MPI ranks are not node-contiguous (e.g. --map-by node): node-local pools and lifts are disabled; "
               "launch with the default mapping or --map-by core");

  auto pg4 = [](const std::array<long,4>& g, const char* ax) {
    return fmt::format("{}=({},{},{},{})", ax, g[0], g[1], g[2], g[3]); };
  auto pg5 = [](const std::array<long,5>& g, const char* ax) {
    return fmt::format("{}=({},{},{},{},{})", ax, g[0], g[1], g[2], g[3], g[4]); };

  app_log(2, "\n  LR distribution patterns (nproc = {}):", nproc);
  app_log(2, "  {}", std::string(72, '-'));
  app_log(2, "    {:<22s}{:<30s}{}", "pattern", "pgrid", "arrays");

  // Aux τ-dist (q-local) — present whenever a W self-energy is active.
  if (any_Sigma) {
    const char* arrs = needs_dW ? "dW_tRPQ, dG_tsRPQ, dG_mtau, ΔΠ/ΔW" : "dW_tRPQ";
    app_log(2, "    {:<22s}{:<30s}{}", "aux τ-dist (q-local)",
            pg4(tau_pg, "(t,q,P,Q)"), arrs);
  }
  // Aux q-dist (ω-side) — only the full-GW W Dyson pipeline. One row: the FT
  // staging buffers and W(iω) share a distribution, which is what lets both
  // transforms fuse. The (P, Q) block is reported because it is the SLATE tile the
  // ω-side Dyson runs on.
  if (needs_dW) {
    auto [w_pg, w_bs] = solvers::scr_coulomb_fourier_t::ft_buffer_dist(nproc, {nwbh, nq_W, NP, NP});
    const char* arrs = is_q_gamma() ? "FT staging buffers, dW_full_wqPQ"
                                    : "FT staging buffers, dW_full_wqPQ, _dW_full_qpQ";
    app_log(2, "    {:<22s}{:<30s}{}", "aux q-dist (ω-side)",
            pg4(w_pg, "(w,q,P,Q)"),
            fmt::format("{}; (P,Q) block {}x{}", arrs, w_bs[2], w_bs[3]));
  }

  // Band-basis Dyson grids, from the helpers solve_lr_dyson_impl allocates with.
  auto [dyw_pg, dyw_bs] = lr_dyson_omega_pgrid(nproc, nw, nkr, _nbnd);
  (void)dyw_bs;
  auto dyt_pg = lr_dyson_tau_pgrid(nproc, nkr);
  app_log(2, "    {:<22s}{:<30s}{}", "band Dyson(ω)",
          pg5(dyw_pg, "(w,s,k,i,j)"),
          any_Sigma ? "ΔG(iω), ΔΣ(iω)" : "ΔG(iω)");
  app_log(2, "    {:<22s}{:<30s}{}", "band Dyson(τ)",
          pg5(dyt_pg, "(·,·,k,i,j)"), "ΔG(τ) (+ redistribute tmp)");
  app_log(2, "  {}", std::string(72, '-'));
  app_log(2, "    (aux & band arrays are distributed over comm; "
             "shared arrays are node-replicated)\n");
}


void lr_driver::print_setup_timers() {
  app_log(2, "\n  LR_DRIVER_SETUP timers");
  app_log(2, "  -----------------------");
  // G(τ) fit and the pre-setup (pair-orbit map, memory estimate) run before the LR Driver Setup clock starts
  app_log(2, "    G(τ) fit of G(iω):          {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DRIVER_SETUP_G_TAU"), _Timer.number_of_calls("LR_DRIVER_SETUP_G_TAU"));
  app_log(2, "    Pair orbits, memory est.:   {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DRIVER_PRESETUP"), _Timer.number_of_calls("LR_DRIVER_PRESETUP"));
  app_log(2, "    LR Driver Setup:            {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DRIVER_SETUP"), _Timer.number_of_calls("LR_DRIVER_SETUP"));
  app_log(2, "      - W_full operands:        {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DRIVER_SETUP_W"), _Timer.number_of_calls("LR_DRIVER_SETUP_W"));
  app_log(2, "      - G^R pair precompute:    {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DRIVER_SETUP_G_R"), _Timer.number_of_calls("LR_DRIVER_SETUP_G_R"));
  app_log(2, "      - Δμ response precompute: {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DRIVER_SETUP_DELTAMU"), _Timer.number_of_calls("LR_DRIVER_SETUP_DELTAMU"));
  app_log(2, "      - Alloc:                  {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DRIVER_SETUP_ALLOC"), _Timer.number_of_calls("LR_DRIVER_SETUP_ALLOC"));
  app_log(2, "      - Build IBC (DeltaX):     {0:8.3f} sec  {1:4d} calls\n", _Timer.elapsed("LR_DRIVER_SETUP_IBC"), _Timer.number_of_calls("LR_DRIVER_SETUP_IBC"));
}



void lr_driver::print_timers(solvers::lr_rpa_pi* pi_solver,
                             solvers::lr_scr_coulomb_t* scr_solver,
                             solvers::lr_gw* gw_solver,
                             solvers::lr_gw* gw_solver_term2) {
  // Driver totals in execution order, each followed by the corresponding
  // solver's subclocks (deeper indent). Solver pointers may be null when the
  // step was not active; subclocks are then skipped.
  //
  // The report has the same shape for every kernel: every line sums over the
  // instances a step uses (the preconditioner's lr_hf, split-output's second
  // lr_gw). Lines a given run never exercises print as 0.000 sec / 0 calls rather
  // than disappearing, so two runs' reports stay directly comparable line by line.
  const std::string sub_indent = "        ";
  app_log(2, "\n  LR_DRIVER timers");
  app_log(2, "  -----------------");
  // The setup is a sibling of the SCF loop, not a part of it, paid once for all
  // perturbations; every other clock accumulates over the perturbations solved
  // so far.
  app_log(2, "    LR Driver Setup (once):     {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DRIVER_SETUP"), _Timer.number_of_calls("LR_DRIVER_SETUP"));
  app_log(2, "    Final kernel call (stationary hessian, outside Total LR SCF): {0:8.3f} sec  {1:4d} calls",
          _Timer.elapsed("LR_FINAL_KERNEL"), _Timer.number_of_calls("LR_FINAL_KERNEL"));
  app_log(2, "    LR reset (per solve):       {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_RESET"), _Timer.number_of_calls("LR_RESET"));
  app_log(2, "    Total LR SCF:               {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_SCF"), _Timer.number_of_calls("LR_SCF"));
  app_log(2, "      - LR Dyson (total):       {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DYSON"), _Timer.number_of_calls("LR_DYSON"));
  _lr_dyson.print_subclocks(2, sub_indent);
  app_log(2, "      - LR HF (total):          {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_HF"), _Timer.number_of_calls("LR_HF"));
  if (_lr_hf or _lr_hf_pc)
    solvers::lr_hf::print_subclocks_all(2, sub_indent, {_lr_hf.get(), _lr_hf_pc.get()});
  app_log(2, "      - LR GW Pi (total):       {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_GW_PI"), _Timer.number_of_calls("LR_GW_PI"));
  if (pi_solver) pi_solver->print_subclocks(2, sub_indent);
  app_log(2, "{0}  - wait for the slowest pool:  {1:8.3f} sec  {2:4d} calls", sub_indent, _Timer.elapsed("LR_GW_PI_WAIT"),
          _Timer.number_of_calls("LR_GW_PI_WAIT"));
  app_log(2, "      - LR GW W (total):        {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_GW_W"), _Timer.number_of_calls("LR_GW_W"));
  if (scr_solver) scr_solver->print_subclocks(2, sub_indent);
  app_log(2, "      - LR GW Sigma (total):    {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_GW_SIGMA"), _Timer.number_of_calls("LR_GW_SIGMA"));
  app_log(2, "{0}  - little-group average:      {1:8.3f} sec  {2:4d} calls", sub_indent, _Timer.elapsed("LR_GW_SIGMA_LITTLE_GROUP"),
          _Timer.number_of_calls("LR_GW_SIGMA_LITTLE_GROUP"));
  // Summed over both Σ evaluators.
  if (gw_solver or gw_solver_term2)
    solvers::lr_gw::print_subclocks_all(2, sub_indent, {gw_solver, gw_solver_term2});
  app_log(2, "      - LR qpGW static (total): {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_QPGW_STATIC"), _Timer.number_of_calls("LR_QPGW_STATIC"));
  // Only the GCR or damping step is timed by LR_ITER_ALG. The preconditioner
  // also supplies the initial guess before the loop, included only in its own total.
  app_log(2, "      - LR Iter Alg (total):    {0:8.3f} sec  {1:4d} calls",
          _Timer.elapsed("LR_ITER_ALG") - _Timer.elapsed("LR_PRECOND"),
          _Timer.number_of_calls("LR_ITER_ALG"));
  app_log(2, "      - LR Precond (total):     {0:8.3f} sec  {1:4d} calls  "
             "(its Dyson/HF counted above)",
          _Timer.elapsed("LR_PRECOND_START") + _Timer.elapsed("LR_PRECOND"),
          _Timer.number_of_calls("LR_PRECOND_START") + _Timer.number_of_calls("LR_PRECOND"));
  app_log(2, "      - LR Save (prev arrays):  {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_SAVE"), _Timer.number_of_calls("LR_SAVE"));
  app_log(2, "      - LR Convergence (norms): {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_CONVERGENCE"), _Timer.number_of_calls("LR_CONVERGENCE"));
  // Total LR SCF minus the totals above (negative if some of them overlap)
  const double listed = _Timer.elapsed("LR_DYSON") + _Timer.elapsed("LR_HF") + _Timer.elapsed("LR_GW_PI") +
                        _Timer.elapsed("LR_GW_W") + _Timer.elapsed("LR_GW_SIGMA") + _Timer.elapsed("LR_QPGW_STATIC") +
                        _Timer.elapsed("LR_ITER_ALG") + _Timer.elapsed("LR_PRECOND_START") + _Timer.elapsed("LR_SAVE") +
                        _Timer.elapsed("LR_CONVERGENCE");
  app_log(2, "      - other (Total LR SCF - above): {0:8.3f} sec", _Timer.elapsed("LR_SCF") - listed);
  app_log(2, "");
  // Times of the τ pools and their hosts
  if (_lr_scr) _lr_scr->print_pool_times(_mpi->comm);
  if (pi_solver) pi_solver->print_pool_times(_mpi->comm);
  if (gw_solver or gw_solver_term2) solvers::lr_gw::print_pool_times(_mpi->comm, {gw_solver, gw_solver_term2});
  if (_little_group_defect > 0.0)
    app_log(2, "response stars: largest little-group-breaking share removed from dF, dSigma = {:.3e}", _little_group_defect);
  if (_little_group_defect > 1e-6)
    app_log(1, "  [WARNING] response stars: a share {:.3e} of dF or dSigma broke the little group of k and was removed. Numerical error is of the "
               "order 1e-9 or less: a term of the kernel may break the symmetry.", _little_group_defect);
  // The hessian clocks are reported by lr_hessian_t::print_timers.
}


} // namespace methods
