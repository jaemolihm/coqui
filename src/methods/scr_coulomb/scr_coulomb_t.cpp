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


#include <unordered_set>
#include "methods/ERI/thc_reader_t.hpp"
#include "methods/ERI/thc_dZ_layout.hpp"
#include "methods/scr_coulomb/wq_tail_balance.hpp"
#include "methods/scr_coulomb/wq_weighted_balance.hpp"
#include <climits>
#include <set>
#include "methods/HF/thc_solver_comm.hpp"
#include "methods/GW/g0_div_utils.hpp"
#include "methods/scr_coulomb/screened_head.hpp"
#include "utilities/proc_meminfo.hpp"
#include <sys/statvfs.h>
#include "scr_coulomb_t.h"
#include "rpa_pi.icc"
#include "edmft_pi.icc"

namespace methods {
namespace solvers {

  namespace {
    /// Load of the ranks of comm after a W Dyson step: matrices solved (n) and seconds in the solves (t), as max/mean/min over the
    /// ranks. Collective; called by dyson_W_in_place and dyson_W_tau_irreps for the log.
    struct rank_load_t { double n_max, n_mean, t_min, t_mean, t_max; };
    rank_load_t rank_load(auto& comm, long n, double t) {
      // 1. one max and one sum reduction: (max n, max t, -min t) and (sum n, sum t)
      std::array<double, 3> mx = {double(n), t, -t};
      std::array<double, 2> sm = {double(n), t};
      comm.all_reduce_in_place_n(mx.data(), mx.size(), boost::mpi3::max<>{});
      comm.all_reduce_in_place_n(sm.data(), sm.size(), std::plus<>{});
      return {mx[0], sm[0] / comm.size(), -mx[2], sm[1] / comm.size(), mx[1]};
    }
  }

  std::string scr_coulomb_t::pivot_permutation_ineligibility(mf::MF const& mf, bool dZ_incore, bool dump_w_to_h5) {
    // 1. the fast symmetry path is written for a spin-unpolarized scalar mean field (the time-reversal law of Pi, Z and W is used), and it
    //    keeps W(tau) as the selected block pairs of the unordered pair orbits only
    if (mf.nspin() != 1 or mf.npol() != 1) return fmt::format("nspin = {}, npol = {} (only nspin = npol = 1)", mf.nspin(), mf.npol());
    if (dump_w_to_h5) return "dump_w_to_h5 (the dense W tile is not stored)";
    // 2. the irrep-block W Dyson step needs Z of all q in core
    if (not dZ_incore) return "the THC Coulomb kernel is not in core";
    return "";
  }

  bool scr_coulomb_t::closed_blocks_fit_grid(long nproc, long n_closed_blocks) {
    auto [pgrid, bsize] = Pi_tau_perm_proc_grid(nproc);
    return n_closed_blocks >= std::max(pgrid[2], pgrid[3]);
  }

  void scr_coulomb_t::check_closed_blocks_fit_grid(long nproc, long n_closed_blocks) {
    auto [pgrid, bsize] = Pi_tau_perm_proc_grid(nproc);
    utils::check(closed_blocks_fit_grid(nproc, n_closed_blocks),
                 "pivot_permutation: the THC has {} closed pivot blocks, but the (P, Q) grid of {} ranks is {} x {} and needs at least {} blocks per axis. "
                 "Use a rank count whose most-square grid has at most {} ranks per axis.",
                 n_closed_blocks, nproc, pgrid[2], pgrid[3], std::max(pgrid[2], pgrid[3]), n_closed_blocks);
  }

  bool scr_coulomb_t::fits_in_node_memory(utils::mpi_context_t<mpi3::communicator>& mpi, double cache_bytes_per_rank,
                                          double other_bytes_per_rank, std::string const& what, std::string const& otherwise,
                                          double shm_bytes_per_rank) {
    // 1. bytes of the cache, of the other arrays and of the /dev/shm part per node; on the node root the free memory, the room below the
    //    memory limit of the job and the free /dev/shm
    std::array<double, 3> bytes_node = {cache_bytes_per_rank, other_bytes_per_rank, shm_bytes_per_rank};
    std::array<double, 3> free_node = {0.0, 0.0, 0.0};
    mpi.node_comm.all_reduce_in_place_n(bytes_node.data(), 3, std::plus<>{});
    if (mpi.node_comm.root()) {
      auto left = utils::node_memory_left();
      struct statvfs vfs;
      free_node = {left[0], left[1], ::statvfs("/dev/shm", &vfs) == 0 ? double(vfs.f_bavail) * double(vfs.f_frsize) : 0.0};
    }
    mpi.node_comm.broadcast_n(free_node.data(), 3, 0);
    const double avail_node = std::min(free_node[0], free_node[1]);
    // 2. the cache fits if it and the other arrays alive with it fit in the memory left, and its /dev/shm part in the free /dev/shm,
    //    of every node; all ranks take the same decision
    int fits = (bytes_node[0] + bytes_node[1] <= avail_node && bytes_node[2] <= free_node[2]) ? 1 : 0;   // true if every node has room
    mpi.comm.all_reduce_in_place_n(&fits, 1, boost::mpi3::min<>{});
    const std::string limit = std::isfinite(free_node[1]) ? fmt::format("{:.1f} GB below the memory limit of the job", free_node[1] / 1e9) : "no memory limit";
    app_log(2, "    - {}: {:.1f} GB on this node ({:.1f} GB in /dev/shm, {:.1f} GB free there), {:.1f} GB for the other arrays alive with it, "
               "{:.1f} GB free memory, {} (rank 0's node): {}",
            what, bytes_node[0] / 1e9, bytes_node[2] / 1e9, free_node[2] / 1e9, bytes_node[1] / 1e9, free_node[0] / 1e9,
            limit, fits ? "cached" : fmt::format("not cached ({})", otherwise));
    return fits == 1;
  }

  scr_coulomb_t::scr_coulomb_t(const imag_axes_ft::IAFT *ft,
                               std::string screen_type,
                               std::string div,
                               bool pivot_permutation):
    _ft(ft), _screen_type(screen_type),
    _div_treatment(div), _pivot_permutation(pivot_permutation),
    _Timer(), _scr_fourier(ft) {

    const std::unordered_set<std::string> valid_pi_scheme = {
        "rpa", "rpa_r", "rpa_k",
        "crpa", "crpa_ks", "crpa_vasp",
        "gw_edmft", "gw_edmft_density",
        "gw_edmft_rpa", "gw_edmft_rpa_density",
        "gw_edmft_zero_pi_imp", "gw_edmft_zero_pi_imp_density",
        "crpa_edmft", "crpa_edmft_density"
    };
    utils::check(valid_pi_scheme.find(_screen_type)!=valid_pi_scheme.end(),
                 "scr_coulomb_t: unknown type of polarizability.");
    utils::check(not _pivot_permutation or _screen_type == "rpa" or _screen_type.starts_with("gw_edmft"),
                 "scr_coulomb_t: pivot_permutation requires screen_type = \"rpa\" or \"gw_edmft*\" (got \"{}\").", _screen_type);

    // Check if tau_mesh is symmetric w.r.t. beta/2
    auto tau_mesh = _ft->tau_mesh();
    long nts = tau_mesh.shape(0);
    for (size_t it = 0; it < nts; ++it) {
      size_t imt = nts - it - 1;
      double diff = std::abs(tau_mesh(it)) - std::abs(tau_mesh(imt));
      utils::check(diff <= 1e-6, "scr_coulomb_t: IAFT grid is not compatible with particle-hole symmetry. {}, {}",
                   tau_mesh(it), tau_mesh(imt));
    }
  }

  void scr_coulomb_t::update_w(MBState &mb_state, THC_ERI auto &thc, long h5_iter) {
    using math::nda::make_distributed_array;
    using math::shm::make_shared_array;

    // http://patorjk.com/software/taag/#p=display&f=Calvin%20S&t=COQUI%20screened%20coulomb
    app_log(2, "╔═╗╔═╗╔═╗ ╦ ╦╦  ┌─┐┌─┐┬─┐┌─┐┌─┐┌┐┌┌─┐┌┬┐  ┌─┐┌─┐┬ ┬┬  ┌─┐┌┬┐┌┐ \n"
               "║  ║ ║║═╬╗║ ║║  └─┐│  ├┬┘├┤ ├┤ │││├┤  ││  │  │ ││ ││  │ ││││├┴┐\n"
               "╚═╝╚═╝╚═╝╚╚═╝╩  └─┘└─┘┴└─└─┘└─┘┘└┘└─┘─┴┘  └─┘└─┘└─┘┴─┘└─┘┴ ┴└─┘\n");
    app_log(2, "  Screening type                = {}\n"
               "  Number of bands               = {}\n"
               "  Number of THC auxiliary basis = {}\n"
               "  K-points                      = {} total, {} in the IBZ\n"
               "  Divergent treatment at q->0   = {}\n",
            _screen_type, thc.MF()->nbnd(), thc.Np(),
            thc.MF()->nkpts(), thc.MF()->nkpts_ibz(),
          _div_treatment);
    _ft->metadata_log(2);

    utils::check(thc.mpi() == mb_state.mpi,
                 "scr_coulomb_t::update_w: THC_ERI and MBState should have the same MPI context.");

    if (_screen_type.find("edmft") != std::string::npos) {
      if (!mb_state.sPi_imp_wabcd or !mb_state.sPi_dc_wabcd) {
        if (mb_state.read_local_polarizabilities()) {
          app_log(1, "scr_coulomb_t::update_w: "
                     "No local polarizabilities found in MBState \n"
                     "-> reading from checkpoint file.\n");
        } else {
          app_log(1, "scr_coulomb_t::update_w: "
                     "No local polarizabilities found in MBState or checkpoint file \n"
                     "-> Setting to zero.\n");
        }
      }
    }
    auto dPi_tqPQ = eval_Pi_qdep(mb_state, thc);

    // evaluate screened interaction (dW_tqPQ) and reset polarizability (dPi_tqPQ)
    // a) dPi_tqPQ is reset during dyson_W_from_Pi_tau()
    // b) pgrid and bsize of dW_tqPQ are forced to be the same as in dPi_tqPQ
    auto dW_tqPQ = dyson_W_from_Pi_tau<false>(dPi_tqPQ, thc, true);
    // W(tau) of the tau-side irrep-block Dyson step holds the selected block pairs of the unordered pair orbits only: the head
    // takes their weights (dyson_W_tau_irreps has set the selection of the tile cache)
    pair_orbit_selection_t const* sel = w_tau_pair_selection();
    mb_state.screened_head.reset();
    nda::array<ComplexType, 2> eps_inv_head_q;
    nda::array<ComplexType, 1> eps_inv_head;
    if (_screened_head) {
      // q = 0 term of the screened head ("yukawa"), D = F w w^H - M h h^H: F from eps^-1 on the mesh; F (w w^H - h h^H)
      // is added to W(q=0) and (F - M) h h^H is left to the head eps^-1 - 1 of the self-energy
      // 1. eps^-1(q) of the mesh, from W before anything is added
      eps_inv_head_q = div_utils::eval_eps_inv_q(dW_tqPQ, thc, *thc.MF(), nullptr, sel);
      long nw = _screened_head->a_0_w.size(), nt = eps_inv_head_q.shape(0);
      nda::array<ComplexType, 2> eps_inv_wq(nw, eps_inv_head_q.shape(1));
      _ft->tau_to_w_PHsym(eps_inv_head_q, eps_inv_wq);
      // 2. eps_inf and F, then the part in W
      eval_screened_head_factor(*_screened_head, eps_inv_wq, *thc.MF(), *_ft, _div_treatment);
      add_screened_head(dW_tqPQ, *_screened_head, thc, *_ft, sel);
      mb_state.screened_head = _screened_head;
      // 3. head of eps^-1 - 1 at q = 0 as the mesh sum sees it: F / M - 1
      nda::array<ComplexType, 2> head_w(nw, 1), head_t(nt, 1);
      head_w(nda::range::all, 0) = screened_eps_inv_head_w(*_screened_head, thc.MF()->madelung());
      _ft->w_to_tau_PHsym(head_w, head_t);
      eps_inv_head = head_t(nda::range::all, 0);
    } else {
      // head of eps^-1 - 1 at q = 0 from the extrapolation of div_treatment
      std::tie(eps_inv_head_q, eps_inv_head) =
          div_utils::eps_inv_head_t(dW_tqPQ, thc, *thc.MF(), _ft, _div_treatment, false, nullptr, sel);
    }
    mb_state.eps_inv_head = eps_inv_head;

    mb_state.dW_tqPQ.emplace(std::move(dW_tqPQ));
    mb_state.dW_unordered_pair_orbits = sel != nullptr;

    mb_state.screen_type = _screen_type;

    if (h5_iter>=0) {
      dump_eps_inv_head(eps_inv_head_q, eps_inv_head,
                        mb_state.coqui_prefix, h5_iter,
                        thc.mpi()->comm, *thc.MF(), _screened_head);
    }

    print_timers();
  }

  void scr_coulomb_t::print_timers(int level) {
    auto pi = [&](std::string const& n) { return _Timer.has(n) ? _Timer.elapsed(n) : 0.0; };
    auto& ft = _scr_fourier.timer();
    auto fw = [&](std::string const& n) { return ft.has(n) ? ft.elapsed(n) : 0.0; };

    app_log(level, "\n  SCR-COULOMB (RPA Pi + W) timers");
    app_log(level, "  -------------------------------");
    if (pi("EVALUATE_PI_R") > 0.0) {
      app_log(level, "    Evaluate Pi (R):       {0:8.3f} sec", pi("EVALUATE_PI_R"));
      app_log(level, "      - Alloc:             {0:8.3f} sec", pi("PI_ALLOC_R"));
      app_log(level, "      - Gij -> Guv:        {0:8.3f} sec", pi("PI_PRIM_TO_AUX"));
      if (pi("PI_LIFT_STAGE1") > 0.0) app_log(level, "        - stage 1 (X G):   {0:8.3f} sec", pi("PI_LIFT_STAGE1"));
      if (pi("PI_LIFT_STAGE1") > 0.0) app_log(level, "        - node sync:       {0:8.3f} sec", pi("PI_LIFT_SYNC"));
      if (_pivot_permutation) app_log(level, "      - Projection tables: {0:8.3f} sec", pi("PI_PROJECT_SETUP"));
      if (_pivot_permutation) app_log(level, "      - Project G:         {0:8.3f} sec", pi("PI_PROJECT"));
      if (_pivot_permutation) app_log(level, "      - Permute pairs:     {0:8.3f} sec", pi("PI_UNPACK"));
      if (pi("PI_UPFOLD_LOCAL") > 0.0) app_log(level, "      - Upfold Pi_imp-Pi_dc:{0:7.3f} sec (not in the total above)", pi("PI_UPFOLD_LOCAL"));
      if (pi("PI_CACHE_G_R") > 0.0) app_log(level, "      - Cache G_R_reps:    {0:8.3f} sec", pi("PI_CACHE_G_R"));
      app_log(level, "      - FT (k<->R):        {0:8.3f} sec", pi("PI_FT_R"));
      app_log(level, "      - Hadamard product:  {0:8.3f} sec", pi("PI_HADPROD_R"));
      if (_pivot_permutation) app_log(level, "      - Unpack pair orbits:{0:8.3f} sec", pi("PI_UNPACK_ORBITS"));
      app_log(level, "      - Closing barrier:   {0:8.3f} sec", pi("PI_BARRIER_R"));
    } else if (pi("EVALUATE_PI_K") > 0.0) {
      app_log(level, "    Evaluate Pi (k):       {0:8.3f} sec", pi("EVALUATE_PI_K"));
      app_log(level, "      - Alloc:             {0:8.3f} sec", pi("PI_ALLOC_K"));
      app_log(level, "      - Gij -> Guv:        {0:8.3f} sec", pi("PI_PRIM_TO_AUX"));
      app_log(level, "      - Hadamard product:  {0:8.3f} sec", pi("PI_HADPROD_K"));
    }
    app_log(level, "    Evaluate W (Dyson):    {0:8.3f} sec", pi("EVALUATE_W"));
    if (_pivot_permutation) {
      // this rank's own time in the irrep block solves (per-rank min/mean/max of the last call: see the W log)
      app_log(level, "      - Irrep block solves:{0:8.3f} sec (rank 0)", _W_irrep_t_solve);
    }
    if (pi("W_TILE_TO") > 0.0) {
      // tau-side transforms of dyson_W_tau_irreps (rank 0)
      app_log(level, "      - Pi tile -> blocks: {0:8.3f} sec", pi("W_TILE_TO"));
      app_log(level, "      - FT tau->w (blocks):{0:8.3f} sec", pi("W_TILE_FT_TtoW"));
      app_log(level, "      - Blocks to solvers: {0:8.3f} sec", pi("W_XCHG_FWD"));
      app_log(level, "      - Block solves:      {0:8.3f} sec", pi("W_SOLVE"));
      app_log(level, "      - Blocks to tiles:   {0:8.3f} sec", pi("W_XCHG_BACK"));
      app_log(level, "      - FT w->tau (blocks):{0:8.3f} sec", pi("W_TILE_FT_WtoT"));
      app_log(level, "      - W blocks -> tile:  {0:8.3f} sec", pi("W_TILE_FROM"));
    }
    app_log(level, "    Imag FT (tau->w):      {0:8.3f} sec", fw("IMAG_FT_TtoW"));
    app_log(level, "    Imag FT (w->tau):      {0:8.3f} sec", fw("IMAG_FT_WtoT"));
    app_log(level, "      - FT redistribute:   {0:8.3f} sec\n", fw("FT_REDISTRIBUTE"));
  }

  template<bool w_out, nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t>
  auto scr_coulomb_t::dyson_W_from_Pi_tau(
      memory::darray_t<local_Array_t, communicator_t> &dPi_tqPQ_pos,
      THC_ERI auto &thc, bool reset_input,
      std::array<long, 4> w_pgrid, std::array<long, 4> w_bsize)
  -> memory::darray_t<local_Array_t, mpi3::communicator>
  {
    if (_pivot_permutation) {
      // Irrep blocks on the tau side (the tau axis is whole on every rank, one tile per rank): W(tau) returned on the layout of Pi(tau)
      utils::check(not w_out and dPi_tqPQ_pos.grid()[0] == 1 and w_pgrid[0]*w_pgrid[1]*w_pgrid[2]*w_pgrid[3] <= 0 and
                   dPi_tqPQ_pos.grid()[2] * dPi_tqPQ_pos.grid()[3] == thc.mpi()->comm.size(),
                   "scr_coulomb_t: pivot_permutation needs W(tau) on the default layout of Pi (tau axis whole, one tile per rank).");
      if constexpr (not w_out) return dyson_W_tau_irreps(dPi_tqPQ_pos, thc, reset_input);
    }
    if (w_pgrid[0]*w_pgrid[1]*w_pgrid[2]*w_pgrid[3] <= 0 or w_bsize[0]*w_bsize[1]*w_bsize[2]*w_bsize[3] <= 0) {
      if (thc.dZ_incore()) {
        // Balanced (w, q) matrices: Z comes from one redistribute and the tail balance lends matrices
        std::tie(w_pgrid, w_bsize) = scr_coulomb_t::W_omega_balanced_proc_grid(
            thc.mpi()->comm.size(), thc.MF()->nqpts_ibz(), _ft->nw_b(), thc.Np());
      } else {
        // Out-of-core Z has no redistribute to the (w, q, P, Q) layout, so no tail balance: at most nq q pools
        std::tie(w_pgrid, w_bsize) = scr_coulomb_t::W_omega_proc_grid(
            thc.mpi()->comm.size(), thc.MF()->nqpts_ibz(), _ft->nw_b(), thc.Np());
      }
    }

    // W(tau) comes back on the (origin, local shape) of Pi(tau): the chunk layout of (t_pgrid, t_bsize), or the
    // orbit-aligned layout of pivot_permutation
    auto t_pgrid = dPi_tqPQ_pos.grid();
    auto t_bsize = dPi_tqPQ_pos.block_size();
    std::pair<std::array<long, 4>, std::array<long, 4>> t_block = {dPi_tqPQ_pos.origin(), dPi_tqPQ_pos.local_shape()};
    auto dPi_wqPQ = tau_to_w(dPi_tqPQ_pos, w_pgrid, w_bsize, reset_input);
    dyson_W_in_place(dPi_wqPQ, thc);
    if constexpr (w_out) {
      return dPi_wqPQ;
    } else {
      return w_to_tau(dPi_wqPQ, t_pgrid, t_bsize, true, t_block);
    }
  }

  template<nda::MemoryArray Array_4D_t, typename communicator_t>
  void scr_coulomb_t::dyson_W_in_place(
      memory::darray_t<Array_4D_t, communicator_t> &dPi_wqPQ,
      THC_ERI auto &thc) {

    _Timer.start("EVALUATE_W");
    auto [nw, nqpts, NP, NQ] = dPi_wqPQ.global_shape();
    auto [nw_loc, nq_loc, NP_loc, NQ_loc] = dPi_wqPQ.local_shape();
    auto [w_origin, q_origin, P_origin, Q_origin] = dPi_wqPQ.origin();
    long nq_loc_max = nq_loc;
    dPi_wqPQ.communicator()->broadcast_n(&nq_loc_max, 1, 0);

    auto P_rng = dPi_wqPQ.local_range(2);
    auto Q_rng = dPi_wqPQ.local_range(3);
    auto pgrid = dPi_wqPQ.grid();
    auto block_size = dPi_wqPQ.block_size();
    // (w, q) pool of this rank: ranks of a pool are consecutive and the pools are ordered as the (w, q) grid (row-major);
    // a pool without q points (more q pools than q points) has no origin to read it from
    long npq = pgrid[2] * pgrid[3];
    long wq_pool_id = dPi_wqPQ.communicator()->rank() / npq;
    long qpool_id = wq_pool_id % pgrid[1];

    app_log(2, "  Evaluation of the screened interaction:");
    app_log(2, "    - processor grid for Pi/W: (w, q, P, Q) = ({}, {}, {}, {})", pgrid[0], pgrid[1], pgrid[2], pgrid[3]);
    app_log(2, "    - block size: (w, q, P, Q) = ({}, {}, {}, {})\n", block_size[0], block_size[1], block_size[2], block_size[3]);

    // Setup wq_intra_comm
    mpi3::communicator wq_intra_comm = thc.mpi()->comm.split(wq_pool_id, thc.mpi()->comm.rank());
    utils::check(wq_intra_comm.size() == pgrid[2]*pgrid[3], "wq_intra_comm.size() != pgrid[2]*pgrid[3]");
    // Setup q_intra_comm
    mpi3::communicator q_intra_comm = thc.mpi()->comm.split(qpool_id, thc.mpi()->comm.rank());
    utils::check(q_intra_comm.size() == pgrid[0]*pgrid[2]*pgrid[3], "q_intra_comm.size() != pgrid[0]*pgrid[2]*pgrid[3]");

    using Array_2D_t = memory::array<HOST_MEMORY, ComplexType, 2>;
    using math::nda::make_distributed_array;
    auto dPi_PQ = make_distributed_array<Array_2D_t>(wq_intra_comm, {pgrid[2], pgrid[3]}, {NP, NQ}, {block_size[2], block_size[3]}, true);
    auto dZ_PQ  = make_distributed_array<Array_2D_t>(wq_intra_comm, {pgrid[2], pgrid[3]}, {NP, NQ}, {block_size[2], block_size[3]}, true);
    auto dA_PQ  = make_distributed_array<Array_2D_t>(wq_intra_comm, {pgrid[2], pgrid[3]}, {NP, NQ}, {block_size[2], block_size[3]}, true);
    utils::check(dPi_PQ.local_range(0) == P_rng, "Error: local range mismatches!" );
    utils::check(dPi_PQ.local_range(1) == Q_rng, "Error: local range mismatches!");
    utils::check(dPi_PQ.local_shape()[0] == NP_loc and dPi_PQ.local_shape()[1] == NQ_loc, "Error: local shape mismatched!");

    std::vector<std::pair<long,long> > diag_idx;
    for (long iP = 0; iP < NP_loc; ++iP) {
      long P = iP + P_origin;
      for (long iQ = 0; iQ < NQ_loc; ++iQ) {
        long Q = iQ + Q_origin;
        if (P == Q) diag_idx.push_back({iP, iQ});
      }
    }

    // Z(q) blocks of all local q on the (q, P, Q) layout of Pi, from one redistribute (nullopt: per-q thc.Z)
    auto dZ_qPQ = dZ_on_wqPQ_layout(dPi_wqPQ, thc);

    // Screened head of W at q -> 0: p = Pi(q=0) h and Z(0) p, before Pi is overwritten by W
    _screened_head.reset();
    bool screened = is_screened_head(_div_treatment) and nqpts > 1;   // true if w and a_0 of the q = 0 term are needed
    nda::array<ComplexType, 2> h_row, p_wP, w_wP;
    if (screened) {
      h_row = nda::array<ComplexType, 2>(1, NP);
      h_row(0, nda::range::all) = screened_head_vector(thc);
      // 1. p = Pi(q=0) h
      p_wP = apply_at_q0(dPi_wqPQ, h_row);
      // 2. Z(0) p: Z(q=0) from the (q, P, Q) array, else from thc.Z, which is collective (one rank grid adds)
      w_wP = nda::array<ComplexType, 2>(nw, NP);
      w_wP() = 0.0;
      if (dZ_qPQ) {
        if (nq_loc > 0 and q_origin == 0)
          for (long n = 0; n < nw; ++n) add_block_times_row(dZ_qPQ->local()(0, nda::ellipsis{}), P_origin, Q_origin, p_wP, n, w_wP, n);
      } else {
        nda::array<ComplexType, 2> Z0 = thc.Z(0, P_rng, Q_rng, qpool_id, pgrid[1], q_intra_comm);
        if (wq_pool_id == 0)
          for (long n = 0; n < nw; ++n) add_block_times_row(Z0, P_origin, Q_origin, p_wP, n, w_wP, n);
      }
      dPi_wqPQ.communicator()->all_reduce_in_place_n(w_wP.data(), w_wP.size(), std::plus<>{});
    }

    // Matrices of the tail q of over-loaded q pools lent to the other pools (wq_tail_balance_t), on the dZ path,
    // where the Z(q) block to lend with them is local
    std::optional<wq_tail_balance_t> balance;
    if (dZ_qPQ) balance.emplace(dPi_wqPQ);
    bool balanced = balance and balance->active();
    nda::array<ComplexType, 3> Pi_borrowed, Z_borrowed;
    if (balanced) {
      balance->lend_rows(dPi_wqPQ.local(), Pi_borrowed);
      balance->lend_matrix(dZ_qPQ->local(), Z_borrowed);
    }

    auto Pi_wqPQ = dPi_wqPQ.local();
    auto Pi_PQ = dPi_PQ.local();
    auto Z_PQ = dZ_PQ.local();
    auto A_PQ = dA_PQ.local();
    // W(w) = [I - Z*Pi(w)]^{-1} Z - Z = Z [I - Pi(w)*Z]^{-1} - Z of the matrix in dPi_PQ, in place, one LU solve
    auto dyson_one = [&]() {
      // 1. A = Pi(w) * Z
      math::nda::slate_ops::multiply(dPi_PQ, dZ_PQ, dA_PQ);
      // 2. A = I - Pi(w) * Z
      for (auto idx: diag_idx) {
        A_PQ(idx.first, idx.second) -= ComplexType(1.0);
      }
      A_PQ *= -1.0;

      // 3. X = Z [I - Pi*Z]^{-1} (Pi storage is free after step 1)
      Pi_PQ = Z_PQ;
      long info = math::nda::slate_ops::lu_solve_right(dA_PQ, dPi_PQ);
      utils::check(info == 0, "dyson_W_in_place: lu_solve_right info: {}.", info);

      // 4. W = X - Z
      Pi_PQ -= Z_PQ;
    };
    long n_matrices = 0;   // matrices solved by this rank (own, then borrowed)
    double t_solve = 0.0;  // seconds in the solves of this rank, without the Z delivery and the lending exchanges
    auto timed_dyson_one = [&]() {
      double t0 = MPI_Wtime();
      dyson_one();
      t_solve += MPI_Wtime() - t0;
      ++n_matrices;
    };
    for (size_t iq_loc = 0; iq_loc < nq_loc; ++iq_loc) {
      long iq = q_origin + iq_loc;
      if (dZ_qPQ) {
        // Z(q) block of this rank, already on the (q, P, Q) layout of Pi
        Z_PQ = dZ_qPQ->local()(iq_loc, nda::ellipsis{});
      } else {
        Z_PQ = thc.Z(iq, P_rng, Q_rng, qpool_id, pgrid[1], q_intra_comm);
      }
      long nw_here = (balanced and long(iq_loc) == balance->tail()) ? balance->n_kept() : long(nw_loc);
      for (long n = 0; n < nw_here; ++n) {
        Pi_PQ = Pi_wqPQ(n, iq_loc, nda::ellipsis{});
        timed_dyson_one();
        Pi_wqPQ(n, iq_loc, nda::ellipsis{}) = Pi_PQ;
      }
    }
    if (balanced) {
      // borrowed matrices, then back to their owners
      for (auto [iseg, seg] : itertools::enumerate(balance->borrowed())) {
        Z_PQ = Z_borrowed(iseg, nda::ellipsis{});
        for (long row = seg.row0; row < seg.row0 + seg.w1 - seg.w0; ++row) {
          Pi_PQ = Pi_borrowed(row, nda::ellipsis{});
          timed_dyson_one();
          Pi_borrowed(row, nda::ellipsis{}) = Pi_PQ;
        }
      }
      balance->return_rows(Pi_borrowed, Pi_wqPQ);
    }
    // prevent dead block in thc.Z() in case nq_loc is not the same for all processors
    if (!dZ_qPQ)
      for (long iq_loc = nq_loc; iq_loc < nq_loc_max; ++iq_loc)
        Z_PQ = thc.Z(0, P_rng, Q_rng, qpool_id, pgrid[1], q_intra_comm);

    if (screened) {
      // 3. w = h + Z(0) p + Wbar_c p, with Wbar_c = W(q=0) - Z(0) now in dPi_wqPQ
      w_wP += apply_at_q0(dPi_wqPQ, p_wP);
      for (long n = 0; n < nw; ++n) w_wP(n, nda::range::all) += h_row(0, nda::range::all);
      _screened_head = make_screened_head(nda::array<ComplexType, 1>{h_row(0, nda::range::all)}, p_wP, std::move(w_wP),
                                          thc.MF()->volume());
    }

    {
      // Load of the (w, q) pools: matrices and solve time per rank
      auto ld = rank_load(thc.mpi()->comm, n_matrices, t_solve);
      app_log(2, "    - matrices per rank: max {:.0f}, mean {:.1f}; solve time per rank: min {:.3f}, mean {:.3f}, max {:.3f} sec\n",
              ld.n_max, ld.n_mean, ld.t_min, ld.t_mean, ld.t_max);
    }

    _Timer.stop("EVALUATE_W");

  }


  void scr_coulomb_t::build_w_irrep_cache(
      std::array<long, 4> w_pgrid, std::array<long, 4> w_bsize,
      THC_ERI auto &thc) {
    using math::shm::make_shared_array;
    auto& comm = thc.mpi()->comm;
    auto MF = thc.MF();
    long nq = MF->nqpts_ibz(), Np = thc.Np();
    auto cache = std::make_shared<w_irrep_cache_t>();

    // 1. bases of the little group of every IBZ q: q is built on rank q mod comm.size(), all builds first, then broadcast
    double t0 = MPI_Wtime();
    auto const& ps = thc.pivot_symmetry();
    auto symm_list = MF->symm_list();
    nda::array<double, 2> q_ibz_crys = qpts_to_crystal(*MF, MF->Qpts_ibz());
    cache->basis.resize(nq);
    for (long iq = comm.rank(); iq < nq; iq += comm.size())
      cache->basis[iq] = make_little_group_basis(ps, symm_list, q_ibz_crys(iq, nda::range::all));
    for (long iq = 0; iq < nq; ++iq) broadcast_little_group_basis(comm, cache->basis[iq], int(iq % comm.size()));
    double t_basis = MPI_Wtime() - t0;

    // 2. offset of the Z blocks of every q in the flat store, and the cost of the block solve of every q
    long z_total = 0;
    double cost_mean = 0.0;
    cache->z_offset.resize(nq);
    cache->cost.resize(nq);
    for (long iq = 0; iq < nq; ++iq) {
      auto const& b = cache->basis[iq];
      cache->z_offset[iq] = z_total;
      z_total += b.block_elements();
      // a dense matrix costs 1; the two dense passes over the matrix (to_irrep_blocks_first_row_tile, from_irrep_blocks) cost the same for every
      // nontrivial basis, 0.0186 of a dense matrix: measured on GaP nk8 nb118 (np 96, Np 1133), 0.0139 s per matrix on average over the 27
      // nontrivial q (0.0112 to 0.0221 s, no trend with the stored entries per pivot, 1 to 16.5) against 0.748 s for the dense Dyson
      // step (the transforms of the block solve against the dense Dyson step). It only sets the balance, not the result
      constexpr double transform_cost = 0.0186;
      cache->cost[iq] = b.trivial() ? 1.0 : b.cost_ratio() + transform_cost;
      cost_mean += cache->cost[iq] / double(nq);
      long n_real = std::count(b.irrep_kind.begin(), b.irrep_kind.end(), int(lg_real));
      long n_pair = std::count(b.irrep_kind.begin(), b.irrep_kind.end(), int(lg_pair_first));
      app_log(3, "    - q {}: |H_x| = {} (+ {} antiunitary), {} irreps ({} real, {} conjugate pairs; largest m = {}), {} orbits, "
                 "block cost {:.4f}", iq, b.n_H, b.n_anti, b.n_irrep(), n_real, n_pair, b.max_mult(), b.n_orbits, cache->cost[iq]);
    }

    // 3. Z blocks of the local q (the magnetic-little-group average of Z, block per irrep) into the node-shared store (written by the rank that
    //    holds the q), then summed over the nodes
    t0 = MPI_Wtime();
    utils::check(w_pgrid[0] == 1 and thc.dZ_incore(), "scr_coulomb_t: pivot_permutation needs the THC Coulomb kernel in core (thc.dZ_incore()).");
    auto dZ_qPQ = thc.dZ({w_pgrid[1], w_pgrid[2], w_pgrid[3]}, {w_bsize[1], w_bsize[2], w_bsize[3]});
    long q_origin = dZ_qPQ.origin()[0], nq_loc = dZ_qPQ.local_shape()[0];
    cache->sZ_blocks.emplace(make_shared_array<nda::array_view<ComplexType, 1>>(*thc.mpi(), {z_total}));
    auto Z_blocks = cache->sZ_blocks->local();
    auto Z_loc = dZ_qPQ.local();
    std::vector<ComplexType> T;
    for (long iq_loc = 0; iq_loc < nq_loc; ++iq_loc) {
      long iq = q_origin + iq_loc;
      auto const& b = cache->basis[iq];
      nda::array_view<ComplexType, 2> Zq = Z_loc(iq_loc, nda::ellipsis{});
      if (b.trivial()) {
        // dense matrix, stored whole
        nda::array_view<ComplexType, 2> Zd({Np, Np}, Z_blocks.data() + cache->z_offset[iq]);
        Zd = Zq;
      } else {
        for (long i = 0; i < b.n_irrep(); ++i) {
          long m = b.irrep_mult[i];
          nda::array_view<ComplexType, 2> Zi({m, m}, Z_blocks.data() + cache->z_offset[iq] + b.z_block_offset[i]);
          to_irrep_block_magnetic(i, Zq, b, Zi, T, true);
        }
      }
    }
    cache->sZ_blocks->all_reduce_parallel();
    double t_z = MPI_Wtime() - t0;
    app_log(2, "    - irrep blocks: bases {:.3f} sec, Z blocks {:.3f} sec; Z blocks of all {} IBZ q: {:.3f} GB per node; "
               "mean block cost {:.3f} of a dense matrix per q",
            t_basis, t_z, nq, double(z_total) * 16.0 / 1e9, cost_mean);
    _w_irrep_cache = cache;
  }

  template<nda::MemoryArray Array_4D_t, typename communicator_t>
  auto scr_coulomb_t::dyson_W_tau_irreps(
      memory::darray_t<Array_4D_t, communicator_t> &dPi_tqPQ,
      THC_ERI auto &thc, bool reset_input)
  -> memory::darray_t<Array_4D_t, mpi3::communicator>
  {
    using view_t = nda::array_view<ComplexType, 2>;
    _Timer.start("EVALUATE_W");
    auto& comm = thc.mpi()->comm;
    auto MF = thc.MF();
    long nranks = comm.size(), rank = comm.rank();
    auto [nt, nq, NP_g, NQ_g] = dPi_tqPQ.global_shape();
    long Np = NP_g;
    auto [t_org, q_org, P0, Q0] = dPi_tqPQ.origin();
    auto [nt_loc, nq_loc, NP, NQ] = dPi_tqPQ.local_shape();
    utils::check(nt_loc == nt and nq_loc == nq and nq == MF->nqpts_ibz(),
                 "dyson_W_tau_irreps: the tau and q axes must be whole on every rank, local shape ({}, {}, {}, {})", nt_loc, nq_loc, NP, NQ);
    auto t_pgrid = dPi_tqPQ.grid();
    auto t_bsize = dPi_tqPQ.block_size();
    std::array<long, 4> t_gshape = dPi_tqPQ.global_shape(), t_origin = dPi_tqPQ.origin(), t_lshape = dPi_tqPQ.local_shape();
    long nw = (_ft->nw_b() % 2 == 0) ? _ft->nw_b() / 2 : _ft->nw_b() / 2 + 1;   // positive Matsubara frequencies
    app_log(2, "  Evaluation of the screened interaction in irrep blocks (tau-side transforms):");
    app_log(2, "    - one (P, Q) tile of Pi(t, q) per rank ({} tiles), one rank per matrix (w, q)\n", nranks);

    // 1. bases and Z blocks (first call)
    if (!_w_irrep_cache) {
      auto [pgrid, bsize] = scr_coulomb_t::W_omega_balanced_proc_grid(nranks, nq, _ft->nw_b(), Np, 1);
      build_w_irrep_cache(pgrid, bsize, thc);
    }
    auto& cache = *_w_irrep_cache;

    // 2. entries of the irrep blocks of every q per tile, and the matrices solved here (first call, or another tile geometry)
    std::vector<long> geom(4 * nranks), mine = {P0, NP, Q0, NQ};
    MPI_Allgather(mine.data(), 4, MPI_LONG, geom.data(), 4, MPI_LONG, comm.get());
    std::vector<std::array<long, 4>> tiles(nranks);
    for (long r = 0; r < nranks; ++r) tiles[r] = {geom[4 * r], geom[4 * r + 1], geom[4 * r + 2], geom[4 * r + 3]};
    if (!_w_tile_cache or _w_tile_cache->tiles != tiles) {
      double t0 = MPI_Wtime();
      auto tc = std::make_shared<w_tile_cache_t>();
      tc->tiles = tiles;
      // tile of the pivots (P, Q): the chunks of the rows and of the columns are the distinct starts of the tiles
      std::vector<long> row_start, col_start;
      for (auto const& t : tiles) { row_start.push_back(t[0]); col_start.push_back(t[2]); }
      for (auto* v : {&row_start, &col_start}) { std::sort(v->begin(), v->end()); v->erase(std::unique(v->begin(), v->end()), v->end()); }
      std::vector<long> row_chunk(Np, -1), col_chunk(Np, -1), tile_id(row_start.size() * col_start.size(), -1);
      for (long r = 0; r < nranks; ++r) {
        auto const& t = tiles[r];
        long ic = std::lower_bound(row_start.begin(), row_start.end(), t[0]) - row_start.begin();
        long jc = std::lower_bound(col_start.begin(), col_start.end(), t[2]) - col_start.begin();
        for (long p = t[0]; p < t[0] + t[1]; ++p) row_chunk[p] = ic;
        for (long p = t[2]; p < t[2] + t[3]; ++p) col_chunk[p] = jc;
        tile_id[ic * col_start.size() + jc] = r;
      }
      for (long p = 0; p < Np; ++p) utils::check(row_chunk[p] >= 0 and col_chunk[p] >= 0, "dyson_W_tau_irreps: pivot {} is in no tile", p);
      for (long id : tile_id) utils::check(id >= 0, "dyson_W_tau_irreps: the (P, Q) tiles are not a grid of chunks");
      auto tile_of = [&](long P, long Q) { return tile_id[row_chunk[P] * col_start.size() + col_chunk[Q]]; };
      // Orientation of the unordered pair orbits on the tile layout (the same on every rank)
      auto with_end = [&](std::vector<long> v) { v.push_back(Np); return v; };
      tc->selection = make_pair_orbit_selection(thc.pivot_symmetry(), with_end(row_start), with_end(col_start));
      pair_orbit_selection_t const* sel = std::addressof(*tc->selection);
      tc->balance = std::make_shared<wq_weighted_balance_t>(comm, nw, nq, Np, Np, cache.cost);
      tc->solved = tc->balance->solved();
      std::set<long> solved_q;
      for (long id : tc->solved) solved_q.insert(id / nw);
      tc->len.resize(nq);
      tc->own_pos.resize(nq);
      tc->q_off.assign(nq + 1, 0);
      for (long q = 0; q < nq; ++q) {
        auto lists = irrep_tile_entry_lists(cache.basis[q], nranks, tile_of, [&](long P, long Q) { return (*sel)(P, Q); });
        tc->len[q].resize(nranks);
        for (long r = 0; r < nranks; ++r) tc->len[q][r] = lists[r].size();
        tc->q_off[q + 1] = tc->q_off[q] + tc->len[q][rank];
        tc->own_pos[q] = lists[rank];
        if (solved_q.count(q)) tc->solved_pos[q] = std::move(lists);
      }
      tc->slot_off.assign(tc->solved.size() + 1, 0);
      for (size_t k = 0; k < tc->solved.size(); ++k) {
        auto const& b = cache.basis[tc->solved[k] / nw];
        tc->slot_off[k + 1] = tc->slot_off[k] + (b.trivial() ? Np * Np : b.block_elements());
      }
      _w_tile_cache = tc;
      app_log(2, "    - tile entries of the irrep blocks: {:.3f} sec; {} entries per tile at rank 0 ({:.3f} of the {} of the dense tile)\n",
              MPI_Wtime() - t0, tc->q_off[nq], double(tc->q_off[nq]) / (double(nq) * double(NP) * double(NQ)), nq * NP * NQ);
    }
    auto& tc = *_w_tile_cache;
    pair_orbit_selection_t const* sel = std::addressof(*tc.selection);   // the selected block pairs of the unordered pair orbits only
    long L_tot = tc.q_off[nq];
    auto const& items = tc.balance->items();
    // matrices (ids q nw + w) solved by every rank
    std::vector<std::vector<long>> ids_of(nranks);
    for (long id = 0; id < long(items.size()); ++id) ids_of[items[id].solver].push_back(id);

    // 3. blocks of the tile of Pi(t, q), the entries of the tile at the positions of its list, for every (t, q)
    _Timer.start("W_TILE_TO");
    std::size_t store_size = 1;
    for (long q = 0; q < nq; ++q) store_size = std::max<std::size_t>(store_size, cache.basis[q].block_elements());
    nda::array<ComplexType, 2> X_tE(nt, L_tot);
    {
      auto Pi_loc = dPi_tqPQ.local();
      std::vector<ComplexType> store(store_size), T;
      for (long t = 0; t < nt; ++t)
        for (long q = 0; q < nq; ++q) {
          ComplexType const* tile = Pi_loc.data() + (t * nq + q) * NP * NQ;
          auto const& b = cache.basis[q];
          auto const& pos = tc.own_pos[q];
          ComplexType* out = &X_tE(t, tc.q_off[q]);
          if (b.trivial()) {
            // Dense matrix, selected block pairs: the entries are the selected pairs (P, Q) of the tile
            for (size_t k = 0; k < pos.size(); ++k) out[k] = tile[(pos[k] / Np - P0) * NQ + (pos[k] % Np - Q0)];
          } else {
            // Blocks of the tile
            to_irrep_blocks_first_row_tile(tile, NQ, P0, NP, Q0, NQ, b, store.data(), T, sel);
            for (size_t k = 0; k < pos.size(); ++k) out[k] = store[pos[k]];
          }
        }
    }
    if (reset_input) dPi_tqPQ.reset();
    _Timer.stop("W_TILE_TO");

    // 4. tau -> omega of the entries
    _Timer.start("W_TILE_FT_TtoW");
    nda::array<ComplexType, 2> Y_wE(nw, L_tot);
    _ft->tau_to_w_PHsym(X_tE, Y_wE);
    _Timer.stop("W_TILE_FT_TtoW");

    // 5. entries to the ranks that solve their matrices: to rank d the entries of (w, q) for the matrices of d, in order of id, then position
    auto all_to_all = [&](std::vector<std::vector<long>> const& n_to, std::vector<ComplexType> const& send, std::vector<long> const& n_from,
                          std::vector<ComplexType>& recv) {
      std::vector<int> sc(nranks), sd(nranks), rc(nranks), rd(nranks);
      long ts = 0, tr = 0;
      for (long r = 0; r < nranks; ++r) {
        long cs = 0;
        for (long v : n_to[r]) cs += v;
        sd[r] = int(ts); sc[r] = int(cs); ts += cs;
        rd[r] = int(tr); rc[r] = int(n_from[r]); tr += n_from[r];
        utils::check(ts < INT_MAX and tr < INT_MAX, "dyson_W_tau_irreps: more than {} entries to exchange", INT_MAX);
      }
      recv.resize(tr);
      MPI_Alltoallv(send.data(), sc.data(), sd.data(), MPI_CXX_DOUBLE_COMPLEX, recv.data(), rc.data(), rd.data(), MPI_CXX_DOUBLE_COMPLEX, comm.get());
    };
    // entries of (w, q) this rank's tile sends to rank d: n_to[d][k] for the k-th matrix of d; the entries rank r sends to this rank: n_from[r]
    std::vector<std::vector<long>> n_to(nranks);
    std::vector<long> n_from(nranks, 0);
    for (long d = 0; d < nranks; ++d)
      for (long id : ids_of[d]) n_to[d].push_back(tc.len[id / nw][rank]);
    for (long r = 0; r < nranks; ++r)
      for (long id : tc.solved) n_from[r] += tc.len[id / nw][r];
    std::vector<ComplexType> send, recv;
    _Timer.start("W_XCHG_FWD");
    {
      std::size_t total = 0;
      for (long d = 0; d < nranks; ++d) for (long v : n_to[d]) total += v;
      send.resize(total);
      std::size_t at = 0;
      for (long d = 0; d < nranks; ++d)
        for (long id : ids_of[d]) {
          long q = id / nw, w = id % nw, n = tc.len[q][rank];
          std::copy_n(&Y_wE(w, tc.q_off[q]), n, send.data() + at);
          at += n;
        }
      all_to_all(n_to, send, n_from, recv);
    }
    // the stores of the solved matrices: the entries of every tile at the positions of its list
    std::vector<ComplexType> slots(tc.slot_off.back());
    {
      std::size_t at = 0;
      for (long r = 0; r < nranks; ++r)
        for (size_t k = 0; k < tc.solved.size(); ++k) {
          long q = tc.solved[k] / nw;
          auto const& pos = tc.solved_pos.at(q)[r];
          ComplexType* slot = slots.data() + tc.slot_off[k];
          for (size_t e = 0; e < pos.size(); ++e) slot[pos[e]] = recv[at + e];
          at += pos.size();
        }
    }
    _Timer.stop("W_XCHG_FWD");

    // 6. W of every matrix solved here, in place over its store
    _Timer.start("W_SOLVE");
    ComplexType const* Z_blocks = cache.sZ_blocks->local().data();
    w_irrep_workspace_t ws;
    // Screened head of W at q -> 0: p = Pi(q=0) h and w = h + Z(0) p + Wbar_c p of the q = 0 matrices solved here, h the
    // totally symmetric part of the head vector: all of it is in the block of the invariant irrep
    _screened_head.reset();
    bool screened = is_screened_head(_div_treatment) and nq > 1;   // true if w and a_0 of the q = 0 term are needed
    nda::array<ComplexType, 1> h;
    nda::array<ComplexType, 2> p_wP, w_wP;
    std::optional<invariant_block_t> inv;
    if (screened) {
      // 1. h = totally symmetric part of conj(basis_head)
      h = screened_head_vector(thc);
      nda::array<ComplexType, 2> row(1, Np);
      row(0, nda::range::all) = h;
      nda::array<ComplexType, 1> h_sym = symmetric_part_on_pivots(row, thc.pivot_symmetry())(0, nda::range::all);
      double h_norm = nda::norm(h);
      double defect = h_norm > 0.0 ? nda::norm(nda::make_regular(h - h_sym)) / h_norm : 0.0;
      app_log(2, "    - screened head: ||h - h_sym|| / ||h|| = {:.3e}", defect);
      if (defect > 1e-2)
        app_log(1, "  [WARNING] screened head: the head vector of the THC basis breaks the symmetry by {:.3e} of its norm; "
                   "its totally symmetric part is used. A tighter THC threshold reduces it.", defect);
      h = std::move(h_sym);
      inv.emplace(cache.basis[0], h);
      p_wP = nda::array<ComplexType, 2>(nw, Np);
      w_wP = nda::array<ComplexType, 2>(nw, Np);
      p_wP() = 0.0;
      w_wP() = 0.0;
    }
    for (size_t k = 0; k < tc.solved.size(); ++k) {
      long q = tc.solved[k] / nw, iw = tc.solved[k] % nw;
      // Entries of the unselected block pairs: conjugate of the transposed (selected) entries
      fill_hermitian_irrep_blocks(cache.basis[q], slots.data() + tc.slot_off[k], *sel);
      nda::array<ComplexType, 1> c_p;
      if (screened and q == 0) {
        // 2. p = Pi(q=0) h = F c_p, before Pi is overwritten by W
        c_p = inv->apply(slots.data() + tc.slot_off[k], inv->c, /*real_part=*/true);
        p_wP(iw, nda::range::all) = inv->on_pivots(c_p);
      }
      long info = solve_W_irrep_store(cache.basis[q], Z_blocks + cache.z_offset[q], slots.data() + tc.slot_off[k], ws);
      utils::check(info == 0, "dyson_W_tau_irreps: LU info {} at q {}.", info, q);
      if (screened and q == 0) {
        // 3. w = h + Z(0) p + Wbar_c p, with Wbar_c = W(q=0) - Z(0) now in the store
        nda::array<ComplexType, 1> c_w = inv->c;
        c_w += inv->apply(Z_blocks + cache.z_offset[0], c_p);
        c_w += inv->apply(slots.data() + tc.slot_off[k], c_p);
        w_wP(iw, nda::range::all) = inv->on_pivots(c_w);
      }
    }
    _Timer.stop("W_SOLVE");
    double t_solve = ws.t_solve;
    if (_w_omega_sink) {
      nda::array<ComplexType, 2> mat(Np, Np);
      std::vector<ComplexType> tmp;
      for (size_t k = 0; k < tc.solved.size(); ++k) {
        long id = tc.solved[k];
        long q = id / nw, iw = id % nw;
        auto const& b = cache.basis[q];
        auto const* slot = slots.data() + tc.slot_off[k];
        if (b.trivial()) {
          _w_omega_sink(q, iw, nda::array_const_view<ComplexType, 2>({Np, Np}, slot));
        } else {
          from_irrep_blocks(slot, b, mat(), tmp);
          _w_omega_sink(q, iw, mat());
        }
      }
    }

    // 7. blocks of W back to the tiles
    _Timer.start("W_XCHG_BACK");
    {
      std::size_t at = 0;
      for (long r = 0; r < nranks; ++r)
        for (size_t k = 0; k < tc.solved.size(); ++k) {
          long q = tc.solved[k] / nw;
          auto const& pos = tc.solved_pos.at(q)[r];
          ComplexType const* slot = slots.data() + tc.slot_off[k];
          for (size_t e = 0; e < pos.size(); ++e) recv[at + e] = slot[pos[e]];
          at += pos.size();
        }
      // the roles of send and receive are exchanged: this rank sends n_from[r] to r and receives sum n_to[d] from d
      std::vector<std::vector<long>> n_to_back(nranks);
      for (long r = 0; r < nranks; ++r) n_to_back[r].push_back(n_from[r]);
      std::vector<long> n_from_back(nranks, 0);
      for (long d = 0; d < nranks; ++d) for (long v : n_to[d]) n_from_back[d] += v;
      all_to_all(n_to_back, recv, n_from_back, send);
      std::size_t pos_at = 0;
      for (long d = 0; d < nranks; ++d)
        for (long id : ids_of[d]) {
          long q = id / nw, w = id % nw, n = tc.len[q][rank];
          std::copy_n(send.data() + pos_at, n, &Y_wE(w, tc.q_off[q]));
          pos_at += n;
        }
    }
    _Timer.stop("W_XCHG_BACK");
    _W_irrep_t_solve += t_solve;

    // w and p are reduced here, where the ranks have just met: a reduction after the solves would make all ranks wait
    // there, and again after the work above, whose load differs from that of the solves
    if (screened) {
      comm.all_reduce_in_place_n(p_wP.data(), p_wP.size(), std::plus<>{});
      comm.all_reduce_in_place_n(w_wP.data(), w_wP.size(), std::plus<>{});
      _screened_head = make_screened_head(h, p_wP, std::move(w_wP), MF->volume());
    }

    // 8. omega -> tau of the entries
    _Timer.start("W_TILE_FT_WtoT");
    _ft->w_to_tau_PHsym(Y_wE, X_tE);
    Y_wE = nda::array<ComplexType, 2>();
    _Timer.stop("W_TILE_FT_WtoT");

    // 9. W(t, q) of the tile from its entries
    _Timer.start("W_TILE_FROM");
    memory::darray_t<Array_4D_t, mpi3::communicator> dW_tqPQ(std::addressof(comm), t_pgrid, t_gshape, t_lshape, t_origin, t_bsize);
    {
      auto W_loc = dW_tqPQ.local();
      std::vector<ComplexType> store(store_size), Rv;
      for (long t = 0; t < nt; ++t)
        for (long q = 0; q < nq; ++q) {
          ComplexType* tile = W_loc.data() + (t * nq + q) * NP * NQ;
          auto const& b = cache.basis[q];
          auto const& pos = tc.own_pos[q];
          ComplexType const* in = &X_tE(t, tc.q_off[q]);
          if (b.trivial()) {
            // Dense matrix, selected block pairs: the selected pairs of the tile, the rest zero
            std::fill_n(tile, NP * NQ, ComplexType(0));
            for (size_t k = 0; k < pos.size(); ++k) tile[(pos[k] / Np - P0) * NQ + (pos[k] % Np - Q0)] = in[k];
          } else {
            // Tile of sum_{i,b} F_{i,b} W_i F_{i,b}^H (from_irrep_blocks_tile reads only the entries of selected block pairs)
            for (size_t k = 0; k < pos.size(); ++k) store[pos[k]] = in[k];
            from_irrep_blocks_tile(store.data(), b, tile, NQ, P0, NP, Q0, NQ, Rv, sel);
          }
        }
    }
    _Timer.stop("W_TILE_FROM");

    {
      // Load of the ranks: matrices solved and the time in their solves
      auto ld = rank_load(comm, long(tc.solved.size()), t_solve);
      app_log(2, "    - cost per rank (dense matrices): max {:.2f}, mean {:.2f}; matrices per rank: max {:.0f}, mean {:.1f}\n"
                 "    - solve time per rank: min {:.3f}, mean {:.3f}, max {:.3f} sec\n",
              tc.balance->load_max(), tc.balance->load_mean(), ld.n_max, ld.n_mean, ld.t_min, ld.t_mean, ld.t_max);
    }
    _Timer.stop("EVALUATE_W");
    return dW_tqPQ;
  }

  // CNY: This will be deprecated soon.
  auto scr_coulomb_t::eval_Pi_qdep(const nda::MemoryArrayOfRank<5> auto &G_tskij, THC_ERI auto &thc,
                                   const projector_boson_t* proj,
                                   const nda::array_view<ComplexType, 5> *pi_imp,
                                   const nda::array_view<ComplexType, 5> *pi_dc)
  -> memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>
  {

    if (_screen_type.find("edmft") == std::string::npos and (pi_imp!= nullptr or pi_dc != nullptr)) {
      app_log(2, "scr_coulomb_t::eval_Pi_qdep: pi_imp and pi_dc are only used in edmft mode. "
                 "Ignoring them in {} mode.", _screen_type);
    }

    if (_screen_type == "rpa_k")
      return eval_Pi_rpa_kspace(G_tskij, thc);

    if (_screen_type.find("gw_edmft_rpa")!=std::string::npos)
      return eval_Pi_rpa_Rspace(G_tskij, thc);

    // RPA polarizability
    auto dPi_tqPQ = _pivot_permutation ? eval_Pi_rpa_perm(G_tskij, thc) : eval_Pi_rpa_Rspace(G_tskij, thc);

    // cRPA corrections: Pi_cRPA = Pi_RPA - Pi_active
    if (_screen_type.find("crpa") != std::string::npos) {

      utils::check(proj != nullptr, "scr_coulomb_t::eval_Pi_qdep: projector is missing in the crpa mode.");
      int crpa_scheme = (_screen_type.find("crpa_vasp")!=std::string::npos)? 2 :
                        (_screen_type.find("crpa_ks")!=std::string::npos)? 1 : 0;
      // Pi_dc and Pi are distributed in the same way among the processors since "eval_Pi_rpa_active" call "eval_Pi_qdep" under the hood.
      auto dPi_tqPQ_dc = eval_Pi_rpa_active(G_tskij, thc, proj->proj_fermi(), crpa_scheme);
      dPi_tqPQ.local() -= dPi_tqPQ_dc.local();

    }

    // EDMFT corrections: Pi_edmft = Pi_RPA + (Pi_imp - Pi_dc)
    if (_screen_type.find("edmft") != std::string::npos) {

      utils::check(proj != nullptr, "scr_coulomb_t::eval_Pi_qdep: projector is missing in edmft mode.");
      utils::check(not _pivot_permutation, "scr_coulomb_t::eval_Pi_qdep: pivot_permutation in edmft mode needs the MBState overload.");
      utils::check(pi_imp != nullptr and pi_dc != nullptr,
                   "scr_coulomb_t::eval_Pi_qdep: "
                   "pi_imp or pi_dc must be provided in edmft mode.");

      auto sPi_correction = math::shm::make_shared_array<Array_view_5D_t>(*thc.mpi(), pi_imp->shape());
      if (thc.mpi()->node_comm.root()) {
        sPi_correction.local() = *pi_imp - *pi_dc;
      }
      thc.mpi()->comm.barrier();
      auto dPi_tqPQ_correction = upfold_pi_local(sPi_correction.local(), thc, *proj, dPi_tqPQ.grid(), dPi_tqPQ.block_size());
      dPi_tqPQ.local() += dPi_tqPQ_correction.local();
      thc.mpi()->comm.barrier();
    }

    return dPi_tqPQ;
  }

  auto scr_coulomb_t::eval_Pi_qdep(MBState &mb_state, THC_ERI auto &thc)
  -> memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>
  {

    if (_screen_type.find("edmft") == std::string::npos
        and (mb_state.sPi_imp_wabcd or mb_state.sPi_dc_wabcd)) {
      app_log(1, "");
      app_log(1, "╔══════════════════════════════════════════════════════════╗");
      app_log(1, "║ [ NOTE ]                                                 ║");
      app_log(1, "║ Screening type is set to \"non-edmft\" type, but local     ║");
      app_log(1, "║ polarization corrections were found or provided.         ║");
      app_log(1, "║ CoQui will ignore the corrections.                       ║");
      app_log(1, "╚══════════════════════════════════════════════════════════╝\n");
    }
    utils::check(mb_state.sG_tskij.has_value(),
                 "scr_coulomb_t::eval_Pi_qdep: G_tskij is not set in MBState.");

    auto G_tskij = mb_state.sG_tskij.value().local();

    if (_screen_type == "rpa_k")
      return eval_Pi_rpa_kspace(G_tskij, thc);

    // RPA polarizability
    auto dPi_tqPQ = _pivot_permutation ? eval_Pi_rpa_perm(G_tskij, thc, &mb_state.G_R_reps)
                                       : eval_Pi_rpa_Rspace(G_tskij, thc);
    if (_screen_type.find("gw_edmft_rpa")!=std::string::npos or _screen_type=="rpa")
      return dPi_tqPQ;

    // cRPA corrections: Pi_cRPA = Pi_RPA - Pi_active
    if (_screen_type.find("crpa") != std::string::npos) {

      utils::check(mb_state.proj_boson.has_value(),
                   "scr_coulomb_t::eval_Pi_qdep: projector is missing in the crpa mode.");
      int crpa_scheme = (_screen_type.find("crpa_vasp")!=std::string::npos)? 2 :
                        (_screen_type.find("crpa_ks")!=std::string::npos)? 1 : 0;
      // Pi_dc and Pi are distributed in the same way among the processors since "eval_Pi_rpa_active" call "eval_Pi_qdep" under the hood.
      auto& proj_boson = mb_state.proj_boson.value();
      auto dPi_tqPQ_dc = eval_Pi_rpa_active(G_tskij, thc, proj_boson.proj_fermi(), crpa_scheme);
      dPi_tqPQ.local() -= dPi_tqPQ_dc.local();

    }

    // EDMFT corrections: Pi_edmft = Pi_RPA + (Pi_imp - Pi_dc)
    if (_screen_type.find("edmft") != std::string::npos) {

      utils::check(mb_state.proj_boson.has_value(), "scr_coulomb_t::eval_Pi_qdep: projector is missing in edmft mode.");

      if (!mb_state.sPi_imp_wabcd or !mb_state.sPi_dc_wabcd) {
        app_log(1, "");
        app_log(1, "╔══════════════════════════════════════════════════════╗");
        app_log(1, "║ [ NOTE ]                                             ║");
        app_log(1, "║ Screening type is set to \"edmft\", but local        ║");
        app_log(1, "║ polarization corrections were not found or provided. ║");
        app_log(1, "║ CoQui will proceed assuming zero correction.         ║");
        app_log(1, "╚══════════════════════════════════════════════════════╝\n");

      } else {
        auto &proj_boson = mb_state.proj_boson.value();
        auto nImpOrbs = proj_boson.nImpOrbs();
        auto Pi_imp_iw = mb_state.sPi_imp_wabcd.value().local();
        auto Pi_dc_iw = mb_state.sPi_dc_wabcd.value().local();
        auto sPi_t_correction = math::shm::make_shared_array<Array_view_5D_t>(
            *thc.mpi(), {dPi_tqPQ.global_shape()[0], nImpOrbs, nImpOrbs, nImpOrbs, nImpOrbs});
        if (thc.mpi()->node_comm.root()) {
          _ft->w_to_tau_PHsym(Pi_imp_iw, sPi_t_correction.local());

          nda::array<ComplexType, 5> pi_t_buffer(sPi_t_correction.shape());
          _ft->w_to_tau_PHsym(Pi_dc_iw, pi_t_buffer);
          sPi_t_correction.local() -= pi_t_buffer;
        }
        thc.mpi()->comm.barrier();

        if (_pivot_permutation) {
          add_pi_local_symmetrized(sPi_t_correction.local(), thc, proj_boson, dPi_tqPQ);
        } else {
          auto dPi_tqPQ_correction = upfold_pi_local(sPi_t_correction.local(), thc, proj_boson,
                                                     dPi_tqPQ.grid(), dPi_tqPQ.block_size());
          dPi_tqPQ.local() += dPi_tqPQ_correction.local();
        }
        thc.mpi()->comm.barrier();
      }
    }

    return dPi_tqPQ;
  }

  // The distributed bosonic τ↔ω transforms live in scr_coulomb_fourier_t;
  // these public methods are wrappers to the functions in _scr_fourier.
  template<nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t>
  auto scr_coulomb_t::tau_to_w(
      memory::darray_t<local_Array_t, communicator_t> &dPi_tqPQ_pos,
      std::array<long, 4> w_pgrid_out, std::array<long, 4> w_bsize_out,
      bool reset_input)
  -> memory::darray_t<local_Array_t, mpi3::communicator>
  {
    return _scr_fourier.tau_to_w(dPi_tqPQ_pos, w_pgrid_out, w_bsize_out, reset_input);
  }

  template<nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t>
  auto scr_coulomb_t::w_to_tau(
      memory::darray_t<local_Array_t, communicator_t> &dW_wqPQ_pos,
      std::array<long, 4> t_pgrid_out, std::array<long, 4> t_bsize_out,
      bool reset_input, std::optional<std::pair<std::array<long, 4>, std::array<long, 4>>> t_block_out)
  -> memory::darray_t<local_Array_t, mpi3::communicator>
  {
    return _scr_fourier.w_to_tau(dW_wqPQ_pos, t_pgrid_out, t_bsize_out, reset_input, true, t_block_out);
  }

  template<typename comm_t>
  void scr_coulomb_t::dump_eps_inv_head(const nda::ArrayOfRank<2> auto &eps_inv_head_tq,
                                        const nda::ArrayOfRank<1> auto &eps_inv_head_t,
                                        std::string coqui_h5_prefix, long iter,
                                        comm_t &comm, mf::MF &mf,
                                        std::optional<MBState::screened_head_t> const& screened_head) {
    if (comm.root()) {
      long nw_half = (_ft->nw_b() % 2 == 0) ? _ft->nw_b() / 2 : _ft->nw_b() / 2 + 1;
      nda::array<ComplexType, 2> eps_inv_head_wq(nw_half, mf.nqpts_ibz());
      nda::array<ComplexType, 1> eps_inv_head_w(nw_half);
      auto eps_inv_w_2D = nda::reshape(eps_inv_head_w, shape_t<2>{nw_half, 1});
      auto eps_inv_t_2D = nda::reshape(eps_inv_head_t, shape_t<2>{eps_inv_head_t.shape(0), 1});

      _ft->tau_to_w_PHsym(eps_inv_head_tq, eps_inv_head_wq);
      _ft->tau_to_w_PHsym(eps_inv_t_2D, eps_inv_w_2D);

      std::string filename = coqui_h5_prefix + ".mbpt.h5";
      std::string grp_name = "iter" + std::to_string(iter);
      h5::file file(filename, 'a');
      h5::group grp(file);
      auto scf_grp = (grp.has_subgroup("scf")) ? grp.open_group("scf") : grp.create_group("scf");
      auto iter_grp = (scf_grp.has_subgroup(grp_name)) ?
                      scf_grp.open_group(grp_name) : scf_grp.create_group(grp_name);

      // Stash div_treatment at scf_grp so post-processing (e.g. LR
      // load_W_and_eps_inv_head) can recompute eps_inv_head consistently
      // with the value scGW used. Same value across all iters.
      if (!scf_grp.has_dataset("div_treatment")) {
        h5::h5_write(scf_grp, "div_treatment", _div_treatment);
      }

      nda::h5_write(iter_grp, "eps_inv_head_wq", eps_inv_head_wq, false);
      nda::h5_write(iter_grp, "eps_inv_head_tq", eps_inv_head_tq, false);
      nda::h5_write(iter_grp, "eps_inv_head_w", eps_inv_head_w, false);
      nda::h5_write(iter_grp, "eps_inv_head_t", eps_inv_head_t, false);
      // a_0(iw) and eps_inf(iw) of the screened head ("yukawa")
      if (screened_head) {
        nda::h5_write(iter_grp, "a_0_w", screened_head->a_0_w, false);
        nda::h5_write(iter_grp, "eps_infty_w", screened_head->eps_infty_w, false);
      }
    }
    comm.barrier();
  }


  // template instantiations
  using Arr4D = nda::array<ComplexType, 4>;
  using Arr = nda::array<ComplexType, 5>;
  using Arrv = nda::array_view<ComplexType, 5>;
  using Arrv2 = nda::array_view<ComplexType, 5, nda::C_layout>;

  template void scr_coulomb_t::update_w(MBState&, thc_reader_t&, long);

  template memory::darray_t<Arr4D, mpi3::communicator>
  scr_coulomb_t::dyson_W_from_Pi_tau<true>(memory::darray_t<Arr4D, mpi3::communicator> &, thc_reader_t&, bool,
                                  std::array<long, 4>, std::array<long, 4>);
  template memory::darray_t<Arr4D, mpi3::communicator>
  scr_coulomb_t::dyson_W_from_Pi_tau<false>(memory::darray_t<Arr4D, mpi3::communicator> &, thc_reader_t&, bool,
                                   std::array<long, 4>, std::array<long, 4>);

  template memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>
  scr_coulomb_t::eval_Pi_qdep(const Arr&, thc_reader_t&, const projector_boson_t*,
                              const Arrv*, const Arrv*);
  template memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>
  scr_coulomb_t::eval_Pi_qdep(const Arrv&, thc_reader_t&, const projector_boson_t*,
                              const Arrv*, const Arrv*);
  template memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>
  scr_coulomb_t::eval_Pi_qdep(const Arrv2&, thc_reader_t&, const projector_boson_t*,
                              const Arrv*, const Arrv*);

  template memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>
  scr_coulomb_t::eval_Pi_qdep(MBState&, thc_reader_t&g);


  template memory::darray_t<Arr4D, mpi3::communicator>
  scr_coulomb_t::w_to_tau(memory::darray_t<Arr4D, mpi3::communicator> &,
                 std::array<long, 4>, std::array<long, 4>, bool,
                 std::optional<std::pair<std::array<long, 4>, std::array<long, 4>>>);

  template memory::darray_t<Arr4D, mpi3::communicator>
  scr_coulomb_t::tau_to_w(memory::darray_t<Arr4D, mpi3::communicator> &,
                 std::array<long, 4>, std::array<long, 4>, bool);

  // instantiate templates
  template void scr_coulomb_t::dump_eps_inv_head(
      const nda::array<ComplexType,2> &, const nda::array<ComplexType,1> &,
      std::string, long, mpi3::communicator &, mf::MF &, std::optional<MBState::screened_head_t> const&);


}  // solvers
}  // methods
