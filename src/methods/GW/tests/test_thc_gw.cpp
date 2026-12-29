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


#undef NDEBUG

#include <tuple>
#include "catch2/catch.hpp"

#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"

#include "utilities/test_common.hpp"
#include "methods/tests/test_common.hpp"
#include "methods/tests/closed_pivots.hpp"
#include "utilities/mpi_context.h"
#include "utilities/lr_utils.hpp"
#include "utilities/symmetry.hpp"
#include "utilities/proc_meminfo.hpp"
#include "mean_field/default_MF.hpp"
#include "mean_field/symmetry/unfold_bz.h"

#include "methods/ERI/mb_eri_context.h"
#include "methods/ERI/eri_utils.hpp"
#include "methods/ERI/response_stars.hpp"
#include "methods/GW/g0_div_utils.hpp"
#include "methods/scr_coulomb/screened_head.hpp"
#include "methods/HF/thc_solver_comm.hpp"
#include "methods/SCF/simple_dyson.h"
#include "methods/SCF/scf_driver.hpp"
#include "methods/scr_coulomb/lr_w_irrep.hpp"
#include "numerics/distributed_array/nda_utils.hpp"
#include "mean_field/model_hamiltonian/model_readonly.hpp"
#include "mean_field/model_hamiltonian/tests/model_test_utils.hpp"

// TODO add lih_223 unit tests

namespace bdft_tests {

  using namespace methods;

  TEST_CASE("lr_field_frequency_ownership", "[methods][thc][gw]") {
    // Compare all per-rank rectangles to exact (q,ω) coverage, the old maximum row count, and q-major owners
    // (the owners of each q are consecutive ranks and q never decreases with the rank).
    auto check = [](long nw, long nq, long ranks) {
      long cap = (nw + ranks/nq - 1) / (ranks/nq);
      std::vector<double> cost(nq);
      for (long j = 0; j < nq; ++j) cost[j] = (j % 3 == 0) ? 0.4 : (j % 3 == 1 ? 0.625 : 1.);
      std::vector<int> seen(nw*nq);
      long previous_q = 0;
      for (long r = 0; r < ranks; ++r) {
        auto [q,lo,hi] = solvers::lr_w_irrep_cache::frequency_slice(nw, ranks, r, cost);
        REQUIRE((q >= 0 && q < nq && lo >= 0 && hi <= nw && hi > lo && hi-lo <= cap));
        REQUIRE((q == previous_q || q == previous_q + 1));
        previous_q = q;
        for (long w = lo; w < hi; ++w) ++seen[q*nw+w];
      }
      REQUIRE(previous_q == nq-1);
      REQUIRE(std::all_of(seen.begin(), seen.end(), [](int count) { return count == 1; }));
    };
    for (long nq = 1; nq <= 7; ++nq)
      for (long ranks = nq+1; ranks <= 7*nq; ++ranks) check(7, nq, ranks);
    check(41, 13, 24);
    check(41, 59, 96);
    check(41, 59, 480);
    check(41, 163, 384);
  }

  // exchange_planes against the value each (q, τ, P, Q) element was built from: ω plane (position of q in the node's list, τ)
  // after the forward exchange, and the τ plane again after the backward one. 2 and 4 nodes made of consecutive ranks of this
  // host; nt = 9 gives uneven τ ranges, and the unequal costs give q positions that differ from the q slots.
  TEST_CASE("lr_w_node_plane_exchange", "[methods][thc][gw]") {
    using cache = solvers::lr_w_irrep_cache;
    auto& world = utils::make_unit_test_mpi_context()->comm;
    const long nq = 7, nt = 9, n = 5;
    std::vector<double> cost = {0.4, 1.0, 0.625, 1.0, 0.4, 0.625, 1.0};
    // every node count up to 4 that divides the ranks; all ranks as one node each if none does
    std::vector<long> node_counts;
    for (long nodes = 2; nodes <= 4; ++nodes)
      if (world.size() % nodes == 0) node_counts.push_back(nodes);
    if (node_counts.empty()) node_counts.push_back(world.size());
    for (long nodes : node_counts) {
      // 1. assignment: every q on one node, at most ceil(nq/nodes) per node, ascending
      auto node_q = cache::assign_q_to_nodes(cost, nodes);
      std::vector<int> seen(nq, 0);
      for (auto const& list : node_q) {
        REQUIRE((long(list.size()) <= (nq + nodes - 1) / nodes && std::is_sorted(list.begin(), list.end())));
        for (long q : list) ++seen[q];
      }
      REQUIRE(std::all_of(seen.begin(), seen.end(), [](int count) { return count == 1; }));
      // 2. context of the fake nodes
      const long ranks_per_node = world.size() / nodes, node = world.rank() / ranks_per_node;
      auto node_comm = world.split_shared().split(int(node), world.rank());
      auto internode_comm = world.split(node_comm.rank(), world.rank());
      utils::mpi_context_t<mpi3::communicator> mpi(mpi3::communicator(world), std::move(node_comm), std::move(internode_comm));
      mpi.ranks_per_node = ranks_per_node;
      std::vector<std::array<long,2>> tau_ranges(nodes);
      for (long b = 0; b < nodes; ++b) {
        auto [t0, t1] = itertools::chunk_range(0L, nt, nodes, b);
        tau_ranges[b] = {t0, t1};
      }
      const long t0 = tau_ranges[node][0], nt_node = tau_ranges[node][1] - t0, nq_node = node_q[node].size();
      auto value = [&](long q, long t, long P, long Q) { return ComplexType(1000.0*q + 100.0*t + 10.0*P + Q, double(q - t)); };
      math::shm::shared_array<nda::array_view<ComplexType,4>> tau(mpi, {nq, nt_node, n, n}), omega(mpi, {nq_node, nt, n, n});
      if (mpi.node_comm.root())
        for (long q = 0; q < nq; ++q)
          for (long t = 0; t < nt_node; ++t)
            for (long P = 0; P < n; ++P)
              for (long Q = 0; Q < n; ++Q) tau.local()(q, t, P, Q) = value(q, t0 + t, P, Q);
      tau.node_sync();
      cache::exchange_planes(mpi, tau.local().data(), omega.local().data(), tau_ranges, node_q, nt, n, true);
      omega.node_sync();
      double error = 0.;
      for (long j = 0; j < nq_node; ++j)
        for (long t = 0; t < nt; ++t)
          for (long P = 0; P < n; ++P)
            for (long Q = 0; Q < n; ++Q) error += std::abs(omega.local()(j, t, P, Q) - value(node_q[node][j], t, P, Q));
      REQUIRE(error == 0.);
      if (mpi.node_comm.root()) tau.local() = ComplexType{};
      tau.node_sync();
      cache::exchange_planes(mpi, tau.local().data(), omega.local().data(), tau_ranges, node_q, nt, n, false);
      tau.node_sync();
      for (long q = 0; q < nq; ++q)
        for (long t = 0; t < nt_node; ++t)
          for (long P = 0; P < n; ++P)
            for (long Q = 0; Q < n; ++Q) error += std::abs(tau.local()(q, t, P, Q) - value(q, t0 + t, P, Q));
      REQUIRE(error == 0.);
    }
  }

  // frequency_ownership (the layout of frequency_buffer) against exact coverage of every (q, ω): with ranks_per_node > 0 and
  // |Q_b| < ranks_per_node <= nw |Q_b| the ranks of node b cover all ω of the q of node_q[b]; with ranks_per_node = 0 or
  // too many q per node the node lists are empty and the rectangles are those of frequency_slice over all ranks.
  TEST_CASE("lr_w_node_frequency_ownership", "[methods][thc][gw]") {
    using cache = solvers::lr_w_irrep_cache;
    auto check = [](long nw, long nq, long nodes, long rpn, bool per_node) {
      const long ranks = nodes*rpn;
      std::vector<double> cost(nq);
      for (long j = 0; j < nq; ++j) cost[j] = (j % 3 == 0) ? 0.4 : (j % 3 == 1 ? 0.625 : 1.);
      std::vector<int> seen(nw*nq, 0);
      for (long r = 0; r < ranks; ++r) {
        auto [slice, node_q] = cache::frequency_ownership(nw, cost, ranks, r, per_node ? rpn : 0);
        auto [q,lo,hi] = slice;
        for (long w = lo; w < hi; ++w) ++seen[q*nw + w];
        if (per_node && rpn > (nq + nodes - 1)/nodes) {
          REQUIRE(long(node_q.size()) == nodes);
          auto const& list = node_q[r / rpn];
          REQUIRE(std::find(list.begin(), list.end(), q) != list.end());
        } else {
          REQUIRE(node_q.empty());
          REQUIRE(slice == cache::frequency_slice(nw, ranks, r, cost));
        }
      }
      REQUIRE(std::all_of(seen.begin(), seen.end(), [](int count) { return count == 1; }));
    };
    check(19, 6, 2, 8, true);
    check(19, 13, 4, 8, true);
    check(19, 13, 4, 8, false);
    check(19, 13, 2, 7, true);   // 7 q on a node of 7 ranks: all ranks split all q
  }

  // node_tau_range against the union of the tiles built here: nodes of consecutive ranks with τ pools inside them; empty if
  // a pool spans nodes, if a node's pools are not one range, or if the node sizes differ.
  TEST_CASE("lr_w_node_tau_range", "[methods][thc][gw]") {
    auto& world = utils::make_unit_test_mpi_context()->comm;
    if (world.size() < 4 || world.size() % 2 != 0) { WARN("node τ range needs an even number of at least 4 ranks"); return; }
    const long size = world.size(), rank = world.rank();
    auto context = [&](long color) {
      auto node_comm = world.split_shared().split(int(color), int(rank));
      auto internode_comm = world.split(node_comm.rank(), int(rank));
      return utils::mpi_context_t<mpi3::communicator>(mpi3::communicator(world), std::move(node_comm), std::move(internode_comm));
    };
    {
      const long rpn = size/2, node = rank/rpn;
      auto mpi = context(node);
      // two ranks per pool share a τ tile of 3 points (one rank per pool if a node has an odd number of ranks)
      const long width = rpn % 2 == 0 ? 2 : 1, pool = rank/width;
      auto range = utils::node_tau_range(mpi, 3*pool, 3, true);
      REQUIRE(range.has_value());
      REQUIRE(((*range)[0] == 3*node*(rpn/width) && (*range)[1] == 3*(node + 1)*(rpn/width)));
      REQUIRE_FALSE(utils::node_tau_range(mpi, 3*pool, 3, false).has_value());
      REQUIRE_FALSE(utils::node_tau_range(mpi, 6*rank, 3, true).has_value());   // gaps between the tiles of a node
    }
    {
      auto mpi = context(rank == 0 ? 0 : 1);   // nodes of 1 and size-1 ranks
      REQUIRE_FALSE(utils::node_tau_range(mpi, rank, 1, true).has_value());
    }
  }

  TEST_CASE("lr_field_frequency_redistribute", "[methods][thc][gw]") {
    // Compare pivot-tiled input -> rebalanced frequency slabs -> pivot tiles with the
    // original integer-valued data. The sole extra owner must move to the last q.
    auto& comm = utils::make_unit_test_mpi_context()->comm;
    long ranks = comm.size(), nq = ranks - 1;
    if (ranks < 3) { WARN("frequency redistribution requires at least 3 ranks"); return; }
    std::vector<double> cost(nq, 0.54);
    cost.back() = 1.;
    using cache = solvers::lr_w_irrep_cache;
    auto [q,lo,hi] = cache::frequency_slice(7, ranks, comm.rank(), cost);
    auto tile = math::nda::make_distributed_array<nda::array<ComplexType,4>>(
        comm, {1,1,ranks,1}, {7,nq,ranks,2});
    cache::matrices split(std::addressof(comm), {ranks,1,1,1}, tile.global_shape(),
                          {hi-lo,1,ranks,2}, {lo,q,0,0}, {1,1,ranks,2});
    for (long i = 0; i < long(tile.local().size()); ++i)
      tile.local().data()[i] = ComplexType(i+1,comm.rank());
    nda::array<ComplexType,4> original(tile.local());
    math::nda::redistribute(tile,split);
    tile.local() = ComplexType{};
    math::nda::redistribute(split,tile);
    REQUIRE((comm.rank() != ranks-1 || q == nq-1));
    double error = 0.;
    for (long i = 0; i < long(original.size()); ++i)
      error += std::norm(tile.local().data()[i] - original.data()[i]);
    REQUIRE(error == 0.);
  }

  TEST_CASE("thc_g0w0_qe_bdft", "[methods][thc][gw][qe][bdft]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    imag_axes_ft::IAFT ft(1000, 1.2, imag_axes_ft::ir_basis, "high");
    std::string output = "coqui";

    auto solve_thc_g0w0 = [&](std::shared_ptr<mf::MF> &mf) {
      solvers::hf_t hf;
      solvers::gw_t gw(&ft, "ignore_g0", output);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "ignore_g0");

      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*24, "", "incore", "", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);
      qp_params_t qp_params("sc", "pade", 18, 0.0001, 1e-8, "evscf");
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(mpi_context, ft, output);
      [[maybe_unused]] double e_hf = qp_scf_loop(mb_state, eri, ft, qp_params,
                                      solvers::mb_solver_t(&hf,&gw,&scr_eri), &iter_sol, 1, false, 1e-8);
      mpi_context->comm.barrier();

      nda::array<ComplexType, 3> E_ska;
      {
        h5::file file(output+".mbpt.h5", 'r');
        auto scf_grp = h5::group(file).open_group("scf");
        auto iter_grp = scf_grp.open_group("iter1");
        nda::h5_read(iter_grp, "E_ska", E_ska);
      }
      /**
       * Reference value is obtained from Chol-G0W0 with ERIs converge to 1e-10.
       * The accuracy is roughly 1e-5 at alpha=24 for this system in the presence of AC.
       **/
      int homo = int(mf->nelec()/2 - 1);
      int lumo = int(mf->nelec()/2);
      app_log(2, "E_ska at k = 0: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              E_ska(0,0,homo-1).real(), E_ska(0,0,homo).real(),
              E_ska(0,0,lumo).real(), E_ska(0,0,lumo+1).real());
      VALUE_EQUAL(E_ska(0,0,homo-1).real(), -1.959166853350, 1e-5);
      VALUE_EQUAL(E_ska(0,0,homo).real(), -0.343590135344, 1e-5);
      VALUE_EQUAL(E_ska(0,0,lumo).real(), 0.769452793794, 1e-5);
      VALUE_EQUAL(E_ska(0,0,lumo+1).real(), 0.819356108320, 1e-5);

      app_log(2, "E_ska at k = 1: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              E_ska(0,1,homo-1).real(), E_ska(0,1,homo).real(),
              E_ska(0,1,lumo).real(), E_ska(0,1,lumo+1).real());
      VALUE_EQUAL(E_ska(0,1,homo-1).real(), -1.949608656698, 1e-5);
      VALUE_EQUAL(E_ska(0,1,homo).real(), -0.234561625134, 1e-5);
      VALUE_EQUAL(E_ska(0,1,lumo).real(), 0.332168314756, 1e-5);
      VALUE_EQUAL(E_ska(0,1,lumo+1).real(), 0.691491471197, 1e-5);
      mpi_context->comm.barrier();

      if (mpi_context->comm.root()) {
        remove((output+".mbpt.h5").c_str());
      }
      mpi_context->comm.barrier();
    };

    SECTION("nosym_qe") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222"));
      solve_thc_g0w0(mf);
    }
    SECTION("sym_qe") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222_sym"));
      solve_thc_g0w0(mf);
    }
    SECTION("nosym_bdft") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "bdft_lih222"));
      solve_thc_g0w0(mf);
    }
    SECTION("sym_bdft") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "bdft_lih222_sym"));
      solve_thc_g0w0(mf);
    }
  }

  TEST_CASE("thc_gw_qe", "[methods][thc][gw][qe]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    auto solve_thc_gw = [&](
      std::shared_ptr<mf::MF> &mf, double wmax, bool chol_eri_hf=false) {

      imag_axes_ft::IAFT ft(1000, wmax, imag_axes_ft::ir_basis, "high");
      std::string output = "coqui";

      solvers::hf_t hf;
      solvers::gw_t gw(&ft, "ignore_g0", output);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "ignore_g0");
      simple_dyson dyson(mf.get(), &ft);
      MBState mb_state(mpi_context, ft, output);

      /**
       * Reference value is obtained from Chol-GW with ERIs converge to 1e-10.
       * The accuracy is roughly 1e-5 at alpha=20 for this system.
       **/
      double e_hf;
      double e_corr;
      if (!chol_eri_hf) {
        thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd() * 20, "", "incore", "", "bdft",
                                                   1e-10, mf->ecutrho(), 1, 1024));
        auto eri = mb_eri_t(thc, thc);
        iter_scf::iter_scf_t iter_sol("damping");
        std::tie(e_hf, e_corr) = scf_loop(mb_state, dyson, eri, ft,
                                          solvers::mb_solver_t(&hf,&gw,&scr_eri), &iter_sol,
                                          1, false, 1e-9, true);
      } else {
        thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd() * 20, "", "incore", "", "bdft",
                                                   1e-10, mf->ecutrho(), 1, 1024));
        chol_reader_t chol(mf, methods::make_chol_reader_ptree(1e-10, mf->ecutrho(), 32, "./"));
        iter_scf::iter_scf_t iter_sol("damping");
        auto eri = mb_eri_t(chol, thc);
        std::tie(e_hf, e_corr) = scf_loop(mb_state, dyson, eri, ft,
                                          solvers::mb_solver_t(&hf,&gw,&scr_eri), &iter_sol,
                                          1, false, 1e-9, true);
      }

      VALUE_EQUAL(e_hf, -4.224737908935479, 1e-5);
      VALUE_EQUAL(e_corr, -0.11256940748889475, 1e-5);
      mpi_context->comm.barrier();

      if (mpi_context->comm.root()) {
        remove((output+".mbpt.h5").c_str());
        if (chol_eri_hf) {
          remove("chol_info.h5");
          for (size_t ik = 0; ik < mf->nqpts(); ++ik) {
            std::string fname = "Vq"+std::to_string(ik)+".h5";
            remove(fname.c_str());
          }
        }
      }
      mpi_context->comm.barrier();
    };

    SECTION("nosym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222"));
      solve_thc_gw(mf, 1.2);
    }
    SECTION("sym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222_sym"));
      solve_thc_gw(mf, 1.2);
      solve_thc_gw(mf, 12.0);
    }
    SECTION("nosym_mix_eri") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222"));
      solve_thc_gw(mf, 1.2, true);
    }

  }

  // eps_inv head of a Hermitian W(tau, q) in the pivot basis, summed from the selected block pairs only (selection of the unordered
  // pair orbits: block pair (o, o') with o <= o', diagonal blocks whole, the rest of the tile zero) vs the dense head of the whole W.
  // Negative control: the selected half summed without the selection (as the dense path does) is off by O(1).
  // Runs on one rank (the closed THC pivots of qe_lih222_sym need one tile).
  TEST_CASE("eps_inv_head_unordered_pair_orbits_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    if (mpi->comm.size() != 1) { app_log(2, "eps_inv_head_unordered_pair_orbits_qe skipped: one rank only"); return; }
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
    std::string pivot_file = "pivots_closed_head_lih222.h5", pivot_seed = "pivots_seed_head_lih222.h5";
    write_closed_pivots(mpi, mf, 8, pivot_file, pivot_seed);
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);

    long NP = thc.Np(), nq = mf->nqpts_ibz(), nx = 2;
    auto const& ps = thc.pivot_symmetry();
    pair_orbit_selection_t sel;
    sel.block_start = ps.block_start;
    sel.block_start.push_back(NP);
    long nb = sel.block_start.size() - 1;
    sel.block_of.assign(NP, 0);
    for (long o = 0; o < nb; ++o) for (long p = sel.block_start[o]; p < sel.block_start[o + 1]; ++p) sel.block_of[p] = o;
    sel.selected = nda::array<bool, 2>(nb, nb);
    for (long o = 0; o < nb; ++o) for (long o2 = 0; o2 < nb; ++o2) sel.selected(o, o2) = (o <= o2);

    auto dW = math::nda::make_distributed_array<nda::array<ComplexType, 4>>(mpi->comm, {1, 1, 1, 1}, {nx, nq, NP, NP}, {nx, nq, NP, NP});
    auto dW_half = math::nda::make_distributed_array<nda::array<ComplexType, 4>>(mpi->comm, {1, 1, 1, 1}, {nx, nq, NP, NP}, {nx, nq, NP, NP});
    nda::array<ComplexType, 2> A(NP, NP);
    for (long ix = 0; ix < nx; ++ix) for (long iq = 0; iq < nq; ++iq) {
      for (long i = 0; i < NP; ++i) for (long j = 0; j < NP; ++j) A(i, j) = ComplexType(std::sin(1.3 * i + 0.7 * j + ix + 2 * iq), std::cos(0.9 * i - 1.1 * j + iq));
      for (long i = 0; i < NP; ++i) for (long j = 0; j < NP; ++j) {
        ComplexType w = A(i, j) + std::conj(A(j, i));   // Hermitian
        dW.local()(ix, iq, i, j) = w;
        dW_half.local()(ix, iq, i, j) = sel(i, j) ? w : ComplexType(0.0);
      }
    }
    auto dense = methods::solvers::div_utils::eval_eps_inv_q(dW, thc, *mf);
    auto weighted = methods::solvers::div_utils::eval_eps_inv_q(dW_half, thc, *mf, nullptr, &sel);
    auto unweighted = methods::solvers::div_utils::eval_eps_inv_q(dW_half, thc, *mf);
    double scale = nda::frobenius_norm(dense);
    double d_weighted = nda::frobenius_norm(weighted - dense) / scale;
    double d_unweighted = nda::frobenius_norm(unweighted - dense) / scale;
    app_log(2, "eps_inv head, half tile vs dense: weighted {:.3e}, unweighted (negative control) {:.3e}", d_weighted, d_unweighted);
    REQUIRE(d_weighted < 1e-12);
    REQUIRE(d_unweighted > 1e-2);
    mpi->comm.barrier();
    if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); }
    mpi->comm.barrier();
  }

  // response_stars::project_little_group on random matrices M(τ, s, k_rep, i, j) vs the invariance in the pivot basis that the pair-orbit
  // unpacking assumes: A = X M X†, A(P,Q) = χ_g phase_P conj(phase_Q) A(gP,gQ) for every g of the little group of k_rep (transposed, with
  // η, for g with time reversal). The pivot maps are independent of the band matrices that the average uses.
  // Negative control: the defect of the random matrices is O(1). A second call, on the invariant matrices plus 1e-10 noise, removes a share
  // of the size of the noise. The limit 1e-12 is round-off (measured 1e-14). Closed THC pivots of qe_si333_sym.
  TEST_CASE("project_little_group_response_stars_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf_ibz = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_si333_sym"));
    std::string pivot_file = "pivots_closed_stars_si333.h5", pivot_seed = "pivots_seed_stars_si333.h5";
    write_closed_pivots(mpi, mf_ibz, 8, pivot_file, pivot_seed);
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf_ibz->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc_ibz(mf_ibz, pt_thc);
    auto mf = std::make_shared<mf::MF>(mf::bdft::bdft_readonly(mf_ibz));
    auto thc = thc_reader_t::make_parent_unfold_view(mf, thc_ibz);
    // 1. All operations (24, T_d: the fixture is made with force_symmorphic) with χ_g = det R, a one-dimensional
    //    representation
    auto ops = mf::parent_symmetry_ops(mf::parent_symmetry_from_mf(*mf_ibz), *mf);
    std::vector<ComplexType> det, one(ops.size(), 1.0);
    for (auto const& o : ops) {
      auto const& R = o.R;
      det.push_back(R(0,0)*(R(1,1)*R(2,2) - R(1,2)*R(2,1)) - R(0,1)*(R(1,0)*R(2,2) - R(1,2)*R(2,0)) +
                           R(0,2)*(R(1,0)*R(2,1) - R(1,1)*R(2,0)));
    }
    response_stars stars(thc, ops, {0.0, 0.0, 0.0});
    const long nrep = stars.k.representatives.size(), nb = mf->nbnd(), NP = thc.Np(), nt = 2;
    REQUIRE(stars.k.target.size() > stars.k.rep.size());

    // 2. ||A - g A|| / ||A|| over the little groups
    auto defect = [&](auto const& M, star_character const& c) {
      double num = 0.0, den = 0.0;
      nda::array<ComplexType, 2> A(NP, NP), XM(NP, nb);
      for (long i = stars.k.rep.size(); i < long(stars.k.target.size()); ++i) for (long it = 0; it < nt; ++it) {
        const long ik = stars.k.target[i];
        nda::array<ComplexType, 2> X(thc.X(0, 0, ik)), Mk(M(it, 0, stars.k.slot[ik], nda::ellipsis{}));
        nda::blas::gemm(ComplexType(1), X, Mk, ComplexType(0), XM);
        nda::blas::gemm(ComplexType(1), XM, nda::dagger(X), ComplexType(0), A);
        const ComplexType sign = std::conj(c.chi[stars.k.operation[i]]) * double(stars.k.anti[i] ? c.eta : 1);
        for (long P = 0; P < NP; ++P) for (long Q = 0; Q < NP; ++Q) {
          const long gP = stars.piv.k_perm(i, P), gQ = stars.piv.k_perm(i, Q);
          ComplexType image = sign * stars.piv.k_phase(i, P) * std::conj(stars.piv.k_phase(i, Q)) * (stars.k.anti[i] ? A(gQ, gP) : A(gP, gQ));
          num += std::norm(A(P, Q) - image);
          den += std::norm(A(P, Q));
        }
      }
      return std::sqrt(num / den);
    };

    // 3. χ = 1 and χ = det R, η = ±1
    using view_5d_t = nda::array_view<ComplexType, 5>;
    auto sM = math::shm::make_shared_array<view_5d_t>(*mpi, {nt, 1, nrep, nb, nb});
    std::srand(7);
    auto random = [] { return ComplexType(std::rand() / double(RAND_MAX) - 0.5, std::rand() / double(RAND_MAX) - 0.5); };
    for (auto const* chi : {&one, &det}) for (int eta : {1, -1}) {
      const star_character c{*chi, eta};
      auto M = sM.local();
      // the same random numbers on every node; one rank of a node writes its copy
      if (mpi->node_comm.root())
        for (auto& x : M) x = random();
      sM.node_sync();
      const double before = defect(M, c);
      const double removed = stars.project_little_group(*mpi, sM, c);
      const double after = defect(M, c);
      mpi->node_comm.barrier();   // every rank has read M before it changes
      if (mpi->node_comm.root())
        for (auto& x : M) x += 1e-10 * random();
      sM.node_sync();
      const double removed_noise = stars.project_little_group(*mpi, sM, c);
      app_log(2, "project_little_group_response_stars: chi = det {}, eta {}: defect {:.3e} -> {:.3e}, removed {:.3e}, then {:.3e}",
              chi == &det, eta, before, after, removed, removed_noise);
      REQUIRE(before > 1e-1);
      REQUIRE(removed > 1e-1);
      REQUIRE(after < 1e-12);
      REQUIRE(removed_noise < 1e-9);
    }
    mpi->comm.barrier();
    if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); }
    mpi->comm.barrier();
  }

  // thc_solver_comm::lift_left_factor_node + primary_to_aux_row_groups (stage 2 on the selected sub-blocks of the tile, one gemm per run of
  // selected columns of a closed block) vs thc_solver_comm::primary_to_aux (dense lift) on the selected block pairs of an irregular selection (o == o' or
  // o < o' on even o + o'), random G(k_ibz, i, j). The unselected entries are not written (they keep a sentinel).
  // Negative control: the same lift with the last run of every row group dropped differs from the dense lift by O(1) on the selection.
  // Runs on one rank (one tile) with the closed THC pivots of qe_lih222_sym.
  TEST_CASE("primary_to_aux_row_groups_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    if (mpi->comm.size() != 1) { app_log(2, "primary_to_aux_row_groups_qe skipped: one rank only"); return; }
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
    std::string pivot_file = "pivots_closed_lift_lih222.h5", pivot_seed = "pivots_seed_lift_lih222.h5";
    write_closed_pivots(mpi, mf, 8, pivot_file, pivot_seed);
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);

    long NP = thc.Np(), ns = mf->nspin(), nkibz = mf->nkpts_ibz(), nbnd = mf->nbnd();
    auto const& ps = thc.pivot_symmetry();
    auto sel = make_pair_orbit_selection(ps, {0, NP}, {0, NP});   // one tile; the selection is then overwritten by an irregular one
    long nblk = sel.n_blocks();
    sel.selected = nda::array<bool, 2>(nblk, nblk);
    for (long o = 0; o < nblk; ++o) for (long o2 = 0; o2 < nblk; ++o2) sel.selected(o, o2) = (o == o2) or ((o < o2) == ((o + o2) % 2 == 0));

    nda::array<ComplexType, 4> G(ns, nkibz, nbnd, nbnd);
    for (long is = 0; is < ns; ++is) for (long ik = 0; ik < nkibz; ++ik) for (long a = 0; a < nbnd; ++a) for (long b = 0; b < nbnd; ++b)
      G(is, ik, a, b) = ComplexType(std::sin(1.3 * a + 0.7 * b + ik + 2 * is), std::cos(0.9 * a - 1.1 * b + ik));
    auto make_d = [&]() { return math::nda::make_distributed_array<nda::array<ComplexType, 4>>(mpi->comm, {1, 1, 1, 1}, {ns, nkibz, NP, NP}, {ns, nkibz, NP, NP}); };
    auto d_dense = make_d(), d_groups = make_d(), d_cut = make_d();
    d_groups.local() = ComplexType(7.0, 7.0);
    d_cut.local() = ComplexType(7.0, 7.0);
    methods::solvers::thc_solver_comm::primary_to_aux(0, 0, G, d_dense, thc, mf->kp_to_ibz(), mf->kp_trev());
    auto groups = sel.row_groups(0, NP, 0, NP);
    // Stage 1 of the node (one tile: all NP rows) into a node-shared buffer, then stage 2 on the row groups
    namespace sc = methods::solvers;
    auto node_comm = mpi->comm.split_shared();
    auto rows = sc::thc_solver_comm::make_node_rows(node_comm, 0, NP);
    math::shm::shared_array<nda::array<ComplexType, 4>> sA(std::addressof(node_comm), {ns, nkibz, rows.nrows, nbnd}, false);
    sc::thc_solver_comm::lift_left_factor_node(G, thc, mf->kp_to_ibz(), mf->kp_trev(), rows, sA);
    sA.node_sync();
    sc::thc_solver_comm::primary_to_aux_row_groups(d_groups, thc, groups, sA.local(), rows.row_of(0));
    auto groups_cut = groups;
    for (auto& g : groups_cut) if (not g.runs.empty()) g.runs.pop_back();
    sc::thc_solver_comm::primary_to_aux_row_groups(d_cut, thc, groups_cut, sA.local(), rows.row_of(0));

    // row_groups on an interior tile (blocks 1..2 by blocks 1..3) vs local_mask: every (row, run) pair is selected and the runs cover
    // all selected local columns of the row
    {
      REQUIRE(nblk >= 4);
      long P0 = sel.block_start[1], NPt = sel.block_start[3] - P0, Q0 = sel.block_start[1], NQt = sel.block_start[4] - Q0;
      auto mask = sel.local_mask(P0, NPt, Q0, NQt);
      long n_covered = 0, n_selected = 0;
      for (auto const& g : sel.row_groups(P0, NPt, Q0, NQt))
        for (long r = g.row0; r < g.row0 + g.nrow; ++r) {
          for (auto const& run : g.runs) for (long c = run[0]; c < run[1]; ++c) { REQUIRE(mask(r, c)); ++n_covered; }
          for (long c = 0; c < NQt; ++c) if (mask(r, c)) ++n_selected;
        }
      REQUIRE(n_covered == n_selected);
    }

    double n_ref = 0.0, n_diff = 0.0, n_cut = 0.0, n_unsel = 0.0;
    for (long is = 0; is < ns; ++is) for (long ik = 0; ik < nkibz; ++ik) for (long P = 0; P < NP; ++P) for (long Q = 0; Q < NP; ++Q) {
      auto ref = d_dense.local()(is, ik, P, Q);
      if (sel(P, Q)) {
        n_ref += std::norm(ref);
        n_diff += std::norm(d_groups.local()(is, ik, P, Q) - ref);
        n_cut += std::norm(d_cut.local()(is, ik, P, Q) - ref);
      } else {
        n_unsel += std::norm(d_groups.local()(is, ik, P, Q) - ComplexType(7.0, 7.0));
      }
    }
    double rel = std::sqrt(n_diff / n_ref), rel_cut = std::sqrt(n_cut / n_ref);
    app_log(2, "row-group lift vs dense lift on the selected pairs: {:.3e}; last run dropped (negative control): {:.3e}; unselected entries touched: {:.3e}", rel, rel_cut, std::sqrt(n_unsel));
    REQUIRE(rel < 1e-13);
    REQUIRE(rel_cut > 1e-2);
    REQUIRE(n_unsel == 0.0);
    mpi->comm.barrier();
    if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); }
    mpi->comm.barrier();
  }

  // thc_solver_comm::lift_left_factor_node (stage 1 X O of the lift, once per node into a node-shared buffer) + primary_to_aux_row_groups reading it
  // vs the dense thc_solver_comm::primary_to_aux of the same tile, on an irregular selection, random G(k_ibz, i, j), on a (np_P, np_Q) rank grid whose
  // tiles are cut at closed-block starts (np_P = np_Q = 1 on one rank, 2 x 2 on four ranks, ...): ranks of one node share the buffer, each reads
  // the rows of its own P chunk. Relative L2 difference over the selected entries of every rank (round-off: the gemm shapes differ).
  // Negative control: the same lift with the rows of the first half of the node buffer zeroed after the node sync differs by O(1).
  // Skipped when the grid has more tiles than closed blocks.
  TEST_CASE("lift_left_factor_node_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
    std::string pivot_file = "pivots_closed_node_lih222.h5", pivot_seed = "pivots_seed_node_lih222.h5";
    write_closed_pivots(mpi, mf, 8, pivot_file, pivot_seed);
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);

    long NP = thc.Np(), ns = mf->nspin(), nkibz = mf->nkpts_ibz(), nbnd = mf->nbnd();
    auto const& ps = thc.pivot_symmetry();
    int np = mpi->comm.size();
    int np_P = 1;
    for (int i = 1; i * i <= np; ++i) if (np % i == 0) np_P = i;   // the divisor of np closest to sqrt(np) from below
    int np_Q = np / np_P;
    long nblk = ps.block_start.size();
    if (nblk < std::max(np_P, np_Q)) {
      app_log(2, "lift_left_factor_node_qe skipped: {} closed blocks, grid ({}, {})", nblk, np_P, np_Q);
    } else {
      // Tile cuts at closed-block starts
      auto cut = [&](int n, int i) { return (i == n) ? NP : long(ps.block_start[(i * nblk) / n]); };
      int ip = mpi->comm.rank() / np_Q, iq = mpi->comm.rank() % np_Q;   // Q fastest, as the Pi grid
      long P0 = cut(np_P, ip), NPl = cut(np_P, ip + 1) - P0, Q0 = cut(np_Q, iq), NQl = cut(np_Q, iq + 1) - Q0;
      auto sel = make_pair_orbit_selection(ps, {0, NP}, {0, NP});
      long nb_sel = sel.n_blocks();
      sel.selected = nda::array<bool, 2>(nb_sel, nb_sel);
      for (long o = 0; o < nb_sel; ++o) for (long o2 = 0; o2 < nb_sel; ++o2) sel.selected(o, o2) = (o == o2) or ((o < o2) == ((o + o2) % 2 == 0));
      auto groups = sel.row_groups(P0, NPl, Q0, NQl);

      nda::array<ComplexType, 4> G(ns, nkibz, nbnd, nbnd);
      for (long is = 0; is < ns; ++is) for (long ik = 0; ik < nkibz; ++ik) for (long a = 0; a < nbnd; ++a) for (long b = 0; b < nbnd; ++b)
        G(is, ik, a, b) = ComplexType(std::sin(1.3 * a + 0.7 * b + ik + 2 * is), std::cos(0.9 * a - 1.1 * b + ik));
      auto make_d = [&]() {
        return memory::darray_t<nda::array<ComplexType, 4>, mpi3::communicator>(
            std::addressof(mpi->comm), {1, 1, np_P, np_Q}, {ns, nkibz, NP, NP}, {ns, nkibz, NPl, NQl}, {0, 0, P0, Q0}, {1, 1, 1, 1});
      };
      auto d_ref = make_d(), d_node = make_d(), d_bad = make_d();
      namespace sc = methods::solvers;
      sc::thc_solver_comm::primary_to_aux(0, 0, G, d_ref, thc, mf->kp_to_ibz(), mf->kp_trev());

      auto node_comm = mpi->comm.split_shared();
      auto rows = sc::thc_solver_comm::make_node_rows(node_comm, P0, NPl);
      math::shm::shared_array<nda::array<ComplexType, 4>> sA(std::addressof(node_comm), {ns, nkibz, rows.nrows, nbnd}, false);
      sc::thc_solver_comm::lift_left_factor_node(G, thc, mf->kp_to_ibz(), mf->kp_trev(), rows, sA);
      sA.node_sync();
      sc::thc_solver_comm::primary_to_aux_row_groups(d_node, thc, groups, sA.local(), rows.row_of(P0));
      // negative control: the first half of the node rows lost
      sA.node_sync();
      if (node_comm.root()) {
        auto A_loc = sA.local();
        A_loc(nda::range::all, nda::range::all, nda::range(0, std::max(1L, rows.nrows / 2)), nda::range::all) = ComplexType(0.0);
      }
      sA.node_sync();
      sc::thc_solver_comm::primary_to_aux_row_groups(d_bad, thc, groups, sA.local(), rows.row_of(P0));

      double sums[3] = {0.0, 0.0, 0.0};   // ||ref||^2, ||node - ref||^2, ||bad - ref||^2 over the selected entries of this rank
      for (long is = 0; is < ns; ++is) for (long ik = 0; ik < nkibz; ++ik) for (long P = 0; P < NPl; ++P) for (long Q = 0; Q < NQl; ++Q)
        if (sel(P0 + P, Q0 + Q)) {
          auto ref = d_ref.local()(is, ik, P, Q);
          sums[0] += std::norm(ref);
          sums[1] += std::norm(d_node.local()(is, ik, P, Q) - ref);
          sums[2] += std::norm(d_bad.local()(is, ik, P, Q) - ref);
        }
      mpi->comm.all_reduce_in_place_n(sums, 3, std::plus<>{});
      double rel = std::sqrt(sums[1] / sums[0]), rel_bad = std::sqrt(sums[2] / sums[0]);
      app_log(2, "node-shared stage 1 + row-group stage 2 vs dense lift on {} x {} ranks: {:.3e}; first half of the node rows lost (negative control): {:.3e}", np_P, np_Q, rel, rel_bad);
      REQUIRE(sums[0] > 0.0);
      REQUIRE(rel < 1e-13);
      REQUIRE(rel_bad > 1e-2);
    }
    mpi->comm.barrier();
    if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); }
    mpi->comm.barrier();
  }

  // thc_solver_comm::two_stage_a2p_t (Sigma_uv -> Sigma_ij of the unordered pair orbits, k-points of a P row split over its ranks: Y reduce
  // over the P row, C reduce over the node ranks of the Q column) vs the dense C(s,k) = X(s,k)^H M(s,k) X(s,k), M = Sigma_PQ on the selected
  // entries and 0 elsewhere (an irregular selection, deterministic Sigma_PQ of the global indices, a sentinel on the unselected entries of
  // the tile), on every (np_P, np_Q) grid with np_P np_Q = np and no more tiles per axis than closed blocks. Relative L2 difference over all
  // (s, k) of the node window; round-off only (the gemm shapes and the sum order differ). Both reduces do nothing on one rank, so the test
  // runs on np >= 2; it covers np_Q > nk_ibz when the grid allows it. The windows of the nodes are summed.
  // Negative control: the same projection with the window slab of one k-point zeroed afterwards differs by O(1).
  TEST_CASE("unordered_a2p_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
    std::string pivot_file = "pivots_closed_a2p_lih222.h5", pivot_seed = "pivots_seed_a2p_lih222.h5";
    write_closed_pivots(mpi, mf, 8, pivot_file, pivot_seed);
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);

    long NP = thc.Np(), ns = mf->nspin(), nkibz = mf->nkpts_ibz(), nbnd = mf->nbnd();
    auto const& ps = thc.pivot_symmetry();
    int np = mpi->comm.size();
    long nblk = ps.block_start.size();
    auto sel = make_pair_orbit_selection(ps, {0, NP}, {0, NP});
    long nb_sel = sel.n_blocks();
    sel.selected = nda::array<bool, 2>(nb_sel, nb_sel);
    for (long o = 0; o < nb_sel; ++o) for (long o2 = 0; o2 < nb_sel; ++o2) sel.selected(o, o2) = (o == o2) or ((o < o2) == ((o + o2) % 2 == 0));
    auto Sigma_PQ = [&](long is, long ik, long P, long Q) {
      return ComplexType(std::sin(0.7 * P + 1.9 * Q + ik + 2 * is), std::cos(1.1 * P - 0.6 * Q + 0.5 * ik));
    };
    // Dense reference, the same on every rank
    nda::array<ComplexType, 4> C_ref(ns, nkibz, nbnd, nbnd);
    for (long is = 0; is < ns; ++is) for (long ik = 0; ik < nkibz; ++ik) {
      nda::matrix<ComplexType> M(NP, NP);
      for (long P = 0; P < NP; ++P) for (long Q = 0; Q < NP; ++Q) M(P, Q) = sel(P, Q) ? Sigma_PQ(is, ik, P, Q) : ComplexType(0.0);
      nda::matrix<ComplexType> X = thc.X(is, 0, ik);
      C_ref(is, ik, nda::ellipsis{}) = nda::dagger(X) * M * X;
    }
    struct null_timer_t { void start(char const*) {} void stop(char const*) {} } timer;
    auto node_comm = mpi->comm.split_shared();
    int n_grids = 0;
    for (int np_P = 1; np_P <= np; ++np_P) {
      if (np % np_P != 0) continue;
      int np_Q = np / np_P;
      if (nblk < std::max(np_P, np_Q)) continue;
      ++n_grids;
      auto cut = [&](int n, int i) { return (i == n) ? NP : long(ps.block_start[(i * nblk) / n]); };
      int ip = mpi->comm.rank() / np_Q, iq = mpi->comm.rank() % np_Q;   // Q fastest, as the Pi grid
      long P0 = cut(np_P, ip), NPl = cut(np_P, ip + 1) - P0, Q0 = cut(np_Q, iq), NQl = cut(np_Q, iq + 1) - Q0;
      auto groups = sel.row_groups(P0, NPl, Q0, NQl);
      nda::array<ComplexType, 4> Sigma_tile(ns, nkibz, NPl, NQl);
      for (long is = 0; is < ns; ++is) for (long ik = 0; ik < nkibz; ++ik) for (long P = 0; P < NPl; ++P) for (long Q = 0; Q < NQl; ++Q)
        Sigma_tile(is, ik, P, Q) = sel(P0 + P, Q0 + Q) ? Sigma_PQ(is, ik, P0 + P, Q0 + Q) : ComplexType(5.0, 5.0);
      auto sS = math::shm::make_shared_array<nda::array_view<ComplexType, 5>>(*mpi, {2, ns, nkibz, nbnd, nbnd});
      sS.set_zero();
      namespace sc = methods::solvers;
      sc::thc_solver_comm::two_stage_a2p_t a2p(mpi->comm, np_Q, P0, Q0, NPl, ns, nbnd, sc::thc_solver_comm::a2p_k_list_t::identity(nkibz));
      sS.win().fence();
      a2p.project(Sigma_tile, thc, groups, sS, 1, timer, "", "", "", "");   // the slab it_global = 1 of 2
      sS.node_sync();
      sS.all_reduce();   // each node holds the sum of its own ranks
      double n_ref = 0.0, n_diff = 0.0, n_other = 0.0;
      for (long is = 0; is < ns; ++is) for (long ik = 0; ik < nkibz; ++ik) {
        n_ref += std::pow(nda::frobenius_norm(C_ref(is, ik, nda::ellipsis{})), 2);
        n_diff += std::pow(nda::frobenius_norm(sS.local()(1, is, ik, nda::ellipsis{}) - C_ref(is, ik, nda::ellipsis{})), 2);
        n_other += std::pow(nda::frobenius_norm(sS.local()(0, is, ik, nda::ellipsis{})), 2);   // the other slab stays zero
      }
      double rel = std::sqrt(n_diff / n_ref);
      app_log(2, "Sigma_uv -> Sigma_ij on a {} x {} grid (nk_ibz = {}): {:.3e}; the other tau slab touched: {:.3e}", np_P, np_Q, nkibz, rel, std::sqrt(n_other));
      REQUIRE(n_ref > 0.0);
      REQUIRE(rel < 1e-13);
      REQUIRE(n_other == 0.0);
      // negative control: one k-point of the slab lost
      sS.node_sync();
      if (node_comm.root()) sS.local()(1, 0, nkibz - 1, nda::ellipsis{}) = ComplexType(0.0);
      sS.node_sync();
      double n_bad = std::pow(nda::frobenius_norm(sS.local()(1, 0, nkibz - 1, nda::ellipsis{}) - C_ref(0, nkibz - 1, nda::ellipsis{})), 2);
      REQUIRE(std::sqrt(n_bad / n_ref) > 1e-2);
    }
    app_log(2, "unordered_a2p_qe: {} rank grids tested on {} ranks", n_grids, np);

    mpi->comm.barrier();
    if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); }
    mpi->comm.barrier();
  }

  // thc_solver_comm::two_stage_a2p_t in its linear-response form against the dense C(j) = X(k_left)^H M X(k_right), M = Sigma_PQ(k_aux) on the active entries (a
  // fixed pattern of blocks) and 0 elsewhere (a sentinel on the inactive entries of the tile). Synthetic X (a stand-in for the THC reader: any
  // number of spins and pivots), the k list of 3 entries with X(k+1) on the left, ragged tiles (several column runs per row group, row groups without any), every (np_P, np_Q) grid
  // with np_P np_Q = np, with Np = 37, 2 and 1 pivots (np_P, np_Q > Np leaves empty tiles on several grid rows, which must not share a communicator), ns = 1 and
  // 2. The projection is added twice. Relative L2 difference
  // over the list, round-off only; also into a window without the tau axis. Negative control: the projection with k_left = k_right differs from the reference by O(1).
  TEST_CASE("two_stage_a2p_synthetic", "[methods][thc][gw]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    namespace sc = methods::solvers;
    // stand-in of the THC reader: X(is, ip, k) of Np x nbnd
    struct fake_thc_t {
      long Np_, nbnd_;
      void thc_X_type() const {}
      nda::matrix<ComplexType> X(long is, long ip, long k) const {
        nda::matrix<ComplexType> x(Np_, nbnd_);
        for (long P = 0; P < Np_; ++P) for (long b = 0; b < nbnd_; ++b) x(P, b) = ComplexType(std::sin(0.3 * P + 0.9 * b + 1.7 * k + is + ip), std::cos(0.8 * P - 0.4 * b + 0.6 * k));
        return x;
      }
    };
    struct null_timer_t { void start(char const*) {} void stop(char const*) {} } timer;
    const long nbnd = 5, nkpts = 6;
    int np = mpi->comm.size();
    auto node_comm = mpi->comm.split_shared();
    std::vector<long> reps = {0, nkpts / 2, nkpts - 1};
    long nlist = long(reps.size());
    int n_cases = 0;
    for (long NP : {37L, 2L, 1L}) for (long ns : {1L, 2L}) {
      fake_thc_t thc{NP, nbnd};
      auto Sigma_PQ = [&](long is, long ik, long P, long Q) { return ComplexType(std::sin(0.7 * P + 1.9 * Q + ik + 2 * is), std::cos(1.1 * P - 0.6 * Q + 0.5 * ik)); };
      for (bool wrong_left : {false, true}) {
        for (int np_P = 1; np_P <= np; ++np_P) {
          if (np % np_P != 0) continue;
          int np_Q = np / np_P;
          auto cut = [&](int n, int i) { return itertools::chunk_range(0, NP, long(n), long(i)).first; };   // chunk_range of an empty chunk: first = NP
          auto cut_end = [&](int n, int i) { return itertools::chunk_range(0, NP, long(n), long(i)).second; };
          // active entries: a checkerboard of 3 x 4 blocks; every fifth block of 3 rows is inactive (its rows of Y are not written)
          auto is_active = [](long P, long Q) { return (P / 3) % 5 != 2 && (P / 3 + Q / 4) % 2 == 0; };
          nda::array<double, 2> active(NP, NP);
          for (long P = 0; P < NP; ++P) for (long Q = 0; Q < NP; ++Q) active(P, Q) = is_active(P, Q) ? 1.0 : 0.0;
          int ip = mpi->comm.rank() / np_Q, iq = mpi->comm.rank() % np_Q;
          long P0 = cut(np_P, ip), NPl = cut_end(np_P, ip) - P0, Q0 = cut(np_Q, iq), NQl = cut_end(np_Q, iq) - Q0;
          // the row groups of this tile: per block of 3 rows, the runs of its active local columns
          std::vector<sc::thc_solver_comm::a2p_group_t> groups;
          for (long p = 0; p < NPl;) {
            const long p_end = std::min(NPl, p + 3 - (P0 + p) % 3);
            sc::thc_solver_comm::a2p_group_t group{p, p_end - p, {}};
            for (long q = 0; q < NQl; ++q) {
              if (!is_active(P0 + p, Q0 + q)) continue;
              if (group.runs.empty() || group.runs.back()[1] != q) group.runs.push_back({q, q + 1});
              else ++group.runs.back()[1];
            }
            groups.push_back(std::move(group));
            p = p_end;
          }
          nda::array<ComplexType, 4> Sigma_tile(ns, nkpts, NPl, NQl);
          for (long is = 0; is < ns; ++is) for (long ik = 0; ik < nkpts; ++ik) for (long P = 0; P < NPl; ++P) for (long Q = 0; Q < NQl; ++Q)
            Sigma_tile(is, ik, P, Q) = active(P0 + P, Q0 + Q) != 0.0 ? Sigma_PQ(is, ik, P0 + P, Q0 + Q) : ComplexType(5.0, 5.0);
          long nk_out = nlist;
          sc::thc_solver_comm::a2p_k_list_t kl;
          for (long k : reps) { kl.k_aux.push_back(k); kl.k_right.push_back(k); kl.k_left.push_back(wrong_left ? k : (k + 1) % nkpts); }
          kl.nk_out = nk_out;
          auto sS = math::shm::make_shared_array<nda::array_view<ComplexType, 5>>(*mpi, {2, ns, nk_out, nbnd, nbnd});
          sS.set_zero();
          sc::thc_solver_comm::two_stage_a2p_t a2p(mpi->comm, np_Q, P0, Q0, NPl, ns, nbnd, kl);
          sS.win().fence();
          a2p.project(Sigma_tile, thc, groups, sS, 1, timer, "", "", "", "");
          a2p.project(Sigma_tile, thc, groups, sS, 1, timer, "", "", "", "");   // the window is added to: twice the projection
          sS.node_sync();
          sS.all_reduce();   // each node holds the sum of its own ranks
          // window without the tau axis (ns, nk_out, nbnd, nbnd), projected once
          auto sS4 = math::shm::make_shared_array<nda::array_view<ComplexType, 4>>(*mpi, {ns, nk_out, nbnd, nbnd});
          sS4.set_zero();
          sS4.win().fence();
          a2p.project(Sigma_tile, thc, groups, sS4, 0, timer, "", "", "", "");
          sS4.node_sync();
          sS4.all_reduce();
          double n_ref = 0.0, n_diff = 0.0, n_diff4 = 0.0, n_other = 0.0;
          for (long j = 0; j < nlist; ++j) for (long is = 0; is < ns; ++is) {
            long k = reps[j];
            nda::matrix<ComplexType> M(NP, NP);
            for (long P = 0; P < NP; ++P) for (long Q = 0; Q < NP; ++Q) M(P, Q) = active(P, Q) != 0.0 ? Sigma_PQ(is, k, P, Q) : ComplexType(0.0);
            nda::matrix<ComplexType> XL = thc.X(is, 0, (k + 1) % nkpts), XR = thc.X(is, 0, k);
            nda::matrix<ComplexType> C = 2.0 * (nda::dagger(XL) * M * XR);
            n_ref += std::pow(nda::frobenius_norm(C), 2);
            n_diff += std::pow(nda::frobenius_norm(sS.local()(1, is, j, nda::ellipsis{}) - C), 2);
            n_diff4 += std::pow(nda::frobenius_norm(2.0 * sS4.local()(is, j, nda::ellipsis{}) - C), 2);
          }
          for (long is = 0; is < ns; ++is) for (long k = 0; k < nk_out; ++k) n_other += std::pow(nda::frobenius_norm(sS.local()(0, is, k, nda::ellipsis{})), 2);
          double rel = std::sqrt(n_diff / n_ref);
          ++n_cases;
          if (wrong_left) {
            REQUIRE(rel > 1e-2);   // negative control
          } else {
            app_log(2, "two_stage_a2p: Np {}, ns {}, grid {} x {}: {:.3e}", NP, ns, np_P, np_Q, rel);
            REQUIRE(rel < 1e-13);
            REQUIRE(std::sqrt(n_diff4 / n_ref) < 1e-13);   // the window without the tau axis holds half of that sum
          }
          REQUIRE(n_ref > 0.0);
          REQUIRE(n_other == 0.0);   // the other tau slab stays zero
        }
      }
    }
    app_log(2, "two_stage_a2p_synthetic: {} cases on {} ranks", n_cases, np);
  }

  // pivot_collocation_defect (the predicate of the build-time check of thc_reader_t: X(k) = phase X(k_ibz)[perm]) on the collocation matrix
  // of the closed THC pivots of qe_lih222_sym: the defect is below pivot_collocation_tol; after scaling one row of X(k) at a k-point that is
  // not its IBZ representative by 1.01 the defect is above it (relative defect 1e-2 / |X| scale, about 1e-2); the same for a row of a
  // time-reversal image k-point, where the relation is X(k) = conj(X(kp_trev_pair(k))).
  TEST_CASE("pivot_collocation_defect_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    // at least one of the MFs has time-reversal image k-points
    long n_trev_mf = 0;   // number of tested MFs that have time-reversal image k-points
    for (std::string mf_key : {"qe_lih222_sym", "qe_lih223_sym"}) {
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, mf_key));
    std::string pivot_file = "pivots_closed_defect_lih222.h5", pivot_seed = "pivots_seed_defect_lih222.h5";
    write_closed_pivots(mpi, mf, 8, pivot_file, pivot_seed);
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);

    long NP = thc.Np(), ns = mf->nspin(), nk = mf->nkpts(), nbnd = mf->nbnd();
    auto const& ps = thc.pivot_symmetry();
    nda::array<ComplexType, 4> X_all(ns, nk, NP, nbnd);
    for (long is = 0; is < ns; ++is) for (long k = 0; k < nk; ++k) X_all(is, k, nda::ellipsis{}) = thc.X(is, 0, k);
    double defect = pivot_collocation_defect(*mf, ps, X_all, mpi->comm);
    // a k-point that is neither a time-reversal image nor its IBZ representative
    long k_bad = -1;
    for (long k = 0; k < nk - mf->nkpts_trev_pairs() and k_bad < 0; ++k) if (mf->kp_to_ibz(k) != k) k_bad = k;
    REQUIRE(k_bad >= 0);
    X_all(0, k_bad, 0, nda::range::all) *= 1.01;
    double defect_bad = pivot_collocation_defect(*mf, ps, X_all, mpi->comm);
    app_log(2, "pivot collocation defect: {:.3e} (tolerance {:.1e}); one row of X(k = {}) scaled by 1.01: {:.3e}", defect, pivot_collocation_tol, k_bad, defect_bad);
    REQUIRE(defect <= pivot_collocation_tol);
    REQUIRE(defect_bad > pivot_collocation_tol);
    // a time-reversal image k-point is covered by X(k) = conj(X(kp_trev_pair(k))): scaling one of its rows is detected (skipped if the MF has none)
    app_log(2, "pivot collocation defect: {} time-reversal pairs", mf->nkpts_trev_pairs());
    if (mf->nkpts_trev_pairs() > 0) {
      X_all(0, k_bad, 0, nda::range::all) /= 1.01;
      REQUIRE(pivot_collocation_defect(*mf, ps, X_all, mpi->comm) <= pivot_collocation_tol);
      long k_trev = nk - 1;
      REQUIRE(mf->kp_trev(k_trev));
      X_all(0, k_trev, 0, nda::range::all) *= 1.01;
      double defect_trev = pivot_collocation_defect(*mf, ps, X_all, mpi->comm);
      app_log(2, "pivot collocation defect, one row of the time-reversal image X(k = {}) scaled by 1.01: {:.3e}", k_trev, defect_trev);
      REQUIRE(defect_trev > pivot_collocation_tol);
    }
    mpi->comm.barrier();
    if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); }
    mpi->comm.barrier();
    if (mf->nkpts_trev_pairs() > 0) ++n_trev_mf;
    }
    REQUIRE(n_trev_mf > 0);   // the time-reversal branch is exercised
  }

  // pivot_symmetry tables held once per node: the k and q permutation and phase tables of thc.pivot_symmetry() (node-shared, rows filled
  // by the ranks of the node) equal those of a private build (make_pivot_symmetry without node_comm) entry by entry; a row that no rank
  // fills stays unwritten and would differ. Runs on every rank count.
  TEST_CASE("pivot_symmetry_node_shared_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223_sym"));
    std::string pivot_file = "pivots_closed_shared_lih223.h5", pivot_seed = "pivots_seed_shared_lih223.h5";
    write_closed_pivots(mpi, mf, 8, pivot_file, pivot_seed);
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);
    auto const& shared = thc.pivot_symmetry();
    nda::array<long, 1> pivots(thc.ri().size());
    pivots = thc.ri();
    auto priv = make_pivot_symmetry(*mf, pivots, thc.rho_g().mesh());
    app_log(2, "pivot_symmetry_node_shared_qe: {} k-points, {} q-points, {} pivots, {} ranks per node", mf->nkpts(), mf->nqpts(), thc.Np(),
            mpi->node_comm.size());
    REQUIRE(shared.k_perm.shape() == priv.k_perm.shape());
    REQUIRE(shared.q_perm.shape() == priv.q_perm.shape());
    for (long i = 0; i < priv.k_perm.extent(0); ++i)
      for (long P = 0; P < priv.k_perm.extent(1); ++P) {
        REQUIRE(shared.k_perm(i, P) == priv.k_perm(i, P));
        REQUIRE(shared.k_phase(i, P) == priv.k_phase(i, P));
      }
    for (long i = 0; i < priv.q_perm.extent(0); ++i)
      for (long P = 0; P < priv.q_perm.extent(1); ++P) {
        REQUIRE(shared.q_perm(i, P) == priv.q_perm(i, P));
        REQUIRE(shared.q_phase(i, P) == priv.q_phase(i, P));
      }
    mpi->comm.barrier();
    if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); }
    mpi->comm.barrier();
  }

  // pivot_permutation_ineligibility names the first condition of the fast path that fails (empty if none does): dump_w_to_h5 and an
  // out-of-core Coulomb kernel.
  TEST_CASE("pivot_permutation_ineligibility_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
    REQUIRE(solvers::scr_coulomb_t::pivot_permutation_ineligibility(*mf, true, false).empty());
    REQUIRE(solvers::scr_coulomb_t::pivot_permutation_ineligibility(*mf, true, true).find("dump_w_to_h5") != std::string::npos);
    REQUIRE(solvers::scr_coulomb_t::pivot_permutation_ineligibility(*mf, false, false).find("in core") != std::string::npos);
  }

  // fits_in_node_memory at the boundary: with 0.6 of the memory left to the job on the node the cache fits alone, and does not fit together with
  // other arrays of the same size (the margin of 0.4 covers the change of the free memory between the reads). In a Slurm job the memory limit is
  // below the free memory of an idle node: a cache between the two does not fit.
  TEST_CASE("fits_in_node_memory_boundary", "[methods][thc][gw][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    std::array<double, 2> left = utils::node_memory_left();
    mpi->node_comm.broadcast_n(left.data(), 2, 0);
    const double avail_node = std::min(left[0], left[1]);   // memory left to the job on this node, as read by the node root
    double cache_per_rank = 0.6 * avail_node / double(mpi->node_comm.size());
    REQUIRE(solvers::scr_coulomb_t::fits_in_node_memory(*mpi, cache_per_rank, 0.0));
    REQUIRE(not solvers::scr_coulomb_t::fits_in_node_memory(*mpi, cache_per_rank, cache_per_rank));
    if (1.02 * left[1] < left[0]) {
      REQUIRE(not solvers::scr_coulomb_t::fits_in_node_memory(*mpi, 1.02 * left[1] / double(mpi->node_comm.size()), 0.0));
    } else if (mpi->comm.root())
      WARN("the memory limit of the job is not below the free memory: its use is not tested here");
  }

  // head of the inverse dielectric function. The fast symmetry path (pivot_permutation) computes one of the blocks (o, o') and (o', o) of
  // Pi, W and Sigma_aux and takes the other as the conjugate transpose, solves W in the irrep blocks of the magnetic little group of q
  // (symmetric W) and works in real R space, so its results differ from the dense path (k-space Sigma, dense W solve; HF exchange by the
  // permutation in both) by the little-group asymmetry of the THC data and by the anti-Hermitian parts of Pi, W and Sigma_aux (round-off of
  // the THC fit and the block solve): the difference must be nonzero (the fast path is taken; Catch cannot read the log of the pair-orbit
  // counts) and below the tolerance, set from the value measured here (in the REQUIRE). Relative L2 differences ||X_fast - X_dense|| / ||X_dense||
  // of Sigma, F, Dm, the eps_inv head and the energies of one scGW iteration from G0. The G_R_reps cache is then dropped between Pi and Sigma
  // (Sigma lifts G itself, node_lift_t in eval_Sigma_all_perm) and the result must agree with the cached one to round-off. The k and q points
  // of this MF are all time-reversal even, so the trev rows of the maps are not tested (the GaP gate covers them). The comparison is skipped
  // when the (P, Q) grid of Pi_tau_perm_proc_grid has an axis with more ranks than closed blocks (4 blocks here: np 5, 7, 10, 11, 13-15 and
  // >= 17; the driver aborts there). Cache after a change of G: Pi cached G, G is scaled and Pi is evaluated again: Sigma with the new cache
  // equals Sigma of the same G without a cache. (The reset of an old cache when the new one does not fit has no test: the fit cannot be
  // forced without a test-only switch.)
  TEST_CASE("thc_gw_pivot_permutation_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
    std::string pivot_file = "pivots_closed_gw_lih222.h5", pivot_seed = "pivots_seed_gw_lih222.h5";
    auto cleanup = [&]() {
      mpi->comm.barrier();
      if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); remove("coqui_pp_dense.mbpt.h5"); remove("coqui_pp_fast.mbpt.h5"); }
      mpi->comm.barrier();
    };
    write_closed_pivots(mpi, mf, 8, pivot_file, pivot_seed);
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);
    imag_axes_ft::IAFT ft(1000, 1.2, imag_axes_ft::ir_basis, "high");
    long nblocks = thc.pivot_symmetry().block_start.size();
    auto [pgrid, bsize] = solvers::scr_coulomb_t::Pi_tau_perm_proc_grid(mpi->comm.size());
    auto why = solvers::scr_coulomb_t::pivot_permutation_ineligibility(*mf, thc.dZ_incore(), false);
    if (not why.empty() or nblocks < std::max(pgrid[2], pgrid[3])) {
      app_log(2, "thc_gw_pivot_permutation_qe skipped: {} closed blocks, grid {} x {}; {}", nblocks, pgrid[2], pgrid[3], why);
      cleanup();
      return;
    }

    struct result_t { nda::array<ComplexType, 5> Sigma; nda::array<ComplexType, 4> F, Dm; nda::array<ComplexType, 1> head; double e_hf, e_corr;
                      nda::array<ComplexType, 5> Sigma_nocache, Sigma_stale, Sigma_nevercached; };
    // fast: pivot_permutation of Pi, W and Sigma (else the dense path); drop_cache: after the scGW iteration, Pi (and its G_R_reps cache) is
    // evaluated again and Sigma is evaluated with the cache (Sigma) and without it (Sigma_nocache, which lifts G itself)
    auto run = [&](bool fast, std::string const& prefix, bool drop_cache = false, std::string const& div = "ignore_g0") {
      solvers::hf_t hf("ignore_g0", true);
      solvers::gw_t gw(&ft, div, prefix, fast);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", div, fast);
      simple_dyson dyson(mf.get(), &ft);
      MBState mb_state(mpi, ft, prefix);
      auto eri = mb_eri_t(thc, thc);
      iter_scf::iter_scf_t iter_sol("damping");
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf, &gw, &scr_eri), &iter_sol,
                                     1, false, 1e-9, true);
      result_t r{nda::array<ComplexType, 5>(mb_state.sSigma_tskij->local()), nda::array<ComplexType, 4>(mb_state.sF_skij->local()),
                 nda::array<ComplexType, 4>(mb_state.sDm_skij->local()), nda::array<ComplexType, 1>(*mb_state.eps_inv_head), e_hf, e_corr, {}, {}, {}};
      if (drop_cache) {
        scr_eri.update_w(mb_state, thc);
        REQUIRE(mb_state.G_R_reps.has_value());   // the cache fits in the memory of this node
        gw.evaluate(mb_state, thc, false);
        r.Sigma = nda::array<ComplexType, 5>(mb_state.sSigma_tskij->local());
        scr_eri.update_w(mb_state, thc);
        mb_state.G_R_reps.reset();
        gw.evaluate(mb_state, thc, false);
        r.Sigma_nocache = nda::array<ComplexType, 5>(mb_state.sSigma_tskij->local());
        // Cache after a change of G: Pi caches G, then G is changed and Pi caches the new G
        scr_eri.update_w(mb_state, thc);
        REQUIRE(mb_state.G_R_reps.has_value());
        {
          auto& sG = *mb_state.sG_tskij;
          sG.node_sync();
          auto [i0, i1] = itertools::chunk_range(0, sG.local().size(), mpi->node_comm.size(), mpi->node_comm.rank());
          for (long i = i0; i < i1; ++i) sG.local().data()[i] *= 1.05;
          sG.node_sync();
        }
        scr_eri.update_w(mb_state, thc);
        REQUIRE(mb_state.G_R_reps.has_value());
        gw.evaluate(mb_state, thc, false);
        r.Sigma_stale = nda::array<ComplexType, 5>(mb_state.sSigma_tskij->local());
        // the same G without a cache
        scr_eri.update_w(mb_state, thc);
        mb_state.G_R_reps.reset();
        gw.evaluate(mb_state, thc, false);
        r.Sigma_nevercached = nda::array<ComplexType, 5>(mb_state.sSigma_tskij->local());
      }
      mpi->comm.barrier();
      return r;
    };
    auto rel = [](auto const& A, auto const& B) {
      double d = 0.0, n = 0.0;
      for (long i = 0; i < A.size(); ++i) { d += std::norm(A.data()[i] - B.data()[i]); n += std::norm(B.data()[i]); }
      return std::sqrt(d / n);
    };
    auto dense = run(false, "coqui_pp_dense");
    auto fast = run(true, "coqui_pp_fast");
    double d_sigma = rel(fast.Sigma, dense.Sigma), d_F = rel(fast.F, dense.F), d_Dm = rel(fast.Dm, dense.Dm), d_head = rel(fast.head, dense.head);
    double d_e = std::max(std::abs(fast.e_hf - dense.e_hf), std::abs(fast.e_corr - dense.e_corr));
    app_log(2, "fast path vs dense: Sigma {:.3e}, F {:.3e}, Dm {:.3e}, eps_inv_head {:.3e}, |dE| {:.3e}", d_sigma, d_F, d_Dm, d_head, d_e);
    REQUIRE(d_sigma > 1e-16);            // the fast path is taken
    REQUIRE(d_sigma < 1e-6);
    REQUIRE(d_F < 1e-9);
    REQUIRE(d_Dm < 1e-8);
    REQUIRE(d_head < 1e-7);
    REQUIRE(d_e < 1e-7);
    // the q = 0 term of the screened head (in W(tau) and in the head eps^-1 - 1), on both paths
    auto dense_q0 = run(false, "coqui_pp_dense", false, "yukawa");
    auto fast_q0 = run(true, "coqui_pp_fast", false, "yukawa");
    double q_sigma = rel(fast_q0.Sigma, dense_q0.Sigma), q_head = rel(fast_q0.head, dense_q0.head);
    app_log(0, "yukawa, fast path vs dense: Sigma {:.3e}, eps_inv_head {:.3e}; yukawa vs ignore_g0: Sigma {:.3e}", q_sigma, q_head,
            rel(dense_q0.Sigma, dense.Sigma));
    REQUIRE(q_sigma < 1e-6);
    REQUIRE(q_head < 1e-7);
    REQUIRE(rel(dense_q0.Sigma, dense.Sigma) > 1e-3);
    // cached vs uncached G_R_reps: the same G and W, so the two Sigma agree to round-off
    auto nc = run(true, "coqui_pp_fast", true);
    double c_sigma = rel(nc.Sigma_nocache, nc.Sigma);
    app_log(2, "no G_R_reps cache vs cache: Sigma {:.3e}", c_sigma);
    REQUIRE(c_sigma < 1e-10);
    double s_sigma = rel(nc.Sigma_stale, nc.Sigma_nevercached);
    app_log(2, "new cache after a change of G vs no cache: Sigma {:.3e}", s_sigma);
    REQUIRE(s_sigma < 1e-12);
    cleanup();
  }

  // scGW iteration from G0 for mean fields with fractional translations (He3 in P3_121: screws; diamond Si: glides and
  // zone-boundary q with a projective little group). Per crystal, one THC with orbit-closed pivots and three runs:
  //  fast:  pivot_permutation (pair orbits, irrep blocks of the little groups), symmetry mean field;
  //  dense: the same THC without pivot_permutation;
  //  twin:  the mean field without symmetry (the same QE input with nosym and noinv) on the same pivots, dense.
  // fast against dense: Sigma, F, Dm, eps_inv head (relative L2) and energies. fast against twin: energies and, at every
  // IBZ k, the traces of Sigma, F, Dm over the degenerate multiplets (invariant under the choice of orbitals).
  // The THC mesh must be that of both mean fields: ecut = f ecutrho with f = 0.82 (He3) and 1 (Si).
  TEST_CASE("thc_gw_nonsymmorphic_qe", "[methods][thc][gw][qe][nonsymmorphic]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    imag_axes_ft::IAFT ft(100, 8.0, imag_axes_ft::ir_basis, "medium");
    for (auto const& [name, ecut_factor] : {std::pair<std::string, double>{"qe_he3_p3121", 0.82}, {"qe_si222_oh", 1.0}}) {
      // 1. both mean fields with the largest band count that splits no multiplet of the twin
      auto full = mf::default_MF(mpi, name + "_nosym", mf::h5_input_type);
      long nb = full.nbnd() - 1;
      auto split = [&](long n) {
        for (long k = 0; k < full.nkpts(); ++k)
          if (full.eigval()(0, k, n) - full.eigval()(0, k, n - 1) < 1e-3) return true;
        return false;
      };
      while (nb > 1 and split(nb)) --nb;
      auto load = [&](std::string const& key) {
        auto [outdir, prefix] = utils::utest_filename(key);
        return std::make_shared<mf::MF>(mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, int(nb)));
      };
      auto mf_sym = load(name), mf_nosym = load(name + "_nosym");
      long nk = mf_sym->nkpts_ibz();
      REQUIRE(utils::has_translation(mf_sym->symm_list()));
      REQUIRE(nk < mf_sym->nkpts());
      REQUIRE(mf_nosym->nkpts_ibz() == mf_sym->nkpts());

      // 2. THC on the same pivots
      double ecut = ecut_factor * mf_sym->ecutrho();
      std::string pivots = "pivots_gw_" + name + ".h5";
      auto pp = methods::make_thc_ptree(ecut, 8, 1024, 1e-3);
      pp.put("save", pivots);
      pp.put("ecut_center", "q");
      pp.put("pivot_selection", "orbit_closed");
      methods::make_thc_pivots(mf_sym, pp);
      mpi->comm.barrier();
      auto pt = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, ecut, 8, 1024);
      pt.put("pivot_file", pivots);
      pt.put("ecut_center", "q");
      thc_reader_t thc_sym(mf_sym, pt), thc_nosym(mf_nosym, pt);
      REQUIRE(thc_sym.Np() == thc_nosym.Np());

      // 3. one scGW iteration
      struct result_t { nda::array<ComplexType, 5> Sigma; nda::array<ComplexType, 4> F, Dm; nda::array<ComplexType, 1> head; double e_hf, e_corr; };
      auto run = [&](std::shared_ptr<mf::MF>& mf, thc_reader_t& thc, bool fast, std::string const& prefix,
                     std::string const& div = "ignore_g0") {
        solvers::hf_t hf("ignore_g0", fast);
        solvers::gw_t gw(&ft, div, prefix, fast);
        solvers::scr_coulomb_t scr_eri(&ft, "rpa", div, fast);
        simple_dyson dyson(mf.get(), &ft);
        MBState mb_state(mpi, ft, prefix);
        auto eri = mb_eri_t(thc, thc);
        iter_scf::iter_scf_t iter_sol("damping");
        auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf, &gw, &scr_eri), &iter_sol,
                                       1, false, 1e-9, true);
        // the paths that ran: these timers are started by the pivot_permutation kernels only
        auto ran = [](utils::TimerManager& t, std::string const& name) { return t.has(name) and t.elapsed(name) > 0.0; };
        REQUIRE(ran(hf.timer(), "SETUP") == fast);
        REQUIRE(ran(gw.timer(), "SIGMA_UNPACK_ORBITS") == fast);
        REQUIRE(ran(scr_eri.timer(), "PI_UNPACK_ORBITS") == fast);
        result_t r{nda::array<ComplexType, 5>(mb_state.sSigma_tskij->local()), nda::array<ComplexType, 4>(mb_state.sF_skij->local()),
                   nda::array<ComplexType, 4>(mb_state.sDm_skij->local()), nda::array<ComplexType, 1>(*mb_state.eps_inv_head), e_hf, e_corr};
        mpi->comm.barrier();
        if (mpi->comm.root()) std::remove((prefix + ".mbpt.h5").c_str());
        mpi->comm.barrier();
        return r;
      };
      REQUIRE(solvers::scr_coulomb_t::pivot_permutation_ineligibility(*mf_sym, thc_sym.dZ_incore(), false).empty());
      auto fast = run(mf_sym, thc_sym, true, "coqui_ns_fast");
      auto dense = run(mf_sym, thc_sym, false, "coqui_ns_dense");
      auto twin = run(mf_nosym, thc_nosym, false, "coqui_ns_nosym");

      // 4. fast against dense (same orbitals)
      auto rel = [](auto const& A, auto const& B) {
        double d = 0.0, n = 0.0;
        for (long i = 0; i < A.size(); ++i) { d += std::norm(A.data()[i] - B.data()[i]); n += std::norm(B.data()[i]); }
        return std::sqrt(d / n);
      };
      double d_sigma = rel(fast.Sigma, dense.Sigma), d_F = rel(fast.F, dense.F), d_Dm = rel(fast.Dm, dense.Dm), d_head = rel(fast.head, dense.head);
      double d_e = std::max(std::abs(fast.e_hf - dense.e_hf), std::abs(fast.e_corr - dense.e_corr));
      app_log(0, "{}: Np {}, fast vs dense: Sigma {:.3e}, F {:.3e}, Dm {:.3e}, eps_inv_head {:.3e}, |dE| {:.3e}", name, thc_sym.Np(),
              d_sigma, d_F, d_Dm, d_head, d_e);

      // the q = 0 term of the screened head: h = basis_head is used on the irrep blocks and on the dense matrices
      auto fast_q0 = run(mf_sym, thc_sym, true, "coqui_ns_fast", "yukawa");
      auto dense_q0 = run(mf_sym, thc_sym, false, "coqui_ns_dense", "yukawa");
      double q_sigma = rel(fast_q0.Sigma, dense_q0.Sigma), q_head = rel(fast_q0.head, dense_q0.head);
      app_log(0, "{}: yukawa, fast vs dense: Sigma {:.3e}, eps_inv_head {:.3e}", name, q_sigma, q_head);
      REQUIRE(q_sigma < 1e-6);
      REQUIRE(q_head < 1e-7);

      // 5. fast against the twin: multiplet traces at the IBZ k of the symmetry mean field
      nda::array<double, 2> ks = mf_sym->kpts_crystal(), kn = mf_nosym->kpts_crystal();
      std::vector<long> k_of(nk, -1);
      for (long k = 0; k < nk; ++k)
        for (long j = 0; j < kn.extent(0); ++j) {
          double d = 0.0;
          for (int a = 0; a < 3; ++a) d += std::abs(ks(k, a) - kn(j, a) - std::round(ks(k, a) - kn(j, a)));
          if (d < 1e-6) k_of[k] = j;
        }
      auto traces = [&](auto const& A, bool is_twin) {
        std::vector<ComplexType> t;
        for (long k = 0; k < nk; ++k) {
          REQUIRE(k_of[k] >= 0);
          long ik = is_twin ? k_of[k] : k, lo = 0;
          for (long n = 1; n <= nb; ++n) {
            if (n < nb and mf_sym->eigval()(0, k, n) - mf_sym->eigval()(0, k, n - 1) < 1e-4) continue;
            if constexpr (nda::get_rank<decltype(A)> == 5) {
              for (long it = 0; it < A.extent(0); ++it) {
                ComplexType x = 0.0;
                for (long i = lo; i < n; ++i) x += A(it, 0, ik, i, i);
                t.push_back(x);
              }
            } else {
              ComplexType x = 0.0;
              for (long i = lo; i < n; ++i) x += A(0, ik, i, i);
              t.push_back(x);
            }
            lo = n;
          }
        }
        return nda::array<ComplexType, 1>(nda::basic_array_view<ComplexType, 1, nda::C_layout>({long(t.size())}, t.data()));
      };
      double t_sigma = rel(traces(fast.Sigma, false), traces(twin.Sigma, true)), t_F = rel(traces(fast.F, false), traces(twin.F, true));
      double t_Dm = rel(traces(fast.Dm, false), traces(twin.Dm, true));
      double t_e = std::max(std::abs(fast.e_hf - twin.e_hf), std::abs(fast.e_corr - twin.e_corr));
      app_log(0, "{}: fast vs twin without symmetry: Sigma {:.3e}, F {:.3e}, Dm {:.3e}, |dE| {:.3e}", name, t_sigma, t_F, t_Dm, t_e);
      // round-off: measured at most 8e-12 in every one of these
      for (double d : {d_sigma, d_F, d_Dm, d_head, d_e, t_sigma, t_F, t_Dm, t_e}) REQUIRE(d < 1e-9);
      mpi->comm.barrier();
      if (mpi->comm.root()) std::remove(pivots.c_str());
      mpi->comm.barrier();
    }
  }

  // w = (1 + Wbar Pi) h and a_0 of the two W Dyson steps (div_treatment "yukawa"): the dense one, on its default grid (Z from
  // one redistribute) and on a grid with several w pools (Z from thc.Z), and the irrep-block one of pivot_permutation. The
  // reference is w = h + (Z(0) + Wbar_c) Pi h and a_0 = -(4 pi / Omega) Re(h^H Pi w) with Pi(w, q=0), Z(0) and the W_c(w, q=0)
  // that the dense step returns, each gathered on every rank. The irrep blocks are compared with the dense step in a_0, in the
  // band matrix elements of w, and in the totally symmetric part of w.
  // a_0 and its factors are tested by the identity W_q = Wbar_q + 4 pi w w^H / (Omega (a_0 + q^2)), W_q solved as one matrix.
  // With the ranks of a unit test (> number of IBZ q) some ranks hold no q = 0 block.
  TEST_CASE("thc_screened_head_qe", "[methods][thc][gw][qe][pivot_permutation][screened_head]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    imag_axes_ft::IAFT ft(1000, 1.2, imag_axes_ft::ir_basis, "high");
    for (auto const& [name, nseed] : {std::pair<std::string, int>{"qe_lih222_sym", 8}, {"qe_svo222_sym", 24}}) {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, name));
      if (name == "qe_svo222_sym") {
        // the largest band count that splits no multiplet, as Pi is covariant under the symmetry operations only then
        long nb = mf->nbnd() - 1;
        auto split = [&](long n) {
          for (long k = 0; k < mf->nkpts(); ++k)
            if (mf->eigval()(0, k, n) - mf->eigval()(0, k, n - 1) < 1e-3) return true;
          return false;
        };
        while (nb > 1 and split(nb)) --nb;
        auto [outdir, prefix] = utils::utest_filename(name);
        mf = std::make_shared<mf::MF>(mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, int(nb)));
      }
      std::string pivot_file = "pivots_closed_head_" + name + ".h5", pivot_seed = "pivots_seed_head_" + name + ".h5";
      write_closed_pivots(mpi, mf, nseed, pivot_file, pivot_seed);
      auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
      pt_thc.put("pivot_file", pivot_file);
      thc_reader_t thc(mf, pt_thc);
      long NP = thc.Np(), nblocks = thc.pivot_symmetry().block_start.size();
      auto [pg, bs] = solvers::scr_coulomb_t::Pi_tau_perm_proc_grid(mpi->comm.size());
      bool fast_runs = nblocks >= std::max(pg[2], pg[3]);   // true if the closed blocks fit on the (P, Q) grid of the fast path
      REQUIRE(fast_runs);

      // G of one HF iteration
      MBState mb_state(mpi, ft, "coqui_screened_head");
      {
        solvers::hf_t hf("ignore_g0", false);
        simple_dyson dyson(mf.get(), &ft);
        auto eri = mb_eri_t(thc, thc);
        iter_scf::iter_scf_t iter_sol("damping");
        scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf), &iter_sol, 1, false, 1e-9, true);
      }

      long nw = (ft.nw_b() % 2 == 0) ? ft.nw_b() / 2 : ft.nw_b() / 2 + 1;
      auto [w_pg, w_bs] = solvers::scr_coulomb_t::W_omega_proc_grid(mpi->comm.size(), mf->nqpts_ibz(), ft.nw_b(), NP);
      // q = 0 matrices of a (w, q, P, Q) array, gathered on every rank
      auto gather_q0 = [&](auto const& dA) {
        nda::array<ComplexType, 3> A(nw, NP, NP);
        A() = 0.0;
        if (dA.local_shape()[1] > 0 and dA.origin()[1] == 0)
          for (long n = 0; n < dA.local_shape()[0]; ++n)
            A(dA.origin()[0] + n, dA.local_range(2), dA.local_range(3)) = dA.local()(n, 0, nda::ellipsis{});
        mpi->comm.all_reduce_in_place_n(A.data(), A.size(), std::plus<>{});
        return A;
      };

      // the heads of the Dyson steps; w_pools: the dense step on a grid with several w pools
      auto head_of = [&](bool fast, bool w_pools) {
        solvers::scr_coulomb_t scr(&ft, "rpa", "yukawa", fast);
        auto dPi_tqPQ = scr.eval_Pi_qdep(mb_state, thc);
        std::array<long, 4> w_pgrid = {0, 0, 0, 0}, w_bsize = {0, 0, 0, 0};
        if (w_pools) { w_pgrid = w_pg; w_bsize = w_bs; }
        auto dW = scr.dyson_W_from_Pi_tau<false>(dPi_tqPQ, thc, true, w_pgrid, w_bsize);
        mb_state.G_R_reps.reset();
        REQUIRE(scr.screened_head().has_value());
        return *scr.screened_head();
      };
      auto dense = head_of(false, false);
      auto pools = head_of(false, true);
      auto fast = head_of(true, false);

      // reference from the gathered matrices
      nda::array<ComplexType, 3> Pi0, Wc0;
      {
        solvers::scr_coulomb_t scr(&ft, "rpa", "ignore_g0", false);
        auto dPi_tqPQ = scr.eval_Pi_qdep(mb_state, thc);
        auto dPi_wqPQ = scr.tau_to_w(dPi_tqPQ, w_pg, w_bs, false);
        Pi0 = gather_q0(dPi_wqPQ);
        auto dW_wqPQ = scr.dyson_W_from_Pi_tau<true>(dPi_tqPQ, thc, true, w_pg, w_bs);
        Wc0 = gather_q0(dW_wqPQ);
      }
      auto dZ = thc.dZ({1, mpi->comm.size(), 1});
      nda::array<ComplexType, 2> Z0(NP, NP);
      Z0() = 0.0;
      if (dZ.origin()[0] == 0 and dZ.local_shape()[0] > 0)
        Z0(dZ.local_range(1), dZ.local_range(2)) = dZ.local()(0, nda::ellipsis{});
      mpi->comm.all_reduce_in_place_n(Z0.data(), Z0.size(), std::plus<>{});
      nda::array<ComplexType, 1> h = nda::conj(thc.basis_head()(0, nda::range::all));
      nda::array<ComplexType, 2> w_ref(nw, NP);
      nda::array<double, 1> a0_ref(nw);
      for (long n = 0; n < nw; ++n) {
        nda::array<ComplexType, 2> W = Z0 + Wc0(n, nda::range::all, nda::range::all);
        nda::array<ComplexType, 2> Pi_n = Pi0(n, nda::ellipsis{});
        nda::array<ComplexType, 1> w(NP), p(NP);
        for (long P = 0; P < NP; ++P) p(P) = nda::sum(Pi_n(P, nda::range::all) * h);
        for (long P = 0; P < NP; ++P) w(P) = h(P) + nda::sum(W(P, nda::range::all) * p);
        w_ref(n, nda::range::all) = w;
        ComplexType hPw = 0.0;
        for (long P = 0; P < NP; ++P) hPw += std::conj(p(P)) * w(P);
        a0_ref(n) = -4.0 * std::numbers::pi / mf->volume() * hPw.real();
      }

      auto rel = [](auto const& A, auto const& B) { return nda::norm(nda::make_regular(A - B)) / nda::norm(B); };
      auto flat = [](nda::array<ComplexType, 2> const& A) { return nda::array<ComplexType, 1>(nda::reshape(A, std::array<long, 1>{A.size()})); };
      double w_dense = rel(flat(dense.w_wP), flat(w_ref)), w_pool = rel(flat(pools.w_wP), flat(w_ref));
      double a_dense = rel(dense.a_0_w, a0_ref), a_pool = rel(pools.a_0_w, a0_ref);
      // the irrep step takes the totally symmetric part of h: its w is that of the dense step
      nda::array<ComplexType, 2> w_sym = solvers::symmetric_part_on_pivots(dense.w_wP, thc.pivot_symmetry());
      double w_fast = rel(flat(fast.w_wP), flat(w_sym)), a_fast = rel(fast.a_0_w, dense.a_0_w);
      // b_ij(k) = sum_P conj(X_Pi(k)) w_P X_Pj(k): the band matrix elements of w, the only part of w that Sigma sees
      double b_diff = 0.0, b_norm = 0.0;
      nda::matrix<ComplexType> b_dense(mf->nbnd(), mf->nbnd()), b_fast(mf->nbnd(), mf->nbnd()), wX(NP, mf->nbnd());
      auto band_elements = [&](auto const& X, auto const& w, nda::matrix<ComplexType>& b) {
        for (long P = 0; P < NP; ++P) wX(P, nda::range::all) = w(P) * X(P, nda::range::all);
        nda::blas::gemm(ComplexType(1.0), nda::dagger(nda::matrix<ComplexType>(X)), wX, ComplexType(0.0), b);
      };
      for (long ik = 0; ik < mf->nkpts(); ++ik) {
        auto X = thc.X(0, 0, ik);
        for (long n = 0; n < nw; ++n) {
          band_elements(X, dense.w_wP(n, nda::range::all), b_dense);
          band_elements(X, fast.w_wP(n, nda::range::all), b_fast);
          b_diff += std::pow(nda::frobenius_norm(nda::make_regular(b_fast - b_dense)), 2);
          b_norm += std::pow(nda::frobenius_norm(b_dense), 2);
        }
      }
      double b_rel = std::sqrt(b_diff / b_norm);
      // W_q of v = Z(0) + 4 pi/(Omega q^2) h h^H, solved as one matrix, against Wbar + 4 pi/(Omega (a_0 + q^2)) w w^H with the w
      // and a_0 of the dense step: exact at every q^2
      double identity = 0.0;
      for (long n : {0l, 1l, nw / 2}) {
        nda::array<ComplexType, 2> Wbar = Z0 + Wc0(n, nda::range::all, nda::range::all);
        nda::matrix<ComplexType> Pi_n = Pi0(n, nda::ellipsis{});
        for (double q2 : {1e-4, 1e-2}) {   // q^2 of the order of a_0 and below
          nda::matrix<ComplexType> v(NP, NP);
          const double v_head = 4.0 * std::numbers::pi / (mf->volume() * q2);
          for (long P = 0; P < NP; ++P)
            for (long Q = 0; Q < NP; ++Q) v(P, Q) = Z0(P, Q) + v_head * h(P) * std::conj(h(Q));
          nda::matrix<ComplexType> A = -1.0 * (v * Pi_n);
          for (long P = 0; P < NP; ++P) A(P, P) += 1.0;
          nda::matrix<ComplexType> W_q = nda::inverse(A) * v;
          const double f = 4.0 * std::numbers::pi / (mf->volume() * (dense.a_0_w(n) + q2));
          nda::matrix<ComplexType> head_part(NP, NP), difference(NP, NP);
          for (long P = 0; P < NP; ++P)
            for (long Q = 0; Q < NP; ++Q) {
              head_part(P, Q) = f * dense.w_wP(n, P) * std::conj(dense.w_wP(n, Q));
              difference(P, Q) = W_q(P, Q) - Wbar(P, Q) - head_part(P, Q);
            }
          identity = std::max(identity, nda::frobenius_norm(difference) / nda::frobenius_norm(head_part));
        }
      }
      double h_imag = nda::max_element(nda::abs(nda::imag(h))) / nda::max_element(nda::abs(h));

      app_log(0, "{}: W_q - Wbar against 4 pi w w^H / (Omega (a_0 + q^2)): {:.3e}; max |Im h| / max |h| = {:.3e}", name, identity, h_imag);
      app_log(0, "{}: Np {}, a_0(w=0) {:.6e}; w and a_0 against the gathered matrices: dense {:.3e} {:.3e}, w pools {:.3e} {:.3e}; "
                 "irrep blocks against dense {:.3e} {:.3e}, band elements of w {:.3e}", name, NP, dense.a_0_w(0), w_dense, a_dense, w_pool,
                 a_pool, w_fast, a_fast, b_rel);
      REQUIRE(w_dense < 1e-10);
      REQUIRE(a_dense < 1e-10);
      REQUIRE(w_pool < 1e-10);
      REQUIRE(a_pool < 1e-10);
      // the part of the dense w that is not totally symmetric is seen by X at 1e-6 on LiH (h breaks the symmetry by 6e-2)
      REQUIRE(b_rel < 1e-5);
      REQUIRE(w_fast < 1e-6);
      REQUIRE(identity < 1e-5);
      REQUIRE(a_fast < 1e-6);
      mpi->comm.barrier();
      if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); remove("coqui_screened_head.mbpt.h5"); }
      mpi->comm.barrier();
    }
  }

  // Sigma_GW with the q = 0 term of the screened head (div_treatment "yukawa"), LiH 2x2x2, THC threshold 1e-4, G of one HF
  // iteration.
  //  1. yukawa = ignore_g0 + Delta_W + Delta_S. Delta_W,ij(t, k) = -sum_PQ conj(X_Pi) [G_PQ(t) R_PQ(t)] X_Qj with
  //     G_PQ = sum_ab X_Pa G_ab conj(X_Qb) and R(iw) = F(iw) [w(iw) w(iw)^H - h h^H], in W(tau) on every rank of q = 0.
  //     Delta_S = -[F(t) - M delta(t)] S G S, the head eps^-1 - 1 = F / M - 1 of Sigma_div_correction. Both built by
  //     hand from w, F of the MBState.
  //  2. An insulator: F(0) differs from the q = 0 value of "gygi", M (1 + eps_inv_head(0)), by the part that a_0 adds, i.e. by
  //     F(0) - M / eps_inf(0), up to 0.03 meV.
  TEST_CASE("thc_gw_screened_head_qe", "[methods][thc][gw][qe][screened_head]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    imag_axes_ft::IAFT ft(1000, 1.2, imag_axes_ft::ir_basis, "high");
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
    thc_reader_t thc(mf, methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-4, 0.4 * mf->ecutrho()));
    long NP = thc.Np(), nb = mf->nbnd();

    MBState mb_state(mpi, ft, "coqui_screened_sigma");
    {
      solvers::hf_t hf("ignore_g0", false);
      simple_dyson dyson(mf.get(), &ft);
      auto eri = mb_eri_t(thc, thc);
      iter_scf::iter_scf_t iter_sol("damping");
      scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf), &iter_sol, 1, false, 1e-9, true);
    }
    nda::array<ComplexType, 1> head_gygi_t;
    auto sigma = [&](std::string const& div) {
      solvers::gw_t gw(&ft, div, "coqui_screened_sigma", false);
      solvers::scr_coulomb_t scr(&ft, "rpa", div, false);
      scr.update_w(mb_state, thc);
      gw.evaluate(mb_state, thc, false);
      if (div == "gygi") head_gygi_t = *mb_state.eps_inv_head;
      return nda::array<ComplexType, 5>(mb_state.sSigma_tskij->local());
    };
    auto S_ignore = sigma("ignore_g0");
    auto S_gygi = sigma("gygi");
    auto S_yukawa = sigma("yukawa");
    REQUIRE(mb_state.screened_head.has_value());
    auto const head = *mb_state.screened_head;

    // 1. by hand
    const double M = mf->madelung();
    nda::array<ComplexType, 1> h = nda::conj(thc.basis_head()(0, nda::range::all));
    auto T = ft.Ttw_bb_PHsym();
    auto G = mb_state.sG_tskij->local();
    auto [nts, ns, nk, ni, nj] = S_ignore.shape();
    double diff = 0.0, norm = 0.0;
    auto S = mb_state.sS_skij->local();
    nda::matrix<ComplexType> R(NP, NP), GX(NP, nb), G_PQ(NP, NP), RX(NP, nb), Delta(nb, nb);
    for (long k = 0; k < nk; ++k) {
      nda::matrix<ComplexType> X = thc.X(0, 0, k);   // (P, a)
      for (long it : {0l, 1l, nts / 2, nts - 2, nts - 1}) {
        long it_pos = std::min(it, nts - it - 1);
        R() = 0.0;
        ComplexType head_t = 0.0;   // [F - M](t), the transform of M (eps^-1 - 1)
        for (long n = 0; n < head.factor_w.size(); ++n) {
          head_t += T(it_pos, n) * (head.factor_w(n) - M);
          for (long P = 0; P < NP; ++P)
            for (long Q = 0; Q < NP; ++Q)
              R(P, Q) += T(it_pos, n) * head.factor_w(n) *
                  (head.w_wP(n, P) * std::conj(head.w_wP(n, Q)) - h(P) * std::conj(h(Q)));
        }
        for (long s = 0; s < ns; ++s) {
          nda::matrix<ComplexType> Gab = G(it, s, k, nda::ellipsis{});
          GX = X * Gab;
          G_PQ = GX * nda::dagger(X);
          for (long P = 0; P < NP; ++P)
            for (long Q = 0; Q < NP; ++Q) G_PQ(P, Q) *= R(P, Q);
          RX = G_PQ * X;
          Delta = -1.0 * (nda::dagger(X) * RX);
          nda::matrix<ComplexType> Sk = S(s, k, nda::ellipsis{}), SG = Sk * Gab;
          Delta -= head_t.real() * (SG * Sk);
          auto expected = nda::make_regular(S_ignore(it, s, k, nda::ellipsis{}) + Delta);
          diff += std::pow(nda::frobenius_norm(nda::make_regular(S_yukawa(it, s, k, nda::ellipsis{}) - expected)), 2);
          norm += std::pow(nda::frobenius_norm(Delta), 2);
        }
      }
    }
    app_log(0, "yukawa - ignore_g0 - hand-built q = 0 term: {:.3e} of its norm {:.3e}", std::sqrt(diff / norm), std::sqrt(norm));
    REQUIRE(std::sqrt(norm) > 1e-3);
    REQUIRE(std::sqrt(diff / norm) < 1e-10);

    // 2. against gygi at w = 0
    long nt_half = head_gygi_t.size();
    nda::array<ComplexType, 2> head_t(nt_half, 1), head_w(head.factor_w.size(), 1);
    head_t(nda::range::all, 0) = head_gygi_t;
    ft.tau_to_w_PHsym(head_t, head_w);
    double F_gygi = M * (1.0 + head_w(0, 0).real());
    double a0_part = head.factor_w(0) - M / head.eps_infty_w(0);
    double meV = 27211.386;
    app_log(0, "w = 0: a_0 {:.3e} bohr^-2, F - gygi = {:.4f} meV, F - M/eps_inf = {:.4f} meV; max |Sigma(yukawa) - Sigma(gygi)| "
               "{:.3e} Ha", head.a_0_w(0), (head.factor_w(0) - F_gygi) * meV, a0_part * meV,
            nda::max_element(nda::abs(S_yukawa - S_gygi)));
    REQUIRE(std::abs(head.factor_w(0) - F_gygi - a0_part) * meV < 0.03);
    mpi->comm.barrier();
    if (mpi->comm.root()) remove("coqui_screened_sigma.mbpt.h5");
    mpi->comm.barrier();
  }

  TEST_CASE("thc_rpa_qe", "[methods][thc][rpa][qe]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    auto solve_thc_rpa = [&](std::shared_ptr<mf::MF> &mf, double wmax) {
      imag_axes_ft::IAFT ft(1000, wmax, imag_axes_ft::ir_basis, "high");

      solvers::hf_t hf;
      solvers::gw_t gw(&ft, "gygi_smallest_q");

      /**
       * Reference value is obtained from Chol-RPA with ERIs converge to 1e-10.
       * The accuracy is roughly 1e-5 at alpha=20 for this system.
       **/
      simple_dyson dyson(mf.get(), &ft);
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*20, "", "incore", "", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);
      MBState mb_state(mpi_context, ft, "bdft");
      double e_rpa = rpa_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf, &gw));
      VALUE_EQUAL(e_rpa, -0.07295472568310496, 1e-5);
      mpi_context->comm.barrier();

      if (mpi_context->comm.root()) {
        remove("./thc_eri.h5");
        remove("./bdft.mbpt.h5");
      }
      mpi_context->comm.barrier();
    };

    SECTION("nosym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222"));
      solve_thc_rpa(mf, 1.2);
    }
    SECTION("sym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222_sym"));
      solve_thc_rpa(mf, 1.2);
      solve_thc_rpa(mf, 12.0);
    }
  }


  TEST_CASE("thc_gw_pyscf", "[methods][thc][gw][pyscf]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    std::string output = "coqui";
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, mf::pyscf_source));
    imag_axes_ft::IAFT ft(1000, 12.0, imag_axes_ft::ir_basis, "high");
    solvers::hf_t hf;
    solvers::gw_t gw(&ft, "ignore_g0", output);

    /**
     * Reference value is obtained from Chol-GW with ERIs converge to 1e-10.
     * The accuracy is roughly 1e-6 at alpha=25 for this system.
     **/
    { // incore thc-gw
      MBState mb_state(mpi_context, ft, output);
      simple_dyson dyson(mf.get(), &ft);
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*25, "", "incore", "./thc_eri.h5", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);
      iter_scf::iter_scf_t iter_sol("damping");
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "ignore_g0");
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                     solvers::mb_solver_t(&hf,&gw,&scr_eri), &iter_sol,
                                     1, false, 1e-9, true);

      // Reference value is obtained from Chol-GW with ERIs converge to 1e-10
      VALUE_EQUAL(e_hf, 0.9096946909052888, 1e-6);
      VALUE_EQUAL(e_corr, -0.11439719195215467, 1e-6);
      mpi_context->comm.barrier();
    }

    { // outcore thc-gw from the precomputed thc-eri
      MBState mb_state(mpi_context, ft, output);
      simple_dyson dyson(mf.get(), &ft);
      thc_reader_t thc(mf, "outcore", "./thc_eri.h5");
      auto eri = mb_eri_t(thc, thc);
      iter_scf::iter_scf_t iter_sol("damping");
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "ignore_g0");
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                     solvers::mb_solver_t(&hf,&gw,&scr_eri), &iter_sol,
                                     1, false, 1e-9, true);

      // Reference value is obtained from Chol-GW with ERIs converge to 1e-10
      VALUE_EQUAL(e_hf, 0.9096946909052888, 1e-6);
      VALUE_EQUAL(e_corr, -0.11439719195215467, 1e-6);
      if (mpi_context->comm.root()) {
        remove("./thc_eri.h5");
        remove((output+".mbpt.h5").c_str());
      }
      mpi_context->comm.barrier();
      if (mpi_context->comm.root()) {
        remove("./thc_eri.h5");
        remove((output+".mbpt.h5").c_str());
      }
    }
  }

  TEST_CASE("thc_rpa_pyscf", "[methods][thc][rpa][pyscf]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, mf::pyscf_source));
    imag_axes_ft::IAFT ft(1000, 12.0, imag_axes_ft::ir_basis, "high");
    solvers::hf_t hf;
    solvers::gw_t gw(&ft, "gygi_smallest_q");
    solvers::mb_solver_t mb_solver(&hf, &gw);

    { // incore thc-rpa
      simple_dyson dyson(mf.get(), &ft);
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*25, "", "incore", "", "bdft", 1e-10, mf->ecutrho(),
                       1, 1024));
      auto eri = mb_eri_t(thc, thc);
      MBState mb_state(mpi_context, ft, "bdft");
      double e_rpa = rpa_loop(mb_state, dyson, eri, ft, mb_solver);
      VALUE_EQUAL(e_rpa, -0.06481111309877628, 1e-6);
      mpi_context->comm.barrier();
    }

    { // outcore thc-rpa
      simple_dyson dyson(mf.get(), &ft);
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*25, "", "outcore", "./thc_eri.h5", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);
      MBState mb_state(mpi_context, ft, "bdft");
      double e_rpa = rpa_loop(mb_state, dyson, eri, ft, mb_solver);
      VALUE_EQUAL(e_rpa, -0.06481111309877628, 1e-6);
      if (mpi_context->comm.root()) {
        remove("./thc_eri.h5");
        remove("./bdft.mbpt.h5");
      }
      mpi_context->comm.barrier();
    }
  }

  TEST_CASE("thc_gw_mol", "[methods][thc][gw][pyscf][mol]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    std::string output = "coqui";
    imag_axes_ft::IAFT ft(2000, 6.0, imag_axes_ft::ir_basis, "high");

    auto solve_gdf_thc_gw = [&](std::shared_ptr<mf::MF> &mf, std::string gdf_dir) {
      solvers::hf_t hf;
      solvers::gw_t gw(&ft, "ignore_g0", output);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "ignore_g0");
      /**
       * References are obtained from the same GDF-THC-GW with alpha=12
       * The accuracy is roughly 1e-4 at Np=280 (alpha~11.67) for this system.
       **/
      thc_reader_t thc(mf, make_thc_reader_ptree(280, gdf_dir, "incore", "", "bdft",
                                                 0.0, mf->ecutrho(), 1, 1024));
      simple_dyson dyson(mf.get(), &ft);
      auto eri = mb_eri_t(thc, thc);
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(mpi_context, ft, output);
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                     solvers::mb_solver_t(&hf,&gw,&scr_eri), &iter_sol,
                                     1, false, 1e-9, false);
      VALUE_EQUAL(e_hf, -84.66602711500559, 1e-4);
      VALUE_EQUAL(e_corr, -0.41696395032933564, 1e-4);

      if (mpi_context->comm.root())
        remove((output+".mbpt.h5").c_str());
      mpi_context->comm.barrier();
    };

    std::string gdf_dir = std::string(PROJECT_SOURCE_DIR)+"/tests/unit_test_files/pyscf/h2o_mol/gdf_eri/";
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "pyscf_h2o_mol"));
    solve_gdf_thc_gw(mf, gdf_dir);
  }

#ifdef ENABLE_DLR
  TEST_CASE("thc_gw_dlr_vs_ir", "[methods][thc][gw][qe][iaft][dlr][ir]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    auto solve_thc_gw = [&](std::shared_ptr<mf::MF> &mf, double wmax) {

      imag_axes_ft::IAFT ft(1000, wmax, imag_axes_ft::dlr_basis, "high");
      std::string output = "coqui";

      solvers::hf_t hf;
      solvers::gw_t gw(&ft, "ignore_g0", output);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "ignore_g0");
      simple_dyson dyson(mf.get(), &ft);
      MBState mb_state(mpi_context, ft, output);

      /**
       * Reference value is obtained from Chol-GW with ERIs converge to 1e-10 with IR basis.
       * The accuracy is roughly 1e-5 at alpha=20 for this system.
       **/
      double e_hf;
      double e_corr;
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd() * 20, "", "incore", "", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);
      iter_scf::iter_scf_t iter_sol("damping");
      std::tie(e_hf, e_corr) = scf_loop(mb_state, dyson, eri, ft,
                                        solvers::mb_solver_t(&hf,&gw,&scr_eri), &iter_sol,
                                        1, false, 1e-9, true);

      VALUE_EQUAL(e_hf, -4.224737908935479, 1e-5);
      VALUE_EQUAL(e_corr, -0.11256940748889475, 1e-5);
      mpi_context->comm.barrier();

      if (mpi_context->comm.root()) {
        remove((output+".mbpt.h5").c_str());
      }
      mpi_context->comm.barrier();
    };

    SECTION("sym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222_sym"));
      solve_thc_gw(mf, 10.0);
      solve_thc_gw(mf, 100.0);
    }
  }
#endif

#ifdef ENABLE_DLR
  // Hubbard model on a 2x2 lattice (Np = 1, nk = nq = 4, nbnd = 1): with more ranks than the (k, i, j),
  // (1, q, P, Q) or (t, P, Q) extents, Dyson, the tau <-> w buffers, Pi and Sigma run on grids with empty
  // local blocks (nt_half = 12: np = 16 reaches all of them). Two scGW iterations on all ranks must reproduce
  // the same calculation on one rank.
  TEST_CASE("thc_gw_hubbard", "[methods][thc][gw][model]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    long N = 2, nk = N*N;
    double t = 1.0, U = 4.0, beta = 5.0, wmax = 5.0;
    std::string prefix = "hubbard_gw_test";
    std::string fname = "hubbard_gw_thc_test.h5";

    if(mpi->comm.root()) {
      model_tests::write_minimal_model_h5(prefix+".h5", N, t, 0.0, 1.0, true);
      nda::array<ComplexType,3> Z(nk,1,1);
      Z() = ComplexType(U);
      model_tests::write_rank1_thc_h5(fname, Z);
    }
    mpi->comm.barrier();

    auto run_scgw = [&](std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> ctx, std::string output) {
      auto mf = std::make_shared<mf::MF>(mf::MF(mf::model::model_readonly(ctx, "./", prefix, -1)));
      imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::dlr_basis, "high");
      thc_reader_t thc(mf, "incore", fname);
      auto eri = mb_eri_t(thc, thc);
      solvers::hf_t hf("ignore_g0");
      solvers::gw_t gw(&ft, "ignore_g0", output);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "ignore_g0");
      simple_dyson dyson(mf.get(), &ft);
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(ctx, ft, output);
      scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf,&gw,&scr_eri), &iter_sol,
               2, false, 1e-12, false);
      ctx->comm.barrier();
    };

    run_scgw(mpi, "hubbard_gw_test_all");
    // reference on rank 0 alone
    auto sub_comm = mpi->comm.split(mpi->comm.root() ? 0 : 1, mpi->comm.rank());
    if(mpi->comm.root())
      run_scgw(std::make_shared<utils::mpi_context_t<mpi3::communicator>>(utils::make_mpi_context(sub_comm)),
               "hubbard_gw_test_one");
    mpi->comm.barrier();

    if(mpi->comm.root()) {
      auto read = [](std::string output) {
        h5::file file(output+".mbpt.h5", 'r');
        h5::group grp(file);
        auto scf_grp = grp.open_group("scf");
        long it;
        h5::h5_read(scf_grp, "final_iter", it);
        auto iter_grp = scf_grp.open_group("iter"+std::to_string(it));
        double mu;
        nda::array<ComplexType,4> F;
        nda::array<ComplexType,5> Sigma, G;
        h5::h5_read(iter_grp, "mu", mu);
        nda::h5_read(iter_grp, "F_skij", F);
        nda::h5_read(iter_grp, "Sigma_tskij", Sigma);
        nda::h5_read(iter_grp, "G_tskij", G);
        return std::make_tuple(it, mu, F, Sigma, G);
      };
      auto [it_a, mu_a, F_a, Sigma_a, G_a] = read("hubbard_gw_test_all");
      auto [it_1, mu_1, F_1, Sigma_1, G_1] = read("hubbard_gw_test_one");
      auto diff = [](auto const& A, auto const& B) {
        return std::sqrt(nda::sum(nda::abs2(nda::make_regular(A - B))));
      };
      double dF = diff(F_a, F_1), dSigma = diff(Sigma_a, Sigma_1), dG = diff(G_a, G_1);
      app_log(2, "thc_gw_hubbard: np = {}, |dmu| = {:.3e}, |dF| = {:.3e}, |dSigma| = {:.3e}, |dG| = {:.3e}",
              mpi->comm.size(), std::abs(mu_a - mu_1), dF, dSigma, dG);
      // CHECK, not REQUIRE: a throw on the root would leave the other ranks in the barrier below
      CHECK(it_a == 2);
      CHECK(it_1 == 2);
      CHECK(std::abs(mu_a - mu_1) < 1e-12);
      CHECK(dF < 1e-12);
      CHECK(dSigma < 1e-12);
      CHECK(dG < 1e-12);
      CHECK(std::sqrt(nda::sum(nda::abs2(Sigma_1))) > 1e-3);

      for(auto fn : {prefix+".h5", fname, std::string("hubbard_gw_test_all.mbpt.h5"),
                     std::string("hubbard_gw_test_one.mbpt.h5")})
        remove(fn.c_str());
    }
    mpi->comm.barrier();
  }
#endif

} // bdft_tests
