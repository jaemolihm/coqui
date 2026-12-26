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
#include "utilities/proc_meminfo.hpp"
#include "mean_field/default_MF.hpp"
#include "mean_field/symmetry/unfold_bz.h"

#include "methods/ERI/mb_eri_context.h"
#include "methods/ERI/eri_utils.hpp"
#include "methods/ERI/lr_field_stars.hpp"
#include "methods/GW/g0_div_utils.hpp"
#include "utilities/kpoint_utils.hpp"
#include "methods/HF/thc_solver_comm.hpp"
#include "methods/HF/pivot_pair_mask.hpp"
#include "methods/SCF/simple_dyson.h"
#include "methods/SCF/scf_driver.hpp"
#include "methods/scr_coulomb/lr_w_irrep.hpp"
#include "numerics/distributed_array/nda_utils.hpp"
#include "mean_field/model_hamiltonian/model_readonly.hpp"
#include "mean_field/model_hamiltonian/tests/model_test_utils.hpp"

// TODO add lih_223 unit tests

namespace bdft_tests {

  using namespace methods;

  // ||A - B|| / ||B||
  inline double rel_diff(auto const& A, auto const& B) {
    double d = 0.0, n = 0.0;
    for (long i = 0; i < A.size(); ++i) { d += std::norm(A.data()[i] - B.data()[i]); n += std::norm(B.data()[i]); }
    return std::sqrt(d / n);
  }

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

  // q -> 0 head of a THC whose stored q carry reciprocal vectors vs the THC of the unshifted q list, on qe_lih223_sym with
  // ecut_center = "q" and one pivot set. The vector of the head is q + G, the shortest one, in both: with the shift it is read from
  // the column of slot -G of the interpolating vectors, without it from the G = 0 column (except on the zone boundary). Compared:
  // head vectors (round-off), head vectors chi and Zbar, V(q), eps^-1(q -> 0, tau) and Sigma(tau) of one scGW iteration with
  // div_treatment gygi. The fit is deterministic at fixed rank count (two fits of one list agree bitwise), but the shifted list
  // changes the round-off of its least-squares solve, hence the bounds 1e-5 (V, chi) rather than 1e-12. A THC written and read
  // back has the same heads. The scGW checkpoint holds head_qpts for both lists, and one
  // without the dataset restarts. The full-BZ view of the unshifted one, whose IBZ q 3 and 5 store a longer q than the head vector,
  // is compared with a THC built on the full BZ with the same pivots: V(q) at all 12 q (the view unfolds with the operations
  // of the mean field, which must map the 2x2x3 mesh onto itself: with the others V(q) differs by 0.2 at two q), and the heads
  // at the q where both take the same shortest vector (they must where there is only one).
  TEST_CASE("thc_head_stored_q_independent_qe", "[methods][thc][gw][qe]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf0 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223_sym"));
    auto mf1 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223_sym"));
    auto recv = mf0->recv();
    // Shift the stored q of every IBZ point but q = 0 by G and its images S q by S G (crystal: +-Rinv^T G)
    auto set_q = [](mf::MF& mf, long iq, long d, double x) { const_cast<double&>(mf.Qpts().data()[3*iq + d]) = x; };
    {
      std::vector<std::array<int, 3>> G = {{1, 0, 0}, {0, -1, 0}, {0, 0, 1}, {1, 1, 0}, {-1, 0, 1}};
      auto symm_list = mf1->symm_list();
      for (long iq = 0; iq < mf1->nqpts(); ++iq) {
        long i0 = mf1->qp_to_ibz(iq);
        if (i0 == 0) continue;
        auto const& G0 = G[(i0 - 1) % G.size()];
        auto const& Rinv = symm_list[mf1->qp_symm(iq)].Rinv;
        double sgn = mf1->qp_trev(iq) ? -1.0 : 1.0;
        std::array<double, 3> G_img = {0.0, 0.0, 0.0};
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) G_img[a] += sgn * Rinv(b, a) * G0[b];
        for (int d = 0; d < 3; ++d)
          set_q(*mf1, iq, d, mf1->Qpts()(iq, d) + G_img[0]*recv(0, d) + G_img[1]*recv(1, d) + G_img[2]*recv(2, d));
      }
    }
    REQUIRE(nda::max_element(nda::abs(mf1->Qpts_ibz() - mf0->Qpts_ibz())) > 0.1);

    std::string pivot_file = "thc_head_pivots_lih223.h5", file1 = "thc_head_shifted_lih223.h5",
                file0 = "thc_head_unshifted_lih223.h5";
    std::string pivot_seed = "thc_head_seed_lih223.h5";
    write_closed_pivots(mpi, mf0, 8, pivot_file, pivot_seed);
    auto pt = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf0->ecutrho());
    pt.put("pivot_file", pivot_file);
    pt.put("ecut_center", "q");
    auto pt0 = pt;
    pt0.put("save", file0);
    thc_reader_t thc0(mf0, pt0);
    auto pt1 = pt;
    pt1.put("save", file1);
    thc_reader_t thc1(mf1, pt1);
    mpi->comm.barrier();

    auto norm2 = [](auto const& a) { return std::sqrt(nda::sum(nda::abs2(nda::make_regular(a)))); };
    auto rel = [&](auto const& a, auto const& b) { return norm2(a - b) / norm2(b); };
    auto as_matrix = [](auto const& a) { return nda::matrix<ComplexType>(a); };
    long NP = thc0.Np(), nq = mf0->nqpts_ibz();
    double d_vec = nda::max_element(nda::abs(thc1.head_qpts() - thc0.head_qpts()));
    REQUIRE(d_vec < 1e-10);
    REQUIRE(nda::max_element(nda::abs(thc0.head_qpts() - mf1->Qpts_ibz())) > 0.1);
    double d_chi = rel(as_matrix(thc1.basis_head()), as_matrix(thc0.basis_head()));
    double d_chib = rel(as_matrix(thc1.basis_bar_head()), as_matrix(thc0.basis_bar_head()));
    double d_V = 0.0;
    for (long iq = 0; iq < nq; ++iq) {
      auto V0 = as_matrix(thc0.Z(iq, nda::range(NP), nda::range(NP), 0, 1, mpi->comm));
      auto V1 = as_matrix(thc1.Z(iq, nda::range(NP), nda::range(NP), 0, 1, mpi->comm));
      d_V = std::max(d_V, rel(V1, V0));
    }

    imag_axes_ft::IAFT ft(1000, 1.2, imag_axes_ft::ir_basis, "high");
    struct result_t { nda::array<ComplexType, 5> Sigma; nda::array<ComplexType, 1> head; double e_hf, e_corr; };
    auto run = [&](std::shared_ptr<mf::MF>& mf, thc_reader_t& thc, std::string const& prefix) {
      solvers::hf_t hf;
      solvers::gw_t gw(&ft, "gygi", prefix);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "gygi");
      simple_dyson dyson(mf.get(), &ft);
      MBState mb_state(mpi, ft, prefix);
      auto eri = mb_eri_t(thc, thc);
      iter_scf::iter_scf_t iter_sol("damping");
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf, &gw, &scr_eri), &iter_sol,
                                     1, false, 1e-9, true);
      result_t r{nda::array<ComplexType, 5>(mb_state.sSigma_tskij->local()), nda::array<ComplexType, 1>(*mb_state.eps_inv_head),
                 e_hf, e_corr};
      mpi->comm.barrier();
      // scf/iter*/head_qpts of the checkpoint = thc.head_qpts(), also after a restart from a checkpoint without the dataset
      auto check_heads = [&](long iter) {
        h5::file f(prefix + ".mbpt.h5", 'r');
        auto iter_grp = h5::group(f).open_group("scf").open_group("iter" + std::to_string(iter));
        nda::array<double, 2> head_qpts;
        nda::h5_read(iter_grp, "head_qpts", head_qpts);
        CHECK(head_qpts.shape() == thc.head_qpts().shape());
        CHECK(nda::max_element(nda::abs(head_qpts - thc.head_qpts())) < 1e-14);
      };
      check_heads(1);
      mpi->comm.barrier();
      if (mpi->comm.root()) {
        h5::file f(prefix + ".mbpt.h5", 'a');
        auto iter_grp = h5::group(f).open_group("scf").open_group("iter1");
        utils::check(H5Ldelete(h5::hid_t(iter_grp), "head_qpts", H5P_DEFAULT) >= 0, "thc_head_stored_q_independent: H5Ldelete failed");
      }
      mpi->comm.barrier();
      scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf, &gw, &scr_eri), &iter_sol, 1, true, 1e-9, true);
      mpi->comm.barrier();
      check_heads(2);
      mpi->comm.barrier();
      if (mpi->comm.root()) remove((prefix + ".mbpt.h5").c_str());
      mpi->comm.barrier();
      return r;
    };
    auto r0 = run(mf0, thc0, "thc_head_0");
    auto r1 = run(mf1, thc1, "thc_head_1");
    double d_eps = rel(r1.head, r0.head);
    double d_S = rel(r1.Sigma, r0.Sigma);
    app_log(1, "thc_head_stored_q_independent: shifted vs unshifted: head_qpts {:.1e}, chi {:.3e}, Zbar {:.3e}, V(q) {:.3e}, "
               "eps_inv(q->0) {:.3e}, Sigma {:.3e}, E_hf {:.3e}, E_corr {:.3e}; |eps_inv(q->0)| = {:.3e}",
            d_vec, d_chi, d_chib, d_V, d_eps, d_S, std::abs(r1.e_hf - r0.e_hf), std::abs(r1.e_corr - r0.e_corr), norm2(r0.head));
    CHECK(d_chi < 1e-5);
    CHECK(d_chib < 1e-6);
    CHECK(d_V < 1e-5);
    CHECK(d_eps < 1e-6);
    CHECK(d_S < 1e-5);
    CHECK(std::abs(r1.e_hf - r0.e_hf) < 1e-8);
    CHECK(std::abs(r1.e_corr - r0.e_corr) < 1e-8);

    // Written and read back: the same head vectors and heads
    thc_reader_t thc_read(mf1, "incore", file1);
    CHECK(nda::max_element(nda::abs(thc_read.head_qpts() - thc1.head_qpts())) < 1e-14);
    CHECK(rel(as_matrix(thc_read.basis_head()), as_matrix(thc1.basis_head())) < 1e-14);
    CHECK(rel(as_matrix(thc_read.basis_bar_head()), as_matrix(thc1.basis_bar_head())) < 1e-14);

    // Full-BZ view of the unshifted THC vs a THC built on the full BZ with the same pivots
    thc_reader_t thc_read0(mf0, "incore", file0);
    CHECK(nda::max_element(nda::abs(thc_read0.head_qpts() - thc0.head_qpts())) < 1e-14);
    auto mf_full = std::make_shared<mf::MF>(mf::bdft::bdft_readonly(mf0));
    auto view = thc_reader_t::make_parent_unfold_view(mf_full, thc_read0);
    thc_reader_t direct(mf_full, pt);
    double d_vvec = 0.0, d_vchi = 0.0, d_vchib = 0.0, n_chi = 0.0, n_chib = 0.0, d_vV = 0.0;
    long n_cmp = 0, n_rotated = 0;
    for (long iq = 0; iq < mf_full->nqpts(); ++iq) {
      auto all = nda::range::all;
      double a2 = 0.0, b2 = 0.0;
      for (int d = 0; d < 3; ++d) {
        a2 += view.head_qpts()(iq, d) * view.head_qpts()(iq, d);
        b2 += direct.head_qpts()(iq, d) * direct.head_qpts()(iq, d);
      }
      d_vvec = std::max(d_vvec, std::abs(a2 - b2));
      auto V_view = as_matrix(view.Z(iq, nda::range(NP), nda::range(NP), 0, 1, mpi->comm));
      auto V_direct = as_matrix(direct.Z(iq, nda::range(NP), nda::range(NP), 0, 1, mpi->comm));
      d_vV = std::max(d_vV, rel(V_view, V_direct));
      // the two head vectors are the same, except where q is on the zone boundary and has several shortest vectors
      if (nda::max_element(nda::abs(view.head_qpts()(iq, all) - direct.head_qpts()(iq, all))) > 1e-8) {
        REQUIRE(utils::shortest_G(mf_full->Qpts()(iq, all), mf_full->recv()).size() > 1);
        continue;
      }
      ++n_cmp;
      if (nda::max_element(nda::abs(view.head_qpts()(iq, all) - mf_full->Qpts()(iq, all))) > 1e-8) ++n_rotated;
      d_vchi += std::pow(nda::norm(view.basis_head()(iq, all) - direct.basis_head()(iq, all)), 2);
      d_vchib += std::pow(nda::norm(view.basis_bar_head()(iq, all) - direct.basis_bar_head()(iq, all)), 2);
      n_chi += std::pow(nda::norm(direct.basis_head()(iq, all)), 2);
      n_chib += std::pow(nda::norm(direct.basis_bar_head()(iq, all)), 2);
    }
    d_vchi = std::sqrt(d_vchi / n_chi);
    d_vchib = std::sqrt(d_vchib / n_chib);
    app_log(1, "thc_head_stored_q_independent: view vs direct full-BZ fit: V(q) {:.3e} on all {} q; |v|^2 {:.1e}, chi {:.3e}, Zbar {:.3e} "
               "on {} q, {} of them with a head vector that is not the stored q", d_vV, mf_full->nqpts(), d_vvec, d_vchi, d_vchib,
            n_cmp, n_rotated);
    CHECK(d_vV < 1e-4);
    CHECK(d_vvec < 1e-10);
    CHECK(d_vchi < 1e-2);
    CHECK(d_vchib < 1e-2);
    CHECK(n_cmp >= 8);
    CHECK(n_rotated >= 1);

    mpi->comm.barrier();
    if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); remove(file1.c_str()); remove(file0.c_str()); }
    mpi->comm.barrier();
  }

  // The THC file at `file` (built here on `mf` with closed pivots) without its "head_qpts" dataset, as older code wrote it.
  // Returns the THC that wrote the file.
  inline auto write_thc_without_head_qpts(auto& mpi, std::shared_ptr<mf::MF>& mf, std::string const& file) {
    std::string pivot_file = file + ".pivots.h5", pivot_seed = file + ".seed.h5";
    write_closed_pivots(mpi, mf, 8, pivot_file, pivot_seed);
    auto pt = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt.put("pivot_file", pivot_file);
    pt.put("save", file);
    thc_reader_t thc(mf, pt);
    mpi->comm.barrier();
    if (mpi->comm.root()) {
      h5::file f(file, 'a');
      h5::group grp(f);
      // the dataset is written also when the head vectors are the stored q
      utils::check(grp.has_dataset("head_qpts"), "write_thc_without_head_qpts: no head_qpts in {}", file);
      utils::check(H5Ldelete(h5::hid_t(grp), "head_qpts", H5P_DEFAULT) >= 0, "write_thc_without_head_qpts: H5Ldelete failed");
      remove(pivot_file.c_str());
      remove(pivot_seed.c_str());
    }
    mpi->comm.barrier();
    return thc;
  }

  // Every THC file has "head_qpts". One without it (older code) is read with the stored q as head vectors, on a mesh that
  // all symmetry operations keep (qe_lih222_sym) and on one that some do not (qe_lih223_sym).
  TEST_CASE("thc_file_without_head_qpts_qe", "[methods][thc][gw][qe]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    for (std::string const& src : {std::string("qe_lih222_sym"), std::string("qe_lih223_sym")}) {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, src));
      std::string file = "thc_old_" + src + ".h5";
      auto thc = write_thc_without_head_qpts(mpi, mf, file);
      thc_reader_t thc_old(mf, "incore", file);
      CHECK(nda::max_element(nda::abs(thc_old.head_qpts() - mf->Qpts_ibz())) < 1e-14);
      CHECK(rel_diff(thc_old.basis_head(), thc.basis_head()) < 1e-14);
      mpi->comm.barrier();
      if (mpi->comm.root()) remove(file.c_str());
      mpi->comm.barrier();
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
    auto weighted = methods::solvers::div_utils::eval_eps_inv_q(dW_half, thc, *mf, nullptr, false, &sel);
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

  // lr_field_stars::project_little_group on random matrices M(τ, s, k_rep, i, j) vs the invariance in the pivot basis that the pair-orbit
  // unpacking assumes: A = X M X†, A(P,Q) = χ_g phase_P conj(phase_Q) A(gP,gQ) for every g of the little group of k_rep (transposed, with
  // the sign of a TR-odd source, for g with time reversal). The pivot maps are independent of the band matrices that the average uses.
  // Negative control: the defect of the random matrices is O(1). A second call, on the invariant matrices plus 1e-10 noise, removes a share
  // of the size of the noise. The limit 1e-12 is round-off (measured 1e-14). Runs on one rank with the closed THC pivots of qe_si333_sym.
  TEST_CASE("project_little_group_field_stars_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    if (mpi->comm.size() != 1) { app_log(2, "project_little_group_field_stars_qe skipped: one rank only"); return; }
    auto mf_ibz = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_si333_sym"));
    std::string pivot_file = "pivots_closed_stars_si333.h5", pivot_seed = "pivots_seed_stars_si333.h5";
    write_closed_pivots(mpi, mf_ibz, 8, pivot_file, pivot_seed);
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf_ibz->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc_ibz(mf_ibz, pt_thc);
    auto mf = std::make_shared<mf::MF>(mf::bdft::bdft_readonly(mf_ibz));
    auto thc = thc_reader_t::make_parent_unfold_view(mf, thc_ibz);
    // 1. The operations without fractional translation (24, T_d) with χ_g = det R, a one-dimensional representation
    auto ops = mf::parent_symmetry_ops(mf::parent_symmetry_from_mf(*mf_ibz), *mf);
    std::erase_if(ops, [](auto const& o) { return nda::max_element(nda::abs(o.ft)) > 1e-8; });
    std::vector<double> characters;
    for (auto const& o : ops) {
      auto const& R = o.R;
      characters.push_back(R(0,0)*(R(1,1)*R(2,2) - R(1,2)*R(2,1)) - R(0,1)*(R(1,0)*R(2,2) - R(1,2)*R(2,0)) +
                           R(0,2)*(R(1,0)*R(2,1) - R(1,1)*R(2,0)));
    }
    lr_field_stars stars(mpi->comm, thc, ops, characters);
    const long nrep = stars.k.representatives.size(), nb = mf->nbnd(), NP = thc.Np(), nt = 2;
    REQUIRE(stars.k.target.size() > stars.k.rep.size());

    // 2. ||A - g A|| / ||A|| over the little groups
    auto defect = [&](auto const& M, bool vector, bool tr_odd) {
      double num = 0.0, den = 0.0;
      nda::array<ComplexType, 2> A(NP, NP), XM(NP, nb);
      for (long i = stars.k.rep.size(); i < long(stars.k.target.size()); ++i) for (long it = 0; it < nt; ++it) {
        const long ik = stars.k.target[i];
        nda::array<ComplexType, 2> X(thc.X(0, 0, ik)), Mk(M(it, 0, stars.k.slot[ik], nda::ellipsis{}));
        nda::blas::gemm(ComplexType(1), X, Mk, ComplexType(0), XM);
        nda::blas::gemm(ComplexType(1), XM, nda::dagger(X), ComplexType(0), A);
        const double sign = (vector ? stars.k.sign[i] : 1.0) * (tr_odd && stars.k.anti[i] ? -1.0 : 1.0);
        for (long P = 0; P < NP; ++P) for (long Q = 0; Q < NP; ++Q) {
          const long gP = stars.piv.k_perm(i, P), gQ = stars.piv.k_perm(i, Q);
          ComplexType image = sign * stars.piv.k_phase(i, P) * std::conj(stars.piv.k_phase(i, Q)) * (stars.k.anti[i] ? A(gQ, gP) : A(gP, gQ));
          num += std::norm(A(P, Q) - image);
          den += std::norm(A(P, Q));
        }
      }
      return std::sqrt(num / den);
    };

    // 3. Scalar and vector sources, even and odd under time reversal
    using view_5d_t = nda::array_view<ComplexType, 5>;
    auto sM = math::shm::make_shared_array<view_5d_t>(*mpi, {nt, 1, nrep, nb, nb});
    std::srand(7);
    auto random = [] { return ComplexType(std::rand() / double(RAND_MAX) - 0.5, std::rand() / double(RAND_MAX) - 0.5); };
    for (bool vector : {false, true}) for (bool tr_odd : {false, true}) {
      auto M = sM.local();
      for (auto& x : M) x = random();
      const double before = defect(M, vector, tr_odd);
      const double removed = stars.project_little_group(*mpi, sM, vector, tr_odd);
      const double after = defect(M, vector, tr_odd);
      for (auto& x : M) x += 1e-10 * random();
      const double removed_noise = stars.project_little_group(*mpi, sM, vector, tr_odd);
      app_log(2, "project_little_group_field_stars: vector {}, tr_odd {}: defect {:.3e} -> {:.3e}, removed {:.3e}, then {:.3e}",
              vector, tr_odd, before, after, removed, removed_noise);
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
  // runs on np >= 2; it covers np_Q > nk_ibz when the grid allows it. One node.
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
      math::shm::shared_array<nda::array<ComplexType, 5>> sS(std::addressof(node_comm), {2, ns, nkibz, nbnd, nbnd}, false);
      sS.set_zero();
      namespace sc = methods::solvers;
      sc::thc_solver_comm::two_stage_a2p_t a2p(mpi->comm, np_Q, P0, Q0, NPl, ns, nbnd, sc::thc_solver_comm::a2p_k_list_t::identity(nkibz));
      sS.win().fence();
      a2p.project(Sigma_tile, thc, groups, sS, 1, timer, "", "", "", "");   // the slab it_global = 1 of 2
      sS.node_sync();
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

  // thc_solver_comm::two_stage_a2p_t in its linear-response form against the dense C(j) = X(k_left)^H M X(k_right), M = Sigma_PQ(k_aux) on the active entries of
  // the union of the pair masks of all tiles and 0 elsewhere (a sentinel on the inactive entries of the tile). Synthetic X (a stand-in for the THC reader: any
  // number of spins and pivots), the k list of 3 entries with X(k+1) on the left, ragged tiles (pivot_pair_mask_t::a2p_groups, L = 2), every (np_P, np_Q) grid
  // with np_P np_Q = np, with Np = 37, 2 and 1 pivots (np_P, np_Q > Np leaves empty tiles on several grid rows, which must not share a communicator), ns = 1 and
  // 2, one batch, one k per batch, and a Y budget between the tiles of
  // different NP_loc (the number of batches must not depend on the rank). The projection is added twice. Relative L2 difference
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
      for (long Y_budget : {0L, 1L, -1L}) for (bool wrong_left : {false, true}) {
        for (int np_P = 1; np_P <= np; ++np_P) {
          if (np % np_P != 0) continue;
          int np_Q = np / np_P;
          auto cut = [&](int n, int i) { return itertools::chunk_range(0, NP, long(n), long(i)).first; };   // chunk_range of an empty chunk: first = NP
          auto cut_end = [&](int n, int i) { return itertools::chunk_range(0, NP, long(n), long(i)).second; };
          std::vector<long> cuts;
          for (int i = 0; i < np_P; ++i) cuts.push_back(cut(np_P, i));
          for (int i = 0; i < np_Q; ++i) cuts.push_back(cut(np_Q, i));
          nda::array<double, 2> active(NP, NP);
          active = 0.0;
          for (int ip2 = 0; ip2 < np_P; ++ip2) for (int iq2 = 0; iq2 < np_Q; ++iq2) {
            long p0 = cut(np_P, ip2), q0 = cut(np_Q, iq2);
            auto m = sc::make_pivot_pair_mask(NP, p0, cut_end(np_P, ip2) - p0, q0, cut_end(np_Q, iq2) - q0, cuts, 2);
            for (auto const& g : m.groups) for (auto const& b : g.blocks)
              for (long P = g.P0; P < g.P1; ++P) for (long Q = b.Q0; Q < b.Q1; ++Q) active(p0 + P, q0 + Q) = 1.0;
          }
          int ip = mpi->comm.rank() / np_Q, iq = mpi->comm.rank() % np_Q;
          long P0 = cut(np_P, ip), NPl = cut_end(np_P, ip) - P0, Q0 = cut(np_Q, iq), NQl = cut_end(np_Q, iq) - Q0;
          auto mask = sc::make_pivot_pair_mask(NP, P0, NPl, Q0, NQl, cuts, 2);
          auto groups = mask.a2p_groups();
          nda::array<ComplexType, 4> Sigma_tile(ns, nkpts, NPl, NQl);
          for (long is = 0; is < ns; ++is) for (long ik = 0; ik < nkpts; ++ik) for (long P = 0; P < NPl; ++P) for (long Q = 0; Q < NQl; ++Q)
            Sigma_tile(is, ik, P, Q) = active(P0 + P, Q0 + Q) != 0.0 ? Sigma_PQ(is, ik, P0 + P, Q0 + Q) : ComplexType(5.0, 5.0);
          long nk_out = nlist;
          sc::thc_solver_comm::a2p_k_list_t kl;
          for (long k : reps) { kl.k_aux.push_back(k); kl.k_right.push_back(k); kl.k_left.push_back(wrong_left ? k : (k + 1) % nkpts); }
          kl.nk_out = nk_out;
          // Y budget 1 element: one k per batch; -1: the whole list fits for the smallest tile of the grid but not for the largest one
          long NPl_min = NP;
          for (int i = 0; i < np_P; ++i) NPl_min = std::min(NPl_min, cut_end(np_P, i) - cut(np_P, i));
          long budget = Y_budget >= 0 ? Y_budget : std::max(1L, nlist * ns * NPl_min * nbnd);
          math::shm::shared_array<nda::array<ComplexType, 5>> sS(std::addressof(node_comm), {2, ns, nk_out, nbnd, nbnd}, false);
          sS.set_zero();
          sc::thc_solver_comm::two_stage_a2p_t a2p(mpi->comm, np_Q, P0, Q0, NPl, ns, nbnd, kl, budget);
          sS.win().fence();
          a2p.project(Sigma_tile, thc, groups, sS, 1, timer, "", "", "", "");
          a2p.project(Sigma_tile, thc, groups, sS, 1, timer, "", "", "", "");   // the window is added to: twice the projection
          sS.node_sync();
          // window without the tau axis (ns, nk_out, nbnd, nbnd), projected once
          math::shm::shared_array<nda::array<ComplexType, 4>> sS4(std::addressof(node_comm), {ns, nk_out, nbnd, nbnd}, false);
          sS4.set_zero();
          sS4.win().fence();
          a2p.project(Sigma_tile, thc, groups, sS4, 0, timer, "", "", "", "");
          sS4.node_sync();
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
            app_log(2, "two_stage_a2p: Np {}, ns {}, grid {} x {}, Y budget {}: {:.3e}", NP, ns, np_P, np_Q, Y_budget, rel);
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

  // fits_in_node_memory at the boundary: with 0.6 of the free memory of the node the cache fits alone, and does not fit together with
  // other arrays of the same size (the margin of 0.4 covers the change of the free memory between the reads).
  TEST_CASE("fits_in_node_memory_boundary", "[methods][thc][gw][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    double avail_node = 0.0;   // free memory of this node, as read by the node root
    if (mpi->node_comm.root()) avail_node = double(utils::read_proc_mem().mem_available_kb) * 1024.0;
    mpi->node_comm.broadcast_n(&avail_node, 1, 0);
    double cache_per_rank = 0.6 * avail_node / double(mpi->node_comm.size());
    REQUIRE(solvers::scr_coulomb_t::fits_in_node_memory(*mpi, cache_per_rank, 0.0));
    REQUIRE(not solvers::scr_coulomb_t::fits_in_node_memory(*mpi, cache_per_rank, cache_per_rank));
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
    auto run = [&](bool fast, std::string const& prefix, bool drop_cache = false) {
      solvers::hf_t hf("ignore_g0", true);
      solvers::gw_t gw(&ft, "ignore_g0", prefix, fast);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "ignore_g0", fast);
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

  // thc_symmetry on a k mesh without Gamma, where G(R) on the k side carries a phase and the q mesh holds Gamma: zincblende LiH
  // (T_d) on the m x 2m x 2m mesh shifted by (1/2,0,0), m = 2 (32 k, 2 irreducible) and m = 3 (108 k, 6 irreducible; it has
  // self-conjugate points and phases other than +-1, +-i), 12 bands with whole multiplets, one orbit-closed pivot set of the
  // THC selection at thresh 1e-3 (smaller sets closed from a Cholesky seed have a symmetry defect above the limit on this cell).
  // (a) THC built with isdf_pivot_symmetry vs without it: Z(q) and the head vectors at the IBZ q.
  // (b) on the THC of (a) with symmetry, the pivot-permutation paths vs the dense paths (thc_symmetry = False): F, Sigma(tau,k),
  //     Dm, eps^-1(q->0) and the energies of one scGW iteration with gygi, and Pi(tau,q) of the G of that iteration in the block
  //     pairs that the permutation path computes. The two differ by the symmetry defect of the THC data; the tolerances are set
  //     from the values measured here. Skipped as thc_gw_pivot_permutation_qe on a (P, Q) grid with more ranks than closed blocks.
  TEST_CASE("thc_shifted_mesh_symmetry_qe", "[methods][thc][gw][qe][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    for (std::string const& src : {std::string("qe_lih244_shifted_sym"), std::string("qe_lih366_shifted_sym")}) {
      auto [outdir, prefix] = utils::utest_filename(src);
      ptree pt_mf;
      pt_mf.put("outdir", outdir);
      pt_mf.put("prefix", prefix);
      pt_mf.put("filetype", "h5");
      pt_mf.put("nbnd", 12);
      pt_mf.put("keep_multiplets", true);
      auto mf = std::make_shared<mf::MF>(mf::make_MF(mpi, pt_mf, "qe"));
      // the k list has no Gamma, the q list starts with it
      REQUIRE(nda::norm(mf->kpts_crystal()(0, nda::range::all)) > 0.1);
      REQUIRE(nda::norm(mf->Qpts()(0, nda::range::all)) < 1e-8);

      std::string pivot_file = "pivots_shifted.h5";
      auto cleanup = [&]() {
        mpi->comm.barrier();
        if (mpi->comm.root()) {
          remove(pivot_file.c_str());
          remove("coqui_shift_dense.mbpt.h5"); remove("coqui_shift_fast.mbpt.h5");
        }
        mpi->comm.barrier();
      };
      // orbit-closed pivots selected by the THC itself, shared by the builds with and without isdf_pivot_symmetry
      auto pt_piv = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
      pt_piv.put("isdf_pivot_symmetry", true);
      pt_piv.put("save", pivot_file);
      methods::make_thc_pivots(mf, pt_piv);
      auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
      pt_thc.put("pivot_file", pivot_file);
      pt_thc.put("ecut_center", "q");
      pt_thc.put("isdf_pivot_symmetry", true);
      thc_reader_t thc(mf, pt_thc);
      pt_thc.put("isdf_pivot_symmetry", false);
      thc_reader_t thc_nosym(mf, pt_thc);

      // (a) Z(q) and the head vectors
      double d_Z = 0.0;
      for (long iq = 0; iq < mf->nqpts_ibz(); ++iq) {
        auto Z1 = thc.Z(iq);
        auto Z0 = thc_nosym.Z(iq);
        d_Z = std::max(d_Z, rel_diff(Z1, Z0));
      }
      auto chi1 = nda::make_regular(thc.basis_head());
      auto chi0 = nda::make_regular(thc_nosym.basis_head());
      double d_chi = rel_diff(chi1, chi0);
      app_log(2, "{}: isdf_pivot_symmetry on vs off: Z {:.3e}, head vectors {:.3e}", src, d_Z, d_chi);
      // the difference is the symmetry error of the fit that the little-group average removes (measured 4e-5 and 7e-5)
      CHECK(d_Z < 3e-4);
      CHECK(d_chi < 3e-4);

      // (b) pivot_permutation vs dense
      imag_axes_ft::IAFT ft(1000, 1.2, imag_axes_ft::ir_basis, "high");
      long nblocks = thc.pivot_symmetry().block_start.size() - 1;
      auto [pgrid, bsize] = solvers::scr_coulomb_t::Pi_tau_perm_proc_grid(mpi->comm.size());
      auto why = solvers::scr_coulomb_t::pivot_permutation_ineligibility(*mf, thc.dZ_incore(), false);
      REQUIRE(why.empty());
      if (nblocks < std::max(pgrid[2], pgrid[3])) {
        app_log(2, "thc_shifted_mesh_symmetry_qe skipped: {} closed blocks, grid {} x {}", nblocks, pgrid[2], pgrid[3]);
        cleanup();
        continue;
      }
      struct result_t { nda::array<ComplexType, 5> Sigma; nda::array<ComplexType, 4> F, Dm; nda::array<ComplexType, 1> head;
                        double e_hf, e_corr; nda::array<ComplexType, 4> Pi; };
      nda::array<ComplexType, 5> G;   // the G whose Pi both paths evaluate: that of the dense iteration
      auto run = [&](bool fast, std::string const& out) {
        solvers::hf_t hf("gygi", fast);
        solvers::gw_t gw(&ft, "gygi", out, fast);
        solvers::scr_coulomb_t scr_eri(&ft, "rpa", "gygi", fast);
        simple_dyson dyson(mf.get(), &ft);
        MBState mb_state(mpi, ft, out);
        auto eri = mb_eri_t(thc, thc);
        iter_scf::iter_scf_t iter_sol("damping");
        auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf, &gw, &scr_eri), &iter_sol,
                                       1, false, 1e-9, true);
        result_t r{nda::array<ComplexType, 5>(mb_state.sSigma_tskij->local()), nda::array<ComplexType, 4>(mb_state.sF_skij->local()),
                   nda::array<ComplexType, 4>(mb_state.sDm_skij->local()), nda::array<ComplexType, 1>(*mb_state.eps_inv_head),
                   e_hf, e_corr, {}};
        if (G.size() == 0) G = nda::array<ComplexType, 5>(mb_state.sG_tskij->local());
        // Pi of every block, gathered on every rank
        auto dPi = scr_eri.eval_Pi_qdep(G, thc);
        auto shape = dPi.global_shape();
        r.Pi = nda::array<ComplexType, 4>(shape[0], shape[1], shape[2], shape[3]);
        r.Pi() = ComplexType(0.0);
        auto loc = dPi.local();
        auto o = dPi.origin();
        auto n = dPi.local_shape();
        r.Pi(nda::range(o[0], o[0] + n[0]), nda::range(o[1], o[1] + n[1]), nda::range(o[2], o[2] + n[2]),
             nda::range(o[3], o[3] + n[3])) = loc;
        mpi->comm.all_reduce_in_place_n(r.Pi.data(), r.Pi.size(), std::plus<>{});
        mpi->comm.barrier();
        return r;
      };
      auto dense = run(false, "coqui_shift_dense");
      auto fast = run(true, "coqui_shift_fast");
      // Pi: the block pairs of the permutation path (the others are not written)
      auto const& ps = thc.pivot_symmetry();
      auto sel = make_pair_orbit_selection(ps, pivot_block_cuts(ps.block_start, thc.Np(), pgrid[2]),
                                           pivot_block_cuts(ps.block_start, thc.Np(), pgrid[3]));
      double d_Pi2 = 0.0, n_Pi2 = 0.0;
      for (long it = 0; it < dense.Pi.shape(0); ++it)
        for (long iq = 0; iq < dense.Pi.shape(1); ++iq)
          for (long P = 0; P < thc.Np(); ++P)
            for (long Q = 0; Q < thc.Np(); ++Q)
              if (sel(P, Q)) {
                d_Pi2 += std::norm(fast.Pi(it, iq, P, Q) - dense.Pi(it, iq, P, Q));
                n_Pi2 += std::norm(dense.Pi(it, iq, P, Q));
              }
      double d_Pi = std::sqrt(d_Pi2 / n_Pi2);
      double d_sigma = rel_diff(fast.Sigma, dense.Sigma), d_F = rel_diff(fast.F, dense.F), d_Dm = rel_diff(fast.Dm, dense.Dm),
             d_head = rel_diff(fast.head, dense.head);
      double d_e = std::max(std::abs(fast.e_hf - dense.e_hf), std::abs(fast.e_corr - dense.e_corr));
      app_log(2, "{} (Np {}, {} blocks): permutation vs dense: Pi {:.3e}, Sigma {:.3e}, F {:.3e}, Dm {:.3e}, eps_inv_head {:.3e}, "
                 "|dE| {:.3e}; e_hf {}, e_corr {}", src, thc.Np(), nblocks, d_Pi, d_sigma, d_F, d_Dm, d_head, d_e, dense.e_hf, dense.e_corr);
      REQUIRE(d_sigma > 1e-16);   // the permutation path is taken
      CHECK(d_Pi < 1e-5);
      CHECK(d_sigma < 1e-5);
      CHECK(d_F < 1e-5);
      CHECK(d_Dm < 1e-5);
      CHECK(d_head < 1e-5);
      CHECK(d_e < 1e-5);
      cleanup();
    }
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
