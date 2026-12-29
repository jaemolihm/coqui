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

#include <random>

#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"

#include "nda/nda.hpp"
#include "nda/h5.hpp"

#include "utilities/mpi_context.h"
#include "utilities/test_common.hpp"
#include "IO/ptree/ptree_utilities.hpp"
#include "mean_field/default_MF.hpp"
#include "methods/MBPT_drivers.h"
#include "methods/mb_state/mb_state.hpp"
#include "methods/embedding/embed_eri_t.h"
#include "methods/embedding/dc_response.hpp"
#include "methods/embedding/embed_t.h"
#include "methods/ERI/eri_utils.hpp"
#include "methods/ERI/mb_eri_context.h"
#include "methods/SCF/simple_dyson.h"
#include "methods/SCF/scf_driver.hpp"
#include "methods/tests/closed_pivots.hpp"

namespace bdft_tests {

  using utils::VALUE_EQUAL;
  using utils::ARRAY_EQUAL;
  namespace mpi3 = boost::mpi3;
  using namespace methods;

  TEST_CASE("downfold_1e_mb", "[methods][embed][df_1e]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    double beta = 1000.0;
    double wmax = 120.0;

    std::string coqui_prefix = "downfold_1e_mb";
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis, "high");
    iter_scf::iter_scf_t iter_sol("damping");

    auto downfold = [&](
        std::shared_ptr<mf::MF> &mf, std::string wannier_file, std::string dc_type,
        std::array<double, 6> &refs, double eps) {
      solvers::hf_t hf;
      solvers::gw_t gw(&ft, "gygi_smallest_q", coqui_prefix);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "gygi_smallest_q");
      simple_dyson dyson(mf.get(), &ft);
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*20, "", "incore", "", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);

      auto psp = hamilt::make_pseudopot(*mf);
      write_mf_data(*mf, ft, *psp, coqui_prefix);
      mpi->comm.barrier();

      // cRPA from DFT Green's function
      MBState mb_state(ft, coqui_prefix, mf, wannier_file, true);
      ptree pt;
      pt.put("permut_symm", true);
      pt.put("force_real", true);
      pt.put("greens_func_source", "mf");
      embed_eri_t embed_2e(*mf, "gygi_smallest_q");
      embed_2e.downfolding_crpa(thc, mb_state, pt, "crpa");

      // Single-shot GW based on DFT Green's function
      [[maybe_unused]] auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                                      solvers::mb_solver_t(&hf,&gw,&scr_eri),
                                                      &iter_sol, 1, true, 1e-9, false);

      // DC from DFT Green's function; Fermionic Weiss field from DFT Green's function
      embed_t embed_1e(*mf, wannier_file, true);
      ptree pt_1e;
      pt_1e.put("update_dc", true);
      pt_1e.put("force_real", true);
      pt_1e.put("dc_type", dc_type);
      pt_1e.put("g_k_input", "scf");
      pt_1e.put("g_k_input_iter", 0);
      embed_1e.downfolding(mb_state, pt_1e);

      // check downfolded Hamiltonian
      std::string fname = coqui_prefix+".mbpt.h5";
      nda::array<ComplexType, 4> Vhf_gw_sIab;
      nda::array<ComplexType, 4> Vhf_dc_sIab;
      nda::array<ComplexType, 5> Sigma_gw_wsIab;
      nda::array<ComplexType, 5> Sigma_dc_wsIab;
      {
        h5::file file(fname, 'r');
        auto iter_grp = h5::group(file).open_group("downfold_1e/iter1");
        nda::h5_read(iter_grp, "Vhf_dc_sIab", Vhf_dc_sIab);
        nda::h5_read(iter_grp, "Sigma_dc_wsIab", Sigma_dc_wsIab);
      }
      app_log(2, "Vhf_dc_sIab: {0:.12f}, {1:.12f}, {2:.12f}",
              Vhf_dc_sIab(0,0,0,0).real(), Vhf_dc_sIab(0,0,1,1).real(), Vhf_dc_sIab(0,0,0,1).real());
      VALUE_EQUAL(Vhf_dc_sIab(0,0,0,0), refs[0], eps);
      VALUE_EQUAL(Vhf_dc_sIab(0,0,1,1), refs[1], eps);
      VALUE_EQUAL(Vhf_dc_sIab(0,0,0,1), refs[2], eps);

      nda::array<ComplexType, 5> Sigma_tsIab(ft.nt_f(), Sigma_dc_wsIab.shape(1),
                                             Sigma_dc_wsIab.shape(2), Sigma_dc_wsIab.shape(3),
                                             Sigma_dc_wsIab.shape(4));
      ft.w_to_tau(Sigma_dc_wsIab, Sigma_tsIab, imag_axes_ft::fermion);
      app_log(2, "Sigma_dc_tsIab: {0:.12f}, {1:.12f}, {2:.12f}",
              Sigma_tsIab(ft.nt_f()-1,0,0,0,0).real(), Sigma_tsIab(ft.nt_f()-1,0,0,1,1).real(),
              Sigma_tsIab(ft.nt_f()-1,0,0,0,1).real());
      VALUE_EQUAL(Sigma_tsIab(ft.nt_f()-1,0,0,0,0), refs[3], eps);
      VALUE_EQUAL(Sigma_tsIab(ft.nt_f()-1,0,0,1,1), refs[4], eps);
      VALUE_EQUAL(Sigma_tsIab(ft.nt_f()-1,0,0,0,1), refs[5], eps);
      mpi->comm.barrier();

      if (mpi->comm.root()) remove(fname.c_str());
      mpi->comm.barrier();
    };

    // the references are obtained in "sym_gw_dynamic_dc" cases
    SECTION("sym_gw_dynamic_dc") {
      std::array<double,6> refs = {0.994863460627, 0.392527791391, 0.003913713921,
                                    -0.205980066335, -0.086783668184, -0.000961596821};
      auto [outdir, prefix] = utils::utest_filename("qe_lih222_sym");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold(mf, wannier_file, "gw_dynamic_u", refs, 1e-6);
    }
    SECTION("nosym_gw_dynamic_dc") {
      std::array<double,6> refs = {0.994863460627, 0.392527791391, 0.003913713921,
                                    -0.205980066335, -0.086783668184, -0.000961596821};
      auto [outdir, prefix] = utils::utest_filename("qe_lih222");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold(mf, wannier_file, "gw_dynamic_u", refs, 1e-5);
    }
  }

TEST_CASE("downfold_1e_mb_qp", "[methods][embed][df_1e]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    double beta = 1000.0;
    double wmax = 1.2;

    std::string coqui_prefix = "downfold_1e_mb";
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis, "high");
    iter_scf::iter_scf_t iter_sol("damping");

    auto downfold = [&](
        std::shared_ptr<mf::MF> &mf, std::string wannier_file, std::string dc_type,
        std::array<double, 12> &refs, double eps) {

      solvers::hf_t hf;
      solvers::gw_t gw(&ft, "gygi_smallest_q", coqui_prefix);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "gygi_smallest_q");
      simple_dyson dyson(mf.get(), &ft);
      thc_reader_t thc(mf, make_thc_reader_ptree(0, "", "incore", "", "bdft",
                                                 1e-8, mf->ecutrho(), 1, 1024, 10, 0.4));
      auto eri = mb_eri_t(thc, thc);
      auto psp = hamilt::make_pseudopot(*mf);
      write_mf_data(*mf, ft, *psp, coqui_prefix);
      mpi->comm.barrier();

      MBState mb_state(ft, coqui_prefix, mf, wannier_file, true);
      ptree pt;
      pt.put("permut_symm", true);
      pt.put("force_real", true);
      pt.put("greens_func_source", "mf");
      embed_eri_t embed_2e(*mf, "gygi_smallest_q");
      embed_2e.downfolding_crpa(thc, mb_state, pt, "crpa");

      [[maybe_unused]] auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                                      solvers::mb_solver_t(&hf,&gw,&scr_eri),
                                                      &iter_sol, 1, true, 1e-9, false);

      qp_params_t qp_params("sc", "pade", 18, 1e-8, 1e-8, "qpscf", false, "qp_energy");
      embed_t embed_1e(*mf, wannier_file, true);
      ptree pt_1e;
      pt_1e.put("update_dc", true);
      pt_1e.put("force_real", true);
      pt_1e.put("dc_type", dc_type);
      embed_1e.downfolding(mb_state, pt_1e, &qp_params);

      // check downfolded Hamiltonian
      std::string fname = coqui_prefix+".mbpt.h5";
      nda::array<ComplexType, 4> Vhf_gw_sIab;
      nda::array<ComplexType, 4> Vhf_dc_sIab;
      nda::array<ComplexType, 4> Vcorr_gw_sIab;
      nda::array<ComplexType, 4> Vcorr_dc_sIab;
      {
        h5::file file(fname, 'r');
        auto iter_grp = h5::group(file).open_group("downfold_1e/iter1");
        nda::h5_read(iter_grp, "Vhf_gw_sIab", Vhf_gw_sIab);
        nda::h5_read(iter_grp, "Vhf_dc_sIab", Vhf_dc_sIab);
        nda::h5_read(iter_grp, "Vcorr_gw_sIab", Vcorr_gw_sIab);
        nda::h5_read(iter_grp, "Vcorr_dc_sIab", Vcorr_dc_sIab);
      }
      app_log(2, "Vhf_gw_sIab: {0:.12f}, {1:.12f}, {2:.12f}",
              Vhf_gw_sIab(0,0,0,0).real(), Vhf_gw_sIab(0,0,1,1).real(), Vhf_gw_sIab(0,0,0,1).real());
      app_log(2, "Vhf_dc_sIab: {0:.12f}, {1:.12f}, {2:.12f}",
              Vhf_dc_sIab(0,0,0,0).real(), Vhf_dc_sIab(0,0,1,1).real(), Vhf_dc_sIab(0,0,0,1).real());
      app_log(2, "Vcorr_gw_sIab: {0:.12f}, {1:.12f}, {2:.12f}",
              Vcorr_gw_sIab(0,0,0,0).real(), Vcorr_gw_sIab(0,0,1,1).real(), Vcorr_gw_sIab(0,0,0,1).real());
      app_log(2, "Vcorr_dc_sIab: {0:.12f}, {1:.12f}, {2:.12f}",
              Vcorr_dc_sIab(0,0,0,0).real(), Vcorr_dc_sIab(0,0,1,1).real(), Vcorr_dc_sIab(0,0,0,1).real());
      VALUE_EQUAL(Vhf_gw_sIab(0,0,0,0), refs[0], eps);
      VALUE_EQUAL(Vhf_gw_sIab(0,0,1,1), refs[1], eps);
      VALUE_EQUAL(Vhf_gw_sIab(0,0,0,1), refs[2], eps);

      VALUE_EQUAL(Vhf_dc_sIab(0,0,0,0), refs[3], eps);
      VALUE_EQUAL(Vhf_dc_sIab(0,0,1,1), refs[4], eps);
      VALUE_EQUAL(Vhf_dc_sIab(0,0,0,1), refs[5], eps);

      VALUE_EQUAL(Vcorr_gw_sIab(0,0,0,0), refs[6], eps);
      VALUE_EQUAL(Vcorr_gw_sIab(0,0,1,1), refs[7], eps);
      VALUE_EQUAL(Vcorr_gw_sIab(0,0,0,1), refs[8], eps);

      VALUE_EQUAL(Vcorr_dc_sIab(0,0,0,0), refs[9], eps);
      VALUE_EQUAL(Vcorr_dc_sIab(0,0,1,1), refs[10], eps);
      VALUE_EQUAL(Vcorr_dc_sIab(0,0,0,1), refs[11], eps);
      mpi->comm.barrier();

      if (mpi->comm.root()) remove(fname.c_str());
      mpi->comm.barrier();
    };

    // the references are obtained using
    //    a) isdf threshold = 1e-8, chol_blk = 1
    //    b) Pade with Nfit = 18, eta = 1e-8, qp-eqn threshold = 1e-8
    //    c) with space-group symmetries activated.
    // AC seems to amplify the error coming from DFT w/ and w/o symmetry, resulting
    // in errors ~ 1e-3. The Wannier functions in the two cases are therefore not
    // exactly the same.
    // This is mainly because of the presence of very deep orbital (Li: 1s).
    SECTION("sym_gw_dc") {
      std::array<double,12> refs = {0.123474085511, -0.543810434672, 0.004800884640,
                                    1.345183158146, 0.613449576594, 0.004843167376,
                                    0.237810227112, 0.079665538571, 0.000517075666,
                                    0.0, 0.0, 0.0};
      auto [outdir, prefix] = utils::utest_filename("qe_lih222_sym");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold(mf, wannier_file, "gw", refs, 1e-3);
    }

    SECTION("nosym_gw_dc") {
      std::array<double,12> refs = {0.123474085511, -0.543810434672, 0.004800884640,
                                    1.345183158146, 0.613449576594, 0.004843167376,
                                    0.237810227112, 0.079665538571, 0.000517075666,
                                    0.0, 0.0, 0.0};
      auto [outdir, prefix] = utils::utest_filename("qe_lih222");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold(mf, wannier_file, "gw", refs, 1e-3);
    }
  }

  TEST_CASE("dmft_embed_mixing", "[methods][embed]") {
    // dmft_embed at embed_iter >= 1, qp and Dyson paths: damping(0.5) vs 0.5*X_new + 0.5*X_prev, with X_new
    // from damping(1) and X_prev read from the first embed iteration; DIIS(0.5) vs damping(0.5) bitwise (one mixing per call,
    // so DIIS damps); the default iter_alg (DIIS, mixing 1) vs damping(1) bitwise.
    auto& mpi = utils::make_unit_test_mpi_context();
    bool qp = false;
    SECTION("qp") { qp = true; }
    SECTION("dyson") { qp = false; }

    imag_axes_ft::IAFT ft(1000.0, 1.2, imag_axes_ft::ir_basis, "high");
    std::string coqui_prefix = qp ? "dmft_embed_mixing_qp" : "dmft_embed_mixing_dyson";
    std::string fname = coqui_prefix + ".mbpt.h5";
    // A checkpoint left by an interrupted run would shift every downfold/embed iteration.
    if (mpi->comm.root()) remove(fname.c_str());
    mpi->comm.barrier();
    auto [outdir, prefix] = utils::utest_filename("qe_lih222_sym");
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
    std::string wannier_file = outdir + "/lih_wan.h5";

    iter_scf::iter_scf_t scf_sol("damping");
    solvers::hf_t hf;
    solvers::gw_t gw(&ft, "gygi_smallest_q", coqui_prefix);
    solvers::scr_coulomb_t scr_eri(&ft, "rpa", "gygi_smallest_q");
    simple_dyson dyson(mf.get(), &ft);
    thc_reader_t thc(mf, make_thc_reader_ptree(0, "", "incore", "", "bdft",
                                               1e-8, mf->ecutrho(), 1, 1024, 10, 0.4));
    auto eri = mb_eri_t(thc, thc);
    auto psp = hamilt::make_pseudopot(*mf);
    write_mf_data(*mf, ft, *psp, coqui_prefix);
    mpi->comm.barrier();

    MBState mb_state(ft, coqui_prefix, mf, wannier_file, true);
    ptree pt;
    pt.put("permut_symm", true);
    pt.put("force_real", true);
    pt.put("greens_func_source", "mf");
    embed_eri_t embed_2e(*mf, "gygi_smallest_q");
    embed_2e.downfolding_crpa(thc, mb_state, pt, "crpa");
    [[maybe_unused]] auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                                    solvers::mb_solver_t(&hf,&gw,&scr_eri),
                                                    &scf_sol, 1, true, 1e-9, false);

    qp_params_t qp_params("sc", "pade", 18, 1e-8, 1e-8, "qpscf", false, "qp_energy");
    embed_t embed(*mf, wannier_file, true);
    ptree pt_1e;
    pt_1e.put("update_dc", true);
    pt_1e.put("force_real", true);
    pt_1e.put("dc_type", "gw");
    // A first downfold_1e and embed iteration (no mixing), then a second downfold_1e; the iteration numbers
    // follow the qp or Dyson workflow (qp: downfold_1e/iter1, embed/iter1; Dyson: from scf/iter1, so iter2).
    // Local corrections given directly, scaled by c, so that two calls differ.
    auto set_local = [&](MBState &state, double c) {
      auto &proj = state.proj_boson.value().proj_fermi();
      long nw = ft.nw_f(), ns = mf->nspin(), nI = proj.nImps(), nO = proj.nImpOrbs();
      state.Sigma_imp_wsIab.emplace(nda::array<ComplexType, 5>(nw, ns, nI, nO, nO));
      state.Vcorr_dc_sIab.emplace(nda::array<ComplexType, 4>(ns, nI, nO, nO));
      state.Vhf_imp_sIab.emplace(nda::array<ComplexType, 4>(ns, nI, nO, nO));
      state.Vhf_dc_sIab.emplace(nda::array<ComplexType, 4>(ns, nI, nO, nO));
      state.Sigma_imp_wsIab.value() = 0.0;
      state.Vcorr_dc_sIab.value() = 0.0;
      state.Vhf_imp_sIab.value() = 0.0;
      state.Vhf_dc_sIab.value() = 0.0;
      for (long s = 0; s < ns; ++s)
        for (long I = 0; I < nI; ++I)
          for (long a = 0; a < nO; ++a) {
            state.Vhf_imp_sIab.value()(s, I, a, a) = c;
            state.Vcorr_dc_sIab.value()(s, I, a, a) = 0.5 * c;
            for (long n = 0; n < nw; ++n)
              state.Sigma_imp_wsIab.value()(n, s, I, a, a) = 0.1 * c / (ft.omega(ft.wn_mesh()(n)) + 1.0);
          }
    };
    // The Dyson dmft_embed requires downfold_1e and downfold_2e at the same iteration, both numbered
    // from the scf/embed iteration: each Dyson downfolding redoes the cRPA one first (2e, then 1e).
    auto downfold = [&](MBState &state) {
      if (qp) embed.downfolding(state, pt_1e, &qp_params);
      else {
        embed_2e.downfolding_crpa(thc, state, pt, "crpa");
        embed.downfolding(state, pt_1e);
      }
    };
    downfold(mb_state);
    iter_scf::iter_scf_t damp1(iter_scf::damp_t(1.0));
    set_local(mb_state, 1.0);
    embed.dmft_embed(mb_state, dyson, &damp1, qp, false);
    // The next downfold_1e reads the impurity quantities of the current one
    if (mpi->comm.root()) {
      h5::file file(fname, 'a');
      long d1 = 0;
      h5::h5_read(h5::group(file).open_group("downfold_1e"), "final_iter", d1);
      auto grp = h5::group(file).open_group("downfold_1e/iter" + std::to_string(d1));
      nda::h5_write(grp, "Vhf_imp_sIab", mb_state.Vhf_imp_sIab.value(), false);
      nda::h5_write(grp, "Sigma_imp_wsIab", mb_state.Sigma_imp_wsIab.value(), false);
    }
    mpi->comm.barrier();
    downfold(mb_state);

    // embed/iter{e1} is the unmixed first call; every later call mixes with it and writes iter{e1 + 1}.
    long e1 = 0;
    using flat_t = std::vector<ComplexType>;
    // The mixed datasets of each path: qp Vhf, Vcorr, Sigma; Dyson F (= Vhf), Sigma.
    std::vector<std::string> mixed = qp ? std::vector<std::string>{"Vhf_skij", "Vcorr_skij", "Sigma_tskij"}
                                        : std::vector<std::string>{"F_skij", "Sigma_tskij"};
    auto read_embed = [&](long iter) {
      std::vector<flat_t> out;
      h5::file file(fname, 'r');
      auto grp = h5::group(file).open_group("embed/iter" + std::to_string(iter));
      for (auto const& name : mixed) {
        if (name == "Sigma_tskij") {
          nda::array<ComplexType, 5> A;
          nda::h5_read(grp, name, A);
          out.emplace_back(A.data(), A.data() + A.size());
        } else {
          nda::array<ComplexType, 4> A;
          nda::h5_read(grp, name, A);
          out.emplace_back(A.data(), A.data() + A.size());
        }
      }
      return out;
    };
    // Each call mixes with embed/iter{e1} and overwrites embed/iter{e1 + 1}.
    auto embed_again = [&](iter_scf::iter_scf_t &sol) {
      // Every call repeats the same DMFT iteration. The Dyson path mixes with embed/iter{final_iter}, so
      // final_iter goes back to e1; the qp path mixes with embed/iter{weiss_f_iter - 1}, which is e1 here.
      // The barrier closes every rank's read of the checkpoint before rank 0 opens it for writing.
      mpi->comm.barrier();
      if (mpi->comm.root()) {
        h5::file file(fname, 'a');
        auto grp = h5::group(file).open_group("embed");
        h5::h5_write(grp, "final_iter", e1);
      }
      mpi->comm.barrier();
      MBState state(ft, coqui_prefix, mf, wannier_file, true);
      set_local(state, 2.0);
      embed.dmft_embed(state, dyson, &sol, qp, false);
      mpi->comm.barrier();
      return read_embed(e1 + 1);
    };

    if (mpi->comm.root()) {
      h5::file file(fname, 'r');
      h5::h5_read(h5::group(file).open_group("embed"), "final_iter", e1);
    }
    mpi->comm.broadcast_n(&e1, 1, 0);
    auto prev = read_embed(e1);
    auto X_new = embed_again(damp1);
    iter_scf::iter_scf_t damp_half(iter_scf::damp_t(0.5));
    auto X_half = embed_again(damp_half);
    iter_scf::iter_scf_t diis_half(iter_scf::diis_t(0.5, 5, 3, "commutator"));
    auto X_diis_half = embed_again(diis_half);
    iter_scf::iter_scf_t diis_default(iter_scf::diis_t(1.0, 5, 3, "commutator"));
    auto X_diis = embed_again(diis_default);
    REQUIRE(X_new.size() == mixed.size());
    for (size_t i = 0; i < mixed.size(); ++i) {
      REQUIRE(X_new[i].size() == prev[i].size());
      double err_half = 0.0, norm_half = 0.0, err_diis = 0.0;
      for (size_t j = 0; j < X_new[i].size(); ++j) {
        auto expected = 0.5 * X_new[i][j] + 0.5 * prev[i][j];
        err_half += std::norm(X_half[i][j] - expected);
        norm_half += std::norm(expected);
        err_diis += std::norm(X_diis[i][j] - X_new[i][j]);
      }
      REQUIRE(std::sqrt(err_half) <= 1e-14 * std::sqrt(norm_half));
      REQUIRE(X_diis_half[i] == X_half[i]);
      REQUIRE(err_diis == 0.0);
    }

    mpi->comm.barrier();
    if (mpi->comm.root()) remove(fname.c_str());
    mpi->comm.barrier();
  }

  TEST_CASE("downfold_gloc", "[methods][embed][df_1e]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    double beta = 1000.0;
    double wmax = 3.0;

    std::string coqui_prefix = "downfold_gloc";
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis, "high");

    auto downfold = [&](
        std::shared_ptr<mf::MF> &mf, std::string wannier_file,
        std::array<double, 3> &refs, double eps) {
      auto psp = hamilt::make_pseudopot(*mf);
      write_mf_data(*mf, ft, *psp, coqui_prefix);
      mpi->comm.barrier();

      MBState mb_state(ft, coqui_prefix, mf, wannier_file, false);
      embed_t embed(*mf);
      auto [hloc_sIab, gloc_tsIab] = embed.downfold_gloc(mb_state, true, "scf", 0);

      // Hloc is real (force_real) and Hermitian
      for (long a = 0; a < hloc_sIab.shape(2); ++a)
        for (long b = 0; b < hloc_sIab.shape(3); ++b) {
          VALUE_EQUAL(hloc_sIab(0,0,a,b).imag(), 0.0, 1e-12);
          VALUE_EQUAL(hloc_sIab(0,0,a,b), std::conj(hloc_sIab(0,0,b,a)), 1e-12);
        }

      app_log(2, "gloc: {0:.12f}, {1:.12f}, {2:.12f}",
              gloc_tsIab(ft.nt_f()-1,0,0,0,0).real(),
              gloc_tsIab(ft.nt_f()-1,0,0,1,1).real(),
              gloc_tsIab(ft.nt_f()-1,0,0,2,2).real());
      VALUE_EQUAL(gloc_tsIab(ft.nt_f()-1,0,0,0,0), refs[0], eps);
      VALUE_EQUAL(gloc_tsIab(ft.nt_f()-1,0,0,1,1), refs[1], eps);
      VALUE_EQUAL(gloc_tsIab(ft.nt_f()-1,0,0,2,2), refs[2], eps);
      mpi->comm.barrier();

      if (mpi->comm.root()) {
        std::string filename = coqui_prefix + ".mbpt.h5";
        remove(filename.c_str());
      }
      mpi->comm.barrier();
    };

    SECTION("sym_svo") {
      std::array<double,3> refs = {-0.166663724238, -0.166663724238, -0.166663724238};
      auto [outdir, prefix] = utils::utest_filename("qe_svo222_sym");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_svo222_sym"));
      std::string wannier_file = outdir + "/../mlwf/svo.mlwf.h5";
      downfold(mf, wannier_file, refs, 1e-10);
    }
  }

  TEST_CASE("downfold_Gloc_to_h5", "[methods][embed]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    imag_axes_ft::IAFT ft(1000.0, 1.2, imag_axes_ft::ir_basis, "high", false);

    auto downfold = [&](mf::MF &mf, std::string wannier_file) {
      // write dft data
      auto psp = hamilt::make_pseudopot(mf);
      write_mf_data(mf, ft, *psp, "gloc");
      mpi->comm.barrier();

      // Read dft Green's function
      auto sG_tskij = math::shm::make_shared_array<Array_view_5D_t>(
          *mpi, {ft.nt_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()});

      projector_t proj(mf, wannier_file);
      {
        h5::file file("gloc.mbpt.h5", 'r');
        auto iter_grp = h5::group(file).open_group("scf/iter0");
        compute_G_from_mf(iter_grp, ft, sG_tskij);
      }
      mpi->comm.barrier();

      // Downfolding
      auto Gloc = proj.downfold_loc(sG_tskij, "Gloc");
      app_log(2, "Gloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}, {4:.12f}",
              Gloc(0,0,0,0,0).real(), Gloc(0,0,0,1,1).real(),
              Gloc(ft.nt_f()-1,0,0,0,0).real(), Gloc(ft.nt_f()-1,0,0,1,1).real(),
              Gloc(ft.nt_f()-1,0,0,0,1).real());
      VALUE_EQUAL(Gloc(0,0,0,0,0), 0.0, 1e-8);
      VALUE_EQUAL(Gloc(0,0,0,1,1), 0.0, 1e-8);
      VALUE_EQUAL(Gloc(ft.nt_f()-1,0,0,0,0), -0.988929386332, 1e-8);
      VALUE_EQUAL(Gloc(ft.nt_f()-1,0,0,1,1), -0.999056693835, 1e-8);
      VALUE_EQUAL(Gloc(ft.nt_f()-1,0,0,0,1), -0.000017119016, 1e-8);
      mpi->comm.barrier();

      if (mpi->comm.root()) remove("gloc.mbpt.h5");
      mpi->comm.barrier();
    };

    SECTION("sym") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222_sym");
      auto mf = mf::default_MF(mpi, "qe_lih222_sym");
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold(mf, wannier_file);
    }
    SECTION("nosym") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222");
      auto mf = mf::default_MF(mpi, "qe_lih222");
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold(mf, wannier_file);
    }

  }

  TEST_CASE("downfold_coulomb", "[methods][embed][df_2e]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    std::string coqui_prefix = "downfold_coulomb";

    auto downfold = [&](
    std::shared_ptr<mf::MF> &mf, std::string wannier_file,
    std::array<double, 6> &refs, double eps) {

      int nIpts = mf->nbnd() * 15;
      std::string cd_dir = "";
      std::string storage = "incore";
      std::string save = "";
      std::string format = "bdft";
      double thresh = 1e-10;
      double ecut = mf->ecutrho();
      int chol_block_size = 1;
      int matrix_block_size = 1024;
      thc_reader_t thc(
        mf,
        make_thc_reader_ptree(
          nIpts, cd_dir, storage, save, format, thresh, ecut,
          chol_block_size, matrix_block_size)
      );

      ptree pt;
      pt.put("prefix", coqui_prefix);
      pt.put("wannier_file", wannier_file);
      pt.put("greens_func_source", "mf");
      pt.put("screen_type", "crpa");
      pt.put("div_treatment", "gygi_smallest_q");
      pt.put("beta", 1000.0);
      // wmax is left to the default from mf::wmax_from_mf; the references below depend on it.
      auto [Vloc, Wloc_w] = downfold_coulomb_with_projector_from_h5(thc, pt);

      // alpha = 10
      // Vloc: 0.602394239233, 0.552158246110, 0.552161743535
      // Wloc_w0: -0.420167997680, -0.411211138381, -0.411203307865
      // alpha = 15
      // Vloc: 0.602063603449, 0.552015228505, 0.552021449904
      // Wloc_w0: -0.420102061356, -0.411297369322, -0.411298486199
      // alpha = 20
      // Vloc: 0.602097182891, 0.552027879790, 0.552026756400
      //Wloc_w0: -0.420151990687, -0.411333804347, -0.411330635493
      app_log(2, "Vloc: {0:.12f}, {1:.12f}, {2:.12f}",
              Vloc(0, 0, 0, 0).real(), Vloc(0, 0, 1, 1).real(), Vloc(0, 0, 2, 2).real());

      VALUE_EQUAL(Vloc(0, 0, 0, 0), refs[0], eps);
      VALUE_EQUAL(Vloc(0, 0, 1, 1), refs[1], eps);
      VALUE_EQUAL(Vloc(0, 0, 2, 2), refs[2], eps);

      app_log(2, "Wloc_w0: {0:.12f}, {1:.12f}, {2:.12f}", 
              Wloc_w(0, 0, 0, 0, 0).real(), Wloc_w(0, 0, 0, 1, 1).real(), Wloc_w(0, 0, 0, 2, 2).real());

      VALUE_EQUAL(Wloc_w(0, 0, 0, 0, 0), refs[3], eps);
      VALUE_EQUAL(Wloc_w(0, 0, 0, 1, 1), refs[4], eps);
      VALUE_EQUAL(Wloc_w(0, 0, 0, 2, 2), refs[5], eps);

      mpi->comm.barrier();

      if (mpi->comm.root()) {
        std::string filename = coqui_prefix + ".mbpt.h5";
        remove(filename.c_str());
      }
    };

    SECTION("sym_svo") {
      // references obtatined from N_mu = 20 * N_orbs
      std::array<double,6> refs = {0.602097182891, 0.552027879790, 0.552026756400,
                                   -0.420151990687, -0.411333804347, -0.411330635493};
      auto [outdir, prefix] = utils::utest_filename("qe_svo222_sym");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_svo222_sym"));
      std::string wannier_file = outdir + "/../mlwf/svo.mlwf.h5";
      downfold(mf, wannier_file, refs, 1e-4);
    }
  }

  TEST_CASE("downfold_2e_crpa", "[methods][embed][df_2e]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    auto downfold_crpa = [&](
        std::shared_ptr<mf::MF> &mf, std::string wannier_file) {
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*20, "", "incore", "", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));

      std::string prefix = "coqui";
      imag_axes_ft::IAFT ft(1000.0, 1.2, imag_axes_ft::ir_basis, "high", true);
      simple_dyson dyson(mf.get(), &ft);
      write_mf_data(*mf, ft, dyson, prefix);
      mpi->comm.barrier();

      nda::array<ComplexType, 4> Vloc;
      nda::array<ComplexType, 5> Wloc;
      nda::array<ComplexType, 5> Uloc;
      // downfold_2e with crpa mode
      MBState mb_state(ft, prefix, mf, wannier_file, true);
      ptree pt;
      pt.put("permut_symm", true);
      pt.put("force_real", true);
      pt.put("greens_func_source", "");
      embed_eri_t embed_2e(*mf, "gygi_smallest_q");
      embed_2e.downfolding_crpa(thc, mb_state, pt, "crpa");
      mpi->comm.barrier();

      long iter;
      h5::file file(prefix+".mbpt.h5", 'r');
      auto df_grp = h5::group(file).open_group("downfold_2e");
      h5::h5_read(df_grp, "final_iter", iter);
      auto iter_grp = df_grp.open_group("iter"+std::to_string(iter));
      nda::h5_read(iter_grp, "Vloc_abcd", Vloc);
      nda::h5_read(iter_grp, "Uloc_wabcd", Uloc);

      app_log(2, "Vloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              Vloc(0,0,0,0).real(), Vloc(0,1,0,1).real(),
              Vloc(1,1,1,1).real(), Vloc(0,0,1,1).real());
      app_log(2, "Uloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              Uloc(0,0,0,0,0).real(), Uloc(0,0,1,0,1).real(),
              Uloc(0,1,1,1,1).real(), Uloc(0,0,0,1,1).real());
      VALUE_EQUAL(Vloc(0,0,0,0), 1.416143628383, 1e-5);
      VALUE_EQUAL(Vloc(0,1,0,1), 0.000042865260, 1e-5);
      VALUE_EQUAL(Vloc(1,1,1,1), 0.555000665573, 1e-5);
      VALUE_EQUAL(Vloc(0,0,1,1), 0.254836731135, 1e-5);

      VALUE_EQUAL(Uloc(0,0,0,0,0), -0.350315268764, 1e-5);
      VALUE_EQUAL(Uloc(0,0,1,0,1), -0.000005850911, 1e-5);
      VALUE_EQUAL(Uloc(0,1,1,1,1), -0.220910992415, 1e-5);
      VALUE_EQUAL(Uloc(0,0,0,1,1), -0.115140041097, 1e-5);
      mpi->comm.barrier();

      if (mpi->comm.root()) {
        std::string filename = prefix + ".mbpt.h5";
        remove(filename.c_str());
      }
      mpi->comm.barrier();
    };

    SECTION("nosym_qe") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold_crpa(mf, wannier_file);
    }

    SECTION("sym_qe") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222_sym");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold_crpa(mf, wannier_file);
    }
  }

  TEST_CASE("compute_downfolded_coulomb_tensors", "[methods][embed][df_2e]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    auto test_compute = [&](std::shared_ptr<mf::MF> &mf, std::string wannier_file) {
      int nIpts = mf->nbnd() * 20;
      std::string cd_dir = "";
      std::string storage = "incore";
      std::string save = "";
      std::string format = "bdft";
      double thresh = 1e-10;
      double ecut = mf->ecutrho();
      int chol_block_size = 1;
      int matrix_block_size = 1024;
      thc_reader_t thc(
        mf,
        make_thc_reader_ptree(
          nIpts, cd_dir, storage, save, format, thresh, ecut,
          chol_block_size, matrix_block_size)
      );

      std::string prefix = "coqui";
      double beta = 1000.0;
      double wmax = 1.2;
      std::string precision = "high";
      bool verbose = true;
      imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis, precision, verbose);
      simple_dyson dyson(mf.get(), &ft);
      write_mf_data(*mf, ft, dyson, prefix);
      mpi->comm.barrier();

      bool translate_home_cell = true;
      MBState mb_state(ft, prefix, mf, wannier_file, translate_home_cell);
      bool force_permut_symm = true;
      bool force_real = true;
      bool write_to_hdf5 = false;
      bool q_dependent_output = false;
      std::string greens_func_source = "scf";
      long greens_func_iteration = 0;

      embed_eri_t embed_2e(*mf, "gygi_smallest_q");

      // --- RPA ---
      std::string screen_type_rpa = "rpa";
      auto [Vloc_rpa, Wloc_rpa] = embed_2e.compute_downfolded_coulomb_tensors(
        thc, mb_state, screen_type_rpa, force_permut_symm, force_real, &ft,
        greens_func_source, greens_func_iteration, write_to_hdf5, q_dependent_output);

      app_log(2, "[RPA] Vloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              Vloc_rpa(0,0,0,0).real(), Vloc_rpa(0,1,0,1).real(),
              Vloc_rpa(1,1,1,1).real(), Vloc_rpa(0,0,1,1).real());
      app_log(2, "[RPA] Wloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              Wloc_rpa(0,0,0,0,0).real(), Wloc_rpa(0,0,1,0,1).real(),
              Wloc_rpa(0,1,1,1,1).real(), Wloc_rpa(0,0,0,1,1).real());

      // Compare Vloc_rpa to Vloc from downfold_2e_crpa
      VALUE_EQUAL(Vloc_rpa(0,0,0,0), 1.416143628383, 1e-5);
      VALUE_EQUAL(Vloc_rpa(0,1,0,1), 0.000042865260, 1e-5);
      VALUE_EQUAL(Vloc_rpa(1,1,1,1), 0.555000665573, 1e-5);
      VALUE_EQUAL(Vloc_rpa(0,0,1,1), 0.254836731135, 1e-5);
              
      // Compare Wloc_rpa to Wloc from downfold_2e_crpa
      VALUE_EQUAL(Wloc_rpa(0,0,0,0,0), -0.350315268764, 1e-5);
      VALUE_EQUAL(Wloc_rpa(0,0,1,0,1), -0.000005850911, 1e-5);
      VALUE_EQUAL(Wloc_rpa(0,1,1,1,1), -0.220910992415, 1e-5);
      VALUE_EQUAL(Wloc_rpa(0,0,0,1,1), -0.115140041097, 1e-5);

      // --- cRPA ---
      std::string screen_type_crpa = "crpa";
      auto [Vloc_crpa, Wloc_crpa] = embed_2e.compute_downfolded_coulomb_tensors(
        thc, mb_state, screen_type_crpa, force_permut_symm, force_real, &ft,
        greens_func_source, greens_func_iteration, write_to_hdf5, q_dependent_output);

      app_log(2, "[cRPA] Vloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              Vloc_crpa(0,0,0,0).real(), Vloc_crpa(0,1,0,1).real(),
              Vloc_crpa(1,1,1,1).real(), Vloc_crpa(0,0,1,1).real());
      app_log(2, "[cRPA] Wloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              Wloc_crpa(0,0,0,0,0).real(), Wloc_crpa(0,0,1,0,1).real(),
              Wloc_crpa(0,1,1,1,1).real(), Wloc_crpa(0,0,0,1,1).real());

      // Compare Vloc_rpa to Vloc from downfold_2e_crpa
      VALUE_EQUAL(Vloc_crpa(0,0,0,0), 1.416143628383, 1e-5);
      VALUE_EQUAL(Vloc_crpa(0,1,0,1), 0.000042865260, 1e-5);
      VALUE_EQUAL(Vloc_crpa(1,1,1,1), 0.555000665573, 1e-5);
      VALUE_EQUAL(Vloc_crpa(0,0,1,1), 0.254836731135, 1e-5);

      // Compare Wloc_crpa to Uloc from downfold_2e_crpa
      VALUE_EQUAL(Wloc_crpa(0,0,0,0,0), -0.350315268764, 1e-5);
      VALUE_EQUAL(Wloc_crpa(0,0,1,0,1), -0.000005850911, 1e-5);
      VALUE_EQUAL(Wloc_crpa(0,1,1,1,1), -0.220910992415, 1e-5);
      VALUE_EQUAL(Wloc_crpa(0,0,0,1,1), -0.115140041097, 1e-5);

      mpi->comm.barrier();

      if (mpi->comm.root()) {
        std::string filename = prefix + ".mbpt.h5";
        remove(filename.c_str());
      }
      mpi->comm.barrier();
    };

    SECTION("nosym_qe") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      test_compute(mf, wannier_file);
    }

    SECTION("sym_qe") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222_sym");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      test_compute(mf, wannier_file);
    }
  }

  TEST_CASE("downfold_2e_edmft", "[methods][embed][df_2e]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    auto downfold_edmft = [&](
        std::shared_ptr<mf::MF> &mf, std::string wannier_file) {
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*20, "", "incore", "", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));

      std::string prefix = "coqui";
      imag_axes_ft::IAFT ft(1000.0, 1.2, imag_axes_ft::ir_basis, "high", true);
      simple_dyson dyson(mf.get(), &ft);
      write_mf_data(*mf, ft, dyson, prefix);
      mpi->comm.barrier();

      // downfold_2e with edmft mode
      MBState mb_state(ft, prefix, mf, wannier_file, true);
      ptree pt;
      pt.put("permut_symm", true);
      pt.put("force_real", true);
      // FIXME ?
      pt.put("greens_func_source", "mf");
      embed_eri_t embed_2e(*mf, "gygi_smallest_q");
      embed_2e.downfolding_edmft(thc, mb_state, pt, "gw_edmft");
      mpi->comm.barrier();

      nda::array<ComplexType, 4> Vloc;
      nda::array<ComplexType, 5> Wloc;
      nda::array<ComplexType, 5> Uloc;
      long iter;
      h5::file file(prefix+".mbpt.h5", 'r');
      auto df_grp = h5::group(file).open_group("downfold_2e");
      h5::h5_read(df_grp, "final_iter", iter);
      auto iter_grp = df_grp.open_group("iter"+std::to_string(iter));
      nda::h5_read(iter_grp, "Vloc_abcd", Vloc);
      nda::h5_read(iter_grp, "Wloc_wabcd", Wloc);
      nda::h5_read(iter_grp, "Uloc_wabcd", Uloc);

      app_log(2, "Vloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              Vloc(0,0,0,0).real(), Vloc(0,1,0,1).real(),
              Vloc(1,1,1,1).real(), Vloc(0,0,1,1).real());
      app_log(2, "Wloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              Wloc(0,0,0,0,0).real(), Wloc(0,0,1,0,1).real(),
              Wloc(0,1,1,1,1).real(), Wloc(0,0,0,1,1).real());
      app_log(2, "Uloc: {0:.12f}, {1:.12f}, {2:.12f}, {3:.12f}",
              Uloc(0,0,0,0,0).real(), Uloc(0,0,1,0,1).real(),
              Uloc(0,1,1,1,1).real(), Uloc(0,0,0,1,1).real());
      VALUE_EQUAL(Vloc(0,0,0,0), 1.416143628300, 1e-5);
      VALUE_EQUAL(Vloc(0,1,0,1), 0.000042865260, 1e-5);
      VALUE_EQUAL(Vloc(1,1,1,1), 0.555000665655, 1e-5);
      VALUE_EQUAL(Vloc(0,0,1,1), 0.254836731163, 1e-5);

      VALUE_EQUAL(Wloc(0,0,0,0,0), -0.350314225326, 1e-5);
      VALUE_EQUAL(Wloc(0,0,1,0,1), -0.000005850911, 1e-5);
      VALUE_EQUAL(Wloc(0,1,1,1,1), -0.220909949584, 1e-5);
      VALUE_EQUAL(Wloc(0,0,0,1,1), -0.115138998264, 1e-5);

      VALUE_EQUAL(Uloc(0,0,0,0,0), -0.350314225326, 1e-5);
      VALUE_EQUAL(Uloc(0,0,1,0,1), -0.000005850911, 1e-5);
      VALUE_EQUAL(Uloc(0,1,1,1,1), -0.220909949584, 1e-5);
      VALUE_EQUAL(Uloc(0,0,0,1,1), -0.115138998264, 1e-5);
      mpi->comm.barrier();

      if (mpi->comm.root()) {
        remove((prefix+".mbpt.h5").c_str());
      }
      mpi->comm.barrier();
    };

    SECTION("nosym_qe") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222"));
      std::string wannier_file = outdir+"/lih_wan.h5";
      downfold_edmft(mf, wannier_file);
    }

    SECTION("sym_qe") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222_sym");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
      std::string wannier_file = outdir+"/lih_wan.h5";
      downfold_edmft(mf, wannier_file);
    }
  }

  // GW step and W_loc with a local correction Pi_imp - Pi_dc: the fast symmetry path (pivot_permutation) vs the dense path, for the V t2g
  // shell of SrVO3. The two differ by the little-group asymmetry of the Wannier functions, which the fast path averages out of
  // B (Pi_imp - Pi_dc) B^H (the log line of add_pi_local_symmetrized), so the tolerances are not round-off.
  TEST_CASE("edmft_pivot_permutation", "[methods][embed][gw][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto [outdir, mf_prefix] = utils::utest_filename("qe_svo222_sym");
    // the 40 bands of the fixture split a degenerate set at one k-point, which breaks the symmetry of G; keep_multiplets drops the split sets
    auto mf = std::make_shared<mf::MF>(mf::make_MF(mpi, mf::qe_source, outdir, mf_prefix, mf::h5_input_type, 0.0, 39, /*keep_multiplets=*/true));
    std::string wannier_file = outdir + "/../mlwf/svo.mlwf.h5";
    std::string pivot_file = "pivots_closed_edmft_svo222.h5", pivot_seed = "pivots_seed_edmft_svo222.h5";
    auto cleanup = [&]() {
      mpi->comm.barrier();
      if (mpi->comm.root())
        for (std::string name : {pivot_file, pivot_seed, std::string("coqui_edmft_dense.mbpt.h5"), std::string("coqui_edmft_fast.mbpt.h5")})
          remove(name.c_str());
      mpi->comm.barrier();
    };
    write_closed_pivots(mpi, mf, 24, pivot_file, pivot_seed);
    auto pt_thc = make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);
    imag_axes_ft::IAFT ft(300.0, 3.0, imag_axes_ft::ir_basis, "medium");
    long nblocks = thc.pivot_symmetry().block_start.size();
    if (not solvers::scr_coulomb_t::closed_blocks_fit_grid(mpi->comm.size(), nblocks)) {
      app_log(2, "edmft_pivot_permutation skipped: {} closed blocks on {} ranks", nblocks, mpi->comm.size());
      cleanup();
      return;
    }

    // Pi_imp(nu)_{aa,bb} = (A delta_ab + B) f(nu), Pi_imp(nu)_{ab,ab} = Pi_imp(nu)_{ab,ba} = C f(nu) for a != b, f(nu) = 1 / (1 + (nu/nu_0)^2), Pi_dc = 0
    const long nw = (ft.nw_b() + 1) / 2, n = 3;
    auto wn = ft.wn_mesh_b();
    auto Pi_imp = nda::zeros<ComplexType>(nw, n, n, n, n);
    auto Pi_dc = nda::zeros<ComplexType>(nw, n, n, n, n);
    for (long iw = 0; iw < nw; ++iw) {
      double nu = double(wn(ft.nw_b() / 2 + iw)) * M_PI / ft.beta(), f = 1.0 / (1.0 + std::pow(nu / 0.2, 2));
      for (long a = 0; a < n; ++a)
        for (long b = 0; b < n; ++b) {
          Pi_imp(iw, a, a, b, b) = f * ((a == b ? -3.0 : 0.0) + 0.8);
          if (a != b) Pi_imp(iw, a, b, a, b) = Pi_imp(iw, a, b, b, a) = -0.7 * f;
        }
    }

    struct result_t { nda::array<ComplexType, 5> Sigma, W; nda::array<ComplexType, 4> F, V; nda::array<ComplexType, 1> head; };
    auto run = [&](bool fast, bool correction, std::string const& prefix, std::string const& div) {
      solvers::hf_t hf("gygi", fast);
      solvers::gw_t gw(&ft, div, prefix, fast);
      solvers::scr_coulomb_t scr_eri(&ft, "gw_edmft", div, fast);
      simple_dyson dyson(mf.get(), &ft);
      MBState mb_state(ft, prefix, mf, wannier_file, false);
      auto set_pi = [&](MBState& state) {
        if (correction) state.set_local_polarizabilities(std::map<std::string, nda::array<ComplexType, 5>>{{"imp", Pi_imp}, {"dc", Pi_dc}});
      };
      set_pi(mb_state);
      auto eri = mb_eri_t(thc, thc);
      iter_scf::iter_scf_t iter_sol("damping");
      embed_eri_t embed_gw(*mf, div, "gygi", "default", fast);
      if (fast) embed_gw.start_local_w(mb_state, thc, ft, scr_eri);
      scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf, &gw, &scr_eri), &iter_sol, 1, false, 1e-9, true);
      result_t r;
      r.Sigma = mb_state.sSigma_tskij->local();
      r.F = mb_state.sF_skij->local();
      r.head = *mb_state.eps_inv_head;
      // W_loc of the mean-field G
      MBState loc_state(ft, prefix, mf, wannier_file, false);
      set_pi(loc_state);
      embed_eri_t embed_2e(*mf, div, "gygi", "default", fast);
      std::tie(r.V, r.W) = embed_2e.compute_downfolded_coulomb_tensors(thc, loc_state, "gw_edmft", true, false, &ft, "scf", 0);
      // W_loc collected in the GW step (save_w_loc of run_gw) vs W_loc evaluated again
      if (fast) {
        auto [V, W] = embed_gw.compute_downfolded_coulomb_tensors(thc, mb_state, "gw_edmft", true, false, &ft, "scf", 0);
        utils::ARRAY_EQUAL(V, r.V, 1e-12, 1e-12);
        utils::ARRAY_EQUAL(W, r.W, 1e-10, 1e-10);
      }
      mpi->comm.barrier();
      return r;
    };
    auto rel = [](auto const& A, auto const& B) {
      double d = 0.0, norm = 0.0;
      for (long i = 0; i < A.size(); ++i) { d += std::norm(A.data()[i] - B.data()[i]); norm += std::norm(B.data()[i]); }
      return std::sqrt(d / norm);
    };
    auto compare = [&](std::string const& what, result_t const& x, result_t const& y) {
      std::array<double, 5> d = {rel(x.Sigma, y.Sigma), rel(x.F, y.F), rel(x.head, y.head), rel(x.W, y.W),
                                 rel(x.V, y.V)};
      app_log(2, "{}: Sigma {:.3e}, F {:.3e}, eps_inv_head {:.3e}, W_loc {:.3e}, V_loc {:.3e}",
              what, d[0], d[1], d[2], d[3], d[4]);
      return d;
    };
    // the same checks for the two forms of the q = 0 term: the extrapolated head ("gygi") and the screened head ("yukawa")
    for (std::string const div : {"gygi", "yukawa"}) {
      app_log(2, "edmft_pivot_permutation: div_treatment {}", div);
      auto dense = run(false, true, "coqui_edmft_dense", div), fast = run(true, true, "coqui_edmft_fast", div);
      auto dense0 = run(false, false, "coqui_edmft_dense", div), fast0 = run(true, false, "coqui_edmft_fast", div);
      auto d = compare("with Pi_imp - Pi_dc, fast path vs dense", fast, dense);
      auto d0 = compare("without the correction, fast path vs dense", fast0, dense0);
      auto size = compare("dense path, with vs without the correction", dense, dense0);
      for (auto x : d0) REQUIRE(x < 1e-6);
      for (auto x : d) REQUIRE(x < 1e-3);
      REQUIRE(size[0] > 5e-3);   // the correction changes Sigma and W_loc by much more than the tolerance
      REQUIRE(size[3] > 1e-2);
      REQUIRE(d[0] > 1e-16);     // the fast path is taken
      REQUIRE(d[3] > 1e-16);
    }

    // The q = 0 term of the screened head in W_loc, on the W_loc of the mean-field G (scf/iter0, RPA):
    //  1. W_loc("yukawa") - W_loc("ignore_g0") = F (B w^H)^H (B w^H) - madelung (B h^H)^H (B h^H), B at q = 0, with w and F of
    //     the Dyson step of scr_coulomb_t::update_w.
    //  2. With the orbital axes turned by a rotation R, W_loc("yukawa") turns with R on its four indices.
    {
      auto w_loc = [&](std::string const& div, MBState& state) {
        embed_eri_t embed_2e(*mf, div, "gygi", "default", false);
        return std::get<1>(embed_2e.compute_downfolded_coulomb_tensors(thc, state, "rpa", false, false, &ft, "scf", 0));
      };
      MBState state(ft, "coqui_edmft_dense", mf, wannier_file, false);
      auto W_y = w_loc("yukawa", state), W_i = w_loc("ignore_g0", state);
      const long nw_h = W_y.shape(0);

      // 1. by hand
      {
        solvers::scr_coulomb_t scr(&ft, "rpa", "yukawa", false);
        scr.update_w(state, thc);
        state.dW_tqPQ.reset();
        state.G_R_reps.reset();
      }
      REQUIRE(state.screened_head.has_value());
      auto const head = *state.screened_head;
      auto sB = state.proj_boson->calc_bosonic_projector_symm(thc);
      auto B = sB.local();
      const long NP = thc.Np();
      auto expected = nda::zeros<ComplexType>(nw_h, n, n, n, n);
      for (long iw = 0; iw < nw_h; ++iw) {
        nda::array<ComplexType, 2> Bw(n, n), Bh(n, n);
        Bw() = 0.0;
        Bh() = 0.0;
        for (long P = 0; P < NP; ++P) {
          Bw += std::conj(head.w_wP(iw, P)) * B(0, 0, P, nda::ellipsis{});
          Bh += thc.basis_head()(0, P) * B(0, 0, P, nda::ellipsis{});
        }
        for (long c = 0; c < n; ++c)
          for (long d = 0; d < n; ++d)
            for (long a = 0; a < n; ++a)
              for (long b = 0; b < n; ++b)
                expected(iw, c, d, a, b) = head.factor_w(iw) * std::conj(Bw(d, c)) * Bw(a, b) -
                                           mf->madelung() * std::conj(Bh(d, c)) * Bh(a, b);
      }
      auto D_part = nda::make_regular(W_y - W_i);
      double d_hand = rel(D_part, expected);

      // 2. rotation of the orbital axes
      nda::matrix<double> R(n, n);
      {
        double c1 = std::cos(0.3), s1 = std::sin(0.3), c2 = std::cos(0.7), s2 = std::sin(0.7);
        nda::matrix<double> R1 = {{c1, -s1, 0.0}, {s1, c1, 0.0}, {0.0, 0.0, 1.0}};
        nda::matrix<double> R2 = {{1.0, 0.0, 0.0}, {0.0, c2, -s2}, {0.0, s2, c2}};
        R = R1 * R2;
      }
      auto C = state.proj_boson->C_skIai();   // (s, k, I, a, i)
      auto [ns, nk, nI, na, ni] = C.shape();
      nda::array<ComplexType, 5> C_rot(nk, ns, nI, na, ni);
      C_rot() = 0.0;
      for (long k = 0; k < nk; ++k)
        for (long s = 0; s < ns; ++s)
          for (long I = 0; I < nI; ++I)
            for (long a = 0; a < na; ++a)
              for (long b = 0; b < na; ++b) C_rot(k, s, I, a, nda::range::all) += R(a, b) * C(s, k, I, b, nda::range::all);
      nda::array<long, 3> band_window(nI, nk, 2);
      for (long I = 0; I < nI; ++I)
        for (long k = 0; k < nk; ++k) {
          band_window(I, k, 0) = state.proj_boson->W_rng()[I].first() + 1;
          band_window(I, k, 1) = state.proj_boson->W_rng()[I].last();
        }
      nda::array<RealType, 2> kpts = mf->kpts_crystal();
      MBState rotated(ft, "coqui_edmft_dense", mf, C_rot, band_window, kpts);
      auto W_rot = w_loc("yukawa", rotated);
      auto turned = nda::zeros<ComplexType>(nw_h, n, n, n, n);
      for (long c = 0; c < n; ++c)
        for (long d = 0; d < n; ++d)
          for (long a = 0; a < n; ++a)
            for (long b = 0; b < n; ++b)
              for (long c_ = 0; c_ < n; ++c_)
                for (long d_ = 0; d_ < n; ++d_)
                  for (long a_ = 0; a_ < n; ++a_)
                    for (long b_ = 0; b_ < n; ++b_)
                      turned(nda::range::all, c, d, a, b) +=
                          R(c, c_) * R(d, d_) * R(a, a_) * R(b, b_) * W_y(nda::range::all, c_, d_, a_, b_);
      double d_rot = rel(W_rot, turned);
      double size = nda::frobenius_norm(nda::reshape(D_part, std::array<long, 2>{D_part.size(), 1}));
      app_log(0, "W_loc, q = 0 term of the screened head: by hand {:.3e}, turned axes {:.3e}, norm of the term {:.3e}", d_hand, d_rot,
              size);
      REQUIRE(size > 1e-2);
      REQUIRE(d_hand < 1e-10);
      REQUIRE(d_rot < 1e-10);
    }
    cleanup();
  }

  // W_loc of the mean-field G, fast symmetry path vs dense path, on a mesh where some q-points are reached from the IBZ by time reversal only
  // (Si 3x3x3): the conjugate terms of the q-star sum of embed_eri_t::start_local_w. The projector on the two lowest bands is arbitrary.
  TEST_CASE("local_w_time_reversal_star", "[methods][embed][pivot_permutation]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_si333_sym"));
    long n_trev = 0;
    for (long q = 0; q < mf->nqpts(); ++q) n_trev += mf->qp_trev(q);
    REQUIRE(n_trev > 0);
    std::string pivot_file = "pivots_closed_wloc_si333.h5", pivot_seed = "pivots_seed_wloc_si333.h5", prefix = "coqui_wloc_si333";
    write_closed_pivots(mpi, mf, 40, pivot_file, pivot_seed);
    auto pt_thc = make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);
    imag_axes_ft::IAFT ft(2.0, 3.0, imag_axes_ft::dlr_basis, "low");   // few matrices (q_ibz, w): on 32 ranks some ranks solve none

    const long nblocks = thc.pivot_symmetry().block_start.size(), nmat = mf->nqpts_ibz() * ((ft.nw_b() + 1) / 2);
    if (not solvers::scr_coulomb_t::closed_blocks_fit_grid(mpi->comm.size(), nblocks)) {
      app_log(2, "local_w_time_reversal_star skipped: {} closed blocks on {} ranks", nblocks, mpi->comm.size());
    } else {
      {   // G of the mean field in scf/iter0
        solvers::hf_t hf("gygi");
        simple_dyson dyson(mf.get(), &ft);
        MBState mb_state(mpi, ft, prefix);
        auto eri = mb_eri_t(thc, thc);
        iter_scf::iter_scf_t iter_sol("damping");
        scf_loop(mb_state, dyson, eri, ft, solvers::mb_solver_t(&hf), &iter_sol, 1, false, 1e-9, true);
      }
      const long nk = mf->nkpts();
      auto C = nda::zeros<ComplexType>(nk, mf->nspin(), 1, 2, 2);
      nda::array<long, 3> band_window(1, nk, 2);
      for (long ik = 0; ik < nk; ++ik) {
        for (long is = 0; is < mf->nspin(); ++is) C(ik, is, 0, 0, 0) = C(ik, is, 0, 1, 1) = 1.0;
        band_window(0, ik, 0) = 1;
        band_window(0, ik, 1) = 2;
      }
      nda::array<RealType, 2> kpts = mf->kpts_crystal();
      auto w_loc = [&](bool fast) {
        MBState state(ft, prefix, mf, C, band_window, kpts);
        embed_eri_t embed_2e(*mf, "gygi", "gygi", "default", fast);
        return std::get<1>(embed_2e.compute_downfolded_coulomb_tensors(thc, state, "rpa", false, false, &ft, "scf", 0));
      };
      auto W_dense = w_loc(false), W_fast = w_loc(true);
      double d = nda::frobenius_norm(nda::reshape(nda::make_regular(W_fast - W_dense), std::array<long, 2>{W_dense.size(), 1})) /
                 nda::frobenius_norm(nda::reshape(W_dense, std::array<long, 2>{W_dense.size(), 1}));
      app_log(2, "local_w_time_reversal_star: {} of {} q by time reversal, {} matrices on {} ranks, W_loc fast vs dense {:.3e}",
              n_trev, mf->nqpts(), nmat, mpi->comm.size(), d);
      REQUIRE(d < 1e-6);
    }
    mpi->comm.barrier();
    if (mpi->comm.root())
      for (std::string name : {pivot_file, pivot_seed, prefix + ".mbpt.h5"}) remove(name.c_str());
    mpi->comm.barrier();
  }

  TEST_CASE("downfold_model_cholesky", "[methods][embed][df_2e]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    auto downfold_chol = [&](
        std::shared_ptr<mf::MF> &mf, std::string wannier_file) {

      std::string prefix = "coqui";
      imag_axes_ft::IAFT ft(1000.0, 1.2, imag_axes_ft::ir_basis, "high", true);
      solvers::hf_t hf;
      solvers::gw_t gw(&ft, "gygi_smallest_q", prefix);
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", "gygi_smallest_q");
      simple_dyson dyson(mf.get(), &ft);
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*20, "", "incore", "", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);

      { // base calculation with no decomposition
        write_mf_data(*mf, ft, dyson, prefix);
        mpi->comm.barrier();

        // downfold_2e with bare mode
        MBState mb_state(ft, prefix, mf, wannier_file, true);
        ptree pt;
        pt.put("permut_symm", true);
        pt.put("force_real", false);
        pt.put("greens_func_source", "");
        embed_eri_t embed_2e(*mf, "gygi_smallest_q");
        embed_2e.downfolding_crpa(thc, mb_state, pt, "crpa", "none", 1e-8);
        mpi->comm.barrier();

        iter_scf::iter_scf_t iter_sol("damping");
        [[maybe_unused]] auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                                        solvers::mb_solver_t(&hf,&gw,&scr_eri),
                                                        &iter_sol, 1, true, 1e-9, false);

        qp_params_t qp_params("sc", "pade", 18, 1e-8, 1e-8, "qpscf", false, "qp_energy");
        embed_t embed(*mf, wannier_file, true);
        ptree pt_1e;
        pt_1e.put("update_dc", true);
        pt_1e.put("dc_type", "gw");
        pt_1e.put("force_real", false);
        embed.downfolding(mb_state, pt_1e, &qp_params);
        mpi->comm.barrier();
      }

      { // bare interaction with no factorization 
        write_mf_data(*mf, ft, dyson, prefix+".bare");
        mpi->comm.barrier();

        // downfold_2e with bare mode
        MBState mb_state(ft, prefix+".bare", mf, wannier_file, true);
        ptree pt;
        pt.put("permut_symm", true);
        pt.put("force_real", false);
        pt.put("greens_func_source", "");
        embed_eri_t embed_2e(*mf, "gygi_smallest_q", "gygi", "model_static");
        embed_2e.downfolding_crpa(thc, mb_state, pt, "bare", "none", 1e-8);
        mpi->comm.barrier();

        embed_t embed(*mf, wannier_file, true);
        embed.hf_downfolding("./", prefix + ".bare", thc, ft, false, "gygi");
        mpi->comm.barrier();
      }

      { // bare interaction with cholesky decomposition 
        write_mf_data(*mf, ft, dyson, prefix+".bare.chol");
        mpi->comm.barrier();

        // downfold_2e with bare mode
        MBState mb_state(ft, prefix+".bare.chol", mf, wannier_file, true);
        ptree pt;
        pt.put("permut_symm", true);
        pt.put("force_real", false);
        pt.put("greens_func_source", "");
        embed_eri_t embed_2e(*mf, "gygi_smallest_q", "gygi", "model_static");
        embed_2e.downfolding_crpa(thc, mb_state, pt, "bare", "cholesky", 1e-8);
        mpi->comm.barrier();

        embed_t embed(*mf, wannier_file, true);
        embed.hf_downfolding("./", prefix + ".bare.chol", thc, ft, false, "gygi");
        mpi->comm.barrier();
      }

      { // crpa screening with cholesky decomposition 
        write_mf_data(*mf, ft, dyson, prefix+".crpa.chol");
        mpi->comm.barrier();

        // downfold_2e with crpa mode
        MBState mb_state(ft, prefix+".crpa.chol", mf, wannier_file, true);
        ptree pt;
        pt.put("permut_symm", true);
        pt.put("force_real", false);
        pt.put("greens_func_source", "");
        embed_eri_t embed_2e(*mf, "gygi_smallest_q", "gygi", "model_static");
        embed_2e.downfolding_crpa(thc, mb_state, pt, "crpa", "cholesky", 1e-8);
        mpi->comm.barrier();

        iter_scf::iter_scf_t iter_sol("damping");
        [[maybe_unused]] auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                                        solvers::mb_solver_t(&hf,&gw,&scr_eri),
                                                        &iter_sol, 1, true, 1e-9, false);
        mpi->comm.barrier();

        qp_params_t qp_params("sc", "pade", 18, 1e-8, 1e-8, "qpscf", false, "qp_energy");
        mpi->comm.barrier();
        embed_t embed(*mf, wannier_file, true);
        ptree pt_1e;
        pt_1e.put("update_dc", true);
        pt_1e.put("dc_type", "gw");
        pt_1e.put("force_real", false);
        embed.downfolding(mb_state, pt_1e, &qp_params, "model_static");
        mpi->comm.barrier();
      }

      if(mpi->comm.root()) {

        nda::array<ComplexType, 4> Vloc_abcd;
        nda::array<ComplexType, 4> Uloc_abcd;
        nda::array<ComplexType, 4> Hgw_ref; 
        {
          h5::file file(prefix+".mbpt.h5", 'r');
          auto grp = h5::group(file);
          long iter = 1;
          nda::h5_read(grp, "downfold_2e/iter"+std::to_string(iter)+"/Vloc_abcd", Vloc_abcd);
          nda::array<ComplexType, 5> U_; 
          nda::h5_read(grp, "downfold_2e/iter"+std::to_string(iter)+"/Uloc_wabcd", U_);
          // add static contribution
          Uloc_abcd.resize(Vloc_abcd.shape());
          Uloc_abcd() = (Vloc_abcd() + U_(0,nda::ellipsis{}));

          nda::array<ComplexType, 4> h; 
          nda::h5_read(grp, "downfold_1e/iter"+std::to_string(iter)+"/H0_sIab",h);
          Hgw_ref = h; 
          nda::h5_read(grp, "downfold_1e/iter"+std::to_string(iter)+"/Vhf_gw_sIab",h);
          Hgw_ref() += h(); 
          nda::h5_read(grp, "downfold_1e/iter"+std::to_string(iter)+"/Vhf_dc_sIab",h); 
          Hgw_ref() -= h(); 
          nda::h5_read(grp, "downfold_1e/iter"+std::to_string(iter)+"/Vcorr_gw_sIab",h);
          Hgw_ref() += h(); 
          nda::h5_read(grp, "downfold_1e/iter"+std::to_string(iter)+"/Vcorr_dc_sIab",h); 
          Hgw_ref() -= h(); 
        }

        nda::array<ComplexType, 4> V_abcd;
        nda::array<ComplexType, 4> Hhf_ref;
        {
          h5::file file(prefix+".bare.model.h5", 'r');
          auto grp = h5::group(file);
          nda::h5_read(grp, "Interaction/Vq0", V_abcd);
          nda::h5_read(grp, "System/H0",Hhf_ref);
          nda::array<ComplexType, 4> F;
          nda::h5_read(grp, "System/fock_matrix", F);
          ARRAY_EQUAL(F, Hhf_ref, 0.0);  // fock_matrix = H0 for density_matrix = 0
        }


        nda::array<ComplexType, 5> V5d;
        nda::array<ComplexType, 4> Hhf; 
        {
          h5::file file(prefix+".bare.chol.model.h5", 'r');
          auto grp = h5::group(file);
          nda::h5_read(grp, "Interaction/Vq0", V5d);
          nda::h5_read(grp, "System/H0",Hhf);
          nda::array<ComplexType, 4> F;
          nda::h5_read(grp, "System/fock_matrix", F);
          ARRAY_EQUAL(F, Hhf, 0.0);  // fock_matrix = H0 for density_matrix = 0
        }

        nda::array<ComplexType, 5> U5d;
        nda::array<ComplexType, 4> Hgw;       
        {
          h5::file file(prefix+".crpa.chol.model.h5", 'r');
          auto grp = h5::group(file);
          nda::h5_read(grp, "Interaction/Vq0", U5d);
          nda::h5_read(grp, "System/H0",Hgw);
          nda::array<ComplexType, 4> F;
          nda::h5_read(grp, "System/fock_matrix", F);
          ARRAY_EQUAL(F, Hgw, 0.0);  // fock_matrix = H0 for density_matrix = 0
        }

        {
          auto dH = Hhf_ref(0,0,nda::ellipsis{})-Hhf(0,0,nda::ellipsis{});
          auto fH0 = nda::frobenius_norm(dH)/double(dH.size());
          VALUE_EQUAL(fH0, 0.0);
          app_log(2,"downfold_model_cholesky hf: dH:{}",fH0);
        }

        {
          auto dH = Hgw_ref(0,0,nda::ellipsis{})-Hgw(0,0,nda::ellipsis{});
          auto fH0 = nda::frobenius_norm(dH)/double(dH.size());
          VALUE_EQUAL(fH0, 0.0);
          app_log(2,"downfold_model_cholesky gw: dH:{}",fH0);
        }
 
        long nI = Vloc_abcd.extent(0);

        // compare Vloc_abcd and V_abcd
        {
          auto Vloc_ab_cd = nda::reshape(Vloc_abcd, std::array<long,2>{nI*nI,nI*nI}); 
          auto V_ab_cd = nda::reshape(V_abcd, std::array<long,2>{nI*nI,nI*nI}); 
          auto mse = nda::frobenius_norm(Vloc_ab_cd()-V_ab_cd())/double(nI*nI*nI*nI);
          auto me = nda::sum(Vloc_ab_cd()-V_ab_cd())/double(nI*nI*nI*nI);
          app_log(2,"bare interaction no factorization: mse:{} me:{}",mse,me);
        }
        
        REQUIRE( std::array<long,4>{nI,nI,nI,nI} == Vloc_abcd.shape() );
        {
          long nP = V5d.extent(0);
          REQUIRE( std::array<long,5>{nP,1,1,nI,nI} == V5d.shape() );
          auto Vloc_nab = nda::reshape(V5d, std::array<long,2>{nP,nI*nI}); 
          auto Vloc_ab_cd = nda::reshape(Vloc_abcd, std::array<long,2>{nI*nI,nI*nI}); 
          nda::array<ComplexType, 2> Vloc_ncd(Vloc_nab); 
          for(long a=0, ab=0; a<nI; a++) 
            for(long b=0; b<nI; b++, ab++)
              Vloc_ncd(nda::range::all,ab) = nda::conj(Vloc_nab(nda::range::all,b*nI+a)); 

          nda::array<ComplexType, 2> V_(nI*nI,nI*nI); 
          nda::blas::gemm(ComplexType(1.0),nda::transpose(Vloc_nab),Vloc_ncd,ComplexType(0.0),V_);
 
          nda::blas::gemm(ComplexType(1.0),nda::transpose(Vloc_nab),Vloc_ncd,ComplexType(-1.0),Vloc_ab_cd);
          auto mse = nda::frobenius_norm(Vloc_ab_cd)/double(nI*nI*nI*nI); 
          auto me = nda::sum(Vloc_ab_cd)/double(nI*nI*nI*nI); 
          app_log(2,"bare interaction with cholesky: mse:{} me:{}",mse,me);
          VALUE_EQUAL(mse, 0.0);
          VALUE_EQUAL(me, 0.0);
        }
        {
          long nP = U5d.extent(0);
          REQUIRE( std::array<long,5>{nP,1,1,nI,nI} == U5d.shape() );
          auto Vloc_nab = nda::reshape(U5d, std::array<long,2>{nP,nI*nI});
          auto Vloc_ab_cd = nda::reshape(Uloc_abcd, std::array<long,2>{nI*nI,nI*nI});
          nda::array<ComplexType, 2> Vloc_ncd(Vloc_nab);
          for(long a=0, ab=0; a<nI; a++)
            for(long b=0; b<nI; b++, ab++)
              Vloc_ncd(nda::range::all,ab) = nda::conj(Vloc_nab(nda::range::all,b*nI+a));

          nda::array<ComplexType, 2> V_(nI*nI,nI*nI);
          nda::blas::gemm(ComplexType(1.0),nda::transpose(Vloc_nab),Vloc_ncd,ComplexType(0.0),V_);

          nda::blas::gemm(ComplexType(1.0),nda::transpose(Vloc_nab),Vloc_ncd,ComplexType(-1.0),Vloc_ab_cd);
          auto mse = nda::frobenius_norm(Vloc_ab_cd)/double(nI*nI*nI*nI);
          auto me = nda::sum(Vloc_ab_cd)/double(nI*nI*nI*nI);
          app_log(2,"crpa interaction with cholesky: mse:{} me:{}",mse,me);
          VALUE_EQUAL(mse, 0.0);
          VALUE_EQUAL(me, 0.0);
        }
        std::string filename = prefix + ".mbpt.h5";
        remove(filename.c_str());
        filename = prefix + ".bare.model.h5";
        remove(filename.c_str());
        filename = prefix + ".bare.chol.model.h5";
        remove(filename.c_str());
        filename = prefix + ".crpa.chol.model.h5";
        remove(filename.c_str());
        filename = prefix + ".bare.mbpt.h5";
        remove(filename.c_str());
        filename = prefix + ".bare.chol.mbpt.h5";
        remove(filename.c_str());
        filename = prefix + ".crpa.chol.mbpt.h5";
        remove(filename.c_str());
      }

      mpi->comm.barrier();
    };

    SECTION("nosym_qe") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold_chol(mf, wannier_file);
    }

    SECTION("sym_qe") {
      auto [outdir, prefix] = utils::utest_filename("qe_lih222_sym");
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
      std::string wannier_file = outdir + "/lih_wan.h5";
      downfold_chol(mf, wannier_file);
    }
  }


  // methods::lr_eval_gw_dc_cells and lr_eval_pi_rpa_cells (one cell) vs the central difference
  // (S(G+dG, W+dW) - S(G-dG, W-dW))/2 of the maps coded from their definitions; both maps are bilinear, so the
  // difference is exact and the tolerance 1e-13 is round-off.
  TEST_CASE("dc_response", "[methods][embed][dc]") {
    std::mt19937 gen(4321);
    std::normal_distribution<double> nd(0.0, 1.0);
    auto fill = [&](auto &A) { for (auto &x : A) x = ComplexType(nd(gen), nd(gen)); };
    auto norm = [](const auto &A) { double s = 0.0; for (auto const &x : A) s += std::norm(x); return std::sqrt(s); };
    auto diff = [&](const auto &A, const auto &B) { return norm(nda::make_regular(A - B)) / norm(B); };

    for (long nts : {7, 8}) for (long ns : {1, 2}) for (long n : {1, 3}) {
      long nt_half = (nts%2==0)? nts/2 : nts/2 + 1;
      nda::array<ComplexType,4> G(nts, ns, n, n), dG(nts, ns, n, n);
      nda::array<ComplexType,5> W(nt_half, n, n, n, n), dW(nt_half, n, n, n, n);
      fill(G); fill(dG); fill(W); fill(dW);

      // Sigma_ab(t) = -sum_cd G_cd(t) W(t,c,a,d,b) with the mt mirror, from the definition
      auto sigma = [&](const auto &G_, const auto &W_) {
        nda::array<ComplexType,4> S(nts, ns, n, n);
        for (long t = 0; t < nts; ++t) {
          long it = std::min(t, nts-1-t);
          for (long s = 0; s < ns; ++s) for (long a = 0; a < n; ++a) for (long b = 0; b < n; ++b) {
            ComplexType sum = 0.0;
            for (long c = 0; c < n; ++c) for (long d = 0; d < n; ++d) sum += G_(t,s,c,d) * W_(it,c,a,d,b);
            S(t,s,a,b) = -sum;
          }
        }
        return S;
      };
      // Pi_ab(t) = sf * sum_s G1_ab(t) G2_ba(mt), from the definition
      auto pi = [&](const auto &G1, const auto &G2) {
        nda::array<ComplexType,3> P(nt_half, n, n);
        for (long t = 0; t < nt_half; ++t) for (long a = 0; a < n; ++a) for (long b = 0; b < n; ++b) {
          ComplexType sum = 0.0;
          for (long s = 0; s < ns; ++s) sum += G1(t,s,a,b) * G2(nts-1-t,s,b,a);
          P(t,a,b) = (ns == 1 ? -2.0 : -1.0) * sum;
        }
        return P;
      };

      // One cell with a single 1e block covers the whole space
      nda::array<long,1> off{0}, size{n}, blk(n);
      blk() = 0;
      methods::dc_cells_t cells{off, size, blk};

      // The maps are bilinear: S[dG,W] + S[G,dW] = (S(G+dG, W+dW) - S(G-dG, W-dW)) / 2
      nda::array<ComplexType,4> Gp(G + dG), Gm(G - dG);
      nda::array<ComplexType,5> Wp(W + dW), Wm(W - dW);
      nda::array<ComplexType,4> fd_sigma((sigma(Gp, Wp) - sigma(Gm, Wm)) * 0.5);
      REQUIRE(diff(methods::lr_eval_gw_dc_cells(G, dG, W, &dW, cells), fd_sigma) < 1e-13);
      // dW = nullptr skips Sigma[G, dW]: equals an explicit zero dW
      nda::array<ComplexType,5> dW_zero(dW.shape());
      dW_zero() = ComplexType(0.0);
      REQUIRE(diff(methods::lr_eval_gw_dc_cells(G, dG, W, nullptr, cells),
                   methods::lr_eval_gw_dc_cells(G, dG, W, &dW_zero, cells)) < 1e-15);
      nda::array<ComplexType,3> fd_pi((pi(Gp, Gp) - pi(Gm, Gm)) * 0.5);
      REQUIRE(diff(methods::lr_eval_pi_rpa_cells(G, dG, cells), fd_pi) < 1e-13);
    }
  }

} // bdft_tests
