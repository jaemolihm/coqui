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

#include "catch2/catch.hpp"

#include "utilities/test_common.hpp"
#include "methods/tests/test_common.hpp"

#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"
#include "utilities/mpi_context.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "nda/h5.hpp"

#include "utilities/mpi_context.h"
#include "mean_field/default_MF.hpp"
#include "utilities/symmetry.hpp"
#include "methods/ERI/mb_eri_context.h"
#include "methods/ERI/eri_utils.hpp"
#include "methods/SCF/mb_solver_t.h"
#include "methods/HF/lr_thc_comm.hpp"
#include "methods/SCF/simple_dyson.h"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "methods/SCF/scf_driver.hpp"
#include "mean_field/model_hamiltonian/model_readonly.hpp"
#include "mean_field/model_hamiltonian/tests/model_test_utils.hpp"

namespace bdft_tests {

  using namespace methods;
  using mpi_context_t = utils::mpi_context_t<mpi3::communicator,mpi3::shared_communicator>;
  using array_view_4d_t = nda::array_view<ComplexType, 4>;
  using math::shm::make_shared_array;
  using math::shm::shared_array;

  TEST_CASE("thc_hf_qe_components", "[methods][thc][hf][qe]") {

    auto& mpi = utils::make_unit_test_mpi_context();

    auto eval_thc_hf = [&](std::shared_ptr<mf::MF> &mf) {
      thc_reader_t thc(mf, methods::make_thc_reader_ptree(0.0, "", "incore", "", "bdft", 1e-5,
                                                      0.4*mf->ecutrho()));
      solvers::hf_t hf("ignore_g0");

      long nspin = mf->nspin();
      long nkpts_ibz = mf->nkpts_ibz();
      long nbnd = mf->nbnd();
      auto mfocc = mf->occ();

      auto sS_skij = make_shared_array<array_view_4d_t>(*mpi, {nspin, nkpts_ibz, nbnd, nbnd});
      hamilt::set_ovlp(*mf, sS_skij);

      auto sJ = make_shared_array<array_view_4d_t>(*mpi, {nspin, nkpts_ibz, nbnd, nbnd});
      auto sK = make_shared_array<array_view_4d_t>(*mpi, {nspin, nkpts_ibz, nbnd, nbnd});
      auto sJK = make_shared_array<array_view_4d_t>(*mpi, {nspin, nkpts_ibz, nbnd, nbnd});


      nda::array<ComplexType,4> occ4d(nspin,nkpts_ibz,nbnd,nbnd);
      occ4d() = ComplexType(0.0);
      for( int s=0; s<nspin; s++ )
        for( int k=0; k<nkpts_ibz; k++ ) {
          for( int a=0; a<nbnd; a++ )
            occ4d(s,k,a,a) = mfocc(s,k,a);
        }
      hf.evaluate(sJ, occ4d, thc, sS_skij.local(), true, false);
      hf.evaluate(sK, occ4d, thc, sS_skij.local(), false, true);
      hf.evaluate(sJK, occ4d, thc, sS_skij.local(), true, true);

      app_log(2, "J(0,0,0,0) = {0:.8f}, K(0,0,0,0) = {1:.8f}, J+K(0,0,0,0) = {2:.8f}",
              sJ.local()(0, 0, 0, 0).real(), sK.local()(0, 0, 0, 0).real(), sJK.local()(0, 0, 0, 0).real());
      app_log(2, "J(0,0,0,1) = {0:.8f}, K(0,0,0,1) = {1:.8f}, J+K(0,0,0,1) = {2:.8f}",
              sJ.local()(0, 0, 0, 1).real(), sK.local()(0, 0, 0, 1).real(), sJK.local()(0, 0, 0, 1).real());

      if(mpi->node_comm.root())
        sJ.local() += sK.local();
      mpi->node_comm.barrier();
      utils::ARRAY_EQUAL(sJ.local(), sJK.local(), 1e-8);
    };

    SECTION("223_nosym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223"));
      eval_thc_hf(mf);
    }
    SECTION("223_sym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223_sym"));
      eval_thc_hf(mf);
    }
    SECTION("223_inv") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223_inv"));
      eval_thc_hf(mf);
    }
    SECTION("GaAs222_so") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_GaAs222_so"));
      eval_thc_hf(mf);
    }

  }

  TEST_CASE("thc_hf_qe", "[methods][thc][hf][qe]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    imag_axes_ft::IAFT ft(1000, 1.2, imag_axes_ft::ir_basis);

    auto solve_thc_hf = [&](
        std::shared_ptr<mf::MF> &mf, std::string cd_dir, double e0) {
      bool ls_thc = (cd_dir=="")? false : true;
      solvers::hf_t hf;
      /**
       * References are obtained from chol-hf with Cholesky tolerance = 1e-10
       * The accuracy is roughly 1e-5 at alpha=20 for this system.
       **/
      if (ls_thc)
        chol_reader_t chol_reader(mf,
                methods::make_chol_reader_ptree(1e-10, mf->ecutrho(), 32, cd_dir, "chol_info.h5", chol_reading_type_e::each_q));

      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*20, (ls_thc)? cd_dir : "", "incore", "", "bdft", 1e-10, mf->ecutrho(),
                       1, 1024));
      auto eri = mb_eri_t(thc, thc);
      simple_dyson dyson(mf.get(), &ft);
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(mpi_context, ft, "bdft");
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                     solvers::mb_solver_t(&hf), &iter_sol,
                                     1, false, 1e-9, false);
      VALUE_EQUAL(e_hf, e0, 1e-5);

      if (mpi_context->comm.root()) {
        remove("./bdft.mbpt.h5");
        if (ls_thc) {
          std::string info_name = cd_dir + "/chol_info.h5";
          remove(info_name.c_str());
          for (size_t ik = 0; ik < mf->nqpts(); ++ik) {
            std::string fname = cd_dir+"/Vq"+std::to_string(ik)+".h5";
            remove(fname.c_str());
          }
        }
      }
      mpi_context->comm.barrier();
    };

    SECTION("222_nosym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222"));
      solve_thc_hf(mf,"",-4.2818278244126935);
    }
    SECTION("222_sym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222_sym"));
      solve_thc_hf(mf,"",-4.2818278244126935);
    }
    SECTION("223_nosym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih223"));
      solve_thc_hf(mf,"",-4.287485045424232);
    }

    SECTION("223_sym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih223_sym"));
      solve_thc_hf(mf,"",-4.287485045424232);
    }

    SECTION("223_inv") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih223_inv"));
      solve_thc_hf(mf,"",-4.287485045424232);
    }
    SECTION("ls_thc_nosym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222"));
      solve_thc_hf(mf, "./",-4.2818278244126935);
    }

  }

  TEST_CASE("thc_qphf_qe", "[methods][thc][hf][qe]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    imag_axes_ft::IAFT ft(1000, 1.2, imag_axes_ft::ir_basis);

    auto solve_thc_qphf = [&](std::shared_ptr<mf::MF> &mf) {
      solvers::hf_t hf;
      /**
       * References are obtained from chol-hf with Cholesky tolerance = 1e-10
       * The accuracy is roughly 1e-5 at alpha=20 for this system.
       **/
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*20, "", "incore", "", "bdft", 1e-10, mf->ecutrho(),
                       1, 1024));
      auto eri = mb_eri_t(thc, thc);
      qp_params_t qp_params;
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(mpi_context, ft, "bdft");
      double e_hf = qp_scf_loop(mb_state, eri, ft, qp_params,
                                solvers::mb_solver_t(&hf), &iter_sol,
                                1, false, 1e-9);
      VALUE_EQUAL(e_hf, -4.2818278244126935, 1e-5);

      nda::array<ComplexType, 3> E_ska;
      {
        h5::file file("./bdft.mbpt.h5", 'r');
        auto scf_grp = h5::group(file).open_group("scf");
        auto iter_grp = scf_grp.open_group("iter1");
        nda::h5_read(iter_grp, "E_ska", E_ska);
      }
      mpi_context->comm.barrier();

      /**
       * Reference value is obtained from chol-hf with ERIs converge to 1e-10.
       * The accuracy is roughly 1e-5 at alpha=20 for this system
       **/
      int homo = int(mf->nelec()/2 - 1);
      int lumo = int(mf->nelec()/2);
      VALUE_EQUAL(E_ska(0,0,homo-1).real(), -2.127141508, 1e-5);
      VALUE_EQUAL(E_ska(0,0,homo).real(), -0.3701777979, 1e-5);
      VALUE_EQUAL(E_ska(0,0,lumo).real(), 0.8441697097, 1e-5);
      VALUE_EQUAL(E_ska(0,0,lumo+1).real(), 0.8911358066, 1e-5);

      VALUE_EQUAL(E_ska(0,1,homo-1).real(), -2.1247920543, 1e-5);
      VALUE_EQUAL(E_ska(0,1,homo).real(), -0.2494370989, 1e-5);
      VALUE_EQUAL(E_ska(0,1,lumo).real(), 0.3769966973, 1e-5);
      VALUE_EQUAL(E_ska(0,1,lumo+1).real(), 0.7321295428, 1e-5);

      if (mpi_context->comm.root()) {
        remove("./bdft.mbpt.h5");
      }
      mpi_context->comm.barrier();
    };

    SECTION("nosym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222"));
      solve_thc_qphf(mf);
    }
    SECTION("sym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222_sym"));
      solve_thc_qphf(mf);
    }
  }

  // hf_t(pivot_permutation) (exchange on pair orbits, one projection per k_ibz) vs hf_t (sum of the symmetry groups with
  // the D matrices) on LiH 2x2x2 with symmetry, THC on 79 pivots closed under the space group and listed orbit by orbit
  // (4 closed blocks), a smeared density matrix; Fock matrix, exchange part and Hartree part, as
  // ||F_perm - F_wsymm|| / S with S = ||exchange||. The pair orbits take every pair from the representative of its orbit
  // at another k, which is the pair at k_ibz only if Dm(k_ibz) and Z(q_ibz) obey the pair law of their little group; the
  // path projects both onto it for the exchange. Without the projection the exchange differs by 1.4, because the
  // little-group asymmetry of the THC data (1e-8 of Dm, 1e-7 to 1e-5 of Z) is amplified by the cancellation between the
  // auxiliary matrices and the Fock matrix. The Hartree term is not evaluated on pair orbits and uses the unprojected Dm
  // and Z(0) as hf_t does: both paths agree to 1e-10 (they lift Dm differently, and Dm obeys the little-group law to 1e-8). The exchange differs by the projection of the THC data, which
  // changes it by the asymmetry of the data (tolerance 1e-6, measured value in the REQUIRE). The new path must be taken: the
  // exchange difference is nonzero. The k and q points of this MF are all time-reversal even, so the trev rows of the maps
  // are not tested. A rank grid with more (P, Q) chunks than closed blocks (more than 4: np >= 32) aborts in
  // pivot_block_cuts: the comparison is skipped then.
  TEST_CASE("thc_hf_pivot_permutation_qe", "[methods][thc][hf][qe][pivot_permutation]") {
   {
    const int nIpts_seed = 8;   // 79 pivots after closing, 4 closed blocks
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_sym"));
    long nspin = mf->nspin(), nkpts_ibz = mf->nkpts_ibz(), nbnd = mf->nbnd();
    std::string pivot_file = "pivots_closed_lih222.h5";
    std::string pivot_seed = "pivots_seed_lih222.h5";

    // 1. pivots of the IBZ fit, closed under the space group: the orbit of every pivot, listed orbit by orbit
    auto pt = methods::make_thc_reader_ptree(nIpts_seed, "", "incore", "", "bdft", 0.0, 0.4*mf->ecutrho());
    pt.put("save", pivot_seed);
    methods::make_thc_pivots(mf, pt);
    nda::array<long, 1> pivots_closed, mesh;
    {
      nda::array<long, 1> seed;
      h5::file file(pivot_seed, 'r');
      h5::group grp(file);
      nda::h5_read(grp, "interpolating_points", seed);
      nda::h5_read(grp, "fft_grid", mesh);
      auto symm_list = mf->symm_list();
      std::vector<std::vector<long>> img(symm_list.size());   // img[g][p] = grid index of S_g^-1 r_seed(p)
      for (size_t g = 0; g < symm_list.size(); ++g) {
        utils::symm_op Sinv{symm_list[g].Rinv, symm_list[g].R, symm_list[g].ft};
        nda::array<long, 1> r(seed);
        utils::transform_r(Sinv, nda::array<long, 1>::zeros({3}), mesh, r);
        img[g].assign(r.data(), r.data() + r.size());
      }
      std::vector<long> ordered;
      std::set<long> listed;
      std::vector<long> sorted_seed(seed.data(), seed.data() + seed.size());
      std::sort(sorted_seed.begin(), sorted_seed.end());
      for (long p : sorted_seed) {
        if (listed.count(p)) continue;
        // orbit of p: S_g^-1 p for every g, listed once
        std::set<long> orbit;
        long ip = std::find(seed.data(), seed.data() + seed.size(), p) - seed.data();
        for (size_t g = 0; g < symm_list.size(); ++g) orbit.insert(img[g][ip]);
        for (long q : orbit) { listed.insert(q); ordered.push_back(q); }
      }
      pivots_closed = nda::array<long, 1>(ordered.size());
      for (size_t i = 0; i < ordered.size(); ++i) pivots_closed(i) = ordered[i];
      if (mpi->comm.root()) {
        h5::file out(pivot_file, 'w');
        h5::group og(out);
        h5::h5_write(og, "Np", (int)pivots_closed.size());
        nda::h5_write(og, "interpolating_points", pivots_closed, false);
        h5::h5_write(og, "ecut", 0.0);
        nda::h5_write(og, "fft_grid", mesh, false);
      }
      mpi->comm.barrier();
    }

    // 2. THC on the closed pivots and a smeared density matrix, f(e) = erfc((e - mu)/w)/2 (a function of the energy
    //    only, so that it is invariant under the little group)
    auto pt_thc = methods::make_thc_reader_ptree(0, "", "incore", "", "bdft", 1e-3, 0.4*mf->ecutrho());
    pt_thc.put("pivot_file", pivot_file);
    thc_reader_t thc(mf, pt_thc);
    double e_homo = -1e10, e_lumo = 1e10;
    for (long s = 0; s < nspin; ++s)
      for (long k = 0; k < nkpts_ibz; ++k)
        for (long a = 0; a < nbnd; ++a) {
          double e = mf->eigval(s, k, a);
          if (mf->occ(s, k, a) > 0.5) e_homo = std::max(e_homo, e); else e_lumo = std::min(e_lumo, e);
        }
    double mu = 0.5*(e_homo + e_lumo), width = 0.1*(e_lumo - e_homo);
    nda::array<ComplexType, 4> Dm(nspin, nkpts_ibz, nbnd, nbnd);
    Dm() = ComplexType(0.0);
    for (long s = 0; s < nspin; ++s)
      for (long k = 0; k < nkpts_ibz; ++k)
        for (long a = 0; a < nbnd; ++a) Dm(s, k, a, a) = 0.5*std::erfc((mf->eigval(s, k, a) - mu)/width);
    nda::array<ComplexType, 4> S_skij(nspin, nkpts_ibz, nbnd, nbnd);
    S_skij() = ComplexType(0.0);
    for (long s = 0; s < nspin; ++s)
      for (long k = 0; k < nkpts_ibz; ++k)
        for (long a = 0; a < nbnd; ++a) S_skij(s, k, a, a) = 1.0;

    // 3. Fock matrix of both paths
    {
      int np = mpi->comm.size();
      int np_P = utils::find_proc_grid_min_diff(np, 1, 1);
      long nblocks = thc.pivot_symmetry().block_start.size();
      if (nblocks < std::max<long>(np_P, np / np_P)) {
        app_log(2, "thc_hf_pivot_permutation_qe skipped: {} closed blocks, rank grid {} x {}", nblocks, np_P, np / np_P);
        if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); }
        mpi->comm.barrier();
        return;
      }
    }
    auto fock = [&](bool pivot_permutation, bool hartree, bool exchange) {
      solvers::hf_t hf("ignore_g0", pivot_permutation);
      auto sF = make_shared_array<array_view_4d_t>(*mpi, {nspin, nkpts_ibz, nbnd, nbnd});
      hf.evaluate(sF, Dm, thc, S_skij, hartree, exchange);
      mpi->node_comm.barrier();
      nda::array<ComplexType, 4> F(sF.local());
      mpi->comm.broadcast_n(F.data(), F.size(), 0);
      return F;
    };
    auto fnorm = [](nda::array<ComplexType, 4> const& A) {
      double n2 = 0.0;
      for (long i = 0; i < A.size(); ++i) n2 += std::norm(A.data()[i]);
      return std::sqrt(n2);
    };
    auto K_old = fock(false, false, true);
    double S = fnorm(K_old);
    REQUIRE(S > 1e-3);
    for (auto [hartree, exchange] : {std::pair{false, true}, std::pair{true, false}, std::pair{true, true}}) {
      auto F_old = fock(false, hartree, exchange);
      auto F_new = fock(true, hartree, exchange);
      nda::array<ComplexType, 4> dF(F_new - F_old);
      double rel = fnorm(dF) / S;
      app_log(2, "pivot_permutation F: hartree {} exchange {}: ||F_perm - F_wsymm|| / S = {:.3e}", hartree, exchange, rel);
      if (exchange) {
        REQUIRE(rel < 1e-6);   // measured 2.8e-8 (the projection of the THC data); 1.4 without it
        REQUIRE(rel > 1e-15);
      } else {
        REQUIRE(rel < 1e-9);   // Hartree only: measured 1.3e-10 to 3.2e-10 (6.9e-8 with the projected Z(0) and Dm), the lifts of Dm(k_ibz) differ by its little-group asymmetry (1e-8)
      }
    }
    if (mpi->comm.root()) { remove(pivot_file.c_str()); remove(pivot_seed.c_str()); }
    mpi->comm.barrier();
   }
  }

  TEST_CASE("thc_hf_pyscf", "[methods][thc][hf][pyscf]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "pyscf_si222"));
    imag_axes_ft::IAFT ft(5000, 2.4, imag_axes_ft::ir_basis);
    solvers::hf_t hf;

    /**
     * References are obtained from PySCF in the zero-temperature formalism.
     * The accuracy is roughly 1e-6 at alpha=25 for this system.
     **/
    { // incore thc-hf from Dyson scf
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*25, "", "incore", "", "bdft", 1e-10, mf->ecutrho(),
                       1, 1024));
      auto eri = mb_eri_t(thc, thc);
      simple_dyson dyson(mf.get(), &ft);
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(mpi_context, ft, "bdft");
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                     solvers::mb_solver_t(&hf), &iter_sol,
                                     1, false, 1e-9, false);
      VALUE_EQUAL(e_hf, 0.8730537612681228, 1e-6);
      mpi_context->comm.barrier();

      nda::array<ComplexType, 4> F;
      nda::array<ComplexType, 4> H0;
      {
        int it;
        h5::file file("bdft.mbpt.h5", 'r');
        h5::group grp(file);
        auto sys_grp = grp.open_group("system");
        nda::h5_read(sys_grp, "H0_skij", H0);

        auto scf_grp = grp.open_group("scf");
        h5::h5_read(scf_grp, "final_iter", it);
        auto iter_grp = scf_grp.open_group("iter" + std::to_string(it));
        nda::h5_read(iter_grp, "F_skij", F);
      }

      auto F_2D = nda::reshape(F, shape_t<2>{mf->nspin()*mf->nkpts_ibz(), mf->nbnd()*mf->nbnd()});
      auto H0_2D = nda::reshape(H0, shape_t<2>{mf->nspin()*mf->nkpts_ibz(), mf->nbnd()*mf->nbnd()});
      nda::matrix<ComplexType> H0pF(mf->nspin()*mf->nkpts_ibz(), mf->nbnd()*mf->nbnd());
      H0pF = H0_2D + F_2D;
      auto norm = nda::frobenius_norm(H0pF);
      VALUE_EQUAL(norm, 2.7073865879, 1e-6);
      mpi_context->comm.barrier();
    }

    { // outcore thc-hf from Dyson scf
      simple_dyson dyson(mf.get(), &ft);
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*25, "", "outcore", "./thc_eri.h5", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(mpi_context, ft, "bdft");
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                     solvers::mb_solver_t(&hf), &iter_sol,
                                     1, false, 1e-9, false);
      mpi_context->comm.barrier();
      VALUE_EQUAL(e_hf, 0.8730537612681228, 1e-6);

      nda::array<ComplexType, 4> F;
      nda::array<ComplexType, 4> H0;
      {
        int it;
        h5::file file("bdft.mbpt.h5", 'r');
        h5::group grp(file);
        auto sys_grp = grp.open_group("system");
        nda::h5_read(sys_grp, "H0_skij", H0);

        auto scf_grp = grp.open_group("scf");
        h5::h5_read(scf_grp, "final_iter", it);
        auto iter_grp = scf_grp.open_group("iter" + std::to_string(it));
        nda::h5_read(iter_grp, "F_skij", F);
      }
      auto F_2D = nda::reshape(F, shape_t<2>{mf->nspin()*mf->nkpts_ibz(), mf->nbnd()*mf->nbnd()});
      auto H0_2D = nda::reshape(H0, shape_t<2>{mf->nspin()*mf->nkpts_ibz(), mf->nbnd()*mf->nbnd()});
      nda::matrix<ComplexType> H0pF(mf->nspin()*mf->nkpts_ibz(), mf->nbnd()*mf->nbnd());
      H0pF = H0_2D + F_2D;
      auto norm = nda::frobenius_norm(H0pF);
      VALUE_EQUAL(norm, 2.7073865879, 1e-6);
      mpi_context->comm.barrier();
      if (mpi_context->comm.root()) {
        remove("./thc_eri.h5");
        remove("./bdft.mbpt.h5");
      }
      mpi_context->comm.barrier();
    }

    { // incore thc-hf from QP scf
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*25, "", "incore", "", "bdft",
                                                 1e-10, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);
      qp_params_t qp_params;
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(mpi_context, ft, "bdft");
      double e_hf = qp_scf_loop(mb_state, eri, ft, qp_params,
                                solvers::mb_solver_t(&hf), &iter_sol,
                                1, false, 1e-9);
      VALUE_EQUAL(e_hf, 0.8730537612681228, 1e-6);
      mpi_context->comm.barrier();

      if (mpi_context->comm.root()) {
        remove("./bdft.mbpt.h5");
      }
      mpi_context->comm.barrier();
    }

  }

  TEST_CASE("thc_hf_mol", "[methods][thc][hf][pyscf][mol]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    imag_axes_ft::IAFT ft(2000, 6.0, imag_axes_ft::ir_basis);

    auto solve_gdf_thc_hf = [&](std::shared_ptr<mf::MF> &mf, std::string gdf_dir) {
      solvers::hf_t hf;
      /**
       * References are obtained from pyscf RHF with the same GDF-ERIs
       * The accuracy is roughly 1e-4 at Np=280 (alpha~11.67) for this system.
       **/
      thc_reader_t thc(mf, make_thc_reader_ptree(280, gdf_dir, "incore", "", "bdft",
                                                 0.0, mf->ecutrho(), 1, 1024));
      auto eri = mb_eri_t(thc, thc);
      simple_dyson dyson(mf.get(), &ft);
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(mpi_context, ft, "bdft");
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                     solvers::mb_solver_t(&hf), &iter_sol,
                                     1, false, 1e-9, false);
      VALUE_EQUAL(e_hf, -84.85778159535779, 1e-4);

      if (mpi_context->comm.root())
        remove("./bdft.mbpt.h5");
      mpi_context->comm.barrier();
    };

    std::string gdf_dir = std::string(PROJECT_SOURCE_DIR)+"/tests/unit_test_files/pyscf/h2o_mol/gdf_eri/";
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "pyscf_h2o_mol"));
    solve_gdf_thc_hf(mf, gdf_dir);
  }

#ifdef ENABLE_DLR
  TEST_CASE("thc_hf_dlr_vs_ir", "[methods][thc][hf][qe][iaft][dlr][ir]") {
    auto& mpi_context = utils::make_unit_test_mpi_context();

    imag_axes_ft::IAFT ft(1000, 10.0, imag_axes_ft::dlr_basis);

    auto solve_thc_hf = [&](std::shared_ptr<mf::MF> &mf, double e0) {
      solvers::hf_t hf;
      /**
       * References are obtained from chol-hf with Cholesky tolerance = 1e-10 wiht IR basis
       * The accuracy is roughly 1e-5 at alpha=20 for this system.
       **/
      thc_reader_t thc(mf, make_thc_reader_ptree(mf->nbnd()*20, "", "incore", "", "bdft", 1e-10, mf->ecutrho(),
                       1, 1024));
      auto eri = mb_eri_t(thc, thc);
      simple_dyson dyson(mf.get(), &ft);
      iter_scf::iter_scf_t iter_sol("damping");
      MBState mb_state(mpi_context, ft, "coqui");
      auto [e_hf, e_corr] = scf_loop(mb_state, dyson, eri, ft,
                                     solvers::mb_solver_t(&hf), &iter_sol,
                                     1, false, 1e-9, false);
      VALUE_EQUAL(e_hf, e0, 1e-5);

      if (mpi_context->comm.root()) {
        remove("./coqui.mbpt.h5");
      }
      mpi_context->comm.barrier();
    };

    SECTION("222_sym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih222_sym"));
      solve_thc_hf(mf, -4.2818278244126935);
    }

    SECTION("223_sym") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi_context, "qe_lih223_sym"));
      solve_thc_hf(mf, -4.287485045424232);
    }
  }
#endif


  // Normalization of a rank-1 THC model interaction (Np=1, X=1, Z(q)=V(q) per unit cell):
  //   F(k) = 2 V(0) nbar - (1/Nk) sum_q V(q) n(k-q),  nbar = (1/Nk) sum_k n(k)   (ns=1, per spin)
  // which is U n_sigma for the Hubbard model V(q)=U, independent of Nk.
  TEST_CASE("thc_hf_hubbard", "[methods][thc][hf][model]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    auto run = [&](long N, double U, double V, bool k_dependent_n) {
      long nk = N*N;
      std::string prefix = "hubbard_hf_test";
      if(mpi->comm.root()) model_tests::write_minimal_model_h5(prefix+".h5", N, 1.0, 0.0, 1.0, true);
      mpi->comm.barrier();
      auto mf = std::make_shared<mf::MF>(mf::MF(mf::model::model_readonly(mpi, "./", prefix, -1)));

      // Qpts are cartesian; latt = identity gives q_crys = Q / (2 pi)
      auto Q = mf->Qpts();
      auto Vq = [&](long iq) {
        return U + 2.0*V*(std::cos(Q(iq,0)) + std::cos(Q(iq,1)));
      };
      nda::array<ComplexType,3> Z(nk,1,1);
      for(long iq=0; iq<nk; ++iq) Z(iq,0,0) = Vq(iq);
      std::string fname = "hubbard_thc_test.h5";
      if(mpi->comm.root()) model_tests::write_rank1_thc_h5(fname, Z);
      mpi->comm.barrier();

      thc_reader_t thc(mf, "incore", fname);
      REQUIRE(thc.Np() == 1);
      solvers::hf_t hf("ignore_g0");

      auto kc = mf->kpts_crystal();
      nda::array<double,1> n(nk);
      for(long ik=0; ik<nk; ++ik)
        n(ik) = 0.4 + (k_dependent_n ? 0.1*std::cos(2.0*M_PI*kc(ik,0)) + 0.05*std::sin(2.0*M_PI*kc(ik,1)) : 0.0);
      nda::array<ComplexType,4> Dm(1,nk,1,1);
      for(long ik=0; ik<nk; ++ik) Dm(0,ik,0,0) = n(ik);

      auto sS = make_shared_array<array_view_4d_t>(*mpi, {1, nk, 1, 1});
      hamilt::set_ovlp(*mf, sS);
      auto sF = make_shared_array<array_view_4d_t>(*mpi, {1, nk, 1, 1});
      hf.evaluate(sF, Dm, thc, sS.local(), true, true);

      double nbar = nda::sum(n)/double(nk);
      auto qk = mf->qk_to_k2();
      double maxerr = 0.0;
      for(long ik=0; ik<nk; ++ik) {
        double ex = 0.0;
        for(long iq=0; iq<nk; ++iq) ex += Vq(iq)*n(qk(iq,ik));
        double ref = 2.0*Vq(0)*nbar - ex/double(nk);
        maxerr = std::max(maxerr, std::abs(sF.local()(0,ik,0,0) - ref));
      }
      app_log(2, "thc_hf_hubbard: N={} U={} V={} k_dependent_n={}  max|F-F_ref| = {:.3e}",
              N, U, V, k_dependent_n, maxerr);
      REQUIRE(maxerr < 1e-12);
      if(not k_dependent_n and V == 0.0)
        for(long ik=0; ik<nk; ++ik) REQUIRE(std::abs(sF.local()(0,ik,0,0) - U*0.4) < 1e-12);
      mpi->comm.barrier();
      if(mpi->comm.root()) { remove(fname.c_str()); remove((prefix+".h5").c_str()); }
      mpi->comm.barrier();
    };

    for(long N : {1, 2, 4}) {
      run(N, 2.0, 0.0, false);
      run(N, 2.0, 0.0, true);
      run(N, 2.0, 0.5, true);
    }
  }

  // lr_thc_comm::aux_to_primary on a one-orbital (Np = 1) aux array whose (P,Q) grid exceeds the extent,
  // so most ranks hold NP_loc = 0 or NQ_loc = 0. The contraction over the empty axis must give an
  // all-zero partial even though the caller's scratch buffer holds garbage (k = 0 gemm).
  TEST_CASE("lr_aux_to_primary_empty_block", "[methods][thc][hf][model][lr]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    using local_Array_4D_t = memory::array<HOST_MEMORY, ComplexType, 4>;

    long N = 2, nk = N*N;
    std::string prefix = "hubbard_a2p_test";
    std::string fname = "hubbard_a2p_thc_test.h5";
    if(mpi->comm.root()) {
      model_tests::write_minimal_model_h5(prefix+".h5", N, 1.0, 0.0, 1.0, true);
      nda::array<ComplexType,3> Z(nk,1,1);
      Z() = 2.0;
      model_tests::write_rank1_thc_h5(fname, Z);
    }
    mpi->comm.barrier();
    auto mf = std::make_shared<mf::MF>(mf::MF(mf::model::model_readonly(mpi, "./", prefix, -1)));
    thc_reader_t thc(mf, "incore", fname);
    REQUIRE(thc.Np() == 1);

    long np = mpi->comm.size();
    nda::array<long,1> kmap(nk);
    for(long k=0; k<nk; ++k) kmap(k) = k;
    auto Ofull = [](long k) { return ComplexType(1.0 + 0.5*k, 0.25 - 0.1*k); };

    // (P,Q) grids with the whole rank count on P, on Q, and split over both
    long npP2 = (np % 2 == 0) ? 2 : 1;
    for(auto pg : {std::array<long,4>{1,1,np,1}, std::array<long,4>{1,1,1,np}, std::array<long,4>{1,1,npP2,np/npP2}}) {
      auto dO = math::nda::make_distributed_array<local_Array_4D_t>(mpi->comm, pg, {1, nk, 1, 1});
      auto org = dO.origin();
      auto Ol = dO.local();
      for(long k=0; k<Ol.shape(1); ++k)
        for(long P=0; P<Ol.shape(2); ++P)
          for(long Q=0; Q<Ol.shape(3); ++Q) Ol(0,k,P,Q) = Ofull(org[1]+k);

      auto sO = make_shared_array<array_view_4d_t>(*mpi, {1, nk, 1, 1});
      sO.set_zero();
      nda::array<ComplexType,3> buf(nk, 1, 1);
      buf() = ComplexType(1e3, -1e3);  // garbage: must be overwritten, also on ranks with an empty block
      solvers::lr_thc_comm::aux_to_primary<array_view_4d_t>(0, 0, ComplexType(1.0), dO, sO, 0,
                                                            *sO.node_comm(), thc, kmap, kmap, nullptr, &buf);
      sO.all_reduce_parallel();

      double err = 0.0;
      for(long k=0; k<nk; ++k) {
        auto X = thc.X(0, 0, k);
        ComplexType ref = std::conj(X(0,0)) * Ofull(k) * X(0,0);
        err = std::max(err, std::abs(sO.local()(0,k,0,0) - ref));
      }
      app_log(2, "lr_aux_to_primary_empty_block: pgrid ({},{}) max|O_ab - ref| = {:.3e}", pg[2], pg[3], err);
      REQUIRE(err < 1e-12);
    }
    mpi->comm.barrier();
    if(mpi->comm.root()) { remove(fname.c_str()); remove((prefix+".h5").c_str()); }
    mpi->comm.barrier();
  }

} // bdft_tests
