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

#include "configuration.hpp"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"

#include "utilities/test_common.hpp"

#include "nda/nda.hpp"
#include "nda/h5.hpp"

#include "utilities/mpi_context.h"
#include "mean_field/MF.hpp"
#include "mean_field/mf_utils.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "methods/SCF/scf_common.hpp"
#include "methods/SCF/simple_dyson.h"
#include "hamiltonian/pseudo/pseudopot.h"

namespace bdft_tests {

  using utils::mpi_context_t;
  using utils::VALUE_EQUAL;
  using utils::ARRAY_EQUAL;
  namespace mpi3 = boost::mpi3;
  using namespace methods;

  TEST_CASE("dyson_init", "[methods_scf]") {
    auto& context = utils::make_unit_test_mpi_context();
    std::string source_path = PROJECT_SOURCE_DIR;
    std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";

    double beta = 1000;
    double wmax = 12.0;
    auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis, "high");
    simple_dyson dyson(std::addressof(mf), std::addressof(ft), 1e-9, "bisection");
  }

  TEST_CASE("dyson", "[methods_scf]") {
    auto& context = utils::make_unit_test_mpi_context();
    std::string source_path = PROJECT_SOURCE_DIR;
    std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";
    double beta = 1000;
    double wmax = 1.2;
    auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis, "high");
    hamilt::pseudopot psp(mf);
    sArray_t<Array_view_4D_t> F(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {mf.nspin(), mf.nkpts(), mf.nbnd(), mf.nbnd()}));
    sArray_t<Array_view_4D_t> Dm(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {mf.nspin(), mf.nkpts(), mf.nbnd(), mf.nbnd()}));
    sArray_t<Array_view_5D_t> G(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {ft.nt_f(), mf.nspin(), mf.nkpts(), mf.nbnd(), mf.nbnd()}));
    sArray_t<Array_view_5D_t> Sigma(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {ft.nt_f(), mf.nspin(), mf.nkpts(), mf.nbnd(), mf.nbnd()}));
    hamilt::set_fock(mf, std::addressof(psp), F, true);

    simple_dyson dyson(std::addressof(mf), std::addressof(ft), 1e-9, "bisection");
    context->comm.barrier();

    double mu = update_mu(0.0, dyson, mf, ft, F, Sigma);
    CHECK(mu == Approx(0.175));
    context->comm.barrier();

    update_G(dyson, mf, ft, Dm, G, F, Sigma, mu, true);// keep mu constant
    context->comm.barrier();

    /**
     * References are obtained from PySCF in the zero-temperature formalism.
     * The accuracy is roughly 1e-8 when comparing with Dyson equation at beta = 1000
     **/
    {
      std::string source_path_ = PROJECT_SOURCE_DIR;
      std::string filename = source_path_ + "/tests/unit_test_files/pyscf/si_kp222_krhf/hf_Gw_Gt_beta1000_wmax1.2_high.h5";
      h5::file file(filename, 'r');
      h5::group grp(file);

      nda::array<std::complex<double>, 5> G_tskij_ref;
      nda::array<std::complex<double>, 4> Dm_skij_ref;
      nda::h5_read(grp, "Gt", G_tskij_ref);
      nda::h5_read(grp, "Dm", Dm_skij_ref);

      ARRAY_EQUAL(G.local(), G_tskij_ref, 1e-8);
      ARRAY_EQUAL(Dm.local(), Dm_skij_ref, 1e-8);
    }
    auto k_weight = mf.k_weight();
    auto [e_1e, e_hf] = eval_hf_energy(Dm, F, dyson.sH0_skij(), k_weight, false);
    VALUE_EQUAL(e_1e+e_hf, 0.8730537612681228, 1e-8);

    double e_corr = eval_corr_energy(context->comm, ft, G, Sigma, k_weight);
    VALUE_EQUAL(e_corr, 0.0, 1e-12);
    context->comm.barrier();
  }

  // simple_dyson + update_mu + eval_hf_energy on a variable-nbnd_k mean field (qe_si333_sym nbnd=6,
  // drop_split_multiplets=true) against its unfolded full-BZ view. Checks that padded entries of H0, S,
  // F, Dm, G(tau), G(iw) are identically 0, that IBZ and full-BZ Dyson solutions match to round-off
  // (1e-10 on mu and the energies, 1e-11 relative on Dm and G: the IBZ run and the unfolded full-BZ run are related
  // by an exact symmetry, so they differ by round-off of the symmetry rotation of the inputs and of the k sums), and that sum_k w_k Tr[Dm(k) S(k)] (x2 for nspin=1) reproduces nelec: the padded E=0 states lie
  // below mu, so a spectrum that counted them would shift mu and break this sum.
  TEST_CASE("dyson_variable_nbnd_k", "[methods_scf]") {
    auto& context = utils::make_unit_test_mpi_context();
    auto& comm = context->comm;
    auto [outdir, prefix] = utils::utest_filename("qe_si333_sym");
    auto mf_ibz = mf::make_MF(context, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, 6, true);
    REQUIRE(mf_ibz.has_variable_nbnd());

    std::string unf_prefix = "dyson_var_nbnd_si333_unf";
    mf::unfold_mf(mf_ibz, unf_prefix + ".h5");
    comm.barrier();
    auto mf_full = mf::make_MF(context, mf::bdft_source, "./", unf_prefix, mf::h5_input_type);

    imag_axes_ft::IAFT ft(100.0, 6.0, imag_axes_ft::ir_basis, "high");

    auto run_dyson = [&](mf::MF& mf) {
      hamilt::pseudopot psp(mf);
      long ns = mf.nspin(), nk = mf.nkpts_ibz(), nb = mf.nbnd();
      auto F = math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb});
      auto Dm = math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb});
      auto G = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nt_f(), ns, nk, nb, nb});
      auto Gw = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nw_f(), ns, nk, nb, nb});
      auto Sigma = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nt_f(), ns, nk, nb, nb});

      simple_dyson dyson(std::addressof(mf), std::addressof(ft), 1e-10, "bisection");
      hamilt::set_fock(mf, std::addressof(psp), F, true, &dyson.sH0_skij());

      double mu = update_mu(0.0, dyson, mf, ft, F, Sigma);
      dyson.solve_dyson(Dm, G, F, Sigma, mu, &Gw);

      // Exact zero padding in H0, S, F, Dm, G(tau), G(iw)
      auto check_pad4 = [&](auto const& A) {
        for(long is = 0; is < ns; ++is)
          for(long ik = 0; ik < nk; ++ik) {
            long nb_k = mf.nbnd_k(ik);
            for(long i = 0; i < nb; ++i)
              for(long j = 0; j < nb; ++j)
                if(i >= nb_k or j >= nb_k) REQUIRE(A(is, ik, i, j) == ComplexType(0.0));
          }
      };
      auto check_pad5 = [&](auto const& A) {
        for(long it = 0; it < A.extent(0); ++it)
          for(long is = 0; is < ns; ++is)
            for(long ik = 0; ik < nk; ++ik) {
              long nb_k = mf.nbnd_k(ik);
              for(long i = 0; i < nb; ++i)
                for(long j = 0; j < nb; ++j)
                  if(i >= nb_k or j >= nb_k) REQUIRE(A(it, is, ik, i, j) == ComplexType(0.0));
            }
      };
      check_pad4(dyson.sH0_skij().local());
      check_pad4(dyson.sS_skij().local());
      check_pad4(F.local());
      check_pad4(Dm.local());
      check_pad5(G.local());
      check_pad5(Gw.local());

      auto k_weight = mf.k_weight();
      auto [e_1e, e_hf] = eval_hf_energy(Dm, F, dyson.sH0_skij(), k_weight, false);

      // Tr[Dm S] summed over the IBZ with weights: the electron number
      double nelec = 0.0;
      for(long is = 0; is < ns; ++is)
        for(long ik = 0; ik < nk; ++ik) {
          ComplexType tr = 0.0;
          for(long i = 0; i < nb; ++i)
            for(long j = 0; j < nb; ++j)
              tr += Dm.local()(is, ik, i, j) * dyson.sS_skij().local()(is, ik, j, i);
          nelec += k_weight(ik) * tr.real();
        }
      if(ns == 1 and mf.npol() == 1) nelec *= 2.0;
      // 1e-8: the mu tolerance of simple_dyson (1e-10) times the compressibility, plus the IAFT accuracy of Dm
      VALUE_EQUAL(nelec, mf.nelec(), 1e-8);
      return std::make_tuple(mu, e_1e, e_hf, nda::array<ComplexType, 4>(Dm.local()),
                             nda::array<ComplexType, 5>(G.local()));
    };

    auto [mu_ibz, e1_ibz, ehf_ibz, Dm_ibz, G_ibz] = run_dyson(mf_ibz);
    auto [mu_full, e1_full, ehf_full, Dm_full, G_full] = run_dyson(mf_full);

    VALUE_EQUAL(mu_ibz, mu_full, 1e-10);
    VALUE_EQUAL(e1_ibz, e1_full, 1e-10);
    VALUE_EQUAL(ehf_ibz, ehf_full, 1e-10);

    // Compare unfolded IBZ Dm and G against full-BZ Dm and G
    double dm_err2 = 0.0, dm_n2 = 0.0, g_err2 = 0.0, g_n2 = 0.0;
    for(long is = 0; is < mf_ibz.nspin(); ++is)
      for(long ik = 0; ik < mf_ibz.nkpts(); ++ik) {
        long iks = mf_ibz.kp_to_ibz(ik);
        bool tr = mf_ibz.kp_trev(ik);
        for(long i = 0; i < mf_ibz.nbnd(); ++i)
          for(long j = 0; j < mf_ibz.nbnd(); ++j) {
            ComplexType ref_dm = tr ? std::conj(Dm_ibz(is, iks, i, j)) : Dm_ibz(is, iks, i, j);
            dm_err2 += std::norm(Dm_full(is, ik, i, j) - ref_dm);
            dm_n2 += std::norm(ref_dm);
            for(long it = 0; it < ft.nt_f(); ++it) {
              ComplexType ref_g = tr ? std::conj(G_ibz(it, is, iks, i, j)) : G_ibz(it, is, iks, i, j);
              g_err2 += std::norm(G_full(it, is, ik, i, j) - ref_g);
              g_n2 += std::norm(ref_g);
            }
          }
      }
    REQUIRE(std::sqrt(dm_err2 / dm_n2) < 1e-11);
    REQUIRE(std::sqrt(g_err2 / g_n2) < 1e-11);

    comm.barrier();
    if(comm.root()) std::filesystem::remove(unf_prefix + ".h5");
    comm.barrier();
  }


  // update_MOs + update_mu (qp) + update_Dm on a variable-nbnd_k mean field (qe_si333_sym nbnd=6,
  // drop_split_multiplets=true): padded MO rows/columns, E and Dm are exactly 0; the active eigenvalues equal an
  // independent eigenvalues(F_active, S_active) per IBZ k (same LAPACK driver on the sliced blocks: 1e-10);
  // and sum_k w_k Tr[Dm S] (x2 for nspin=1) reproduces nelec to the bisection tolerance of update_mu (1e-12 here,
  // checked at 1e-9). A quasiparticle step is then run through solve_qp_eqn, qp_approx and lr_qp_approx (see below).
  TEST_CASE("qp_variable_nbnd_k", "[methods_scf]") {
    auto& context = utils::make_unit_test_mpi_context();
    auto& comm = context->comm;
    auto [outdir, prefix] = utils::utest_filename("qe_si333_sym");
    auto mf = mf::make_MF(context, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, 6, true);
    REQUIRE(mf.has_variable_nbnd());

    double beta = 100.0;
    hamilt::pseudopot psp(mf);
    long ns = mf.nspin(), nk = mf.nkpts_ibz(), nb = mf.nbnd();
    auto F = math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb});
    auto S = math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb});
    auto MO = math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb});
    auto Dm = math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb});
    auto E = math::shm::make_shared_array<Array_view_3D_t>(*context, {ns, nk, nb});

    hamilt::set_ovlp(mf, S);
    hamilt::set_fock(mf, std::addressof(psp), F, false);
    update_MOs(MO, E, F, S, mf);
    double mu = update_mu(0.0, mf, E, beta, 1e-12);
    update_Dm(Dm, MO, E, mu, beta);

    auto k_weight = mf.k_weight();
    double nelec = 0.0;
    for(long is = 0; is < ns; ++is)
      for(long ik = 0; ik < nk; ++ik) {
        long nb_k = mf.nbnd_k(ik);
        // padded MO rows and columns, E and Dm are exactly zero
        for(long i = 0; i < nb; ++i)
          for(long j = 0; j < nb; ++j)
            if(i >= nb_k or j >= nb_k) {
              REQUIRE(MO.local()(is, ik, i, j) == ComplexType(0.0));
              REQUIRE(Dm.local()(is, ik, i, j) == ComplexType(0.0));
            }
        for(long i = nb_k; i < nb; ++i) REQUIRE(E.local()(is, ik, i) == ComplexType(0.0));

        // active eigenvalues against an independent solve on the sliced blocks
        nda::range active(nb_k);
        nda::matrix<ComplexType> F_active(F.local()(is, ik, active, active));
        nda::matrix<ComplexType> S_active(S.local()(is, ik, active, active));
        auto e_ref = nda::linalg::eigenvalues(F_active, S_active);
        for(long i = 0; i < nb_k; ++i) VALUE_EQUAL(E.local()(is, ik, i).real(), e_ref(i), 1e-10);

        ComplexType tr = 0.0;
        for(long i = 0; i < nb; ++i)
          for(long j = 0; j < nb; ++j) tr += Dm.local()(is, ik, i, j) * S.local()(is, ik, j, i);
        nelec += k_weight(ik) * tr.real();
      }
    if(ns == 1 and mf.npol() == 1) nelec *= 2.0;
    VALUE_EQUAL(nelec, mf.nelec(), 1e-9);

    // One quasiparticle step with Sigma(tau) = 0.01 G(tau) (Sigma(iw) is smooth on the imaginary axis, with poles at the
    // starting QP energies on the real axis, so that the Pade fit of the active bands is well defined): solve_qp_eqn, qp_approx and lr_qp_approx (q = 0) must not throw, give finite results, and
    // keep E, Vcorr and DeltaVcorr exactly 0 on the padded bands (their Pade fit is 0/0 and must not be evaluated; the MO
    // matrix is singular there and is inverted on the active block). Then Sum_k w_k Tr[Dm S] must again equal nelec.
    imag_axes_ft::IAFT ft(beta, 6.0, imag_axes_ft::ir_basis, "high");
    auto G = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nt_f(), ns, nk, nb, nb});
    auto Sigma = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nt_f(), ns, nk, nb, nb});
    update_G(G, MO, E, mu, ft);
    Sigma.win().fence();
    if(context->node_comm.root()) Sigma.local() = 0.01 * G.local();
    Sigma.win().fence();

    qp_params_t qp_params;
    qp_params.off_diag_mode = "qp_energy";
    solve_qp_eqn(E, Sigma, F, MO, mu, ft, qp_params, mf);
    auto Vcorr = qp_approx(Sigma, MO, E, mu, ft, qp_params, mf);
    nda::array<int, 1> kpq_map(nk);
    for(long ik = 0; ik < nk; ++ik) kpq_map(ik) = ik;
    auto DeltaVcorr = lr_qp_approx(Sigma, MO, E, mu, kpq_map, true, ft, qp_params, mf);

    // q /= 0 map k -> (k+1) % nk: DeltaVcorr(k) has rows a on k+q and columns b on k, so the padding of rows follows
    // nbnd_k(kq) and of columns nbnd_k(k). The map must pair k points with different nbnd_k (nbnd_k = {4,5,6,6}).
    nda::array<int, 1> kpq_shift(nk);
    bool nbnd_k_differs = false;
    for(long ik = 0; ik < nk; ++ik) {
      kpq_shift(ik) = (ik + 1) % nk;
      nbnd_k_differs = nbnd_k_differs or mf.nbnd_k(ik) != mf.nbnd_k(kpq_shift(ik));
    }
    REQUIRE(nbnd_k_differs);
    auto DeltaVcorr_q = lr_qp_approx(Sigma, MO, E, mu, kpq_shift, false, ft, qp_params, mf);
    for(long is = 0; is < ns; ++is)
      for(long ik = 0; ik < nk; ++ik) {
        long nb_kq = mf.nbnd_k(kpq_shift(ik)), nb_k = mf.nbnd_k(ik);
        for(long i = 0; i < nb; ++i)
          for(long j = 0; j < nb; ++j) {
            auto v = DeltaVcorr_q.local()(is, ik, i, j);
            REQUIRE(std::isfinite(v.real()));
            REQUIRE(std::isfinite(v.imag()));
            if(i >= nb_kq or j >= nb_k) REQUIRE(v == ComplexType(0.0));
          }
      }

    for(long is = 0; is < ns; ++is)
      for(long ik = 0; ik < nk; ++ik) {
        long nb_k = mf.nbnd_k(ik);
        for(long i = 0; i < nb; ++i) {
          REQUIRE(std::isfinite(E.local()(is, ik, i).real()));
          REQUIRE(std::isfinite(E.local()(is, ik, i).imag()));
          if(i >= nb_k) REQUIRE(E.local()(is, ik, i) == ComplexType(0.0));
          for(long j = 0; j < nb; ++j) {
            for(auto const* V : {&Vcorr, &DeltaVcorr}) {
              auto v = V->local()(is, ik, i, j);
              REQUIRE(std::isfinite(v.real()));
              REQUIRE(std::isfinite(v.imag()));
              if(i >= nb_k or j >= nb_k) REQUIRE(v == ComplexType(0.0));
            }
          }
        }
      }

    mu = update_mu(mu, mf, E, beta, 1e-12);
    update_Dm(Dm, MO, E, mu, beta);
    nelec = 0.0;
    for(long is = 0; is < ns; ++is)
      for(long ik = 0; ik < nk; ++ik) {
        ComplexType tr = 0.0;
        for(long i = 0; i < nb; ++i)
          for(long j = 0; j < nb; ++j) tr += Dm.local()(is, ik, i, j) * S.local()(is, ik, j, i);
        nelec += k_weight(ik) * tr.real();
      }
    if(ns == 1 and mf.npol() == 1) nelec *= 2.0;
    VALUE_EQUAL(nelec, mf.nelec(), 1e-9);
    comm.barrier();
  }


} // bdft_tests
